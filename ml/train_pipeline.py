"""
WanaScan PKM-KC — Continuous Data Ingest & HOG+RBF-224 Training Pipeline
========================================================================
Berjalan mandiri di lokal maupun GitHub Actions (tanpa Google Colab / TF.js):
1. Auto-ingest foto pohon berlisensi terbuka dari iNaturalist, Openverse,
   Wikimedia Commons, dan opsional Google CSE dengan deduplikasi MD5.
2. Memvalidasi & menggabungkan paket feedback lapangan (`.jpg` + `.json`)
   dari `datasets/wanagama_field_photos/<kelas>/`.
3. Mengekstrak 224 fitur (4x4x9 spasial-warna-tekstur + 3x3x6 unsigned HOG +
   26 fitur global/radial langit) — paritas 100% dengan `_extractAngleFeatures224`
   di `web/index.html`.
4. Melatih & membandingkan Multi-Scale RBF + Cosine Kernel Ridge (PCA-48)
   serta LogReg/MLP menggunakan Stratified K-Fold CV + Horizontal-Flip TTA +
   Quality Gate terhadap `datasets/golden_eval_set/`.
5. Ekspor bobot `hog_rbf224_tta` ke `web/wanascan_local_model.json` dan metrik
   ke `ml/model_metrics.json`.
"""

import argparse
import hashlib
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

ROOT_DIR = Path(__file__).resolve().parent.parent
FIELD_DIR = ROOT_DIR / "datasets" / "wanagama_field_photos"
GOLDEN_DIR = ROOT_DIR / "datasets" / "golden_eval_set"
SEEN_HASH_FILE = ROOT_DIR / "datasets" / "seen_md5.json"
METRICS_FILE = ROOT_DIR / "ml" / "model_metrics.json"
WEB_MODEL_FILE = ROOT_DIR / "web" / "wanascan_local_model.json"

USER_AGENT = "WanaScan-PKM-KC/2.0 (UGM Forestry Research Prototype)"
CLASSES = [
    "aerial_top_down",
    "branches_foliage",
    "canopy_upward",
    "forest_stand",
    "full_tree",
    "roots_base",
    "trunk_bark",
]
LABELS_ID = {
    "aerial_top_down": "Dari Atas / Udara",
    "branches_foliage": "Cabang & Dedaunan",
    "canopy_upward": "Tajuk Dari Bawah",
    "forest_stand": "Tegakan Hutan",
    "full_tree": "Pohon Utuh (Depan/Samping)",
    "roots_base": "Akar & Pangkal",
    "trunk_bark": "Batang / Kulit Dekat (DBH)",
}
CLASS_QUERIES = {
    "trunk_bark": [
        "tree bark texture close up",
        "tree trunk bark",
        "tectona grandis bark",
        "rough tree bark",
    ],
    "canopy_upward": [
        "forest canopy looking up",
        "tree canopy sky crown shyness",
        "looking up through trees",
        "woodland canopy upward",
    ],
    "roots_base": [
        "tree roots forest floor",
        "buttress roots tree",
        "exposed tree roots",
        "tree base trunk roots",
    ],
    "forest_stand": [
        "forest trees stand",
        "pine forest trunks",
        "tropical forest woodland",
        "temperate forest trees",
    ],
    "full_tree": [
        "solitary tree field",
        "single oak tree",
        "full tree landscape",
        "isolated tree meadow",
    ],
    "aerial_top_down": [
        "forest aerial view top down",
        "drone view forest canopy",
        "aerial forest landscape",
        "rainforest aerial",
    ],
    "branches_foliage": [
        "tree branches leaves",
        "foliage leaves close up",
        "green tree twigs leaves",
        "leafy branches",
    ],
}


def md5_bytes(data: bytes) -> str:
    return hashlib.md5(data).hexdigest()


def load_seen_hashes() -> set:
    if SEEN_HASH_FILE.exists():
        try:
            return set(json.loads(SEEN_HASH_FILE.read_text(encoding="utf-8")))
        except Exception:
            return set()
    return set()


def save_seen_hashes(hashes: set) -> None:
    SEEN_HASH_FILE.parent.mkdir(parents=True, exist_ok=True)
    SEEN_HASH_FILE.write_text(json.dumps(sorted(hashes), indent=2), encoding="utf-8")


def _http_get_with_retry(url: str, timeout: int = 15, retries: int = 2) -> bytes:
    for attempt in range(retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError as exc:
            if exc.code == 429 and attempt < retries:
                time.sleep(3.0 * (attempt + 1))
                continue
            raise
    return b""


def _search_wikimedia(query: str, limit: int = 12) -> list[str]:
    url = (
        "https://commons.wikimedia.org/w/api.php?"
        + urllib.parse.urlencode(
            {
                "action": "query",
                "generator": "search",
                "gsrsearch": query,
                "gsrnamespace": "6",
                "gsrlimit": str(limit),
                "prop": "imageinfo",
                "iiprop": "url|mime",
                "iiurlwidth": "480",
                "format": "json",
            }
        )
    )
    data = json.loads(_http_get_with_retry(url, timeout=15).decode("utf-8"))
    pages = data.get("query", {}).get("pages", {})
    urls = []
    for page in pages.values():
        info = (page.get("imageinfo") or [{}])[0]
        if info.get("mime") in ("image/jpeg", "image/png"):
            img_url = info.get("thumburl") or info.get("url")
            if img_url:
                urls.append(img_url)
    return urls


def _search_inaturalist(query: str, limit: int = 12) -> list[str]:
    """Query iNaturalist observations API for real field tree/forest photos."""
    url = (
        "https://api.inaturalist.org/v1/observations?"
        + urllib.parse.urlencode({"q": query, "photos": "true", "per_page": str(limit), "order_by": "votes"})
    )
    data = json.loads(_http_get_with_retry(url, timeout=15).decode("utf-8"))
    urls = []
    for obs in data.get("results", []):
        for ph in obs.get("photos", [])[:1]:
            u = ph.get("url", "")
            if u:
                urls.append(u.replace("square.", "medium."))
    return urls


def _search_openverse(query: str, limit: int = 12) -> list[str]:
    """Query Openverse open-licensed image index."""
    url = (
        "https://api.openverse.org/v1/images/?"
        + urllib.parse.urlencode({"q": query, "page_size": str(limit)})
    )
    data = json.loads(_http_get_with_retry(url, timeout=15).decode("utf-8"))
    return [r["url"] for r in data.get("results", []) if r.get("url")]


def _search_google_cse(query: str, limit: int = 10) -> list[str]:
    """Optional Google Programmable Search API when GOOGLE_CSE_API_KEY & GOOGLE_CSE_CX are set."""
    api_key = os.environ.get("GOOGLE_CSE_API_KEY", "").strip()
    cx = os.environ.get("GOOGLE_CSE_CX", "").strip()
    if not api_key or not cx:
        return []
    url = (
        "https://www.googleapis.com/customsearch/v1?"
        + urllib.parse.urlencode({
            "q": query,
            "cx": cx,
            "key": api_key,
            "searchType": "image",
            "num": str(min(10, limit)),
            "safe": "active",
        })
    )
    data = json.loads(_http_get_with_retry(url, timeout=15).decode("utf-8"))
    return [item["link"] for item in data.get("items", []) if item.get("link")]


def _search_all_sources(query: str, limit: int = 12) -> list[str]:
    """Gather candidate image URLs from Wikimedia Commons, Openverse, and optional Google CSE."""
    urls = []
    for fn in (_search_wikimedia, _search_openverse, _search_google_cse):
        try:
            urls.extend(fn(query, limit=limit))
        except Exception as exc:
            print(f"[WARN] {fn.__name__} ({query}): {exc}")
    return list(dict.fromkeys(urls))


def fetch_open_images(
    per_class: int = 6,
    golden_per_class: int = 4,
    add_per_class: int = 0,
    max_per_class: int = 200,
) -> int:
    seen = load_seen_hashes()
    added_total = 0

    for cls in CLASSES:
        field_cls_dir = FIELD_DIR / cls
        golden_cls_dir = GOLDEN_DIR / cls
        field_cls_dir.mkdir(parents=True, exist_ok=True)
        golden_cls_dir.mkdir(parents=True, exist_ok=True)

        existing_field = len(list(field_cls_dir.glob("*.jpg")))
        existing_golden = len(list(golden_cls_dir.glob("*.jpg")))
        if existing_field >= max_per_class and existing_golden >= golden_per_class:
            print(f"[INGEST] {cls}: batas maksimal tercapai ({existing_field} train, {existing_golden} golden)")
            continue

        if add_per_class > 0:
            target_add = min(add_per_class, max(0, max_per_class - existing_field) + max(0, golden_per_class - existing_golden))
        else:
            if existing_field >= max(0, per_class - golden_per_class) and existing_golden >= golden_per_class:
                print(f"[INGEST] {cls}: sudah cukup ({existing_field} train, {existing_golden} golden)")
                continue
            target_add = per_class

        if target_add <= 0:
            continue
        need_golden = max(0, golden_per_class - existing_golden)
        added_cls = 0

        for query in CLASS_QUERIES[cls]:
            if added_cls >= target_add:
                break
            time.sleep(0.4)
            urls = _search_all_sources(query, limit=12)

            for img_url in urls:
                if added_cls >= target_add:
                    break
                try:
                    raw = _http_get_with_retry(img_url, timeout=15)
                    if len(raw) < 4000:
                        continue
                    h = md5_bytes(raw)
                    if h in seen:
                        continue

                    target_dir = golden_cls_dir if need_golden > 0 else field_cls_dir
                    out_file = target_dir / f"wiki_{cls}_{h[:10]}.jpg"
                    out_file.write_bytes(raw)
                    with Image.open(out_file) as im:
                        im.verify()
                    with Image.open(out_file) as im2:
                        w_im, h_im = im2.size
                        if w_im < 120 or h_im < 90:
                            out_file.unlink(missing_ok=True)
                            continue

                    seen.add(h)
                    added_cls += 1
                    added_total += 1
                    if need_golden > 0:
                        need_golden -= 1
                    time.sleep(0.35)
                except Exception:
                    continue

        print(f"[INGEST] {cls}: +{added_cls} foto baru")

    save_seen_hashes(seen)
    return added_total


def validate_feedback_metadata() -> dict:
    valid_pairs, invalid_json = 0, 0
    for json_file in FIELD_DIR.rglob("*.json"):
        try:
            meta = json.loads(json_file.read_text(encoding="utf-8"))
            img_name = meta.get("image_filename")
            if img_name and (json_file.parent / img_name).exists():
                valid_pairs += 1
            else:
                invalid_json += 1
        except Exception:
            invalid_json += 1
    return {"valid_feedback_pairs": valid_pairs, "invalid_feedback_json": invalid_json}


def extract_features_224(img_path: Path, flip: bool = False) -> np.ndarray:
    """Extract 224 features (4x4x9 grid + 3x3x6 unsigned HOG + 26 global/sky) matching _extractAngleFeatures224 in web/index.html."""
    w, h = 128, 96
    with Image.open(img_path) as im:
        nw, nh = im.size
        im = im.convert("RGB").resize((w, h), Image.Resampling.BILINEAR)
        if flip:
            im = im.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        arr = np.asarray(im, dtype=np.float32) / 255.0

    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    sat = np.max(arr, axis=2) - np.min(arr, axis=2)
    exg = 2.0 * g - r - b
    warm = r - b

    sky = (((b - r) > (18.0 / 255.0)) & (b > (95.0 / 255.0)) | ((lum > 0.80) & (sat < 0.15))).astype(np.float32)
    grn = (exg > 0.06).astype(np.float32)
    brn = ((r > b + 0.04) & (exg <= 0.06) & (sky == 0) & (lum > 0.10) & (lum < 0.78)).astype(np.float32)

    dx = np.zeros((h, w), dtype=np.float32)
    dy = np.zeros((h, w), dtype=np.float32)
    dx[:, 1:-1] = lum[:, 2:] - lum[:, :-2]
    dy[1:-1, :] = lum[2:, :] - lum[:-2, :]
    mag = np.hypot(dx, dy)
    edge_density = float((mag > 0.14).mean())
    adx = np.abs(dx)
    ady = np.abs(dy)
    g_mag_x = float(adx.mean())
    g_mag_y = float(ady.mean())

    ang = np.arctan2(dy, dx) + np.pi
    ang = np.where(ang >= np.pi, ang - np.pi, ang)
    ang = np.where(ang >= np.pi, 0.0, ang)
    bin_idx = np.clip(np.floor((ang / np.pi) * 6.0).astype(np.int32), 0, 5)

    lap = np.zeros((h, w), dtype=np.float32)
    lap[1:-1, 1:-1] = np.abs(
        4.0 * lum[1:-1, 1:-1] - lum[:-2, 1:-1] - lum[2:, 1:-1] - lum[1:-1, :-2] - lum[1:-1, 2:]
    )
    lap_mean = float(lap.mean())
    lap_std = float(lap.std())

    feats: list[float] = []

    # 1) 4x4 grid x 9 channels = 144
    rh, cw = h // 4, w // 4
    for gyi in range(4):
        y0, y1 = gyi * rh, (gyi + 1) * rh
        for gxi in range(4):
            x0, x1 = gxi * cw, (gxi + 1) * cw
            mdx = float(adx[y0:y1, x0:x1].mean())
            mdy = float(ady[y0:y1, x0:x1].mean())
            feats.extend([
                float(lum[y0:y1, x0:x1].mean()),
                float(lum[y0:y1, x0:x1].std()),
                float(exg[y0:y1, x0:x1].mean()),
                float(sky[y0:y1, x0:x1].mean()),
                float(sat[y0:y1, x0:x1].mean()),
                float(warm[y0:y1, x0:x1].mean()),
                float(brn[y0:y1, x0:x1].mean()),
                float(lap[y0:y1, x0:x1].mean()),
                mdx / (mdx + mdy + 1e-6),
            ])

    # 2) 3x3 grid x 6-bin unsigned HOG = 54
    rh3, cw3 = h // 3, w // 3
    for gyi in range(3):
        y0, y1 = gyi * rh3, (gyi + 1) * rh3
        for gxi in range(3):
            x0, x1 = gxi * cw3, (gxi + 1) * cw3
            b_cell = bin_idx[y0:y1, x0:x1].ravel()
            m_cell = mag[y0:y1, x0:x1].ravel()
            hb = np.bincount(b_cell, weights=m_cell, minlength=6).astype(np.float32)
            hn = float(np.sqrt(np.sum(hb * hb))) + 1e-5
            feats.extend((hb / hn).tolist())

    # 3) 26 global + radial sky + texture features
    orient_ratio = g_mag_x / (g_mag_x + g_mag_y + 1e-6)
    t1, t2 = h // 3, (2 * h) // 3
    stripe_freq = float((np.abs(lum[t1:t2, 1:] - lum[t1:t2, :-1]) > 0.08).mean())

    cm = np.zeros((h, w), dtype=bool)
    cm[h // 4 : (3 * h) // 4, w // 4 : (3 * w) // 4] = True
    c_l, b_l = float(lum[cm].mean()), float(lum[~cm].mean())
    c_g, b_g = float(grn[cm].mean()), float(grn[~cm].mean())
    c_s, b_s = float(sky[cm].mean()), float(sky[~cm].mean())
    c_b, b_b = float(brn[cm].mean()), float(brn[~cm].mean())

    top_s, bot_s = float(sky[:t1].mean()), float(sky[t2:].mean())
    top_g, bot_g = float(grn[:t1].mean()), float(grn[t2:].mean())
    top_l, bot_l = float(lum[:t1].mean()), float(lum[t2:].mean())
    top_b, bot_b = float(brn[:t1].mean()), float(brn[t2:].mean())

    tot_s = float(sky.mean())
    tot_g = float(grn.mean())
    tot_b = float(brn.mean())
    log_aspect = float(np.log(max(0.2, min(5.0, nw / max(1, nh)))))

    yy, xx = np.mgrid[0:h, 0:w]
    ny = (yy - (h - 1) / 2.0) / (h / 2.0)
    nx = (xx - (w - 1) / 2.0) / (w / 2.0)
    rad = np.hypot(nx, ny)
    s_in = float(sky[rad < 0.38].mean())
    s_mid = float(sky[(rad >= 0.38) & (rad < 0.78)].mean())
    s_out = float(sky[rad >= 0.78].mean())

    ang_rad = (np.arctan2(ny, nx) + np.pi) / (2.0 * np.pi)
    sec = np.clip(np.floor(ang_rad * 8).astype(np.int32), 0, 7)
    sec_vals = [float(sky[sec == k].mean()) if np.any(sec == k) else 0.0 for k in range(8)]
    sec_std = float(np.std(sec_vals))
    opp_diff = float(np.mean([abs(sec_vals[k] - sec_vals[k + 4]) for k in range(4)]))
    gap_h = float((sky[:, :-1] != sky[:, 1:]).mean())
    gap_v = float((sky[:-1, :] != sky[1:, :]).mean())
    sky_gap_edges = 0.5 * (gap_h + gap_v)

    feats.extend([
        orient_ratio, stripe_freq, g_mag_x, g_mag_y, edge_density, lap_mean, lap_std,
        c_l - b_l, c_g - b_g, c_s - b_s, c_b - b_b,
        top_s - bot_s, top_g - bot_g, top_l - bot_l, top_b - bot_b,
        tot_s, tot_g, tot_b, log_aspect,
        s_in, s_mid, s_out, s_in - s_out, sec_std, opp_diff, sky_gap_edges,
    ])
    vec = np.asarray(feats, dtype=np.float32)
    assert vec.shape[0] == 224, f"Expected 224 features, got {vec.shape[0]}"
    return vec


class MultiScaleRbfCosineClassifier:
    """PCA + Multi-Scale RBF + Cosine Kernel Ridge matching `_predictRbfScores` in web/index.html."""

    def __init__(self, pca_k: int = 48, g1: float = 0.012, g2: float = 0.04, w_cos: float = 0.20, alpha: float = 1.5, max_anchors: int = 250):
        self.pca_k = pca_k
        self.g1 = g1
        self.g2 = g2
        self.w_cos = w_cos
        self.alpha = alpha
        self.max_anchors = max_anchors
        self.classes_ = np.arange(len(CLASSES))

    def _kernel(self, Z1: np.ndarray, Z2: np.ndarray) -> np.ndarray:
        n1 = np.sum(Z1 * Z1, axis=1, keepdims=True)
        n2 = np.sum(Z2 * Z2, axis=1, keepdims=True).T
        dot = Z1 @ Z2.T
        d2 = np.maximum(0.0, n1 + n2 - 2.0 * dot)
        k_rbf = 0.5 * np.exp(-self.g1 * d2) + 0.5 * np.exp(-self.g2 * d2)
        norm1 = np.sqrt(np.maximum(1e-16, n1))
        norm2 = np.sqrt(np.maximum(1e-16, n2))
        k_cos = dot / (norm1 * norm2 + 1e-8)
        return (1.0 - self.w_cos) * k_rbf + self.w_cos * k_cos

    def fit(self, X_scaled: np.ndarray, y: np.ndarray):
        adaptive_k = 24 if X_scaled.shape[0] < 300 else self.pca_k
        k_eff = min(adaptive_k, X_scaled.shape[0] - 1, X_scaled.shape[1])
        self.pca_ = PCA(n_components=k_eff, random_state=42)
        Z = self.pca_.fit_transform(X_scaled)
        self.pca_k_eff_ = k_eff

        n = len(Z)
        if n <= self.max_anchors:
            anc_idx = np.arange(n)
        else:
            rng = np.random.default_rng(42)
            anc_idx = np.sort(rng.choice(n, size=self.max_anchors, replace=False))
        self.Z_ = Z[anc_idx]

        K_mat = self._kernel(Z, self.Z_)
        # Class-balanced weights so rare classes contribute fairly
        counts = np.bincount(y, minlength=len(CLASSES))
        inv_w = np.where(counts > 0, len(y) / (len(CLASSES) * np.maximum(1, counts)), 0.0)
        sw = inv_w[y]

        Y_oh = np.zeros((n, len(CLASSES)), dtype=np.float64)
        Y_oh[np.arange(n), y] = 1.0

        KW = K_mat * sw[:, None]
        lhs = K_mat.T @ KW + self.alpha * np.eye(len(self.Z_), dtype=np.float64)
        rhs = KW.T @ Y_oh
        self.A_ = np.linalg.solve(lhs, rhs)
        return self

    def predict_scores(self, X_scaled: np.ndarray) -> np.ndarray:
        Z = self.pca_.transform(X_scaled)
        K_test = self._kernel(Z, self.Z_)
        return K_test @ self.A_

    def predict_proba(self, X_scaled: np.ndarray) -> np.ndarray:
        scores = self.predict_scores(X_scaled) * 4.5
        scores = scores - np.max(scores, axis=1, keepdims=True)
        e = np.exp(scores)
        return e / np.sum(e, axis=1, keepdims=True)


def _collect_split(base_dir: Path) -> tuple[list[Path], np.ndarray]:
    paths, labels = [], []
    for idx, cls in enumerate(CLASSES):
        cls_dir = base_dir / cls
        if not cls_dir.exists():
            continue
        for p in sorted(cls_dir.iterdir()):
            if p.suffix.lower() in (".jpg", ".jpeg", ".png"):
                paths.append(p)
                labels.append(idx)
    return paths, np.asarray(labels, dtype=np.int32)


def _build_candidates():
    return [
        ("HOG+RBF-224-Light", True, lambda: MultiScaleRbfCosineClassifier(pca_k=48, g1=0.008, g2=0.025, w_cos=0.25, alpha=2.5)),
        ("HOG+RBF-224-Med", True, lambda: MultiScaleRbfCosineClassifier(pca_k=48, g1=0.012, g2=0.040, w_cos=0.20, alpha=1.5)),
        ("HOG+RBF-224-Sharp", True, lambda: MultiScaleRbfCosineClassifier(pca_k=48, g1=0.018, g2=0.060, w_cos=0.15, alpha=1.0)),
        ("HOG+RBF-224-Cos", True, lambda: MultiScaleRbfCosineClassifier(pca_k=48, g1=0.010, g2=0.035, w_cos=0.35, alpha=3.5)),
        ("LogReg-224", False, lambda: LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
        ("MLP-64x32-224", False, lambda: MLPClassifier(hidden_layer_sizes=(64, 32), alpha=2.0, max_iter=900, random_state=42)),
    ]


def train_and_export() -> dict:
    paths, y = _collect_split(FIELD_DIR)
    if len(paths) < 10:
        print(f"[SKIP] Sampel di {FIELD_DIR} baru {len(paths)} (< 10).")
        return {"status": "insufficient_samples", "train_samples": len(paths)}

    X_orig = np.vstack([extract_features_224(p, flip=False) for p in paths])
    X_flip = np.vstack([extract_features_224(p, flip=True) for p in paths])

    present_classes = np.unique(y)
    counts = np.bincount(y, minlength=len(CLASSES))
    min_per_class = int(counts[counts > 0].min())
    n_splits = max(2, min(5, min_per_class))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

    best_overall = None
    best_rbf = None
    leaderboard = []

    for name, is_rbf, factory in _build_candidates():
        oof_probs = np.zeros((len(paths), len(CLASSES)), dtype=np.float64)
        for tr, va in skf.split(X_orig, y):
            scaler = StandardScaler()
            X_tr_aug = scaler.fit_transform(np.vstack([X_orig[tr], X_flip[tr]]))
            y_tr_aug = np.concatenate([y[tr], y[tr]])
            clf = factory()
            clf.fit(X_tr_aug, y_tr_aug)
            p_orig = clf.predict_proba(scaler.transform(X_orig[va]))
            p_flip = clf.predict_proba(scaler.transform(X_flip[va]))
            oof_probs[np.ix_(va, clf.classes_)] = 0.5 * (p_orig + p_flip)
        preds = oof_probs.argmax(axis=1)
        acc = float(accuracy_score(y, preds))
        leaderboard.append({"model": name, "cv_accuracy_7": round(acc, 4)})
        print(f"[BENCHMARK] {name:20s} -> CV {n_splits}-Fold+TTA: {acc*100:.2f}%")
        if best_overall is None or acc > best_overall[2]:
            best_overall = (name, factory, acc, preds)
        if is_rbf and (best_rbf is None or acc > best_rbf[2]):
            best_rbf = (name, factory, acc, preds)

    # Always export HOG+RBF-224 so web/index.html has 100% arch parity
    export_name, export_factory, export_cv_acc, export_preds = best_rbf
    print(f"\n[BEST OVERALL] {best_overall[0]} ({best_overall[2]*100:.2f}%)")
    print(f"[EXPORTED RBF] {export_name} ({export_cv_acc*100:.2f}% pada {len(present_classes)}/7 kelas, {len(paths)} foto)")
    print(
        classification_report(
            y,
            export_preds,
            labels=present_classes.tolist(),
            target_names=[CLASSES[i] for i in present_classes],
            digits=3,
            zero_division=0,
        )
    )

    scaler_full = StandardScaler()
    X_full = scaler_full.fit_transform(np.vstack([X_orig, X_flip]))
    y_full = np.concatenate([y, y])
    clf_full = export_factory()
    clf_full.fit(X_full, y_full)

    golden_paths, golden_y = _collect_split(GOLDEN_DIR)
    golden_acc = None
    if len(golden_paths) >= 2:
        Xg_orig = scaler_full.transform(np.vstack([extract_features_224(p, flip=False) for p in golden_paths]))
        Xg_flip = scaler_full.transform(np.vstack([extract_features_224(p, flip=True) for p in golden_paths]))
        pg = 0.5 * (clf_full.predict_proba(Xg_orig) + clf_full.predict_proba(Xg_flip))
        golden_acc = float(accuracy_score(golden_y, pg.argmax(axis=1)))
        print(f"[GOLDEN EVAL] Akurasi golden_eval_set ({len(golden_paths)} foto): {golden_acc*100:.2f}%")

    prev_golden, prev_n_cls, prev_arch = 0.0, 0, ""
    if METRICS_FILE.exists():
        try:
            prev_m = json.loads(METRICS_FILE.read_text(encoding="utf-8"))
            prev_golden = float(prev_m.get("golden_accuracy_7") or 0.0)
            prev_n_cls = len(prev_m.get("active_classes") or [])
            prev_arch = str(prev_m.get("arch") or "")
        except Exception:
            prev_golden, prev_n_cls, prev_arch = 0.0, 0, ""

    sd_safe = np.where(scaler_full.scale_ < 1e-6, 1.0, scaler_full.scale_)
    exported_model = {
        "arch": "hog_rbf224_tta",
        "model_name": export_name,
        "classes": CLASSES,
        "labels_id": LABELS_ID,
        "cv_accuracy_7": round(export_cv_acc, 4),
        "golden_accuracy_7": round(golden_acc, 4) if golden_acc is not None else None,
        "train_samples": int(len(paths)),
        "n_features": 224,
        "pca_k": int(clf_full.pca_k_eff_),
        "g1": float(clf_full.g1),
        "g2": float(clf_full.g2),
        "w_cos": float(clf_full.w_cos),
        "mu": [round(float(v), 5) for v in scaler_full.mean_],
        "sd": [round(float(v), 5) for v in sd_safe],
        "P": [[round(float(v), 5) for v in row] for row in clf_full.pca_.components_.T],
        "Z": [[round(float(v), 4) for v in row] for row in clf_full.Z_],
        "A": [[round(float(v), 5) for v in row] for row in clf_full.A_],
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }

    same_cls_count = prev_n_cls == len(present_classes)
    same_arch = prev_arch == "hog_rbf224_tta"
    if golden_acc is not None and WEB_MODEL_FILE.exists() and same_cls_count and same_arch and golden_acc < prev_golden:
        print(f"[HOLD] Golden accuracy turun ({golden_acc:.4f} < {prev_golden:.4f}), model web tidak ditimpa.")
    else:
        WEB_MODEL_FILE.write_text(json.dumps(exported_model, indent=2), encoding="utf-8")
        print(f"[OK] Model web hog_rbf224_tta diekspor ({export_name}): {WEB_MODEL_FILE}")

    metrics = {
        "updated_at": exported_model["updated_at"],
        "arch": "hog_rbf224_tta",
        "best_model": export_name,
        "best_overall_model": best_overall[0],
        "leaderboard": leaderboard,
        "train_samples": int(len(paths)),
        "golden_samples": int(len(golden_paths)),
        "n_folds": n_splits,
        "cv_accuracy_7": round(export_cv_acc, 4),
        "golden_accuracy_7": round(golden_acc, 4) if golden_acc is not None else None,
        "active_classes": [CLASSES[i] for i in present_classes],
    }
    METRICS_FILE.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="WanaScan continuous ingest & HOG+RBF-224 training pipeline")
    parser.add_argument("--per-class", type=int, default=6, help="Target awal foto per kelas")
    parser.add_argument("--add-per-class", type=int, default=0, help="Tambahan foto baru per kelas tiap run harian")
    parser.add_argument("--max-per-class", type=int, default=200, help="Batas maksimal foto latih per kelas")
    parser.add_argument("--golden-per-class", type=int, default=4, help="Minimal foto golden_eval_set per kelas")
    parser.add_argument("--skip-ingest", action="store_true", help="Lewati unduh foto baru")
    args = parser.parse_args()

    if not args.skip_ingest:
        added = fetch_open_images(
            per_class=args.per_class,
            golden_per_class=args.golden_per_class,
            add_per_class=args.add_per_class,
            max_per_class=args.max_per_class,
        )
        print(f"[INGEST] Total foto baru: {added}")

    fb = validate_feedback_metadata()
    print(f"[FEEDBACK] Pasangan feedback valid: {fb['valid_feedback_pairs']}, invalid: {fb['invalid_feedback_json']}")
    train_and_export()


if __name__ == "__main__":
    main()
