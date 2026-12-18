"""
WanaScan PKM-KC — Continuous Data Ingest & Angle Model Training Pipeline
========================================================================
Berjalan mandiri di lokal maupun GitHub Actions (tanpa Google Colab / TF.js):
1. Auto-ingest foto pohon berlisensi terbuka dari Wikimedia Commons API
   dengan deduplikasi MD5 (`datasets/seen_md5.json`) & retry HTTP 429.
2. Memvalidasi & menggabungkan paket feedback lapangan (`.jpg` + `.json`)
   dari `datasets/wanagama_field_photos/<kelas>/`.
3. Mengekstrak 42 fitur morfologi-spasial + simetri langit radial (identik
   dengan `web/index.html` untuk paritas 100% antara training dan browser).
4. Validasi silang Stratified K-Fold + Horizontal-Flip TTA + Quality Gate
   terhadap `datasets/golden_eval_set/`.
5. Ekspor bobot model langsung ke `web/wanascan_local_model.json` dan metrik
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

USER_AGENT = "WanaScan-PKM-KC/1.0 (UGM Forestry Research Prototype)"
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
    "trunk_bark": ["tree bark texture", "tree trunk close up"],
    "canopy_upward": ["forest canopy looking up", "tree canopy sky"],
    "roots_base": ["tree roots forest", "buttress roots"],
    "forest_stand": ["forest trees stand", "pine forest"],
    "full_tree": ["solitary tree", "oak tree field"],
    "aerial_top_down": ["forest aerial view", "aerial forest"],
    "branches_foliage": ["tree branches leaves", "foliage leaves"],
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
    """Gather candidate image URLs from Wikimedia, iNaturalist, Openverse, and optional Google CSE."""
    urls = []
    for fn in (_search_inaturalist, _search_openverse, _search_wikimedia, _search_google_cse):
        try:
            urls.extend(fn(query, limit=limit))
        except Exception as exc:
            print(f"[WARN] {fn.__name__} ({query}): {exc}")
    # Deduplicate URLs preserving order
    return list(dict.fromkeys(urls))


def fetch_wikimedia_images(
    per_class: int = 6,
    golden_per_class: int = 2,
    add_per_class: int = 0,
    max_per_class: int = 150,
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
            time.sleep(0.5)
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

                    seen.add(h)
                    added_cls += 1
                    added_total += 1
                    if need_golden > 0:
                        need_golden -= 1
                    time.sleep(0.45)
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


def extract_features_42(img_path: Path, flip: bool = False) -> np.ndarray:
    """Extract 42 morphology/sky features matching classifyPhotoAngleML in web/index.html."""
    w, h = 128, 96
    with Image.open(img_path) as im:
        nw, nh = im.size
        im = im.convert("RGB").resize((w, h), Image.Resampling.BILINEAR)
        if flip:
            im = im.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        arr = np.asarray(im, dtype=np.float32)

    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    lum = (0.299 * r + 0.587 * g + 0.114 * b) / 255.0
    sat = (np.max(arr, axis=2) - np.min(arr, axis=2)) / 255.0
    exg = (2.0 * g - r - b) / 255.0
    warm = (r - b) / 255.0
    sky = (((b - r) > 18.0) & (b > 95.0) | ((lum > 0.80) & (sat < 0.15))).astype(np.float32)
    grn = (exg > 0.06).astype(np.float32)

    gx = np.abs(lum[:, 2:] - lum[:, :-2])
    gy = np.abs(lum[2:, :] - lum[:-2, :])
    gx_row = gx.mean(axis=1)
    gy_row = np.zeros(h, dtype=np.float32)
    gy_row[:-2] = gy.mean(axis=1)
    g_mag_x = float(gx.mean())
    g_mag_y = float(gy.mean())
    orient_ratio = g_mag_x / (g_mag_x + g_mag_y + 1e-6)

    t1, t2 = h // 3, (2 * h) // 3
    stripe_freq = float((np.abs(lum[t1:t2, 1:] - lum[t1:t2, :-1]) > 0.08).mean())

    feats = []
    z_sky, z_grn, z_lum = [], [], []
    for y0, y1 in ((0, t1), (t1, t2), (t2, h)):
        avg_l = float(lum[y0:y1].mean())
        avg_s = float(sky[y0:y1].mean())
        z_lum.append(avg_l)
        z_sky.append(avg_s)
        z_grn.append(float(grn[y0:y1].mean()))
        zgx = float(gx_row[y0:y1].mean())
        zgy = float(gy_row[y0:y1].mean())
        feats.extend([
            avg_l,
            float(lum[y0:y1].std()),
            float(exg[y0:y1].mean()),
            avg_s,
            float(sat[y0:y1].mean()),
            float(warm[y0:y1].mean()),
            zgx / (zgx + zgy + 1e-6),
        ])

    cm = np.zeros((h, w), dtype=bool)
    cm[h // 4 : (3 * h) // 4, w // 4 : (3 * w) // 4] = True
    c_l, b_l = float(lum[cm].mean()), float(lum[~cm].mean())
    c_g, b_g = float(grn[cm].mean()), float(grn[~cm].mean())
    c_s, b_s = float(sky[cm].mean()), float(sky[~cm].mean())
    tot_s = float(sky.mean())
    tot_g = float(grn.mean())
    tot_w = float(((sky == 0) & (grn == 0)).mean())

    yy, xx = np.mgrid[0:h, 0:w]
    ny = (yy - (h - 1) / 2.0) / (h / 2.0)
    nx = (xx - (w - 1) / 2.0) / (w / 2.0)
    rad = np.hypot(nx, ny)
    s_in = float(sky[rad < 0.38].mean())
    s_mid = float(sky[(rad >= 0.38) & (rad < 0.78)].mean())
    s_out = float(sky[rad >= 0.78].mean())

    ang = (np.arctan2(ny, nx) + np.pi) / (2.0 * np.pi)
    sec = np.clip(np.floor(ang * 8).astype(np.int32), 0, 7)
    sec_vals = [float(sky[sec == k].mean()) if np.any(sec == k) else 0.0 for k in range(8)]
    sec_std = float(np.std(sec_vals))
    opp_diff = float(np.mean([abs(sec_vals[k] - sec_vals[k + 4]) for k in range(4)]))
    gap_h = float((sky[:, :-1] != sky[:, 1:]).mean())
    gap_v = float((sky[:-1, :] != sky[1:, :]).mean())
    sky_gap_edges = 0.5 * (gap_h + gap_v)

    aspect = nw / max(1, nh)
    feats.extend([
        orient_ratio, stripe_freq, g_mag_x, g_mag_y,
        c_l - b_l, c_g - b_g, c_s - b_s,
        z_sky[0] - z_sky[2], z_grn[0] - z_grn[2], z_lum[0] - z_lum[2],
        tot_s, tot_g, tot_w,
        float(np.log(max(0.2, min(5.0, aspect)))),
        s_in, s_mid, s_out, s_in - s_out, sec_std, opp_diff, sky_gap_edges,
    ])
    vec = np.asarray(feats, dtype=np.float32)
    assert vec.shape[0] == 42, f"Expected 42 features, got {vec.shape[0]}"
    return vec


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
        ("LogReg-Strong", lambda: LogisticRegression(C=0.2, max_iter=1000, class_weight="balanced", random_state=42)),
        ("LogReg-Med", lambda: LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced", random_state=42)),
        ("MLP-32", lambda: MLPClassifier(hidden_layer_sizes=(32,), alpha=1.5, max_iter=900, random_state=42)),
        ("MLP-64x32", lambda: MLPClassifier(hidden_layer_sizes=(64, 32), alpha=2.0, max_iter=900, random_state=42)),
    ]


def _export_clf_weights(clf_full, present_classes: np.ndarray) -> dict:
    """Serialize LogisticRegression or MLPClassifier weights aligned to all 7 CLASSES."""
    n_classes = len(CLASSES)
    if isinstance(clf_full, MLPClassifier):
        layers = []
        coefs = clf_full.coefs_
        intercepts = clf_full.intercepts_
        for idx, (W, b) in enumerate(zip(coefs, intercepts)):
            is_last = idx == len(coefs) - 1
            if not is_last:
                layers.append({
                    "act": "relu",
                    "W": [[round(float(v), 4) for v in row] for row in W],
                    "b": [round(float(v), 4) for v in b],
                })
            else:
                W_out = np.zeros((W.shape[0], n_classes), dtype=np.float64)
                b_out = np.full(n_classes, -5.0, dtype=np.float64)
                for col_i, cls_id in enumerate(clf_full.classes_):
                    W_out[:, cls_id] = W[:, col_i]
                    b_out[cls_id] = b[col_i]
                layers.append({
                    "act": "linear",
                    "W": [[round(float(v), 4) for v in row] for row in W_out],
                    "b": [round(float(v), 4) for v in b_out],
                })
        return {"arch": "mlp_42_tta", "layers": layers}

    W_full = np.zeros((42, n_classes), dtype=np.float64)
    b_full = np.full(n_classes, -5.0, dtype=np.float64)
    if len(clf_full.classes_) == 2:
        c0, c1 = clf_full.classes_
        W_full[:, c1] = clf_full.coef_[0]
        W_full[:, c0] = -clf_full.coef_[0]
        b_full[c1] = clf_full.intercept_[0]
        b_full[c0] = -clf_full.intercept_[0]
    else:
        for idx_c, cls_id in enumerate(clf_full.classes_):
            W_full[:, cls_id] = clf_full.coef_[idx_c]
            b_full[cls_id] = clf_full.intercept_[idx_c]
    return {
        "arch": "linear_42_tta",
        "W": [[round(float(v), 4) for v in row] for row in W_full],
        "b": [round(float(v), 4) for v in b_full],
    }


def train_and_export() -> dict:
    paths, y = _collect_split(FIELD_DIR)
    if len(paths) < 10:
        print(f"[SKIP] Sampel di {FIELD_DIR} baru {len(paths)} (< 10).")
        return {"status": "insufficient_samples", "train_samples": len(paths)}

    X_orig = np.vstack([extract_features_42(p, flip=False) for p in paths])
    X_flip = np.vstack([extract_features_42(p, flip=True) for p in paths])

    present_classes = np.unique(y)
    counts = np.bincount(y, minlength=len(CLASSES))
    min_per_class = int(counts[counts > 0].min())
    n_splits = max(2, min(5, min_per_class))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

    best_name, best_factory, best_cv_acc, best_preds = None, None, -1.0, None
    leaderboard = []
    for name, factory in _build_candidates():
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
        print(f"[BENCHMARK] {name:14s} -> CV {n_splits}-Fold+TTA: {acc*100:.2f}%")
        if acc > best_cv_acc:
            best_name, best_factory, best_cv_acc, best_preds = name, factory, acc, preds

    print(f"\n[WINNER] {best_name} ({best_cv_acc*100:.2f}% pada {len(present_classes)}/7 kelas, {len(paths)} foto)")
    print(
        classification_report(
            y,
            best_preds,
            labels=present_classes.tolist(),
            target_names=[CLASSES[i] for i in present_classes],
            digits=3,
            zero_division=0,
        )
    )

    # Full fit with winning model + Quality Gate
    scaler_full = StandardScaler()
    X_full = scaler_full.fit_transform(np.vstack([X_orig, X_flip]))
    y_full = np.concatenate([y, y])
    clf_full = best_factory()
    clf_full.fit(X_full, y_full)

    golden_paths, golden_y = _collect_split(GOLDEN_DIR)
    golden_acc = None
    if len(golden_paths) >= 2:
        Xg_orig = scaler_full.transform(np.vstack([extract_features_42(p, flip=False) for p in golden_paths]))
        Xg_flip = scaler_full.transform(np.vstack([extract_features_42(p, flip=True) for p in golden_paths]))
        pg = np.zeros((len(golden_paths), len(CLASSES)), dtype=np.float64)
        pg[:, clf_full.classes_] = 0.5 * (clf_full.predict_proba(Xg_orig) + clf_full.predict_proba(Xg_flip))
        golden_acc = float(accuracy_score(golden_y, pg.argmax(axis=1)))
        print(f"[GOLDEN EVAL] Akurasi golden_eval_set ({len(golden_paths)} foto): {golden_acc*100:.2f}%")

    prev_golden, prev_n_cls = 0.0, 0
    if METRICS_FILE.exists():
        try:
            prev_m = json.loads(METRICS_FILE.read_text(encoding="utf-8"))
            prev_golden = float(prev_m.get("golden_accuracy_7") or 0.0)
            prev_n_cls = len(prev_m.get("active_classes") or [])
        except Exception:
            prev_golden, prev_n_cls = 0.0, 0

    sd_safe = np.where(scaler_full.scale_ < 1e-6, 1.0, scaler_full.scale_)
    exported_model = {
        "model_name": best_name,
        "classes": CLASSES,
        "labels_id": LABELS_ID,
        "cv_accuracy_7": round(best_cv_acc, 4),
        "golden_accuracy_7": round(golden_acc, 4) if golden_acc is not None else None,
        "train_samples": int(len(paths)),
        "n_features": 42,
        "mu": [round(float(v), 5) for v in scaler_full.mean_],
        "sd": [round(float(v), 5) for v in sd_safe],
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    exported_model.update(_export_clf_weights(clf_full, present_classes))

    same_cls_count = prev_n_cls == len(present_classes)
    if golden_acc is not None and WEB_MODEL_FILE.exists() and same_cls_count and golden_acc < prev_golden:
        print(f"[HOLD] Golden accuracy turun ({golden_acc:.4f} < {prev_golden:.4f}), model web tidak ditimpa.")
    else:
        WEB_MODEL_FILE.write_text(json.dumps(exported_model, indent=2), encoding="utf-8")
        print(f"[OK] Model web diekspor ({best_name}): {WEB_MODEL_FILE}")

    metrics = {
        "updated_at": exported_model["updated_at"],
        "best_model": best_name,
        "leaderboard": leaderboard,
        "train_samples": int(len(paths)),
        "golden_samples": int(len(golden_paths)),
        "n_folds": n_splits,
        "cv_accuracy_7": round(best_cv_acc, 4),
        "golden_accuracy_7": round(golden_acc, 4) if golden_acc is not None else None,
        "active_classes": [CLASSES[i] for i in present_classes],
    }
    METRICS_FILE.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="WanaScan continuous ingest & training pipeline")
    parser.add_argument("--per-class", type=int, default=6, help="Target awal foto per kelas")
    parser.add_argument("--add-per-class", type=int, default=0, help="Tambahan foto baru per kelas tiap run harian")
    parser.add_argument("--max-per-class", type=int, default=150, help="Batas maksimal foto latih per kelas")
    parser.add_argument("--golden-per-class", type=int, default=2, help="Minimal foto golden_eval_set per kelas")
    parser.add_argument("--skip-ingest", action="store_true", help="Lewati unduh Wikimedia")
    args = parser.parse_args()

    if not args.skip_ingest:
        added = fetch_wikimedia_images(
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
