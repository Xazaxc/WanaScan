# WanaScan — Inventarisasi Hutan Digital (PKM-KC Kehutanan UGM)

Arsitektur bersih berbasis **lokal + GitHub Actions** (tanpa ketergantungan Google Colab / `tensorflowjs`):

## Struktur Proyek
- `web/index.html` — Web app Apple HIG Liquid Glass + Dark Mode, deteksi kontur batang & tajuk, DBH 3D + taper 1,3 m, ROI tag kode, Sensor Fusion Giroskop, klasifikasi sudut 7-kelas + TTA, dan tombol opt-in **Koreksi Sudut & Simpan ke Paket Latih**.
- `web/wanascan_local_model.json` — Bobot model terlatih terbaru yang otomatis dimuat oleh `web/index.html`.
- `ml/train_pipeline.py` — Pipeline *continuous learning* (`numpy`, `pillow`, `scikit-learn`): auto-ingest foto terbuka Wikimedia Commons (deduplikasi MD5), validasi feedback lapangan, 5-fold Stratified CV + Horizontal-Flip TTA, Quality Gate `golden_eval_set/`, dan ekspor ke `web/wanascan_local_model.json`.
- `.github/workflows/wanascan_continuous_train.yml` — Otomatisasi training mingguan & setiap ada push foto feedback baru.
- `run_local.py` — Server lokal `http://localhost:8000/` dengan header CORS.

## Cara Menjalankan Lokal
```powershell
pip install -r ml/requirements.txt
python ml/train_pipeline.py
python run_local.py
```
Buka `http://localhost:8000/` di browser.
