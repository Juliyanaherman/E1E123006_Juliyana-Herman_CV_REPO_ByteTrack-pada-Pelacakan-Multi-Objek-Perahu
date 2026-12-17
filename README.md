# BOAT TRACKING – Streamlit
YOLO11m + ByteTrack (Kalman + Hungarian). Tracker dari notebook penelitian (`core/bytetrack_core.py`).

Lokal: `pip install -r requirements.txt && streamlit run streamlit_app.py`

Deploy (Streamlit Community Cloud): push folder ini ke GitHub → New app → main file `streamlit_app.py`
(Python 3.11). `packages.txt` memasang ffmpeg untuk video yang bisa diputar browser.
Opsional: foto hero di `assets/hero.jpg`.

Catatan: Cloud hanya CPU & memori ±1 GB → pakai video pendek / imgsz 480; riwayat hanya selama sesi;
HOTA tidak dihitung; metrik hanya bila GT diunggah.
