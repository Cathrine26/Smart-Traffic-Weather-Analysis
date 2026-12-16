# 🚦 Cek Kondisi Lalu Lintas & Cuaca Jalan

Aplikasi web berbasis **Streamlit** untuk mendeteksi kendaraan, mengenali kondisi cuaca (Hujan / Tidak Hujan), dan menghitung tingkat kepadatan lalu lintas secara otomatis dari foto jalan raya / CCTV.

## Struktur Folder
- `app.py` — Aplikasi utama Streamlit
- `code/` — Modul deteksi kendaraan, klasifikasi cuaca, dan analisis kepadatan ROI
- `weights/` — Bobot model terlatih (`copypaste_best.pt`, `yolo11n.pt`, `best_weather_model.keras`)
- `requirements.txt` & `packages.txt` — Dependensi Python & sistem (siap untuk Streamlit Community Cloud)
- `.streamlit/config.toml` — Konfigurasi server Streamlit

## Cara Menjalankan di Komputer Lokal
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Cara Deploy ke Streamlit Community Cloud
1. Upload seluruh isi folder ini ke repository GitHub Anda.
2. Buka [share.streamlit.io](https://share.streamlit.io/) dan hubungkan repository GitHub tersebut.
3. Pilih **Main file path**: `app.py`, lalu klik **Deploy**.
