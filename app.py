# -*- coding: utf-8 -*-
"""Aplikasi Dashboard Streamlit — Cek Kondisi Lalu Lintas & Cuaca Jalan

Dirancang sederhana untuk pengguna umum:
- Cukup pilih contoh foto atau unggah foto jalan raya sendiri, lalu pilih 1 arah atau 2 arah.
- Seluruh proses deteksi kendaraan, cuaca, dan tingkat kepadatan berjalan otomatis di latar belakang
  tanpa menampilkan nama model AI atau parameter teknis yang membingungkan.
- Angka teknis untuk kebutuhan laporan/skripsi (SMP, Kapasitas, Kepadatan, LOS) tetap tersedia
  di dalam panel lipat "Detail Teknis (Untuk Laporan)".
"""

import importlib
import io
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import streamlit as st
from streamlit.runtime.scriptrunner import get_script_run_ctx

# Jika dijalankan via `python app.py` (mis. klik tombol ▶ Run di editor),
# otomatis alihkan ke server `streamlit run app.py` agar tidak muncul error bare mode.
if __name__ == "__main__" and get_script_run_ctx(suppress_warning=True) is None:
    if os.environ.get("_STREAMLIT_AUTOLAUNCHED") != "1":
        _env = os.environ.copy()
        _env["_STREAMLIT_AUTOLAUNCHED"] = "1"
        _app_path = Path(__file__).resolve()
        sys.exit(
            subprocess.call(
                [
                    sys.executable,
                    "-m",
                    "streamlit",
                    "run",
                    str(_app_path),
                    "--server.fileWatcherType=poll",
                    *sys.argv[1:],
                ],
                cwd=str(_app_path.parent),
                env=_env,
            )
        )

import cv2
import numpy as np
import pandas as pd
from PIL import Image

# ── Pastikan direktori modul terdaftar di sys.path ─────────────────────────
BUNDLE_DIR = Path(__file__).resolve().parent
CODE_DIR = BUNDLE_DIR / "code"
WORKSPACE_DIR = BUNDLE_DIR.parent

for p in (str(BUNDLE_DIR), str(CODE_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)


def _load_traffic_congestion_safely():
    """Muat modul traffic_congestion dengan retry singkat untuk menghindari lock sementara Windows."""
    last_err: Optional[PermissionError] = None
    for _ in range(6):
        try:
            import traffic_congestion as _tc  # noqa: E402
            if getattr(_tc, "_CALIB_VERSION", 0) < 6:
                _tc = importlib.reload(_tc)
            return _tc
        except PermissionError as err:
            last_err = err
            time.sleep(0.15)
    if last_err is not None:
        raise last_err
    raise RuntimeError("Gagal memuat modul traffic_congestion.")


traffic_congestion = _load_traffic_congestion_safely()

import yolo_detector as _yd  # noqa: E402
if not hasattr(_yd, "_is_duplicate_box"):
    _yd = importlib.reload(_yd)

from yolo_detector import YOLOVehicleDetector, get_available_weights  # noqa: E402
from traffic_congestion import (  # noqa: E402
    RoadConfig,
    TrafficAnalyzer,
    build_dual_carriageway_rois,
    build_single_road_roi,
    draw_traffic_overlay,
    get_detection_anchor,
    point_in_polygon,
)
from klasifikasi_cuaca_2 import (  # noqa: E402
    WeatherClassifier,
    crop_black_borders,
    extract_video_key,
    find_weather_model_path,
)

# ── Konfigurasi Halaman Streamlit ──────────────────────────────────────────
st.set_page_config(
    page_title="Cek Kondisi Lalu Lintas & Cuaca Jalan",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Pemetaan Label & Warna Status Lalu Lintas ──────────────────────────────
STATUS_META: Dict[str, Dict[str, str]] = {
    "Free Flow": {
        "id": "Lancar",
        "en_id": "Lancar (Free Flow)",
        "icon": "🟢",
        "los": "LOS A–B (< 40%)",
        "color": "#10b981",
        "bg": "rgba(16, 185, 129, 0.14)",
        "border": "rgba(16, 185, 129, 0.40)",
    },
    "Moderate": {
        "id": "Ramai Lancar",
        "en_id": "Ramai Lancar (Moderate)",
        "icon": "🟡",
        "los": "LOS C (40% – 65%)",
        "color": "#eab308",
        "bg": "rgba(234, 179, 8, 0.14)",
        "border": "rgba(234, 179, 8, 0.40)",
    },
    "Heavy": {
        "id": "Padat",
        "en_id": "Padat (Heavy)",
        "icon": "🟠",
        "los": "LOS D–E (65% – 85%)",
        "color": "#f97316",
        "bg": "rgba(249, 115, 22, 0.14)",
        "border": "rgba(249, 115, 22, 0.40)",
    },
    "Congested": {
        "id": "Macet",
        "en_id": "Macet (Congested)",
        "icon": "🔴",
        "los": "LOS F (≥ 85%)",
        "color": "#ef4444",
        "bg": "rgba(239, 68, 68, 0.14)",
        "border": "rgba(239, 68, 68, 0.40)",
    },
}

# ── CSS Bersih & Ramah Pengguna ────────────────────────────────────────────
st.markdown(
    """
    <style>
    .block-container,
    [data-testid="stMainBlockContainer"] {
        padding-top: 3.75rem;
        padding-bottom: 2rem;
    }
    .metric-card {
        border: 1px solid rgba(128, 128, 128, 0.24);
        border-radius: 12px;
        padding: 14px 16px;
        background: rgba(128, 128, 128, 0.04);
        min-height: 108px;
        height: 100%;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
    }
    .tech-grid {
        display: grid;
        grid-template-columns: repeat(3, minmax(0, 1fr));
        gap: 10px;
        margin-bottom: 14px;
    }
    .tech-card {
        border: 1px solid rgba(128, 128, 128, 0.22);
        border-radius: 10px;
        padding: 12px 14px;
        background: rgba(128, 128, 128, 0.04);
    }
    .tech-label {
        font-size: 0.76rem;
        opacity: 0.75;
        margin-bottom: 4px;
    }
    .tech-value {
        font-size: 1.28rem;
        font-weight: 700;
        line-height: 1.25;
    }
    .tech-sub {
        font-size: 0.72rem;
        opacity: 0.68;
        margin-top: 3px;
    }
    .metric-label {
        font-size: 0.80rem;
        opacity: 0.75;
        margin-bottom: 4px;
        font-weight: 500;
    }
    .metric-value {
        font-size: 1.50rem;
        font-weight: 700;
        line-height: 1.2;
    }
    .metric-sub {
        font-size: 0.76rem;
        opacity: 0.70;
        margin-top: 6px;
    }
    .panel-card {
        border: 1px solid rgba(128, 128, 128, 0.24);
        border-radius: 12px;
        padding: 16px;
        background: rgba(128, 128, 128, 0.04);
        margin-bottom: 12px;
    }
    .ruas-banner {
        border-radius: 12px;
        padding: 12px 16px;
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 10px;
    }
    .cls-box {
        border: 1px solid rgba(128, 128, 128, 0.20);
        border-radius: 10px;
        padding: 9px 12px;
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 8px;
        font-size: 0.90rem;
    }
    .progress-track {
        width: 100%;
        height: 7px;
        background: rgba(128, 128, 128, 0.20);
        border-radius: 999px;
        overflow: hidden;
        margin-top: 8px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ── Caching Model & Sampel Test Set ────────────────────────────────────────
@st.cache_resource(show_spinner="Menyiapkan sistem analisis gambar...")
def load_yolo_detector(weight_path_str: str, _fusion_ver: str = "coco_recall_v4") -> YOLOVehicleDetector:
    return YOLOVehicleDetector(weight_path_str, enable_recall_fusion=True)


@st.cache_resource(show_spinner="Menyiapkan pendeteksi cuaca...")
def load_weather_classifier(model_path_str: Optional[str]) -> WeatherClassifier:
    return WeatherClassifier(model_path=model_path_str)


@st.cache_data(show_spinner=False)
def discover_test_samples() -> List[Dict[str, str]]:
    """Menyediakan daftar contoh foto jalan dengan label ramah pengguna."""
    test_dir = WORKSPACE_DIR / "split_dataset" / "test" / "images"
    if not test_dir.exists():
        return []

    label_lookup: Dict[str, str] = {}
    manual_csv = BUNDLE_DIR / "runs_artifacts" / "weather_mobilenetv2" / "manual_weather_labels.csv"
    if manual_csv.exists():
        try:
            df_lbl = pd.read_csv(manual_csv)
            sub = df_lbl[df_lbl["split"] == "test"]
            label_lookup = dict(zip(sub["filename"], sub["label"]))
        except Exception:
            pass

    exts = {".jpg", ".jpeg", ".png"}
    grouped: Dict[str, List[Path]] = {}
    for p in sorted(test_dir.iterdir()):
        if p.is_file() and p.suffix.lower() in exts:
            vkey = extract_video_key(p.name)
            grouped.setdefault(vkey, []).append(p)

    sorted_groups = sorted(grouped.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    samples: List[Dict[str, str]] = []
    for idx, (_vkey, files) in enumerate(sorted_groups[:20], start=1):
        rep = files[len(files) // 2]
        gt_weather = label_lookup.get(rep.name, "")
        w_tag = "🌧️ Kondisi Hujan" if gt_weather == "Rain" else ("☀️ Kondisi Cerah" if gt_weather == "No Rain" else "Foto Jalan")
        samples.append({
            "display": f"Contoh Foto {idx:02d} — {w_tag}",
            "path": str(rep),
            "filename": rep.name,
        })
    return samples


@st.cache_data(show_spinner=False)
def run_cached_models(
    image_bytes: bytes,
    yolo_weight_path: str,
    weather_weight_path: Optional[str],
    conf_thresh: float,
    iou_thresh: float,
    auto_crop: bool,
    _fusion_ver: str = "coco_recall_v4",
) -> Tuple[np.ndarray, Dict, Dict]:
    """Menjalankan pendeteksian kendaraan & cuaca di latar belakang."""
    pil_raw = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    pil_proc = crop_black_borders(pil_raw) if auto_crop else pil_raw

    detector = load_yolo_detector(yolo_weight_path)
    yolo_out = detector.detect(pil_proc, conf=conf_thresh, iou=iou_thresh)

    weather_clf = load_weather_classifier(weather_weight_path)
    weather_out = weather_clf.predict(pil_proc)

    return yolo_out["image_bgr"], yolo_out, weather_out


def draw_anchor_points(
    canvas_bgr: np.ndarray,
    detections: List[Dict],
    road_configs: List[RoadConfig],
    show_outside: bool,
) -> np.ndarray:
    """Menambahkan titik tumpu roda kendaraan pada gambar hasil analisis."""
    out = canvas_bgr.copy()
    h, w = out.shape[:2]
    anchor_mode = road_configs[0].roi_anchor if road_configs else "bottom_center"

    for det in detections:
        px, py = get_detection_anchor(det, anchor=anchor_mode)
        in_any_roi = False
        for cfg in road_configs:
            if cfg.roi_polygon is None or len(cfg.roi_polygon) < 3:
                in_any_roi = True
                break
            if point_in_polygon(px, py, cfg.roi_polygon):
                in_any_roi = True
                break

        if not in_any_roi and not show_outside:
            continue

        cx_px, cy_px = int(px * w), int(py * h)
        dot_color = (0, 230, 255) if in_any_roi else (80, 80, 235)
        cv2.circle(out, (cx_px, cy_px), 4, dot_color, -1, lineType=cv2.LINE_AA)
        cv2.circle(out, (cx_px, cy_px), 5, (15, 15, 15), 1, lineType=cv2.LINE_AA)
    return out


def summarize_dominant_factor(
    status_en: str,
    agg_counts: Dict[str, int],
    is_rain: bool,
) -> str:
    """Menghasilkan kesimpulan singkat penyebab kondisi jalan dalam bahasa sehari-hari."""
    total = sum(agg_counts.values())
    if total == 0:
        return "Belum ada kendaraan yang terdeteksi di dalam jalur jalan."

    heavy_veh = agg_counts.get("Bus", 0) + agg_counts.get("Truck", 0)
    cars = agg_counts.get("Car", 0)
    motos = agg_counts.get("Motorcycle", 0)

    if status_en == "Free Flow":
        if is_rain:
            return "Arus jalan masih lengang, meski kondisi hujan perlu kewaspadaan berkendara."
        return "Ruang jalan masih luas dan arus kendaraan berjalan lancar."

    factors: List[str] = []
    if heavy_veh >= 2 or (heavy_veh >= 1 and heavy_veh * 2 >= total):
        factors.append("keberadaan kendaraan besar (Bus/Truk) yang memakan ruang jalan")
    if cars >= max(motos, heavy_veh) and cars >= 3:
        factors.append("tingginya volume mobil di jalur pengamatan")
    elif motos > cars and motos >= 3:
        factors.append("padatnya arus sepeda motor")
    if is_rain:
        factors.append("cuaca hujan yang memperlambat laju kendaraan")

    if not factors:
        factors.append("meningkatnya jumlah kendaraan yang melintas bersamaan")

    if len(factors) == 1:
        return f"Kepadatan terutama dipengaruhi oleh {factors[0]}."
    return f"Kepadatan dipengaruhi oleh {', serta '.join(factors)}."


# ── PARAMETER STANDAR INTERNAL (TIDAK DITAMPILKAN KE PENGGUNA AWAM) ────────
available_yolo = get_available_weights(BUNDLE_DIR)
if not available_yolo:
    st.error("File sistem deteksi kendaraan tidak ditemukan. Pastikan folder `weights/` tersedia.")
    st.stop()

chosen_yolo_path = str(next(iter(available_yolo.values())))
conf_threshold = 0.18
iou_threshold = 0.45
auto_crop_borders = True
weather_adjust_enabled = True
show_outside_roi = True
y_top = 0.18
y_bot = 0.98
top_margin = 0.08
med_gap = 0.02


# ── SIDEBAR SANGAT SEDERHANA (KHUSUS PENGGUNA UMUM) ────────────────────────
with st.sidebar:
    st.markdown("### 🚦 Panduan Penggunaan")
    st.caption("Ikuti 2 langkah mudah di bawah ini untuk melihat kondisi lalu lintas.")

    # Langkah 1: Pilih atau Unggah Foto
    st.markdown("#### 1. Pilih Foto Jalan")
    test_samples = discover_test_samples()
    input_modes = ["Pilih Contoh Foto", "Upload Foto Sendiri"] if test_samples else ["Upload Foto Sendiri"]
    input_mode = st.radio("Cara memilih foto:", input_modes, index=0, label_visibility="collapsed")

    selected_image_bytes: Optional[bytes] = None
    selected_image_name: str = "image.jpg"

    if input_mode == "Upload Foto Sendiri":
        uploaded = st.file_uploader(
            "Pilih file foto dari perangkat Anda (.jpg, .png)",
            type=["jpg", "jpeg", "png"],
        )
        if uploaded is not None:
            selected_image_bytes = uploaded.getvalue()
            selected_image_name = uploaded.name
    else:
        labels = [s["display"] for s in test_samples]
        chosen_label = st.selectbox("Pilih contoh foto jalan:", labels, index=3 if len(labels) > 3 else 0)
        chosen_item = next(s for s in test_samples if s["display"] == chosen_label)
        selected_image_bytes = Path(chosen_item["path"]).read_bytes()
        selected_image_name = chosen_item["filename"]

    st.divider()

    # Langkah 2: Bentuk Jalur Jalan
    st.markdown("#### 2. Bentuk Jalur Jalan")
    road_layout = st.radio(
        "Pilih bentuk jalan pada foto:",
        [
            "2 Arah (Jalur Kiri & Jalur Kanan)",
            "1 Arah (Jalur Tunggal)",
        ],
        index=0,
    )

    divider_pct = 50
    if road_layout.startswith("2 Arah"):
        divider_pct = st.slider(
            "Geser Garis Pembatas Tengah (%)",
            min_value=20,
            max_value=80,
            value=50,
            step=1,
            help="Geser jika pembatas jalan di foto tidak tepat berada di tengah.",
        )


# ── STATE KETIKA BELUM ADA GAMBAR DIUNGGAH ─────────────────────────────────
if selected_image_bytes is None:
    st.markdown("### 🚦 Cek Kondisi Lalu Lintas & Cuaca Jalan")
    st.info("Silakan pilih atau unggah foto jalan raya pada menu **1. Pilih Foto Jalan** di sebelah kiri untuk memulai.")
    st.stop()

# ── PROSES OTOMATIS DI LATAR BELAKANG ──────────────────────────────────────
weather_model_path = find_weather_model_path(BUNDLE_DIR)
weather_model_str = str(weather_model_path) if weather_model_path else None

with st.spinner("Sedang menganalisis foto jalan..."):
    img_bgr, yolo_res, weather_res = run_cached_models(
        image_bytes=selected_image_bytes,
        yolo_weight_path=chosen_yolo_path,
        weather_weight_path=weather_model_str,
        conf_thresh=conf_threshold,
        iou_thresh=iou_threshold,
        auto_crop=auto_crop_borders,
    )

eff_weather_factor = weather_res["capacity_factor"] if weather_adjust_enabled else 1.00

# ── SUSUN AREA JALUR JALAN OTOMATIS ────────────────────────────────────────
road_configs: List[RoadConfig] = []
if road_layout.startswith("1 Arah"):
    poly_single = build_single_road_roi(
        y_top=y_top,
        y_bottom=y_bot,
        x_left_top=top_margin,
        x_right_top=1.0 - top_margin,
        x_left_bottom=0.01,
        x_right_bottom=0.99,
    )
    road_configs.append(
        RoadConfig(
            road_name="Jalur Utama",
            roi_polygon=poly_single,
            conf_threshold=conf_threshold,
            roi_anchor="bottom_center",
            weather_capacity_factor=eff_weather_factor,
            auto_calibrate=True,
        )
    )
else:
    mid_x = divider_pct / 100.0
    poly_left, poly_right = build_dual_carriageway_rois(
        y_top=y_top,
        y_bottom=y_bot,
        median_top_x=mid_x,
        median_bottom_x=mid_x,
        median_gap=med_gap,
        left_edge_top_x=min(top_margin, max(0.02, mid_x - 0.12)),
        left_edge_bot_x=0.01,
        right_edge_top_x=max(1.0 - top_margin, min(0.98, mid_x + 0.12)),
        right_edge_bot_x=0.99,
    )
    road_configs.extend([
        RoadConfig(
            road_name="Ruas Kiri",
            roi_polygon=poly_left,
            conf_threshold=conf_threshold,
            roi_anchor="bottom_center",
            weather_capacity_factor=eff_weather_factor,
            auto_calibrate=True,
        ),
        RoadConfig(
            road_name="Ruas Kanan",
            roi_polygon=poly_right,
            conf_threshold=conf_threshold,
            roi_anchor="bottom_center",
            weather_capacity_factor=eff_weather_factor,
            auto_calibrate=True,
        ),
    ])

multi_res = TrafficAnalyzer.analyse_multi_ruas(
    detections=yolo_res["detections"],
    road_configs=road_configs,
    image_name=selected_image_name,
    verbose=False,
)

per_ruas_list = multi_res["per_ruas"]
is_dual = len(per_ruas_list) == 2

headline_status_en = multi_res["worst_status"] if is_dual else multi_res["overall_status"]
headline_meta = STATUS_META.get(headline_status_en, STATUS_META["Free Flow"])
display_occ = multi_res["max_occupancy"] if is_dual else multi_res["overall_occupancy"]

agg_counts = {
    "Car": sum(r["car"] for r in per_ruas_list),
    "Motorcycle": sum(r["motorcycle"] for r in per_ruas_list),
    "Bus": sum(r["bus"] for r in per_ruas_list),
    "Truck": sum(r["truck"] for r in per_ruas_list),
}
outside_roi_count = max(0, multi_res["detections_full_img"] - multi_res["total_raw_all"])

# Render gambar hasil
overlay_bgr = draw_traffic_overlay(
    image_bgr=img_bgr,
    all_detections=yolo_res["detections"],
    road_configs=road_configs,
    road_results=per_ruas_list,
    draw_outside_roi=show_outside_roi,
)
overlay_bgr = draw_anchor_points(
    canvas_bgr=overlay_bgr,
    detections=yolo_res["detections"],
    road_configs=road_configs,
    show_outside=show_outside_roi,
)
overlay_rgb = cv2.cvtColor(overlay_bgr, cv2.COLOR_BGR2RGB)
orig_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

is_rain = weather_res["label"] == "Rain"
weather_short = "Hujan" if is_rain else "Tidak Hujan"
dominant_text = summarize_dominant_factor(headline_status_en, agg_counts, is_rain)

# ── HEADER RINGKAS (BAHASA AWAM) ───────────────────────────────────────────
hdr_l, hdr_r = st.columns([8, 4])
with hdr_l:
    st.markdown("### 🚦 Cek Kondisi Lalu Lintas & Cuaca Jalan")
    st.caption(
        "Unggah atau pilih foto jalan raya untuk melihat kondisi kepadatan, cuaca, dan jumlah kendaraan secara otomatis."
    )
with hdr_r:
    st.markdown(
        f"""
        <div style="text-align:right; padding-top:4px;">
            <span style="display:inline-block; padding:8px 16px; border-radius:12px; font-weight:700; font-size:0.98rem;
                         background:{headline_meta['bg']}; color:{headline_meta['color']}; border:1px solid {headline_meta['border']};">
                {headline_meta['icon']} Kondisi Jalan: {headline_meta['id']}
            </span>
        </div>
        """,
        unsafe_allow_html=True,
    )

# Jika 2 arah, tampilkan ringkasan Ruas Kiri & Ruas Kanan secara sederhana
if is_dual:
    rc1, rc2 = st.columns(2, gap="medium")
    for col_ui, r_item in zip((rc1, rc2), per_ruas_list):
        rm = STATUS_META.get(r_item["status"], STATUS_META["Free Flow"])
        ruas_label = "Jalur Kiri" if "Kiri" in r_item["road"] else "Jalur Kanan"
        with col_ui:
            st.markdown(
                f"""
                <div class="ruas-banner" style="background:{rm['bg']}; border:1px solid {rm['border']};">
                    <div>
                        <div style="font-weight:700; font-size:1.02rem;">{rm['icon']} {ruas_label}: <span style="color:{rm['color']};">{rm['id']}</span></div>
                        <div style="font-size:0.82rem; opacity:0.82; margin-top:2px;">
                            Terhitung <b>{r_item['total_raw']}</b> kendaraan di jalur ini
                        </div>
                    </div>
                    <div style="text-align:right;">
                        <div style="font-size:1.35rem; font-weight:800; color:{rm['color']};">{r_item['occupancy_ratio']:.0f}%</div>
                        <div style="font-size:0.74rem; opacity:0.75;">Tingkat Kepadatan</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

# ── AREA UTAMA: FOTO HASIL + CUACA & RINCIAN KENDARAAN ────────────────────
col_vis, col_info = st.columns([8, 4], gap="medium")

with col_vis:
    tab_ann, tab_cmp = st.tabs(["🎯 Foto Hasil Analisis", "🖼️ Bandingkan dengan Foto Asli"])
    with tab_ann:
        st.image(overlay_rgb, use_container_width=True)
        st.caption(
            f"Titik kuning = kendaraan di dalam area jalur • "
            f"Kotak abu-abu = objek di luar jalur yang tidak dihitung ({outside_roi_count} diabaikan)."
        )
    with tab_cmp:
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Foto Asli**")
            st.image(orig_rgb, use_container_width=True)
        with c2:
            st.markdown("**Foto Hasil Analisis**")
            st.image(overlay_rgb, use_container_width=True)

with col_info:
    # Kartu Kondisi Cuaca (Tanpa nama model & persentase keyakinan)
    weather_desc = (
        "Jalan basah membuat pengendara cenderung melambat sehingga jalan lebih cepat padat."
        if (is_rain and weather_adjust_enabled)
        else "Cuaca mendukung arus lalu lintas berjalan dalam kondisi normal."
    )
    st.markdown(
        f"""
        <div class="panel-card">
            <div style="font-size:0.76rem; font-weight:600; text-transform:uppercase; opacity:0.72; margin-bottom:8px;">
                Kondisi Cuaca
            </div>
            <div style="display:flex; align-items:center; gap:12px; margin:6px 0 10px 0;">
                <span style="font-size:2.3rem;">{weather_res['icon']}</span>
                <div>
                    <div style="font-size:1.18rem; font-weight:700;">{weather_res['label_id']}</div>
                    <div style="font-size:0.80rem; opacity:0.75;">Terdeteksi otomatis dari foto</div>
                </div>
            </div>
            <div style="font-size:0.80rem; padding:8px 10px; border-radius:8px; background:rgba(128,128,128,0.08);">
                {weather_desc}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Kartu Rincian Kendaraan (Tanpa bobot pengali teknis)
    st.markdown(
        f"""
        <div class="panel-card">
            <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:10px;">
                <span style="font-size:0.76rem; font-weight:600; text-transform:uppercase; opacity:0.72;">
                    Jumlah per Jenis Kendaraan
                </span>
                <span style="font-size:0.78rem; opacity:0.75;">Total: <b>{multi_res['total_raw_all']}</b> unit</span>
            </div>
            <div class="cls-box">
                <span>🚗 Mobil</span>
                <b>{agg_counts['Car']}</b>
            </div>
            <div class="cls-box">
                <span>🏍️ Motor</span>
                <b>{agg_counts['Motorcycle']}</b>
            </div>
            <div class="cls-box">
                <span>🚌 Bus</span>
                <b>{agg_counts['Bus']}</b>
            </div>
            <div class="cls-box" style="margin-bottom:0;">
                <span>🚚 Truk</span>
                <b>{agg_counts['Truck']}</b>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

# ── RINGKASAN SEDERHANA UNTUK PENGGUNA UMUM (4 KARTU UTAMA) ────────────────
st.markdown("#### 📊 Ringkasan Kondisi Jalan")
s1, s2, s3, s4 = st.columns(4, gap="small")
occ_bar_pct = min(100.0, max(0.0, display_occ))
occ_sub = "Dari jalur paling padat" if is_dual else "Persentase ruang jalan terisi"

with s1:
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">Status Lalu Lintas</div>
            <div class="metric-value" style="font-size:1.35rem; color:{headline_meta['color']}; padding-top:2px;">
                {headline_meta['icon']} {headline_meta['id']}
            </div>
            <div class="metric-sub">Kondisi arus saat ini</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with s2:
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">Tingkat Kepadatan</div>
            <div class="metric-value">{display_occ:.0f}%</div>
            <div class="progress-track">
                <div style="width:{occ_bar_pct:.1f}%; height:100%; background:{headline_meta['color']};"></div>
            </div>
            <div class="metric-sub">{occ_sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with s3:
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">Total Kendaraan</div>
            <div class="metric-value">{multi_res['total_raw_all']}</div>
            <div class="metric-sub">kendaraan di dalam jalur</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with s4:
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">Kondisi Cuaca</div>
            <div class="metric-value" style="font-size:1.30rem; padding-top:2px;">
                {weather_res['icon']} {weather_short}
            </div>
            <div class="metric-sub">Berdasarkan kondisi foto</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown("")

# ── DETAIL TEKNIS (TERSEMBUNYI SECARA DEFAULT UNTUK LAPORAN / SKRIPSI) ─────
with st.expander("📋 Detail Teknis (Untuk Laporan)", expanded=False):
    los_parts = headline_meta["los"].split(" (", 1)
    los_code = los_parts[0]
    los_range = f"({los_parts[1]}" if len(los_parts) > 1 else ""

    st.markdown(
        f"""
        <div class="tech-grid">
            <div class="tech-card">
                <div class="tech-label">Jumlah Kendaraan</div>
                <div class="tech-value">{multi_res['total_raw_all']} unit</div>
                <div class="tech-sub">terdeteksi di dalam ROI</div>
            </div>
            <div class="tech-card">
                <div class="tech-label">Total PCE (SMP)</div>
                <div class="tech-value">{multi_res['total_pce_all']:.2f} SMP</div>
                <div class="tech-sub">Satuan Mobil Penumpang</div>
            </div>
            <div class="tech-card">
                <div class="tech-label">Road Capacity</div>
                <div class="tech-value">{multi_res['total_capacity']:.1f} SMP</div>
                <div class="tech-sub">kapasitas efektif × cuaca</div>
            </div>
            <div class="tech-card">
                <div class="tech-label">Occupancy Ratio</div>
                <div class="tech-value">{display_occ:.1f}%</div>
                <div class="tech-sub">rasio tingkat kepadatan</div>
            </div>
            <div class="tech-card">
                <div class="tech-label">Traffic Density</div>
                <div class="tech-value">{multi_res['overall_density']:.1f} SMP/km/lj</div>
                <div class="tech-sub">kepadatan per km per lajur</div>
            </div>
            <div class="tech-card">
                <div class="tech-label">Level of Service (LOS)</div>
                <div class="tech-value">{los_code}</div>
                <div class="tech-sub">{los_range} • {headline_meta['id']}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    ruas_rows = []
    for r in per_ruas_list:
        s_meta = STATUS_META.get(r["status"], STATUS_META["Free Flow"])
        ruas_rows.append({
            "Ruas": r["road"],
            "Unit": r["total_raw"],
            "Rincian": f"{r['car']} Mbl, {r['motorcycle']} Mtr, {r['bus']} Bus, {r['truck']} Trk",
            "PCE (SMP)": round(r["total_pce"], 2),
            "Kapasitas": round(r["capacity"], 1),
            "Occupancy": f"{r['occupancy_ratio']:.1f}%",
            "Density": round(r["density"], 1),
            "Status": f"{s_meta['icon']} {s_meta['id']}",
            "Cuaca": f"{weather_res['icon']} {weather_short}",
        })
    st.dataframe(pd.DataFrame(ruas_rows), use_container_width=True, hide_index=True)

    dl_c1, dl_c2, _ = st.columns([4, 4, 4])
    ok_jpg, buf_jpg = cv2.imencode(".jpg", overlay_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    if ok_jpg:
        with dl_c1:
            st.download_button(
                label="📥 Simpan Gambar (.jpg)",
                data=buf_jpg.tobytes(),
                file_name=f"hasil_analisis_{Path(selected_image_name).stem}.jpg",
                mime="image/jpeg",
                use_container_width=True,
            )

    export_payload = {
        "image_name": selected_image_name,
        "weather": weather_res,
        "road_layout": road_layout,
        "dominant_factor": dominant_text,
        "summary": {
            "vehicles_in_roi": multi_res["total_raw_all"],
            "class_counts": agg_counts,
            "total_pce_smp": multi_res["total_pce_all"],
            "road_capacity_smp": multi_res["total_capacity"],
            "occupancy_ratio_pct": display_occ,
            "traffic_density_smp_km_lane": multi_res["overall_density"],
            "traffic_status": headline_meta["en_id"],
        },
        "per_ruas": [
            {k: v for k, v in r.items() if k != "filtered_detections"}
            for r in per_ruas_list
        ],
    }
    with dl_c2:
        st.download_button(
            label="📄 Simpan Data (.json)",
            data=json.dumps(export_payload, indent=2, ensure_ascii=False),
            file_name=f"laporan_analisis_{Path(selected_image_name).stem}.json",
            mime="application/json",
            use_container_width=True,
        )
