# -*- coding: utf-8 -*-
"""Traffic Congestion & Multi-ROI Analyser (Surabaya Urban Road Edition)

Modul perhitungan ROI (1 Ruas & 2 Ruas), Passenger Car Equivalent (PCE / SMP),
Road Capacity, Occupancy Ratio, Traffic Density, dan Traffic Status (LOS)
berdasarkan standar MKJI 1997 / PKJI 2023 & HCM 2010, siap diintegrasikan
dengan YOLOv11 dan Streamlit.
"""

import os
import zipfile
import glob
import json
import pickle
from pathlib import Path
from dataclasses import dataclass
from typing import List, Tuple, Optional, Dict, Any, Union

import cv2
import numpy as np
import pandas as pd
from PIL import Image

_CALIB_VERSION = 6

# ─────────────────────────────────────────────────────────────
# PART A — CONSTANTS & INDONESIAN URBAN TRAFFIC STANDARDS
# ─────────────────────────────────────────────────────────────

CLASS_NAMES: Dict[int, str] = {
    0: "Bus",
    1: "Car",
    2: "Motorcycle",
    3: "Truck",
}

# Passenger Car Equivalent (PCE / EMP - Ekivalensi Mobil Penumpang)
# Dikalibrasi berdasarkan MKJI 1997 / PKJI 2023 (Jalan Perkotaan Surabaya) & HCM 2010.
# Setiap jenis kendaraan dikonversi ke Satuan Mobil Penumpang (SMP / PCE)
# agar perhitungan kapasitas adil pada lalu lintas heterogen.
PCE_WEIGHTS: Dict[int, float] = {
    0: 1.5,   # Bus        — kendaraan besar, memakan ruang jalan lebih luas
    1: 1.0,   # Car        — kendaraan penumpang standar (acuan 1.0 SMP)
    2: 0.25,  # Motorcycle — sepeda motor pada jalur perkotaan lebar (>= 2 lajur)
    3: 1.3,   # Truck      — kendaraan berat / angkutan barang perkotaan
}

# Traffic status thresholds based on Occupancy Ratio (%)
# Mapped to HCM Level of Service (LOS) tiers, adapted for
# Indonesian urban road conditions (MKJI 1997 / PKJI 2023).
TRAFFIC_THRESHOLDS: List[Tuple[str, float, float]] = [
    ("Free Flow",  0.0,  40.0),    # LOS A–B : V/C < 0.40 (Lancar)
    ("Moderate",   40.0, 65.0),    # LOS C   : V/C 0.40–0.65 (Ramai Lancar)
    ("Heavy",      65.0, 85.0),    # LOS D–E : V/C 0.65–0.85 (Padat)
    ("Congested",  85.0, 9999.0),  # LOS F   : V/C >= 0.85 (Macet)
]

# Warna visualisasi status kemacetan (format BGR untuk OpenCV)
STATUS_COLORS_BGR: Dict[str, Tuple[int, int, int]] = {
    "Free Flow": (46, 204, 113),   # Hijau
    "Moderate":  (52, 199, 241),   # Kuning Emas
    "Heavy":     (34, 126, 230),   # Oranye
    "Congested": (60, 76, 231),    # Merah
}

# Warna visualisasi per kelas kendaraan (format BGR untuk OpenCV)
CLASS_COLORS_BGR: Dict[int, Tuple[int, int, int]] = {
    0: (255, 140, 0),    # Bus        - Biru Tua/Cyan
    1: (46, 204, 113),   # Car        - Hijau
    2: (0, 215, 255),    # Motorcycle - Kuning
    3: (182, 89, 155),   # Truck      - Ungu
}


# ─────────────────────────────────────────────────────────────
# PART B — ROAD & MULTI-RUAS ROI CONFIGURATION
# ─────────────────────────────────────────────────────────────

@dataclass
class RoadConfig:
    """
    Describes one road segment / carriageway (1 ruas jalan).
    Untuk jalan 2 ruas (mis. Ruas Kiri & Ruas Kanan di Surabaya),
    buat dua objek RoadConfig masing-masing dengan roi_polygon sendiri.

    Parameters
    ----------
    road_name : str
        Nama ruas jalan (mis. "Jl. Ahmad Yani - Ruas Kiri").

    road_width_m : float
        Lebar jalur efektif satu ruas dalam meter (mis. 3 lajur x 3.5 m = 10.5 m).

    num_lanes : int
        Jumlah lajur kendaraan pada ruas tersebut.

    visible_length_m : float
        Estimasi panjang segmen jalan yang tertangkap kamera CCTV dalam meter.
        Untuk kamera CCTV jalan arteri Surabaya (SITS Dishub / JPO), jangkauan
        efektif umumnya 35–50 meter (default: 40.0 m).

    capacity_override : int or None
        Jika diisi angka (mis. 15), nilai ini dipakai langsung sebagai kapasitas
        maksimum SMP/frame. Jika None, kapasitas dihitung otomatis dari dimensi
        ruas jalan: (visible_length_m / avg_vehicle_length_m) * num_lanes.

    roi_polygon : list of (x, y) tuples or None
        Region Of Interest dalam koordinat ternormalisasi [0.0–1.0].
        Set ke None jika ingin menghitung seluruh area gambar tanpa filter ROI.

    avg_vehicle_length_m : float
        Panjang ruang efektif rata-rata 1 SMP termasuk jarak aman (jam/urban spacing).
        Nilai tipikal lalu lintas perkotaan Surabaya: 6.0–7.0 m.

    conf_threshold : float
        Ambang confidence minimum (0–1) untuk inferensi live YOLOv11.

    roi_anchor : str
        Titik acuan bounding box untuk pengecekan poligon ROI:
        - "bottom_center": titik tumpu roda bawah kendaraan (lebih akurat untuk
          kamera CCTV miring agar atap Bus/Truk tidak menyeberang ke ruas sebelah).
        - "center": titik tengah bounding box standar (cx_norm, cy_norm).

    weather_capacity_factor : float
        Faktor koreksi kapasitas akibat cuaca (PKJI 2023 / HCM 2010).
        Default 1.0 (Cerah/Normal). Saat hujan deras dapat diatur mis. 0.90.
    """
    road_name               : str
    road_width_m            : float         = 10.5
    num_lanes               : int           = 3
    visible_length_m        : float         = 40.0
    capacity_override       : Optional[int] = None
    roi_polygon             : Optional[List[Tuple[float, float]]] = None
    avg_vehicle_length_m    : float         = 6.5
    conf_threshold          : float         = 0.22
    roi_anchor              : str           = "bottom_center"
    weather_capacity_factor : float         = 1.0
    auto_calibrate          : bool          = False

    @property
    def lane_width_m(self) -> float:
        """Derived average width of one lane (m)."""
        return self.road_width_m / max(self.num_lanes, 1)

    def get_roi_area(self) -> float:
        """Menghitung luas ternormalisasi [0..1] dari poligon ROI menggunakan rumus Shoelace."""
        if not self.roi_polygon or len(self.roi_polygon) < 3:
            return 0.72
        xs = np.array([p[0] for p in self.roi_polygon], dtype=np.float64)
        ys = np.array([p[1] for p in self.roi_polygon], dtype=np.float64)
        area = 0.5 * abs(float(np.dot(xs, np.roll(ys, -1)) - np.dot(ys, np.roll(xs, -1))))
        return float(np.clip(area, 0.05, 1.0))

    def get_effective_lanes(self) -> int:
        """Estimasi jumlah lajur efektif otomatis dari proporsi luas ROI jika auto_calibrate aktif."""
        if not self.auto_calibrate:
            return max(1, int(self.num_lanes))
        area = self.get_roi_area()
        base_cap = max(2.5, 4.5 * ((area / 0.35) ** 0.85))
        return max(1, int(round(base_cap / 2.25)))

    def get_capacity(self) -> float:
        """
        Return effective road capacity (PCE / SMP units visible per frame).

        - Jika `capacity_override` diisi: gunakan nilai tersebut dikali faktor cuaca.
        - Jika `auto_calibrate=True`: estimasi otomatis dari proporsi luas poligon ROI
          yang telah dikalibrasi terhadap zona deteksi efektif kamera CCTV (~18 m),
          sehingga pengguna tidak perlu menginput panjang/lebar jalan secara manual.
        - Jika `auto_calibrate=False`: gunakan rumus dimensi fisik jalan.
        """
        if self.capacity_override is not None:
            base_cap = float(self.capacity_override)
        elif self.auto_calibrate:
            area = self.get_roi_area()
            base_cap = max(6.0, 13.5 * ((area / 0.35) ** 0.85))
        else:
            veh_per_lane = max(1.0, self.visible_length_m / max(self.avg_vehicle_length_m, 1.0))
            base_cap = max(round(veh_per_lane * self.num_lanes), float(self.num_lanes))

        effective_cap = base_cap * max(0.5, min(1.0, self.weather_capacity_factor))
        return round(effective_cap, 1)


def build_single_road_roi(
    y_top          : float = 0.30,
    y_bottom       : float = 1.00,
    x_left_top     : float = 0.10,
    x_right_top    : float = 0.90,
    x_left_bottom  : float = 0.00,
    x_right_bottom : float = 1.00,
) -> List[Tuple[float, float]]:
    """
    Membuat poligon trapesium ROI untuk jalan 1 ruas dalam koordinat [0.0–1.0].
    Cocok digunakan langsung dengan slider di Streamlit.
    """
    return [
        (x_left_top,     y_top),
        (x_right_top,    y_top),
        (x_right_bottom, y_bottom),
        (x_left_bottom,  y_bottom),
    ]


def build_dual_carriageway_rois(
    y_top            : float = 0.30,
    y_bottom         : float = 1.00,
    median_top_x     : float = 0.50,
    median_bottom_x  : float = 0.48,
    median_gap       : float = 0.03,
    left_edge_top_x  : float = 0.12,
    left_edge_bot_x  : float = 0.00,
    right_edge_top_x : float = 0.88,
    right_edge_bot_x : float = 1.00,
) -> Tuple[List[Tuple[float, float]], List[Tuple[float, float]]]:
    """
    Membuat 2 poligon ROI terpisah (Ruas Kiri & Ruas Kanan) untuk jalan 2 ruas
    yang dipisahkan median/pembatas tengah (mendukung perspektif kamera miring).

    Returns
    -------
    (roi_ruas_kiri, roi_ruas_kanan) masing-masing berupa list 4 titik (x, y).
    """
    half_gap = max(0.0, median_gap / 2.0)

    roi_left = [
        (left_edge_top_x,                   y_top),
        (max(0.0, median_top_x - half_gap), y_top),
        (max(0.0, median_bottom_x - half_gap), y_bottom),
        (left_edge_bot_x,                   y_bottom),
    ]

    roi_right = [
        (min(1.0, median_top_x + half_gap),    y_top),
        (right_edge_top_x,                     y_top),
        (right_edge_bot_x,                     y_bottom),
        (min(1.0, median_bottom_x + half_gap), y_bottom),
    ]

    return roi_left, roi_right


# ─────────────────────────────────────────────────────────────
# PART C — ROI FILTERING
# ─────────────────────────────────────────────────────────────

def point_in_polygon(
    px: float,
    py: float,
    polygon: List[Tuple[float, float]]
) -> bool:
    """
    Ray-casting algorithm: returns True if the point (px, py)
    lies inside the polygon defined by a list of (x, y) vertices.

    All coordinates are normalised [0.0, 1.0].
    Reference: W. Randolph Franklin, PNPOLY algorithm.
    """
    n      = len(polygon)
    inside = False
    j      = n - 1
    for i in range(n):
        xi, yi = polygon[i]
        xj, yj = polygon[j]
        if ((yi > py) != (yj > py)) and \
           (px < (xj - xi) * (py - yi) / ((yj - yi) + 1e-12) + xi):
            inside = not inside
        j = i
    return inside


def get_detection_anchor(det: Dict, anchor: str = "bottom_center") -> Tuple[float, float]:
    """
    Mengambil titik uji (px, py) dari sebuah bounding box kendaraan.
    - 'bottom_center': mendekati posisi ban menyentuh aspal agar bodi tinggi
      (Bus/Truk) tidak salah masuk ke poligon ruas sebelah.
    - 'center': pusat tengah bounding box standar.
    """
    cx = float(det["cx_norm"])
    cy = float(det["cy_norm"])
    h  = float(det.get("h_norm", 0.0))
    if anchor == "bottom_center":
        py = min(1.0, cy + h * 0.35)
        return cx, py
    return cx, cy


def apply_roi_filter(
    detections : List[Dict],
    roi_polygon: Optional[List[Tuple[float, float]]],
    anchor     : str = "bottom_center",
) -> List[Dict]:
    """
    Keep only detections whose anchor point falls inside the ROI polygon.
    If roi_polygon is None, all detections pass through unchanged.
    """
    if roi_polygon is None or len(roi_polygon) < 3:
        return list(detections)

    filtered = []
    for d in detections:
        px, py = get_detection_anchor(d, anchor=anchor)
        if point_in_polygon(px, py, roi_polygon):
            filtered.append(d)
    return filtered


# ─────────────────────────────────────────────────────────────
# PART D — DETECTIONS PARSER (YOLO LIVE PREDICTIONS & .TXT FILE)
# ─────────────────────────────────────────────────────────────

def parse_label_file(label_path: str) -> List[Dict]:
    """
    Parse one YOLO-format .txt annotation file.

    YOLO label format (one detection per line):
        <class_id>  <cx_norm>  <cy_norm>  <w_norm>  <h_norm>
    All values are floats normalised to [0.0, 1.0].
    """
    detections = []
    if not label_path or not os.path.exists(label_path):
        return detections
    with open(label_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            try:
                detections.append({
                    "class_id": int(parts[0]),
                    "cx_norm" : float(parts[1]),
                    "cy_norm" : float(parts[2]),
                    "w_norm"  : float(parts[3]),
                    "h_norm"  : float(parts[4]),
                    "conf"    : 1.0,
                })
            except ValueError:
                continue
    return detections


def extract_yolo_detections(yolo_result: Any) -> List[Dict]:
    """
    Konversi langsung hasil prediksi live Ultralytics YOLOv11 (`results[0]`)
    menjadi list dictionary standar untuk perhitungan ROI & PCE di Streamlit.
    """
    detections: List[Dict] = []
    if yolo_result is None or getattr(yolo_result, "boxes", None) is None:
        return detections

    boxes = yolo_result.boxes
    if len(boxes) == 0:
        return detections

    cls_list   = boxes.cls.cpu().numpy().astype(int).tolist()
    conf_list  = boxes.conf.cpu().numpy().astype(float).tolist()
    xywhn_list = boxes.xywhn.cpu().numpy().astype(float).tolist()

    for cls_id, conf, (cx, cy, bw, bh) in zip(cls_list, conf_list, xywhn_list):
        detections.append({
            "class_id": int(cls_id),
            "cx_norm" : float(cx),
            "cy_norm" : float(cy),
            "w_norm"  : float(bw),
            "h_norm"  : float(bh),
            "conf"    : round(float(conf), 4),
        })
    return detections


# ─────────────────────────────────────────────────────────────
# PART E — TRAFFIC METRICS (PCE, CAPACITY, OR, DENSITY, STATUS)
# ─────────────────────────────────────────────────────────────

def count_vehicles(
    detections : List[Dict],
    pce_weights: Optional[Dict[int, float]] = None,
) -> Dict[str, Any]:
    """
    Count detections per class and compute the PCE-weighted total.

    PCE Formula:
        Total_PCE = sum(count_i * PCE_i) for each vehicle class i
    """
    weights   = pce_weights if pce_weights is not None else PCE_WEIGHTS
    per_class = {name: 0 for name in CLASS_NAMES.values()}
    total_pce = 0.0

    for det in detections:
        cls_id   = int(det["class_id"])
        cls_name = CLASS_NAMES.get(cls_id, f"Unknown_{cls_id}")
        per_class[cls_name] = per_class.get(cls_name, 0) + 1
        total_pce += weights.get(cls_id, 1.0)

    return {
        "per_class": per_class,
        "total_raw": sum(per_class.values()),
        "total_pce": round(total_pce, 2),
    }


def compute_roi_spatial_coverage(
    detections_roi: List[Dict],
    roi_polygon: Optional[List[Tuple[float, float]]],
    grid_size: int = 200,
    perspective_normalized: bool = True,
) -> float:
    """
    Menghitung fraksi tutupan ruang 2D non-overlapping [0.0–1.0] dari seluruh
    bounding box kendaraan terhadap luas poligon ROI.

    Jika `perspective_normalized=True`, piksel pada baris atas (jauh dari kamera)
    diberi bobot perspektif lebih tinggi dibanding baris paling bawah (tepat di depan
    lensa) sehingga 1–3 mobil yang dekat lensa tidak mendominasi luas ROI.
    """
    if not detections_roi:
        return 0.0

    roi_mask = np.zeros((grid_size, grid_size), dtype=np.uint8)
    if roi_polygon and len(roi_polygon) >= 3:
        pts = np.array(
            [[int(round(x * (grid_size - 1))), int(round(y * (grid_size - 1)))] for x, y in roi_polygon],
            dtype=np.int32,
        )
        cv2.fillPoly(roi_mask, [pts], 1)
    else:
        y0 = int(round(0.22 * (grid_size - 1)))
        roi_mask[y0:, :] = 1

    roi_pixels = int(roi_mask.sum())
    if roi_pixels <= 0:
        return 0.0

    veh_mask = np.zeros((grid_size, grid_size), dtype=np.uint8)
    for d in detections_roi:
        cx, cy = float(d["cx_norm"]), float(d["cy_norm"])
        bw, bh = float(d["w_norm"]), float(d["h_norm"])
        x1 = max(0, int(round((cx - bw / 2.0) * (grid_size - 1))))
        y1 = max(0, int(round((cy - bh / 2.0) * (grid_size - 1))))
        x2 = min(grid_size - 1, int(round((cx + bw / 2.0) * (grid_size - 1))))
        y2 = min(grid_size - 1, int(round((cy + bh / 2.0) * (grid_size - 1))))
        if x2 > x1 and y2 > y1:
            veh_mask[y1:y2 + 1, x1:x2 + 1] = 1

    if not perspective_normalized:
        covered_pixels = int(np.logical_and(roi_mask == 1, veh_mask == 1).sum())
        return round(covered_pixels / float(roi_pixels), 4)

    # Normalisasi perspektif vertikal di dalam rentang baris ROI aktif
    active_rows = np.where(roi_mask.sum(axis=1) > 0)[0]
    y_min = int(active_rows[0])
    y_max = max(y_min + 1, int(active_rows[-1]))
    depth = np.clip((np.arange(grid_size, dtype=np.float32) - y_min) / float(y_max - y_min), 0.0, 1.0)
    # Baris jauh (depth=0) berbobot lebih tinggi, baris dekat lensa (depth=1) teredam
    row_weights = (1.0 / np.power(0.45 + 0.55 * depth, 1.15))[:, None]

    roi_weighted = float((roi_mask * row_weights).sum())
    if roi_weighted <= 0.0:
        return 0.0
    covered_weighted = float((np.logical_and(roi_mask == 1, veh_mask == 1) * row_weights).sum())
    return round(covered_weighted / roi_weighted, 4)


def compute_occupancy_ratio(total_pce: float, capacity: float) -> float:
    """
    Compute the Occupancy Ratio (OR) in percent.

    Formula:
        OR (%) = (Total_PCE / Capacity) * 100
    """
    if capacity <= 0:
        return 0.0
    return round((total_pce / capacity) * 100.0, 1)


def compute_density(
    total_pce: float,
    road_config: RoadConfig,
    occupancy_ratio: Optional[float] = None,
) -> float:
    """
    Compute linear vehicle density (PCE / SMP per km per lane).

    - Mode manual (`auto_calibrate=False`): k = Total_PCE / (L_km * num_lanes)
    - Mode otomatis (`auto_calibrate=True`): dikalibrasi terhadap zona deteksi efektif
      kamera (~18 m) dan estimasi lajur efektif dari proporsi luas ROI.
    """
    if road_config.auto_calibrate:
        eff_km = 0.018  # zona deteksi efektif YOLOv11 (~18 meter)
        eff_lanes = road_config.get_effective_lanes()
        eff_pce = total_pce
        if occupancy_ratio is not None:
            eff_pce = max(total_pce, (occupancy_ratio / 100.0) * road_config.get_capacity())
        return round(eff_pce / (eff_km * eff_lanes), 1)

    visible_km = max(road_config.visible_length_m, 1.0) / 1000.0
    denom      = visible_km * max(road_config.num_lanes, 1)
    if denom <= 0:
        return 0.0
    return round(total_pce / denom, 1)


def classify_status(occupancy_ratio: float) -> str:
    """
    Map Occupancy Ratio (%) to a traffic status label (MKJI / PKJI / HCM LOS):
        OR < 40%  -> Free Flow  (LOS A–B)
        40–65%    -> Moderate   (LOS C)
        65–85%    -> Heavy      (LOS D–E)
        >= 85%    -> Congested  (LOS F)
    """
    for label, lo, hi in TRAFFIC_THRESHOLDS:
        if lo <= occupancy_ratio < hi:
            return label
    return "Congested"


# ─────────────────────────────────────────────────────────────
# PART F — VISUAL OVERLAY RENDERER (FOR STREAMLIT UI)
# ─────────────────────────────────────────────────────────────

def draw_traffic_overlay(
    image_bgr        : np.ndarray,
    all_detections   : List[Dict],
    road_configs     : List[RoadConfig],
    road_results     : Optional[List[Dict]] = None,
    draw_outside_roi : bool = False,
) -> np.ndarray:
    """
    Menggambar poligon ROI (1 ruas maupun 2 ruas), titik anchor kendaraan,
    bounding box kendaraan yang terdeteksi, serta label status per ruas
    langsung pada citra BGR (siap dikonversi ke RGB untuk `st.image` di Streamlit).
    """
    canvas = image_bgr.copy()
    img_h, img_w = canvas.shape[:2]
    overlay = canvas.copy()

    roi_palette = [
        (255, 165, 0),   # Ruas 1: Biru-Cyan terang (BGR)
        (0, 140, 255),   # Ruas 2: Oranye terang (BGR)
        (180, 105, 255), # Ruas 3+: Pink/Ungu
    ]

    # 1. Gambar area poligon ROI tiap ruas
    matched_indices = set()
    for idx, cfg in enumerate(road_configs):
        color = roi_palette[idx % len(roi_palette)]
        if cfg.roi_polygon and len(cfg.roi_polygon) >= 3:
            pts = np.array(
                [[int(x * img_w), int(y * img_h)] for x, y in cfg.roi_polygon],
                dtype=np.int32
            )
            cv2.fillPoly(overlay, [pts], color)
            cv2.polylines(canvas, [pts], isClosed=True, color=color, thickness=2)

            # Tampilkan label nama ruas & status di sudut atas poligon
            header_text = cfg.road_name
            badge_color = color
            if road_results and idx < len(road_results):
                st_label = road_results[idx]["status"]
                or_val   = road_results[idx]["occupancy_ratio"]
                header_text = f"{cfg.road_name}: {st_label} ({or_val:.1f}%)"
                badge_color = STATUS_COLORS_BGR.get(st_label, color)

            tx = int(np.clip(pts[:, 0].min() + 8, 5, max(5, img_w - 260)))
            ty = int(np.clip(pts[:, 1].min() + 26, 25, img_h - 10))
            (tw, th), _ = cv2.getTextSize(header_text, cv2.FONT_HERSHEY_SIMPLEX, 0.58, 2)
            cv2.rectangle(canvas, (tx - 5, ty - th - 6), (tx + tw + 6, ty + 6), badge_color, -1)
            cv2.putText(
                canvas, header_text, (tx, ty),
                cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2, cv2.LINE_AA
            )

        # Tandai deteksi yang masuk ke ROI ruas ini
        for det_i, det in enumerate(all_detections):
            if cfg.roi_polygon is None or len(cfg.roi_polygon) < 3:
                matched_indices.add(det_i)
            else:
                px, py = get_detection_anchor(det, anchor=cfg.roi_anchor)
                if point_in_polygon(px, py, cfg.roi_polygon):
                    matched_indices.add(det_i)

    # Blend transparansi poligon ROI
    canvas = cv2.addWeighted(overlay, 0.16, canvas, 0.84, 0)

    # 2. Gambar bounding box kendaraan
    for det_i, det in enumerate(all_detections):
        in_roi = det_i in matched_indices
        if not in_roi and not draw_outside_roi:
            continue

        cls_id   = int(det["class_id"])
        cls_name = CLASS_NAMES.get(cls_id, f"ID:{cls_id}")
        conf     = det.get("conf", 1.0)
        cx, cy   = det["cx_norm"] * img_w, det["cy_norm"] * img_h
        bw, bh   = det["w_norm"] * img_w, det["h_norm"] * img_h

        x1 = max(0, int(cx - bw / 2))
        y1 = max(0, int(cy - bh / 2))
        x2 = min(img_w - 1, int(cx + bw / 2))
        y2 = min(img_h - 1, int(cy + bh / 2))

        box_color = CLASS_COLORS_BGR.get(cls_id, (0, 255, 0)) if in_roi else (150, 150, 150)
        thickness = 2 if in_roi else 1
        cv2.rectangle(canvas, (x1, y1), (x2, y2), box_color, thickness)

        label_str = f"{cls_name} {conf:.2f}" if conf < 0.999 else cls_name
        (lw, lh), _ = cv2.getTextSize(label_str, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        ly = max(y1, lh + 6)
        cv2.rectangle(canvas, (x1, ly - lh - 5), (x1 + lw + 6, ly + 1), box_color, -1)
        cv2.putText(
            canvas, label_str, (x1 + 3, ly - 3),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (15, 15, 15), 1, cv2.LINE_AA
        )

    return canvas


# ─────────────────────────────────────────────────────────────
# PART G — CONSOLE OUTPUT FORMATTING & DATASET UTILITIES
# ─────────────────────────────────────────────────────────────

def print_image_report(
    image_name      : str,
    road_name       : str,
    per_class       : Dict[str, int],
    total_raw       : int,
    total_pce       : float,
    capacity        : float,
    occupancy_ratio : float,
    density         : float,
    status          : str,
):
    """Print a clean, aligned text report for one road segment on an image frame."""
    sep = "─" * 58
    print()
    print(sep)
    print(f"  Image           : {image_name}")
    print(f"  Road / Ruas     : {road_name}")
    print(sep)
    print("  Vehicle Breakdown :")
    if total_raw == 0:
        print("    (No vehicles inside ROI)")
    for cls_name, count in per_class.items():
        if count > 0:
            pce = PCE_WEIGHTS.get(
                next((k for k, v in CLASS_NAMES.items() if v == cls_name), -1), 1.0
            )
            print(f"    {cls_name:<14}: {count:>3}  (PCE x {pce} = {count * pce:.2f})")
    print(sep)
    print(f"  Vehicles Detected   : {total_raw}")
    print(f"  PCE-Weighted Total  : {total_pce:.2f} SMP")
    print(f"  Road Capacity       : {capacity:.1f} SMP")
    print(f"  Occupancy Ratio     : {occupancy_ratio:.1f}%")
    print(f"  Traffic Density     : {density:.1f} SMP/km/lane")
    print(f"  Traffic Status      : {status}")
    print(sep)


def print_summary_report(df: pd.DataFrame, road_config: RoadConfig):
    """Print an aggregate summary across all processed images."""
    n   = len(df)
    sep = "═" * 58
    print()
    print(sep)
    print(f"  AGGREGATE SUMMARY — {road_config.road_name}")
    print(f"  Total Images Analysed   : {n}")
    print(sep)
    print(f"  Avg Vehicles / Image    : {df['total_raw'].mean():.1f}")
    print(f"  Avg PCE Total / Image   : {df['total_pce'].mean():.2f}")
    print(f"  Avg Occupancy Ratio     : {df['occupancy_ratio'].mean():.1f}%")
    print(f"  Max Occupancy Ratio     : {df['occupancy_ratio'].max():.1f}%")
    print(f"  Min Occupancy Ratio     : {df['occupancy_ratio'].min():.1f}%")
    print(f"  Avg Traffic Density     : {df['density'].mean():.1f} SMP/km/lane")
    print(sep)
    print("  Traffic Status Distribution :")
    status_counts = df["status"].value_counts()
    for label, _, _ in TRAFFIC_THRESHOLDS:
        cnt = status_counts.get(label, 0)
        pct = (cnt / n * 100) if n > 0 else 0
        bar = "█" * int(pct / 5)
        print(f"    {label:<14}: {cnt:>4} frames ({pct:5.1f}%)  {bar}")
    print(sep)
    dominant = df["status"].mode()[0] if n > 0 else "N/A"
    print(f"  Dominant Status         : {dominant}")
    print(sep)
    print()


def extract_zip(zip_path: str, extract_to: str) -> str:
    """Extract a ZIP file to the given directory."""
    os.makedirs(extract_to, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as z:
        z.extractall(extract_to)
    print(f"[OK] Extracted '{os.path.basename(zip_path)}' -> '{extract_to}'")
    return extract_to


def find_image_label_pairs(dataset_dir: str) -> List[Tuple[str, str]]:
    """
    Scan dataset_dir for all images and match them to YOLO .txt label files.
    Works seamlessly on Windows and Linux paths.
    """
    image_exts  = (".jpg", ".jpeg", ".png", ".bmp")
    image_paths = []
    for ext in image_exts:
        image_paths += glob.glob(
            os.path.join(dataset_dir, "**", f"*{ext}"), recursive=True
        )
    image_paths = sorted(set(image_paths))

    pairs   = []
    skipped = 0
    for img_path in image_paths:
        norm_img = Path(img_path)
        parts    = list(norm_img.parts)
        lbl_path = None
        for idx in range(len(parts) - 1, -1, -1):
            if parts[idx].lower() in ("images", "imgs", "img"):
                lbl_parts = parts.copy()
                lbl_parts[idx] = "labels"
                candidate = Path(*lbl_parts).with_suffix(".txt")
                lbl_path  = str(candidate)
                break
        if lbl_path is None:
            lbl_path = str(norm_img.with_suffix(".txt"))

        if os.path.exists(lbl_path):
            pairs.append((img_path, lbl_path))
        else:
            skipped += 1

    print(f"[OK] Found {len(pairs)} image-label pairs"
          + (f" ({skipped} skipped — no matching label)" if skipped else ""))
    return pairs


# ─────────────────────────────────────────────────────────────
# PART H — MAIN ANALYSER CLASS (SINGLE & MULTI-RUAS READY)
# ─────────────────────────────────────────────────────────────

class TrafficAnalyzer:
    """
    Core analysis engine. Mendukung:
    1. Input dari hasil prediksi live YOLOv11 (`analyse_detections` / `predict_and_analyse`)
       untuk aplikasi Streamlit.
    2. Input dari file anotasi YOLO `.txt` (`analyse_image` / `analyse_from_folder`).
    3. Analisis jalan 1 ruas maupun 2 ruas sekaligus (`analyse_multi_ruas`).
    """

    def __init__(
        self,
        road_config : RoadConfig,
        output_dir  : Optional[str] = None,
        export_csv  : bool = False,
        export_json : bool = False,
    ):
        self.road_config = road_config
        default_out      = Path(__file__).resolve().parent / "traffic_results"
        self.output_dir  = str(output_dir) if output_dir else str(default_out)
        self.export_csv  = export_csv
        self.export_json = export_json
        self.capacity    = road_config.get_capacity()
        self._records    : List[Dict] = []
        if self.export_csv or self.export_json:
            os.makedirs(self.output_dir, exist_ok=True)

    def analyse_detections(
        self,
        detections : List[Dict],
        image_name : str = "uploaded_image.jpg",
        verbose    : bool = False,
    ) -> Dict[str, Any]:
        """
        Inti perhitungan metrik lalu lintas untuk 1 ruas jalan dari list deteksi YOLO.
        Dapat dipanggil langsung oleh Streamlit tanpa memerlukan file .txt.
        """
        self.capacity = self.road_config.get_capacity()

        # 1. Filter ROI sesuai titik tumpu kendaraan
        detections_roi = apply_roi_filter(
            detections,
            self.road_config.roi_polygon,
            anchor=self.road_config.roi_anchor,
        )

        # 2. Hitung jumlah kendaraan per kelas & bobot PCE (SMP)
        counts = count_vehicles(detections_roi)

        # 3. Hitung Occupancy Ratio (%) — Weighted Hybrid (PCE + Spatial Perspektif) + Empty-Space Guard
        pce_occ = compute_occupancy_ratio(counts["total_pce"], self.capacity)
        spatial_cov = compute_roi_spatial_coverage(
            detections_roi,
            self.road_config.roi_polygon,
            perspective_normalized=True,
        )
        if self.road_config.auto_calibrate:
            w_fac = max(0.5, min(1.0, self.road_config.weather_capacity_factor))
            spatial_occ = (spatial_cov / (0.42 * w_fac)) * 100.0
            hybrid_occ = 0.55 * pce_occ + 0.45 * min(125.0, spatial_occ)

            # Kasus antrean close-up padat (kendaraan berdesakan menutupi >= 40% ruang perspektif ROI)
            if counts["total_raw"] >= 5 and spatial_cov >= 0.40 * w_fac:
                occ = round(min(100.0, max(hybrid_occ, spatial_occ)), 1)
            else:
                occ = round(min(100.0, hybrid_occ), 1)

            # Empty-Space Guard: cegah jalan luas yang sebagian besar masih kosong terbaca Padat/Macet
            if counts["total_raw"] <= 2:
                occ = min(occ, 35.0)  # 1–2 kendaraan selalu Lancar / Free Flow
            elif counts["total_raw"] <= 6 and spatial_cov < 0.18:
                occ = min(occ, 38.0)  # <= 6 kendaraan dengan >82% ruang jalan kosong -> Lancar
            elif counts["total_raw"] <= 9 and spatial_cov < 0.22:
                occ = min(occ, 58.0)  # >78% ruang jalan masih kosong (jalan tol/arteri lebar) -> maks Ramai Lancar
        else:
            occ = pce_occ

        # 4. Hitung Traffic Density (SMP/km/lajur)
        dens = compute_density(counts["total_pce"], self.road_config, occupancy_ratio=occ)

        # 5. Klasifikasi Status Kemacetan (LOS)
        status = classify_status(occ)

        eff_lanes = self.road_config.get_effective_lanes()

        if verbose:
            print_image_report(
                image_name      = image_name,
                road_name       = self.road_config.road_name,
                per_class       = counts["per_class"],
                total_raw       = counts["total_raw"],
                total_pce       = counts["total_pce"],
                capacity        = self.capacity,
                occupancy_ratio = occ,
                density         = dens,
                status          = status,
            )

        record = {
            "image"               : image_name,
            "road"                : self.road_config.road_name,
            "num_lanes"           : eff_lanes,
            "per_class"           : counts["per_class"],
            "bus"                 : counts["per_class"].get("Bus",        0),
            "car"                 : counts["per_class"].get("Car",        0),
            "motorcycle"          : counts["per_class"].get("Motorcycle", 0),
            "truck"               : counts["per_class"].get("Truck",      0),
            "total_raw"           : counts["total_raw"],
            "total_pce"           : counts["total_pce"],
            "capacity"            : self.capacity,
            "occupancy_ratio"     : occ,
            "spatial_coverage_pct": round(spatial_cov * 100.0, 1),
            "density"             : dens,
            "status"              : status,
            "detections_full_img" : len(detections),
            "detections_in_roi"   : len(detections_roi),
            "filtered_detections" : detections_roi,
        }
        self._records.append(record)
        return record

    def analyse_image(
        self,
        image_path : str,
        label_path : str,
        verbose    : bool = True,
    ) -> Dict[str, Any]:
        """Analyse one image using its ground-truth YOLO .txt label file."""
        image_name = os.path.basename(image_path)
        detections = parse_label_file(label_path)
        return self.analyse_detections(detections, image_name=image_name, verbose=verbose)

    @staticmethod
    def analyse_multi_ruas(
        detections   : List[Dict],
        road_configs : List[RoadConfig],
        image_name   : str = "uploaded_image.jpg",
        verbose      : bool = False,
    ) -> Dict[str, Any]:
        """
        Menganalisis jalan 1 ruas maupun 2 ruas (mis. Ruas Kiri & Ruas Kanan)
        sekaligus dari satu hasil deteksi YOLO yang sama.

        Returns
        -------
        dict berisi:
            - per_ruas        : list hasil metrik lengkap tiap ruas
            - total_raw_all   : total kendaraan di seluruh ruas
            - total_pce_all   : total PCE (SMP) gabungan seluruh ruas
            - total_capacity  : total kapasitas gabungan seluruh ruas
            - overall_or      : Occupancy Ratio rata-rata tertimbang (%)
            - overall_status  : Status lalu lintas gabungan
            - worst_status    : Status terpadat di antara ruas yang dianalisis
        """
        per_ruas_results: List[Dict[str, Any]] = []
        for cfg in road_configs:
            sub_analyzer = TrafficAnalyzer(road_config=cfg)
            res = sub_analyzer.analyse_detections(
                detections=detections,
                image_name=image_name,
                verbose=verbose,
            )
            per_ruas_results.append(res)

        total_raw_all  = sum(r["total_raw"] for r in per_ruas_results)
        total_pce_all  = round(sum(r["total_pce"] for r in per_ruas_results), 2)
        total_capacity = round(sum(r["capacity"] for r in per_ruas_results), 1)
        if total_capacity > 0 and per_ruas_results:
            overall_or = round(
                sum(r["occupancy_ratio"] * r["capacity"] for r in per_ruas_results) / total_capacity, 1
            )
            overall_density = round(
                sum(r["density"] * r["capacity"] for r in per_ruas_results) / total_capacity, 1
            )
        else:
            overall_or = compute_occupancy_ratio(total_pce_all, total_capacity)
            overall_density = 0.0

        max_or         = max((r["occupancy_ratio"] for r in per_ruas_results), default=0.0)
        overall_status = classify_status(overall_or)

        status_rank = {"Free Flow": 0, "Moderate": 1, "Heavy": 2, "Congested": 3}
        worst_status = max(
            (r["status"] for r in per_ruas_results),
            key=lambda s: status_rank.get(s, 0),
            default="Free Flow",
        )

        return {
            "image"               : image_name,
            "num_ruas"            : len(road_configs),
            "per_ruas"            : per_ruas_results,
            "total_raw_all"       : total_raw_all,
            "total_pce_all"       : total_pce_all,
            "total_capacity"      : total_capacity,
            "overall_occupancy"   : overall_or,
            "max_occupancy"       : max_or,
            "overall_density"     : overall_density,
            "overall_status"      : overall_status,
            "worst_status"        : worst_status,
            "detections_full_img" : len(detections),
        }

    @staticmethod
    def predict_and_analyse(
        yolo_model   : Any,
        image_source : Union[str, Path, np.ndarray, Image.Image],
        road_configs : List[RoadConfig],
        conf         : float = 0.25,
        image_name   : str = "uploaded_image.jpg",
        verbose      : bool = False,
    ) -> Dict[str, Any]:
        """
        Pipeline end-to-end siap pakai untuk Streamlit:
        1. Menjalankan prediksi YOLOv11 pada gambar yang di-upload.
        2. Mengekstrak koordinat bounding box & kelas kendaraan.
        3. Menghitung metrik ROI, PCE, Capacity, Occupancy Ratio, Density, & Status
           (mendukung 1 ruas maupun 2 ruas).
        4. Menggambar visualisasi poligon ROI + bounding box ke gambar output.
        """
        if isinstance(image_source, (str, Path)):
            image_name = os.path.basename(str(image_source))
            img_bgr = cv2.imread(str(image_source))
            if img_bgr is None:
                raise FileNotFoundError(f"Gambar tidak ditemukan: {image_source}")
        elif isinstance(image_source, Image.Image):
            img_rgb = np.array(image_source.convert("RGB"))
            img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
        elif isinstance(image_source, np.ndarray):
            img_bgr = image_source.copy()
        else:
            raise TypeError("image_source harus berupa path, PIL.Image, atau numpy.ndarray (BGR).")

        # Prediksi YOLOv11 satu kali untuk seluruh gambar
        results    = yolo_model.predict(source=img_bgr, conf=conf, verbose=False)
        detections = extract_yolo_detections(results[0]) if results else []

        # Analisis metrik per ruas (1 ruas atau 2 ruas)
        analysis = TrafficAnalyzer.analyse_multi_ruas(
            detections   = detections,
            road_configs = road_configs,
            image_name   = image_name,
            verbose      = verbose,
        )

        # Gambar overlay ROI & bounding box
        annotated_bgr = draw_traffic_overlay(
            image_bgr    = img_bgr,
            all_detections = detections,
            road_configs = road_configs,
            road_results = analysis["per_ruas"],
        )
        annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)

        analysis["detections"]    = detections
        analysis["annotated_bgr"] = annotated_bgr
        analysis["annotated_rgb"] = annotated_rgb
        return analysis

    def analyse_batch(
        self,
        pairs        : List[Tuple[str, str]],
        verbose_each : bool = False,
        show_summary : bool = True,
    ) -> pd.DataFrame:
        """Analyse a list of (image_path, label_path) pairs."""
        self._records = []
        total = len(pairs)
        print(f"Starting analysis of {total} images...\n")

        for idx, (img_path, lbl_path) in enumerate(pairs, 1):
            name   = os.path.basename(img_path)
            result = self.analyse_image(img_path, lbl_path, verbose=verbose_each)
            print(f"  [{idx:>3}/{total}] {name:<50} "
                  f"| {result['total_raw']:>2} veh "
                  f"| OR: {result['occupancy_ratio']:>5.1f}% "
                  f"| {result['status']}")

        export_rows = [
            {k: v for k, v in r.items() if k not in ("per_class", "filtered_detections")}
            for r in self._records
        ]
        df = pd.DataFrame(export_rows)

        if show_summary and len(df) > 0:
            print_summary_report(df, self.road_config)

        self._export(df)
        return df

    def analyse_from_folder(
        self,
        folder_path  : str,
        verbose_each : bool = False,
        show_summary : bool = True,
    ) -> pd.DataFrame:
        """Analyse all images in an extracted dataset folder."""
        pairs = find_image_label_pairs(folder_path)
        return self.analyse_batch(pairs, verbose_each, show_summary)

    def _export(self, df: pd.DataFrame):
        """Save results to CSV and/or JSON if enabled."""
        if df.empty:
            return
        os.makedirs(self.output_dir, exist_ok=True)
        safe_name = (
            self.road_config.road_name.replace(" ", "_")
            .replace("—", "-")
            .replace("/", "-")
        )
        if self.export_csv:
            csv_path = os.path.join(self.output_dir, f"{safe_name}_results.csv")
            df.to_csv(csv_path, index=False)
            print(f"[OK] CSV saved -> {csv_path}")

        if self.export_json:
            json_path = os.path.join(self.output_dir, f"{safe_name}_results.json")
            clean_records = [
                {k: v for k, v in r.items() if k != "filtered_detections"}
                for r in self._records
            ]
            with open(json_path, "w", encoding="utf-8") as f:
                json.dump(clean_records, f, indent=2)
            print(f"[OK] JSON saved -> {json_path}")

    def save_as_pickle(self, df: pd.DataFrame):
        """Save analysis results and RoadConfig as Pickle files."""
        os.makedirs(self.output_dir, exist_ok=True)
        safe_name = (
            self.road_config.road_name.replace(" ", "_")
            .replace("—", "-")
            .replace("/", "-")
        )
        df_pickle_path = os.path.join(self.output_dir, f"{safe_name}_results.pkl")
        with open(df_pickle_path, "wb") as f:
            pickle.dump(df, f)
        print(f"[OK] Pickle DataFrame saved -> {df_pickle_path}")


# ─────────────────────────────────────────────────────────────
# PART I — CONTOH PENGGUNAAN LOKAL (1 RUAS & 2 RUAS + YOLOv11)
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    from ultralytics import YOLO

    base_bundle = Path(__file__).resolve().parent
    # Jika dijalankan dari subfolder code/, naik satu level ke full code yolo/
    if base_bundle.name.lower() == "code":
        base_bundle = base_bundle.parent
    workspace_dir = base_bundle.parent

    # Pilih model YOLOv11 terbaik hasil training Copy-Paste (fallback ke baseline / base)
    weight_candidates = [
        base_bundle / "weights" / "copypaste_best.pt",
        base_bundle / "weights" / "baseline_best.pt",
        base_bundle / "weights" / "yolo11n.pt",
    ]
    model_path = next((p for p in weight_candidates if p.exists()), None)

    test_img_dir = workspace_dir / "split_dataset" / "test" / "images"
    sample_imgs  = sorted(test_img_dir.glob("*.jpg")) if test_img_dir.exists() else []

    print("=" * 62)
    print("  SURABAYA TRAFFIC CONGESTION & MULTI-ROI DEMO")
    print("=" * 62)

    if model_path and sample_imgs:
        yolo_model  = YOLO(str(model_path))
        sample_path = sample_imgs[0]
        print(f"  Model YOLOv11 : {model_path.name}")
        print(f"  Sample Image  : {sample_path.name}")

        # Contoh simulasi Jalan 2 Ruas (Ruas Kiri & Ruas Kanan dipisah median tengah)
        roi_kiri, roi_kanan = build_dual_carriageway_rois(
            y_top=0.32,
            y_bottom=0.95,
            median_top_x=0.53,
            median_bottom_x=0.52,
            median_gap=0.06,
            left_edge_top_x=0.22,
            left_edge_bot_x=0.00,
            right_edge_top_x=0.85,
            right_edge_bot_x=1.00,
        )

        ruas_kiri = RoadConfig(
            road_name="Ruas Kiri",
            road_width_m=10.5,
            num_lanes=3,
            visible_length_m=40.0,
            roi_polygon=roi_kiri,
        )
        ruas_kanan = RoadConfig(
            road_name="Ruas Kanan",
            road_width_m=10.5,
            num_lanes=3,
            visible_length_m=40.0,
            roi_polygon=roi_kanan,
        )

        output = TrafficAnalyzer.predict_and_analyse(
            yolo_model=yolo_model,
            image_source=sample_path,
            road_configs=[ruas_kiri, ruas_kanan],
            conf=0.25,
            verbose=True,
        )

        print(f"\n  [REKAP GABUNGAN 2 RUAS]")
        print(f"  Total Kendaraan ( dalam ROI ) : {output['total_raw_all']} unit")
        print(f"  Total PCE Gabungan            : {output['total_pce_all']:.2f} SMP")
        print(f"  Kapasitas Total               : {output['total_capacity']:.1f} SMP")
        print(f"  Occupancy Ratio Rata-rata     : {output['overall_occupancy']:.1f}%")
        print(f"  Status Ruas Terpadat          : {output['worst_status']}")
        print("=" * 62)
    else:
        print("  [INFO] Modul berhasil dimuat dan siap di-import ke Streamlit.")
        