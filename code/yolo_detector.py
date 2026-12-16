# -*- coding: utf-8 -*-
"""Modul 1: YOLOv11 Vehicle Detector (`yolo_detector.py`)

Bertugas memuat bobot model YOLOv11 (.pt) dan menjalankan deteksi kendaraan
(Bus, Car, Motorcycle, Truck) pada citra jalan raya untuk dikirimkan ke
modul perhitungan ROI & kemacetan (`traffic_congestion.py`).

Dilengkapi fitur **COCO-Assisted Recall Fusion** (sesuai Tabel 3.5 Pre-Thesis:
YOLOv11n Pretrained COCO + Copy-Paste Augmentation):
- Detektor utama tetap `copypaste_best.pt` (prioritas penuh untuk klasifikasi
  Bus, Truck, Car, dan Motorcycle khas jalan raya Indonesia).
- Secara otomatis menggabungkan (*Non-Maximum Suppression / NMS Fusion*) deteksi
  pendukung dari bobot 100-epoch (`train7`/`train6`) dan Pretrained COCO (`yolo11n.pt`)
  untuk menangkap antrean mobil & sepeda motor di barisan tengah–belakang yang
  sebelumnya terlewat akibat *sparse annotation* pada pelabelan manual.
"""

import time
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple, Union

import cv2
import numpy as np
from PIL import Image
from ultralytics import YOLO

CLASS_NAMES: Dict[int, str] = {
    0: "Bus",
    1: "Car",
    2: "Motorcycle",
    3: "Truck",
}

NAME_TO_TARGET_ID: Dict[str, int] = {
    "bus": 0,
    "car": 1,
    "motorcycle": 2,
    "motorbike": 2,
    "bicycle": 2,
    "truck": 3,
}


def get_available_weights(bundle_dir: Optional[Path] = None) -> Dict[str, Path]:
    """
    Mengembalikan daftar bobot model YOLOv11 (.pt) yang tersedia di folder weights/ dan runs/.
    """
    if bundle_dir is None:
        bundle_dir = Path(__file__).resolve().parent.parent

    weights_dir = bundle_dir / "weights"
    workspace_dir = bundle_dir.parent
    candidates = {
        "YOLOv11 Copy-Paste (Best + Recall Fusion)": weights_dir / "copypaste_best.pt",
        "YOLOv11 100-Epoch (train7 - mAP 91.1%)": workspace_dir / "runs" / "detect" / "train7" / "weights" / "best.pt",
        "YOLOv11s (train6 - mAP 89.3%)": workspace_dir / "runs" / "detect" / "train6" / "weights" / "best.pt",
        "YOLOv11 Baseline (Best)": weights_dir / "baseline_best.pt",
        "YOLOv11n Pretrained (COCO Umum)": weights_dir / "yolo11n.pt",
    }
    return {label: path for label, path in candidates.items() if path.exists()}


def _xywh_to_xyxy(cx: float, cy: float, w: float, h: float) -> Tuple[float, float, float, float]:
    """Konversi koordinat pusat (cx, cy, w, h) ke (x1, y1, x2, y2)."""
    half_w, half_h = w / 2.0, h / 2.0
    return cx - half_w, cy - half_h, cx + half_w, cy + half_h


def _compute_iou_and_containment(det_a: Dict[str, Any], det_b: Dict[str, Any]) -> Tuple[float, float]:
    """
    Menghitung (IoU, max_containment) antara dua kotak deteksi ternormalisasi.
    `max_containment` adalah rasio irisan terhadap luas kotak yang lebih kecil,
    berguna agar kotak bagian dalam kendaraan tidak terduplikasi oleh model pendukung.
    """
    ax1, ay1, ax2, ay2 = _xywh_to_xyxy(det_a["cx_norm"], det_a["cy_norm"], det_a["w_norm"], det_a["h_norm"])
    bx1, by1, bx2, by2 = _xywh_to_xyxy(det_b["cx_norm"], det_b["cy_norm"], det_b["w_norm"], det_b["h_norm"])

    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter_w = max(0.0, ix2 - ix1)
    inter_h = max(0.0, iy2 - iy1)
    inter_area = inter_w * inter_h
    if inter_area <= 0.0:
        return 0.0, 0.0

    area_a = max(1e-9, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1e-9, (bx2 - bx1) * (by2 - by1))
    union_area = area_a + area_b - inter_area
    iou = inter_area / max(1e-9, union_area)
    containment = inter_area / min(area_a, area_b)
    return iou, containment


def _is_duplicate_box(candidate: Dict[str, Any], accepted: List[Dict[str, Any]], iou_thresh: float = 0.36) -> bool:
    """
    Periksa apakah `candidate` dari model pendukung tumpang-tindih dengan kotak
    yang sudah diterima dari model utama.
    """
    for acc in accepted:
        iou, cont = _compute_iou_and_containment(candidate, acc)
        # Jika tumpang tindih signifikan (IoU >= iou_thresh) atau salah satu kotak
        # berada >= 62% di dalam kotak kendaraan lain, anggap objek yang sama
        if iou >= iou_thresh or cont >= 0.62:
            return True
        # Untuk kelas yang sama dengan jarak titik pusat sangat dekat
        if candidate["class_id"] == acc["class_id"]:
            dx = abs(candidate["cx_norm"] - acc["cx_norm"])
            dy = abs(candidate["cy_norm"] - acc["cy_norm"])
            min_w = min(candidate["w_norm"], acc["w_norm"])
            min_h = min(candidate["h_norm"], acc["h_norm"])
            if dx < min_w * 0.45 and dy < min_h * 0.45:
                return True
    return False


class YOLOVehicleDetector:
    """
    Wrapper deteksi kendaraan berbasis Ultralytics YOLOv11 dengan dukungan
    COCO-Assisted Recall Fusion agar mobil & motor di antrean belakang tetap
    terdeteksi secara menyeluruh.
    """

    def __init__(self, model_path: Union[str, Path], enable_recall_fusion: bool = True):
        self.model_path = Path(model_path).resolve()
        if not self.model_path.exists():
            raise FileNotFoundError(f"Bobot model YOLOv11 tidak ditemukan: {self.model_path}")
        self.model = YOLO(str(self.model_path))
        self.enable_recall_fusion = enable_recall_fusion

        # Muat model pendukung (100-epoch custom & Pretrained COCO backbone)
        # hanya jika model utama adalah model custom yang terdampak sparse annotation
        self.aux_custom_models: List[YOLO] = []
        self.coco_prior_model: Optional[YOLO] = None

        if self.enable_recall_fusion and self.model_path.name != "yolo11n.pt":
            bundle_dir = Path(__file__).resolve().parent.parent
            workspace_dir = bundle_dir.parent

            aux_custom_paths = [
                workspace_dir / "runs" / "detect" / "train7" / "weights" / "best.pt",
                workspace_dir / "runs" / "detect" / "train6" / "weights" / "best.pt",
            ]
            for ap in aux_custom_paths:
                if ap.exists() and ap.resolve() != self.model_path:
                    try:
                        self.aux_custom_models.append(YOLO(str(ap)))
                    except Exception:
                        pass

            coco_path = bundle_dir / "weights" / "yolo11n.pt"
            if not coco_path.exists():
                coco_path = workspace_dir / "yolo11n.pt"
            if coco_path.exists() and coco_path.resolve() != self.model_path:
                try:
                    self.coco_prior_model = YOLO(str(coco_path))
                except Exception:
                    self.coco_prior_model = None

    @staticmethod
    def _to_bgr(image_source: Union[str, Path, np.ndarray, Image.Image]) -> np.ndarray:
        """Konversi berbagai tipe input gambar menjadi array OpenCV BGR."""
        if isinstance(image_source, (str, Path)):
            img_bgr = cv2.imread(str(image_source))
            if img_bgr is None:
                raise FileNotFoundError(f"Gagal membaca gambar: {image_source}")
            return img_bgr
        if isinstance(image_source, Image.Image):
            img_rgb = np.array(image_source.convert("RGB"))
            return cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
        if isinstance(image_source, np.ndarray):
            return image_source.copy()
        raise TypeError("image_source harus berupa path file, PIL.Image, atau numpy.ndarray.")

    @staticmethod
    def _apply_clahe_bgr(img_bgr: np.ndarray) -> np.ndarray:
        """Meningkatkan kontras lokal kanal pencahayaan (LAB) untuk citra hujan/berkabut."""
        lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
        return cv2.cvtColor(cv2.merge([clahe.apply(l_ch), a_ch, b_ch]), cv2.COLOR_LAB2BGR)

    @staticmethod
    def _extract_vehicle_boxes(
        yolo_model: YOLO,
        infer_bgr: np.ndarray,
        base_conf: float,
        iou: float,
        moto_conf_factor: float = 0.65,
        imgsz: int = 640,
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """
        Menjalankan 1 model YOLO dan mengekstrak:
        - `vehicles`: daftar deteksi (Bus, Car, Motorcycle, Truck)
        - `rider_candidates`: khusus model COCO, deteksi `person` berpostur pengendara motor
          di tengah jalan untuk membantu deteksi motor yang buram/terhalang dari belakang.
        """
        low_conf = max(0.10, round(base_conf * moto_conf_factor, 3))
        results = yolo_model.predict(
            source=infer_bgr,
            conf=low_conf,
            iou=iou,
            imgsz=imgsz,
            verbose=False,
        )
        vehicles: List[Dict[str, Any]] = []
        rider_candidates: List[Dict[str, Any]] = []
        model_names = getattr(yolo_model, "names", CLASS_NAMES)

        boxes = results[0].boxes if results else None
        if boxes is not None and len(boxes) > 0:
            def _to_np(val: Any) -> np.ndarray:
                cpu_fn = getattr(val, "cpu", None)
                return np.asarray(cpu_fn().numpy()) if callable(cpu_fn) else np.asarray(val)

            cls_list = _to_np(boxes.cls).astype(int).tolist()
            conf_list = _to_np(boxes.conf).astype(float).tolist()
            xywhn_list = _to_np(boxes.xywhn).astype(float).tolist()

            for raw_cls_id, score, (cx, cy, bw, bh) in zip(cls_list, conf_list, xywhn_list):
                if isinstance(model_names, dict):
                    raw_name = str(model_names.get(raw_cls_id, "")).strip().lower()
                elif isinstance(model_names, (list, tuple)) and 0 <= raw_cls_id < len(model_names):
                    raw_name = str(model_names[raw_cls_id]).strip().lower()
                else:
                    raw_name = ""
                target_cls_id = NAME_TO_TARGET_ID.get(raw_name)

                if target_cls_id is not None:
                    # Kelas Motorcycle memiliki proporsi data latih terkecil (9.2%),
                    # sehingga diberikan ambang confidence sedikit lebih inklusif
                    req_conf = low_conf if target_cls_id == 2 else base_conf
                    if score < req_conf:
                        continue
                    vehicles.append({
                        "class_id": int(target_cls_id),
                        "class_name": CLASS_NAMES[target_cls_id],
                        "cx_norm": float(cx),
                        "cy_norm": float(cy),
                        "w_norm": float(bw),
                        "h_norm": float(bh),
                        "conf": round(float(score), 4),
                    })
                elif raw_name == "person" and score >= max(0.12, low_conf):
                    # Simpan kandidat pengendara motor (postur vertikal kompak di badan jalan)
                    if 0.02 <= bw <= 0.16 and 0.07 <= bh <= 0.46 and bh >= bw * 1.15:
                        if 0.12 <= cx <= 0.88 and 0.18 <= cy <= 0.94:
                            rider_candidates.append({
                                "class_id": 2,
                                "class_name": "Motorcycle",
                                "cx_norm": float(cx),
                                "cy_norm": float(min(0.96, cy + bh * 0.08)),
                                "w_norm": float(bw * 1.05),
                                "h_norm": float(min(0.48, bh * 1.15)),
                                "conf": round(float(score), 4),
                            })

        # Urutkan dari confidence tertinggi
        vehicles.sort(key=lambda d: d["conf"], reverse=True)
        rider_candidates.sort(key=lambda d: d["conf"], reverse=True)
        return vehicles, rider_candidates

    def detect(
        self,
        image_source: Union[str, Path, np.ndarray, Image.Image],
        conf: float = 0.25,
        iou: float = 0.45,
        use_recall_fusion: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """
        Menjalankan inferensi YOLOv11 pada 1 gambar dan mengekstrak daftar kendaraan.
        """
        img_bgr = self._to_bgr(image_source)
        h, w = img_bgr.shape[:2]
        infer_bgr = img_bgr
        if max(h, w) < 640:
            scale = 640.0 / float(max(h, w))
            infer_bgr = cv2.resize(
                img_bgr,
                (int(round(w * scale)), int(round(h * scale))),
                interpolation=cv2.INTER_CUBIC,
            )

        fusion_active = self.enable_recall_fusion if use_recall_fusion is None else use_recall_fusion

        t0 = time.perf_counter()

        # 1. Deteksi Utama dari model yang dipilih (mis. copypaste_best.pt)
        primary_dets, primary_riders = self._extract_vehicle_boxes(
            self.model, infer_bgr, base_conf=conf, iou=iou, moto_conf_factor=0.65
        )
        accepted: List[Dict[str, Any]] = []
        for d in primary_dets:
            if not _is_duplicate_box(d, accepted, iou_thresh=iou):
                accepted.append(d)

        # 2. COCO-Assisted & 100-Epoch Recall Fusion (mengisi mobil & motor yang terlewat)
        if fusion_active and (self.aux_custom_models or self.coco_prior_model is not None):
            # 2a. Gabungkan deteksi dari model custom 100-epoch (train7 / train6)
            for aux_m in self.aux_custom_models:
                aux_dets, _ = self._extract_vehicle_boxes(
                    aux_m, infer_bgr, base_conf=conf, iou=iou, moto_conf_factor=0.65
                )
                for cand in aux_dets:
                    if not _is_duplicate_box(cand, accepted, iou_thresh=0.36):
                        accepted.append(cand)

            # 2b. Gabungkan deteksi dari Pretrained COCO Backbone (yolo11n.pt)
            # Gunakan peningkatan kontras CLAHE + imgsz=960 untuk menangkap mobil di jalan berkabut/hujan
            if self.coco_prior_model is not None:
                clahe_bgr = self._apply_clahe_bgr(infer_bgr)
                coco_dets, coco_riders = self._extract_vehicle_boxes(
                    self.coco_prior_model,
                    clahe_bgr,
                    base_conf=max(0.12, conf * 0.67),
                    iou=iou,
                    moto_conf_factor=0.80,
                    imgsz=960,
                )
                for cand in coco_dets:
                    if not _is_duplicate_box(cand, accepted, iou_thresh=0.34):
                        accepted.append(cand)

                # Jika pada gambar sudah terdeteksi minimal 1 Motorcycle, gunakan
                # kandidat pengendara motor (rider) di lajur tengah yang terhalang dari belakang
                has_motorcycle = any(d["class_id"] == 2 for d in accepted)
                if has_motorcycle:
                    for r_cand in coco_riders:
                        if not _is_duplicate_box(r_cand, accepted, iou_thresh=0.25):
                            accepted.append(r_cand)
        elif primary_riders and any(d["class_id"] == 2 for d in accepted):
            for r_cand in primary_riders:
                if not _is_duplicate_box(r_cand, accepted, iou_thresh=0.25):
                    accepted.append(r_cand)

        inference_ms = (time.perf_counter() - t0) * 1000.0

        raw_counts: Dict[str, int] = {name: 0 for name in CLASS_NAMES.values()}
        for d in accepted:
            raw_counts[d["class_name"]] += 1

        return {
            "image_bgr": img_bgr,
            "detections": accepted,
            "raw_counts": raw_counts,
            "total_full_img": len(accepted),
            "inference_ms": round(inference_ms, 2),
        }
