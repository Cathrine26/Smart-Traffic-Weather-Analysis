# -*- coding: utf-8 -*-
"""Modul Klasifikasi Cuaca Jalan Raya Berbasis MobileNetV2 (`klasifikasi_cuaca_2.py`)

Pipeline end-to-end klasifikasi kondisi cuaca ('No Rain' vs 'Rain') menggunakan
dataset yang sama dengan deteksi kendaraan YOLOv11 (`split_dataset`: train, val, test).

Alur Eksekusi Manual (End-to-End):
    1. Scan citra asli dari `split_dataset/{train,val,test}/images`
    2. Ekstraksi fitur visual meteorologis & Auto-Labeling ('No Rain' / 'Rain')
    3. Penyusunan struktur folder Keras dengan mempertahankan split asli (`train`/`val`/`test`)
    4. Transfer Learning MobileNetV2:
       - Phase 1: Classifier head (backbone frozen, default 10 epoch)
       - Phase 2: Fine-tuning 30 layer teratas MobileNetV2 (default 10 epoch)
    5. Evaluasi pada Validation & Test Set, penyimpanan bobot ke `weights/`,
       grafik & CSV ke `runs_artifacts/weather_mobilenetv2/`, serta laporan ke
       `reports/weather_evaluation_report.txt`.

Juga menyediakan class `WeatherClassifier` untuk inferensi 1 gambar saat nanti
diintegrasikan ke dashboard Streamlit.
"""

import os
import re
import sys
import json
import time
import glob
import shutil
import zipfile
import argparse
import warnings
from pathlib import Path
from typing import List, Tuple, Dict, Optional

import numpy as np
import pandas as pd

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    plt = None

try:
    import seaborn as sns  # type: ignore[import-not-found]
except ImportError:
    sns = None

warnings.filterwarnings("ignore")

from PIL import Image, ImageFilter

# ── TensorFlow / Keras imports ────────────────────────────────
import tensorflow as tf
from keras.applications import MobileNetV2
from keras.models import Model, load_model
from keras.layers import (
    Dense, GlobalAveragePooling2D, Dropout, BatchNormalization, Input
)
from tensorflow.keras.preprocessing.image import ImageDataGenerator  # type: ignore[import-not-found]
from keras.callbacks import (
    ModelCheckpoint, EarlyStopping, ReduceLROnPlateau, CSVLogger
)
from keras.optimizers import Adam
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)
from sklearn.model_selection import train_test_split

# ── Reproducibility ───────────────────────────────────────────
SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

# ── Global constants ──────────────────────────────────────────
IMG_SIZE      = (224, 224)        # MobileNetV2 native input size
BATCH_SIZE    = 32                # Optimal untuk vektorisasi CPU maupun GPU lokal
PHASE1_EPOCHS = 10                # Default epoch Phase 1 (frozen backbone)
PHASE2_EPOCHS = 10                # Default epoch Phase 2 (fine-tuning top 30 layers)
LR            = 1e-4              # Initial learning rate (Phase 1)
CLASS_NAMES   = ["No Rain", "Rain"]


def resolve_project_paths() -> Tuple[Path, Path]:
    """
    Menentukan path `bundle_dir` (`full code yolo`) dan `workspace_dir` (`skirpsi`)
    secara otomatis baik saat script dijalankan dari `full code yolo/` maupun
    dari `full code yolo/code/`.
    """
    here = Path(__file__).resolve().parent
    bundle_dir = here.parent if here.name.lower() == "code" else here
    workspace_dir = bundle_dir.parent
    return bundle_dir, workspace_dir


def extract_video_key(filename: str) -> str:
    """
    Mengekstrak identitas rekaman video CCTV asli dari nama file frame di `split_dataset`.
    """
    fn = re.sub(r"^.*[0-9a-f]{8}-", "", filename)
    fn = re.sub(r"_\d+_frame_\d+\.[^.]+$", "", fn)
    fn = re.sub(r"_frame_\d+\.[^.]+$", "", fn)
    fn = os.path.splitext(fn)[0]
    return fn


def _longest_true_span(mask: np.ndarray) -> Tuple[int, int]:
    padded = np.concatenate([[False], mask, [False]])
    diffs = np.diff(padded.astype(int))
    starts = np.where(diffs == 1)[0]
    ends = np.where(diffs == -1)[0]
    if len(starts) == 0:
        return 0, len(mask)
    idx = int(np.argmax(ends - starts))
    return int(starts[idx]), int(ends[idx])


def crop_black_borders(pil_img: Image.Image) -> Image.Image:
    """
    Memotong bingkai hitam (letterbox / portrait phone screen recording) secara otomatis
    agar MobileNetV2 hanya melihat area jalan raya & langit CCTV yang sebenarnya.
    Citra landscape penuh tidak akan terpotong.
    """
    arr = np.array(pil_img.convert("L"), dtype=np.float32)
    h, w = arr.shape
    row_active = (arr.mean(axis=1) > 15.0) & ((arr > 25.0).mean(axis=1) > 0.25)
    y0, y1 = _longest_true_span(row_active)
    sub = arr[y0:y1, :] if (y1 - y0) >= 0.20 * h else arr
    col_active = (sub.mean(axis=0) > 15.0) & ((sub > 25.0).mean(axis=0) > 0.25)
    x0, x1 = _longest_true_span(col_active)

    if (y1 - y0) < 0.20 * h or (x1 - x0) < 0.20 * w:
        return pil_img
    if (y1 - y0) > 0.95 * h and (x1 - x0) > 0.95 * w:
        return pil_img
    return pil_img.crop((x0, y0, x1, y1))


# ─────────────────────────────────────────────────────────────
# PART A — FEATURE EXTRACTION FOR AUTO-LABELING
# ─────────────────────────────────────────────────────────────

def extract_weather_features(image_path: str) -> Optional[Dict]:
    """
    Extract visual features from a CCTV road image that are
    indicative of rain vs no-rain conditions.

    Features
    --------
    brightness    : Mean pixel intensity (0–255).
                    Rain → overcast → darker image overall.
    dark_ratio    : Fraction of pixels with intensity < 85.
                    Rain scenes have more dark/shadow regions.
    blur_score    : Variance of the Laplacian edge map.
                    Rain/fog → reduced sharpness → lower variance.
    saturation    : Mean HSV saturation.
                    Overcast/rain → desaturated, grayish tones.
    bot_brightness: Mean brightness of the bottom 40% of the image
                    (road surface area). Wet roads reflect light
                    differently and may appear darker.
    contrast      : Standard deviation of grayscale pixel values.
    rg_diff       : Mean absolute difference between R and G channels.
                    Sunny scenes tend to have warmer colour cast.
    """
    try:
        img  = Image.open(image_path).convert("RGB")
        gray = img.convert("L")
        arr  = np.array(img,  dtype=np.float32)
        garr = np.array(gray, dtype=np.float32)

        # Basic brightness
        brightness = float(garr.mean())
        dark_ratio = float((garr < 85).mean())
        contrast   = float(garr.std())

        # Blurriness: edge-map variance (Laplacian proxy)
        edges      = np.array(gray.filter(ImageFilter.FIND_EDGES), dtype=np.float32)
        blur_score = float(edges.var())

        # Saturation: (max_channel - min_channel) / max_channel
        r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
        cmax     = np.maximum(np.maximum(r, g), b)
        cmin     = np.minimum(np.minimum(r, g), b)
        saturation = float(((cmax - cmin) / (cmax + 1e-6)).mean())

        # Bottom 40% brightness (road surface)
        h = garr.shape[0]
        bot_brightness = float(garr[int(h * 0.6):, :].mean())

        # R–G colour difference
        rg_diff = float(np.abs(r - g).mean())

        return {
            "brightness"    : brightness,
            "dark_ratio"    : dark_ratio,
            "contrast"      : contrast,
            "blur_score"    : blur_score,
            "saturation"    : saturation,
            "bot_brightness": bot_brightness,
            "rg_diff"       : rg_diff,
        }
    except Exception as e:
        print(f"  [WARN] Feature extraction failed for {image_path}: {e}")
        return None


def _compute_rain_scores(df: pd.DataFrame, ref_mask: Optional[pd.Series] = None) -> pd.DataFrame:
    """
    Menghitung skor komposit hujan (`rain_score`) dan label ('Rain' / 'No Rain').
    Jika `ref_mask` diberikan (mis. `df['split'] == 'train'`), batas min/max
    dihitung hanya dari data train agar tidak terjadi data leakage ke val/test.
    """
    ref_df = df[ref_mask] if (ref_mask is not None and ref_mask.any()) else df

    b_min, b_max = ref_df["brightness"].min(), ref_df["brightness"].max()
    df["brightness_score"] = np.clip(
        1.0 - (df["brightness"] - b_min) / (b_max - b_min + 1e-6), 0.0, 1.0
    )

    s_min, s_max = ref_df["saturation"].min(), ref_df["saturation"].max()
    df["saturation_score"] = np.clip(
        1.0 - (df["saturation"] - s_min) / (s_max - s_min + 1e-6), 0.0, 1.0
    )

    bb_min, bb_max = ref_df["bot_brightness"].min(), ref_df["bot_brightness"].max()
    df["bot_score"] = np.clip(
        1.0 - (df["bot_brightness"] - bb_min) / (bb_max - bb_min + 1e-6), 0.0, 1.0
    )

    # Composite rain score (Garg & Nayar, 2007; Roser & Moosmann, 2008)
    df["rain_score"] = (
        0.45 * df["brightness_score"] +   # strongest indicator (overcast sky)
        0.25 * df["dark_ratio"]       +   # dark/shadow pixel ratio
        0.15 * df["saturation_score"] +   # desaturated grayish tones
        0.15 * df["bot_score"]            # darker wet road surface
    )

    df["label"] = df["rain_score"].apply(
        lambda s: "Rain" if s >= 0.50 else "No Rain"
    )
    return df


def auto_label_images(image_paths: List[str]) -> pd.DataFrame:
    """
    Automatically label each image as 'Rain' or 'No Rain' using
    a multi-feature rule-based classifier grounded in meteorological
    image analysis literature (Garg & Nayar, 2007; Roser & Moosmann, 2008).
    """
    total = len(image_paths)
    print(f"  Extracting visual features from {total} images...")
    records = []
    for idx, path in enumerate(image_paths, start=1):
        feats = extract_weather_features(path)
        if feats is None:
            continue
        feats["image_path"] = path
        feats["filename"]   = os.path.basename(path)
        records.append(feats)
        if idx % 500 == 0 or idx == total:
            print(f"    Processed {idx:>4}/{total} images...")

    df = pd.DataFrame(records)
    df = _compute_rain_scores(df)

    counts = df["label"].value_counts()
    print("\n  Auto-label results:")
    print(f"    No Rain : {counts.get('No Rain', 0):>4} images")
    print(f"    Rain    : {counts.get('Rain',    0):>4} images")
    print(f"    Total   : {len(df):>4} images")
    print("\n  Feature statistics:")
    print(df[["brightness", "dark_ratio", "saturation", "rain_score"]].describe().round(3).to_string())

    return df


def auto_label_yolo_splits(yolo_dataset_dir: Path) -> pd.DataFrame:
    """
    Mengekstrak fitur visual dan melakukan auto-labeling ('No Rain' / 'Rain')
    langsung dari dataset YOLO (`split_dataset/{train,val,test}/images`),
    sambil mempertahankan pembagian `split` asli tanpa kebocoran statistik test set.
    """
    split_records: List[Tuple[str, Path]] = []
    exts = (".jpg", ".jpeg", ".png")

    for split_name in ["train", "val", "test"]:
        img_dir = yolo_dataset_dir / split_name / "images"
        if not img_dir.exists():
            raise FileNotFoundError(f"Folder gambar split '{split_name}' tidak ditemukan: {img_dir}")
        files = sorted([p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in exts])
        for p in files:
            split_records.append((split_name, p))

    total = len(split_records)
    print(f"  Extracting visual features from {total} images across train/val/test...")
    records = []
    t0 = time.time()

    for idx, (split_name, path_obj) in enumerate(split_records, start=1):
        feats = extract_weather_features(str(path_obj))
        if feats is None:
            continue
        feats["split"]      = split_name
        feats["image_path"] = str(path_obj)
        feats["filename"]   = path_obj.name
        records.append(feats)

        if idx % 500 == 0 or idx == total:
            elapsed = time.time() - t0
            print(f"    [{idx:>4}/{total}] fitur terekstrak ({elapsed:.1f}s)")

    df = pd.DataFrame(records)
    # Normalisasi dihitung dari split 'train' saja agar evaluasi val/test bebas data leakage
    df = _compute_rain_scores(df, ref_mask=(df["split"] == "train"))

    counts = df["label"].value_counts()
    print("\n  Auto-label overall summary:")
    print(f"    No Rain : {counts.get('No Rain', 0):>4} images ({counts.get('No Rain', 0)/len(df)*100:.1f}%)")
    print(f"    Rain    : {counts.get('Rain',    0):>4} images ({counts.get('Rain', 0)/len(df)*100:.1f}%)")
    print(f"    Total   : {len(df):>4} images")

    print("\n  Per-split auto-label breakdown:")
    for sp in ["train", "val", "test"]:
        sub = df[df["split"] == sp]
        n_rain = int((sub["label"] == "Rain").sum())
        n_norain = int((sub["label"] == "No Rain").sum())
        print(f"    {sp.capitalize():<5} : {len(sub):>4} images  (No Rain: {n_norain:>4}, Rain: {n_rain:>4})")

    print("\n  Feature statistics:")
    print(df[["brightness", "dark_ratio", "saturation", "rain_score"]].describe().round(3).to_string())

    return df


# ─────────────────────────────────────────────────────────────
# PART B — MANUAL LABELING MAPPER & DATASET BUILDER
# ─────────────────────────────────────────────────────────────

def load_manual_labels_for_yolo_splits(
    yolo_dataset_dir: Path,
    manual_labeling_dir: Path,
) -> pd.DataFrame:
    """
    Membaca hasil pemindahan manual 63 gambar sampel di `weather_manual_labeling/{Rain,No Rain}`
    lalu memetakan label ground-truth tersebut ke seluruh 4.664 citra pada `split_dataset`
    (`train`, `val`, `test`).
    """
    mapping_json = manual_labeling_dir / "video_group_mapping.json"
    if not mapping_json.exists():
        raise FileNotFoundError(
            f"File pemetaan sampel tidak ditemukan: {mapping_json}\n"
            f"Jalankan `extract_weather_samples.py` terlebih dahulu."
        )

    with open(mapping_json, "r", encoding="utf-8") as f:
        mapping_records = json.load(f)

    # Cari subfolder Rain dan No Rain (case-insensitive)
    rain_dir = None
    norain_dir = None
    for sub in manual_labeling_dir.iterdir():
        if sub.is_dir():
            low = sub.name.strip().lower().replace("_", " ")
            if low == "rain":
                rain_dir = sub
            elif low in ("no rain", "norain"):
                norain_dir = sub

    if rain_dir is None or norain_dir is None:
        raise FileNotFoundError(
            f"Subfolder 'Rain' dan 'No Rain' harus ada di dalam: {manual_labeling_dir}"
        )

    def collect_sample_ids(folder: Path) -> Dict[str, str]:
        found = {}
        for p in folder.iterdir():
            if p.is_file() and p.name.startswith("sample_"):
                sid = p.name.split("__")[0]  # mis. 'sample_01'
                found[sid] = p.name
        return found

    rain_samples   = collect_sample_ids(rain_dir)
    norain_samples = collect_sample_ids(norain_dir)
    unmoved_root   = collect_sample_ids(manual_labeling_dir)

    video_key_to_label: Dict[str, str] = {}
    missing_samples: List[str] = []

    for rec in mapping_records:
        sid  = rec["sample_id"]
        vkey = rec["video_key"]
        if sid in rain_samples:
            video_key_to_label[vkey] = "Rain"
        elif sid in norain_samples:
            video_key_to_label[vkey] = "No Rain"
        else:
            missing_samples.append(rec["sample_filename"])

    if missing_samples:
        preview = "\n    - ".join(missing_samples[:10])
        extra = f"\n    ... dan {len(missing_samples) - 10} sampel lainnya." if len(missing_samples) > 10 else ""
        raise RuntimeError(
            f"\n[BELUM SELESAI DILABELI] Masih ada {len(missing_samples)} dari {len(mapping_records)} "
            f"gambar sampel di '{manual_labeling_dir}' yang belum dipindahkan ke subfolder 'Rain' atau 'No Rain' "
            f"(saat ini di Rain: {len(rain_samples)}, di No Rain: {len(norain_samples)}, "
            f"masih di luar subfolder: {len(unmoved_root)}):\n    - {preview}{extra}\n"
            f"Silakan pindahkan seluruh gambar sample_XX ke subfolder 'Rain' atau 'No Rain' terlebih dahulu."
        )

    exts = (".jpg", ".jpeg", ".png")
    rows = []
    for split_name in ["train", "val", "test"]:
        img_dir = yolo_dataset_dir / split_name / "images"
        if not img_dir.exists():
            raise FileNotFoundError(f"Folder split tidak ditemukan: {img_dir}")
        for p in sorted(img_dir.iterdir()):
            if p.is_file() and p.suffix.lower() in exts:
                vkey = extract_video_key(p.name)
                if vkey not in video_key_to_label:
                    raise KeyError(f"Video key '{vkey}' dari file '{p.name}' tidak ditemukan pada pemetaan sampel.")
                rows.append({
                    "split"     : split_name,
                    "video_key" : vkey,
                    "filename"  : p.name,
                    "image_path": str(p),
                    "label"     : video_key_to_label[vkey],
                })

    df = pd.DataFrame(rows)
    counts = df["label"].value_counts()

    print(f"  [OK] Berhasil memuat label manual dari {len(mapping_records)} grup video:")
    print(f"       Grup Video Rain    : {len(rain_samples):>3} klip -> {counts.get('Rain', 0):>4} citra ({counts.get('Rain', 0)/len(df)*100:.1f}%)")
    print(f"       Grup Video No Rain : {len(norain_samples):>3} klip -> {counts.get('No Rain', 0):>4} citra ({counts.get('No Rain', 0)/len(df)*100:.1f}%)")
    print(f"       Total Citra        : {len(df):>4} citra")

    print("\n  Distribusi ground-truth manual per split:")
    for sp in ["train", "val", "test"]:
        sub = df[df["split"] == sp]
        n_rain   = int((sub["label"] == "Rain").sum())
        n_norain = int((sub["label"] == "No Rain").sum())
        print(f"    {sp.capitalize():<5} : {len(sub):>4} citra  (No Rain: {n_norain:>4}, Rain: {n_rain:>4})")

    return df


def build_dataset_from_yolo_splits(
    df: pd.DataFrame,
    output_dir: str,
    auto_crop_borders: bool = True,
) -> Tuple[Dict[str, str], pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Menyusun citra ke struktur direktori Keras `ImageDataGenerator` dengan
    mempertahankan pembagian `train`, `val`, dan `test` asli dari `split_dataset`
    serta membersihkan bingkai hitam layar HP (`crop_black_borders`):

        weather_dataset/
            train/
                No Rain/  *.jpg
                Rain/     *.jpg
            val/
                No Rain/  *.jpg
                Rain/     *.jpg
            test/
                No Rain/  *.jpg
                Rain/     *.jpg
    """
    if os.path.exists(output_dir):
        shutil.rmtree(output_dir)

    splits: Dict[str, str] = {}
    for split in ["train", "val", "test"]:
        for cls in CLASS_NAMES:
            path = os.path.join(output_dir, split, cls)
            os.makedirs(path, exist_ok=True)
        splits[split] = os.path.join(output_dir, split)

    train_df = df[df["split"] == "train"].copy()
    val_df   = df[df["split"] == "val"].copy()
    test_df  = df[df["split"] == "test"].copy()

    total_files = len(df)
    done_files = 0
    for split_name, split_df in [("train", train_df), ("val", val_df), ("test", test_df)]:
        for idx, row in split_df.iterrows():
            src = row["image_path"]
            dst = os.path.join(output_dir, split_name, row["label"], row["filename"])
            if os.path.exists(dst):
                stem, ext = os.path.splitext(row["filename"])
                dst = os.path.join(output_dir, split_name, row["label"], f"{stem}_{idx}{ext}")

            if auto_crop_borders:
                with Image.open(src) as im:
                    cleaned = crop_black_borders(im.convert("RGB"))
                    cleaned.save(dst, quality=95)
            else:
                shutil.copy2(src, dst)

            done_files += 1
            if done_files % 1000 == 0 or done_files == total_files:
                print(f"    [{done_files:>4}/{total_files}] citra disiapkan (auto-crop black border aktif)...")

    print(f"\n  Dataset folder berhasil disusun di: {output_dir}")
    print(f"    Train : {len(train_df):>4}  (No Rain: {(train_df.label=='No Rain').sum():>4}, Rain: {(train_df.label=='Rain').sum():>4})")
    print(f"    Val   : {len(val_df):>4}  (No Rain: {(val_df.label=='No Rain').sum():>4}, Rain: {(val_df.label=='Rain').sum():>4})")
    print(f"    Test  : {len(test_df):>4}  (No Rain: {(test_df.label=='No Rain').sum():>4}, Rain: {(test_df.label=='Rain').sum():>4})")

    return splits, train_df, val_df, test_df


def build_dataset_folders(
    df         : pd.DataFrame,
    output_dir : str,
    val_ratio  : float = 0.2,
    test_ratio : float = 0.1,
):
    """
    Fallback: Organise flat image DataFrame into stratified train/val/test folders
    when pre-defined YOLO splits are not present.
    """
    if "split" in df.columns:
        return build_dataset_from_yolo_splits(df, output_dir)

    if os.path.exists(output_dir):
        shutil.rmtree(output_dir)

    splits = {}
    for split in ["train", "val", "test"]:
        for cls in CLASS_NAMES:
            path = os.path.join(output_dir, split, cls)
            os.makedirs(path, exist_ok=True)
        splits[split] = os.path.join(output_dir, split)

    train_df, temp_df = train_test_split(
        df, test_size=(val_ratio + test_ratio),
        stratify=df["label"], random_state=SEED
    )
    val_df, test_df = train_test_split(
        temp_df,
        test_size=test_ratio / (val_ratio + test_ratio),
        stratify=temp_df["label"], random_state=SEED
    )

    for split_name, split_df in [("train", train_df), ("val", val_df), ("test", test_df)]:
        for _, row in split_df.iterrows():
            src = row["image_path"]
            dst = os.path.join(output_dir, split_name, row["label"], row["filename"])
            shutil.copy2(src, dst)

    return splits, train_df, val_df, test_df


# ─────────────────────────────────────────────────────────────
# PART C — DATA GENERATORS
# ─────────────────────────────────────────────────────────────

def create_generators(
    splits     : Dict[str, str],
    img_size   : Tuple[int, int] = IMG_SIZE,
    batch_size : int             = BATCH_SIZE,
):
    """
    Create Keras ImageDataGenerator objects with augmentation
    for training and plain rescaling for val/test.
    """
    train_datagen = ImageDataGenerator(
        rescale            = 1.0 / 255,
        horizontal_flip    = True,
        brightness_range   = [0.85, 1.15],
        zoom_range         = 0.10,
        shear_range        = 5.0,
        width_shift_range  = 0.05,
        height_shift_range = 0.05,
    )
    eval_datagen = ImageDataGenerator(rescale=1.0 / 255)

    common = dict(
        target_size = img_size,
        batch_size  = batch_size,
        class_mode  = "binary",
        classes     = CLASS_NAMES,  # 0=No Rain, 1=Rain
        seed        = SEED,
    )

    train_gen = train_datagen.flow_from_directory(
        splits["train"], shuffle=True,  **common
    )
    val_gen = eval_datagen.flow_from_directory(
        splits["val"],   shuffle=False, **common
    )
    test_gen = eval_datagen.flow_from_directory(
        splits["test"],  shuffle=False, **common
    )

    print(f"\n  Class indices : {train_gen.class_indices}")
    print(f"  Batch size    : {batch_size}")
    print(f"  Train batches : {len(train_gen)} ({train_gen.samples} images)")
    print(f"  Val   batches : {len(val_gen)} ({val_gen.samples} images)")
    print(f"  Test  batches : {len(test_gen)} ({test_gen.samples} images)")

    return train_gen, val_gen, test_gen


# ─────────────────────────────────────────────────────────────
# PART D — MODEL DEFINITION
# ─────────────────────────────────────────────────────────────

def build_model(
    img_size: Tuple[int, int] = IMG_SIZE,
    learning_rate: float = LR,
) -> Tuple[Model, Model]:
    """
    Build a binary weather classifier using MobileNetV2 as backbone
    with transfer learning (ImageNet pretrained).

    Architecture
    ------------
    Input (224×224×3)
        ↓
    MobileNetV2 (pretrained on ImageNet, top removed)
        ↓
    GlobalAveragePooling2D
        ↓
    BatchNormalization
        ↓
    Dense(256, relu) + Dropout(0.4)
        ↓
    Dense(64,  relu) + Dropout(0.2)
        ↓
    Dense(1, sigmoid)  → P(Rain)
    """
    base = MobileNetV2(
        input_shape = (*img_size, 3),
        include_top = False,
        weights     = "imagenet",
    )
    base.trainable = False   # Phase 1: freeze backbone

    inputs = Input(shape=(*img_size, 3))
    x = base(inputs, training=False)
    x = GlobalAveragePooling2D()(x)
    x = BatchNormalization()(x)
    x = Dense(256, activation="relu")(x)
    x = Dropout(0.4)(x)
    x = Dense(64,  activation="relu")(x)
    x = Dropout(0.2)(x)
    outputs = Dense(1, activation="sigmoid")(x)

    model = Model(inputs, outputs, name="WeatherClassifier_MobileNetV2")
    model.compile(
        optimizer = Adam(learning_rate=learning_rate),
        loss      = "binary_crossentropy",
        metrics   = [
            "accuracy",
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
        ],
    )

    total  = model.count_params()
    trainn = sum(int(tf.size(v).numpy()) for v in model.trainable_variables)
    print(f"\n  Model            : {model.name}")
    print(f"  Total params     : {total:,}")
    print(f"  Trainable params : {trainn:,}  (backbone frozen)")
    return model, base


# ─────────────────────────────────────────────────────────────
# PART E — TRAINING CALLBACKS
# ─────────────────────────────────────────────────────────────

def make_callbacks(
    artifacts_dir: str,
    checkpoint_path: str,
    append_log: bool = False,
):
    """
    Define Keras training callbacks:
    - ModelCheckpoint   : saves best model (by val_accuracy)
    - EarlyStopping     : stops training if val_accuracy stagnates for 5 epochs
    - ReduceLROnPlateau : halves LR if val_loss stagnates for 3 epochs
    - CSVLogger         : logs per-epoch metrics to training_log.csv
    """
    os.makedirs(artifacts_dir, exist_ok=True)
    os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)

    checkpoint = ModelCheckpoint(
        filepath       = checkpoint_path,
        monitor        = "val_accuracy",
        save_best_only = True,
        mode           = "max",
        verbose        = 1,
    )
    early_stop = EarlyStopping(
        monitor              = "val_accuracy",
        patience             = 5,
        restore_best_weights = True,
        verbose              = 1,
    )
    reduce_lr = ReduceLROnPlateau(
        monitor  = "val_loss",
        factor   = 0.5,
        patience = 3,
        min_lr   = 1e-7,
        verbose  = 1,
    )
    csv_log = CSVLogger(
        os.path.join(artifacts_dir, "training_log.csv"),
        append = append_log,
    )
    return [checkpoint, early_stop, reduce_lr, csv_log]


# ─────────────────────────────────────────────────────────────
# PART F — TRAINING RUNNER
# ─────────────────────────────────────────────────────────────

def train_phase1(model, train_gen, val_gen, callbacks, epochs: int = PHASE1_EPOCHS):
    """
    Phase 1: Train only the classifier head with backbone frozen.
    """
    print("\n" + "=" * 60)
    print(f"  PHASE 1 — Training classifier head (backbone frozen, max {epochs} epochs)")
    print("=" * 60)
    history1 = model.fit(
        train_gen,
        epochs          = epochs,
        validation_data = val_gen,
        callbacks       = callbacks,
        verbose         = 1,
    )
    return history1


def train_phase2(
    model,
    base_model,
    train_gen,
    val_gen,
    callbacks,
    epochs: int = PHASE2_EPOCHS,
    unfreeze_layers: int = 30,
    lr: float = 1e-5,
):
    """
    Phase 2: Unfreeze the top N layers of MobileNetV2 and fine-tune
    with a low learning rate (keeping BatchNormalization layers in inference mode
    for stable transfer learning).
    """
    print("\n" + "=" * 60)
    print(f"  PHASE 2 — Fine-tuning top {unfreeze_layers} backbone layers (max {epochs} epochs)")
    print("=" * 60)

    base_model.trainable = True
    for layer in base_model.layers[:-unfreeze_layers]:
        layer.trainable = False
    for layer in base_model.layers[-unfreeze_layers:]:
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False

    trainable = sum(int(tf.size(v).numpy()) for v in model.trainable_variables)
    print(f"  Trainable params (phase 2): {trainable:,}")

    model.compile(
        optimizer = Adam(learning_rate=lr),
        loss      = "binary_crossentropy",
        metrics   = [
            "accuracy",
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
        ],
    )

    history2 = model.fit(
        train_gen,
        epochs          = epochs,
        validation_data = val_gen,
        callbacks       = callbacks,
        verbose         = 1,
    )
    return history2


# ─────────────────────────────────────────────────────────────
# PART G — EVALUATION & REPORT GENERATION
# ─────────────────────────────────────────────────────────────

def _evaluate_split_generator(model: Model, gen) -> Dict:
    """Evaluasi metrik klasifikasi & waktu inferensi pada satu generator (val/test)."""
    gen.reset()
    t0 = time.perf_counter()
    y_prob = model.predict(gen, verbose=0).flatten()
    elapsed_s = time.perf_counter() - t0

    y_pred = (y_prob >= 0.5).astype(int)
    y_true = np.asarray(gen.classes, dtype=int)

    n_samples = len(y_true)
    avg_ms = (elapsed_s / n_samples * 1000.0) if n_samples > 0 else 0.0
    fps = (1000.0 / avg_ms) if avg_ms > 0 else 0.0

    acc  = float(accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, average="weighted", zero_division=0))
    rec  = float(recall_score(y_true, y_pred, average="weighted", zero_division=0))
    f1   = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
    cm   = confusion_matrix(y_true, y_pred, labels=[0, 1])
    cls_rep = classification_report(
        y_true, y_pred, labels=[0, 1], target_names=CLASS_NAMES, digits=4, zero_division=0
    )

    return {
        "samples"              : n_samples,
        "y_true"               : y_true,
        "y_pred"               : y_pred,
        "y_prob"               : y_prob,
        "accuracy"             : acc,
        "precision_weighted"   : prec,
        "recall_weighted"      : rec,
        "f1_weighted"          : f1,
        "avg_inference_ms"     : avg_ms,
        "fps"                  : fps,
        "confusion_matrix"     : cm,
        "classification_report": cls_rep,
        "filenames"            : list(gen.filenames),
    }


def _plot_confusion_matrix(cm: np.ndarray, out_path: str) -> None:
    """
    Menyimpan plot Confusion Matrix berkualitas publikasi menggunakan seaborn
    (jika tersedia) atau pure matplotlib fallback (tanpa dependensi seaborn).
    """
    if plt is None:
        return

    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    if sns is not None:
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=CLASS_NAMES,
            yticklabels=CLASS_NAMES,
            ax=ax,
            linewidths=0.5,
        )
    else:
        im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        ax.set(
            xticks=np.arange(len(CLASS_NAMES)),
            yticks=np.arange(len(CLASS_NAMES)),
            xticklabels=CLASS_NAMES,
            yticklabels=CLASS_NAMES,
        )
        thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
        row_sums = cm.sum(axis=1, keepdims=True)
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                pct = (cm[i, j] / row_sums[i, 0] * 100.0) if row_sums[i, 0] > 0 else 0.0
                ax.text(
                    j,
                    i,
                    f"{cm[i, j]}\n({pct:.1f}%)",
                    ha="center",
                    va="center",
                    color="white" if cm[i, j] > thresh else "black",
                    fontsize=10,
                    fontweight="bold",
                )

    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title("Confusion Matrix — Weather Classification (MobileNetV2)")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def evaluate_model(
    model: Model,
    test_gen,
    artifacts_dir: str,
    val_gen=None,
    history1=None,
    history2=None,
    report_path: Optional[str] = None,
    model_saved_path: Optional[str] = None,
):
    """
    Evaluate the trained MobileNetV2 model on Validation & Test sets,
    save plots (`training_curves.png`, `confusion_matrix.png`), test predictions CSV,
    and write a comprehensive text report (`weather_evaluation_report.txt`).
    """
    os.makedirs(artifacts_dir, exist_ok=True)

    print("\n" + "=" * 60)
    print("  MODEL EVALUATION — Validation & Test Sets")
    print("=" * 60)

    val_metrics  = _evaluate_split_generator(model, val_gen) if val_gen is not None else None
    test_metrics = _evaluate_split_generator(model, test_gen)

    acc = test_metrics["accuracy"]
    cm  = test_metrics["confusion_matrix"]

    print(f"\n  Test Accuracy          : {acc * 100:.2f}%")
    print(f"  Test Precision (W)     : {test_metrics['precision_weighted'] * 100:.2f}%")
    print(f"  Test Recall (W)        : {test_metrics['recall_weighted'] * 100:.2f}%")
    print(f"  Test F1-Score (W)      : {test_metrics['f1_weighted'] * 100:.2f}%")
    print(f"  Avg Inference Time     : {test_metrics['avg_inference_ms']:.2f} ms/img (~{test_metrics['fps']:.1f} FPS)")
    print("\n  Classification Report (Test Set):")
    print(test_metrics["classification_report"])

    print("  Confusion Matrix (Test Set):")
    print("                 Pred No Rain  Pred Rain")
    print(f"  True No Rain : {cm[0, 0]:>10}  {cm[0, 1]:>9}")
    print(f"  True Rain    : {cm[1, 0]:>10}  {cm[1, 1]:>9}")

    # ── Plot 1: Training curves ────────────────────────────
    if plt is not None:
        try:
            histories = []
            if history1 is not None:
                histories.append(history1.history)
            if history2 is not None:
                histories.append(history2.history)

            if histories:
                merged = {k: [] for k in histories[0].keys()}
                for h in histories:
                    for k, v in h.items():
                        if k in merged:
                            merged[k].extend(v)

                p1_len = len(history1.history.get("accuracy", [])) if history1 is not None else 0
                epochs_x = range(1, len(merged.get("accuracy", [])) + 1)

                fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
                axes[0].plot(epochs_x, merged.get("accuracy", []), label="Train Acc", marker="o", markersize=3)
                axes[0].plot(epochs_x, merged.get("val_accuracy", []), label="Val Acc", marker="s", markersize=3)
                if p1_len > 0 and history2 is not None:
                    axes[0].axvline(p1_len, color="gray", linestyle="--", alpha=0.6, label="Start Phase 2")
                axes[0].set_title("Accuracy over Epochs (MobileNetV2)")
                axes[0].set_xlabel("Epoch")
                axes[0].set_ylabel("Accuracy")
                axes[0].legend()
                axes[0].grid(True, alpha=0.3)

                axes[1].plot(epochs_x, merged.get("loss", []), label="Train Loss", marker="o", markersize=3)
                axes[1].plot(epochs_x, merged.get("val_loss", []), label="Val Loss", marker="s", markersize=3)
                if p1_len > 0 and history2 is not None:
                    axes[1].axvline(p1_len, color="gray", linestyle="--", alpha=0.6, label="Start Phase 2")
                axes[1].set_title("Binary Cross-Entropy Loss over Epochs")
                axes[1].set_xlabel("Epoch")
                axes[1].set_ylabel("Loss")
                axes[1].legend()
                axes[1].grid(True, alpha=0.3)

                plt.tight_layout()
                curve_path = os.path.join(artifacts_dir, "training_curves.png")
                plt.savefig(curve_path, dpi=150, bbox_inches="tight")
                plt.close(fig)
                print(f"\n  [OK] Training curves saved  -> {curve_path}")
        except Exception as e:
            print(f"  [WARN] Could not save training curves: {e}")

    # ── Plot 2: Confusion matrix (pure matplotlib safe) ────
    try:
        cm_path = os.path.join(artifacts_dir, "confusion_matrix.png")
        _plot_confusion_matrix(cm, cm_path)
        print(f"  [OK] Confusion matrix saved -> {cm_path}")
    except Exception as e:
        print(f"  [WARN] Could not save confusion matrix: {e}")

    # ── Save Test Set Predictions CSV ──────────────────────
    pred_rows = []
    for rel_path, y_t, y_p, prob in zip(
        test_metrics["filenames"],
        test_metrics["y_true"],
        test_metrics["y_pred"],
        test_metrics["y_prob"],
    ):
        conf = prob if y_p == 1 else (1.0 - prob)
        pred_rows.append({
            "relative_path"       : rel_path,
            "filename"            : os.path.basename(rel_path),
            "true_label"          : CLASS_NAMES[int(y_t)],
            "predicted_label"     : CLASS_NAMES[int(y_p)],
            "correct"             : bool(y_t == y_p),
            "confidence_pct"      : round(float(conf) * 100.0, 2),
            "rain_probability_pct": round(float(prob) * 100.0, 2),
        })
    test_csv_path = os.path.join(artifacts_dir, "test_weather_predictions.csv")
    pd.DataFrame(pred_rows).to_csv(test_csv_path, index=False)
    print(f"  [OK] Test predictions saved -> {test_csv_path}")

    # ── Save Evaluation Report TXT ─────────────────────────
    if report_path:
        os.makedirs(os.path.dirname(report_path), exist_ok=True)
        lines = [
            "=" * 75,
            "    LAPORAN EVALUASI KLASIFIKASI CUACA (MOBILENETV2 - SPLIT_DATASET)",
            "=" * 75,
            f"Model Backbone : MobileNetV2 (ImageNet Transfer Learning, Input {IMG_SIZE[0]}x{IMG_SIZE[1]})",
            f"Saved Weights  : {model_saved_path or 'best_weather_model.keras'}",
            f"Artifacts Dir  : {artifacts_dir}",
            "",
            "[A] RINGKASAN METRIK KLASIFIKASI & KECEPATAN INFERENSI:",
            f"{'Split':<12} | {'Samples':<8} | {'Accuracy':<10} | {'Precision (W)':<14} | {'Recall (W)':<11} | {'F1-Score (W)':<12} | {'Latency':<11} | {'FPS':<8}",
            "-" * 98,
        ]
        if val_metrics is not None:
            lines.append(
                f"{'Validation':<12} | {val_metrics['samples']:<8} | "
                f"{val_metrics['accuracy']:<10.4f} | {val_metrics['precision_weighted']:<14.4f} | "
                f"{val_metrics['recall_weighted']:<11.4f} | {val_metrics['f1_weighted']:<12.4f} | "
                f"{val_metrics['avg_inference_ms']:<8.2f} ms | {val_metrics['fps']:<8.2f}"
            )
        lines.append(
            f"{'Test':<12} | {test_metrics['samples']:<8} | "
            f"{test_metrics['accuracy']:<10.4f} | {test_metrics['precision_weighted']:<14.4f} | "
            f"{test_metrics['recall_weighted']:<11.4f} | {test_metrics['f1_weighted']:<12.4f} | "
            f"{test_metrics['avg_inference_ms']:<8.2f} ms | {test_metrics['fps']:<8.2f}"
        )
        lines.extend([
            "",
            "[B] CLASSIFICATION REPORT (TEST SET):",
            test_metrics["classification_report"],
            "[C] CONFUSION MATRIX (TEST SET):",
            "                 Pred No Rain    Pred Rain",
            f"  True No Rain : {cm[0, 0]:>12}  {cm[0, 1]:>11}",
            f"  True Rain    : {cm[1, 0]:>12}  {cm[1, 1]:>11}",
        ])
        if val_metrics is not None:
            vcm = val_metrics["confusion_matrix"]
            lines.extend([
                "",
                "[D] CLASSIFICATION REPORT (VALIDATION SET):",
                val_metrics["classification_report"],
                "[E] CONFUSION MATRIX (VALIDATION SET):",
                "                 Pred No Rain    Pred Rain",
                f"  True No Rain : {vcm[0, 0]:>12}  {vcm[0, 1]:>11}",
                f"  True Rain    : {vcm[1, 0]:>12}  {vcm[1, 1]:>11}",
            ])
        lines.append("=" * 75)

        with open(report_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
        print(f"  [OK] Evaluation report saved -> {report_path}")

    return acc, cm


# ─────────────────────────────────────────────────────────────
# PART H — BATCH INFERENCE HELPER
# ─────────────────────────────────────────────────────────────

def predict_all_images(
    model      : Model,
    image_dir  : str,
    img_size   : Tuple[int, int] = IMG_SIZE,
    batch_size : int             = 32,
    output_dir : Optional[str]   = None,
    verbose_each: bool           = False,
) -> pd.DataFrame:
    """
    Run the trained MobileNetV2 model on every image inside `image_dir`
    and save predictions to `weather_predictions.csv`.
    """
    if output_dir is None:
        bundle_dir, _ = resolve_project_paths()
        output_dir = str(bundle_dir / "runs_artifacts" / "weather_mobilenetv2")
    os.makedirs(output_dir, exist_ok=True)

    image_paths = sorted(
        glob.glob(os.path.join(image_dir, "*.jpg")) +
        glob.glob(os.path.join(image_dir, "*.jpeg")) +
        glob.glob(os.path.join(image_dir, "*.png"))
    )

    print(f"\n  Running batch inference on {len(image_paths)} images from '{image_dir}'...")
    records     = []
    batch_imgs  = []
    batch_names = []

    def process_batch(b_imgs, b_names):
        arr   = np.array(b_imgs, dtype=np.float32) / 255.0
        probs = model.predict(arr, verbose=0).flatten()
        for fname, prob in zip(b_names, probs):
            label = "Rain" if prob >= 0.5 else "No Rain"
            conf  = prob if prob >= 0.5 else 1.0 - prob
            records.append({
                "filename"        : fname,
                "label"           : label,
                "confidence"      : round(float(conf) * 100, 2),
                "rain_probability": round(float(prob) * 100, 2),
            })

    for img_path in image_paths:
        try:
            with Image.open(img_path) as raw_im:
                img = crop_black_borders(raw_im.convert("RGB")).resize(img_size)
            batch_imgs.append(np.array(img, dtype=np.float32))
            batch_names.append(os.path.basename(img_path))
        except Exception as e:
            print(f"  [WARN] Could not load {img_path}: {e}")
            continue

        if len(batch_imgs) == batch_size:
            process_batch(batch_imgs, batch_names)
            batch_imgs, batch_names = [], []

    if batch_imgs:
        process_batch(batch_imgs, batch_names)

    df = pd.DataFrame(records)
    if len(df) == 0:
        return df

    if verbose_each:
        sep = "-" * 56
        for _, row in df.iterrows():
            print(f"\n  {sep}")
            print(f"  Image           : {row['filename']}")
            print(f"  Predicted Label : {row['label']} ({row['confidence']:.1f}%)")

    n        = len(df)
    n_rain   = int((df["label"] == "Rain").sum())
    n_norain = int((df["label"] == "No Rain").sum())
    avg_conf = float(df["confidence"].mean())

    print("\n" + "=" * 56)
    print("  AGGREGATE WEATHER SUMMARY")
    print("=" * 56)
    print(f"  Total Images Analysed  : {n}")
    print(f"  No Rain                : {n_norain:>4} images ({n_norain/n*100:.1f}%)")
    print(f"  Rain                   : {n_rain:>4} images ({n_rain/n*100:.1f}%)")
    print(f"  Average Confidence     : {avg_conf:.1f}%")
    print(f"  Dominant Condition     : {'Rain' if n_rain > n_norain else 'No Rain'}")
    print("=" * 56)

    csv_path = os.path.join(output_dir, "weather_predictions.csv")
    df.to_csv(csv_path, index=False)
    print(f"  [OK] Results CSV saved -> {csv_path}")
    return df


# ─────────────────────────────────────────────────────────────
# PART I — END-TO-END LOCAL PIPELINE (`split_dataset`)
# ─────────────────────────────────────────────────────────────

class WeatherClassificationPipeline:
    """
    End-to-end local training & evaluation pipeline menggunakan `split_dataset`
    yang sama dengan YOLOv11:

        split_dataset/{train,val,test}/images
            → Step 1: Scan & verifikasi citra per split
            → Step 2: Ekstraksi fitur & Auto-label ('No Rain' / 'Rain')
            → Step 3: Bangun folder weather_dataset/{train,val,test}/{No Rain,Rain}
            → Step 4: Siapkan ImageDataGenerator & MobileNetV2
            → Step 5: Training Phase 1 (frozen) + Phase 2 (fine-tuning top 30 layers)
            → Step 6: Evaluasi Val & Test Set, simpan bobot ke `weights/`,
                      grafik ke `runs_artifacts/weather_mobilenetv2/`, dan laporan
                      ke `reports/weather_evaluation_report.txt`.
    """

    def __init__(
        self,
        yolo_dataset_dir    : Optional[str] = None,
        manual_labeling_dir : Optional[str] = None,
        dataset_dir         : Optional[str] = None,
        weights_dir         : Optional[str] = None,
        artifacts_dir       : Optional[str] = None,
        reports_dir         : Optional[str] = None,
        batch_size          : int = BATCH_SIZE,
    ):
        bundle_dir, workspace_dir = resolve_project_paths()

        self.yolo_dataset_dir    = Path(yolo_dataset_dir)    if yolo_dataset_dir    else (workspace_dir / "split_dataset")
        self.manual_labeling_dir = Path(manual_labeling_dir) if manual_labeling_dir else (bundle_dir / "weather_manual_labeling")
        self.dataset_dir         = str(Path(dataset_dir)     if dataset_dir         else (bundle_dir / "weather_dataset"))
        self.weights_dir         = str(Path(weights_dir)     if weights_dir         else (bundle_dir / "weights"))
        self.artifacts_dir       = str(Path(artifacts_dir)   if artifacts_dir       else (bundle_dir / "runs_artifacts" / "weather_mobilenetv2"))
        self.reports_dir         = str(Path(reports_dir)     if reports_dir         else (bundle_dir / "reports"))
        self.batch_size          = batch_size

        self.model      = None
        self.base_model = None
        self.label_df   = None
        self.splits     = None
        self.history1   = None
        self.history2   = None

    # ── Step 1: Scan split_dataset ────────────────────────────
    def step1_scan_yolo_dataset(self):
        print("\n" + "=" * 60)
        print("  STEP 1 — Scanning YOLO dataset (`split_dataset`)")
        print("=" * 60)
        if not self.yolo_dataset_dir.exists():
            raise FileNotFoundError(
                f"Folder dataset YOLO tidak ditemukan di: {self.yolo_dataset_dir}"
            )

        exts = (".jpg", ".jpeg", ".png")
        total = 0
        for sp in ["train", "val", "test"]:
            sp_dir = self.yolo_dataset_dir / sp / "images"
            if not sp_dir.exists():
                raise FileNotFoundError(f"Subfolder tidak ditemukan: {sp_dir}")
            cnt = sum(1 for p in sp_dir.iterdir() if p.is_file() and p.suffix.lower() in exts)
            total += cnt
            print(f"  [OK] {sp.capitalize():<5} images : {cnt:>4}  ({sp_dir})")
        print(f"  [OK] Total images : {total:>4}")

    # ── Step 2: Load manual ground-truth (or auto-label) ──────
    def step2_autolabel(self, use_auto_label: bool = False):
        print("\n" + "=" * 60)
        if not use_auto_label and (self.manual_labeling_dir / "video_group_mapping.json").exists():
            print("  STEP 2 — Loading manual ground-truth labels (No Rain / Rain)")
            print("=" * 60)
            self.label_df = load_manual_labels_for_yolo_splits(
                self.yolo_dataset_dir, self.manual_labeling_dir
            )
            csv_name = "manual_weather_labels.csv"
        else:
            print("  STEP 2 — Auto-labeling images (No Rain / Rain)")
            print("=" * 60)
            self.label_df = auto_label_yolo_splits(self.yolo_dataset_dir)
            csv_name = "auto_labels.csv"

        os.makedirs(self.artifacts_dir, exist_ok=True)
        label_csv = os.path.join(self.artifacts_dir, csv_name)
        self.label_df.to_csv(label_csv, index=False)
        print(f"\n  [OK] Weather labels CSV saved -> {label_csv}")

    # ── Step 2b: Reload corrected labels (optional) ───────────
    def reload_labels(self, label_csv: str):
        """
        Opsional: muat ulang CSV label jika Anda mengoreksi label secara manual
        sebelum menjalankan step3_split().
        """
        self.label_df = pd.read_csv(label_csv)
        counts = self.label_df["label"].value_counts()
        print(f"  [OK] Reloaded labels from '{label_csv}'")
        print(f"       No Rain: {counts.get('No Rain', 0)} | Rain: {counts.get('Rain', 0)}")

    # ── Step 3: Build weather_dataset folders ─────────────────
    def step3_split(self):
        print("\n" + "=" * 60)
        print("  STEP 3 — Building train / val / test weather folders")
        print("=" * 60)
        result = build_dataset_from_yolo_splits(self.label_df, self.dataset_dir)
        self.splits, self.train_df, self.val_df, self.test_df = result

    # ── Step 4: Create generators + build MobileNetV2 ─────────
    def step4_prepare(self, build_new_model: bool = True):
        print("\n" + "=" * 60)
        print("  STEP 4 — Preparing data generators & MobileNetV2")
        print("=" * 60)
        self.train_gen, self.val_gen, self.test_gen = create_generators(
            self.splits, IMG_SIZE, self.batch_size
        )
        if build_new_model:
            self.model, self.base_model = build_model(IMG_SIZE, LR)

    # ── Step 5: Train Phase 1 + Phase 2 ───────────────────────
    def step5_train(
        self,
        phase1_epochs: int = PHASE1_EPOCHS,
        phase2_epochs: int = PHASE2_EPOCHS,
    ):
        print("\n" + "=" * 60)
        print("  STEP 5 — Training MobileNetV2 weather classifier")
        print("=" * 60)
        os.makedirs(self.weights_dir, exist_ok=True)
        ckpt_keras = os.path.join(self.weights_dir, "best_weather_model.keras")

        # Phase 1: frozen backbone
        callbacks1 = make_callbacks(
            artifacts_dir   = self.artifacts_dir,
            checkpoint_path = ckpt_keras,
            append_log      = False,
        )
        self.history1 = train_phase1(
            self.model, self.train_gen, self.val_gen,
            callbacks1, epochs=phase1_epochs,
        )

        # Phase 2: fine-tune top 30 backbone layers
        if phase2_epochs > 0:
            callbacks2 = make_callbacks(
                artifacts_dir   = self.artifacts_dir,
                checkpoint_path = ckpt_keras,
                append_log      = True,
            )
            self.history2 = train_phase2(
                self.model, self.base_model,
                self.train_gen, self.val_gen,
                callbacks2, epochs=phase2_epochs,
                unfreeze_layers=30, lr=1e-5,
            )

    # ── Step 6: Evaluate & Save Final Weights/Report ──────────
    def step6_evaluate(self, save_weights: bool = True):
        print("\n" + "=" * 60)
        print("  STEP 6 — Evaluating & saving weights / reports")
        print("=" * 60)
        os.makedirs(self.weights_dir, exist_ok=True)
        os.makedirs(self.reports_dir, exist_ok=True)

        keras_path  = os.path.join(self.weights_dir, "best_weather_model.keras")
        h5_path     = os.path.join(self.weights_dir, "best_weather_model.h5")
        report_path = os.path.join(self.reports_dir, "weather_evaluation_report.txt")

        # Muat checkpoint terbaik jika tersedia dari callback ModelCheckpoint
        if save_weights and os.path.exists(keras_path):
            try:
                self.model = load_model(keras_path)
                print(f"  [OK] Loaded best validation checkpoint -> {keras_path}")
            except Exception:
                pass

        if save_weights:
            self.model.save(keras_path)
            self.model.save(h5_path)
            print(f"  [OK] Model saved (Keras) -> {keras_path}")
            print(f"  [OK] Model saved (H5)    -> {h5_path}")

        self.acc, self.cm = evaluate_model(
            model            = self.model,
            test_gen         = self.test_gen,
            val_gen          = self.val_gen,
            artifacts_dir    = self.artifacts_dir,
            history1         = self.history1,
            history2         = self.history2,
            report_path      = report_path,
            model_saved_path = keras_path,
        )
        print(f"\n  *** Final Test Accuracy: {self.acc * 100:.2f}% ***")

    # ── Execute End-to-End ────────────────────────────────────
    def run_full_pipeline(
        self,
        phase1_epochs: int = PHASE1_EPOCHS,
        phase2_epochs: int = PHASE2_EPOCHS,
        eval_only: bool = False,
        use_auto_label: bool = False,
    ):
        """Menjalankan seluruh pipeline secara berurutan."""
        t_start = time.time()

        if eval_only:
            existing_model = find_weather_model_path()
            if existing_model is None:
                raise FileNotFoundError(
                    "Mode --eval-only dipilih, tetapi bobot best_weather_model.keras/.h5 "
                    f"belum ditemukan di '{self.weights_dir}'. Jalankan tanpa --eval-only terlebih dahulu."
                )
            if not all(os.path.isdir(os.path.join(self.dataset_dir, s)) for s in ["train", "val", "test"]):
                self.step1_scan_yolo_dataset()
                self.step2_autolabel(use_auto_label=use_auto_label)
                self.step3_split()
            else:
                self.splits = {s: os.path.join(self.dataset_dir, s) for s in ["train", "val", "test"]}

            self.step4_prepare(build_new_model=False)
            print(f"\n  [OK] Loading existing model -> {existing_model}")
            self.model = load_model(str(existing_model), compile=False)
            self.step6_evaluate(save_weights=False)
            return

        self.step1_scan_yolo_dataset()
        self.step2_autolabel(use_auto_label=use_auto_label)
        self.step3_split()
        self.step4_prepare(build_new_model=True)
        self.step5_train(phase1_epochs=phase1_epochs, phase2_epochs=phase2_epochs)
        self.step6_evaluate(save_weights=True)

        elapsed_min = (time.time() - t_start) / 60.0
        print("\n" + "=" * 60)
        print("  WEATHER CLASSIFICATION PIPELINE COMPLETE")
        print("=" * 60)
        print(f"  Total Duration : {elapsed_min:.1f} minutes")
        print(f"  Weights (.keras): {os.path.join(self.weights_dir, 'best_weather_model.keras')}")
        print(f"  Weights (.h5)   : {os.path.join(self.weights_dir, 'best_weather_model.h5')}")
        print(f"  Report (.txt)   : {os.path.join(self.reports_dir, 'weather_evaluation_report.txt')}")
        print(f"  Artifacts Dir   : {self.artifacts_dir}")
        print("=" * 60)


# ─────────────────────────────────────────────────────────────
# PART J — SINGLE-IMAGE PREDICTOR FOR STREAMLIT INTEGRATION
# ─────────────────────────────────────────────────────────────

WEATHER_CAPACITY_FACTORS: Dict[str, float] = {
    "No Rain": 1.00,  # Kondisi normal (Cerah / Tidak Hujan)
    "Rain"   : 0.90,  # Kondisi Hujan: kapasitas efektif berkurang ~10% (PKJI 2023 / HCM 2010)
}


def find_weather_model_path(bundle_dir: Optional[Path] = None) -> Optional[Path]:
    """
    Mencari bobot MobileNetV2 cuaca terbaik (.keras atau .h5) di folder `weights/`.
    """
    if bundle_dir is None:
        bundle_dir, _ = resolve_project_paths()

    candidates = [
        bundle_dir / "weights" / "best_weather_model.keras",
        bundle_dir / "weights" / "best_weather_model.h5",
        bundle_dir / "weights" / "best_model.keras",
        bundle_dir / "weights" / "best_model.h5",
        bundle_dir / "best_weather_model.keras",
        bundle_dir / "best_weather_model.h5",
    ]
    for p in candidates:
        if p.exists():
            return p
    return None


class WeatherClassifier:
    """
    Wrapper inferensi MobileNetV2 untuk klasifikasi cuaca ('No Rain' vs 'Rain')
    pada 1 citra jalan raya (siap dipanggil oleh modul Streamlit).
    """

    def __init__(self, model_path: Optional[str] = None, img_size: Tuple[int, int] = IMG_SIZE):
        resolved_path = Path(model_path) if model_path else find_weather_model_path()
        self.model_path = resolved_path
        self.img_size = img_size
        self.model = None

        if resolved_path is not None and resolved_path.exists():
            try:
                self.model = load_model(str(resolved_path), compile=False)
            except Exception:
                h5_fallback = resolved_path.with_suffix(".h5")
                if h5_fallback.exists() and h5_fallback != resolved_path:
                    self.model_path = h5_fallback
                    self.model = load_model(str(h5_fallback), compile=False)
                else:
                    raise

    def predict(self, image_source, threshold: float = 0.5) -> Dict:
        """
        Memprediksi kondisi cuaca ('Rain' / 'No Rain') menggunakan MobileNetV2
        hasil training di `weights/best_weather_model.keras` (atau fallback ekstraksi
        fitur Part A apabila file bobot belum digenerate).
        """
        if isinstance(image_source, (str, Path)):
            pil_img = Image.open(str(image_source)).convert("RGB")
        elif isinstance(image_source, Image.Image):
            pil_img = image_source.convert("RGB")
        elif isinstance(image_source, np.ndarray):
            arr_rgb = image_source[:, :, ::-1] if image_source.ndim == 3 else image_source
            pil_img = Image.fromarray(np.uint8(arr_rgb)).convert("RGB")
        else:
            raise TypeError("image_source harus berupa path, PIL.Image, atau numpy.ndarray.")

        pil_img = crop_black_borders(pil_img)

        if self.model is not None:
            resized = pil_img.resize(self.img_size)
            arr = np.array(resized, dtype=np.float32) / 255.0
            arr = np.expand_dims(arr, axis=0)
            rain_prob = float(self.model.predict(arr, verbose=0)[0][0])
            model_name = self.model_path.name if self.model_path else "MobileNetV2"
        else:
            gray = pil_img.convert("L")
            arr_f = np.array(pil_img, dtype=np.float32)
            garr = np.array(gray, dtype=np.float32)
            brightness = float(garr.mean())
            dark_ratio = float((garr < 85).mean())
            r, g, b = arr_f[:, :, 0], arr_f[:, :, 1], arr_f[:, :, 2]
            cmax = np.maximum(np.maximum(r, g), b)
            cmin = np.minimum(np.minimum(r, g), b)
            sat = float(((cmax - cmin) / (cmax + 1e-6)).mean())
            bot_b = float(garr[int(garr.shape[0] * 0.6):, :].mean())

            b_score = np.clip(1.0 - (brightness - 85.0) / 55.0, 0.0, 1.0)
            s_score = np.clip(1.0 - sat / 0.35, 0.0, 1.0)
            bot_score = np.clip(1.0 - (bot_b - 80.0) / 55.0, 0.0, 1.0)
            rain_prob = float(np.clip(
                0.45 * b_score + 0.25 * dark_ratio + 0.15 * s_score + 0.15 * bot_score,
                0.0, 1.0
            ))
            model_name = "Rule-Based Fallback (menunggu best_weather_model.keras)"

        is_rain = rain_prob >= threshold
        label = "Rain" if is_rain else "No Rain"
        label_id = "Hujan (Rain)" if is_rain else "Cerah / Tidak Hujan (No Rain)"
        conf = rain_prob if is_rain else (1.0 - rain_prob)

        return {
            "label"               : label,
            "label_id"            : label_id,
            "icon"                : "🌧️" if is_rain else "☀️",
            "confidence_pct"      : round(conf * 100.0, 2),
            "rain_probability_pct": round(rain_prob * 100.0, 2),
            "capacity_factor"     : WEATHER_CAPACITY_FACTORS[label],
            "model_used"          : model_name,
        }


# ─────────────────────────────────────────────────────────────
# PART K — CLI ENTRYPOINT (MANUAL EXECUTION)
# ─────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Training & Evaluasi Klasifikasi Cuaca MobileNetV2 pada split_dataset YOLO."
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default=None,
        help="Path ke split_dataset YOLO (default: c:/Kuliah/skirpsi/split_dataset)",
    )
    parser.add_argument(
        "--phase1-epochs",
        type=int,
        default=int(os.environ.get("WEATHER_PHASE1_EPOCHS", str(PHASE1_EPOCHS))),
        help=f"Jumlah maksimum epoch Phase 1 frozen backbone (default: {PHASE1_EPOCHS})",
    )
    parser.add_argument(
        "--phase2-epochs",
        type=int,
        default=int(os.environ.get("WEATHER_PHASE2_EPOCHS", str(PHASE2_EPOCHS))),
        help=f"Jumlah maksimum epoch Phase 2 fine-tuning (default: {PHASE2_EPOCHS})",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=int(os.environ.get("WEATHER_BATCH_SIZE", str(BATCH_SIZE))),
        help=f"Ukuran batch training/evaluasi (default: {BATCH_SIZE})",
    )
    parser.add_argument(
        "--eval-only",
        action="store_true",
        help="Hanya jalankan evaluasi menggunakan bobot yang sudah tersimpan di weights/",
    )
    parser.add_argument(
        "--auto-label",
        action="store_true",
        help="Gunakan rule-based auto-label (tanpa membaca folder weather_manual_labeling/)",
    )
    args = parser.parse_args()

    gpus = tf.config.list_physical_devices("GPU")
    device_str = f"GPU ({len(gpus)} detected)" if gpus else "CPU"

    pipeline = WeatherClassificationPipeline(
        yolo_dataset_dir = args.dataset,
        batch_size       = args.batch_size,
    )

    print("=" * 68)
    print("  MOBILENETV2 WEATHER CLASSIFICATION — TRAINING & EVALUATION")
    print("=" * 68)
    print(f"  TensorFlow Ver : {tf.__version__} ({device_str})")
    print(f"  Source Dataset : {pipeline.yolo_dataset_dir}")
    print(f"  Manual Labels  : {pipeline.manual_labeling_dir}")
    print(f"  Weather Folders: {pipeline.dataset_dir}")
    print(f"  Weights Output : {pipeline.weights_dir}")
    print(f"  Report Output  : {os.path.join(pipeline.reports_dir, 'weather_evaluation_report.txt')}")
    print(f"  Epochs         : Phase 1 = {args.phase1_epochs} | Phase 2 = {args.phase2_epochs} | Batch = {args.batch_size}")
    print("=" * 68)

    pipeline.run_full_pipeline(
        phase1_epochs  = args.phase1_epochs,
        phase2_epochs  = args.phase2_epochs,
        eval_only      = args.eval_only,
        use_auto_label = args.auto_label,
    )


if __name__ == "__main__":
    main()
