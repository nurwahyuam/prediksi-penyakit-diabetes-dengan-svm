"""Pemuatan, validasi, dan ringkasan dataset BRFSS."""
from pathlib import Path

import pandas as pd

from .config import DATA_DIR
from .features import FEATURE_NAMES

TARGET = "Diabetes_012"
CLASS_NAMES_3 = ["Tidak diabetes", "Prediabetes", "Diabetes"]
CLASS_NAMES_2 = ["Bukan diabetes", "Diabetes"]
CLASS_NAMES_RISK = ["Sehat", "Berisiko"]   # berisiko = prediabetes atau diabetes
TASKS = ("multiclass", "binary", "binary_risiko")
MEAN_FEATURES = ["BMI", "HighBP", "HighChol", "GenHlth", "Age", "Income"]
_cache = {}


def find_dataset(explicit=""):
    """Cari berkas dataset: path eksplisit (CLI) atau berkas .csv/.zip di folder data/."""
    if explicit:
        p = Path(explicit)
        return p if p.is_file() else None
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    files = [p for p in DATA_DIR.iterdir() if p.suffix.lower() in (".csv", ".zip")]
    if not files:
        return None
    files.sort(key=lambda p: ("diabetes" not in p.name.lower(), p.name))
    return files[0]


def validate_columns(columns):
    missing = [c for c in [TARGET] + FEATURE_NAMES if c not in columns]
    if missing:
        raise ValueError("Kolom wajib tidak ada pada dataset: " + ", ".join(missing))


def load_dataset(path):
    """Baca dataset (csv atau zip berisi satu csv) dan validasi kolom."""
    if path is None or not Path(path).is_file():
        raise FileNotFoundError(
            "Dataset tidak ditemukan. Letakkan diabetes_012_health_indicators_BRFSS2015.csv (atau .zip) "
            "di folder data/, atau unggah lewat halaman Latih model.")
    df = pd.read_csv(path)
    validate_columns(df.columns)
    return df


def dataset_summary(df):
    counts = df[TARGET].value_counts().sort_index()
    return {
        "baris": int(len(df)), "kolom": int(df.shape[1]),
        "missing": int(df.isna().sum().sum()), "duplikat": int(df.duplicated().sum()),
        "kelas": [{"kode": int(k), "nama": CLASS_NAMES_3[int(k)] if int(k) < 3 else str(k),
                   "jumlah": int(v), "persen": round(100 * float(v) / len(df), 2)} for k, v in counts.items()],
    }


def dataset_info():
    """Info ringkas dataset untuk API/halaman (di-cache berdasarkan waktu ubah berkas)."""
    p = find_dataset()
    if p is None:
        return {"found": False}
    key = (str(p), p.stat().st_mtime)
    if key not in _cache:
        try:
            info = {"found": True, "file": p.name, "ukuran_mb": round(p.stat().st_size / 1e6, 1),
                    **dataset_summary(load_dataset(p))}
        except Exception as exc:
            info = {"found": True, "file": p.name, "error": str(exc)}
        _cache.clear()
        _cache[key] = info
    return _cache[key]


def class_means(df):
    """Rata-rata beberapa fitur per kelas asli (untuk menunjukkan prediabetes lebih dekat ke diabetes atau ke sehat)."""
    g = df.groupby(TARGET)[MEAN_FEATURES].mean()
    return {CLASS_NAMES_3[int(k)]: {c: round(float(v), 3) for c, v in row.items()} for k, row in g.iterrows()}


def prepare_xy(df, task):
    """Kembalikan X, y, nama kelas, dan label.

    - multiclass    : tiga kelas asli (0, 1, 2)
    - binary        : diabetes (kelas 2) melawan sisanya (kelas 0 dan 1)  <- target utama yang disarankan
    - binary_risiko : prediabetes+diabetes (kelas 1 dan 2) melawan sehat (kelas 0); butuh justifikasi klinis
    """
    if task not in TASKS:
        raise ValueError(f"task harus salah satu dari: {', '.join(TASKS)}")
    X = df.drop(columns=TARGET)[FEATURE_NAMES]
    y_raw = df[TARGET].astype(int)
    if task == "binary":
        return X, (y_raw == 2).astype(int), CLASS_NAMES_2, [0, 1]
    if task == "binary_risiko":
        return X, (y_raw >= 1).astype(int), CLASS_NAMES_RISK, [0, 1]
    return X, y_raw, CLASS_NAMES_3, [0, 1, 2]
