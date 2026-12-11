"""Konfigurasi eksperimen dan preset pelatihan."""
from dataclasses import dataclass, field, asdict, fields
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "model"
RESULT_DIR = ROOT / "hasil"
MODEL_PATH = MODEL_DIR / "svm_diabetes_app.joblib"

SELECT_OPTIONS = ["Macro_F1", "Balanced_Acc", "Recall_Prediabetes", "Recall_Diabetes", "ROC_AUC"]


@dataclass
class TrainConfig:
    data_path: str = ""                 # kosong = cari otomatis di folder data/
    task: str = "binary"                # "binary" (diabetes vs sisanya, utama), "multiclass" (3 kelas, pembanding), "binary_risiko"
    test_size: float = 0.20
    random_state: int = 42
    drop_duplicates: bool = False
    # baseline
    run_linear: bool = True
    run_rbf: bool = True
    run_reference: bool = True          # model pembanding (Logistic Regression, gradient boosting) untuk menguji batas informasi fitur
    n_train_svc: int = 20000            # subsampel latih untuk SVC berkernel (kompleksitas ~O(n^2))
    # SMOTE (hanya data latih, di dalam pipeline)
    run_smote: bool = True
    smote_ratios: list = field(default_factory=lambda: [0.25, 0.5, 1.0])
    smote_ratios_rbf: list = field(default_factory=lambda: [0.25, 0.5])
    smote_k: int = 5
    # tuning
    run_tuning: bool = True
    run_tuning_smote: bool = False
    n_tune: int = 10000
    cv_folds: int = 3
    n_jobs: int = -1
    # pemilihan model untuk aplikasi
    select_by: str = "Macro_F1"

    def to_dict(self):
        return asdict(self)


PRESETS = {
    "cepat": {
        "label": "Cepat",
        "desc": "LinearSVC (dengan dan tanpa bobot kelas), SVC RBF pada 5.000 baris, dan SMOTE rasio 0,5. Tanpa tuning.",
        "over": dict(n_train_svc=5000, smote_ratios=[0.5], smote_ratios_rbf=[], run_tuning=False, run_tuning_smote=False),
    },
    "standar": {
        "label": "Standar",
        "desc": "Setara notebook: baseline, SMOTE (rasio 0,25; 0,5; 1,0), SVC RBF pada 20.000 baris, dan GridSearchCV pada 10.000 baris.",
        "over": dict(n_train_svc=20000, smote_ratios=[0.25, 0.5, 1.0], smote_ratios_rbf=[0.25, 0.5],
                     run_tuning=True, run_tuning_smote=False, n_tune=10000),
    },
    "lengkap": {
        "label": "Lengkap",
        "desc": "Seperti Standar ditambah tuning dengan SMOTE. Paling lama.",
        "over": dict(n_train_svc=20000, smote_ratios=[0.25, 0.5, 1.0], smote_ratios_rbf=[0.25, 0.5],
                     run_tuning=True, run_tuning_smote=True, n_tune=10000),
    },
}

_INT_RANGE = {"n_train_svc": (1000, 60000), "n_tune": (1000, 40000), "cv_folds": (2, 5), "smote_k": (1, 15)}
_BOOLS = {"drop_duplicates", "run_linear", "run_rbf", "run_reference", "run_smote", "run_tuning", "run_tuning_smote"}


def make_config(preset="standar", overrides=None, allow_path=False):
    """Bangun TrainConfig dari preset dan override yang divalidasi. Path data hanya boleh lewat CLI (allow_path=True)."""
    if preset not in PRESETS:
        raise ValueError(f"Preset tidak dikenal: {preset}. Pilihan: {', '.join(PRESETS)}")
    cfg = TrainConfig(**PRESETS[preset]["over"])
    valid = {f.name for f in fields(TrainConfig)}
    for k, v in (overrides or {}).items():
        if k not in valid or v is None:
            continue
        if k == "data_path":
            if not allow_path:
                continue            # dari web/API, path tidak diterima (hindari akses berkas sembarang)
            v = str(v)
        elif k == "task":
            if v not in ("multiclass", "binary", "binary_risiko"):
                raise ValueError("task harus 'multiclass', 'binary', atau 'binary_risiko'.")
        elif k == "select_by":
            if v not in SELECT_OPTIONS:
                raise ValueError("select_by harus salah satu dari: " + ", ".join(SELECT_OPTIONS))
        elif k in _BOOLS:
            v = bool(v)
        elif k in _INT_RANGE:
            v = int(v)
            lo, hi = _INT_RANGE[k]
            if not lo <= v <= hi:
                raise ValueError(f"{k} harus antara {lo} dan {hi}.")
        elif k in ("smote_ratios", "smote_ratios_rbf"):
            v = [float(x) for x in v]
            if any(not 0.05 <= x <= 1.0 for x in v):
                raise ValueError(f"{k}: setiap rasio harus antara 0,05 dan 1,0.")
        elif k == "test_size":
            v = float(v)
            if not 0.1 <= v <= 0.4:
                raise ValueError("test_size harus antara 0,1 dan 0,4.")
        elif k in ("random_state", "n_jobs"):
            v = int(v)
        else:
            continue
        setattr(cfg, k, v)
    return cfg
