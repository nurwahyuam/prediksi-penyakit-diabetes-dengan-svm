"""Latih model dari baris perintah (tanpa notebook).

Contoh:
  python train_cli.py --preset cepat
  python train_cli.py --preset standar --data "C:\\data\\diabetes_012_health_indicators_BRFSS2015.csv"
  python train_cli.py --preset standar --task multiclass --select-by Balanced_Acc
Hasil: model/svm_diabetes_app.joblib dan folder hasil/ (CSV perbandingan, ringkasan.json).
"""
import argparse
import sys

from ml.config import PRESETS, SELECT_OPTIONS, make_config
from ml.train import run_training


def main():
    ap = argparse.ArgumentParser(description="Pelatihan SVM deteksi diabetes (BRFSS 2015)")
    ap.add_argument("--preset", default="standar", choices=list(PRESETS))
    ap.add_argument("--data", default="", help="Path CSV/ZIP; kosong = cari di folder data/")
    ap.add_argument("--task", choices=["binary", "multiclass", "binary_risiko"], help="binary = diabetes vs sisanya (utama, bawaan)")
    ap.add_argument("--drop-duplicates", action="store_true")
    ap.add_argument("--no-smote", action="store_true")
    ap.add_argument("--no-tuning", action="store_true")
    ap.add_argument("--n-train-svc", type=int)
    ap.add_argument("--n-tune", type=int)
    ap.add_argument("--cv-folds", type=int)
    ap.add_argument("--select-by", choices=SELECT_OPTIONS)
    a = ap.parse_args()
    over = {"data_path": a.data or None, "task": a.task, "n_train_svc": a.n_train_svc, "n_tune": a.n_tune,
            "cv_folds": a.cv_folds, "select_by": a.select_by}
    if a.drop_duplicates:
        over["drop_duplicates"] = True
    if a.no_smote:
        over.update(run_smote=False, run_tuning_smote=False)
    if a.no_tuning:
        over.update(run_tuning=False, run_tuning_smote=False)
    cfg = make_config(a.preset, over, allow_path=True)
    try:
        run_training(cfg, log=print)
    except (FileNotFoundError, ValueError) as exc:
        sys.exit(f"Galat: {exc}")


if __name__ == "__main__":
    main()
