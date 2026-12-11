"""Pipeline pelatihan SVM untuk klasifikasi status diabetes (BRFSS 2015).

Tahapan: muat data -> ringkasan -> split berstrata -> baseline -> SMOTE (opsional, hanya data latih)
-> GridSearchCV (opsional) -> evaluasi pada data uji -> pilih model -> simpan.
Dipakai oleh CLI (train_cli.py) dan REST API (ml/jobs.py).
"""
import json
import re
import time
import traceback

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score, confusion_matrix,
                             f1_score, precision_recall_fscore_support, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline as SkPipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC

from .config import MODEL_DIR, MODEL_PATH, RESULT_DIR, TrainConfig
from .data import class_means, dataset_summary, find_dataset, load_dataset, prepare_xy


class TrainingCancelled(Exception):
    pass


class RatioStrategy:
    """Strategi SMOTE: naikkan tiap kelas minoritas hingga ratio x kelas mayoritas (tidak pernah dikurangi).
    Dihitung dari y data latih yang sedang dipakai, sehingga aman di dalam validasi silang."""

    def __init__(self, ratio):
        self.ratio = ratio

    def __call__(self, y):
        counts = pd.Series(np.asarray(y)).value_counts()
        target = int(counts.max() * self.ratio)
        major = counts.idxmax()
        return {c: target for c, n in counts.items() if c != major and n < target}

    def __repr__(self):
        return f"rasio={self.ratio}"


class MajorityBaseline:
    def __init__(self, label):
        self.label = label

    def predict(self, X):
        return np.full(len(X), self.label)


def _imblearn():
    try:
        from imblearn.over_sampling import SMOTE
        from imblearn.pipeline import Pipeline as ImbPipeline
        return SMOTE, ImbPipeline
    except ImportError:
        return None, None


def _col(name):
    return name.replace(" ", "_")


def _scores(model, X):
    """Skor kontinu untuk AUC: decision_function (SVM, regresi logistik) atau predict_proba (boosting). None bila tidak ada."""
    if hasattr(model, "decision_function"):
        return np.asarray(model.decision_function(X))
    if hasattr(model, "predict_proba"):
        return np.asarray(model.predict_proba(X))
    return None


def _auc_metrics(S, y_te, labels, class_names):
    """ROC-AUC dan PR-AUC satu-lawan-sisanya per kelas. Tidak bergantung ambang keputusan."""
    out = {}
    if S is None:
        return out
    if S.ndim == 1:                                   # biner: skor untuk kelas positif (label kedua)
        cols = {labels[1]: S, labels[0]: -S}
    else:
        if S.shape[1] == 2:                           # predict_proba biner
            cols = {labels[0]: S[:, 0], labels[1]: S[:, 1]}
        else:
            cols = {l: S[:, i] for i, l in enumerate(labels)}
    aucs, aps = [], []
    for i, l in enumerate(labels):
        yb = (np.asarray(y_te) == l).astype(int)
        auc, ap = float(roc_auc_score(yb, cols[l])), float(average_precision_score(yb, cols[l]))
        out[f"AUC_{_col(class_names[i])}"] = auc
        out[f"PRAUC_{_col(class_names[i])}"] = ap
        aucs.append(auc)
        aps.append(ap)
    # ringkasan: biner = kelas positif; multikelas = rata-rata makro
    out["ROC_AUC"] = aucs[-1] if len(labels) == 2 else float(np.mean(aucs))
    out["PR_AUC"] = aps[-1] if len(labels) == 2 else float(np.mean(aps))
    return out


def evaluate_model(name, model, X_te, y_te, labels, class_names, n_train, fit_sec, jenis="SVM"):
    t0 = time.time()
    pred = model.predict(X_te)
    pred_sec = time.time() - t0
    p, r, f, _ = precision_recall_fscore_support(y_te, pred, labels=labels, zero_division=0)
    row = {"Model": name, "Jenis": jenis, "N_latih": int(n_train),
           "Accuracy": float(accuracy_score(y_te, pred)),
           "Balanced_Acc": float(balanced_accuracy_score(y_te, pred)),
           "Macro_F1": float(f1_score(y_te, pred, average="macro")),
           "Weighted_F1": float(f1_score(y_te, pred, average="weighted")),
           "Waktu_latih_dtk": float(fit_sec), "Waktu_prediksi_dtk": float(pred_sec)}
    for i, cn in enumerate(class_names):
        row[f"Precision_{_col(cn)}"] = float(p[i])
        row[f"Recall_{_col(cn)}"] = float(r[i])
        row[f"F1_{_col(cn)}"] = float(f[i])
    row.update(_auc_metrics(_scores(model, X_te), y_te, labels, class_names))
    row["Confusion_matrix"] = confusion_matrix(y_te, pred, labels=labels).tolist()
    return row


def to_deploy_pipeline(model):
    """Buang langkah SMOTE; simpan hanya langkah yang berlaku saat prediksi (scaler + SVM)."""
    if hasattr(model, "named_steps") and "smote" in model.named_steps:
        return SkPipeline([(n, s) for n, s in model.steps if n != "smote"])
    return model


def _stratified_subsample(X, y, n, seed):
    n = min(n, len(y))
    if n >= len(y):
        return X, y
    Xs, _, ys, _ = train_test_split(X, y, train_size=n, stratify=y, random_state=seed)
    return Xs, ys


def run_training(cfg: TrainConfig, log=print, progress=None, should_stop=lambda: False):
    """Jalankan seluruh eksperimen. Mengembalikan dict hasil dan menyimpan model terpilih."""
    t_all = time.time()
    SMOTE, ImbPipeline = _imblearn()
    use_smote = cfg.run_smote or cfg.run_tuning_smote
    if use_smote and SMOTE is None:
        log("PERINGATAN: imbalanced-learn tidak terpasang, eksperimen SMOTE dilewati (pip install imbalanced-learn).")

    path = find_dataset(cfg.data_path)
    log(f"Memuat dataset: {path}")
    df = load_dataset(path)
    summary = dataset_summary(df)
    summary["rata_fitur"] = class_means(df)
    log(f"Dimensi {df.shape}, missing {summary['missing']}, duplikat {summary['duplikat']}")
    if cfg.drop_duplicates:
        df = df.drop_duplicates().reset_index(drop=True)
        log(f"Duplikat dibuang, sisa {len(df):,} baris")

    X, y, class_names, labels = prepare_xy(df, cfg.task)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=cfg.test_size, stratify=y,
                                              random_state=cfg.random_state)
    log(f"Mode {cfg.task}. Latih {len(y_tr):,} | Uji {len(y_te):,}. Proporsi latih: "
        + ", ".join(f"{class_names[labels.index(k)]} {v:.4f}" for k, v in y_tr.value_counts(normalize=True).sort_index().items()))
    X_sub, y_sub = _stratified_subsample(X_tr, y_tr, cfg.n_train_svc, cfg.random_state)
    results, models, grids = [], {}, {}

    def make_smote(r):
        return SMOTE(sampling_strategy=RatioStrategy(r), k_neighbors=cfg.smote_k, random_state=cfg.random_state)

    def fit_eval(name, pipe, Xf, yf, jenis="SVM"):
        t0 = time.time()
        pipe.fit(Xf, yf)
        ft = time.time() - t0
        row = evaluate_model(name, pipe, X_te, y_te, labels, class_names, len(yf), ft, jenis=jenis)
        results.append(row)
        if jenis == "SVM":                       # hanya model SVM yang boleh dipilih untuk aplikasi
            models[name] = pipe
        rec = ", ".join(f"{cn}={row['Recall_' + _col(cn)]:.3f}" for cn in class_names)
        auc = f" | ROC-AUC={row['ROC_AUC']:.3f}" if "ROC_AUC" in row else ""
        log(f"  {name}: acc={row['Accuracy']:.4f} bal={row['Balanced_Acc']:.4f} macroF1={row['Macro_F1']:.4f} | recall {rec}{auc} | latih {ft:.1f}s")

    stages = []
    stages.append(("Baseline mayoritas", lambda: results.append(
        evaluate_model("Baseline mayoritas", MajorityBaseline(y_tr.mode()[0]), X_te, y_te, labels, class_names, len(y_tr), 0.0,
                       jenis="Baseline"))))

    if cfg.run_linear:
        for cw in (None, "balanced"):
            def f(cw=cw):
                fit_eval(f"LinearSVC cw={cw} (latih penuh)",
                         SkPipeline([("scaler", StandardScaler()),
                                     ("svm", LinearSVC(C=1.0, class_weight=cw, dual=False, max_iter=5000, random_state=cfg.random_state))]),
                         X_tr, y_tr)
            stages.append((f"LinearSVC cw={cw}", f))
    if cfg.run_rbf:
        for cw in (None, "balanced"):
            def f(cw=cw):
                fit_eval(f"SVC RBF cw={cw} (latih {len(y_sub):,})",
                         SkPipeline([("scaler", StandardScaler()),
                                     ("svm", SVC(kernel="rbf", C=1.0, gamma="scale", class_weight=cw, random_state=cfg.random_state))]),
                         X_sub, y_sub)
            stages.append((f"SVC RBF cw={cw}", f))
    if cfg.run_smote and SMOTE is not None:
        if cfg.run_linear:
            for r in cfg.smote_ratios:
                def f(r=r):
                    fit_eval(f"LinearSVC + SMOTE rasio {r} (latih penuh)",
                             ImbPipeline([("scaler", StandardScaler()), ("smote", make_smote(r)),
                                          ("svm", LinearSVC(C=1.0, dual=False, max_iter=5000, random_state=cfg.random_state))]),
                             X_tr, y_tr)
                stages.append((f"LinearSVC + SMOTE {r}", f))
        if cfg.run_rbf:
            for r in cfg.smote_ratios_rbf:
                def f(r=r):
                    fit_eval(f"SVC RBF + SMOTE rasio {r} (latih {len(y_sub):,})",
                             ImbPipeline([("scaler", StandardScaler()), ("smote", make_smote(r)),
                                          ("svm", SVC(kernel="rbf", C=1.0, gamma="scale", random_state=cfg.random_state))]),
                             X_sub, y_sub)
                stages.append((f"SVC RBF + SMOTE {r}", f))

    if cfg.run_reference:
        # Pembanding non-SVM untuk menguji batas informasi fitur: bila model yang jauh lebih fleksibel juga mentok di AUC yang
        # sama, keterbatasannya ada pada fitur, bukan pada SVM, SMOTE, atau penyetelan.
        stages.append(("Pembanding: Logistic Regression", lambda: fit_eval(
            "Logistic Regression (pembanding, latih penuh)",
            SkPipeline([("scaler", StandardScaler()),
                        ("m", LogisticRegression(max_iter=2000, class_weight="balanced"))]), X_tr, y_tr, jenis="Pembanding")))
        stages.append(("Pembanding: HistGradientBoosting", lambda: fit_eval(
            "HistGradientBoosting (pembanding, latih penuh)",
            HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, class_weight="balanced",
                                           random_state=cfg.random_state), X_tr, y_tr, jenis="Pembanding")))

    X_tune, y_tune = _stratified_subsample(X_tr, y_tr, cfg.n_tune, cfg.random_state)
    cv = StratifiedKFold(n_splits=cfg.cv_folds, shuffle=True, random_state=cfg.random_state)

    def tune(name, pipe, grid):
        t0 = time.time()
        gs = GridSearchCV(pipe, grid, scoring="f1_macro", cv=cv, n_jobs=cfg.n_jobs, refit=True)
        gs.fit(X_tune, y_tune)
        ft = time.time() - t0
        log(f"  {name}: terbaik {gs.best_params_} | CV f1_macro={gs.best_score_:.4f} | {ft:.0f}s")
        cvr = pd.DataFrame(gs.cv_results_)
        cols = [c for c in cvr.columns if c.startswith("param_")] + ["mean_test_score", "std_test_score", "rank_test_score"]
        tbl = cvr[cols].sort_values("rank_test_score")
        tbl.columns = [str(c).replace("param_", "") for c in tbl.columns]
        grids[name] = tbl
        row = evaluate_model(f"{name} (latih {len(y_tune):,})", gs.best_estimator_, X_te, y_te, labels, class_names, len(y_tune), ft)
        row["CV_f1_macro"] = float(gs.best_score_)
        row["Param_terbaik"] = {str(k): str(v) for k, v in gs.best_params_.items()}
        results.append(row)
        models[row["Model"]] = gs.best_estimator_
        log(f"  -> uji: macroF1={row['Macro_F1']:.4f} bal={row['Balanced_Acc']:.4f}")

    if cfg.run_tuning:
        grid_plain = [{"svm__kernel": ["linear"], "svm__C": [0.1, 1, 10], "svm__class_weight": ["balanced"]},
                {"svm__kernel": ["rbf"], "svm__C": [0.1, 1, 10], "svm__gamma": ["scale", 0.01, 0.1], "svm__class_weight": ["balanced"]},
                {"svm__kernel": ["poly"], "svm__C": [0.1, 1], "svm__gamma": ["scale", 0.01], "svm__degree": [2, 3], "svm__class_weight": ["balanced"]}]
        stages.append(("GridSearchCV (tanpa SMOTE)", lambda g=grid_plain: tune(
            "SVC tuned", SkPipeline([("scaler", StandardScaler()), ("svm", SVC(random_state=cfg.random_state))]), g)))
    if cfg.run_tuning_smote and SMOTE is not None:
        grid_smote = {"smote__sampling_strategy": [RatioStrategy(0.25), RatioStrategy(0.5)],
                "svm__C": [0.1, 1, 10], "svm__gamma": ["scale", 0.01, 0.1]}
        stages.append(("GridSearchCV + SMOTE", lambda g=grid_smote: tune(
            "SVC RBF + SMOTE tuned",
            ImbPipeline([("scaler", StandardScaler()), ("smote", SMOTE(k_neighbors=cfg.smote_k, random_state=cfg.random_state)),
                         ("svm", SVC(kernel="rbf", random_state=cfg.random_state))]), g)))

    total = len(stages)
    for i, (label, fn) in enumerate(stages):
        if should_stop():
            raise TrainingCancelled()
        log(f"[{i + 1}/{total}] {label}")
        if progress:
            progress(i, total, label)
        fn()
    if progress:
        progress(total, total, "Selesai")

    # ---- pemilihan dan penyimpanan ----
    cand = [r for r in results if r["Model"] in models and r.get("Jenis") == "SVM"]
    metric = cfg.select_by if all(cfg.select_by in r for r in cand) else "Macro_F1"
    if not cand:
        raise RuntimeError("Tidak ada model yang dilatih. Periksa konfigurasi.")
    chosen = max(cand, key=lambda r: r[metric])
    log(f"Model terpilih: {chosen['Model']} ({metric}={chosen[metric]:.4f})")
    metrics = {k: v for k, v in chosen.items() if isinstance(v, (int, float))}

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    bundle = {"model": to_deploy_pipeline(models[chosen["Model"]]), "task": cfg.task, "class_names": class_names,
              "labels": [int(v) for v in labels], "feature_names": list(X.columns), "model_name": chosen["Model"],
              "metrics": metrics, "sklearn_version": sklearn.__version__}
    joblib.dump(bundle, MODEL_PATH)
    flat = pd.DataFrame([{k: v for k, v in r.items() if k not in ("Confusion_matrix", "Param_terbaik")} for r in results])
    flat.round(4).to_csv(RESULT_DIR / "hasil_perbandingan_model.csv", index=False)
    for n, tbl in grids.items():
        tbl.round(4).to_csv(RESULT_DIR / f"gridsearch_{re.sub(r'[^A-Za-z0-9]+', '_', n).strip('_')}.csv", index=False)
    out = {"results": results, "chosen": chosen["Model"], "select_by": metric, "summary": summary,
           "class_names": class_names, "config": cfg.to_dict(), "sklearn_version": sklearn.__version__,
           "total_seconds": round(time.time() - t_all, 1), "model_path": str(MODEL_PATH)}
    (RESULT_DIR / "ringkasan.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf8")
    log(f"Selesai dalam {out['total_seconds']} dtk. Model: {MODEL_PATH}")
    return out
