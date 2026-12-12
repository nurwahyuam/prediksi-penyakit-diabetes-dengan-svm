"""Situs web + REST API + pelatihan model, dalam satu aplikasi Flask.

Menjalankan:  python app.py   lalu buka http://127.0.0.1:5000
Latih lewat web (halaman /latih), REST API (/api/train), atau CLI (python train_cli.py).
Aplikasi ini ALAT PENELITIAN/EDUKASI, bukan alat diagnosis medis.
"""
import json
import os
import tempfile
import warnings

import joblib
import numpy as np
import pandas as pd
import sklearn
from flask import Flask, jsonify, render_template, request

from ml.config import DATA_DIR, MODEL_PATH, PRESETS, RESULT_DIR, ROOT, SELECT_OPTIONS, make_config
from ml.data import dataset_info, validate_columns
from ml.features import DEFAULTS, FEATURES, GROUPS, RISK_PRESET
from ml.jobs import TrainingJob

ALLOW_TRAIN = os.environ.get("ALLOW_TRAIN", "1") == "1"
MODEL_CANDIDATES = [os.environ.get("MODEL_PATH"), str(MODEL_PATH), str(ROOT / "svm_diabetes_app.joblib")]

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 300 * 1024 * 1024  # batas unggah dataset 300 MB

BUNDLE, LOAD_ERROR = None, None


def _selftest(bundle):
    """Uji prediksi pada nilai awal agar model yang rusak/tidak cocok terdeteksi saat dimuat, bukan saat pengguna menekan Prediksi."""
    names = bundle["feature_names"]
    row = {n: float(DEFAULTS.get(n, 0)) for n in names}
    bundle["model"].predict(pd.DataFrame([row])[names])


def _minor(v):
    return ".".join(str(v).split(".")[:2])


def load_bundle(prefer=None):
    tried = []
    for path in [prefer] + MODEL_CANDIDATES:
        if not path:
            continue
        path = os.path.abspath(path)
        if path in tried:
            continue
        tried.append(path)
        if not os.path.isfile(path):
            continue
        try:
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                bundle = joblib.load(path)
                _selftest(bundle)
        except Exception as exc:
            trained = None
            try:
                trained = bundle.get("sklearn_version")
            except Exception:
                pass
            return None, (f"Model pada {path} tidak dapat dipakai ({type(exc).__name__}: {exc}). "
                          f"Penyebab umum: model dilatih dengan scikit-learn {trained or 'versi lain'} sedangkan yang terpasang "
                          f"{sklearn.__version__}, atau berkas itu bukan hasil pelatihan proyek ini. "
                          "Solusi: hapus berkas tersebut lalu latih ulang di halaman Latih model "
                          "(atau jalankan python train_cli.py --preset cepat).")
        bundle["_path"] = path
        bundle["_warnings"] = [str(x.message)[:200] for x in w]
        trained = bundle.get("sklearn_version")
        if trained and _minor(trained) != _minor(sklearn.__version__):
            bundle["_warnings"].append(f"Versi scikit-learn berbeda: model dilatih dengan {trained}, terpasang {sklearn.__version__}. "
                                       "Disarankan melatih ulang.")
        return bundle, None
    return None, ("Model belum ada. Buka halaman Latih model untuk melatihnya, atau jalankan "
                  "python train_cli.py --preset cepat. Lokasi yang dicari: " + "; ".join(tried))


def reload_bundle(_out=None):
    """Muat ulang model. Setelah pelatihan, model yang baru disimpan diprioritaskan."""
    global BUNDLE, LOAD_ERROR
    BUNDLE, LOAD_ERROR = load_bundle(prefer=str(MODEL_PATH) if _out is not None else None)


reload_bundle()
JOB = TrainingJob(on_done=reload_bundle)


# ----------------------------------------------------------------- prediksi
def parse_inputs(values):
    """Validasi dan ubah input menjadi dict {nama_fitur: float}. Mengembalikan (row, errors)."""
    row, errors = {}, {}
    for f in FEATURES:
        raw = values.get(f["name"])
        if raw is None or str(raw).strip() == "":
            errors[f["name"]] = "Wajib diisi."
            continue
        try:
            val = float(str(raw).replace(",", "."))
        except ValueError:
            errors[f["name"]] = "Harus berupa angka."
            continue
        if not np.isfinite(val):
            errors[f["name"]] = "Nilai tidak valid."
            continue
        if f["type"] == "select":
            if val not in [float(o[0]) for o in f["options"]]:
                errors[f["name"]] = "Pilihan tidak valid."
                continue
        elif not (f["min"] <= val <= f["max"]):
            errors[f["name"]] = f"Harus antara {f['min']} dan {f['max']}."
            continue
        row[f["name"]] = val
    return row, errors


TONE_NOTES = {
    ("multiclass", "ok"): "Model memprediksi kelas ini, tetapi hasil ini tidak menyingkirkan kemungkinan diabetes. Model dapat melewatkan kasus, terutama prediabetes.",
    ("multiclass", "warn"): "Prediksi prediabetes bersifat tidak pasti karena kelas ini sangat jarang pada data pelatihan dan sulit dikenali model. Konfirmasikan dengan pemeriksaan gula darah oleh tenaga kesehatan.",
    ("multiclass", "bad"): "Prediksi ini bukan diagnosis. Diagnosis diabetes memerlukan pemeriksaan laboratorium oleh tenaga kesehatan, misalnya gula darah atau HbA1c.",
    ("binary", "ok"): "Model tidak memperkirakan Anda termasuk kelas diabetes. Ini bukan jaminan: model dapat melewatkan kasus, dan model ini tidak membedakan prediabetes.",
    ("binary", "bad"): "Model memperkirakan Anda termasuk kelas diabetes. Ini bukan diagnosis: sebagian besar tanda positif model dapat keliru, sehingga perlu pemeriksaan gula darah atau HbA1c oleh tenaga kesehatan.",
    ("binary_risiko", "ok"): "Model tidak memperkirakan Anda berisiko. Ini bukan jaminan, dan model dapat melewatkan kasus.",
    ("binary_risiko", "warn"): "Model memperkirakan Anda berisiko (prediabetes atau diabetes). Ini bukan diagnosis; konfirmasikan dengan pemeriksaan gula darah atau HbA1c oleh tenaga kesehatan.",
}


def tone_for(task, kelas):
    if task == "binary":
        return "ok" if kelas == 0 else "bad"
    if task == "binary_risiko":
        return "ok" if kelas == 0 else "warn"
    return {0: "ok", 1: "warn", 2: "bad"}.get(kelas, "ok")


def predict_row(row):
    names = BUNDLE["feature_names"]
    missing = [n for n in names if n not in row]
    if missing:
        raise ValueError("Fitur model tidak ada pada formulir: " + ", ".join(missing))
    df = pd.DataFrame([row])[names]
    model = BUNDLE["model"]
    pred = int(model.predict(df)[0])
    class_names = BUNDLE["class_names"]
    labels = BUNDLE.get("labels") or list(range(len(class_names)))
    label = class_names[labels.index(pred)]
    scores = None
    if hasattr(model, "decision_function"):
        d = np.atleast_1d(np.asarray(model.decision_function(df))).reshape(1, -1)[0]
        if len(d) == len(class_names):
            lo, hi = float(d.min()), float(d.max())
            span = (hi - lo) or 1.0
            scores = [{"nama": n, "nilai": round(float(v), 3), "persen": round(100 * (float(v) - lo) / span)}
                      for n, v in zip(class_names, d)]
        elif len(d) == 1 and len(class_names) == 2:
            v = float(d[0])
            p1 = round(100.0 / (1.0 + float(np.exp(-np.clip(v, -20.0, 20.0)))))
            scores = [{"nama": class_names[0], "nilai": round(-v, 3), "persen": 100 - p1},
                      {"nama": class_names[1], "nilai": round(v, 3), "persen": p1}]
    return {"kelas": pred, "label": label, "skor": scores}


def _load_summary():
    path = RESULT_DIR / "ringkasan.json"
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf8"))
    except Exception:
        return None


def _build_compare_chart(row):
    summary_doc = _load_summary()
    if not summary_doc:
        return None
    rata = (summary_doc.get("summary") or {}).get("rata_fitur") or {}
    if not rata:
        return None
    meta = {
        "BMI": {"label": "BMI", "max": 60.0},
        "GenHlth": {"label": "Kesehatan Umum", "max": 5.0},
        "Age": {"label": "Kelompok Usia", "max": 13.0},
        "Income": {"label": "Pendapatan", "max": 8.0},
        "HighBP": {"label": "Tekanan Darah Tinggi", "max": 1.0},
        "HighChol": {"label": "Kolesterol Tinggi", "max": 1.0},
    }
    classes = list(rata.keys())
    items = []
    for key, info_m in meta.items():
        if key not in row:
            continue
        series = [{"nama": c, "nilai": round(float(rata[c][key]), 2)} for c in classes if key in rata[c]]
        if not series:
            continue
        items.append({"key": key, "label": info_m["label"], "max": info_m["max"], "user": round(float(row[key]), 2), "series": series})
    return {"classes": classes, "items": items} if items else None


def model_info():
    if not BUNDLE:
        return None
    m = BUNDLE.get("metrics") or {}
    shown = []
    for key, text in [("Accuracy", "Accuracy"), ("Balanced_Acc", "Balanced accuracy"), ("Macro_F1", "Macro-F1"), ("ROC_AUC", "ROC-AUC")]:
        if key in m:
            shown.append((text, f"{m[key]:.3f}"))
    for key, val in m.items():
        if key.startswith("Recall_"):
            shown.append((f"Recall {key[7:].replace('_', ' ').lower()}", f"{val:.3f}"))
    rp = m.get("Recall_Prediabetes")
    return {"nama": BUNDLE.get("model_name", "-"), "task": BUNDLE.get("task", "-"), "metrik": shown,
            "recall_pre": (f"{rp:.3f}".replace(".", ",") if isinstance(rp, (int, float)) else None),
            "tiga_kelas": BUNDLE.get("task") == "multiclass",
            "peringatan": BUNDLE.get("_warnings", [])}


# Angka dataset hasil eksplorasi pada berkas diabetes_012_health_indicators_BRFSS2015.csv
DATASET_STATS = {"baris": "253.680", "fitur": 21, "kelas": [
    {"nama": "Tidak diabetes", "jumlah": "213.703", "persen": 84.24, "tone": "ok"},
    {"nama": "Prediabetes", "jumlah": "4.631", "persen": 1.83, "tone": "warn"},
    {"nama": "Diabetes", "jumlah": "35.346", "persen": 13.93, "tone": "bad"}]}


def group_counts():
    counts = {}
    for f in FEATURES:
        counts[f["group"]] = counts.get(f["group"], 0) + 1
    return counts


def page(template, active, **ctx):
    return render_template(template, active=active, info=model_info(), load_error=LOAD_ERROR,
                           stats=DATASET_STATS, allow_train=ALLOW_TRAIN, **ctx)


# ----------------------------------------------------------------- halaman
@app.route("/")
def beranda():
    return page("beranda.html", "beranda", groups=GROUPS, counts=group_counts())


@app.route("/tentang")
def tentang():
    return page("tentang.html", "tentang", ringkasan=_load_summary())


@app.route("/periksa", methods=["GET", "POST"])
def periksa():
    values, errors, result = dict(DEFAULTS), {}, None
    compare_chart = None
    if request.method == "POST":
        values = {f["name"]: request.form.get(f["name"], "") for f in FEATURES}
        if BUNDLE is None:
            errors["_model"] = LOAD_ERROR
        else:
            row, errors = parse_inputs(values)
            if not errors:
                try:
                    result = predict_row(row)
                    result["tone"] = tone_for(BUNDLE.get("task"), result["kelas"])
                    result["catatan"] = TONE_NOTES[(BUNDLE.get("task", "multiclass"), result["tone"])]
                    compare_chart = _build_compare_chart(row)
                except Exception as exc:
                    errors["_model"] = f"Prediksi gagal: {exc}"
    return page("periksa.html", "periksa", features=FEATURES, groups=GROUPS, values=values, errors=errors,
                result=result, compare_chart=compare_chart, presets={"default": DEFAULTS, "risk": RISK_PRESET})


@app.route("/latih")
def latih():
    return page("latih.html", "latih", presets=PRESETS, select_options=SELECT_OPTIONS)


# ----------------------------------------------------------------- REST API
@app.route("/api/predict", methods=["POST"])
def api_predict():
    if BUNDLE is None:
        return jsonify({"error": LOAD_ERROR}), 503
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "Body harus berupa JSON objek berisi 21 fitur."}), 400
    row, errors = parse_inputs(payload)
    if errors:
        return jsonify({"error": "Input tidak valid.", "detail": errors}), 422
    try:
        return jsonify(predict_row(row))
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.route("/api/model")
def api_model():
    if BUNDLE is None:
        return jsonify({"loaded": False, "error": LOAD_ERROR})
    return jsonify({"loaded": True, "path": BUNDLE.get("_path"), "sklearn_terpasang": sklearn.__version__,
                    "model_name": BUNDLE.get("model_name"), "task": BUNDLE.get("task"),
                    "class_names": BUNDLE.get("class_names"), "metrics": BUNDLE.get("metrics"),
                    "feature_names": BUNDLE.get("feature_names"), "sklearn_version": BUNDLE.get("sklearn_version")})


@app.route("/api/dataset", methods=["GET", "POST"])
def api_dataset():
    if request.method == "GET":
        return jsonify(dataset_info())
    if not ALLOW_TRAIN:
        return jsonify({"error": "Fitur latih dinonaktifkan (ALLOW_TRAIN=0)."}), 403
    f = request.files.get("file")
    if f is None or not f.filename:
        return jsonify({"error": "Pilih berkas CSV atau ZIP (field 'file')."}), 400
    ext = os.path.splitext(f.filename)[1].lower()
    if ext not in (".csv", ".zip"):
        return jsonify({"error": "Hanya berkas .csv atau .zip yang diterima."}), 400
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(suffix=ext, dir=DATA_DIR)
    os.close(fd)
    try:
        f.save(tmp)
        validate_columns(pd.read_csv(tmp, nrows=5).columns)
    except Exception as exc:
        os.remove(tmp)
        return jsonify({"error": f"Berkas tidak valid: {exc}"}), 422
    dest = DATA_DIR / f"diabetes_012_health_indicators_BRFSS2015{ext}"
    for old in DATA_DIR.glob("diabetes_012_health_indicators_BRFSS2015.*"):
        if old.suffix.lower() in (".csv", ".zip") and old != dest:
            old.unlink()
    os.replace(tmp, dest)
    return jsonify(dataset_info()), 201


@app.route("/api/train", methods=["POST"])
def api_train():
    if not ALLOW_TRAIN:
        return jsonify({"error": "Fitur latih dinonaktifkan (ALLOW_TRAIN=0)."}), 403
    payload = request.get_json(silent=True) or {}
    info = dataset_info()
    if not info.get("found") or info.get("error"):
        return jsonify({"error": info.get("error") or "Dataset belum ada. Unggah dulu lewat /api/dataset."}), 400
    try:
        cfg = make_config(payload.get("preset", "cepat"), payload)
        JOB.start(cfg)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except RuntimeError as exc:
        return jsonify({"error": str(exc)}), 409
    return jsonify({"state": "running", "config": cfg.to_dict()}), 202


@app.route("/api/train/status")
def api_train_status():
    return jsonify(JOB.status())


@app.route("/api/results")
def api_results():
    data = _load_summary()
    if not data:
        return jsonify({"available": False})
    data["available"] = True
    return jsonify(data)


@app.route("/api/train/cancel", methods=["POST"])
def api_train_cancel():
    if not ALLOW_TRAIN:
        return jsonify({"error": "Fitur latih dinonaktifkan (ALLOW_TRAIN=0)."}), 403
    JOB.cancel()
    return jsonify({"state": JOB.state})


@app.route("/health")
def health():
    return jsonify({"model_loaded": BUNDLE is not None, "error": LOAD_ERROR, "training": JOB.state})


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", 5000)), debug=False, threaded=True)
