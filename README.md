# Deteksi Status Diabetes dengan SVM (BRFSS 2015): situs + REST API + pelatihan dalam satu proyek

Satu proyek Python (tanpa notebook): pelatihan model, REST API, dan situs web berjalan dari kode yang sama.
**Hanya untuk penelitian dan edukasi; bukan alat diagnosis medis.**

## Struktur
```
app.py            situs web + REST API (Flask)
train_cli.py      pelatihan dari baris perintah
ml/               config.py (preset), data.py, train.py (pipeline pelatihan), jobs.py (job latar belakang), features.py
templates/ static/   tampilan situs (Beranda, Periksa, Latih model, Tentang)
data/             letakkan dataset di sini
model/            svm_diabetes_app.joblib (dibuat otomatis oleh pelatihan)
hasil/            CSV perbandingan model, hasil GridSearchCV, ringkasan.json
```
uji Test
## Menjalankan
```bash
python -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python app.py                     # buka http://127.0.0.1:5000
```
1. Buka halaman **Latih model**, unggah dataset (atau salin ke `data/`), pilih preset, tekan **Mulai latih**.
2. Setelah selesai, model terpilih otomatis dimuat. Buka **Periksa** untuk mencoba.

Atau latih lewat terminal:
```bash
python train_cli.py --preset cepat
python train_cli.py --preset standar --data "C:\path\diabetes_012_health_indicators_BRFSS2015.csv"
python train_cli.py --preset standar --task multiclass --select-by Balanced_Acc --no-smote
```
Preset: **cepat** (puluhan detik), **standar** (setara notebook: baseline, SMOTE, SVC RBF 20.000 baris, GridSearchCV 10.000 baris),
**lengkap** (ditambah tuning dengan SMOTE). Lama pelatihan bergantung komputer.

## Target klasifikasi
| `task` | Arti | Peran |
|---|---|---|
| `binary` (bawaan) | diabetes vs sisanya (tidak diabetes + prediabetes) | **target utama** |
| `multiclass` | tiga kelas asli | pembanding |
| `binary_risiko` | prediabetes+diabetes vs sehat | hanya jika ada justifikasi klinis berbasis rujukan |

Alasan target utama biner: pada uji awal, Logistic Regression, gradient boosting, dan LinearSVC sama-sama memberi AUC prediabetes sekitar 0,70,
sehingga prediabetes tidak terpisahkan oleh 21 fitur ini. SMOTE dan `class_weight` hanya menggeser ambang keputusan (recall naik, presisi turun).
Pelatihan menjalankan model pembanding agar temuan ini bisa Anda periksa di komputer sendiri (`hasil/hasil_perbandingan_model.csv`, kolom `AUC_*`, `PRAUC_*`).

## Isi pelatihan (ml/train.py)
Muat dan validasi data → ringkasan → split 80:20 berstrata → baseline (mayoritas, LinearSVC, SVC RBF; dengan/tanpa `class_weight`)
→ SMOTE di dalam pipeline (hanya data latih; `imbalanced-learn` diperlukan) → GridSearchCV berbasis `f1_macro` (kernel linear/RBF/poly, C, gamma, degree)
→ model pembanding non-SVM (Logistic Regression, HistGradientBoosting; tidak ikut dipilih untuk aplikasi)
→ evaluasi pada data uji (accuracy, balanced accuracy, precision, recall, F1, ROC-AUC, PR-AUC, confusion matrix) → pilih model (`select_by`) → simpan. SMOTE dibuang dari model simpanan; yang tersimpan hanya StandardScaler + SVM.

## REST API
| Metode | Path | Fungsi |
|---|---|---|
| GET | `/api/dataset` | info dataset (ditemukan, baris, distribusi kelas) |
| POST | `/api/dataset` | unggah dataset (`multipart`, field `file`, .csv/.zip) |
| POST | `/api/train` | mulai pelatihan; body JSON, mis. `{"preset":"cepat","task":"multiclass","select_by":"Macro_F1"}` → 202 (409 jika sedang berjalan) |
| GET | `/api/train/status` | state, progress, log, dan hasil perbandingan |
| POST | `/api/train/cancel` | batalkan (berhenti setelah tahap saat ini) |
| GET | `/api/model` | info model aktif, metrik, versi scikit-learn |
| POST | `/api/predict` | prediksi dari 21 fitur (JSON) |
| GET | `/health` | status model dan pelatihan |

```bash
curl -X POST http://127.0.0.1:5000/api/train -H "Content-Type: application/json" -d '{"preset":"cepat"}'
curl http://127.0.0.1:5000/api/train/status
curl -X POST http://127.0.0.1:5000/api/predict -H "Content-Type: application/json" -d '{
 "HighBP":1,"HighChol":1,"CholCheck":1,"BMI":32,"Smoker":0,"Stroke":0,"HeartDiseaseorAttack":0,
 "PhysActivity":1,"Fruits":1,"Veggies":1,"HvyAlcoholConsump":0,"AnyHealthcare":1,"NoDocbcCost":0,
 "GenHlth":3,"MentHlth":0,"PhysHlth":0,"DiffWalk":0,"Sex":0,"Age":9,"Education":5,"Income":6}'
```

## Keamanan
- Server hanya mendengarkan `127.0.0.1`. Endpoint latih/unggah tidak memakai autentikasi, jadi jangan dibuka ke jaringan.
  Untuk publikasi, set `ALLOW_TRAIN=0` (menonaktifkan pelatihan dan unggah) dan pakai server produksi (mis. gunicorn).
- API tidak menerima path berkas dari pengguna; dataset hanya dari folder `data/`.

## Pemecahan masalah
- **`'SimpleImputer' object has no attribute '_fill_dtype'`** atau galat sejenis saat prediksi: berkas model dibuat dengan versi
  scikit-learn lain, atau bukan hasil pelatihan proyek ini. Aplikasi kini mengujinya saat memuat dan menampilkan pesan.
  Solusi: hapus `model/svm_diabetes_app.joblib` (dan model lain yang diarahkan `MODEL_PATH`), lalu latih ulang dengan
  versi scikit-learn yang terpasang di komputer ini.
- **SMOTE dilewati**: `pip install imbalanced-learn`.
- **Windows**: jalankan lewat `python app.py` (bukan dari notebook) agar pelatihan paralel (GridSearchCV) berjalan benar.
- Label opsi (usia, pendidikan, pendapatan) mengikuti kodebook BRFSS; periksa kembali dengan dokumentasi dataset Anda.
