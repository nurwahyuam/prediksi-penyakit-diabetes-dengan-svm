"""Definisi 21 fitur BRFSS (nama kolom, label Indonesia, batas nilai). Dipakai bersama oleh pelatihan dan aplikasi web."""

YN = [(0, "Tidak"), (1, "Ya")]

# Deskripsi fitur: nama kolom dataset (harus persis sama dengan saat pelatihan),
# label Indonesia, dan batas nilai. Arti kode mengikuti dokumentasi dataset/kodebook BRFSS;
# periksa kembali terhadap dokumentasi dataset yang Anda pakai.
FEATURES = [
    {"group": "Data diri", "name": "Sex", "label": "Jenis kelamin", "type": "select", "options": [(0, "Perempuan"), (1, "Laki-laki")]},
    {"group": "Data diri", "name": "Age", "label": "Kategori usia", "type": "select", "options": [
        (1, "18–24"), (2, "25–29"), (3, "30–34"), (4, "35–39"), (5, "40–44"), (6, "45–49"), (7, "50–54"),
        (8, "55–59"), (9, "60–64"), (10, "65–69"), (11, "70–74"), (12, "75–79"), (13, "80 tahun atau lebih")]},
    {"group": "Data diri", "name": "BMI", "label": "Indeks massa tubuh (BMI)", "type": "number", "min": 10, "max": 100, "step": 0.1,
     "help": "Berat badan (kg) dibagi tinggi badan (m) kuadrat."},
    {"group": "Kondisi kesehatan", "name": "HighBP", "label": "Pernah didiagnosis tekanan darah tinggi", "type": "select", "options": YN},
    {"group": "Kondisi kesehatan", "name": "HighChol", "label": "Pernah didiagnosis kolesterol tinggi", "type": "select", "options": YN},
    {"group": "Kondisi kesehatan", "name": "CholCheck", "label": "Pemeriksaan kolesterol dalam 5 tahun terakhir", "type": "select", "options": YN},
    {"group": "Kondisi kesehatan", "name": "Stroke", "label": "Pernah stroke", "type": "select", "options": YN},
    {"group": "Kondisi kesehatan", "name": "HeartDiseaseorAttack", "label": "Penyakit jantung koroner atau pernah serangan jantung", "type": "select", "options": YN},
    {"group": "Kondisi kesehatan", "name": "DiffWalk", "label": "Kesulitan berjalan atau naik tangga", "type": "select", "options": YN},
    {"group": "Kondisi kesehatan", "name": "GenHlth", "label": "Penilaian kesehatan umum", "type": "select", "options": [
        (1, "1 – Sangat baik"), (2, "2 – Baik"), (3, "3 – Cukup"), (4, "4 – Kurang"), (5, "5 – Buruk")]},
    {"group": "Kondisi kesehatan", "name": "MentHlth", "label": "Hari dengan kesehatan mental kurang baik (30 hari terakhir)", "type": "number", "min": 0, "max": 30, "step": 1},
    {"group": "Kondisi kesehatan", "name": "PhysHlth", "label": "Hari dengan kesehatan fisik kurang baik (30 hari terakhir)", "type": "number", "min": 0, "max": 30, "step": 1},
    {"group": "Gaya hidup", "name": "Smoker", "label": "Pernah merokok minimal 100 batang seumur hidup", "type": "select", "options": YN},
    {"group": "Gaya hidup", "name": "PhysActivity", "label": "Aktivitas fisik dalam 30 hari terakhir (di luar pekerjaan)", "type": "select", "options": YN},
    {"group": "Gaya hidup", "name": "Fruits", "label": "Makan buah minimal sekali sehari", "type": "select", "options": YN},
    {"group": "Gaya hidup", "name": "Veggies", "label": "Makan sayur minimal sekali sehari", "type": "select", "options": YN},
    {"group": "Gaya hidup", "name": "HvyAlcoholConsump", "label": "Peminum alkohol berat", "type": "select", "options": YN},
    {"group": "Layanan kesehatan dan sosial-ekonomi", "name": "AnyHealthcare", "label": "Memiliki jaminan atau akses layanan kesehatan", "type": "select", "options": YN},
    {"group": "Layanan kesehatan dan sosial-ekonomi", "name": "NoDocbcCost", "label": "Tidak berobat ke dokter dalam 12 bulan terakhir karena biaya", "type": "select", "options": YN},
    {"group": "Layanan kesehatan dan sosial-ekonomi", "name": "Education", "label": "Tingkat pendidikan", "type": "select", "options": [
        (1, "1 – Tidak sekolah atau TK"), (2, "2 – SD"), (3, "3 – SMP (belum lulus SMA)"),
        (4, "4 – Lulus SMA"), (5, "5 – Pernah kuliah atau pendidikan vokasi"), (6, "6 – Lulus perguruan tinggi")]},
    {"group": "Layanan kesehatan dan sosial-ekonomi", "name": "Income", "label": "Kategori pendapatan rumah tangga", "type": "select", "options": [
        (1, "1 – Terendah"), (2, "2"), (3, "3"), (4, "4"), (5, "5"), (6, "6"), (7, "7"), (8, "8 – Tertinggi")],
     "help": "Skala 1–8 dari BRFSS (kategori pendapatan dalam dolar AS); pilih tingkat relatif."},
]
GROUPS = []
for f in FEATURES:
    if f["group"] not in GROUPS:
        GROUPS.append(f["group"])
DEFAULTS = {"Sex": 0, "Age": 7, "BMI": 27, "HighBP": 0, "HighChol": 0, "CholCheck": 1, "Stroke": 0,
            "HeartDiseaseorAttack": 0, "DiffWalk": 0, "GenHlth": 3, "MentHlth": 0, "PhysHlth": 0,
            "Smoker": 0, "PhysActivity": 1, "Fruits": 1, "Veggies": 1, "HvyAlcoholConsump": 0,
            "AnyHealthcare": 1, "NoDocbcCost": 0, "Education": 5, "Income": 6}

RISK_PRESET = {"Sex": 1, "Age": 10, "BMI": 34, "HighBP": 1, "HighChol": 1, "CholCheck": 1, "Stroke": 0,
               "HeartDiseaseorAttack": 0, "DiffWalk": 1, "GenHlth": 4, "MentHlth": 5, "PhysHlth": 10,
               "Smoker": 1, "PhysActivity": 0, "Fruits": 0, "Veggies": 1, "HvyAlcoholConsump": 0,
               "AnyHealthcare": 1, "NoDocbcCost": 0, "Education": 4, "Income": 4}

FEATURE_NAMES = [f["name"] for f in FEATURES]
