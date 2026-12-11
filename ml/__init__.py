"""Modul pembelajaran mesin: konfigurasi, data, pelatihan, dan manajemen job."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# Pastikan proses pekerja (joblib/loky) dapat mengimpor paket `ml` saat GridSearchCV memakai n_jobs=-1.
_pp = os.environ.get("PYTHONPATH", "")
if str(ROOT) not in _pp.split(os.pathsep):
    os.environ["PYTHONPATH"] = str(ROOT) + (os.pathsep + _pp if _pp else "")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
