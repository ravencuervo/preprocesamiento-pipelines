"""Ejecuta todo el análisis en orden: python run_all.py

Si data/raw/ no tiene los microdatos del INEI, se omite el paso 01 y se usa la base
procesada incluida en data/processed/.
"""
import runpy
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parent
sys.path.insert(0, str(RAIZ))
from src.config import DATA_RAW  # noqa: E402

PASOS = [
    "01_preparar_datos.py",
    "02_eda.py",
    "03_escalado_knn.py",
    "04_fuga_informacion.py",
    "05_busqueda_pipeline.py",
    "06_evaluacion_puno.py",
]

for paso in PASOS:
    if paso.startswith("01") and not (DATA_RAW / "Sumaria-2025.csv").exists():
        print(f"\n=== {paso}: omitido (sin microdatos en data/raw, se usa data/processed) ===")
        continue
    print(f"\n=== {paso} ===")
    runpy.run_path(str(RAIZ / "analisis" / paso), run_name="__main__")
