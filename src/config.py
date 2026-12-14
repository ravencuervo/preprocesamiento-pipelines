"""Rutas y definiciones compartidas por todos los scripts del proyecto."""
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
DATA_RAW = RAIZ / "data" / "raw"
DATA_PROC = RAIZ / "data" / "processed"
FIGURAS = RAIZ / "resultados" / "figuras"
TABLAS = RAIZ / "resultados" / "tablas"

ARCHIVO_HOGARES = DATA_PROC / "hogares_enaho2025.csv"

SEMILLA = 2026
CODIGO_PUNO = 21  # primeros dos dígitos del UBIGEO

OBJETIVO = "pobre"

# Variables numéricas: escalas muy distintas (personas, años, soles)
NUMERICAS = [
    "miembros",          # número de miembros del hogar
    "menores_14",        # miembros de 0 a 13 años
    "mayores_65",        # miembros de 65 años a más
    "edad_jefe",         # años
    "educ_jefe",         # nivel educativo (1 = sin nivel ... 12 = posgrado)
    "habitaciones",      # habitaciones de la vivienda
    "personas_x_hab",    # hacinamiento
    "alquiler_mensual",  # soles: pagado o estimado por el hogar (P105B / P106)
]

# Variables categóricas nominales: se codifican con one-hot
CATEGORICAS = [
    "area",            # urbano / rural
    "region",          # costa / sierra / selva / Lima Metropolitana
    "departamento",
    "sexo_jefe",
    "tipo_vivienda",
    "paredes",
    "piso",
    "techo",
    "tenencia",
    "agua",
    "desague",
    "combustible",
    "electricidad",
    "celular",
    "internet",
]

FIG_DPI = 150
