# %% [markdown]
# # 01 · Obtención e integración de datos (ENAHO 2025)
#
# Une cuatro archivos de la ENAHO 2025 (INEI) a nivel de **hogar**:
#
# | Archivo | Módulo | Qué aporta |
# |---|---|---|
# | `Sumaria-2025.csv` | 34 | variable objetivo `POBREZA`, factor de expansión, ubigeo |
# | `Enaho01-2025-100.csv` | 01 | características de la vivienda y servicios |
# | `Enaho01-2025-200.csv` | 02 | edad y sexo de los miembros |
# | `Enaho01A-2025-300.csv` | 03 | nivel educativo del jefe de hogar |
#
# **Importante:** no se usa ninguna variable de ingreso ni de gasto, porque la
# pobreza monetaria se define a partir del gasto; usarlas sería fuga de información.
#
# Los códigos "missing" del INEI (99, 9, 99999) se convierten en `NaN`, y los
# faltantes **se dejan como están**: los imputa el pipeline dentro de cada pliegue.

# %%
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import ARCHIVO_HOGARES, DATA_PROC, DATA_RAW

LLAVE = ["CONGLOME", "VIVIENDA", "HOGAR"]


def leer(nombre: str, columnas: list[str]) -> pd.DataFrame:
    """Lee un CSV del INEI (separador ';', decimal ',', codificación latin-1)."""
    ruta = DATA_RAW / nombre
    if not ruta.exists():
        raise FileNotFoundError(
            f"No se encontró {ruta}. Revisa data/raw/README.md para descargar los microdatos."
        )
    return pd.read_csv(
        ruta, sep=";", decimal=",", encoding="latin-1", usecols=columnas,
        dtype=str, na_values=["", " "], keep_default_na=True,
    )


def num(serie: pd.Series, faltantes=()) -> pd.Series:
    """Convierte a número y marca como NaN los códigos de valor perdido."""
    x = pd.to_numeric(serie.str.strip().str.replace(",", ".", regex=False), errors="coerce")
    return x.mask(x.isin(faltantes))


# %% 1. Sumaria: objetivo y variables geográficas
sumaria = leer("Sumaria-2025.csv",
               LLAVE + ["UBIGEO", "DOMINIO", "ESTRATO", "MIEPERHO", "POBREZA", "FACTOR07"])
sumaria["pobreza"] = num(sumaria["POBREZA"])
sumaria["pobre"] = sumaria["pobreza"].isin([1, 2]).astype(int)  # 1 extremo, 2 no extremo
sumaria["factor"] = num(sumaria["FACTOR07"])
sumaria["miembros"] = num(sumaria["MIEPERHO"])
sumaria["departamento"] = sumaria["UBIGEO"].str[:2].astype(int)
sumaria["area"] = np.where(num(sumaria["ESTRATO"]) <= 5, "urbano", "rural")
dominio = num(sumaria["DOMINIO"])
sumaria["region"] = dominio.map({1: "costa", 2: "costa", 3: "costa", 4: "sierra",
                                 5: "sierra", 6: "sierra", 7: "selva", 8: "lima_metropolitana"})
print("Hogares en Sumaria:", len(sumaria))

# %% 2. Módulo 01: vivienda y servicios
viv = leer("Enaho01-2025-100.csv",
           LLAVE + ["P101", "P102", "P103", "P103A", "P104", "P105A", "P105B", "P106",
                    "P110", "P111A", "P1121", "P113A", "P1142", "P1144"])
viv_out = viv[LLAVE].copy()
viv_out["tipo_vivienda"] = num(viv["P101"])
viv_out["paredes"] = num(viv["P102"])
viv_out["piso"] = num(viv["P103"])
viv_out["techo"] = num(viv["P103A"])
viv_out["habitaciones"] = num(viv["P104"], faltantes=[99])
viv_out["tenencia"] = num(viv["P105A"], faltantes=[9])
# Alquiler: P105B = pagado (inquilinos / compra a plazos), P106 = estimado (resto)
pagado = num(viv["P105B"], faltantes=[99999, 0])
estimado = num(viv["P106"], faltantes=[99999, 0])
viv_out["alquiler_mensual"] = pagado.fillna(estimado)
viv_out["agua"] = num(viv["P110"])
viv_out["desague"] = num(viv["P111A"])
viv_out["electricidad"] = num(viv["P1121"])
viv_out["combustible"] = num(viv["P113A"])
viv_out["celular"] = num(viv["P1142"])
viv_out["internet"] = num(viv["P1144"])

# %% 3. Módulo 02: composición del hogar y jefe de hogar
per = leer("Enaho01-2025-200.csv", LLAVE + ["CODPERSO", "P203", "P207", "P208A"])
per["parentesco"] = num(per["P203"])
per["edad"] = num(per["P208A"])
per["sexo"] = num(per["P207"]).map({1: "hombre", 2: "mujer"})
comp = per.groupby(LLAVE).agg(
    menores_14=("edad", lambda e: int((e < 14).sum())),
    mayores_65=("edad", lambda e: int((e >= 65).sum())),
).reset_index()
jefe = (per[per["parentesco"] == 1]
        .drop_duplicates(LLAVE)[LLAVE + ["CODPERSO", "edad", "sexo"]]
        .rename(columns={"edad": "edad_jefe", "sexo": "sexo_jefe"}))

# %% 4. Módulo 03: educación del jefe de hogar
edu = leer("Enaho01A-2025-300.csv", LLAVE + ["CODPERSO", "P301A"])
edu["educ_jefe"] = num(edu["P301A"], faltantes=[99])
jefe = jefe.merge(edu[LLAVE + ["CODPERSO", "educ_jefe"]], on=LLAVE + ["CODPERSO"], how="left")
jefe = jefe.drop(columns="CODPERSO")

# %% 5. Integración a nivel de hogar
hog = (sumaria
       .merge(viv_out, on=LLAVE, how="left")
       .merge(comp, on=LLAVE, how="left")
       .merge(jefe, on=LLAVE, how="left"))
hog["personas_x_hab"] = hog["miembros"] / hog["habitaciones"]

columnas = [
    "CONGLOME", "VIVIENDA", "HOGAR", "UBIGEO", "factor", "pobreza", "pobre",
    "departamento", "area", "region",
    "miembros", "menores_14", "mayores_65", "edad_jefe", "sexo_jefe", "educ_jefe",
    "habitaciones", "personas_x_hab", "alquiler_mensual",
    "tipo_vivienda", "paredes", "piso", "techo", "tenencia",
    "agua", "desague", "combustible", "electricidad", "celular", "internet",
]
hog = hog[columnas]

DATA_PROC.mkdir(parents=True, exist_ok=True)
hog.to_csv(ARCHIVO_HOGARES, index=False, encoding="utf-8")

# %% 6. Resumen
print(f"Base final: {hog.shape[0]} hogares x {hog.shape[1]} columnas -> {ARCHIVO_HOGARES.name}")
print(f"Hogares de Puno: {(hog['departamento'] == 21).sum()}")
print("Pobreza (muestral):", round(hog["pobre"].mean(), 3))
print("\nPorcentaje de faltantes por variable:")
print((hog.isna().mean() * 100).round(2).loc[lambda s: s > 0].sort_values(ascending=False))
