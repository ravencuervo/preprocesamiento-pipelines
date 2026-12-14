# %% [markdown]
# # 02 · Análisis exploratorio: ¿por qué hace falta preprocesar?
#
# Muestra tres problemas de los **datos reales**, los mismos de la diapositiva "Datos reales":
#
# 1. La pobreza es desigual en el territorio: Puno está muy por encima del promedio nacional.
# 2. Hay **valores faltantes**, y no ocurren al azar (MCAR, MAR o MNAR).
# 3. Las variables están en **escalas muy distintas** (personas, años, soles).
#
# Las tasas de pobreza usan el factor de expansión (`FACTOR07`) para ser representativas.

# %%
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import CODIGO_PUNO, DEPARTAMENTOS, NUMERICAS, TABLAS
from src.graficos import NARANJA, TEXTO, VERDE, guardar, plt
from src.pipeline import cargar_datos

X, y, df = cargar_datos()
TABLAS.mkdir(parents=True, exist_ok=True)


def tasa(d):
    return np.average(d["pobre"], weights=d["factor"])


# %% 1. Pobreza por departamento (ponderada)
pob = (df.groupby("departamento").apply(tasa, include_groups=False)
       .rename("pobreza").reset_index())
pob["nombre"] = pob["departamento"].map(DEPARTAMENTOS)
pob = pob.sort_values("pobreza")
nacional = tasa(df)
puno = tasa(df[df["departamento"] == CODIGO_PUNO])
print(f"Pobreza monetaria 2025 (ponderada): Perú {nacional:.1%} | Puno {puno:.1%}")

fig, ax = plt.subplots(figsize=(8, 8))
colores = [NARANJA if d == CODIGO_PUNO else VERDE for d in pob["departamento"]]
ax.barh(pob["nombre"], pob["pobreza"] * 100, color=colores, height=0.75,
        edgecolor="white", linewidth=1.5)
ax.axvline(nacional * 100, ls=":", lw=2, color=TEXTO)
ax.text(nacional * 100 + 0.5, 0, f"Perú {nacional:.1%}".replace(".", ","), color=TEXTO, va="center")
fila_puno = list(pob["departamento"]).index(CODIGO_PUNO)
ax.text(puno * 100 + 0.5, fila_puno, f"{puno:.1%}".replace(".", ","), va="center",
        fontweight="bold", color=TEXTO)
ax.set_xlabel("Hogares en situación de pobreza (%)")
ax.set_title("Pobreza monetaria por departamento, ENAHO 2025")
guardar(fig, "01_pobreza_departamentos.png")
pob.to_csv(TABLAS / "pobreza_departamentos.csv", index=False)

# %% 2. Valores faltantes
faltantes = (X.isna().mean() * 100).sort_values()
faltantes = faltantes[faltantes > 0]
print("\nFaltantes (%):\n", faltantes.round(2))

fig, ax = plt.subplots(figsize=(7, 4))
ax.barh(faltantes.index, faltantes.values, color=VERDE, height=0.6)
for i, v in enumerate(faltantes.values):
    ax.text(v + 0.05, i, f"{v:.2f} %".replace(".", ","), va="center", color=TEXTO)
ax.set_xlabel("% de hogares con el dato faltante")
ax.set_title("Variables con valores faltantes")
ax.set_xlim(0, faltantes.max() * 1.25)
guardar(fig, "02_faltantes.png")

# ¿Los faltantes ocurren al azar? Comparamos la pobreza entre hogares con y sin dato.
mecanismo = []
for col in faltantes.index:
    falta = X[col].isna()
    if falta.sum() < 10:
        continue
    mecanismo.append({
        "variable": col,
        "n_faltantes": int(falta.sum()),
        "pobreza_con_dato": round(df.loc[~falta, "pobre"].mean(), 3),
        "pobreza_sin_dato": round(df.loc[falta, "pobre"].mean(), 3),
        "rural_con_dato": round((df.loc[~falta, "area"] == "rural").mean(), 3),
        "rural_sin_dato": round((df.loc[falta, "area"] == "rural").mean(), 3),
    })
mecanismo = pd.DataFrame(mecanismo)
print("\nFaltantes vs. pobreza y área:\n", mecanismo.to_string(index=False))
mecanismo.to_csv(TABLAS / "mecanismo_faltantes.csv", index=False)

# %% 3. Escalas distintas: rangos de las variables numéricas
rangos = X[NUMERICAS].describe().T[["min", "50%", "max", "mean", "std"]].round(2)
print("\nRangos de las variables numéricas:\n", rangos)
rangos.to_csv(TABLAS / "rangos_numericas.csv")

# Diagrama de dispersión antes y después de estandarizar (como las diapositivas 5 y 6)
muestra = df.dropna(subset=["alquiler_mensual", "personas_x_hab"]).sample(1500, random_state=1)
fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
for ax, z in zip(axes, [False, True]):
    a, b = muestra["alquiler_mensual"], muestra["personas_x_hab"]
    if z:
        a, b = (a - a.mean()) / a.std(), (b - b.mean()) / b.std()
    for clase, color, etiqueta in [(0, VERDE, "no pobre"), (1, NARANJA, "pobre")]:
        m = muestra["pobre"] == clase
        ax.scatter(a[m], b[m], s=14, alpha=0.6, color=color, label=etiqueta,
                   edgecolors="white", linewidths=0.4)
    if z:
        ax.set_xlim(-1.5, 6)
        ax.set_ylim(-2, 6)
        ax.set_xlabel("alquiler mensual (z)")
        ax.set_ylabel("personas por habitación (z)")
        ax.set_title("Después: z = (x − media) / s")
    else:
        ax.set_xlim(0, 4000)
        ax.set_ylim(0, 4000)
        ax.set_aspect("equal")
        ax.set_xlabel("alquiler mensual (S/)")
        ax.set_ylabel("personas por habitación")
        ax.set_title("Antes: el alquiler domina la distancia")
axes[1].legend(loc="upper right")
guardar(fig, "03_escalas_distintas.png")

# %% 4. Puno frente al resto del país en algunas variables clave
comparar = df.assign(zona=np.where(df["departamento"] == CODIGO_PUNO, "Puno", "Resto del Perú"))
resumen = comparar.groupby("zona").agg(
    hogares=("pobre", "size"),
    rural=("area", lambda s: (s == "rural").mean()),
    piso_tierra=("piso", lambda s: (s == 6).mean()),
    sin_internet=("internet", lambda s: (s == 0).mean()),
    sin_desague_red=("desague", lambda s: (~s.isin([1, 2])).mean()),
    educ_jefe_mediana=("educ_jefe", "median"),
    alquiler_mediano=("alquiler_mensual", "median"),
).round(3)
print("\nPuno vs. resto del país:\n", resumen.T)
resumen.T.to_csv(TABLAS / "puno_vs_peru.csv")
