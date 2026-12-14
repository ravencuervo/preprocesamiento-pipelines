# %% [markdown]
# # 04 · Fuga de información (diapositivas 12 y 13)
#
# **Regla:** todo lo que se *aprende* de los datos (medianas, medias, desviaciones,
# qué variables seleccionar) se aprende solo con el entrenamiento de cada pliegue.
#
# **Experimento A, "ruido puro, exactitud inflada":** tomamos 200 hogares reales de la ENAHO
# (100 pobres y 100 no pobres) y les asignamos 10 000 variables de **ruido aleatorio**.
# No existe ninguna relación real, así que lo honesto es acertar alrededor de 0,5.
#   * Incorrecto: elegir las 20 variables "más relacionadas" con la pobreza usando
#     los 200 hogares y recién después hacer validación cruzada.
#   * Correcto: la selección va **dentro** del pipeline y se repite en cada pliegue.
#
# **Experimento B, datos reales:** imputar y estandarizar con toda la base antes de la
# validación cruzada, frente a hacerlo dentro del pipeline.

# %%
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import SEMILLA, TABLAS
from src.graficos import NARANJA, VERDE, barras_comparacion, guardar, plt
from src.pipeline import (cargar_datos, construir_pipeline, construir_preprocesador, dividir,
                          validacion_cruzada)

X, y, df = cargar_datos()
rng = np.random.default_rng(SEMILLA)

# %% Experimento A: ruido puro
idx = pd.concat([
    df[df["pobre"] == 1].sample(100, random_state=SEMILLA),
    df[df["pobre"] == 0].sample(100, random_state=SEMILLA),
]).index
y_ruido = y.loc[idx].to_numpy()
X_ruido = rng.normal(size=(len(idx), 10_000))
cv_a = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEMILLA)

# Incorrecto: la selección ve las etiquetas de TODOS los hogares, incluidos los de validación
X_seleccion_previa = SelectKBest(f_classif, k=20).fit_transform(X_ruido, y_ruido)
incorrecto = cross_val_score(LogisticRegression(max_iter=1000), X_seleccion_previa, y_ruido,
                             cv=cv_a, scoring="accuracy")

# Correcto: selección + modelo en un solo pipeline
pipe_ruido = Pipeline([
    ("seleccion", SelectKBest(f_classif, k=20)),
    ("modelo", LogisticRegression(max_iter=1000)),
])
correcto = cross_val_score(pipe_ruido, X_ruido, y_ruido, cv=cv_a, scoring="accuracy")

print(f"Ruido puro | selección ANTES de la CV: exactitud = {incorrecto.mean():.3f}")
print(f"Ruido puro | selección DENTRO del pipeline: exactitud = {correcto.mean():.3f}")

fig, ax = plt.subplots(figsize=(6, 4.5))
barras_comparacion(ax, ["× selección antes de la CV", "✓ dentro del pipeline"],
                   [incorrecto.mean(), correcto.mean()], [NARANJA, VERDE], formato="{:.2f}",
                   referencia=0.5, texto_ref="azar = 0,5")
ax.set_title("Ruido puro, exactitud inflada por la fuga")
guardar(fig, "05_fuga_ruido.png")

# %% Experimento B: preprocesar con toda la base vs. dentro de cada pliegue (datos reales)
X_train, X_test, y_train, y_test = dividir(X, y)
cv = validacion_cruzada()
knn = KNeighborsClassifier(n_neighbors=15)

# Incorrecto: medianas, medias y desviaciones calculadas con TODO el entrenamiento,
# incluidos los hogares que luego sirven de validación en cada pliegue
X_prep_global = construir_preprocesador().fit_transform(X_train)
auc_global = cross_val_score(knn, X_prep_global, y_train, cv=cv, scoring="roc_auc", n_jobs=-1)

# Correcto: el pipeline reajusta el preprocesamiento en cada pliegue
auc_pipe = cross_val_score(construir_pipeline(knn), X_train, y_train, cv=cv, scoring="roc_auc",
                           n_jobs=-1)
print(f"\nDatos reales | preprocesar antes de la CV: AUC = {auc_global.mean():.4f}")
print(f"Datos reales | preprocesar dentro del pipeline: AUC = {auc_pipe.mean():.4f}")

tabla = pd.DataFrame([
    {"experimento": "A: ruido puro (200 hogares, 10 000 variables)", "metrica": "exactitud",
     "fuera_del_pipeline": incorrecto.mean(), "dentro_del_pipeline": correcto.mean()},
    {"experimento": "B: ENAHO real (imputar + escalar)", "metrica": "roc_auc",
     "fuera_del_pipeline": auc_global.mean(), "dentro_del_pipeline": auc_pipe.mean()},
]).round(4)
TABLAS.mkdir(parents=True, exist_ok=True)
tabla.to_csv(TABLAS / "fuga_informacion.csv", index=False)
print("\n", tabla.to_string(index=False))
