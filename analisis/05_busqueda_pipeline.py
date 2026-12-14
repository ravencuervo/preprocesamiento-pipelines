# %% [markdown]
# # 05 · Buscar en todo el pipeline (diapositivas 14 y 15)
#
# `GridSearchCV` recibe el **pipeline completo**. En cada uno de los 5 pliegues reajusta
# imputación, escalado, one-hot y KNN solo con los datos de entrenamiento del pliegue, así
# que podemos buscar a la vez hiperparámetros del **preprocesamiento** (media o mediana)
# y del **modelo** (k vecinos), sin fuga.
#
# Los nombres de los parámetros siguen la ruta dentro del pipeline:
# `prep__num__imputar__strategy` y `modelo__n_neighbors`.

# %%
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV
from sklearn.neighbors import KNeighborsClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import TABLAS
from src.graficos import NARANJA, TEXTO, guardar, plt
from src.pipeline import cargar_datos, construir_pipeline, dividir, validacion_cruzada

X, y, _ = cargar_datos()
X_train, X_test, y_train, y_test = dividir(X, y)

grilla = {
    "prep__num__imputar__strategy": ["mean", "median"],
    "modelo__n_neighbors": [5, 15, 25, 45, 75, 105, 155],
}
busqueda = GridSearchCV(
    construir_pipeline(KNeighborsClassifier()),
    param_grid=grilla,
    scoring="roc_auc",
    cv=validacion_cruzada(),
    n_jobs=-1,
)
busqueda.fit(X_train, y_train)

print("Mejor combinación:", busqueda.best_params_)
print(f"Mejor ROC-AUC (CV): {busqueda.best_score_:.4f}")

# %% Tabla k × estrategia
res = pd.DataFrame(busqueda.cv_results_)
tabla = res.pivot(index="param_prep__num__imputar__strategy",
                  columns="param_modelo__n_neighbors", values="mean_test_score")
tabla.index = tabla.index.map({"mean": "media", "median": "mediana"})
tabla = tabla.loc[["media", "mediana"]]
print("\n", tabla.round(4))
TABLAS.mkdir(parents=True, exist_ok=True)
tabla.round(4).to_csv(TABLAS / "busqueda_k_imputacion.csv")
with open(TABLAS / "mejores_parametros.json", "w", encoding="utf-8") as f:
    json.dump({"parametros": busqueda.best_params_, "roc_auc_cv": round(busqueda.best_score_, 4)},
              f, indent=2, ensure_ascii=False)

# %% Mapa de calor (escala secuencial de un solo tono, como en la diapositiva)
fig, ax = plt.subplots(figsize=(9, 3.2))
valores = tabla.to_numpy()
im = ax.imshow(valores, cmap="BuGn", aspect="auto",
               vmin=valores.min() - 0.01, vmax=valores.max())
fila_max, col_max = np.unravel_index(valores.argmax(), valores.shape)
for i in range(valores.shape[0]):
    for j in range(valores.shape[1]):
        v = valores[i, j]
        claro = (v - valores.min()) / (valores.max() - valores.min() + 1e-9) > 0.55
        ax.text(j, i, f"{v:.3f}".replace(".", ","), ha="center", va="center", fontsize=13,
                fontweight="bold", color="white" if claro else TEXTO)
ax.add_patch(plt.Rectangle((col_max - 0.5, fila_max - 0.5), 1, 1, fill=False,
                           edgecolor=NARANJA, linewidth=3.5))
ax.set_xticks(range(valores.shape[1]), [f"k = {k}" for k in tabla.columns])
ax.set_yticks(range(2), tabla.index)
ax.tick_params(length=0)
for s in ax.spines.values():
    s.set_visible(False)
ax.set_title("Buscar en todo el pipeline: ROC-AUC (CV 5 pliegues)")
guardar(fig, "06_busqueda_pipeline.png")
