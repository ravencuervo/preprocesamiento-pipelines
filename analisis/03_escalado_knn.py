# %% [markdown]
# # 03 · ¿Escalar mejora el KNN? (diapositiva 11)
#
# El KNN decide por **distancias**. Sin escalar, una diferencia de 1 sol de alquiler
# pesa lo mismo que una persona más en el hogar; como el alquiler va de 5 a 16 990,
# domina la distancia. Comparamos dos pipelines **idénticos** salvo por el paso
# `StandardScaler`, con validación cruzada de 5 pliegues sobre el conjunto de entrenamiento.
#
# Métrica principal: **ROC-AUC**. La exactitud engaña con clases desbalanceadas:
# un modelo que dice "no pobre" a todos ya acierta 82 %.

# %%
import sys
from pathlib import Path

import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import cross_validate
from sklearn.neighbors import KNeighborsClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import TABLAS
from src.graficos import GRIS, VERDE, barras_comparacion, guardar, plt
from src.pipeline import cargar_datos, construir_pipeline, dividir, validacion_cruzada

X, y, _ = cargar_datos()
X_train, X_test, y_train, y_test = dividir(X, y)
cv = validacion_cruzada()
METRICAS = ["roc_auc", "accuracy", "balanced_accuracy"]

# %% Pipelines a comparar
candidatos = {
    "Línea base (siempre 'no pobre')": construir_pipeline(DummyClassifier(strategy="prior")),
    "KNN sin escalar (x)": construir_pipeline(KNeighborsClassifier(n_neighbors=15), escalar=False),
    "KNN estandarizado (z)": construir_pipeline(KNeighborsClassifier(n_neighbors=15), escalar=True),
}

filas = []
for nombre, pipe in candidatos.items():
    r = cross_validate(pipe, X_train, y_train, cv=cv, scoring=METRICAS, n_jobs=-1)
    fila = {"modelo": nombre}
    for m in METRICAS:
        fila[m] = r[f"test_{m}"].mean()
        fila[f"{m}_de"] = r[f"test_{m}"].std()
    filas.append(fila)
    print(f"{nombre:35s} AUC={fila['roc_auc']:.3f} ± {fila['roc_auc_de']:.3f} "
          f"| exactitud={fila['accuracy']:.3f}")

tabla = pd.DataFrame(filas).round(4)
TABLAS.mkdir(parents=True, exist_ok=True)
tabla.to_csv(TABLAS / "escalado_knn.csv", index=False)

# %% Figura: x vs z (como la diapositiva)
knn = tabla.iloc[1:]
fig, ax = plt.subplots(figsize=(6, 4.5))
barras_comparacion(ax, ["x (sin escalar)", "z (estandarizado)"], knn["roc_auc"].tolist(),
                   [GRIS, VERDE], referencia=0.5, texto_ref="azar = 0,5")
ax.set_title("Escalar mejora el KNN (ROC-AUC, CV 5 pliegues)")
guardar(fig, "04_escalado_knn.png")
