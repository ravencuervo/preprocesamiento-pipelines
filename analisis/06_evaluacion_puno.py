# %% [markdown]
# # 06 · Flujo completo y evaluación final en Puno (diapositiva 16)
#
# 1. Datos → 2. Partición entrenamiento/prueba → 3. Pipeline elegido con CV → 4. Una sola
# evaluación en el 20 % de prueba, que no se usó en ninguna decisión anterior.
#
# Comparaciones:
# * **Modelos:** el mismo preprocesamiento con distinto último paso (línea base, KNN sin
#   escalar, KNN optimizado, regresión logística).
# * **Territorio:** desempeño en todo el Perú frente a solo los hogares de **Puno**.
# * **Datos de entrenamiento:** modelo nacional frente a un modelo entrenado solo con Puno.
# * **Interpretación:** importancia por permutación sobre las variables originales.

# %%
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import GridSearchCV
from sklearn.neighbors import KNeighborsClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import CODIGO_PUNO, SEMILLA, TABLAS
from src.graficos import GRIS, NARANJA, TEXTO, VERDE, guardar, plt
from src.pipeline import cargar_datos, construir_pipeline, dividir, validacion_cruzada

X, y, df = cargar_datos()
X_train, X_test, y_train, y_test = dividir(X, y)
es_puno_train = df.loc[X_train.index, "departamento"] == CODIGO_PUNO
es_puno_test = df.loc[X_test.index, "departamento"] == CODIGO_PUNO
print(f"Prueba: {len(X_test)} hogares, de ellos {es_puno_test.sum()} de Puno "
      f"({y_test[es_puno_test].sum()} pobres)")

mejores = json.loads((TABLAS / "mejores_parametros.json").read_text(encoding="utf-8"))["parametros"]
k_opt = mejores["modelo__n_neighbors"]
estrategia_opt = mejores["prep__num__imputar__strategy"]

# %% 1. Ajuste de los modelos (solo con entrenamiento)
modelos = {
    "Línea base": construir_pipeline(DummyClassifier(strategy="prior")),
    "KNN k=15 sin escalar": construir_pipeline(KNeighborsClassifier(15), escalar=False),
    f"KNN k={k_opt} (pipeline óptimo)": construir_pipeline(
        KNeighborsClassifier(k_opt), estrategia=estrategia_opt),
    "Regresión logística": construir_pipeline(
        LogisticRegression(max_iter=2000, class_weight="balanced"), estrategia=estrategia_opt),
}
for pipe in modelos.values():
    pipe.fit(X_train, y_train)


def metricas(y_real, prob, umbral=0.5):
    pred = (prob >= umbral).astype(int)
    return {
        "roc_auc": roc_auc_score(y_real, prob),
        "exactitud": accuracy_score(y_real, pred),
        "exactitud_balanceada": balanced_accuracy_score(y_real, pred),
        "sensibilidad_pobres": recall_score(y_real, pred, zero_division=0),
    }


filas, probas = [], {}
for nombre, pipe in modelos.items():
    prob = pipe.predict_proba(X_test)[:, 1]
    probas[nombre] = prob
    for zona, mascara in [("Perú", np.ones(len(X_test), bool)), ("Puno", es_puno_test.to_numpy())]:
        filas.append({"modelo": nombre, "zona": zona, "n": int(mascara.sum()),
                      **metricas(y_test.to_numpy()[mascara], prob[mascara])})

# %% 2. Modelo entrenado solo con hogares de Puno (k elegido por CV dentro de Puno)
busqueda_puno = GridSearchCV(
    construir_pipeline(KNeighborsClassifier(), estrategia=estrategia_opt),
    {"modelo__n_neighbors": [5, 15, 25, 45, 75]}, scoring="roc_auc",
    cv=validacion_cruzada(), n_jobs=-1,
).fit(X_train[es_puno_train], y_train[es_puno_train])
k_puno = busqueda_puno.best_params_["modelo__n_neighbors"]
prob_puno = busqueda_puno.predict_proba(X_test[es_puno_test])[:, 1]
filas.append({"modelo": f"KNN k={k_puno} entrenado solo con Puno", "zona": "Puno",
              "n": int(es_puno_test.sum()), **metricas(y_test[es_puno_test].to_numpy(), prob_puno)})

resultados = pd.DataFrame(filas).round(4)
TABLAS.mkdir(parents=True, exist_ok=True)
resultados.to_csv(TABLAS / "evaluacion_final.csv", index=False)
print("\n", resultados.to_string(index=False))

# %% 3. Intervalo bootstrap del AUC en Puno (la muestra de prueba es pequeña)
rng = np.random.default_rng(SEMILLA)
nombre_opt = f"KNN k={k_opt} (pipeline óptimo)"
y_p = y_test[es_puno_test].to_numpy()
p_p = probas[nombre_opt][es_puno_test.to_numpy()]
aucs = []
for _ in range(2000):
    i = rng.integers(0, len(y_p), len(y_p))
    if y_p[i].min() != y_p[i].max():
        aucs.append(roc_auc_score(y_p[i], p_p[i]))
ic = np.percentile(aucs, [2.5, 97.5])
print(f"\nAUC en Puno ({nombre_opt}): {roc_auc_score(y_p, p_p):.3f}, IC 95 % bootstrap "
      f"[{ic[0]:.3f}, {ic[1]:.3f}]")

# Pobreza estimada vs observada en Puno (ponderada con el factor de expansión)
w = df.loc[X_test.index[es_puno_test], "factor"].to_numpy()
print(f"Puno, hogares de prueba: pobreza observada {np.average(y_p, weights=w):.1%} | "
      f"probabilidad media estimada {np.average(p_p, weights=w):.1%}")

# %% 4. Figura: curvas ROC Perú vs Puno
fig, ax = plt.subplots(figsize=(6, 6))
ax.plot([0, 1], [0, 1], ls=":", color=GRIS, lw=1.5)
for zona, mascara, color in [("Perú", np.ones(len(X_test), bool), VERDE),
                             ("Puno", es_puno_test.to_numpy(), NARANJA)]:
    fpr, tpr, _ = roc_curve(y_test.to_numpy()[mascara], probas[nombre_opt][mascara])
    auc = roc_auc_score(y_test.to_numpy()[mascara], probas[nombre_opt][mascara])
    ax.plot(fpr, tpr, color=color, lw=2.5, label=f"{zona}: AUC = {auc:.3f}".replace(".", ","))
ax.legend(loc="lower right", fontsize=12)
ax.set_xlabel("Tasa de falsos positivos")
ax.set_ylabel("Tasa de verdaderos positivos (pobres detectados)")
ax.set_title(f"Curva ROC en prueba: KNN k={k_opt}")
ax.set_xlim(0, 1)
ax.set_ylim(0, 1.02)
guardar(fig, "07_roc_peru_puno.png")

# %% 5. Figura: comparación de modelos en Puno (ROC-AUC)
puno = resultados[resultados["zona"] == "Puno"].reset_index(drop=True)
etiquetas = (puno["modelo"].str.replace(" (pipeline óptimo)", "\n(óptimo)", regex=False)
             .str.replace(" entrenado solo con Puno", "\nsolo Puno", regex=False)
             .str.replace(" sin escalar", "\nsin escalar", regex=False)
             .str.replace("Regresión logística", "Regresión\nlogística", regex=False))
colores = [GRIS, GRIS, VERDE, VERDE, NARANJA]
fig, ax = plt.subplots(figsize=(10, 4.8))
barras = ax.bar(etiquetas, puno["roc_auc"], color=colores, width=0.6, edgecolor="white",
                linewidth=2)
for b, v in zip(barras, puno["roc_auc"]):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.3f}".replace(".", ","),
            ha="center", fontsize=13, fontweight="bold", color=TEXTO)
ax.axhline(0.5, ls=":", color=TEXTO, lw=1.5)
ax.set_ylim(0, 1.05)
ax.set_yticks([])
ax.spines["left"].set_visible(False)
ax.set_title(f"ROC-AUC en hogares de Puno (prueba, n = {es_puno_test.sum()})")
ax.text(0.5, 0.97, "gris: referencias · verde: entrenados con todo el Perú · naranja: solo Puno",
        transform=ax.transAxes, ha="center", color="#666666", fontsize=10)
guardar(fig, "08_modelos_puno.png")

# %% 6. Matriz de confusión en Puno (KNN óptimo y regresión logística, umbral 0,5)
fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
for ax, nombre in zip(axes, [nombre_opt, "Regresión logística"]):
    pred = (probas[nombre][es_puno_test.to_numpy()] >= 0.5).astype(int)
    cm = confusion_matrix(y_p, pred, labels=[0, 1])
    ax.imshow(cm, cmap="BuGn")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=18, fontweight="bold",
                    color="white" if cm[i, j] > cm.max() * 0.55 else TEXTO)
    ax.set_xticks([0, 1], ["no pobre", "pobre"])
    ax.set_yticks([0, 1], ["no pobre", "pobre"])
    ax.set_xlabel("Predicho")
    ax.set_ylabel("Real")
    ax.set_title(nombre.replace(" (pipeline óptimo)", ""))
    for s in ax.spines.values():
        s.set_visible(False)
fig.suptitle("Hogares de Puno en prueba (umbral 0,5)", fontweight="bold", color=TEXTO, y=1.04)
guardar(fig, "09_confusion_puno.png")

# %% 7. Interpretación: importancia por permutación (variables ORIGINALES, gracias al pipeline)
muestra = X_test.sample(3000, random_state=SEMILLA)
imp = permutation_importance(modelos[nombre_opt], muestra, y_test.loc[muestra.index],
                             scoring="roc_auc", n_repeats=5, random_state=SEMILLA, n_jobs=-1)
importancia = (pd.DataFrame({"variable": muestra.columns, "caida_auc": imp.importances_mean,
                             "de": imp.importances_std})
               .sort_values("caida_auc", ascending=False).round(4))
importancia.to_csv(TABLAS / "importancia_permutacion.csv", index=False)
print("\nImportancia por permutación (caída del AUC):\n", importancia.head(10).to_string(index=False))

top = importancia.head(10).iloc[::-1]
fig, ax = plt.subplots(figsize=(7, 4.8))
ax.barh(top["variable"], top["caida_auc"], xerr=top["de"], color=VERDE, height=0.6,
        error_kw={"ecolor": GRIS, "lw": 1})
ax.set_xlabel("Caída del ROC-AUC al desordenar la variable")
ax.set_title(f"¿Qué variables usa el KNN k={k_opt}?")
guardar(fig, "10_importancia_variables.png")
