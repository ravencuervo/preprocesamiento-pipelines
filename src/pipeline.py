"""Construcción del pipeline de preprocesamiento + modelo.

Estructura (la misma de las diapositivas "Pipeline" y "ColumnTransformer"):

    ColumnTransformer
    ├── numéricas   : SimpleImputer(mediana, + indicador de faltante) -> StandardScaler
    └── categóricas : SimpleImputer(más frecuente) -> OneHotEncoder
    ↓
    modelo (KNN, regresión logística, ...)

Todo se ajusta con `fit` SOLO sobre los datos de entrenamiento de cada pliegue;
`transform` reutiliza lo aprendido (medianas, medias, desviaciones, categorías)
sobre los datos de validación o prueba. Así se evita la fuga de información.
"""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import ARCHIVO_HOGARES, CATEGORICAS, NUMERICAS, OBJETIVO, SEMILLA


def cargar_datos() -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Devuelve (X, y, base completa). Las categóricas se leen como texto."""
    df = pd.read_csv(ARCHIVO_HOGARES)
    X = df[NUMERICAS + CATEGORICAS].copy()
    for col in CATEGORICAS:
        texto = X[col].astype("string").str.replace(r"\.0$", "", regex=True)
        X[col] = texto.astype(object).where(texto.notna(), np.nan)
    y = df[OBJETIVO]
    return X, y, df


def dividir(X: pd.DataFrame, y: pd.Series):
    """Partición única 80/20 estratificada. El 20 % de prueba no se toca hasta el final."""
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEMILLA)


def validacion_cruzada() -> StratifiedKFold:
    return StratifiedKFold(n_splits=5, shuffle=True, random_state=SEMILLA)


def construir_preprocesador(estrategia: str = "median", escalar: bool = True) -> ColumnTransformer:
    """ColumnTransformer: una rama para numéricas y otra para categóricas."""
    rama_numerica = Pipeline([
        ("imputar", SimpleImputer(strategy=estrategia, add_indicator=True)),
        ("escalar", StandardScaler() if escalar else "passthrough"),
    ])
    rama_categorica = Pipeline([
        ("imputar", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", rama_numerica, NUMERICAS),
        ("cat", rama_categorica, CATEGORICAS),
    ])


def construir_pipeline(modelo=None, estrategia: str = "median", escalar: bool = True) -> Pipeline:
    """Pipeline completo: preprocesamiento + modelo (por defecto KNN con k = 15)."""
    if modelo is None:
        modelo = KNeighborsClassifier(n_neighbors=15)
    return Pipeline([
        ("prep", construir_preprocesador(estrategia, escalar)),
        ("modelo", modelo),
    ])
