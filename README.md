# Preprocesamiento con pipelines: pobreza de los hogares en Puno (ENAHO 2025)

**Curso:** Ciencia de Datos 2026-II · **Semana 3:** Preprocesamiento con pipelines
**Estudiante:** Gomez Cahuana Jerson Romario (código 214494)
**Herramientas:** Python 3.12 + scikit-learn, desarrollado en Positron

¿Se puede identificar a un hogar en situación de pobreza solo con lo que se observa en una visita,
como el material de la vivienda, los servicios, la composición del hogar o la educación del jefe?
En Puno, el 31,5 % de los hogares es pobre frente al 20,1 % nacional (ENAHO 2025, ponderado), y
programas como Juntos o Pensión 65 necesitan focalizar bien a quién atienden. Este proyecto
responde esa pregunta con **microdatos reales de la ENAHO 2025 (INEI)** y aplica todo lo visto en
la semana:

| Diapositiva | Dónde se aplica |
|---|---|
| Datos reales · mecanismos de faltantes (MCAR/MAR/MNAR) | `02_eda.py` |
| Imputar (mediana + indicador de faltante) · Estandarizar · Codificar categorías | `src/pipeline.py` |
| `fit` aprende, `transform` aplica · Pipeline · ColumnTransformer | `src/pipeline.py` |
| Escalar mejora el KNN | `03_escalado_knn.py` |
| Fuga de información · Ruido puro, exactitud inflada | `04_fuga_informacion.py` |
| Pipeline en cada pliegue · Buscar en todo el pipeline | `05_busqueda_pipeline.py` |
| Flujo completo | `06_evaluacion_puno.py` |

---

## 1. Datos

- **Fuente:** INEI, Encuesta Nacional de Hogares (ENAHO) 2025, anual, metodología actualizada.
- **Unidad de análisis:** hogar (33 702 hogares; **1 079 en Puno**).
- **Variable objetivo:** `pobre` = 1 si `POBREZA` ∈ {1 pobre extremo, 2 pobre no extremo} (Sumaria).
- **Predictores (23):** solo características **observables**, sin ingresos ni gastos, porque la
  pobreza monetaria se calcula con el gasto y usarlos sería fuga de información.

| Tipo | Variables | Tratamiento en el pipeline |
|---|---|---|
| Numéricas (8) | miembros, menores de 14, mayores de 65, edad y educación del jefe, habitaciones, personas por habitación, alquiler mensual (S/) | imputar (media/mediana) + indicador de faltante → `StandardScaler` |
| Categóricas (15) | área, región, departamento, sexo del jefe, tipo de vivienda, paredes, piso, techo, tenencia, agua, desagüe, combustible, electricidad, celular, internet | imputar (más frecuente) → `OneHotEncoder` |

La base integrada está en [`data/processed/hogares_enaho2025.csv`](data/processed/hogares_enaho2025.csv).
Los microdatos originales no se suben por su tamaño; [`data/raw/README.md`](data/raw/README.md)
explica cómo descargarlos.

## 2. Estructura

```
├── analisis/
│   ├── 01_preparar_datos.py     # une módulos 01, 02, 03 y 34 a nivel de hogar
│   ├── 02_eda.py                # pobreza por departamento, faltantes, escalas
│   ├── 03_escalado_knn.py       # KNN con y sin StandardScaler
│   ├── 04_fuga_informacion.py   # ruido puro y preprocesamiento fuera/dentro del pipeline
│   ├── 05_busqueda_pipeline.py  # GridSearchCV: k × estrategia de imputación
│   └── 06_evaluacion_puno.py    # prueba final, comparación de modelos, Puno, importancia
├── src/
│   ├── config.py                # rutas, semilla y listas de variables
│   ├── pipeline.py              # ColumnTransformer + Pipeline (núcleo del tema)
│   └── graficos.py              # estilo de figuras
├── data/processed/              # base lista para modelar
├── resultados/figuras/          # 10 figuras
├── resultados/tablas/           # resultados en CSV/JSON
└── run_all.py                   # ejecuta todo en orden
```

## 3. Cómo reproducir

Requisitos: Python 3.10 o superior.

```bash
git clone https://github.com/ravencuervo/preprocesamiento-pipelines.git
cd preprocesamiento-pipelines
python -m venv .venv
# Windows: .venv\Scripts\activate     Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt
python run_all.py
```

`run_all.py` omite el paso 01 si no están los microdatos y trabaja con la base procesada
incluida. Todo el análisis tarda alrededor de 2 minutos. Los resultados se regeneran en
`resultados/` y son idénticos porque la semilla está fija (`SEMILLA = 2026`).

**En Positron:** abre la carpeta del proyecto, selecciona el intérprete del entorno `.venv` y
abre cualquier script de `analisis/`. Cada bloque `# %%` es una celda que se ejecuta con
*Ctrl+Enter*; las tablas y figuras aparecen en los paneles de Variables y Gráficos.

## 4. El pipeline

```python
rama_numerica = Pipeline([
    ("imputar", SimpleImputer(strategy="median", add_indicator=True)),
    ("escalar", StandardScaler()),
])
rama_categorica = Pipeline([
    ("imputar", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore")),
])
preprocesador = ColumnTransformer([
    ("num", rama_numerica, NUMERICAS),
    ("cat", rama_categorica, CATEGORICAS),
])
modelo = Pipeline([("prep", preprocesador), ("modelo", KNeighborsClassifier(n_neighbors=105))])
```

Un solo objeto: `modelo.fit(X_train, y_train)` aprende medianas, medias, desviaciones y
categorías **solo con entrenamiento**, y `modelo.predict_proba(X_nuevo)` aplica exactamente lo
aprendido. Por eso puede ir dentro de `cross_validate` y `GridSearchCV` sin fuga.

## 5. Resultados

**Métrica principal: ROC-AUC.** La clase "pobre" es el 18 % de la muestra: un modelo que
responde "no pobre" a todos obtiene 0,82 de exactitud sin servir para nada. El AUC mide si el
modelo **ordena** bien a los hogares de más a menos probable de ser pobre, que es lo que
importa para focalizar.

### 5.1 Exploración

![Pobreza por departamento](resultados/figuras/01_pobreza_departamentos.png)

| | Puno | Resto del Perú |
|---|---|---|
| Hogares rurales | 56,9 % | 33,7 % |
| Piso de tierra | 49,4 % | 25,9 % |
| Sin desagüe por red pública | 59,9 % | 36,0 % |
| Sin internet | 19,6 % | 9,5 % |
| Alquiler mensual mediano (pagado o estimado) | S/ 45 | S/ 200 |

**Faltantes:** son pocos (máximo 3,9 % en alquiler), pero **no son MCAR**. Los hogares sin datos
de vivienda son casi todos urbanos (5 % rurales frente a 35 % en la base) y tienen más pobreza
(25,5 % frente a 18,0 %). El hecho de faltar depende de otras variables observadas (MAR), así
que no conviene borrar esas filas: se imputan y además se agrega un **indicador de faltante**.

**Escalas:** el alquiler va de 5 a 16 990 soles; los conteos de personas, de 0 a 15.

![Escalas distintas](resultados/figuras/03_escalas_distintas.png)

### 5.2 Escalar mejora el KNN (CV de 5 pliegues, entrenamiento)

| Pipeline | ROC-AUC | Exactitud |
|---|---|---|
| Línea base (siempre "no pobre") | 0,500 | 0,819 |
| KNN k=15 sin escalar (x) | 0,782 ± 0,005 | 0,829 |
| KNN k=15 estandarizado (z) | **0,806 ± 0,003** | 0,833 |

Sin escalar, el alquiler en soles domina la distancia euclidiana y el KNN casi ignora la
educación del jefe o el tamaño del hogar. La exactitud apenas cambia (0,829 a 0,833) y ocultaría
la mejora; el AUC sí la muestra.

![Escalado](resultados/figuras/04_escalado_knn.png)

### 5.3 Fuga de información

| Experimento | Fuera del pipeline | Dentro del pipeline |
|---|---|---|
| A. 200 hogares reales + 10 000 variables de **ruido puro** (exactitud) | 0,785 | **0,530** |
| B. ENAHO real: imputar + escalar (ROC-AUC) | 0,806 | 0,806 |

- **A:** si se eligen las 20 variables "más asociadas" a la pobreza usando todos los hogares y
  luego se valida, el modelo parece acertar el 78,5 % **con puro ruido**. Dentro del pipeline,
  la selección se rehace en cada pliegue y el resultado vuelve al azar (0,53), que es la verdad.
- **B:** con 27 000 hogares, calcular medianas y desviaciones con todo el entrenamiento casi no
  cambia el resultado, porque esos pasos no usan la etiqueta y las estadísticas son estables.
  **Lección:** la fuga es grave en pasos que miran `y` o con muestras pequeñas, pero el pipeline
  la evita siempre, sin tener que adivinar cuándo importa.

![Fuga](resultados/figuras/05_fuga_ruido.png)

### 5.4 Buscar en todo el pipeline

`GridSearchCV` sobre `prep__num__imputar__strategy` × `modelo__n_neighbors`:

![Búsqueda](resultados/figuras/06_busqueda_pipeline.png)

- Mejor combinación: **k = 105, imputación por media**, ROC-AUC CV = 0,830.
- El AUC sube rápido hasta k ≈ 75, se aplana y baja en k = 155: con pocos vecinos el KNN se
  ajusta al ruido; con demasiados se parece cada vez más al promedio nacional.
- Media y mediana empatan porque hay menos de 4 % de faltantes. La elección de imputación
  importaría más con más faltantes.

### 5.5 Evaluación final en el 20 % de prueba (no usado antes)

| Modelo (mismo preprocesamiento) | AUC Perú (n = 6 741) | AUC Puno (n = 215) | Sensibilidad Puno* |
|---|---|---|---|
| Línea base | 0,500 | 0,500 | 0 % |
| KNN k=15 sin escalar | 0,787 | 0,691 | 27 % |
| **KNN k=105 (pipeline óptimo)** | 0,825 | **0,779** | 16 % |
| Regresión logística (pesos balanceados) | **0,857** | 0,750 | 85 % |
| KNN k=75 entrenado **solo con Puno** | – | 0,731 | 16 % |

\*Porcentaje de hogares pobres detectados con umbral 0,5.

![Modelos en Puno](resultados/figuras/08_modelos_puno.png)

**Interpretación**

1. **El pipeline generaliza:** el AUC en prueba (0,825) es muy cercano al de validación cruzada
   (0,830). La validación sin fuga dio una estimación honesta.
2. **Puno es más difícil que el promedio nacional** (0,779 frente a 0,825; IC 95 % bootstrap en
   Puno: 0,705 a 0,845). Una explicación probable: en Puno las carencias de vivienda están
   muy extendidas (la mitad de los hogares tiene piso de tierra y el alquiler mediano es de
   S/ 45), así que también las tienen muchos hogares no pobres y esas variables separan menos.
3. **Entrenar solo con Puno empeora** (0,731): 860 hogares son pocos para el KNN. Es mejor
   aprender de todo el país e incluir `departamento` y `región` como variables.
4. **Cambiar de modelo es cambiar una línea.** La regresión logística ordena mejor a nivel
   nacional, mientras que en Puno el KNN queda ligeramente arriba. Con solo 62 hogares pobres en
   la prueba de Puno, esa diferencia está dentro de la incertidumbre.
5. **El umbral es una decisión de política, no del modelo.** Con umbral 0,5 el KNN casi no
   marca pobres (detecta 10 de 62 en Puno). La logística con pesos balanceados detecta 53 de 62,
   a cambio de 79 falsos positivos. Para un programa social, dejar fuera a un hogar pobre suele
   ser más costoso, por lo que convendría un umbral más bajo.

![Matriz de confusión Puno](resultados/figuras/09_confusion_puno.png)

**¿Qué variables usa el modelo?** Con la importancia por permutación, sobre las variables
**originales** (posible porque el pipeline recibe el DataFrame sin transformar), las más
informativas son el alquiler mensual, el número de miembros, los menores de 14 años, la
educación del jefe de hogar y el hacinamiento.

![Importancia](resultados/figuras/10_importancia_variables.png)

## 6. Limitaciones

- La pobreza monetaria se mide con el gasto, que aquí no se usa a propósito. Un AUC de 0,78 a
  0,86 es razonable para un modelo basado solo en características observables, pero se
  equivocará con hogares pobres que tienen buena vivienda y viceversa.
- La muestra de prueba de Puno es pequeña (215 hogares, 62 pobres); por eso se reporta un
  intervalo bootstrap.
- Las métricas de los modelos no usan el factor de expansión ni el diseño muestral de la ENAHO;
  las tasas de pobreza descriptivas sí lo usan.

## 7. Referencias

- INEI (2026). *Encuesta Nacional de Hogares 2025: microdatos y diccionario de datos*.
  <https://proyectos.inei.gob.pe/microdatos/>
- Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. *JMLR*, 12, 2825-2830.
- Documentación de scikit-learn: *Pipelines and composite estimators* y *Common pitfalls:
  data leakage*. <https://scikit-learn.org/stable/>
- Material del curso Ciencia de Datos 2026-II, semana 3: *Preprocesamiento con pipelines*.
