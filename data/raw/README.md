# Microdatos originales (no incluidos en el repositorio)

Los archivos originales de la ENAHO pesan más de 180 MB, por eso no se suben a
GitHub. La base ya procesada que usan los análisis sí está incluida en
`data/processed/hogares_enaho2025.csv`, así que **no es necesario descargarlos para
reproducir los resultados**. Solo hacen falta si quieres reconstruir esa base desde
cero con `analisis/01_preparar_datos.py`.

## Cómo obtenerlos

1. Ingresa a <https://proyectos.inei.gob.pe/microdatos/>.
2. Consulta por encuesta: **ENAHO Metodología ACTUALIZADA** → **Condiciones de Vida y Pobreza - ENAHO** → año **2025** → periodo **Anual**.
3. Descarga en formato **CSV** los módulos:

| Módulo | Archivo que debe quedar en esta carpeta |
|---|---|
| 01 – Características de la vivienda y del hogar | `Enaho01-2025-100.csv` |
| 02 – Características de los miembros del hogar | `Enaho01-2025-200.csv` |
| 03 – Educación | `Enaho01A-2025-300.csv` |
| 34 – Sumarias (variables calculadas) | `Sumaria-2025.csv` |

4. Descomprime cada ZIP y copia solo esos cuatro CSV en `data/raw/`.

El diccionario de variables (`Diccionario_2025.pdf`) viene dentro de cada ZIP.
