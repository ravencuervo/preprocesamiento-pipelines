"""Genera el PDF de una página para el aula virtual.

Uso:  python entrega/generar_pdf.py "https://youtu.be/TU_VIDEO"
(sin argumento, el enlace al video queda como pendiente)
"""
import sys
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

ESTUDIANTE = "GOMEZ CAHUANA JERSON ROMARIO"
CODIGO = "214494"
CURSO = "Ciencia de Datos 2026-II"
SEMANA = "Semana 3"
TEMA = "Preprocesamiento con pipelines"
TITULO_CASO = "Pobreza de los hogares en Puno con pipelines de scikit-learn (ENAHO 2025)"
REPOSITORIO = "https://github.com/ravencuervo/preprocesamiento-pipelines"
VIDEO = sys.argv[1] if len(sys.argv) > 1 else "(pendiente de publicar)"

SALIDA = Path(__file__).resolve().parent / "entrega_semana3_gomez_cahuana.pdf"
VERDE = colors.HexColor("#006d7a")

estilos = getSampleStyleSheet()
titulo = ParagraphStyle("t", parent=estilos["Title"], textColor=VERDE, fontSize=18, leading=22)
sub = ParagraphStyle("s", parent=estilos["Normal"], alignment=TA_CENTER, fontSize=11,
                     textColor=colors.HexColor("#555555"))
h2 = ParagraphStyle("h", parent=estilos["Heading2"], textColor=VERDE, fontSize=12.5,
                    spaceBefore=10, spaceAfter=4)
cuerpo = ParagraphStyle("c", parent=estilos["Normal"], fontSize=10, leading=14)
celda = ParagraphStyle("cel", parent=cuerpo, fontSize=10.5)


def enlace(url):
    if url.startswith("http"):
        return Paragraph(f'<link href="{url}" color="#006d7a"><u>{url}</u></link>', celda)
    return Paragraph(url, celda)


historia = [
    Paragraph("Trabajo de la semana: video y repositorio", titulo),
    Paragraph(f"{CURSO} · {SEMANA}", sub),
    Spacer(1, 14),
    Paragraph("Datos personales y entrega", h2),
]

tabla = Table([
    [Paragraph("<b>Estudiante</b>", celda), Paragraph(ESTUDIANTE, celda)],
    [Paragraph("<b>Código</b>", celda), Paragraph(CODIGO, celda)],
    [Paragraph("<b>Curso</b>", celda), Paragraph(CURSO, celda)],
    [Paragraph("<b>Tema asignado</b>", celda), Paragraph(f"{SEMANA}: {TEMA}", celda)],
    [Paragraph("<b>Enlace al video</b>", celda), enlace(VIDEO)],
    [Paragraph("<b>Repositorio GitHub</b>", celda), enlace(REPOSITORIO)],
], colWidths=[4.6 * cm, 12.4 * cm])
tabla.setStyle(TableStyle([
    ("GRID", (0, 0), (-1, -1), 0.6, colors.HexColor("#bdbdbd")),
    ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#e6f2f3")),
    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ("TOPPADDING", (0, 0), (-1, -1), 6),
    ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
]))
historia += [tabla, Spacer(1, 6)]

historia += [
    Paragraph("Ejemplo desarrollado", h2),
    Paragraph(f"<b>{TITULO_CASO}.</b> Con microdatos reales de la ENAHO 2025 del INEI "
              "(33 702 hogares, 1 079 de Puno) se predice si un hogar es pobre usando solo "
              "características observables de la vivienda, el hogar y el jefe de hogar, sin "
              "ingresos ni gastos. En Puno la pobreza alcanza al 31,5 % de los hogares, frente "
              "al 20,1 % nacional.", cuerpo),
    Spacer(1, 4),
    Paragraph("<b>Método:</b> <i>Pipeline</i> con <i>ColumnTransformer</i> (imputación con "
              "indicador de faltante, estandarización z y codificación one-hot) + KNN, evaluado "
              "con validación cruzada de 5 pliegues y búsqueda de hiperparámetros en todo el "
              "pipeline (<i>GridSearchCV</i>). Desarrollado en Python con Positron.", cuerpo),
    Spacer(1, 4),
    Paragraph("<b>Resultados principales (ROC-AUC):</b>", cuerpo),
    Paragraph("• Escalar mejora el KNN: 0,782 sin escalar → 0,806 estandarizado.", cuerpo),
    Paragraph("• Fuga de información: con ruido puro, seleccionar variables antes de la "
              "validación da 0,785 de exactitud; dentro del pipeline, 0,53 (azar).", cuerpo),
    Paragraph("• Pipeline óptimo (k = 105): 0,825 en la prueba nacional y 0,779 en Puno; "
              "entrenar solo con hogares de Puno empeora el resultado (0,731).", cuerpo),
]

SimpleDocTemplate(str(SALIDA), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm,
                  topMargin=2 * cm, bottomMargin=2 * cm,
                  title=f"Entrega {SEMANA} - {ESTUDIANTE}").build(historia)
print("PDF generado:", SALIDA)
