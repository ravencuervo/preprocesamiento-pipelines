"""Estilo común de las figuras (colores tomados de las diapositivas del curso,
verificados para lectores con daltonismo)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.config import FIG_DPI, FIGURAS

VERDE = "#008aa0"    # serie principal / "correcto"
NARANJA = "#c97a10"  # serie de contraste / Puno / "incorrecto"
GRIS = "#9e9e9e"     # referencia
TEXTO = "#333333"

plt.rcParams.update({
    "figure.dpi": 100,
    "font.size": 11,
    "axes.edgecolor": "#bdbdbd",
    "axes.labelcolor": TEXTO,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.titlecolor": TEXTO,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": "#666666",
    "ytick.color": "#666666",
    "axes.grid": False,
    "legend.frameon": False,
})


def guardar(fig, nombre: str):
    FIGURAS.mkdir(parents=True, exist_ok=True)
    ruta = FIGURAS / nombre
    fig.savefig(ruta, dpi=FIG_DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("Figura guardada:", ruta.relative_to(FIGURAS.parents[1]))


def barras_comparacion(ax, etiquetas, valores, colores, formato="{:.3f}", referencia=None,
                       texto_ref=None):
    """Barras verticales con el valor escrito encima (estilo de las diapositivas)."""
    barras = ax.bar(etiquetas, valores, color=colores, width=0.55, edgecolor="white", linewidth=2)
    for b, v in zip(barras, valores):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.01, formato.format(v).replace(".", ","),
                ha="center", va="bottom", fontsize=14, fontweight="bold", color=TEXTO)
    if referencia is not None:
        ax.axhline(referencia, ls=":", lw=2, color=TEXTO)
        if texto_ref:
            ax.text(len(valores) - 0.5, referencia, "  " + texto_ref, ha="left", va="center",
                    color=TEXTO, clip_on=False)
    ax.set_ylim(0, max(valores) * 1.18)
    ax.spines["left"].set_visible(False)
    ax.set_yticks([])
    return barras
