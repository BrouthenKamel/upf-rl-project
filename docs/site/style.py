"""The slides' type and colour system for figures (matplotlib) and video overlays (pygame), from the bundled fonts.

Figures: width in inches = display width in px / 100, so 11 pt text shows at about 15 px on a slide.
"""
from pathlib import Path

FONTS = Path(__file__).resolve().parent / "fonts"
SANS, SANS_MEDIUM, SANS_SEMI = FONTS / "Inter-Regular.otf", FONTS / "Inter-Medium.otf", FONTS / "Inter-SemiBold.otf"
SERIF, MONO = FONTS / "SourceSerif4-Semibold.ttf", FONTS / "JetBrainsMono-Regular.ttf"
# dark pitch theme: plots are drawn on a transparent background over the slides' #0d1a12
BG, INK, INK2, RULE, ACCENT = "#0d1a12", "#f2f5f0", "#9fb0a5", "#23352a", "#c8f560"
ORANGE, BLUE, RED, GREEN = "#f47230", "#4f9bff", "#ff4d5e", "#c8f560"  # motor, macro, red team, accent


def mpl(sizes=True):
    """Register the fonts with matplotlib and apply the slide style; sizes=False keeps the current sizes and line
    widths (the paper's figures, drawn small and scaled up on the slides)."""
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    for f in FONTS.glob("*.[ot]tf"):
        font_manager.fontManager.addfont(str(f))
    plt.rcParams.update({
        "font.family": "Inter", "mathtext.fontset": "custom", "mathtext.rm": "Inter", "mathtext.it": "Inter:italic",
        "mathtext.bf": "Inter:semibold", "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": "#55665b",
        "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": RULE, "legend.frameon": False, "svg.fonttype": "path",
        "savefig.bbox": "tight", "figure.facecolor": "none", "axes.facecolor": "none", "savefig.transparent": True,
        "legend.labelcolor": INK, "patch.edgecolor": "none", "axes.titleweight": "semibold",
    })
    if sizes:
        plt.rcParams.update({
            "font.size": 11, "axes.titlesize": 12, "axes.titlelocation": "left", "axes.labelsize": 11,
            "xtick.labelsize": 10, "ytick.labelsize": 10, "legend.fontsize": 10, "axes.linewidth": 0.8,
            "grid.linewidth": 0.7, "lines.linewidth": 2, "savefig.pad_inches": 0.05,
        })


def pygame_font(size, path=SANS_SEMI):
    import pygame
    return pygame.font.Font(str(path), size)
