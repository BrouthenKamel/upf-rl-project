"""The slides' type and colour system for figures (matplotlib) and video overlays (pygame), from the bundled fonts.

Figures: width in inches = display width in px / 100, so 13 pt text shows at about 18 px on a slide.
"""
from pathlib import Path

FONTS = Path(__file__).resolve().parent / "fonts"
SANS, SANS_MEDIUM, SANS_SEMI = FONTS / "Inter-Regular.otf", FONTS / "Inter-Medium.otf", FONTS / "Inter-SemiBold.otf"
SERIF, MONO = FONTS / "SourceSerif4-Semibold.ttf", FONTS / "JetBrainsMono-Regular.ttf"
INK, INK2, RULE, ACCENT = "#1a1a1a", "#5f6368", "#e5e5e0", "#1d6b3a"
ORANGE, BLUE, RED, GREEN = "#f47230", "#257de0", "#d7263d", "#1d6b3a"  # motor, macro, red team, accent


def mpl(sizes=True):
    """Register the fonts with matplotlib and apply the slide style; sizes=False keeps the current sizes and line
    widths (the paper's figures, drawn small and scaled up on the slides)."""
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    for f in FONTS.glob("*.[ot]tf"):
        font_manager.fontManager.addfont(str(f))
    plt.rcParams.update({
        "font.family": "Inter", "mathtext.fontset": "custom", "mathtext.rm": "Inter", "mathtext.it": "Inter:italic",
        "mathtext.bf": "Inter:semibold", "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": "#9a9a9a",
        "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": RULE, "legend.frameon": False, "svg.fonttype": "path",
        "savefig.bbox": "tight", "figure.facecolor": "none", "axes.facecolor": "none", "savefig.transparent": True,
        "legend.labelcolor": INK, "patch.edgecolor": "none", "axes.titleweight": "semibold",
    })
    if sizes:
        plt.rcParams.update({
            "font.size": 13, "axes.titlesize": 14, "axes.titlelocation": "left", "axes.labelsize": 13,
            "xtick.labelsize": 12, "ytick.labelsize": 12, "legend.fontsize": 12, "axes.linewidth": 0.8,
            "grid.linewidth": 0.7, "lines.linewidth": 2, "savefig.pad_inches": 0.05,
        })


def pygame_font(size, path=SANS_SEMI):
    import pygame
    return pygame.font.Font(str(path), size)
