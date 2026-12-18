"""Chart style and slider helper for the notebook. This file draws charts only: it computes no result.

The colours are the channel's brand colours (navy background, cream text, a fixed order of series colours).
`interactive` draws a chart once with the default slider values, so the saved notebook (for example on GitHub) shows a
static chart. In Jupyter or Colab, the sliders appear above the chart, and each change draws the chart again in place.
"""
from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt

NAVY, CREAM, SAFFRON = "#021A45", "#FCF3E0", "#FDAE34"
TEXT_2, MUTED, GRID, PANEL = "#A9B3CC", "#6F7C9C", "#1B3A73", "#0A2A5E"
SERIES = ["#CD8000", "#05AB96", "#9D7AEF", "#E96256", "#029DE6", "#40AE4B", "#D962AB", "#AE9203"]
SAFF, TEAL, VIOLET, CORAL, SKY, GREEN, MAGENTA, GOLD = SERIES
NEG, POS, NEUTRAL = "#DC5F52", "#01A38F", "#5B6785"

STYLE = {
    "figure.facecolor": NAVY, "figure.edgecolor": NAVY, "figure.figsize": (11, 5.2), "figure.dpi": 100,
    "savefig.facecolor": NAVY, "savefig.edgecolor": NAVY,
    "axes.facecolor": NAVY, "axes.edgecolor": GRID, "axes.labelcolor": TEXT_2, "axes.titlecolor": CREAM,
    "axes.titlesize": 15, "axes.titleweight": 600, "axes.titlelocation": "left", "axes.labelsize": 12,
    "axes.grid": True, "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
    "axes.prop_cycle": mpl.cycler(color=SERIES),
    "grid.color": GRID, "grid.linewidth": 0.8,
    "xtick.color": TEXT_2, "ytick.color": TEXT_2, "xtick.labelsize": 11, "ytick.labelsize": 11,
    "text.color": CREAM, "font.family": "sans-serif",
    "font.sans-serif": ["Inter", "Helvetica", "Arial", "DejaVu Sans"],
    "legend.frameon": False, "legend.fontsize": 11, "legend.labelcolor": CREAM,
    "lines.linewidth": 2.0, "lines.solid_capstyle": "round", "patch.edgecolor": NAVY,
    "mathtext.fontset": "cm",
}


def use_style() -> None:
    """Apply the channel style to every chart that follows."""
    mpl.rcParams.update(STYLE)


def source(fig, text: str) -> None:
    """Fit the layout, then write the data source at the bottom right of the figure (call it last)."""
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    fig.text(0.99, 0.01, text, ha="right", va="bottom", fontsize=9, color=MUTED)


def interactive(draw, controls: dict) -> None:
    """Show the chart `draw(**values)` with sliders.

    draw: a function that takes the slider values as keyword arguments and returns a matplotlib figure.
    controls: {argument name: ipywidgets control}.
    The first chart uses the default values and stays in the saved notebook. Without a widget front end (GitHub,
    nbconvert), the saved notebook shows that chart and one line of text in place of the sliders."""
    import ipywidgets as w
    from IPython.display import display

    names = ", ".join(c.description or k for k, c in controls.items())

    class Sliders(w.VBox):
        def __repr__(self):              # the text that a page without widgets shows in place of the sliders
            return f"[Sliders: {names}. Run the notebook in Jupyter or Colab to move them.]"

    def values():
        return {k: c.value for k, c in controls.items()}

    for c in controls.values():
        c.style = {"description_width": "initial"}
        c.layout = w.Layout(width="60%")
    display(Sliders(list(controls.values())))
    fig = draw(**values())
    handle = display(fig, display_id=True)
    plt.close(fig)

    def update(_change=None):
        f = draw(**values())
        handle.update(f)
        plt.close(f)

    for c in controls.values():
        c.observe(update, names="value")
