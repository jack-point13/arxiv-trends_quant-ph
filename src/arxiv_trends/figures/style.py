"""Shared figure style.

Colour roles are fixed across every figure:

* accent blue  - the main category: the estimate the sentence is about
* mid-grey     - observed data; light grey - placebos and context
* ink, dashed  - the counterfactual, "what would have happened"
* dark grey    - a comparison: forecast, second method, control category,
                 reference levels
* orange       - the other pole of a signed quantity (declines, weekend
                 days against weekdays); nothing else
* events       - thin dashed grey lines, named beside the line
* ordered groups (team size, cohorts, periods) - one hue, light to dark
* uncertainty  - same hue as its line at 18% opacity, 95% unless "calibrated"

Two modes: ``report`` (titles state the finding, source footer; wide,
square shapes) and ``paper`` (no title or footer, a 9-inch
canvas meant for inclusion at 7 in = \\textwidth, STIX serif matching most
physics journals, panel letters, and a caption file per figure).
"""

from __future__ import annotations

import shutil
import tempfile
import textwrap
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.path import Path as MPath  # noqa: E402

from .. import __version__, resources  # noqa: E402

# Validated categorical slots (light surface), used in this order.
SERIES = ["#257de0", "#f47230", "#00b894"]
ACCENT = SERIES[0]
SECOND = SERIES[1]
THIRD = SERIES[2]
# Sequential blue ramp, light -> dark (ordinal use starts at step 250).
BLUES = ["#84b9f3", "#6aabf1", "#519ced", "#338ced", "#257de0", "#2370cd", "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e"]
SURFACE = "#ffffff"
INK = "#191919"
INK_2 = "#666666"
OBSERVED = "#9a9a9a"       # observed data
CONTEXT = "#b3b3b3"        # context series (raw data behind the point)
CONTEXT_LIGHT = "#d9d9d9"
GRID = "#ececec"
AXIS = "#9e9e9e"
EVENT = "#4d4d4d"
COMPARE = "#4a4a4a"        # forecast, second method, control category
SHAPE_NAME = {"pulse": "temporary bump", "ramp": "gradual shift", "step": "step", "slope": "change in growth",
              "sigmoid": "smooth rise to a new rate", "bend": "growth bending upwards",
              "acceleration": "accelerating growth", "adoption": "S-shaped adoption", "rush_step": "rush, then step",
              "break": "change in level and growth", "kink": "change in growth", None: "event"}
DIVERGING = ("#c4561f", "#f2f2f2", "#1f63b8")   # negative pole, neutral, positive pole
BAND_ALPHA = 0.18
THIN = "\u2009"            # thin space for thousands

SQUARE = (7.2, 7.2)        # 1080 x 1080 px at 150 dpi
WIDE = (12.0, 6.75)        # 1800 x 1012 px at 150 dpi (slides, reports)
PAPER = (9.0, 5.4)         # included at 7.0 in (\\textwidth): text lands at 7-8 pt
SIZES = {"wide": WIDE, "square": SQUARE, "paper": PAPER}
DPI = 150

MODE = "report"
_FONT_FAMILY = None
FONTS = [("fonts", name) for name in ("Inter-Regular.otf", "Inter-SemiBold.otf", "EBGaramond-Regular.ttf")]


def set_mode(mode: str) -> None:
    global MODE
    if mode not in ("report", "paper"):
        raise ValueError("figure style must be 'report' or 'paper'")
    MODE = mode


def shapes() -> tuple[str, ...]:
    """Shapes a figure set is rendered in for the current mode."""
    return ("paper",) if MODE == "paper" else ("wide", "square")


def ordinal(n: int) -> list[str]:
    """``n`` ordered colours, light to dark, from the validated blue ramp."""
    if n <= 1:
        return [BLUES[6]]
    return [BLUES[i] for i in np.linspace(0, len(BLUES) - 1, n).round().astype(int)]


def fmt_int(x: float) -> str:
    return f"{x:,.0f}".replace(",", THIN)


def _install_fonts() -> str:
    """Register the bundled fonts. Files are copied to a persistent
    temporary folder because Matplotlib reads font files at draw time, and the
    package may be running from inside a zip file."""
    global _FONT_FAMILY
    if _FONT_FAMILY:
        return _FONT_FAMILY
    target = Path(tempfile.gettempdir()) / f"arxiv-trends-fonts-{__version__}"
    try:
        target.mkdir(parents=True, exist_ok=True)
        for parts in FONTS:
            dest = target / parts[-1]
            if not dest.exists():
                with resources.as_path(*parts) as src:
                    shutil.copyfile(src, dest)
            font_manager.fontManager.addfont(str(dest))
        _FONT_FAMILY = "Inter"
    except Exception:
        _FONT_FAMILY = "DejaVu Sans"
    return _FONT_FAMILY


def apply() -> None:
    family = _install_fonts()
    paper = MODE == "paper"
    plt.rcParams.update({
        "font.family": "STIXGeneral" if paper else family,
        "mathtext.fontset": "stix" if paper else "dejavusans",
        "font.size": 10.5,
        "axes.titlesize": 11 if paper else 12,
        "axes.titleweight": "normal",
        "axes.titlelocation": "left",
        "axes.titlepad": 8,
        "axes.labelsize": 10,
        "axes.labelcolor": INK if paper else INK_2,
        "axes.edgecolor": AXIS,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "axes.axisbelow": True,
        "axes.facecolor": SURFACE,
        "figure.facecolor": SURFACE,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": INK_2,
        "ytick.color": INK_2,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "xtick.major.size": 3,
        "ytick.major.size": 0,
        "lines.linewidth": 2.0,
        "lines.solid_capstyle": "round",
        "legend.frameon": False,
        "legend.fontsize": 9.5,
        "text.color": INK,
        "savefig.dpi": 300 if paper else DPI,
        "savefig.facecolor": SURFACE,
        "pdf.fonttype": 42,
    })


def figure(shape: str = "wide", nrows: int = 1, ncols: int = 1, height_ratios=None,
           width_ratios=None, mosaic=None, **kw):
    """Figure with a reserved band at the top (title, subtitle) and bottom
    (source footer); the panels fill the rest. In paper mode every shape
    becomes the paper canvas and no bands are reserved."""
    apply()
    if MODE == "paper":
        shape = "paper"
    size = SIZES.get(shape, WIDE)
    if shape == "paper" and (nrows >= 3 or (mosaic is not None and len(mosaic) >= 3)):
        size = (PAPER[0], PAPER[1] * 1.45)
    gs = {}
    if height_ratios:
        gs["height_ratios"] = height_ratios
    if width_ratios:
        gs["width_ratios"] = width_ratios
    if mosaic is not None:
        fig, axes = plt.subplot_mosaic(mosaic, figsize=size, gridspec_kw=gs or None, layout="constrained", **kw)
    else:
        fig, axes = plt.subplots(nrows, ncols, figsize=size, gridspec_kw=gs or None, layout="constrained", **kw)
    if shape == "paper":
        fig.get_layout_engine().set(rect=(0.0, 0.0, 1.0, 1.0 - 0.32 / size[1]), h_pad=0.05, w_pad=0.06, hspace=0.06, wspace=0.06)
    else:
        top = 1 - (1.1 if size[0] < 8 else 0.95) / size[1]
        bottom = 0.58 / size[1]
        fig.get_layout_engine().set(rect=(0.0, bottom, 1.0, top - bottom), h_pad=0.06, w_pad=0.08,
                                    hspace=0.05, wspace=0.05)
    fig._arxiv_shape = size
    fig._arxiv_caption = []
    return fig, axes


def headline(fig, title: str, subtitle: str | None = None) -> None:
    """The finding as title, the topic as a smaller subtitle, left-aligned.
    Both wrap to the figure width; the band reserved for them grows to fit.
    In paper mode both go into the figure's caption instead."""
    if MODE == "paper":
        fig._arxiv_caption.extend([title.rstrip(".") + ".", (subtitle or "").rstrip(".") + "." if subtitle else ""])
        return
    w, h = fig._arxiv_shape
    big = 17 if w < 8 and h > 8 else 15
    t_lines = textwrap.wrap(title, width=int(w * (6.4 if big > 15 else 7.3)), break_long_words=False) or [""]
    s_lines = textwrap.wrap(subtitle, width=int(w * 12.6), break_long_words=False) if subtitle else []
    fig.text(0.015, 1 - 0.22 / h, "\n".join(t_lines), ha="left", va="top", fontsize=big, fontweight="semibold",
             color=INK, linespacing=1.1)
    sub_top = 0.22 + (0.3 if big > 15 else 0.27) * len(t_lines) + 0.07
    if s_lines:
        fig.text(0.015, 1 - sub_top / h, "\n".join(s_lines), ha="left", va="top", fontsize=10.5, color=INK_2,
                 linespacing=1.15)
    band = sub_top + 0.19 * len(s_lines) + 0.18
    engine = fig.get_layout_engine()
    x0, y0, rw, rh = engine.get()["rect"]
    top = min(y0 + rh, 1 - band / h)
    engine.set(rect=(x0, y0, rw, top - y0))


def footer(fig, text: str) -> None:
    if MODE == "paper":
        fig._arxiv_caption.append(text.split(" \u00b7 arxiv-trends")[0].replace("Source: ", "Data: ") + ".")
        if "SIMULATED" in text:
            fig.text(0.995, 0.995, "SIMULATED DATA", ha="right", va="top", fontsize=7, color=INK_2)
        return
    w, h = fig._arxiv_shape
    wrapped = "\n".join(textwrap.wrap(text, width=int(w * 17.5), break_long_words=False))
    fig.text(0.015, 0.08 / h, wrapped, ha="left", va="bottom", fontsize=8.5, color=INK_2, linespacing=1.3)


def minus(text: str) -> str:
    """True minus signs for negative numbers; hyphens in names stay."""
    import re
    return re.sub(r"(?<![A-Za-z0-9])-(?=\d)", "\u2212", text)


def _num(x):
    """Timestamps become Matplotlib date numbers, so annotation coordinates
    stay plain floats (object arrays break log axes)."""
    import datetime as _dt
    if isinstance(x, (_dt.datetime, _dt.date, np.datetime64)):
        import matplotlib.dates as mdates
        return float(mdates.date2num(x))
    return float(x)


def direct_label(ax, x, y, text, color=INK, dx=6, dy=0, ha="left", va="center", **kw):
    ax.annotate(text, (_num(x), float(y)), xytext=(dx, dy), textcoords="offset points", ha=ha, va=va,
                fontsize=9.5, color=color, **kw)


def end_labels(ax, items, min_gap_pt: float = 12.5, dx: float = 6) -> None:
    """Direct labels at line ends, nudged apart vertically so they never
    overlap. ``items``: list of (x, y, text, color). The labels themselves
    change the layout, so positions are re-measured after each draw."""
    if not items:
        return
    fig = ax.figure
    anns = [ax.annotate(t, (_num(x), float(y)), xytext=(dx, 0), textcoords="offset points", ha="left", va="center",
                        fontsize=9.5, color=c) for x, y, t, c in items]
    min_gap_px = min_gap_pt * fig.dpi / 72
    for _ in range(3):
        fig.canvas.draw()
        to_px = ax.transData.transform
        anchor = [to_px((_num(x), float(y)))[1] for x, y, _, _ in items]
        order = np.argsort(anchor)
        placed = []
        for i in order:
            py = anchor[i]
            if placed and py - placed[-1] < min_gap_px:
                py = placed[-1] + min_gap_px
            placed.append(py)
            anns[i].xyann = (dx, (py - anchor[i]) * 72 / fig.dpi)


# --------------------------------------------------------------------------- #
# Event strip
# --------------------------------------------------------------------------- #

_GLYPHS = {   # open paths, drawn as markers: the declared shape of an event
    "step": [(-1, -0.6), (0, -0.6), (0, 0.6), (1, 0.6)],
    "slope": [(-1, -0.6), (0, -0.6), (1, 0.6)],
    "ramp": [(-1, -0.6), (-0.2, -0.6), (0.5, 0.6), (1, 0.6)],
    "pulse": [(-1, -0.6), (-0.3, -0.6), (-0.15, 0.7), (0.25, -0.05), (1, -0.5)],
    "break": [(-1, -0.6), (0, -0.6), (0, 0.0), (1, 0.7)],
    "acceleration": [(-1, -0.6), (-0.2, -0.6), (0.2, -0.5), (0.5, -0.25), (0.75, 0.15), (0.9, 0.45), (1, 0.7)],
    "sigmoid": [(-1, -0.6), (-0.4, -0.55), (0, 0), (0.4, 0.55), (1, 0.6)],
    "bend": [(-1, -0.6), (-0.3, -0.58), (0, -0.4), (1, 0.7)],
    "adoption": [(-1, -0.6), (-0.3, -0.6), (0.0, -0.5), (0.3, -0.2), (1, 0.5)],
    "rush_step": [(-1, 0.1), (-0.35, 0.1), (-0.2, 0.75), (-0.05, 0.1), (0, 0.1), (0, -0.5), (1, -0.5)],
    None: [(0, -0.7), (0, 0.7)],
}


def glyph(shape: str | None) -> MPath:
    verts = _GLYPHS.get(shape, _GLYPHS[None])
    return MPath(verts, [MPath.MOVETO] + [MPath.LINETO] * (len(verts) - 1))


def event_strip(axes, index, events, label_ax=None, ticks: bool = True) -> None:
    """Events as thin dashed lines through every panel, each named beside its
    line at the top of ``label_ax`` (default: the first panel), written
    upwards. A label goes to the left of its line when the next event is too
    close on the right. ``events``: iterable of (label, date[, shape])."""
    import pandas as pd
    axes = list(axes)
    label_ax = label_ax if label_ax is not None else axes[0]
    lo, hi = index[0], index[-1]
    fig = label_ax.figure
    inside = sorted(((ev[0], pd.Timestamp(ev[1])) for ev in events if lo <= pd.Timestamp(ev[1]) <= hi),
                    key=lambda e: e[1])
    if not inside:
        return
    if ticks:
        for _, d in inside:
            for ax in axes:
                ax.axvline(d, color=EVENT, lw=0.8, ls=(0, (3, 3)), alpha=0.55, zorder=1)
    fig.canvas.draw()
    to_px = label_ax.transData.transform
    xs = [to_px((_num(d), 1.0))[0] for _, d in inside]
    x_right = label_ax.get_window_extent().x1
    gap = 13 * fig.dpi / 72                     # one rotated line of 8.5 pt text
    for i, (label, d) in enumerate(inside):
        nxt = xs[i + 1] - xs[i] if i + 1 < len(inside) else x_right - xs[i]
        right = nxt > 1.6 * gap
        label_ax.annotate(label, (_num(d), 0.98), xycoords=("data", "axes fraction"),
                          xytext=(3 if right else -3, 0), textcoords="offset points", rotation=90,
                          ha="left" if right else "right", va="top", fontsize=8.5, color=INK_2,
                          annotation_clip=False, zorder=7,
                          bbox=dict(boxstyle="square,pad=0.1", fc=SURFACE, ec="none", alpha=0.75))


def doubling_guide(ax, index, years: float, where: str = "lower right") -> None:
    """A faint reference slope on a log axis: 'doubles every N years'."""
    import pandas as pd
    if not np.isfinite(years) or years <= 0 or years > 80:
        return
    span = (index[-1] - index[0]).days / 365.25
    run = min(years, span / 4)
    x1 = index[-1] - pd.Timedelta(days=int(0.04 * span * 365.25))
    x0 = x1 - pd.Timedelta(days=int(run * 365.25))
    ymin, ymax = ax.get_ylim()
    y0 = ymin * (ymax / ymin) ** 0.08
    y1 = y0 * 2 ** (run / years)
    ax.plot([x0, x1], [y0, y1], color=AXIS, lw=1.0, ls=(0, (2, 2)), zorder=1)
    ax.annotate(f"doubling every {years:.0f} years", (_num(x0), y0), xytext=(-4, 0), textcoords="offset points",
                ha="right", va="center", fontsize=8.5, color=INK_2)


# --------------------------------------------------------------------------- #
# Saving
# --------------------------------------------------------------------------- #

def _panel_letters(fig) -> None:
    axes = [a for a in fig.axes if a.get_visible() and a.axison and a.get_label() != "<colorbar>"
            and (a.lines or a.collections or a.patches or a.images)]
    if len(axes) < 2:
        return
    axes.sort(key=lambda a: (-round(a.get_position().y1, 2), round(a.get_position().x0, 2)))
    for i, a in enumerate(axes):
        a.annotate(f"({chr(97 + i)})", (0, 1), xycoords="axes fraction", xytext=(-4, 6), textcoords="offset points",
                   ha="right", va="bottom", fontsize=11, fontweight="bold", color=INK)


def save(fig, stem: Path) -> list[Path]:
    stem.parent.mkdir(parents=True, exist_ok=True)
    paths = [stem.with_suffix(".png"), stem.with_suffix(".pdf")]
    if MODE == "paper":
        _panel_letters(fig)
        cap = " ".join(c for c in getattr(fig, "_arxiv_caption", []) if c)
        cp = stem.with_name(stem.name + ".caption.txt")
        cp.write_text(cap + "\n", encoding="utf-8")
        paths.append(cp)
    for p in paths[:2]:
        fig.savefig(p)
    plt.close(fig)
    return paths
