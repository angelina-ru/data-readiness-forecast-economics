"""Figure style: sizes, type, line widths, colours, export and a check of what was written.

Journal requirements: vector PDF with embedded fonts, a sans-serif face of 8 to 12 pt at
final size, no line below 0.25 pt. Figures are drawn at their printed width (85 or 170 mm).
The face is the first of FONT_PREFERENCE found on the system; mathtext uses the same face.
Series colours are from the Okabe-Ito palette; every series also has its own dash pattern
and marker.
"""

from __future__ import annotations

import struct
from pathlib import Path

import matplotlib as mpl
import matplotlib.font_manager as font_manager
import matplotlib.pyplot as plt

from . import config

# Dimensions

MM_TO_INCH = 1 / 25.4
MM_PER_INCH = 25.4

# The journal's author instructions: half page width, full page width, and the maximum
# height of a figure with its legend.
WIDTH_1COL_MM = 85.0
WIDTH_2COL_MM = 170.0
MAX_HEIGHT_MM = 225.0

WIDTH_2COL = WIDTH_2COL_MM * MM_TO_INCH

# Typography

# In order of preference; the first family on the system is used.
FONT_PREFERENCE = ("Arial", "Helvetica", "Liberation Sans", "Nimbus Sans", "DejaVu Sans")

FONT_AXIS_LABEL = 9.0
FONT_PANEL_LABEL = 9.0
FONT_TICK = 8.0
FONT_LEGEND = 8.0
FONT_ANNOTATION = 8.0

# Line widths in pt at final size; the journal's minimum is 0.25 pt.

LW_SPINE = 0.7
LW_TICK = 0.7
LW_GRID = 0.5
LW_SERIES = 1.2
LW_REFERENCE = 0.9
LW_BAND_EDGE = 0.6
LW_MIN = 0.6                            # nothing thinner than this is drawn anywhere

MARKER_SIZE = 3.2
MARKER_EDGE = 0.9

# Colour

# Colour, dash pattern and marker of each series, the same in every figure.
SERIES = {
    "Baseline": {"color": "#000000", "linestyle": (0, (3, 2)), "marker": "s"},
    "RF": {"color": "#0072B2", "linestyle": "-", "marker": "o"},
    "LGBM": {"color": "#D55E00", "linestyle": (0, (5, 1, 1, 1)), "marker": "^"},
    "DNN": {"color": "#CC79A7", "linestyle": (0, (1, 1)), "marker": "D"},
    # A reference level, not a model.
    "Ideal": {"color": "#7F7F7F", "linestyle": (0, (6, 2)), "marker": None},
}

GRID_COLOR = "#CCCCCC"
ANNOTATION_COLOR = "#4D4D4D"
REFERENCE_COLOR = SERIES["Baseline"]["color"]

# Fills between two curves, in a tint of whichever curve is on top.
FILL_ABOVE = "#DCE6EF"                  # tint of the blue series
FILL_BELOW = "#F7E0CE"                  # tint of the orange series


# Font resolution

def resolve_font() -> tuple[str, str, bool]:
    """The first family of FONT_PREFERENCE installed: its name, its file, and whether it is
    the first choice. Raises if none is installed.
    """
    preference = FONT_PREFERENCE
    for name in preference:
        try:
            path = font_manager.findfont(
                font_manager.FontProperties(family=name), fallback_to_default=False)
        except ValueError:
            continue
        return name, path, name == preference[0]
    raise RuntimeError(
        f"none of {preference} is installed; install one rather than letting Matplotlib "
        f"substitute a face the manuscript does not name")


def font_report() -> str:
    """One line naming the face that will actually be used."""
    name, path, preferred = resolve_font()
    note = "first choice" if preferred else f"FALLBACK, {FONT_PREFERENCE[0]} not installed"
    return f"{name} ({note}), {Path(path).name}"


# Global defaults

def apply() -> None:
    """Set the global figure defaults. Call once before drawing anything."""
    family, _, _ = resolve_font()
    mpl.rcParams.update({
        # Type 42 embeds TrueType outlines; production systems reject the default Type 3.
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",

        "font.family": "sans-serif",
        "font.sans-serif": [family, *FONT_PREFERENCE],
        # Mathtext in the same face as the rest.
        "mathtext.fontset": "custom",
        "mathtext.rm": family,
        "mathtext.it": f"{family}:italic",
        "mathtext.bf": f"{family}:bold",
        "mathtext.default": "regular",

        "font.size": FONT_ANNOTATION,
        "axes.titlesize": FONT_AXIS_LABEL,
        "axes.labelsize": FONT_AXIS_LABEL,
        "xtick.labelsize": FONT_TICK,
        "ytick.labelsize": FONT_TICK,
        "legend.fontsize": FONT_LEGEND,

        "axes.linewidth": LW_SPINE,
        "lines.linewidth": LW_SERIES,
        "lines.markersize": MARKER_SIZE,
        "lines.markeredgewidth": MARKER_EDGE,
        "patch.linewidth": LW_MIN,
        "grid.linewidth": LW_GRID,
        "xtick.major.width": LW_TICK,
        "ytick.major.width": LW_TICK,
        "xtick.minor.width": LW_TICK,
        "ytick.minor.width": LW_TICK,
        "hatch.linewidth": LW_MIN,

        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "xtick.direction": "out",
        "ytick.direction": "out",

        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": GRID_COLOR,
        "grid.alpha": 1.0,

        "legend.frameon": False,
        "legend.handlelength": 2.2,
        "legend.columnspacing": 1.4,
        "legend.handletextpad": 0.6,
        "legend.borderaxespad": 0.2,

        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.transparent": False,

        "figure.dpi": 300,
        "savefig.dpi": 300,
        # No tight bounding box: the saved page keeps the declared width.
        "savefig.bbox": None,
        "figure.constrained_layout.use": True,
        "figure.constrained_layout.h_pad": 0.02,
        "figure.constrained_layout.w_pad": 0.02,
    })


# Figures

def figure(height_mm: float, width: str = "1col", **kwargs):
    """Create a figure at the printed size.

    `width` is "1col" (85 mm) or "2col" (170 mm); `height_mm` is the printed height.
    """
    widths = {"1col": WIDTH_1COL_MM, "2col": WIDTH_2COL_MM}
    if width not in widths:
        raise ValueError(f"width must be one of {sorted(widths)}, got {width!r}")
    if height_mm > MAX_HEIGHT_MM:
        raise ValueError(f"height {height_mm} mm exceeds the {MAX_HEIGHT_MM} mm page limit")
    return plt.subplots(
        figsize=(widths[width] * MM_TO_INCH, height_mm * MM_TO_INCH), **kwargs)


def series_style(name: str) -> dict:
    """Colour, dash pattern and marker for a named series."""
    try:
        return dict(SERIES[name])
    except KeyError:
        raise KeyError(
            f"no style defined for series {name!r}. Add it to SERIES rather than passing "
            f"an ad-hoc colour, so the palette stays validated."
        ) from None


def panel_label(ax, letter: str) -> None:
    """Put a bold (a), (b), ... above the top left corner of the panel."""
    ax.text(0.0, 1.0, f"({letter})", transform=ax.transAxes,
            ha="left", va="bottom", fontweight="bold", fontsize=FONT_PANEL_LABEL)


def legend_below(fig, handles=None, labels=None, ncol: int = 3, **kwargs):
    """Put the figure key below the plotting area, inside the declared canvas."""
    options = dict(loc="outside lower center", ncol=ncol, frameon=False,
                   fontsize=FONT_LEGEND, borderaxespad=0.0)
    options.update(kwargs)
    if handles is None:
        return fig.legend(**options)
    return fig.legend(handles, labels, **options)


# Export

def save(fig, name: str, dpi: int = 300) -> tuple[Path, Path]:
    """Write the figure as PDF and as PNG (300 dpi), uncropped, to outputs/figures."""
    if any(ax.get_title() for ax in fig.axes):
        raise ValueError(
            f"figure {name!r} carries an axes title. Describe the figure in the caption "
            f"and use panel_label() for multi-panel figures.")
    config.FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    pdf = config.FIGURE_DIR / f"{name}.pdf"
    png = pdf.with_suffix(".png")
    fig.savefig(pdf)
    fig.savefig(png, dpi=dpi)
    return pdf, png


# Validation of what was written

def _png_pixels(path: Path) -> tuple[int, int]:
    """Width and height from the PNG header, without a decoder."""
    raw = path.read_bytes()[:33]
    if raw[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError(f"{path} is not a PNG")
    width, height = struct.unpack(">II", raw[16:24])
    return width, height


def _pdf_fonts(path: Path) -> list[dict]:
    """Every font of a PDF with its subtype and whether the file is embedded, read from the
    font descriptors. A composite font carries its outlines on the descendant font.
    """
    from pypdf import PdfReader

    def descriptor_embeds(descriptor) -> bool:
        if descriptor is None:
            return False
        return any(key in descriptor for key in ("/FontFile", "/FontFile2", "/FontFile3"))

    found: dict[tuple[str, str], bool] = {}
    for page in PdfReader(str(path)).pages:
        fonts = (page.get("/Resources") or {}).get("/Font") or {}
        for reference in fonts.values():
            font = reference.get_object()
            subtype = str(font.get("/Subtype", "unknown")).lstrip("/")
            name = str(font.get("/BaseFont", "unknown")).lstrip("/")
            embedded = descriptor_embeds(font.get("/FontDescriptor"))
            for child in font.get("/DescendantFonts", []) or []:
                child = child.get_object()
                embedded = embedded or descriptor_embeds(child.get("/FontDescriptor"))
            found[(name, subtype)] = found.get((name, subtype), False) or embedded
    return [{"name": n, "subtype": s, "embedded": e} for (n, s), e in sorted(found.items())]


def validate(pdf: Path, png: Path, expected_width_mm: float) -> dict:
    """Everything about a written figure that can be checked without opening it."""
    from pypdf import PdfReader

    box = PdfReader(str(pdf)).pages[0].mediabox
    width_mm = float(box.width) / 72 * MM_PER_INCH
    height_mm = float(box.height) / 72 * MM_PER_INCH
    fonts = _pdf_fonts(pdf)
    pixels = _png_pixels(png)
    return {
        "pdf": pdf,
        "png": png,
        "expected_width_mm": expected_width_mm,
        "width_mm": width_mm,
        "height_mm": height_mm,
        "width_ok": abs(width_mm - expected_width_mm) < 0.1,
        "height_ok": height_mm <= MAX_HEIGHT_MM,
        "png_pixels": pixels,
        "png_dpi": pixels[0] / (width_mm * MM_TO_INCH),
        "pdf_bytes": pdf.stat().st_size,
        "png_bytes": png.stat().st_size,
        "fonts": fonts,
        "all_embedded": all(f["embedded"] for f in fonts) if fonts else False,
        "type3": any(f["subtype"] == "Type3" for f in fonts),
    }
