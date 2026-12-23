"""Shared look of the profile graphics: colours and an embedded, subsetted font (Barlow Semi Condensed, OFL)."""
import base64
import io
from pathlib import Path

from fontTools import subset
from fontTools.ttLib import TTFont

HERE = Path(__file__).resolve().parent
BG, PANEL, LINE = "#0C1725", "#122235", "#24384E"
INK, INK2 = "#EAF2F9", "#9DB1C4"
CYAN, AMBER = "#199FC0", "#D97F1A"            # validated pair for charts on BG (CVD-safe, >= 3:1)
CYAN_HI, AMBER_HI = "#3CCBEA", "#F2A347"      # brighter steps of the same two hues, for the banner


def font_css(text):
    """@font-face rules holding only the glyphs that ``text`` uses."""
    css = ""
    for weight in (500, 600):
        font = TTFont(HERE / "fonts" / f"barlow-semi-condensed-latin-{weight}-normal.woff2")
        opt = subset.Options(flavor="woff2", layout_features=["kern", "tnum", "lnum"])
        sub = subset.Subsetter(opt)
        sub.populate(text=text + " ")
        sub.subset(font)
        font.flavor = "woff2"
        buf = io.BytesIO()
        font.save(buf)
        css += (f"@font-face{{font-family:B;font-display:swap;font-weight:{weight};src:url(data:font/woff2;base64,"
                f"{base64.b64encode(buf.getvalue()).decode()})format('woff2')}}")
    return css + "text{font-family:B,'Segoe UI',system-ui,sans-serif;font-weight:500}"


def f(x):
    """Compact number for SVG attributes."""
    s = f"{x:.2f}".rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s
