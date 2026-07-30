"""OKLCH -> sRGB hex conversion (Bjorn Ottosson's formulas).

OKLCH is the source of truth for every color in design_tokens.py because it
separates lightness/chroma/hue the way the eye perceives them, so contrast
and hue shifts stay predictable when a token is tuned. Streamlit's
config.toml and raw CSS only accept hex/rgb, so this module is the one
place that conversion happens -- everything downstream (theme.py, the
generated .streamlit/config.toml) consumes the derived hex, never a
hand-typed one.
"""
import math


def oklch_to_hex(lightness: float, chroma: float, hue_deg: float) -> str:
    """Convert OKLCH(lightness 0-1, chroma, hue in degrees) to a #rrggbb hex string."""
    h = math.radians(hue_deg)
    a = chroma * math.cos(h)
    b = chroma * math.sin(h)

    l_ = lightness + 0.3963377774 * a + 0.2158037573 * b
    m_ = lightness - 0.1055613458 * a - 0.0638541728 * b
    s_ = lightness - 0.0894841775 * a - 1.2914855480 * b

    lin_r, m, s = l_ ** 3, m_ ** 3, s_ ** 3

    r = 4.0767416621 * lin_r - 3.3077115913 * m + 0.2309699292 * s
    g = -1.2684380046 * lin_r + 2.6097574011 * m - 0.3413193965 * s
    bb = -0.0041960863 * lin_r - 0.7034186147 * m + 1.7076147010 * s

    def gamma_encode(c: float) -> float:
        c = max(0.0, min(1.0, c))
        if c <= 0.0031308:
            return c * 12.92
        return 1.055 * (c ** (1 / 2.4)) - 0.055

    r, g, bb = (max(0, min(255, round(gamma_encode(c) * 255))) for c in (r, g, bb))
    return "#{:02x}{:02x}{:02x}".format(r, g, bb)
