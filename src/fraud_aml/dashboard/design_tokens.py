"""Single source of truth for the compliance dashboard's visual system.

Every color is authored in OKLCH (lightness 0-1, chroma, hue in degrees) and
converted to hex here -- nothing downstream (theme.py, the generated
.streamlit/config.toml) should hand-type a hex value. See DESIGN.md for the
rationale behind each choice and the anti-patterns this system exists to
avoid. If you tune a token, edit it here, then rerun
`tools/generate_streamlit_config.py` and update DESIGN.md's token table to match.
"""
from fraud_aml.dashboard.oklch import oklch_to_hex

# name -> (lightness 0-1, chroma, hue degrees)
OKLCH_TOKENS = {
    "background": (0.15, 0.020, 260),
    "surface": (0.19, 0.020, 260),
    "surface_elevated": (0.23, 0.025, 260),
    "border": (0.32, 0.020, 260),
    "text_primary": (0.93, 0.010, 260),
    "text_secondary": (0.68, 0.015, 260),
    "accent": (0.72, 0.130, 230),
    "danger": (0.63, 0.190, 25),
    "warning": (0.78, 0.150, 85),
    "success": (0.72, 0.140, 150),
}

HEX = {name: oklch_to_hex(*values) for name, values in OKLCH_TOKENS.items()}

TYPOGRAPHY = {
    "display_font": "'IBM Plex Sans', 'Segoe UI', system-ui, sans-serif",
    "data_font": "'IBM Plex Mono', 'Cascadia Code', ui-monospace, monospace",
    "google_fonts_import": (
        "https://fonts.googleapis.com/css2?"
        "family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500&display=swap"
    ),
}

# 4px base unit. Kept dense on purpose -- this is an analyst audit tool, not
# a marketing page, so whitespace is spent on separating alert rows, not on
# empty hero space.
SPACING = {"xs": 4, "sm": 8, "md": 12, "lg": 16, "xl": 24, "xxl": 32}

# Enforced by tests/design/test_static_antipatterns.py -- see DESIGN.md
# "Anti-patterns" section for why each one is banned.
BANNED_FONTS = ["Inter", "Roboto", "Arial", "Helvetica Neue"]
BANNED_CSS_SNIPPETS = [
    "backdrop-filter",       # glassmorphism
    "linear-gradient(135deg, #8b5cf6",  # the purple->white AI-slop gradient
    "linear-gradient(to right, #a855f7",
    "box-shadow: 0 4px 6px",  # generic soft drop-shadow-on-everything card style
]
