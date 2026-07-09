"""Level-3 static design tests: mechanically checkable rules from DESIGN.md.

These run without a browser -- fast enough to run on every dashboard change.
Anything requiring rendered pixels (real contrast as displayed, layout,
fonts actually loading) belongs in tests/design/visual/ instead.
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT / "src"))

from fraud_aml.dashboard.design_tokens import (  # noqa: E402
    BANNED_CSS_SNIPPETS,
    BANNED_FONTS,
    HEX,
)
from fraud_aml.dashboard.theme import build_css  # noqa: E402

HEX_LITERAL_RE = re.compile(r"#[0-9a-fA-F]{6}\b")


def test_no_banned_fonts_in_css():
    css = build_css()
    for font in BANNED_FONTS:
        assert font not in css, (
            f"Banned font {font!r} found in theme.py's CSS -- DESIGN.md "
            f"bans it as a default-agent giveaway. Use TYPOGRAPHY['display_font'] "
            f"or ['data_font'] from design_tokens.py instead."
        )


def test_no_banned_css_antipatterns():
    css = build_css()
    for snippet in BANNED_CSS_SNIPPETS:
        assert snippet not in css, (
            f"Banned CSS pattern {snippet!r} found in theme.py -- see DESIGN.md "
            f"'Anti-patterns' for why (glassmorphism / AI-slop gradient / "
            f"generic card shadow)."
        )


def test_every_hex_literal_traces_to_a_named_token():
    css = build_css()
    approved = {v.lower() for v in HEX.values()}
    found = {m.group(0).lower() for m in HEX_LITERAL_RE.finditer(css)}
    unapproved = found - approved
    assert not unapproved, (
        f"theme.py uses hex color(s) not defined in design_tokens.HEX: "
        f"{sorted(unapproved)}. Every color must originate as an OKLCH token "
        f"in design_tokens.py -- see DESIGN.md 'Color system'."
    )


def _read_toml_string_keys(text: str) -> dict:
    # config.toml is a flat, machine-generated file (see
    # tools/generate_streamlit_config.py) -- a full TOML parser isn't
    # available on this project's Python 3.9 venv without adding a
    # dependency, and isn't needed for `key = "value"` lines.
    return dict(re.findall(r'^(\w+)\s*=\s*"([^"]*)"', text, re.MULTILINE))


def test_streamlit_config_matches_design_tokens():
    config_path = ROOT / ".streamlit" / "config.toml"
    assert config_path.exists(), (
        "Missing .streamlit/config.toml -- run "
        "`python tools/generate_streamlit_config.py`."
    )
    theme = _read_toml_string_keys(config_path.read_text(encoding="utf-8"))
    expected = {
        "primaryColor": HEX["accent"],
        "backgroundColor": HEX["background"],
        "secondaryBackgroundColor": HEX["surface_elevated"],
        "textColor": HEX["text_primary"],
    }
    for key, expected_hex in expected.items():
        assert theme.get(key, "").lower() == expected_hex.lower(), (
            f".streamlit/config.toml's {key} ({theme.get(key)!r}) has drifted "
            f"from design_tokens.py's derived value ({expected_hex!r}). "
            f"Rerun `python tools/generate_streamlit_config.py`."
        )
