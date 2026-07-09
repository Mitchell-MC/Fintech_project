"""CLI for previewing an OKLCH color as hex before adding it to design_tokens.py.

Usage:
    ./.venv/Scripts/python tools/oklch_to_hex.py <lightness_pct> <chroma> <hue_deg>
    ./.venv/Scripts/python tools/oklch_to_hex.py 72 0.13 230
"""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))

from fraud_aml.dashboard.oklch import oklch_to_hex  # noqa: E402


def main() -> None:
    if len(sys.argv) != 4:
        print(__doc__)
        sys.exit(1)
    lightness_pct, chroma, hue_deg = (float(a) for a in sys.argv[1:4])
    print(oklch_to_hex(lightness_pct / 100, chroma, hue_deg))


if __name__ == "__main__":
    main()
