"""Promotes current/ screenshots to baseline/ -- the "approve" step in the
visual-regression TDD loop (see run_visual_regression.py's docstring).

Run this only after reviewing tests/design/visual/diff/*.png and confirming
the change is an intentional design update, not a regression.

Usage:
    ./.venv/Scripts/python tests/design/visual/approve_baseline.py
"""
import shutil
from pathlib import Path

VISUAL_DIR = Path(__file__).resolve().parent
CURRENT_DIR = VISUAL_DIR / "current"
BASELINE_DIR = VISUAL_DIR / "baseline"


def main() -> None:
    if not CURRENT_DIR.exists() or not any(CURRENT_DIR.glob("*.png")):
        print(f"No screenshots in {CURRENT_DIR} -- run run_visual_regression.py first.")
        return
    BASELINE_DIR.mkdir(exist_ok=True)
    promoted = 0
    for png in CURRENT_DIR.glob("*.png"):
        shutil.copyfile(png, BASELINE_DIR / png.name)
        promoted += 1
    print(f"Promoted {promoted} screenshot(s) to {BASELINE_DIR}.")


if __name__ == "__main__":
    main()
