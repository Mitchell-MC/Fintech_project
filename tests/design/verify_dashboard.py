"""The one command that proves a dashboard design claim -- run this before
saying a UI/styling change is "done," fixed, or ready to commit.

Modeled on obra/superpowers' verification-before-completion skill: identify
the command that would prove the claim, run it fresh, read the full output,
and only claim success if the output actually supports it. Don't eyeball the
diff of theme.py and call it good, and don't stop at "the static tests
passed" if you touched layout/color/type -- that only checks the CSS
source, not what a browser paints.

Usage:
    PYTHONPATH=src ./.venv/Scripts/python tests/design/verify_dashboard.py

Exit code 0 means: no banned fonts/patterns, no unapproved hex colors,
config.toml matches design_tokens.py, AND every screenshot matched a
baseline you (or a prior session) already reviewed. Anything else is not
verified, regardless of how the change looks in your head.
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _run(label: str, cmd: list) -> bool:
    print(f"\n=== {label} ===")
    result = subprocess.run(cmd, cwd=ROOT)
    return result.returncode == 0


def main() -> int:
    static_ok = _run(
        "Static checks (fonts, colors, config drift)",
        [sys.executable, "-m", "pytest", "tests/design/test_static_antipatterns.py", "-v"],
    )
    visual_ok = _run(
        "Visual regression (rendered screenshots vs. reviewed baseline)",
        [sys.executable, "tests/design/visual/run_visual_regression.py"],
    )

    print("\n" + "=" * 60)
    if static_ok and visual_ok:
        print("VERIFIED: static + visual checks both passed on a fresh run.")
        return 0

    print("NOT VERIFIED.")
    if not static_ok:
        print("- Static checks failed: fix theme.py/design_tokens.py or "
              "rerun tools/generate_streamlit_config.py, then rerun this script.")
    if not visual_ok:
        print("- Visual regression failed or has unreviewed states: see "
              "tests/design/visual/run_visual_regression.py's output above "
              "for which screenshots to open before approving.")
    print("Do not report this change as done until both lines above read VERIFIED.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
