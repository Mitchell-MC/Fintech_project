"""Level-3 visual regression: TDD for the dashboard's rendered UI.

Starts the actual Streamlit app, screenshots each state in states.py, and
diffs the result against tests/design/visual/baseline/. This is the
"pin down what the UI should look like, then make the implementation match"
half of the design harness -- the static tests in
tests/design/test_static_antipatterns.py check the CSS source, this checks
what a browser actually paints.

Usage:
    PYTHONPATH=src ./.venv/Scripts/python tests/design/visual/run_visual_regression.py

Exit code is the verdict -- 0 only if every state matched its baseline. A
state with no baseline yet is NOT auto-accepted as a pass: it's reported
NEEDS_REVIEW and fails the run, the same as a drifted state would. This is
deliberate (see superpowers' test-driven-development skill: "if you didn't
watch the test fail, you don't know if it tests the right thing" -- an
unreviewed screenshot is not evidence the UI looks right). Open
tests/design/visual/current/<state>.png (and diff/<state>.png if a baseline
existed), and only after actually looking at it, run
tests/design/visual/approve_baseline.py to promote it to baseline/.
"""
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

from PIL import Image, ImageChops

ROOT = Path(__file__).resolve().parents[3]
sys.path.append(str(Path(__file__).resolve().parent))

from states import STATES  # noqa: E402

VISUAL_DIR = Path(__file__).resolve().parent
CURRENT_DIR = VISUAL_DIR / "current"
BASELINE_DIR = VISUAL_DIR / "baseline"
DIFF_DIR = VISUAL_DIR / "diff"
DIFF_THRESHOLD = 0.01  # fraction of pixels allowed to differ before failing
STARTUP_TIMEOUT_S = 30


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _wait_for_port(port: int, timeout_s: int) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(("127.0.0.1", port)) == 0:
                return
        time.sleep(0.5)
    raise TimeoutError(f"Streamlit didn't start listening on port {port} within {timeout_s}s")


def _diff_fraction(current_path: Path, baseline_path: Path, diff_path: Path) -> float:
    current = Image.open(current_path).convert("RGB")
    baseline = Image.open(baseline_path).convert("RGB")
    if current.size != baseline.size:
        return 1.0
    diff = ImageChops.difference(current, baseline)
    diff.save(diff_path)
    bbox_pixels = sum(
        1 for px in diff.getdata() if any(channel > 10 for channel in px)
    )
    total_pixels = current.size[0] * current.size[1]
    return bbox_pixels / total_pixels


def main() -> int:
    CURRENT_DIR.mkdir(exist_ok=True)
    DIFF_DIR.mkdir(exist_ok=True)
    BASELINE_DIR.mkdir(exist_ok=True)

    port = _free_port()
    app_path = ROOT / "src" / "fraud_aml" / "dashboard" / "app.py"
    proc = subprocess.Popen(
        [
            sys.executable, "-m", "streamlit", "run", str(app_path),
            "--server.headless", "true",
            "--server.port", str(port),
            "--server.address", "127.0.0.1",
            "--browser.gatherUsageStats", "false",
        ],
        cwd=ROOT,
        env=os.environ | {"PYTHONPATH": str(ROOT / "src")},
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    try:
        _wait_for_port(port, STARTUP_TIMEOUT_S)
        from playwright.sync_api import sync_playwright

        results = []
        with sync_playwright() as p:
            browser = p.chromium.launch()
            page = browser.new_page(viewport={"width": 1440, "height": 900})
            page.goto(f"http://127.0.0.1:{port}")
            # The static shell loads instantly; the actual title/widgets only
            # appear once Streamlit's websocket connects and the script (which
            # imports pandas/xgboost) finishes its first run.
            page.get_by_text("Fraud & AML Real-Time Compliance Review").wait_for(timeout=30_000)

            for state in STATES:
                state.apply(page)
                page.wait_for_timeout(500)
                current_path = CURRENT_DIR / f"{state.name}.png"
                page.screenshot(path=str(current_path), full_page=True)

                baseline_path = BASELINE_DIR / f"{state.name}.png"
                if not baseline_path.exists():
                    results.append((state.name, None, "NEEDS_REVIEW (no baseline)"))
                    continue

                diff_path = DIFF_DIR / f"{state.name}.png"
                fraction = _diff_fraction(current_path, baseline_path, diff_path)
                status = "PASS" if fraction <= DIFF_THRESHOLD else "FAIL"
                results.append((state.name, fraction, status))

            browser.close()
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()

    print(f"\n{'state':<32}{'diff %':<12}status")
    failed = False
    for name, fraction, status in results:
        pct = f"{fraction * 100:.2f}%" if fraction is not None else "-"
        print(f"{name:<32}{pct:<12}{status}")
        if status != "PASS":
            failed = True

    if failed:
        print(
            f"\nNot all states passed (threshold {DIFF_THRESHOLD:.0%}). Before "
            f"claiming this UI change is done: open every PNG under "
            f"{CURRENT_DIR}/ (and {DIFF_DIR}/ for drifted states) and actually "
            f"look at it. Only after that, if the result is correct, run "
            f"tests/design/visual/approve_baseline.py to promote it to baseline/ "
            f"and rerun this script to confirm a clean pass."
        )
        return 1
    print("\nAll states matched their reviewed baseline.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
