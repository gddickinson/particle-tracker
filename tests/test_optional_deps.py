"""Regression tests: the suite must import when optional heavy deps are missing.

TensorFlow is optional (README "Install ML packages"); without it the research
classes must fall back to their classical paths instead of crashing at import.
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _run_without(modules, code):
    """Run `code` in a fresh interpreter where `modules` cannot be imported."""
    block = "".join(f"sys.modules[{m!r}] = None\n" for m in modules)
    prog = f"import sys\nsys.path.insert(0, {str(ROOT)!r})\n{block}{code}"
    return subprocess.run([sys.executable, "-c", prog], capture_output=True,
                          text=True, cwd=str(ROOT), timeout=300)


def test_advanced_algorithms_imports_without_tensorflow():
    r = _run_without(["tensorflow"], "import advanced_algorithms as a\n"
                     "assert a.HAS_TF is False\n"
                     "a.ATrackClassifier(); a.DLMSSClassifier(); a.SPINNTracker()\n"
                     "print('ok')")
    assert r.returncode == 0, r.stderr[-2000:]
    assert "ok" in r.stdout
