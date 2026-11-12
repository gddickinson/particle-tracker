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


def test_classifier_constructs_without_tensorflow():
    # sklearn's StandardScaler was imported in the same try-block as TensorFlow,
    # so TrajectoryClassifier() raised without TensorFlow.
    r = _run_without(["tensorflow"], "from ptsuite.classification import TrajectoryClassifier\n"
                     "c = TrajectoryClassifier(); print(type(c.scaler).__name__)")
    assert r.returncode == 0, r.stderr[-2000:]
    assert "StandardScaler" in r.stdout


def test_multiframe_tiff_loads_all_frames_without_nd2reader(tmp_path):
    # tifffile was imported together with nd2reader (and its removed `imsave`),
    # so a missing nd2reader dropped TIFF loading to OpenCV, which reads only
    # the first page of a stack.
    f = tmp_path / "stack.tif"
    r = _run_without(["nd2reader"],
                     "import numpy as np, tifffile\n"
                     f"tifffile.imwrite({str(f)!r}, np.arange(5*8*9, dtype=np.uint16).reshape(5, 8, 9))\n"
                     "from ptsuite.image_io import ImageLoader\n"
                     f"im, md = ImageLoader.load_image_sequence({str(f)!r}); print('shape', im.shape)")
    assert r.returncode == 0, r.stderr[-2000:]
    assert "shape (5, 8, 9)" in r.stdout
