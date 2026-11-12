"""The committed demo movie and JS-engine fixture are still what the repo's Python code produces."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from ptsuite.web.demo import DEMO, MOVIE_FILE, demo_movie  # noqa: E402


def test_movie_file_matches_generator():
    movie, _ = demo_movie()
    stored = np.frombuffer(MOVIE_FILE.read_bytes(), dtype="<u2").reshape(movie.shape)
    assert list(movie.shape) == [DEMO["n_frames"], *DEMO["image_size"]]
    # float32 -> uint16 truncation may differ by one count between platforms' libm
    assert np.abs(stored.astype(int) - movie.astype(int)).max() <= 1


def _close(a, b, path=""):
    if isinstance(a, dict):
        assert a.keys() == b.keys(), path
        for k in a:
            _close(a[k], b[k], f"{path}.{k}")
    elif isinstance(a, list):
        assert len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b)):
            _close(x, y, f"{path}[{i}]")
    elif isinstance(a, float) or isinstance(b, float):
        assert np.isclose(a, b, rtol=1e-9, atol=1e-9), f"{path}: {a} vs {b}"
    else:
        assert a == b, f"{path}: {a} vs {b}"


def test_engine_fixture_is_current():
    import make_engine_fixture
    stored = json.loads(make_engine_fixture.OUT.read_text())
    _close(make_engine_fixture.build(), stored)
