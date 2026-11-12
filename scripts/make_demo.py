"""Write the demo movie for the browser: ptsuite/web/static/demo/movie.u16.

The pixels come from ptsuite.synthetic.SyntheticDataGenerator with the seed and size in
ptsuite/web/demo.py (DEMO), stored as raw little-endian uint16, frames x height x width.
tests/test_web_demo.py checks that the committed file still matches the generator.

Run: python scripts/make_demo.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ptsuite.web.demo import MOVIE_FILE, demo_movie  # noqa: E402


def main():
    movie, _ = demo_movie()
    MOVIE_FILE.parent.mkdir(parents=True, exist_ok=True)
    MOVIE_FILE.write_bytes(movie.astype("<u2").tobytes())
    print(f"{MOVIE_FILE.relative_to(ROOT)}: {list(movie.shape)} uint16, {MOVIE_FILE.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
