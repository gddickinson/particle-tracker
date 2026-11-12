"""Web interface tests: every exported endpoint answers, the static build is complete, and the JS engine tests pass.

Run: python -m pytest -q tests/test_web.py
"""
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ptsuite.web.app import STATIC, STATIC_ENDPOINTS, app  # noqa: E402

client = TestClient(app)


def test_index_served():
    r = client.get("/")
    assert r.status_code == 200 and "static/main.js" in r.text


@pytest.mark.parametrize("path", STATIC_ENDPOINTS)
def test_endpoint(path):
    r = client.get("/api" + path)
    assert r.status_code == 200, r.text
    assert r.json() is not None


def test_static_build(tmp_path):
    sys.path.insert(0, str(ROOT / "scripts"))
    import build_static
    build_static.build(tmp_path / "site")
    assert (tmp_path / "site" / "index.html").read_text().count("APP_STATIC") == 1
    for path in STATIC_ENDPOINTS:
        assert (tmp_path / "site" / "api" / (path.strip("/") + ".json")).exists()


def test_static_assets_referenced_exist():
    html = (STATIC / "index.html").read_text()
    for name in ("style.css", "main.js"):
        assert f"static/{name}" in html and (STATIC / name).exists()


@pytest.mark.skipif(not shutil.which("node"), reason="node not installed")
def test_js_engine():
    tests = sorted(STATIC.glob("*.test.mjs"))
    for t in tests:
        r = subprocess.run(["node", str(t)], capture_output=True, text=True)
        assert r.returncode == 0, r.stdout + r.stderr


# --- project-specific API tests -------------------------------------------------------------------

def test_info_lists_methods_and_defaults():
    j = client.get("/api/info").json()
    assert j["detectors"] == ["classical", "ppi", "deepsinse"]
    assert j["defaults"]["detection"]["threshold"] == 0.5 and j["defaults"]["tracking"]["memory"] == 3
    assert len(j["demo_motion_types"]) == j["demo"]["n_particles"] == 10


def test_demo_track_post_matches_get():
    got = client.get("/api/demo/detections/classical").json()
    post = client.post("/api/demo/track", json={"detector": "classical"}).json()
    assert post["tracks"] == got["tracks"] and post["detection_scores"] == got["detection_scores"]


def test_demo_track_parameters_change_result():
    a = client.post("/api/demo/track", json={"detector": "classical", "det_params": {"threshold": 0.9}}).json()
    b = client.post("/api/demo/track", json={"detector": "classical", "det_params": {"threshold": 0.2}}).json()
    assert a["detection_scores"]["n_detected"] < b["detection_scores"]["n_detected"]


def test_demo_track_rejects_bad_input():
    assert client.post("/api/demo/track", json={"detector": "nope"}).status_code == 422
    assert client.post("/api/demo/track", json={"det_params": {"sigma": "x"}}).status_code == 422


def test_classify_post():
    trk = client.get("/api/demo/detections/classical").json()["tracks"]
    r = client.post("/api/classify", json={"method": "atrack", "tracks": trk})
    assert r.status_code == 200 and len(r.json()["tracks"]) == len(trk)
    assert client.post("/api/classify", json={"method": "x", "tracks": []}).status_code == 422


def test_run_upload_tiff(tmp_path):
    import io

    import numpy as np
    import tifffile
    from ptsuite.web.demo import demo_movie
    buf = io.BytesIO()
    tifffile.imwrite(buf, demo_movie()[0][:12], photometric="minisblack")
    params = '{"detection": {"method": "classical"}, "tracking": {"method": "classical"}, "classification": {"method": "classical"}}'
    r = client.post("/api/run", files={"file": ("demo.tif", buf.getvalue(), "image/tiff")}, data={"parameters": params})
    assert r.status_code == 200, r.text
    j = r.json()
    assert j["shape"] == [12, 160, 160] and j["tracks"] and j["preview"].startswith("data:image/png;base64,")
    assert j["methods_used"] == {"detection": "classical", "tracking": "classical", "classification": "classical"}


def test_run_upload_rejects_bad_files():
    r = client.post("/api/run", files={"file": ("x.txt", b"hello", "text/plain")})
    assert r.status_code == 422
    r = client.post("/api/run", files={"file": ("x.tif", b"not a tiff", "image/tiff")}, data={"parameters": '{"detection": {"method": "bad"}}'})
    assert r.status_code == 422


def test_run_uses_scale_from_ome_file():
    import io

    import tifffile
    from ptsuite.web.demo import demo_movie
    buf = io.BytesIO()
    tifffile.imwrite(buf, demo_movie()[0][:12], ome=True,
                     metadata={'axes': 'TYX', 'PhysicalSizeX': 0.065, 'PhysicalSizeXUnit': 'µm', 'TimeIncrement': 0.05})
    params = '{"detection": {"method": "classical"}, "tracking": {"method": "classical"}, "classification": {"method": "classical"}}'
    j = client.post("/api/run", files={"file": ("x.ome.tif", buf.getvalue(), "image/tiff")}, data={"parameters": params}).json()
    assert j["file_scale"]["source"] == "OME metadata"
    assert j["units"]["pixel_size_um"] == 0.065 and j["units"]["time_resolution_s"] == 0.05
    assert j["analysis"]["units"]["diffusion"] == "µm²/s"
    off = client.post("/api/run", files={"file": ("x.ome.tif", buf.getvalue(), "image/tiff")},
                      data={"parameters": params, "use_file_scale": "0"}).json()
    assert off["units"]["pixel_size_um"] == 0.1      # the typed-in (desktop default) value
