"""FastAPI web app for the Particle Tracking Suite: serves the front end in static/ and the JSON API under /api.

Run with `python run_web.py` (http://127.0.0.1:8121, local only). `scripts/build_static.py` exports every path in
STATIC_ENDPOINTS to JSON for the GitHub Pages site, so keep that list in step with the GET routes below.

Everything is computed by the repo's own engine (ptsuite: detection, tracking, classification, analysis,
pipeline); the demo movie is simulated by ptsuite.synthetic (see demo.py).
"""
from pathlib import Path

from fastapi import Body, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from ..optional import HAS_ADVANCED_ALGORITHMS, HAS_ND2, HAS_SKLEARN, HAS_TF, HAS_TIFFFILE
from . import demo as D
from .runner import RunError, run_upload

STATIC = Path(__file__).resolve().parent / "static"
TITLE = "Particle Tracking Suite"
MAX_UPLOAD = 500 * 1024 * 1024

app = FastAPI(title=TITLE)
app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/api/info")
def info():
    """Project summary: methods, defaults, optional-dependency status and demo counts."""
    meta = D.demo_meta()
    return {
        "title": TITLE, "version": "1",
        "detectors": D.DETECTORS, "trackers": D.TRACKERS, "classifiers": D.CLASSIFIERS,
        "classify_sources": D.CLASSIFY_SOURCES,
        "defaults": {"detection": D.detection_defaults(), "tracking": D.tracking_defaults()},
        "desktop_parameters": D.desktop_parameters(),
        "optional": {"tensorflow": HAS_TF, "sklearn": HAS_SKLEARN, "tifffile": HAS_TIFFFILE,
                     "nd2reader": HAS_ND2, "advanced_algorithms": HAS_ADVANCED_ALGORITHMS},
        "demo": {k: meta[k] for k in ("seed", "shape", "n_particles")},
        "demo_motion_types": [t["motion_type"] for t in meta["ground_truth"]],
    }


@app.get("/api/demo/meta")
def demo_meta():
    """Demo movie description and its ground-truth trajectories."""
    return D.demo_meta()


@app.get("/api/demo/detections/{detector}")
def demo_detections(detector: str):
    """Default-parameter detection + classical linking of the demo movie, scored against the ground truth."""
    if detector not in D.DETECTORS:
        raise HTTPException(404, "unknown detector")
    return D.track_demo(detector)


@app.get("/api/demo/classify/{detector}/{method}")
def demo_classify(detector: str, method: str):
    """Motion classification of the default tracks from one detector."""
    if detector not in D.CLASSIFY_SOURCES or method not in D.CLASSIFIERS:
        raise HTTPException(404, "unknown detector or classifier")
    return D.demo_classify(detector, method)


@app.get("/api/demo/pipeline")
def demo_pipeline():
    """The full desktop pipeline (desktop default parameters) on the demo movie, with AnalysisEngine output."""
    return D.demo_pipeline()


def _num_dict(d, name):
    if not isinstance(d, dict) or not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in d.values()):
        raise HTTPException(422, f"{name} must be an object of numbers")
    return d


@app.post("/api/demo/track")
def demo_track(body: dict = Body(...)):
    """Detect and link the demo movie with any method and parameters."""
    det, trk = body.get("detector", "classical"), body.get("tracker", "classical")
    if det not in D.DETECTORS or trk not in D.TRACKERS:
        raise HTTPException(422, "unknown detector or tracker")
    return D.track_demo(det, _num_dict(body.get("det_params", {}), "det_params"),
                        _num_dict(body.get("link_params", {}), "link_params"), trk)


@app.post("/api/classify")
def classify(body: dict = Body(...)):
    """Classify trajectories [{track_id, frames, x, y}] with one method."""
    method, tracks = body.get("method"), body.get("tracks")
    if method not in D.CLASSIFIERS or not isinstance(tracks, list):
        raise HTTPException(422, "need a known method and a list of tracks")
    try:
        clean = [{"track_id": int(t["track_id"]), "frames": [int(f) for f in t["frames"]],
                  "x": [float(v) for v in t["x"]], "y": [float(v) for v in t["y"]]} for t in tracks]
    except (KeyError, TypeError, ValueError):
        raise HTTPException(422, "each track needs track_id, frames, x and y")
    return D.classify(method, clean)


@app.post("/api/run")
async def run(file: UploadFile = File(...), parameters: str = Form(""), use_file_scale: str = Form("1")):
    """Full pipeline on an uploaded image stack (TIFF/OME-TIFF, ND2, PNG/JPEG)."""
    data = await file.read(MAX_UPLOAD + 1)
    if len(data) > MAX_UPLOAD:
        raise HTTPException(413, "file larger than 500 MB")
    try:
        return run_upload(file.filename, data, parameters, use_file_scale not in ("0", "false", ""))
    except RunError as e:
        raise HTTPException(422, str(e))


# GET paths (without the /api prefix) written to the static site as api/<path>.json.
STATIC_ENDPOINTS = (["/info", "/demo/meta", "/demo/pipeline"]
                    + [f"/demo/detections/{d}" for d in D.DETECTORS]
                    + [f"/demo/classify/{d}/{m}" for d in D.CLASSIFY_SOURCES for m in D.CLASSIFIERS])
