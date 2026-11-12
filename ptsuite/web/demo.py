"""The demo movie and the analyses the web app shows for it.

The movie is simulated by the repo's own ptsuite.synthetic.SyntheticDataGenerator
(seeded); static/demo/movie.u16 holds the same pixels for the browser
(raw little-endian uint16, frames x height x width), written by
scripts/make_demo.py. Seed 40 was picked because its 10 particles cover all
four simulated motion types and none touches the border clamp.

Units: positions, detections, tracks and classifier features are in pixels and
frames. The simulation has no physical scale; the Analysis page applies the
desktop app's default scale (0.1 um per pixel, 1 s per frame) and says so.
"""
import copy
from functools import lru_cache
from pathlib import Path

import numpy as np

from ..classification import TrajectoryClassifier
from ..detection import ParticleDetector
from ..metrics import PerformanceMetrics
from ..pipeline import detect_all, run_pipeline
from ..synthetic import SyntheticDataGenerator
from ..tracking import ParticleTracker
from .jsonify import jsonable

STATIC = Path(__file__).resolve().parent / "static"
MOVIE_FILE = STATIC / "demo" / "movie.u16"
DEMO = {"seed": 40, "image_size": [160, 160], "n_frames": 40, "n_particles": 10}

DETECTORS = ["classical", "ppi", "deepsinse"]
TRACKERS = ["classical", "deep_spt", "spinn"]
CLASSIFIERS = ["classical", "dl_mss", "atrack", "hmm"]
CLASSIFY_SOURCES = ["classical", "deepsinse"]   # detectors whose default tracks are classified


def detection_defaults():
    """The detector's own defaults (same values as the desktop parameter panel)."""
    return dict(ParticleDetector().detection_params)


def tracking_defaults():
    return dict(ParticleTracker().tracking_params)


@lru_cache(maxsize=1)
def demo_movie():
    """(movie uint16 [T, H, W], ground-truth trajectories) from the seeded generator."""
    state = np.random.get_state()
    try:
        np.random.seed(DEMO["seed"])
        gen = SyntheticDataGenerator(image_size=tuple(DEMO["image_size"]))
        movie, gt = gen.generate_particle_movie(n_frames=DEMO["n_frames"], n_particles=DEMO["n_particles"])
    finally:
        np.random.set_state(state)
    return movie, gt


def gt_frames(gt, n_frames):
    """Ground-truth positions per frame, as PerformanceMetrics.detection_metrics expects."""
    return [[{"x": t["x"][i], "y": t["y"][i]} for t in gt] for i in range(n_frames)]


def demo_meta():
    movie, gt = demo_movie()
    return {
        **DEMO,
        "shape": list(movie.shape),
        "dtype": "uint16",
        "file": "static/demo/movie.u16",
        "min": int(movie.min()), "max": int(movie.max()),
        "generator": "ptsuite.synthetic.SyntheticDataGenerator.generate_particle_movie "
                     "(default motion mix, noise_level 20, particle_intensity 1000, PSF sigma 1.2 px)",
        "ground_truth": [{"track_id": int(t["track_id"]), "motion_type": str(t["motion_type"]),
                          "x": [float(v) for v in t["x"]], "y": [float(v) for v in t["y"]]}
                         for t in gt],
    }


def detect(method, params=None, movie=None):
    """Per-frame particle dicts from ParticleDetector, called as the desktop pipeline does."""
    movie = demo_movie()[0] if movie is None else movie
    p = {**detection_defaults(), **(params or {}), "method": method}
    det = ParticleDetector()
    det.set_method(method)
    det.update_parameters(p)
    return detect_all(det, movie, p)


def link(particle_frames, method="classical", params=None):
    tr = ParticleTracker()
    tr.set_method(method)
    tr.update_parameters({**tracking_defaults(), **(params or {})})
    return tr.track_particles(copy.deepcopy(particle_frames))


def detection_scores(particle_frames, gt):
    """PerformanceMetrics.detection_metrics per frame (3 px), summed TP/FP/FN and mean F1."""
    per = [PerformanceMetrics.detection_metrics(p, g) for p, g in zip(particle_frames, gt_frames(gt, len(particle_frames)))]
    tp = sum(m.get("true_positives", 0) for m in per)
    det = sum(m["n_detected"] for m in per)
    true = sum(m["n_true"] for m in per)
    return {"mean_f1": float(np.mean([m["f1"] for m in per])), "true_positives": tp,
            "false_positives": det - tp, "false_negatives": true - tp, "n_detected": det, "n_true": true}


def compact_particles(frames):
    return [[[p["x"], p["y"], p["intensity"], p.get("mass", 0), p.get("confidence", 0)] for p in f] for f in frames]


def compact_tracks(trajs):
    keys = ("track_id", "frames", "x", "y", "motion_type", "classification_confidence")
    return [{k: t[k] for k in keys if k in t} for t in trajs]


def track_demo(detector="classical", det_params=None, link_params=None, tracker="classical"):
    """Detect + link on the demo movie and score both against the ground truth."""
    movie, gt = demo_movie()
    frames = detect(detector, det_params, movie)
    trajs = link(frames, tracker, link_params)
    return jsonable({
        "detector": detector, "tracker": tracker,
        "det_params": {**detection_defaults(), **(det_params or {})},
        "link_params": {**tracking_defaults(), **(link_params or {})},
        "particles": compact_particles(frames),
        "tracks": compact_tracks(trajs),
        "detection_scores": detection_scores(frames, gt),
        "tracking_scores": PerformanceMetrics.tracking_metrics(trajs, gt),
    }, digits=4)


def classify(method, trajectories):
    """TrajectoryClassifier on a list of track dicts (track_id, frames, x, y)."""
    c = TrajectoryClassifier()
    c.set_method(method)
    out = c.classify_trajectories(copy.deepcopy(trajectories))
    rows = []
    for t in out:
        row = {"track_id": t["track_id"], "length": len(t["x"]), "motion_type": t.get("motion_type", "undetermined"),
               "confidence": t.get("classification_confidence", t.get("confidence", 0.0))}
        if "features" in t:
            row["features"] = t["features"]
        if "parameters" in t:
            row["parameters"] = t["parameters"]
            row["aic"] = t.get("aic")
        if "mss_features" in t:
            smss = [f["smss"] for f in t["mss_features"] if f.get("smss") is not None]
            row["n_tracklets"] = len(t["mss_features"])
            row["mean_smss"] = float(np.mean(smss)) if smss else None
        rows.append(row)
    return jsonable({"method": method, "tracks": rows}, digits=6)


@lru_cache(maxsize=None)
def demo_classify(detector, method):
    """Classify the default-parameter tracks of one detector (precomputed for the static site)."""
    trajs = link(detect(detector))
    res = classify(method, [{k: t[k] for k in ("track_id", "frames", "x", "y")} for t in trajs])
    res["detector"] = detector
    return res


def desktop_parameters():
    """The desktop app's default parameter set (parameter panel defaults)."""
    return {"detection": {**detection_defaults(), "method": "deepsinse"},
            "tracking": {**tracking_defaults(), "method": "spinn"},
            "classification": {"method": "dl_mss", "localization_error": 0.03},
            "analysis": {"time_resolution": 1.0, "pixel_size": 0.1}}


def summarise_run(results, n_frames):
    """Trim a run_pipeline result for the browser."""
    return jsonable({
        "n_frames": n_frames,
        "methods_used": results["methods_used"],
        "research_methods_available": results["research_methods_available"],
        "parameters": results["parameters"],
        "particles": compact_particles(results["particles"]),
        "tracks": compact_tracks(results["trajectories"]),
        "analysis": results["analysis"],
        "units": results.get("units", {}),
    }, digits=6)


@lru_cache(maxsize=1)
def demo_pipeline():
    """The full desktop pipeline with its default parameters on the demo movie."""
    movie, gt = demo_movie()
    r = run_pipeline(movie, desktop_parameters())
    out = summarise_run(r, len(movie))
    out["detection_scores"] = jsonable(detection_scores(r["particles"], gt))
    out["tracking_scores"] = jsonable(PerformanceMetrics.tracking_metrics(r["trajectories"], gt))
    return out
