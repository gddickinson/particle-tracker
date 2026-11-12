"""Write tests/fixtures/engine_cases.json: Python results the JS engine ports must reproduce.

Each case runs the repo's own code on the demo movie (ptsuite/web/demo.py):
- detect:   ParticleDetector classical detection per frame for a few parameter sets
- link:     ParticleTracker classical linking of classical / PPI / DeepSinse-fallback detections
- classify: TrajectoryClassifier 'classical' rules on the linked tracks
- metrics:  PerformanceMetrics detection and tracking scores against the ground truth
The node tests (ptsuite/web/static/*.test.mjs) read this file; tests/test_web_demo.py checks it is current.

Run: python scripts/make_engine_fixture.py
"""
import json
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ptsuite.metrics import PerformanceMetrics  # noqa: E402
from ptsuite.web import demo as D  # noqa: E402
from ptsuite.web.jsonify import jsonable  # noqa: E402

OUT = ROOT / "tests" / "fixtures" / "engine_cases.json"
DETECT_PARAMS = [{"sigma": 1.0, "threshold": 0.5, "min_mass": 100},
                 {"sigma": 1.5, "threshold": 0.25, "min_mass": 100},
                 {"sigma": 0.8, "threshold": 0.2, "min_mass": 20000}]
LINK_CASES = [("classical", {}, None, {"max_displacement": 10.0, "memory": 3}),
              ("classical", {"threshold": 0.25}, None, {"max_displacement": 4.0, "memory": 0}),
              ("ppi", {}, 8, {"max_displacement": 6.0, "memory": 1}),
              ("deepsinse", {}, None, {"max_displacement": 10.0, "memory": 3})]


def particles(frames):
    return [[{k: p[k] for k in ("x", "y", "intensity", "mass", "confidence")} for p in f] for f in frames]


def build():
    logging.disable(logging.ERROR)
    movie, gt = D.demo_movie()
    cases = {"shape": list(movie.shape),
             "ground_truth": [{"x": list(map(float, t["x"])), "y": list(map(float, t["y"]))} for t in gt],
             "detect": [], "link": []}
    for p in DETECT_PARAMS:
        frames = D.detect("classical", p, movie)
        cases["detect"].append({"params": p, "particles": [[[q["x"], q["y"], q["intensity"], q["mass"]] for q in f] for f in frames],
                                "scores": D.detection_scores(frames, gt)})
    for det, dp, n, lp in LINK_CASES:
        frames = D.detect(det, dp, movie)[:n]
        trajs = D.link(frames, "classical", lp)
        classes = D.classify("classical", [{k: t[k] for k in ("track_id", "frames", "x", "y")} for t in trajs])
        cases["link"].append({"detector": det, "det_params": dp, "params": lp, "input": particles(frames),
                              "tracks": [{k: t[k] for k in ("track_id", "frames", "x", "y")} for t in trajs],
                              "classes": classes["tracks"],
                              "tracking_scores": PerformanceMetrics.tracking_metrics(trajs, gt) if n is None else None})
    # Rule-based classifier on simulated subdiffusion, confinement and free diffusion (tests/test_classification.py)
    sys.path.insert(0, str(ROOT / "tests"))
    import numpy as np
    from test_classification import _fbm, _ou, _walk
    rng = np.random.default_rng(3)
    tracks = [_fbm(59, 0.3, rng) for _ in range(6)] + [_ou(60, 0.1, rng) for _ in range(4)] + [_walk(s, 60) for s in range(4)]
    for i, t in enumerate(tracks):
        t["track_id"] = i
    cases["classify"] = {"tracks": tracks, "classes": D.classify("classical", tracks)["tracks"]}
    return jsonable(cases)


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(build(), separators=(",", ":")))
    print(f"{OUT.relative_to(ROOT)}: {OUT.stat().st_size / 1e3:.0f} kB")


if __name__ == "__main__":
    main()
