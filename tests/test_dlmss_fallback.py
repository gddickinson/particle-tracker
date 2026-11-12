"""DL-MSS without TensorFlow falls back to the classical moment scaling spectrum (ptsuite/mss.py)."""
import numpy as np

import advanced_algorithms
from ptsuite import mss
from test_classification import _ou, _walk


def _directed(n, rng, v=1.5):
    steps = rng.normal(0, 1.0, (n - 1, 2)) + [v, 0.0]
    xy = np.vstack([[0.0, 0.0], np.cumsum(steps, axis=0)]) + 100
    return {'track_id': 0, 'x': list(xy[:, 0]), 'y': list(xy[:, 1]), 'frames': list(range(n))}


def _classes(tracks, monkeypatch):
    monkeypatch.setattr(advanced_algorithms, 'HAS_TF', False)
    out = advanced_algorithms.DLMSSClassifier().classify_trajectories(tracks)
    types = [t['motion_type'] for t in out]
    return {m: types.count(m) / len(types) for m in set(types)}, out


def test_dlmss_without_tensorflow_uses_classical_mss(monkeypatch):
    # Without TensorFlow the rule-based segmentation cut tracks into tracklets shorter
    # than 10 points, whose SMSS was set to 0, so nearly every track was 'immobile'.
    rng = np.random.default_rng(4)
    free, out = _classes([_walk(s, 60) for s in range(30)], monkeypatch)
    assert free.get('brownian', 0) >= 0.8 and 'immobile' not in free
    assert out[0]['mss_method'].startswith('classical MSS') and 0.3 < out[0]['parameters']['smss'] < 0.7
    directed, _ = _classes([_directed(60, rng) for _ in range(30)], monkeypatch)
    assert directed.get('directed', 0) >= 0.8
    confined, _ = _classes([_ou(60, 0.3, rng) for _ in range(30)], monkeypatch)
    assert confined.get('confined', 0) >= 0.8


def test_mss_theory_limits():
    rng = np.random.default_rng(0)
    ballistic = np.cumsum(np.ones(60))
    assert abs(mss.moment_scaling_spectrum(ballistic, 0 * ballistic)['smss'] - 1.0) < 1e-6
    smss = [mss.moment_scaling_spectrum(*np.cumsum(rng.normal(size=(2, 400)), axis=1))['smss'] for _ in range(20)]
    assert abs(np.median(smss) - 0.5) < 0.08
    assert mss.classify_trajectory({'x': [0.0] * 5, 'y': [0.0] * 5})['motion_type'] == 'undetermined'


def test_dlmss_fallback_result_is_serialisable(monkeypatch):
    import json
    from ptsuite.web.jsonify import jsonable
    _, out = _classes([_walk(1, 30)], monkeypatch)
    json.dumps(jsonable(out))


def test_tracklet_mss_uses_displacement_moments():
    # The TensorFlow path computed its 'MSS' from moments of summed step lengths
    # (path length over a lag), which grows linearly with lag for any motion, so
    # free diffusion got SMSS ~1 like directed motion. It now uses displacement
    # moments |r(t+lag) - r(t)|^p via ptsuite.mss.moment_scaling_spectrum.
    rng = np.random.default_rng(5)
    c = advanced_algorithms.DLMSSClassifier()
    free = [c.calculate_moment_scaling_spectrum(_walk(s, 200))['smss'] for s in range(20)]
    assert abs(np.median(free) - 0.5) < 0.1
    assert c.calculate_moment_scaling_spectrum(_directed(100, rng, v=3.0))['smss'] > 0.8
    assert c.calculate_moment_scaling_spectrum(_walk(1, 6))['smss'] is None   # too short: ignored, not 'immobile'
