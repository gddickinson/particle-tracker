"""Regression tests for ptsuite.classification."""
import numpy as np

from ptsuite.classification import TrajectoryClassifier


def _walk(seed, n=30):
    rng = np.random.default_rng(seed)
    xy = np.cumsum(rng.normal(0, 1, (n, 2)), axis=0) + 50
    return {'track_id': seed, 'x': list(xy[:, 0]), 'y': list(xy[:, 1]), 'frames': list(range(n))}


def test_atrack_confidence_reaches_classification_confidence():
    # aTrack returns 'confidence' but the analysis engine reads
    # 'classification_confidence', which stayed unset (counted as 0.0).
    c = TrajectoryClassifier()
    c.method = 'atrack'
    out = c.classify_trajectories([_walk(1), _walk(2)])
    for t in out:
        assert t['classification_confidence'] == t['confidence']
        assert t['classification_confidence'] > 0


def test_asphericity_is_a_real_number():
    # np.linalg.eigvals returned complex eigenvalues (x+0j) for the 2x2 gyration
    # covariance, so 'asphericity' was a complex number in the features (and was
    # written as a string such as "(0.57+0j)" when results were saved).
    c = TrajectoryClassifier()
    f = c._extract_enhanced_trajectory_features(_walk(3))
    assert isinstance(f['asphericity'], float) and not isinstance(f['asphericity'], complex)
    assert 0.0 <= f['asphericity'] <= 1.0


def _fbm(n, alpha, rng):
    """Fractional Brownian motion (exact, Cholesky) with MSD ~ t^alpha: simulated subdiffusion."""
    h = alpha / 2
    k = np.arange(n)
    g = 0.5 * (np.abs(k + 1) ** (2 * h) - 2 * np.abs(k) ** (2 * h) + np.abs(k - 1) ** (2 * h))
    chol = np.linalg.cholesky(g[np.abs(k[:, None] - k[None, :])])
    xy = np.vstack([[0.0, 0.0], np.cumsum(chol @ rng.normal(size=(n, 2)), axis=0)]) + 100
    return {'track_id': 0, 'x': list(xy[:, 0]), 'y': list(xy[:, 1]), 'frames': list(range(n + 1))}


def _ou(n, k, rng):
    """Confined (Ornstein-Uhlenbeck) motion, as in ptsuite.synthetic's 'confined' model."""
    p = [np.zeros(2)]
    for _ in range(n - 1):
        p.append(p[-1] - k * p[-1] + rng.normal(0, np.sqrt(2.0), 2))
    xy = np.array(p) + 100
    return {'track_id': 0, 'x': list(xy[:, 0]), 'y': list(xy[:, 1]), 'frames': list(range(n))}


def _rule_counts(tracks):
    c = TrajectoryClassifier()
    c.method = 'classical'
    out = [t['motion_type'] for t in c.classify_trajectories(tracks)]
    return {m: out.count(m) / len(out) for m in set(out)}


def test_anomalous_subdiffusion_rule_is_reachable():
    # The 'anomalous' subdiffusion rule (slope < 0.6) came after the 'confined' rule
    # (slope < 0.7 or straightness < 0.2), so it could never fire: simulated
    # subdiffusion (fBm, alpha 0.3) was always 'confined'. It now requires an MSD
    # that keeps rising (late-lag slope > 0.15, early minus late slope < 0.3) and
    # is checked before confinement.
    rng = np.random.default_rng(11)
    sub = _rule_counts([_fbm(99, 0.3, rng) for _ in range(100)])
    assert sub.get('anomalous', 0) > 0.5
    conf = _rule_counts([_ou(100, 0.3, rng) for _ in range(100)])
    assert conf.get('anomalous', 0) < 0.25   # measured 0.18: short-lag subdiffusion and confinement overlap
    free = _rule_counts([_walk(s, 100) for s in range(50)])
    assert free.get('anomalous', 0) == 0


def test_free_diffusion_is_mostly_not_confined():
    # 'confined' was decided by straightness (end-to-end / path length) < 0.2, which
    # free Brownian tracks of 40-100 points nearly always satisfy: they came out
    # 'confined'. It now uses the length-independent Saxton/Simson confinement level.
    for n in (40, 100):
        free = _rule_counts([_walk(s, n) for s in range(100)])
        assert free.get('confined', 0) < 0.15, (n, free)
    rng = np.random.default_rng(8)
    for k in (0.3, 1.0):     # moderate and tight confinement (Ornstein-Uhlenbeck)
        conf = _rule_counts([_ou(100, k, rng) for _ in range(100)])
        assert conf.get('confined', 0) > 0.75, (k, conf)
