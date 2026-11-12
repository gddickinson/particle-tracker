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
