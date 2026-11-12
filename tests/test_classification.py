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
