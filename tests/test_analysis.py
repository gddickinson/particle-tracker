"""Regression tests for ptsuite.analysis.AnalysisEngine."""
from ptsuite.analysis import AnalysisEngine


def _track(tid, n, conf):
    return {'track_id': tid, 'x': [float(i) for i in range(n)], 'y': [0.0] * n, 'frames': list(range(n)),
            'intensities': [100.0] * n, 'masses': [10.0] * n, 'confidences': [conf] * n}


def test_high_confidence_tracks_counts_tracks():
    # The summary's 'high_confidence_tracks' counted localisations with confidence > 0.8
    # (here 30 + 20 = 50), not tracks.
    s = AnalysisEngine().analyze_trajectories([_track(0, 30, 0.9), _track(1, 20, 0.95), _track(2, 25, 0.5)])['summary']
    assert s['high_confidence_tracks'] == 2
    assert s['high_confidence_localizations'] == 50
