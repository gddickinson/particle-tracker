"""Regression tests for ptsuite.tracking (classical linker)."""
from ptsuite.tracking import ParticleTracker


def _p(x, y, i=100.0):
    return {'x': float(x), 'y': float(y), 'intensity': i, 'mass': 10.0}


def _tracker():
    t = ParticleTracker()
    t.method = 'classical'
    t.tracking_params.update({'max_displacement': 5.0, 'memory': 2})
    return t


def test_finished_tracks_are_kept():
    # A track that ended more than `memory` frames before the last frame was
    # silently discarded: only tracks still "active" at the end were returned.
    frames = [[_p(10 + k, 10)] for k in range(5)] + [[] for _ in range(5)] + [[_p(50, 50)], [_p(51, 50)]]
    tracks = _tracker().track_particles(frames)
    lengths = sorted(t['length'] for t in tracks)
    assert lengths == [2, 5]


def test_tracks_start_after_empty_frames():
    # With no active tracks, particles in later frames never started a track.
    frames = [[], [_p(10, 10)], [_p(11, 10)], [_p(12, 11)]]
    tracks = _tracker().track_particles(frames)
    assert len(tracks) == 1 and tracks[0]['frames'] == [1, 2, 3]


def test_memory_bridges_short_gaps_only():
    t = _tracker()
    short_gap = [[_p(10, 10)], [_p(11, 10)], [], [], [_p(12, 10)]]       # gap of 2 frames
    assert [tr['frames'] for tr in t.track_particles(short_gap)] == [[0, 1, 4]]
    long_gap = [[_p(10, 10)], [_p(11, 10)], [], [], [], [_p(12, 10)], [_p(13, 10)]]
    assert sorted(tr['frames'] for tr in t.track_particles(long_gap)) == [[0, 1], [5, 6]]
