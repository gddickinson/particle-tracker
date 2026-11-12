"""Regression tests for ptsuite.detection."""
import numpy as np
from skimage import filters
from skimage.feature import peak_local_max

from ptsuite.detection import ParticleDetector


def _noisy_image(seed=3):
    rng = np.random.default_rng(seed)
    img = rng.normal(100, 10, (64, 64))
    yy, xx = np.mgrid[:64, :64]
    for x, y in [(20, 20), (24, 21), (45, 40)]:
        img += 400 * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * 1.2 ** 2))
    return np.clip(img, 0, 65535).astype(np.uint16)


def test_classical_detection_uses_peak_local_max_with_min_distance():
    # The code imported the non-existent skimage.feature.peak_local_maxima, so
    # it always fell back to 3x3 local maxima and ignored min_distance=3.
    img = _noisy_image()
    det = ParticleDetector()
    det.method = 'classical'
    det.detection_params['min_mass'] = 0
    got = {(int(p['y']), int(p['x'])) for p in det.detect_particles(img, threshold=0.2)}
    sm = filters.gaussian(img, sigma=1.0)
    want = {tuple(map(int, c)) for c in peak_local_max(sm, min_distance=3, threshold_abs=0.2 * sm.max())}
    assert got == want


def test_ppi_detection_uses_peak_local_max_with_min_distance():
    img = _noisy_image()
    det = ParticleDetector()
    det.method = 'ppi'
    peaks = [(p['x'], p['y']) for p in det.detect_particles(img)]
    assert peaks, "PPI found nothing"
    for i, (x1, y1) in enumerate(peaks):
        for x2, y2 in peaks[i + 1:]:
            assert max(abs(x1 - x2), abs(y1 - y2)) > 5


def test_deepsinse_without_tensorflow_does_not_retrain_every_frame(monkeypatch, caplog):
    # Without TensorFlow the detector tried (and failed) to train the CNN on every
    # frame, logging an error each time. It now skips training with one message.
    import logging

    import advanced_algorithms
    monkeypatch.setattr(advanced_algorithms, 'HAS_TF', False)
    det = ParticleDetector()
    det.method = 'deepsinse'
    calls = []
    monkeypatch.setattr(det.deepsinse_detector, 'train', lambda *a, **k: calls.append(1))
    img = _noisy_image()
    with caplog.at_level(logging.INFO):
        outs = [det.detect_particles(img) for _ in range(5)]
    assert calls == [] and all(o == outs[0] for o in outs) and outs[0]
    assert sum('TensorFlow' in r.message for r in caplog.records) == 1


def test_deepsinse_training_failure_is_not_retried(monkeypatch):
    import advanced_algorithms
    monkeypatch.setattr(advanced_algorithms, 'HAS_TF', True)
    det = ParticleDetector()
    det.method = 'deepsinse'
    calls = []

    def fail(*a, **k):
        calls.append(1)
        raise RuntimeError("boom")
    monkeypatch.setattr(det.deepsinse_detector, 'train', fail)
    for _ in range(4):
        assert det.detect_particles(_noisy_image())
    assert calls == [1]
