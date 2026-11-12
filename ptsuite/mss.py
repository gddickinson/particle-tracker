"""Classical moment scaling spectrum (MSS) analysis of a single trajectory.

Used by advanced_algorithms.DLMSSClassifier when TensorFlow is not available (no deep-learning
segmentation): the whole trajectory is analysed as one segment.

Method (moment scaling spectrum; Ferrari et al., Physica D 2001, applied to single-particle tracking by
Ewers et al., PNAS 2005): for moment orders nu = 0..6 and lags 1..max(3, N // 3) frames,
mu_nu(lag) = mean |r(t + lag) - r(t)|^nu; gamma_nu is the slope of log mu_nu against log lag, and the
SMSS is the slope of gamma_nu against nu. Theory: SMSS = 0 for immobile or confined particles at long
lags, 0.5 for free diffusion and 1 for ballistic (directed) motion.

Classification used here (this code's choice, midway between those values): SMSS < 0.25 'confined'
(immobile and confined are not separated), 0.25 <= SMSS <= 0.75 'brownian', SMSS > 0.75 'directed'.
Tracks shorter than MIN_POINTS are 'undetermined'. D is from a straight-line fit of MSD = 4 D lag + c
over lags 1-4 (pixels^2 per frame, converted to physical units by AnalysisEngine).
"""
from typing import Dict

import numpy as np

ORDERS = np.arange(0, 7)
MIN_POINTS = 10
CONFINED_BELOW = 0.25
DIRECTED_ABOVE = 0.75


def moment_scaling_spectrum(x, y) -> Dict:
    """{'smss', 'gammas', 'max_lag', 'diffusion_coefficient'} for one trajectory (x, y in pixels, one point per frame)."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n = len(x)
    max_lag = max(3, n // 3)
    lags = np.arange(1, min(max_lag, n - 1) + 1)
    disp = [np.hypot(x[l:] - x[:-l], y[l:] - y[:-l]) for l in lags]
    log_lag = np.log(lags)
    gammas = []
    for nu in ORDERS:
        if nu == 0:
            gammas.append(0.0)
            continue
        mu = np.array([np.mean(d ** nu) for d in disp])
        gammas.append(float(np.polyfit(log_lag, np.log(mu + 1e-300), 1)[0]))
    smss = float(np.polyfit(ORDERS, gammas, 1)[0])
    k = lags[:4]
    msd = np.array([np.mean(d ** 2) for d in disp[:4]])
    D = float(max(0.0, np.polyfit(k, msd, 1)[0] / 4.0)) if len(k) >= 2 else 0.0
    return {'smss': smss, 'gammas': gammas, 'max_lag': int(lags[-1]), 'diffusion_coefficient': D}


def classify_smss(smss: float) -> str:
    if smss < CONFINED_BELOW:
        return 'confined'
    if smss > DIRECTED_ABOVE:
        return 'directed'
    return 'brownian'


def classify_trajectory(trajectory: Dict) -> Dict:
    """Motion type from the classical MSS of the whole trajectory."""
    n = len(trajectory['x'])
    if n < MIN_POINTS:
        return {'motion_type': 'undetermined', 'classification_confidence': 0.0, 'mss_features': [], 'parameters': {}}
    m = moment_scaling_spectrum(trajectory['x'], trajectory['y'])
    return {
        'motion_type': classify_smss(m['smss']),
        'classification_confidence': min(1.0, n / 20.0),   # track-length based, as the rule-based classifier
        'mss_features': [m],
        'parameters': {'diffusion_coefficient': m['diffusion_coefficient'], 'smss': m['smss']},
        'mss_method': 'classical MSS of the whole track (no TensorFlow)',
    }
