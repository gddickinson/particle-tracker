"""Saxton/Simson confinement level of a track (length-independent confinement test).

Same method and constants as the sibling repository particle_tracking (mobility_metrics.py):

Saxton (1993), Biophys. J. 64:1766-1780: probability psi that a free random walker with diffusion
coefficient D stays within radius R of its start for a time t,
    log10(psi) = 0.2048 - 2.5117 * D * t / R**2.
Simson, Sheets & Jacobson (1995), Biophys. J. 69:989-993, used this with D from the initial slope of
the MSD and R the maximum excursion, and called a track confined when the level -log10(psi) exceeds
3.16 (psi below about 0.07 %). For free diffusion the level does not grow with track length; for
confined motion it grows with duration.

The level is dimensionless, so pixels and frames can be used directly.
"""
import numpy as np

SAXTON_A, SAXTON_B = 0.2048, 2.5117
CONFINEMENT_LEVEL_THRESHOLD = 3.16
CONFINEMENT_FIT_LAGS = 4


def frame_msd(frames, x, y, max_lag):
    """Time-averaged MSD at frame lags 1..max_lag (gaps in the frame numbers allowed).

    Returns (lags, msds) for the lags that have at least one pair of points that many frames apart.
    """
    f = np.rint(np.asarray(frames, dtype=float)).astype(int)
    order = np.argsort(f, kind="stable")
    f, x, y = f[order], np.asarray(x, float)[order], np.asarray(y, float)[order]
    if f.size == 0:
        return np.array([], int), np.array([], float)
    span = int(f[-1] - f[0])
    X = np.full(span + 1, np.nan)
    Y = np.full(span + 1, np.nan)
    idx = f - f[0]
    X[idx[::-1]] = x[::-1]   # the first localisation of a repeated frame wins
    Y[idx[::-1]] = y[::-1]
    lags, msds = [], []
    for lag in range(1, min(int(max_lag), span) + 1):
        d = (X[lag:] - X[:-lag]) ** 2 + (Y[lag:] - Y[:-lag]) ** 2
        d = d[~np.isnan(d)]
        if d.size:
            lags.append(lag)
            msds.append(np.mean(d))
    return np.array(lags, int), np.array(msds, float)


def initial_slope_D(frames, x, y, fit_lags=CONFINEMENT_FIT_LAGS):
    """D (x^2 per frame) from a straight-line fit of MSD = 4 D t over frame lags 1..fit_lags (NaN if < 3 lags)."""
    lags, msds = frame_msd(frames, x, y, fit_lags)
    if len(msds) < 3:
        return np.nan
    t = lags.astype(float)
    tm, mm = t.mean(), msds.mean()
    return float(np.sum((t - tm) * (msds - mm)) / np.sum((t - tm) ** 2) / 4.0)


def confinement_level(frames, x, y, fit_lags=CONFINEMENT_FIT_LAGS):
    """-log10(psi) for the whole track: D from the initial MSD slope, t the track duration in frames,
    R the maximum distance from the first position. NaN if R = 0 or D is undefined."""
    f = np.rint(np.asarray(frames, dtype=float))
    order = np.argsort(f, kind="stable")
    f, x, y = f[order], np.asarray(x, float)[order], np.asarray(y, float)[order]
    if f.size < 2:
        return np.nan
    D = initial_slope_D(f, x, y, fit_lags)
    t = f[-1] - f[0]
    r2 = np.max((x - x[0]) ** 2 + (y - y[0]) ** 2)
    if not np.isfinite(D) or r2 == 0:
        return np.nan
    return float(SAXTON_B * D * t / r2 - SAXTON_A)
