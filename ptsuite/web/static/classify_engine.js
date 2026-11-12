// Rule-based motion classification, ported from ptsuite/classification.py
// (TrajectoryClassifier._enhanced_classical_classification, _extract_enhanced_trajectory_features,
// _classify_by_enhanced_rules). Tested against the Python output in engines.test.mjs.
// Units: pixels and frames (MSD in px^2 per lag in frames).

const mean = a => (a.length ? a.reduce((s, v) => s + v, 0) / a.length : NaN);
const variance = a => { const m = mean(a); return mean(a.map(v => (v - m) ** 2)); };   // numpy var/std: ddof 0
const pmod = (v, m) => ((v % m) + m) % m;                                                // Python float %

// np.polyfit(x, y, 1) -> [slope, intercept]
export function polyfit1(x, y) {
  const mx = mean(x), my = mean(y);
  let sxy = 0, sxx = 0;
  for (let i = 0; i < x.length; i++) { sxy += (x[i] - mx) * (y[i] - my); sxx += (x[i] - mx) ** 2; }
  const slope = sxy / sxx;
  return [slope, my - slope * mx];
}

// np.corrcoef(a, b)[0, 1] (NaN when either input is constant, clipped to [-1, 1])
export function corrcoef(a, b) {
  const ma = mean(a), mb = mean(b);
  let sab = 0, saa = 0, sbb = 0;
  for (let i = 0; i < a.length; i++) { sab += (a[i] - ma) * (b[i] - mb); saa += (a[i] - ma) ** 2; sbb += (b[i] - mb) ** 2; }
  const r = sab / Math.sqrt(saa * sbb);
  return Number.isNaN(r) ? NaN : Math.max(-1, Math.min(1, r));
}

// Slope of log(MSD) vs log(lag) over lags first..last (NaN with fewer than 3 lags); msd[i] is lag i + 1.
export function loglogSlope(msd, first, last) {
  const lx = [], ly = [];
  msd.forEach((v, i) => { if (i + 1 >= first && i + 1 <= last) { lx.push(Math.log(i + 1)); ly.push(Math.log(v + 1e-10)); } });
  return lx.length < 3 ? NaN : polyfit1(lx, ly)[0];
}

// Saxton/Simson confinement level, ported from ptsuite/confinement.py (frame_msd, initial_slope_D, confinement_level).
export function frameMsd(frames, x, y, maxLag) {
  const order = frames.map((f, i) => [Math.round(f), i]).sort((a, b) => a[0] - b[0]);
  if (!order.length) return [[], []];
  const f0 = order[0][0], span = order[order.length - 1][0] - f0;
  const X = new Float64Array(span + 1).fill(NaN), Y = new Float64Array(span + 1).fill(NaN);
  for (let k = order.length - 1; k >= 0; k--) { const [f, i] = order[k]; X[f - f0] = x[i]; Y[f - f0] = y[i]; }
  const lags = [], msds = [];
  for (let lag = 1; lag <= Math.min(maxLag, span); lag++) {
    let s = 0, n = 0;
    for (let i = 0; i + lag <= span; i++) {
      const d = (X[i + lag] - X[i]) ** 2 + (Y[i + lag] - Y[i]) ** 2;
      if (!Number.isNaN(d)) { s += d; n++; }
    }
    if (n) { lags.push(lag); msds.push(s / n); }
  }
  return [lags, msds];
}

export function confinementLevel(frames, x, y, fitLags = 4) {
  const order = frames.map((f, i) => [Math.round(f), i]).sort((a, b) => a[0] - b[0]);
  if (order.length < 2) return NaN;
  const fs = order.map(o => o[0]), xs = order.map(o => x[o[1]]), ys = order.map(o => y[o[1]]);
  const [lags, msds] = frameMsd(fs, xs, ys, fitLags);
  if (msds.length < 3) return NaN;
  const D = polyfit1(lags, msds)[0] / 4;
  const t = fs[fs.length - 1] - fs[0];
  let r2 = 0;
  for (let i = 0; i < xs.length; i++) r2 = Math.max(r2, (xs[i] - xs[0]) ** 2 + (ys[i] - ys[0]) ** 2);
  if (!Number.isFinite(D) || r2 === 0) return NaN;
  return 2.5117 * D * t / r2 - 0.2048;
}

export function trajectoryFeatures(t) {
  const x = t.x, y = t.y, n = x.length;
  if (n < 3) return { confidence: 0.0 };
  const dx = [], dy = [], disp = [];
  for (let i = 1; i < n; i++) { dx.push(x[i] - x[i - 1]); dy.push(y[i] - y[i - 1]); disp.push(Math.hypot(dx[i - 1], dy[i - 1])); }
  const msd = [];
  for (let lag = 1; lag < Math.min(n, 15); lag++) {
    let s = 0;
    for (let i = 0; i < n - lag; i++) s += (x[i + lag] - x[i]) ** 2 + (y[i + lag] - y[i]) ** 2;
    msd.push(s / (n - lag));
  }
  let msdSlope = 1.0, msdIntercept = 0.0;
  if (msd.length > 2) {
    [msdSlope, msdIntercept] = polyfit1(msd.map((_, i) => Math.log(i + 1)), msd.map(v => Math.log(v + 1e-10)));
  }
  const slopeEarly = loglogSlope(msd, 1, 4), slopeLate = loglogSlope(msd, 7, 14);
  const angles = dx.map((v, i) => Math.atan2(dy[i], v));
  const changes = [];
  for (let i = 1; i < angles.length; i++) changes.push(pmod(angles[i] - angles[i - 1] + Math.PI, 2 * Math.PI) - Math.PI);
  const dMean = disp.length ? mean(disp) : 0, dStd = disp.length ? Math.sqrt(variance(disp)) : 0;
  let vMean = 0, vStd = 0, vAc = 0;
  if (t.frames.length > 1) {
    const v = disp.map((d, i) => d / Math.max(t.frames[i + 1] - t.frames[i], 1));
    vMean = mean(v); vStd = Math.sqrt(variance(v));
    vAc = v.length > 2 ? corrcoef(v.slice(0, -1), v.slice(1)) : 0;
  }
  const pathLen = disp.reduce((s, v) => s + v, 0);
  const endToEnd = Math.hypot(x[n - 1] - x[0], y[n - 1] - y[0]);
  const conf = endToEnd / (pathLen + 1e-6);
  const cx = mean(x), cy = mean(y);
  const rg = Math.sqrt(mean(x.map((v, i) => (v - cx) ** 2 + (y[i] - cy) ** 2)));
  const turning = changes.map(Math.abs);
  // np.cov (ddof 1) of centred positions and its eigenvalues (2x2 symmetric)
  let asph = 0.0;
  if (n > 2) {
    let a = 0, b = 0, d = 0;
    for (let i = 0; i < n; i++) { const u = x[i] - cx, w = y[i] - cy; a += u * u; b += u * w; d += w * w; }
    a /= n - 1; b /= n - 1; d /= n - 1;
    const m = (a + d) / 2, disc = Math.sqrt(((a - d) / 2) ** 2 + b * b);
    const e0 = m + disc, e1 = m - disc;
    asph = e1 > 0 ? (e0 - e1) / (e0 + e1) : 1.0;
  }
  return {
    msd_slope: msdSlope, msd_intercept: msdIntercept, msd_slope_early: slopeEarly, msd_slope_late: slopeLate,
    confinement_level: confinementLevel(t.frames, x, y),
    displacement_mean: dMean, displacement_std: dStd, displacement_cv: dStd / (dMean + 1e-6),
    velocity_mean: vMean, velocity_std: vStd, velocity_autocorr: vAc,
    confinement_ratio: conf, gyration_radius: rg, track_length: n, straightness: conf, efficiency: conf,
    directional_persistence: conf, angle_variance: changes.length ? variance(changes) : 0,
    mean_turning_angle: turning.length ? mean(turning) : 0, asphericity: asph,
    confidence: Math.min(1.0, n / 20.0),
  };
}

export function classifyByRules(f) {
  const s = f.msd_slope ?? 1.0, c = f.confinement_ratio ?? 0.5, dp = f.directional_persistence ?? 0.5;
  const va = f.velocity_autocorr ?? 0.0, cv = f.displacement_cv ?? 1.0;
  const se = f.msd_slope_early ?? NaN, sl = f.msd_slope_late ?? NaN;
  if ((s > 1.2 && dp > 0.6) || (va > 0.3 && dp > 0.4)) return 'directed';
  if (s < 0.6 && sl > 0.15 && se - sl < 0.3) return 'anomalous';     // subdiffusion: MSD keeps rising
  const cl = f.confinement_level ?? NaN;   // Saxton/Simson level, MSD plateau, or flat MSD
  if (cl > 3.16 || (sl < 0.4 && se - sl > 0.4) || s < 0.3) return 'confined';
  if (s > 1.4 && dp < 0.4) return 'anomalous';
  if (s >= 0.8 && s <= 1.2 && c >= 0.3 && c <= 0.7) return 'brownian';
  if (cv > 2.0) return 'mixed';
  return 'brownian';
}

// Same shape as the server's /api/classify rows for the 'classical' (and 'hmm') method.
export function classifyClassical(tracks) {
  return tracks.map(t => {
    if (t.x.length >= 10) {
      const f = trajectoryFeatures(t);
      return { track_id: t.track_id, length: t.x.length, motion_type: classifyByRules(f), confidence: f.confidence, features: f };
    }
    return { track_id: t.track_id, length: t.x.length, motion_type: 'undetermined', confidence: 0.0 };
  });
}
