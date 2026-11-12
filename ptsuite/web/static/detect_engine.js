// Classical particle detection, ported from ptsuite/detection.py (ParticleDetector._classical_detection) and the
// scikit-image / SciPy calls it makes: filters.gaussian (img_as_float, mode 'nearest', truncate 4) and
// feature.peak_local_max(min_distance=3, threshold_abs=threshold * max). Tested against the Python output in
// detect_engine.test.mjs. Coordinates are pixel indices (x = column, y = row), as in the Python code.

// SciPy _gaussian_kernel1d(sigma, 0, radius) with radius = int(truncate * sigma + 0.5).
export function gaussianKernel(sigma, truncate = 4.0) {
  const r = Math.trunc(truncate * sigma + 0.5);
  const k = [];
  let s = 0;
  for (let x = -r; x <= r; x++) { const v = Math.exp(-0.5 / (sigma * sigma) * x * x); k.push(v); s += v; }
  return k.map(v => v / s);
}

// scipy.ndimage.gaussian_filter, mode 'nearest': axis 0 (rows) first, then axis 1 (columns).
export function gaussianFilter(img, w, h, sigma) {
  const k = gaussianKernel(sigma), r = (k.length - 1) / 2;
  const tmp = new Float64Array(w * h), out = new Float64Array(w * h);
  const cl = (v, n) => (v < 0 ? 0 : v >= n ? n - 1 : v);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    let s = 0;
    for (let j = -r; j <= r; j++) s += k[j + r] * img[cl(y + j, h) * w + x];
    tmp[y * w + x] = s;
  }
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    let s = 0;
    for (let j = -r; j <= r; j++) s += k[j + r] * tmp[y * w + cl(x + j, w)];
    out[y * w + x] = s;
  }
  return out;
}

// scipy.ndimage.maximum_filter with a square (2r+1) footprint, mode 'nearest' (separable).
export function maxFilter(img, w, h, r) {
  const tmp = new Float64Array(w * h), out = new Float64Array(w * h);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    let m = -Infinity;
    for (let j = Math.max(0, y - r); j <= Math.min(h - 1, y + r); j++) m = Math.max(m, img[j * w + x]);
    tmp[y * w + x] = m;
  }
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    let m = -Infinity;
    for (let j = Math.max(0, x - r); j <= Math.min(w - 1, x + r); j++) m = Math.max(m, tmp[y * w + j]);
    out[y * w + x] = m;
  }
  return out;
}

// skimage.feature.peak_local_max(image, min_distance=d, threshold_abs=thr) with exclude_border=True:
// returns [[row, col], ...] highest first, at least d apart (Chebyshev), none within d of the border.
export function peakLocalMax(img, w, h, d, thr) {
  const mx = maxFilter(img, w, h, d);
  let trivial = true;
  for (let i = 0; i < img.length; i++) if (img[i] !== mx[i]) { trivial = false; break; }
  if (trivial) return [];
  const cand = [];
  for (let y = d; y < h - d; y++) for (let x = d; x < w - d; x++) {
    const i = y * w + x;
    if (img[i] === mx[i] && img[i] > thr) cand.push([y, x, img[i]]);
  }
  cand.sort((a, b) => b[2] - a[2]);           // stable, like np.argsort(-v, kind='stable')
  const kept = [];
  const rejected = new Uint8Array(cand.length);
  for (let i = 0; i < cand.length; i++) {
    if (rejected[i]) continue;
    kept.push([cand[i][0], cand[i][1]]);
    for (let j = 0; j < cand.length; j++) {
      if (j !== i && Math.max(Math.abs(cand[j][0] - cand[i][0]), Math.abs(cand[j][1] - cand[i][1])) < d) rejected[j] = 1;
    }
  }
  return kept;
}

// ParticleDetector._classical_detection on one frame (Uint16Array, row-major). params: sigma, threshold, min_mass.
export function detectClassical(frame, w, h, { sigma = 1.0, threshold = 0.5, min_mass = 100 } = {}) {
  const f = new Float64Array(w * h);
  for (let i = 0; i < f.length; i++) f[i] = frame[i] / 65535;   // skimage img_as_float for uint16
  const sm = gaussianFilter(f, w, h, sigma);
  let max = -Infinity;
  for (const v of sm) if (v > max) max = v;
  const peaks = peakLocalMax(sm, w, h, 3, threshold * max);
  const out = [];
  const R = 5;
  for (const [y, x] of peaks) {
    let mass = 0;
    for (let j = Math.max(0, y - R); j < Math.min(h, y + R + 1); j++)
      for (let i = Math.max(0, x - R); i < Math.min(w, x + R + 1); i++) mass += frame[j * w + i];
    if (mass >= min_mass) out.push({ x, y, intensity: frame[y * w + x], mass, frame: 0, confidence: 0.8, method: 'classical' });
  }
  return out;
}

// Detect every frame of a movie (Uint16Array of T*H*W); particles get their frame index.
export function detectMovie(movie, [T, h, w], params) {
  const frames = [];
  for (let t = 0; t < T; t++) {
    const ps = detectClassical(movie.subarray(t * w * h, (t + 1) * w * h), w, h, params);
    ps.forEach(p => { p.frame = t; });
    frames.push(ps);
  }
  return frames;
}
