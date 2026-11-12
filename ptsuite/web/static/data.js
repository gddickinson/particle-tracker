// Shared data for the pages: project info, the demo movie (raw uint16 from static/demo/movie.u16), motion-type
// colours and number formatting.
import { api, esc } from './core.js';

export const getInfo = () => api('/info');
export const getMeta = () => api('/demo/meta');

let moviePromise = null;
// The demo movie as { data: Uint16Array (T*H*W, row-major), shape: [T, H, W], lo, hi } (lo/hi: display range).
export function getMovie() {
  if (!moviePromise) moviePromise = (async () => {
    const meta = await getMeta();
    const r = await fetch(meta.file);
    if (!r.ok) throw new Error(`demo movie: ${r.status}`);
    const data = new Uint16Array(await r.arrayBuffer());
    if (data.length !== meta.shape.reduce((a, b) => a * b, 1)) throw new Error('demo movie has the wrong size');
    const sorted = Array.from(data.subarray(0, meta.shape[1] * meta.shape[2])).sort((a, b) => a - b);
    return { data, shape: meta.shape, lo: sorted[Math.floor(sorted.length * 0.01)], hi: sorted[Math.floor(sorted.length * 0.9995)] };
  })();
  return moviePromise;
}

export const COLORS = { brownian: '#38f5c0', directed: '#ff4fd8', confined: '#ffd166', anomalous: '#7aa8ff',
  mixed: '#9bff6b', immobile: '#a0a8c0', undetermined: '#5c637a' };
export const color = t => COLORS[t] || '#5c637a';
export const cls = t => `<span class="cls" style="--c:${color(t)}">${esc(t)}</span>`;
export const legend = types => `<div class="legend">${types.map(cls).join('')}</div>`;

// Track palette for identity (not motion type)
const TRACK_COLS = ['#38f5c0', '#ffd166', '#ff4fd8', '#7aa8ff', '#9bff6b', '#ff8a5c', '#5ce1ff', '#d29bff'];
export const trackColor = id => TRACK_COLS[id % TRACK_COLS.length];

export function fmt(v, d = 3) {
  if (v === null || v === undefined || Number.isNaN(v)) return '–';
  if (typeof v !== 'number') return esc(String(v));
  if (Number.isInteger(v)) return v.toLocaleString();
  const a = Math.abs(v);
  return a !== 0 && (a < 1e-3 || a >= 1e5) ? v.toExponential(2) : v.toFixed(d);
}

// Expand compact particles [[x, y, intensity, mass, confidence], ...] per frame into objects.
export const expandParticles = frames => frames.map((f, t) => f.map(([x, y, intensity, mass, confidence]) =>
  ({ x, y, intensity, mass, confidence, frame: t })));

// For each predicted track, the ground-truth particle it follows longest (frames within 5 px), or null.
export function matchTruth(tracks, gt) {
  return tracks.map(t => {
    let best = null, bestN = 0;
    gt.forEach((g, k) => {
      let n = 0;
      t.frames.forEach((f, i) => { if (f < g.x.length && Math.hypot(t.x[i] - g.x[f], t.y[i] - g.y[f]) <= 5) n++; });
      if (n > bestN) { bestN = n; best = k; }
    });
    return best === null ? null : { index: best, frames: bestN, motion_type: gt[best].motion_type };
  });
}
