// Node test: the JS ports (detect, link, classify, metrics engines) reproduce the repo's Python results on the
// demo movie. Fixture: tests/fixtures/engine_cases.json (scripts/make_engine_fixture.py). Run: node engines.test.mjs
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { detectMovie, gaussianKernel } from './detect_engine.js';
import { linkClassical } from './link_engine.js';
import { classifyClassical } from './classify_engine.js';
import { detectionScores, trackingMetrics } from './metrics_engine.js';

const here = p => fileURLToPath(new URL(p, import.meta.url));
const fx = JSON.parse(readFileSync(here('../../../tests/fixtures/engine_cases.json'), 'utf8'));
const buf = readFileSync(here('demo/movie.u16'));
const movie = new Uint16Array(buf.buffer, buf.byteOffset, buf.byteLength / 2);
const close = (a, b, msg, tol = 1e-7) => {
  if (a === null || b === null || Number.isNaN(a) || Number.isNaN(b)) {
    assert.ok((a === null || Number.isNaN(a)) && (b === null || Number.isNaN(b)), `${msg}: ${a} vs ${b}`);
  } else assert.ok(Math.abs(a - b) <= tol * Math.max(1, Math.abs(b)), `${msg}: ${a} vs ${b}`);
};
let n = 0;

// SciPy kernel for sigma 1: radius 4, sums to 1
const k = gaussianKernel(1.0);
assert.equal(k.length, 9); close(k.reduce((s, v) => s + v, 0), 1, 'kernel sum'); n++;

for (const c of fx.detect) {
  const frames = detectMovie(movie, fx.shape, c.params);
  assert.equal(frames.length, c.particles.length);
  frames.forEach((ps, t) => {
    assert.equal(ps.length, c.particles[t].length, `detect ${JSON.stringify(c.params)} frame ${t} count`);
    ps.forEach((p, i) => assert.deepEqual([p.x, p.y, p.intensity, p.mass], c.particles[t][i], `frame ${t} particle ${i}`));
  });
  const s = detectionScores(frames, fx.ground_truth);
  for (const key of Object.keys(c.scores)) close(s[key], c.scores[key], `detection score ${key}`);
  n++;
}

for (const c of fx.link) {
  const tracks = linkClassical(c.input, c.params);
  assert.equal(tracks.length, c.tracks.length, `link ${c.detector} track count`);
  tracks.forEach((t, i) => {
    assert.equal(t.track_id, c.tracks[i].track_id);
    assert.deepEqual(t.frames, c.tracks[i].frames, `link ${c.detector} track ${t.track_id} frames`);
    t.x.forEach((v, j) => { close(v, c.tracks[i].x[j], 'x'); close(t.y[j], c.tracks[i].y[j], 'y'); });
  });
  const cls = classifyClassical(tracks);
  cls.forEach((r, i) => {
    const py = c.classes[i];
    assert.equal(r.motion_type, py.motion_type, `classify ${c.detector} track ${r.track_id}`);
    close(r.confidence, py.confidence, 'confidence');
    if (py.features) for (const key of Object.keys(py.features)) close(r.features[key], py.features[key], `feature ${key} track ${r.track_id}`, 1e-6);
  });
  if (c.tracking_scores) {
    const s = trackingMetrics(tracks, fx.ground_truth);
    for (const key of Object.keys(c.tracking_scores)) close(s[key], c.tracking_scores[key], `tracking ${key}`);
  }
  n++;
}
{
  const cls = classifyClassical(fx.classify.tracks);
  cls.forEach((r, i) => {
    const py = fx.classify.classes[i];
    assert.equal(r.motion_type, py.motion_type, `simulated track ${i}`);
    for (const key of Object.keys(py.features)) close(r.features[key], py.features[key], `feature ${key} simulated ${i}`, 1e-6);
  });
  assert.ok(cls.some(r => r.motion_type === 'anomalous'), 'subdiffusion case reaches the anomalous rule');
  n++;
}
console.log(`engines: ${n} cases ok (${fx.detect.length} detection, ${fx.link.length} linking + classification, 1 simulated-motion classification)`);
