// Static-site data layer: answers api() calls from the JSON exported by scripts/build_static.py, and runs what the
// browser can with the JS ports of the repo's code (tested against the Python output): classical detection,
// classical linking, rule-based classification and the ground-truth scores. Everything else needs the local app.
import { detectMovie } from './detect_engine.js';
import { linkClassical } from './link_engine.js';
import { classifyClassical } from './classify_engine.js';
import { detectionScores, trackingMetrics } from './metrics_engine.js';
import { expandParticles, getMovie } from './data.js';

export const NEEDS_SERVER = 'needs the full app running locally (Python server): see the README, "Run the web app"';

const files = new Map();
async function file(rel) {
  if (!files.has(rel)) files.set(rel, fetch('api/' + rel + '.json').then(r => { if (!r.ok) throw new Error(`${r.status} ${rel}`); return r.json(); }));
  return files.get(rel);
}

export async function staticApi(path, body) {
  const clean = path.split('?')[0].replace(/^\/+/, '');
  if (body) {
    if (clean === 'demo/track') return track(body);
    if (clean === 'classify') return classify(body);
    throw new Error('Running the pipeline on your own files ' + NEEDS_SERVER + '.');
  }
  return file(clean);
}

const same = (a, b) => Object.keys(a).every(k => a[k] === b[k]);

async function track({ detector = 'classical', det_params = {}, link_params = {}, tracker = 'classical' }) {
  const info = await file('info'), meta = await file('demo/meta');
  if (tracker !== 'classical') throw new Error(`The '${tracker}' tracker ` + NEEDS_SERVER + '.');
  const dp = { ...info.defaults.detection, ...det_params }, lp = { ...info.defaults.tracking, ...link_params };
  let frames;
  if (detector === 'classical') {
    const m = await getMovie();
    frames = detectMovie(m.data, m.shape, dp);
  } else {
    if (!same(dp, info.defaults.detection)) throw new Error(`Changing ${detector} detection parameters ` + NEEDS_SERVER +
      '. Here it is shown with its default parameters (computed by the Python code at build time).');
    frames = expandParticles((await file(`demo/detections/${detector}`)).particles);
  }
  const tracks = linkClassical(frames, lp);
  return {
    detector, tracker, det_params: dp, link_params: lp, computed_in: detector === 'classical' ? 'browser' : 'build+browser',
    particles: frames.map(f => f.map(p => [p.x, p.y, p.intensity, p.mass, p.confidence])),
    tracks: tracks.map(({ track_id, frames: fr, x, y }) => ({ track_id, frames: fr, x, y })),
    detection_scores: detectionScores(frames, meta.ground_truth),
    tracking_scores: trackingMetrics(tracks, meta.ground_truth),
  };
}

async function classify({ method, tracks }) {
  if (method === 'classical' || method === 'hmm') return { method, tracks: classifyClassical(tracks), computed_in: 'browser' };
  throw new Error(`The ${method} classifier on new tracks ` + NEEDS_SERVER + '. The Classify page shows it on the default tracks.');
}
