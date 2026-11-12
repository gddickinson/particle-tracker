// Track: the demo movie with detections, tracks and ground truth; detector and linking parameters; scores.
import { $, animate, api, app, esc, isStatic, route, slider } from './core.js';
import { cls, fmt, getInfo, getMeta, getMovie, matchTruth } from './data.js';
import { Viewer } from './viewer.js';

const PARAMS = {
  classical: [['sigma', 'Gaussian sigma (px)', 0.5, 3, 0.1], ['threshold', 'Threshold (× max of smoothed image)', 0.05, 1, 0.05],
    ['min_mass', 'Min mass (sum of 11×11 window)', 0, 50000, 500]],
  ppi: [],
  deepsinse: [['sigma', 'Gaussian sigma (px)', 0.5, 3, 0.1], ['peak_threshold', 'Peak threshold (× max)', 0.1, 1, 0.05],
    ['confidence_threshold', 'Score threshold', 0.1, 0.9, 0.05], ['roi_size', 'ROI size (px)', 7, 21, 2],
    ['min_mass', 'Min mass (ROI sum)', 0, 50000, 500]],
};
const LINK = [['max_displacement', 'Max displacement (px / frame)', 1, 30, 0.5], ['memory', 'Memory (frames)', 0, 10, 1]];

route('track', async (args, query) => {
  const [info, meta, movie] = await Promise.all([getInfo(), getMeta(), getMovie()]);
  const [T, H, W] = movie.shape;
  const st = { detector: info.detectors.includes(query.detector) ? query.detector : 'classical', tracker: 'classical',
    det: { ...info.defaults.detection }, link: { ...info.defaults.tracking }, frame: 0, playing: false,
    show: { det: true, tracks: true, truth: false, full: false }, res: null, classes: null };
  app().innerHTML = `
  <h1>Detect &amp; track</h1>
  <p class="lead">The demo movie (${T} frames, ${H}×${W} px) was simulated by <code>SyntheticDataGenerator</code>
    (seed ${meta.seed}): ${meta.n_particles} particles with a Gaussian PSF, background and noise. Circles are detections,
    lines are linked tracks, red crosses the true positions.</p>
  <div class="two">
    <div>
      <div id="view"></div>
      <div class="player"><button id="play" type="button">Play</button>
        <label for="fr" class="mono">frame <b id="frn">0</b></label><input id="fr" type="range" min="0" max="${T - 1}" value="0"></div>
      <div class="checks">${[['det', 'detections'], ['tracks', 'tracks'], ['truth', 'ground truth'], ['full', 'whole tracks']]
        .map(([k, l]) => `<label><input type="checkbox" data-k="${k}" ${st.show[k] ? 'checked' : ''}> ${l}</label>`).join('')}</div>
    </div>
    <div>
      <div class="panel params">
        <fieldset><legend>Detection</legend>
          <div class="seg" role="group" aria-label="Detector">${info.detectors.map(d => `<button type="button" data-det="${d}">${d}</button>`).join('')}</div>
          <div id="detp"></div></fieldset>
        <fieldset><legend>Linking</legend>
          ${isStatic() ? '' : `<label for="trk">Tracker</label><select id="trk">${info.trackers.map(t => `<option>${t}</option>`).join('')}</select>`}
          <div id="linkp"></div>
          <p class="hint">Greedy lowest-cost assignment between consecutive frames; a track may skip up to <i>memory</i> frames.</p></fieldset>
      </div>
      <div class="panel" id="scores" aria-live="polite"></div>
    </div>
  </div>
  <h2>Tracks</h2><div id="tracks" class="scroll"></div>`;

  const view = new Viewer($('#view'), [H, W], 4);
  const draw = () => {
    const t = st.frame, r = st.res;
    view.drawFrame(movie.data.subarray(t * H * W, (t + 1) * H * W), movie.lo, movie.hi);
    const n = r ? r.particles[t].length : 0;
    view.overlay({ frame: st.show.full ? null : t, tail: 15,
      particles: r && st.show.det ? r.particles[t] : [], tracks: r && st.show.tracks ? r.tracks : [],
      truth: st.show.truth ? meta.ground_truth.map(g => ({ x: g.x[t], y: g.y[t] })) : [],
      label: `Frame ${t}: ${n} detections, ${r ? r.tracks.length : 0} tracks` });
    $('#frn').textContent = t; $('#fr').value = t;
  };

  const detPanel = () => {
    $$seg('[data-det]', b => b.dataset.det === st.detector);
    const host = $('#detp'); host.innerHTML = '';
    const ps = PARAMS[st.detector];
    if (!ps.length) host.innerHTML = '<p class="hint">PPI takes no parameters in this code (fixed 3×3 filters, 95th-percentile threshold, 5 px spacing).</p>';
    const locked = isStatic() && st.detector !== 'classical';
    for (const [k, label, min, max, step] of ps) {
      const el = slider(host, { id: k, label, min, max, step, value: st.det[k], fmt: v => fmt(v, step < 1 ? 2 : 0) }, v => { st.det[k] = v; schedule(); });
      el.disabled = locked;
    }
    if (locked) host.insertAdjacentHTML('beforeend', `<p class="static-note">Shown with its default parameters, run by the Python code when the site was built. Changing them needs the local app.</p>`);
  };
  const $$seg = (sel, on) => app().querySelectorAll(sel).forEach(b => b.classList.toggle('on', on(b)));
  for (const [k, label, min, max, step] of LINK) slider($('#linkp'), { id: k, label, min, max, step, value: st.link[k] }, v => { st.link[k] = v; schedule(); });

  let timer = 0, seq = 0;
  const schedule = () => { clearTimeout(timer); timer = setTimeout(run, 200); };
  async function run() {
    const my = ++seq;
    $('#scores').innerHTML = '<p class="mute">Running...</p>';
    try {
      const det_params = Object.fromEntries((PARAMS[st.detector]).map(([k]) => [k, st.det[k]]));
      const res = await api('/demo/track', { body: { detector: st.detector, tracker: st.tracker, det_params, link_params: Object.fromEntries(LINK.map(([k]) => [k, st.link[k]])) } });
      if (my !== seq) return;
      st.res = res;
      const classes = await api('/classify', { body: { method: 'classical', tracks: res.tracks } });
      if (my !== seq) return;
      st.classes = classes.tracks;
      renderScores(); renderTracks(); draw();
    } catch (e) {
      if (my === seq) $('#scores').innerHTML = `<p class="err">${esc(e.message)}</p>`;
    }
  }
  function renderScores() {
    const d = st.res.detection_scores, t = st.res.tracking_scores;
    const where = isStatic() ? (st.detector === 'classical' ? '<span class="badge js">detection + linking in your browser</span>'
      : '<span class="badge py">detections from Python (build)</span> <span class="badge js">linking in your browser</span>') : '<span class="badge py">Python</span>';
    $('#scores').innerHTML = `<h3>Against the ground truth</h3><p>${where}</p><dl class="kv">
      <dt>detections</dt><dd>${fmt(d.n_detected)} (true ${fmt(d.n_true)})</dd>
      <dt>matched within 3 px</dt><dd>${fmt(d.true_positives)} · false pos. ${fmt(d.false_positives)} · missed ${fmt(d.false_negatives)}</dd>
      <dt>mean F1 per frame</dt><dd>${fmt(d.mean_f1)}</dd>
      <dt>tracks</dt><dd>${fmt(t.total_pred_tracks ?? st.res.tracks.length)} (true ${meta.n_particles})</dd>
      <dt>true tracks followed &gt;50%</dt><dd>${fmt(t.matched_tracks ?? 0)} / ${meta.n_particles} (completeness ${fmt(t.completeness)})</dd>
      <dt>tracking accuracy</dt><dd>${fmt(t.accuracy)}</dd></dl>
      <p class="hint">Scores from the suite's PerformanceMetrics (testing_benchmarks.py).</p>`;
  }
  function renderTracks() {
    const m = matchTruth(st.res.tracks, meta.ground_truth);
    const rows = st.res.tracks.map((t, i) => [t, st.classes[i], m[i]]);
    const shown = rows.slice(0, 200);
    $('#tracks').innerHTML = `<table class="tbl"><thead><tr><th scope="col">track</th><th scope="col">frames</th><th scope="col">length</th>
      <th scope="col">rule-based class</th><th scope="col">follows true particle</th><th scope="col">its simulated motion</th></tr></thead><tbody>
      ${shown.map(([t, c, g]) => `<tr><td>${t.track_id}</td><td>${t.frames[0]}–${t.frames[t.frames.length - 1]}</td><td>${t.frames.length}</td>
        <td>${cls(c.motion_type)}</td><td>${g ? `#${g.index} (${g.frames} frames)` : '–'}</td><td>${g ? cls(g.motion_type) : '–'}</td></tr>`).join('')}
      </tbody></table>${rows.length > shown.length ? `<p class="mute">First ${shown.length} of ${rows.length} tracks.</p>` : ''}
      <p class="hint">Classes from the rule-based classifier (tracks of at least 10 points); see Classify for the other methods.</p>`;
  }

  app().querySelectorAll('[data-det]').forEach(b => b.addEventListener('click', () => { st.detector = b.dataset.det; detPanel(); run(); }));
  if (!isStatic()) $('#trk').addEventListener('change', e => { st.tracker = e.target.value; run(); });
  app().querySelectorAll('[data-k]').forEach(c => c.addEventListener('change', () => { st.show[c.dataset.k] = c.checked; draw(); }));
  $('#fr').addEventListener('input', e => { st.frame = +e.target.value; draw(); });
  $('#play').addEventListener('click', () => { st.playing = !st.playing; $('#play').textContent = st.playing ? 'Pause' : 'Play'; });
  let last = 0;
  animate(t => { if (st.playing && t - last > 125) { last = t; st.frame = (st.frame + 1) % T; draw(); } });
  detPanel(); draw(); run();
});
