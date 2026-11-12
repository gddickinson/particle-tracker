// Classify: motion type of each default-parameter track by each classifier, against the simulated motion types.
import { $, api, app, esc, isStatic, route } from './core.js';
import { cls, color, fmt, getInfo, getMeta, legend, matchTruth } from './data.js';
import { lines, msd } from './charts.js';

const NAMES = { classical: 'Rule-based (MSD slope, straightness, ...)', dl_mss: 'DL-MSS (moment scaling spectrum)',
  atrack: 'aTrack (likelihood model selection)', hmm: 'HMM (currently the rule-based classifier)' };

route('classify', async (args, query) => {
  const [info, meta] = await Promise.all([getInfo(), getMeta()]);
  const st = { source: info.classify_sources.includes(query.source) ? query.source : 'classical',
    method: info.classifiers.includes(query.method) ? query.method : 'classical', sel: null };
  app().innerHTML = `
  <h1>Classify motion</h1>
  <p class="lead">Each track from the default detection + linking of the demo movie is classified by one of the suite's
    classifiers. The simulated motion type of the particle the track follows is shown alongside.</p>
  <div class="panel params"><div class="row">
    <div><label for="src">Tracks from detector</label><select id="src">${info.classify_sources.map(s => `<option ${s === st.source ? 'selected' : ''}>${s}</option>`).join('')}</select></div>
    <div><span class="mute small">Classifier</span><div class="seg" role="group" aria-label="Classifier">${info.classifiers.map(m => `<button type="button" data-m="${m}">${m}</button>`).join('')}</div></div>
  </div><p class="hint" id="mname"></p></div>
  <div id="out" aria-live="polite"></div>`;

  async function show() {
    app().querySelectorAll('[data-m]').forEach(b => b.classList.toggle('on', b.dataset.m === st.method));
    $('#mname').textContent = NAMES[st.method] || st.method;
    $('#out').innerHTML = '<p class="mute">Loading...</p>';
    try {
      const [res, trk] = await Promise.all([api(`/demo/classify/${st.source}/${st.method}`), api(`/demo/detections/${st.source}`)]);
      const tracks = new Map(trk.tracks.map(t => [t.track_id, t]));
      const truth = matchTruth(trk.tracks, meta.ground_truth);
      const tmap = new Map(trk.tracks.map((t, i) => [t.track_id, truth[i]]));
      const rows = res.tracks.map(r => ({ ...r, truth: tmap.get(r.track_id), track: tracks.get(r.track_id) }));
      const judged = rows.filter(r => r.truth && r.motion_type !== 'undetermined');
      const agree = judged.filter(r => r.motion_type === r.truth.motion_type).length;
      const types = [...new Set(rows.map(r => r.motion_type).concat(meta.ground_truth.map(g => g.motion_type)))];
      $('#out').innerHTML = `
      <p>${isStatic() ? '<span class="badge py">computed by the Python code at build time</span>' : '<span class="badge py">Python</span>'}
        <b>${agree}</b> of ${judged.length} classified tracks agree with the simulated motion type
        (${rows.length - judged.length} undetermined or not following a true particle).</p>
      ${legend(types)}
      <div class="two"><div class="scroll"><table class="tbl"><thead><tr><th scope="col">track</th><th scope="col">points</th>
        <th scope="col">class</th><th scope="col">confidence</th><th scope="col">simulated</th></tr></thead><tbody>
        ${rows.map(r => `<tr class="click" tabindex="0" data-id="${r.track_id}"><td>${r.track_id}</td><td>${r.length}</td><td>${cls(r.motion_type)}</td>
          <td>${fmt(r.confidence, 2)}</td><td>${r.truth ? cls(r.truth.motion_type) : '–'}</td></tr>`).join('')}
        </tbody></table><p class="hint">Click a row for details.</p></div>
        <div>${map(rows, meta)}<div id="detail"></div></div></div>`;
      $('#out').querySelectorAll('tr[data-id]').forEach(tr => {
        const pick = () => { $('#out').querySelectorAll('tr.sel').forEach(x => x.classList.remove('sel')); tr.classList.add('sel');
          detail(rows.find(r => r.track_id === +tr.dataset.id)); };
        tr.addEventListener('click', pick);
        tr.addEventListener('keydown', e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); pick(); } });
      });
    } catch (e) { $('#out').innerHTML = `<p class="err">${esc(e.message)}</p>`; }
  }

  function detail(r) {
    const kv = obj => `<dl class="kv">${Object.entries(obj).filter(([, v]) => typeof v !== 'object' || v === null)
      .map(([k, v]) => `<dt>${esc(k)}</dt><dd>${fmt(v)}</dd>`).join('')}</dl>`;
    let extra = '';
    if (r.features) extra = `<h3>Features <small class="mute">(pixels and frames)</small></h3>${kv(r.features)}`;
    if (r.parameters) extra = `<h3>Model parameters <small class="mute">(pixels and frames; the Analysis page converts to µm and s)</small></h3>${kv(r.parameters)}<dl class="kv"><dt>AIC</dt><dd>${fmt(r.aic)}</dd></dl>`;
    if (r.n_tracklets !== undefined) extra = `<h3>Moment scaling spectrum</h3>${r.parameters ? `<p class="mute">D ${fmt(r.parameters.diffusion_coefficient)} px²/frame</p>` : ''}<dl class="kv"><dt>tracklets</dt><dd>${r.n_tracklets}</dd>
      <dt>mean SMSS</dt><dd>${fmt(r.mean_smss)}</dd></dl>`;
    $('#detail').innerHTML = `<h3>Track ${r.track_id}: ${cls(r.motion_type)}</h3>
      ${lines([{ points: msd(r.track), color: color(r.motion_type) }], { xlabel: 'lag (frames)', ylabel: 'MSD (px²)', logx: true, logy: true, height: 200 })}
      ${extra}`;
  }

  $('#src').addEventListener('change', e => { st.source = e.target.value; show(); });
  app().querySelectorAll('[data-m]').forEach(b => b.addEventListener('click', () => { st.method = b.dataset.m; show(); }));
  show();
});

// SVG map of all tracks coloured by class, on the movie's coordinates.
function map(rows, meta) {
  const [, H, W] = meta.shape;
  return `<svg class="chart" viewBox="0 0 ${W} ${H}" style="background:#000;border:1px solid var(--line);border-radius:6px;max-width:420px"
    role="img" aria-label="Track paths coloured by motion class">
    ${rows.map(r => `<polyline fill="none" stroke="${color(r.motion_type)}" stroke-width="0.9"
      points="${r.track.x.map((x, i) => `${(x + 0.5).toFixed(2)},${(r.track.y[i] + 0.5).toFixed(2)}`).join(' ')}"></polyline>`).join('')}
  </svg>`;
}
