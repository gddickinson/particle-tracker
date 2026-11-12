// Your data: the full pipeline on an uploaded stack (local app only), with any methods and parameters.
import { $, api, app, download, esc, isStatic, needsServer, route } from './core.js';
import { color, fmt, getInfo } from './data.js';
import { methodsLine, report, tracksCsv } from './report.js';
import { Viewer } from './viewer.js';

const SECTIONS = [['detection', 'Detection', 'detectors'], ['tracking', 'Tracking', 'trackers'],
  ['classification', 'Classification', 'classifiers'], ['analysis', 'Physical scale', null]];
const UNIT = { pixel_size: 'µm per pixel', time_resolution: 's per frame', localization_error: 'µm', sigma: 'px',
  roi_size: 'px', max_displacement: 'px per frame', memory: 'frames', sequence_length: 'frames' };

route('run', async () => {
  const info = await getInfo();
  const P = info.desktop_parameters;
  const field = (sec, k, v) => `<div><label for="p-${sec}-${k}">${esc(k.replaceAll('_', ' '))}${UNIT[k] ? ` (${UNIT[k]})` : ''}</label>
    <input id="p-${sec}-${k}" data-sec="${sec}" data-k="${k}" type="number" step="any" value="${v}"></div>`;
  app().innerHTML = `
  <h1>Run on your data</h1>
  <p class="lead">Upload a single-channel image stack and run the whole pipeline (detect, track, classify, analyse) with the
    methods and parameters of your choice, as the desktop app does.</p>
  ${isStatic() ? needsServer('Analysing your own files') : ''}
  <form id="f" class="panel params">
    <label for="file">Image stack (TIFF / OME-TIFF, ND2, or a single PNG/JPEG)</label>
    <input id="file" name="file" type="file" accept=".tif,.tiff,.nd2,.png,.jpg,.jpeg,.bmp" required>
    <p class="hint">Frames × height × width; coordinates are reported in pixels (x = column, y = row, pixel centres).
      Diffusion coefficients, speeds and lengths are reported in µm and s using the physical scale below.</p>
    <label class="checks"><input type="checkbox" id="usefile" checked> use the pixel size and frame interval stored in the
      file (OME-TIFF, ImageJ TIFF, ND2) when present</label>
    ${SECTIONS.map(([sec, title, list]) => `<fieldset><legend>${title}</legend><div class="grid2">
      ${list ? `<div><label for="m-${sec}">method</label><select id="m-${sec}" data-sec="${sec}">${info[list].map(m =>
        `<option ${m === P[sec].method ? 'selected' : ''}>${m}</option>`).join('')}</select></div>` : ''}
      ${Object.entries(P[sec]).filter(([k, v]) => k !== 'method' && typeof v === 'number').map(([k, v]) => field(sec, k, v)).join('')}
    </div></fieldset>`).join('')}
    <p class="hint">The localisation error (µm) is given to aTrack in pixels; <i>sequence length</i> is recorded but not
      used by the tracker (as in the desktop app).</p>
    <button type="submit" ${isStatic() ? 'disabled' : ''}>Run the pipeline</button>
  </form>
  <div id="out" aria-live="polite"></div>`;

  $('#f').addEventListener('submit', async e => {
    e.preventDefault();
    const params = {};
    app().querySelectorAll('select[data-sec]').forEach(s => { params[s.dataset.sec] = { method: s.value }; });
    for (const inp of app().querySelectorAll('input[data-sec]')) {
      const v = Number(inp.value);
      if (inp.value === '' || !Number.isFinite(v)) { $('#out').innerHTML = `<p class="err">${esc(inp.dataset.k)} must be a number</p>`; return; }
      (params[inp.dataset.sec] ||= {})[inp.dataset.k] = v;
    }
    const fd = new FormData();
    fd.append('file', $('#file').files[0]);
    fd.append('parameters', JSON.stringify(params));
    fd.append('use_file_scale', $('#usefile').checked ? '1' : '0');
    $('#out').innerHTML = '<p class="mute">Running the pipeline in Python... (DeepSinse and aTrack take longer on large stacks)</p>';
    try { show(await api('/run', { body: fd })); } catch (err) { $('#out').innerHTML = `<p class="err">${esc(err.message)}</p>`; }
  });
});

function show(r) {
  const [, H, W] = r.shape;
  $('#out').innerHTML = `<h2>${esc(r.file)}</h2><p class="mute">${esc(r.shape.join(' × '))} ${esc(r.dtype)} · scale in file: ${r.file_scale.pixel_size ? `${fmt(r.file_scale.pixel_size, 4)} µm/px` : 'no pixel size'},
    ${r.file_scale.time_interval ? `${fmt(r.file_scale.time_interval, 4)} s/frame` : 'no frame interval'} (${esc(r.file_scale.source)})</p>
    <div class="two"><div><div id="pv"></div><p class="hint">Maximum projection with all tracks, coloured by motion class.</p></div>
    <div class="panel"><h3>Run</h3>${methodsLine(r)}<button type="button" id="csv" class="alt">Download tracks (CSV)</button></div></div>
    <h2>AnalysisEngine</h2>${report(r.analysis)}`;
  const v = new Viewer($('#pv'), [H, W], Math.max(1, Math.round(640 / Math.max(H, W))));
  const img = new Image();
  img.onload = () => { v.drawImage(img); v.overlay({ tracks: r.tracks, colorOf: t => color(t.motion_type), label: `${r.tracks.length} tracks` }); };
  img.src = r.preview;
  $('#csv').addEventListener('click', () => download(r.file.replace(/\.[^.]+$/, '') + '_tracks.csv', tracksCsv(r.tracks, r.units), 'text/csv'));
}
