// Analysis: the desktop app's pipeline (default methods and parameters) on the demo movie, with the AnalysisEngine report.
import { $, api, app, download, esc, isStatic, route } from './core.js';
import { fmt } from './data.js';
import { methodsLine, report, tracksCsv } from './report.js';

route('analysis', async () => {
  const r = await api('/demo/pipeline');
  const p = r.parameters;
  app().innerHTML = `
  <h1>Analysis report</h1>
  <p class="lead">The full pipeline exactly as the desktop app runs it with its default settings
    (detection <b>${esc(p.detection.method)}</b>, tracking <b>${esc(p.tracking.method)}</b>, classification
    <b>${esc(p.classification.method)}</b>), applied to the demo movie, followed by the AnalysisEngine report.</p>
  <p>${isStatic() ? '<span class="badge py">computed by the Python code at build time</span>' : '<span class="badge py">Python</span>'}
    ${r.research_methods_available ? '' : '<span class="badge">advanced_algorithms not importable</span>'}</p>
  <div class="callout">The simulated movie has no physical scale: derived quantities use the desktop app's default
    scale (${fmt(p.analysis.pixel_size, 3)} µm per pixel, ${fmt(p.analysis.time_resolution, 3)} s per frame), so D is in
    ${esc(r.units.diffusion)}; positions stay in pixels. Without TensorFlow (as here) DeepSinse uses its feature-scored ROI fallback,
    SPINN tracking is the classical linker and DL-MSS uses the classical moment scaling spectrum of each whole track (see Methods).</div>
  <div class="two">
    <div class="panel"><h3>Run</h3>${methodsLine(r)}</div>
    <div class="panel"><h3>Against the ground truth</h3><dl class="kv">
      <dt>mean detection F1</dt><dd>${fmt(r.detection_scores.mean_f1)}</dd>
      <dt>true tracks followed &gt;50%</dt><dd>${r.tracking_scores.matched_tracks} / ${r.tracking_scores.total_gt_tracks}</dd>
      <dt>tracking accuracy</dt><dd>${fmt(r.tracking_scores.accuracy)}</dd></dl>
      <button type="button" id="csv" class="alt">Download tracks (CSV)</button></div>
  </div>
  <h2>AnalysisEngine</h2>${report(r.analysis)}`;
  $('#csv').addEventListener('click', () => download('demo_tracks.csv', tracksCsv(r.tracks, r.units), 'text/csv'));
});
