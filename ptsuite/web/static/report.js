// Renders an AnalysisEngine report (ptsuite/analysis.py output) and run summary; shared by Analysis and Your data.
import { esc } from './core.js';
import { cls, color, fmt } from './data.js';
import { bars, lines } from './charts.js';

const kv = (obj, keys) => `<dl class="kv">${keys.filter(k => obj && obj[k] !== undefined)
  .map(k => `<dt>${esc(k.replaceAll('_', ' '))}</dt><dd>${fmt(obj[k])}</dd>`).join('')}</dl>`;

export function methodsLine(r) {
  const m = r.methods_used;
  return `<dl class="kv"><dt>detection</dt><dd>${esc(m.detection)}</dd><dt>tracking</dt><dd>${esc(m.tracking)}</dd>
    <dt>classification</dt><dd>${esc(m.classification)}</dd><dt>frames</dt><dd>${r.n_frames}</dd>
    <dt>detections</dt><dd>${fmt(r.particles.reduce((s, f) => s + f.length, 0))}</dd><dt>tracks</dt><dd>${fmt(r.tracks.length)}</dd></dl>`;
}

export function report(a) {
  if (!a || !a.summary) return '<p class="mute">No trajectories, so no analysis.</p>';
  const ms = a.motion_states || {}, counts = ms.motion_counts || {};
  const q = a.quality || {}, pop = a.population || {}, d = a.diffusion || {};
  const perFrame = Object.entries(pop.frame_counts || {}).map(([f, n]) => [+f, n]).sort((x, y) => x[0] - y[0]);
  return `
  <div class="tiles">
    <div class="tile"><b>${fmt(a.summary.total_tracks)}</b><span>tracks</span></div>
    <div class="tile"><b>${fmt(a.summary.mean_track_length, 1)}</b><span>mean track length (frames)</span></div>
    <div class="tile"><b>${fmt(d.mean_diffusion_coefficient)}</b><span>mean D (px²/frame)</span></div>
    <div class="tile"><b>${fmt(d.mean_msd_slope)}</b><span>mean MSD slope (α)</span></div>
    <div class="tile"><b>${fmt(q.overall_quality_score, 2)}</b><span>quality score</span></div>
  </div>
  <div class="two">
    <div class="panel"><h3>Motion states</h3>
      ${bars(Object.entries(counts).map(([k, v]) => ({ label: k, value: v, color: color(k) })))}
      <p>Dominant: ${cls(ms.dominant_motion || 'none')} · methods: ${esc(Object.entries(ms.method_usage || {}).map(([k, v]) => `${k} ${v}`).join(', '))}</p></div>
    <div class="panel"><h3>Particles per frame</h3>
      ${lines([{ points: perFrame }], { xlabel: 'frame', ylabel: 'localisations in tracks', height: 200 })}</div>
  </div>
  <div class="two">
    <div class="panel"><h3>Summary</h3>${kv(a.summary, Object.keys(a.summary))}</div>
    <div class="panel"><h3>Diffusion</h3>${kv(d, ['mean_diffusion_coefficient', 'median_diffusion_coefficient', 'std_diffusion_coefficient',
      'mean_msd_slope', 'std_msd_slope', 'mean_anomaly_exponent', 'n_diffusion_measurements'])}
      ${d.n_diffusion_measurements ? '' : `<p class="hint">No diffusion measurements: the engine reads D and the MSD slope from
        the rule-based classifier's features or from SPINN/aTrack parameters, and this classifier provides neither, so the
        zeros above mean "not measured".</p>`}
      <h3>Data quality</h3>${kv(q.track_length_distribution, ['short_tracks', 'medium_tracks', 'long_tracks'])}
      ${kv(q.confidence_distribution, ['high_confidence', 'medium_confidence', 'low_confidence'])}
      <h3>Spatial</h3>${kv(a.spatial, ['spatial_extent_x', 'spatial_extent_y', 'centroid_x', 'centroid_y', 'mean_track_center_distance'])}</div>
  </div>`;
}

export function tracksCsv(tracks) {
  const rows = ['track_id,frame,x,y,motion_type'];
  for (const t of tracks) t.frames.forEach((f, i) => rows.push(`${t.track_id},${f},${t.x[i]},${t.y[i]},${t.motion_type ?? ''}`));
  return rows.join('\n') + '\n';
}
