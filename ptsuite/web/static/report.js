// Renders an AnalysisEngine report (ptsuite/analysis.py output) and run summary; shared by Analysis and Your data.
// Units come from the report itself (analysis.units, see ptsuite/units.py): derived quantities are in µm and s when
// the pixel size and frame interval were given, else in px and frames. Positions are always pixels.
import { esc } from './core.js';
import { cls, color, fmt } from './data.js';
import { bars, lines } from './charts.js';

const PX_UNITS = { length: 'px', time: 'frame', diffusion: 'px²/frame', speed: 'px/frame', rate: '1/frame', density: 'tracks/px²' };
// unit kind of each reported key
const KIND = {
  mean_diffusion_coefficient: 'diffusion', median_diffusion_coefficient: 'diffusion', std_diffusion_coefficient: 'diffusion',
  spatial_extent_x: 'length', spatial_extent_y: 'length', centroid_x: 'length', centroid_y: 'length',
  position_std_x: 'length', position_std_y: 'length', mean_track_center_distance: 'length', std_track_center_distance: 'length',
  density: 'density', mean_track_duration: 'time', mean_track_length: 'frames', median_track_length: 'frames',
  track_length_std: 'frames', min_track_length: 'frames', max_track_length: 'frames',
};
const PHYS = { diffusion_coefficients: 'diffusion', drift_speeds: 'speed', drift_velocities: 'speed', confinement_radii: 'length', spring_constants: 'rate' };

export const unitsOf = a => ({ ...PX_UNITS, ...(a && a.units ? a.units : {}) });

function kv(obj, keys, u) {
  return `<dl class="kv">${keys.filter(k => obj && obj[k] !== undefined).map(k => {
    const kind = KIND[k], unit = kind === 'frames' ? 'frames' : kind ? u[kind] : '';
    return `<dt>${esc(k.replaceAll('_', ' '))}${unit ? ` (${esc(unit)})` : ''}</dt><dd>${fmt(obj[k])}</dd>`;
  }).join('')}</dl>`;
}

export function unitsLine(u) {
  const scale = u.pixel_size_um ? `${fmt(u.pixel_size_um, 4)} µm per pixel${u.pixel_size_source && u.pixel_size_source !== 'parameters' ? ` (from ${esc(u.pixel_size_source)})` : ''}` : 'pixel size not set';
  const dt = u.time_resolution_s ? `${fmt(u.time_resolution_s, 4)} s per frame` : 'frame interval not set';
  return `<dl class="kv"><dt>scale</dt><dd>${scale} · ${dt}</dd><dt>units</dt><dd>D ${esc(u.diffusion)} · lengths ${esc(u.length)} · times ${esc(u.time)} · positions px</dd>
    ${u.localization_error_px != null ? `<dt>aTrack localisation error</dt><dd>${fmt(u.localization_error_px)} px</dd>` : ''}</dl>`;
}

export function methodsLine(r) {
  const m = r.methods_used;
  return `<dl class="kv"><dt>detection</dt><dd>${esc(m.detection)}</dd><dt>tracking</dt><dd>${esc(m.tracking)}</dd>
    <dt>classification</dt><dd>${esc(m.classification)}</dd><dt>frames</dt><dd>${r.n_frames}</dd>
    <dt>detections</dt><dd>${fmt(r.particles.reduce((s, f) => s + f.length, 0))}</dd><dt>tracks</dt><dd>${fmt(r.tracks.length)}</dd></dl>
    ${unitsLine(unitsOf(r))}`;
}

export function report(a) {
  if (!a || !a.summary) return '<p class="mute">No trajectories, so no analysis.</p>';
  const u = unitsOf(a);
  const ms = a.motion_states || {}, counts = ms.motion_counts || {};
  const q = a.quality || {}, pop = a.population || {}, d = a.diffusion || {}, ph = a.physics || {};
  const perFrame = Object.entries(pop.frame_counts || {}).map(([f, n]) => [+f, n]).sort((x, y) => x[0] - y[0]);
  const phys = Object.entries(ph).filter(([, v]) => v && v.count);
  return `
  <div class="tiles">
    <div class="tile"><b>${fmt(a.summary.total_tracks)}</b><span>tracks</span></div>
    <div class="tile"><b>${fmt(a.summary.mean_track_length, 1)}</b><span>mean track length (frames)</span></div>
    <div class="tile"><b>${fmt(d.mean_diffusion_coefficient)}</b><span>mean D (${esc(u.diffusion)})</span></div>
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
    <div class="panel"><h3>Summary</h3>${kv(a.summary, Object.keys(a.summary), u)}</div>
    <div class="panel"><h3>Diffusion</h3>${kv(d, ['mean_diffusion_coefficient', 'median_diffusion_coefficient', 'std_diffusion_coefficient',
      'mean_msd_slope', 'std_msd_slope', 'mean_anomaly_exponent', 'n_diffusion_measurements'], u)}
      ${d.n_diffusion_measurements ? '' : `<p class="hint">No diffusion measurements: none of the trajectories carries a D estimate
        the engine reads, so the zeros above mean "not measured".</p>`}
      ${phys.length ? `<h3>Model parameters</h3><dl class="kv">${phys.map(([k, v]) => `<dt>${esc(k.replaceAll('_', ' '))}${PHYS[k] ? ` (${esc(u[PHYS[k]])})` : ''}</dt>
        <dd>mean ${fmt(v.mean)} · median ${fmt(v.median)} · n ${v.count}</dd>`).join('')}</dl>` : ''}
      <h3>Data quality</h3>${kv(q.track_length_distribution, ['short_tracks', 'medium_tracks', 'long_tracks'], u)}
      ${kv(q.confidence_distribution, ['high_confidence', 'medium_confidence', 'low_confidence'], u)}
      <h3>Spatial</h3>${kv(a.spatial, ['spatial_extent_x', 'spatial_extent_y', 'centroid_x', 'centroid_y', 'mean_track_center_distance', 'density'], u)}</div>
  </div>`;
}

// Track table as CSV: positions in pixels, plus µm and s columns when the scale is known.
export function tracksCsv(tracks, units = {}) {
  const px = units.pixel_size_um, dt = units.time_resolution_s;
  const rows = ['track_id,frame,x_px,y_px' + (px ? ',x_um,y_um' : '') + (dt ? ',time_s' : '') + ',motion_type'];
  for (const t of tracks) t.frames.forEach((f, i) => rows.push([t.track_id, f, t.x[i], t.y[i],
    ...(px ? [t.x[i] * px, t.y[i] * px] : []), ...(dt ? [f * dt] : []), t.motion_type ?? ''].join(',')));
  return rows.join('\n') + '\n';
}
