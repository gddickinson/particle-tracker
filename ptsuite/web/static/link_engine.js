// Classical particle linking, ported from ptsuite/tracking.py (ParticleTracker._classical_tracking,
// _calculate_cost_matrix, _hungarian_assignment, which is a greedy lowest-cost-first assignment).
// Tested against the Python output in link_engine.test.mjs. Units: pixels and frames.

function newTrack(id, p, frame) {
  return { track_id: id, x: [p.x], y: [p.y], frames: [frame], intensities: [p.intensity],
    masses: [p.mass ?? 0], confidences: [p.confidence ?? 0.8], last_seen: frame };
}

// Cost = distance * (1 + 0.1 * |dI| / (I_last + 1e-6)) for distance <= max_displacement, else none.
function costs(tracks, particles, maxDisp) {
  const list = [];
  tracks.forEach((t, i) => {
    const lx = t.x[t.x.length - 1], ly = t.y[t.y.length - 1];
    particles.forEach((p, j) => {
      const d = Math.sqrt((p.x - lx) ** 2 + (p.y - ly) ** 2);
      if (d <= maxDisp) {
        const li = t.intensities[t.intensities.length - 1];
        list.push([i, j, d * (1.0 + 0.1 * (Math.abs(p.intensity - li) / (li + 1e-6)))]);
      }
    });
  });
  list.sort((a, b) => a[2] - b[2]);           // stable, like Python's list.sort
  return list;
}

// particleFrames: [[{x, y, intensity, mass, confidence}, ...] per frame]; params: max_displacement, memory.
export function linkClassical(particleFrames, { max_displacement = 10.0, memory = 3 } = {}) {
  if (particleFrames.length < 2) return [];
  let next = 0;
  const finished = [];
  let active = new Map();
  for (const p of particleFrames[0]) { active.set(next, newTrack(next, p, 0)); next++; }
  for (let f = 1; f < particleFrames.length; f++) {
    const ps = particleFrames[f];
    const nt = new Map();
    const used = new Set();
    if (ps.length && active.size) {
      const ids = [...active.keys()];
      const tracks = [...active.values()];
      const rows = new Set(), cols = new Set();
      for (const [i, j] of costs(tracks, ps, max_displacement)) {
        if (rows.has(i) || cols.has(j)) continue;
        rows.add(i); cols.add(j);
        const t = active.get(ids[i]), p = ps[j];
        t.x.push(p.x); t.y.push(p.y); t.frames.push(f); t.intensities.push(p.intensity);
        t.masses.push(p.mass ?? 0); t.confidences.push(p.confidence ?? 0.8); t.last_seen = f;
        nt.set(ids[i], t); used.add(j);
      }
    }
    ps.forEach((p, i) => { if (!used.has(i)) { nt.set(next, newTrack(next, p, f)); next++; } });
    for (const [id, t] of active) {
      if (nt.has(id)) continue;
      if (f - t.last_seen <= memory) nt.set(id, t); else finished.push(t);
    }
    active = nt;
  }
  return [...finished, ...active.values()].sort((a, b) => a.track_id - b.track_id)
    .filter(t => t.x.length >= 2)
    .map(t => ({ track_id: t.track_id, x: t.x, y: t.y, frames: t.frames, intensities: t.intensities,
      masses: t.masses, confidences: t.confidences, length: t.x.length }));
}
