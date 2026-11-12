// Detection and tracking scores against ground truth, ported from ptsuite/metrics.py (PerformanceMetrics
// .detection_metrics with a 3 px match radius and .tracking_metrics with 5 px) plus the per-movie sums of
// ptsuite/web/demo.py (detection_scores). Tested in metrics_engine.test.mjs.

export function detectionMetrics(det, gt, thr = 3.0) {
  if (!gt.length) return { precision: 0, recall: 0, f1: 0, n_true: 0, n_detected: 0 };
  if (!det.length) return { precision: 0, recall: 0, f1: 0, n_true: gt.length, n_detected: 0 };
  const md = new Set(), mg = new Set();
  det.forEach((d, i) => gt.forEach((g, j) => {
    if (Math.hypot(d.x - g.x, d.y - g.y) <= thr && !md.has(i) && !mg.has(j)) { md.add(i); mg.add(j); }
  }));
  const tp = md.size, fp = det.length - tp, fn = gt.length - tp;
  const precision = tp + fp > 0 ? tp / (tp + fp) : 0, recall = tp + fn > 0 ? tp / (tp + fn) : 0;
  const f1 = precision + recall > 0 ? 2 * precision * recall / (precision + recall) : 0;
  return { precision, recall, f1, true_positives: tp, false_positives: fp, false_negatives: fn, n_true: gt.length, n_detected: det.length };
}

// gtTracks: [{x: [...], y: [...]}] with one position per frame from 0.
export function detectionScores(particleFrames, gtTracks) {
  const per = particleFrames.map((ps, i) => detectionMetrics(ps, gtTracks.map(t => ({ x: t.x[i], y: t.y[i] }))));
  const tp = per.reduce((s, m) => s + (m.true_positives ?? 0), 0);
  const det = per.reduce((s, m) => s + m.n_detected, 0), tru = per.reduce((s, m) => s + m.n_true, 0);
  return { mean_f1: per.reduce((s, m) => s + m.f1, 0) / per.length, true_positives: tp, false_positives: det - tp,
    false_negatives: tru - tp, n_detected: det, n_true: tru };
}

function overlap(gt, predByFrame, thr) {
  let n = 0;
  gt.x.forEach((gx, f) => {
    const p = predByFrame.get(f);
    if (p && Math.hypot(gx - p[0], gt.y[f] - p[1]) <= thr) n++;
  });
  return n / gt.x.length;
}

export function trackingMetrics(pred, gtTracks, thr = 5.0) {
  if (!gtTracks.length || !pred.length) return { accuracy: 0, completeness: 0, track_purity: 0, n_switches: 0 };
  const maps = pred.map(t => new Map(t.frames.map((f, i) => [f, [t.x[i], t.y[i]]])));
  let matched = 0, total = 0, correct = 0;
  for (const g of gtTracks) {
    let best = -1, bestOv = 0;
    maps.forEach((m, k) => { const ov = overlap(g, m, thr); if (ov > bestOv) { bestOv = ov; best = k; } });
    if (best >= 0 && bestOv > 0.5) { matched++; correct += bestOv * g.x.length; }
    total += g.x.length;
  }
  return { accuracy: total ? correct / total : 0, completeness: matched / gtTracks.length, matched_tracks: matched,
    total_gt_tracks: gtTracks.length, total_pred_tracks: pred.length };
}
