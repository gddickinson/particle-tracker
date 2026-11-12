# SESSION_LOG

## 2026-11-11/12: web interface, static site, engine refactor and bug fixes (branch `web-interface`)

### Refactors (behaviour-preserving)
- Engine classes moved from `particle_tracking_suite.py` / `testing_benchmarks.py` into the Qt-free `ptsuite/`
  package (re-exported, GUI unchanged; checked offscreen: MainWindow builds and runs the full pipeline).
- `ProcessingThread.run` steps moved to `ptsuite/pipeline.py` (`run_pipeline`), shared by GUI and web.

### Bugs fixed (each with a regression test, separate commits)
1. `advanced_algorithms` could not be imported without TensorFlow (`tf.keras.Model` annotations) -> whole app crashed.
2. sklearn imported together with TensorFlow -> `TrajectoryClassifier()` NameError without TF; tifffile imported
   with nd2reader and the removed `imsave` -> multi-frame TIFFs were read by OpenCV as a single frame.
3. `skimage.feature.peak_local_maxima` (non-existent) -> classical and PPI detection silently ignored min_distance.
4. Classical linker dropped tracks that ended more than `memory` frames before the last frame, never started tracks
   when none were active, and did not age tracks across empty frames.
5. `testing_benchmarks` imported non-existent `AdvancedHMM` -> its engine unit tests were always skipped.
6. aTrack confidence never reached `classification_confidence` (analysis counted it as 0).
7. Asphericity was complex (`np.linalg.eigvals`) -> now `eigvalsh` (same values, real).

### Needs George's decision (not changed)
- DeepSinse without TensorFlow retries (and logs a failed) training on every frame.
- (Resolved 2026-11-12, see below: units, DL-MSS fallback, subdiffusion rule, high_confidence_tracks, README figures.)

### Web interface
- `ptsuite/web/` (FastAPI, port 8121) + static site; pages Home, Track, Classify, Analysis, Your data, Methods, About.
- Demo movie: `SyntheticDataGenerator` seed 40 (40 x 160 x 160, 10 particles); `static/demo/movie.u16`.
- JS ports (classical detection, linking, rule-based classification, metrics) match Python exactly on the demo
  (`engines.test.mjs`, fixture `tests/fixtures/engine_cases.json`).
- Files still over the 500-line budget (pre-existing): advanced_algorithms.py, particle_tracking_suite.py (now 1149),
  deployment_packaging.py, integration_tools.py, plugin_architecture.py, testing_benchmarks.py.

## 2026-11-12: follow-up fixes (George: "fix any other problems")
1. Units: GUI pixel size, time resolution and localisation error now reach the engine (ptsuite/units.py; AnalysisEngine
   reports D in um^2/s, lengths in um, rates in 1/s, with a `units` block; aTrack gets the localisation error in px).
   Pixel size / frame interval are read from OME-TIFF, ImageJ TIFF and ND2 metadata (ptsuite/scale_metadata.py); the
   GUI fills its fields from the file, the web upload uses them unless switched off. CSV exports add um / s columns.
   Positions, tracks and classifier features stay in pixels and frames.
2. DL-MSS without TensorFlow: classical moment scaling spectrum of the whole track (ptsuite/mss.py; SMSS < 0.25
   confined, 0.25-0.75 brownian, > 0.75 directed). On simulated tracks of 40 / 100 points: free diffusion 97-98 %
   brownian, directed 55 / 82 % directed, Ornstein-Uhlenbeck k=0.3 83 / 100 % confined; weak confinement (k=0.1) and
   fBm alpha 0.5 are ambiguous. Demo (desktop defaults): 7 brownian, 2 directed, 1 confined, 1 undetermined (was 8
   immobile).
3. Rule-based classifier: anomalous subdiffusion now reachable (slope < 0.6, late-lag slope > 0.15, early minus late
   slope < 0.3, checked before confinement). JS port + fixture updated (9 node cases ok).
4. high_confidence_tracks counts tracks (mean detection confidence > 0.8); high_confidence_localizations added.
5. README: published performance figures labelled as such; LoG/DoG/wavelet and IMM claims replaced by what is implemented.

Still open: none of the items listed earlier (resolved below).

## 2026-11-12 (later): last three follow-ups
1. Rule-based 'confined' now uses length-independent criteria: Saxton/Simson confinement level > 3.16
   (ptsuite/confinement.py, same as the sibling repo particle_tracking), an MSD plateau (late slope < 0.4 and > 0.4
   below the early slope), or a flat MSD (slope < 0.3); straightness < 0.2 is no longer used. Simulated free diffusion:
   86 % brownian / 11.5 % confined at 40 points, 98.5 % / 1.5 % at 100 points (was almost all confined);
   Ornstein-Uhlenbeck k = 0.3 / 1.0 at 100 points: 83 % / 88 % confined; weak confinement (k = 0.1) stays mostly
   brownian. Demo (classical tracks): 7 brownian, 2 confined, 2 directed, 1 undetermined. JS port + fixture updated.
2. DL-MSS TensorFlow path: MSS from displacement moments via the shared ptsuite.mss.moment_scaling_spectrum; tracklets
   under 10 points are ignored instead of counting as SMSS 0 (thresholds of that path unchanged; untested with TF here).
3. DeepSinse without TensorFlow: one log message and the ROI-scoring fallback for all frames; a failed training is
   not retried.
Checks: pytest 58 passed, test_web 26 passed, node 9 cases ok, static + local app 7/7 routes ok, phone 0 px overflow,
GUI offscreen ok.
