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
- GUI fields Time resolution, Pixel size and Localization error (and tracker sequence length) are never passed to
  the engine: all outputs are in pixels and frames (D in px^2/frame) although the GUI suggests um and s.
- DL-MSS fallback (no TensorFlow): rule-based segmentation makes tracklets shorter than 10 points, which get SMSS 0,
  so almost every track is labelled `immobile` (demo: 8 of 11).
- Rule-based classifier: the "anomalous subdiffusion" rule (slope < 0.6) is unreachable because slope < 0.7 is
  classified `confined` first.
- AnalysisEngine "high_confidence_tracks" in the summary counts localisations, not tracks.
- DeepSinse without TensorFlow retries (and logs a failed) training on every frame.
- README performance claims (e.g. "94% F1", "95% accuracy") describe the cited papers, not this code.

### Web interface
- `ptsuite/web/` (FastAPI, port 8121) + static site; pages Home, Track, Classify, Analysis, Your data, Methods, About.
- Demo movie: `SyntheticDataGenerator` seed 40 (40 x 160 x 160, 10 particles); `static/demo/movie.u16`.
- JS ports (classical detection, linking, rule-based classification, metrics) match Python exactly on the demo
  (`engines.test.mjs`, fixture `tests/fixtures/engine_cases.json`).
- Files still over the 500-line budget (pre-existing): advanced_algorithms.py, particle_tracking_suite.py (now 1149),
  deployment_packaging.py, integration_tools.py, plugin_architecture.py, testing_benchmarks.py.
