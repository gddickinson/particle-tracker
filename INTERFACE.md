# INTERFACE.md: navigation map

## Desktop application and research code (repo root)
| File | Contents |
|---|---|
| `particle_tracking_suite.py` | PyQt5 GUI: `ProcessingThread` (runs `ptsuite.pipeline.run_pipeline`), `VisualizationWidget`, `ParametersWidget`, `ConsoleWidget`, `MainWindow`, `main()`. Re-exports the engine classes below. Over the 500-line budget (1149 lines); split candidates: plots (VisualizationWidget), parameter panel, main window. |
| `advanced_algorithms.py` | `DeepSinseDetector`, `SPINNTracker`, `DLMSSClassifier`, `ATrackClassifier` (TensorFlow optional; fallbacks without it). 1840 lines (over budget). |
| `plugin_architecture.py` | `PluginBase`, `DetectorPlugin`/`TrackerPlugin`/`ClassifierPlugin`/`AnalyzerPlugin`, `PluginManager`, `PluginRegistry`, example plugins. |
| `integration_tools.py` | ImageJ/TrackMate, napari, MATLAB, trackpy, cloud storage, HPC job scripts, `DataFormatConverter`. |
| `testing_benchmarks.py` | `UnitTests` (unittest), `BenchmarkSuite`; imports `SyntheticDataGenerator`/`PerformanceMetrics` from ptsuite. |
| `deployment_packaging.py` | Generates docs, Dockerfiles, setup.py/pyproject.toml, CI and pre-commit configs. |

## `ptsuite/`: Qt-free engine (imported by the GUI, tests and web app)
| Module | Key names |
|---|---|
| `optional.py` | `HAS_TF`, `HAS_SKLEARN`, `HAS_TIFFFILE`, `HAS_ND2`, `HAS_ADVANCED_ALGORITHMS` (+ `HAS_ML`, `HAS_IMAGING`) |
| `detection.py` | `ParticleDetector` (methods `deepsinse`, `ppi`, `classical`) |
| `tracking.py` | `ParticleTracker` (`spinn`, `deep_spt`, `classical`; classical = greedy linking with memory) |
| `classification.py` | `TrajectoryClassifier` (`dl_mss`, `atrack`, `hmm`, `classical` rules) |
| `analysis.py` | `AnalysisEngine.analyze_trajectories` |
| `image_io.py` | `ImageLoader.load_image_sequence` (TIFF/OME-TIFF via tifffile, ND2, OpenCV) |
| `pipeline.py` | `Components`, `detect_all`, `run_pipeline` (detect, track, classify, analyse) |
| `synthetic.py` | `SyntheticDataGenerator` (movies with ground truth) |
| `metrics.py` | `PerformanceMetrics` (detection / tracking / classification scores) |
| `units.py` | `Units` (um per pixel, s per frame): conversions and the `units` block of every report |
| `scale_metadata.py` | pixel size / frame interval from OME-TIFF, ImageJ TIFF, ND2 metadata |
| `mss.py` | classical moment scaling spectrum; DL-MSS fallback without TensorFlow |

Units: positions, detections, tracks and classifier features in pixels and frames (x = column, y = row, pixel-centre
convention); AnalysisEngine reports derived quantities in um and s via `units.py`.

## `ptsuite/web/`: web interface
| File | Contents |
|---|---|
| `app.py` | FastAPI routes under `/api`, `STATIC_ENDPOINTS` for the static export |
| `demo.py` | demo movie (seeded `SyntheticDataGenerator`), `track_demo`, `classify`, `demo_classify`, `demo_pipeline` |
| `runner.py` | `/api/run`: upload, `parse_parameters`, `load_stack`, preview PNG |
| `jsonify.py` | `jsonable` (numpy/NaN-safe JSON) |
| `static/` | `index.html`, `core.js` + `style.css` (kit), `style_app.css`, `main.js`, `static_api.js`, `data.js`, `viewer.js`, `charts.js`, `report.js`, pages (`home`, `track`, `classify`, `analysis`, `run`, `docs`), JS ports `detect_engine.js`, `link_engine.js`, `classify_engine.js`, `metrics_engine.js` + `engines.test.mjs`, `demo/movie.u16` |

## Scripts and tests
- `run_web.py`: web app on 127.0.0.1:8121
- `scripts/build_static.py` (static site), `scripts/screenshots.py` (smoke test, README images), `scripts/make_demo.py` (writes `demo/movie.u16`), `scripts/make_engine_fixture.py` (writes `tests/fixtures/engine_cases.json`)
- `tests/`: `test_optional_deps`, `test_detection`, `test_tracking`, `test_classification`, `test_dlmss_fallback`, `test_units`, `test_analysis`, `test_pipeline`, `test_benchmarks` (runs `testing_benchmarks.UnitTests`), `test_web`, `test_web_demo` (movie + fixture current)

## How modules connect
GUI `MainWindow` -> `ProcessingThread` -> `ptsuite.pipeline.run_pipeline` -> `ParticleDetector` / `ParticleTracker` / `TrajectoryClassifier` (-> `advanced_algorithms` when importable) -> `AnalysisEngine`. The web app calls the same functions through `ptsuite/web/demo.py` and `runner.py`; the browser ports mirror `detection._classical_detection`, `tracking._classical_tracking`, the classical classifier and `metrics`.
