# particle-tracker

@INTERFACE.md

- Engine code lives in `ptsuite/` (Qt-free); `particle_tracking_suite.py` is the PyQt5 GUI and re-exports it.
- Tests: `python -m pytest tests -q` and `node ptsuite/web/static/engines.test.mjs`. After changing classical
  detection/linking/classification or the demo, run `scripts/make_demo.py` and `scripts/make_engine_fixture.py`.
- Web app: `python run_web.py` (port 8121). Keep `STATIC_ENDPOINTS` in step with the GET routes.
- Units are pixels and frames; pixel size / frame interval from the GUI are not applied (see SESSION_LOG.md).
- Progress notes go in SESSION_LOG.md.
