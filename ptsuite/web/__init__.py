"""Web interface (FastAPI + plain ES-module front end) for the Particle Tracking Suite.

Contents:
- app.py      routes under /api and STATIC_ENDPOINTS for the static GitHub Pages export
- demo.py     the simulated demo movie (ptsuite.synthetic) and its detection/tracking/classification results
- runner.py   full pipeline on an uploaded stack (local app only)
- jsonify.py  numpy/NaN-safe JSON conversion
- static/     front end (index.html, core.js, page modules, JS engine ports + node tests, demo/movie.u16)
"""
