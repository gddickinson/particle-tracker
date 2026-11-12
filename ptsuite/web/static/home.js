// Home: hero, real counts from the demo movie and the engine, and cards to the pages.
import { app, isStatic, route } from './core.js';
import { getInfo, legend } from './data.js';

route('home', async () => {
  const info = await getInfo();
  const [T, H, W] = info.demo.shape;
  const types = [...new Set(info.demo_motion_types)];
  app().innerHTML = `
  <section class="hero">
    <p class="kicker">Fluorescence microscopy · single-particle tracking</p>
    <h1 class="glow">Particle Tracking Suite</h1>
    <p class="lead">An extensible application for particle <b>detection</b>, <b>tracking</b>, motion <b>classification</b> and
      population <b>analysis</b> in fluorescence microscopy movies. Try the methods on a movie simulated by the suite's own
      synthetic-data generator, where the true path and motion type of every particle are known.</p>
    <a class="btn" href="#/track">Detect &amp; track the demo</a><a class="btn alt" href="#/classify">Classify motion</a><a class="btn alt" href="#/methods">Methods</a>
  </section>
  <div class="tiles">
    <div class="tile"><b>${T}</b><span>frames of ${H}×${W} px in the demo movie</span></div>
    <div class="tile"><b>${info.demo.n_particles}</b><span>simulated particles with known paths</span></div>
    <div class="tile"><b>${info.detectors.length}</b><span>detection methods</span></div>
    <div class="tile"><b>${info.trackers.length}</b><span>tracking methods</span></div>
    <div class="tile"><b>${info.classifiers.length}</b><span>classification methods</span></div>
  </div>
  <p class="mute">Simulated motion types in the demo: </p>${legend(types)}
  ${isStatic() ? `<div class="callout">This is the static showcase. Classical detection, linking, rule-based classification and
    the scores against the ground truth run in your browser (JavaScript ports tested against the Python code). The other
    methods were run on the demo by the Python code when this site was built. Running everything on your own files needs
    the local app (see About).</div>` : ''}
  <h2>Pages</h2>
  <div class="grid">
    <a class="card" href="#/track"><b>Track</b><span>Play the demo movie with detections, tracks and ground truth; change the detector and its parameters, the linking distance and memory, and see precision, recall and track completeness.</span></a>
    <a class="card" href="#/classify"><b>Classify</b><span>Motion type of every track by the rule-based classifier, DL-MSS, aTrack or HMM, compared with the simulated motion type; features, model parameters and MSD per track.</span></a>
    <a class="card" href="#/analysis"><b>Analysis</b><span>The desktop app's full pipeline with its default methods on the demo, and the AnalysisEngine report: summary, diffusion, motion states, data quality.</span></a>
    <a class="card" href="#/run"><b>Your data</b><span>Run the whole pipeline on your own TIFF / OME-TIFF / ND2 stack with any methods and parameters, and download the tracks.</span></a>
    <a class="card" href="#/methods"><b>Methods</b><span>What each detector, tracker and classifier does in this code, and what it falls back to without TensorFlow.</span></a>
    <a class="card" href="#/about"><b>About</b><span>Desktop app, web app, project structure and credits.</span></a>
  </div>`;
});
