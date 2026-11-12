// Methods (what each method does in this code, with its fallbacks) and About.
import { app, esc, isStatic, route } from './core.js';
import { getInfo } from './data.js';

const yes = (ok, txt) => `<span class="${ok ? 'ok' : 'no'}">${ok ? '✓' : '✗'} ${esc(txt)}</span>`;

route('methods', async () => {
  const info = await getInfo();
  const o = info.optional;
  app().innerHTML = `
  <h1>Methods</h1>
  <p class="lead">What each method does in this repository's code (ptsuite/ and advanced_algorithms.py). The research
    methods are named after published work; where they need TensorFlow, the code falls back to simpler implementations,
    and those fallbacks are what runs ${isStatic() ? 'on this site' : 'here'} when TensorFlow is not installed.</p>
  <div class="panel"><h3>Optional packages ${isStatic() ? 'when this site was built' : 'on this computer'}</h3>
    <p>${yes(o.tensorflow, 'TensorFlow')} · ${yes(o.sklearn, 'scikit-learn')} · ${yes(o.tifffile, 'tifffile')} ·
      ${yes(o.nd2reader, 'nd2reader')} · ${yes(o.advanced_algorithms, 'advanced_algorithms')}</p></div>
  <h2>Detection</h2><div class="grid wide">
    <div class="card"><b>classical</b> <span class="badge js">also in your browser</span><span>Gaussian smoothing (sigma), local maxima at
      least 3 px apart and 3 px from the border above <i>threshold</i> × the maximum of the smoothed image
      (scikit-image <code>peak_local_max</code>), kept if the 11×11 window sum (“mass”) is at least <i>min mass</i>.
      Positions are whole pixels.</span></div>
    <div class="card"><b>ppi</b> (particle probability image)<span>Average of a 3×3 centre-surround filter and a 3×3 horizontal
      Sobel-type filter, negative values set to zero, peaks at least 5 px apart above the image's 95th percentile. No
      parameters; confidence is the PPI value relative to its maximum. On low-background movies such as the demo it
      reports many noise peaks.</span></div>
    <div class="card"><b>deepsinse</b><span>With TensorFlow: a small CNN (Conv2D 32 → Dense 64 → softmax) classifies 11×11 ROIs as
      particle or noise; it is trained once, for 10 epochs, on the first frame. Without TensorFlow (or if training fails) it skips training and, for every frame: candidate
      peaks above <i>peak threshold</i> × max of the smoothed image, each ROI scored from SNR, peak-to-background,
      centrality and radial symmetry (weights 0.35/0.25/0.2/0.2), kept above the <i>score threshold</i> and <i>min mass</i>,
      and localised to sub-pixel precision by a 2D Gaussian fit.</span></div>
  </div>
  <h2>Tracking</h2><div class="grid wide">
    <div class="card"><b>classical</b> <span class="badge js">also in your browser</span><span>Frame-to-frame greedy assignment, lowest cost
      first: cost = distance × (1 + 0.1 × relative intensity change), only within <i>max displacement</i>. A track not seen
      for more than <i>memory</i> frames is closed; tracks of at least 2 points are kept.</span></div>
    <div class="card"><b>deep_spt</b><span>Currently the classical linker (the code notes it as a placeholder).</span></div>
    <div class="card"><b>spinn</b><span>Classical linking, then, with TensorFlow, a physics-informed network trained on simulated
      trajectories estimates diffusion coefficient, drift, anomalous exponent and motion class per track. Without TensorFlow
      training fails and the classical tracks are returned.</span></div>
  </div>
  <h2>Classification</h2><div class="grid wide">
    <div class="card"><b>classical</b> <span class="badge js">also in your browser</span><span>For tracks of at least 10 points: MSD
      slope (log–log fit over lags 1–14), straightness, velocity autocorrelation, asphericity and displacement variability,
      then rules: <i>directed</i> (slope &gt; 1.2 and straightness &gt; 0.6, or autocorrelation &gt; 0.3 and straightness
      &gt; 0.4), <i>anomalous</i> subdiffusion (slope &lt; 0.6 while the MSD keeps rising: slope over lags 7–14 above 0.15
      and at most 0.3 below the slope over lags 1–4), <i>confined</i> (Saxton/Simson confinement level &gt; 3.16, an MSD
      plateau — late-lag slope &lt; 0.4 and more than 0.4 below the early-lag slope — or an MSD slope &lt; 0.3), <i>anomalous</i> superdiffusion (slope &gt; 1.4 with straightness &lt; 0.4),
      <i>brownian</i> otherwise (or <i>mixed</i> for very variable steps).</span></div>
    <div class="card"><b>dl_mss</b><span>With TensorFlow: a neural network splits each track into tracklets and a moment
      scaling spectrum slope (SMSS) per tracklet gives <i>immobile</i> / <i>confined</i> / <i>brownian</i> /
      <i>directed</i>. Without TensorFlow: the classical moment scaling spectrum of the whole track (moments 0–6, lags up
      to a third of the track; Ferrari et al. 2001, Ewers et al. 2005): SMSS &lt; 0.25 <i>confined</i>, 0.25–0.75
      <i>brownian</i>, &gt; 0.75 <i>directed</i> (theory: 0, 0.5, 1), and D from the MSD over lags 1–4.</span></div>
    <div class="card"><b>atrack</b><span>Maximum-likelihood fits of Brownian, directed and confined models with localisation error
      0.03 px, chosen by AIC; confidence is the Akaike weight (reduced when the two best models are within 2 AIC).</span></div>
    <div class="card"><b>hmm</b><span>Currently the rule-based classifier (the code notes it as a placeholder).</span></div>
  </div>
  <h2>Analysis</h2><p>AnalysisEngine summarises the classified tracks: track counts and lengths, intensities, diffusion
    coefficients (D = mean step² / 4 per frame, converted to µm²/s with the pixel size and frame interval), MSD slopes, motion-state counts and confidences, physics parameters
    from SPINN/aTrack, data-quality bins and spatial extent.</p>`;
});

route('about', async () => {
  app().innerHTML = `
  <h1>About</h1>
  <p class="lead">The Particle Tracking Suite is an extensible application implementing particle detection, tracking,
    classification and analysis methods for fluorescence microscopy: a PyQt5 desktop app, a plugin system, integration
    tools (ImageJ/TrackMate, napari, MATLAB, trackpy) and a testing and benchmarking framework.</p>
  <h2>This web interface</h2>
  <p>The web app imports the same Qt-free engine as the desktop app (<code>ptsuite/</code>). The demo movie is simulated
    by the suite's <code>SyntheticDataGenerator</code> with a fixed seed, so every particle's path and motion type are known.
    On the static site, classical detection, classical linking, the rule-based classifier and the ground-truth scores run in
    your browser as JavaScript ports that a node test checks against the Python output on the same movie; the other methods
    were run by the Python code when the site was built.</p>
  <h2>Run it</h2>
  <div class="two"><div class="panel"><h3>Desktop app</h3><pre>pip install numpy scipy pandas scikit-image opencv-python \\
  scikit-learn matplotlib seaborn tifffile PyQt5
python particle_tracking_suite.py</pre><p class="hint">TensorFlow (optional) enables the CNN/PINN variants;
  nd2reader (optional) reads .nd2 files.</p></div>
  <div class="panel"><h3>Web app</h3><pre>pip install -r requirements-web.txt
python run_web.py        # http://127.0.0.1:8121</pre><p class="hint">Runs everything in Python, including your own
  TIFF / OME-TIFF / ND2 stacks (page “Your data”).</p></div></div>
  <h2>Credits</h2>
  <p>Copyright George Dickinson, MIT licence; the source modules name Claude (Anthropic) as author. The research methods follow DeepSinse (Danial et al.,
    Bioinformatics 2021), SPINN (Zhang et al., PNAS 2025), DL-MSS (Arts et al., Sci. Rep. 2019) and aTrack (Simon et al.,
    eLife 2024), as cited in <code>advanced_algorithms.py</code>.</p>
  <p><a href="https://github.com/gddickinson/particle-tracker">Source on GitHub</a></p>`;
});
