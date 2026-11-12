# Particle Tracking Suite

## 🎯 Project Summary

The **Particle Tracking Suite** is an extensible application implementing cutting-edge particle detection, tracking, classification, and analysis methods for fluorescence microscopy. Built with modern software engineering practices, it provides a comprehensive solution for single-particle tracking research.

## 🔬 Scientific Foundation

This suite implements the latest research developments from 2024-2025:

### Detection Methods
- **DeepSinse**: CNN-based detection (the published method reports 94% F1 at low SNR\*)
- **PPI (Particle Probability Image)**: Haar-like feature enhancement for challenging conditions  
- **Classical**: Gaussian smoothing and local-maximum detection (scikit-image `peak_local_max`)

### Tracking Algorithms
- **DeepSPT**: Deep learning framework for automated temporal analysis (95% accuracy reported for the published method\*; the `deep_spt` option here currently runs the classical linker)
- **SPINN**: Physics-informed neural networks using stochastic differential equations
- **Classical linking**: greedy nearest-neighbour assignment with gap memory (IMM filters are not implemented)

### Classification Techniques
- **DL-MSS**: Deep Learning + Moment Scaling Spectrum analysis
- **aTrack**: Probabilistic Bayesian classification (88-95% accuracy reported for the published method\*)
- **HMMs**: the `hmm` option is currently a placeholder that uses the rule-based classifier

\* Performance figures in this section are those reported in the cited papers for the original methods
(DeepSinse and aTrack are cited in `advanced_algorithms.py`; DeepSPT is not cited in the code). They were **not measured on this code**, whose implementations
differ from the published ones and fall back to simpler methods without TensorFlow (see the web interface's
Methods page). The benchmark suite (`testing_benchmarks.py`) and the web interface's ground-truth scores measure
this code on simulated data.

### Motion Types Detected
- **Brownian Motion**: Normal diffusion
- **Directed Motion**: Ballistic and super-diffusive behavior
- **Confined Motion**: Caging and corralled diffusion
- **Anomalous Motion**: Fractional Brownian motion and subdiffusion
- **Mixed Modes**: Complex multi-state behaviors

## 🏗️ Architecture Overview

```
Advanced Particle Tracking Suite
├── Core Application (PyQt5 GUI)
│   ├── Detection Engine
│   ├── Tracking Engine  
│   ├── Classification Engine
│   └── Analysis Engine
├── Advanced Algorithms
│   ├── DeepSinse Detector
│   ├── SPINN Tracker
│   ├── DL-MSS Classifier
│   └── Advanced HMM
├── Plugin System
│   ├── Plugin Manager
│   ├── Base Classes
│   └── Plugin Registry
├── Integration Layer
│   ├── ImageJ/FIJI Interface
│   ├── napari Integration
│   ├── MATLAB Compatibility
│   └── Cloud Storage Support
├── Testing Framework
│   ├── Unit Tests
│   ├── Benchmarks
│   └── Validation Tools
└── Deployment Tools
    ├── Docker Containers
    ├── CI/CD Pipelines
    └── Documentation System
```

## 📁 Project Structure

```
particle-tracker/
├── particle_tracking_suite.py   # PyQt5 desktop application (re-exports the engine below)
├── ptsuite/                     # Qt-free engine: detection, tracking, classification, analysis,
│   │                            #   image_io, pipeline, synthetic data, metrics, optional deps
│   └── web/                     # web interface (FastAPI app + static front end)
├── advanced_algorithms.py       # DeepSinse, SPINN, DL-MSS, aTrack implementations
├── plugin_architecture.py       # plugin system
├── integration_tools.py         # ImageJ/TrackMate, napari, MATLAB, trackpy, cloud/HPC helpers
├── testing_benchmarks.py        # unit tests and benchmark suite
├── deployment_packaging.py      # generates docs, Dockerfiles, setup.py/pyproject.toml and CI configs
├── tests/                       # pytest suite (engine regressions, web interface, JS-port fixture)
├── scripts/                     # static-site build, screenshots, demo/fixture generators
├── run_web.py                   # starts the web app (http://127.0.0.1:8121)
└── docs/                        # requirements/installation and API usage notes, screenshots
```

Dockerfiles, `setup.py`, `pyproject.toml`, `CHANGELOG.md` and the CI workflows are not stored in the
repository: `python deployment_packaging.py --action all` generates them.

## 🌐 Web Interface

A browser front end to the same engine, plus a static showcase on GitHub Pages
(https://gddickinson.github.io/particle-tracker/).

```bash
pip install -r requirements-web.txt
python run_web.py            # http://127.0.0.1:8121 (local only)
```

- **Track**: a demo movie simulated by the suite's own `SyntheticDataGenerator` (seed 40, 40 frames,
  160×160 px, 10 particles of four motion types) with detections, tracks and ground truth; switch detector
  (classical, PPI, DeepSinse) and linking parameters and see precision/recall and track completeness
  (`PerformanceMetrics`).
- **Classify**: each track's motion type by the rule-based classifier, DL-MSS, aTrack or HMM, against the
  simulated motion type, with features/model parameters and MSD.
- **Analysis**: the desktop app's default pipeline on the demo and the AnalysisEngine report.
- **Your data** (local app): the full pipeline on your own TIFF / OME-TIFF / ND2 stack, CSV export.
- **Methods / About**: what each method does in this code and its fallbacks without TensorFlow.

On the static site, classical detection, classical linking, the rule-based classifier and the scores run
in the browser as JavaScript ports (`ptsuite/web/static/*_engine.js`), checked by a node test against the
Python output on the demo movie (`tests/fixtures/engine_cases.json`); the other methods were run by the
Python code when the site was built. Positions are in pixels; diffusion coefficients, speeds and lengths are in
µm and s using the pixel size and frame interval (read from OME-TIFF / ImageJ / ND2 metadata when present).

| Home | Track |
|---|---|
| ![Home](docs/img/home.png) | ![Track](docs/img/track.png) |
| **Classify** | **Analysis** |
| ![Classify](docs/img/classify.png) | ![Analysis](docs/img/analysis.png) |

Build the static site with `python scripts/build_static.py --out site`; `.github/workflows/pages.yml`
publishes it on every push to `main`.

## 🚀 Quick Start Guide

### 1. Installation Options

#### Option A: Conda Environment (Recommended)
```bash
# Create environment
conda create -n particle_tracking python=3.9
conda activate particle_tracking

# Install core packages
conda install -c conda-forge pyqt=5 numpy scipy pandas matplotlib seaborn
conda install -c conda-forge opencv scikit-image tifffile

# Install ML packages
conda install -c conda-forge tensorflow scikit-learn

# Install additional packages
pip install nd2reader psutil statsmodels
```

#### Option B: Docker (Easy Deployment)
```bash
# Pull pre-built image
docker pull particle-tracking-suite:latest

# Or build locally
docker build -f Dockerfile.full -t particle-tracking-suite .

# Run with GUI forwarding (Linux/Mac)
docker run -it --rm \
  -e DISPLAY=$DISPLAY \
  -v /tmp/.X11-unix:/tmp/.X11-unix \
  -v $(pwd)/data:/app/data \
  particle-tracking-suite
```

#### Option C: Direct Installation
```bash
# Clone repository
git clone https://github.com/gddickinson/particle-tracker.git
cd particle-tracker

# Install in development mode
pip install -e .
```

### 2. Verify Installation

```python
# Test core imports
import numpy as np
from particle_tracking_suite import ParticleDetector, ParticleTracker, TrajectoryClassifier
from advanced_algorithms import DeepSinseDetector, SPINNTracker, DLMSSClassifier

print("✅ Installation successful!")
```

### 3. Launch the Application

```bash
# GUI Application
python particle_tracking_suite.py

# Or with module syntax
python -m particle_tracking_suite

# With specific configuration
python particle_tracking_suite.py --config custom_config.json
```

## 💡 Usage Examples

### Basic Analysis Pipeline

```python
from particle_tracking_suite import ParticleDetector, ParticleTracker, TrajectoryClassifier, AnalysisEngine
from particle_tracking_suite import ImageLoader

# 1. Load your microscopy data
images, metadata = ImageLoader.load_image_sequence('your_data.tif')
print(f"Loaded {len(images)} frames of size {images.shape[1:3]}")

# 2. Configure analysis pipeline
detector = ParticleDetector()
detector.method = 'deepsinse'  # or 'ppi', 'classical'
detector.detection_params.update({
    'threshold': 0.5,
    'min_mass': 100,
    'sigma': 1.0
})

tracker = ParticleTracker()
tracker.method = 'deep_spt'  # or 'imm', 'classical'
tracker.tracking_params.update({
    'max_displacement': 10.0,
    'memory': 3
})

classifier = TrajectoryClassifier()
classifier.method = 'dl_mss'  # or 'atrack', 'hmm'

# 3. Run analysis
print("Detecting particles...")
all_particles = []
for i, image in enumerate(images):
    particles = detector.detect_particles(image)
    for p in particles:
        p['frame'] = i
    all_particles.append(particles)

print("Tracking particles...")
trajectories = tracker.track_particles(all_particles)

print("Classifying motion...")
classified_trajectories = classifier.classify_trajectories(trajectories)

print("Analyzing results...")
analyzer = AnalysisEngine()
results = analyzer.analyze_trajectories(classified_trajectories)

# 4. Display results
print(f"\nResults Summary:")
print(f"Total trajectories: {len(classified_trajectories)}")
print(f"Motion types: {results['motion_states']['motion_counts']}")
print(f"Mean track length: {results['summary']['mean_track_length']:.1f} frames")
```

### Advanced Algorithm Usage

```python
from advanced_algorithms import DeepSinseDetector, DLMSSClassifier, ATrackClassifier

# Use cutting-edge DeepSinse detection
detector = DeepSinseDetector(roi_size=11)

# Train on your data (optional)
if not detector.is_trained:
    history = detector.train(images[:10], epochs=20)
    print(f"Training completed with final loss: {history['loss'][-1]:.4f}")

# Detect with high accuracy
particles = detector.detect_particles(images[0], threshold=0.7)
print(f"DeepSinse detected {len(particles)} particles")

# Advanced classification
dl_mss = DLMSSClassifier()
atrack = ATrackClassifier()

# Compare classification methods
dl_results = dl_mss.classify_trajectories(trajectories.copy())
atrack_results = []
for traj in trajectories:
    result = atrack.classify_trajectory(traj)
    traj.update(result)
    atrack_results.append(traj)

print("Classification comparison:")
print("DL-MSS motion types:", [t['motion_type'] for t in dl_results])
print("aTrack motion types:", [t['motion_type'] for t in atrack_results])
```

### Plugin Development

```python
from plugin_architecture import DetectorPlugin, PluginMetadata

class MyCustomDetector(DetectorPlugin):
    def get_metadata(self):
        return PluginMetadata(
            name="my_detector",
            version="1.0.0",
            author="Your Name",
            description="My custom detection algorithm",
            category="detector",
            parameters={
                "sensitivity": {
                    "type": "float",
                    "default": 0.8,
                    "range": [0.1, 1.0],
                    "description": "Detection sensitivity"
                }
            }
        )
    
    def initialize(self):
        self.sensitivity = self.config.get('sensitivity', 0.8)
        self.initialized = True
        return True
    
    def detect_particles(self, image, **kwargs):
        # Your custom algorithm here
        particles = []
        # ... detection logic ...
        return particles
    
    def cleanup(self):
        pass

# Register and use your plugin
from plugin_architecture import PluginRegistry

PluginRegistry.initialize()
manager = PluginRegistry.get_manager()
custom_detector = manager.create_plugin_instance('detector', 'my_detector')
```

## 🔧 Configuration and Customization

### Parameter Configuration

```python
# Create custom configuration
config = {
    'detection': {
        'method': 'deepsinse',
        'threshold': 0.6,
        'min_mass': 150,
        'sigma': 1.2
    },
    'tracking': {
        'method': 'deep_spt',
        'max_displacement': 15.0,
        'memory': 5,
        'adaptive': True
    },
    'classification': {
        'method': 'dl_mss',
        'min_track_length': 10
    },
    'analysis': {
        'time_resolution': 0.1,  # seconds
        'pixel_size': 0.065      # microns
    }
}

# Save configuration
import json
with open('my_config.json', 'w') as f:
    json.dump(config, f, indent=2)
```

### GUI Customization

The PyQt5 interface can be customized:

```python
from particle_tracking_suite import MainWindow
from PyQt5.QtWidgets import QApplication

app = QApplication([])
window = MainWindow()

# Customize appearance
window.setStyleSheet("""
    QMainWindow {
        background-color: #f0f0f0;
    }
    QPushButton {
        background-color: #007acc;
        color: white;
        border-radius: 5px;
        padding: 5px;
    }
""")

window.show()
app.exec_()
```

## 📊 Performance and Benchmarking

### Run Benchmarks

```python
from testing_benchmarks import BenchmarkSuite

# Run comprehensive benchmarks
benchmark = BenchmarkSuite(output_dir="benchmark_results")
results = benchmark.run_full_benchmark()

# View results
print("Detection Performance:")
for method, metrics in results['detection'].items():
    print(f"  {method}: F1={metrics['mean_f1']:.3f}, Time={metrics['mean_processing_time']:.3f}s")

print("\nTracking Performance:")
for method, metrics in results['tracking'].items():
    print(f"  {method}: Accuracy={metrics['accuracy']:.3f}, Time={metrics['processing_time']:.3f}s")
```

### Performance Optimization Tips

1. **GPU Acceleration**: Enable for deep learning methods
2. **Memory Management**: Process large datasets in chunks
3. **Parameter Tuning**: Optimize on subsets before full analysis
4. **Parallel Processing**: Use multi-threading for CPU algorithms

## 🔗 Integration with External Tools

### ImageJ/FIJI Integration

```python
from integration_tools import ImageJInterface

# Export to TrackMate format
imagej = ImageJInterface()
trackmate_file = imagej.export_to_trackmate(trajectories, 'results.xml')
print(f"Exported to TrackMate: {trackmate_file}")

# Generate ImageJ macro
macro = imagej._get_trackmate_macro_template()
# Run analysis in ImageJ
```

### napari Visualization

```python
from integration_tools import NapariInterface

if HAS_NAPARI:
    napari_interface = NapariInterface()
    viewer = napari_interface.view_results(images, trajectories)
    # Interactive visualization opens
```

### MATLAB Compatibility

```python
from integration_tools import MATLABInterface

matlab = MATLABInterface()
matlab_file = matlab.export_to_matlab(trajectories, 'results.mat')

# Generate analysis script
script = matlab.generate_matlab_analysis_script(matlab_file)
with open('analyze_in_matlab.m', 'w') as f:
    f.write(script)
```

### Cloud Computing

```python
from integration_tools import CloudStorageInterface, HPCInterface

# Upload to cloud storage
cloud = CloudStorageInterface()
cloud.upload_to_s3('results.pkl', 'my-bucket', 'analysis/results.pkl')

# Generate HPC job script
hpc = HPCInterface()
script = hpc.generate_job_script('slurm', 'particle_analysis', [
    'python particle_tracking_suite.py --input $DATA_DIR --output $RESULTS_DIR'
])
```

## 🧪 Testing and Validation

### Run Test Suite

```bash
# Full test suite (engine regressions, the unittest suite in testing_benchmarks.py, web interface)
python -m pytest tests -q

# Specific tests
python -m pytest tests/test_tracking.py -v

# JavaScript ports of detection/linking/classification against the Python output
node ptsuite/web/static/engines.test.mjs
```

### Generate Synthetic Data for Testing

```python
from testing_benchmarks import SyntheticDataGenerator

generator = SyntheticDataGenerator(image_size=(512, 512))
movie, ground_truth = generator.generate_particle_movie(
    n_frames=100,
    n_particles=25,
    motion_types={'brownian': 0.4, 'directed': 0.3, 'confined': 0.3}
)

print(f"Generated movie: {movie.shape}")
print(f"Ground truth trajectories: {len(ground_truth)}")
```

## 📚 Documentation and Support

### Complete Documentation

- **User Guide**: `docs/user_guide.md` - Complete usage instructions
- **Developer Guide**: `docs/developer_guide.md` - Architecture and development
- **API Reference**: `docs/api/` - Detailed API documentation
- **Examples**: `examples/` - Complete usage examples
- **Tutorials**: Step-by-step learning materials

### Getting Help

1. **Documentation**: Start with the user guide and API reference
2. **Examples**: Check the examples directory for similar use cases
3. **Issues**: Report bugs and request features on GitHub

### Contributing

We welcome contributions! See the developer guide for:

- Development environment setup
- Code style and testing requirements
- Plugin development guidelines
- Performance optimization tips

## 🚀 Deployment Options

### Development Mode

```bash
git clone https://github.com/gddickinson/particle-tracker.git
cd particle-tracker
pip install -e .
```

### Production Installation

```bash
pip install advanced-particle-tracking-suite
```

### Docker Deployment

```bash
# Minimal version
docker run particle-tracking-suite:minimal

# Full version with GUI
docker run -it --rm \
  -e DISPLAY=$DISPLAY \
  -v /tmp/.X11-unix:/tmp/.X11-unix \
  particle-tracking-suite:full

# GPU version
docker run --gpus all particle-tracking-suite:gpu
```

### Cloud Deployment

- **AWS**: Use EC2 instances with GPU support
- **Google Cloud**: Compute Engine with CUDA
- **Azure**: Virtual Machines with ML extensions
- **HPC Clusters**: SLURM, PBS, SGE job submission

## 🎯 Goals

### 🔬 **Scientific Rigor**
- Implements latest research from 2024-2025
- Extensive validation and benchmarking
- Statistical significance testing
- Reproducible analysis workflows

### 💻 **Professional Software**
- Modern PyQt5 interface with real-time visualization
- Modular architecture for easy extension
- Comprehensive error handling and logging
- Interactive Python console for advanced users

### 🔧 **Extensible Design**
- Plugin system for custom algorithms
- Integration with popular tools (ImageJ, napari, MATLAB)
- Support for multiple file formats
- Cloud computing and HPC cluster support

### ⚡ **High Performance**
- GPU acceleration for deep learning
- Multi-threading for CPU algorithms
- Memory-efficient processing for large datasets
- Optimized algorithms with benchmarking

