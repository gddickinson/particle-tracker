# Advanced Particle Tracking Suite - Installation Guide

## Overview

This professional PyQt application implements cutting-edge particle detection, tracking, classification, and analysis methods for fluorescent microscopy based on the latest research findings from 2024-2025.

## Requirements

### Python Requirements (requirements.txt)

```txt
# Core GUI framework
PyQt5>=5.15.0

# Scientific computing stack
numpy>=1.21.0
scipy>=1.7.0
pandas>=1.3.0
matplotlib>=3.5.0
seaborn>=0.11.0

# Image processing
opencv-python>=4.5.0
scikit-image>=0.19.0
tifffile>=2021.11.2
nd2reader>=3.3.0

# Machine learning (optional but recommended)
tensorflow>=2.8.0
scikit-learn>=1.0.0

# System monitoring
psutil>=5.8.0

# Additional scientific libraries
statsmodels>=0.13.0
```

### System Requirements

- **Operating System**: Windows 10+, macOS 10.15+, or Linux (Ubuntu 20.04+)
- **Python**: 3.8 or higher
- **RAM**: Minimum 8GB, recommended 16GB+
- **Storage**: 2GB free space for installation + data storage
- **GPU**: CUDA-compatible GPU recommended for deep learning features

## Installation Instructions

### Option 1: Conda Environment (Recommended)

```bash
# Create new conda environment
conda create -n particle_tracking python=3.9
conda activate particle_tracking

# Install PyQt5 and core scientific packages
conda install -c conda-forge pyqt=5 numpy scipy pandas matplotlib seaborn
conda install -c conda-forge opencv scikit-image tifffile

# Install machine learning packages
conda install -c conda-forge tensorflow scikit-learn

# Install additional packages via pip
pip install nd2reader psutil statsmodels
```

### Option 2: Virtual Environment

```bash
# Create virtual environment
python -m venv particle_tracking_env

# Activate environment
# Windows:
particle_tracking_env\Scripts\activate
# macOS/Linux:
source particle_tracking_env/bin/activate

# Install requirements
pip install -r requirements.txt
```

### Option 3: Direct Installation

```bash
# Install all packages directly (not recommended for production)
pip install PyQt5 numpy scipy pandas matplotlib seaborn opencv-python scikit-image tifffile nd2reader tensorflow scikit-learn psutil statsmodels
```

## Post-Installation Setup

### 1. Verify Installation

```python
# Test script to verify installation
import sys
print(f"Python version: {sys.version}")

# Test core imports
try:
    import PyQt5
    print("✓ PyQt5 installed")
except ImportError:
    print("✗ PyQt5 not found")

try:
    import cv2
    print("✓ OpenCV installed")
except ImportError:
    print("✗ OpenCV not found")

try:
    import skimage
    print("✓ Scikit-image installed")
except ImportError:
    print("✗ Scikit-image not found")

try:
    import tensorflow as tf
    print(f"✓ TensorFlow {tf.__version__} installed")
except ImportError:
    print("✗ TensorFlow not found (optional)")

try:
    import sklearn
    print("✓ Scikit-learn installed")
except ImportError:
    print("✗ Scikit-learn not found (optional)")
```

### 2. GPU Setup (Optional)

For CUDA-enabled TensorFlow:

```bash
# Install CUDA-enabled TensorFlow
pip uninstall tensorflow
pip install tensorflow-gpu

# Or with conda:
conda install tensorflow-gpu
```

### 3. Bio-Formats Setup (Optional)

For advanced microscopy format support:

```bash
# Install additional bio-formats support
pip install python-bioformats
pip install javabridge

# Note: Requires Java Development Kit (JDK) to be installed
```

## Running the Application

### Basic Usage

```bash
# Navigate to application directory
cd /path/to/particle_tracking_suite

# Run the application
python particle_tracking_suite.py
```

### Command Line Options

```bash
# Run with debug logging
python particle_tracking_suite.py --debug

# Run with specific config file
python particle_tracking_suite.py --config custom_config.json

# Run in demo mode with sample data
python particle_tracking_suite.py --demo
```

## Sample Data

### Download Test Images

```bash
# Create sample data directory
mkdir sample_data
cd sample_data

# Download sample fluorescence microscopy data
# (Replace with actual download links)
wget https://example.com/sample_nd2_file.nd2
wget https://example.com/sample_tiff_sequence.tif
```

### Generate Synthetic Data

```python
# Script to generate synthetic particle tracking data
import numpy as np
import tifffile

def generate_synthetic_data():
    # Create synthetic particle movie
    frames = 100
    height, width = 512, 512
    n_particles = 20
    
    movie = np.zeros((frames, height, width), dtype=np.uint16)
    
    for frame in range(frames):
        for particle in range(n_particles):
            # Random walk simulation
            x = int(width/2 + 50*np.sin(0.1*frame + particle))
            y = int(height/2 + 50*np.cos(0.1*frame + particle))
            
            # Add Gaussian particle
            if 10 < x < width-10 and 10 < y < height-10:
                xx, yy = np.meshgrid(range(x-5, x+6), range(y-5, y+6))
                particle_signal = 1000 * np.exp(-((xx-x)**2 + (yy-y)**2)/4)
                movie[frame, y-5:y+6, x-5:x+6] += particle_signal.astype(np.uint16)
        
        # Add noise
        movie[frame] += np.random.normal(100, 20, (height, width)).astype(np.uint16)
    
    # Save as TIFF
    tifffile.imwrite('synthetic_particles.tif', movie)
    print("Synthetic data saved as 'synthetic_particles.tif'")

if __name__ == "__main__":
    generate_synthetic_data()
```

## Configuration

### Application Settings

Create `config.json` for custom settings:

```json
{
    "default_parameters": {
        "detection": {
            "method": "deepsinse",
            "min_mass": 100,
            "threshold": 0.5,
            "sigma": 1.0
        },
        "tracking": {
            "method": "deep_spt",
            "max_displacement": 10.0,
            "memory": 3
        },
        "classification": {
            "method": "dl_mss"
        },
        "analysis": {
            "time_resolution": 1.0,
            "pixel_size": 0.1
        }
    },
    "performance": {
        "use_gpu": true,
        "max_threads": 4,
        "memory_limit_gb": 8
    }
}
```

### Logging Configuration

Create `logging.conf`:

```ini
[loggers]
keys=root

[handlers]
keys=consoleHandler,fileHandler

[formatters]
keys=simpleFormatter

[logger_root]
level=INFO
handlers=consoleHandler,fileHandler

[handler_consoleHandler]
class=StreamHandler
level=INFO
formatter=simpleFormatter
args=(sys.stdout,)

[handler_fileHandler]
class=FileHandler
level=DEBUG
formatter=simpleFormatter
args=('particle_tracking.log',)

[formatter_simpleFormatter]
format=%(asctime)s - %(name)s - %(levelname)s - %(message)s
```

## Troubleshooting

### Common Issues

1. **PyQt5 Import Error**
   ```bash
   # Linux: Install system packages
   sudo apt-get install python3-pyqt5
   
   # macOS: Use conda
   conda install -c conda-forge pyqt
   ```

2. **OpenCV Import Error**
   ```bash
   # Try alternative installation
   pip uninstall opencv-python
   pip install opencv-python-headless
   ```

3. **TensorFlow GPU Issues**
   ```bash
   # Check CUDA installation
   nvidia-smi
   
   # Install compatible CUDA/cuDNN versions
   conda install cudatoolkit=11.2 cudnn=8.1
   ```

4. **Memory Issues**
   - Reduce image size or number of frames
   - Increase system virtual memory
   - Use 64-bit Python installation

5. **Performance Issues**
   - Enable GPU acceleration in settings
   - Reduce detection parameters for faster processing
   - Process smaller image regions

### Debug Mode

Run with verbose logging:

```bash
python particle_tracking_suite.py --verbose
```

Check log files:
- `particle_tracking.log` - Application logs
- `error.log` - Error logs

### Getting Help

1. **Documentation**: Check built-in help system
2. **Console**: Use interactive Python console in application
3. **Logs**: Review application logs for detailed error information
4. **Community**: Join the scientific Python community forums

## Performance Optimization

### Hardware Recommendations

- **CPU**: Multi-core processor (Intel i7/AMD Ryzen 7+)
- **RAM**: 16GB+ for large datasets
- **GPU**: NVIDIA GTX 1660+ for ML acceleration
- **Storage**: SSD for faster I/O

### Software Optimization

1. **Use GPU acceleration** when available
2. **Process in batches** for large datasets
3. **Optimize parameters** for your specific data
4. **Use appropriate image formats** (TIFF/OME-TIFF preferred)

## License and Citations

### Software License
This software is released under the MIT License.

### Scientific Citations
When using this software, please cite the relevant papers for the implemented methods:

- **DeepSinse**: [Bioinformatics paper citation]
- **DeepSPT**: [Nature Methods paper citation] 
- **DL-MSS**: [Scientific Reports paper citation]
- **aTrack**: [eLife paper citation]

### Acknowledgments
This software implements methods from cutting-edge research in single-particle tracking and fluorescence microscopy analysis.
