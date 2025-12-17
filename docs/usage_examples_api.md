# Advanced Particle Tracking Suite - Usage Guide and API

## Quick Start Tutorial

### 1. Basic Workflow

```python
# Launch the application
python particle_tracking_suite.py

# 1. Load your microscopy images
# 2. Configure detection/tracking parameters
# 3. Start analysis
# 4. Visualize and export results
```

### 2. Programmatic Usage

```python
from particle_tracking_suite import (
    ParticleDetector, ParticleTracker, 
    TrajectoryClassifier, AnalysisEngine,
    ImageLoader
)

# Load images
images, metadata = ImageLoader.load_image_sequence('sample_data.tif')

# Initialize components
detector = ParticleDetector()
tracker = ParticleTracker()
classifier = TrajectoryClassifier()
analyzer = AnalysisEngine()

# Configure methods
detector.method = 'deepsinse'  # or 'ppi', 'classical'
tracker.method = 'deep_spt'    # or 'imm', 'classical'
classifier.method = 'dl_mss'   # or 'atrack', 'hmm'

# Process images
all_particles = []
for i, image in enumerate(images):
    particles = detector.detect_particles(image)
    for p in particles:
        p['frame'] = i
    all_particles.append(particles)

# Track particles
trajectories = tracker.track_particles(all_particles)

# Classify motion
classified_trajectories = classifier.classify_trajectories(trajectories)

# Analyze results
analysis_results = analyzer.analyze_trajectories(classified_trajectories)

print(f"Found {len(classified_trajectories)} trajectories")
print(f"Motion types: {analysis_results['motion_states']['motion_counts']}")
```

## API Reference

### ParticleDetector Class

```python
class ParticleDetector:
    """Advanced particle detection using cutting-edge methods"""
    
    def __init__(self):
        self.method = 'deepsinse'  # Detection method
        self.detection_params = {
            'min_mass': 100,      # Minimum particle mass
            'threshold': 0.5,     # Detection threshold
            'sigma': 1.0,         # Gaussian sigma for filtering
            'use_gpu': False      # GPU acceleration
        }
    
    def detect_particles(self, image: np.ndarray, **kwargs) -> List[Dict]:
        """
        Detect particles in a single image frame
        
        Parameters:
        -----------
        image : np.ndarray
            2D grayscale image
        **kwargs : dict
            Additional detection parameters
            
        Returns:
        --------
        List[Dict] : List of detected particles
            Each particle is a dict with keys:
            - x, y: position coordinates
            - intensity: peak intensity
            - mass: integrated intensity
            - confidence: detection confidence [0-1]
        """
```

### ParticleTracker Class

```python
class ParticleTracker:
    """Advanced particle tracking using modern algorithms"""
    
    def __init__(self):
        self.method = 'deep_spt'  # Tracking method
        self.tracking_params = {
            'max_displacement': 10.0,  # Maximum displacement per frame
            'memory': 3,               # Frames to remember lost particles
            'adaptive': True           # Adaptive tracking parameters
        }
    
    def track_particles(self, particle_frames: List[List[Dict]]) -> List[Dict]:
        """
        Track particles across multiple frames
        
        Parameters:
        -----------
        particle_frames : List[List[Dict]]
            List of particle lists for each frame
            
        Returns:
        --------
        List[Dict] : List of trajectories
            Each trajectory contains:
            - track_id: unique identifier
            - x, y: position arrays
            - frames: frame numbers
            - intensities: intensity values
            - length: number of points
        """
```

### TrajectoryClassifier Class

```python
class TrajectoryClassifier:
    """Advanced trajectory classification using modern techniques"""
    
    def __init__(self):
        self.method = 'dl_mss'  # Classification method
        
    def classify_trajectories(self, trajectories: List[Dict]) -> List[Dict]:
        """
        Classify trajectory motion types
        
        Parameters:
        -----------
        trajectories : List[Dict]
            List of particle trajectories
            
        Returns:
        --------
        List[Dict] : Classified trajectories
            Each trajectory enhanced with:
            - motion_type: 'brownian', 'directed', 'confined', 'anomalous', 'mixed'
            - classification_confidence: confidence score [0-1]
            - features: extracted trajectory features
        """
    
    def _extract_trajectory_features(self, trajectory: Dict) -> Dict:
        """
        Extract comprehensive trajectory features
        
        Features include:
        - msd_slope: Mean squared displacement slope
        - displacement_mean/std: Displacement statistics
        - velocity_mean/std: Velocity statistics
        - confinement_ratio: End-to-end distance / path length
        - gyration_radius: Root mean square distance from centroid
        - straightness: Measure of trajectory linearity
        - angle_variance: Variance in turning angles
        """
```

### AnalysisEngine Class

```python
class AnalysisEngine:
    """Comprehensive analysis and quantification engine"""
    
    def __init__(self):
        self.analysis_params = {
            'time_resolution': 1.0,  # Time between frames (seconds)
            'pixel_size': 0.1,       # Pixel size (microns)
            'bootstrap_samples': 1000 # Bootstrap samples for statistics
        }
    
    def analyze_trajectories(self, trajectories: List[Dict]) -> Dict:
        """
        Perform comprehensive trajectory analysis
        
        Returns:
        --------
        Dict : Analysis results containing:
            - summary: Basic statistics
            - diffusion: Diffusion analysis
            - motion_states: Motion type populations
            - population: Population dynamics
            - spatial: Spatial distribution analysis
        """
```

## Advanced Usage Examples

### 1. Custom Parameter Optimization

```python
def optimize_detection_parameters(images, ground_truth_particles):
    """Optimize detection parameters using ground truth"""
    
    detector = ParticleDetector()
    best_params = None
    best_score = 0
    
    # Parameter grid search
    param_grid = {
        'threshold': [0.3, 0.5, 0.7],
        'sigma': [0.5, 1.0, 1.5],
        'min_mass': [50, 100, 200]
    }
    
    for threshold in param_grid['threshold']:
        for sigma in param_grid['sigma']:
            for min_mass in param_grid['min_mass']:
                
                # Update parameters
                detector.detection_params.update({
                    'threshold': threshold,
                    'sigma': sigma,
                    'min_mass': min_mass
                })
                
                # Test detection
                detected = detector.detect_particles(images[0])
                score = calculate_detection_score(detected, ground_truth_particles)
                
                if score > best_score:
                    best_score = score
                    best_params = {
                        'threshold': threshold,
                        'sigma': sigma,
                        'min_mass': min_mass
                    }
    
    return best_params, best_score

def calculate_detection_score(detected, ground_truth):
    """Calculate F1 score for detection performance"""
    # Implementation of precision/recall calculation
    # Return F1 score
    pass
```

### 2. Batch Processing Multiple Files

```python
def process_multiple_files(file_list, output_dir):
    """Process multiple microscopy files in batch"""
    
    # Initialize components
    detector = ParticleDetector()
    tracker = ParticleTracker()
    classifier = TrajectoryClassifier()
    analyzer = AnalysisEngine()
    
    results_summary = []
    
    for file_path in file_list:
        print(f"Processing {file_path}...")
        
        try:
            # Load images
            images, metadata = ImageLoader.load_image_sequence(file_path)
            
            # Full analysis pipeline
            all_particles = []
            for i, image in enumerate(images):
                particles = detector.detect_particles(image)
                for p in particles:
                    p['frame'] = i
                all_particles.append(particles)
            
            trajectories = tracker.track_particles(all_particles)
            classified_trajectories = classifier.classify_trajectories(trajectories)
            analysis = analyzer.analyze_trajectories(classified_trajectories)
            
            # Save results
            output_file = Path(output_dir) / f"{Path(file_path).stem}_results.pkl"
            with open(output_file, 'wb') as f:
                pickle.dump({
                    'trajectories': classified_trajectories,
                    'analysis': analysis,
                    'metadata': metadata,
                    'source_file': file_path
                }, f)
            
            # Add to summary
            summary = analysis['summary']
            summary['source_file'] = file_path
            results_summary.append(summary)
            
        except Exception as e:
            print(f"Error processing {file_path}: {e}")
            continue
    
    # Save batch summary
    summary_df = pd.DataFrame(results_summary)
    summary_df.to_csv(Path(output_dir) / 'batch_summary.csv', index=False)
    
    return summary_df
```

### 3. Custom Visualization Functions

```python
import matplotlib.pyplot as plt
import seaborn as sns

def plot_trajectory_analysis(trajectories, save_path=None):
    """Create comprehensive trajectory analysis plots"""
    
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    # Extract data
    track_lengths = [len(traj['x']) for traj in trajectories]
    motion_types = [traj.get('motion_type', 'unknown') for traj in trajectories]
    
    # Plot 1: Track length distribution
    axes[0, 0].hist(track_lengths, bins=30, alpha=0.7, edgecolor='black')
    axes[0, 0].set_xlabel('Track Length (frames)')
    axes[0, 0].set_ylabel('Frequency')
    axes[0, 0].set_title('Track Length Distribution')
    
    # Plot 2: Motion type pie chart
    motion_counts = pd.Series(motion_types).value_counts()
    axes[0, 1].pie(motion_counts.values, labels=motion_counts.index, autopct='%1.1f%%')
    axes[0, 1].set_title('Motion Type Distribution')
    
    # Plot 3: Trajectory overlay
    colors = {'brownian': 'blue', 'directed': 'red', 'confined': 'green', 
              'anomalous': 'orange', 'mixed': 'purple', 'unknown': 'gray'}
    for traj in trajectories[:50]:  # Limit for visibility
        color = colors.get(traj.get('motion_type', 'unknown'), 'gray')
        axes[0, 2].plot(traj['x'], traj['y'], color=color, alpha=0.6, linewidth=1)
    axes[0, 2].set_xlabel('X Position')
    axes[0, 2].set_ylabel('Y Position')
    axes[0, 2].set_title('Trajectory Overlay (50 tracks)')
    axes[0, 2].set_aspect('equal')
    
    # Plot 4: MSD analysis
    msd_slopes = []
    for traj in trajectories:
        if 'features' in traj and 'msd_slope' in traj['features']:
            msd_slopes.append(traj['features']['msd_slope'])
    
    if msd_slopes:
        axes[1, 0].hist(msd_slopes, bins=20, alpha=0.7, edgecolor='black')
        axes[1, 0].axvline(x=1.0, color='red', linestyle='--', label='Normal diffusion')
        axes[1, 0].set_xlabel('MSD Slope')
        axes[1, 0].set_ylabel('Frequency')
        axes[1, 0].set_title('MSD Slope Distribution')
        axes[1, 0].legend()
    
    # Plot 5: Displacement distribution
    all_displacements = []
    for traj in trajectories:
        if len(traj['x']) > 1:
            dx = np.diff(traj['x'])
            dy = np.diff(traj['y'])
            displacements = np.sqrt(dx**2 + dy**2)
            all_displacements.extend(displacements)
    
    if all_displacements:
        axes[1, 1].hist(all_displacements, bins=50, alpha=0.7, density=True, edgecolor='black')
        axes[1, 1].set_xlabel('Step Size (pixels)')
        axes[1, 1].set_ylabel('Density')
        axes[1, 1].set_title('Step Size Distribution')
    
    # Plot 6: Track properties correlation
    if len(trajectories) > 10:
        track_data = []
        for traj in trajectories:
            if 'features' in traj:
                features = traj['features']
                track_data.append({
                    'length': len(traj['x']),
                    'confinement_ratio': features.get('confinement_ratio', 0),
                    'velocity_mean': features.get('velocity_mean', 0),
                    'gyration_radius': features.get('gyration_radius', 0)
                })
        
        if track_data:
            df = pd.DataFrame(track_data)
            corr = df.corr()
            sns.heatmap(corr, annot=True, cmap='coolwarm', center=0, ax=axes[1, 2])
            axes[1, 2].set_title('Track Properties Correlation')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    return fig

def create_motion_comparison_plot(trajectories_dict):
    """Compare motion characteristics across different conditions"""
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    conditions = list(trajectories_dict.keys())
    
    # Compare track lengths
    for condition, trajectories in trajectories_dict.items():
        lengths = [len(traj['x']) for traj in trajectories]
        axes[0, 0].hist(lengths, alpha=0.6, label=condition, bins=20)
    axes[0, 0].set_xlabel('Track Length')
    axes[0, 0].set_ylabel('Frequency')
    axes[0, 0].set_title('Track Length Comparison')
    axes[0, 0].legend()
    
    # Compare motion types
    motion_data = []
    for condition, trajectories in trajectories_dict.items():
        motion_counts = pd.Series([traj.get('motion_type', 'unknown') 
                                 for traj in trajectories]).value_counts()
        motion_counts.name = condition
        motion_data.append(motion_counts)
    
    motion_df = pd.concat(motion_data, axis=1).fillna(0)
    motion_df.plot(kind='bar', ax=axes[0, 1])
    axes[0, 1].set_title('Motion Type Comparison')
    axes[0, 1].set_ylabel('Count')
    
    # Compare diffusion coefficients
    for condition, trajectories in trajectories_dict.items():
        diff_coeffs = []
        for traj in trajectories:
            if 'features' in traj and 'velocity_mean' in traj['features']:
                # Simplified diffusion coefficient estimate
                D = traj['features']['velocity_mean']**2 / 4
                diff_coeffs.append(D)
        
        if diff_coeffs:
            axes[1, 0].hist(np.log10(np.array(diff_coeffs) + 1e-10), 
                          alpha=0.6, label=condition, bins=20)
    
    axes[1, 0].set_xlabel('Log₁₀(Diffusion Coefficient)')
    axes[1, 0].set_ylabel('Frequency')
    axes[1, 0].set_title('Diffusion Coefficient Comparison')
    axes[1, 0].legend()
    
    # Compare confinement
    for condition, trajectories in trajectories_dict.items():
        confinement_ratios = []
        for traj in trajectories:
            if 'features' in traj and 'confinement_ratio' in traj['features']:
                confinement_ratios.append(traj['features']['confinement_ratio'])
        
        if confinement_ratios:
            axes[1, 1].hist(confinement_ratios, alpha=0.6, label=condition, bins=20)
    
    axes[1, 1].set_xlabel('Confinement Ratio')
    axes[1, 1].set_ylabel('Frequency')
    axes[1, 1].set_title('Confinement Comparison')
    axes[1, 1].legend()
    
    plt.tight_layout()
    return fig
```

### 4. Export and Data Integration

```python
def export_to_multiple_formats(results, output_dir):
    """Export results to multiple formats for different analysis tools"""
    
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True)
    
    trajectories = results['trajectories']
    analysis = results['analysis']
    
    # 1. CSV export for Excel/R/Python
    export_trajectories_csv(trajectories, output_dir / 'trajectories.csv')
    export_analysis_csv(analysis, output_dir / 'analysis_summary.csv')
    
    # 2. HDF5 export for MATLAB/Python
    export_to_hdf5(results, output_dir / 'results.h5')
    
    # 3. ImageJ-compatible format
    export_for_imagej(trajectories, output_dir / 'trajectories_imagej.txt')
    
    # 4. TrackMate XML format
    export_trackmate_xml(trajectories, output_dir / 'trackmate_results.xml')
    
    # 5. JSON for web applications
    export_to_json(results, output_dir / 'results.json')

def export_trajectories_csv(trajectories, file_path):
    """Export trajectories to CSV format"""
    data = []
    for traj in trajectories:
        track_id = traj.get('track_id', 0)
        motion_type = traj.get('motion_type', 'unknown')
        confidence = traj.get('classification_confidence', 0)
        
        for i, (x, y, frame) in enumerate(zip(traj['x'], traj['y'], traj['frames'])):
            data.append({
                'track_id': track_id,
                'frame': frame,
                'x': x,
                'y': y,
                'motion_type': motion_type,
                'confidence': confidence,
                'step': i
            })
    
    df = pd.DataFrame(data)
    df.to_csv(file_path, index=False)

def export_for_imagej(trajectories, file_path):
    """Export in ImageJ Results Table format"""
    with open(file_path, 'w') as f:
        f.write('Track\tFrame\tX\tY\n')
        for traj in trajectories:
            track_id = traj.get('track_id', 0)
            for x, y, frame in zip(traj['x'], traj['y'], traj['frames']):
                f.write(f'{track_id}\t{frame}\t{x:.3f}\t{y:.3f}\n')
```

### 5. Integration with Other Tools

```python
def integrate_with_trackmate():
    """Example integration with ImageJ TrackMate"""
    # This would require TrackMate's XML parsing/generation
    pass

def integrate_with_cellprofiler():
    """Example integration with CellProfiler"""
    # Export in CellProfiler-compatible format
    pass

def integrate_with_napari():
    """Example integration with napari viewer"""
    import napari
    
    def view_results_in_napari(images, trajectories):
        viewer = napari.Viewer()
        
        # Add images
        viewer.add_image(images, name='Raw Images')
        
        # Add trajectories as tracks
        tracks_data = []
        for traj in trajectories:
            track_id = traj.get('track_id', 0)
            for i, (x, y, frame) in enumerate(zip(traj['x'], traj['y'], traj['frames'])):
                tracks_data.append([track_id, frame, y, x])  # napari uses (t, y, x)
        
        if tracks_data:
            tracks_array = np.array(tracks_data)
            viewer.add_tracks(tracks_array, name='Particle Tracks')
        
        return viewer
```

## Console Commands Reference

When using the interactive Python console in the application, these commands are available:

```python
# Access current results
results = main.current_results

# Get trajectories
trajectories = results['trajectories']

# Basic analysis
print(f"Number of trajectories: {len(trajectories)}")
print(f"Motion types: {pd.Series([t.get('motion_type') for t in trajectories]).value_counts()}")

# Plot custom analysis
import matplotlib.pyplot as plt
lengths = [len(t['x']) for t in trajectories]
plt.hist(lengths, bins=20)
plt.title('Track Length Distribution')
plt.show()

# Export subset
subset = [t for t in trajectories if len(t['x']) > 10]
print(f"Long tracks: {len(subset)}")

# Access analysis results
analysis = results['analysis']
print(f"Summary: {analysis['summary']}")
print(f"Motion states: {analysis['motion_states']}")

# Access loaded images
images = main.current_images
print(f"Image shape: {images.shape}")
print(f"Image dtype: {images.dtype}")

# Show first frame
plt.imshow(images[0], cmap='gray')
plt.title('First Frame')
plt.show()
```

## Performance Tips

### Memory Management
- Process large datasets in chunks
- Use appropriate data types (uint16 vs float64)
- Clear unused variables: `del large_array`

### Speed Optimization
- Use GPU acceleration when available
- Optimize detection parameters for your data
- Consider downsampling for initial parameter testing

### Quality Control
- Always validate results on subset of data
- Compare different methods on same dataset
- Use ground truth when available for parameter optimization

This comprehensive suite provides a professional, extensible platform for advanced particle tracking analysis in fluorescence microscopy, implementing the latest research developments in the field.
