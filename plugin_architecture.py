#!/usr/bin/env python3
"""
Plugin Architecture and Extension System for Advanced Particle Tracking Suite

This module provides a flexible plugin system that allows easy extension of the application
with new detection, tracking, classification, and analysis methods without modifying core code.

Features:
- Dynamic plugin loading from directories
- Plugin registration and management
- Abstract base classes for different plugin types
- Configuration management for plugins
- Plugin metadata and documentation
- Hot-swapping of algorithms
- Plugin dependency management
"""

import sys
import os
import importlib
import importlib.util
from pathlib import Path
import json
import yaml
from abc import ABC, abstractmethod
from typing import Dict, List, Tuple, Optional, Any, Type, Callable
import logging
import traceback
from dataclasses import dataclass, field
import numpy as np

logger = logging.getLogger(__name__)

@dataclass
class PluginMetadata:
    """Plugin metadata information"""
    name: str
    version: str
    author: str
    description: str
    category: str  # 'detector', 'tracker', 'classifier', 'analyzer'
    dependencies: List[str] = field(default_factory=list)
    parameters: Dict[str, Any] = field(default_factory=dict)
    citation: str = ""
    license: str = ""
    tags: List[str] = field(default_factory=list)

class PluginBase(ABC):
    """Abstract base class for all plugins"""
    
    def __init__(self, config: Dict[str, Any] = None):
        self.config = config or {}
        self.metadata = self.get_metadata()
        self.initialized = False
    
    @abstractmethod
    def get_metadata(self) -> PluginMetadata:
        """Return plugin metadata"""
        pass
    
    @abstractmethod
    def initialize(self) -> bool:
        """Initialize the plugin"""
        pass
    
    @abstractmethod
    def cleanup(self):
        """Cleanup resources when plugin is unloaded"""
        pass
    
    def get_parameters(self) -> Dict[str, Any]:
        """Get plugin parameters with descriptions"""
        return self.metadata.parameters
    
    def set_parameter(self, name: str, value: Any):
        """Set a plugin parameter"""
        if name in self.metadata.parameters:
            self.config[name] = value
        else:
            raise ValueError(f"Unknown parameter: {name}")

class DetectorPlugin(PluginBase):
    """Base class for particle detection plugins"""
    
    @abstractmethod
    def detect_particles(self, image: np.ndarray, **kwargs) -> List[Dict]:
        """
        Detect particles in an image
        
        Parameters:
        -----------
        image : np.ndarray
            2D grayscale image
        **kwargs : dict
            Additional parameters
            
        Returns:
        --------
        List[Dict] : List of detected particles
            Each particle dict should contain at minimum:
            - x, y: position coordinates
            - intensity: peak intensity
            - confidence: detection confidence [0-1]
        """
        pass

class TrackerPlugin(PluginBase):
    """Base class for particle tracking plugins"""
    
    @abstractmethod
    def track_particles(self, particle_frames: List[List[Dict]]) -> List[Dict]:
        """
        Track particles across multiple frames
        
        Parameters:
        -----------
        particle_frames : List[List[Dict]]
            List of particle detections for each frame
            
        Returns:
        --------
        List[Dict] : List of trajectories
            Each trajectory should contain:
            - track_id: unique identifier
            - x, y: arrays of positions
            - frames: array of frame numbers
        """
        pass

class ClassifierPlugin(PluginBase):
    """Base class for trajectory classification plugins"""
    
    @abstractmethod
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
            Enhanced with motion_type and classification_confidence
        """
        pass

class AnalyzerPlugin(PluginBase):
    """Base class for analysis plugins"""
    
    @abstractmethod
    def analyze(self, data: Any) -> Dict[str, Any]:
        """
        Perform analysis on data
        
        Parameters:
        -----------
        data : Any
            Input data for analysis
            
        Returns:
        --------
        Dict[str, Any] : Analysis results
        """
        pass

class PluginManager:
    """Manages plugin loading, registration, and execution"""
    
    def __init__(self, plugin_directories: List[str] = None):
        self.plugin_directories = plugin_directories or ["plugins"]
        self.registered_plugins = {
            'detector': {},
            'tracker': {},
            'classifier': {},
            'analyzer': {}
        }
        self.loaded_plugins = {}
        self.plugin_configs = {}
        
    def scan_plugins(self) -> List[str]:
        """Scan plugin directories for available plugins"""
        found_plugins = []
        
        for plugin_dir in self.plugin_directories:
            plugin_path = Path(plugin_dir)
            if not plugin_path.exists():
                continue
                
            # Look for Python files and packages
            for item in plugin_path.iterdir():
                if item.is_file() and item.suffix == '.py' and not item.name.startswith('_'):
                    found_plugins.append(str(item))
                elif item.is_dir() and not item.name.startswith('_'):
                    # Check if it's a Python package
                    init_file = item / '__init__.py'
                    if init_file.exists():
                        found_plugins.append(str(item))
        
        return found_plugins
    
    def load_plugin(self, plugin_path: str) -> Optional[Type[PluginBase]]:
        """Load a single plugin from file or directory"""
        try:
            plugin_path = Path(plugin_path)
            
            if plugin_path.is_file():
                # Load from .py file
                spec = importlib.util.spec_from_file_location(
                    plugin_path.stem, plugin_path
                )
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
            else:
                # Load from package directory
                module = importlib.import_module(plugin_path.name)
            
            # Find plugin classes in the module
            plugin_classes = []
            for attr_name in dir(module):
                attr = getattr(module, attr_name)
                if (isinstance(attr, type) and 
                    issubclass(attr, PluginBase) and 
                    attr != PluginBase):
                    plugin_classes.append(attr)
            
            if not plugin_classes:
                logger.warning(f"No plugin classes found in {plugin_path}")
                return None
            
            # Register all found plugin classes
            for plugin_class in plugin_classes:
                self._register_plugin_class(plugin_class)
            
            return plugin_classes
            
        except Exception as e:
            logger.error(f"Failed to load plugin {plugin_path}: {e}")
            logger.debug(traceback.format_exc())
            return None
    
    def _register_plugin_class(self, plugin_class: Type[PluginBase]):
        """Register a plugin class"""
        try:
            # Create temporary instance to get metadata
            temp_instance = plugin_class()
            metadata = temp_instance.get_metadata()
            temp_instance.cleanup()
            
            # Register in appropriate category
            category = metadata.category
            if category in self.registered_plugins:
                self.registered_plugins[category][metadata.name] = {
                    'class': plugin_class,
                    'metadata': metadata,
                    'loaded': False
                }
                logger.info(f"Registered {category} plugin: {metadata.name} v{metadata.version}")
            else:
                logger.warning(f"Unknown plugin category: {category}")
                
        except Exception as e:
            logger.error(f"Failed to register plugin class {plugin_class}: {e}")
    
    def load_all_plugins(self):
        """Load all plugins from plugin directories"""
        plugin_files = self.scan_plugins()
        
        for plugin_file in plugin_files:
            self.load_plugin(plugin_file)
        
        logger.info(f"Loaded {len(plugin_files)} plugin files")
    
    def get_available_plugins(self, category: str = None) -> Dict[str, Dict]:
        """Get list of available plugins"""
        if category:
            return self.registered_plugins.get(category, {})
        else:
            return self.registered_plugins
    
    def create_plugin_instance(self, category: str, name: str, 
                             config: Dict[str, Any] = None) -> Optional[PluginBase]:
        """Create an instance of a registered plugin"""
        if category not in self.registered_plugins:
            raise ValueError(f"Unknown category: {category}")
        
        if name not in self.registered_plugins[category]:
            raise ValueError(f"Plugin {name} not found in category {category}")
        
        plugin_info = self.registered_plugins[category][name]
        plugin_class = plugin_info['class']
        
        try:
            # Load configuration
            plugin_config = config or self.plugin_configs.get(f"{category}.{name}", {})
            
            # Create instance
            instance = plugin_class(plugin_config)
            
            # Initialize
            if instance.initialize():
                self.loaded_plugins[f"{category}.{name}"] = instance
                logger.info(f"Created instance of {category} plugin: {name}")
                return instance
            else:
                logger.error(f"Failed to initialize plugin: {name}")
                return None
                
        except Exception as e:
            logger.error(f"Failed to create plugin instance {name}: {e}")
            return None
    
    def unload_plugin(self, category: str, name: str):
        """Unload a plugin instance"""
        plugin_key = f"{category}.{name}"
        
        if plugin_key in self.loaded_plugins:
            try:
                self.loaded_plugins[plugin_key].cleanup()
                del self.loaded_plugins[plugin_key]
                logger.info(f"Unloaded plugin: {plugin_key}")
            except Exception as e:
                logger.error(f"Error unloading plugin {plugin_key}: {e}")
    
    def save_plugin_config(self, category: str, name: str, config: Dict[str, Any]):
        """Save plugin configuration"""
        plugin_key = f"{category}.{name}"
        self.plugin_configs[plugin_key] = config
        
        # Save to file
        config_file = Path("plugin_configs.json")
        try:
            with open(config_file, 'w') as f:
                json.dump(self.plugin_configs, f, indent=2)
        except Exception as e:
            logger.error(f"Failed to save plugin configs: {e}")
    
    def load_plugin_configs(self):
        """Load plugin configurations from file"""
        config_file = Path("plugin_configs.json")
        
        if config_file.exists():
            try:
                with open(config_file, 'r') as f:
                    self.plugin_configs = json.load(f)
                logger.info("Loaded plugin configurations")
            except Exception as e:
                logger.error(f"Failed to load plugin configs: {e}")

class PluginRegistry:
    """Global plugin registry for managing all plugins"""
    
    _instance = None
    _manager = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._manager = PluginManager()
        return cls._instance
    
    @classmethod
    def get_manager(cls) -> PluginManager:
        """Get the plugin manager instance"""
        if cls._instance is None:
            cls()
        return cls._manager
    
    @classmethod
    def initialize(cls, plugin_directories: List[str] = None):
        """Initialize the plugin system"""
        if cls._instance is None:
            cls()
        
        if plugin_directories:
            cls._manager.plugin_directories = plugin_directories
        
        cls._manager.load_plugin_configs()
        cls._manager.load_all_plugins()

# Example plugin implementations
class ExampleDetectorPlugin(DetectorPlugin):
    """Example detector plugin implementation"""
    
    def get_metadata(self) -> PluginMetadata:
        return PluginMetadata(
            name="example_detector",
            version="1.0.0",
            author="Example Author",
            description="Example particle detector using basic thresholding",
            category="detector",
            parameters={
                "threshold": {
                    "type": "float",
                    "default": 0.5,
                    "range": [0.0, 1.0],
                    "description": "Detection threshold"
                },
                "min_size": {
                    "type": "int", 
                    "default": 3,
                    "range": [1, 20],
                    "description": "Minimum particle size in pixels"
                }
            },
            citation="Example et al. (2024) Example Journal",
            license="MIT"
        )
    
    def initialize(self) -> bool:
        """Initialize the detector"""
        self.threshold = self.config.get('threshold', 0.5)
        self.min_size = self.config.get('min_size', 3)
        self.initialized = True
        return True
    
    def cleanup(self):
        """Cleanup resources"""
        pass
    
    def detect_particles(self, image: np.ndarray, **kwargs) -> List[Dict]:
        """Simple threshold-based detection"""
        from scipy import ndimage
        from skimage import measure
        
        # Threshold image
        binary = image > (self.threshold * image.max())
        
        # Label connected components
        labeled, num_features = ndimage.label(binary)
        
        particles = []
        for i in range(1, num_features + 1):
            region = labeled == i
            
            if np.sum(region) >= self.min_size:
                # Calculate centroid
                y_coords, x_coords = np.where(region)
                x_center = np.mean(x_coords)
                y_center = np.mean(y_coords)
                
                # Calculate properties
                intensity = image[region].max()
                mass = image[region].sum()
                
                particles.append({
                    'x': float(x_center),
                    'y': float(y_center),
                    'intensity': float(intensity),
                    'mass': float(mass),
                    'confidence': min(1.0, float(mass) / 10000.0)
                })
        
        return particles

class ExampleTrackerPlugin(TrackerPlugin):
    """Example tracker plugin implementation"""
    
    def get_metadata(self) -> PluginMetadata:
        return PluginMetadata(
            name="example_tracker",
            version="1.0.0",
            author="Example Author",
            description="Example nearest neighbor tracker",
            category="tracker",
            parameters={
                "max_displacement": {
                    "type": "float",
                    "default": 10.0,
                    "range": [1.0, 100.0],
                    "description": "Maximum displacement between frames"
                },
                "memory": {
                    "type": "int",
                    "default": 3,
                    "range": [0, 10],
                    "description": "Number of frames to remember lost particles"
                }
            },
            citation="Example et al. (2024) Tracking Journal",
            license="MIT"
        )
    
    def initialize(self) -> bool:
        """Initialize the tracker"""
        self.max_displacement = self.config.get('max_displacement', 10.0)
        self.memory = self.config.get('memory', 3)
        self.initialized = True
        return True
    
    def cleanup(self):
        """Cleanup resources"""
        pass
    
    def track_particles(self, particle_frames: List[List[Dict]]) -> List[Dict]:
        """Simple nearest neighbor tracking"""
        if len(particle_frames) < 2:
            return []
        
        trajectories = []
        next_track_id = 0
        active_tracks = {}
        
        # Initialize tracks from first frame
        for particle in particle_frames[0]:
            track = {
                'track_id': next_track_id,
                'x': [particle['x']],
                'y': [particle['y']],
                'frames': [0],
                'intensities': [particle.get('intensity', 0)],
                'last_seen': 0
            }
            active_tracks[next_track_id] = track
            next_track_id += 1
        
        # Track through subsequent frames
        for frame_idx in range(1, len(particle_frames)):
            frame_particles = particle_frames[frame_idx]
            
            if not frame_particles:
                continue
            
            # Find nearest neighbors
            new_tracks = {}
            used_particles = set()
            
            for track_id, track in active_tracks.items():
                if frame_idx - track['last_seen'] > self.memory:
                    continue  # Track too old
                
                last_pos = (track['x'][-1], track['y'][-1])
                best_distance = float('inf')
                best_particle_idx = -1
                
                for i, particle in enumerate(frame_particles):
                    if i in used_particles:
                        continue
                    
                    distance = np.sqrt((particle['x'] - last_pos[0])**2 + 
                                     (particle['y'] - last_pos[1])**2)
                    
                    if distance < best_distance and distance <= self.max_displacement:
                        best_distance = distance
                        best_particle_idx = i
                
                if best_particle_idx >= 0:
                    # Update track
                    particle = frame_particles[best_particle_idx]
                    track['x'].append(particle['x'])
                    track['y'].append(particle['y'])
                    track['frames'].append(frame_idx)
                    track['intensities'].append(particle.get('intensity', 0))
                    track['last_seen'] = frame_idx
                    new_tracks[track_id] = track
                    used_particles.add(best_particle_idx)
                else:
                    # Keep track for memory frames
                    if frame_idx - track['last_seen'] <= self.memory:
                        new_tracks[track_id] = track
            
            # Create new tracks for unassigned particles
            for i, particle in enumerate(frame_particles):
                if i not in used_particles:
                    track = {
                        'track_id': next_track_id,
                        'x': [particle['x']],
                        'y': [particle['y']],
                        'frames': [frame_idx],
                        'intensities': [particle.get('intensity', 0)],
                        'last_seen': frame_idx
                    }
                    new_tracks[next_track_id] = track
                    next_track_id += 1
            
            active_tracks = new_tracks
        
        # Convert to final format
        for track in active_tracks.values():
            if len(track['x']) >= 2:  # Minimum track length
                trajectories.append({
                    'track_id': track['track_id'],
                    'x': track['x'],
                    'y': track['y'],
                    'frames': track['frames'],
                    'intensities': track['intensities'],
                    'length': len(track['x'])
                })
        
        return trajectories

class ExampleClassifierPlugin(ClassifierPlugin):
    """Example classifier plugin implementation"""
    
    def get_metadata(self) -> PluginMetadata:
        return PluginMetadata(
            name="example_classifier",
            version="1.0.0",
            author="Example Author",
            description="Example MSD-based motion classifier",
            category="classifier",
            parameters={
                "min_track_length": {
                    "type": "int",
                    "default": 10,
                    "range": [5, 100],
                    "description": "Minimum track length for classification"
                }
            },
            citation="Example et al. (2024) Classification Journal",
            license="MIT"
        )
    
    def initialize(self) -> bool:
        """Initialize the classifier"""
        self.min_track_length = self.config.get('min_track_length', 10)
        self.initialized = True
        return True
    
    def cleanup(self):
        """Cleanup resources"""
        pass
    
    def classify_trajectories(self, trajectories: List[Dict]) -> List[Dict]:
        """Simple MSD-based classification"""
        for traj in trajectories:
            if len(traj['x']) < self.min_track_length:
                traj['motion_type'] = 'undetermined'
                traj['classification_confidence'] = 0.0
                continue
            
            # Calculate MSD slope
            msd_slope = self._calculate_msd_slope(traj)
            
            # Simple classification rules
            if abs(msd_slope - 1.0) < 0.2:
                motion_type = 'brownian'
            elif msd_slope > 1.2:
                motion_type = 'directed'
            elif msd_slope < 0.8:
                motion_type = 'confined'
            else:
                motion_type = 'anomalous'
            
            traj['motion_type'] = motion_type
            traj['classification_confidence'] = 0.8
            traj['msd_slope'] = msd_slope
        
        return trajectories
    
    def _calculate_msd_slope(self, trajectory: Dict) -> float:
        """Calculate MSD slope"""
        x = np.array(trajectory['x'])
        y = np.array(trajectory['y'])
        
        msd_values = []
        for lag in range(1, min(len(x)//3, 10)):
            msd = np.mean([(x[i+lag] - x[i])**2 + (y[i+lag] - y[i])**2 
                          for i in range(len(x) - lag)])
            msd_values.append(msd)
        
        if len(msd_values) < 2:
            return 1.0  # Default to brownian
        
        # Fit line in log-log space
        time_lags = np.arange(1, len(msd_values) + 1)
        log_time = np.log(time_lags)
        log_msd = np.log(msd_values)
        
        slope, _ = np.polyfit(log_time, log_msd, 1)
        return slope

class PluginConfigurationWidget:
    """Widget for configuring plugin parameters (placeholder for GUI integration)"""
    
    def __init__(self, plugin_metadata: PluginMetadata):
        self.metadata = plugin_metadata
        self.parameter_widgets = {}
    
    def create_parameter_widgets(self):
        """Create widgets for plugin parameters"""
        # This would create appropriate GUI widgets based on parameter types
        # Implementation depends on the GUI framework (PyQt5 in our case)
        pass
    
    def get_configuration(self) -> Dict[str, Any]:
        """Get current configuration from widgets"""
        # Extract values from parameter widgets
        config = {}
        for param_name, param_info in self.metadata.parameters.items():
            # Get value from widget
            # config[param_name] = widget_value
            pass
        return config

def create_plugin_template(category: str, name: str, output_dir: str = "plugins"):
    """Create a template plugin file"""
    
    template_code = f'''#!/usr/bin/env python3
"""
{name.title()} Plugin for Advanced Particle Tracking Suite

This is a template {category} plugin. Implement the required methods
to create your custom {category} algorithm.

Author: Your Name
Version: 1.0.0
License: MIT
"""

import numpy as np
from typing import Dict, List, Any
from plugin_architecture import {category.title()}Plugin, PluginMetadata

class {name.title()}{category.title()}Plugin({category.title()}Plugin):
    """Custom {category} plugin implementation"""
    
    def get_metadata(self) -> PluginMetadata:
        return PluginMetadata(
            name="{name}",
            version="1.0.0",
            author="Your Name",
            description="Custom {category} implementation",
            category="{category}",
            parameters={{
                "parameter1": {{
                    "type": "float",
                    "default": 1.0,
                    "range": [0.1, 10.0],
                    "description": "Example parameter"
                }}
            }},
            citation="Your Citation Here",
            license="MIT"
        )
    
    def initialize(self) -> bool:
        """Initialize the {category}"""
        # Initialize your algorithm here
        self.parameter1 = self.config.get('parameter1', 1.0)
        self.initialized = True
        return True
    
    def cleanup(self):
        """Cleanup resources"""
        # Clean up any resources
        pass
'''

    if category == 'detector':
        template_code += '''
    def detect_particles(self, image: np.ndarray, **kwargs) -> List[Dict]:
        """Detect particles in an image"""
        # Implement your detection algorithm here
        particles = []
        
        # Example: Add detected particles to list
        # particles.append({
        #     'x': x_coordinate,
        #     'y': y_coordinate,
        #     'intensity': peak_intensity,
        #     'confidence': detection_confidence
        # })
        
        return particles
'''
    elif category == 'tracker':
        template_code += '''
    def track_particles(self, particle_frames: List[List[Dict]]) -> List[Dict]:
        """Track particles across multiple frames"""
        # Implement your tracking algorithm here
        trajectories = []
        
        # Example: Create trajectory
        # trajectories.append({
        #     'track_id': unique_id,
        #     'x': [x1, x2, x3, ...],
        #     'y': [y1, y2, y3, ...],
        #     'frames': [0, 1, 2, ...]
        # })
        
        return trajectories
'''
    elif category == 'classifier':
        template_code += '''
    def classify_trajectories(self, trajectories: List[Dict]) -> List[Dict]:
        """Classify trajectory motion types"""
        # Implement your classification algorithm here
        
        for traj in trajectories:
            # Analyze trajectory and assign motion type
            # traj['motion_type'] = 'brownian'  # or 'directed', 'confined', etc.
            # traj['classification_confidence'] = 0.95
            pass
        
        return trajectories
'''
    elif category == 'analyzer':
        template_code += '''
    def analyze(self, data: Any) -> Dict[str, Any]:
        """Perform custom analysis"""
        # Implement your analysis algorithm here
        results = {}
        
        # Example analysis results
        # results['metric1'] = calculated_value
        # results['metric2'] = another_value
        
        return results
'''

    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)
    
    # Write template file
    template_file = output_path / f"{name}_{category}_plugin.py"
    with open(template_file, 'w') as f:
        f.write(template_code)
    
    print(f"Plugin template created: {template_file}")

def demonstrate_plugin_system():
    """Demonstrate the plugin system functionality"""
    print("Advanced Particle Tracking Suite - Plugin System Demo")
    print("=" * 55)
    
    # Initialize plugin system
    print("\n1. Initializing plugin system...")
    PluginRegistry.initialize(["plugins", "."])
    manager = PluginRegistry.get_manager()
    
    # Show available plugins
    print("\n2. Available plugins:")
    for category, plugins in manager.get_available_plugins().items():
        print(f"\n{category.upper()} PLUGINS:")
        for name, info in plugins.items():
            metadata = info['metadata']
            print(f"  - {name} v{metadata.version} by {metadata.author}")
            print(f"    {metadata.description}")
    
    # Create plugin instances
    print("\n3. Creating plugin instances...")
    
    # Create detector instance
    detector = manager.create_plugin_instance('detector', 'example_detector')
    if detector:
        print(f"✓ Created detector: {detector.metadata.name}")
    
    # Create tracker instance
    tracker = manager.create_plugin_instance('tracker', 'example_tracker')
    if tracker:
        print(f"✓ Created tracker: {tracker.metadata.name}")
    
    # Create classifier instance
    classifier = manager.create_plugin_instance('classifier', 'example_classifier')
    if classifier:
        print(f"✓ Created classifier: {classifier.metadata.name}")
    
    # Test with synthetic data
    print("\n4. Testing plugins with synthetic data...")
    
    # Generate test image
    test_image = np.random.randint(0, 255, (100, 100), dtype=np.uint8)
    
    # Add some bright spots (simulated particles)
    test_image[30, 30] = 255
    test_image[70, 60] = 250
    test_image[50, 80] = 240
    
    if detector:
        # Test detection
        particles = detector.detect_particles(test_image)
        print(f"  Detected {len(particles)} particles")
        
        if tracker and len(particles) > 0:
            # Test tracking (simulate multiple frames)
            particle_frames = [particles.copy() for _ in range(3)]
            trajectories = tracker.track_particles(particle_frames)
            print(f"  Tracked {len(trajectories)} trajectories")
            
            if classifier and len(trajectories) > 0:
                # Test classification
                classified = classifier.classify_trajectories(trajectories)
                motion_types = [t.get('motion_type', 'unknown') for t in classified]
                print(f"  Motion types: {set(motion_types)}")
    
    print("\n5. Plugin system demonstration complete!")

if __name__ == "__main__":
    # Create example plugin directory
    plugins_dir = Path("plugins")
    plugins_dir.mkdir(exist_ok=True)
    
    # Create example plugin files in the plugins directory
    example_plugins_code = '''
# This file is created as part of the plugin system demonstration
from plugin_architecture import *

# The example plugins are already defined in the main module
# This file exists to demonstrate plugin loading from directories
'''
    
    with open(plugins_dir / "__init__.py", "w") as f:
        f.write(example_plugins_code)
    
    # Run demonstration
    demonstrate_plugin_system()
    
    # Create plugin templates
    print("\n6. Creating plugin templates...")
    create_plugin_template("detector", "custom_detector")
    create_plugin_template("tracker", "custom_tracker") 
    create_plugin_template("classifier", "custom_classifier")
    
    print("\nPlugin templates created in 'plugins' directory.")
    print("You can use these as starting points for your own plugins!")
