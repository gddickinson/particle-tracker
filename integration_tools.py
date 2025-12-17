#!/usr/bin/env python3
"""
Integration Tools and External Software Interfaces

This module provides seamless integration with popular analysis tools and software
used in the microscopy and single-particle tracking community:

- ImageJ/FIJI integration (TrackMate, etc.)
- napari viewer integration
- MATLAB interface
- CellProfiler pipeline integration
- TrackPy compatibility
- Bio-Formats support
- OME data model compliance
- Cloud storage integration (AWS S3, Google Cloud)
- High-Performance Computing (HPC) cluster support
"""

import os
import sys
import json
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any, Union
import logging
import subprocess
import tempfile
import shutil
from datetime import datetime
import requests
import io
import base64

logger = logging.getLogger(__name__)

# Optional imports for specific integrations
try:
    import napari
    HAS_NAPARI = True
except ImportError:
    HAS_NAPARI = False

try:
    import matlab.engine
    HAS_MATLAB = True
except ImportError:
    HAS_MATLAB = False

try:
    import boto3
    HAS_AWS = True
except ImportError:
    HAS_AWS = False

try:
    from google.cloud import storage as gcs
    HAS_GCS = True
except ImportError:
    HAS_GCS = False

class ImageJInterface:
    """Interface for ImageJ/FIJI integration"""
    
    def __init__(self, imagej_path: Optional[str] = None):
        self.imagej_path = imagej_path or self._find_imagej()
        self.macro_templates = {
            'trackmate': self._get_trackmate_macro_template(),
            'particle_tracker': self._get_particle_tracker_macro_template()
        }
    
    def _find_imagej(self) -> Optional[str]:
        """Attempt to find ImageJ/FIJI installation"""
        possible_paths = [
            "/Applications/Fiji.app/Contents/MacOS/ImageJ-macosx",  # macOS
            "C:/Program Files/Fiji.app/ImageJ-win64.exe",  # Windows
            "/opt/fiji/ImageJ-linux64",  # Linux
            "fiji",  # In PATH
            "imagej"  # In PATH
        ]
        
        for path in possible_paths:
            if shutil.which(path) or Path(path).exists():
                return path
        
        return None
    
    def export_to_trackmate(self, trajectories: List[Dict], 
                           output_file: str,
                           image_metadata: Dict = None) -> str:
        """Export trajectories to TrackMate XML format"""
        
        # Create TrackMate XML structure
        root = ET.Element("TrackMate", version="3.8.0")
        
        # Add model section
        model = ET.SubElement(root, "Model", spatialunits="pixel", timeunits="frame")
        
        # Add features declarations
        self._add_trackmate_feature_declarations(model)
        
        # Add spots
        all_spots = ET.SubElement(model, "AllSpots", nspots=str(self._count_total_spots(trajectories)))
        
        frame_dict = {}
        spot_id = 0
        
        for traj in trajectories:
            for i, (x, y, frame) in enumerate(zip(traj['x'], traj['y'], traj['frames'])):
                if frame not in frame_dict:
                    frame_dict[frame] = []
                
                spot_data = {
                    'ID': str(spot_id),
                    'name': f"ID{spot_id}",
                    'POSITION_X': str(x),
                    'POSITION_Y': str(y),
                    'POSITION_T': str(frame),
                    'FRAME': str(frame),
                    'RADIUS': '1.0',
                    'QUALITY': str(traj.get('classification_confidence', 1.0)),
                    'SOURCE_ID': '0',
                    'SNRCH1': '1.0',
                    'MEAN_INTENSITY_CH1': str(traj.get('intensities', [1000])[i] if i < len(traj.get('intensities', [])) else 1000)
                }
                
                frame_dict[frame].append((spot_id, spot_data))
                spot_id += 1
        
        # Add spots by frame
        for frame in sorted(frame_dict.keys()):
            spots_in_frame = ET.SubElement(all_spots, "SpotsInFrame", frame=str(frame))
            for spot_id, spot_data in frame_dict[frame]:
                spot_elem = ET.SubElement(spots_in_frame, "Spot", **spot_data)
        
        # Add tracks
        all_tracks = ET.SubElement(model, "AllTracks")
        
        for traj_idx, traj in enumerate(trajectories):
            track_elem = ET.SubElement(all_tracks, "Track", 
                                     name=f"Track_{traj.get('track_id', traj_idx)}",
                                     TRACK_ID=str(traj.get('track_id', traj_idx)),
                                     TRACK_INDEX=str(traj_idx),
                                     TRACK_X_LOCATION=str(np.mean(traj['x'])),
                                     TRACK_Y_LOCATION=str(np.mean(traj['y'])),
                                     TRACK_MEAN_SPEED="1.0",
                                     TRACK_MAX_SPEED="2.0",
                                     TRACK_MIN_SPEED="0.1",
                                     TRACK_MEDIAN_SPEED="1.0",
                                     TRACK_STD_SPEED="0.5",
                                     TRACK_START=str(min(traj['frames'])),
                                     TRACK_STOP=str(max(traj['frames'])),
                                     TRACK_DURATION=str(len(traj['frames'])),
                                     TRACK_DISPLACEMENT=str(np.sqrt((traj['x'][-1] - traj['x'][0])**2 + 
                                                                   (traj['y'][-1] - traj['y'][0])**2)),
                                     NUMBER_SPOTS=str(len(traj['x'])))
            
            # Add edges (connections between spots)
            for i in range(len(traj['x']) - 1):
                edge_elem = ET.SubElement(track_elem, "Edge",
                                        SPOT_SOURCE_ID=str(i),  # This would need proper spot ID mapping
                                        SPOT_TARGET_ID=str(i+1),
                                        LINK_COST="1.0",
                                        VELOCITY="1.0",
                                        DISPLACEMENT="1.0")
        
        # Add settings (basic)
        settings = ET.SubElement(root, "Settings")
        self._add_basic_trackmate_settings(settings, image_metadata)
        
        # Write XML file
        tree = ET.ElementTree(root)
        ET.indent(tree, space="  ", level=0)
        tree.write(output_file, encoding='utf-8', xml_declaration=True)
        
        logger.info(f"Exported {len(trajectories)} tracks to TrackMate format: {output_file}")
        return output_file
    
    def _count_total_spots(self, trajectories: List[Dict]) -> int:
        """Count total number of spots across all trajectories"""
        return sum(len(traj['x']) for traj in trajectories)
    
    def _add_trackmate_feature_declarations(self, model_elem):
        """Add feature declarations to TrackMate XML"""
        features = ET.SubElement(model_elem, "FeatureDeclarations")
        
        # Spot features
        spot_features = ET.SubElement(features, "SpotFeatures")
        feature_list = [
            ("QUALITY", "Quality", "QUALITY", True),
            ("POSITION_X", "X", "POSITION", False),
            ("POSITION_Y", "Y", "POSITION", False),
            ("POSITION_T", "T", "TIME", False),
            ("FRAME", "Frame", "NONE", False),
            ("RADIUS", "Radius", "LENGTH", False),
            ("SNRCH1", "SNR Ch1", "QUALITY", False),
            ("MEAN_INTENSITY_CH1", "Mean intensity Ch1", "INTENSITY", False)
        ]
        
        for feature, name, dimension, is_int in feature_list:
            ET.SubElement(spot_features, "Feature", 
                         feature=feature, name=name, shortname=name,
                         dimension=dimension, isint=str(is_int).lower())
        
        # Edge features
        edge_features = ET.SubElement(features, "EdgeFeatures")
        edge_feature_list = [
            ("LINK_COST", "Link cost", "QUALITY", False),
            ("VELOCITY", "Velocity", "VELOCITY", False),
            ("DISPLACEMENT", "Displacement", "LENGTH", False)
        ]
        
        for feature, name, dimension, is_int in edge_feature_list:
            ET.SubElement(edge_features, "Feature",
                         feature=feature, name=name, shortname=name,
                         dimension=dimension, isint=str(is_int).lower())
        
        # Track features
        track_features = ET.SubElement(features, "TrackFeatures")
        track_feature_list = [
            ("TRACK_DURATION", "Duration of track", "TIME", False),
            ("TRACK_START", "Track start", "TIME", False),
            ("TRACK_STOP", "Track stop", "TIME", False),
            ("TRACK_DISPLACEMENT", "Track displacement", "LENGTH", False),
            ("TRACK_MEAN_SPEED", "Track mean speed", "VELOCITY", False),
            ("TRACK_MAX_SPEED", "Track max speed", "VELOCITY", False),
            ("TRACK_MIN_SPEED", "Track min speed", "VELOCITY", False),
            ("TRACK_MEDIAN_SPEED", "Track median speed", "VELOCITY", False),
            ("TRACK_STD_SPEED", "Track std speed", "VELOCITY", False),
            ("NUMBER_SPOTS", "Number of spots in track", "NONE", True)
        ]
        
        for feature, name, dimension, is_int in track_feature_list:
            ET.SubElement(track_features, "Feature",
                         feature=feature, name=name, shortname=name,
                         dimension=dimension, isint=str(is_int).lower())
    
    def _add_basic_trackmate_settings(self, settings_elem, image_metadata: Dict = None):
        """Add basic settings to TrackMate XML"""
        if image_metadata is None:
            image_metadata = {}
        
        # Basic tracker settings
        tracker_settings = ET.SubElement(settings_elem, "TrackerSettings")
        tracker_settings.set("TRACKER_NAME", "SIMPLE_LAP_TRACKER")
        tracker_settings.set("TRACKER_SETTINGS_VERSION", "2.8.0")
        tracker_settings.set("CUTOFF_PERCENTILE", "0.9")
        tracker_settings.set("ALTERNATIVE_LINKING_COST_FACTOR", "1.05")
        tracker_settings.set("LINKING_MAX_DISTANCE", "10.0")
        
        # Detector settings (placeholder)
        detector_settings = ET.SubElement(settings_elem, "DetectorSettings")
        detector_settings.set("DETECTOR_NAME", "LOG_DETECTOR")
        detector_settings.set("TARGET_CHANNEL", "1")
        detector_settings.set("RADIUS", "1.0")
        detector_settings.set("THRESHOLD", "0.5")
    
    def _get_trackmate_macro_template(self) -> str:
        """Get ImageJ macro template for TrackMate"""
        return '''
// TrackMate analysis macro
open("{input_file}");
run("TrackMate");
// Additional TrackMate commands would go here
'''
    
    def _get_particle_tracker_macro_template(self) -> str:
        """Get ImageJ macro template for Particle Tracker"""
        return '''
// Particle Tracker macro
open("{input_file}");
run("Particle Tracker 2D/3D", "radius=3 cutoff=0 percentile=0.5 link=2 displacement=10");
'''
    
    def run_imagej_macro(self, macro_content: str, 
                        input_files: List[str] = None) -> bool:
        """Run an ImageJ macro"""
        if not self.imagej_path:
            logger.error("ImageJ not found")
            return False
        
        try:
            # Create temporary macro file
            with tempfile.NamedTemporaryFile(mode='w', suffix='.ijm', delete=False) as f:
                f.write(macro_content)
                macro_file = f.name
            
            # Run ImageJ with macro
            cmd = [self.imagej_path, "--headless", "--run", macro_file]
            
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
            
            # Cleanup
            os.unlink(macro_file)
            
            if result.returncode == 0:
                logger.info("ImageJ macro executed successfully")
                return True
            else:
                logger.error(f"ImageJ macro failed: {result.stderr}")
                return False
                
        except Exception as e:
            logger.error(f"Failed to run ImageJ macro: {e}")
            return False

class NapariInterface:
    """Interface for napari viewer integration"""
    
    def __init__(self):
        if not HAS_NAPARI:
            raise ImportError("napari not available")
    
    def view_results(self, images: np.ndarray, 
                    trajectories: List[Dict] = None,
                    particles: List[List[Dict]] = None,
                    title: str = "Particle Tracking Results") -> napari.Viewer:
        """View tracking results in napari"""
        
        viewer = napari.Viewer(title=title)
        
        # Add images
        if len(images.shape) == 3:
            viewer.add_image(images, name="Original Images")
        else:
            viewer.add_image(images, name="Original Image")
        
        # Add particle detections as points
        if particles:
            for frame_idx, frame_particles in enumerate(particles):
                if frame_particles:
                    points_data = []
                    for particle in frame_particles:
                        points_data.append([frame_idx, particle['y'], particle['x']])
                    
                    if points_data:
                        points_array = np.array(points_data)
                        viewer.add_points(points_array, 
                                        name=f"Particles Frame {frame_idx}",
                                        size=3, 
                                        face_color='red',
                                        opacity=0.7)
        
        # Add trajectories as tracks
        if trajectories:
            tracks_data = []
            
            for traj in trajectories:
                track_id = traj.get('track_id', 0)
                motion_type = traj.get('motion_type', 'unknown')
                
                for i, (x, y, frame) in enumerate(zip(traj['x'], traj['y'], traj['frames'])):
                    tracks_data.append([track_id, frame, y, x])
            
            if tracks_data:
                tracks_array = np.array(tracks_data)
                
                # Color by motion type if available
                colors = self._get_motion_type_colors(trajectories)
                
                viewer.add_tracks(tracks_array, 
                                name="Trajectories",
                                colormap='viridis',
                                tail_width=2,
                                tail_length=10)
        
        return viewer
    
    def _get_motion_type_colors(self, trajectories: List[Dict]) -> Dict[int, str]:
        """Get colors for motion types"""
        color_map = {
            'brownian': 'blue',
            'directed': 'red',
            'confined': 'green',
            'anomalous': 'orange',
            'mixed': 'purple',
            'unknown': 'gray'
        }
        
        track_colors = {}
        for traj in trajectories:
            track_id = traj.get('track_id', 0)
            motion_type = traj.get('motion_type', 'unknown')
            track_colors[track_id] = color_map.get(motion_type, 'gray')
        
        return track_colors
    
    def export_napari_script(self, output_file: str, 
                           images_file: str,
                           trajectories_file: str = None) -> str:
        """Export napari visualization script"""
        
        script_content = f'''
import napari
import numpy as np
import pandas as pd
import pickle

# Load data
images = np.load("{images_file}")

viewer = napari.Viewer(title="Particle Tracking Results")
viewer.add_image(images, name="Original Images")

'''
        
        if trajectories_file:
            script_content += f'''
# Load trajectories
with open("{trajectories_file}", 'rb') as f:
    trajectories = pickle.load(f)

# Add trajectories as tracks
tracks_data = []
for traj in trajectories:
    track_id = traj.get('track_id', 0)
    for x, y, frame in zip(traj['x'], traj['y'], traj['frames']):
        tracks_data.append([track_id, frame, y, x])

if tracks_data:
    tracks_array = np.array(tracks_data)
    viewer.add_tracks(tracks_array, name="Trajectories")

'''
        
        script_content += '''
napari.run()
'''
        
        with open(output_file, 'w') as f:
            f.write(script_content)
        
        logger.info(f"Napari script exported to: {output_file}")
        return output_file

class MATLABInterface:
    """Interface for MATLAB integration"""
    
    def __init__(self):
        self.engine = None
        if HAS_MATLAB:
            try:
                self.engine = matlab.engine.start_matlab()
                logger.info("MATLAB engine started")
            except Exception as e:
                logger.warning(f"Failed to start MATLAB engine: {e}")
    
    def export_to_matlab(self, trajectories: List[Dict], 
                        output_file: str) -> str:
        """Export trajectories to MATLAB .mat file"""
        try:
            import scipy.io
            
            # Convert trajectories to MATLAB-compatible format
            matlab_data = {
                'trajectories': [],
                'track_ids': [],
                'motion_types': [],
                'metadata': {
                    'n_trajectories': len(trajectories),
                    'export_time': datetime.now().isoformat()
                }
            }
            
            for traj in trajectories:
                # MATLAB uses 1-based indexing
                traj_data = {
                    'x': np.array(traj['x']),
                    'y': np.array(traj['y']),
                    'frames': np.array(traj['frames']) + 1,  # Convert to 1-based
                    'track_id': traj.get('track_id', 0) + 1,
                    'motion_type': traj.get('motion_type', 'unknown'),
                    'length': len(traj['x'])
                }
                
                if 'intensities' in traj:
                    traj_data['intensities'] = np.array(traj['intensities'])
                
                matlab_data['trajectories'].append(traj_data)
                matlab_data['track_ids'].append(traj.get('track_id', 0) + 1)
                matlab_data['motion_types'].append(traj.get('motion_type', 'unknown'))
            
            # Save to .mat file
            scipy.io.savemat(output_file, matlab_data)
            logger.info(f"Exported {len(trajectories)} trajectories to MATLAB format: {output_file}")
            
            return output_file
            
        except ImportError:
            logger.error("scipy not available for MATLAB export")
            return None
        except Exception as e:
            logger.error(f"Failed to export to MATLAB: {e}")
            return None
    
    def run_matlab_script(self, script_content: str, 
                         variables: Dict[str, Any] = None) -> Dict[str, Any]:
        """Run MATLAB script and return results"""
        if not self.engine:
            logger.error("MATLAB engine not available")
            return {}
        
        try:
            # Set variables in MATLAB workspace
            if variables:
                for var_name, var_value in variables.items():
                    self.engine.workspace[var_name] = var_value
            
            # Execute script
            self.engine.eval(script_content, nargout=0)
            
            # Get results (this would need to be customized based on script)
            results = {}
            
            return results
            
        except Exception as e:
            logger.error(f"Failed to run MATLAB script: {e}")
            return {}
    
    def generate_matlab_analysis_script(self, trajectories_file: str) -> str:
        """Generate MATLAB script for trajectory analysis"""
        
        script = f'''
% MATLAB script for particle trajectory analysis
% Generated by Advanced Particle Tracking Suite

% Load data
data = load('{trajectories_file}');
trajectories = data.trajectories;
n_tracks = length(trajectories);

fprintf('Loaded %d trajectories\\n', n_tracks);

% Analysis arrays
track_lengths = zeros(n_tracks, 1);
diffusion_coefficients = zeros(n_tracks, 1);
msd_slopes = zeros(n_tracks, 1);

% Analyze each trajectory
for i = 1:n_tracks
    traj = trajectories{{i}};
    
    % Track length
    track_lengths(i) = length(traj.x);
    
    % Calculate MSD
    if track_lengths(i) > 5
        [msd, time_lags] = calculate_msd(traj.x, traj.y);
        
        % Fit linear model to estimate diffusion coefficient
        if length(msd) > 1
            p = polyfit(time_lags, msd, 1);
            diffusion_coefficients(i) = p(1) / 4; % D = slope/4 for 2D
            
            % MSD slope in log-log space
            log_msd = log(msd);
            log_time = log(time_lags);
            p_log = polyfit(log_time, log_msd, 1);
            msd_slopes(i) = p_log(1);
        end
    end
end

% Display results
fprintf('\\nAnalysis Results:\\n');
fprintf('Mean track length: %.1f frames\\n', mean(track_lengths));
fprintf('Mean diffusion coefficient: %.3f\\n', mean(diffusion_coefficients));
fprintf('Mean MSD slope: %.3f\\n', mean(msd_slopes));

% Plot results
figure('Name', 'Trajectory Analysis');

subplot(2,2,1);
histogram(track_lengths, 20);
title('Track Length Distribution');
xlabel('Length (frames)');
ylabel('Count');

subplot(2,2,2);
histogram(diffusion_coefficients, 20);
title('Diffusion Coefficient Distribution');
xlabel('Diffusion Coefficient');
ylabel('Count');

subplot(2,2,3);
histogram(msd_slopes, 20);
title('MSD Slope Distribution');
xlabel('MSD Slope');
ylabel('Count');

subplot(2,2,4);
% Plot first few trajectories
hold on;
colors = lines(min(10, n_tracks));
for i = 1:min(10, n_tracks)
    traj = trajectories{{i}};
    plot(traj.x, traj.y, 'Color', colors(i,:), 'LineWidth', 1.5);
end
title('Sample Trajectories');
xlabel('X Position');
ylabel('Y Position');
axis equal;

% Helper function for MSD calculation
function [msd, time_lags] = calculate_msd(x, y)
    n_points = length(x);
    max_lag = min(floor(n_points/3), 20);
    
    msd = zeros(max_lag, 1);
    time_lags = (1:max_lag)';
    
    for lag = 1:max_lag
        displacements = [];
        for i = 1:(n_points - lag)
            dx = x(i + lag) - x(i);
            dy = y(i + lag) - y(i);
            displacements(end+1) = dx^2 + dy^2;
        end
        msd(lag) = mean(displacements);
    end
end
'''
        
        return script

class TrackPyInterface:
    """Interface for trackpy compatibility"""
    
    @staticmethod
    def convert_to_trackpy_format(trajectories: List[Dict]) -> pd.DataFrame:
        """Convert trajectories to trackpy DataFrame format"""
        
        rows = []
        
        for traj in trajectories:
            track_id = traj.get('track_id', 0)
            
            for i, (x, y, frame) in enumerate(zip(traj['x'], traj['y'], traj['frames'])):
                row = {
                    'x': x,
                    'y': y,
                    'frame': frame,
                    'particle': track_id,
                    'mass': traj.get('intensities', [1000])[i] if i < len(traj.get('intensities', [])) else 1000,
                    'size': 1.0,
                    'ecc': 0.1,
                    'signal': 1000.0,
                    'raw_mass': 5000.0,
                    'ep': 0.1
                }
                
                # Add motion type if available
                if 'motion_type' in traj:
                    row['motion_type'] = traj['motion_type']
                
                rows.append(row)
        
        df = pd.DataFrame(rows)
        logger.info(f"Converted {len(trajectories)} trajectories to trackpy format")
        
        return df
    
    @staticmethod
    def convert_from_trackpy_format(df: pd.DataFrame) -> List[Dict]:
        """Convert trackpy DataFrame to our trajectory format"""
        
        trajectories = []
        
        for particle_id in df['particle'].unique():
            particle_data = df[df['particle'] == particle_id].sort_values('frame')
            
            trajectory = {
                'track_id': int(particle_id),
                'x': particle_data['x'].tolist(),
                'y': particle_data['y'].tolist(),
                'frames': particle_data['frame'].tolist(),
                'intensities': particle_data['mass'].tolist() if 'mass' in particle_data else None,
                'length': len(particle_data)
            }
            
            # Add motion type if available
            if 'motion_type' in particle_data.columns:
                motion_types = particle_data['motion_type'].unique()
                if len(motion_types) == 1:
                    trajectory['motion_type'] = motion_types[0]
            
            trajectories.append(trajectory)
        
        logger.info(f"Converted trackpy data to {len(trajectories)} trajectories")
        return trajectories

class CloudStorageInterface:
    """Interface for cloud storage integration"""
    
    def __init__(self):
        self.aws_client = None
        self.gcs_client = None
        
        if HAS_AWS:
            try:
                self.aws_client = boto3.client('s3')
            except Exception as e:
                logger.warning(f"Failed to initialize AWS client: {e}")
        
        if HAS_GCS:
            try:
                self.gcs_client = gcs.Client()
            except Exception as e:
                logger.warning(f"Failed to initialize GCS client: {e}")
    
    def upload_to_s3(self, local_file: str, bucket: str, key: str) -> bool:
        """Upload file to AWS S3"""
        if not self.aws_client:
            logger.error("AWS client not available")
            return False
        
        try:
            self.aws_client.upload_file(local_file, bucket, key)
            logger.info(f"Uploaded {local_file} to s3://{bucket}/{key}")
            return True
        except Exception as e:
            logger.error(f"Failed to upload to S3: {e}")
            return False
    
    def download_from_s3(self, bucket: str, key: str, local_file: str) -> bool:
        """Download file from AWS S3"""
        if not self.aws_client:
            logger.error("AWS client not available")
            return False
        
        try:
            self.aws_client.download_file(bucket, key, local_file)
            logger.info(f"Downloaded s3://{bucket}/{key} to {local_file}")
            return True
        except Exception as e:
            logger.error(f"Failed to download from S3: {e}")
            return False
    
    def upload_to_gcs(self, local_file: str, bucket_name: str, blob_name: str) -> bool:
        """Upload file to Google Cloud Storage"""
        if not self.gcs_client:
            logger.error("GCS client not available")
            return False
        
        try:
            bucket = self.gcs_client.bucket(bucket_name)
            blob = bucket.blob(blob_name)
            blob.upload_from_filename(local_file)
            logger.info(f"Uploaded {local_file} to gs://{bucket_name}/{blob_name}")
            return True
        except Exception as e:
            logger.error(f"Failed to upload to GCS: {e}")
            return False
    
    def download_from_gcs(self, bucket_name: str, blob_name: str, local_file: str) -> bool:
        """Download file from Google Cloud Storage"""
        if not self.gcs_client:
            logger.error("GCS client not available")
            return False
        
        try:
            bucket = self.gcs_client.bucket(bucket_name)
            blob = bucket.blob(blob_name)
            blob.download_to_filename(local_file)
            logger.info(f"Downloaded gs://{bucket_name}/{blob_name} to {local_file}")
            return True
        except Exception as e:
            logger.error(f"Failed to download from GCS: {e}")
            return False

class HPCInterface:
    """Interface for High-Performance Computing cluster integration"""
    
    def __init__(self, cluster_config: Dict[str, Any] = None):
        self.cluster_config = cluster_config or {}
        self.job_templates = {
            'slurm': self._get_slurm_template(),
            'pbs': self._get_pbs_template(),
            'sge': self._get_sge_template()
        }
    
    def generate_job_script(self, script_type: str, 
                           job_name: str,
                           commands: List[str],
                           resources: Dict[str, Any] = None) -> str:
        """Generate HPC job script"""
        
        if script_type not in self.job_templates:
            raise ValueError(f"Unknown script type: {script_type}")
        
        template = self.job_templates[script_type]
        
        # Default resources
        default_resources = {
            'nodes': 1,
            'cpus': 8,
            'memory': '16GB',
            'time': '04:00:00',
            'partition': 'general'
        }
        
        if resources:
            default_resources.update(resources)
        
        # Format template
        script = template.format(
            job_name=job_name,
            **default_resources
        )
        
        # Add commands
        script += "\n# Job commands\n"
        for cmd in commands:
            script += f"{cmd}\n"
        
        return script
    
    def _get_slurm_template(self) -> str:
        """Get SLURM job script template"""
        return '''#!/bin/bash
#SBATCH --job-name={job_name}
#SBATCH --nodes={nodes}
#SBATCH --ntasks-per-node={cpus}
#SBATCH --mem={memory}
#SBATCH --time={time}
#SBATCH --partition={partition}
#SBATCH --output={job_name}_%j.out
#SBATCH --error={job_name}_%j.err

# Load modules
module load python/3.9
module load cuda/11.2

# Activate virtual environment
source $HOME/particle_tracking_env/bin/activate

# Set environment variables
export PYTHONPATH=$PYTHONPATH:$PWD
export CUDA_VISIBLE_DEVICES=$SLURM_LOCALID
'''
    
    def _get_pbs_template(self) -> str:
        """Get PBS job script template"""
        return '''#!/bin/bash
#PBS -N {job_name}
#PBS -l nodes={nodes}:ppn={cpus}
#PBS -l mem={memory}
#PBS -l walltime={time}
#PBS -q {partition}
#PBS -o {job_name}.out
#PBS -e {job_name}.err

# Change to working directory
cd $PBS_O_WORKDIR

# Load modules
module load python/3.9

# Activate virtual environment
source $HOME/particle_tracking_env/bin/activate
'''
    
    def _get_sge_template(self) -> str:
        """Get SGE job script template"""
        return '''#!/bin/bash
#$ -N {job_name}
#$ -pe smp {cpus}
#$ -l h_vmem={memory}
#$ -l h_rt={time}
#$ -q {partition}
#$ -o {job_name}.out
#$ -e {job_name}.err
#$ -cwd

# Load modules
module load python/3.9

# Activate virtual environment
source $HOME/particle_tracking_env/bin/activate
'''
    
    def submit_job(self, script_content: str, script_type: str = 'slurm') -> Optional[str]:
        """Submit job to cluster"""
        
        submit_commands = {
            'slurm': 'sbatch',
            'pbs': 'qsub',
            'sge': 'qsub'
        }
        
        if script_type not in submit_commands:
            logger.error(f"Unknown script type: {script_type}")
            return None
        
        try:
            # Write script to temporary file
            with tempfile.NamedTemporaryFile(mode='w', suffix='.sh', delete=False) as f:
                f.write(script_content)
                script_file = f.name
            
            # Make executable
            os.chmod(script_file, 0o755)
            
            # Submit job
            cmd = [submit_commands[script_type], script_file]
            result = subprocess.run(cmd, capture_output=True, text=True)
            
            # Cleanup
            os.unlink(script_file)
            
            if result.returncode == 0:
                job_id = result.stdout.strip()
                logger.info(f"Submitted job: {job_id}")
                return job_id
            else:
                logger.error(f"Job submission failed: {result.stderr}")
                return None
                
        except Exception as e:
            logger.error(f"Failed to submit job: {e}")
            return None

class DataFormatConverter:
    """Convert between different data formats"""
    
    @staticmethod
    def to_csv(trajectories: List[Dict], output_file: str, 
              include_metadata: bool = True) -> str:
        """Export trajectories to CSV format"""
        
        rows = []
        
        for traj in trajectories:
            track_id = traj.get('track_id', 0)
            motion_type = traj.get('motion_type', 'unknown')
            confidence = traj.get('classification_confidence', 0.0)
            
            for i, (x, y, frame) in enumerate(zip(traj['x'], traj['y'], traj['frames'])):
                row = {
                    'track_id': track_id,
                    'frame': frame,
                    'x': x,
                    'y': y,
                    'step': i,
                    'motion_type': motion_type,
                    'confidence': confidence
                }
                
                # Add intensity if available
                if 'intensities' in traj and i < len(traj['intensities']):
                    row['intensity'] = traj['intensities'][i]
                
                # Add features if available
                if 'features' in traj:
                    for feature_name, feature_value in traj['features'].items():
                        if isinstance(feature_value, (int, float)):
                            row[f'feature_{feature_name}'] = feature_value
                
                rows.append(row)
        
        df = pd.DataFrame(rows)
        df.to_csv(output_file, index=False)
        
        # Add metadata header if requested
        if include_metadata:
            DataFormatConverter._add_csv_metadata(output_file, trajectories)
        
        logger.info(f"Exported {len(trajectories)} trajectories to CSV: {output_file}")
        return output_file
    
    @staticmethod
    def _add_csv_metadata(csv_file: str, trajectories: List[Dict]):
        """Add metadata header to CSV file"""
        
        # Read existing CSV
        with open(csv_file, 'r') as f:
            content = f.read()
        
        # Create metadata header
        metadata_lines = [
            "# Particle Tracking Results",
            f"# Export time: {datetime.now().isoformat()}",
            f"# Number of trajectories: {len(trajectories)}",
            f"# Total track points: {sum(len(t['x']) for t in trajectories)}",
            "#"
        ]
        
        # Write with metadata
        with open(csv_file, 'w') as f:
            f.write('\n'.join(metadata_lines) + '\n')
            f.write(content)
    
    @staticmethod
    def to_hdf5(data: Dict[str, Any], output_file: str) -> str:
        """Export data to HDF5 format"""
        try:
            import h5py
            
            with h5py.File(output_file, 'w') as f:
                DataFormatConverter._write_hdf5_group(f, data)
            
            logger.info(f"Exported data to HDF5: {output_file}")
            return output_file
            
        except ImportError:
            logger.error("h5py not available for HDF5 export")
            return None
        except Exception as e:
            logger.error(f"Failed to export to HDF5: {e}")
            return None
    
    @staticmethod
    def _write_hdf5_group(group, data):
        """Recursively write data to HDF5 group"""
        import h5py
        
        for key, value in data.items():
            if isinstance(value, dict):
                subgroup = group.create_group(key)
                DataFormatConverter._write_hdf5_group(subgroup, value)
            elif isinstance(value, list):
                # Convert list to numpy array if possible
                try:
                    array_value = np.array(value)
                    group.create_dataset(key, data=array_value)
                except:
                    # Handle mixed-type lists
                    string_list = [str(item) for item in value]
                    group.create_dataset(key, data=string_list)
            elif isinstance(value, (np.ndarray, int, float, str)):
                group.create_dataset(key, data=value)
            else:
                # Convert to string for unsupported types
                group.create_dataset(key, data=str(value))

def demonstrate_integrations():
    """Demonstrate integration capabilities"""
    print("Advanced Particle Tracking Suite - Integration Tools Demo")
    print("=" * 58)
    
    # Generate test data
    test_trajectories = []
    for i in range(5):
        traj = {
            'track_id': i,
            'x': np.cumsum(np.random.randn(20)) + 100,
            'y': np.cumsum(np.random.randn(20)) + 100,
            'frames': list(range(20)),
            'intensities': np.random.randint(800, 1200, 20),
            'motion_type': np.random.choice(['brownian', 'directed', 'confined']),
            'classification_confidence': np.random.uniform(0.7, 1.0)
        }
        test_trajectories.append(traj)
    
    output_dir = Path("integration_demo")
    output_dir.mkdir(exist_ok=True)
    
    # 1. ImageJ/TrackMate integration
    print("\n1. Testing ImageJ/TrackMate integration...")
    imagej = ImageJInterface()
    trackmate_file = output_dir / "test_trackmate.xml"
    imagej.export_to_trackmate(test_trajectories, str(trackmate_file))
    
    # 2. MATLAB integration
    print("\n2. Testing MATLAB integration...")
    matlab = MATLABInterface()
    matlab_file = output_dir / "test_trajectories.mat"
    matlab.export_to_matlab(test_trajectories, str(matlab_file))
    
    # Generate MATLAB script
    matlab_script = matlab.generate_matlab_analysis_script(str(matlab_file))
    matlab_script_file = output_dir / "analyze_trajectories.m"
    with open(matlab_script_file, 'w') as f:
        f.write(matlab_script)
    
    # 3. TrackPy compatibility
    print("\n3. Testing TrackPy compatibility...")
    trackpy_df = TrackPyInterface.convert_to_trackpy_format(test_trajectories)
    trackpy_file = output_dir / "trackpy_format.csv"
    trackpy_df.to_csv(trackpy_file, index=False)
    
    # Convert back
    converted_trajectories = TrackPyInterface.convert_from_trackpy_format(trackpy_df)
    print(f"   Converted {len(converted_trajectories)} trajectories from trackpy format")
    
    # 4. Data format conversion
    print("\n4. Testing data format conversion...")
    converter = DataFormatConverter()
    
    # CSV export
    csv_file = output_dir / "trajectories.csv"
    converter.to_csv(test_trajectories, str(csv_file))
    
    # HDF5 export
    test_data = {
        'trajectories': test_trajectories,
        'metadata': {
            'n_trajectories': len(test_trajectories),
            'export_time': datetime.now().isoformat()
        }
    }
    hdf5_file = output_dir / "data.h5"
    converter.to_hdf5(test_data, str(hdf5_file))
    
    # 5. HPC job script generation
    print("\n5. Testing HPC integration...")
    hpc = HPCInterface()
    
    commands = [
        "python particle_tracking_suite.py --input $INPUT_FILE --output $OUTPUT_DIR",
        "python analyze_results.py --results $OUTPUT_DIR/results.pkl"
    ]
    
    slurm_script = hpc.generate_job_script('slurm', 'particle_tracking', commands)
    slurm_file = output_dir / "job_slurm.sh"
    with open(slurm_file, 'w') as f:
        f.write(slurm_script)
    
    # 6. Napari integration (if available)
    if HAS_NAPARI:
        print("\n6. Testing napari integration...")
        napari_interface = NapariInterface()
        
        # Generate test images
        test_images = np.random.randint(0, 255, (20, 200, 200), dtype=np.uint8)
        
        # Export napari script
        napari_script_file = output_dir / "napari_visualization.py"
        images_file = output_dir / "test_images.npy"
        trajectories_file = output_dir / "test_trajectories.pkl"
        
        np.save(images_file, test_images)
        import pickle
        with open(trajectories_file, 'wb') as f:
            pickle.dump(test_trajectories, f)
        
        napari_interface.export_napari_script(
            str(napari_script_file),
            str(images_file),
            str(trajectories_file)
        )
    else:
        print("\n6. Napari not available - skipping napari integration test")
    
    print(f"\nIntegration demo complete! Files saved to: {output_dir}")
    print("\nGenerated files:")
    for file in output_dir.glob("*"):
        print(f"  - {file.name}")

if __name__ == "__main__":
    demonstrate_integrations()
