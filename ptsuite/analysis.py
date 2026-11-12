"""Population analysis of classified trajectories.

Moved unchanged from particle_tracking_suite.py so it can be used without Qt.
"""

from typing import Dict, List

import numpy as np


class AnalysisEngine:
    """Enhanced analysis engine with research-grade capabilities"""

    def __init__(self):
        self.analysis_params = {
            'time_resolution': 1.0,  # seconds
            'pixel_size': 0.1,  # microns
            'bootstrap_samples': 1000
        }

    def analyze_trajectories(self, trajectories: List[Dict]) -> Dict:
        """Perform comprehensive trajectory analysis with research enhancements"""
        if not trajectories:
            return {}

        analysis_results = {
            'summary': self._calculate_enhanced_summary_statistics(trajectories),
            'diffusion': self._analyze_enhanced_diffusion(trajectories),
            'motion_states': self._analyze_enhanced_motion_states(trajectories),
            'population': self._analyze_population_dynamics(trajectories),
            'spatial': self._analyze_spatial_distribution(trajectories),
            'physics': self._analyze_physics_parameters(trajectories),
            'quality': self._analyze_data_quality(trajectories)
        }

        return analysis_results

    def _calculate_enhanced_summary_statistics(self, trajectories: List[Dict]) -> Dict:
        """Calculate comprehensive summary statistics"""
        track_lengths = [len(traj['x']) for traj in trajectories]
        total_particles = sum(track_lengths)

        # Enhanced metrics
        intensities = []
        masses = []
        confidences = []

        for traj in trajectories:
            intensities.extend(traj.get('intensities', []))
            masses.extend(traj.get('masses', []))
            confidences.extend(traj.get('confidences', []))

        return {
            'total_tracks': len(trajectories),
            'total_localizations': total_particles,
            'mean_track_length': np.mean(track_lengths),
            'median_track_length': np.median(track_lengths),
            'track_length_std': np.std(track_lengths),
            'min_track_length': np.min(track_lengths),
            'max_track_length': np.max(track_lengths),
            'mean_intensity': np.mean(intensities) if intensities else 0,
            'std_intensity': np.std(intensities) if intensities else 0,
            'mean_mass': np.mean(masses) if masses else 0,
            'mean_confidence': np.mean(confidences) if confidences else 0,
            # tracks whose mean detection confidence exceeds 0.8, and the localisations above 0.8
            'high_confidence_tracks': sum(1 for traj in trajectories
                                          if traj.get('confidences') and np.mean(traj['confidences']) > 0.8),
            'high_confidence_localizations': sum(1 for c in confidences if c > 0.8)
        }

    def _analyze_enhanced_diffusion(self, trajectories: List[Dict]) -> Dict:
        """Enhanced diffusion analysis with research insights"""
        diffusion_coefficients = []
        msd_slopes = []
        anomaly_exponents = []

        for traj in trajectories:
            # Extract from research methods first
            if 'physics_parameters' in traj:
                params = traj['physics_parameters']
                if 'diffusion_coefficient' in params:
                    diffusion_coefficients.append(params['diffusion_coefficient'])
                if 'anomaly_exponent' in params:
                    anomaly_exponents.append(params['anomaly_exponent'])
            elif 'parameters' in traj:
                params = traj['parameters']
                if 'diffusion_coefficient' in params:
                    diffusion_coefficients.append(params['diffusion_coefficient'])

            # Extract from classical analysis
            if 'features' in traj:
                features = traj['features']
                if 'msd_slope' in features:
                    msd_slopes.append(features['msd_slope'])

                # Estimate diffusion coefficient from displacement
                if 'displacement_mean' in features and 'displacement_mean' not in diffusion_coefficients:
                    D = features['displacement_mean']**2 / (4 * self.analysis_params['time_resolution'])
                    diffusion_coefficients.append(D)

        return {
            'mean_diffusion_coefficient': np.mean(diffusion_coefficients) if diffusion_coefficients else 0,
            'std_diffusion_coefficient': np.std(diffusion_coefficients) if diffusion_coefficients else 0,
            'median_diffusion_coefficient': np.median(diffusion_coefficients) if diffusion_coefficients else 0,
            'mean_msd_slope': np.mean(msd_slopes) if msd_slopes else 0,
            'std_msd_slope': np.std(msd_slopes) if msd_slopes else 0,
            'mean_anomaly_exponent': np.mean(anomaly_exponents) if anomaly_exponents else 0,
            'diffusion_coefficients': diffusion_coefficients,
            'msd_slopes': msd_slopes,
            'anomaly_exponents': anomaly_exponents,
            'n_diffusion_measurements': len(diffusion_coefficients)
        }

    def _analyze_enhanced_motion_states(self, trajectories: List[Dict]) -> Dict:
        """Enhanced motion state analysis"""
        motion_types = {}
        confidences_by_type = {}
        method_usage = {}

        for traj in trajectories:
            motion_type = traj.get('motion_type', 'undetermined')
            confidence = traj.get('classification_confidence', 0.0)

            # Track which method was used
            method = 'classical'
            if traj.get('atrack_analysis'):
                method = 'aTrack'
            elif traj.get('dl_mss_analysis'):
                method = 'DL-MSS'
            elif traj.get('spinn_analysis'):
                method = 'SPINN'

            motion_types[motion_type] = motion_types.get(motion_type, 0) + 1
            method_usage[method] = method_usage.get(method, 0) + 1

            if motion_type not in confidences_by_type:
                confidences_by_type[motion_type] = []
            confidences_by_type[motion_type].append(confidence)

        total_tracks = len(trajectories)
        motion_fractions = {k: v/total_tracks for k, v in motion_types.items()}

        # Calculate confidence statistics by type
        confidence_stats = {}
        for motion_type, confs in confidences_by_type.items():
            confidence_stats[motion_type] = {
                'mean': np.mean(confs),
                'std': np.std(confs),
                'min': np.min(confs),
                'max': np.max(confs)
            }

        return {
            'motion_counts': motion_types,
            'motion_fractions': motion_fractions,
            'confidence_by_type': confidence_stats,
            'method_usage': method_usage,
            'dominant_motion': max(motion_types.items(), key=lambda x: x[1])[0] if motion_types else 'none',
            'high_confidence_tracks': sum(1 for t in trajectories if t.get('classification_confidence', 0) > 0.8)
        }

    def _analyze_physics_parameters(self, trajectories: List[Dict]) -> Dict:
        """Analyze physics parameters from research methods"""
        physics_data = {
            'diffusion_coefficients': [],
            'drift_velocities': [],
            'drift_speeds': [],
            'confinement_radii': [],
            'spring_constants': [],
            'anomaly_exponents': []
        }

        for traj in trajectories:
            # Extract from SPINN results
            if 'physics_parameters' in traj:
                params = traj['physics_parameters']
                if 'diffusion_coefficient' in params:
                    physics_data['diffusion_coefficients'].append(params['diffusion_coefficient'])
                if 'drift_speed' in params:
                    physics_data['drift_speeds'].append(params['drift_speed'])
                if 'anomaly_exponent' in params:
                    physics_data['anomaly_exponents'].append(params['anomaly_exponent'])

            # Extract from aTrack results
            if 'parameters' in traj:
                params = traj['parameters']
                if 'diffusion_coefficient' in params:
                    physics_data['diffusion_coefficients'].append(params['diffusion_coefficient'])
                if 'velocity_magnitude' in params:
                    physics_data['drift_speeds'].append(params['velocity_magnitude'])
                if 'confinement_radius' in params:
                    physics_data['confinement_radii'].append(params['confinement_radius'])
                if 'spring_constant' in params:
                    physics_data['spring_constants'].append(params['spring_constant'])

        # Calculate statistics
        stats = {}
        for param_name, values in physics_data.items():
            if values:
                stats[param_name] = {
                    'mean': np.mean(values),
                    'std': np.std(values),
                    'median': np.median(values),
                    'min': np.min(values),
                    'max': np.max(values),
                    'count': len(values)
                }
            else:
                stats[param_name] = {'count': 0}

        return stats

    def _analyze_data_quality(self, trajectories: List[Dict]) -> Dict:
        """Analyze data quality metrics"""
        short_tracks = sum(1 for t in trajectories if len(t['x']) < 5)
        medium_tracks = sum(1 for t in trajectories if 5 <= len(t['x']) < 15)
        long_tracks = sum(1 for t in trajectories if len(t['x']) >= 15)

        # Confidence distribution
        confidences = [t.get('classification_confidence', 0) for t in trajectories]
        high_conf = sum(1 for c in confidences if c > 0.8)
        medium_conf = sum(1 for c in confidences if 0.5 < c <= 0.8)
        low_conf = sum(1 for c in confidences if c <= 0.5)

        return {
            'track_length_distribution': {
                'short_tracks': short_tracks,
                'medium_tracks': medium_tracks,
                'long_tracks': long_tracks
            },
            'confidence_distribution': {
                'high_confidence': high_conf,
                'medium_confidence': medium_conf,
                'low_confidence': low_conf
            },
            'overall_quality_score': (long_tracks + 0.5 * medium_tracks) / len(trajectories) if trajectories else 0
        }

    def _analyze_population_dynamics(self, trajectories: List[Dict]) -> Dict:
        """Analyze population-level dynamics"""
        all_frames = []
        for traj in trajectories:
            all_frames.extend(traj.get('frames', []))

        if not all_frames:
            return {}

        frame_counts = {}
        for frame in all_frames:
            frame_counts[frame] = frame_counts.get(frame, 0) + 1

        # Calculate temporal statistics
        frame_numbers = list(frame_counts.keys())
        particle_counts = list(frame_counts.values())

        return {
            'frames_analyzed': len(set(all_frames)),
            'mean_particles_per_frame': np.mean(particle_counts),
            'std_particles_per_frame': np.std(particle_counts),
            'min_particles_per_frame': np.min(particle_counts),
            'max_particles_per_frame': np.max(particle_counts),
            'frame_counts': frame_counts,
            'total_frame_span': max(frame_numbers) - min(frame_numbers) + 1 if frame_numbers else 0
        }

    def _analyze_spatial_distribution(self, trajectories: List[Dict]) -> Dict:
        """Analyze spatial distribution of particles"""
        all_x, all_y = [], []
        track_centers = []

        for traj in trajectories:
            traj_x = traj['x']
            traj_y = traj['y']
            all_x.extend(traj_x)
            all_y.extend(traj_y)

            # Track center
            track_centers.append((np.mean(traj_x), np.mean(traj_y)))

        if not all_x:
            return {}

        # Calculate spatial statistics
        center_x, center_y = np.mean(all_x), np.mean(all_y)

        # Track center distribution
        center_distances = [np.sqrt((cx - center_x)**2 + (cy - center_y)**2) for cx, cy in track_centers]

        return {
            'spatial_extent_x': np.max(all_x) - np.min(all_x),
            'spatial_extent_y': np.max(all_y) - np.min(all_y),
            'centroid_x': center_x,
            'centroid_y': center_y,
            'position_std_x': np.std(all_x),
            'position_std_y': np.std(all_y),
            'mean_track_center_distance': np.mean(center_distances),
            'std_track_center_distance': np.std(center_distances),
            'density': len(trajectories) / ((np.max(all_x) - np.min(all_x)) * (np.max(all_y) - np.min(all_y))) if len(set(all_x)) > 1 else 0
        }
