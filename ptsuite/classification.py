"""Trajectory motion classification (rule-based features; DL-MSS; aTrack).

Moved unchanged from particle_tracking_suite.py so it can be used without Qt.
"""

from typing import Dict, List

import numpy as np

from .confinement import CONFINEMENT_LEVEL_THRESHOLD, confinement_level

from .optional import (HAS_ADVANCED_ALGORITHMS, ATrackClassifier,
                       DLMSSClassifier, StandardScaler)

import logging

logger = logging.getLogger(__name__)


class TrajectoryClassifier:
    """
    Integrated trajectory classifier supporting both classical and research methods
    """

    def __init__(self):
        self.method = 'dl_mss'  # 'dl_mss', 'atrack', 'hmm', 'classical'
        self.scaler = StandardScaler()

        # Initialize research classifiers if available
        self.dl_mss_classifier = None
        self.atrack_classifier = None

        if HAS_ADVANCED_ALGORITHMS:
            try:
                self.dl_mss_classifier = DLMSSClassifier()
                self.atrack_classifier = ATrackClassifier()
                logger.info("Research classifiers initialized")
            except Exception as e:
                logger.warning(f"Failed to initialize research classifiers: {e}")

    def classify_trajectories(self, trajectories: List[Dict]) -> List[Dict]:
        """Classify trajectories using selected method with research integration"""
        try:
            if self.method == 'dl_mss' and self.dl_mss_classifier is not None:
                return self._research_dl_mss_classification(trajectories)
            elif self.method == 'atrack' and self.atrack_classifier is not None:
                return self._research_atrack_classification(trajectories)
            elif self.method == 'hmm':
                return self._hmm_classification(trajectories)
            else:
                return self._enhanced_classical_classification(trajectories)
        except Exception as e:
            logger.error(f"Trajectory classification failed: {e}")
            return trajectories

    def _research_dl_mss_classification(self, trajectories: List[Dict]) -> List[Dict]:
        """Use actual DL-MSS research implementation"""
        logger.info(f"Classifying {len(trajectories)} trajectories using DL-MSS...")
        try:
            classified = self.dl_mss_classifier.classify_trajectories(trajectories)
            logger.info("DL-MSS classification completed")
            return classified
        except Exception as e:
            logger.error(f"DL-MSS classification failed: {e}")
            return self._enhanced_classical_classification(trajectories)

    def _research_atrack_classification(self, trajectories: List[Dict]) -> List[Dict]:
        """Use actual aTrack research implementation"""
        logger.info(f"Classifying {len(trajectories)} trajectories using aTrack...")
        classified_trajectories = []

        for traj in trajectories:
            try:
                result = self.atrack_classifier.classify_trajectory(traj)
                enhanced_traj = traj.copy()
                enhanced_traj.update(result)
                # aTrack reports 'confidence'; the analysis reads 'classification_confidence'
                enhanced_traj['classification_confidence'] = result.get('confidence', 0.0)
                classified_trajectories.append(enhanced_traj)
            except Exception as e:
                logger.warning(f"aTrack classification failed for trajectory: {e}")
                classical_result = self._classify_single_trajectory(traj)
                enhanced_traj = traj.copy()
                enhanced_traj.update(classical_result)
                classified_trajectories.append(enhanced_traj)

        logger.info("aTrack classification completed")
        return classified_trajectories

    def _enhanced_classical_classification(self, trajectories: List[Dict]) -> List[Dict]:
        """Enhanced classical classification with improved features"""
        for traj in trajectories:
            if len(traj['x']) >= 10:  # Minimum length for reliable classification
                features = self._extract_enhanced_trajectory_features(traj)
                motion_type = self._classify_by_enhanced_rules(features)

                traj['motion_type'] = motion_type
                traj['classification_confidence'] = features.get('confidence', 0.8)
                traj['features'] = features
            else:
                traj['motion_type'] = 'undetermined'
                traj['classification_confidence'] = 0.0

        return trajectories

    def _extract_enhanced_trajectory_features(self, trajectory: Dict) -> Dict:
        """Extract comprehensive trajectory features with research insights"""
        x = np.array(trajectory['x'])
        y = np.array(trajectory['y'])

        if len(x) < 3:
            return {'confidence': 0.0}

        # Calculate displacements
        dx = np.diff(x)
        dy = np.diff(y)
        displacements = np.sqrt(dx**2 + dy**2)

        # Enhanced MSD calculation with multiple time lags
        msd_values = []
        for lag in range(1, min(len(x), 15)):
            if lag < len(x):
                msd = np.mean([(x[i+lag] - x[i])**2 + (y[i+lag] - y[i])**2
                              for i in range(len(x) - lag)])
                msd_values.append(msd)

        # MSD slope analysis (anomalous diffusion exponent)
        if len(msd_values) > 2:
            time_lags = np.arange(1, len(msd_values) + 1)
            try:
                msd_slope, msd_intercept = np.polyfit(np.log(time_lags), np.log(np.array(msd_values) + 1e-10), 1)
            except:
                msd_slope = 1.0
                msd_intercept = 0.0
        else:
            msd_slope = 1.0
            msd_intercept = 0.0

        # Early (lags 1-4) and late (lags 7-14) MSD slopes: a plateau (confinement)
        # makes the late slope much smaller than the early one; subdiffusion keeps it.
        msd_slope_early = self._loglog_slope(msd_values, 1, 4)
        msd_slope_late = self._loglog_slope(msd_values, 7, 14)

        # Angular analysis
        angles = np.arctan2(dy, dx)
        angle_changes = np.diff(angles)
        angle_changes = (angle_changes + np.pi) % (2 * np.pi) - np.pi  # Wrap to [-π, π]

        # Displacement statistics
        displacement_mean = np.mean(displacements) if len(displacements) > 0 else 0
        displacement_std = np.std(displacements) if len(displacements) > 0 else 0
        displacement_cv = displacement_std / (displacement_mean + 1e-6)  # Coefficient of variation

        # Velocity analysis
        if len(trajectory['frames']) > 1:
            dt = np.diff(trajectory['frames'])
            dt = np.maximum(dt, 1)  # Prevent division by zero
            velocities = displacements / dt
            velocity_mean = np.mean(velocities)
            velocity_std = np.std(velocities)
            velocity_autocorr = np.corrcoef(velocities[:-1], velocities[1:])[0,1] if len(velocities) > 2 else 0
        else:
            velocity_mean = velocity_std = velocity_autocorr = 0

        # Confinement analysis
        track_length = np.sum(displacements)
        end_to_end = np.sqrt((x[-1] - x[0])**2 + (y[-1] - y[0])**2)
        confinement_ratio = end_to_end / (track_length + 1e-6)

        # Gyration radius and center of mass
        centroid_x, centroid_y = np.mean(x), np.mean(y)
        gyration_radius = np.sqrt(np.mean((x - centroid_x)**2 + (y - centroid_y)**2))

        # Turning angle analysis
        turning_angles = []
        for i in range(1, len(angles)):
            turn = angle_changes[i-1]
            turning_angles.append(abs(turn))

        mean_turning_angle = np.mean(turning_angles) if turning_angles else 0

        # Directional persistence
        if len(dx) > 0:
            net_displacement = np.sqrt((x[-1] - x[0])**2 + (y[-1] - y[0])**2)
            total_distance = np.sum(displacements)
            directional_persistence = net_displacement / (total_distance + 1e-6)
        else:
            directional_persistence = 0

        # Efficiency and straightness
        efficiency = confinement_ratio  # Same as confinement ratio

        # Asphericity (measure of anisotropy)
        positions = np.column_stack([x - centroid_x, y - centroid_y])
        if len(positions) > 2:
            cov_matrix = np.cov(positions.T)
            eigenvals = np.linalg.eigvalsh(cov_matrix)  # symmetric: real eigenvalues
            eigenvals = np.sort(eigenvals)[::-1]  # Sort descending
            if eigenvals[1] > 0:
                asphericity = float((eigenvals[0] - eigenvals[1]) / (eigenvals[0] + eigenvals[1]))
            else:
                asphericity = 1.0
        else:
            asphericity = 0.0

        features = {
            'msd_slope': msd_slope,
            'msd_intercept': msd_intercept,
            'msd_slope_early': msd_slope_early,
            'msd_slope_late': msd_slope_late,
            'confinement_level': confinement_level(trajectory['frames'], x, y),
            'displacement_mean': displacement_mean,
            'displacement_std': displacement_std,
            'displacement_cv': displacement_cv,
            'velocity_mean': velocity_mean,
            'velocity_std': velocity_std,
            'velocity_autocorr': velocity_autocorr,
            'confinement_ratio': confinement_ratio,
            'gyration_radius': gyration_radius,
            'track_length': len(x),
            'straightness': confinement_ratio,
            'efficiency': efficiency,
            'directional_persistence': directional_persistence,
            'angle_variance': np.var(angle_changes) if len(angle_changes) > 0 else 0,
            'mean_turning_angle': mean_turning_angle,
            'asphericity': asphericity,
            'confidence': min(1.0, len(x) / 20.0)  # Confidence based on track length
        }

        return features

    @staticmethod
    def _loglog_slope(msd_values: List[float], first_lag: int, last_lag: int) -> float:
        """Slope of log(MSD) against log(lag) over lags first_lag..last_lag (NaN if fewer than 3 lags)."""
        lags = np.arange(1, len(msd_values) + 1)
        sel = (lags >= first_lag) & (lags <= last_lag)
        if sel.sum() < 3:
            return float('nan')
        return float(np.polyfit(np.log(lags[sel]), np.log(np.array(msd_values)[sel] + 1e-10), 1)[0])

    def _classify_by_enhanced_rules(self, features: Dict) -> str:
        """Enhanced rule-based motion classification using research insights"""
        msd_slope = features.get('msd_slope', 1.0)
        confinement_ratio = features.get('confinement_ratio', 0.5)
        directional_persistence = features.get('directional_persistence', 0.5)
        velocity_autocorr = features.get('velocity_autocorr', 0.0)
        asphericity = features.get('asphericity', 0.0)
        displacement_cv = features.get('displacement_cv', 1.0)

        # Enhanced classification rules based on research literature

        # Directed motion: high MSD slope, high directional persistence, high velocity autocorr
        if (msd_slope > 1.2 and directional_persistence > 0.6) or \
           (velocity_autocorr > 0.3 and directional_persistence > 0.4):
            return 'directed'

        # Anomalous subdiffusion: very low MSD slope, but the MSD keeps rising (no plateau):
        # late-lag slope above 0.15 and not much below the early-lag slope. Checked before
        # confinement, whose rule would otherwise catch every slope < 0.7.
        msd_slope_early = features.get('msd_slope_early', np.nan)
        msd_slope_late = features.get('msd_slope_late', np.nan)
        if msd_slope < 0.6 and msd_slope_late > 0.15 and msd_slope_early - msd_slope_late < 0.3:
            return 'anomalous'

        # Confined motion (length-independent criteria; straightness, used before, is below 0.2
        # for most free Brownian tracks of 40+ points):
        #  - Saxton/Simson confinement level above 3.16 (ptsuite/confinement.py), or
        #  - an MSD plateau: late-lag slope below 0.4 and more than 0.4 below the early-lag slope, or
        #  - a flat MSD (overall slope below 0.3) that the subdiffusion rule above did not claim.
        if features.get('confinement_level', np.nan) > CONFINEMENT_LEVEL_THRESHOLD or \
           (msd_slope_late < 0.4 and msd_slope_early - msd_slope_late > 0.4) or msd_slope < 0.3:
            return 'confined'

        # Anomalous superdiffusion: high MSD slope without strong directionality
        if msd_slope > 1.4 and directional_persistence < 0.4:
            return 'anomalous'

        # Normal Brownian: MSD slope ≈ 1, moderate confinement ratio
        if 0.8 <= msd_slope <= 1.2 and 0.3 <= confinement_ratio <= 0.7:
            return 'brownian'

        # Mixed or complex motion
        if displacement_cv > 2.0:  # High variability suggests mixed motion
            return 'mixed'

        # Default to brownian for ambiguous cases
        return 'brownian'

    def _classify_single_trajectory(self, trajectory: Dict) -> Dict:
        """Classify single trajectory using enhanced classical methods"""
        features = self._extract_enhanced_trajectory_features(trajectory)
        motion_type = self._classify_by_enhanced_rules(features)

        return {
            'motion_type': motion_type,
            'classification_confidence': features.get('confidence', 0.8),
            'features': features
        }

    def _hmm_classification(self, trajectories: List[Dict]) -> List[Dict]:
        """Hidden Markov Model classification (simplified implementation)"""
        # For now, use enhanced classical as placeholder
        return self._enhanced_classical_classification(trajectories)

    def set_method(self, method: str):
        """Set classification method"""
        self.method = method
        logger.info(f"Classification method set to: {method}")

    def get_population_analysis(self, trajectories: List[Dict]) -> Dict:
        """Get population analysis using research methods when available"""
        if self.method == 'atrack' and self.atrack_classifier is not None:
            try:
                return self.atrack_classifier.analyze_population(trajectories)
            except Exception as e:
                logger.error(f"aTrack population analysis failed: {e}")

        # Fallback analysis
        motion_types = [t.get('motion_type', 'undetermined') for t in trajectories]
        confidences = [t.get('classification_confidence', 0.0) for t in trajectories]

        from collections import Counter
        motion_counts = Counter(motion_types)
        total_tracks = len(trajectories)

        return {
            'population_analysis': {
                'total_trajectories': total_tracks,
                'motion_type_counts': dict(motion_counts),
                'motion_type_fractions': {k: v/total_tracks for k, v in motion_counts.items()},
                'mean_classification_confidence': np.mean(confidences) if confidences else 0.0,
                'dominant_motion_type': max(motion_counts.items(), key=lambda x: x[1])[0] if motion_counts else 'none'
            }
        }
