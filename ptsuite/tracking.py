"""Particle linking (classical greedy nearest-neighbour with memory; SPINN).

Moved unchanged from particle_tracking_suite.py so it can be used without Qt.
"""

from typing import Dict, List, Tuple

import numpy as np

from .optional import HAS_ADVANCED_ALGORITHMS, SPINNTracker

import logging

logger = logging.getLogger(__name__)


class ParticleTracker:
    """
    Integrated particle tracker supporting both classical and research methods
    """

    def __init__(self):
        self.method = 'spinn'  # 'spinn', 'deep_spt', 'classical'
        self.tracking_params = {
            'max_displacement': 10.0,
            'memory': 3,
            'adaptive': True,
            'sequence_length': 10
        }

        # Initialize research tracker if available
        self.spinn_tracker = None
        if HAS_ADVANCED_ALGORITHMS:
            try:
                self.spinn_tracker = SPINNTracker()
                logger.info("SPINN tracker initialized")
            except Exception as e:
                logger.warning(f"Failed to initialize SPINN: {e}")

    def track_particles(self, particle_frames: List[List[Dict]]) -> List[Dict]:
        """Track particles using selected method with research integration"""
        try:
            if self.method == 'spinn' and self.spinn_tracker is not None:
                return self._research_spinn_tracking(particle_frames)
            elif self.method == 'deep_spt':
                return self._deep_spt_tracking(particle_frames)
            else:
                return self._classical_tracking(particle_frames)
        except Exception as e:
            logger.error(f"Particle tracking failed: {e}")
            return []

    def _research_spinn_tracking(self, particle_frames: List[List[Dict]]) -> List[Dict]:
        """Use actual SPINN research implementation"""
        # First get classical trajectories
        classical_trajectories = self._classical_tracking(particle_frames)

        if not classical_trajectories:
            return []

        # Train SPINN if not already trained
        if not self.spinn_tracker.is_trained:
            logger.info("Training SPINN tracker...")
            try:
                self.spinn_tracker.train_spinn(classical_trajectories[:20], epochs=30)  # Limit for speed
            except Exception as e:
                logger.error(f"SPINN training failed: {e}")
                return classical_trajectories

        # Enhance trajectories with SPINN analysis
        enhanced_trajectories = []
        for traj in classical_trajectories:
            try:
                spinn_result = self.spinn_tracker.analyze_trajectory(traj)
                enhanced_traj = traj.copy()
                enhanced_traj.update(spinn_result)
                enhanced_trajectories.append(enhanced_traj)
            except Exception as e:
                logger.warning(f"SPINN analysis failed for trajectory: {e}")
                enhanced_trajectories.append(traj)

        logger.info(f"SPINN enhanced {len(enhanced_trajectories)} trajectories")
        return enhanced_trajectories

    def _deep_spt_tracking(self, particle_frames: List[List[Dict]]) -> List[Dict]:
        """DeepSPT-inspired tracking algorithm"""
        return self._classical_tracking(particle_frames)  # Use enhanced classical for now

    @staticmethod
    def _new_track(track_id: int, particle: Dict, frame_idx: int) -> Dict:
        return {
            'track_id': track_id,
            'x': [particle['x']],
            'y': [particle['y']],
            'frames': [frame_idx],
            'intensities': [particle['intensity']],
            'masses': [particle.get('mass', 0)],
            'confidences': [particle.get('confidence', 0.8)],
            'last_seen': frame_idx
        }

    def _classical_tracking(self, particle_frames: List[List[Dict]]) -> List[Dict]:
        """Enhanced classical tracking with memory and adaptive features.

        Greedy lowest-cost assignment frame to frame (cost = distance, up to
        max_displacement, weighted by relative intensity change). A track that
        is not seen for more than `memory` frames is closed; closed tracks are
        returned together with those still open at the end (length >= 2),
        ordered by track_id.
        """
        if len(particle_frames) < 2:
            return []

        next_track_id = 0
        finished_tracks = []

        # Initialize tracks from first frame
        active_tracks = {}
        for particle in particle_frames[0]:
            active_tracks[next_track_id] = self._new_track(next_track_id, particle, 0)
            next_track_id += 1

        # Track through subsequent frames
        for frame_idx in range(1, len(particle_frames)):
            frame_particles = particle_frames[frame_idx]
            new_tracks = {}
            used_particles = set()

            if frame_particles and active_tracks:
                # Calculate cost matrix for assignment
                cost_matrix = self._calculate_cost_matrix(
                    list(active_tracks.values()), frame_particles, frame_idx
                )

                # Assignment using greedy algorithm
                assignments = self._hungarian_assignment(cost_matrix)

                # Update tracks
                track_ids = list(active_tracks.keys())

                for track_idx, particle_idx in assignments:
                    if track_idx < len(track_ids) and particle_idx < len(frame_particles):
                        track_id = track_ids[track_idx]
                        particle = frame_particles[particle_idx]

                        # Update existing track
                        track = active_tracks[track_id]
                        track['x'].append(particle['x'])
                        track['y'].append(particle['y'])
                        track['frames'].append(frame_idx)
                        track['intensities'].append(particle['intensity'])
                        track['masses'].append(particle.get('mass', 0))
                        track['confidences'].append(particle.get('confidence', 0.8))
                        track['last_seen'] = frame_idx
                        new_tracks[track_id] = track
                        used_particles.add(particle_idx)

            # Create new tracks for unassigned particles
            for i, particle in enumerate(frame_particles):
                if i not in used_particles:
                    new_tracks[next_track_id] = self._new_track(next_track_id, particle, frame_idx)
                    next_track_id += 1

            # Keep unmatched tracks within memory; close the others
            for track_id, track in active_tracks.items():
                if track_id in new_tracks:
                    continue
                if frame_idx - track['last_seen'] <= self.tracking_params['memory']:
                    new_tracks[track_id] = track
                else:
                    finished_tracks.append(track)

            active_tracks = new_tracks

        # Convert to final trajectory format
        final_trajectories = []
        all_tracks = sorted(finished_tracks + list(active_tracks.values()),
                            key=lambda t: t['track_id'])
        for track in all_tracks:
            if len(track['x']) >= 2:  # Minimum track length
                trajectory = {
                    'track_id': track['track_id'],
                    'x': track['x'],
                    'y': track['y'],
                    'frames': track['frames'],
                    'intensities': track['intensities'],
                    'masses': track['masses'],
                    'confidences': track['confidences'],
                    'length': len(track['x'])
                }
                final_trajectories.append(trajectory)

        return final_trajectories

    def _calculate_cost_matrix(self, tracks: List[Dict], particles: List[Dict], frame_idx: int) -> np.ndarray:
        """Calculate cost matrix for track-particle assignment"""
        cost_matrix = np.full((len(tracks), len(particles)), np.inf)

        for i, track in enumerate(tracks):
            if track['x']:
                last_x, last_y = track['x'][-1], track['y'][-1]
                for j, particle in enumerate(particles):
                    # Calculate Euclidean distance
                    distance = np.sqrt((particle['x'] - last_x)**2 + (particle['y'] - last_y)**2)

                    if distance <= self.tracking_params['max_displacement']:
                        # Enhanced cost considering intensity and confidence
                        intensity_weight = 1.0
                        if len(track['intensities']) > 0:
                            last_intensity = track['intensities'][-1]
                            intensity_diff = abs(particle['intensity'] - last_intensity) / (last_intensity + 1e-6)
                            intensity_weight = 1.0 + 0.1 * intensity_diff

                        cost_matrix[i, j] = distance * intensity_weight

        return cost_matrix

    def _hungarian_assignment(self, cost_matrix: np.ndarray) -> List[Tuple[int, int]]:
        """Enhanced greedy assignment algorithm"""
        assignments = []
        used_rows = set()
        used_cols = set()

        # Sort by cost
        coords = [(i, j, cost_matrix[i, j]) for i in range(cost_matrix.shape[0])
                 for j in range(cost_matrix.shape[1]) if not np.isinf(cost_matrix[i, j])]
        coords.sort(key=lambda x: x[2])

        for i, j, cost in coords:
            if i not in used_rows and j not in used_cols:
                assignments.append((i, j))
                used_rows.add(i)
                used_cols.add(j)

        return assignments

    def set_method(self, method: str):
        """Set tracking method"""
        self.method = method
        logger.info(f"Tracking method set to: {method}")

    def update_parameters(self, params: Dict):
        """Update tracking parameters"""
        self.tracking_params.update(params)
