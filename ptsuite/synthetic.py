"""Synthetic particle movies with known ground truth.

Moved unchanged from testing_benchmarks.py so it can be used without Qt.
Uses the global numpy RNG: call np.random.seed(...) first for reproducibility.
Positions are in pixels (pixel-centre convention: a particle at x=10.0 is
centred on column 10); one step per frame.
"""

from typing import Dict, List, Tuple

import numpy as np


class SyntheticDataGenerator:
    """Generate synthetic data for testing and validation"""
    
    def __init__(self, image_size: Tuple[int, int] = (512, 512)):
        self.image_size = image_size
        
    def generate_particle_movie(self, 
                               n_frames: int = 100,
                               n_particles: int = 20,
                               motion_types: Dict[str, float] = None,
                               noise_level: float = 20.0,
                               particle_intensity: float = 1000.0) -> Tuple[np.ndarray, List[Dict]]:
        """Generate synthetic particle movie with known ground truth"""
        
        if motion_types is None:
            motion_types = {
                'brownian': 0.4,
                'directed': 0.3,
                'confined': 0.2,
                'anomalous': 0.1
            }
        
        movie = np.zeros((n_frames, *self.image_size), dtype=np.float32)
        ground_truth_trajectories = []
        
        # Generate particles
        for particle_id in range(n_particles):
            # Choose motion type
            motion_type = np.random.choice(
                list(motion_types.keys()),
                p=list(motion_types.values())
            )
            
            # Generate trajectory
            trajectory = self._generate_trajectory(n_frames, motion_type, particle_id)
            ground_truth_trajectories.append(trajectory)
            
            # Add particle to movie
            self._add_particle_to_movie(movie, trajectory, particle_intensity)
        
        # Add noise
        noise = np.random.normal(0, noise_level, movie.shape)
        movie += noise
        
        # Add background
        background = np.random.uniform(50, 100, movie.shape)
        movie += background
        
        # Convert to uint16
        movie = np.clip(movie, 0, 65535).astype(np.uint16)
        
        return movie, ground_truth_trajectories
    
    def _generate_trajectory(self, n_frames: int, motion_type: str, particle_id: int) -> Dict:
        """Generate single particle trajectory"""
        
        # Start position (avoid edges)
        start_x = np.random.uniform(50, self.image_size[1] - 50)
        start_y = np.random.uniform(50, self.image_size[0] - 50)
        
        positions = [(start_x, start_y)]
        
        # Motion parameters
        if motion_type == 'brownian':
            D = np.random.uniform(0.5, 2.0)  # Diffusion coefficient
            for frame in range(1, n_frames):
                dx = np.random.normal(0, np.sqrt(2 * D))
                dy = np.random.normal(0, np.sqrt(2 * D))
                new_x = positions[-1][0] + dx
                new_y = positions[-1][1] + dy
                positions.append((new_x, new_y))
                
        elif motion_type == 'directed':
            D = np.random.uniform(0.2, 1.0)
            v_mag = np.random.uniform(0.5, 2.0)
            v_angle = np.random.uniform(0, 2 * np.pi)
            vx = v_mag * np.cos(v_angle)
            vy = v_mag * np.sin(v_angle)
            
            for frame in range(1, n_frames):
                dx = vx + np.random.normal(0, np.sqrt(2 * D))
                dy = vy + np.random.normal(0, np.sqrt(2 * D))
                new_x = positions[-1][0] + dx
                new_y = positions[-1][1] + dy
                positions.append((new_x, new_y))
                
        elif motion_type == 'confined':
            D = np.random.uniform(0.5, 1.5)
            confinement_radius = np.random.uniform(10, 30)
            center_x, center_y = start_x, start_y
            
            for frame in range(1, n_frames):
                # Ornstein-Uhlenbeck process
                current_x, current_y = positions[-1]
                
                # Restoring force towards center
                k = 0.1  # Spring constant
                fx = -k * (current_x - center_x)
                fy = -k * (current_y - center_y)
                
                dx = fx + np.random.normal(0, np.sqrt(2 * D))
                dy = fy + np.random.normal(0, np.sqrt(2 * D))
                
                new_x = current_x + dx
                new_y = current_y + dy
                positions.append((new_x, new_y))
                
        elif motion_type == 'anomalous':
            # Fractional Brownian motion (simplified)
            alpha = np.random.uniform(0.3, 0.8)  # Subdiffusive
            D = np.random.uniform(0.5, 1.5)
            
            # Generate correlated steps
            for frame in range(1, n_frames):
                # Simple approximation of fBm
                dt = 1.0
                sigma = np.sqrt(2 * D * dt**alpha)
                
                # Add some memory effect
                if len(positions) > 1:
                    prev_dx = positions[-1][0] - positions[-2][0]
                    prev_dy = positions[-1][1] - positions[-2][1]
                    memory_factor = 0.3
                    dx = memory_factor * prev_dx + np.random.normal(0, sigma)
                    dy = memory_factor * prev_dy + np.random.normal(0, sigma)
                else:
                    dx = np.random.normal(0, sigma)
                    dy = np.random.normal(0, sigma)
                
                new_x = positions[-1][0] + dx
                new_y = positions[-1][1] + dy
                positions.append((new_x, new_y))
        
        # Keep particles in bounds
        positions = [(max(5, min(self.image_size[1]-5, x)), 
                     max(5, min(self.image_size[0]-5, y))) for x, y in positions]
        
        # Create trajectory dict
        trajectory = {
            'track_id': particle_id,
            'x': [pos[0] for pos in positions],
            'y': [pos[1] for pos in positions],
            'frames': list(range(n_frames)),
            'motion_type': motion_type,
            'true_motion_type': motion_type  # Ground truth
        }
        
        return trajectory
    
    def _add_particle_to_movie(self, movie: np.ndarray, trajectory: Dict, intensity: float):
        """Add particle to movie frames"""
        sigma = 1.2  # PSF width
        
        for frame, (x, y) in enumerate(zip(trajectory['x'], trajectory['y'])):
            if 0 <= frame < len(movie):
                # Create Gaussian PSF
                y_int, x_int = int(round(y)), int(round(x))
                
                # Define PSF region
                size = 6  # PSF extends 3*sigma
                y_min = max(0, y_int - size)
                y_max = min(movie.shape[1], y_int + size + 1)
                x_min = max(0, x_int - size)
                x_max = min(movie.shape[2], x_int + size + 1)
                
                # Generate PSF
                yy, xx = np.meshgrid(
                    np.arange(y_min, y_max) - y,
                    np.arange(x_min, x_max) - x,
                    indexing='ij'
                )
                
                psf = intensity * np.exp(-(xx**2 + yy**2) / (2 * sigma**2))
                
                # Add to movie
                movie[frame, y_min:y_max, x_min:x_max] += psf
    
    def generate_test_images(self, n_images: int = 10) -> Tuple[np.ndarray, List[List[Dict]]]:
        """Generate test images with varying particle counts"""
        all_images = []
        all_particles = []
        
        for i in range(n_images):
            n_particles = np.random.randint(5, 25)
            movie, trajectories = self.generate_particle_movie(
                n_frames=1, 
                n_particles=n_particles
            )
            
            # Convert trajectories to particle detections
            particles = []
            for traj in trajectories:
                particles.append({
                    'x': traj['x'][0],
                    'y': traj['y'][0],
                    'intensity': 1000.0,
                    'mass': 5000.0,
                    'true_detection': True
                })
            
            all_images.append(movie[0])
            all_particles.append(particles)
        
        return np.array(all_images), all_particles
