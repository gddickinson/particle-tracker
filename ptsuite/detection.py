"""Particle detection (DeepSinse-style ROI scoring, PPI, classical peaks).

Moved unchanged from particle_tracking_suite.py so it can be used without Qt.
Coordinates are pixel indices of the image array (x = column, y = row,
pixel-centre convention, no physical units).
"""

from typing import Dict, List, Tuple

import cv2
import numpy as np
from skimage import filters

from .optional import HAS_ADVANCED_ALGORITHMS, DeepSinseDetector

if HAS_ADVANCED_ALGORITHMS:
    import advanced_algorithms

import logging

logger = logging.getLogger(__name__)


class ParticleDetector:
    """
    Integrated particle detector supporting both classical and research methods
    Maintains all original functionality while adding research capabilities
    """

    def __init__(self):
        self.method = 'deepsinse'  # 'deepsinse', 'ppi', 'classical'
        self.detection_params = {
            'min_mass': 100,
            'threshold': 0.5,
            'sigma': 1.0,
            'use_gpu': False,
            'roi_size': 11,
            'confidence_threshold': 0.5,
            'peak_threshold': 0.3
        }

        # Initialize research detector if available
        self.deepsinse_detector = None
        self._deepsinse_unavailable = False   # set once CNN training is impossible or has failed
        if HAS_ADVANCED_ALGORITHMS:
            try:
                self.deepsinse_detector = DeepSinseDetector(roi_size=self.detection_params['roi_size'])
                logger.info("DeepSinse detector initialized")
            except Exception as e:
                logger.warning(f"Failed to initialize DeepSinse: {e}")

    def detect_particles(self, image: np.ndarray, **kwargs) -> List[Dict]:
        """Detect particles using selected method with research integration"""
        try:
            if self.method == 'deepsinse' and self.deepsinse_detector is not None:
                return self._research_deepsinse_detection(image, **kwargs)
            elif self.method == 'deepsinse':
                # Fallback to enhanced classical when research not available
                return self._enhanced_deepsinse_detection(image, **kwargs)
            elif self.method == 'ppi':
                return self._ppi_detection(image, **kwargs)
            else:
                return self._classical_detection(image, **kwargs)
        except Exception as e:
            logger.error(f"Particle detection failed: {e}")
            return []

    def _research_deepsinse_detection(self, image: np.ndarray, **kwargs) -> List[Dict]:
        """Use actual DeepSinse research implementation"""
        # Train once if not already trained. Without TensorFlow, or after one failed attempt,
        # use the feature-scored ROI fallback for every frame (no retraining per frame).
        if not self.deepsinse_detector.is_trained:
            if self._deepsinse_unavailable:
                return self._enhanced_deepsinse_detection(image, **kwargs)
            if not advanced_algorithms.HAS_TF:
                self._deepsinse_unavailable = True
                logger.info("TensorFlow is not installed: DeepSinse uses its feature-scored ROI fallback "
                            "(no CNN training) for all frames.")
                return self._enhanced_deepsinse_detection(image, **kwargs)
            logger.info("Training DeepSinse detector...")
            # Create minimal training set from current image
            training_images = np.array([image] * 3)  # Minimal for quick training
            try:
                self.deepsinse_detector.train(training_images, epochs=10)
            except Exception as e:
                self._deepsinse_unavailable = True
                logger.error(f"DeepSinse training failed: {e}; using the feature-scored ROI fallback for all frames")
                return self._enhanced_deepsinse_detection(image, **kwargs)

        # Detect using research method
        try:
            particles = self.deepsinse_detector.detect_particles(
                image,
                confidence_threshold=kwargs.get('confidence_threshold', self.detection_params['confidence_threshold'])
            )
            logger.info(f"DeepSinse detected {len(particles)} particles")
            return particles
        except Exception as e:
            logger.error(f"DeepSinse detection failed: {e}")
            return self._enhanced_deepsinse_detection(image, **kwargs)

    def _enhanced_deepsinse_detection(self, image: np.ndarray, **kwargs) -> List[Dict]:
        """
        Enhanced DeepSinse-inspired detection when research implementation unavailable
        Uses the ROI extraction and classification logic from the research
        """
        # Step 1: Extract ROIs following DeepSinse methodology
        rois, roi_positions = self._extract_rois_for_deepsinse(image)

        if not rois:
            return []

        # Step 2: Use feature-based classification (research-inspired)
        predictions = self._classify_rois_with_features(rois)

        # Step 3: Extract particles from positive classifications
        particles = []
        particle_threshold = kwargs.get('confidence_threshold', self.detection_params['confidence_threshold'])

        for i, (prediction, (y, x)) in enumerate(zip(predictions, roi_positions)):
            if prediction > particle_threshold:
                roi = rois[i]

                # Calculate particle properties
                intensity = float(roi.max())
                mass = float(roi.sum())

                # Sub-pixel localization using 2D Gaussian fitting
                refined_x, refined_y = self._gaussian_fit_2d(roi, x, y)

                # Calculate confidence based on prediction and SNR
                snr = (roi.max() - roi.mean()) / (roi.std() + 1e-6)
                confidence = float(prediction * min(1.0, snr / 5.0))

                if mass > kwargs.get('min_mass', self.detection_params['min_mass']):
                    particles.append({
                        'x': refined_x,
                        'y': refined_y,
                        'intensity': intensity,
                        'mass': mass,
                        'frame': 0,
                        'confidence': confidence,
                        'snr': snr,
                        'method': 'deepsinse_enhanced'
                    })

        return particles

    def _extract_rois_for_deepsinse(self, image: np.ndarray) -> Tuple[List[np.ndarray], List[Tuple[int, int]]]:
        """Extract ROIs following DeepSinse methodology"""
        roi_size = self.detection_params['roi_size']

        # Preprocess image
        smoothed = filters.gaussian(image.astype(float), sigma=self.detection_params['sigma'])

        # Find local maxima
        try:
            from skimage.morphology import local_maxima
            maxima_mask = local_maxima(smoothed)
        except ImportError:
            # Fallback for older versions
            from scipy import ndimage
            neighborhood = ndimage.generate_binary_structure(2, 2)
            maxima_mask = ndimage.maximum_filter(smoothed, footprint=neighborhood) == smoothed

        # Apply threshold
        threshold = self.detection_params['peak_threshold'] * smoothed.max()
        candidate_mask = maxima_mask & (smoothed > threshold)

        # Get candidate positions
        candidate_positions = np.where(candidate_mask)

        rois = []
        roi_positions = []

        for y, x in zip(candidate_positions[0], candidate_positions[1]):
            # Extract ROI
            y_start = max(0, y - roi_size//2)
            y_end = min(image.shape[0], y + roi_size//2 + 1)
            x_start = max(0, x - roi_size//2)
            x_end = min(image.shape[1], x + roi_size//2 + 1)

            roi = image[y_start:y_end, x_start:x_end]

            # Pad ROI to consistent size if necessary
            if roi.shape != (roi_size, roi_size):
                padded_roi = np.zeros((roi_size, roi_size), dtype=roi.dtype)
                pad_y = (roi_size - roi.shape[0]) // 2
                pad_x = (roi_size - roi.shape[1]) // 2
                padded_roi[pad_y:pad_y+roi.shape[0], pad_x:pad_x+roi.shape[1]] = roi
                roi = padded_roi

            rois.append(roi)
            roi_positions.append((y, x))

        return rois, roi_positions

    def _classify_rois_with_features(self, rois: List[np.ndarray]) -> List[float]:
        """Research-inspired feature-based ROI classification"""
        predictions = []

        for roi in rois:
            # Extract features following DeepSinse methodology
            center_intensity = roi[roi.shape[0]//2, roi.shape[1]//2]
            max_intensity = roi.max()
            mean_intensity = roi.mean()
            std_intensity = roi.std()

            # Calculate peak-to-background ratio
            background = np.mean([roi[0, :], roi[-1, :], roi[:, 0], roi[:, -1]])
            peak_to_bg = max_intensity / (background + 1e-6)

            # Calculate radial symmetry score
            center_y, center_x = roi.shape[0]//2, roi.shape[1]//2
            y, x = np.ogrid[:roi.shape[0], :roi.shape[1]]
            distances = np.sqrt((x - center_x)**2 + (y - center_y)**2)

            # Radial profile analysis
            max_dist = int(np.max(distances))
            if max_dist > 0:
                radial_profile = []
                for r in range(max_dist + 1):
                    mask = (distances >= r - 0.5) & (distances < r + 0.5)
                    if np.any(mask):
                        radial_profile.append(np.mean(roi[mask]))

                # Check for Gaussian-like profile
                if len(radial_profile) > 2:
                    radial_symmetry = np.corrcoef(radial_profile, np.exp(-np.arange(len(radial_profile))**2))[0,1]
                    radial_symmetry = max(0, radial_symmetry)
                else:
                    radial_symmetry = 0
            else:
                radial_symmetry = 0

            # Enhanced scoring based on research
            snr = (max_intensity - mean_intensity) / (std_intensity + 1e-6)

            score = 0.0
            score += min(1.0, snr / 4.0) * 0.35        # Signal-to-noise ratio
            score += min(1.0, peak_to_bg / 3.0) * 0.25  # Peak prominence
            score += min(1.0, center_intensity / max_intensity) * 0.2  # Centrality
            score += radial_symmetry * 0.2              # Radial symmetry

            predictions.append(score)

        return predictions

    def _gaussian_fit_2d(self, roi: np.ndarray, center_x: float, center_y: float) -> Tuple[float, float]:
        """Sub-pixel localization using 2D Gaussian fitting"""
        try:
            from scipy.optimize import curve_fit

            def gaussian_2d(xy, amplitude, x0, y0, sigma_x, sigma_y, offset):
                x, y = xy
                return (amplitude * np.exp(-((x - x0)**2 / (2 * sigma_x**2) +
                                           (y - y0)**2 / (2 * sigma_y**2))) + offset).ravel()

            # Create coordinate grids
            y_grid, x_grid = np.mgrid[:roi.shape[0], :roi.shape[1]]
            xy = np.vstack([x_grid.ravel(), y_grid.ravel()])

            # Initial parameters
            amplitude_guess = roi.max() - roi.min()
            x0_guess, y0_guess = roi.shape[1]//2, roi.shape[0]//2
            sigma_guess = 1.0
            offset_guess = roi.min()

            initial_guess = [amplitude_guess, x0_guess, y0_guess, sigma_guess, sigma_guess, offset_guess]

            # Fit Gaussian
            popt, _ = curve_fit(gaussian_2d, xy, roi.ravel(), p0=initial_guess, maxfev=1000)

            # Extract fitted center coordinates
            fitted_x0, fitted_y0 = popt[1], popt[2]

            # Convert to image coordinates
            roi_offset_x = center_x - roi.shape[1]//2
            roi_offset_y = center_y - roi.shape[0]//2

            refined_x = roi_offset_x + fitted_x0
            refined_y = roi_offset_y + fitted_y0

            return refined_x, refined_y

        except Exception:
            return float(center_x), float(center_y)

    def _ppi_detection(self, image: np.ndarray, **kwargs) -> List[Dict]:
        """Particle Probability Image detection using Haar-like features"""
        img_float = image.astype(np.float32)

        # Apply multiple Haar-like filters
        filters_responses = []

        # Haar-like filter 1: Center-surround
        center_kernel = np.array([[-1, -1, -1],
                                 [-1,  8, -1],
                                 [-1, -1, -1]]) / 8.0
        response1 = cv2.filter2D(img_float, -1, center_kernel)
        filters_responses.append(response1)

        # Haar-like filter 2: Edge detection
        edge_kernel = np.array([[-1, 0, 1],
                               [-2, 0, 2],
                               [-1, 0, 1]]) / 4.0
        response2 = cv2.filter2D(img_float, -1, edge_kernel)
        filters_responses.append(response2)

        # Combine responses
        ppi = np.mean(filters_responses, axis=0)
        ppi = np.maximum(0, ppi)  # ReLU activation

        # Find peaks in PPI
        try:
            from skimage.feature import peak_local_max
            coordinates = peak_local_max(
                ppi,
                min_distance=5,
                threshold_abs=np.percentile(ppi, 95)
            )
            peaks = (coordinates[:, 0], coordinates[:, 1])
        except:
            # Fallback method
            from scipy import ndimage
            neighborhood = ndimage.generate_binary_structure(2, 2)
            local_max = ndimage.maximum_filter(ppi, footprint=neighborhood) == ppi
            threshold_mask = ppi > np.percentile(ppi, 95)
            peaks = np.where(local_max & threshold_mask)

        particles = []
        for y, x in zip(peaks[0], peaks[1]):
            particles.append({
                'x': float(x),
                'y': float(y),
                'intensity': float(image[y, x]),
                'mass': float(ppi[y, x]),
                'frame': 0,
                'confidence': float(ppi[y, x] / (ppi.max() + 1e-6)),
                'method': 'ppi'
            })

        return particles

    def _classical_detection(self, image: np.ndarray, **kwargs) -> List[Dict]:
        """Classical particle detection with enhancements"""
        # Smooth image
        smoothed = filters.gaussian(image, sigma=self.detection_params['sigma'])

        # Find local maxima with multiple fallback methods
        try:
            from skimage.feature import peak_local_max
            coordinates = peak_local_max(
                smoothed,
                min_distance=3,
                threshold_abs=kwargs.get('threshold', self.detection_params['threshold']) * smoothed.max()
            )
            peaks = (coordinates[:, 0], coordinates[:, 1])
        except (ImportError, AttributeError):
            try:
                from skimage.morphology import local_maxima
                maxima_mask = local_maxima(smoothed)
                threshold_mask = smoothed > kwargs.get('threshold', self.detection_params['threshold']) * smoothed.max()
                combined_mask = maxima_mask & threshold_mask
                peaks = np.where(combined_mask)
            except ImportError:
                from scipy import ndimage
                neighborhood = ndimage.generate_binary_structure(2, 2)
                local_max = ndimage.maximum_filter(smoothed, footprint=neighborhood) == smoothed
                threshold_mask = smoothed > kwargs.get('threshold', self.detection_params['threshold']) * smoothed.max()
                local_max = local_max & threshold_mask
                peaks = np.where(local_max)

        particles = []
        min_mass = kwargs.get('min_mass', self.detection_params['min_mass'])

        for y, x in zip(peaks[0], peaks[1]):
            # Calculate mass from local region
            roi_size = 5
            y_start, y_end = max(0, y-roi_size), min(image.shape[0], y+roi_size+1)
            x_start, x_end = max(0, x-roi_size), min(image.shape[1], x+roi_size+1)
            mass = float(image[y_start:y_end, x_start:x_end].sum())

            if mass >= min_mass:
                particles.append({
                    'x': float(x),
                    'y': float(y),
                    'intensity': float(image[y, x]),
                    'mass': mass,
                    'frame': 0,
                    'confidence': 0.8,
                    'method': 'classical'
                })

        return particles

    def set_method(self, method: str):
        """Set detection method"""
        self.method = method
        logger.info(f"Detection method set to: {method}")

    def update_parameters(self, params: Dict):
        """Update detection parameters"""
        self.detection_params.update(params)

        # Update research detector if available
        if self.deepsinse_detector and 'roi_size' in params:
            self.deepsinse_detector.roi_size = params['roi_size']
