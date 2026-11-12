"""The full analysis pipeline (detect -> track -> classify -> analyse), Qt-free.

Moved from particle_tracking_suite.ProcessingThread.run so the desktop GUI and
the web app run exactly the same steps.

Units (see ptsuite/units.py): detection, tracking and classification work in
pixels and frames. The 'analysis' parameters pixel_size (um per pixel) and
time_resolution (s per frame) go to AnalysisEngine, which reports derived
quantities in um and s; the classification localization_error (um) is given to
aTrack in pixels. results['units'] states what was used.
"""

import logging
import traceback
from datetime import datetime
from typing import Callable, Dict, Optional

from .analysis import AnalysisEngine
from .classification import TrajectoryClassifier
from .detection import ParticleDetector
from .optional import HAS_ADVANCED_ALGORITHMS
from .tracking import ParticleTracker
from .units import Units

logger = logging.getLogger(__name__)


class Components:
    """Detector, tracker, classifier and analyser configured from GUI-style parameters."""

    def __init__(self, parameters: Dict):
        self.detector = ParticleDetector()
        self.tracker = ParticleTracker()
        self.classifier = TrajectoryClassifier()
        self.analyzer = AnalysisEngine()

        detection_params = parameters.get('detection', {})
        tracking_params = parameters.get('tracking', {})
        classification_params = parameters.get('classification', {})

        # Set methods
        self.detector.set_method(detection_params.get('method', 'deepsinse'))
        self.tracker.set_method(tracking_params.get('method', 'spinn'))
        self.classifier.set_method(classification_params.get('method', 'dl_mss'))

        # Update parameters
        self.detector.update_parameters(detection_params)
        self.tracker.update_parameters(tracking_params)

        # Physical scale: AnalysisEngine converts derived quantities; aTrack needs its
        # localisation error in the trajectory units (pixels).
        self.analyzer.analysis_params.update(parameters.get('analysis', {}))
        self.units = Units.from_params(self.analyzer.analysis_params)
        loc_px = self.units.localization_error_px(classification_params.get('localization_error'))
        if loc_px is not None and self.classifier.atrack_classifier is not None:
            self.classifier.atrack_classifier.localization_error = loc_px


def detect_all(detector: ParticleDetector, images, detection_params: Dict,
               progress: Optional[Callable[[int], None]] = None):
    """Detect particles in every frame; each particle gets its 'frame' index."""
    all_particles = []
    for i, image in enumerate(images):
        try:
            particles = detector.detect_particles(image, **detection_params)
            for particle in particles:
                particle['frame'] = i
            all_particles.append(particles)
            if progress:
                progress(int((i + 1) / len(images) * 25))
        except Exception as e:
            logger.warning(f"Detection failed for frame {i}: {e}")
            all_particles.append([])
    return all_particles


def run_pipeline(images, parameters: Dict, components: Optional[Components] = None,
                 progress: Optional[Callable[[int], None]] = None,
                 status: Optional[Callable[[str], None]] = None) -> Dict:
    """Run the enhanced processing pipeline; returns the results dict the GUI shows and saves."""
    progress = progress or (lambda v: None)
    status = status or (lambda s: None)
    c = components or Components(parameters)

    status("Initializing research-grade processing...")
    progress(0)

    # Step 1: Enhanced Particle Detection
    status("Detecting particles with advanced algorithms...")
    all_particles = detect_all(c.detector, images, parameters.get('detection', {}), progress)
    total_detected = sum(len(particles) for particles in all_particles)
    logger.info(f"Detected {total_detected} particles across {len(images)} frames")

    # Step 2: Enhanced Particle Tracking
    status("Tracking particles with advanced algorithms...")
    try:
        trajectories = c.tracker.track_particles(all_particles)
        logger.info(f"Generated {len(trajectories)} trajectories")
    except Exception as e:
        logger.error(f"Tracking failed: {e}")
        trajectories = []
    progress(50)

    # Step 3: Enhanced Trajectory Classification
    status("Classifying trajectories with research methods...")
    try:
        classified_trajectories = c.classifier.classify_trajectories(trajectories)
        logger.info(f"Classified {len(classified_trajectories)} trajectories")
    except Exception as e:
        logger.error(f"Classification failed: {e}")
        classified_trajectories = trajectories
    progress(75)

    # Step 4: Enhanced Analysis
    status("Performing comprehensive analysis...")
    try:
        analysis_results = c.analyzer.analyze_trajectories(classified_trajectories)
        population_analysis = c.classifier.get_population_analysis(classified_trajectories)
        if 'population_analysis' in population_analysis:
            analysis_results['population_detailed'] = population_analysis['population_analysis']
    except Exception as e:
        logger.error(f"Analysis failed: {e}\n{traceback.format_exc()}")
        analysis_results = {}
    progress(90)

    results = {
        'particles': all_particles,
        'trajectories': classified_trajectories,
        'analysis': analysis_results,
        'parameters': parameters,
        'methods_used': {
            'detection': c.detector.method,
            'tracking': c.tracker.method,
            'classification': c.classifier.method
        },
        'units': {**c.units.describe(),
                  'localization_error_px': (c.classifier.atrack_classifier.localization_error
                                            if c.classifier.atrack_classifier is not None else None)},
        'research_methods_available': HAS_ADVANCED_ALGORITHMS,
        'timestamp': datetime.now().isoformat(),
        'version': '2.0.0_integrated'
    }
    progress(100)
    status("Advanced processing complete!")
    return results
