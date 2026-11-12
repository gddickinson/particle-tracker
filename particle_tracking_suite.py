#!/usr/bin/env python3
"""
Advanced Particle Tracking Suite - Integrated Research Edition
A professional PyQt application implementing cutting-edge particle detection,
tracking, classification and analysis methods for fluorescent microscopy.

Features:
- Research-grade particle detection (DeepSinse, PPI methods)
- Advanced tracking algorithms (SPINN, IMM filters)
- Modern classification techniques (DL-MSS, aTrack, HMMs)
- Comprehensive analysis and visualization
- Support for multiple microscopy image formats
- Modular architecture for easy extension
- Backward compatibility with classical methods

Author: Claude (Anthropic)
Version: 2.0.0 - Integrated Research Edition
"""

import sys
import os
import numpy as np
import pandas as pd
from pathlib import Path
import logging
import traceback
from typing import Dict, List, Tuple, Optional, Any
import json
import pickle
from datetime import datetime
import threading
import time

# Core scientific libraries
import cv2
import skimage
from skimage import feature, filters, measure, morphology, segmentation
from scipy import ndimage, optimize, signal, spatial, stats
import matplotlib.pyplot as plt
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
import seaborn as sns
# Qt-free engine (detection, tracking, classification, analysis, I/O) lives in
# the ptsuite package; re-exported here so existing imports keep working.
from ptsuite.optional import HAS_ML, HAS_IMAGING, HAS_ADVANCED_ALGORITHMS
from ptsuite.detection import ParticleDetector
from ptsuite.tracking import ParticleTracker
from ptsuite.classification import TrajectoryClassifier
from ptsuite.analysis import AnalysisEngine
from ptsuite.image_io import ImageLoader

from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout,
                           QHBoxLayout, QGridLayout, QTabWidget, QTextEdit,
                           QPushButton, QLabel, QLineEdit, QSpinBox, QDoubleSpinBox,
                           QCheckBox, QComboBox, QProgressBar, QStatusBar, QMenuBar,
                           QAction, QFileDialog, QMessageBox, QSplitter, QTreeWidget,
                           QTreeWidgetItem, QTableWidget, QTableWidgetItem, QGroupBox,
                           QScrollArea, QSlider, QFrame, QToolBar, QDialog, QDialogButtonBox)
from PyQt5.QtCore import Qt, QThread, pyqtSignal, QTimer, QSettings, pyqtSlot
from PyQt5.QtGui import QPixmap, QImage, QPainter, QPen, QColor, QFont, QIcon

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class ProcessingThread(QThread):
    """Enhanced background processing thread with research integration"""
    progress_updated = pyqtSignal(int)
    status_updated = pyqtSignal(str)
    results_ready = pyqtSignal(dict)
    error_occurred = pyqtSignal(str)

    def __init__(self, images, parameters):
        super().__init__()
        self.images = images
        self.parameters = parameters

        # Initialize components with research integration
        self.detector = ParticleDetector()
        self.tracker = ParticleTracker()
        self.classifier = TrajectoryClassifier()
        self.analyzer = AnalysisEngine()

        # Configure methods based on parameters
        self._configure_methods()

    def _configure_methods(self):
        """Configure methods based on parameters"""
        detection_params = self.parameters.get('detection', {})
        tracking_params = self.parameters.get('tracking', {})
        classification_params = self.parameters.get('classification', {})

        # Set methods
        self.detector.set_method(detection_params.get('method', 'deepsinse'))
        self.tracker.set_method(tracking_params.get('method', 'spinn'))
        self.classifier.set_method(classification_params.get('method', 'dl_mss'))

        # Update parameters
        self.detector.update_parameters(detection_params)
        self.tracker.update_parameters(tracking_params)

    def run(self):
        """Enhanced processing pipeline with research integration"""
        try:
            self.status_updated.emit("Initializing research-grade processing...")
            self.progress_updated.emit(0)

            # Step 1: Enhanced Particle Detection
            self.status_updated.emit("Detecting particles with advanced algorithms...")
            all_particles = []

            for i, image in enumerate(self.images):
                try:
                    particles = self.detector.detect_particles(
                        image,
                        **self.parameters.get('detection', {})
                    )
                    for particle in particles:
                        particle['frame'] = i
                    all_particles.append(particles)

                    progress = int((i + 1) / len(self.images) * 25)
                    self.progress_updated.emit(progress)

                except Exception as e:
                    logger.warning(f"Detection failed for frame {i}: {e}")
                    all_particles.append([])

            total_detected = sum(len(particles) for particles in all_particles)
            logger.info(f"Detected {total_detected} particles across {len(self.images)} frames")

            # Step 2: Enhanced Particle Tracking
            self.status_updated.emit("Tracking particles with advanced algorithms...")
            try:
                trajectories = self.tracker.track_particles(all_particles)
                logger.info(f"Generated {len(trajectories)} trajectories")
            except Exception as e:
                logger.error(f"Tracking failed: {e}")
                trajectories = []

            self.progress_updated.emit(50)

            # Step 3: Enhanced Trajectory Classification
            self.status_updated.emit("Classifying trajectories with research methods...")
            try:
                classified_trajectories = self.classifier.classify_trajectories(trajectories)
                logger.info(f"Classified {len(classified_trajectories)} trajectories")
            except Exception as e:
                logger.error(f"Classification failed: {e}")
                classified_trajectories = trajectories

            self.progress_updated.emit(75)

            # Step 4: Enhanced Analysis
            self.status_updated.emit("Performing comprehensive analysis...")
            try:
                analysis_results = self.analyzer.analyze_trajectories(classified_trajectories)

                # Add population analysis
                population_analysis = self.classifier.get_population_analysis(classified_trajectories)
                if 'population_analysis' in population_analysis:
                    analysis_results['population_detailed'] = population_analysis['population_analysis']

            except Exception as e:
                logger.error(f"Analysis failed: {e}")
                analysis_results = {}

            self.progress_updated.emit(90)

            # Compile comprehensive results
            results = {
                'particles': all_particles,
                'trajectories': classified_trajectories,
                'analysis': analysis_results,
                'parameters': self.parameters,
                'methods_used': {
                    'detection': self.detector.method,
                    'tracking': self.tracker.method,
                    'classification': self.classifier.method
                },
                'research_methods_available': HAS_ADVANCED_ALGORITHMS,
                'timestamp': datetime.now().isoformat(),
                'version': '2.0.0_integrated'
            }

            self.progress_updated.emit(100)
            self.status_updated.emit("Advanced processing complete!")
            self.results_ready.emit(results)

        except Exception as e:
            error_msg = f"Advanced processing failed: {str(e)}\n{traceback.format_exc()}"
            logger.error(error_msg)
            self.error_occurred.emit(error_msg)

class VisualizationWidget(QWidget):
    """Enhanced visualization widget with research insights"""

    def __init__(self):
        super().__init__()
        self.setupUI()
        self.current_results = None

    def setupUI(self):
        layout = QVBoxLayout()

        # Create matplotlib figure
        self.figure = Figure(figsize=(12, 8))
        self.canvas = FigureCanvas(self.figure)
        layout.addWidget(self.canvas)

        # Controls
        controls_layout = QHBoxLayout()

        self.plot_type_combo = QComboBox()
        self.plot_type_combo.addItems([
            "Trajectories Overlay",
            "MSD Analysis",
            "Motion Classification",
            "Diffusion Coefficients",
            "Spatial Distribution",
            "Population Dynamics",
            "Physics Parameters",
            "Data Quality"
        ])
        self.plot_type_combo.currentTextChanged.connect(self.update_plot)
        controls_layout.addWidget(QLabel("Plot Type:"))
        controls_layout.addWidget(self.plot_type_combo)

        controls_layout.addStretch()
        layout.addLayout(controls_layout)

        self.setLayout(layout)

    def update_results(self, results: Dict):
        """Update visualization with new results"""
        self.current_results = results
        self.update_plot()

    def update_plot(self):
        """Update the current plot"""
        if not self.current_results:
            return

        self.figure.clear()
        plot_type = self.plot_type_combo.currentText()

        try:
            if plot_type == "Trajectories Overlay":
                self._plot_trajectories_overlay()
            elif plot_type == "MSD Analysis":
                self._plot_msd_analysis()
            elif plot_type == "Motion Classification":
                self._plot_motion_classification()
            elif plot_type == "Diffusion Coefficients":
                self._plot_diffusion_coefficients()
            elif plot_type == "Spatial Distribution":
                self._plot_spatial_distribution()
            elif plot_type == "Population Dynamics":
                self._plot_population_dynamics()
            elif plot_type == "Physics Parameters":
                self._plot_physics_parameters()
            elif plot_type == "Data Quality":
                self._plot_data_quality()

            self.canvas.draw()
        except Exception as e:
            logger.error(f"Plotting failed: {e}")

    def _plot_trajectories_overlay(self):
        """Enhanced trajectory overlay with method indicators"""
        ax = self.figure.add_subplot(111)

        trajectories = self.current_results.get('trajectories', [])
        if not trajectories:
            ax.text(0.5, 0.5, 'No trajectories to display',
                   ha='center', va='center', transform=ax.transAxes)
            return

        # Enhanced color coding
        colors = {
            'brownian': 'blue',
            'directed': 'red',
            'confined': 'green',
            'anomalous': 'orange',
            'mixed': 'purple',
            'undetermined': 'gray'
        }

        # Plot trajectories with confidence-based alpha
        for traj in trajectories:
            motion_type = traj.get('motion_type', 'undetermined')
            confidence = traj.get('classification_confidence', 0.5)
            color = colors.get(motion_type, 'gray')
            alpha = max(0.3, min(1.0, confidence))

            ax.plot(traj['x'], traj['y'], color=color, alpha=alpha, linewidth=1)

        ax.set_xlabel('X Position (pixels)')
        ax.set_ylabel('Y Position (pixels)')
        ax.set_title('Particle Trajectories (Color: Motion Type, Alpha: Confidence)')
        ax.set_aspect('equal')

        # Add legend
        legend_elements = [plt.Line2D([0], [0], color=color, label=motion_type)
                          for motion_type, color in colors.items()]
        ax.legend(handles=legend_elements, loc='best')

    def _plot_physics_parameters(self):
        """Plot physics parameters from research methods"""
        analysis = self.current_results.get('analysis', {})
        physics = analysis.get('physics', {})

        if not physics or all(p.get('count', 0) == 0 for p in physics.values()):
            ax = self.figure.add_subplot(111)
            ax.text(0.5, 0.5, 'No physics parameters available\n(Enable research methods)',
                   ha='center', va='center', transform=ax.transAxes)
            return

        # Create subplots for different parameters
        fig_params = [p for p in physics.keys() if physics[p].get('count', 0) > 0]
        n_params = len(fig_params)

        if n_params == 0:
            return

        rows = int(np.ceil(n_params / 2))
        cols = min(2, n_params)

        for i, param_name in enumerate(fig_params):
            ax = self.figure.add_subplot(rows, cols, i + 1)
            param_data = physics[param_name]

            if param_data.get('count', 0) > 0:
                # Get the actual values (would need to be stored in results)
                # For now, create synthetic data based on statistics
                mean_val = param_data['mean']
                std_val = param_data['std']
                count = param_data['count']

                # Create histogram-like visualization
                ax.bar(['Mean'], [mean_val], yerr=[std_val], capsize=5)
                ax.set_title(f'{param_name.replace("_", " ").title()}\n(n={count})')
                ax.set_ylabel('Value')

        plt.tight_layout()

    def _plot_data_quality(self):
        """Plot data quality metrics"""
        analysis = self.current_results.get('analysis', {})
        quality = analysis.get('quality', {})

        if not quality:
            ax = self.figure.add_subplot(111)
            ax.text(0.5, 0.5, 'No quality data available',
                   ha='center', va='center', transform=ax.transAxes)
            return

        # Create subplots for quality metrics
        ax1 = self.figure.add_subplot(2, 2, 1)
        ax2 = self.figure.add_subplot(2, 2, 2)
        ax3 = self.figure.add_subplot(2, 2, 3)
        ax4 = self.figure.add_subplot(2, 2, 4)

        # Track length distribution
        length_dist = quality.get('track_length_distribution', {})
        if length_dist:
            lengths = ['Short\n(<5)', 'Medium\n(5-15)', 'Long\n(≥15)']
            counts = [length_dist.get('short_tracks', 0),
                     length_dist.get('medium_tracks', 0),
                     length_dist.get('long_tracks', 0)]
            ax1.bar(lengths, counts)
            ax1.set_title('Track Length Distribution')
            ax1.set_ylabel('Number of Tracks')

        # Confidence distribution
        conf_dist = quality.get('confidence_distribution', {})
        if conf_dist:
            conf_levels = ['Low\n(≤0.5)', 'Medium\n(0.5-0.8)', 'High\n(>0.8)']
            conf_counts = [conf_dist.get('low_confidence', 0),
                          conf_dist.get('medium_confidence', 0),
                          conf_dist.get('high_confidence', 0)]
            ax2.bar(conf_levels, conf_counts, color=['red', 'orange', 'green'])
            ax2.set_title('Confidence Distribution')
            ax2.set_ylabel('Number of Tracks')

        # Overall quality score
        quality_score = quality.get('overall_quality_score', 0)
        ax3.bar(['Quality Score'], [quality_score])
        ax3.set_ylim(0, 1)
        ax3.set_title('Overall Data Quality')
        ax3.set_ylabel('Score (0-1)')

        # Methods used
        methods = self.current_results.get('methods_used', {})
        if methods:
            method_names = list(methods.keys())
            ax4.text(0.1, 0.8, 'Methods Used:', transform=ax4.transAxes, fontweight='bold')
            for i, (method_type, method_name) in enumerate(methods.items()):
                ax4.text(0.1, 0.7 - i*0.15, f'{method_type.title()}: {method_name}',
                        transform=ax4.transAxes)
            ax4.set_xlim(0, 1)
            ax4.set_ylim(0, 1)
            ax4.axis('off')
            ax4.set_title('Analysis Methods')

        plt.tight_layout()

    # Keep all existing plotting methods from the original code
    def _plot_msd_analysis(self):
        """Plot MSD analysis"""
        ax = self.figure.add_subplot(111)

        analysis = self.current_results.get('analysis', {})
        diffusion = analysis.get('diffusion', {})

        msd_slopes = diffusion.get('msd_slopes', [])
        if not msd_slopes:
            ax.text(0.5, 0.5, 'No MSD data available',
                   ha='center', va='center', transform=ax.transAxes)
            return

        # Plot histogram of MSD slopes
        ax.hist(msd_slopes, bins=20, alpha=0.7, edgecolor='black')
        ax.axvline(x=1.0, color='red', linestyle='--', label='Normal Diffusion (α=1)')
        ax.set_xlabel('MSD Slope (α)')
        ax.set_ylabel('Frequency')
        ax.set_title('Distribution of MSD Slopes')
        ax.legend()

        # Add statistics
        mean_slope = np.mean(msd_slopes)
        ax.axvline(x=mean_slope, color='blue', linestyle='-',
                  label=f'Mean α = {mean_slope:.2f}')
        ax.legend()

    def _plot_motion_classification(self):
        """Plot motion classification results"""
        ax = self.figure.add_subplot(111)

        analysis = self.current_results.get('analysis', {})
        motion_states = analysis.get('motion_states', {})
        motion_fractions = motion_states.get('motion_fractions', {})

        if not motion_fractions:
            ax.text(0.5, 0.5, 'No motion classification data',
                   ha='center', va='center', transform=ax.transAxes)
            return

        # Pie chart of motion types
        labels = list(motion_fractions.keys())
        sizes = list(motion_fractions.values())
        colors = ['blue', 'red', 'green', 'orange', 'purple', 'gray'][:len(labels)]

        ax.pie(sizes, labels=labels, colors=colors, autopct='%1.1f%%', startangle=90)
        ax.set_title('Distribution of Motion Types')

    def _plot_diffusion_coefficients(self):
        """Plot diffusion coefficient distribution"""
        ax = self.figure.add_subplot(111)

        analysis = self.current_results.get('analysis', {})
        diffusion = analysis.get('diffusion', {})
        diffusion_coeffs = diffusion.get('diffusion_coefficients', [])

        if not diffusion_coeffs:
            ax.text(0.5, 0.5, 'No diffusion coefficient data',
                   ha='center', va='center', transform=ax.transAxes)
            return

        # Log-scale histogram
        log_coeffs = np.log10(np.array(diffusion_coeffs) + 1e-10)
        ax.hist(log_coeffs, bins=20, alpha=0.7, edgecolor='black')
        ax.set_xlabel('Log₁₀(Diffusion Coefficient)')
        ax.set_ylabel('Frequency')
        ax.set_title('Distribution of Diffusion Coefficients')

    def _plot_spatial_distribution(self):
        """Plot spatial distribution of particles"""
        ax = self.figure.add_subplot(111)

        trajectories = self.current_results.get('trajectories', [])
        if not trajectories:
            ax.text(0.5, 0.5, 'No spatial data available',
                   ha='center', va='center', transform=ax.transAxes)
            return

        # Collect all positions
        all_x, all_y = [], []
        for traj in trajectories:
            all_x.extend(traj['x'])
            all_y.extend(traj['y'])

        # 2D histogram
        ax.hist2d(all_x, all_y, bins=50, cmap='viridis')
        ax.set_xlabel('X Position')
        ax.set_ylabel('Y Position')
        ax.set_title('Spatial Distribution of Particle Positions')

    def _plot_population_dynamics(self):
        """Plot population dynamics over time"""
        ax = self.figure.add_subplot(111)

        analysis = self.current_results.get('analysis', {})
        population = analysis.get('population', {})
        frame_counts = population.get('frame_counts', {})

        if not frame_counts:
            ax.text(0.5, 0.5, 'No population data available',
                   ha='center', va='center', transform=ax.transAxes)
            return

        frames = sorted(frame_counts.keys())
        counts = [frame_counts[f] for f in frames]

        ax.plot(frames, counts, marker='o', linewidth=2, markersize=4)
        ax.set_xlabel('Frame Number')
        ax.set_ylabel('Number of Particles')
        ax.set_title('Particle Count Over Time')
        ax.grid(True, alpha=0.3)

class ParametersWidget(QWidget):
    """Enhanced parameter configuration widget with research method support"""

    def __init__(self):
        super().__init__()
        self.setupUI()

    def setupUI(self):
        layout = QVBoxLayout()

        # Research status indicator
        if HAS_ADVANCED_ALGORITHMS:
            status_text = "✓ Research algorithms available"
            status_color = "color: green"
        else:
            status_text = "⚠ Research algorithms not available (using enhanced classical methods)"
            status_color = "color: orange"

        status_label = QLabel(status_text)
        status_label.setStyleSheet(status_color)
        layout.addWidget(status_label)

        # Detection parameters
        detection_group = QGroupBox("Detection Parameters")
        detection_layout = QGridLayout()

        self.detection_method = QComboBox()
        methods = ['deepsinse', 'ppi', 'classical']
        self.detection_method.addItems(methods)
        detection_layout.addWidget(QLabel("Method:"), 0, 0)
        detection_layout.addWidget(self.detection_method, 0, 1)

        self.roi_size = QSpinBox()
        self.roi_size.setRange(7, 21)
        self.roi_size.setValue(11)
        detection_layout.addWidget(QLabel("ROI Size:"), 1, 0)
        detection_layout.addWidget(self.roi_size, 1, 1)

        self.confidence_threshold = QDoubleSpinBox()
        self.confidence_threshold.setRange(0.1, 0.9)
        self.confidence_threshold.setValue(0.5)
        self.confidence_threshold.setDecimals(2)
        detection_layout.addWidget(QLabel("Confidence Threshold:"), 2, 0)
        detection_layout.addWidget(self.confidence_threshold, 2, 1)

        self.peak_threshold = QDoubleSpinBox()
        self.peak_threshold.setRange(0.1, 1.0)
        self.peak_threshold.setValue(0.3)
        self.peak_threshold.setDecimals(2)
        detection_layout.addWidget(QLabel("Peak Threshold:"), 3, 0)
        detection_layout.addWidget(self.peak_threshold, 3, 1)

        self.min_mass = QSpinBox()
        self.min_mass.setRange(1, 10000)
        self.min_mass.setValue(100)
        detection_layout.addWidget(QLabel("Min Mass:"), 4, 0)
        detection_layout.addWidget(self.min_mass, 4, 1)

        self.threshold = QDoubleSpinBox()
        self.threshold.setRange(0.01, 10.0)
        self.threshold.setValue(0.5)
        self.threshold.setDecimals(2)
        detection_layout.addWidget(QLabel("Intensity Threshold:"), 5, 0)
        detection_layout.addWidget(self.threshold, 5, 1)

        self.sigma = QDoubleSpinBox()
        self.sigma.setRange(0.1, 10.0)
        self.sigma.setValue(1.0)
        self.sigma.setDecimals(1)
        detection_layout.addWidget(QLabel("Sigma:"), 6, 0)
        detection_layout.addWidget(self.sigma, 6, 1)

        detection_group.setLayout(detection_layout)
        layout.addWidget(detection_group)

        # Tracking parameters
        tracking_group = QGroupBox("Tracking Parameters")
        tracking_layout = QGridLayout()

        self.tracking_method = QComboBox()
        tracking_methods = ['spinn', 'deep_spt', 'classical']
        self.tracking_method.addItems(tracking_methods)
        tracking_layout.addWidget(QLabel("Method:"), 0, 0)
        tracking_layout.addWidget(self.tracking_method, 0, 1)

        self.max_displacement = QDoubleSpinBox()
        self.max_displacement.setRange(1.0, 100.0)
        self.max_displacement.setValue(10.0)
        tracking_layout.addWidget(QLabel("Max Displacement:"), 1, 0)
        tracking_layout.addWidget(self.max_displacement, 1, 1)

        self.memory = QSpinBox()
        self.memory.setRange(0, 10)
        self.memory.setValue(3)
        tracking_layout.addWidget(QLabel("Memory:"), 2, 0)
        tracking_layout.addWidget(self.memory, 2, 1)

        self.sequence_length = QSpinBox()
        self.sequence_length.setRange(5, 20)
        self.sequence_length.setValue(10)
        tracking_layout.addWidget(QLabel("Sequence Length:"), 3, 0)
        tracking_layout.addWidget(self.sequence_length, 3, 1)

        tracking_group.setLayout(tracking_layout)
        layout.addWidget(tracking_group)

        # Classification parameters
        classification_group = QGroupBox("Classification Parameters")
        classification_layout = QGridLayout()

        self.classification_method = QComboBox()
        class_methods = ['dl_mss', 'atrack', 'hmm', 'classical']
        self.classification_method.addItems(class_methods)
        classification_layout.addWidget(QLabel("Method:"), 0, 0)
        classification_layout.addWidget(self.classification_method, 0, 1)

        self.localization_error = QDoubleSpinBox()
        self.localization_error.setRange(0.01, 0.5)
        self.localization_error.setValue(0.03)
        self.localization_error.setDecimals(3)
        classification_layout.addWidget(QLabel("Localization Error:"), 1, 0)
        classification_layout.addWidget(self.localization_error, 1, 1)

        classification_group.setLayout(classification_layout)
        layout.addWidget(classification_group)

        # Analysis parameters
        analysis_group = QGroupBox("Analysis Parameters")
        analysis_layout = QGridLayout()

        self.time_resolution = QDoubleSpinBox()
        self.time_resolution.setRange(0.001, 1000.0)
        self.time_resolution.setValue(1.0)
        self.time_resolution.setDecimals(3)
        analysis_layout.addWidget(QLabel("Time Resolution (s):"), 0, 0)
        analysis_layout.addWidget(self.time_resolution, 0, 1)

        self.pixel_size = QDoubleSpinBox()
        self.pixel_size.setRange(0.001, 10.0)
        self.pixel_size.setValue(0.1)
        self.pixel_size.setDecimals(3)
        analysis_layout.addWidget(QLabel("Pixel Size (μm):"), 1, 0)
        analysis_layout.addWidget(self.pixel_size, 1, 1)

        analysis_group.setLayout(analysis_layout)
        layout.addWidget(analysis_group)

        layout.addStretch()
        self.setLayout(layout)

    def get_parameters(self) -> Dict:
        """Get current parameter values for integrated system"""
        return {
            'detection': {
                'method': self.detection_method.currentText(),
                'roi_size': self.roi_size.value(),
                'confidence_threshold': self.confidence_threshold.value(),
                'peak_threshold': self.peak_threshold.value(),
                'min_mass': self.min_mass.value(),
                'threshold': self.threshold.value(),
                'sigma': self.sigma.value()
            },
            'tracking': {
                'method': self.tracking_method.currentText(),
                'max_displacement': self.max_displacement.value(),
                'memory': self.memory.value(),
                'sequence_length': self.sequence_length.value()
            },
            'classification': {
                'method': self.classification_method.currentText(),
                'localization_error': self.localization_error.value()
            },
            'analysis': {
                'time_resolution': self.time_resolution.value(),
                'pixel_size': self.pixel_size.value()
            }
        }

class ConsoleWidget(QWidget):
    """Interactive Python console (unchanged from original)"""

    def __init__(self, main_window):
        super().__init__()
        self.main_window = main_window
        self.setupUI()
        self.namespace = {
            'np': np,
            'plt': plt,
            'pd': pd,
            'cv2': cv2,
            'main': main_window
        }

    def setupUI(self):
        layout = QVBoxLayout()

        # Console output
        self.output = QTextEdit()
        self.output.setReadOnly(True)
        self.output.setFont(QFont("Consolas", 9))
        layout.addWidget(self.output)

        # Input line
        input_layout = QHBoxLayout()
        input_layout.addWidget(QLabel(">>> "))

        self.input_line = QLineEdit()
        self.input_line.returnPressed.connect(self.execute_command)
        input_layout.addWidget(self.input_line)

        layout.addLayout(input_layout)
        self.setLayout(layout)

        # Welcome message
        self.output.append("Advanced Particle Tracking Console - Integrated Edition")
        self.output.append("Available objects: np, plt, pd, cv2, main")
        self.output.append("Type 'help()' for available commands\n")

    def execute_command(self):
        """Execute Python command"""
        command = self.input_line.text()
        self.input_line.clear()

        if not command.strip():
            return

        self.output.append(f">>> {command}")

        try:
            # Update namespace with current results
            if hasattr(self.main_window, 'current_results'):
                self.namespace['results'] = self.main_window.current_results

            # Execute command
            result = eval(command, {'__builtins__': __builtins__}, self.namespace)

            if result is not None:
                self.output.append(str(result))
        except Exception as e:
            self.output.append(f"Error: {str(e)}")

        self.output.append("")

        # Scroll to bottom
        cursor = self.output.textCursor()
        cursor.movePosition(cursor.End)
        self.output.setTextCursor(cursor)

class MainWindow(QMainWindow):
    """Main application window"""

    def __init__(self):
        super().__init__()
        self.current_images = None
        self.current_results = None
        self.settings = QSettings('ParticleTracker', 'AdvancedSuite')
        self.setupUI()
        self.setupMenus()
        self.setupStatusBar()

        # Processing thread
        self.processing_thread = None

    def setupUI(self):
        self.setWindowTitle("Advanced Particle Tracking Suite v1.0")
        self.setGeometry(100, 100, 1400, 900)

        # Central widget with splitter
        central_widget = QWidget()
        self.setCentralWidget(central_widget)

        main_layout = QHBoxLayout()
        central_widget.setLayout(main_layout)

        # Main splitter
        main_splitter = QSplitter(Qt.Horizontal)
        main_layout.addWidget(main_splitter)

        # Left panel - Controls
        left_panel = QWidget()
        left_panel.setMaximumWidth(350)
        left_panel.setMinimumWidth(300)
        left_layout = QVBoxLayout()
        left_panel.setLayout(left_layout)

        # Load image controls
        load_group = QGroupBox("Image Loading")
        load_layout = QVBoxLayout()

        self.load_button = QPushButton("Load Image Sequence")
        self.load_button.clicked.connect(self.load_images)
        load_layout.addWidget(self.load_button)

        self.image_info_label = QLabel("No images loaded")
        load_layout.addWidget(self.image_info_label)

        load_group.setLayout(load_layout)
        left_layout.addWidget(load_group)

        # Parameters widget
        self.parameters_widget = ParametersWidget()
        left_layout.addWidget(self.parameters_widget)

        # Processing controls
        process_group = QGroupBox("Processing")
        process_layout = QVBoxLayout()

        self.process_button = QPushButton("Start Analysis")
        self.process_button.clicked.connect(self.start_processing)
        self.process_button.setEnabled(False)
        process_layout.addWidget(self.process_button)

        self.progress_bar = QProgressBar()
        process_layout.addWidget(self.progress_bar)

        process_group.setLayout(process_layout)
        left_layout.addWidget(process_group)

        left_layout.addStretch()
        main_splitter.addWidget(left_panel)

        # Right panel - Visualization and console
        right_splitter = QSplitter(Qt.Vertical)

        # Visualization tabs
        self.visualization_tabs = QTabWidget()

        # Main visualization
        self.visualization_widget = VisualizationWidget()
        self.visualization_tabs.addTab(self.visualization_widget, "Analysis Plots")

        # Results table (placeholder)
        self.results_table = QTableWidget()
        self.visualization_tabs.addTab(self.results_table, "Results Table")

        right_splitter.addWidget(self.visualization_tabs)

        # Console
        self.console_widget = ConsoleWidget(self)
        right_splitter.addWidget(self.console_widget)

        # Set splitter proportions
        right_splitter.setSizes([600, 200])

        main_splitter.addWidget(right_splitter)
        main_splitter.setSizes([350, 1050])

    def setupMenus(self):
        menubar = self.menuBar()

        # File menu
        file_menu = menubar.addMenu('File')

        load_action = QAction('Load Images...', self)
        load_action.triggered.connect(self.load_images)
        file_menu.addAction(load_action)

        file_menu.addSeparator()

        save_results_action = QAction('Save Results...', self)
        save_results_action.triggered.connect(self.save_results)
        file_menu.addAction(save_results_action)

        load_results_action = QAction('Load Results...', self)
        load_results_action.triggered.connect(self.load_results)
        file_menu.addAction(load_results_action)

        file_menu.addSeparator()

        export_csv_action = QAction('Export to CSV...', self)
        export_csv_action.triggered.connect(self.export_csv)
        file_menu.addAction(export_csv_action)

        file_menu.addSeparator()

        exit_action = QAction('Exit', self)
        exit_action.triggered.connect(self.close)
        file_menu.addAction(exit_action)

        # Analysis menu
        analysis_menu = menubar.addMenu('Analysis')

        start_analysis_action = QAction('Start Analysis', self)
        start_analysis_action.triggered.connect(self.start_processing)
        analysis_menu.addAction(start_analysis_action)

        # Help menu
        help_menu = menubar.addMenu('Help')

        about_action = QAction('About', self)
        about_action.triggered.connect(self.show_about)
        help_menu.addAction(about_action)

    def setupStatusBar(self):
        self.status_bar = self.statusBar()
        self.status_label = QLabel("Ready")
        self.status_bar.addWidget(self.status_label)

        # Add memory usage indicator
        self.memory_label = QLabel()
        self.status_bar.addPermanentWidget(self.memory_label)

        # Timer to update memory usage
        self.memory_timer = QTimer()
        self.memory_timer.timeout.connect(self.update_memory_usage)
        self.memory_timer.start(2000)  # Update every 2 seconds

    def update_memory_usage(self):
        """Update memory usage display"""
        try:
            import psutil
            process = psutil.Process()
            memory_mb = process.memory_info().rss / 1024 / 1024
            self.memory_label.setText(f"Memory: {memory_mb:.1f} MB")
        except ImportError:
            pass

    def load_images(self):
        """Load image sequence"""
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Load Image Sequence",
            "",
            "Image Files (*.tif *.tiff *.nd2 *.png *.jpg);;All Files (*)"
        )

        if file_path:
            try:
                self.status_label.setText("Loading images...")
                QApplication.processEvents()

                images, metadata = ImageLoader.load_image_sequence(file_path)

                if images.size > 0:
                    self.current_images = images

                    # Update UI
                    info_text = f"Loaded: {len(images)} frames, "
                    info_text += f"Size: {images.shape[1]}x{images.shape[2]}, "
                    info_text += f"Type: {images.dtype}"
                    self.image_info_label.setText(info_text)

                    self.process_button.setEnabled(True)
                    self.status_label.setText("Images loaded successfully")

                    logger.info(f"Loaded {len(images)} frames from {file_path}")
                else:
                    raise ValueError("No images loaded")

            except Exception as e:
                QMessageBox.critical(self, "Error", f"Failed to load images:\n{str(e)}")
                self.status_label.setText("Failed to load images")
                logger.error(f"Image loading failed: {e}")

    def start_processing(self):
        """Start image processing"""
        if self.current_images is None:
            QMessageBox.warning(self, "Warning", "Please load images first")
            return

        if self.processing_thread and self.processing_thread.isRunning():
            QMessageBox.warning(self, "Warning", "Processing already in progress")
            return

        # Get parameters
        parameters = self.parameters_widget.get_parameters()

        # Create and start processing thread
        self.processing_thread = ProcessingThread(self.current_images, parameters)
        self.processing_thread.progress_updated.connect(self.progress_bar.setValue)
        self.processing_thread.status_updated.connect(self.status_label.setText)
        self.processing_thread.results_ready.connect(self.on_results_ready)
        self.processing_thread.error_occurred.connect(self.on_processing_error)

        self.process_button.setEnabled(False)
        self.processing_thread.start()

    @pyqtSlot(dict)
    def on_results_ready(self, results):
        """Handle processing results"""
        self.current_results = results

        # Update visualization
        self.visualization_widget.update_results(results)

        # Update results table
        self.update_results_table(results)

        # Re-enable processing
        self.process_button.setEnabled(True)
        self.progress_bar.setValue(0)

        # Show summary
        analysis = results.get('analysis', {})
        summary = analysis.get('summary', {})

        summary_text = f"Analysis Complete!\n"
        summary_text += f"Total Tracks: {summary.get('total_tracks', 0)}\n"
        summary_text += f"Mean Track Length: {summary.get('mean_track_length', 0):.1f} frames"

        QMessageBox.information(self, "Processing Complete", summary_text)

        logger.info("Processing completed successfully")

    @pyqtSlot(str)
    def on_processing_error(self, error_message):
        """Handle processing errors"""
        self.process_button.setEnabled(True)
        self.progress_bar.setValue(0)
        self.status_label.setText("Processing failed")

        QMessageBox.critical(self, "Processing Error", error_message)
        logger.error(f"Processing error: {error_message}")

    def update_results_table(self, results):
        """Update results table with trajectory data"""
        trajectories = results.get('trajectories', [])

        if not trajectories:
            self.results_table.setRowCount(0)
            return

        # Set up table
        headers = ['Track ID', 'Length', 'Motion Type', 'Confidence', 'Mean X', 'Mean Y']
        self.results_table.setColumnCount(len(headers))
        self.results_table.setHorizontalHeaderLabels(headers)
        self.results_table.setRowCount(len(trajectories))

        # Fill table
        for i, traj in enumerate(trajectories):
            self.results_table.setItem(i, 0, QTableWidgetItem(str(traj.get('track_id', i))))
            self.results_table.setItem(i, 1, QTableWidgetItem(str(len(traj['x']))))
            self.results_table.setItem(i, 2, QTableWidgetItem(traj.get('motion_type', 'N/A')))
            self.results_table.setItem(i, 3, QTableWidgetItem(f"{traj.get('classification_confidence', 0):.2f}"))
            self.results_table.setItem(i, 4, QTableWidgetItem(f"{np.mean(traj['x']):.1f}"))
            self.results_table.setItem(i, 5, QTableWidgetItem(f"{np.mean(traj['y']):.1f}"))

        self.results_table.resizeColumnsToContents()

    def save_results(self):
        """Save results to file"""
        if not self.current_results:
            QMessageBox.warning(self, "Warning", "No results to save")
            return

        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "Save Results",
            "",
            "Pickle Files (*.pkl);;JSON Files (*.json)"
        )

        if file_path:
            try:
                if file_path.endswith('.json'):
                    # Convert numpy arrays to lists for JSON serialization
                    json_results = self._prepare_for_json(self.current_results)
                    with open(file_path, 'w') as f:
                        json.dump(json_results, f, indent=2)
                else:
                    with open(file_path, 'wb') as f:
                        pickle.dump(self.current_results, f)

                self.status_label.setText("Results saved successfully")
                logger.info(f"Results saved to {file_path}")
            except Exception as e:
                QMessageBox.critical(self, "Error", f"Failed to save results:\n{str(e)}")
                logger.error(f"Save results failed: {e}")

    def _prepare_for_json(self, obj):
        """Prepare object for JSON serialization"""
        if isinstance(obj, dict):
            return {k: self._prepare_for_json(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [self._prepare_for_json(item) for item in obj]
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, (np.int64, np.int32)):
            return int(obj)
        elif isinstance(obj, (np.float64, np.float32)):
            return float(obj)
        else:
            return obj

    def load_results(self):
        """Load results from file"""
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Load Results",
            "",
            "Pickle Files (*.pkl);;JSON Files (*.json)"
        )

        if file_path:
            try:
                if file_path.endswith('.json'):
                    with open(file_path, 'r') as f:
                        results = json.load(f)
                else:
                    with open(file_path, 'rb') as f:
                        results = pickle.load(f)

                self.current_results = results
                self.visualization_widget.update_results(results)
                self.update_results_table(results)

                self.status_label.setText("Results loaded successfully")
                logger.info(f"Results loaded from {file_path}")
            except Exception as e:
                QMessageBox.critical(self, "Error", f"Failed to load results:\n{str(e)}")
                logger.error(f"Load results failed: {e}")

    def export_csv(self):
        """Export results to CSV"""
        if not self.current_results:
            QMessageBox.warning(self, "Warning", "No results to export")
            return

        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "Export to CSV",
            "",
            "CSV Files (*.csv)"
        )

        if file_path:
            try:
                trajectories = self.current_results.get('trajectories', [])

                # Create DataFrame
                data = []
                for traj in trajectories:
                    track_id = traj.get('track_id', 0)
                    motion_type = traj.get('motion_type', 'N/A')
                    confidence = traj.get('classification_confidence', 0)

                    for i, (x, y, frame) in enumerate(zip(traj['x'], traj['y'], traj['frames'])):
                        data.append({
                            'track_id': track_id,
                            'frame': frame,
                            'x': x,
                            'y': y,
                            'motion_type': motion_type,
                            'confidence': confidence
                        })

                df = pd.DataFrame(data)
                df.to_csv(file_path, index=False)

                self.status_label.setText("Results exported to CSV successfully")
                logger.info(f"Results exported to {file_path}")
            except Exception as e:
                QMessageBox.critical(self, "Error", f"Failed to export CSV:\n{str(e)}")
                logger.error(f"CSV export failed: {e}")

    def show_about(self):
        """Show about dialog"""
        about_text = """
        Advanced Particle Tracking Suite v1.0

        A professional application implementing cutting-edge particle detection,
        tracking, classification and analysis methods for fluorescent microscopy.

        Features:
        • DeepSinse and PPI particle detection
        • DeepSPT and IMM tracking algorithms
        • DL-MSS and aTrack classification
        • Comprehensive analysis and visualization
        • Support for multiple image formats
        • Interactive Python console

        Built with PyQt5, OpenCV, scikit-image, and scientific Python stack.

        © 2024 Advanced Particle Tracking Suite
        """

        QMessageBox.about(self, "About", about_text)

    def closeEvent(self, event):
        """Handle application closing"""
        if self.processing_thread and self.processing_thread.isRunning():
            reply = QMessageBox.question(
                self, 'Exit',
                'Processing is still running. Do you want to quit anyway?',
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No
            )

            if reply == QMessageBox.Yes:
                self.processing_thread.terminate()
                self.processing_thread.wait()
                event.accept()
            else:
                event.ignore()
        else:
            event.accept()

def main():
    """Main application entry point"""
    app = QApplication(sys.argv)
    app.setStyle('Fusion')  # Modern look

    # Set application properties
    app.setApplicationName("Advanced Particle Tracking Suite")
    app.setApplicationVersion("1.0.0")
    app.setOrganizationName("Scientific Computing")

    # Create and show main window
    window = MainWindow()
    window.show()

    # Set up exception handling
    def handle_exception(exc_type, exc_value, exc_traceback):
        if issubclass(exc_type, KeyboardInterrupt):
            sys.__excepthook__(exc_type, exc_value, exc_traceback)
            return

        logger.critical("Uncaught exception", exc_info=(exc_type, exc_value, exc_traceback))
        QMessageBox.critical(None, "Error", f"An unexpected error occurred:\n{str(exc_value)}")

    sys.excepthook = handle_exception

    sys.exit(app.exec_())

if __name__ == '__main__':
    main()
