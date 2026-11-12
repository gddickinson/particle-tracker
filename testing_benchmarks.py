#!/usr/bin/env python3
"""
Testing Framework and Benchmarks for Advanced Particle Tracking Suite

This module provides comprehensive testing and benchmarking capabilities:
- Unit tests for all components
- Performance benchmarks
- Validation against ground truth data
- Comparison between different algorithms
- Synthetic data generation for testing
- Statistical validation methods
"""

import unittest
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import time
import json
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any, Callable
import warnings
warnings.filterwarnings('ignore')

# Import our modules
try:
    # Qt-free engine (the same classes particle_tracking_suite re-exports)
    from ptsuite.detection import ParticleDetector
    from ptsuite.tracking import ParticleTracker
    from ptsuite.classification import TrajectoryClassifier
    from ptsuite.analysis import AnalysisEngine
    from ptsuite.image_io import ImageLoader
    from advanced_algorithms import (
        DeepSinseDetector, SPINNTracker, DLMSSClassifier,
        ATrackClassifier
    )
    HAS_MODULES = True
except ImportError:
    HAS_MODULES = False
    print("Warning: Main modules not found. Some tests will be skipped.")
# Synthetic data and metrics live in the Qt-free ptsuite package.
from ptsuite.synthetic import SyntheticDataGenerator
from ptsuite.metrics import PerformanceMetrics

class UnitTests(unittest.TestCase):
    """Unit tests for all components"""
    
    def setUp(self):
        """Set up test fixtures"""
        self.generator = SyntheticDataGenerator()
        self.test_images, self.test_particles = self.generator.generate_test_images(5)
        
    def test_synthetic_data_generation(self):
        """Test synthetic data generation"""
        movie, trajectories = self.generator.generate_particle_movie(
            n_frames=10, n_particles=5
        )
        
        self.assertEqual(movie.shape, (10, 512, 512))
        self.assertEqual(len(trajectories), 5)
        
        for traj in trajectories:
            self.assertIn('x', traj)
            self.assertIn('y', traj)
            self.assertIn('motion_type', traj)
            self.assertEqual(len(traj['x']), 10)
    
    @unittest.skipUnless(HAS_MODULES, "Main modules not available")
    def test_particle_detector(self):
        """Test particle detection"""
        detector = ParticleDetector()
        
        # Test with synthetic image
        particles = detector.detect_particles(self.test_images[0])
        
        self.assertIsInstance(particles, list)
        if particles:
            particle = particles[0]
            self.assertIn('x', particle)
            self.assertIn('y', particle)
            self.assertIn('intensity', particle)
            self.assertIn('confidence', particle)
    
    @unittest.skipUnless(HAS_MODULES, "Main modules not available")
    def test_particle_tracker(self):
        """Test particle tracking"""
        tracker = ParticleTracker()
        
        # Create mock particle frames
        particle_frames = []
        for i in range(5):
            frame_particles = [
                {'x': 100 + i*2, 'y': 100 + i*1, 'intensity': 1000, 'frame': i},
                {'x': 200 + i*1, 'y': 200 + i*2, 'intensity': 1000, 'frame': i}
            ]
            particle_frames.append(frame_particles)
        
        trajectories = tracker.track_particles(particle_frames)
        
        self.assertIsInstance(trajectories, list)
        if trajectories:
            traj = trajectories[0]
            self.assertIn('x', traj)
            self.assertIn('y', traj)
            self.assertIn('track_id', traj)
    
    @unittest.skipUnless(HAS_MODULES, "Main modules not available")
    def test_trajectory_classifier(self):
        """Test trajectory classification"""
        classifier = TrajectoryClassifier()
        
        # Create test trajectory
        test_trajectory = {
            'x': [100, 102, 104, 106, 108],
            'y': [100, 101, 102, 103, 104],
            'frames': [0, 1, 2, 3, 4],
            'track_id': 0
        }
        
        trajectories = classifier.classify_trajectories([test_trajectory])
        
        self.assertEqual(len(trajectories), 1)
        self.assertIn('motion_type', trajectories[0])
    
    def test_performance_metrics(self):
        """Test performance metrics calculation"""
        # Test detection metrics
        ground_truth = [{'x': 100, 'y': 100}, {'x': 200, 'y': 200}]
        detected = [{'x': 101, 'y': 99}, {'x': 150, 'y': 150}]  # One match, one miss
        
        metrics = PerformanceMetrics.detection_metrics(detected, ground_truth, distance_threshold=5)
        
        self.assertIn('precision', metrics)
        self.assertIn('recall', metrics)
        self.assertIn('f1', metrics)
        self.assertGreater(metrics['recall'], 0)  # Should detect at least one

class BenchmarkSuite:
    """Comprehensive benchmarking suite"""
    
    def __init__(self, output_dir: str = "benchmark_results"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        self.generator = SyntheticDataGenerator()
        self.results = {}
        
    def run_detection_benchmark(self, methods: List[str] = None) -> Dict:
        """Benchmark detection methods"""
        if methods is None:
            methods = ['classical', 'ppi']  # Add 'deepsinse' if TensorFlow available
            
        print("Running detection benchmark...")
        
        # Generate test data
        test_images, ground_truth_particles = self.generator.generate_test_images(20)
        
        results = {}
        
        for method in methods:
            print(f"  Testing {method}...")
            
            if not HAS_MODULES:
                print(f"    Skipping {method} - modules not available")
                continue
                
            detector = ParticleDetector()
            detector.method = method
            
            method_results = {
                'precision': [],
                'recall': [],
                'f1': [],
                'processing_time': []
            }
            
            for i, (image, gt_particles) in enumerate(zip(test_images, ground_truth_particles)):
                start_time = time.time()
                detected_particles = detector.detect_particles(image)
                processing_time = time.time() - start_time
                
                metrics = PerformanceMetrics.detection_metrics(detected_particles, gt_particles)
                
                method_results['precision'].append(metrics['precision'])
                method_results['recall'].append(metrics['recall'])
                method_results['f1'].append(metrics['f1'])
                method_results['processing_time'].append(processing_time)
            
            # Calculate averages
            results[method] = {
                'mean_precision': np.mean(method_results['precision']),
                'mean_recall': np.mean(method_results['recall']),
                'mean_f1': np.mean(method_results['f1']),
                'mean_processing_time': np.mean(method_results['processing_time']),
                'std_f1': np.std(method_results['f1']),
                'raw_results': method_results
            }
        
        self.results['detection'] = results
        return results
    
    def run_tracking_benchmark(self, methods: List[str] = None) -> Dict:
        """Benchmark tracking methods"""
        if methods is None:
            methods = ['deep_spt', 'classical']
            
        print("Running tracking benchmark...")
        
        # Generate test data with known trajectories
        movie, ground_truth_trajectories = self.generator.generate_particle_movie(
            n_frames=50, n_particles=10
        )
        
        # Convert to particle detections (simulate perfect detection)
        particle_frames = []
        for frame in range(len(movie)):
            frame_particles = []
            for traj in ground_truth_trajectories:
                if frame < len(traj['x']):
                    frame_particles.append({
                        'x': traj['x'][frame] + np.random.normal(0, 0.1),  # Add small noise
                        'y': traj['y'][frame] + np.random.normal(0, 0.1),
                        'intensity': 1000,
                        'frame': frame
                    })
            particle_frames.append(frame_particles)
        
        results = {}
        
        for method in methods:
            print(f"  Testing {method}...")
            
            if not HAS_MODULES:
                print(f"    Skipping {method} - modules not available")
                continue
            
            tracker = ParticleTracker()
            tracker.method = method
            
            start_time = time.time()
            predicted_trajectories = tracker.track_particles(particle_frames)
            processing_time = time.time() - start_time
            
            metrics = PerformanceMetrics.tracking_metrics(
                predicted_trajectories, ground_truth_trajectories
            )
            
            results[method] = {
                'accuracy': metrics['accuracy'],
                'completeness': metrics['completeness'],
                'processing_time': processing_time,
                'n_predicted_tracks': len(predicted_trajectories),
                'n_ground_truth_tracks': len(ground_truth_trajectories)
            }
        
        self.results['tracking'] = results
        return results
    
    def run_classification_benchmark(self, methods: List[str] = None) -> Dict:
        """Benchmark classification methods"""
        if methods is None:
            methods = ['dl_mss']
            
        print("Running classification benchmark...")
        
        # Generate trajectories with known motion types
        test_trajectories = []
        true_classes = []
        
        motion_types = ['brownian', 'directed', 'confined', 'anomalous']
        
        for motion_type in motion_types:
            for _ in range(25):  # 25 trajectories per type
                movie, trajs = self.generator.generate_particle_movie(
                    n_frames=30, 
                    n_particles=1,
                    motion_types={motion_type: 1.0}
                )
                test_trajectories.append(trajs[0])
                true_classes.append(motion_type)
        
        results = {}
        
        for method in methods:
            print(f"  Testing {method}...")
            
            if not HAS_MODULES:
                print(f"    Skipping {method} - modules not available")
                continue
            
            classifier = TrajectoryClassifier()
            classifier.method = method
            
            start_time = time.time()
            classified_trajectories = classifier.classify_trajectories(test_trajectories.copy())
            processing_time = time.time() - start_time
            
            predicted_classes = [t.get('motion_type', 'undetermined') for t in classified_trajectories]
            
            metrics = PerformanceMetrics.classification_metrics(predicted_classes, true_classes)
            
            results[method] = {
                'accuracy': metrics['accuracy'],
                'processing_time': processing_time,
                'classification_report': metrics['report'],
                'confusion_matrix': metrics['confusion_matrix'].tolist()
            }
        
        self.results['classification'] = results
        return results
    
    def run_full_benchmark(self) -> Dict:
        """Run complete benchmark suite"""
        print("Starting full benchmark suite...")
        
        full_results = {}
        
        # Detection benchmark
        full_results['detection'] = self.run_detection_benchmark()
        
        # Tracking benchmark
        full_results['tracking'] = self.run_tracking_benchmark()
        
        # Classification benchmark
        full_results['classification'] = self.run_classification_benchmark()
        
        # Save results
        self.save_results(full_results)
        
        # Generate report
        self.generate_report(full_results)
        
        return full_results
    
    def save_results(self, results: Dict):
        """Save benchmark results to file"""
        output_file = self.output_dir / "benchmark_results.json"
        
        # Convert numpy arrays to lists for JSON serialization
        serializable_results = self._make_serializable(results)
        
        with open(output_file, 'w') as f:
            json.dump(serializable_results, f, indent=2)
        
        print(f"Results saved to {output_file}")
    
    def _make_serializable(self, obj):
        """Convert numpy arrays to lists for JSON serialization"""
        if isinstance(obj, dict):
            return {k: self._make_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [self._make_serializable(item) for item in obj]
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, (np.int64, np.int32)):
            return int(obj)
        elif isinstance(obj, (np.float64, np.float32)):
            return float(obj)
        else:
            return obj
    
    def generate_report(self, results: Dict):
        """Generate benchmark report with visualizations"""
        print("Generating benchmark report...")
        
        # Create figure with subplots
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('Particle Tracking Benchmark Results', fontsize=16, fontweight='bold')
        
        # Detection performance
        if 'detection' in results:
            self._plot_detection_results(results['detection'], axes[0, 0])
        
        # Tracking performance
        if 'tracking' in results:
            self._plot_tracking_results(results['tracking'], axes[0, 1])
        
        # Classification performance
        if 'classification' in results:
            self._plot_classification_results(results['classification'], axes[1, 0])
        
        # Processing time comparison
        self._plot_processing_times(results, axes[1, 1])
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'benchmark_report.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # Generate text report
        self._generate_text_report(results)
        
        print(f"Report saved to {self.output_dir}")
    
    def _plot_detection_results(self, detection_results: Dict, ax):
        """Plot detection benchmark results"""
        methods = list(detection_results.keys())
        f1_scores = [detection_results[method]['mean_f1'] for method in methods]
        f1_stds = [detection_results[method]['std_f1'] for method in methods]
        
        bars = ax.bar(methods, f1_scores, yerr=f1_stds, capsize=5, alpha=0.7)
        ax.set_title('Detection Performance (F1 Score)')
        ax.set_ylabel('F1 Score')
        ax.set_ylim(0, 1)
        
        # Add value labels on bars
        for bar, f1 in zip(bars, f1_scores):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                   f'{f1:.3f}', ha='center', va='bottom')
    
    def _plot_tracking_results(self, tracking_results: Dict, ax):
        """Plot tracking benchmark results"""
        methods = list(tracking_results.keys())
        accuracies = [tracking_results[method]['accuracy'] for method in methods]
        
        bars = ax.bar(methods, accuracies, alpha=0.7)
        ax.set_title('Tracking Performance (Accuracy)')
        ax.set_ylabel('Accuracy')
        ax.set_ylim(0, 1)
        
        for bar, acc in zip(bars, accuracies):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                   f'{acc:.3f}', ha='center', va='bottom')
    
    def _plot_classification_results(self, classification_results: Dict, ax):
        """Plot classification benchmark results"""
        methods = list(classification_results.keys())
        accuracies = [classification_results[method]['accuracy'] for method in methods]
        
        bars = ax.bar(methods, accuracies, alpha=0.7)
        ax.set_title('Classification Performance (Accuracy)')
        ax.set_ylabel('Accuracy')
        ax.set_ylim(0, 1)
        
        for bar, acc in zip(bars, accuracies):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                   f'{acc:.3f}', ha='center', va='bottom')
    
    def _plot_processing_times(self, results: Dict, ax):
        """Plot processing time comparison"""
        all_times = {}
        
        for category, category_results in results.items():
            for method, method_results in category_results.items():
                if 'processing_time' in method_results:
                    key = f"{category}_{method}"
                    all_times[key] = method_results['processing_time']
                elif 'mean_processing_time' in method_results:
                    key = f"{category}_{method}"
                    all_times[key] = method_results['mean_processing_time']
        
        if all_times:
            methods = list(all_times.keys())
            times = list(all_times.values())
            
            bars = ax.bar(methods, times, alpha=0.7)
            ax.set_title('Processing Time Comparison')
            ax.set_ylabel('Time (seconds)')
            ax.tick_params(axis='x', rotation=45)
            
            for bar, time_val in zip(bars, times):
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(times)*0.01, 
                       f'{time_val:.3f}s', ha='center', va='bottom', rotation=45)
    
    def _generate_text_report(self, results: Dict):
        """Generate detailed text report"""
        report_file = self.output_dir / 'benchmark_report.txt'
        
        with open(report_file, 'w') as f:
            f.write("PARTICLE TRACKING BENCHMARK REPORT\n")
            f.write("=" * 50 + "\n\n")
            
            # Detection results
            if 'detection' in results:
                f.write("DETECTION PERFORMANCE\n")
                f.write("-" * 20 + "\n")
                for method, metrics in results['detection'].items():
                    f.write(f"\n{method.upper()}:\n")
                    f.write(f"  Precision: {metrics['mean_precision']:.3f}\n")
                    f.write(f"  Recall: {metrics['mean_recall']:.3f}\n")
                    f.write(f"  F1-Score: {metrics['mean_f1']:.3f} ± {metrics['std_f1']:.3f}\n")
                    f.write(f"  Processing Time: {metrics['mean_processing_time']:.3f}s\n")
                f.write("\n")
            
            # Tracking results
            if 'tracking' in results:
                f.write("TRACKING PERFORMANCE\n")
                f.write("-" * 20 + "\n")
                for method, metrics in results['tracking'].items():
                    f.write(f"\n{method.upper()}:\n")
                    f.write(f"  Accuracy: {metrics['accuracy']:.3f}\n")
                    f.write(f"  Completeness: {metrics['completeness']:.3f}\n")
                    f.write(f"  Processing Time: {metrics['processing_time']:.3f}s\n")
                    f.write(f"  Predicted Tracks: {metrics['n_predicted_tracks']}\n")
                    f.write(f"  Ground Truth Tracks: {metrics['n_ground_truth_tracks']}\n")
                f.write("\n")
            
            # Classification results
            if 'classification' in results:
                f.write("CLASSIFICATION PERFORMANCE\n")
                f.write("-" * 25 + "\n")
                for method, metrics in results['classification'].items():
                    f.write(f"\n{method.upper()}:\n")
                    f.write(f"  Overall Accuracy: {metrics['accuracy']:.3f}\n")
                    f.write(f"  Processing Time: {metrics['processing_time']:.3f}s\n")
                    
                    if 'classification_report' in metrics:
                        report = metrics['classification_report']
                        f.write("  Per-class Performance:\n")
                        for class_name, class_metrics in report.items():
                            if isinstance(class_metrics, dict) and 'precision' in class_metrics:
                                f.write(f"    {class_name}: P={class_metrics['precision']:.3f}, "
                                       f"R={class_metrics['recall']:.3f}, "
                                       f"F1={class_metrics['f1-score']:.3f}\n")
                f.write("\n")
            
            f.write("Report generated on: " + time.strftime("%Y-%m-%d %H:%M:%S"))

def run_tests():
    """Run unit tests"""
    print("Running unit tests...")
    
    # Create test suite
    test_loader = unittest.TestLoader()
    test_suite = test_loader.loadTestsFromTestCase(UnitTests)
    
    # Run tests
    test_runner = unittest.TextTestRunner(verbosity=2)
    result = test_runner.run(test_suite)
    
    return result.wasSuccessful()

def main():
    """Main function to run tests and benchmarks"""
    print("Advanced Particle Tracking Suite - Testing and Benchmarks")
    print("=" * 60)
    
    # Run unit tests
    print("\n1. Running Unit Tests...")
    test_success = run_tests()
    
    if test_success:
        print("✓ All unit tests passed!")
    else:
        print("✗ Some unit tests failed!")
    
    # Run benchmarks
    print("\n2. Running Benchmarks...")
    benchmark = BenchmarkSuite()
    results = benchmark.run_full_benchmark()
    
    print("\n3. Benchmark Summary:")
    print("-" * 20)
    
    # Print summary
    if 'detection' in results:
        best_detection = max(results['detection'].items(), key=lambda x: x[1]['mean_f1'])
        print(f"Best Detection Method: {best_detection[0]} (F1: {best_detection[1]['mean_f1']:.3f})")
    
    if 'tracking' in results:
        best_tracking = max(results['tracking'].items(), key=lambda x: x[1]['accuracy'])
        print(f"Best Tracking Method: {best_tracking[0]} (Accuracy: {best_tracking[1]['accuracy']:.3f})")
    
    if 'classification' in results:
        best_classification = max(results['classification'].items(), key=lambda x: x[1]['accuracy'])
        print(f"Best Classification Method: {best_classification[0]} (Accuracy: {best_classification[1]['accuracy']:.3f})")
    
    print(f"\nDetailed results saved to: {benchmark.output_dir}")
    print("Testing and benchmarking complete!")

if __name__ == "__main__":
    main()
