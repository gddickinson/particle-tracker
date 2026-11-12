"""Detection, tracking and classification performance metrics.

Moved unchanged from testing_benchmarks.py so it can be used without Qt.
"""

from typing import Dict, List, Tuple

import numpy as np


class PerformanceMetrics:
    """Calculate performance metrics for evaluation"""
    
    @staticmethod
    def detection_metrics(detected_particles: List[Dict], 
                         ground_truth: List[Dict],
                         distance_threshold: float = 3.0) -> Dict:
        """Calculate detection performance metrics"""
        
        if not ground_truth:
            return {'precision': 0, 'recall': 0, 'f1': 0, 'n_true': 0, 'n_detected': 0}
        
        # Create distance matrix
        gt_positions = np.array([[p['x'], p['y']] for p in ground_truth])
        det_positions = np.array([[p['x'], p['y']] for p in detected_particles]) if detected_particles else np.empty((0, 2))
        
        if len(det_positions) == 0:
            return {'precision': 0, 'recall': 0, 'f1': 0, 'n_true': len(ground_truth), 'n_detected': 0}
        
        # Calculate distances
        from scipy.spatial.distance import cdist
        distances = cdist(det_positions, gt_positions)
        
        # Find matches
        matched_detections = set()
        matched_ground_truth = set()
        
        # Greedy matching
        for i in range(len(distances)):
            for j in range(len(distances[i])):
                if distances[i, j] <= distance_threshold:
                    if i not in matched_detections and j not in matched_ground_truth:
                        matched_detections.add(i)
                        matched_ground_truth.add(j)
        
        # Calculate metrics
        true_positives = len(matched_detections)
        false_positives = len(detected_particles) - true_positives
        false_negatives = len(ground_truth) - true_positives
        
        precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) > 0 else 0
        recall = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        
        return {
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'true_positives': true_positives,
            'false_positives': false_positives,
            'false_negatives': false_negatives,
            'n_true': len(ground_truth),
            'n_detected': len(detected_particles)
        }
    
    @staticmethod
    def tracking_metrics(predicted_trajectories: List[Dict], 
                        ground_truth_trajectories: List[Dict],
                        distance_threshold: float = 5.0) -> Dict:
        """Calculate tracking performance metrics"""
        
        if not ground_truth_trajectories or not predicted_trajectories:
            return {'accuracy': 0, 'completeness': 0, 'track_purity': 0, 'n_switches': 0}
        
        # Match trajectories
        matched_tracks = 0
        total_length = 0
        correct_assignments = 0
        identity_switches = 0
        
        for gt_traj in ground_truth_trajectories:
            gt_positions = list(zip(gt_traj['x'], gt_traj['y'], gt_traj['frames']))
            
            # Find best matching predicted trajectory
            best_match = None
            best_overlap = 0
            
            for pred_traj in predicted_trajectories:
                pred_positions = list(zip(pred_traj['x'], pred_traj['y'], pred_traj['frames']))
                
                # Calculate temporal overlap
                overlap = PerformanceMetrics._calculate_trajectory_overlap(
                    gt_positions, pred_positions, distance_threshold
                )
                
                if overlap > best_overlap:
                    best_overlap = overlap
                    best_match = pred_traj
            
            if best_match and best_overlap > 0.5:  # At least 50% overlap
                matched_tracks += 1
                correct_assignments += best_overlap * len(gt_positions)
            
            total_length += len(gt_positions)
        
        accuracy = correct_assignments / total_length if total_length > 0 else 0
        completeness = matched_tracks / len(ground_truth_trajectories) if ground_truth_trajectories else 0
        
        return {
            'accuracy': accuracy,
            'completeness': completeness,
            'matched_tracks': matched_tracks,
            'total_gt_tracks': len(ground_truth_trajectories),
            'total_pred_tracks': len(predicted_trajectories)
        }
    
    @staticmethod
    def _calculate_trajectory_overlap(gt_positions: List[Tuple], 
                                    pred_positions: List[Tuple],
                                    distance_threshold: float) -> float:
        """Calculate overlap between two trajectories"""
        if not gt_positions or not pred_positions:
            return 0.0
        
        # Create frame-based lookup for predicted trajectory
        pred_dict = {frame: (x, y) for x, y, frame in pred_positions}
        
        overlapping_frames = 0
        for gt_x, gt_y, gt_frame in gt_positions:
            if gt_frame in pred_dict:
                pred_x, pred_y = pred_dict[gt_frame]
                distance = np.sqrt((gt_x - pred_x)**2 + (gt_y - pred_y)**2)
                if distance <= distance_threshold:
                    overlapping_frames += 1
        
        return overlapping_frames / len(gt_positions)
    
    @staticmethod
    def classification_metrics(predicted_classes: List[str], 
                             true_classes: List[str]) -> Dict:
        """Calculate classification performance metrics"""
        from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
        
        if not predicted_classes or not true_classes:
            return {'accuracy': 0, 'report': {}, 'confusion_matrix': np.array([])}
        
        accuracy = accuracy_score(true_classes, predicted_classes)
        report = classification_report(true_classes, predicted_classes, output_dict=True, zero_division=0)
        conf_matrix = confusion_matrix(true_classes, predicted_classes)
        
        return {
            'accuracy': accuracy,
            'report': report,
            'confusion_matrix': conf_matrix
        }
