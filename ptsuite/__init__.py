"""Qt-free engine of the Particle Tracking Suite.

Contents:
- optional.py       optional-dependency flags (TensorFlow/sklearn, tifffile/nd2, advanced_algorithms)
- detection.py      ParticleDetector (DeepSinse-style ROI scoring, PPI, classical peaks)
- tracking.py       ParticleTracker (classical greedy linking with memory, SPINN)
- classification.py TrajectoryClassifier (rule-based features, DL-MSS, aTrack)
- analysis.py       AnalysisEngine (summary, diffusion, motion states, quality, ...)
- image_io.py       ImageLoader (TIFF/OME-TIFF, ND2, single images)
- synthetic.py      SyntheticDataGenerator (simulated movies with ground truth)
- metrics.py        PerformanceMetrics (detection / tracking / classification scores)

The PyQt5 desktop app (particle_tracking_suite.py) imports these back.
"""
