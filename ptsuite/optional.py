"""Optional dependency flags and the objects they provide.

Moved from particle_tracking_suite.py. Each flag is False when the package is
missing; the names it provides are then set to None so the engine modules can
still import them.
"""

# Machine learning libraries
try:
    import tensorflow as tf
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA
    from sklearn.cluster import KMeans, DBSCAN
    from sklearn.metrics import classification_report, confusion_matrix
    HAS_ML = True
except ImportError:
    HAS_ML = False
    StandardScaler = None
    print("Warning: TensorFlow/Scikit-learn not available. ML features disabled.")

# Image I/O libraries
try:
    from tifffile import imread as tiff_imread, imsave as tiff_imsave
    from nd2reader import ND2Reader
    HAS_IMAGING = True
except ImportError:
    HAS_IMAGING = False
    tiff_imread = ND2Reader = None
    print("Warning: Advanced imaging libraries not available. Using basic I/O.")

# Import the research-based algorithms
try:
    from advanced_algorithms import DeepSinseDetector, SPINNTracker, DLMSSClassifier, ATrackClassifier
    HAS_ADVANCED_ALGORITHMS = True
    print("Research algorithms loaded successfully")
except ImportError as e:
    HAS_ADVANCED_ALGORITHMS = False
    DeepSinseDetector = SPINNTracker = DLMSSClassifier = ATrackClassifier = None
    print(f"Warning: Advanced algorithms not available: {e}")
