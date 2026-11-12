"""Optional dependency flags and the objects they provide.

Each optional package is imported on its own, so a missing one only disables
the feature that needs it. Names a missing package would provide are set to
None so the engine modules can still import them.

- HAS_TF       TensorFlow (DeepSinse CNN / SPINN / DL-MSS training)
- HAS_SKLEARN  scikit-learn (StandardScaler in TrajectoryClassifier)
- HAS_ML       both of the above (kept for compatibility)
- HAS_TIFFFILE tifffile (multi-page TIFF / OME-TIFF stacks)
- HAS_ND2      nd2reader (Nikon .nd2)
- HAS_IMAGING  both of the above (kept for compatibility)
- HAS_ADVANCED_ALGORITHMS  advanced_algorithms importable
"""

try:
    import tensorflow as tf  # noqa: F401
    HAS_TF = True
except ImportError:
    HAS_TF = False

try:
    from sklearn.preprocessing import StandardScaler
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False
    StandardScaler = None

HAS_ML = HAS_TF and HAS_SKLEARN
if not HAS_ML:
    print("Warning: TensorFlow/Scikit-learn not available. ML features disabled.")

try:
    from tifffile import imread as tiff_imread
    HAS_TIFFFILE = True
except ImportError:
    HAS_TIFFFILE = False
    tiff_imread = None

try:
    from nd2reader import ND2Reader
    HAS_ND2 = True
except ImportError:
    HAS_ND2 = False
    ND2Reader = None

HAS_IMAGING = HAS_TIFFFILE and HAS_ND2
if not HAS_IMAGING:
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
