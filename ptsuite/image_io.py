"""Image-sequence loading (TIFF/OME-TIFF, ND2, single images).

Moved unchanged from particle_tracking_suite.py so it can be used without Qt.
Note: the returned metadata pixel_size/time_interval are defaults (0.1 um,
1.0 s) unless the ND2 reader supplies them; TIFF metadata is not parsed.
"""

from pathlib import Path
from typing import Dict, Tuple

import cv2
import numpy as np

from .optional import HAS_ND2, HAS_TIFFFILE, ND2Reader, tiff_imread

import logging

logger = logging.getLogger(__name__)


class ImageLoader:
    """Advanced image loading supporting multiple microscopy formats"""

    @staticmethod
    def load_image_sequence(file_path: str) -> Tuple[np.ndarray, Dict]:
        """Load image sequence from various formats"""
        file_path = Path(file_path)
        metadata = {'pixel_size': 0.1, 'time_interval': 1.0, 'channels': 1}

        try:
            if file_path.suffix.lower() in ['.tif', '.tiff']:
                return ImageLoader._load_tiff(file_path, metadata)
            elif file_path.suffix.lower() == '.nd2' and HAS_ND2:
                return ImageLoader._load_nd2(file_path, metadata)
            else:
                # Fallback to basic image loading
                return ImageLoader._load_basic(file_path, metadata)
        except Exception as e:
            logger.error(f"Failed to load image: {e}")
            return np.array([]), metadata

    @staticmethod
    def _load_tiff(file_path: Path, metadata: Dict) -> Tuple[np.ndarray, Dict]:
        """Load TIFF/OME-TIFF files"""
        if HAS_TIFFFILE:
            images = tiff_imread(str(file_path))
        else:
            # Fallback using OpenCV
            img = cv2.imread(str(file_path), cv2.IMREAD_UNCHANGED)
            if img is None:
                raise ValueError("Could not load image")
            if len(img.shape) == 3:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            images = np.array([img])

        if len(images.shape) == 2:
            images = images[np.newaxis, ...]

        return images, metadata

    @staticmethod
    def _load_nd2(file_path: Path, metadata: Dict) -> Tuple[np.ndarray, Dict]:
        """Load Nikon ND2 files"""
        with ND2Reader(str(file_path)) as images:
            metadata.update({
                'pixel_size': getattr(images.metadata, 'pixel_microns', 0.1),
                'time_interval': getattr(images.metadata, 'time_interval', 1.0),
                'channels': len(images.metadata.get('channels', [''])),
            })

            # Load all frames
            frames = []
            for frame in images:
                if len(frame.shape) == 3:
                    frame = np.mean(frame, axis=2)  # Convert to grayscale
                frames.append(frame)

            return np.array(frames), metadata

    @staticmethod
    def _load_basic(file_path: Path, metadata: Dict) -> Tuple[np.ndarray, Dict]:
        """Basic image loading fallback"""
        img = cv2.imread(str(file_path), cv2.IMREAD_UNCHANGED)
        if img is None:
            raise ValueError("Could not load image")

        if len(img.shape) == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        return np.array([img]), metadata
