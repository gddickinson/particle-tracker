"""Physical pixel size and frame interval from image-file metadata (OME-TIFF, ImageJ TIFF, ND2).

Returns {'pixel_size': um per pixel or None, 'time_interval': s per frame or None, 'source': str}.
Values from the file are preferred over typed-in defaults; callers report which was used.
"""
import logging
import xml.etree.ElementTree as ET

logger = logging.getLogger(__name__)

LENGTH_TO_UM = {'µm': 1.0, 'um': 1.0, 'micron': 1.0, 'microns': 1.0, 'micrometer': 1.0, '\\u00b5m': 1.0,
                'nm': 1e-3, 'mm': 1e3, 'm': 1e6, 'pm': 1e-6}
TIME_TO_S = {'s': 1.0, 'sec': 1.0, 'ms': 1e-3, 'µs': 1e-6, 'us': 1e-6, 'min': 60.0, 'h': 3600.0}


def _num(v):
    try:
        v = float(v)
        return v if v > 0 else None
    except (TypeError, ValueError):
        return None


def from_ome_xml(xml: str):
    root = ET.fromstring(xml)
    pixels = next((e for e in root.iter() if e.tag.endswith('Pixels')), None)
    if pixels is None:
        return None, None
    size = _num(pixels.get('PhysicalSizeX'))
    if size is not None:
        size *= LENGTH_TO_UM.get(pixels.get('PhysicalSizeXUnit', 'µm'), float('nan'))
    dt = _num(pixels.get('TimeIncrement'))
    if dt is not None:
        dt *= TIME_TO_S.get(pixels.get('TimeIncrementUnit', 's'), float('nan'))
    clean = lambda v: v if v is not None and v == v else None   # drop NaN from unknown units
    return clean(size), clean(dt)


def from_tiff(path):
    """Scale from an OME-TIFF or ImageJ TIFF (tifffile); empty result if neither is present."""
    out = {'pixel_size': None, 'time_interval': None, 'source': 'not in file'}
    try:
        import tifffile
        with tifffile.TiffFile(str(path)) as tf:
            if tf.ome_metadata:
                size, dt = from_ome_xml(tf.ome_metadata)
                if size or dt:
                    return {'pixel_size': size, 'time_interval': dt, 'source': 'OME metadata'}
            ij = tf.imagej_metadata
            if ij:
                unit = str(ij.get('unit', '')).strip().lower()
                tag = tf.pages[0].tags.get('XResolution')
                factor = LENGTH_TO_UM.get(unit)
                if tag is not None and factor:
                    num, den = tag.value
                    if num:
                        out['pixel_size'] = den / num * factor
                out['time_interval'] = _num(ij.get('finterval'))
                if out['pixel_size'] or out['time_interval']:
                    out['source'] = 'ImageJ metadata'
    except Exception as e:   # metadata is optional; never fail the load because of it
        logger.warning(f"Could not read scale metadata from {path}: {e}")
    return out
