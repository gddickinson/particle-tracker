"""Physical units for analysis results: pixel size (um per pixel) and frame interval (s per frame).

Positions, detections and tracks stay in pixels and frames (x = column, y = row, pixel-centre
convention). Derived quantities (diffusion coefficients, speeds, lengths, rates) are converted by
AnalysisEngine with a Units object built from the 'analysis' parameters:
    pixel_size       um per pixel   (GUI "Pixel Size (um)")
    time_resolution  s per frame    (GUI "Time Resolution (s)")
When either is missing, that dimension stays in pixels or frames, and Units.describe() says so; the
output always carries its units so numbers from different scales are never mixed silently.
"""
from typing import Dict, Optional


def _positive(v) -> Optional[float]:
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return v if v > 0 else None


class Units:
    def __init__(self, pixel_size_um=None, time_resolution_s=None, pixel_size_source='parameters'):
        self.px = _positive(pixel_size_um)
        self.dt = _positive(time_resolution_s)
        self.pixel_size_source = pixel_size_source if self.px else 'not set'

    @classmethod
    def from_params(cls, analysis_params: Dict) -> 'Units':
        p = analysis_params or {}
        return cls(p.get('pixel_size'), p.get('time_resolution'), p.get('pixel_size_source', 'parameters'))

    # unit labels
    @property
    def length_unit(self):
        return 'µm' if self.px else 'px'

    @property
    def time_unit(self):
        return 's' if self.dt else 'frame'

    # conversions from pixels / frames
    def length(self, v):
        return v * self.px if self.px else v

    def area(self, v):
        return v * self.px ** 2 if self.px else v

    def time(self, v):
        return v * self.dt if self.dt else v

    def diffusion(self, d_px2_per_frame):
        return self.area(d_px2_per_frame) / (self.dt or 1.0)

    def speed(self, v_px_per_frame):
        return self.length(v_px_per_frame) / (self.dt or 1.0)

    def rate(self, k_per_frame):
        return k_per_frame / (self.dt or 1.0)

    def localization_error_px(self, err_um):
        """Localisation error given in um, in pixels (the trajectory-model units); unchanged without a pixel size."""
        err = _positive(err_um)
        if err is None:
            return None
        return err / self.px if self.px else err

    def describe(self) -> Dict:
        L, T = self.length_unit, self.time_unit
        note = []
        if not self.px:
            note.append('pixel size not set: lengths in pixels')
        if not self.dt:
            note.append('frame interval not set: times in frames')
        return {'pixel_size_um': self.px, 'time_resolution_s': self.dt, 'pixel_size_source': self.pixel_size_source,
                'length': L, 'time': T, 'diffusion': f'{L}²/{T}', 'speed': f'{L}/{T}', 'rate': f'1/{T}',
                'density': f'tracks/{L}²', 'positions': 'px (x = column, y = row, pixel centres)',
                'note': '; '.join(note) or 'physical units'}
