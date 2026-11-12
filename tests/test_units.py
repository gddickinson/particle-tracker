"""Pixel size, frame interval and localisation error reach the engine (results in um and s)."""
import numpy as np

from ptsuite.analysis import AnalysisEngine
from ptsuite.pipeline import Components
from ptsuite.units import Units


def _traj(seed=0, n=40):
    rng = np.random.default_rng(seed)
    xy = np.cumsum(rng.normal(0, 1.0, (n, 2)), axis=0) + 50
    return {'track_id': 0, 'x': list(xy[:, 0]), 'y': list(xy[:, 1]), 'frames': list(range(n)),
            'intensities': [1.0] * n, 'confidences': [0.9] * n,
            'features': {'displacement_mean': 2.0, 'msd_slope': 1.0},
            'parameters': {'diffusion_coefficient': 3.0, 'velocity_magnitude': 2.0,
                           'confinement_radius': 4.0, 'spring_constant': 0.5}}


def test_units_conversions():
    u = Units(0.1, 0.05)
    assert np.isclose(u.diffusion(3.0), 3.0 * 0.01 / 0.05) and np.isclose(u.speed(2.0), 2.0 * 0.1 / 0.05)
    assert np.isclose(u.length(4.0), 0.4) and np.isclose(u.rate(0.5), 10.0) and np.isclose(u.localization_error_px(0.03), 0.3)
    assert u.describe()['diffusion'] == 'µm²/s'
    assert Units().describe()['diffusion'] == 'px²/frame' and 'pixel size not set' in Units().describe()['note']


def test_analysis_reports_physical_units():
    # The GUI's pixel size and time resolution were never passed to the engine, so
    # D and lengths were in pixels and frames whatever the user entered.
    eng = AnalysisEngine()
    eng.analysis_params.update({'pixel_size': 0.1, 'time_resolution': 0.05})
    a = eng.analyze_trajectories([_traj()])
    assert a['units']['length'] == 'µm' and a['units']['time_resolution_s'] == 0.05
    # classical estimate (2^2/4 px^2/frame) and the research D (3 px^2/frame), both in um^2/s
    assert np.allclose(sorted(a['diffusion']['diffusion_coefficients']), sorted([1.0 * 0.01 / 0.05, 3.0 * 0.01 / 0.05]))
    assert np.isclose(a['physics']['confinement_radii']['mean'], 0.4)
    assert np.isclose(a['physics']['spring_constants']['mean'], 10.0)
    assert np.isclose(a['summary']['mean_track_duration'], 39 * 0.05)
    px = AnalysisEngine().analyze_trajectories([_traj()])
    assert px['units']['length'] == 'px' and np.isclose(px['spatial']['spatial_extent_x'] * 0.1, a['spatial']['spatial_extent_x'])


def test_pipeline_passes_scale_and_localisation_error():
    c = Components({'classification': {'method': 'atrack', 'localization_error': 0.03},
                    'analysis': {'pixel_size': 0.1, 'time_resolution': 0.05}})
    assert c.analyzer.analysis_params['pixel_size'] == 0.1
    assert np.isclose(c.classifier.atrack_classifier.localization_error, 0.3)


def test_loader_reads_pixel_size_from_ome_and_imagej(tmp_path):
    # ImageLoader returned a fixed 0.1 um / 1.0 s for every TIFF, whatever the file said.
    import tifffile
    from ptsuite.image_io import ImageLoader
    data = np.zeros((3, 8, 8), np.uint16)
    ome = tmp_path / "a.ome.tif"
    tifffile.imwrite(ome, data, metadata={'axes': 'TYX', 'PhysicalSizeX': 0.065, 'PhysicalSizeXUnit': 'µm',
                                           'TimeIncrement': 50, 'TimeIncrementUnit': 'ms'})
    _, md = ImageLoader.load_image_sequence(str(ome))
    assert np.isclose(md['pixel_size'], 0.065) and np.isclose(md['time_interval'], 0.05) and md['scale_source'] == 'OME metadata'
    ij = tmp_path / "b.tif"
    tifffile.imwrite(ij, data, imagej=True, resolution=(1 / 0.16, 1 / 0.16), metadata={'unit': 'um', 'finterval': 0.2, 'axes': 'TYX'})
    _, md = ImageLoader.load_image_sequence(str(ij))
    assert np.isclose(md['pixel_size'], 0.16) and np.isclose(md['time_interval'], 0.2) and md['scale_source'] == 'ImageJ metadata'
    plain = tmp_path / "c.tif"
    tifffile.imwrite(plain, data, photometric="minisblack")
    _, md = ImageLoader.load_image_sequence(str(plain))
    assert md['pixel_size'] is None and md['scale_source'] == 'not in file'
