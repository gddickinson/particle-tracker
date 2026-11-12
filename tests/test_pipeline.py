"""The shared pipeline runs end to end on a small simulated movie (no Qt, no TensorFlow needed)."""
import numpy as np

from ptsuite.pipeline import run_pipeline
from ptsuite.synthetic import SyntheticDataGenerator


def test_pipeline_runs_on_simulated_movie():
    np.random.seed(1)
    movie, gt = SyntheticDataGenerator((96, 96)).generate_particle_movie(n_frames=15, n_particles=3)
    params = {'detection': {'method': 'classical'}, 'tracking': {'method': 'classical'},
              'classification': {'method': 'classical'}}
    seen = []
    r = run_pipeline(movie, params, progress=seen.append)
    assert len(r['particles']) == 15 and seen[-1] == 100
    assert r['trajectories'] and all('motion_type' in t for t in r['trajectories'])
    assert r['analysis']['summary']['total_tracks'] == len(r['trajectories'])
