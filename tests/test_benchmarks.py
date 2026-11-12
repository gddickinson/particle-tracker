"""Run the repo's own unittest suite (testing_benchmarks.UnitTests) under pytest."""
import testing_benchmarks
from testing_benchmarks import UnitTests  # noqa: F401  (collected by pytest)


def test_benchmark_modules_import():
    # testing_benchmarks imported the non-existent advanced_algorithms.AdvancedHMM,
    # so HAS_MODULES was always False and the detector/tracker/classifier
    # unit tests and benchmarks were skipped.
    assert testing_benchmarks.HAS_MODULES
