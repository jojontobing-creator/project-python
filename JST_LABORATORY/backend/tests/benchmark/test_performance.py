"""Benchmark tests ensuring fast execution of the 5 core algorithms."""
import sys
import time
from pathlib import Path
from sklearn.datasets import load_iris

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.app.algorithms.registry import get_algorithm_instance


def test_core_algorithms_benchmark_under_5s():
    iris = load_iris()
    X, y = iris.data, iris.target
    t0 = time.perf_counter()
    for mid in ["perceptron", "adaline", "mlp", "rbfn", "lvq"]:
        algo = get_algorithm_instance(mid)
        res = algo.fit(X[:100], y[:100], X[100:125], y[100:125], X[125:], y[125:], max_epochs=60)
        assert res.epochs_run >= 1
    elapsed = time.perf_counter() - t0
    assert elapsed < 5.0, f"Benchmark terlalu lambat: {elapsed:.2f}s"
