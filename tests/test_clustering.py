"""Basic tests for the online clustering workflow components."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data import generate_synthetic_stream
from src.evaluation import create_metric, evaluate_clustering
from src.models import ALGORITHM_REGISTRY, create_clusterer
from src.preprocessing import create_scaler, preprocess_stream
from src.utils import load_config


class TestConfig:
    def test_default_config(self):
        cfg = load_config()
        assert cfg["model"]["algorithm"] == "kmeans"
        assert cfg["preprocessing"]["scaler"] == "standard"

    def test_missing_config_raises(self):
        with pytest.raises(FileNotFoundError):
            load_config("/nonexistent.yaml")


class TestScalers:
    def test_standard_scaler(self):
        scaler = create_scaler("standard")
        scaler.learn_one({"a": 10.0, "b": 20.0})
        result = scaler.transform_one({"a": 10.0, "b": 20.0})
        assert isinstance(result, dict)

    def test_minmax_scaler(self):
        scaler = create_scaler("minmax")
        scaler.learn_one({"a": 0.0, "b": 100.0})
        scaler.learn_one({"a": 10.0, "b": 200.0})
        result = scaler.transform_one({"a": 5.0, "b": 150.0})
        assert isinstance(result, dict)

    def test_unknown_scaler_raises(self):
        with pytest.raises(ValueError):
            create_scaler("unknown")


class TestClusterers:
    @pytest.mark.parametrize("algo", ["kmeans", "dbstream", "denstream", "clustream", "streamkmeans"])
    def test_create_clusterer(self, algo):
        model = create_clusterer(algo)
        assert model is not None

    def test_kmeans_learn_predict(self):
        model = create_clusterer("kmeans", n_clusters=2, seed=0)
        x = {0: 1.0, 1: 2.0}
        model.learn_one(x)
        label = model.predict_one(x)
        assert isinstance(label, int)

    def test_unknown_algorithm_raises(self):
        with pytest.raises(ValueError):
            create_clusterer("nonexistent")


class TestMetrics:
    def test_create_silhouette(self):
        m = create_metric("silhouette")
        assert m is not None

    def test_create_adjusted_rand(self):
        m = create_metric("adjusted_rand")
        assert m is not None

    def test_unknown_metric_raises(self):
        with pytest.raises(ValueError):
            create_metric("nonexistent")


class TestSyntheticData:
    def test_generate_stream(self):
        samples = list(generate_synthetic_stream(n_samples=10, n_clusters=2, seed=0))
        assert len(samples) == 10
        x, y = samples[0]
        assert isinstance(x, dict)
        assert isinstance(y, int)


class TestEndToEnd:
    def test_kmeans_pipeline(self):
        stream = generate_synthetic_stream(n_samples=50, n_clusters=2, seed=0)
        scaler = create_scaler("standard")
        stream = preprocess_stream(stream, scaler)
        model = create_clusterer("kmeans", n_clusters=2, seed=0)
        result = evaluate_clustering(stream, model, metric_name="silhouette")
        assert result["n_samples"] == 50
        assert isinstance(result["metric_value"], float)
