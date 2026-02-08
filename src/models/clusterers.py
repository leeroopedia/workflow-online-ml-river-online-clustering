"""
Online clustering algorithm factory.

River ships several incremental clustering algorithms. This module provides a
unified factory function so that the algorithm can be selected from
configuration without hard-coding imports in the calling code.
"""

from __future__ import annotations

import logging
from typing import Any

from river import cluster
from river.base import Clusterer

logger = logging.getLogger(__name__)

ALGORITHM_REGISTRY: dict[str, type] = {
    "kmeans": cluster.KMeans,
    "dbstream": cluster.DBSTREAM,
    "denstream": cluster.DenStream,
    "clustream": cluster.CluStream,
    "streamkmeans": cluster.STREAMKMeans,
}

# Try to register TextClust (may not be available in all River versions)
try:
    ALGORITHM_REGISTRY["textclust"] = cluster.TextClust
except AttributeError:
    pass

DEFAULT_PARAMS: dict[str, dict[str, Any]] = {
    "kmeans": {"n_clusters": 5, "halflife": 0.5, "sigma": 1, "seed": 42},
    "dbstream": {
        "clustering_threshold": 1.0,
        "fading_factor": 0.01,
        "cleanup_interval": 2,
        "intersection_factor": 0.3,
        "minimum_weight": 1.0,
    },
    "denstream": {
        "decaying_factor": 0.25,
        "beta": 0.75,
        "mu": 2,
        "epsilon": 0.02,
        "n_samples_init": 1000,
        "stream_speed": 100,
    },
    "clustream": {
        "n_macro_clusters": 5,
        "max_micro_clusters": 100,
        "micro_cluster_r_factor": 2,
        "time_window": 1000,
        "time_gap": 100,
        "seed": 42,
    },
    "streamkmeans": {"chunk_size": 10, "n_clusters": 5, "halflife": 0.5, "seed": 42},
}


def create_clusterer(algorithm: str = "kmeans", **kwargs: Any) -> Clusterer:
    """Create a configured clustering model.

    Args:
        algorithm: Algorithm name — one of ``"kmeans"``, ``"dbstream"``,
            ``"denstream"``, ``"clustream"``, ``"streamkmeans"``, or
            ``"textclust"``.
        **kwargs: Parameters forwarded to the algorithm constructor. Any
            parameter not supplied falls back to the default defined in
            ``DEFAULT_PARAMS``.

    Returns:
        A River ``Clusterer`` instance.

    Raises:
        ValueError: If *algorithm* is not in the registry.
    """
    if algorithm not in ALGORITHM_REGISTRY:
        raise ValueError(
            f"Unknown algorithm '{algorithm}'. Choose from: {list(ALGORITHM_REGISTRY)}"
        )

    defaults = DEFAULT_PARAMS.get(algorithm, {})
    params = {**defaults, **kwargs}
    logger.info("Creating clusterer: %s with params %s", algorithm, params)
    return ALGORITHM_REGISTRY[algorithm](**params)
