"""
Streaming cluster evaluation metrics.

Provides wrappers around River's incremental clustering metrics and a
convenience function for running the predict-evaluate-learn loop.
"""

from __future__ import annotations

import logging
from typing import Any, Iterator

from river import metrics as river_metrics
from river.base import Clusterer

logger = logging.getLogger(__name__)

METRIC_REGISTRY: dict[str, type] = {
    "silhouette": river_metrics.Silhouette,
}

# External metrics require ground-truth labels
EXTERNAL_METRIC_REGISTRY: dict[str, type] = {
    "adjusted_rand": river_metrics.AdjustedRand,
    "rand": river_metrics.Rand,
    "v_measure": river_metrics.VBeta,
    "homogeneity": river_metrics.Homogeneity,
    "completeness": river_metrics.Completeness,
    "fowlkes_mallows": river_metrics.FowlkesMallows,
}


def create_metric(name: str = "silhouette", **kwargs: Any):
    """Create a streaming clustering metric.

    Args:
        name: Metric name. Internal metrics: ``"silhouette"``.
            External metrics (need ground-truth labels):
            ``"adjusted_rand"``, ``"rand"``, ``"v_measure"``,
            ``"homogeneity"``, ``"completeness"``, ``"fowlkes_mallows"``.
        **kwargs: Extra arguments forwarded to the metric constructor.

    Returns:
        A River metric instance.

    Raises:
        ValueError: If *name* is not recognised.
    """
    all_metrics = {**METRIC_REGISTRY, **EXTERNAL_METRIC_REGISTRY}
    if name not in all_metrics:
        raise ValueError(
            f"Unknown metric '{name}'. Choose from: {list(all_metrics)}"
        )
    logger.info("Creating metric: %s", name)
    return all_metrics[name](**kwargs)


def evaluate_clustering(
    data_stream: Iterator[tuple[dict, Any]],
    clusterer: Clusterer,
    metric_name: str = "silhouette",
    print_every: int = 0,
) -> dict[str, Any]:
    """Run the streaming clustering loop with evaluation.

    Uses the *predict-evaluate-learn* protocol so that each sample is
    scored against a model that has **not** yet seen it.

    Args:
        data_stream: Iterator of ``(x, y)`` tuples. For unsupervised
            evaluation *y* can be ``None``; for external metrics *y* must
            be a ground-truth label.
        clusterer: A River ``Clusterer`` instance.
        metric_name: Name of the metric to track (see :func:`create_metric`).
        print_every: If > 0, log metric value every *print_every* samples.

    Returns:
        A dict with keys ``"metric_value"``, ``"metric_name"``,
        ``"n_samples"``, and ``"centers"`` (if available).
    """
    is_external = metric_name in EXTERNAL_METRIC_REGISTRY
    metric = create_metric(metric_name)

    n_samples = 0
    for x, y in data_stream:
        # Predict before learning (test-then-train)
        y_pred = clusterer.predict_one(x)

        # Update metric
        if is_external:
            if y is not None:
                metric.update(y, y_pred)
        else:
            # Internal metrics (Silhouette) need feature vector and centers
            centers = getattr(clusterer, "centers", {})
            if centers:
                metric.update(x, y_pred, centers)

        # Learn
        clusterer.learn_one(x)
        n_samples += 1

        if print_every > 0 and n_samples % print_every == 0:
            logger.info(
                "[%d samples] %s = %.4f", n_samples, metric_name, metric.get()
            )

    centers = getattr(clusterer, "centers", None)
    result = {
        "metric_name": metric_name,
        "metric_value": metric.get(),
        "n_samples": n_samples,
    }
    if centers is not None:
        result["centers"] = dict(centers)

    logger.info(
        "Evaluation complete: %d samples, %s = %.4f",
        n_samples,
        metric_name,
        result["metric_value"],
    )
    return result
