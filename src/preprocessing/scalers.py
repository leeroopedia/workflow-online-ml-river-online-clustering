"""
Feature scaling utilities for streaming data.

Distance-based clustering algorithms (KMeans, DBSTREAM, DenStream) are
sensitive to feature scales. This module provides helpers to create and
apply incremental scalers that normalise each feature as data arrives.
"""

from __future__ import annotations

import logging
from typing import Any, Iterator

from river import preprocessing

logger = logging.getLogger(__name__)

SCALER_REGISTRY: dict[str, type] = {
    "standard": preprocessing.StandardScaler,
    "minmax": preprocessing.MinMaxScaler,
}


def create_scaler(method: str = "standard", **kwargs: Any) -> preprocessing.StandardScaler | preprocessing.MinMaxScaler:
    """Instantiate a streaming scaler.

    Args:
        method: ``"standard"`` for zero-mean / unit-variance scaling, or
            ``"minmax"`` for [0, 1] range scaling.
        **kwargs: Extra keyword arguments forwarded to the scaler constructor
            (e.g. ``with_std=False`` for ``StandardScaler``).

    Returns:
        A River scaler instance.

    Raises:
        ValueError: If *method* is not one of the supported names.
    """
    if method not in SCALER_REGISTRY:
        raise ValueError(
            f"Unknown scaler '{method}'. Choose from: {list(SCALER_REGISTRY)}"
        )
    logger.info("Creating scaler: %s", method)
    return SCALER_REGISTRY[method](**kwargs)


def preprocess_stream(
    data_stream: Iterator[tuple[dict, Any]],
    scaler: preprocessing.StandardScaler | preprocessing.MinMaxScaler | None = None,
) -> Iterator[tuple[dict, Any]]:
    """Apply incremental scaling to a data stream.

    For each ``(x, y)`` pair the scaler is updated with *x* and the
    transformed features are yielded alongside the original label.

    Args:
        data_stream: Iterator of ``(x, y)`` tuples.
        scaler: A River scaler instance. If ``None`` features are passed
            through unchanged.

    Yields:
        ``(x_scaled, y)`` tuples.
    """
    if scaler is None:
        yield from data_stream
        return

    for x, y in data_stream:
        scaler.learn_one(x)
        x_scaled = scaler.transform_one(x)
        yield x_scaled, y
