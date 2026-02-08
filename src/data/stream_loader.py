"""
Data loading and streaming utilities for online clustering.

Provides functions to create data streams from CSV files, pandas DataFrames,
or synthetic generators compatible with River's streaming interface.
"""

from __future__ import annotations

import logging
from typing import Any, Generator, Iterator

from river import stream

logger = logging.getLogger(__name__)


def load_csv_stream(
    filepath: str,
    target: str | None = None,
    converters: dict[str, type] | None = None,
    drop: list[str] | None = None,
    fraction: float = 1.0,
    seed: int | None = None,
) -> Iterator[tuple[dict, Any]]:
    """Load a CSV file as a streaming data source.

    For unsupervised clustering, set ``target=None`` so that every column
    is treated as a feature and the yielded label is ``None``.

    Args:
        filepath: Path to the CSV file.
        target: Column name to use as the label. ``None`` for unlabeled data.
        converters: Mapping of column names to callables that convert raw
            string values (e.g. ``{"age": int, "price": float}``).
        drop: Column names to exclude from the feature dict.
        fraction: Fraction of rows to sample (1.0 = all rows).
        seed: Random seed used when ``fraction < 1.0``.

    Yields:
        ``(x, y)`` tuples where *x* is a feature dict and *y* is the target
        value (``None`` when *target* is not specified).
    """
    logger.info("Loading CSV stream from %s (target=%s)", filepath, target)
    yield from stream.iter_csv(
        filepath,
        target=target,
        converters=converters,
        drop=drop,
        fraction=fraction,
        seed=seed,
    )


def load_pandas_stream(
    df: "pandas.DataFrame",
    y: "pandas.Series | None" = None,
) -> Iterator[tuple[dict, Any]]:
    """Convert a pandas DataFrame into a streaming data source.

    Args:
        df: Feature DataFrame.
        y: Optional target Series (for external evaluation only).

    Yields:
        ``(x, y)`` tuples.
    """
    import pandas  # noqa: F401 – imported for type checking above

    logger.info("Loading pandas stream (%d rows)", len(df))
    yield from stream.iter_pandas(df, y)


def generate_synthetic_stream(
    n_samples: int = 500,
    n_features: int = 2,
    n_clusters: int = 3,
    cluster_std: float = 1.0,
    seed: int = 42,
) -> Generator[tuple[dict, int], None, None]:
    """Generate a synthetic stream with known cluster assignments.

    Uses ``sklearn.datasets.make_blobs`` to create the underlying data,
    then yields each sample one at a time as a feature dict.

    Args:
        n_samples: Total number of samples.
        n_features: Dimensionality of the feature space.
        n_clusters: Number of ground-truth clusters.
        cluster_std: Standard deviation of each cluster.
        seed: Random seed for reproducibility.

    Yields:
        ``(x, y_true)`` where *x* is a feature dict mapping feature indices
        to float values, and *y_true* is the ground-truth cluster label.
    """
    try:
        from sklearn.datasets import make_blobs
    except ImportError:
        raise ImportError(
            "scikit-learn is required for synthetic data generation. "
            "Install it with: pip install scikit-learn"
        )

    logger.info(
        "Generating synthetic stream: n_samples=%d, n_features=%d, n_clusters=%d",
        n_samples,
        n_features,
        n_clusters,
    )
    X, y = make_blobs(
        n_samples=n_samples,
        n_features=n_features,
        centers=n_clusters,
        cluster_std=cluster_std,
        random_state=seed,
    )
    for xi, yi in zip(X, y):
        yield {i: float(v) for i, v in enumerate(xi)}, int(yi)
