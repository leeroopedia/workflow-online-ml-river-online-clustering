#!/usr/bin/env python3
"""
Compare multiple online clustering algorithms on the same dataset.

Runs each algorithm on identical synthetic data and prints a side-by-side
comparison of Silhouette scores and cluster counts.

Usage:
    python scripts/compare_algorithms.py
    python scripts/compare_algorithms.py --n-samples 1000 --n-clusters 4
    python scripts/compare_algorithms.py --help
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data import generate_synthetic_stream
from src.evaluation import evaluate_clustering
from src.models import ALGORITHM_REGISTRY, create_clusterer
from src.preprocessing import create_scaler, preprocess_stream

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--n-samples", type=int, default=500, help="Number of synthetic samples.")
    parser.add_argument("--n-features", type=int, default=2, help="Number of features.")
    parser.add_argument("--n-clusters", type=int, default=3, help="Number of ground-truth clusters.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--algorithms",
        nargs="+",
        default=["kmeans", "dbstream", "denstream", "clustream", "streamkmeans"],
        help="Algorithms to compare.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    results = []

    for algo in args.algorithms:
        if algo not in ALGORITHM_REGISTRY:
            logger.warning("Skipping unknown algorithm: %s", algo)
            continue

        logger.info("Running %s ...", algo)

        # Each algorithm gets a fresh copy of the same data
        data_stream = generate_synthetic_stream(
            n_samples=args.n_samples,
            n_features=args.n_features,
            n_clusters=args.n_clusters,
            seed=args.seed,
        )
        scaler = create_scaler("standard")
        data_stream = preprocess_stream(data_stream, scaler)

        # Override n_clusters for algorithms that accept it
        params: dict = {}
        if algo in ("kmeans", "clustream", "streamkmeans"):
            key = "n_clusters" if algo != "clustream" else "n_macro_clusters"
            params[key] = args.n_clusters

        clusterer = create_clusterer(algo, **params)

        result = evaluate_clustering(
            data_stream=data_stream,
            clusterer=clusterer,
            metric_name="silhouette",
            print_every=0,
        )
        n_clusters_found = len(result.get("centers", {}))
        results.append((algo, result["metric_value"], n_clusters_found, result["n_samples"]))

    # Print comparison table
    print("\n" + "=" * 68)
    print("ALGORITHM COMPARISON")
    print("=" * 68)
    print(f"  Dataset: {args.n_samples} samples, {args.n_features} features, "
          f"{args.n_clusters} true clusters (seed={args.seed})")
    print("-" * 68)
    print(f"  {'Algorithm':<16} {'Silhouette':>12} {'Clusters Found':>16} {'Samples':>10}")
    print("-" * 68)
    for algo, score, nc, ns in results:
        print(f"  {algo:<16} {score:>12.4f} {nc:>16} {ns:>10}")
    print("=" * 68)


if __name__ == "__main__":
    main()
