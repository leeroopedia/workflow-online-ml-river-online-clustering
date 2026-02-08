#!/usr/bin/env python3
"""
Monitor cluster evolution over time.

Tracks how cluster centers, assignments, and quality metrics evolve as
new data arrives. Prints periodic snapshots to stdout.

Usage:
    python scripts/monitor_clusters.py
    python scripts/monitor_clusters.py --algorithm kmeans --snapshot-every 50
    python scripts/monitor_clusters.py --help
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from river import metrics as river_metrics

from src.data import generate_synthetic_stream
from src.models import create_clusterer
from src.preprocessing import create_scaler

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
    parser.add_argument("--algorithm", type=str, default="kmeans", help="Clustering algorithm.")
    parser.add_argument("--n-samples", type=int, default=500, help="Number of synthetic samples.")
    parser.add_argument("--n-clusters", type=int, default=3, help="Number of clusters.")
    parser.add_argument("--snapshot-every", type=int, default=100, help="Print snapshot every N samples.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    data_stream = generate_synthetic_stream(
        n_samples=args.n_samples,
        n_features=2,
        n_clusters=args.n_clusters,
        seed=args.seed,
    )

    params: dict = {}
    if args.algorithm in ("kmeans", "streamkmeans"):
        params["n_clusters"] = args.n_clusters
    elif args.algorithm == "clustream":
        params["n_macro_clusters"] = args.n_clusters

    clusterer = create_clusterer(args.algorithm, **params)
    scaler = create_scaler("standard")
    silhouette = river_metrics.Silhouette()

    cluster_counts: dict[int, int] = {}
    n = 0

    print(f"\nMonitoring cluster evolution ({args.algorithm})...")
    print("=" * 70)

    for x, y_true in data_stream:
        scaler.learn_one(x)
        x_scaled = scaler.transform_one(x)

        y_pred = clusterer.predict_one(x_scaled)

        centers = getattr(clusterer, "centers", {})
        if centers:
            silhouette.update(x_scaled, y_pred, centers)

        clusterer.learn_one(x_scaled)
        n += 1

        cluster_counts[y_pred] = cluster_counts.get(y_pred, 0) + 1

        if n % args.snapshot_every == 0:
            sil_value = silhouette.get()
            print(f"\n--- Snapshot at sample {n} ---")
            print(f"  Silhouette:    {sil_value:.4f}")
            print(f"  Active clusters: {len(centers)}")
            print(f"  Assignment distribution: {dict(sorted(cluster_counts.items()))}")
            if centers:
                for cid, center in sorted(centers.items()):
                    fmt = {k: round(v, 3) for k, v in center.items()}
                    print(f"    Center {cid}: {fmt}")

    print("\n" + "=" * 70)
    print("FINAL STATE")
    print("=" * 70)
    print(f"  Total samples:   {n}")
    print(f"  Silhouette:      {silhouette.get():.4f}")
    print(f"  Final clusters:  {len(getattr(clusterer, 'centers', {}))}")
    print(f"  Assignments:     {dict(sorted(cluster_counts.items()))}")
    print("=" * 70)


if __name__ == "__main__":
    main()
