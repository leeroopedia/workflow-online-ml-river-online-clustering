#!/usr/bin/env python3
"""
Run the online clustering workflow end-to-end.

Loads data, preprocesses features, clusters incrementally, evaluates
quality, and reports cluster evolution — all in a single streaming pass.

Usage:
    python scripts/run_clustering.py
    python scripts/run_clustering.py --config config/default.yaml
    python scripts/run_clustering.py --algorithm dbstream --n-clusters 5
    python scripts/run_clustering.py --csv data.csv --scaler minmax
    python scripts/run_clustering.py --help
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

# Allow imports from the project root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data import generate_synthetic_stream, load_csv_stream
from src.evaluation import evaluate_clustering
from src.models import create_clusterer
from src.preprocessing import create_scaler, preprocess_stream
from src.utils import load_config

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
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to a YAML configuration file.",
    )
    parser.add_argument(
        "--csv",
        type=str,
        default=None,
        help="Path to a CSV file to cluster (overrides config).",
    )
    parser.add_argument(
        "--algorithm",
        type=str,
        default=None,
        choices=["kmeans", "dbstream", "denstream", "clustream", "streamkmeans"],
        help="Clustering algorithm (overrides config).",
    )
    parser.add_argument(
        "--scaler",
        type=str,
        default=None,
        choices=["standard", "minmax", "none"],
        help="Feature scaling method (overrides config).",
    )
    parser.add_argument(
        "--metric",
        type=str,
        default=None,
        help="Evaluation metric (overrides config).",
    )
    parser.add_argument(
        "--n-clusters",
        type=int,
        default=None,
        help="Number of clusters for KMeans/CluStream/STREAMKMeans.",
    )
    parser.add_argument(
        "--n-samples",
        type=int,
        default=None,
        help="Number of synthetic samples to generate.",
    )
    parser.add_argument(
        "--print-every",
        type=int,
        default=None,
        help="Print metric value every N samples.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # ---- Load configuration ------------------------------------------------
    cfg = load_config(args.config)

    # CLI overrides
    if args.csv:
        cfg["data"]["source"] = "csv"
        cfg["data"]["csv_path"] = args.csv
    if args.algorithm:
        cfg["model"]["algorithm"] = args.algorithm
    if args.scaler:
        cfg["preprocessing"]["scaler"] = args.scaler
    if args.metric:
        cfg["evaluation"]["metric"] = args.metric
    if args.n_clusters is not None:
        cfg["model"]["params"]["n_clusters"] = args.n_clusters
        cfg["data"]["n_clusters"] = args.n_clusters
    if args.n_samples is not None:
        cfg["data"]["n_samples"] = args.n_samples
    if args.print_every is not None:
        cfg["evaluation"]["print_every"] = args.print_every

    logger.info("Configuration: %s", json.dumps(cfg, indent=2, default=str))

    # ---- Step 1: Load data stream ------------------------------------------
    logger.info("Step 1: Loading data stream...")
    if cfg["data"]["source"] == "csv":
        data_stream = load_csv_stream(cfg["data"]["csv_path"])
    else:
        data_stream = generate_synthetic_stream(
            n_samples=cfg["data"]["n_samples"],
            n_features=cfg["data"]["n_features"],
            n_clusters=cfg["data"]["n_clusters"],
            cluster_std=cfg["data"].get("cluster_std", 1.0),
            seed=cfg["data"].get("seed", 42),
        )

    # ---- Step 2: Preprocess features ---------------------------------------
    logger.info("Step 2: Setting up feature preprocessing...")
    scaler_method = cfg["preprocessing"]["scaler"]
    if scaler_method and scaler_method != "none":
        scaler = create_scaler(scaler_method)
        data_stream = preprocess_stream(data_stream, scaler)
    else:
        scaler = None

    # ---- Step 3: Select clustering algorithm --------------------------------
    logger.info("Step 3: Creating clustering model...")
    model_params = cfg["model"].get("params", {})
    clusterer = create_clusterer(cfg["model"]["algorithm"], **model_params)
    logger.info("Model: %s", clusterer)

    # ---- Steps 4-5: Incremental clustering + evaluation --------------------
    logger.info("Steps 4-5: Running incremental clustering with evaluation...")
    result = evaluate_clustering(
        data_stream=data_stream,
        clusterer=clusterer,
        metric_name=cfg["evaluation"]["metric"],
        print_every=cfg["evaluation"]["print_every"],
    )

    # ---- Step 6: Report cluster evolution -----------------------------------
    logger.info("Step 6: Cluster evolution summary")
    print("\n" + "=" * 60)
    print("ONLINE CLUSTERING RESULTS")
    print("=" * 60)
    print(f"  Algorithm:     {cfg['model']['algorithm']}")
    print(f"  Scaler:        {scaler_method}")
    print(f"  Samples:       {result['n_samples']}")
    print(f"  Metric:        {result['metric_name']}")
    print(f"  Metric value:  {result['metric_value']:.4f}")

    centers = result.get("centers")
    if centers:
        print(f"  Num clusters:  {len(centers)}")
        print("\n  Cluster centers:")
        for cid, center in sorted(centers.items()):
            formatted = {k: round(v, 4) for k, v in center.items()}
            print(f"    Cluster {cid}: {formatted}")

    print("=" * 60)
    logger.info("Workflow completed successfully.")


if __name__ == "__main__":
    main()
