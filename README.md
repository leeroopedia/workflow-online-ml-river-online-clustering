# Online Clustering with River

> Incrementally cluster streaming data in real time using River's online machine learning algorithms.

## Overview

### What is this?

This project provides a ready-to-run workflow for performing unsupervised clustering on data that arrives one observation at a time. Instead of loading an entire dataset into memory, each data point is processed as it arrives — cluster assignments and centers update continuously without ever re-scanning old data.

### Why use this?

Traditional clustering (batch k-means, DBSCAN, etc.) requires the full dataset upfront and must be re-run from scratch when new data appears. Online clustering solves this by maintaining and evolving clusters incrementally. This matters when:

- Data is too large to fit in memory
- Data arrives continuously (sensor streams, user events, network traffic)
- Clusters may shift over time and the model must adapt without retraining

### When to use this?

Use this workflow when you need to discover groups in streaming or large-scale data without predefined labels.

**Example use cases:**
- Customer segmentation on live event streams
- Real-time network traffic grouping
- Sensor data partitioning in IoT pipelines
- Text stream topic discovery

---

## Quick Start

### Prerequisites

- Python 3.10+

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-online-ml-river-online-clustering.git
cd workflow-online-ml-river-online-clustering
pip install -r requirements.txt
```

### Basic Usage

```bash
# Run with defaults (KMeans on synthetic data)
python scripts/run_clustering.py

# Use a specific algorithm
python scripts/run_clustering.py --algorithm dbstream

# Cluster a CSV file
python scripts/run_clustering.py --csv data.csv --algorithm kmeans --n-clusters 5

# Compare all algorithms side by side
python scripts/compare_algorithms.py

# Watch clusters evolve over time
python scripts/monitor_clusters.py --algorithm kmeans --snapshot-every 50
```

---

## Project Structure

```
workflow-online-ml-river-online-clustering/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   ├── default.yaml               # Default hyperparameters
│   └── experiments/
│       └── dbstream_experiment.yaml
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   └── stream_loader.py       # CSV, pandas, and synthetic data streams
│   ├── preprocessing/
│   │   ├── __init__.py
│   │   └── scalers.py             # StandardScaler / MinMaxScaler wrappers
│   ├── models/
│   │   ├── __init__.py
│   │   └── clusterers.py          # Algorithm factory (KMeans, DBSTREAM, …)
│   ├── evaluation/
│   │   ├── __init__.py
│   │   └── metrics.py             # Streaming Silhouette, Rand Index, etc.
│   └── utils/
│       ├── __init__.py
│       └── config.py              # YAML config loader with defaults
├── scripts/
│   ├── run_clustering.py          # End-to-end workflow entry point
│   ├── compare_algorithms.py      # Side-by-side algorithm comparison
│   └── monitor_clusters.py        # Live cluster evolution tracker
└── tests/
    ├── __init__.py
    └── test_clustering.py         # Unit and integration tests
```

**Why this structure?** The code is organized by responsibility — data loading, preprocessing, model selection, and evaluation each live in their own module. This mirrors standard ML project layouts and makes it straightforward to swap algorithms, scalers, or data sources independently.

---

## Configuration

All parameters can be set via a YAML config file, CLI flags, or both (CLI overrides config).

### Using a config file

```bash
python scripts/run_clustering.py --config config/default.yaml
```

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `data.source` | `"synthetic"` or `"csv"` | `synthetic` |
| `data.n_samples` | Number of synthetic samples | `500` |
| `data.n_clusters` | Ground-truth clusters (synthetic) | `3` |
| `preprocessing.scaler` | `"standard"`, `"minmax"`, or `"none"` | `standard` |
| `model.algorithm` | Clustering algorithm (see below) | `kmeans` |
| `model.params` | Algorithm-specific parameter overrides | `{}` |
| `evaluation.metric` | Quality metric name | `silhouette` |
| `evaluation.print_every` | Log metric every N samples | `100` |

### Available Algorithms

| Algorithm | Best for | Key parameters |
|-----------|----------|----------------|
| `kmeans` | Spherical clusters, known count | `n_clusters`, `halflife` |
| `dbstream` | Arbitrary shapes, auto cluster count | `clustering_threshold`, `fading_factor` |
| `denstream` | Noise-robust, arbitrary shapes | `epsilon`, `beta`, `mu` |
| `clustream` | Large-scale streams, temporal | `n_macro_clusters`, `max_micro_clusters` |
| `streamkmeans` | Chunked hierarchical k-means | `chunk_size`, `n_clusters` |

### Available Metrics

| Metric | Type | Needs labels? |
|--------|------|---------------|
| `silhouette` | Internal | No |
| `adjusted_rand` | External | Yes |
| `rand` | External | Yes |
| `v_measure` | External | Yes |
| `homogeneity` | External | Yes |
| `completeness` | External | Yes |
| `fowlkes_mallows` | External | Yes |

---

## Detailed Usage

### Step-by-Step Guide

The workflow follows six steps:

1. **Load data stream** — CSV file, pandas DataFrame, or synthetic generator
2. **Preprocess features** — incremental StandardScaler or MinMaxScaler
3. **Select algorithm** — pick from five online clustering algorithms
4. **Cluster incrementally** — `predict_one(x)` then `learn_one(x)` per sample
5. **Evaluate quality** — streaming Silhouette, Adjusted Rand Index, etc.
6. **Monitor evolution** — inspect cluster centers, sizes, and drift

### Clustering a CSV file

```bash
python scripts/run_clustering.py \
    --csv path/to/data.csv \
    --algorithm dbstream \
    --scaler minmax \
    --print-every 500
```

The CSV should contain numeric feature columns. If a `target` column exists, pass it via the config file for external metric evaluation.

### Running experiments

Create a YAML file under `config/experiments/`:

```yaml
data:
  source: synthetic
  n_samples: 2000
  n_clusters: 5

model:
  algorithm: denstream
  params:
    epsilon: 0.05
    n_samples_init: 500

evaluation:
  metric: silhouette
  print_every: 250
```

Then run:

```bash
python scripts/run_clustering.py --config config/experiments/my_experiment.yaml
```

### Comparing algorithms

```bash
python scripts/compare_algorithms.py --n-samples 1000 --n-clusters 4
```

This generates the same synthetic dataset for every algorithm and prints a comparison table with Silhouette scores.

---

## Development

### Running Tests

```bash
pip install pytest
pytest tests/ -v
```

### Code Style

The codebase uses type hints throughout and follows standard Python conventions. Format with:

```bash
pip install ruff
ruff check src/ scripts/ tests/
ruff format src/ scripts/ tests/
```

---

## References

- [River documentation](https://riverml.xyz) — the online ML library powering this workflow
- [River GitHub repository](https://github.com/online-ml/river)
- [Online Clustering Survey (KDD 2022)](https://dl.acm.org/doi/10.1145/3534678.3542600)

---

## License

MIT
