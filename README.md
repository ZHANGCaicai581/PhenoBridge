# PhenoBridge

PhenoBridge is a graph-guided contrastive framework for transferring phenotype information from labeled bulk RNA-seq cohorts to unlabeled single-cell or spatial transcriptomic observations.

This repository packages the manuscript method into a standalone, GitHub-ready Python project with:

- an installable `phenobridge` module
- a CLI for config-driven runs
- support for `binary`, `continuous`, and `multitask` bulk phenotypes
- optional spatial graph fusion when target coordinates are available
- user-facing outputs including CSV, H5AD, selected genes, training history, and run summaries

## What The Package Does

PhenoBridge:

1. Harmonizes bulk and target data into a shared gene space.
2. Builds a bulk-derived gene co-expression graph.
3. Trains a graph-guided contrastive model using bulk supervision and target anchors.
4. Produces observation-level phenotype scores for cells or spatial spots.
5. Calibrates scores into interpretable risk groups and optionally smooths them with k-NN.

## Installation

```bash
cd PhenoBridge
pip install -e .
```

For development:

```bash
pip install -e ".[dev]"
```

## Quickstart

Create a starter config:

```bash
phenobridge init-config --output phenobridge_config.json
```

Validate it after editing your paths:

```bash
phenobridge validate-config --config phenobridge_config.json
```

Run the pipeline:

```bash
phenobridge run --config phenobridge_config.json
```

You can override fields without editing the file:

```bash
phenobridge run \
  --config phenobridge_config.json \
  --set num_epochs=20 \
  --set results_dir="./phenobridge_rerun"
```

## Input Requirements

### Bulk matrix

Two formats are supported:

1. Table format:
   - one column named `phenotype` for binary labels
   - gene expression columns for all remaining features
   - optional continuous column for `multitask`
2. Legacy format:
   - first row contains phenotype labels
   - first column contains gene identifiers

Delimited text is auto-detected, so `.csv` and `.tsv` both work.

### Target data

Target input must be an `.h5ad` file.

- Genes can live in `adata.var_names` or `adata.var["feature_name"]`.
- Spatial coordinates are detected from:
  - `adata.obsm["spatial"]`
  - or `adata.obs[["x", "y"]]`
  - or `adata.obs[["X", "Y"]]`
  - or `adata.obs[["spatial_x", "spatial_y"]]`

### Optional gene list

An optional gene list table can restrict the shared feature space. Common column names such as `gene`, `Gene`, `symbol`, and `Symbol` are detected automatically.

## Outputs

Each run writes a timestamped result set under `results_dir`:

- `best_model.pt`
- `phenobridge_results_<timestamp>.csv`
- `phenobridge_results_<timestamp>.h5ad`
- `cluster_summary_<timestamp>.csv`
- `knn_refined_summary_<timestamp>.csv` when k-NN smoothing is enabled
- `selected_genes_<timestamp>.tsv`
- `contrastive_train_cells_<timestamp>.tsv`
- `training_history_<timestamp>.csv`
- `run_summary_<timestamp>.json`
- `config_used.json`

## Minimal Python API

```python
from phenobridge import PhenoBridgeConfig, run_phenobridge

config = PhenoBridgeConfig(
    results_dir="./phenobridge_run",
    bulk_csv="/path/to/bulk_matrix.csv",
    sc_h5ad="/path/to/target_data.h5ad",
    phenotype_column="phenotype",
    task_type="binary",
)

outputs = run_phenobridge(config)
print(outputs["silhouette"])
print(outputs["files"]["results_csv"])
```

## Included Example

See [`examples/phenobridge_config.json`](examples/phenobridge_config.json) for a complete starter config.

## Scope

This package is the clean public-facing framework layer. It is intentionally separated from the larger local analysis workspace so the GitHub repo can stay focused on the method, not on project-specific data, logs, and manuscript outputs.
