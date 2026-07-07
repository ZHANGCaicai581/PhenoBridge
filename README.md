# PhenoBridge

[![Python](https://img.shields.io/badge/python-3.10%2B-1f4b99.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-0f766e.svg)](LICENSE)
[![Repo](https://img.shields.io/badge/GitHub-ZHANGCaicai581%2FPhenoBridge-111827.svg)](https://github.com/ZHANGCaicai581/PhenoBridge)

PhenoBridge is a graph-guided contrastive framework for transferring phenotype information from labeled bulk RNA-seq cohorts to unlabeled single-cell and spatial transcriptomic observations.

![PhenoBridge method overview](docs/assets/phenobridge-method-overview.png)

## Why PhenoBridge

Bulk transcriptomic cohorts often contain the strongest clinical or phenotype labels, while single-cell and spatial assays provide the biological resolution needed for interpretation. PhenoBridge bridges those two settings by learning phenotype-aware representations from bulk data and projecting cells or spatial spots into that phenotype-informed space.

The public package in this repository provides:

- an installable `phenobridge` Python package
- a config-driven CLI for end-to-end runs
- support for `binary`, `continuous`, and `multitask` bulk phenotypes
- optional spatial graph fusion for coordinate-aware target datasets
- user-facing outputs including CSV, H5AD, selected genes, training history, and run summaries

## Method Summary

PhenoBridge follows four main stages:

1. Use phenotype-rich bulk RNA-seq cohorts as supervision anchors.
2. Harmonize bulk and target data in a shared gene space and construct a bulk-derived coexpression graph.
3. Train a graph-guided contrastive model with supervised phenotype prediction and soft-probability target alignment.
4. Infer observation-level phenotype scores, calibrate them into interpretable states, and support downstream validation and interpretation.

## Installation

```bash
git clone https://github.com/ZHANGCaicai581/PhenoBridge.git
cd PhenoBridge
pip install -e .
```

For development:

```bash
pip install -e ".[dev]"
```

## Quickstart

Initialize a starter config:

```bash
phenobridge init-config --output phenobridge_config.json
```

Validate it after editing the input paths:

```bash
phenobridge validate-config --config phenobridge_config.json
```

Run the full pipeline:

```bash
phenobridge run --config phenobridge_config.json
```

You can override individual settings from the command line:

```bash
phenobridge run \
  --config phenobridge_config.json \
  --set num_epochs=20 \
  --set results_dir="./phenobridge_rerun"
```

## Inputs

### Bulk matrix

Two bulk formats are supported:

1. Table format with a `phenotype` column plus gene-expression feature columns.
2. Legacy matrix format where the first row stores phenotype labels and the first column stores gene identifiers.

Delimited text is auto-detected, so `.csv` and `.tsv` both work.

### Target single-cell or spatial data

The target dataset must be an `.h5ad` file.

- Genes can come from `adata.var_names` or `adata.var["feature_name"]`.
- Spatial coordinates are detected from `adata.obsm["spatial"]` or common coordinate columns in `adata.obs`.

### Optional gene list

An optional gene list can be used to restrict the shared feature space. Common columns such as `gene`, `Gene`, `symbol`, and `Symbol` are detected automatically.

## Outputs

Each run writes a timestamped result bundle under `results_dir`:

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

## Python API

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

## Repository Layout

```text
PhenoBridge/
├── docs/assets/                # Figures for the repository and manuscript-facing docs
├── examples/                  # Starter configs
├── src/phenobridge/           # Package source
├── tests/                     # Lightweight unit tests
├── CONTRIBUTING.md            # Contribution guidance
├── CITATION.cff               # GitHub citation metadata
└── README.md
```

## Citation

If you use this repository, please cite the software entry exposed by GitHub and update the citation to the final manuscript when available. The repository citation metadata lives in [`CITATION.cff`](CITATION.cff).

## Contributing

Contributions that improve robustness, documentation, examples, and modality support are welcome. Please start with [`CONTRIBUTING.md`](CONTRIBUTING.md).

## Scope

This repository is the clean public-facing framework layer. It is intentionally separated from the larger local analysis workspace so the GitHub repo stays focused on the method, package, and reproducible entrypoints rather than project-specific data and logs.
