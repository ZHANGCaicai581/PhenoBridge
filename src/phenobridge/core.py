#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Core training and inference code for PhenoBridge."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from anndata import AnnData, read_h5ad
from sklearn.cluster import KMeans
from sklearn.metrics import average_precision_score, roc_auc_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import RobustScaler, StandardScaler
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from .postprocessing import refine_probabilities_with_knn


@dataclass
class PhenoBridgeConfig:
    """Configuration for the PhenoBridge pipeline."""

    results_dir: str
    bulk_csv: str
    sc_h5ad: str
    phenotype_column: str = "phenotype"
    task_type: str = "binary"  # binary | continuous | multitask
    continuous_column: Optional[str] = None
    gene_list_csv: Optional[str] = None
    gene_list_column: Optional[str] = None
    gene_score_column: Optional[str] = None
    gene_score_abs: bool = True
    gene_top_n: Optional[int] = 500
    random_seed: int = 42

    # Training hyperparameters
    batch_size: int = 32
    hidden_dim: int = 256
    latent_dim: int = 128
    gcn_dim: int = 256
    num_epochs: int = 50
    learning_rate: float = 1e-4
    weight_decay: float = 1e-5
    val_split: float = 0.2

    # Contrastive learning settings
    temperature: float = 0.05
    num_negatives: int = 8
    contrastive_weight: float = 1.0
    margin: float = 0.5
    use_supervised_contrastive: bool = False
    projection_l2_norm: bool = True
    contrastive_assignment_mode: str = "soft_probability"  # random | anchor_pseudo | soft_probability
    pseudo_label_threshold: float = 0.5
    pseudo_label_refresh_every: int = 1
    pseudo_label_warmup_epochs: int = 1
    pseudo_label_ema_alpha: float = 0.9
    pseudo_label_min_confidence: float = 0.05
    pseudo_label_max_confidence: float = 0.95

    # Graph construction
    similarity_threshold: float = 0.2
    corr_clip_value: float = 0.99
    use_spatial_graph_fusion: bool = False
    spatial_graph_weight: float = 0.2
    spatial_neighbors: int = 12
    spatial_sample_cells: int = 4000
    spatial_smooth_weight: float = 0.0

    # Post-processing
    embedding_clusters: int = 3
    knn_neighbors: int = 30
    knn_clusters: int = 3

    # Regularisation
    dropout: float = 0.2
    early_stopping: bool = True
    patience: int = 8
    label_smoothing: float = 0.0
    use_focal_loss: bool = False
    focal_gamma: float = 1.5
    positive_class_weight: Optional[float] = None
    regression_loss: str = "huber"  # huber | mse | l1
    regression_huber_delta: float = 1.0
    multitask_regression_weight: float = 1.0
    continuous_binarize_quantile: float = 0.5
    use_stratified_sampling: bool = False

    # Hard-negative mining
    hard_negative_enabled: bool = False
    hard_negative_refresh_every: int = 5
    hard_negative_pool_size: int = 128
    hard_negative_probability_weight: float = 0.25

    # Calibration and monitoring
    threshold_search_enabled: bool = True
    threshold_metric: str = "f1"  # f1 or youden
    threshold_grid: Tuple[float, ...] = field(
        default_factory=lambda: tuple(np.round(np.linspace(0.1, 0.9, 17), 3))
    )
    prediction_threshold_method: str = "validation_search"  # validation_search | quantile | gmm
    prediction_quantile: float = 0.7
    cluster_threshold_method: str = "quantile"  # quantile | gmm | fixed
    cluster_low_quantile: float = 0.33
    cluster_high_quantile: float = 0.67
    cluster_fixed_low: float = 0.3
    cluster_fixed_high: float = 0.7

    # Misc
    chunk_size: int = 200
    contrastive_sc_max_cells: Optional[int] = None

    def ensure_directories(self) -> None:
        os.makedirs(self.results_dir, exist_ok=True)

    def validate(self) -> None:
        valid_tasks = {"binary", "continuous", "multitask"}
        if self.task_type not in valid_tasks:
            raise ValueError(f"Unsupported task_type '{self.task_type}'. Use one of {sorted(valid_tasks)}.")
        if self.task_type == "multitask" and not self.continuous_column:
            raise ValueError("continuous_column is required when task_type='multitask'.")
        if not (0.0 < float(self.val_split) < 1.0):
            raise ValueError("val_split must be between 0 and 1.")
        if self.batch_size < 1:
            raise ValueError("batch_size must be >= 1.")
        if self.num_epochs < 1:
            raise ValueError("num_epochs must be >= 1.")
        if self.num_negatives < 1:
            raise ValueError("num_negatives must be >= 1.")
        if not (0.0 < float(self.temperature)):
            raise ValueError("temperature must be > 0.")
        if self.embedding_clusters < 2:
            raise ValueError("embedding_clusters must be >= 2.")
        if self.knn_clusters < 2:
            raise ValueError("knn_clusters must be >= 2.")


ContrastiveConfig = PhenoBridgeConfig


def log(message: str) -> None:
    print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {message}")


def set_random_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


def write_json(path: str | Path, payload: Dict[str, Any]) -> None:
    Path(path).write_text(json.dumps(_json_safe(payload), indent=2), encoding="utf-8")


def read_delimited_table(path: str, header: Optional[int] = "infer") -> pd.DataFrame:
    if header == "infer":
        return pd.read_csv(path, sep=None, engine="python")
    return pd.read_csv(path, sep=None, engine="python", header=header)


def normalize_gene(gene: Any) -> str:
    if gene is None or (isinstance(gene, float) and np.isnan(gene)):
        return "unknown"
    gene = str(gene).strip().lower()
    if "." in gene:
        gene = gene.split(".")[0]
    return gene.replace("-", "_").replace(" ", "_")


def extract_sc_gene_symbol(raw_name: Any) -> str:
    if raw_name is None or (isinstance(raw_name, float) and np.isnan(raw_name)):
        return "unknown"
    raw_str = str(raw_name).strip()
    parts = raw_str.split()
    if len(parts) >= 2:
        return parts[1]
    if "_" in raw_str:
        return raw_str.split("_")[-1]
    return raw_str


def ensure_numeric_frame(df: pd.DataFrame) -> pd.DataFrame:
    numeric_df = df.apply(pd.to_numeric, errors="coerce")
    nan_ratio = numeric_df.isna().sum().sum() / (numeric_df.shape[0] * numeric_df.shape[1])
    if nan_ratio > 0.1:
        raise ValueError(f"Too many non-numeric values detected ({nan_ratio * 100:.1f}% NaNs after coercion).")
    return numeric_df.fillna(0).astype(np.float32)


def _binary_confusion(y_true: np.ndarray, y_pred: np.ndarray) -> Tuple[float, float, float, float]:
    y_true = y_true.astype(int)
    y_pred = y_pred.astype(int)
    tp = float(np.sum((y_true == 1) & (y_pred == 1)))
    tn = float(np.sum((y_true == 0) & (y_pred == 0)))
    fp = float(np.sum((y_true == 0) & (y_pred == 1)))
    fn = float(np.sum((y_true == 1) & (y_pred == 0)))
    return tp, tn, fp, fn


def _binary_metrics(y_true: np.ndarray, probs: np.ndarray, threshold: float) -> Dict[str, float]:
    pred = (probs >= threshold).astype(int)
    tp, tn, fp, fn = _binary_confusion(y_true, pred)
    precision = tp / (tp + fp + 1e-9)
    recall = tp / (tp + fn + 1e-9)
    f1 = 2.0 * precision * recall / (precision + recall + 1e-9)
    specificity = tn / (tn + fp + 1e-9)
    youden = recall + specificity - 1.0
    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "specificity": float(specificity),
        "youden": float(youden),
    }


def search_optimal_threshold(
    y_true: np.ndarray,
    probs: np.ndarray,
    grid: Sequence[float],
    metric: str,
) -> Tuple[float, Dict[str, float]]:
    metric_key = "youden" if str(metric).lower() == "youden" else "f1"
    best_t = 0.5
    best_stats: Dict[str, float] = {"f1": -1.0, "youden": -2.0}
    best_score = -1e18
    for t in grid:
        if not (0.0 < float(t) < 1.0):
            continue
        stats = _binary_metrics(y_true, probs, float(t))
        score = stats[metric_key]
        if score > best_score:
            best_score = score
            best_t = float(t)
            best_stats = stats
    return best_t, best_stats


def safe_auc_pr(y_true: np.ndarray, probs: np.ndarray) -> Tuple[float, float]:
    try:
        auc = float(roc_auc_score(y_true, probs))
    except Exception:
        auc = float("nan")
    try:
        pr_auc = float(average_precision_score(y_true, probs))
    except Exception:
        pr_auc = float("nan")
    return auc, pr_auc


def fit_gmm_probability_thresholds(
    probs: np.ndarray,
    low_quantile: float = 0.33,
    high_quantile: float = 0.67,
    random_seed: int = 42,
) -> Tuple[float, float, float]:
    p = np.asarray(probs, dtype=np.float32).reshape(-1)
    if p.size < 10:
        low = float(np.quantile(p, low_quantile))
        high = float(np.quantile(p, high_quantile))
        return float(np.quantile(p, 0.5)), low, high
    try:
        gmm = GaussianMixture(n_components=3, random_state=int(random_seed), n_init=10)
        gmm.fit(p.reshape(-1, 1))
        means = np.sort(gmm.means_.flatten())
        low_thr = float((means[0] + means[1]) / 2.0)
        high_thr = float((means[1] + means[2]) / 2.0)
        pred_thr = float(means[1])
        return pred_thr, low_thr, high_thr
    except Exception:
        low = float(np.quantile(p, low_quantile))
        high = float(np.quantile(p, high_quantile))
        return float(np.quantile(p, 0.5)), low, high


def derive_probability_thresholds(
    probs: np.ndarray,
    config: PhenoBridgeConfig,
    val_best_threshold: float,
) -> Dict[str, float]:
    method = str(config.prediction_threshold_method).lower()
    cluster_method = str(config.cluster_threshold_method).lower()
    p = np.asarray(probs, dtype=np.float32).reshape(-1)
    q = float(np.clip(config.prediction_quantile, 0.05, 0.95))
    low_q = float(np.clip(config.cluster_low_quantile, 0.05, 0.45))
    high_q = float(np.clip(config.cluster_high_quantile, 0.55, 0.95))
    if method == "gmm":
        pred_thr, _, _ = fit_gmm_probability_thresholds(p, low_q, high_q, random_seed=config.random_seed)
    elif method == "quantile":
        pred_thr = float(np.quantile(p, q))
    else:
        pred_thr = float(val_best_threshold)
    if cluster_method == "gmm":
        _, low_thr, high_thr = fit_gmm_probability_thresholds(p, low_q, high_q, random_seed=config.random_seed)
    elif cluster_method == "quantile":
        low_thr = float(np.quantile(p, low_q))
        high_thr = float(np.quantile(p, high_q))
    else:
        low_thr = float(config.cluster_fixed_low)
        high_thr = float(config.cluster_fixed_high)
    if not low_thr < high_thr:
        low_thr, high_thr = min(low_thr, high_thr), max(low_thr, high_thr) + 1e-6
    return {
        "prediction_threshold": float(np.clip(pred_thr, 0.01, 0.99)),
        "cluster_low_threshold": float(np.clip(low_thr, 0.001, 0.999)),
        "cluster_high_threshold": float(np.clip(high_thr, 0.001, 0.999)),
        "method": method,
        "cluster_method": cluster_method,
    }


def _to_binary_labels(raw_values: np.ndarray, column_name: str) -> np.ndarray:
    values = np.asarray(raw_values).astype(float)
    unique_vals = np.unique(values)
    if unique_vals.size != 2:
        raise ValueError(
            f"Column '{column_name}' must contain exactly two classes for binary mode; got {unique_vals.tolist()}."
        )
    sorted_vals = np.sort(unique_vals)
    value_map = {val: idx for idx, val in enumerate(sorted_vals)}
    return np.vectorize(value_map.get)(values).astype(int)


def _derive_binary_from_continuous(values: np.ndarray, quantile: float) -> Tuple[np.ndarray, float]:
    values = np.asarray(values, dtype=np.float32)
    q = float(np.clip(quantile, 0.1, 0.9))
    thr = float(np.quantile(values, q))
    labels = (values >= thr).astype(int)
    if np.unique(labels).size < 2:
        thr = float(np.median(values))
        labels = (values >= thr).astype(int)
    if np.unique(labels).size < 2:
        raise ValueError("Continuous phenotype could not be binarized into two classes (all values equal).")
    return labels, thr


def _can_stratify(labels: np.ndarray) -> bool:
    values = np.asarray(labels, dtype=int)
    if np.unique(values).size < 2:
        return False
    counts = np.bincount(values)
    return bool(counts.size >= 2 and np.min(counts) >= 2)


def load_bulk_dataframe(config: PhenoBridgeConfig) -> Tuple[pd.DataFrame, Dict[str, np.ndarray], List[str]]:
    """Load bulk matrix and task-aware targets with legacy-format fallback."""

    if not os.path.exists(config.bulk_csv):
        raise FileNotFoundError(f"Bulk matrix not found: {config.bulk_csv}")

    task_type = str(config.task_type).lower().strip()
    if task_type not in {"binary", "continuous", "multitask"}:
        raise ValueError(f"Unsupported task_type '{config.task_type}'. Use binary|continuous|multitask.")

    try:
        df = read_delimited_table(config.bulk_csv)
    except pd.errors.ParserError:
        df = read_delimited_table(config.bulk_csv, header=None)

    if config.phenotype_column in df.columns:
        phenotype_raw = pd.to_numeric(df[config.phenotype_column], errors="coerce").values
        drop_cols = [config.phenotype_column]
        if task_type == "multitask":
            if config.continuous_column not in df.columns:
                raise ValueError(f"continuous_column '{config.continuous_column}' not found in bulk matrix.")
            continuous_raw = pd.to_numeric(df[config.continuous_column], errors="coerce").values
            drop_cols.append(config.continuous_column)
        else:
            continuous_raw = phenotype_raw
        expr_df = df.drop(columns=drop_cols)
    else:
        df = read_delimited_table(config.bulk_csv, header=None)
        if df.shape[0] < 2 or df.shape[1] < 2:
            raise ValueError("Bulk matrix has insufficient rows or columns to parse legacy phenotype layout.")
        phenotype_raw = df.iloc[0, 1:].astype(float).values
        continuous_raw = phenotype_raw
        expr_df = df.iloc[1:, :].copy()
        expr_df.set_index(expr_df.columns[0], inplace=True)
        expr_df = expr_df.loc[~expr_df.index.astype(str).str.startswith("GSM")]
        expr_df = expr_df.transpose()

    expr_df.index = expr_df.index.astype(str)
    expr_df = ensure_numeric_frame(expr_df)

    if np.isnan(phenotype_raw).any():
        raise ValueError(f"NaN detected in phenotype column '{config.phenotype_column}'.")

    if task_type == "binary":
        binary_labels = _to_binary_labels(phenotype_raw, config.phenotype_column)
        regression_targets = phenotype_raw.astype(np.float32)
        split_labels = binary_labels
    elif task_type == "continuous":
        regression_targets = np.asarray(continuous_raw, dtype=np.float32)
        if np.isnan(regression_targets).any():
            raise ValueError(f"NaN detected in continuous target column '{config.phenotype_column}'.")
        split_labels, split_thr = _derive_binary_from_continuous(
            regression_targets, config.continuous_binarize_quantile
        )
        binary_labels = split_labels
        log(
            "Continuous task: derived contrastive labels using "
            f"q={float(np.clip(config.continuous_binarize_quantile, 0.1, 0.9)):.2f}, threshold={split_thr:.4f}."
        )
    else:
        binary_labels = _to_binary_labels(phenotype_raw, config.phenotype_column)
        regression_targets = np.asarray(continuous_raw, dtype=np.float32)
        if np.isnan(regression_targets).any():
            raise ValueError(f"NaN detected in continuous target column '{config.continuous_column}'.")
        split_labels = binary_labels

    log(f"Loaded bulk data: {expr_df.shape[0]} samples, {expr_df.shape[1]} genes")
    log(f"Contrastive/split class distribution: {np.bincount(split_labels.astype(int))}")
    if task_type in {"continuous", "multitask"}:
        log(
            "Continuous target stats: "
            f"min={float(np.min(regression_targets)):.4f}, "
            f"median={float(np.median(regression_targets)):.4f}, "
            f"max={float(np.max(regression_targets)):.4f}"
        )

    targets = {
        "binary_labels": binary_labels.astype(np.int64),
        "regression_targets": regression_targets.astype(np.float32),
        "split_labels": split_labels.astype(np.int64),
    }
    return expr_df, targets, expr_df.columns.tolist()


def load_gene_list(config: PhenoBridgeConfig) -> Optional[List[str]]:
    if not config.gene_list_csv:
        return None
    if not os.path.exists(config.gene_list_csv):
        raise FileNotFoundError(f"Gene list file not found: {config.gene_list_csv}")

    gene_df = read_delimited_table(config.gene_list_csv)
    gene_col = config.gene_list_column
    if gene_col is None:
        for col in ["gene", "Gene", "symbol", "Symbol"]:
            if col in gene_df.columns:
                gene_col = col
                break

    if gene_col is None and gene_df.shape[1] == 1:
        gene_series = gene_df.iloc[:, 0]
    elif gene_col is None:
        gene_series = pd.Series(gene_df.index.astype(str))
    else:
        gene_series = gene_df[gene_col]

    genes = gene_series.astype(str).tolist()
    if config.gene_score_column and config.gene_score_column in gene_df.columns:
        scores = pd.to_numeric(gene_df[config.gene_score_column], errors="coerce").fillna(0.0)
        order = scores.abs().sort_values(ascending=False) if config.gene_score_abs else scores.sort_values(ascending=False)
        ordered_col = gene_col if gene_col else gene_df.columns[0]
        genes = gene_df.loc[order.index, ordered_col].astype(str).tolist()

    if config.gene_top_n and len(genes) > config.gene_top_n:
        genes = genes[: config.gene_top_n]

    log(f"Loaded {len(genes)} genes from gene list")
    return genes


def compute_gene_weights(config: PhenoBridgeConfig, selected_genes: Sequence[str]) -> np.ndarray:
    weights = np.ones(len(selected_genes), dtype=np.float32)
    if not config.gene_list_csv or not config.gene_score_column:
        return weights
    try:
        gene_df = read_delimited_table(config.gene_list_csv)
    except Exception:
        return weights
    if config.gene_score_column not in gene_df.columns:
        return weights

    if config.gene_list_column and config.gene_list_column in gene_df.columns:
        genes_raw = gene_df[config.gene_list_column].astype(str).tolist()
    elif "gene" in gene_df.columns:
        genes_raw = gene_df["gene"].astype(str).tolist()
    elif "Gene" in gene_df.columns:
        genes_raw = gene_df["Gene"].astype(str).tolist()
    else:
        genes_raw = gene_df.iloc[:, 0].astype(str).tolist()

    score = pd.to_numeric(gene_df[config.gene_score_column], errors="coerce").fillna(0.0).astype(float)
    if config.gene_score_abs:
        score = score.abs()
    score_map = {normalize_gene(g): float(s) for g, s in zip(genes_raw, score.tolist())}
    s = np.asarray([score_map.get(normalize_gene(g), 0.0) for g in selected_genes], dtype=np.float32)
    if np.max(s) > np.min(s):
        s = (s - np.min(s)) / (np.max(s) - np.min(s))
        weights = 0.7 + 0.6 * s
    return weights.astype(np.float32)


def load_single_cell_subset(
    sc_path: str, normalized_genes: Sequence[str], original_genes: Sequence[str]
) -> Tuple[AnnData, np.ndarray, List[str]]:
    if not os.path.exists(sc_path):
        raise FileNotFoundError(f"Single-cell or spatial H5AD not found: {sc_path}")

    adata = read_h5ad(sc_path)
    if "feature_name" in adata.var.columns:
        symbol_source = adata.var["feature_name"].astype(str).values
    else:
        symbol_source = adata.var_names.astype(str).values

    sc_gene_map: Dict[str, str] = {}
    for var_name, symbol in zip(adata.var_names.astype(str).values, symbol_source):
        key = normalize_gene(extract_sc_gene_symbol(symbol))
        if key and key != "unknown" and key not in sc_gene_map:
            sc_gene_map[key] = var_name

    selected_var_names: List[str] = []
    selected_bulk_genes: List[str] = []
    for norm_g, bulk_g in zip(normalized_genes, original_genes):
        var_name = sc_gene_map.get(norm_g)
        if var_name is not None:
            selected_var_names.append(var_name)
            selected_bulk_genes.append(bulk_g)

    if not selected_var_names:
        raise ValueError("No overlapping genes were found between the bulk matrix and the H5AD file.")

    adata_subset = adata[:, selected_var_names].copy()
    matrix = adata_subset.X
    if hasattr(matrix, "toarray"):
        matrix = matrix.toarray()
    matrix = matrix.astype(np.float32)

    log(f"Target subset: {adata_subset.n_obs} observations, {adata_subset.n_vars} genes")
    return adata_subset, matrix, selected_bulk_genes


def compute_correlation_matrix(
    X: np.ndarray,
    chunk_size: int,
    threshold: float,
    clip_value: float = 0.99,
) -> np.ndarray:
    n_genes = X.shape[1]
    log(f"Computing correlation matrix for {n_genes} genes")
    scaler = RobustScaler()
    X_scaled = scaler.fit_transform(X)

    corr_mat = np.zeros((n_genes, n_genes), dtype=np.float32)
    for start in range(0, n_genes, chunk_size):
        end = min(start + chunk_size, n_genes)
        sub = X_scaled[:, start:end]
        block = np.corrcoef(sub, rowvar=False)
        if block.ndim == 0:
            block = np.array([[1.0]], dtype=np.float32)
        corr_mat[start:end, start:end] = block
        for start_b in range(end, n_genes, chunk_size):
            end_b = min(start_b + chunk_size, n_genes)
            other = X_scaled[:, start_b:end_b]
            combined = np.hstack([sub, other])
            full_corr = np.corrcoef(combined, rowvar=False)
            n_sub = end - start
            cross = full_corr[:n_sub, n_sub:]
            corr_mat[start:end, start_b:end_b] = cross
            corr_mat[start_b:end_b, start:end] = cross.T

    corr_mat = np.nan_to_num(corr_mat, nan=0.0, posinf=1.0, neginf=-1.0)
    corr_mat = np.clip(corr_mat, -abs(clip_value), abs(clip_value))
    corr_mat[np.abs(corr_mat) < threshold] = 0
    np.fill_diagonal(corr_mat, 1.0)
    return corr_mat


def get_spatial_coordinates(adata: AnnData) -> Optional[np.ndarray]:
    if "spatial" in adata.obsm:
        coords = np.asarray(adata.obsm["spatial"])
        if coords.ndim == 2 and coords.shape[1] >= 2:
            return coords[:, :2].astype(np.float32)
    for x_col, y_col in [("x", "y"), ("X", "Y"), ("spatial_x", "spatial_y")]:
        if x_col in adata.obs.columns and y_col in adata.obs.columns:
            return np.column_stack([adata.obs[x_col].values, adata.obs[y_col].values]).astype(np.float32)
    return None


def compute_spatial_gene_correlation(
    adata_subset: AnnData,
    sample_cells: int,
    k_neighbors: int,
    threshold: float,
    clip_value: float = 0.99,
) -> Optional[np.ndarray]:
    coords = get_spatial_coordinates(adata_subset)
    if coords is None:
        return None
    matrix = adata_subset.X
    if hasattr(matrix, "toarray"):
        matrix = matrix.toarray()
    matrix = np.asarray(matrix, dtype=np.float32)
    n_cells = matrix.shape[0]
    if n_cells < 10:
        return None

    if n_cells > sample_cells:
        pick = np.random.choice(n_cells, size=sample_cells, replace=False)
        matrix = matrix[pick]
        coords = coords[pick]

    n_neighbors = int(max(3, min(k_neighbors, matrix.shape[0] - 1)))
    nn = NearestNeighbors(n_neighbors=n_neighbors, metric="euclidean")
    nn.fit(coords)
    neigh_idx = nn.kneighbors(return_distance=False)
    smooth = np.empty_like(matrix, dtype=np.float32)
    for i in range(matrix.shape[0]):
        smooth[i] = matrix[neigh_idx[i]].mean(axis=0)
    return compute_correlation_matrix(
        smooth,
        chunk_size=max(50, min(200, smooth.shape[1])),
        threshold=threshold,
        clip_value=clip_value,
    )


def to_normalised_adjacency(corr_mat: np.ndarray) -> np.ndarray:
    adj = np.abs(corr_mat) + 1e-6 * np.eye(corr_mat.shape[0], dtype=np.float32)
    degree = adj.sum(axis=1)
    degree[degree <= 0] = 1.0
    d_inv_sqrt = np.diag(1.0 / np.sqrt(degree))
    norm_adj = d_inv_sqrt @ adj @ d_inv_sqrt
    return np.nan_to_num(norm_adj, nan=0.0, posinf=1.0, neginf=-1.0)


class BulkClassificationDataset(Dataset):
    def __init__(self, X: np.ndarray, y_binary: np.ndarray, y_reg: Optional[np.ndarray] = None):
        self.X = torch.as_tensor(X, dtype=torch.float32)
        self.y_binary = torch.as_tensor(y_binary, dtype=torch.float32)
        if y_reg is None:
            y_reg = np.zeros(len(X), dtype=np.float32)
        self.y_reg = torch.as_tensor(y_reg, dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.X[idx], self.y_binary[idx], self.y_reg[idx]


class OutcomeAwareContrastiveDataset(Dataset):
    def __init__(
        self,
        sc_X: np.ndarray,
        bulk_X: np.ndarray,
        bulk_labels: np.ndarray,
        num_negatives: int,
        hard_negative_enabled: bool = False,
        hard_negative_probability_weight: float = 0.25,
        assignment_mode: str = "random",
        pseudo_label_threshold: float = 0.5,
        pseudo_label_min_confidence: float = 0.05,
        pseudo_label_max_confidence: float = 0.95,
        pseudo_label_init: float = 0.5,
    ) -> None:
        self.sc_X = torch.as_tensor(sc_X, dtype=torch.float32)
        self.bulk_X = torch.as_tensor(bulk_X, dtype=torch.float32)
        self.bulk_labels = np.asarray(bulk_labels)
        self.num_negatives = num_negatives
        self.hard_negative_enabled = hard_negative_enabled
        self.hard_negative_probability_weight = hard_negative_probability_weight
        self.assignment_mode = str(assignment_mode).lower()
        self.pseudo_label_threshold = float(np.clip(pseudo_label_threshold, 0.0, 1.0))
        self.pseudo_label_min_confidence = float(np.clip(pseudo_label_min_confidence, 0.0, 1.0))
        self.pseudo_label_max_confidence = float(np.clip(pseudo_label_max_confidence, 0.0, 1.0))
        if self.pseudo_label_min_confidence > self.pseudo_label_max_confidence:
            self.pseudo_label_min_confidence, self.pseudo_label_max_confidence = (
                self.pseudo_label_max_confidence,
                self.pseudo_label_min_confidence,
            )
        self.sc_probs = np.full(len(self.sc_X), float(np.clip(pseudo_label_init, 0.0, 1.0)), dtype=np.float32)
        if self.assignment_mode not in {"random", "anchor_pseudo", "soft_probability"}:
            raise ValueError(f"Unsupported assignment_mode={assignment_mode}")

        pos_idx = np.where(self.bulk_labels == 1)[0]
        neg_idx = np.where(self.bulk_labels == 0)[0]
        if len(pos_idx) == 0 or len(neg_idx) == 0:
            raise ValueError("Both positive and negative bulk samples are required.")
        self.pos_idx = pos_idx
        self.neg_idx = neg_idx
        self.hard_negative_pool: Dict[int, np.ndarray] = {}

    def __len__(self) -> int:
        return len(self.sc_X)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, ...]:
        anchor = self.sc_X[idx]
        p_hat = float(self.sc_probs[idx])

        if self.assignment_mode == "random":
            chosen_class = int(np.random.rand() > 0.5)
        else:
            chosen_class = int(p_hat >= self.pseudo_label_threshold)

        if chosen_class == 1:
            pos_pool, neg_pool = self.pos_idx, self.neg_idx
        else:
            pos_pool, neg_pool = self.neg_idx, self.pos_idx

        pos_idx = np.random.choice(pos_pool)
        positive = self.bulk_X[pos_idx]

        if self.hard_negative_enabled and chosen_class in self.hard_negative_pool:
            neg_pool = self.hard_negative_pool[chosen_class]

        neg_indices = np.random.choice(
            neg_pool,
            size=self.num_negatives,
            replace=len(neg_pool) < self.num_negatives,
        ).astype(np.int64)
        negatives = self.bulk_X[neg_indices]

        if self.assignment_mode == "soft_probability":
            pos_positive_idx = int(np.random.choice(self.pos_idx))
            neg_positive_idx = int(np.random.choice(self.neg_idx))
            pos_positive = self.bulk_X[pos_positive_idx]
            neg_positive = self.bulk_X[neg_positive_idx]

            pos_neg_pool = self.neg_idx[self.neg_idx != neg_positive_idx]
            if len(pos_neg_pool) == 0:
                pos_neg_pool = self.neg_idx
            pos_neg_indices = np.random.choice(
                pos_neg_pool,
                size=self.num_negatives,
                replace=len(pos_neg_pool) < self.num_negatives,
            ).astype(np.int64)
            pos_negatives = self.bulk_X[pos_neg_indices]

            neg_neg_pool = self.pos_idx[self.pos_idx != pos_positive_idx]
            if len(neg_neg_pool) == 0:
                neg_neg_pool = self.pos_idx
            neg_neg_indices = np.random.choice(
                neg_neg_pool,
                size=self.num_negatives,
                replace=len(neg_neg_pool) < self.num_negatives,
            ).astype(np.int64)
            neg_negatives = self.bulk_X[neg_neg_indices]

            if self.hard_negative_enabled:
                if 1 in self.hard_negative_pool and len(self.hard_negative_pool[1]) > 0:
                    hard_pool = self.hard_negative_pool[1]
                    hard_pool = hard_pool[hard_pool != neg_positive_idx]
                    if len(hard_pool) == 0:
                        hard_pool = pos_neg_pool
                    hard_neg_idx = np.random.choice(
                        hard_pool,
                        size=self.num_negatives,
                        replace=len(hard_pool) < self.num_negatives,
                    ).astype(np.int64)
                    pos_negatives = self.bulk_X[hard_neg_idx]
                if 0 in self.hard_negative_pool and len(self.hard_negative_pool[0]) > 0:
                    hard_pool = self.hard_negative_pool[0]
                    hard_pool = hard_pool[hard_pool != pos_positive_idx]
                    if len(hard_pool) == 0:
                        hard_pool = neg_neg_pool
                    hard_neg_idx = np.random.choice(
                        hard_pool,
                        size=self.num_negatives,
                        replace=len(hard_pool) < self.num_negatives,
                    ).astype(np.int64)
                    neg_negatives = self.bulk_X[hard_neg_idx]
            return (
                anchor,
                pos_positive,
                pos_negatives,
                neg_positive,
                neg_negatives,
                torch.tensor(p_hat, dtype=torch.float32),
            )

        return (
            anchor,
            positive,
            negatives,
            torch.tensor(chosen_class, dtype=torch.long),
            torch.tensor(p_hat, dtype=torch.float32),
        )

    def refresh_sc_probs(
        self,
        model: "RefinedContrastiveModel",
        device: torch.device,
        batch_size: int = 2048,
        ema_alpha: float = 0.9,
    ) -> None:
        model.eval()
        out_probs: List[np.ndarray] = []
        with torch.no_grad():
            n = int(self.sc_X.shape[0])
            bs = max(1, int(batch_size))
            for start in range(0, n, bs):
                end = min(start + bs, n)
                batch_x = self.sc_X[start:end].to(device)
                _, logits, _ = model(batch_x, return_all=True)
                p = torch.sigmoid(logits.squeeze()).detach().cpu().numpy()
                out_probs.append(np.asarray(p, dtype=np.float32).reshape(-1))
        if not out_probs:
            return
        new_probs = np.concatenate(out_probs).astype(np.float32)
        alpha = float(np.clip(ema_alpha, 0.0, 1.0))
        if self.sc_probs is None or len(self.sc_probs) != len(new_probs):
            self.sc_probs = new_probs
        else:
            self.sc_probs = alpha * self.sc_probs + (1.0 - alpha) * new_probs
        self.sc_probs = np.clip(self.sc_probs, self.pseudo_label_min_confidence, self.pseudo_label_max_confidence)

    def refresh_hard_negative_pool(
        self,
        model: "RefinedContrastiveModel",
        device: torch.device,
        pool_size: int,
        batch_size: int = 2048,
    ) -> None:
        if not self.hard_negative_enabled:
            return
        model.eval()
        emb_chunks: List[np.ndarray] = []
        prob_chunks: List[np.ndarray] = []
        with torch.no_grad():
            loader = DataLoader(self.bulk_X, batch_size=batch_size, shuffle=False)
            for batch_x in loader:
                batch_x = batch_x.to(device)
                emb, logits, _ = model(batch_x, return_all=True)
                emb_chunks.append(emb.detach().cpu().numpy())
                prob_chunks.append(torch.sigmoid(logits.squeeze()).detach().cpu().numpy().reshape(-1))
        if not emb_chunks or not prob_chunks:
            return
        emb_np = np.concatenate(emb_chunks, axis=0)
        prob_np = np.concatenate(prob_chunks, axis=0)

        for cls, pos_pool, neg_pool in [(1, self.pos_idx, self.neg_idx), (0, self.neg_idx, self.pos_idx)]:
            if len(pos_pool) == 0 or len(neg_pool) == 0:
                continue
            centroid = emb_np[pos_pool].mean(axis=0, keepdims=True)
            centroid /= np.linalg.norm(centroid) + 1e-8
            neg_vec = emb_np[neg_pool]
            neg_norm = np.linalg.norm(neg_vec, axis=1, keepdims=True) + 1e-8
            cosine = (neg_vec / neg_norm) @ centroid.T
            cosine = cosine.flatten()
            prob_center = float(prob_np[pos_pool].mean())
            prob_gap = np.abs(prob_np[neg_pool] - prob_center)
            score = cosine - self.hard_negative_probability_weight * prob_gap
            top_k = min(pool_size, len(neg_pool))
            hard_idx = np.argsort(-score)[:top_k]
            self.hard_negative_pool[cls] = neg_pool[hard_idx]


class ImprovedGCNLayer(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, dropout: float) -> None:
        super().__init__()
        self.linear = nn.Linear(input_dim, output_dim)
        self.layer_norm = nn.LayerNorm(output_dim)
        self.activation = nn.SiLU()
        self.dropout = nn.Dropout(dropout)
        self.use_residual = input_dim == output_dim
        if not self.use_residual:
            self.residual_proj = nn.Linear(input_dim, output_dim)

    def forward(self, x: torch.Tensor, adj: Optional[torch.Tensor]) -> torch.Tensor:
        residual = x
        if adj is not None and x.size(1) == adj.size(0):
            x = torch.matmul(x, adj)
        x = self.linear(x)
        x = self.layer_norm(x)
        x = self.activation(x)
        x = self.dropout(x)
        if self.use_residual:
            return x + residual
        return x + self.residual_proj(residual)


class RefinedContrastiveModel(nn.Module):
    def __init__(
        self,
        input_dim: int,
        adj_matrix: torch.Tensor,
        hidden_dim: int,
        latent_dim: int,
        gcn_dim: int,
        dropout: float,
        feature_weights: Optional[np.ndarray] = None,
        projection_l2_norm: bool = True,
        enable_regression_head: bool = False,
    ) -> None:
        super().__init__()
        self.register_buffer("adj_matrix", adj_matrix)
        if feature_weights is None:
            feature_weights = np.ones(input_dim, dtype=np.float32)
        self.register_buffer("feature_weights", torch.as_tensor(feature_weights, dtype=torch.float32))
        self.projection_l2_norm = projection_l2_norm
        self.gcn1 = ImprovedGCNLayer(input_dim, gcn_dim, dropout)
        self.gcn2 = ImprovedGCNLayer(gcn_dim, hidden_dim, dropout)
        self.encoder = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.SiLU(),
        )
        self.classifier = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )
        self.projector = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, latent_dim // 2),
            nn.LayerNorm(latent_dim // 2),
        )
        self.regressor: Optional[nn.Sequential] = None
        if enable_regression_head:
            self.regressor = nn.Sequential(
                nn.Linear(latent_dim, hidden_dim // 2),
                nn.SiLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim // 2, 1),
            )

    def forward(
        self,
        x: torch.Tensor,
        return_all: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        x = x * self.feature_weights
        x = self.gcn1(x, self.adj_matrix)
        x = self.gcn2(x, None)
        embeddings = self.encoder(x)
        logits = self.classifier(embeddings)
        if return_all:
            projections = self.projector(embeddings)
            if self.projection_l2_norm:
                projections = F.normalize(projections, dim=1)
            return embeddings, logits, projections
        return embeddings, logits, None

    def predict_regression(self, embeddings: torch.Tensor) -> torch.Tensor:
        if self.regressor is None:
            return torch.zeros((embeddings.size(0), 1), dtype=embeddings.dtype, device=embeddings.device)
        return self.regressor(embeddings)


PhenoBridgeModel = RefinedContrastiveModel


def binary_classification_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    config: PhenoBridgeConfig,
    pos_weight: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    logits = logits.squeeze()
    target = targets.float()
    if config.label_smoothing > 0:
        target = target * (1.0 - config.label_smoothing) + 0.5 * config.label_smoothing
    if config.use_focal_loss:
        bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none", pos_weight=pos_weight)
        prob = torch.sigmoid(logits)
        pt = torch.where(target > 0.5, prob, 1.0 - prob)
        focal = (1.0 - pt).pow(config.focal_gamma)
        return (focal * bce).mean()
    return F.binary_cross_entropy_with_logits(logits, target, pos_weight=pos_weight)


def regression_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    config: PhenoBridgeConfig,
) -> torch.Tensor:
    pred = prediction.squeeze()
    tgt = target.float().squeeze()
    mode = str(config.regression_loss).lower()
    if mode == "mse":
        return F.mse_loss(pred, tgt)
    if mode in {"l1", "mae"}:
        return F.l1_loss(pred, tgt)
    delta = float(max(config.regression_huber_delta, 1e-6))
    return F.huber_loss(pred, tgt, delta=delta)


def _normalise_to_unit_interval_np(values: np.ndarray) -> np.ndarray:
    x = np.asarray(values, dtype=np.float32).reshape(-1)
    lo = float(np.min(x))
    hi = float(np.max(x))
    if not np.isfinite(lo) or not np.isfinite(hi) or hi - lo < 1e-8:
        return np.full_like(x, 0.5, dtype=np.float32)
    return np.clip((x - lo) / (hi - lo), 0.0, 1.0)


def _primary_scores_from_outputs(
    logits: torch.Tensor,
    reg_pred: torch.Tensor,
    config: PhenoBridgeConfig,
) -> torch.Tensor:
    task = str(config.task_type).lower()
    if task in {"binary", "multitask"}:
        return torch.sigmoid(logits.squeeze())
    reg = reg_pred.squeeze()
    reg_min = reg.min()
    reg_max = reg.max()
    denom = (reg_max - reg_min).clamp_min(1e-6)
    return torch.clamp((reg - reg_min) / denom, 0.0, 1.0)


def compute_supervised_loss(
    logits: torch.Tensor,
    reg_pred: torch.Tensor,
    y_binary: torch.Tensor,
    y_reg: torch.Tensor,
    config: PhenoBridgeConfig,
    pos_weight: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    task = str(config.task_type).lower()
    if task == "binary":
        cls_loss = binary_classification_loss(logits, y_binary, config, pos_weight=pos_weight)
        return cls_loss, {"cls_loss": float(cls_loss.detach().cpu().item()), "reg_loss": 0.0}
    if task == "continuous":
        reg_loss_value = regression_loss(reg_pred, y_reg, config)
        return reg_loss_value, {"cls_loss": 0.0, "reg_loss": float(reg_loss_value.detach().cpu().item())}
    cls_loss = binary_classification_loss(logits, y_binary, config, pos_weight=pos_weight)
    reg_loss_value = regression_loss(reg_pred, y_reg, config)
    total = cls_loss + float(config.multitask_regression_weight) * reg_loss_value
    return total, {
        "cls_loss": float(cls_loss.detach().cpu().item()),
        "reg_loss": float(reg_loss_value.detach().cpu().item()),
    }


def supervised_contrastive_loss(features: torch.Tensor, labels: torch.Tensor, temperature: float) -> torch.Tensor:
    features = F.normalize(features, dim=1)
    logits = torch.matmul(features, features.T) / max(temperature, 1e-6)
    logits = logits - logits.max(dim=1, keepdim=True).values
    eye = torch.eye(logits.size(0), device=logits.device, dtype=torch.bool)
    positive = labels.unsqueeze(1).eq(labels.unsqueeze(0)) & ~eye
    exp_logits = torch.exp(logits) * (~eye)
    log_prob = logits - torch.log(exp_logits.sum(dim=1, keepdim=True) + 1e-9)
    pos_count = positive.sum(dim=1).clamp_min(1)
    mean_log_prob = (positive * log_prob).sum(dim=1) / pos_count
    return -mean_log_prob.mean()


def improved_contrastive_loss(
    anchor_proj: torch.Tensor,
    pos_proj: torch.Tensor,
    neg_proj: torch.Tensor,
    temperature: float,
    margin: float,
    reduction: str = "mean",
) -> torch.Tensor:
    anchor_proj = F.normalize(anchor_proj, dim=1)
    pos_proj = F.normalize(pos_proj, dim=1)
    neg_proj = F.normalize(neg_proj, dim=1)

    pos_sim = torch.sum(anchor_proj * pos_proj, dim=1) / temperature
    anchor_expanded = anchor_proj.unsqueeze(1)
    neg_sim = torch.sum(anchor_expanded * neg_proj, dim=2) / temperature

    logits = torch.cat([pos_sim.unsqueeze(1), neg_sim], dim=1)
    labels = torch.zeros(anchor_proj.size(0), dtype=torch.long, device=anchor_proj.device)
    info_nce = F.cross_entropy(logits, labels, reduction="none")

    pos_dist = 1.0 - torch.sum(anchor_proj * pos_proj, dim=1)
    neg_dist = 1.0 - torch.sum(anchor_expanded * neg_proj, dim=2)
    margin_term = torch.clamp(pos_dist - neg_dist.min(dim=1).values + margin, min=0.0)
    loss_per_sample = info_nce + 0.1 * margin_term
    if reduction == "none":
        return loss_per_sample
    if reduction == "sum":
        return loss_per_sample.sum()
    return loss_per_sample.mean()


def train_epoch(
    model: RefinedContrastiveModel,
    bulk_loader: DataLoader,
    contrast_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    config: PhenoBridgeConfig,
) -> Tuple[float, float, float]:
    model.train()
    sup_loss_total = 0.0
    reg_loss_total = 0.0
    contrast_loss_total = 0.0
    sup_steps = 0
    reg_steps = 0
    contrast_steps = 0
    assignment_mode = str(config.contrastive_assignment_mode).lower()
    pos_weight = None
    if config.positive_class_weight is not None and config.positive_class_weight > 0:
        pos_weight = torch.tensor(float(config.positive_class_weight), dtype=torch.float32, device=device)

    bulk_iter = iter(bulk_loader) if len(bulk_loader) else None
    contrast_iter = iter(contrast_loader) if len(contrast_loader) else None
    max_steps = max(len(bulk_loader), len(contrast_loader), 1)

    for _ in range(max_steps):
        optimizer.zero_grad()
        total_loss = 0.0
        step_has_loss = False

        if bulk_iter is not None:
            try:
                bulk_batch = next(bulk_iter)
            except StopIteration:
                bulk_iter = iter(bulk_loader)
                bulk_batch = next(bulk_iter)
            bulk_x, bulk_y_cls, bulk_y_reg = bulk_batch
            bulk_x = bulk_x.to(device)
            bulk_y_cls = bulk_y_cls.to(device)
            bulk_y_reg = bulk_y_reg.to(device)
            emb, logits, _ = model(bulk_x, return_all=True)
            reg_pred = model.predict_regression(emb)
            sup_loss, sup_parts = compute_supervised_loss(
                logits, reg_pred, bulk_y_cls, bulk_y_reg, config, pos_weight=pos_weight
            )
            sup_loss_total += sup_loss.item()
            sup_steps += 1
            reg_loss_total += float(sup_parts.get("reg_loss", 0.0))
            reg_steps += 1
            total_loss = total_loss + sup_loss
            step_has_loss = True

        if contrast_iter is not None:
            try:
                contrast_batch = next(contrast_iter)
            except StopIteration:
                contrast_iter = iter(contrast_loader)
                contrast_batch = next(contrast_iter)
            if assignment_mode == "soft_probability":
                anchor, pos_positive, pos_negatives, neg_positive, neg_negatives, p_hat = contrast_batch
                anchor = anchor.to(device)
                pos_positive = pos_positive.to(device)
                pos_negatives = pos_negatives.to(device)
                neg_positive = neg_positive.to(device)
                neg_negatives = neg_negatives.to(device)
                p_hat = p_hat.to(device).detach()

                _, _, anchor_proj = model(anchor, return_all=True)
                _, _, pos_proj = model(pos_positive, return_all=True)
                bs, num_neg, feat_dim = pos_negatives.size()
                pos_neg_flat = pos_negatives.view(bs * num_neg, feat_dim)
                _, _, pos_neg_proj_flat = model(pos_neg_flat, return_all=True)
                pos_neg_proj = pos_neg_proj_flat.view(bs, num_neg, -1)

                _, _, neg_proj = model(neg_positive, return_all=True)
                neg_bs, neg_num_neg, neg_feat_dim = neg_negatives.size()
                neg_neg_flat = neg_negatives.view(neg_bs * neg_num_neg, neg_feat_dim)
                _, _, neg_neg_proj_flat = model(neg_neg_flat, return_all=True)
                neg_neg_proj = neg_neg_proj_flat.view(neg_bs, neg_num_neg, -1)

                loss_pos = improved_contrastive_loss(
                    anchor_proj,
                    pos_proj,
                    pos_neg_proj,
                    temperature=config.temperature,
                    margin=config.margin,
                    reduction="none",
                )
                loss_neg = improved_contrastive_loss(
                    anchor_proj,
                    neg_proj,
                    neg_neg_proj,
                    temperature=config.temperature,
                    margin=config.margin,
                    reduction="none",
                )
                contrast_loss = (p_hat * loss_pos + (1.0 - p_hat) * loss_neg).mean()
            else:
                anchor, positive, negatives, contrast_label, _ = contrast_batch
                anchor = anchor.to(device)
                positive = positive.to(device)
                negatives = negatives.to(device)
                contrast_label = contrast_label.to(device)

                _, _, anchor_proj = model(anchor, return_all=True)
                _, _, pos_proj = model(positive, return_all=True)
                batch_size, num_neg, feat_dim = negatives.size()
                negatives_flat = negatives.view(batch_size * num_neg, feat_dim)
                _, _, neg_proj_flat = model(negatives_flat, return_all=True)
                neg_proj = neg_proj_flat.view(batch_size, num_neg, -1)

                if config.use_supervised_contrastive:
                    feats = torch.cat([anchor_proj, pos_proj], dim=0)
                    labels = torch.cat([contrast_label, contrast_label], dim=0)
                    contrast_loss = supervised_contrastive_loss(feats, labels, temperature=config.temperature)
                else:
                    contrast_loss = improved_contrastive_loss(
                        anchor_proj,
                        pos_proj,
                        neg_proj,
                        temperature=config.temperature,
                        margin=config.margin,
                    )
            contrast_loss_total += contrast_loss.item()
            contrast_steps += 1
            total_loss = total_loss + config.contrastive_weight * contrast_loss
            step_has_loss = True

        if step_has_loss:
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

    avg_sup = sup_loss_total / max(sup_steps, 1)
    avg_reg = reg_loss_total / max(reg_steps, 1)
    avg_contrast = contrast_loss_total / max(contrast_steps, 1)
    return avg_sup, avg_reg, avg_contrast


def evaluate_model(
    model: RefinedContrastiveModel,
    loader: DataLoader,
    device: torch.device,
    config: PhenoBridgeConfig,
) -> Tuple[float, np.ndarray, np.ndarray, Dict[str, float]]:
    model.eval()
    total_loss = 0.0
    score_preds: List[float] = []
    binary_labels: List[float] = []
    regression_preds: List[float] = []
    regression_labels: List[float] = []
    reg_losses: List[float] = []

    with torch.no_grad():
        for batch_x, batch_y_cls, batch_y_reg in loader:
            batch_x = batch_x.to(device)
            batch_y_cls = batch_y_cls.to(device)
            batch_y_reg = batch_y_reg.to(device)
            emb, logits, _ = model(batch_x, return_all=True)
            reg_pred = model.predict_regression(emb)
            loss, _ = compute_supervised_loss(logits, reg_pred, batch_y_cls, batch_y_reg, config=config)
            total_loss += loss.item()
            scores = _primary_scores_from_outputs(logits, reg_pred, config)
            score_preds.extend(scores.detach().cpu().numpy().tolist())
            binary_labels.extend(batch_y_cls.detach().cpu().numpy().tolist())
            regression_preds.extend(reg_pred.squeeze().detach().cpu().numpy().tolist())
            regression_labels.extend(batch_y_reg.detach().cpu().numpy().tolist())
            reg_losses.append(float(regression_loss(reg_pred, batch_y_reg, config).detach().cpu().item()))

    avg_loss = total_loss / max(len(loader), 1)
    pred_arr = np.asarray(score_preds, dtype=np.float32)
    label_arr = np.asarray(binary_labels, dtype=np.float32)
    reg_pred_arr = np.asarray(regression_preds, dtype=np.float32)
    reg_label_arr = np.asarray(regression_labels, dtype=np.float32)
    task = str(config.task_type).lower()
    stats: Dict[str, float] = {}
    if task in {"binary", "multitask"}:
        auc, pr_auc = safe_auc_pr(label_arr, pred_arr)
        stats.update(_binary_metrics(label_arr, pred_arr, 0.5))
        stats.update({"auc": auc, "pr_auc": pr_auc})
    if task in {"continuous", "multitask"}:
        mae = float(np.mean(np.abs(reg_pred_arr - reg_label_arr)))
        rmse = float(np.sqrt(np.mean((reg_pred_arr - reg_label_arr) ** 2)))
        try:
            corr = np.corrcoef(reg_pred_arr, reg_label_arr)[0, 1]
            pearson = float(corr) if np.isfinite(corr) else float("nan")
        except Exception:
            pearson = float("nan")
        try:
            rank_corr = pd.Series(reg_pred_arr).corr(pd.Series(reg_label_arr), method="spearman")
            spearman = float(rank_corr) if rank_corr is not None else float("nan")
        except Exception:
            spearman = float("nan")
        stats.update(
            {
                "reg_mae": mae,
                "reg_rmse": rmse,
                "reg_pearson": pearson,
                "reg_spearman": spearman,
                "reg_loss": float(np.mean(reg_losses)) if reg_losses else float("nan"),
            }
        )
    return avg_loss, pred_arr, label_arr, stats


class ClusterAnalyzer:
    def __init__(self, model: RefinedContrastiveModel, device: torch.device) -> None:
        self.model = model
        self.device = device

    def get_embeddings_with_regression(self, loader: DataLoader) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        self.model.eval()
        embeddings: List[np.ndarray] = []
        logits: List[np.ndarray] = []
        reg_preds: List[np.ndarray] = []
        with torch.no_grad():
            for batch in loader:
                batch_x = batch[0] if isinstance(batch, (tuple, list)) else batch
                batch_x = batch_x.to(self.device)
                emb, logit, _ = self.model(batch_x, return_all=True)
                reg = self.model.predict_regression(emb)
                embeddings.append(emb.cpu().numpy())
                logits.append(logit.cpu().numpy())
                reg_preds.append(reg.cpu().numpy())
        return np.vstack(embeddings), np.vstack(logits), np.vstack(reg_preds)

    @staticmethod
    def cluster_cells(embeddings: np.ndarray, n_clusters: int, seed: int) -> Tuple[np.ndarray, float, KMeans]:
        kmeans = KMeans(n_clusters=n_clusters, random_state=seed, n_init=10)
        labels = kmeans.fit_predict(embeddings)
        score = silhouette_score(embeddings, labels) if n_clusters > 1 else np.nan
        return labels, score, kmeans

    @staticmethod
    def summarise_clusters(
        labels: np.ndarray,
        probabilities: np.ndarray,
        low_threshold: float,
        high_threshold: float,
    ) -> pd.DataFrame:
        probs = np.asarray(probabilities, dtype=np.float32).reshape(-1)
        summary = []
        for cluster_id in np.unique(labels):
            mask = labels == cluster_id
            cluster_probs = probs[mask]
            mean_prob = cluster_probs.mean()
            if mean_prob >= high_threshold:
                cluster_type = "High"
            elif mean_prob <= low_threshold:
                cluster_type = "Low"
            else:
                cluster_type = "Intermediate"
            summary.append(
                {
                    "cluster_id": int(cluster_id),
                    "size": int(mask.sum()),
                    "mean_probability": float(mean_prob),
                    "std_probability": float(cluster_probs.std()),
                    "cluster_type": cluster_type,
                    "cluster_low_threshold": float(low_threshold),
                    "cluster_high_threshold": float(high_threshold),
                }
            )
        return pd.DataFrame(summary)


def attach_optional_features(
    bulk_train: np.ndarray,
    bulk_val: np.ndarray,
    sc_matrix: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    return bulk_train, bulk_val, sc_matrix


def refresh_hard_negatives_if_needed(
    epoch: int,
    model: RefinedContrastiveModel,
    dataset: OutcomeAwareContrastiveDataset,
    device: torch.device,
    config: PhenoBridgeConfig,
) -> None:
    if (
        config.hard_negative_enabled
        and config.hard_negative_refresh_every > 0
        and (epoch == 1 or epoch % config.hard_negative_refresh_every == 0)
    ):
        dataset.refresh_hard_negative_pool(
            model,
            device=device,
            pool_size=config.hard_negative_pool_size,
        )


def refresh_sc_pseudo_labels_if_needed(
    epoch: int,
    model: RefinedContrastiveModel,
    dataset: OutcomeAwareContrastiveDataset,
    device: torch.device,
    config: PhenoBridgeConfig,
) -> None:
    mode = str(config.contrastive_assignment_mode).lower()
    if mode not in {"anchor_pseudo", "soft_probability"}:
        return
    warmup = max(0, int(config.pseudo_label_warmup_epochs))
    if epoch <= warmup:
        return
    refresh_every = max(1, int(config.pseudo_label_refresh_every))
    if ((epoch - warmup - 1) % refresh_every) == 0:
        dataset.refresh_sc_probs(
            model=model,
            device=device,
            batch_size=2048,
            ema_alpha=float(config.pseudo_label_ema_alpha),
        )


def summarize_sc_probs(dataset: OutcomeAwareContrastiveDataset) -> Dict[str, float]:
    p = np.asarray(dataset.sc_probs, dtype=np.float32).reshape(-1)
    if p.size == 0:
        return {"mean": float("nan"), "std": float("nan"), "frac_ge_05": float("nan")}
    return {
        "mean": float(np.mean(p)),
        "std": float(np.std(p)),
        "frac_ge_05": float(np.mean(p >= 0.5)),
    }


def run_phenobridge(config: PhenoBridgeConfig) -> Dict[str, Any]:
    """Run the end-to-end PhenoBridge pipeline."""

    log("=== Initialising PhenoBridge ===")
    config.validate()
    config.ensure_directories()
    set_random_seed(config.random_seed)
    write_json(Path(config.results_dir) / "config_used.json", asdict(config))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"Using device: {device}")
    assignment_mode = str(config.contrastive_assignment_mode).lower()
    if assignment_mode == "random":
        log(
            "WARNING: contrastive_assignment_mode='random' uses legacy coin-flip assignment and may reduce stability. "
            "Use 'soft_probability' for manuscript-style runs."
        )

    bulk_df, targets, bulk_gene_names = load_bulk_dataframe(config)
    labels = targets["binary_labels"]
    regression_targets = targets["regression_targets"]
    split_labels = targets["split_labels"]
    gene_list = load_gene_list(config)

    if gene_list:
        gene_set = set(map(normalize_gene, gene_list))
    else:
        gene_set = set(map(normalize_gene, bulk_gene_names))

    bulk_gene_normalized = list(map(normalize_gene, bulk_gene_names))
    gene_mask = [g in gene_set for g in bulk_gene_normalized]
    filtered_genes = [gene for gene, keep in zip(bulk_gene_names, gene_mask) if keep]
    bulk_matrix = bulk_df[filtered_genes].values.astype(np.float32)

    var_mask = np.var(bulk_matrix, axis=0) > 1e-6
    bulk_matrix = bulk_matrix[:, var_mask]
    filtered_genes = [gene for gene, keep in zip(filtered_genes, var_mask) if keep]
    normalized_filtered = [normalize_gene(g) for g in filtered_genes]
    log(f"Bulk matrix after filtering: {bulk_matrix.shape[0]} samples, {bulk_matrix.shape[1]} genes")

    stratify_labels = split_labels if _can_stratify(split_labels) else None
    X_train, X_val, y_train, y_val, y_train_reg, y_val_reg = train_test_split(
        bulk_matrix,
        labels,
        regression_targets,
        test_size=config.val_split,
        random_state=config.random_seed,
        stratify=stratify_labels,
    )

    adata_subset, sc_matrix, final_gene_names = load_single_cell_subset(
        config.sc_h5ad, normalized_filtered, filtered_genes
    )
    train_df = pd.DataFrame(X_train, columns=filtered_genes)
    val_df = pd.DataFrame(X_val, columns=filtered_genes)

    available_gene_mask = [gene in final_gene_names for gene in filtered_genes]
    available_genes = [gene for gene, keep in zip(filtered_genes, available_gene_mask) if keep]
    if not available_genes:
        raise ValueError("No genes remain after aligning with the H5AD file.")

    X_train_aligned = train_df[available_genes].to_numpy(dtype=np.float32)
    X_val_aligned = val_df[available_genes].to_numpy(dtype=np.float32)
    scaler = StandardScaler()
    X_train_final = scaler.fit_transform(X_train_aligned)
    X_val_final = scaler.transform(X_val_aligned)

    sc_matrix_df = pd.DataFrame(sc_matrix, columns=final_gene_names)
    sc_matrix_df = sc_matrix_df[available_genes]
    sc_scaled = scaler.transform(sc_matrix_df.to_numpy(dtype=np.float32))
    X_train_final, X_val_final, sc_scaled = attach_optional_features(X_train_final, X_val_final, sc_scaled)

    sc_for_contrast = sc_scaled
    contrastive_train_idx = np.arange(sc_scaled.shape[0], dtype=np.int64)
    if (
        config.contrastive_sc_max_cells is not None
        and int(config.contrastive_sc_max_cells) > 0
        and sc_scaled.shape[0] > int(config.contrastive_sc_max_cells)
    ):
        contrastive_train_idx = np.random.choice(
            sc_scaled.shape[0],
            size=int(config.contrastive_sc_max_cells),
            replace=False,
        ).astype(np.int64)
        sc_for_contrast = sc_scaled[contrastive_train_idx]
        log(
            f"Contrastive target subsampling enabled: using {sc_for_contrast.shape[0]} / {sc_scaled.shape[0]} observations."
        )

    corr = compute_correlation_matrix(
        X_train_final,
        config.chunk_size,
        config.similarity_threshold,
        clip_value=config.corr_clip_value,
    )
    if config.use_spatial_graph_fusion:
        spatial_corr = compute_spatial_gene_correlation(
            adata_subset,
            sample_cells=config.spatial_sample_cells,
            k_neighbors=config.spatial_neighbors,
            threshold=config.similarity_threshold,
            clip_value=config.corr_clip_value,
        )
        if spatial_corr is not None and spatial_corr.shape == corr.shape:
            alpha = float(np.clip(config.spatial_graph_weight, 0.0, 1.0))
            corr = (1.0 - alpha) * corr + alpha * spatial_corr
            log(f"Spatial graph fusion enabled (alpha={alpha:.2f})")
        else:
            log("Spatial graph fusion requested but spatial coordinates were unavailable; using gene graph only.")
    adj = to_normalised_adjacency(corr)
    adj_tensor = torch.as_tensor(adj, dtype=torch.float32)

    train_dataset = BulkClassificationDataset(X_train_final, y_train, y_train_reg)
    val_dataset = BulkClassificationDataset(X_val_final, y_val, y_val_reg)
    contrast_dataset = OutcomeAwareContrastiveDataset(
        sc_for_contrast,
        X_train_final,
        y_train.astype(int),
        config.num_negatives,
        hard_negative_enabled=config.hard_negative_enabled,
        hard_negative_probability_weight=config.hard_negative_probability_weight,
        assignment_mode=assignment_mode,
        pseudo_label_threshold=config.pseudo_label_threshold,
        pseudo_label_min_confidence=config.pseudo_label_min_confidence,
        pseudo_label_max_confidence=config.pseudo_label_max_confidence,
        pseudo_label_init=0.5,
    )

    if config.use_stratified_sampling:
        cls_counts = np.bincount(y_train.astype(int))
        cls_counts = np.maximum(cls_counts, 1)
        sample_weights = np.asarray([1.0 / cls_counts[int(y)] for y in y_train], dtype=np.float32)
        sampler = WeightedRandomSampler(
            torch.as_tensor(sample_weights, dtype=torch.float32),
            num_samples=len(sample_weights),
            replacement=True,
        )
        train_loader = DataLoader(train_dataset, batch_size=config.batch_size, sampler=sampler)
    else:
        train_loader = DataLoader(train_dataset, batch_size=config.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=config.batch_size, shuffle=False)
    contrast_loader = DataLoader(contrast_dataset, batch_size=config.batch_size, shuffle=True)

    gene_weights = compute_gene_weights(config, available_genes)
    model = RefinedContrastiveModel(
        input_dim=X_train_final.shape[1],
        adj_matrix=adj_tensor,
        hidden_dim=config.hidden_dim,
        latent_dim=config.latent_dim,
        gcn_dim=config.gcn_dim,
        dropout=config.dropout,
        feature_weights=gene_weights,
        projection_l2_norm=config.projection_l2_norm,
        enable_regression_head=str(config.task_type).lower() in {"continuous", "multitask"},
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    log(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    best_model_path = os.path.join(config.results_dir, "best_model.pt")
    best_val_loss = float("inf")
    patience_counter = 0
    train_history: List[float] = []
    train_reg_history: List[float] = []
    val_history: List[float] = []
    val_reg_history: List[float] = []
    val_auc_history: List[float] = []
    val_pr_history: List[float] = []
    val_spearman_history: List[float] = []
    best_threshold = 0.5
    if config.spatial_smooth_weight > 0:
        log("spatial_smooth_weight is defined in config but not currently used in the loss.")

    for epoch in range(1, config.num_epochs + 1):
        refresh_sc_pseudo_labels_if_needed(epoch, model, contrast_dataset, device, config)
        refresh_hard_negatives_if_needed(epoch, model, contrast_dataset, device, config)
        sup_loss, reg_loss_value, contrast_loss = train_epoch(
            model,
            train_loader,
            contrast_loader,
            optimizer,
            device,
            config,
        )
        val_loss, val_probs, val_labels, val_stats = evaluate_model(model, val_loader, device, config)
        if config.threshold_search_enabled and str(config.task_type).lower() in {"binary", "multitask"}:
            best_threshold, best_thr_stats = search_optimal_threshold(
                val_labels.astype(int),
                val_probs,
                grid=config.threshold_grid,
                metric=config.threshold_metric,
            )
        else:
            best_thr_stats = _binary_metrics(val_labels.astype(int), val_probs, 0.5)
        train_history.append(sup_loss)
        train_reg_history.append(reg_loss_value)
        val_history.append(val_loss)
        val_reg_history.append(val_stats.get("reg_loss", float("nan")))
        val_auc_history.append(val_stats.get("auc", float("nan")))
        val_pr_history.append(val_stats.get("pr_auc", float("nan")))
        val_spearman_history.append(val_stats.get("reg_spearman", float("nan")))

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            torch.save(model.state_dict(), best_model_path)
        else:
            patience_counter += 1

        if epoch % 5 == 0 or epoch == 1:
            sc_prob_stats = summarize_sc_probs(contrast_dataset)
            log(
                f"Epoch {epoch}/{config.num_epochs} - "
                f"train_sup={sup_loss:.4f}, train_reg={reg_loss_value:.4f}, contrast={contrast_loss:.4f}, val={val_loss:.4f}, "
                f"auc={val_stats.get('auc', float('nan')):.4f}, pr_auc={val_stats.get('pr_auc', float('nan')):.4f}, "
                f"reg_spearman={val_stats.get('reg_spearman', float('nan')):.4f}, best={best_val_loss:.4f}, "
                f"thr={best_threshold:.2f}, f1={best_thr_stats.get('f1', float('nan')):.4f}, "
                f"sc_prob_mean={sc_prob_stats['mean']:.4f}, sc_prob_std={sc_prob_stats['std']:.4f}, "
                f"sc_prob_frac_ge_05={sc_prob_stats['frac_ge_05']:.4f}"
            )

        if config.early_stopping and patience_counter >= config.patience:
            log("Early stopping triggered")
            break

    model.load_state_dict(torch.load(best_model_path, map_location=device))

    sc_loader = DataLoader(torch.as_tensor(sc_scaled, dtype=torch.float32), batch_size=1024)
    analyzer = ClusterAnalyzer(model, device)
    embeddings, logits, reg_pred = analyzer.get_embeddings_with_regression(sc_loader)
    labels_sc, silhouette, _ = ClusterAnalyzer.cluster_cells(
        embeddings,
        n_clusters=config.embedding_clusters,
        seed=config.random_seed,
    )

    task_type = str(config.task_type).lower()
    predicted_prob = (
        1.0 / (1.0 + np.exp(-logits.flatten()))
        if task_type in {"binary", "multitask"}
        else _normalise_to_unit_interval_np(reg_pred.flatten())
    )
    thresholds = derive_probability_thresholds(
        predicted_prob,
        config=config,
        val_best_threshold=best_threshold,
    )
    pred_threshold = thresholds["prediction_threshold"]
    cluster_low = thresholds["cluster_low_threshold"]
    cluster_high = thresholds["cluster_high_threshold"]
    cluster_summary = ClusterAnalyzer.summarise_clusters(
        labels_sc,
        predicted_prob,
        low_threshold=cluster_low,
        high_threshold=cluster_high,
    )

    log(
        f"Clustering silhouette score: {silhouette:.3f} | "
        f"threshold_method={thresholds['method']} cluster_method={thresholds['cluster_method']} "
        f"pred_thr={pred_threshold:.3f} cluster_low={cluster_low:.3f} cluster_high={cluster_high:.3f}"
    )

    result_df = pd.DataFrame(
        {
            "cell_id": adata_subset.obs_names.astype(str),
            "predicted_probability": predicted_prob,
            "predicted_score": reg_pred.flatten(),
            "cluster_label": labels_sc,
        }
    )
    result_df["predicted_class"] = (result_df["predicted_probability"].values >= pred_threshold).astype(int)
    result_df["calibrated_threshold"] = pred_threshold
    result_df["threshold_method"] = thresholds["method"]
    result_df["cluster_threshold_method"] = thresholds["cluster_method"]
    result_df["cluster_low_threshold"] = cluster_low
    result_df["cluster_high_threshold"] = cluster_high
    result_df["task_type"] = task_type
    cluster_map = dict(zip(cluster_summary["cluster_id"], cluster_summary["cluster_type"]))
    result_df["cluster_type"] = result_df["cluster_label"].map(cluster_map)

    adata_out = adata_subset.copy()
    adata_out.obs["predicted_probability"] = result_df["predicted_probability"].values
    adata_out.obs["predicted_score"] = result_df["predicted_score"].values
    adata_out.obs["cluster_label"] = labels_sc
    adata_out.obs["cluster_type"] = result_df["cluster_type"].values
    adata_out.obs["predicted_class"] = result_df["predicted_class"].values
    adata_out.obsm["X_phenobridge"] = embeddings
    adata_out.var["phenobridge_bulk_gene"] = np.asarray(available_genes, dtype=str)
    adata_out.uns["phenobridge"] = {
        "task_type": task_type,
        "prediction_threshold": float(pred_threshold),
        "cluster_low_threshold": float(cluster_low),
        "cluster_high_threshold": float(cluster_high),
        "threshold_method": thresholds["method"],
        "cluster_threshold_method": thresholds["cluster_method"],
    }

    knn_summary = None
    if config.knn_clusters and config.knn_neighbors:
        try:
            refinement = refine_probabilities_with_knn(
                adata_out,
                probability_key="predicted_probability",
                embedding_key="X_phenobridge",
                k_neighbors=config.knn_neighbors,
                n_clusters=config.knn_clusters,
                random_state=config.random_seed,
            )
            result_df["knn_smoothed_probability"] = adata_out.obs["knn_smoothed_probability"].values
            result_df["knn_risk_category"] = adata_out.obs["knn_risk_category"].astype(str).values
            result_df["knn_risk_cluster"] = adata_out.obs["knn_risk_cluster"].astype(int).values
            knn_summary = refinement["summary"]
        except Exception as exc:
            log(f"Warning: k-NN refinement failed: {exc}")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = os.path.join(config.results_dir, f"phenobridge_results_{timestamp}.csv")
    summary_path = os.path.join(config.results_dir, f"cluster_summary_{timestamp}.csv")
    h5ad_path = os.path.join(config.results_dir, f"phenobridge_results_{timestamp}.h5ad")
    contrastive_cells_path = os.path.join(config.results_dir, f"contrastive_train_cells_{timestamp}.tsv")
    selected_genes_path = os.path.join(config.results_dir, f"selected_genes_{timestamp}.tsv")
    history_path = os.path.join(config.results_dir, f"training_history_{timestamp}.csv")
    run_summary_path = os.path.join(config.results_dir, f"run_summary_{timestamp}.json")
    knn_summary_path = None

    result_df.to_csv(csv_path, index=False)
    cluster_summary.to_csv(summary_path, index=False)
    if knn_summary is not None:
        knn_summary_path = os.path.join(config.results_dir, f"knn_refined_summary_{timestamp}.csv")
        knn_summary.to_csv(knn_summary_path, index=False)

    pd.DataFrame(
        {
            "cell_id": adata_subset.obs_names.to_numpy()[contrastive_train_idx],
            "sc_index": contrastive_train_idx.astype(np.int64),
        }
    ).to_csv(contrastive_cells_path, sep="\t", index=False)

    pd.DataFrame(
        {
            "bulk_gene": available_genes,
            "sc_var_name": adata_subset.var_names.astype(str).tolist(),
            "feature_weight": gene_weights.tolist(),
        }
    ).to_csv(selected_genes_path, sep="\t", index=False)

    history_df = pd.DataFrame(
        {
            "epoch": np.arange(1, len(train_history) + 1, dtype=int),
            "train_supervised_loss": train_history,
            "train_regression_loss": train_reg_history,
            "val_loss": val_history,
            "val_regression_loss": val_reg_history,
            "val_auc": val_auc_history,
            "val_pr_auc": val_pr_history,
            "val_regression_spearman": val_spearman_history,
        }
    )
    history_df.to_csv(history_path, index=False)
    adata_out.write(h5ad_path)

    calibration = {
        "task_type": task_type,
        "validation_best_threshold": best_threshold,
        "prediction_threshold": pred_threshold,
        "threshold_method": thresholds["method"],
        "cluster_threshold_method": thresholds["cluster_method"],
        "cluster_low_threshold": cluster_low,
        "cluster_high_threshold": cluster_high,
        "metric": config.threshold_metric,
        "contrastive_n_cells": int(len(contrastive_train_idx)),
        "contrastive_all_cells": int(sc_scaled.shape[0]),
    }

    files = {
        "best_model_pt": best_model_path,
        "results_csv": csv_path,
        "cluster_stats_csv": summary_path,
        "results_h5ad": h5ad_path,
        "knn_summary_csv": knn_summary_path,
        "contrastive_train_cells_tsv": contrastive_cells_path,
        "selected_genes_tsv": selected_genes_path,
        "training_history_csv": history_path,
        "run_summary_json": run_summary_path,
        "config_used_json": str(Path(config.results_dir) / "config_used.json"),
    }
    write_json(
        run_summary_path,
        {
            "silhouette": silhouette,
            "calibration": calibration,
            "files": files,
            "config": asdict(config),
        },
    )

    log("=== PhenoBridge complete ===")
    return {
        "model": model,
        "embeddings": embeddings,
        "logits": logits,
        "regression": reg_pred,
        "results": result_df,
        "cluster_summary": cluster_summary,
        "knn_summary": knn_summary,
        "history": {
            "train_cls": train_history,
            "train_reg": train_reg_history,
            "val_cls": val_history,
            "val_reg": val_reg_history,
            "val_auc": val_auc_history,
            "val_pr_auc": val_pr_history,
            "val_reg_spearman": val_spearman_history,
        },
        "calibration": calibration,
        "files": files,
        "silhouette": silhouette,
    }


def run_contrastive_pipeline(config: PhenoBridgeConfig) -> Dict[str, Any]:
    """Compatibility alias for older internal scripts."""
    return run_phenobridge(config)


__all__ = [
    "BulkClassificationDataset",
    "ContrastiveConfig",
    "ClusterAnalyzer",
    "OutcomeAwareContrastiveDataset",
    "PhenoBridgeConfig",
    "PhenoBridgeModel",
    "RefinedContrastiveModel",
    "derive_probability_thresholds",
    "fit_gmm_probability_thresholds",
    "load_bulk_dataframe",
    "load_gene_list",
    "normalize_gene",
    "read_delimited_table",
    "run_contrastive_pipeline",
    "run_phenobridge",
]
