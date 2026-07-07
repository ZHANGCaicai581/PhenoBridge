"""Post-processing utilities for PhenoBridge outputs."""

from __future__ import annotations

from typing import Any, Dict

import numpy as np
import pandas as pd
from anndata import AnnData
from sklearn.cluster import KMeans
from sklearn.neighbors import NearestNeighbors


def _category_names(n_clusters: int) -> list[str]:
    if n_clusters == 3:
        return ["Low", "Intermediate", "High"]
    return [f"Group_{idx + 1}" for idx in range(n_clusters)]


def _label_from_smoothed_scores(
    smoothed_scores: np.ndarray,
    n_clusters: int,
    random_state: int,
) -> tuple[np.ndarray, dict[int, str], np.ndarray]:
    values = np.asarray(smoothed_scores, dtype=np.float32).reshape(-1, 1)
    n_obs = values.shape[0]
    n_clusters = int(max(2, min(n_clusters, n_obs)))

    if n_obs < n_clusters:
        labels = np.zeros(n_obs, dtype=int)
        centers = np.asarray([values.mean()], dtype=np.float32)
        return labels, {0: "Intermediate"}, centers

    kmeans = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
    labels = kmeans.fit_predict(values)
    centers = kmeans.cluster_centers_.flatten()
    order = np.argsort(centers)
    ordered_names = _category_names(n_clusters)
    label_map = {int(cluster_id): ordered_names[rank] for rank, cluster_id in enumerate(order)}
    return labels.astype(int), label_map, centers


def refine_probabilities_with_knn(
    adata: AnnData,
    probability_key: str = "predicted_probability",
    embedding_key: str = "X_embedding",
    k_neighbors: int = 30,
    n_clusters: int = 3,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Smooth probabilities in embedding space and derive ordered risk labels.

    Parameters
    ----------
    adata:
        AnnData object containing an observation-level probability column and an
        embedding in ``obsm``.
    probability_key:
        Observation column containing the raw PhenoBridge probability.
    embedding_key:
        Key in ``adata.obsm`` containing the latent embedding used for k-NN.
    k_neighbors:
        Number of neighbours used for smoothing.
    n_clusters:
        Number of ordered risk groups inferred from the smoothed scores.
    random_state:
        Seed for the optional k-means grouping step.
    """

    if probability_key not in adata.obs.columns:
        raise KeyError(f"'{probability_key}' not found in adata.obs")
    if embedding_key not in adata.obsm:
        raise KeyError(f"'{embedding_key}' not found in adata.obsm")

    probabilities = np.asarray(adata.obs[probability_key].values, dtype=np.float32).reshape(-1)
    embedding = np.asarray(adata.obsm[embedding_key], dtype=np.float32)
    if embedding.ndim != 2:
        raise ValueError(f"Expected a 2D embedding in adata.obsm['{embedding_key}'].")
    if len(probabilities) != embedding.shape[0]:
        raise ValueError("Probability vector and embedding have different numbers of observations.")

    n_obs = embedding.shape[0]
    if n_obs == 0:
        raise ValueError("AnnData object has no observations.")

    k_use = int(max(1, min(k_neighbors, n_obs)))
    nn = NearestNeighbors(n_neighbors=k_use, metric="euclidean")
    nn.fit(embedding)
    neighbor_idx = nn.kneighbors(return_distance=False)

    smoothed = np.asarray(
        [probabilities[idx].mean(dtype=np.float64) for idx in neighbor_idx],
        dtype=np.float32,
    )
    adata.obs["knn_smoothed_probability"] = smoothed

    raw_labels, label_map, centers = _label_from_smoothed_scores(
        smoothed_scores=smoothed,
        n_clusters=n_clusters,
        random_state=random_state,
    )
    categories = pd.Categorical(
        [label_map[int(label)] for label in raw_labels],
        categories=_category_names(len(set(label_map.values()))),
        ordered=True,
    )
    adata.obs["knn_risk_category"] = categories
    adata.obs["knn_risk_cluster"] = raw_labels.astype(int)

    summary_rows = []
    for cluster_id, category in sorted(label_map.items(), key=lambda item: item[1]):
        mask = raw_labels == int(cluster_id)
        cluster_scores = smoothed[mask]
        summary_rows.append(
            {
                "risk_cluster": int(cluster_id),
                "risk_category": category,
                "n_obs": int(mask.sum()),
                "fraction_obs": float(mask.mean()),
                "cluster_center": float(centers[int(cluster_id)]),
                "mean_smoothed_probability": float(cluster_scores.mean()) if cluster_scores.size else float("nan"),
                "min_smoothed_probability": float(cluster_scores.min()) if cluster_scores.size else float("nan"),
                "max_smoothed_probability": float(cluster_scores.max()) if cluster_scores.size else float("nan"),
            }
        )

    return {
        "smoothed_probability": smoothed,
        "cluster_labels": raw_labels.astype(int),
        "summary": pd.DataFrame(summary_rows),
    }


__all__ = ["refine_probabilities_with_knn"]
