import numpy as np
from anndata import AnnData

from phenobridge.postprocessing import refine_probabilities_with_knn


def test_knn_refinement_adds_expected_columns():
    adata = AnnData(X=np.zeros((6, 3), dtype=np.float32))
    adata.obs["predicted_probability"] = np.array([0.05, 0.1, 0.15, 0.8, 0.85, 0.9], dtype=np.float32)
    adata.obsm["X_embedding"] = np.array(
        [
            [0.0, 0.0],
            [0.1, 0.0],
            [0.2, 0.0],
            [1.0, 1.0],
            [1.1, 1.0],
            [1.2, 1.0],
        ],
        dtype=np.float32,
    )

    result = refine_probabilities_with_knn(
        adata,
        probability_key="predicted_probability",
        embedding_key="X_embedding",
        k_neighbors=2,
        n_clusters=3,
        random_state=42,
    )

    assert "knn_smoothed_probability" in adata.obs.columns
    assert "knn_risk_category" in adata.obs.columns
    assert "summary" in result
    assert not result["summary"].empty
