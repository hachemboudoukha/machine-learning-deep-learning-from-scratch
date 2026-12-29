"""Test module for K-Means Clustering"""

import numpy as np
from sklearn.datasets import make_blobs
from sklearn.metrics import silhouette_score
from k_means_model import KMeans


def test_kmeans():
    """Test K-Means clustering on synthetic data"""
    X, _ = make_blobs(
        n_samples=300, n_features=2, centers=3, cluster_std=0.5, random_state=42
    )

    model = KMeans(k=3, max_iters=100)
    model.fit(X)
    predictions = model.predict(X)
    score = model.score(X)

    print(f"K-Means Test Silhouette Score: {score:.4f}")
    assert score > 0.0, "Silhouette score should be positive"
    print("✓ K-Means test passed!")


if __name__ == "__main__":
    test_kmeans()
