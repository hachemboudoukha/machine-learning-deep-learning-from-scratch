"""Test module for K-Nearest Neighbors"""

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn import datasets
from sklearn.metrics import accuracy_score
from knn_model import KNN


def test_knn_classification():
    """Test KNN classification on iris dataset"""
    iris = datasets.load_iris()
    X, y = iris.data, iris.target
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = KNN(k=3)
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)

    print(f"KNN Test Accuracy: {accuracy:.4f}")
    assert accuracy > 0.8, "Accuracy should be above 0.8"
    print("✓ KNN test passed!")


if __name__ == "__main__":
    test_knn_classification()
