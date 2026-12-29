"""Test module for Naive Bayes"""

import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from naive_bayes_model import GaussianNaiveBayes


def test_gaussian_naive_bayes():
    """Test Gaussian Naive Bayes on iris dataset"""
    iris = load_iris()
    X, y = iris.data, iris.target
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = GaussianNaiveBayes()
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)

    print(f"Gaussian Naive Bayes Test Accuracy: {accuracy:.4f}")
    assert accuracy > 0.8, "Accuracy should be above 0.8"
    print("✓ Gaussian Naive Bayes test passed!")


if __name__ == "__main__":
    test_gaussian_naive_bayes()
