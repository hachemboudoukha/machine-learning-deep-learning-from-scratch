"""Test module for the Perceptron"""

import numpy as np
from sklearn.datasets import load_breast_cancer, make_blobs
from sklearn.model_selection import train_test_split
from machine_learning.Perceptron.perceptron_model import Perceptron


def test_perceptron_linearly_separable():
    """A linearly separable problem should be solved exactly"""
    X, y = make_blobs(n_samples=200, centers=2, random_state=1234)
    model = Perceptron(lr=0.1, n_iters=100)
    model.fit(X, y)
    predictions = model.predict(X)
    accuracy = np.sum(predictions == y) / len(y)

    print(f"Perceptron Separable Accuracy: {accuracy:.4f}")
    assert accuracy == 1.0, "Perceptron should perfectly separate linearly separable data"
    print("✓ Perceptron separable test passed!")


def test_perceptron_breast_cancer():
    """Test Perceptron on breast cancer dataset"""
    data = load_breast_cancer()
    X, y = data.data, data.target
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=1234
    )

    model = Perceptron(lr=0.01, n_iters=1000)
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    accuracy = np.sum(predictions == y_test) / len(y_test)

    print(f"Perceptron Test Accuracy: {accuracy:.4f}")
    assert accuracy > 0.85, "Accuracy should be above 0.85"
    print("✓ Perceptron breast cancer test passed!")


def test_perceptron_arbitrary_labels():
    """Labels other than 0/1 should be returned unchanged"""
    X, y = make_blobs(n_samples=100, centers=2, random_state=1)
    y_named = np.where(y == 0, "neg", "pos")
    model = Perceptron(lr=0.1, n_iters=100).fit(X, y_named)
    predictions = model.predict(X)

    assert set(np.unique(predictions)) <= {"neg", "pos"}
    assert np.mean(predictions == y_named) == 1.0
    print("✓ Perceptron arbitrary labels test passed!")


if __name__ == "__main__":
    test_perceptron_linearly_separable()
    test_perceptron_breast_cancer()
    test_perceptron_arbitrary_labels()
