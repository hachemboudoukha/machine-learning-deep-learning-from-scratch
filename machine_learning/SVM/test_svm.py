"""Test module for Support Vector Machine"""

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn import datasets
from sklearn.metrics import accuracy_score
from svm_model import SVM, KernelSVM


def test_svm():
    """Test SVM on synthetic classification dataset"""
    X, y = datasets.make_classification(
        n_samples=100, n_features=2, n_classes=2, random_state=42
    )
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = SVM(learning_rate=0.001, lambda_param=0.01, n_iters=1000)
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)

    print(f"SVM Test Accuracy: {accuracy:.4f}")
    assert accuracy > 0.5, "Accuracy should be above 0.5"
    print("✓ SVM test passed!")


def test_kernel_svm():
    """Test Kernel SVM on synthetic classification dataset"""
    X, y = datasets.make_classification(
        n_samples=100, n_features=2, n_classes=2, random_state=42
    )
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = KernelSVM(learning_rate=0.001, lambda_param=0.01, n_iters=1000)
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)

    print(f"Kernel SVM Test Accuracy: {accuracy:.4f}")
    assert accuracy > 0.5, "Accuracy should be above 0.5"
    print("✓ Kernel SVM test passed!")


if __name__ == "__main__":
    test_svm()
    test_kernel_svm()
