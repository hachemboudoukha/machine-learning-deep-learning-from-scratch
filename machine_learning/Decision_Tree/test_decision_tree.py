"""Test module for Decision Tree"""

import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from decision_tree import DecisionTree


def test_decision_tree():
    """Test Decision Tree on breast cancer dataset"""
    data = load_breast_cancer()
    X, y = data.data, data.target
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=1234
    )

    model = DecisionTree()
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    accuracy = np.sum(predictions == y_test) / len(y_test)

    print(f"Decision Tree Test Accuracy: {accuracy:.4f}")
    assert accuracy > 0.7, "Accuracy should be above 0.7"
    print("✓ Decision Tree test passed!")


if __name__ == "__main__":
    test_decision_tree()
