"""Test module for Linear Regression"""

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn import datasets
from sklearn.metrics import mean_squared_error
from linear_regression import my_LinearRegression


def test_linear_regression():
    """Test Linear Regression on synthetic data"""
    X, y = datasets.make_regression(
        n_samples=100, n_features=1, noise=20, random_state=4
    )
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=1234
    )

    model = my_LinearRegression(lr=0.02)
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    mse = mean_squared_error(y_test, predictions)

    print(f"Linear Regression Test MSE: {mse:.4f}")
    assert mse < 1000, "MSE should be reasonable"
    print("✓ Linear Regression test passed!")


if __name__ == "__main__":
    test_linear_regression()
