import numpy as np


class Perceptron:
    """Rosenblatt's perceptron for binary classification.

    The model computes a linear score ``w · x + b`` and predicts the class
    with the sign of that score. Whenever a sample is misclassified, the
    weights are moved towards (or away from) that sample.

    Labels can be any two distinct values; they are mapped internally to
    -1 / +1 and mapped back in ``predict``.
    """

    def __init__(self, lr=0.01, n_iters=1000):
        self.lr = lr
        self.n_iters = n_iters
        self.weights = None
        self.bias = None
        self.classes_ = None

    def _encode(self, y):
        """Map the two original labels to -1 / +1."""
        return np.where(y == self.classes_[1], 1, -1)

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)

        self.classes_ = np.unique(y)
        if len(self.classes_) != 2:
            raise ValueError(
                f"Perceptron is a binary classifier, got {len(self.classes_)} classes"
            )
        y_ = self._encode(y)

        n_samples, n_features = X.shape
        self.weights = np.zeros(n_features)
        self.bias = 0.0

        for _ in range(self.n_iters):
            errors = 0
            for x_i, target in zip(X, y_):
                if target * (np.dot(x_i, self.weights) + self.bias) <= 0:
                    self.weights += self.lr * target * x_i
                    self.bias += self.lr * target
                    errors += 1
            # Converged: every training sample is correctly classified.
            if errors == 0:
                break
        return self

    def decision_function(self, X):
        """Signed distance-like score ``w · x + b`` for each sample."""
        X = np.asarray(X, dtype=float)
        return np.dot(X, self.weights) + self.bias

    def predict(self, X):
        scores = self.decision_function(X)
        indices = np.where(scores >= 0, 1, 0)
        return self.classes_[indices]
