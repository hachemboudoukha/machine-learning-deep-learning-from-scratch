import numpy as np


class SimpleRNN:
    """Vanilla (Elman) recurrent network for sequence-to-one regression.

    For each time step t:
        h_t = tanh(x_t @ W_xh + h_{t-1} @ W_hh + b_h)
    The prediction is a linear readout of the last hidden state:
        y = h_T @ W_hy + b_y
    Training uses the mean squared error and backpropagation through time (BPTT).
    """

    def __init__(self, input_size, hidden_size, output_size, lr=0.01, clip=5.0, seed=0):
        rng = np.random.default_rng(seed)
        self.hidden_size = hidden_size
        self.lr = lr
        self.clip = clip
        self.W_xh = rng.normal(0, np.sqrt(1.0 / input_size), (input_size, hidden_size))
        self.W_hh = rng.normal(0, np.sqrt(1.0 / hidden_size), (hidden_size, hidden_size))
        self.b_h = np.zeros(hidden_size)
        self.W_hy = rng.normal(0, np.sqrt(1.0 / hidden_size), (hidden_size, output_size))
        self.b_y = np.zeros(output_size)

    def forward(self, X):
        """X has shape (batch, time, input_size). Returns (y_pred, cache)."""
        n_samples, n_steps, _ = X.shape
        hs = [np.zeros((n_samples, self.hidden_size))]  # h_0 = 0
        for t in range(n_steps):
            h_prev = hs[-1]
            h = np.tanh(X[:, t, :] @ self.W_xh + h_prev @ self.W_hh + self.b_h)
            hs.append(h)
        y_pred = hs[-1] @ self.W_hy + self.b_y
        return y_pred, (X, hs)

    def backward(self, dy, cache):
        """Backpropagation through time. dy = dLoss/dy_pred, shape (batch, output_size)."""
        X, hs = cache
        n_steps = X.shape[1]

        grads = {
            "W_xh": np.zeros_like(self.W_xh),
            "W_hh": np.zeros_like(self.W_hh),
            "b_h": np.zeros_like(self.b_h),
            "W_hy": hs[-1].T @ dy,
            "b_y": dy.sum(axis=0),
        }

        dh = dy @ self.W_hy.T
        for t in reversed(range(n_steps)):
            h = hs[t + 1]
            h_prev = hs[t]
            dz = dh * (1.0 - h ** 2)  # derivative of tanh
            grads["W_xh"] += X[:, t, :].T @ dz
            grads["W_hh"] += h_prev.T @ dz
            grads["b_h"] += dz.sum(axis=0)
            dh = dz @ self.W_hh.T

        return grads

    def _clip(self, grads):
        if self.clip is None:
            return grads
        for name, g in grads.items():
            np.clip(g, -self.clip, self.clip, out=g)
        return grads

    def loss(self, X, y):
        """Mean squared error, 0.5 * sum of squared errors averaged over samples."""
        y_pred, _ = self.forward(X)
        return 0.5 * np.sum((y_pred - y) ** 2) / X.shape[0]

    def fit(self, X, y, epochs=100, verbose=False):
        """Full-batch gradient descent. Returns the loss history."""
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).reshape(X.shape[0], -1)
        history = []
        for epoch in range(epochs):
            y_pred, cache = self.forward(X)
            loss = 0.5 * np.sum((y_pred - y) ** 2) / X.shape[0]
            dy = (y_pred - y) / X.shape[0]
            grads = self._clip(self.backward(dy, cache))
            self.W_xh -= self.lr * grads["W_xh"]
            self.W_hh -= self.lr * grads["W_hh"]
            self.b_h -= self.lr * grads["b_h"]
            self.W_hy -= self.lr * grads["W_hy"]
            self.b_y -= self.lr * grads["b_y"]
            history.append(loss)
            if verbose and (epoch + 1) % max(1, epochs // 10) == 0:
                print(f"epoch {epoch + 1}/{epochs}  loss {loss:.6f}")
        return history

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        y_pred, _ = self.forward(X)
        return y_pred
