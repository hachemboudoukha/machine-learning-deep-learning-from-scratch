import numpy as np

from deep_learning.backprop import backpropagate, sgd_step
from deep_learning.Neural_Network.layers import Dense, Tanh


def _dense(weights, bias):
    """A Dense layer that uses existing parameters (all time steps share them)."""
    layer = Dense(weights.shape[1])
    layer.weights, layer.bias = weights, bias
    return layer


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
        # One Dense layer on [x_t, h_{t-1}] is the same as x_t @ W_xh + h_{t-1} @ W_hh
        W = np.vstack([self.W_xh, self.W_hh])
        h = np.zeros((n_samples, self.hidden_size))  # h_0 = 0
        cells = []  # one small network per time step
        for t in range(n_steps):
            cell = [_dense(W, self.b_h), Tanh()]
            h = np.concatenate([X[:, t, :], h], axis=1)
            for layer in cell:
                h = layer.forward(h)
            cells.append(cell)
        readout = _dense(self.W_hy, self.b_y)
        return readout.forward(h), (cells, readout)

    def backward(self, dy, cache):
        """Backpropagation through time: backpropagate one cell per step, last first.

        dy = dLoss/dy_pred, shape (batch, output_size).
        """
        cells, readout = cache
        n_inputs = self.W_xh.shape[0]
        dW = np.zeros((n_inputs + self.hidden_size, self.hidden_size))
        db = np.zeros(self.hidden_size)

        dh = backpropagate([readout], dy)
        for cell in reversed(cells):
            d_input = backpropagate(cell, dh)
            dense = cell[0]
            dW += dense.grads["weights"]  # shared weights: add up over time
            db += dense.grads["bias"].ravel()
            dh = d_input[:, n_inputs:]  # the part that belongs to h_{t-1}

        return {
            "W_xh": dW[:n_inputs],
            "W_hh": dW[n_inputs:],
            "b_h": db,
            "W_hy": readout.grads["weights"],
            "b_y": readout.grads["bias"].ravel(),
        }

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
            self.grads = self._clip(self.backward(dy, cache))
            sgd_step([self], self.lr)
            history.append(loss)
            if verbose and (epoch + 1) % max(1, epochs // 10) == 0:
                print(f"epoch {epoch + 1}/{epochs}  loss {loss:.6f}")
        return history

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        y_pred, _ = self.forward(X)
        return y_pred
