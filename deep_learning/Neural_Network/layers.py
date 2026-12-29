"""Layers with a forward and a backward pass.

``forward(x)`` computes the output and remembers what the backward pass needs.
``backward(grad)`` receives dLoss/d(output) and returns dLoss/d(input) (the
chain rule). Layers with parameters also store dLoss/d(parameter) in ``grads``.

The last axis is the feature axis, so every layer works on (batch, features)
as well as (batch, time, features).
"""

import numpy as np


class Dense:
    """Fully connected layer: y = x @ W + b"""

    def __init__(self, units):
        self.units = units
        self.weights = None
        self.bias = None
        self.grads = {}

    def initialize(self, input_shape):
        """``input_shape`` is the shape of one sample, without the batch axis."""
        self.weights = np.random.randn(input_shape[-1], self.units) * np.sqrt(2.0 / input_shape[-1])
        self.bias = np.zeros((1, self.units))
        self.output_shape = (*input_shape[:-1], self.units)

    def forward(self, x):
        if self.weights is None:
            self.initialize(x.shape[1:])
        self.x = x
        return np.dot(x, self.weights) + self.bias

    def backward(self, grad):
        # W and b are shared by all leading axes, so merge them to sum the gradients
        x = self.x.reshape(-1, self.x.shape[-1])
        g = grad.reshape(-1, grad.shape[-1])
        self.grads = {"weights": x.T @ g, "bias": g.sum(axis=0, keepdims=True)}
        return grad @ self.weights.T


class ReLU:
    def forward(self, x):
        self.mask = x > 0
        return np.maximum(0, x)

    def backward(self, grad):
        # The slope is 1 where the input was positive, 0 elsewhere
        return grad * self.mask


class Sigmoid:
    def forward(self, x):
        self.out = 1 / (1 + np.exp(-np.clip(x, -500, 500)))  # clip to avoid overflow
        return self.out

    def backward(self, grad):
        return grad * self.out * (1 - self.out)


class Tanh:
    def forward(self, x):
        self.out = np.tanh(x)
        return self.out

    def backward(self, grad):
        return grad * (1 - self.out**2)


class Softmax:
    def forward(self, x):
        exp_x = np.exp(x - np.max(x, axis=-1, keepdims=True))
        self.out = exp_x / np.sum(exp_x, axis=-1, keepdims=True)
        return self.out

    def backward(self, grad):
        # Every output depends on every input: dp_i/dx_j = p_i * (delta_ij - p_j)
        return self.out * (grad - np.sum(grad * self.out, axis=-1, keepdims=True))


def cross_entropy(probs, targets):
    """Mean cross-entropy between softmax outputs and one-hot targets."""
    n = np.prod(probs.shape[:-1])
    return -np.sum(targets * np.log(probs + 1e-12)) / n


def softmax_cross_entropy_grad(probs, targets):
    """Gradient of the mean cross-entropy with respect to the softmax *inputs*.

    Softmax and cross-entropy simplify to (p - y) together. Using that directly
    avoids dividing by probabilities that can be almost zero.
    """
    n = np.prod(probs.shape[:-1])
    return (probs - targets) / n
