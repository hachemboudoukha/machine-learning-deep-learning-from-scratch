"""Backpropagation, shared by every network in deep_learning.

A "layer" is anything with ``forward(x)`` and ``backward(grad)``. Layers with
parameters also store dLoss/d(parameter) in ``layer.grads``, using the name of
the parameter as the key.
"""


def backpropagate(layers, grad):
    """The chain rule: hand the gradient back through the layers, last one first.

    Run ``forward`` on the layers first. ``grad`` is dLoss/d(output of the last
    layer). Returns dLoss/d(input of the first layer).
    """
    for layer in reversed(layers):
        grad = layer.backward(grad)
    return grad


def sgd_step(layers, learning_rate):
    """Gradient descent: parameter -= learning_rate * gradient."""
    for layer in layers:
        for name, grad in getattr(layer, "grads", {}).items():
            param = getattr(layer, name)
            param -= learning_rate * grad
