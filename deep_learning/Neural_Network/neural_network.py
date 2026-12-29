import numpy as np

from deep_learning.backprop import backpropagate, sgd_step
from deep_learning.Neural_Network.layers import Dense, Sigmoid


class NeuralNetwork:
    """Sigmoid network for binary classification.

    Data is laid out as (features, samples) and labels as (1, samples).
    Underneath it is a stack of Dense and Sigmoid layers, trained with the
    shared functions in ``deep_learning.backprop``.
    """

    def __init__(self, layers, learning_rate=0.01):
        """
        Initialize neural network with given architecture
        layers: list of integers representing the number of neurons in each layer
        """
        self.layers = layers
        self.learning_rate = learning_rate
        self.cost_history = []
        self.stack = []

        for i in range(len(layers) - 1):
            dense = Dense(layers[i + 1])
            dense.weights = (np.random.randn(layers[i + 1], layers[i]) * 0.01).T
            dense.bias = np.zeros((1, layers[i + 1]))
            self.stack += [dense, Sigmoid()]

    @property
    def weights(self):
        """One (outputs, inputs) matrix per layer. These are views, not copies."""
        return [layer.weights.T for layer in self.stack if isinstance(layer, Dense)]

    @property
    def biases(self):
        return [layer.bias.T for layer in self.stack if isinstance(layer, Dense)]

    def sigmoid(self, x):
        """Sigmoid activation function"""
        return Sigmoid().forward(x)

    def sigmoid_derivative(self, x):
        """Derivative of sigmoid function, given the sigmoid's output"""
        return x * (1 - x)

    def forward(self, X):
        """Forward propagation"""
        out = X.T  # the layers expect (samples, features)
        for layer in self.stack:
            out = layer.forward(out)
        return out.T

    def backward(self, X, Y):
        """Backward propagation and weight update. Call forward(X) first."""
        m = X.shape[1]  # number of examples
        # (output - y) is the gradient before the last sigmoid, so skip that layer
        grad = (self.stack[-1].out - Y.T) / m
        backpropagate(self.stack[:-1], grad)
        sgd_step(self.stack, self.learning_rate)

    def train(self, X, Y, epochs):
        """Train the neural network"""
        for i in range(epochs):
            # Forward propagation
            output = self.forward(X)

            # Compute cost
            cost = -np.mean(Y * np.log(output + 1e-8) + (1 - Y) * np.log(1 - output + 1e-8))
            self.cost_history.append(cost)

            # Backward propagation
            self.backward(X, Y)

            # Print cost every 1000 epochs
            if i % 1000 == 0:
                print(f"Cost after {i} epochs: {cost}")

    def predict(self, X):
        """Make predictions"""
        return self.forward(X)
