import numpy as np
import math

class Dense:
    def __init__(self, units):
        self.units = units
        self.weights = None
        self.bias = None

    def initialize(self, input_shape):
        self.weights = np.random.randn(input_shape[-1], self.units) * np.sqrt(2.0 / input_shape[-1])
        self.bias = np.zeros((1, self.units))

    def forward(self, x):
        return np.dot(x, self.weights) + self.bias


class ReLU:
    def forward(self, x):
        return np.maximum(0, x)


class Softmax:
    def forward(self, x):
        exp_x = np.exp(x - np.max(x, axis=1, keepdims=True))
        return exp_x / np.sum(exp_x, axis=1, keepdims=True)
