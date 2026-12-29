import numpy as np

from ..backprop import backpropagate, sgd_step
from .layers import Softmax, cross_entropy, softmax_cross_entropy_grad


class Sequential:
    def __init__(self):
        self.layers = []
        self.compile()

    def add(self, layer):
        self.layers.append(layer)

    def compile(
        self, optimizer="sgd", loss="categorical_crossentropy", metrics=None, learning_rate=0.1
    ):
        self.optimizer = optimizer
        self.loss = loss
        self.metrics = metrics
        self.learning_rate = learning_rate

    def predict(self, x):
        for layer in self.layers:
            x = layer.forward(x)
        return x

    def backward(self, x, y):
        """Forward then backward pass on one batch.

        Fills ``grads`` in every layer that has parameters and returns the loss.
        """
        probs = self.predict(x)
        # The gradient below already includes the final Softmax, so skip that layer
        backpropagate(self.layers[:-1], softmax_cross_entropy_grad(probs, y))
        return cross_entropy(probs, y)

    def _check_trainable(self):
        if self.optimizer != "sgd":
            raise NotImplementedError(f"only 'sgd' is implemented, not {self.optimizer!r}")
        if self.loss != "categorical_crossentropy":
            raise NotImplementedError(f"only 'categorical_crossentropy', not {self.loss!r}")
        if not self.layers or not isinstance(self.layers[-1], Softmax):
            raise ValueError("the last layer must be Softmax")
        missing = sorted({type(l).__name__ for l in self.layers if not hasattr(l, "backward")})
        if missing:
            raise NotImplementedError(f"cannot train, no backward() in: {', '.join(missing)}")

    def fit(self, x_train, y_train, batch_size=32, epochs=10, validation_data=None):
        """Mini-batch training. ``y_train`` is one-hot encoded.

        Returns a dict with the mean loss of each epoch under "loss", and under
        "val_loss" too when ``validation_data=(x, y)`` is given.
        """
        self._check_trainable()
        history = {"loss": []}
        if validation_data is not None:
            history["val_loss"] = []

        n_samples = len(x_train)
        for _ in range(epochs):
            order = np.random.permutation(n_samples)
            total = 0.0
            for start in range(0, n_samples, batch_size):
                batch = order[start : start + batch_size]
                loss = self.backward(x_train[batch], y_train[batch])
                sgd_step(self.layers, self.learning_rate)
                total += loss * len(batch)
            history["loss"].append(total / n_samples)

            if validation_data is not None:
                x_val, y_val = validation_data
                history["val_loss"].append(cross_entropy(self.predict(x_val), y_val))

        return history
