import numpy as np
from .layers import Conv2D, MaxPooling2D, Flatten
from ..Neural_Network.layers import Dense, ReLU, Softmax
from ..Neural_Network.model import Sequential


class CNN:
    def __init__(self):
        """Initialize CNN model"""
        self.model = None
        self.layers = []

    def add(self, layer):
        """Add a layer to the model"""
        self.layers.append(layer)

    def build(self, input_shape):
        """Build the model architecture"""
        self.model = Sequential()

        # Initialize each layer with the appropriate input shape
        current_shape = input_shape
        for layer in self.layers:
            # activations have no initialize: they have no weights and keep the shape
            if hasattr(layer, "initialize"):
                layer.initialize(current_shape)
                current_shape = layer.output_shape

            # add to sequential model
            self.model.add(layer)

            # add activation after Conv2D
            if isinstance(layer, Conv2D):
                self.model.add(ReLU())

        return self

    def compile(
        self,
        optimizer="sgd",
        loss="categorical_crossentropy",
        metrics=None,
        input_shape=None,
        learning_rate=0.1,
    ):
        """Compile the model; optionally build it when input_shape is provided."""
        if self.model is None and input_shape is not None:
            self.build(input_shape)
        if self.model is None:
            raise RuntimeError(
                "Model has not been built. Call build(input_shape) before compile or pass input_shape to compile()."
            )
        self.model.compile(
            optimizer=optimizer, loss=loss, metrics=metrics, learning_rate=learning_rate
        )

    def fit(self, x_train, y_train, batch_size=32, epochs=10, validation_data=None):
        """Train the model with backpropagation. ``y_train`` is one-hot encoded.

        Returns the loss history, see ``Sequential.fit``.
        """
        if self.model is None:
            raise RuntimeError(
                "Model has not been built or compiled. Call build(input_shape) or compile(input_shape=...) before fit()."
            )
        return self.model.fit(
            x_train, y_train, batch_size=batch_size, epochs=epochs, validation_data=validation_data
        )

    def predict(self, x):
        """Make predictions"""
        if self.model is None:
            raise RuntimeError(
                "Model has not been built or compiled. Call build(input_shape) or compile(input_shape=...) before predict()."
            )
        return self.model.predict(x)

    def evaluate(self, x_test, y_test):
        """Evaluate the model"""
        if self.model is None:
            raise RuntimeError(
                "Model has not been built or compiled. Call build(input_shape) or compile(input_shape=...) before evaluate()."
            )
        # Sequential.evaluate not implemented; provide a simple placeholder
        if hasattr(self.model, "evaluate"):
            return self.model.evaluate(x_test, y_test)
        # fallback: return None
        return None


def create_simple_cnn(input_shape, num_classes):
    """
    Create a simple CNN architecture

    Args:
        input_shape (tuple): Shape of input data (height, width, channels)
        num_classes (int): Number of output classes

    Returns:
        CNN: Compiled CNN model
    """
    model = CNN()

    # First Convolutional Block
    model.add(Conv2D(filters=32, kernel_size=(3, 3), padding="same"))
    model.add(MaxPooling2D(pool_size=(2, 2)))

    # Second Convolutional Block
    model.add(Conv2D(filters=64, kernel_size=(3, 3), padding="same"))
    model.add(MaxPooling2D(pool_size=(2, 2)))

    # Third Convolutional Block
    model.add(Conv2D(filters=128, kernel_size=(3, 3), padding="same"))
    model.add(MaxPooling2D(pool_size=(2, 2)))

    # Flatten and Dense layers
    model.add(Flatten())
    model.add(Dense(512))
    model.add(ReLU())
    model.add(Dense(num_classes))
    model.add(Softmax())

    # Build and compile the model
    model.build(input_shape)
    model.compile(input_shape=input_shape)

    return model
