"""Test module for backpropagation in the layer stack"""

import numpy as np
from deep_learning.Neural_Network.layers import (
    Dense,
    ReLU,
    Sigmoid,
    Softmax,
    Tanh,
    cross_entropy,
)
from deep_learning.Neural_Network.model import Sequential


def numerical_grad(loss_fn, param, eps=1e-6):
    """Estimate dLoss/dparam by nudging one value at a time."""
    grad = np.zeros_like(param)
    for idx in np.ndindex(param.shape):
        original = param[idx]
        param[idx] = original + eps
        loss_plus = loss_fn()
        param[idx] = original - eps
        loss_minus = loss_fn()
        param[idx] = original
        grad[idx] = (loss_plus - loss_minus) / (2 * eps)
    return grad


def make_model(*layers):
    model = Sequential()
    for layer in layers:
        model.add(layer)
    return model


def check_model_gradients(input_shape):
    """Compare every weight and bias gradient with its numerical estimate"""
    np.random.seed(0)
    model = make_model(Dense(5), ReLU(), Dense(3), Softmax())
    x = np.random.randn(*input_shape)
    y = np.eye(3)[np.random.randint(0, 3, size=input_shape[:-1])]

    model.backward(x, y)
    for i, layer in enumerate(model.layers):
        for name, analytic in getattr(layer, "grads", {}).items():
            numerical = numerical_grad(
                lambda: cross_entropy(model.predict(x), y), getattr(layer, name)
            )
            assert np.allclose(analytic, numerical, atol=1e-6), f"layer {i} {name}"


def test_gradients_2d():
    """(batch, features), as in a feed-forward network"""
    check_model_gradients((4, 6))
    print("✓ 2D gradient test passed!")


def test_gradients_3d():
    """(batch, time, features), as in a Transformer"""
    check_model_gradients((2, 3, 6))
    print("✓ 3D gradient test passed!")


def test_layer_input_gradients():
    """Each layer must pass the right gradient back to the layer before it"""
    rng = np.random.default_rng(1)
    for layer in [Dense(4), ReLU(), Sigmoid(), Tanh(), Softmax()]:
        x = rng.normal(size=(2, 3, 5))
        upstream = rng.normal(size=layer.forward(x).shape)

        analytic = layer.backward(upstream)
        numerical = numerical_grad(lambda: np.sum(layer.forward(x) * upstream), x)

        assert np.allclose(analytic, numerical, atol=1e-6), type(layer).__name__
    print("✓ Input gradient test passed!")


def test_fit_learns_xor():
    """Training should solve XOR, which a linear model cannot"""
    np.random.seed(0)
    x = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
    labels = np.array([0, 1, 1, 0])
    model = make_model(Dense(16), ReLU(), Dense(2), Softmax())

    history = model.fit(x, np.eye(2)[labels], batch_size=4, epochs=300)

    assert history["loss"][-1] < 0.1 < history["loss"][0]
    assert np.array_equal(np.argmax(model.predict(x), axis=1), labels)
    print(f"✓ XOR test passed! final loss {history['loss'][-1]:.4f}")


def test_fit_rejects_layers_without_backward():
    """A clear error is better than pretending to train"""

    class ForwardOnly:
        def forward(self, x):
            return x

    model = make_model(ForwardOnly(), Softmax())
    try:
        model.fit(np.zeros((2, 2)), np.eye(2))
    except NotImplementedError as error:
        assert "ForwardOnly" in str(error)
    else:
        raise AssertionError("fit should have raised NotImplementedError")
    print("✓ Missing backward test passed!")


if __name__ == "__main__":
    test_gradients_2d()
    test_gradients_3d()
    test_layer_input_gradients()
    test_fit_learns_xor()
    test_fit_rejects_layers_without_backward()
