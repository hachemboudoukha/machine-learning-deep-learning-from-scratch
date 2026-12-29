"""Test module for the Simple RNN"""

import numpy as np
from deep_learning.RNN.rnn import SimpleRNN
from deep_learning.RNN.RNN_train import make_sine_windows


def test_forward_shape():
    """Output has one row per sample and the requested output size"""
    model = SimpleRNN(input_size=3, hidden_size=5, output_size=2)
    X = np.random.default_rng(0).normal(size=(7, 4, 3))
    y_pred, _ = model.forward(X)
    assert y_pred.shape == (7, 2)
    print("✓ RNN forward shape test passed!")


def test_gradients_match_numerical():
    """BPTT gradients should match finite-difference estimates"""
    rng = np.random.default_rng(1)
    model = SimpleRNN(input_size=2, hidden_size=4, output_size=1, clip=None)
    X = rng.normal(size=(3, 5, 2))
    y = rng.normal(size=(3, 1))

    y_pred, cache = model.forward(X)
    dy = (y_pred - y) / X.shape[0]
    grads = model.backward(dy, cache)

    eps = 1e-6
    for name in ["W_xh", "W_hh", "W_hy"]:
        param = getattr(model, name)
        rows, cols = param.shape
        for idx in [(0, 0), (min(1, rows - 1), min(2, cols - 1)), (rows - 1, cols - 1)]:
            original = param[idx]
            param[idx] = original + eps
            loss_plus = model.loss(X, y)
            param[idx] = original - eps
            loss_minus = model.loss(X, y)
            param[idx] = original
            numerical = (loss_plus - loss_minus) / (2 * eps)
            analytic = grads[name][idx]
            assert abs(numerical - analytic) < 1e-5, f"{name}{idx}: {numerical} vs {analytic}"
    print("✓ RNN gradient test passed!")


def test_rnn_learns_sine_wave():
    """Training should clearly beat predicting zero on a sine wave"""
    X, y = make_sine_windows(n_points=600, window=20)
    model = SimpleRNN(input_size=1, hidden_size=16, output_size=1, lr=0.05, seed=0)
    history = model.fit(X, y, epochs=200)

    assert history[-1] < history[0], "Loss should decrease during training"
    mse = np.mean((model.predict(X) - y) ** 2)
    baseline = np.mean(y ** 2)
    print(f"RNN sine MSE: {mse:.6f} (baseline {baseline:.6f})")
    assert mse < 0.1 * baseline, "RNN should explain most of the sine wave variance"
    print("✓ RNN sine wave test passed!")


if __name__ == "__main__":
    test_forward_shape()
    test_gradients_match_numerical()
    test_rnn_learns_sine_wave()
