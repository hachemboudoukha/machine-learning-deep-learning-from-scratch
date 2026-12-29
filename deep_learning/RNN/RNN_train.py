import numpy as np
from deep_learning.RNN.rnn import SimpleRNN


def make_sine_windows(n_points=1000, window=20, step=0.1):
    """Build (X, y) pairs: `window` past values -> next value of a sine wave."""
    series = np.sin(step * np.arange(n_points))
    X, y = [], []
    for i in range(len(series) - window):
        X.append(series[i:i + window])
        y.append(series[i + window])
    X = np.array(X)[:, :, np.newaxis]  # (samples, time, features)
    y = np.array(y)[:, np.newaxis]     # (samples, 1)
    return X, y


def mse(y_true, y_pred):
    """Mean squared error"""
    return np.mean((y_true - y_pred) ** 2)


def main():
    """Train and evaluate the RNN on next-value sine wave prediction"""
    X, y = make_sine_windows()
    split = int(0.8 * len(X))
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    model = SimpleRNN(input_size=1, hidden_size=16, output_size=1, lr=0.05)
    model.fit(X_train, y_train, epochs=300, verbose=True)

    y_pred = model.predict(X_test)
    print(f"RNN Test MSE: {mse(y_test, y_pred):.6f}")
    print(f"Baseline (predict zero) MSE: {mse(y_test, np.zeros_like(y_test)):.6f}")


if __name__ == "__main__":
    main()
