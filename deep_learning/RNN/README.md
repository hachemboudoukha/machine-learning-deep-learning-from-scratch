# Recurrent Neural Network (RNN)

A vanilla (Elman) RNN in NumPy. It reads a sequence one step at a time, keeping a hidden state that summarizes the past, and predicts a value from the last state.

```mermaid
flowchart LR
    h0["h0 = 0"] --> C1
    x1["x1"] --> C1["cell: tanh(x·W_xh + h·W_hh + b)"]
    C1 -- h1 --> C2["cell"]
    x2["x2"] --> C2
    C2 -- h2 --> D["..."]
    D -- hT --> Y["y = hT·W_hy + b_y"]
```

Training uses the mean squared error and backpropagation through time (BPTT): gradients flow back through every time step, and the weights are shared across steps.

## Files

- `rnn.py`: the `SimpleRNN` class (forward, BPTT backward, `fit`, `predict`)
- `RNN_train.py`: next-value prediction on a sine wave
- `test_rnn.py`: shape test, numerical gradient check, and learning test

## Usage

```python
from deep_learning.RNN.rnn import SimpleRNN

model = SimpleRNN(input_size=1, hidden_size=16, output_size=1, lr=0.05)
history = model.fit(X_train, y_train, epochs=300)  # X: (samples, time, features)
y_pred = model.predict(X_test)
```
