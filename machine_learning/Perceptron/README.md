# Perceptron

A linear binary classifier. It predicts with `sign(w·x + b)` and learns by correcting its mistakes: each misclassified sample moves the weights towards that sample.

```mermaid
flowchart TD
    A[Init w = 0, b = 0] --> B[For each sample x, y in training set]
    B --> C{"y * (w·x + b) <= 0 ?"}
    C -- yes, misclassified --> D["w = w + lr * y * x<br/>b = b + lr * y"]
    C -- no, correct --> B
    D --> B
    B -- epoch done --> E{Any error in this epoch?}
    E -- yes --> B
    E -- no, converged --> F[Predict: sign of w·x + b]
```
