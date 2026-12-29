class Sequential:
    def __init__(self):
        self.layers = []

    def add(self, layer):
        self.layers.append(layer)

    def compile(self, optimizer="adam", loss="categorical_crossentropy", metrics=None):
        self.optimizer = optimizer
        self.loss = loss
        self.metrics = metrics

    def predict(self, x):
        for layer in self.layers:
            x = layer.forward(x)
        return x

    def fit(self, x_train, y_train, batch_size=32, epochs=10, validation_data=None):
        # Simple forward pass for now
        return self.predict(x_train)
