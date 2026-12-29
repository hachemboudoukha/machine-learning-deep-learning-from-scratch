import unittest
import numpy as np
from .layers import Conv2D, MaxPooling2D, Flatten
from .cnn import CNN, create_simple_cnn
from .utils import normalize_images, one_hot_encode, calculate_accuracy, calculate_metrics
from ..Neural_Network.layers import Dense, Softmax, cross_entropy


class TestCNN(unittest.TestCase):
    def setUp(self):
        """Set up test data"""
        # Create a small test dataset
        self.batch_size = 2
        self.input_shape = (4, 4, 3)  # Small image size for testing
        self.num_classes = 2

        # Create random input data
        self.x_test = np.random.rand(self.batch_size, *self.input_shape)
        self.y_test = np.random.randint(0, self.num_classes, size=self.batch_size)
        self.y_test_one_hot = one_hot_encode(self.y_test, self.num_classes)

    def test_conv2d_layer(self):
        """Test Conv2D layer initialization and forward pass"""
        conv = Conv2D(filters=2, kernel_size=3, padding="same")
        conv.initialize(self.input_shape)

        # Test output shape
        output = conv.forward(self.x_test)
        expected_shape = (self.batch_size, self.input_shape[0], self.input_shape[1], 2)
        self.assertEqual(output.shape, expected_shape)

        # Test weights initialization
        self.assertEqual(conv.weights.shape, (2, self.input_shape[2], 3, 3))
        self.assertEqual(conv.bias.shape, (2, 1))

    def test_maxpooling2d_layer(self):
        """Test MaxPooling2D layer initialization and forward pass"""
        pool = MaxPooling2D(pool_size=2)
        pool.initialize(self.input_shape)

        # Test output shape
        output = pool.forward(self.x_test)
        expected_shape = (
            self.batch_size,
            self.input_shape[0] // 2,
            self.input_shape[1] // 2,
            self.input_shape[2],
        )
        self.assertEqual(output.shape, expected_shape)

    def test_flatten_layer(self):
        """Test Flatten layer initialization and forward pass"""
        flatten = Flatten()
        flatten.initialize(self.input_shape)

        # Test output shape
        output = flatten.forward(self.x_test)
        expected_shape = (self.batch_size, np.prod(self.input_shape))
        self.assertEqual(output.shape, expected_shape)

    def test_simple_cnn_creation(self):
        """Test creation of simple CNN model"""
        model = create_simple_cnn(self.input_shape, self.num_classes)

        # Test model structure
        self.assertIsNotNone(model.model)
        self.assertTrue(len(model.layers) > 0)

    def test_cnn_forward_pass(self):
        """Test CNN forward pass"""
        model = create_simple_cnn(self.input_shape, self.num_classes)

        # Test prediction shape
        predictions = model.predict(self.x_test)
        expected_shape = (self.batch_size, self.num_classes)
        self.assertEqual(predictions.shape, expected_shape)

        # Test prediction values
        self.assertTrue(np.all(predictions >= 0) and np.all(predictions <= 1))
        self.assertTrue(np.allclose(np.sum(predictions, axis=1), 1.0))

    def small_cnn(self):
        model = CNN()
        for layer in [
            Conv2D(filters=2, kernel_size=3, padding="same"),
            MaxPooling2D(pool_size=2),
            Flatten(),
            Dense(2),
            Softmax(),
        ]:
            model.add(layer)
        return model.build(self.input_shape)

    def test_backward_matches_numerical_gradient(self):
        """Backpropagation through every CNN layer"""
        np.random.seed(0)
        stack = self.small_cnn().model
        x = np.random.randn(self.batch_size, *self.input_shape)
        stack.backward(x, self.y_test_one_hot)

        eps = 1e-6
        for layer in stack.layers:
            for name, analytic in getattr(layer, "grads", {}).items():
                param = getattr(layer, name)
                for idx in np.ndindex(param.shape):
                    original = param[idx]
                    param[idx] = original + eps
                    loss_plus = cross_entropy(stack.predict(x), self.y_test_one_hot)
                    param[idx] = original - eps
                    loss_minus = cross_entropy(stack.predict(x), self.y_test_one_hot)
                    param[idx] = original
                    numerical = (loss_plus - loss_minus) / (2 * eps)
                    self.assertAlmostEqual(numerical, analytic[idx], places=6)

    def test_fit_reduces_loss(self):
        """A CNN can now be trained"""
        np.random.seed(0)
        model = self.small_cnn()
        history = model.fit(self.x_test, self.y_test_one_hot, batch_size=2, epochs=20)
        self.assertLess(history["loss"][-1], history["loss"][0])

    def test_utils_functions(self):
        """Test utility functions"""
        # Test normalize_images
        normalized = normalize_images(self.x_test)
        self.assertTrue(np.all(normalized >= 0) and np.all(normalized <= 1))

        # Test one_hot_encode
        one_hot = one_hot_encode(self.y_test, self.num_classes)
        self.assertEqual(one_hot.shape, (self.batch_size, self.num_classes))
        self.assertTrue(np.all(np.sum(one_hot, axis=1) == 1))

        # Test calculate_accuracy
        accuracy = calculate_accuracy(one_hot, one_hot)  # Should be 1.0 for same inputs
        self.assertEqual(accuracy, 1.0)

        # Test calculate_metrics
        precision, recall, f1 = calculate_metrics(one_hot, one_hot)
        self.assertTrue(0 <= precision <= 1)
        self.assertTrue(0 <= recall <= 1)
        self.assertTrue(0 <= f1 <= 1)


if __name__ == "__main__":
    unittest.main()
