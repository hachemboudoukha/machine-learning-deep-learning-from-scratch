# Convolutional Neural Network (CNN) Implementation

This directory contains a pure NumPy implementation of Convolutional Neural Networks (CNNs) for image classification tasks. The implementation includes all necessary components to build, train, and evaluate CNN models from scratch.

## Components

### 1. Layers (`layers.py`)
- `Conv2D`: 2D Convolutional layer with configurable filters, kernel size, stride, and padding
- `MaxPooling2D`: 2D Max Pooling layer for downsampling
- `Flatten`: Layer to flatten multi-dimensional input into a 1D array

### 2. CNN Model (`cnn.py`)
- `CNN`: Main CNN model class that supports building custom architectures
- `create_simple_cnn()`: Helper function to create a simple CNN architecture with three convolutional blocks

### 3. Utilities (`utils.py`)
- Image normalization
- One-hot encoding
- Data batching
- Performance metrics calculation (accuracy, precision, recall, F1-score)

## Usage Example

```python
from cnn import create_simple_cnn
from utils import normalize_images, one_hot_encode

# Prepare data
x_train = normalize_images(x_train)  # Shape: (batch_size, height, width, channels)
y_train = one_hot_encode(y_train, num_classes=10)

# Create and compile model
model = create_simple_cnn(input_shape=(32, 32, 3), num_classes=10)
model.compile(optimizer='adam', loss='categorical_crossentropy')

# Train model
history = model.fit(x_train, y_train, batch_size=32, epochs=10)

# Make predictions
predictions = model.predict(x_test)
```

## Model Architecture

The default CNN architecture consists of:

1. First Convolutional Block:
   - Conv2D (32 filters, 3x3 kernel)
   - ReLU activation
   - MaxPooling2D (2x2)

2. Second Convolutional Block:
   - Conv2D (64 filters, 3x3 kernel)
   - ReLU activation
   - MaxPooling2D (2x2)

3. Third Convolutional Block:
   - Conv2D (128 filters, 3x3 kernel)
   - ReLU activation
   - MaxPooling2D (2x2)

4. Dense Layers:
   - Flatten
   - Dense (512 units)
   - ReLU activation
   - Dense (num_classes)
   - Softmax activation

## Dependencies
- NumPy
- Neural Network implementation from the parent directory

## Notes
- The implementation uses He initialization for convolutional layers
- All operations are implemented using pure NumPy for educational purposes
- The model supports both 'valid' and 'same' padding in convolutional layers
- Batch processing is supported through the data generator utility 