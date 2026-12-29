import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from .cnn import create_simple_cnn
from .utils import normalize_images, one_hot_encode, calculate_accuracy, calculate_metrics


def generate_sample_data(n_samples=1000, n_features=32 * 32 * 3, n_classes=10):
    """
    Generate sample data for testing the CNN

    Args:
        n_samples (int): Number of samples
        n_features (int): Number of features (should be height*width*channels)
        n_classes (int): Number of classes

    Returns:
        tuple: (X, y) where X is the data and y is the labels
    """
    # Generate random classification data
    X, y = make_classification(
        n_samples=n_samples,
        n_features=n_features,
        n_classes=n_classes,
        n_informative=n_features // 2,
        random_state=42,
    )

    # Reshape data to image format (batch_size, height, width, channels)
    height = width = int(np.sqrt(n_features // 3))
    X = X.reshape(-1, height, width, 3)

    return X, y


def main():
    # Set random seed for reproducibility
    np.random.seed(42)

    # Generate sample data
    print("Generating sample data...")
    X, y = generate_sample_data()

    # Split data into train and test sets
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Normalize images and one-hot encode labels
    print("Preprocessing data...")
    X_train = normalize_images(X_train)
    X_test = normalize_images(X_test)
    y_train_one_hot = one_hot_encode(y_train, num_classes=10)
    y_test_one_hot = one_hot_encode(y_test, num_classes=10)

    # Create and compile model
    print("Creating CNN model...")
    input_shape = X_train.shape[1:]  # (height, width, channels)
    model = create_simple_cnn(input_shape=input_shape, num_classes=10)
    model.compile(optimizer="adam", loss="categorical_crossentropy")

    # Train model
    print("Training model...")
    history = model.fit(
        X_train, y_train_one_hot, batch_size=32, epochs=5, validation_data=(X_test, y_test_one_hot)
    )

    # Evaluate model
    print("\nEvaluating model...")
    predictions = model.predict(X_test)

    # Calculate metrics
    accuracy = calculate_accuracy(predictions, y_test_one_hot)
    precision, recall, f1 = calculate_metrics(predictions, y_test_one_hot)

    print(f"\nTest Results:")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1-score: {f1:.4f}")

    # Save model predictions for a few samples
    print("\nSample predictions:")
    for i in range(5):
        true_label = np.argmax(y_test_one_hot[i])
        pred_label = np.argmax(predictions[i])
        confidence = predictions[i][pred_label]
        print(f"Sample {i+1}:")
        print(f"  True label: {true_label}")
        print(f"  Predicted label: {pred_label}")
        print(f"  Confidence: {confidence:.4f}")
        print()


if __name__ == "__main__":
    main()
