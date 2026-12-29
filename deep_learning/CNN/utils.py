import numpy as np


def normalize_images(images):
    """
    Normalize image pixel values to range [0, 1]

    Args:
        images (numpy.ndarray): Input images of shape (batch_size, height, width, channels)

    Returns:
        numpy.ndarray: Normalized images
    """
    return images.astype("float32") / 255.0


def one_hot_encode(labels, num_classes):
    """
    Convert class labels to one-hot encoded vectors

    Args:
        labels (numpy.ndarray): Class labels
        num_classes (int): Number of classes

    Returns:
        numpy.ndarray: One-hot encoded labels
    """
    num_samples = len(labels)
    one_hot = np.zeros((num_samples, num_classes))
    one_hot[np.arange(num_samples), labels] = 1
    return one_hot


def data_generator(x, y, batch_size):
    """
    Generate batches of data for training

    Args:
        x (numpy.ndarray): Input data
        y (numpy.ndarray): Target labels
        batch_size (int): Size of each batch

    Yields:
        tuple: (batch_x, batch_y) containing the next batch of data
    """
    num_samples = len(x)
    indices = np.arange(num_samples)
    np.random.shuffle(indices)

    for i in range(0, num_samples, batch_size):
        batch_indices = indices[i : i + batch_size]
        yield x[batch_indices], y[batch_indices]


def calculate_accuracy(predictions, true_labels):
    """
    Calculate classification accuracy

    Args:
        predictions (numpy.ndarray): Model predictions
        true_labels (numpy.ndarray): True labels

    Returns:
        float: Classification accuracy
    """
    predicted_labels = np.argmax(predictions, axis=1)
    true_labels = np.argmax(true_labels, axis=1)
    return np.mean(predicted_labels == true_labels)


def calculate_metrics(predictions, true_labels):
    """
    Calculate precision, recall, and F1-score

    Args:
        predictions (numpy.ndarray): Model predictions
        true_labels (numpy.ndarray): True labels

    Returns:
        tuple: (precision, recall, f1_score)
    """
    predicted_labels = np.argmax(predictions, axis=1)
    true_labels = np.argmax(true_labels, axis=1)

    num_classes = predictions.shape[1]
    precision = np.zeros(num_classes)
    recall = np.zeros(num_classes)
    f1_score = np.zeros(num_classes)

    for i in range(num_classes):
        true_positives = np.sum((predicted_labels == i) & (true_labels == i))
        false_positives = np.sum((predicted_labels == i) & (true_labels != i))
        false_negatives = np.sum((predicted_labels != i) & (true_labels == i))

        precision[i] = true_positives / (true_positives + false_positives + 1e-10)
        recall[i] = true_positives / (true_positives + false_negatives + 1e-10)
        f1_score[i] = 2 * (precision[i] * recall[i]) / (precision[i] + recall[i] + 1e-10)

    return np.mean(precision), np.mean(recall), np.mean(f1_score)
