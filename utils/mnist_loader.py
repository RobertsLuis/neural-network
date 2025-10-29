import gzip
import math
import os
import shutil
import struct
from os.path import join

import numpy as np


def _extract_idx_files_if_needed(dataset_directory: str) -> None:
    """Ensure the MNIST IDX archives are extracted alongside the compressed files."""
    archive_mapping = [
        ("train-images-idx3-ubyte.gz", "train-images-idx3-ubyte"),
        ("train-labels-idx1-ubyte.gz", "train-labels-idx1-ubyte"),
        ("t10k-images-idx3-ubyte.gz", "t10k-images-idx3-ubyte"),
        ("t10k-labels-idx1-ubyte.gz", "t10k-labels-idx1-ubyte"),
    ]

    for archive_name, extracted_name in archive_mapping:
        archive_path = join(dataset_directory, archive_name)
        extracted_path = join(dataset_directory, extracted_name)

        if os.path.exists(archive_path) and not os.path.exists(extracted_path):
            with gzip.open(archive_path, "rb") as archive_stream, open(
                extracted_path, "wb"
            ) as extracted_stream:
                shutil.copyfileobj(archive_stream, extracted_stream)
            print(f"[mnist_loader] extracted {extracted_path}")


def _read_images_labels(image_filepath: str, label_filepath: str):
    """Read MNIST IDX image and label files and return arrays."""
    with open(label_filepath, "rb") as label_file:
        labels_magic_number, label_count = struct.unpack(">II", label_file.read(8))
        if labels_magic_number != 2049:
            raise ValueError(
                f"Label file magic number mismatch, expected 2049, got {labels_magic_number}"
            )
        label_values = np.frombuffer(label_file.read(), dtype=np.uint8)

    with open(image_filepath, "rb") as image_file:
        (
            images_magic_number,
            image_count,
            image_height,
            image_width,
        ) = struct.unpack(">IIII", image_file.read(16))
        if images_magic_number != 2051:
            raise ValueError(
                f"Image file magic number mismatch, expected 2051, got {images_magic_number}"
            )
        if image_count != label_count:
            raise ValueError("Image file size and label file size do not match")

        flattened_image_bytes = image_file.read()

    image_values = np.frombuffer(flattened_image_bytes, dtype=np.uint8)
    image_values = image_values.reshape(label_count, image_height * image_width)

    # NOTE: MNIST is stored as uint8; normalize to [0, 1] as float32.
    normalized_image_values = image_values.astype(np.float32) / 255.0

    return normalized_image_values, label_values.astype(np.int64)


def _one_hot(label_indices: np.ndarray, num_classes: int = 10) -> np.ndarray:
    """Convert integer label indices into one-hot encoded vectors."""
    identity_matrix = np.eye(num_classes, dtype=np.float32)
    return identity_matrix[label_indices]


def load_mnist(dataset_directory: str):
    """Load MNIST dataset returning training and test splits as NumPy arrays."""
    _extract_idx_files_if_needed(dataset_directory)

    training_images_filepath = join(dataset_directory, "train-images-idx3-ubyte")
    training_labels_filepath = join(dataset_directory, "train-labels-idx1-ubyte")
    test_images_filepath = join(dataset_directory, "t10k-images-idx3-ubyte")
    test_labels_filepath = join(dataset_directory, "t10k-labels-idx1-ubyte")

    train_images, train_labels = _read_images_labels(
        training_images_filepath, training_labels_filepath
    )
    test_images, test_labels = _read_images_labels(
        test_images_filepath, test_labels_filepath
    )

    train_labels_one_hot = _one_hot(train_labels, num_classes=10)
    test_labels_one_hot = _one_hot(test_labels, num_classes=10)

    return train_images, train_labels_one_hot, test_images, test_labels_one_hot


def show_random_examples(
    image_matrix: np.ndarray,
    label_matrix: np.ndarray,
    num_examples: int = 10,
    num_columns: int = 5,
) -> None:
    """Display randomly sampled MNIST images alongside their labels."""
    import matplotlib.pyplot as plt  # Lazy import to avoid hard dependency.

    random_generator = np.random.default_rng()

    selected_indices = random_generator.integers(
        low=0, high=image_matrix.shape[0], size=num_examples
    )
    selected_images = image_matrix[selected_indices].reshape(-1, 28, 28)
    selected_labels = np.argmax(label_matrix[selected_indices], axis=1)

    num_rows = math.ceil(num_examples / num_columns)
    plt.figure(figsize=(num_columns * 3, num_rows * 3))

    for subplot_index, (image, label) in enumerate(
        zip(selected_images, selected_labels), start=1
    ):
        plt.subplot(num_rows, num_columns, subplot_index)
        plt.imshow(image, cmap="gray")
        plt.title(f"{label}")
        plt.axis("off")

    plt.tight_layout()
    plt.show()
