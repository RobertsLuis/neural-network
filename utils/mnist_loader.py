import os
import gzip
import shutil
import struct
import numpy as np
from array import array
from os.path import join


def _extract_idx_files_if_needed(dataset_dir: str):
    mapping = [
        ("train-images-idx3-ubyte.gz", "train-images-idx3-ubyte"),
        ("train-labels-idx1-ubyte.gz", "train-labels-idx1-ubyte"),
        ("t10k-images-idx3-ubyte.gz", "t10k-images-idx3-ubyte"),
        ("t10k-labels-idx1-ubyte.gz", "t10k-labels-idx1-ubyte"),
    ]

    for gz_name, raw_name in mapping:
        gz_path = join(dataset_dir, gz_name)
        raw_path = join(dataset_dir, raw_name)

        if os.path.exists(gz_path) and not os.path.exists(raw_path):
            with gzip.open(gz_path, "rb") as f_in, open(raw_path, "wb") as f_out:
                shutil.copyfileobj(f_in, f_out)
            print(f"[mnist_loader] extracted {raw_path}")


def _read_images_labels(images_filepath: str, labels_filepath: str):
    with open(labels_filepath, "rb") as file:
        magic, size = struct.unpack(">II", file.read(8))
        if magic != 2049:
            raise ValueError(
                f"Label file magic number mismatch, expected 2049, got {magic}"
            )
        labels = np.frombuffer(file.read(), dtype=np.uint8)

    with open(images_filepath, "rb") as file:
        magic, size2, rows, cols = struct.unpack(">IIII", file.read(16))
        if magic != 2051:
            raise ValueError(
                f"Image file magic number mismatch, expected 2051, got {magic}"
            )
        if size2 != size:
            raise ValueError("Image file size and label file size do not match")

        image_data = file.read()

    images = np.frombuffer(image_data, dtype=np.uint8)
    images = images.reshape(size, rows * cols)

    images = images.astype(np.float32) / 255.0

    return images, labels.astype(np.int64)


def _one_hot(labels: np.ndarray, num_classes: int = 10) -> np.ndarray:
    eye = np.eye(num_classes, dtype=np.float32)
    return eye[labels]


def load_mnist(dataset_dir: str):
    _extract_idx_files_if_needed(dataset_dir)

    training_images_filepath = join(dataset_dir, "train-images-idx3-ubyte")
    training_labels_filepath = join(dataset_dir, "train-labels-idx1-ubyte")
    test_images_filepath = join(dataset_dir, "t10k-images-idx3-ubyte")
    test_labels_filepath = join(dataset_dir, "t10k-labels-idx1-ubyte")

    x_train, y_train = _read_images_labels(
        training_images_filepath, training_labels_filepath
    )
    x_test, y_test = _read_images_labels(
        test_images_filepath, test_labels_filepath
    )

    y_train_oh = _one_hot(y_train, num_classes=10)
    y_test_oh = _one_hot(y_test, num_classes=10)

    return x_train, y_train_oh, x_test, y_test_oh


def show_random_examples(x, y_onehot, num_examples=10, cols=5):
    import matplotlib.pyplot as plt
    import math
    rng = np.random.default_rng()

    idxs = rng.integers(low=0, high=x.shape[0], size=num_examples)
    imgs = x[idxs].reshape(-1, 28, 28)
    labels = np.argmax(y_onehot[idxs], axis=1)

    rows = math.ceil(num_examples / cols)
    plt.figure(figsize=(cols * 3, rows * 3))

    for i, (img, lbl) in enumerate(zip(imgs, labels), start=1):
        plt.subplot(rows, cols, i)
        plt.imshow(img, cmap="gray")
        plt.title(f"{lbl}")
        plt.axis("off")

    plt.tight_layout()
    plt.show()
