import argparse
import os

import numpy as np

from utils.losses import cross_entropy, mse
from utils.mnist_loader import load_mnist
from utils.neural_network import NeuralNetwork


def accuracy(predicted_probabilities, target_probabilities):
    """Compute classification accuracy from predicted and target probability matrices."""
    predicted_classes = np.argmax(predicted_probabilities, axis=1)
    target_classes = np.argmax(target_probabilities, axis=1)
    return np.mean(predicted_classes == target_classes)


def resolve_log_path(output_name):
    """Resolve the output path for the training log and ensure the directory exists."""
    if os.path.isabs(output_name):
        log_path = output_name
    else:
        log_path = os.path.join("output", output_name)

    log_directory = os.path.dirname(log_path) or "."
    os.makedirs(log_directory, exist_ok=True)
    return log_path


def main(output_name, activation_method, learning_rate):
    """Train the neural network with the specified configuration."""
    (
        train_features,
        train_labels,
        test_features,
        test_labels,
    ) = load_mnist("datasets")

    neural_network = NeuralNetwork(
        layer_sizes=[784, 128, 64, 32, 16, 10],
        hidden_activation=activation_method,
    )
    num_epochs = 30
    batch_size = 128

    log_path = resolve_log_path(output_name)
    with open(log_path, "w") as log_file:
        for epoch_index in range(1, num_epochs + 1):
            shuffled_indices = np.random.permutation(train_features.shape[0])
            shuffled_features = train_features[shuffled_indices]
            shuffled_labels = train_labels[shuffled_indices]
            for batch_start_index in range(0, shuffled_features.shape[0], batch_size):
                batch_features = shuffled_features[
                    batch_start_index: batch_start_index + batch_size
                ]
                batch_labels = shuffled_labels[
                    batch_start_index: batch_start_index + batch_size
                ]
                (
                    pre_activation_matrices,
                    activation_matrices,
                ) = neural_network.forward(batch_features)
                (
                    weight_gradients,
                    bias_gradients,
                ) = neural_network.backward(
                    pre_activation_matrices, activation_matrices, batch_labels
                )
                neural_network.step(weight_gradients, bias_gradients, learning_rate)

            _, training_activation_matrices = neural_network.forward(train_features)
            training_probabilities = training_activation_matrices[-1].T
            training_cross_entropy = cross_entropy(training_probabilities, train_labels)
            training_mse = mse(training_probabilities, train_labels)
            training_accuracy = accuracy(training_probabilities, train_labels)

            _, test_activation_matrices = neural_network.forward(test_features)
            test_probabilities = test_activation_matrices[-1].T
            test_accuracy = accuracy(test_probabilities, test_labels)

            log_line = (
                f"Epoch {epoch_index:03d} - CE: {training_cross_entropy:.4f} "
                f"- MSE: {training_mse:.4f} - TrainAcc: {training_accuracy:.4f} "
                f"- TestAcc: {test_accuracy:.4f}"
            )
            print(log_line)
            log_file.write(log_line + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train a neural network on MNIST.")
    parser.add_argument(
        "--output-name",
        default="training_log.txt",
        help="File name or path for the training log.",
    )
    parser.add_argument(
        "--activation-method",
        default="relu",
        choices=["relu", "sigmoid"],
        help="Activation function to use in hidden layers.",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=0.1,
        help="Learning rate used during training.",
    )
    parsed_args = parser.parse_args()
    main(
        parsed_args.output_name,
        parsed_args.activation_method,
        parsed_args.learning_rate,
    )
