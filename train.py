import argparse
import os

import numpy as np

from utils.losses import cross_entropy, mse
from utils.mnist_loader import load_mnist
from utils.neural_network import NeuralNetwork


def accuracy(predictions, targets):
    return np.mean(np.argmax(predictions, axis=1) == np.argmax(targets, axis=1))


def resolve_log_path(output_name):
    if os.path.isabs(output_name):
        log_path = output_name
    else:
        log_path = os.path.join("output", output_name)

    log_dir = os.path.dirname(log_path) or "."
    os.makedirs(log_dir, exist_ok=True)
    return log_path


def main(output_name, activation_method, learning_rate):
    X_tr, Y_tr, X_te, Y_te = load_mnist("datasets")
    net = NeuralNetwork(
        layer_sizes=[784, 128, 64, 32, 16, 10],
        hidden_activation=activation_method,
    )
    lr, epochs, batch = learning_rate, 30, 128

    log_path = resolve_log_path(output_name)
    with open(log_path, "w") as log:
        for ep in range(1, epochs + 1):
            idx = np.random.permutation(X_tr.shape[0])
            Xb, Yb = X_tr[idx], Y_tr[idx]
            for i in range(0, Xb.shape[0], batch):
                X_mb = Xb[i : i + batch]
                Y_mb = Yb[i : i + batch]
                Zs, As = net.forward(X_mb)
                dW, db = net.backward(Zs, As, Y_mb)
                net.step(dW, db, lr)

            _, As_tr = net.forward(X_tr)
            train_probs = As_tr[-1].T
            train_ce = cross_entropy(train_probs, Y_tr)
            train_mse = mse(train_probs, Y_tr)
            train_acc = accuracy(train_probs, Y_tr)

            _, As_te = net.forward(X_te)
            test_probs = As_te[-1].T
            test_acc = accuracy(test_probs, Y_te)

            line = (
                f"Epoch {ep:03d} - CE: {train_ce:.4f} - MSE: {train_mse:.4f} "
                f"- TrainAcc: {train_acc:.4f} - TestAcc: {test_acc:.4f}"
            )
            print(line)
            log.write(line + "\n")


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
    args = parser.parse_args()
    main(args.output_name, args.activation_method, args.learning_rate)
