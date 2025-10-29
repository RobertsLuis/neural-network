import os

import numpy as np

from utils.losses import cross_entropy, mse
from utils.mnist_loader import load_mnist
from utils.neural_network import NeuralNetwork


def accuracy(predictions, targets):
    return np.mean(np.argmax(predictions, axis=1) == np.argmax(targets, axis=1))


def main():
    X_tr, Y_tr, X_te, Y_te = load_mnist("datasets")
    net = NeuralNetwork(layer_sizes=[784, 128, 64, 32, 16, 10], hidden_activation="sigmoid")
    lr, epochs, batch = 0.1, 30, 128

    log_path = os.path.join("output", "training_log.txt")
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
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
    main()
