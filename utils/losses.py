import numpy as np


def mse(y_pred, y_true):
    return np.mean((y_pred - y_true) ** 2)


def mse_deriv(y_pred, y_true):
    return 2.0 * (y_pred - y_true) / y_true.shape[0]


def cross_entropy(y_pred, y_true, eps=1e-12):
    clipped = np.clip(y_pred, eps, 1.0 - eps)
    log_likelihood = -np.sum(y_true * np.log(clipped), axis=1)
    return np.mean(log_likelihood)
