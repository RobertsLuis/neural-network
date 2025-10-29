import numpy as np


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def sigmoid_deriv(x):
    s = sigmoid(x)
    return s * (1.0 - s)


def relu(x):
    return np.maximum(0.0, x)


def relu_deriv(x):
    return (x > 0).astype(x.dtype)


def softmax(x):
    shifted = x - np.max(x, axis=0, keepdims=True)
    exp_shifted = np.exp(shifted)
    return exp_shifted / np.sum(exp_shifted, axis=0, keepdims=True)
