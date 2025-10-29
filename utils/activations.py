import numpy as np


def sigmoid(input_values):
    """Compute the sigmoid activation for the given input values."""
    return 1.0 / (1.0 + np.exp(-input_values))


def sigmoid_deriv(pre_activation_values):
    """Compute the derivative of the sigmoid activation."""
    sigmoid_values = sigmoid(pre_activation_values)
    return sigmoid_values * (1.0 - sigmoid_values)


def relu(input_values):
    """Compute the ReLU activation for the given input values."""
    return np.maximum(0.0, input_values)


def relu_deriv(pre_activation_values):
    """Compute the derivative of the ReLU activation."""
    return (pre_activation_values > 0).astype(pre_activation_values.dtype)


def softmax(input_values):
    """Compute the softmax activation across columns of the input matrix."""
    shifted_values = input_values - np.max(input_values, axis=0, keepdims=True)
    exponentiated_values = np.exp(shifted_values)
    return exponentiated_values / np.sum(exponentiated_values, axis=0, keepdims=True)
