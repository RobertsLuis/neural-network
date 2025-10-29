import numpy as np

from .activations import (
    relu,
    relu_deriv,
    sigmoid,
    sigmoid_deriv,
    softmax,
)


_HIDDEN_ACTIVATIONS = {
    "relu": (relu, relu_deriv, lambda fan_in, fan_out: np.sqrt(2.0 / fan_in)),
    "sigmoid": (sigmoid, sigmoid_deriv, lambda fan_in, fan_out: np.sqrt(1.0 / fan_in)),
}


class NeuralNetwork:
    """Fully connected feedforward neural network implemented from scratch."""

    def __init__(self, layer_sizes, hidden_activation="sigmoid", seed=42):
        """Initialize network parameters and activation configuration."""
        if len(layer_sizes) < 2:
            raise ValueError(
                "layer_sizes must include at least input and output layers"
            )

        if hidden_activation not in _HIDDEN_ACTIVATIONS:
            raise ValueError(
                f"Unsupported hidden_activation '{hidden_activation}'. "
                f"Options: {list(_HIDDEN_ACTIVATIONS.keys())}"
            )

        self.layer_sizes = layer_sizes
        self.hidden_activation_name = hidden_activation

        (
            hidden_activation_function,
            hidden_activation_derivative_function,
            weight_scale_function,
        ) = _HIDDEN_ACTIVATIONS[hidden_activation]
        self.hidden_activation_function = hidden_activation_function
        self.hidden_activation_derivative_function = (
            hidden_activation_derivative_function
        )
        self.weight_scale_function = weight_scale_function
        self.output_activation_function = softmax

        random_generator = np.random.default_rng(seed)
        self.weight_matrices = []
        self.bias_vectors = []
        for layer_index in range(1, len(layer_sizes)):
            fan_in = layer_sizes[layer_index - 1]
            fan_out = layer_sizes[layer_index]
            if layer_index == len(layer_sizes) - 1:
                weight_stddev = np.sqrt(1.0 / fan_in)
            else:
                weight_stddev = self.weight_scale_function(fan_in, fan_out)
            self.weight_matrices.append(
                random_generator.normal(0.0, weight_stddev, size=(fan_out, fan_in))
            )
            self.bias_vectors.append(np.zeros((fan_out, 1)))

    def forward(self, input_batch):
        """Run a forward pass and return pre- and post-activation values."""
        activation_matrix = input_batch.T
        pre_activation_matrices, activation_matrices = [], [activation_matrix]
        for layer_index, (weight_matrix, bias_vector) in enumerate(
            zip(self.weight_matrices, self.bias_vectors)
        ):
            pre_activation_matrix = weight_matrix @ activation_matrix + bias_vector
            if layer_index == len(self.weight_matrices) - 1:
                activation_matrix = self.output_activation_function(
                    pre_activation_matrix
                )
            else:
                activation_matrix = self.hidden_activation_function(
                    pre_activation_matrix
                )
            pre_activation_matrices.append(pre_activation_matrix)
            activation_matrices.append(activation_matrix)
        return pre_activation_matrices, activation_matrices

    def backward(self, pre_activation_matrices, activation_matrices, target_batch):
        """Compute gradients of weights and biases via backpropagation."""
        batch_size = target_batch.shape[0]
        weight_gradients = [None] * len(self.weight_matrices)
        bias_gradients = [None] * len(self.bias_vectors)

        error_signal = (activation_matrices[-1] - target_batch.T) / batch_size

        for layer_index in reversed(range(len(self.weight_matrices))):
            weight_gradients[layer_index] = (
                error_signal @ activation_matrices[layer_index].T
            )
            bias_gradients[layer_index] = np.sum(error_signal, axis=1, keepdims=True)
            if layer_index != 0:
                activation_gradient = self.hidden_activation_derivative_function(
                    pre_activation_matrices[layer_index - 1]
                )
                error_signal = (
                    self.weight_matrices[layer_index].T @ error_signal
                ) * activation_gradient

        return weight_gradients, bias_gradients

    def step(self, weight_gradients, bias_gradients, learning_rate):
        """Apply a gradient descent step using the provided gradients."""
        for layer_index, (weight_gradient, bias_gradient) in enumerate(
            zip(weight_gradients, bias_gradients)
        ):
            self.weight_matrices[layer_index] -= learning_rate * weight_gradient
            self.bias_vectors[layer_index] -= learning_rate * bias_gradient
