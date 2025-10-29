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
    def __init__(self, layer_sizes, hidden_activation="sigmoid", seed=42):
        if len(layer_sizes) < 2:
            raise ValueError("layer_sizes precisa ter pelo menos entrada e saída")

        if hidden_activation not in _HIDDEN_ACTIVATIONS:
            raise ValueError(
                f"hidden_activation '{hidden_activation}' não suportada; "
                f"opções: {list(_HIDDEN_ACTIVATIONS.keys())}"
            )

        self.layer_sizes = layer_sizes
        self.hidden_activation_name = hidden_activation

        act_fn, act_deriv, scale_fn = _HIDDEN_ACTIVATIONS[hidden_activation]
        self.hidden_activation = act_fn
        self.hidden_activation_deriv = act_deriv
        self.weight_scale_fn = scale_fn
        self.output_activation = softmax

        rng = np.random.default_rng(seed)
        self.W = []
        self.b = []
        for idx in range(1, len(layer_sizes)):
            fan_in = layer_sizes[idx - 1]
            fan_out = layer_sizes[idx]
            if idx == len(layer_sizes) - 1:
                scale = np.sqrt(1.0 / fan_in)
            else:
                scale = self.weight_scale_fn(fan_in, fan_out)
            self.W.append(rng.normal(0.0, scale, size=(fan_out, fan_in)))
            self.b.append(np.zeros((fan_out, 1)))

    def forward(self, X):
        A = X.T
        Zs, As = [], [A]
        for idx, (W, b) in enumerate(zip(self.W, self.b)):
            Z = W @ A + b
            if idx == len(self.W) - 1:
                A = self.output_activation(Z)
            else:
                A = self.hidden_activation(Z)
            Zs.append(Z)
            As.append(A)
        return Zs, As

    def backward(self, Zs, As, Y):
        batch_size = Y.shape[0]
        dW = [None] * len(self.W)
        db = [None] * len(self.b)

        delta = (As[-1] - Y.T) / batch_size

        for l in reversed(range(len(self.W))):
            dW[l] = delta @ As[l].T
            db[l] = np.sum(delta, axis=1, keepdims=True)
            if l != 0:
                activation_grad = self.hidden_activation_deriv(Zs[l - 1])
                delta = (self.W[l].T @ delta) * activation_grad

        return dW, db

    def step(self, dW, db, lr):
        for i in range(len(self.W)):
            self.W[i] -= lr * dW[i]
            self.b[i] -= lr * db[i]
