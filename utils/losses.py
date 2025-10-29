import numpy as np


def mse(predicted_outputs, target_outputs):
    """Compute mean squared error between predicted and target outputs."""
    return np.mean((predicted_outputs - target_outputs) ** 2)


def mse_deriv(predicted_outputs, target_outputs):
    """Compute derivative of mean squared error with respect to predictions."""
    return 2.0 * (predicted_outputs - target_outputs) / target_outputs.shape[0]


def cross_entropy(predicted_probabilities, target_probabilities, epsilon=1e-12):
    """Compute mean cross-entropy between predicted and target probability distributions."""
    clipped_probabilities = np.clip(predicted_probabilities, epsilon, 1.0 - epsilon)
    log_likelihood = -np.sum(
        target_probabilities * np.log(clipped_probabilities), axis=1
    )
    return np.mean(log_likelihood)
