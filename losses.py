"""
Loss functions and their derivatives with respect to the predictions(y_pred).
 Starting point for backprop
"""
import numpy as np


def mse(y_pred, y_true):
    return np.mean((y_pred - y_true) ** 2)


def mse_derivative(y_pred, y_true):
    n = y_true.shape[0]
    return (2 / n) * (y_pred - y_true)


def binary_cross_entropy(y_pred, y_true):
    eps = 1e-12  #avoid 0
    y_pred = np.clip(y_pred, eps, 1 - eps)

    return -np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))


def binary_cross_entropy_derivative(y_pred, y_true):
    eps = 1e-12 
    y_pred = np.clip(y_pred, eps, 1 - eps)
    n = y_true.shape[0]
    return (1 / n) * (-(y_true / y_pred) + (1 - y_true) / (1 - y_pred))


def categorical_cross_entropy(y_pred, y_true):
    """
    y_true is one hot, (batch_size, num_classes).
    """
    eps = 1e-12
    y_pred = np.clip(y_pred, eps, 1 - eps)
    return -np.mean(np.sum(y_true *   np.log(y_pred), axis=1)) 


def softmax_cross_entropy_derivative(y_pred, y_true):

    n = y_true.shape[0]
    return (y_pred - y_true)/n


LOSSES = {

    "mse": (mse, mse_derivative),
    "binary_cross_entropy": (binary_cross_entropy, binary_cross_entropy_derivative),
    "categorical_cross_entropy": (categorical_cross_entropy, None), #use softmax derivattive
}
