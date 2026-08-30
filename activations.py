"""
Activation functions and their derivatives.

Each activation function takes a numpy array of pre activation values z,
and returns the activated output.Each derivative function takes
the same input z and returns dA/dZ, used during backprop
"""

import numpy as np


def sigmoid(z):
    #limits values to avoid overflow
    z = np.clip(z, -500, 500)
    return 1 / (1 + np.exp(-z))

def sigmoid_derivative(z):
    s = sigmoid(z)
    return s * (1 - s) #yes this is an actual identiy somehow


def relu(z):
    return np.maximum(0, z)

def relu_derivative(z):
    return (z > 0).astype(float)


def tanh(z):
    return np.tanh(z)


def tanh_derivative(z):
    return 1 - np.tanh(z) ** 2


def softmax(z):
    #shifted for stability 
    shifted = z - np.max(z, axis=1, keepdims=True)
    exp_z = np.exp(shifted)
    return exp_z / np.sum(exp_z, axis=1, keepdims=True)

#softmax derivative is in losses.py as its mainly used with cross entropy loss
#which allows for shortcut derivative thats much simpler

def leaky_relu(z, alpha=0.01):
   #same as relu but because of relus derivative beineg 0 for negative values, 
   #small gradient is kept alive which helps dying relu problem
    return np.where(z > 0, z, alpha * z)

def leaky_relu_derivative(z, alpha=0.01):
    return np.where(z>0, 1.0, alpha)


def elu(z, alpha=1.0):
    #another fix for dying relu, smoothes out negative values which keeps a gradient
    return np.where(z > 0, z, alpha * (np.exp(z) - 1))


def elu_derivative(z, alpha=1.0):
    return np.where(z > 0, 1.0, alpha * np.exp(z))




#easier to pass
ACTIVATIONS = {
    "sigmoid": (sigmoid, sigmoid_derivative),
    "relu": (relu, relu_derivative),
    "leaky_relu": (leaky_relu, leaky_relu_derivative),
    "elu": (elu, elu_derivative),
    "tanh": (tanh, tanh_derivative),
    "softmax": (softmax, None),  #mentioned above
}

RELU_FAMILY ={"relu", "leaky_relu", "elu"}
