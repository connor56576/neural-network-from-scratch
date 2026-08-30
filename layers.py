"""
dense = a single neuron computes: z = w . x + b, then a = activation(z)
A dense layer is just many neurons stacked together, computed as one
matrix multiplication for the whole batch at once

    Z = X . W + b
    A = activation(Z)

"""

import numpy as np
from activations import ACTIVATIONS, RELU_FAMILY


class Dense:
    def __init__(self, input_dim,output_dim, activation="relu", l2_lambda=0.0):
        """
        input_dim: number of inputs coming into this layer (= neurons in prev layer)\n
        output_dim: number of neurons in THIS layer\n
        activation: string key for activations.ACTIVATIONS\n
        l2_lambda:L2 weight decay strength for layer's weights.
                
        """
        self.input_dim = input_dim
        self.output_dim =  output_dim
        self.activation_name = activation
        self.activation_fn, self.activation_derivative_fn = ACTIVATIONS[activation]
        self.l2_lambda = l2_lambda



        #He initialisation
        #scaled more for relu because relu zeros out half inputs on average so needs compensation 
        if activation in RELU_FAMILY:
            scale = np.sqrt(2.0 / input_dim) #bigger
        else:
            scale = np.sqrt(1.0 / input_dim)

        #weight
        self.W = np.random.randn(input_dim, output_dim) * scale
        #bias
        self.b = np.zeros((1, output_dim))

        #needed during backword()
        self.X = None # input to this layer
        self.Z = None #pre activation
        self.A = None # post activation 

        #gradients used during backward, read by  optimiser
        self.dW = None
        self.db = None

    def forward(self, X, training=True):
        self.X=X
        self.Z = X @ self.W + self.b # @ is matrix multiplication
        self.A = self.activation_fn(self.Z)
        return self.A

    def backward(self, dA):
        """
        dA = gradient of loss

        stores self.dW, self.db (gradients for the optimiser),
        and returns dX: gradient of input, which becomes
        dA for the previous layer. Basically chain rule 
        """
        if self.activation_name == "softmax":
            #da is already dz
            dZ = dA
        else:
            dZ = dA * self.activation_derivative_fn(self.Z)

        #double avergage? check
        self.dW = self.X.T @ dZ
        self.db = np.sum(dZ, axis=0, keepdims=True)


       #weight decay to prevent overfitting
        if self.l2_lambda > 0.0:
            self.dW += self.l2_lambda * self.W




        dX = dZ @ self.W.T


        return dX

    def get_params(self): # optimiser
        return {"W": self.W, "b": self.b}

    def get_grads(self):
        return {"W": self.dW, "b": self.db}







class Dropout:
    """
    Randomly zeroes out some of inputs to prevent
    overfitting.

    doesn't learn so getters are empty
    """

    def __init__(self, rate=0.5):
        assert 0.0 <= rate < 1.0, "dropout rate must be between 0 and 1"
        self.rate = rate
        self.mask = None

    def forward(self, X, training=True):
        if training and self.rate > 0.0:
            keep_prob = 1.0 -  self.rate 
            self.mask = (np.random.rand(*X.shape) < keep_prob) / keep_prob
            return X * self.mask
        else:
            self.mask = None
            return X

    def backward(self, dA):
        if self.mask is not None:
            return dA * self.mask
        return dA

    

    def get_params(self):
        return {}

    def get_grads(self):
        return {}
