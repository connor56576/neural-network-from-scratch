import numpy as np


class SGD:
    """
    Stochastic Gradient Descent, with optional momentum.

    Plain SGD (momentum=0):  W -= lr * dW only ever looks at the current gradient.

    With momentum: we keep an exponential moving average of past gradients 
    and step using that instead. This damps oscillation and keeps moving in 
    directions that have been consistently downhill, which speeds up convergence.
    Common value: momentum=0.9.
    """

    def __init__(self, learning_rate=0.1, momentum=0.0):
        self.learning_rate = learning_rate
        self.momentum = momentum
        self._velocity = {}  

    def step(self, layers):
        for layer in layers:
            params = layer.get_params()
            grads = layer.get_grads()
            if not params:#dropout
                continue

            key = id(layer)
            if key not in self._velocity:
                self._velocity[key] = {
                    name: np.zeros_like(p) for name, p in params.items()
                }
            v = self._velocity[key] #velocity for each param

            for name in params:
                v[name] = self.momentum * v[name] - self.learning_rate * grads[name]
                params[name] += v[name]  #updates weights and biases in palce


class Adam:
    """
     Uses Momentum like SGD, plus a second moment that keeps track of the 
     running average of squared gradients.  This allows Adam to adaptively scale the 
     learning rate for each parameter based on how large/small.


    Common values: beta1=0.9, beta2=0.999, epsilon=1e-8
    """

    def __init__(self, learning_rate=0.001, beta1=0.9, beta2=0.999, epsilon=1e-8):
        self.learning_rate = learning_rate
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon
        self._m = {}  # mean of gradients
        self._v = {}  #mean of squared gradients
        self._t = 0   # timestep for bias correction

    def step(self, layers):
        self._t += 1

        for layer in layers:
            params = layer.get_params()
            grads = layer.get_grads()
            if not params: # dropout
                continue

            

            key = id(layer)
            if key not in self._m:
                self._m[key] = {name: np.zeros_like(p) for name, p in params.items()}
                self._v[key] = {name: np.zeros_like(p) for name, p in params.items()}
            m, v = self._m[key], self._v[key] # same

            for name in params:
                g = grads[name]
                #update averages
                m[name] = self.beta1 * m[name] + (1 - self.beta1) * g #
                v[name] = self.beta2 * v[name] + (1 - self.beta2) * (g ** 2)

                #bias corrected
                m_hat = m[name]/ (1 - self.beta1  ** self._t)
                v_hat = v[name]/ (1 - self.beta2  ** self._t)

                params[name] -= self.learning_rate * m_hat / (np.sqrt(v_hat) + self.epsilon) 


OPTIMISERS = {
    "sgd": SGD,
    "adam": Adam,
}
