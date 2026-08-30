import numpy as np
from losses import LOSSES, softmax_cross_entropy_derivative
from optimiser import SGD, OPTIMISERS


class NeuralNetwork:
    def __init__(self, layers, loss="mse", optimiser=None, learning_rate=0.1):
        self.layers = layers
        self.loss_name = loss
        self.loss_fn, self.loss_derivative_fn = LOSSES[loss]
        self.optimiser = optimiser if optimiser is not None else SGD(learning_rate=learning_rate)
        # if none use SGD


        self._uses_softmax_cce = (
            loss == "categorical_cross_entropy"
            and layers[-1].activation_name == "softmax"
        ) #bool

    def forward(self, X, training=True):
        """
        Run input through every layer in sequence. 
        """
        A = X
        for layer in self.layers:
            A = layer.forward(A, training=training)
        return A

    def compute_loss(self, y_pred, y_true):
        loss = self.loss_fn(y_pred, y_true)


        for layer in self.layers:
            l2_lambda = getattr(layer, "l2_lambda", 0.0) 
            if l2_lambda > 0.0:
                loss += 0.5 * l2_lambda *   np.sum(layer.W ** 2)



        return loss



    def backward(self, y_pred, y_true):
        if self._uses_softmax_cce:
            grad = softmax_cross_entropy_derivative(y_pred, y_true)
        else:
            grad = self.loss_derivative_fn(y_pred, y_true)

        #walk backward through layers, each returning the gradient
        # to feed into the previous layer.
        for layer in reversed(self.layers):
            grad = layer.backward(grad)

    def update_params(self):
        
        self.optimiser.step(self.layers)

    def train_step(self, X_batch, y_batch):
        """One full step: forward -> loss -> backward -> update"""
        y_pred = self.forward(X_batch, training=True)
        loss = self.compute_loss(y_pred, y_batch)
        self.backward(y_pred, y_batch)
        self.update_params()
        return loss

    def fit(self, X, y, epochs=1000, batch_size=None, verbose=True, print_every=100):
        """
         training loop. If batch_size is None, trains on the full
        dataset each epoch
        """
        n_samples = X.shape[0]
        batch_size = batch_size or n_samples
        history = []

        for epoch in range(epochs):
            #  shuffle each epoch so batches aren't always the same order
            permutation = np.random.permutation(n_samples)
            X_shuffled = X[permutation]
            y_shuffled = y[permutation]
            epoch_loss=0.0
            n_batches=0


            for start in range(0, n_samples, batch_size):
                end = start + batch_size
                X_batch = X_shuffled[start:end]
                y_batch = y_shuffled[start:end]
                epoch_loss += self.train_step(X_batch, y_batch)
                n_batches += 1

            epoch_loss /= n_batches #average over batches
            history.append(epoch_loss)

            if verbose and epoch % print_every == 0:
                print(f"Epoch {epoch:5d}     loss: {epoch_loss:.6f}")

        return history

    def predict(self, X):
        return self.forward(X, training=False)

    def get_all_params(self):

        return [layer.get_params() for layer in self.layers]

    def get_all_grads(self):

        return [layer.get_grads() for layer in self.layers]
