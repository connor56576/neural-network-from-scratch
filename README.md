# Neural Network from Scratch

A small feed-forward neural network library built with only NumPy. It implements
forward/backward propagation, several activation and loss functions, dropout, L2
weight decay, and two optimisers (SGD with momentum, and Adam)from scratch.

## Requirements

- Python 3.8+
- NumPy

```bash
pip install -r requirements.txt
```

## Running the examples

```bash
python main.py
```

This runs two demos:

1. **XOR**: a 2-4-1 network with `leaky_relu` + `sigmoid`, trained with Adam and
   binary cross-entropy. Learns the classic non-linearly-separable XOR function.
2. **3-class blob classification**: a deeper network with `relu` hidden layers,
   dropout, L2 regularisation, and a `softmax` output trained with categorical
   cross-entropy. Prints test set accuracy on an 80/20 split.


### Available options for now

- **Activations:** `"sigmoid"`, `"relu"`, `"leaky_relu"`, `"elu"`, `"tanh"`, `"softmax"`
- **Losses:** `"mse"`, `"binary_cross_entropy"`, `"categorical_cross_entropy"`
- **Optimisers:** `SGD(learning_rate, momentum)`, `Adam(learning_rate, beta1, beta2, epsilon)`

When `categorical_cross_entropy` is paired with a `softmax` output layer, the
network uses the simplified `(y_pred - y_true)` gradient automatically.

## How it works

- `Dense.forward` computes `Z = X @ W + b` then `A = activation(Z)`, caching the
  intermediates needed for backprop.
- `NeuralNetwork.backward` starts from the loss derivative and walks the layers in
  reverse, each layer applying the chain rule and passing the gradient back.
- Weights use He initialisation (scaled up for ReLU family).
- `fit` shuffles the data each epoch and supports optional mini-batching via
  `batch_size`.


## License

MIT
