
import numpy as np
from layers import Dense, Dropout
from network import NeuralNetwork
from optimiser import SGD, Adam

np.random.seed(5)


def xor_example():
    print("Example 1: XOR, trained with Adam\n")
    

    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]],  dtype = float)
    y = np.array([[0], [1], [1], [0]], dtype=float)

    layers = [
        Dense(input_dim=2, output_dim=4, activation="leaky_relu"),
        Dense(input_dim=4, output_dim=1, activation="sigmoid"),
    ]
    net = NeuralNetwork(layers, loss="binary_cross_entropy", optimiser=Adam(learning_rate=0.05)) # 0.01?##

    
    #train
    net.fit(X, y, epochs=1000, print_every=100)


    for inputs, pred, true in zip(X, net.predict(X), y):
        print(f"input={inputs} - predicted={pred[0]:.4f} (true={true[0]})")





def make_blobs(n_per_class=50, n_classes=3, spread=0.6, seed=0):
    """
    example code to make blobs
    n_classes Gaussian clusters arranged in a circle, 
    Returns X (n_samples, 2) and y_onehot (n_samples, n_classes).
    """
    rng = np.random.RandomState(seed)
    X, labels = [], []


    for c in range(n_classes): # code for generating points in a circle
        angle = 2 *np.pi*c/ n_classes
        center = np.array([np.cos(angle), np.sin(angle)]) * 3
        points = center + rng.randn(n_per_class, 2) * spread
        X.append(points)
        labels.extend([c] * n_per_class)


    X = np.vstack(X)
    labels = np.array(labels)
    y_onehot = np.eye(n_classes)[labels]

    #shuffle so classes are not grouped in order
    perm = rng.permutation(len(X))
    return X[perm], y_onehot[perm]





def multiclass_example():
    
    print("\nExample 2: 3 class classification (softmax + CCE + dropout + L2)\n")


    X, y = make_blobs(n_per_class=40, n_classes=3, seed=1)

    #train/test split 80/20
    split = int(0.8 * len(X))
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]





    layers = [
        Dense(input_dim=2, output_dim=16, activation="relu", l2_lambda=0.001),
        Dropout(rate=0.2),
        Dense(input_dim=16, output_dim=16, activation="relu", l2_lambda=0.001),
        Dropout(rate=0.2),
        Dense(input_dim=16, output_dim=3, activation="softmax"),
    ]
    net = NeuralNetwork(layers,loss="categorical_cross_entropy", optimiser=Adam(learning_rate=0.01))

    
    net.fit(X_train, y_train, epochs=500, print_every=50)


    test_preds = net.predict(X_test)
    predicted_classes=np.argmax(test_preds, axis=1)
    true_classes = np.argmax(y_test, axis=1)
    accuracy  =  np.mean(predicted_classes==true_classes)
    print(f"\nTest accuracy: {accuracy:.2%}")






if __name__ == "__main__":
    xor_example()
    multiclass_example()
