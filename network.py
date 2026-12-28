import numpy as np

sizes = [784, 128, 10]
n_layers = len(sizes)

W = [None] + [(np.random.randn(sizes[i - 1], sizes[i]) / np.sqrt(sizes[i - 1])).astype(np.float32) for i in range(1, n_layers)]
b = [np.zeros(size, np.float32) for size in sizes]
z = [np.zeros(size, np.float32) for size in sizes]
a = [np.zeros(size, np.float32) for size in sizes]

def save(path):
    data = {}
    for i in range(1, n_layers):
        data[f"W{i}"] = W[i]
        data[f"b{i}"] = b[i]
    np.savez(path, **data)

def load(path):
    data = np.load(path)
    for i in range(1, n_layers):
        W[i] = data[f"W{i}"]
        b[i] = data[f"b{i}"]

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def sigmoid_prime(a):      # a = sigmoid(z)
    return a * (1 - a)

def forward(images):
    a[0] = images.astype(np.float32) / 255
    for i in range(1, n_layers):
        z[i] = a[i - 1] @ W[i] + b[i]
        a[i] = sigmoid(z[i])

    return np.argmax(a[-1], axis = -1)

def backward(images, labels, lr):
    m = len(images)

    forward(images)

    y = np.zeros((m, sizes[-1]), np.float32)
    y[np.arange(m), labels] = 1

    blame = [np.zeros_like(x) for x in a]
    blame[-1] = a[-1] - y
    for i in range(n_layers - 1, 0, -1):
        if (i > 1):
            blame[i - 1] = (blame[i] @ W[i].T) * sigmoid_prime(a[i - 1])

        grad_W = a[i - 1].T @ blame[i] / m
        grad_b = blame[i].sum(axis = 0) / m
        W[i] -= lr * grad_W
        b[i] -= lr * grad_b
