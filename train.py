import numpy as np
from data import images, labels
from network import forward, backward, save

lr = 1
lr_decay = 1
epochs = 50
batch_size = 64

for epoch in range(epochs):
    order = np.random.permutation(len(images))
    images = images[order]
    labels = labels[order]

    for start in range(0, len(images), batch_size):
        end = start + batch_size
        backward(images[start:end], labels[start:end], lr)
    lr *= lr_decay

    correct = 0
    for start in range(0, len(images), batch_size):
        end = start + batch_size
        correct += np.sum(forward(images[start:end]) == labels[start:end])

    print(epoch, correct / len(images))
    save("last_model.npz")
