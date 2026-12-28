import numpy as np
from data import test_images, test_labels
from network import forward, load

load("model.npz")

print("test accuracy:", np.mean(forward(test_images) == test_labels))