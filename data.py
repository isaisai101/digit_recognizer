import numpy as np

with open("train-labels.idx1-ubyte", "rb") as f:
    data = f.read()
labels = np.frombuffer(data, dtype=np.uint8, offset=8)

with open("train-images.idx3-ubyte", "rb") as f:
    data = f.read()
images = np.frombuffer(data, dtype=np.uint8, offset=16).reshape(-1, 784)

with open("t10k-labels.idx1-ubyte", "rb") as f:
    data = f.read()
test_labels = np.frombuffer(data, dtype=np.uint8, offset=8)

with open("t10k-images.idx3-ubyte", "rb") as f:
    data = f.read()
test_images = np.frombuffer(data, dtype=np.uint8, offset=16).reshape(-1, 784)