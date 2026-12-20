import numpy as np
from tensorflow.keras.datasets import mnist

(x_train, y_train), (x_test, y_test) = mnist.load_data()
X = np.concatenate([x_train, x_test]).reshape(-1, 28, 28, 1)
y = np.concatenate([y_train, y_test])

np.save('models/mnist_X.npy', X)
np.save('models/mnist_y.npy', y)

print("✅ MNIST NPYs saved in models/")