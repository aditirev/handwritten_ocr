import numpy as np

images = np.load("models/images.npy")
labels = np.load("models/labels.npy")

print("Images shape:", images.shape)
print("Labels shape:", labels.shape)
print("Sample labels:", labels[:5])