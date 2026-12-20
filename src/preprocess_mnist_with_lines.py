import os
import numpy as np
from PIL import Image
from tqdm import tqdm

input_folder = "mnist_with_lines"
X = []
y = []

files = sorted([f for f in os.listdir(input_folder) if f.endswith('.png')])

for fname in tqdm(files):
    label = int(fname.split("_")[0])
    img = Image.open(os.path.join(input_folder, fname)).convert('L').resize((28,28))
    arr = np.array(img)
    arr = 255 - arr  # Invert so digits are white on black, like MNIST
    arr = arr / 255.0
    arr = arr.reshape(28,28,1)
    X.append(arr)
    y.append(label)

X = np.array(X, dtype=np.float32)
y = np.array(y, dtype=np.int32)

np.save("models/mnist_with_lines_X.npy", X)
np.save("models/mnist_with_lines_y.npy", y)

print(f"✅ Saved: {X.shape} images to models/mnist_with_lines_X.npy and {y.shape} labels to models/mnist_with_lines_y.npy")