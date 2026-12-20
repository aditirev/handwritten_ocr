import os
import numpy as np
from PIL import Image
from tqdm import tqdm

input_folder = "data/my_digits_with_lines"
img_size = 28

X, y = [], []

for fname in tqdm(os.listdir(input_folder)):
    if not (fname.endswith('.png') or fname.endswith('.jpg') or fname.endswith('.jpeg')):
        continue
    label = int(fname.split("_")[0])  # label is before first underscore
    path = os.path.join(input_folder, fname)
    img = Image.open(path).convert("L")
    img = img.resize((img_size, img_size))
    arr = np.array(img)
    arr = 255 - arr  # invert so digit is white (MNIST-style)
    arr = arr / 255.0
    X.append(arr)
    y.append(label)

X = np.array(X).reshape(-1, img_size, img_size, 1)
y = np.array(y)

np.save("models/my_with_lines_X.npy", X)
np.save("models/my_with_lines_y.npy", y)

print(f"✅ Preprocessed {len(X)} images from my_digits_with_lines and saved as models/my_with_lines_X.npy, my_with_lines_y.npy")