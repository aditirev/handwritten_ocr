import os
import numpy as np
from PIL import Image

data_dir = "data/my_digits"
digits = [str(i) for i in range(10)]
X = []
y = []

for digit in digits:
    folder = os.path.join(data_dir, digit)
    if not os.path.isdir(folder):
        continue
    for file in os.listdir(folder):
        if not (file.endswith('.png') or file.endswith('.jpg') or file.endswith('.jpeg')):
            continue
        img_path = os.path.join(folder, file)
        img = Image.open(img_path).convert('L')  # Grayscale
        img = img.resize((28, 28))
        arr = np.array(img)
        arr = 255 - arr  # Invert: white background, black digit
        arr = arr / 255.0
        arr = arr.reshape(28, 28, 1)
        X.append(arr)
        y.append(int(digit))

X = np.array(X)
y = np.array(y)
np.save("models/my_X.npy", X)
np.save("models/my_y.npy", y)
print(f"✅ Preprocessed {X.shape[0]} images from my_digits and saved as models/my_X.npy, my_y.npy")