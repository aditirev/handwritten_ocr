import numpy as np
import os
from tensorflow.keras.datasets import mnist
from PIL import Image, ImageDraw
import random
from tqdm import tqdm

output_folder = "mnist_with_lines"
os.makedirs(output_folder, exist_ok=True)

# Load MNIST
(_, _), (X_test, y_test) = mnist.load_data()  # If you want test as well, change this to (X_train, y_train), (X_test, y_test)
(X_train, y_train), _ = mnist.load_data()

all_X = np.concatenate([X_train, X_test])
all_y = np.concatenate([y_train, y_test])

def add_random_lines(img_arr):
    img = Image.fromarray(img_arr)
    draw = ImageDraw.Draw(img)
    n_lines = random.randint(1, 2)  # 1 or 2 lines
    for _ in range(n_lines):
        y = random.randint(5, 22)  # somewhere not at the very edge
        draw.line([(0, y), (27, y)], fill=random.randint(120,180), width=random.randint(1,2))
    return np.array(img)

print(f"Augmenting {len(all_X)} MNIST images with ruled lines...")
for i, (img_arr, label) in enumerate(tqdm(zip(all_X, all_y), total=len(all_X))):
    img_with_lines = add_random_lines(img_arr)
    fname = f"{label}_{i}.png"
    Image.fromarray(img_with_lines).save(os.path.join(output_folder, fname))

print(f"Done! {len(all_X)} images saved in {output_folder}/")