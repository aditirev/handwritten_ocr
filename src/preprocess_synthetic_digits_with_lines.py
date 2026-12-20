import os
import numpy as np
import cv2
from tqdm import tqdm

input_folder = "realistic_digits_with_lines"  # Or adjust if different
output_X = "models/real_with_lines_X.npy"
output_y = "models/real_with_lines_y.npy"

images = []
labels = []

for fname in tqdm(os.listdir(input_folder)):
    if fname.lower().endswith(('.png', '.jpg', '.jpeg')):
        # label is the first character in the filename: "5_100.png" => 5
        label = int(fname.split("_")[0])
        img_path = os.path.join(input_folder, fname)
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        img = cv2.resize(img, (28, 28))
        img = img.astype('float32') / 255.0
        images.append(img)
        labels.append(label)

images = np.array(images)[..., None]  # add channel dim
labels = np.array(labels)
np.save(output_X, images)
np.save(output_y, labels)
print(f"✅ Saved {images.shape} images to {output_X} and {output_y}")