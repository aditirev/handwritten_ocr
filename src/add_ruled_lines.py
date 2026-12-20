import os
import glob
import cv2
import numpy as np
from tqdm import tqdm

input_folder = "data/my_digits"
output_folder = "data/my_digits_with_lines"
os.makedirs(output_folder, exist_ok=True)

# Acceptable file extensions
img_exts = ('.png', '.jpg', '.jpeg')

# Find all images recursively
image_paths = []
for d in os.listdir(input_folder):
    digit_folder = os.path.join(input_folder, d)
    if os.path.isdir(digit_folder):
        for f in os.listdir(digit_folder):
            if f.lower().endswith(img_exts):
                image_paths.append(os.path.join(digit_folder, f))

print(f"Found {len(image_paths)} images to process.")

def add_ruled_lines(img, num_lines=2, thickness=2):
    h, w = img.shape[:2]
    for _ in range(num_lines):
        y = np.random.randint(int(h*0.2), int(h*0.9))
        color = (0, 0, 0) if len(img.shape) == 3 else 0
        cv2.line(img, (0, y), (w, y), color, thickness)
    return img

for img_path in tqdm(image_paths):
    img = cv2.imread(img_path)
    if img is None:
        print(f"Could not read: {img_path}")
        continue
    img_with_lines = add_ruled_lines(img)
    digit = os.path.basename(os.path.dirname(img_path))
    img_name = os.path.basename(img_path)
    out_path = os.path.join(output_folder, f"{digit}_{img_name}")
    cv2.imwrite(out_path, img_with_lines)

print(f"Done! All images with ruled lines saved in: {output_folder}")