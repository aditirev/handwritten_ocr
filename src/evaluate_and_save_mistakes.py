import numpy as np
import os
import shutil
import cv2
import re
from tensorflow.keras.models import load_model

# Make sure this points to your latest trained model
model = load_model('models/final_robust_digit_cnn.h5')

def get_label_from_filename(filename):
    # This extracts the *first digit* from the filename, e.g. "7 (2).jpg" → 7
    match = re.match(r"(\d)", filename)
    if match:
        return int(match.group(1))
    else:
        raise ValueError(f"Cannot extract digit from filename: {filename}")

input_folder = 'test_images'
output_folder = 'misclassified_images'
os.makedirs(output_folder, exist_ok=True)

correct = 0
total = 0

for fname in os.listdir(input_folder):
    if not fname.lower().endswith(('.png', '.jpg', '.jpeg')):
        continue

    true_label = get_label_from_filename(fname)
    img = cv2.imread(os.path.join(input_folder, fname), cv2.IMREAD_GRAYSCALE)
    img_resized = cv2.resize(img, (28, 28))
    img_resized = img_resized.astype('float32') / 255.0
    img_resized = img_resized.reshape(1, 28, 28, 1)

    probs = model.predict(img_resized)[0]
    pred = np.argmax(probs)
    total += 1

    if pred == true_label:
        correct += 1
    else:
        print(f"Misclassified: {fname}, Predicted={pred}, True={true_label}, Probs={probs.round(3)}")
        # Save/copy the misclassified image to the output folder
        shutil.copy(os.path.join(input_folder, fname), os.path.join(output_folder, fname))

print(f"\nAccuracy: {correct}/{total} = {100*correct/total:.2f}%")
print(f"Misclassified images saved in '{output_folder}'")