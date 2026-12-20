import os
import numpy as np
import cv2

input_folder = "realistic_digits"
output_X = []
output_y = []

for fname in os.listdir(input_folder):
    if fname.endswith('.png'):
        label = int(fname.split('_')[0])   # Get digit from filename (e.g., 5_123.png -> 5)
        img_path = os.path.join(input_folder, fname)
        img = cv2.imread(img_path)
        if img is None:
            print(f"Could not read {img_path}")
            continue

        # Convert to grayscale
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # Binarize (invert for white digits on black, skip invert for black digits on white)
        _, bin_img = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

        # Find bounding box of digit
        coords = cv2.findNonZero(bin_img)
        x, y, w, h = cv2.boundingRect(coords)
        digit_crop = bin_img[y:y+h, x:x+w]

        # Resize to 20x20 and pad to 28x28
        digit_resized = cv2.resize(digit_crop, (20, 20), interpolation=cv2.INTER_AREA)
        digit_padded = np.pad(
            digit_resized,
            ((4, 4), (4, 4)),
            'constant',
            constant_values=0
        )

        # Normalize to 0-1 and expand dims for channel
        digit_norm = digit_padded.astype('float32') / 255.0
        digit_norm = np.expand_dims(digit_norm, axis=-1)
        output_X.append(digit_norm)
        output_y.append(label)

output_X = np.array(output_X)
output_y = np.array(output_y)
print("✅ Processed images:", output_X.shape)

np.save("models/real_X.npy", output_X)
np.save("models/real_y.npy", output_y)
print("✅ Saved as models/real_X.npy and models/real_y.npy")
