import cv2
import numpy as np

def preprocess_digit_for_mnist(image_path):
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Couldn't read image: {image_path}")
    # Binarize
    _, img_bin = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    coords = cv2.findNonZero(img_bin)
    if coords is None:
        raise ValueError("No digit found in image")
    x, y, w, h = cv2.boundingRect(coords)
    digit = img_bin[y:y+h, x:x+w]
    digit_resized = cv2.resize(digit, (20, 20), interpolation=cv2.INTER_AREA)
    pad_top = (28 - 20) // 2
    pad_bottom = 28 - 20 - pad_top
    pad_left = (28 - 20) // 2
    pad_right = 28 - 20 - pad_left
    digit_padded = np.pad(digit_resized, ((pad_top, pad_bottom), (pad_left, pad_right)), mode='constant', constant_values=0)
    digit_norm = digit_padded.astype('float32') / 255.0
    digit_norm = digit_norm.reshape(1, 28, 28, 1)
    return digit_norm