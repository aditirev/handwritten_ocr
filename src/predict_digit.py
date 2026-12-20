import numpy as np
import cv2
import os
from tensorflow.keras.models import load_model

model = load_model('models/final_robust_digit_cnn.h5')

def preprocess_img(path):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    img = cv2.resize(img, (28, 28))
    img = 255 - img  # invert if needed, comment this if your digits are black on white
    img = img.astype('float32') / 255.0
    img = img.reshape(1, 28, 28, 1)
    return img

folder = "test_images"
for fname in sorted(os.listdir(folder)):
    if fname.lower().endswith(('.png', '.jpg', '.jpeg')):
        x = preprocess_img(os.path.join(folder, fname))
        probs = model.predict(x)[0]  # Get probabilities
        pred = np.argmax(probs)
        print(f"{fname}: Predicted = {pred}, Probabilities = {probs.round(3)}")