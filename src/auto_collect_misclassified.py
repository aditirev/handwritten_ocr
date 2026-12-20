# src/auto_collect_misclassified.py
import os
import cv2
import numpy as np
from tensorflow.keras.models import load_model
from segment_and_predict import segment_image_and_get_crops  # adapt to your function names
from segment_and_predict import preprocess_for_model, predict_with_tta

MODEL_PATH = os.path.join('models', 'final_robust_digit_cnn.h5')
model = load_model(MODEL_PATH)

SRC_FOLDER = 'test_images'     # folder with many test images
OUT_FOLDER = 'misclassified_collected'
THRESH = 0.60   # threshold for top probability under which we collect

os.makedirs(OUT_FOLDER, exist_ok=True)

for fname in sorted(os.listdir(SRC_FOLDER)):
    if not fname.lower().endswith(('.png','.jpg','.jpeg')):
        continue
    fpath = os.path.join(SRC_FOLDER, fname)
    # segment_image_and_get_crops should return list of (crop_gray, bbox, row, col)
    crops = segment_image_and_get_crops(fpath)  # you may need to adapt name & signature
    for idx, (crop_gray, bbox, rowcol) in enumerate(crops):
        mean_probs, best_probs, best_idx = predict_with_tta(model, crop_gray)
        top = float(mean_probs.max())
        pred = int(np.argmax(mean_probs))
        if top < THRESH:
            # save for inspection
            subdir = os.path.join(OUT_FOLDER, f"{fname}")
            os.makedirs(subdir, exist_ok=True)
            outname = os.path.join(subdir, f"crop_{idx}_pred{pred}_top{top:.3f}.png")
            cv2.imwrite(outname, crop_gray)
            print("Saved low-conf crop:", outname)