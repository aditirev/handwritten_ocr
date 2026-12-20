import numpy as np
from PIL import Image
from tensorflow.keras.models import load_model
import json
import os

def preprocess_image(img_path, invert=True):
    img = Image.open(img_path).convert("L").resize((28, 28))
    img_array = np.array(img).astype("float32")
    if invert:
        img_array = 255 - img_array  # invert if background is black, text is white
    img_array = img_array / 255.0
    img_array = np.expand_dims(img_array, axis=-1)
    # Debug: Save processed image to see what the model sees
    Image.fromarray((img_array.squeeze() * 255).astype("uint8")).save(f"processed_{os.path.basename(img_path)}")
    return np.expand_dims(img_array, axis=0)

MODEL_PATH = "models/cnn_model.h5"
LABEL_MAP_PATH = "models/label_map.json"
TEST_FOLDER = "test_images"

# Load model and label map
model = load_model(MODEL_PATH)
with open(LABEL_MAP_PATH, "r") as f:
    label_map = json.load(f)

print("Predictions:")
for fname in os.listdir(TEST_FOLDER):
    if fname.lower().endswith((".png", ".jpg", ".jpeg")):
        img_path = os.path.join(TEST_FOLDER, fname)
        img_processed = preprocess_image(img_path)
        y_pred = model.predict(img_processed)
        label_idx = np.argmax(y_pred)
        pred_char = label_map[str(label_idx)]
        print(f"{fname}: '{pred_char}'")