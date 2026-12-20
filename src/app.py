# src/app.py
import os
import io
import logging
from flask import Flask, request, jsonify, render_template
from werkzeug.utils import secure_filename
import numpy as np
from PIL import Image, ImageOps
import cv2
from tensorflow.keras.models import load_model
from segment_and_predict import predict_multidigit_from_image
import tempfile

# --- Config ---
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # project root
MODEL_PATH = os.path.join(BASE_DIR, 'models', 'final_robust_digit_cnn.h5')  # update if different
ALLOWED_EXT = {'.png', '.jpg', '.jpeg', '.bmp'}

# --- Logging ---
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("handwritten_ocr_app")

# --- Flask app ---
app = Flask(__name__, static_folder=os.path.join(BASE_DIR, 'static'),
            template_folder=os.path.join(BASE_DIR, 'templates'))

# Load model once at startup
model = None
try:
    if os.path.exists(MODEL_PATH):
        model = load_model(MODEL_PATH)
        logger.info(f"Loaded model from {MODEL_PATH}")
    else:
        logger.warning(f"Model file not found at {MODEL_PATH}. Start training or place model file there.")
except Exception as e:
    logger.exception("Failed to load model on startup: %s", e)


# ---------- Helpers ----------
def allowed_filename(filename):
    _, ext = os.path.splitext(filename.lower())
    return ext in ALLOWED_EXT


def preprocess_image_bytes(image_bytes, invert_if_needed=True):
    """
    Input: raw image bytes (uploaded file contents)
    Returns: (x, dbg) where x is shape (1,28,28,1) float32 normalized and dbg is dict for debugging.
    """
    dbg = {}
    try:
        img = Image.open(io.BytesIO(image_bytes)).convert('L')  # grayscale
        dbg['original_size'] = img.size

        # Optional: auto-crop whitespace (simple method)
        # Convert to numpy and compute bounding box of non-white pixels
        arr = np.array(img)
        # If background is dark, invert first for bbox detection
        if np.mean(arr) < 127 and invert_if_needed:
            arr = 255 - arr
            dbg['auto_inverted'] = True
        else:
            dbg['auto_inverted'] = False

        # find bounding box of the digit / non-white area
        ys, xs = np.where(arr < 250)  # threshold near-white
        if len(xs) and len(ys):
            x_min, x_max = xs.min(), xs.max()
            y_min, y_max = ys.min(), ys.max()
            # add small padding
            pad = 4
            x_min = max(0, x_min - pad)
            y_min = max(0, y_min - pad)
            x_max = min(arr.shape[1] - 1, x_max + pad)
            y_max = min(arr.shape[0] - 1, y_max + pad)
            img = Image.fromarray(arr[y_min:y_max + 1, x_min:x_max + 1])
            dbg['cropped_bbox'] = (x_min, y_min, x_max, y_max)
        else:
            # no non-white pixels found - fallback to center crop / original
            dbg['cropped_bbox'] = None
            img = Image.fromarray(arr)

        # Resize to 28x28 using LANCZOS (Pillow replacement for ANTIALIAS)
        img = ImageOps.fit(img, (28, 28), method=Image.LANCZOS)
        dbg['resized_to'] = img.size

        # Convert to numpy and normalize (MNIST-style: white background -> digit white on black)
        arr28 = np.array(img).astype('float32')

        # In MNIST digits are white-on-black: ensure foreground is white (invert if needed)
        # Check mean intensity - if digit darker than background, invert so digit is bright
        if np.mean(arr28) > 127:
            arr28 = 255.0 - arr28
            dbg['post_invert'] = True
        else:
            dbg['post_invert'] = False

        # normalize 0..1
        arr28 = arr28 / 255.0

        # reshape for Keras: (1,28,28,1)
        x = arr28.reshape(1, 28, 28, 1).astype('float32')
        dbg['final_mean'] = float(np.mean(arr28))
        return x, dbg

    except Exception as e:
        logger.exception("preprocess_image_bytes failed: %s", e)
        raise


# ---------- Routes ----------
@app.route('/')
def index():
    # expects templates/index.html exists
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict_route():
    file = request.files.get("image")
    if not file:
        return jsonify({"error": "no file uploaded"}), 400

    # save uploaded image temporarily
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".png")
    try:
        file.save(tmp.name)
    except Exception as e:
        try:
            tmp.close()
            os.unlink(tmp.name)
        except Exception:
            pass
        return jsonify({"error": f"failed to save uploaded file: {e}"}), 500

    try:
        res = predict_multidigit_from_image(tmp.name, return_debug=False, save_crops_on_fail=True)
        return jsonify({"pred": res.get("pred"), "probs": res.get("probs"), "boxes": res.get("boxes")})
    except Exception as e:
        return jsonify({"error": str(e)}), 500
    finally:
        try:
            tmp.close()
            os.unlink(tmp.name)
        except Exception:
            pass


# Run
if __name__ == '__main__':
    # ensure templates/static folders are referenced properly
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=True)