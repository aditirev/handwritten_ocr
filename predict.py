import numpy as np
import json
from tensorflow.keras.models import load_model

# Load model
model = load_model('models/cnn_model.h5')

# Load label map
with open('models/label_map.json') as f:
    label_map = json.load(f)

# Example: Predict first 5 images from test set
X_test = np.load('models/X_test.npy')
y_pred = model.predict(X_test[:5])
label_nums = np.argmax(y_pred, axis=1)

# Convert label numbers to characters
predicted_chars = [label_map[str(num)] for num in label_nums]
print(predicted_chars)