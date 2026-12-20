import numpy as np
import json
from tensorflow.keras.models import load_model

# Load data and model
X_test = np.load('models/X_test.npy')
y_test = np.load('models/y_test.npy')
model = load_model('models/cnn_model.h5')

# Load label map
with open('models/label_map.json') as f:
    label_map = json.load(f)

# Predict first 10 test images
y_pred = model.predict(X_test[:10])
label_indices = np.argmax(y_pred, axis=1)
true_indices = y_test[:10]

print("\nSample Predictions:")
for i, (pred_idx, true_idx) in enumerate(zip(label_indices, true_indices)):
    pred_char = label_map[str(pred_idx)]
    true_char = label_map[str(true_idx)]
    print(f"Image {i+1}: Predicted '{pred_char}' | True '{true_char}'")