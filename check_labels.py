import numpy as np

# Load labels saved from parsing step
labels_path = "models/labels.npy"

try:
    labels = np.load(labels_path)
    unique_chars = sorted(set(labels))
    print("✅ Total characters in dataset:", len(unique_chars))
    print("✅ Characters parsed:", unique_chars)
except FileNotFoundError:
    print("❌ labels.npy not found. Run parse_mit.py first.")
except Exception as e:
    print("❌ Error:", e)