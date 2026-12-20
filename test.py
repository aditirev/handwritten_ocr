import os
import pickle
import numpy as np
from sklearn.preprocessing import LabelEncoder
from src.preprocessing import load_data_from_folder

# Load data
X, y = load_data_from_folder("data/by_class", subset="4a")
print("Images loaded:", len(X))

if len(y) == 0:
    print("No labels found! Please check the dataset path or format.")
else:
    print("Example label:", y[0])

    # Encode labels
    encoder = LabelEncoder()
    y_encoded = encoder.fit_transform(y)
    print("Encoded labels example:", y_encoded[:5])

    # Save the label encoder
    os.makedirs("models", exist_ok=True)
    with open("models/label_encoder.pkl", "wb") as f:
        pickle.dump(encoder, f)
    print("Label encoder saved to models/label_encoder.pkl")

    # Save data
    np.save("data/X.npy", X)
    np.save("data/y.npy", y_encoded)
    print("Saved data to data/X.npy and data/y.npy")