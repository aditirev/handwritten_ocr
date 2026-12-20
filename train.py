from sklearn.preprocessing import LabelEncoder
import pickle
import numpy as np
X_train = np.load('models/X_train.npy')
y_train = np.load('models/y_train.npy')
X_test = np.load('models/X_test.npy')
y_test = np.load('models/y_test.npy')
# Load images and labels
images = np.load("models/images.npy")
labels = np.load("models/labels.npy")

# Encode labels
label_encoder = LabelEncoder()
encoded_labels = label_encoder.fit_transform(labels)

# Save label encoder
with open("models/label_encoder.pkl", "wb") as f:
    pickle.dump(label_encoder, f)

# One-hot encode labels
from tensorflow.keras.utils import to_categorical

num_classes = len(np.unique(y_train))
y_train_cat = to_categorical(y_train, num_classes)
y_test_cat = to_categorical(y_test, num_classes)