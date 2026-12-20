import numpy as np
from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.utils import to_categorical
from sklearn.utils import shuffle

# 1. Load MNIST data
print("Loading MNIST...")
(x_train, y_train), (x_test, y_test) = mnist.load_data()
x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0
x_train = np.expand_dims(x_train, -1)  # (num_samples, 28, 28, 1)
x_test = np.expand_dims(x_test, -1)

# 2. Load your synthetic data
print("Loading synthetic data...")
real_X = np.load("models/real_X.npy")
real_y = np.load("models/real_y.npy")

# 3. Combine both
X_all = np.concatenate([x_train, real_X], axis=0)
y_all = np.concatenate([y_train, real_y], axis=0)

# 4. Shuffle the combined data
X_all, y_all = shuffle(X_all, y_all, random_state=42)

# 5. Convert labels to categorical
num_classes = 10
y_all_cat = to_categorical(y_all, num_classes)
y_test_cat = to_categorical(y_test, num_classes)

# 6. Build the CNN model
model = Sequential([
    Conv2D(32, (3,3), activation='relu', input_shape=(28,28,1)),
    MaxPooling2D(2,2),
    Dropout(0.2),
    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D(2,2),
    Dropout(0.2),
    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.3),
    Dense(num_classes, activation='softmax')
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# 7. Train
print("Training model...")
history = model.fit(
    X_all, y_all_cat,
    epochs=10,
    batch_size=128,
    validation_data=(x_test, y_test_cat)
)

# 8. Save model
model.save('models/mixed_digit_cnn.h5')
print("✅ Model saved as models/mixed_digit_cnn.h5")