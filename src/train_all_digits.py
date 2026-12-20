import os
import numpy as np
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from sklearn.utils import shuffle

# 1. Load all data
print("Loading all preprocessed datasets...")

# MNIST
mnist_X = np.load('models/mnist_X.npy') if 'mnist_X.npy' in os.listdir('models') else None
mnist_y = np.load('models/mnist_y.npy') if 'mnist_y.npy' in os.listdir('models') else None

# MNIST with lines
mnist_with_lines_X = np.load('models/mnist_with_lines_X.npy')
mnist_with_lines_y = np.load('models/mnist_with_lines_y.npy')

# Your digits
my_X = np.load('models/my_X.npy')
my_y = np.load('models/my_y.npy')

# Your digits with lines
my_with_lines_X = np.load('models/my_with_lines_X.npy')
my_with_lines_y = np.load('models/my_with_lines_y.npy')

# Synthetic
real_X = np.load('models/real_X.npy')
real_y = np.load('models/real_y.npy')

# Synthetic with lines
real_with_lines_X = np.load('models/real_with_lines_X.npy')
real_with_lines_y = np.load('models/real_with_lines_y.npy')

# 2. Select and balance (adjust ratios as you want!)
def subsample(X, y, n):
    idx = np.random.choice(len(X), n, replace=(n > len(X)))
    return X[idx], y[idx]

np.random.seed(42)
mnist_X, mnist_y = subsample(mnist_X, mnist_y, 21000)    # 30%
my_X, my_y = subsample(my_X, my_y, 14000)                # 20%
real_X, real_y = subsample(real_X, real_y, 17500)        # 25%
mnist_with_lines_X, mnist_with_lines_y = subsample(mnist_with_lines_X, mnist_with_lines_y, 17500)  # 25%
my_with_lines_X, my_with_lines_y = subsample(my_with_lines_X, my_with_lines_y, 14000)              # optional, more if you want
real_with_lines_X, real_with_lines_y = subsample(real_with_lines_X, real_with_lines_y, 17500)      # optional, more if you want

# 3. Stack everything
X = np.concatenate([mnist_X, my_X, real_X, mnist_with_lines_X, my_with_lines_X, real_with_lines_X])
y = np.concatenate([mnist_y, my_y, real_y, mnist_with_lines_y, my_with_lines_y, real_with_lines_y])

# 4. Shuffle
X, y = shuffle(X, y, random_state=42)
print(f"Training on {X.shape[0]} images")

# 5. One-hot encode labels
y_cat = to_categorical(y, 10)

# 6. Build the CNN model
model = Sequential([
    Conv2D(32, (3,3), activation='relu', input_shape=(28,28,1)),
    MaxPooling2D((2,2)),
    Dropout(0.25),
    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D((2,2)),
    Dropout(0.25),
    Flatten(),
    Dense(256, activation='relu'),
    Dropout(0.5),
    Dense(10, activation='softmax')
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
model.summary()

# 7. Train
model.fit(X, y_cat, batch_size=128, epochs=20, validation_split=0.1)

# 8. Save
model.save('models/final_robust_digit_cnn.h5')
print("✅ Model trained and saved as models/final_robust_digit_cnn.h5")