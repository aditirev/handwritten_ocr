import pandas as pd
import numpy as np

# Paths (update if your folder structure is different)
train_csv = 'data/emnist_byclass/emnist-byclass-train.csv'
test_csv  = 'data/emnist_byclass/emnist-byclass-test.csv'

print("🔄 Loading training data...")
train_df = pd.read_csv(train_csv, header=None)
print("🔄 Loading test data...")
test_df  = pd.read_csv(test_csv, header=None)

# The first column is the label; the rest are pixel values
y_train = train_df.iloc[:, 0].values
X_train = train_df.iloc[:, 1:].values

y_test = test_df.iloc[:, 0].values
X_test = test_df.iloc[:, 1:].values

# Reshape to (num_samples, 28, 28, 1)
X_train = X_train.reshape(-1, 28, 28, 1).astype("float32") / 255.0
X_test = X_test.reshape(-1, 28, 28, 1).astype("float32") / 255.0

print(f"✅ Train: {X_train.shape}, Test: {X_test.shape}")

# Save as .npy for faster loading next time
np.save("models/X_train.npy", X_train)
np.save("models/y_train.npy", y_train)
np.save("models/X_test.npy", X_test)
np.save("models/y_test.npy", y_test)
print("✅ Saved .npy files in models/")