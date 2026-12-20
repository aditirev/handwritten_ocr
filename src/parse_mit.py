import os
import numpy as np
from PIL import Image
from tqdm import tqdm
import pickle

# Character mapping from folder names to characters
folder_to_char = {
    "30": "0", "31": "1", "32": "2", "33": "3", "34": "4",
    "35": "5", "36": "6", "37": "7", "38": "8", "39": "9",
    "41": "A", "42": "B", "43": "C", "44": "D", "45": "E", "46": "F", "47": "G", "48": "H", "49": "I",
    "4a": "J", "4b": "K", "4c": "L", "4d": "M", "4e": "N", "4f": "O", "50": "P", "51": "Q", "52": "R",
    "53": "S", "54": "T", "55": "U", "56": "V", "57": "W", "58": "X", "59": "Y", "5a": "Z",
    "61": "a", "62": "b", "63": "c", "64": "d", "65": "e", "66": "f", "67": "g", "68": "h", "69": "i",
    "6a": "j", "6b": "k", "6c": "l", "6d": "m", "6e": "n", "6f": "o", "70": "p", "71": "q", "72": "r",
    "73": "s", "74": "t", "75": "u", "76": "v", "77": "w", "78": "x", "79": "y", "7a": "z"
}

input_dir = "data/by_class"
max_images = 50000

images = []
labels = []
skipped = 0

print("🔍 Scanning files...\n")

folders = sorted(os.listdir(input_dir))
print(f"📂 Found {len(folders)} folders in {input_dir}: {folders}\n")

for folder in tqdm(folders):
    folder_path = os.path.join(input_dir, folder)
    if not os.path.isdir(folder_path):
        print(f"❌ {folder_path} is not a directory. Skipping.")
        continue

    if folder not in folder_to_char:
        print(f"⚠ Folder '{folder}' not in mapping. Skipping.")
        continue

    label = folder_to_char[folder]
    files = os.listdir(folder_path)

    print(f"📁 Processing folder '{folder}' as label '{label}' with {len(files)} files")

    for file in files:
        file_path = os.path.join(folder_path, file)
    if not file.lower().endswith(".png"):
        print(f"⛔ Skipped non-png file: {file}")
        continue
    try:
        img = Image.open(file_path)
        img = img.convert("L")
        img = img.resize((28, 28))
        arr = np.array(img)

        if arr.size == 0:
            print(f"❌ Empty image: {file_path}")
            continue

        img = arr / 255.0
        images.append(img)
        labels.append(label)

    except Exception as e:
        print(f"⚠ Error loading {file_path}: {e}")
        skipped += 1

    if len(images) >= max_images:
        break

# Save processed data
os.makedirs("models", exist_ok=True)
np.save("models/images.npy", np.array(images))
np.save("models/labels.npy", np.array(labels))
with open("models/label_map.pkl", "wb") as f:
    pickle.dump(sorted(set(labels)), f)

print(f"\n✅ Total images parsed: {len(images)}")
print(f"✅ Characters parsed: {sorted(set(labels))}")
print(f"⚠ Total files skipped: {skipped}")
print("✅ Data saved to 'models'")