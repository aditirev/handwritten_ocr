import json

mapping_file = 'data/emnist_byclass/emnist-byclass-mapping.txt'
mapping = {}

with open(mapping_file) as f:
    for line in f:
        label_num, unicode_val = line.strip().split()
        mapping[int(label_num)] = chr(int(unicode_val))

# Save as JSON for easy use later
with open('models/label_map.json', 'w') as f:
    json.dump(mapping, f)

print("✅ Saved label map to models/label_map.json")