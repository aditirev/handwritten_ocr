import json

# Path to mapping file from EMNIST
mapping_file = 'data/emnist_byclass/emnist-byclass-mapping.txt'
label_map = {}

with open(mapping_file, 'r') as f:
    for idx, line in enumerate(f):
        label_num, unicode_num = map(int, line.strip().split())
        char = chr(unicode_num)
        label_map[str(idx)] = char

# Save as JSON
with open('models/label_map.json', 'w') as f:
    json.dump(label_map, f)

print('✅ label_map.json created in models/')