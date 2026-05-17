import pickle
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LABEL_MAPPING_PATH = os.path.join(BASE_DIR, "outputs", "label_mapping.pkl")

with open(LABEL_MAPPING_PATH, "rb") as f:
    label_mapping = pickle.load(f)

print("Label mapping:")
for label, index in label_mapping.items():
    print(label, "->", index)
