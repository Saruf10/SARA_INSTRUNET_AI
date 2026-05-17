import os
import random
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data", "spectrograms")
OUTPUT_FILE = os.path.join(BASE_DIR, "outputs", "multi_label_dataset.csv")

# List of instruments (order matters for vector)
instruments = ['cel','cla','flu','gac','gel','org','pia','sax','tru','vio','voi']

# Collect all files
file_paths = []
for instr in instruments:
    instr_dir = os.path.join(DATA_DIR, instr)
    for f in os.listdir(instr_dir):
        if f.endswith(".png"):
            file_paths.append((f, instr))

# Generate multi-labels
labels_dict = {}
for f, instr in file_paths:
    vector = [0]*len(instruments)
    idx = instruments.index(instr)
    vector[idx] = 1
    
    # Randomly add 1 more instrument for simulation (~15% of files)
    if random.random() < 0.15:
        extra_idx = random.choice([i for i in range(len(instruments)) if i != idx])
        vector[extra_idx] = 1
        
    labels_dict[f] = vector

# Save as CSV
df = pd.DataFrame.from_dict(labels_dict, orient='index', columns=instruments)
df.to_csv(OUTPUT_FILE)
print("Multi-label dataset saved at:", OUTPUT_FILE)
