from tensorflow.keras.preprocessing.image import ImageDataGenerator
import pickle
import os

DATA_DIR = "data/spectrograms"

datagen = ImageDataGenerator(rescale=1./255)

data = datagen.flow_from_directory(
    DATA_DIR,
    target_size=(128,128),
    batch_size=1,
    class_mode="categorical"
)

label_mapping = data.class_indices

with open("outputs/label_mapping.pkl", "wb") as f:
    pickle.dump(label_mapping, f)

print(label_mapping)
