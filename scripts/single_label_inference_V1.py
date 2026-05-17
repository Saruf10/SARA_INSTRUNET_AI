import os
import numpy as np
import tensorflow as tf
import pickle
from tensorflow.keras.preprocessing.image import load_img, img_to_array

# =====================================================
# BASE DIRECTORY (PROJECT ROOT)
# =====================================================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# =====================================================
# PATHS
# =====================================================
MODEL_PATH = os.path.join(
    BASE_DIR, "outputs", "models", "instrunet_cnn_model.h5"
)

LABEL_MAPPING_PATH = os.path.join(
    BASE_DIR, "outputs", "label_mapping.pkl"
)

IMG_SIZE = (128, 128)

# =====================================================
# LOAD MODEL
# =====================================================
model = tf.keras.models.load_model(MODEL_PATH)
print(f"✅ Model loaded from: {MODEL_PATH}")

# =====================================================
# LOAD LABEL MAPPING
# =====================================================
with open(LABEL_MAPPING_PATH, "rb") as f:
    class_indices = pickle.load(f)

# class_indices: {class_name: index}
index_to_class = {v: k for k, v in class_indices.items()}
print("✅ Label mapping loaded:", index_to_class)

# =====================================================
# IMAGE PREPROCESSING (MATCHES TRAINING)
# =====================================================
def preprocess_image(image_path):
    if not os.path.isfile(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")

    img = load_img(image_path, target_size=IMG_SIZE)
    img = img_to_array(img)
    img = img / 255.0                      # SAME AS TRAINING
    img = np.expand_dims(img, axis=0)      # (1, 128, 128, 3)

    return img

# =====================================================
# PREDICTION
# =====================================================
def predict(image_path):
    img = preprocess_image(image_path)
    preds = model.predict(img, verbose=0)[0]

    top_idx = np.argmax(preds)
    label = index_to_class[top_idx]
    confidence = preds[top_idx]

    print("\n🔹 Predicted Instrument:", label)
    print(f"🔹 Confidence: {confidence:.2f}")

    print("\n🔹 Class probabilities:")
    for i, p in enumerate(preds):
        print(f"{index_to_class[i]} : {p:.4f}")

# =====================================================
# MAIN
# =====================================================
if __name__ == "__main__":
    image_path = input("Enter path to spectrogram image: ").strip()
    try:
        predict(image_path)
    except Exception as e:
        print("❌ Error:", e)
