import os
from PIL import Image
from tqdm import tqdm

INPUT_DIR = "data/spectrograms"
OUTPUT_DIR = "data/cleaned_spectrograms"
TARGET_SIZE = (224, 224)  # desired size

os.makedirs(OUTPUT_DIR, exist_ok=True)

def clean_and_resize_images():
    for root, dirs, files in os.walk(INPUT_DIR):
        for file in tqdm(files, desc="Processing images"):
            if file.lower().endswith(".png"):
                label = os.path.basename(root)
                label_folder = os.path.join(OUTPUT_DIR, label)
                os.makedirs(label_folder, exist_ok=True)

                img_path = os.path.join(root, file)
                try:
                    img = Image.open(img_path).convert("RGB")  # ensure 3 channels
                    if img.size != TARGET_SIZE:
                        img = img.resize(TARGET_SIZE)
                    output_path = os.path.join(label_folder, file)
                    img.save(output_path)
                except Exception as e:
                    print(f"Error processing {img_path}: {e}")

if __name__ == "__main__":
    clean_and_resize_images()
    print("Cleaning and resizing completed!")
