import os
import cv2

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(BASE_DIR, "dataset", "raw")

MAX_DIM = 5000
removed = 0

for label in os.listdir(RAW_DIR):
    label_dir = os.path.join(RAW_DIR, label)
    if not os.path.isdir(label_dir):
        continue

    for img_name in os.listdir(label_dir):
        img_path = os.path.join(label_dir, img_name)
        try:
            img = cv2.imread(img_path)
            if img is None:
                os.remove(img_path)
                removed += 1
                continue

            h, w, _ = img.shape
            if h > MAX_DIM or w > MAX_DIM:
                os.remove(img_path)
                removed += 1

        except:
            try:
                os.remove(img_path)
                removed += 1
            except:
                pass

print("✅ Cleaning completed")
print("🗑️ Removed images:", removed)
