import os
import cv2
import random
import csv

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(BASE_DIR, "dataset", "raw")
TRAIN_DIR = os.path.join(BASE_DIR, "dataset", "train")
VAL_DIR = os.path.join(BASE_DIR, "dataset", "validation")
CSV_PATH = os.path.join(BASE_DIR, "dataset", "labels.csv")

IMG_SIZE = 224
SPLIT_RATIO = 0.8

os.makedirs(TRAIN_DIR, exist_ok=True)
os.makedirs(VAL_DIR, exist_ok=True)

rows = [["filename", "label", "split", "path"]]

for label in os.listdir(RAW_DIR):
    raw_label_dir = os.path.join(RAW_DIR, label)
    if not os.path.isdir(raw_label_dir):
        continue

    train_label_dir = os.path.join(TRAIN_DIR, label)
    val_label_dir = os.path.join(VAL_DIR, label)

    os.makedirs(train_label_dir, exist_ok=True)
    os.makedirs(val_label_dir, exist_ok=True)

    images = os.listdir(raw_label_dir)
    random.shuffle(images)

    split_index = int(len(images) * SPLIT_RATIO)

    for i, img_name in enumerate(images):
        img_path = os.path.join(raw_label_dir, img_name)
        img = cv2.imread(img_path)
        if img is None:
            continue

        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))

        if i < split_index:
            save_path = os.path.join(train_label_dir, img_name)
            split = "train"
        else:
            save_path = os.path.join(val_label_dir, img_name)
            split = "validation"

        cv2.imwrite(save_path, img)

        rows.append([
            img_name,
            label,
            split,
            os.path.relpath(save_path, BASE_DIR)
        ])

with open(CSV_PATH, "w", newline="", encoding="utf-8") as f:
    csv.writer(f).writerows(rows)

print("✅ Preprocessing done")
print("📄 CSV saved:", CSV_PATH)
print("📊 Total images:", len(rows) - 1)
