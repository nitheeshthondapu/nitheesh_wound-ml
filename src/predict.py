import os
import numpy as np
import tensorflow as tf
import cv2

# --------------------------------------------------
# Paths
# --------------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "wound_model_tf.h5")

IMG_SIZE = 224
CONFIDENCE_THRESHOLD = 0.70

CLASS_NAMES = ["healthy", "infection", "ulcer"]

# --------------------------------------------------
# Load model
# --------------------------------------------------
model = tf.keras.models.load_model(MODEL_PATH)
print("✅ Model loaded")

# --------------------------------------------------
# Image validation (basic sanity check)
# --------------------------------------------------
def is_valid_human_image(img):
    h, w, c = img.shape
    if c != 3:
        return False
    if h < 100 or w < 100:
        return False
    return True

# --------------------------------------------------
# Predict function
# --------------------------------------------------
def predict_image(img_path):
    if not os.path.exists(img_path):
        return "❌ Image not found"

    img = cv2.imread(img_path)
    if img is None:
        return "❌ Invalid image file"

    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    if not is_valid_human_image(img):
        return "❌ Invalid Image (Not a wound image)"

    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = img / 255.0
    img = np.expand_dims(img, axis=0)

    preds = model.predict(img)[0]
    confidence = np.max(preds)
    label_index = np.argmax(preds)

    if confidence < CONFIDENCE_THRESHOLD:
        return "🟡 No wound detected (Healthy)"

    return f"🩺 Prediction: {CLASS_NAMES[label_index].upper()} (Confidence: {confidence:.2f})"

# --------------------------------------------------
# Run
# --------------------------------------------------
path = input("Enter image path: ").strip()
print(predict_image(path))
