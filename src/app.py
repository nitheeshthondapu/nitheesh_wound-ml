import os
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

# ----------------------------------
# App Config
# ----------------------------------
st.set_page_config(
    page_title="AI Wound Assessment System",
    layout="centered"
)

st.title("🩺 AI-Based Wound Assessment")
st.write("Upload a wound image for clinical assessment.")

# ----------------------------------
# Constants
# ----------------------------------
IMG_SIZE = (224, 224)
CLASS_NAMES = ["healthy", "infection", "ulcer"]
CONFIDENCE_THRESHOLD = 0.60

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "wound_model_tf.h5")

# ----------------------------------
# Load Model (Cached)
# ----------------------------------
@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)

model = load_model()

# ----------------------------------
# Image Validation
# ----------------------------------
def is_valid_medical_image(img: Image.Image) -> bool:
    """
    Rejects logos, symbols, dark images, cartoons, etc.
    """
    img_array = np.array(img)

    if img_array.ndim != 3 or img_array.shape[2] != 3:
        return False

    mean_intensity = img_array.mean()
    std_intensity = img_array.std()

    # Very dark, flat, or logo-like images
    if mean_intensity < 40 or std_intensity < 15:
        return False

    return True

# ----------------------------------
# Preprocess Image
# ----------------------------------
def preprocess_image(img: Image.Image):
    img = img.resize(IMG_SIZE)
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    return img_array

# ----------------------------------
# UI
# ----------------------------------
uploaded_file = st.file_uploader(
    "📤 Upload Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", width=300)

    # Validate image
    if not is_valid_medical_image(image):
        st.error("❌ **Invalid Image Detected**")
        st.write(
            """
            The uploaded image does **not appear to be a valid human skin/wound image**.

            📸 Please upload:
            • Clear wound image  
            • Human skin surface  
            • Proper lighting  

            🚫 Avoid logos, objects, animals, symbols, or dark images.
            """
        )
        st.stop()

    # Predict
    input_tensor = preprocess_image(image)
    predictions = model.predict(input_tensor)[0]

    confidence = float(np.max(predictions))
    predicted_index = int(np.argmax(predictions))
    prediction_label = CLASS_NAMES[predicted_index]

    # Confidence gate
    if confidence < CONFIDENCE_THRESHOLD:
        st.error("⚠️ **Uncertain Prediction**")
        st.write(
            """
            The system could not make a confident medical assessment.

            🔁 Please upload a clearer wound image  
            💡 Ensure good lighting and focus
            """
        )
        st.stop()

    # ----------------------------------
    # RESULTS
    # ----------------------------------
    st.subheader("🧠 Prediction Result")
    st.write(f"**Prediction:** {prediction_label.upper()}")
    st.write(f"**Confidence:** {confidence:.2f}")

    # ----------------------------------
    # Medical Responses
    # ----------------------------------
    if prediction_label == "healthy":
        st.success("🟢 **Assessment: Clinically Normal Skin**")
        st.write(
            """
            ✅ No visible signs of ulceration or infection detected.  
            The tissue appears **intact, well-epithelialized, and healthy**.

            **Medical Advice:**  
            • Maintain proper hygiene  
            • Keep skin moisturized  
            • Continue routine monitoring  

            🧘‍♂️ *You are clinically stable. Stay healthy!*
            """
        )

    elif prediction_label == "infection":
        st.warning("🟠 **Assessment: Suspected Wound Infection**")
        st.write(
            """
            ⚠️ Indicators suggest **localized infection**, possibly involving:
            • Inflammation  
            • Bacterial colonization  
            • Early tissue involvement  

            **Recommended Management:**  
            • Clean wound with **normal saline**  
            • Apply **topical antibiotics** (e.g., *Mupirocin / Fusidic Acid*)  
            • Keep wound dry and sterile  

            🚑 **Consult a healthcare professional immediately** if symptoms worsen  
            (pain, swelling, pus, fever).
            """
        )

    elif prediction_label == "ulcer":
        st.error("🔴 **Assessment: Chronic Ulcer Detected**")
        st.write(
            """
            ❗ Features are consistent with a **chronic ulcer**, which may involve:
            • Tissue necrosis  
            • Delayed wound healing  
            • Possible diabetic or ischemic origin  

            **Urgent Medical Care Required:**  
            • Wound debridement (medical supervision)  
            • Advanced dressings (hydrocolloid / alginate)  
            • Antimicrobial therapy as prescribed  

            🏥 **Immediate consultation with a specialist is strongly advised.**
            """
        )

# ----------------------------------
# Footer
# ----------------------------------
    st.markdown("---")
st.caption("⚕️ AI-assisted assessment | Not a substitute for professional diagnosis")
