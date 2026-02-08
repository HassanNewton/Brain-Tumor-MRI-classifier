import streamlit as st
import numpy as np
from PIL import Image
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.resnet50 import preprocess_input

# ----- Load model once -----
model = load_model("brain_tumor_resnet_finetuned.keras")

class_names = ['glioma', 'meningioma', 'notumor', 'pituitary']


# ----- Robust image loader -----
def load_image(uploaded_file):
    try:
        img = Image.open(uploaded_file).convert("RGB")

        if img.size[0] == 0 or img.size[1] == 0:
            raise ValueError("Invalid image size")

        return img

    except Exception as e:
        st.error(f"Could not read image: {e}")
        return None


# ----- Prediction function -----
def predict(img):
    img = img.resize((224, 224))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = preprocess_input(img_array)

    preds = model.predict(img_array)
    idx = np.argmax(preds)
    confidence = float(np.max(preds))

    return class_names[idx], confidence


# ----- Streamlit UI -----
st.title("Brain Tumor MRI Classifier")

st.write("Upload a brain MRI image and the model will predict the tumor type.")

uploaded_file = st.file_uploader(
    "Upload MRI image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    img = load_image(uploaded_file)

    if img:
        st.image(img, caption="Uploaded MRI", width=500)

        with st.spinner("Analyzing MRI..."):
            label, conf = predict(img)

        st.subheader(f"Prediction: **{label}**")
        st.write(f"Confidence: **{conf:.2f}**")
