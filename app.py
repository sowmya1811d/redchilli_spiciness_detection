import streamlit as st
import tensorflow as tf
import os
from PIL import Image
import numpy as np

# Class labels used across all models
CLASS_NAMES = ['Mild - Grade C', 'Hot - Grade A', 'Medium - Grade B', 'Damaged - Grade D']

# 👇 Load all models with debug info
@st.cache_resource
def load_models():
    print("🔍 Current working directory:", os.getcwd())
    print("📂 CNN model exists:", os.path.exists("model/chilli_spice_model.h5"))
    print("📂 MobileNetV2 model exists:", os.path.exists("model/mobilenetv2_model.h5"))
    print("📂 EfficientNetB0 model exists:", os.path.exists("model/efficientnetb0_finetuned.h5"))

    return {
        'CNN': tf.keras.models.load_model('model/chilli_spice_model.h5'),
        'MobileNetV2': tf.keras.models.load_model('model/mobilenetv2_model.h5'),
        'EfficientNetB0': tf.keras.models.load_model('model/efficientnetb0_finetuned.h5')
    }

# 👇 Preprocess image and predict
def predict_image(image, model):
    image = image.resize((224, 224))
    img_array = tf.keras.utils.img_to_array(image)
    img_array = np.expand_dims(img_array, axis=0)
    img_array /= 255.0

    prediction = model.predict(img_array)[0]
    predicted_index = np.argmax(prediction)
    return CLASS_NAMES[predicted_index], prediction

# 👇 Streamlit UI
st.set_page_config(page_title="Red Chilli Spiciness Classifier", layout="centered")
st.title("🌶️ Red Chilli Spiciness Classification")
st.write("Upload a red chilli image and choose a model to classify its spiciness level.")

uploaded_file = st.file_uploader("Upload a red chilli image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert('RGB')
    st.image(image, caption="Uploaded Image", use_column_width=True)

    models = load_models()
    selected_model = st.selectbox("Select a model", list(models.keys()))

    if st.button("Predict Spiciness"):
        label, prediction = predict_image(image, models[selected_model])
        confidence = prediction[np.argmax(prediction)] * 100

        st.success(f"**Prediction:** {label} ({confidence:.2f}%)")

        # Show all class probabilities
        st.subheader("🔍 Class Probabilities")
        for i, prob in enumerate(prediction):
            st.write(f"{CLASS_NAMES[i]}: {prob * 100:.2f}%")
