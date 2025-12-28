import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import random

st.set_page_config(page_title="Pet Mood Detector 🐶", page_icon="🐾")

# Load trained model
model = tf.keras.models.load_model("pet_mood_model.h5")

CLASS_NAMES = ["happy", "alert", "sleepy"]
EMOJI = {
    "happy": "😄",
    "alert": "⚡",
    "sleepy": "😴"
}

def preprocess_image(img):
    img = img.resize((160, 160))
    img = np.array(img) / 255.0
    return np.expand_dims(img, axis=0)

def fun_score(mood):
    base = {"happy": 90, "alert": 70, "sleepy": 40}
    return base[mood] + random.randint(-5, 5)

st.title("🐾 Pet Mood & Fun Score Predictor")
st.write("Upload a pet image to detect its mood")

uploaded = st.file_uploader("Upload image", type=["jpg", "png", "jpeg"])

if uploaded:
    image = Image.open(uploaded)
    st.image(image, caption="Uploaded Image", use_container_width=True)

    img_array = preprocess_image(image)
    preds = model.predict(img_array)[0]
    mood = CLASS_NAMES[np.argmax(preds)]

    st.markdown(f"## Mood: {mood.capitalize()} {EMOJI[mood]}")
    st.markdown(f"### 🎯 Fun Score: {fun_score(mood)} / 100")
