import joblib
import streamlit as st
import re
import pickle
import nltk
import librosa
import numpy as np
from nltk import word_tokenize
from PIL import Image
import tensorflow as tf

# ==========================
# 🔹 SETUP
# ==========================
st.set_page_config(page_title="Emotion Detection Hub", page_icon="🎭", layout="centered")

# Download NLTK resources
try:
    nltk.data.find("tokenizers/punkt")
except:
    nltk.download("punkt")
    nltk.download("stopwords")

regex = re.compile(r"[^A-Za-z0-9 ]")
stopwords = nltk.corpus.stopwords.words("english")

# ==========================
# 🔹 LOAD MODELS
# ==========================
# Text model (MLP)
def load_pickle_model(path):
    with open(path, "rb") as f:
        return pickle.load(f)

text_model = load_pickle_model("text_emotion.pk")

# Image model (assume Keras .h5 saved)
@st.cache_resource
def load_image_model():
    return joblib.load(open("C:\\Users\\prath\\OneDrive\\Desktop\\SEM-6 AI Project\\EMOTION INSIGHT\\EMOTION INSIGHT\\image_emotion-1.pkl","rb"))

# Audio model (assume Keras .h5 saved)
@st.cache_resource
def load_audio_model():
    return tf.keras.models.load_model("audio_emotion.h5")


def preprocess_text(text):
    text = text.lower()
    text = re.sub(regex, " ", text)
    tokens = [t for t in word_tokenize(text) if t not in stopwords]
    return " ".join(tokens)

def extract_audio_features(file):
    y, sr = librosa.load(file, duration=3, offset=0.5)
    mfcc = np.mean(librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40).T, axis=0)
    return mfcc.reshape(1, -1)

emoji_dict = {
    "joy": "😂", "fear": "😱", "anger": "😠", "sadness": "😢",
    "disgust": "😒", "shame": "😳", "neutral": "😐", "happiness": "🙂",
    "love": "😍", "surprise": "😲", "fun": "😄", "relief": "😌"
}

# ==========================
# 🔹 APP LAYOUT
# ==========================
st.title("🎭 Emotion Detection Hub")
st.subheader("Detect emotions from Text, Image, or Audio")

mode = st.radio("Choose Input Type:", ["📝 Text", "🖼️ Image", "🎵 Audio"])

# --- TEXT ---
if mode == "📝 Text":
    text = st.text_input("Type your message:")
    if text:
        clean_text = preprocess_text(text)
        pred = text_model.predict([clean_text])[0]
        st.success(f"Prediction: {emoji_dict.get(pred.lower(), '❓')} {pred.upper()}")

# --- IMAGE ---
elif mode == "🖼️ Image":
    uploaded_img = st.file_uploader("Upload an image", type=["jpg", "png", "jpeg"])
    if uploaded_img:
        # Open image and convert to grayscale (since model expects 48x48x1)
        img = Image.open(uploaded_img).convert("L")
        st.image(img, caption="Uploaded Image", use_column_width=True)

        # Load your trained model
        model = load_image_model()

        # Resize to 48x48
        img_resized = img.resize((48, 48))

        # Convert to numpy and normalize
        img_arr = np.array(img_resized) / 255.0

        # Reshape to (1, 48, 48, 1) for model input
        img_arr = np.expand_dims(img_arr, axis=-1)
        img_arr = np.expand_dims(img_arr, axis=0)

        # Prediction
        pred = model.predict(img_arr)
        label_idx = np.argmax(pred, axis=1)[0]
        print(pred)
        # Map to emotion labels
        labels = {0: 'angry', 1: 'disgust', 2: 'fear', 3: 'happy',
                  4: 'neutral', 5: 'sad', 6: 'surprise'}

        st.success(f"Prediction: {labels[label_idx]}")

# --- AUDIO ---
elif mode == "🎵 Audio":
    uploaded_audio = st.file_uploader("Upload an audio file", type=["wav", "mp3"])
    if uploaded_audio:
        st.audio(uploaded_audio)
        features = extract_audio_features(uploaded_audio)
        model = load_audio_model()
        pred = model.predict(features)
        print(pred)
        label = np.argmax(pred, axis=1)[0]
        labels = {0: 'angry', 1: 'disgust', 2: 'fear', 3: 'happy',
                  4: 'neutral', 5: 'ps (pleasant surprise)', 6: 'sad'}

        st.success(f"Prediction: {labels[label]}")
