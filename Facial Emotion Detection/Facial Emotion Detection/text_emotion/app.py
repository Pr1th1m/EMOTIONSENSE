import re
import pickle
import nltk
import streamlit as st
from nltk import word_tokenize

# Preprocessing
def preprocess(text, regex, stopwords):
    text = text.lower()
    text = re.sub(regex, " ", text)
    tokens = [each for each in word_tokenize(text) if each not in stopwords]
    return " ".join(tokens)

# Load model
def read_model(file_name):
    with open(file_name, "rb") as f:
        mdl = pickle.loads(f.read())
    return mdl

# NLTK setup
try:
    nltk.data.find('tokenizers/punkt')
except:
    nltk.download('punkt')
    nltk.download('stopwords')

regex = re.compile(r"[^A-Za-z0-9 ]")
stopwords = nltk.corpus.stopwords.words("english")
pipeline_model = read_model("./mlp_classifier.pk")

st.set_page_config(page_title="Emotion Insight", page_icon="🌈", layout="centered")

st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;600&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
        background: linear-gradient(to right top, #f5f7fa, #c3cfe2);
    }

    h1 {
        text-align: center;
        font-size: 3rem;
        color: #888;
        margin-top: 40px;
    }

    h3 {
        text-align: center;
        color: #888;
        font-weight: 400;
    }

    .input-container {
        margin: 40px auto 20px auto;
        max-width: 600px;
        background: #ffffffcc;
        padding: 30px;
        border-radius: 20px;
        box-shadow: 0 8px 25px rgba(0,0,0,0.08);
        backdrop-filter: blur(6px);
    }

    .stTextInput>div>div>input {
        font-size: 18px;
        padding: 14px;
        border-radius: 8px;
        border: 1px solid #ccc;
    }

    .output-box {
        margin-top: 30px;
        padding: 20px;
        border-radius: 15px;
        text-align: center;
        background: #ffffffdd;
        box-shadow: 0 4px 15px rgba(0,0,0,0.05);
    }

    .emoji {
        font-size: 4rem;
        margin-bottom: 10px;
    }

    .emotion {
        font-size: 1.6rem;
        font-weight: 600;
        color: #444;
    }
    </style>
""", unsafe_allow_html=True)

st.markdown("<h1>🌈 Emotion Insight</h1>", unsafe_allow_html=True)
st.markdown("<h3>Understand the emotion behind your words</h3>", unsafe_allow_html=True)

# Input container
text = st.text_input("Type your message:")
st.markdown('</div>', unsafe_allow_html=True)

# Emoji dict
emoji_dict = {
    "joy": "😂", "fear": "😱", "anger": "😠", "sadness": "😢",
    "disgust": "😒", "shame": "😳", "guilt": "😳", "neutral": "😐",
    "happiness": "🙂", "worry": "😟", "love": "😍", "surprise": "😲",
    "fun": "😄", "relief": "😌", "hate": "😡", "empty": "😑",
    "enthusiasm": "🙌", "boredom": "🥱"
}

# Prediction output
if text:
    clean_text = preprocess(text, regex, stopwords)
    prediction = pipeline_model.predict([clean_text])[0]
    emoji = emoji_dict.get(prediction.lower(), "❓")

    st.markdown(f"""
        <div class="output-box">
            <div class="emoji">{emoji}</div>
            <div class="emotion">{prediction.upper()}</div>
        </div>
    """, unsafe_allow_html=True)
