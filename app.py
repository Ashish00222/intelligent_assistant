import streamlit as st
import whisper
import torch
from transformers import pipeline, AutoModelForCausalLM, AutoTokenizer
import pyttsx3
import ffmpeg
import json
import matplotlib.pyplot as plt
import os
from datetime import datetime

# ----------------------------------------------------------
# Initialize or Load Models
# ----------------------------------------------------------
@st.cache_resource
def load_models():
    torch.set_num_threads(8)
    asr_model = whisper.load_model("tiny")
    intent_model = pipeline("zero-shot-classification", model="facebook/bart-large-mnli")
    sentiment_model = pipeline("sentiment-analysis", model="distilbert-base-uncased-finetuned-sst-2-english")
    emotion_model = pipeline("text-classification", model="j-hartmann/emotion-english-distilroberta-base")
    tokenizer = AutoTokenizer.from_pretrained("microsoft/DialoGPT-small")
    dialogpt = AutoModelForCausalLM.from_pretrained("microsoft/DialoGPT-small")
    return asr_model, intent_model, sentiment_model, emotion_model, tokenizer, dialogpt

asr_model, intent_model, sentiment_model, emotion_model, tokenizer, dialogpt = load_models()
tts = pyttsx3.init()

# ----------------------------------------------------------
# Global Configurations
# ----------------------------------------------------------
st.set_page_config(page_title="🧠 Smart AI Voice Assistant", page_icon="🤖", layout="wide")

CANDIDATE_INTENTS = [
    "greeting", "goodbye", "question", "help", "thank_you", "education",
    "python", "ai", "motivation", "stress", "relationship", "career",
    "study_tips", "fun", "travel", "music", "movie", "sadness", "happiness"
]

HISTORY_FILE = "chat_history.json"

# ----------------------------------------------------------
# Helper Functions
# ----------------------------------------------------------
def detect_intent(text):
    result = intent_model(text, candidate_labels=CANDIDATE_INTENTS)
    return result['labels'][0], round(result['scores'][0], 2)

def detect_sentiment(text):
    res = sentiment_model(text)[0]
    return res['label'], round(res['score'], 2)

def detect_emotion(text):
    res = emotion_model(text)[0]
    return res['label'], round(res['score'], 2)

def assistant_response(intent, sentiment, emotion, user_text):
    prompt = (
        f"The user's intent is '{intent}', sentiment is '{sentiment}', "
        f"and emotion is '{emotion}'. Respond naturally and helpfully.\n"
        f"User: {user_text}\nAssistant:"
    )
    input_ids = tokenizer.encode(prompt + tokenizer.eos_token, return_tensors='pt')
    output_ids = dialogpt.generate(
        input_ids, max_length=120, pad_token_id=tokenizer.eos_token_id,
        no_repeat_ngram_size=3, top_k=50, top_p=0.9, temperature=0.8, do_sample=True
    )
    return tokenizer.decode(output_ids[:, input_ids.shape[-1]:][0], skip_special_tokens=True)

def speak(text):
    tts.say(text)
    tts.runAndWait()

def log_interaction(user, intent, sentiment, emotion, reply):
    """Safely log interactions with timestamp"""
    entry = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "user": user,
        "intent": intent,
        "sentiment": sentiment,
        "emotion": emotion,
        "reply": reply
    }

    if os.path.exists(HISTORY_FILE):
        try:
            with open(HISTORY_FILE, "r", encoding="utf-8") as f:
                content = f.read().strip()
                if content:
                    data = json.loads(content)
                else:
                    data = []
        except json.JSONDecodeError:
            data = []
    else:
        data = []

    data.append(entry)
    with open(HISTORY_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4)

def show_suggestions(intent):
    suggestions = {
        "study_tips": ["Try Pomodoro Technique", "Study 25 mins then 5 min break", "Avoid multitasking"],
        "stress": ["Take deep breaths", "Go for a short walk", "Listen to calm music"],
        "career": ["Focus on skills, not titles", "Network with professionals", "Work on LinkedIn profile"],
        "relationship": ["Communicate clearly", "Be honest and patient", "Empathy builds trust"],
        "motivation": ["Small progress is still progress", "Focus on effort not outcome"]
    }
    if intent in suggestions:
        st.info("💡 **Helpful Suggestions:**")
        for tip in suggestions[intent]:
            st.markdown(f"- {tip}")

def plot_emotions(emotion_label):
    emotions = ["anger", "joy", "sadness", "fear", "neutral"]
    values = [0.1, 0.3, 0.2, 0.1, 0.3]
    if emotion_label.lower() in emotions:
        values[emotions.index(emotion_label.lower())] = 0.9
    fig, ax = plt.subplots()
    ax.bar(emotions, values)
    ax.set_title("Emotion Analysis")
    st.pyplot(fig)

# ----------------------------------------------------------
# Streamlit UI Layout
# ----------------------------------------------------------
st.markdown("<h1 style='text-align:center; color:#4CAF50;'>🤖 Smart AI Voice Assistant</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align:center;'>An Emotion + Intent Aware Conversational AI Assistant</p>", unsafe_allow_html=True)

st.sidebar.title("🔧 Control Panel")
mode = st.sidebar.radio("Choose Mode", ["💬 Text", "🎤 Voice", "🎬 Video", "🧾 History"])
st.sidebar.markdown("---")
st.sidebar.write("Developed by **Ashish Kumar Sahu**")

# ----------------------------------------------------------
# TEXT MODE
# ----------------------------------------------------------
if mode == "💬 Text":
    user_input = st.text_area("💬 Enter your message below:")
    if st.button("🚀 Send"):
        if user_input.strip():
            with st.spinner("Analyzing and generating response..."):
                intent, _ = detect_intent(user_input)
                sentiment, _ = detect_sentiment(user_input)
                emotion, _ = detect_emotion(user_input)
                reply = assistant_response(intent, sentiment, emotion, user_input)
                log_interaction(user_input, intent, sentiment, emotion, reply)

            st.success("✅ Response Ready")
            st.markdown(f"**🧭 Intent:** {intent}")
            st.markdown(f"**💬 Sentiment:** {sentiment}")
            st.markdown(f"**❤️ Emotion:** {emotion}")
            show_suggestions(intent)
            st.markdown(f"### 🤖 Assistant:\n{reply}")
            st.button("🔊 Speak Response", on_click=lambda: speak(reply))
            plot_emotions(emotion)

# ----------------------------------------------------------
# VOICE MODE
# ----------------------------------------------------------
elif mode == "🎤 Voice":
    audio_file = st.audio_input("🎙️ Record your voice:")
    if audio_file:
        with open("voice.wav", "wb") as f:
            f.write(audio_file.read())
        with st.spinner("🎧 Transcribing audio..."):
            result = asr_model.transcribe("voice.wav")
            user_input = result['text']
        st.write(f"🗣️ You said: {user_input}")

        intent, _ = detect_intent(user_input)
        sentiment, _ = detect_sentiment(user_input)
        emotion, _ = detect_emotion(user_input)
        reply = assistant_response(intent, sentiment, emotion, user_input)
        log_interaction(user_input, intent, sentiment, emotion, reply)

        st.markdown(f"**🧭 Intent:** {intent}")
        st.markdown(f"**💬 Sentiment:** {sentiment}")
        st.markdown(f"**❤️ Emotion:** {emotion}")
        show_suggestions(intent)
        st.markdown(f"### 🤖 Assistant:\n{reply}")
        st.button("🔊 Speak Response", on_click=lambda: speak(reply))
        plot_emotions(emotion)

# ----------------------------------------------------------
# VIDEO MODE
# ----------------------------------------------------------
elif mode == "🎬 Video":
    video_file = st.file_uploader("📂 Upload a video file (.mp4/.mkv):", type=["mp4", "mkv"])
    if video_file:
        with open("temp_video.mp4", "wb") as f:
            f.write(video_file.read())
        st.info("Extracting audio from video...")
        (
            ffmpeg
            .input("temp_video.mp4")
            .output("video_audio.wav", acodec='pcm_s16le', ac=1, ar='16000')
            .run(overwrite_output=True, quiet=True)
        )
        with st.spinner("🎧 Transcribing audio..."):
            result = asr_model.transcribe("video_audio.wav")
            user_input = result['text']
        st.write(f"🗣️ Extracted Speech: {user_input}")

        intent, _ = detect_intent(user_input)
        sentiment, _ = detect_sentiment(user_input)
        emotion, _ = detect_emotion(user_input)
        reply = assistant_response(intent, sentiment, emotion, user_input)
        log_interaction(user_input, intent, sentiment, emotion, reply)

        st.markdown(f"**🧭 Intent:** {intent}")
        st.markdown(f"**💬 Sentiment:** {sentiment}")
        st.markdown(f"**❤️ Emotion:** {emotion}")
        st.markdown(f"### 🤖 Assistant:\n{reply}")
        st.button("🔊 Speak Response", on_click=lambda: speak(reply))
        plot_emotions(emotion)

# ----------------------------------------------------------
# HISTORY MODE
# ----------------------------------------------------------
elif mode == "🧾 History":
    st.subheader("📜 Conversation History")
    if os.path.exists(HISTORY_FILE):
        try:
            with open(HISTORY_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
            if not data:
                st.info("No conversations yet.")
            else:
                for entry in reversed(data[-10:]):
                    st.markdown(f"🕒 *{entry['timestamp']}*")
                    st.markdown(f"**You:** {entry['user']}")
                    st.markdown(f"**🤖 Assistant:** {entry['reply']}")
                    st.caption(f"Intent: {entry['intent']} | Sentiment: {entry['sentiment']} | Emotion: {entry['emotion']}")
                    st.divider()
        except json.JSONDecodeError:
            st.error("⚠️ History file is corrupted. Delete 'chat_history.json' to reset.")
    else:
        st.info("No conversation history found.")
