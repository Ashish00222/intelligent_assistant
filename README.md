Intelligent Assistant
A Multimodal AI Assistant with Speech, Video, Emotion & Intent Understanding

Developed by: Ashish Kumar Sahu

Overview

Intelligent Assistant is a multimodal AI system that understands user input through text, voice, and video, analyzes the emotional context and intent behind the message, and generates a natural, conversational response.

It is designed to demonstrate modern AI capabilities such as:
✔ Speech-to-text (Whisper)
✔ Intent classification
✔ Sentiment analysis
✔ Emotion detection
✔ Conversational reply generation
✔ Text-to-speech
✔ Video speech extraction
✔ Conversation history logging

All features run inside a Streamlit web interface.

Key Features
1. Text Mode

Users type a message

System detects:

-> Intent
-> Sentiment
-> Emotion

Generates a natural reply using DialoGPT

Displays helpful suggestions (study tips, motivation, stress-relief, etc.)

Plots an emotion bar graph

2. Voice Mode

Record voice directly inside the browser

Whisper transcribes the audio

System analyzes intent, sentiment, emotion

AI assistant generates a conversational response

Optional text-to-speech playback

3. Video Mode

Upload MP4/MKV video

FFmpeg extracts audio from the video

Whisper converts speech to text

Intent + Emotion + Sentiment analysis

AI responds intelligently

4. History Mode

Saves every interaction in chat_history.json

Stores:

Timestamp

User query

Intent

Sentiment

Emotion

Assistant reply

Displays last 10 interactions in UI

-> AI Models Used
-> Speech Recognition

Whisper Tiny
Fast and lightweight model for transcribing voice and video audio.

Intent Classification

facebook/bart-large-mnli
Zero-shot classification model used to detect the user’s intent.

Sentiment Analysis

distilbert-base-uncased-finetuned-sst-2-english

Emotion Detection

j-hartmann/emotion-english-distilroberta-base

Response Generation

microsoft/DialoGPT-small
Produces conversational replies based on user intent, sentiment, and emotion.

Text-to-Speech

pyttsx3 (offline, local TTS engine)

📂 Folder Structure
intelligent_assistant/
│── app.py                    # Main application
│── requirements.txt          # Dependencies
│── README.md                 # Project documentation
│── chat_history.json         # Saved conversation logs
│── assets/                   # (Optional) Icons / static files
│── models/                   # (Optional) Custom models (ignored)
│── temp_video.mp4            # Temporary video file
│── video_audio.wav           # Extracted audio
│── voice.wav                 # Audio from mic
│── output.wav                # TTS output
│── .gitignore                # Ignored files


Temporary audio/video files and large model files are excluded via .gitignore.

How to Run the Project Locally
1️⃣ Clone the repository
git clone https://github.com/Ashish00222/intelligent_assistant.git
cd intelligent_assistant

2️⃣ Create a virtual environment
python -m venv ai_assistant_env
ai_assistant_env\Scripts\activate   # Windows

3️⃣ Install dependencies
pip install -r requirements.txt

4️⃣ Run the Streamlit web app
streamlit run app.py

🚧 Requirements

Python 3.8+

FFmpeg installed and added to PATH

Internet connection (to download HuggingFace models on first run)

🔮 Possible Future Improvements

These are things that can be added later:

Multilingual speech and text support

Replace DialoGPT with newer LLMs (LLaMA, Mistral, GPT models)

Add camera-based face emotion detection

UI redesign with modern animations

Deploy on Streamlit Cloud or HuggingFace Spaces

Add memory-based personalized responses