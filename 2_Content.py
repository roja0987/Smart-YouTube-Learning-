import streamlit as st
import os
import yt_dlp
import whisper
import matplotlib.pyplot as plt
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from googleapiclient.discovery import build
from config import YOUTUBE_API_KEY  # Make sure you have this file with your API key

# ------------------ PAGE CONFIG ------------------
st.set_page_config(page_title="Content Analysis", layout="wide")
st.title("📄 Content Analysis")

# ------------------ CHECK VIDEO SELECTION ------------------
if "selected_video" not in st.session_state:
    st.warning("No video selected.")
    st.stop()

video = st.session_state.selected_video
video_id = video["video_id"]
video_title = video["title"]
st.subheader(video_title)

# ------------------ YOUTUBE API ------------------
youtube = build("youtube", "v3", developerKey=YOUTUBE_API_KEY)

# Get Video Statistics
video_response = youtube.videos().list(
    part="statistics,snippet",
    id=video_id
).execute()

stats = video_response["items"][0]["statistics"]
snippet = video_response["items"][0]["snippet"]
channel_id = snippet["channelId"]

# Get Channel Subscribers
channel_response = youtube.channels().list(
    part="statistics",
    id=channel_id
).execute()

subscriber_count = channel_response["items"][0]["statistics"].get("subscriberCount", "0")
likes = stats.get("likeCount", "0")
views = stats.get("viewCount", "0")
comments = stats.get("commentCount", "0")

# ------------------ DISPLAY STATS ------------------
col1, col2, col3, col4 = st.columns(4)
col1.metric("👍 Likes", likes)
col2.metric("👀 Views", views)
col3.metric("💬 Comments", comments)
col4.metric("👥 Subscribers", subscriber_count)
st.divider()

# ------------------ DOWNLOAD AUDIO ------------------
st.subheader("🎙 Converting Speech to Text...")
audio_file = f"{video_id}.mp3"

if not os.path.exists(audio_file):
    with st.spinner("Downloading audio..."):
        ydl_opts = {
            'format': 'bestaudio/best',
            'outtmpl': f'{video_id}.%(ext)s',
            'quiet': False,
            'ffmpeg_location': r'C:\Users\roja6\Downloads\ffmpeg-master-latest-win64-gpl-shared\ffmpeg-master-latest-win64-gpl-shared\bin',
            'postprocessors': [{
                'key': 'FFmpegExtractAudio',
                'preferredcodec': 'mp3',
            }],
        }
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            ydl.download([f"https://www.youtube.com/watch?v={video_id}"])

# ------------------ WHISPER TRANSCRIPTION ------------------
st.subheader("📝 Transcript")
model = whisper.load_model("tiny")
with st.spinner("Transcribing audio..."):
    result = model.transcribe(audio_file, fp16=False, initial_prompt=None)
    transcript_text = result["text"]

st.text_area("Video Speech Text", transcript_text, height=300)
st.divider()

# ------------------ SENTIMENT ANALYSIS ------------------
st.subheader("📊 Content Score")
analyzer = SentimentIntensityAnalyzer()
score = analyzer.polarity_scores(transcript_text)
compound_score = score["compound"]
percentage = round((compound_score + 1) * 50, 2)

st.progress(int(percentage))
st.write(f"### Score: {percentage}%")

# ------------------ BAR CHART ------------------
fig, ax = plt.subplots()
ax.bar(["Content Score"], [percentage], color="skyblue")
ax.set_ylim(0, 100)
ax.set_ylabel("Score %")
st.pyplot(fig)

st.success("Analysis Completed ✅")