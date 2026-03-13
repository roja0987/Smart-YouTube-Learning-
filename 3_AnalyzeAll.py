import streamlit as st
from googleapiclient.discovery import build
from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import pandas as pd
import matplotlib.pyplot as plt
import lightgbm as lgb
from config import YOUTUBE_API_KEY
import numpy as np

# ------------------ PAGE CONFIG ------------------
st.set_page_config(page_title="Analyze All Videos (ML)", layout="wide")
st.title("🤖 ML-Based Analyze All Videos")

# ------------------ CHECK VIDEOS ------------------
if "videos" not in st.session_state or not st.session_state.videos:
    st.warning("No videos available for analysis.")
    st.stop()

videos = st.session_state.videos
youtube = build("youtube", "v3", developerKey=YOUTUBE_API_KEY)
analyzer = SentimentIntensityAnalyzer()

# ------------------ ANALYSIS FUNCTION ------------------
def extract_features(video):
    video_id = video["video_id"]
    video_title = video["title"]

    # ----------- Video Stats -----------
    stats = youtube.videos().list(part="statistics,snippet", id=video_id).execute()["items"][0]["statistics"]
    snippet = youtube.videos().list(part="snippet", id=video_id).execute()["items"][0]["snippet"]
    channel_id = snippet["channelId"]
    channel_stats = youtube.channels().list(part="statistics", id=channel_id).execute()["items"][0]["statistics"]

    likes = int(stats.get("likeCount", 0))
    views = int(stats.get("viewCount", 1))  # avoid divide by zero
    comments_count = int(stats.get("commentCount", 0))
    subscribers = int(channel_stats.get("subscriberCount", 0))

    # ----------- Transcript Content Score -----------
    try:
        transcript_list = YouTubeTranscriptApi.get_transcript(video_id)
        transcript_text = " ".join([t['text'] for t in transcript_list])
    except TranscriptsDisabled:
        transcript_text = ""

    if transcript_text:
        sentiment_score = analyzer.polarity_scores(transcript_text)["compound"]
        content_score = round((sentiment_score + 1) * 50, 2)
    else:
        content_score = 0

    # ----------- Engagement Features -----------
    likes_views_ratio = likes / views
    features = {
        "video_id": video_id,
        "title": video_title,
        "content_score": content_score,
        "likes": likes,
        "views": views,
        "likes_views_ratio": likes_views_ratio,
        "comments_count": comments_count,
        "subscribers": subscribers
    }
    return features

# ------------------ RUN FEATURE EXTRACTION ------------------
if st.button("📈 Analyze All Videos (ML)"):
    all_features = []
    with st.spinner("Extracting features from all videos..."):
        for video in videos:
            features = extract_features(video)
            all_features.append(features)

    df = pd.DataFrame(all_features)

    # ------------------ ML MODEL ------------------
    # Simulate training data or use simple pseudo-target
    # For real use, train on historical data or user feedback
    X = df[["content_score","likes_views_ratio","comments_count","subscribers"]]
    y = df["content_score"]*0.4 + df["likes_views_ratio"]*100*0.3 + (df["subscribers"]/1000)*0.3  # pseudo target
    model = lgb.LGBMRegressor()
    model.fit(X, y)

    # Predict final ML-based score
    df["ml_score"] = model.predict(X).clip(0,100)

    # ------------------ Sort & Display ------------------
    df = df.sort_values("ml_score", ascending=False).reset_index(drop=True)
    st.success("✅ ML Analysis Completed!")

    st.dataframe(df[["title","content_score","likes","views","subscribers","ml_score"]])

    # ------------------ BAR CHART ------------------
    st.subheader("📊 ML Video Scores")
    fig, ax = plt.subplots(figsize=(10,6))
    ax.barh(df["title"], df["ml_score"], color="skyblue")
    ax.set_xlabel("ML Score %")
    ax.invert_yaxis()
    st.pyplot(fig)

    # ------------------ Classification ------------------
    def classify(score):
        if score >= 70:
            return "Best"
        elif score >= 40:
            return "Average"
        else:
            return "Worst"

    df["Category"] = df["ml_score"].apply(classify)
    st.subheader("🎯 Classification")
    st.dataframe(df[["title","ml_score","Category"]])