import streamlit as st
from googleapiclient.discovery import build
import pandas as pd
from transformers import pipeline
from config import YOUTUBE_API_KEY

# ---------------------- YouTube API Setup ----------------------
youtube = build("youtube", "v3", developerKey=YOUTUBE_API_KEY)

# ---------------------- Sentiment Pipeline ----------------------
sentiment_pipeline = pipeline(
    "sentiment-analysis",
    model="nlptown/bert-base-multilingual-uncased-sentiment"
)
def bert_sentiment(comments):
    results = sentiment_pipeline(comments)
    df = pd.DataFrame(comments, columns=["Comment"])
    df["Sentiment"] = [res['label'] for res in results]

    # Map BERT labels to Positive / Neutral / Negative
    mapping = {
        '1 star': 'Negative',
        '2 stars': 'Negative',
        '3 stars': 'Neutral',
        '4 stars': 'Positive',
        '5 stars': 'Positive'
    }
    df["Sentiment"] = df["Sentiment"].map(mapping)
    return df

# ---------------------- Streamlit Page Config ----------------------
st.set_page_config(layout="wide")

st.markdown("""
<style>
.stApp { background-color: #0f1117; color: white; }
.card {
    background:#1c1f2a;
    padding:20px;
    border-radius:15px;
    margin:10px;
    transition:0.3s;
}
.card:hover {
    transform:translateY(-5px);
    box-shadow:0 8px 20px rgba(99,102,241,0.5);
}
</style>
""", unsafe_allow_html=True)

# ---------------------- Get All YouTube Comments ----------------------
def get_all_comments(video_id):
    comments = []
    request = youtube.commentThreads().list(
        part="snippet",
        videoId=video_id,
        maxResults=100,
        textFormat="plainText"
    )

    while request:
        response = request.execute()
        for item in response.get("items", []):
            comments.append(item["snippet"]["topLevelComment"]["snippet"]["textDisplay"])
        request = youtube.commentThreads().list_next(request, response)
    return comments

# ---------------------- Check Selected Video ----------------------
if "selected_video" not in st.session_state:
    st.warning("No video selected")
    st.stop()

video = st.session_state.selected_video
st.title(f"📊 Sentiment Analysis")
st.subheader(video["title"])

# ---------------------- Analyze Comments ----------------------
with st.spinner("Fetching and analyzing all comments..."):
    comments = get_all_comments(video["video_id"])
    if not comments:
        st.warning("No comments found for this video.")
        st.stop()
    df = bert_sentiment(comments)

# ---------------------- Split Comments by Sentiment ----------------------
positive = df[df["Sentiment"] == "Positive"]
neutral  = df[df["Sentiment"] == "Neutral"]
negative = df[df["Sentiment"] == "Negative"]

total = len(df)

# ---------------------- Progress Bars ----------------------
st.markdown("### Overall Sentiment")

st.progress(len(positive)/total)
st.write(f"😊 Positive: {len(positive)} ({len(positive)/total*100:.1f}%)")

st.progress(len(neutral)/total)
st.write(f"😐 Neutral: {len(neutral)} ({len(neutral)/total*100:.1f}%)")

st.progress(len(negative)/total)
st.write(f"😡 Negative: {len(negative)} ({len(negative)/total*100:.1f}%)")

# ---------------------- Display Comments in Cards ----------------------
col1, col2, col3 = st.columns(3)

def display_card(title, data):
    st.markdown(f"<div class='card'><h3>{title}</h3>", unsafe_allow_html=True)
    for comment in data["Comment"]:
        st.write("•", comment)
    st.markdown("</div>", unsafe_allow_html=True)

with col1:
    display_card("😊 Positive Comments", positive.head(20))

with col2:
    display_card("😐 Neutral Comments", neutral.head(20))

with col3:
    display_card("😡 Negative Comments", negative.head(20))

# ---------------------- Graph Page Button ----------------------
if st.button("📈 Go to Graph Analysis"):
    st.session_state.df = df
    st.query_params["page"] = "graph"
    st.rerun()