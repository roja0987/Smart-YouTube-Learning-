import streamlit as st
from googleapiclient.discovery import build
from config import YOUTUBE_API_KEY
import pandas as pd
import numpy as np
import lightgbm as lgb

# ------------------ PAGE CONFIG ------------------
st.set_page_config(
    page_title="Smart YouTube Learning",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ------------------ SESSION STATE ------------------
if "videos" not in st.session_state:
    st.session_state.videos = []

if "search_query" not in st.session_state:
    st.session_state.search_query = ""

if "next_page_token" not in st.session_state:
    st.session_state.next_page_token = None

# ------------------ ROUTING ------------------
current_page = st.query_params.get("page", "home")
def navigate(page):
    st.query_params["page"] = page

# ------------------ CUSTOM CSS ------------------
st.markdown("""
<style>
/* ===== SIDEBAR ===== */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0b1220 0%, #0f172a 100%);
    border-right: 1px solid #1e293b;
    width: 260px !important;
    padding-top: 25px;
}
section[data-testid="stSidebar"] > div { padding-top: 0rem; }
section[data-testid="stSidebar"] * { color: #cbd5e1 !important; font-family: "Segoe UI", sans-serif; }
section[data-testid="stSidebar"] .stButton > button {
    width: 100%; background: transparent; color: #94a3b8; border: none;
    text-align: left; padding: 10px 14px; border-radius: 10px; font-weight: 500;
}
section[data-testid="stSidebar"] .stButton > button:hover { background: #1e293b; color: #ffffff; transform: translateX(4px); }
section[data-testid="stSidebar"] .stButton > button:focus { background: linear-gradient(90deg, #2563eb, #3b82f6); color: white; box-shadow: 0 0 12px rgba(59,130,246,0.5); }
section[data-testid="stSidebar"] h1, section[data-testid="stSidebar"] h2 { color: #ffffff; font-weight: 600; margin-bottom: 20px; }

/* ===== SCROLLBAR ===== */
section[data-testid="stSidebar"] ::-webkit-scrollbar { width: 6px; }
section[data-testid="stSidebar"] ::-webkit-scrollbar-thumb { background: #1e293b; border-radius: 10px; }
section[data-testid="stSidebar"] ::-webkit-scrollbar-thumb:hover { background: #334155; }

/* Hide header/footer */
header, footer { visibility: hidden; }

/* Remove top padding */
.block-container { padding-top: 1rem; }

/* Center content */
.main .block-container { max-width: 1200px; padding-top: 2rem; }
.stApp { background: linear-gradient(135deg, #0f172a, #0b1120); color: white; }

/* Video Card */
.video-card { background-color: #1e293b; border-radius: 16px; padding: 14px; transition: 0.3s; box-shadow: 0 4px 20px rgba(0,0,0,0.3); }
.video-card:hover { transform: translateY(-6px); box-shadow: 0 12px 30px rgba(99,102,241,0.35); }
.video-thumb { width: 100%; border-radius: 12px; }
.video-title { font-size: 15px; font-weight: 600; margin-top: 10px; height: 45px; overflow: hidden; }
.video-channel { font-size: 13px; color: #9ca3af; margin-bottom: 8px; }
.watch-btn { display: block; text-align: center; padding: 8px; border-radius: 8px; background: #2563eb; color: white; text-decoration: none; font-size: 14px; margin-top: 8px; }
.watch-btn:hover { background: #7c3aed; }

/* Analyze Buttons */
div.stButton > button { width: 100%; border-radius: 8px; background: #2563eb !important; color: white !important; border: none !important; padding: 8px 10px !important; font-size: 14px !important; font-weight: 500 !important; transition: 0.2s ease-in-out !important; }
div.stButton > button:hover { background: #7c3aed !important; color: white !important; transform: translateY(-2px); }
div.stButton > button:focus, div.stButton > button:active { background: #2563eb !important; color: white !important; box-shadow: none !important; outline: none !important; }

/* Header */
.header { font-size: 40px; font-weight: 700; text-align: center; margin-bottom: 40px; background: linear-gradient(90deg, #3b82f6, #a855f7); -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
</style>
""", unsafe_allow_html=True)

# ------------------ HEADER ------------------
st.markdown('<div class="header">Smart YouTube Learning</div>', unsafe_allow_html=True)

# ------------------ YOUTUBE API ------------------
youtube = build("youtube", "v3", developerKey=YOUTUBE_API_KEY)

# ------------------ YOUTUBE SEARCH FUNCTION ------------------
def search_youtube(query, page_token=None, max_results=15):
    request = youtube.search().list(
        part="snippet",
        q=query,
        type="video",
        maxResults=max_results,
        pageToken=page_token
    )
    response = request.execute()

    videos = []
    for item in response["items"]:
        videos.append({
            "title": item["snippet"]["title"],
            "channel": item["snippet"]["channelTitle"],
            "thumbnail": item["snippet"]["thumbnails"]["high"]["url"],
            "video_id": item["id"]["videoId"]
        })

    return videos, response.get("nextPageToken")

# ================== HOME PAGE ==================
if current_page == "home":
    col1, col2 = st.columns([8, 1])

    with col1:
        st.session_state.search_query = st.text_input(
            "Search",
            value=st.session_state.search_query,
            placeholder="Search on YouTube...",
            label_visibility="collapsed"
        )

    with col2:
        search_clicked = st.button("🔍")

    # -------- SEARCH CLICK --------
    if search_clicked and st.session_state.search_query.strip():
        st.session_state.videos, st.session_state.next_page_token = search_youtube(
            st.session_state.search_query
        )
        st.rerun()

    # ------------------ VIDEO GRID ------------------
    if st.session_state.videos:
        for i in range(0, len(st.session_state.videos), 3):
            row_videos = st.session_state.videos[i:i+3]
            cols = st.columns(3)

            for j, video in enumerate(row_videos):
                with cols[j]:
                    st.markdown(f"""
                    <div class="video-card">
                        <img class="video-thumb" src="{video['thumbnail']}">
                        <div class="video-title">{video['title']}</div>
                        <div class="video-channel">{video['channel']}</div>
                        <a href="https://www.youtube.com/watch?v={video['video_id']}" 
                           target="_blank" class="watch-btn">
                           ▶ Watch on YouTube
                        </a>
                    </div>
                    """, unsafe_allow_html=True)

                    if st.button("📊 Analyze Comments", key=f"analyze_comments_{video['video_id']}_{i}_{j}"):
                        st.session_state.selected_video = video
                        st.switch_page("pages/1_Analysis.py")
                        st.rerun()

                    if st.button("📄 Content Analysis", key=f"content_analysis_{video['video_id']}_{i}_{j}"):
                        st.session_state.selected_video = video
                        st.switch_page("pages/2_Content.py")
                        st.rerun()

    # ------------------ LOAD MORE BUTTON ------------------
    if st.session_state.next_page_token:
        if st.button("⬇ Load More Videos"):
            more_videos, st.session_state.next_page_token = search_youtube(
                st.session_state.search_query,
                page_token=st.session_state.next_page_token
            )
            st.session_state.videos.extend(more_videos)
            st.rerun()
    if st.session_state.videos:
     if st.button("📊 Analyze All Videos"):
        st.session_state.analyze_all = True
        st.switch_page("pages/3_AnalyzeAll.py")