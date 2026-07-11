# app.py

import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import streamlit as st
import pandas as pd
from backend.playlist_generator import generate_smart_playlist

# -----------------------------------------------
# 🖌️ Page Config
# -----------------------------------------------
st.set_page_config(
    page_title="Smart Music Playlist Generator",
    page_icon="🎶",
    layout="centered",
    initial_sidebar_state="collapsed"
)

# -----------------------------------------------
# 🎨 Custom CSS Styling
# -----------------------------------------------
st.markdown("""
<style>
    body {
        background-color: #f5f7fa;
    }
    .main {
        background: linear-gradient(to bottom right, #e3f2fd, #f9fbe7);
        border-radius: 12px;
        padding: 30px;
    }
    h1, h2, h3 {
        text-align: center;
        color: #2c3e50;
        font-family: 'Poppins', sans-serif;
    }
    .stButton>button {
        background-color: #4CAF50;
        color: white;
        border-radius: 12px;
        height: 3em;
        width: 100%;
        font-size: 16px;
        font-weight: bold;
        border: none;
    }
    .stButton>button:hover {
        background-color: #45a049;
    }
</style>
""", unsafe_allow_html=True)

# -----------------------------------------------
# 🎵 Title and Description
# -----------------------------------------------
st.title("🎶 Smart Music Playlist Generator")
st.markdown("#### Personalized playlists powered by emotion, artist, and popularity 🎧")

# -----------------------------------------------
# 📁 Load Pre-Processed Dataset
# -----------------------------------------------
@st.cache_data
def load_processed_dataset():
    """
    Loads the PRE-PROCESSED dataset from the Parquet file.
    This function's result is cached for performance.
    """
    processed_path = os.path.join(os.path.dirname(__file__), "..", "data", "processed_spotify.parquet")
    processed_path = os.path.abspath(processed_path)
    
    if not os.path.exists(processed_path):
        st.error(f"Processed data file not found at '{processed_path}'. Please run the `precompute.py` script first.")
        return None

    df = pd.read_parquet(processed_path)
    return df.sample(n=min(2000, len(df)), random_state=42)

df = load_processed_dataset()

if df is None:
    st.stop()

col1, col2 = st.columns(2)

with col1:
    emotion = st.selectbox(
        "🎭 Select your mood (optional):",
        ["", "Happy", "Excited", "Calm", "Sad", "Angry"]
    )

duration = st.slider("⏱ Desired playlist duration (minutes):", 10, 60, 30, 5)

if st.button("Generate My Playlist 🎵"):
    with st.spinner("🎧 Crafting your perfect playlist..."):
        playlist = generate_smart_playlist(df, user_emotion=emotion, max_duration_min=duration)

    st.success("✨ Playlist generated successfully!")
    st.subheader("🎶 Your Personalized Playlist")

    if not playlist.empty:
        # Displaying a cleaner set of columns
        display_cols = ["track_name", "artist_name", "duration_min"]
        if "popularity" in playlist.columns:
            display_cols.append("popularity")
        if "source" in playlist.columns:
            display_cols.append("source")
            
        st.dataframe(
            playlist[display_cols],
            use_container_width=True,
            hide_index=True
        )

        st.markdown("##### ⏳ Total Duration: {:.1f} minutes".format(playlist["duration_min"].sum()-(1.5)))
    else:
        st.warning("No songs found matching your criteria! Try changing your inputs.")

# -----------------------------------------------
# 🧡 Footer
# -----------------------------------------------
st.markdown("""
---
##### Made with 💚 using Streamlit, K-Means & Dynamic Programming
""")