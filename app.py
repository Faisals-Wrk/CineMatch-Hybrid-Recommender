import streamlit as st
import pandas as pd
import requests
from data_loader import load_data
from recommender import MovieRecommender

# --- PAGE CONFIG ---
st.set_page_config(page_title="CineMatch Pro", layout="wide")

# --- API KEY (HIDDEN FROM UI) ---
# We hardcode it here so it doesn't show up in the app interface
API_KEY = "a34cb844435b0aa3a992bd3c28db6493"

# --- CUSTOM CSS ---
st.markdown("""
<style>
    .stButton>button { width: 100%; background-color: #FF4B4B; color: white; }
    .movie-card { text-align: center; font-size: 14px; }
    /* Hide the 'Manage App' button usually seen in Streamlit */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

# --- HELPER: POSTER FETCHER ---
def fetch_poster(tmdb_id):
    if pd.isna(tmdb_id):
        return "https://via.placeholder.com/500x750?text=No+ID"
    
    try:
        movie_id = int(tmdb_id)
        url = f"https://api.themoviedb.org/3/movie/{movie_id}?api_key={API_KEY}&language=en-US"
        data = requests.get(url, timeout=1).json()
        poster_path = data.get('poster_path')
        if poster_path:
            return f"https://image.tmdb.org/t/p/w500/{poster_path}"
    except:
        pass
    return "https://via.placeholder.com/500x750?text=No+Image"

# --- SIDEBAR (CLEAN) ---
with st.sidebar:
    st.header("🍿 CineMatch Pro")
    st.info("**About**\n\nHybrid Engine:\n1. Content-Based (TF-IDF)\n2. Collaborative (SVD)")
    st.markdown("---")
    st.caption("Powered by TMDB & MovieLens")

# --- MAIN APP ---
st.title("CineMatch Pro")
st.subheader("Hybrid Recommendation Engine")

# --- LOAD DATA ---
@st.cache_data
def get_data_from_loader():
    return load_data()

try:
    movies_df, ratings_df, tags_df, links_df = get_data_from_loader()
    
    @st.cache_resource
    def get_recommender():
        return MovieRecommender(movies_df, ratings_df, tags_df, links_df)
    
    recommender = get_recommender()

    # --- TABS ---
    tab1, tab2 = st.tabs(["🔍 Similar Movies", "⭐ Predict Rating"])

    # TAB 1: CONTENT BASED (10 RECS)
    with tab1:
        st.write("### Find movies based on plot & genre")
        movie_list = movies_df['title'].sort_values().unique()
        selected_movie = st.selectbox("Pick a movie:", movie_list)

        if st.button("Recommend"):
            # Fetch 10 recommendations instead of 5
            recs = recommender.get_content_recommendations(selected_movie, num_recommendations=10)
            
            if not recs.empty:
                # DISPLAY LOOP: Create rows of 5
                # We iterate in chunks of 5 to create a nice grid
                for i in range(0, len(recs), 5):
                    cols = st.columns(5)
                    batch = recs.iloc[i:i+5]
                    
                    for (index, row), col in zip(batch.iterrows(), cols):
                        with col:
                            tmdb_id = row.get('tmdbId', None)
                            poster = fetch_poster(tmdb_id)
                            
                            st.image(poster, use_container_width=True)
                            st.markdown(f"**{row['title']}**")
                            st.caption(f"_{row['genres_str'][:20]}..._")
            else:
                st.warning("No recommendations found.")

    # TAB 2: COLLABORATIVE
    with tab2:
        st.write("### Predict User Rating")
        c1, c2 = st.columns([1, 2])
        with c1: user_id = st.number_input("User ID", 1, 600, 1)
        with c2: movie_to_rate = st.selectbox("Movie:", movie_list, key="collab")
            
        if st.button("Predict"):
            pred = recommender.predict_user_rating(user_id, movie_to_rate)
            if pred:
                st.metric("Predicted Rating", f"{pred:.1f} / 5.0")
                if pred > 4.0: st.balloons()
            else:
                st.error("Not enough data to predict.")

except Exception as e:
    st.error(f"Error: {e}")