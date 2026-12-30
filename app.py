import os
import pickle
import numpy as np
import pandas as pd
import requests
import streamlit as st

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TMDB_API_KEY = os.getenv("TMDB_API_KEY", "e9d59fb38b5da2b86f37fa05320f3ae8")

FALLBACK_POSTER = (
    "data:image/svg+xml;utf8,"
    "<svg xmlns='http://www.w3.org/2000/svg' width='500' height='750'>"
    "<rect width='100%25' height='100%25' fill='%231e222b'/>"
    "<text x='50%25' y='50%25' fill='%239aa4b2' font-size='28' "
    "text-anchor='middle' dominant-baseline='middle'>Movie</text></svg>"
)


@st.cache_data(show_spinner=False)
def fetch_poster(movie_id: int) -> str:
    url = f"https://api.themoviedb.org/3/movie/{movie_id}"
    try:
        res = requests.get(url, params={"api_key": TMDB_API_KEY}, timeout=6)
        res.raise_for_status()
        data = res.json()
        poster_path = data.get("poster_path") or data.get("backdrop_path")
        if poster_path:
            return f"https://image.tmdb.org/t/p/w500{poster_path}"
    except requests.RequestException:
        pass
    return FALLBACK_POSTER


@st.cache_resource
def load_data():
    with open(os.path.join(BASE_DIR, "movie_dict.pkl"), "rb") as f:
        movies_dict = pickle.load(f)
    movies_df = pd.DataFrame(movies_dict).reset_index(drop=True)

    npz_path = os.path.join(BASE_DIR, "similarity_top25.npz")
    data = np.load(npz_path)
    return movies_df, data["indices"], data["scores"]


def recommend(movie, movies_df, top_indices):
    titles = movies_df["title"].astype(str).str.strip().str.lower()
    matches = movies_df[titles == str(movie).strip().lower()]
    if matches.empty:
        return [], []

    movie_index = int(matches.index[0])
    if movie_index >= len(top_indices):
        return [], []

    # Agar indices[movie_index][0] khud wahi movie hai toh skip karo
    raw_indices = [int(i) for i in top_indices[movie_index] if int(i) != movie_index][:5]

    recommended_movies = []
    recommended_posters = []
    id_col = next((c for c in ["movie_id", "id", "tmdb_id"] if c in movies_df.columns), None)

    for i in raw_indices:
        if i >= len(movies_df):
            continue
        row = movies_df.iloc[i]
        recommended_movies.append(str(row["title"]))
        if id_col is not None and pd.notna(row[id_col]):
            recommended_posters.append(fetch_poster(int(row[id_col])))
        else:
            recommended_posters.append(FALLBACK_POSTER)

    return recommended_movies, recommended_posters


st.title("Movie Recommender System")

try:
    movies, top_indices, top_scores = load_data()
except Exception as e:
    st.error(f"Data files load nahi ho paayin: {e}")
    st.stop()

st.caption(f"Movies: {len(movies)} | Columns: {list(movies.columns)}")

selected_movie_name = st.selectbox(
    "Select a movie",
    movies["title"].values,
)

if st.button("Recommend"):
    try:
        names, posters = recommend(selected_movie_name, movies, top_indices)
        if not names:
            st.warning("Is movie ke liye koi recommendation nahi mili.")
        else:
            cols = st.columns(len(names))
            for col, name, poster in zip(cols, names, posters):
                with col:
                    st.text(name)
                    st.image(poster, use_container_width=True)
    except Exception as e:
        st.error(f"Error: {e}")