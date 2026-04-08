"""
app.py
------
Streamlit Web UI for the Hybrid Recommendation System.

Run with:
    streamlit run app.py
"""

import sys
import logging
import streamlit as st
import pandas as pd

# Suppress verbose logs in the UI
logging.basicConfig(level=logging.WARNING)

from dataset_loader import load_movielens, get_all_user_ids, get_user_rated_movies
from content_based  import ContentBasedRecommender
from collaborative  import CollaborativeFilteringRecommender
from main           import HybridRecommender
from utils          import format_recommendations_table, is_cold_start

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="🎬 Movie Recommender",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Data loading (cached)
# ---------------------------------------------------------------------------

@st.cache_data(show_spinner="Loading dataset …")
def load_data(data_dir: str):
    return load_movielens(data_dir)


@st.cache_resource(show_spinner="Building recommender engine …")
def build_engine(alpha: float, data_dir: str):
    movies_df, ratings_df = load_data(data_dir)
    return HybridRecommender(movies_df, ratings_df, alpha=alpha), movies_df, ratings_df


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
st.sidebar.title("⚙️ Settings")

data_dir = st.sidebar.text_input("Data directory", value="data/ml-latest-small")
alpha    = st.sidebar.slider("Collaborative weight (α)", 0.0, 1.0, 0.6, 0.05,
                             help="α=1 → pure collaborative  |  α=0 → pure content")
mode     = st.sidebar.selectbox("Mode", ["hybrid", "content", "collaborative"])
top_n    = st.sidebar.slider("Recommendations", 3, 20, 5)

# ---------------------------------------------------------------------------
# Load & build
# ---------------------------------------------------------------------------
try:
    engine, movies_df, ratings_df = build_engine(alpha, data_dir)
except Exception as exc:
    st.error(f"Failed to build engine: {exc}")
    st.stop()

all_user_ids = get_all_user_ids(ratings_df)

# ---------------------------------------------------------------------------
# Main UI
# ---------------------------------------------------------------------------
st.title("🎬 Hybrid Movie Recommendation System")
st.caption("Content-Based × Collaborative Filtering — powered by cosine similarity")

col_left, col_right = st.columns([1, 2])

with col_left:
    st.subheader("Select User")
    user_id = st.selectbox("User ID", all_user_ids)

    user_history = get_user_rated_movies(ratings_df, user_id)
    cold         = is_cold_start(ratings_df, user_id)

    st.metric("Ratings given", len(user_history))
    st.metric("Cold-start?", "Yes" if cold else "No")

    if cold:
        st.warning("⚠️  Cold-start user — content-based weight boosted automatically.")

    if not user_history.empty:
        st.subheader("Rated Movies")
        history_display = (
            user_history
            .merge(movies_df, on="movieId")[["title", "rating"]]
            .sort_values("rating", ascending=False)
        )
        st.dataframe(history_display.reset_index(drop=True), height=260)

with col_right:
    st.subheader(f"Top-{top_n} Recommendations  ({mode.capitalize()} mode)")

    with st.spinner("Generating recommendations …"):
        recs = engine.recommend(user_id, top_n=top_n, mode=mode)

    if recs:
        recs_df = format_recommendations_table(recs, movies_df)
        st.dataframe(recs_df, use_container_width=True)

        # Score bar chart
        st.bar_chart(recs_df.set_index("Title")["Score"])
    else:
        st.info("No recommendations found for this user.")

# ---------------------------------------------------------------------------
# Explore similar section
# ---------------------------------------------------------------------------
st.divider()
explore_col1, explore_col2 = st.columns(2)

with explore_col1:
    st.subheader("🔍 Similar Movies (Content-Based)")
    movie_options = movies_df[["movieId", "title"]].copy()
    movie_options["label"] = movie_options["title"] + " (id=" + movie_options["movieId"].astype(str) + ")"
    selected_label = st.selectbox("Pick a movie", movie_options["label"].tolist())
    selected_id = int(movie_options[movie_options["label"] == selected_label]["movieId"].iloc[0])

    if st.button("Find Similar Movies"):
        sim_movies = engine.cb.get_similar_movies(selected_id, top_n=5)
        if sim_movies:
            st.dataframe(format_recommendations_table(sim_movies, movies_df), use_container_width=True)
        else:
            st.info("No similar movies found.")

with explore_col2:
    st.subheader("👥 Similar Users (Collaborative)")
    query_user = st.selectbox("Pick a user", all_user_ids, key="sim_user")
    if st.button("Find Similar Users"):
        sim_users = engine.cf.get_similar_users(query_user, top_n=5)
        if sim_users:
            su_df = pd.DataFrame(sim_users)
            su_df.index += 1
            st.dataframe(su_df, use_container_width=True)
        else:
            st.info("No similar users found.")

# ---------------------------------------------------------------------------
# Algorithm explainer
# ---------------------------------------------------------------------------
with st.expander("📖 How does this work?"):
    st.markdown("""
### Cosine Similarity
$$\\cos(\\theta) = \\frac{\\mathbf{A} \\cdot \\mathbf{B}}{\\|\\mathbf{A}\\| \\|\\mathbf{B}\\|}$$

Two vectors are identical when cosine similarity = 1, and orthogonal (no overlap) when = 0.

### Content-Based Filtering
Each movie is represented as a binary **genre vector** (e.g. `[Action=1, Comedy=0, Drama=1, …]`).
A **user profile** is the weighted average of genre vectors for all rated movies (weight = rating).
We then rank unseen movies by their cosine similarity to the user profile.

### Collaborative Filtering (User-User)
We build a **user × movie rating matrix**, mean-centre each user's row (to remove bias),
and compute the pairwise cosine similarity between every user.
Predictions use a **weighted average** of top-K neighbours' ratings.

### Hybrid Score
$$\\text{hybrid} = \\alpha \\times \\text{CF score} + (1-\\alpha) \\times \\text{CB score}$$

α is tunable via the sidebar slider.  For cold-start users α is automatically reduced.
    """)
