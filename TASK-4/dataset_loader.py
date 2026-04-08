"""
dataset_loader.py
-----------------
Loads and preprocesses the MovieLens dataset (or generates a synthetic one
if the real data is unavailable). Returns clean DataFrames ready for both
content-based and collaborative filtering pipelines.
"""

import os
import logging
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Synthetic data generation (cold-start / offline fallback)
# ---------------------------------------------------------------------------

GENRES = [
    "Action", "Adventure", "Animation", "Children", "Comedy",
    "Crime", "Documentary", "Drama", "Fantasy", "Horror",
    "Musical", "Mystery", "Romance", "Sci-Fi", "Thriller",
    "War", "Western",
]

SAMPLE_MOVIES = [
    (1,  "Toy Story (1995)",               "Animation|Children|Comedy"),
    (2,  "Jumanji (1995)",                 "Adventure|Children|Fantasy"),
    (3,  "Grumpier Old Men (1995)",         "Comedy|Romance"),
    (4,  "Waiting to Exhale (1995)",        "Comedy|Drama|Romance"),
    (5,  "Father of the Bride Part II (1995)", "Comedy"),
    (6,  "Heat (1995)",                    "Action|Crime|Thriller"),
    (7,  "Sabrina (1995)",                 "Comedy|Romance"),
    (8,  "Tom and Huck (1995)",            "Adventure|Children"),
    (9,  "Sudden Death (1995)",            "Action"),
    (10, "GoldenEye (1995)",               "Action|Adventure|Thriller"),
    (11, "American President, The (1995)", "Comedy|Drama|Romance"),
    (12, "Dracula: Dead and Loving It (1995)", "Comedy|Horror"),
    (13, "Balto (1995)",                   "Adventure|Animation|Children"),
    (14, "Nixon (1995)",                   "Drama"),
    (15, "Cutthroat Island (1995)",        "Action|Adventure|Romance"),
    (16, "Casino (1995)",                  "Crime|Drama"),
    (17, "Sense and Sensibility (1995)",   "Drama|Romance"),
    (18, "Four Rooms (1995)",              "Comedy|Thriller"),
    (19, "Ace Ventura: When Nature Calls (1995)", "Comedy"),
    (20, "Money Train (1995)",             "Action|Comedy|Crime|Drama|Thriller"),
    (21, "Get Shorty (1995)",              "Action|Comedy|Crime"),
    (22, "Copycat (1995)",                 "Crime|Drama|Horror|Mystery|Thriller"),
    (23, "Assassins (1995)",               "Action|Crime|Thriller"),
    (24, "Powder (1995)",                  "Drama|Sci-Fi"),
    (25, "Leaving Las Vegas (1995)",       "Drama|Romance"),
    (26, "Othello (1995)",                 "Drama"),
    (27, "Now and Then (1995)",            "Children|Drama"),
    (28, "Persuasion (1995)",              "Drama|Romance"),
    (29, "City of Lost Children, The (1995)", "Adventure|Drama|Fantasy|Mystery|Sci-Fi"),
    (30, "Shanghai Triad (1995)",          "Crime|Drama"),
]


def _generate_synthetic_ratings(movies_df: pd.DataFrame, n_users: int = 50) -> pd.DataFrame:
    """
    Create a plausible synthetic ratings matrix with realistic sparsity.

    Each simulated user has a preferred set of genres; movies that match
    those preferences receive higher ratings with added Gaussian noise.
    """
    np.random.seed(42)
    records = []

    # Build a genre-vector for every movie (binary)
    all_genres = list(set(g for row in movies_df["genres"] for g in row.split("|")))
    genre_idx = {g: i for i, g in enumerate(all_genres)}
    movie_genre_matrix = np.zeros((len(movies_df), len(all_genres)))
    for i, row in movies_df.iterrows():
        for g in row["genres"].split("|"):
            if g in genre_idx:
                movie_genre_matrix[i, genre_idx[g]] = 1

    for user_id in range(1, n_users + 1):
        # Each user likes 2-4 genres
        liked_genres = np.random.choice(all_genres, size=np.random.randint(2, 5), replace=False)
        genre_vec = np.zeros(len(all_genres))
        for g in liked_genres:
            genre_vec[genre_idx[g]] = 1

        # Score every movie by genre overlap
        scores = movie_genre_matrix @ genre_vec
        max_score = scores.max() or 1.0
        probs = (scores / max_score) * 0.6 + 0.1  # keep minimum chance

        # Sample ~40 % of movies this user has seen
        n_rated = max(5, int(len(movies_df) * 0.4))
        rated_indices = np.random.choice(len(movies_df), size=n_rated, replace=False, p=probs / probs.sum())

        for idx in rated_indices:
            base = scores[idx] / max_score * 3.5 + 1.5  # range 1.5 – 5
            rating = float(np.clip(base + np.random.normal(0, 0.5), 1.0, 5.0))
            rating = round(rating * 2) / 2  # round to nearest 0.5
            records.append({
                "userId":  user_id,
                "movieId": int(movies_df.iloc[idx]["movieId"]),
                "rating":  rating,
            })

    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def load_movielens(data_dir: str = "data/ml-latest-small") -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Try to load the real MovieLens small dataset from *data_dir*.
    Falls back to the built-in synthetic dataset when files are absent.

    Returns
    -------
    movies_df : DataFrame with columns [movieId, title, genres]
    ratings_df: DataFrame with columns [userId, movieId, rating]
    """
    movies_path  = os.path.join(data_dir, "movies.csv")
    ratings_path = os.path.join(data_dir, "ratings.csv")

    if os.path.exists(movies_path) and os.path.exists(ratings_path):
        logger.info("Loading real MovieLens dataset from '%s'", data_dir)
        movies_df  = pd.read_csv(movies_path)
        ratings_df = pd.read_csv(ratings_path)[["userId", "movieId", "rating"]]
        logger.info("  movies=%d  ratings=%d", len(movies_df), len(ratings_df))
    else:
        logger.info("MovieLens data not found – generating synthetic dataset.")
        movies_df  = pd.DataFrame(SAMPLE_MOVIES, columns=["movieId", "title", "genres"])
        ratings_df = _generate_synthetic_ratings(movies_df)
        logger.info("  synthetic movies=%d  ratings=%d", len(movies_df), len(ratings_df))

    return movies_df, ratings_df


def get_user_rated_movies(ratings_df: pd.DataFrame, user_id: int) -> pd.DataFrame:
    """Return all (movieId, rating) rows for a given user."""
    return ratings_df[ratings_df["userId"] == user_id][["movieId", "rating"]]


def get_all_user_ids(ratings_df: pd.DataFrame) -> list[int]:
    """Return a sorted list of unique user IDs."""
    return sorted(ratings_df["userId"].unique().tolist())
