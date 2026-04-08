"""
utils.py
--------
Shared utility functions used by both filtering modules:
  - Cosine similarity computation
  - Score normalisation
  - Pretty-printing helpers
"""

import numpy as np
import pandas as pd
from typing import Union


# ---------------------------------------------------------------------------
# Similarity
# ---------------------------------------------------------------------------

def cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """
    Compute cosine similarity between two 1-D vectors.

    Formula
    -------
        cos(θ) = (A · B) / (‖A‖ × ‖B‖)

    Returns a value in [0, 1] for non-negative vectors (e.g. TF-IDF / genre
    one-hot), and in [-1, 1] for general real-valued vectors (e.g. centred
    user ratings used in collaborative filtering).
    """
    norm_a = np.linalg.norm(vec_a)
    norm_b = np.linalg.norm(vec_b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(np.dot(vec_a, vec_b) / (norm_a * norm_b))


def cosine_similarity_matrix(matrix: np.ndarray) -> np.ndarray:
    """
    Compute the pairwise cosine-similarity matrix for all rows of *matrix*.

    Parameters
    ----------
    matrix : shape (n_items, n_features)

    Returns
    -------
    sim_matrix : shape (n_items, n_items)  — symmetric, diagonal = 1
    """
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    # Replace zero norms to avoid division by zero
    norms = np.where(norms == 0, 1e-10, norms)
    normalised = matrix / norms
    return normalised @ normalised.T


# ---------------------------------------------------------------------------
# Normalisation helpers
# ---------------------------------------------------------------------------

def min_max_normalise(scores: np.ndarray) -> np.ndarray:
    """Scale scores to [0, 1] using min-max normalisation."""
    s_min, s_max = scores.min(), scores.max()
    if s_max == s_min:
        return np.ones_like(scores)
    return (scores - s_min) / (s_max - s_min)


# ---------------------------------------------------------------------------
# Display helpers
# ---------------------------------------------------------------------------

def print_recommendations(
    title: str,
    recommendations: list[dict],
    movies_df: pd.DataFrame,
) -> None:
    """
    Pretty-print a ranked list of movie recommendations.

    Parameters
    ----------
    title           : Section heading to display
    recommendations : List of dicts with keys 'movieId' and 'score'
    movies_df       : Full movies DataFrame for title lookup
    """
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")

    if not recommendations:
        print("  (no recommendations available)")
        return

    movie_lookup = movies_df.set_index("movieId")["title"].to_dict()

    for rank, rec in enumerate(recommendations, start=1):
        movie_id = rec["movieId"]
        score    = rec["score"]
        name     = movie_lookup.get(movie_id, f"Unknown ({movie_id})")
        bar      = "█" * int(score * 20)  # simple ASCII bar (max 20 chars)
        print(f"  {rank}. {name:<45}  score={score:.4f}  {bar}")

    print()


def format_recommendations_table(
    recommendations: list[dict],
    movies_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Return recommendations as a tidy DataFrame (useful for Streamlit).

    Columns: Rank | Title | Genres | Score
    """
    movie_lookup = movies_df.set_index("movieId")[["title", "genres"]]
    rows = []
    for rank, rec in enumerate(recommendations, start=1):
        mid   = rec["movieId"]
        score = rec["score"]
        row   = movie_lookup.loc[mid] if mid in movie_lookup.index else pd.Series({"title": "Unknown", "genres": "-"})
        rows.append({
            "Rank":   rank,
            "Title":  row["title"],
            "Genres": row["genres"],
            "Score":  round(score, 4),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Cold-start detection
# ---------------------------------------------------------------------------

def is_cold_start(ratings_df: pd.DataFrame, user_id: int, min_ratings: int = 3) -> bool:
    """
    Return True when a user has fewer than *min_ratings* ratings in the
    system — indicating a cold-start situation where collaborative filtering
    alone will be unreliable.
    """
    n = (ratings_df["userId"] == user_id).sum()
    return n < min_ratings
