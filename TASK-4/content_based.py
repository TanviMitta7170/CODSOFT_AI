"""
content_based.py
----------------
Content-Based Filtering
=======================
Recommends movies by analysing **item features** (genres) rather than
community ratings.  A user profile vector is built by averaging the
genre vectors of movies the user has rated highly, then the cosine
similarity between that profile and every unrated movie is computed
to produce a ranked list.

Algorithm summary
-----------------
1. Represent every movie as a binary genre vector (MultiLabelBinariser).
2. Build a user-profile vector = weighted sum of genre vectors for rated
   movies (weight = normalised rating).
3. Score all unrated movies via cosine_similarity(profile, movie_vec).
4. Return the top-N highest-scoring movies.

Cold-start handling
-------------------
When a user has no rated movies, we return the globally highest-rated
movies (popularity fallback).
"""

import logging
import numpy as np
import pandas as pd
from sklearn.preprocessing import MultiLabelBinarizer

from utils import cosine_similarity, min_max_normalise

logger = logging.getLogger(__name__)


class ContentBasedRecommender:
    """
    Genre-based content filtering recommender.

    Parameters
    ----------
    movies_df  : DataFrame[movieId, title, genres]
    ratings_df : DataFrame[userId, movieId, rating]
    """

    def __init__(self, movies_df: pd.DataFrame, ratings_df: pd.DataFrame) -> None:
        self.movies_df  = movies_df.copy()
        self.ratings_df = ratings_df.copy()

        self._mlb: MultiLabelBinarizer | None = None
        self._genre_matrix: np.ndarray | None = None   # shape (n_movies, n_genres)
        self._movie_ids: list[int] = []

        self._build_genre_matrix()

    # ------------------------------------------------------------------
    # Build
    # ------------------------------------------------------------------

    def _build_genre_matrix(self) -> None:
        """Encode each movie's genres as a binary vector."""
        logger.debug("Building genre matrix …")

        # Parse pipe-separated genre strings into lists
        self.movies_df["genre_list"] = (
            self.movies_df["genres"]
            .str.split("|")
            .apply(lambda gs: [g for g in gs if g != "(no genres listed)"])
        )

        self._mlb = MultiLabelBinarizer()
        self._genre_matrix = self._mlb.fit_transform(self.movies_df["genre_list"]).astype(float)
        self._movie_ids    = self.movies_df["movieId"].tolist()

        logger.debug(
            "Genre matrix shape: %s | genres: %s",
            self._genre_matrix.shape,
            list(self._mlb.classes_),
        )

    # ------------------------------------------------------------------
    # User profile
    # ------------------------------------------------------------------

    def _build_user_profile(self, user_id: int) -> np.ndarray | None:
        """
        Construct a weighted genre-vector profile for *user_id*.

        Returns None if the user has no ratings (cold-start).
        """
        user_ratings = self.ratings_df[self.ratings_df["userId"] == user_id]

        if user_ratings.empty:
            logger.warning("User %d has no ratings – cold-start.", user_id)
            return None

        # Map movieId → genre-matrix row index
        id_to_idx = {mid: i for i, mid in enumerate(self._movie_ids)}

        profile = np.zeros(self._genre_matrix.shape[1])
        total_weight = 0.0

        for _, row in user_ratings.iterrows():
            mid    = int(row["movieId"])
            weight = float(row["rating"])
            idx    = id_to_idx.get(mid)
            if idx is None:
                continue
            profile      += weight * self._genre_matrix[idx]
            total_weight += weight

        if total_weight == 0:
            return None

        profile /= total_weight          # normalise by total weight
        return profile

    # ------------------------------------------------------------------
    # Recommend
    # ------------------------------------------------------------------

    def recommend(
        self,
        user_id: int,
        top_n: int = 5,
        exclude_rated: bool = True,
    ) -> list[dict]:
        """
        Return the top-*top_n* content-based recommendations for *user_id*.

        Parameters
        ----------
        user_id       : Target user ID
        top_n         : Number of recommendations to return
        exclude_rated : Skip movies the user has already rated

        Returns
        -------
        List of dicts: [{"movieId": int, "score": float}, …]
        """
        profile = self._build_user_profile(user_id)

        if profile is None:
            # Cold-start: fall back to global popularity
            logger.info("Cold-start for user %d – using popularity fallback.", user_id)
            return self._popularity_fallback(top_n)

        # Movies already rated by this user
        rated_ids: set[int] = set()
        if exclude_rated:
            rated_ids = set(
                self.ratings_df[self.ratings_df["userId"] == user_id]["movieId"].tolist()
            )

        # Score every movie
        scores: list[dict] = []
        for i, mid in enumerate(self._movie_ids):
            if mid in rated_ids:
                continue
            sim = cosine_similarity(profile, self._genre_matrix[i])
            scores.append({"movieId": mid, "score": sim})

        # Sort descending and normalise to [0, 1]
        scores.sort(key=lambda x: x["score"], reverse=True)
        top = scores[:top_n]

        if top:
            raw = np.array([r["score"] for r in top])
            normalised = min_max_normalise(raw)
            for rec, ns in zip(top, normalised):
                rec["score"] = float(ns)

        return top

    def _popularity_fallback(self, top_n: int) -> list[dict]:
        """
        Return most-rated movies weighted by average rating.
        Used when a user profile cannot be constructed (cold-start).
        """
        stats = (
            self.ratings_df
            .groupby("movieId")
            .agg(avg_rating=("rating", "mean"), count=("rating", "count"))
            .reset_index()
        )
        # Bayesian-like score: penalise movies with very few ratings
        C  = stats["avg_rating"].mean()   # overall mean rating
        m  = stats["count"].quantile(0.3) # minimum votes threshold
        stats["score"] = (
            stats["count"] / (stats["count"] + m) * stats["avg_rating"]
            + m / (stats["count"] + m) * C
        )
        stats = stats.sort_values("score", ascending=False).head(top_n)

        # Normalise
        raw = stats["score"].values
        ns  = min_max_normalise(raw)

        return [
            {"movieId": int(row["movieId"]), "score": float(s)}
            for (_, row), s in zip(stats.iterrows(), ns)
        ]

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def get_similar_movies(self, movie_id: int, top_n: int = 5) -> list[dict]:
        """
        Return movies most similar to *movie_id* by genre cosine similarity.
        Useful for item-to-item content-based lookups.
        """
        if movie_id not in self._movie_ids:
            logger.warning("Movie %d not found in dataset.", movie_id)
            return []

        idx = self._movie_ids.index(movie_id)
        query_vec = self._genre_matrix[idx]

        scores = []
        for i, mid in enumerate(self._movie_ids):
            if mid == movie_id:
                continue
            sim = cosine_similarity(query_vec, self._genre_matrix[i])
            scores.append({"movieId": mid, "score": sim})

        scores.sort(key=lambda x: x["score"], reverse=True)
        top = scores[:top_n]

        if top:
            raw = np.array([r["score"] for r in top])
            ns  = min_max_normalise(raw)
            for rec, s in zip(top, ns):
                rec["score"] = float(s)

        return top
