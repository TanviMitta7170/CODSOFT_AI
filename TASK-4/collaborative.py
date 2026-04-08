"""
collaborative.py
----------------
Collaborative Filtering (Memory-Based, User-User)
==================================================
Recommends movies based on the behaviour of *similar users* rather than
item features.  The core intuition: if user A and user B have rated the
same movies similarly in the past, movies that B loved but A has not seen
yet are likely to appeal to A as well.

Algorithm
---------
1. Build a user × movie rating matrix (sparse, NaN for unrated).
2. Centre each user's ratings by subtracting their mean (removes per-user
   bias in rating scale).
3. Compute cosine similarity between every pair of users on the centred
   matrix (treating NaN as 0).
4. For each candidate movie, predict the target user's rating as a
   weighted average of similar users' ratings (pearson/cosine weights).
5. Return top-N movies by predicted score.

Cold-start handling
-------------------
If a new user has fewer ratings than *cold_start_threshold* we fall back
to pure popularity rather than giving noisy collaborative predictions.
"""

import logging
import numpy as np
import pandas as pd

from utils import cosine_similarity_matrix, min_max_normalise

logger = logging.getLogger(__name__)


class CollaborativeFilteringRecommender:
    """
    User-User collaborative filtering recommender.

    Parameters
    ----------
    movies_df            : DataFrame[movieId, title, genres]
    ratings_df           : DataFrame[userId, movieId, rating]
    n_similar_users      : Number of nearest neighbours to use
    cold_start_threshold : Minimum number of ratings to avoid cold-start path
    """

    def __init__(
        self,
        movies_df: pd.DataFrame,
        ratings_df: pd.DataFrame,
        n_similar_users: int = 20,
        cold_start_threshold: int = 3,
    ) -> None:
        self.movies_df            = movies_df.copy()
        self.ratings_df           = ratings_df.copy()
        self.n_similar_users      = n_similar_users
        self.cold_start_threshold = cold_start_threshold

        # Built during fit()
        self._user_movie_matrix: pd.DataFrame | None = None   # users × movies (raw)
        self._centred_matrix: np.ndarray | None = None        # mean-centred, NaN→0
        self._user_sim_matrix: np.ndarray | None = None       # (n_users, n_users)
        self._user_ids: list[int] = []
        self._movie_ids: list[int] = []

        self._fit()

    # ------------------------------------------------------------------
    # Fitting
    # ------------------------------------------------------------------

    def _fit(self) -> None:
        """Pre-compute the user-similarity matrix from the ratings data."""
        logger.debug("Building user–movie matrix …")

        # Pivot table: rows=users, cols=movies
        self._user_movie_matrix = self.ratings_df.pivot_table(
            index="userId", columns="movieId", values="rating"
        )
        self._user_ids  = list(self._user_movie_matrix.index)
        self._movie_ids = list(self._user_movie_matrix.columns)

        # Mean-centre per user to remove rating-scale bias
        user_means = self._user_movie_matrix.mean(axis=1)
        centred    = self._user_movie_matrix.sub(user_means, axis=0)

        # Fill NaN (unrated) with 0 so dot-products work correctly
        self._centred_matrix = centred.fillna(0).values.astype(float)

        # Pairwise cosine similarity between every pair of users
        logger.debug("Computing user–user similarity matrix …")
        self._user_sim_matrix = cosine_similarity_matrix(self._centred_matrix)

        logger.debug(
            "User-user similarity matrix shape: %s",
            self._user_sim_matrix.shape,
        )

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------

    def _predict_rating(self, user_idx: int, movie_idx: int) -> float:
        """
        Predict the rating that user at *user_idx* would give the movie at
        *movie_idx* using weighted average of similar users' ratings.
        """
        sim_row = self._user_sim_matrix[user_idx]   # similarity to every other user

        # Get only users who have actually rated this movie
        movie_col  = self._user_movie_matrix.iloc[:, movie_idx]
        has_rated  = ~movie_col.isna()

        sim_vals   = sim_row[has_rated]
        rating_vals= movie_col[has_rated].values

        if sim_vals.sum() == 0:
            return 0.0

        # Weighted average: Σ(sim * rating) / Σ|sim|
        # Only keep positively similar users (sim > 0) for cleaner signal
        positive = sim_vals > 0
        if positive.sum() == 0:
            return 0.0

        sim_pos    = sim_vals[positive]
        rating_pos = rating_vals[positive]
        return float(np.dot(sim_pos, rating_pos) / sim_pos.sum())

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
        Return the top-*top_n* collaborative recommendations for *user_id*.

        Parameters
        ----------
        user_id       : Target user ID
        top_n         : Number of movies to recommend
        exclude_rated : Skip movies already rated by this user

        Returns
        -------
        List of dicts: [{"movieId": int, "score": float}, …]
        """
        # ---------- cold-start check ----------
        n_ratings = (self.ratings_df["userId"] == user_id).sum()
        if n_ratings < self.cold_start_threshold:
            logger.info(
                "Cold-start: user %d has only %d rating(s). Using popularity fallback.",
                user_id, n_ratings,
            )
            return self._popularity_fallback(top_n, exclude_user_id=user_id)

        # ---------- known user ----------
        if user_id not in self._user_ids:
            logger.warning("User %d not in training data.", user_id)
            return self._popularity_fallback(top_n)

        user_idx   = self._user_ids.index(user_id)
        rated_mask = ~self._user_movie_matrix.iloc[user_idx].isna()
        rated_ids  = set(self._user_movie_matrix.columns[rated_mask].tolist()) if exclude_rated else set()

        # Find top-K similar users (excluding self)
        sim_scores = self._user_sim_matrix[user_idx].copy()
        sim_scores[user_idx] = -1            # exclude self
        top_k_indices = np.argsort(sim_scores)[::-1][: self.n_similar_users]
        top_k_sims    = sim_scores[top_k_indices]
        logger.debug("Top-%d similar users for user %d: sims=%s", self.n_similar_users, user_id, top_k_sims[:5])

        # Score candidate movies
        scores: list[dict] = []
        for j, mid in enumerate(self._movie_ids):
            if mid in rated_ids:
                continue

            # Predicted rating from top-K neighbours only
            num   = 0.0
            denom = 0.0
            for k_idx, sim in zip(top_k_indices, top_k_sims):
                if sim <= 0:
                    continue
                r = self._user_movie_matrix.iloc[k_idx, j]
                if np.isnan(r):
                    continue
                num   += sim * r
                denom += abs(sim)

            if denom > 0:
                pred = num / denom
                scores.append({"movieId": int(mid), "score": pred})

        if not scores:
            return self._popularity_fallback(top_n, exclude_user_id=user_id)

        scores.sort(key=lambda x: x["score"], reverse=True)
        top = scores[:top_n]

        # Normalise to [0, 1]
        raw = np.array([r["score"] for r in top])
        ns  = min_max_normalise(raw)
        for rec, s in zip(top, ns):
            rec["score"] = float(s)

        return top

    def get_similar_users(self, user_id: int, top_n: int = 5) -> list[dict]:
        """Return the *top_n* users most similar to *user_id*."""
        if user_id not in self._user_ids:
            return []

        user_idx  = self._user_ids.index(user_id)
        sim_row   = self._user_sim_matrix[user_idx].copy()
        sim_row[user_idx] = -1   # exclude self

        top_indices = np.argsort(sim_row)[::-1][:top_n]
        return [
            {"userId": self._user_ids[i], "similarity": float(sim_row[i])}
            for i in top_indices
        ]

    # ------------------------------------------------------------------
    # Fallback
    # ------------------------------------------------------------------

    def _popularity_fallback(
        self,
        top_n: int,
        exclude_user_id: int | None = None,
    ) -> list[dict]:
        """Bayesian-averaged popularity ranking as a safe fallback."""
        data = self.ratings_df.copy()

        if exclude_user_id is not None:
            rated_by_user = set(
                data[data["userId"] == exclude_user_id]["movieId"].tolist()
            )
            data = data[~data["movieId"].isin(rated_by_user)]

        stats = (
            data.groupby("movieId")
            .agg(avg_rating=("rating", "mean"), count=("rating", "count"))
            .reset_index()
        )

        C = stats["avg_rating"].mean()
        m = stats["count"].quantile(0.3)
        stats["score"] = (
            stats["count"] / (stats["count"] + m) * stats["avg_rating"]
            + m / (stats["count"] + m) * C
        )
        stats = stats.sort_values("score", ascending=False).head(top_n)

        raw = stats["score"].values
        ns  = min_max_normalise(raw)

        return [
            {"movieId": int(row["movieId"]), "score": float(s)}
            for (_, row), s in zip(stats.iterrows(), ns)
        ]
