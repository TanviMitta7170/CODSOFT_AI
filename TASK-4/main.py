"""
main.py
-------
Hybrid Recommendation System — CLI Entry Point
===============================================
Combines content-based and collaborative filtering into a single
weighted hybrid score, then exposes a friendly command-line interface.

Hybrid formula
--------------
    hybrid_score = α × collaborative_score + (1 − α) × content_score

where α ∈ [0, 1] is configurable (default 0.6).  When a user is in
cold-start the weight shifts automatically toward content-based (α → 0).

Usage
-----
    python main.py --user 1
    python main.py --user 1 --top 10 --alpha 0.7
    python main.py --user 1 --mode content
    python main.py --user 1 --mode collaborative
    python main.py --list-users
    python main.py --similar-movies 1
"""

import argparse
import logging
import sys

import numpy as np

from dataset_loader import load_movielens, get_all_user_ids, get_user_rated_movies
from content_based  import ContentBasedRecommender
from collaborative  import CollaborativeFilteringRecommender
from utils          import print_recommendations, is_cold_start

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)-8s %(message)s",
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Hybrid engine
# ---------------------------------------------------------------------------

class HybridRecommender:
    """
    Weighted hybrid of collaborative filtering and content-based filtering.

    Parameters
    ----------
    movies_df  : DataFrame[movieId, title, genres]
    ratings_df : DataFrame[userId, movieId, rating]
    alpha      : Weight of collaborative score (content weight = 1 - alpha)
    """

    def __init__(self, movies_df, ratings_df, alpha: float = 0.6) -> None:
        self.movies_df  = movies_df
        self.ratings_df = ratings_df
        self.alpha      = alpha

        logger.info("Initialising Content-Based Recommender …")
        self.cb  = ContentBasedRecommender(movies_df, ratings_df)

        logger.info("Initialising Collaborative Filtering Recommender …")
        self.cf  = CollaborativeFilteringRecommender(movies_df, ratings_df)

    def recommend(
        self,
        user_id: int,
        top_n: int = 5,
        mode: str = "hybrid",
    ) -> list[dict]:
        """
        Generate recommendations for *user_id*.

        Parameters
        ----------
        user_id : Target user
        top_n   : Number of results
        mode    : "hybrid" | "content" | "collaborative"
        """
        cold = is_cold_start(self.ratings_df, user_id)

        if cold:
            logger.info(
                "Cold-start detected for user %d → boosting content-based weight.", user_id
            )
            alpha = 0.1   # mostly content for new users
        else:
            alpha = self.alpha

        # ----- single-mode shortcuts -----
        if mode == "content":
            return self.cb.recommend(user_id, top_n=top_n)
        if mode == "collaborative":
            return self.cf.recommend(user_id, top_n=top_n)

        # ----- hybrid -----
        cb_recs = self.cb.recommend(user_id, top_n=top_n * 3)
        cf_recs = self.cf.recommend(user_id, top_n=top_n * 3)

        cb_scores = {r["movieId"]: r["score"] for r in cb_recs}
        cf_scores = {r["movieId"]: r["score"] for r in cf_recs}

        all_ids = set(cb_scores) | set(cf_scores)
        combined = []
        for mid in all_ids:
            cb_s = cb_scores.get(mid, 0.0)
            cf_s = cf_scores.get(mid, 0.0)
            hybrid = alpha * cf_s + (1 - alpha) * cb_s
            combined.append({"movieId": mid, "score": hybrid})

        combined.sort(key=lambda x: x["score"], reverse=True)
        return combined[:top_n]


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="🎬  Hybrid Movie Recommendation System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py --user 1
  python main.py --user 5 --top 10 --mode content
  python main.py --user 5 --mode collaborative
  python main.py --list-users
  python main.py --similar-movies 1
        """,
    )
    p.add_argument("--user",            type=int,   help="Target user ID to recommend for")
    p.add_argument("--top",             type=int,   default=5,       help="Number of recommendations (default: 5)")
    p.add_argument("--alpha",           type=float, default=0.6,     help="Collaborative weight α ∈ [0,1] (default: 0.6)")
    p.add_argument("--mode",            type=str,   default="hybrid", choices=["hybrid", "content", "collaborative"],
                   help="Filtering mode (default: hybrid)")
    p.add_argument("--data-dir",        type=str,   default="data/ml-latest-small",
                   help="Path to MovieLens data directory")
    p.add_argument("--list-users",      action="store_true", help="Print all available user IDs and exit")
    p.add_argument("--similar-movies",  type=int,   help="Show movies similar to a given movieId (content-based)")
    p.add_argument("--similar-users",   type=int,   help="Show users most similar to a given userId (collaborative)")
    p.add_argument("--verbose",         action="store_true", help="Enable debug logging")
    return p


def main() -> None:
    parser = build_parser()
    args   = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    # Load data
    movies_df, ratings_df = load_movielens(args.data_dir)

    # ------------------------------------------------------------------
    # --list-users
    # ------------------------------------------------------------------
    if args.list_users:
        user_ids = get_all_user_ids(ratings_df)
        print(f"\nAvailable user IDs ({len(user_ids)} total):")
        print(", ".join(map(str, user_ids[:50])))
        if len(user_ids) > 50:
            print(f"  … and {len(user_ids) - 50} more")
        return

    # Build hybrid engine (needed for most paths)
    engine = HybridRecommender(movies_df, ratings_df, alpha=args.alpha)

    # ------------------------------------------------------------------
    # --similar-movies
    # ------------------------------------------------------------------
    if args.similar_movies is not None:
        movie_title = movies_df[movies_df["movieId"] == args.similar_movies]["title"]
        title_str   = movie_title.iloc[0] if not movie_title.empty else str(args.similar_movies)
        recs = engine.cb.get_similar_movies(args.similar_movies, top_n=args.top)
        print_recommendations(f"Movies similar to '{title_str}'", recs, movies_df)
        return

    # ------------------------------------------------------------------
    # --similar-users
    # ------------------------------------------------------------------
    if args.similar_users is not None:
        similar = engine.cf.get_similar_users(args.similar_users, top_n=args.top)
        print(f"\nUsers most similar to user {args.similar_users}:")
        for rank, su in enumerate(similar, 1):
            print(f"  {rank}. User {su['userId']}  similarity={su['similarity']:.4f}")
        return

    # ------------------------------------------------------------------
    # Main: recommend for a user
    # ------------------------------------------------------------------
    if args.user is None:
        parser.print_help()
        sys.exit(0)

    user_id = args.user
    all_ids = get_all_user_ids(ratings_df)

    # Show user's history
    user_history = get_user_rated_movies(ratings_df, user_id)
    cold = is_cold_start(ratings_df, user_id)

    print(f"\n{'='*60}")
    print(f"  User {user_id} Profile")
    print(f"{'='*60}")
    print(f"  Total ratings : {len(user_history)}")
    print(f"  Cold-start    : {'Yes (< 3 ratings)' if cold else 'No'}")

    if not user_history.empty:
        top_rated = (
            user_history
            .merge(movies_df, on="movieId")[["title", "rating"]]
            .sort_values("rating", ascending=False)
            .head(3)
        )
        print("  Top-rated     :")
        for _, row in top_rated.iterrows():
            print(f"    ★ {row['rating']:.1f}  {row['title']}")

    # Run recommendations
    recs = engine.recommend(user_id, top_n=args.top, mode=args.mode)
    label = f"Top-{args.top} {args.mode.capitalize()} Recommendations for User {user_id}"
    print_recommendations(label, recs, movies_df)

    # Show mode detail
    if args.mode == "hybrid" or args.mode == "collaborative":
        similar_users = engine.cf.get_similar_users(user_id, top_n=3)
        if similar_users:
            print("  Nearest neighbours (collaborative):")
            for su in similar_users:
                print(f"    User {su['userId']}  sim={su['similarity']:.4f}")
            print()


if __name__ == "__main__":
    main()
