"""
model.py — Hybrid Recommendation Engine
Project 10: Hybrid Recommendation System (Content + Collaborative Filtering)
AI Intern — Project 10

Architecture:
    Content-Based  →  TF-IDF on item features + cosine similarity
    Collaborative  →  SVD matrix factorization (Surprise library)
    Hybrid         →  Weighted combination (configurable alpha)
"""

import os
import pickle
import warnings
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import MinMaxScaler

warnings.filterwarnings("ignore")

# ── Try importing Surprise; fall back to a pure-sklearn SVD if unavailable ──
try:
    from surprise import Dataset, Reader, SVD, accuracy
    from surprise.model_selection import train_test_split as surp_split, cross_validate
    SURPRISE_AVAILABLE = True
except ImportError:
    SURPRISE_AVAILABLE = False
    from sklearn.decomposition import TruncatedSVD

# ─────────────────────────────────────────────
#  CONTENT-BASED FILTERING
# ─────────────────────────────────────────────

class ContentBasedFilter:
    """TF-IDF + cosine-similarity content recommender."""

    def __init__(self):
        self.vectorizer  = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        self.cosine_sim  = None
        self.items_df    = None
        self.item_index  = {}   # item_id → row index in cosine_sim

    # ── fit ──────────────────────────────────
    def fit(self, items_df: pd.DataFrame):
        """
        items_df must contain columns: item_id, title, genre, description,
        year, director, cast
        """
        self.items_df = items_df.reset_index(drop=True)

        # Build a rich feature string per item
        self.items_df["features"] = (
            self.items_df["genre"].fillna("") + " "
            + self.items_df["description"].fillna("") + " "
            + self.items_df["director"].fillna("") + " "
            + self.items_df["cast"].fillna("") + " "
            + self.items_df["title"].fillna("")
        )

        tfidf_matrix    = self.vectorizer.fit_transform(self.items_df["features"])
        self.cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)

        # Map item_id → integer index
        self.item_index = {
            row["item_id"]: idx
            for idx, row in self.items_df.iterrows()
        }
        return self

    # ── predict ──────────────────────────────
    def get_score(self, item_id: int) -> float:
        """Return mean cosine similarity of this item with all others (0–1)."""
        if item_id not in self.item_index:
            return 0.0
        idx   = self.item_index[item_id]
        scores = self.cosine_sim[idx]
        return float(np.mean(scores))

    def get_similar_items(self, item_id: int, top_n: int = 5) -> list:
        """Return list of (item_id, similarity_score) for the top-N similar items."""
        if item_id not in self.item_index:
            return []
        idx    = self.item_index[item_id]
        scores = list(enumerate(self.cosine_sim[idx]))
        scores = sorted(scores, key=lambda x: x[1], reverse=True)
        # Skip index 0 (the item itself)
        result = []
        for i, score in scores[1:top_n + 1]:
            iid = self.items_df.iloc[i]["item_id"]
            result.append((iid, round(float(score), 4)))
        return result

    def get_content_scores_for_user(self, liked_item_ids: list) -> dict:
        """
        Aggregate content scores across all items based on a user's liked items.
        Returns { item_id: score }.
        """
        if not liked_item_ids:
            return {}
        score_accum = np.zeros(len(self.items_df))
        for iid in liked_item_ids:
            if iid in self.item_index:
                idx = self.item_index[iid]
                score_accum += self.cosine_sim[idx]
        score_accum /= len(liked_item_ids)
        scaler = MinMaxScaler(feature_range=(1, 5))
        normed = scaler.fit_transform(score_accum.reshape(-1, 1)).flatten()
        return {
            int(self.items_df.iloc[i]["item_id"]): round(float(normed[i]), 4)
            for i in range(len(self.items_df))
        }


# ─────────────────────────────────────────────
#  COLLABORATIVE FILTERING
# ─────────────────────────────────────────────

class CollaborativeFilter:
    """SVD-based collaborative filtering (Surprise or sklearn fallback)."""

    def __init__(self, use_surprise: bool = SURPRISE_AVAILABLE):
        self.use_surprise  = use_surprise
        self.model         = None
        self.trainset      = None
        self.user_item_mat = None   # for sklearn fallback
        self.users         = []
        self.items_        = []
        self.rmse          = None
        self.mae           = None

    # ── fit ──────────────────────────────────
    def fit(self, ratings_df: pd.DataFrame):
        """
        ratings_df columns: user_id, item_id, rating
        """
        self.users  = sorted(ratings_df["user_id"].unique().tolist())
        self.items_ = sorted(ratings_df["item_id"].unique().tolist())

        if self.use_surprise:
            reader   = Reader(rating_scale=(1, 5))
            dataset  = Dataset.load_from_df(
                ratings_df[["user_id", "item_id", "rating"]], reader
            )
            trainset, testset = surp_split(dataset, test_size=0.2, random_state=42)
            self.trainset     = trainset

            self.model = SVD(
                n_factors=50, n_epochs=30, lr_all=0.005,
                reg_all=0.02, random_state=42
            )
            self.model.fit(trainset)

            # Evaluate
            preds      = self.model.test(testset)
            self.rmse  = round(accuracy.rmse(preds, verbose=False), 4)
            self.mae   = round(accuracy.mae(preds,  verbose=False), 4)

        else:
            # sklearn TruncatedSVD fallback
            user_idx = {u: i for i, u in enumerate(self.users)}
            item_idx = {it: i for i, it in enumerate(self.items_)}
            mat = np.zeros((len(self.users), len(self.items_)))
            for _, row in ratings_df.iterrows():
                mat[user_idx[row["user_id"]], item_idx[row["item_id"]]] = row["rating"]

            n_comp = min(10, min(mat.shape) - 1)
            svd    = TruncatedSVD(n_components=n_comp, random_state=42)
            U      = svd.fit_transform(mat)
            Vt     = svd.components_
            self.user_item_mat = np.dot(U, Vt)
            self.user_idx      = user_idx
            self.item_idx      = item_idx

        return self

    # ── predict ──────────────────────────────
    def predict(self, user_id: int, item_id: int) -> float:
        """Return predicted rating (1–5 scale)."""
        if self.use_surprise and self.model:
            pred = self.model.predict(user_id, item_id)
            return round(float(pred.est), 4)
        else:
            # sklearn fallback
            u = self.user_idx.get(user_id)
            i = self.item_idx.get(item_id)
            if u is None or i is None:
                return 3.0   # cold-start default
            raw = float(self.user_item_mat[u, i])
            return round(max(1.0, min(5.0, raw)), 4)

    def get_all_predictions(self, user_id: int) -> dict:
        """Return { item_id: predicted_rating } for all known items."""
        return {iid: self.predict(user_id, iid) for iid in self.items_}


# ─────────────────────────────────────────────
#  HYBRID RECOMMENDER
# ─────────────────────────────────────────────

class HybridRecommender:
    """
    Combines Content-Based + Collaborative Filtering.

    Final score = alpha * collab_score + (1 - alpha) * content_score
    Default alpha = 0.7  (70% collaborative, 30% content)
    """

    def __init__(self, alpha: float = 0.7):
        if not (0.0 <= alpha <= 1.0):
            raise ValueError("alpha must be between 0 and 1")
        self.alpha      = alpha
        self.cbf        = ContentBasedFilter()
        self.cf         = CollaborativeFilter()
        self.ratings_df = None
        self.items_df   = None
        self.users_df   = None
        self._fitted    = False

    # ── fit ──────────────────────────────────
    def fit(self, ratings_df: pd.DataFrame,
            items_df: pd.DataFrame,
            users_df: pd.DataFrame = None):
        self.ratings_df = ratings_df.copy()
        self.items_df   = items_df.copy()
        self.users_df   = users_df

        self.cbf.fit(items_df)
        self.cf.fit(ratings_df)
        self._fitted = True
        return self

    # ── core hybrid score ────────────────────
    def hybrid_score(self, user_id: int, item_id: int) -> float:
        """Return a blended score on the 1–5 rating scale."""
        collab_score  = self.cf.predict(user_id, item_id)           # 1–5
        content_score = self.cbf.get_score(item_id) * 5.0           # 0–5

        return round(
            self.alpha * collab_score + (1 - self.alpha) * content_score,
            4
        )

    # ── cold-start helper ────────────────────
    def _handle_cold_start(self, user_id: int, top_n: int) -> list:
        """
        For new users (cold-start): recommend most popular + highest-rated items.
        """
        popularity = (
            self.ratings_df.groupby("item_id")["rating"]
            .agg(["mean", "count"])
            .reset_index()
        )
        popularity["score"] = (
            popularity["mean"] * 0.7 + np.log1p(popularity["count"]) * 0.3
        )
        popularity = popularity.sort_values("score", ascending=False)
        result = []
        for _, row in popularity.head(top_n).iterrows():
            item_info = self.items_df[self.items_df["item_id"] == row["item_id"]]
            title = item_info["title"].values[0] if len(item_info) else "Unknown"
            result.append({
                "item_id":    int(row["item_id"]),
                "title":      title,
                "score":      round(float(row["score"]), 4),
                "avg_rating": round(float(row["mean"]), 2),
                "num_ratings": int(row["count"]),
                "method":     "cold-start (popularity)",
            })
        return result

    # ── recommend ────────────────────────────
    def recommend(self, user_id: int, top_n: int = 5,
                  exclude_rated: bool = True) -> list:
        """
        Generate top-N personalized recommendations for a user.

        Returns list of dicts with item details + hybrid score.
        """
        assert self._fitted, "Call fit() before recommend()"

        known_users = self.cf.users
        if user_id not in known_users:
            return self._handle_cold_start(user_id, top_n)

        # Items already rated by this user
        rated_items = set(
            self.ratings_df[self.ratings_df["user_id"] == user_id]["item_id"].tolist()
        ) if exclude_rated else set()

        all_items   = self.items_df["item_id"].tolist()
        candidates  = [iid for iid in all_items if iid not in rated_items]

        scores = []
        for iid in candidates:
            s = self.hybrid_score(user_id, iid)
            scores.append((iid, s))

        scores.sort(key=lambda x: x[1], reverse=True)

        result = []
        for iid, score in scores[:top_n]:
            item_info = self.items_df[self.items_df["item_id"] == iid]
            if len(item_info):
                row = item_info.iloc[0]
                result.append({
                    "item_id":  int(iid),
                    "title":    row["title"],
                    "genre":    row["genre"],
                    "score":    score,
                    "method":   f"hybrid (α={self.alpha})",
                })
            else:
                result.append({
                    "item_id": int(iid),
                    "title":   "Unknown",
                    "genre":   "",
                    "score":   score,
                    "method":  f"hybrid (α={self.alpha})",
                })
        return result

    # ── content-only recommend ───────────────
    def recommend_content_only(self, user_id: int, top_n: int = 5) -> list:
        liked = self.ratings_df[
            (self.ratings_df["user_id"] == user_id) &
            (self.ratings_df["rating"] >= 4.0)
        ]["item_id"].tolist()

        content_scores = self.cbf.get_content_scores_for_user(liked)
        rated_items    = set(
            self.ratings_df[self.ratings_df["user_id"] == user_id]["item_id"].tolist()
        )
        filtered = {k: v for k, v in content_scores.items() if k not in rated_items}
        top      = sorted(filtered.items(), key=lambda x: x[1], reverse=True)[:top_n]

        result = []
        for iid, score in top:
            info = self.items_df[self.items_df["item_id"] == iid]
            if len(info):
                row = info.iloc[0]
                result.append({
                    "item_id": int(iid),
                    "title":   row["title"],
                    "genre":   row["genre"],
                    "score":   score,
                    "method":  "content-based",
                })
        return result

    # ── collab-only recommend ────────────────
    def recommend_collab_only(self, user_id: int, top_n: int = 5) -> list:
        rated_items = set(
            self.ratings_df[self.ratings_df["user_id"] == user_id]["item_id"].tolist()
        )
        preds   = self.cf.get_all_predictions(user_id)
        filtered = {k: v for k, v in preds.items() if k not in rated_items}
        top     = sorted(filtered.items(), key=lambda x: x[1], reverse=True)[:top_n]

        result = []
        for iid, score in top:
            info = self.items_df[self.items_df["item_id"] == iid]
            if len(info):
                row = info.iloc[0]
                result.append({
                    "item_id": int(iid),
                    "title":   row["title"],
                    "genre":   row["genre"],
                    "score":   score,
                    "method":  "collaborative",
                })
        return result

    # ── evaluation ───────────────────────────
    def evaluate(self) -> dict:
        """Return RMSE, MAE from the collaborative filter."""
        return {
            "RMSE":              self.cf.rmse,
            "MAE":               self.cf.mae,
            "alpha (collab wt)": self.alpha,
            "surprise_used":     self.cf.use_surprise,
            "num_users":         len(self.cf.users),
            "num_items":         len(self.cf.items_),
            "num_ratings":       len(self.ratings_df),
        }

    # ── persistence ──────────────────────────
    def save(self, path: str = "models/hybrid_model.pkl"):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)
        print(f"[✓] Model saved to {path}")

    @staticmethod
    def load(path: str = "models/hybrid_model.pkl") -> "HybridRecommender":
        with open(path, "rb") as f:
            model = pickle.load(f)
        print(f"[✓] Model loaded from {path}")
        return model


# ─────────────────────────────────────────────
#  EVALUATION METRICS
# ─────────────────────────────────────────────

def precision_at_k(recommender: HybridRecommender, k: int = 5,
                   threshold: float = 4.0) -> float:
    """
    Precision@K: fraction of recommended items that are actually relevant
    (relevant = actual rating >= threshold).
    """
    ratings_df  = recommender.ratings_df
    users       = recommender.cf.users
    precisions  = []

    for user_id in users:
        # Items this user rated highly
        relevant = set(
            ratings_df[
                (ratings_df["user_id"] == user_id) &
                (ratings_df["rating"] >= threshold)
            ]["item_id"].tolist()
        )
        if not relevant:
            continue

        recs = recommender.recommend(user_id, top_n=k, exclude_rated=False)
        recommended_ids = {r["item_id"] for r in recs}
        hits = recommended_ids & relevant
        precisions.append(len(hits) / k)

    return round(float(np.mean(precisions)) if precisions else 0.0, 4)


def recall_at_k(recommender: HybridRecommender, k: int = 5,
                threshold: float = 4.0) -> float:
    """Recall@K: fraction of relevant items that were recommended."""
    ratings_df = recommender.ratings_df
    users      = recommender.cf.users
    recalls    = []

    for user_id in users:
        relevant = set(
            ratings_df[
                (ratings_df["user_id"] == user_id) &
                (ratings_df["rating"] >= threshold)
            ]["item_id"].tolist()
        )
        if not relevant:
            continue

        recs = recommender.recommend(user_id, top_n=k, exclude_rated=False)
        recommended_ids = {r["item_id"] for r in recs}
        hits = recommended_ids & relevant
        recalls.append(len(hits) / len(relevant))

    return round(float(np.mean(recalls)) if recalls else 0.0, 4)
