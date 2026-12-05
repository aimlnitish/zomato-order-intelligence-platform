"""Training-only item-based collaborative filtering for Part C."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import normalize


class ItemBasedRecommender:
    def __init__(self, ratings: pd.DataFrame):
        self.ratings = ratings.copy()
        self.users = sorted(ratings["user_id"].unique())
        self.items = sorted(ratings["restaurant_id"].unique())
        self.user_means = ratings.groupby("user_id")["rating"].mean().to_dict()
        self.global_mean = float(ratings["rating"].mean())
        matrix = ratings.pivot(index="user_id", columns="restaurant_id", values="rating").reindex(index=self.users, columns=self.items)
        self.matrix = matrix
        means = matrix.mean(axis=1)
        centered = matrix.sub(means, axis=0).fillna(0.0).to_numpy(dtype=float)
        self.similarity = normalize(centered.T, norm="l2", axis=1) @ normalize(centered.T, norm="l2", axis=1).T
        self.item_index = {item: i for i, item in enumerate(self.items)}

    @property
    def sparsity(self) -> float:
        return float(self.matrix.isna().sum().sum() / self.matrix.size)

    def predict_one(self, user_id: int, restaurant_id: int) -> float:
        user_mean = float(self.user_means.get(user_id, self.global_mean))
        if user_id not in self.matrix.index or restaurant_id not in self.item_index:
            return user_mean
        rated = self.matrix.loc[user_id].dropna()
        target_index = self.item_index[restaurant_id]
        neighbors = []
        for item, rating in rated.items():
            if item == restaurant_id:
                continue
            similarity = float(self.similarity[target_index, self.item_index[item]])
            if similarity > 0:
                centered_rating = float(rating - user_mean)
                neighbors.append((similarity, int(item), centered_rating))
        neighbors.sort(key=lambda row: (-row[0], row[1]))
        neighbors = neighbors[:10]
        if not neighbors:
            return user_mean
        numerator = sum(similarity * centered for similarity, _, centered in neighbors)
        denominator = sum(abs(similarity) for similarity, _, _ in neighbors)
        return float(user_mean + numerator / denominator) if denominator else user_mean

    def predict(self, pairs: pd.DataFrame) -> np.ndarray:
        return np.array([self.predict_one(int(row.user_id), int(row.restaurant_id)) for row in pairs.itertuples()], dtype=float)

    def recommend(self, user_id: int, n: int = 5) -> pd.DataFrame:
        rated = set(self.ratings.loc[self.ratings["user_id"] == user_id, "restaurant_id"])
        candidates = [(item, self.predict_one(user_id, item)) for item in self.items if item not in rated]
        candidates.sort(key=lambda row: (-round(row[1], 6), row[0]))
        return pd.DataFrame(candidates[:n], columns=["restaurant_id", "predicted_rating"])


def evaluate_recommender(ratings: pd.DataFrame) -> dict[str, object]:
    train, test = train_test_split(ratings, test_size=0.20, random_state=42)
    model = ItemBasedRecommender(train)
    baseline_prediction = np.full(len(test), train["rating"].mean())
    model_prediction = model.predict(test)
    return {"train": train, "test": test, "model": model, "baseline_rmse": float(mean_squared_error(test["rating"], baseline_prediction) ** 0.5), "item_rmse": float(mean_squared_error(test["rating"], model_prediction) ** 0.5), "sparsity": model.sparsity}
