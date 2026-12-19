from scipy.cluster.hierarchy import linkage, fcluster

from strategies.base import AcquisitionStrategy
from strategies.context_vectors import build_context_vectors


class WardStrategy(AcquisitionStrategy):

    def __init__(
        self,
        n_clusters=10,
        min_frequency=5,
        n_components=50
    ):
        self.n_clusters = n_clusters
        self.min_frequency = min_frequency
        self.n_components = n_components

        self.labels = {}

    def fit(self, corpus):

        print(
            f"Training Ward strategy "
            f"(clusters={self.n_clusters})"
        )

        words, X = build_context_vectors(
            corpus,
            min_frequency=self.min_frequency,
            n_components=self.n_components
        )

        print(f"Vocabulary size: {len(words)}")
        print(f"Vector dimensions: {X.shape[1]}")

        Z = linkage(
            X,
            method="ward",
            metric="euclidean"
        )

        labels = fcluster(
            Z,
            t=self.n_clusters,
            criterion="maxclust"
        )

        self.labels = {
            word: int(label)
            for word, label in zip(words, labels)
        }

        return self

    def predict(self, words):

        return [
            self.labels.get(word, -1)
            for word in words
        ]