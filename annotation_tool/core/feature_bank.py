from dataclasses import dataclass

import numpy as np

from core.project import atomic_write


@dataclass
class FeatureBank:
    features: np.ndarray
    labels: np.ndarray
    ids: np.ndarray
    centroids: np.ndarray
    counts: np.ndarray

    @classmethod
    def build(cls, features, labels, names):
        ids = np.array(sorted(names), dtype=np.int64)
        means = np.zeros((len(ids), features.shape[1]), dtype=np.float32)
        counts = np.zeros(len(ids), dtype=np.int64)
        indices = np.searchsorted(ids, labels)
        np.add.at(means, indices, features)
        np.add.at(counts, indices, 1)
        norms = np.linalg.norm(means, axis=1, keepdims=True)
        np.divide(means, norms, out=means, where=norms > 1e-8)
        return cls(features, labels, ids, means, counts)

    @property
    def similarities(self):
        return self.centroids @ self.centroids.T

    def suggest(self, feature, k=5):
        cosine = self.centroids @ feature
        centroid_idx = int(np.argmax(np.where(self.counts > 0, cosine, -np.inf)))
        # Keep BLAS off the GUI thread. Only the top K rows enter the vote.
        distances = 1 - np.clip(self.features @ feature, -1, 1)
        k = min(k, len(distances))
        neighbors = np.argpartition(distances, k-1)[:k]
        votes = {}
        for index in neighbors:
            label = int(self.labels[index])
            votes[label] = votes.get(label, 0) + 1 / max(float(distances[index]), 1e-6)
        winner = max(votes, key=lambda label: (votes[label], -label))
        return (int(self.ids[centroid_idx]), float(cosine[centroid_idx])), (winner, votes[winner] / sum(votes.values()))

    def save(self, path):
        atomic_write(path, lambda stream: np.savez(stream, **vars(self)))

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            return cls(**{key: data[key] for key in ("features", "labels", "ids", "centroids", "counts")})
