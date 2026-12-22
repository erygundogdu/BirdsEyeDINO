from dataclasses import dataclass

import numpy as np
import torch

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


class KNNIndex:
    def __init__(self, bank, device):
        self.device = device
        self.base = torch.as_tensor(bank.features, device=device)
        self.base_labels = torch.as_tensor(bank.labels, device=device)
        self.features = self.base.new_empty((0, self.base.shape[1]))
        self.labels = self.base_labels.new_empty(0)
        self.size = 0
        self.ranges = {}
        self.excluded = {}

    def replace(self, key, features, labels):
        previous = self.ranges.pop(key, None)
        if previous is not None:
            self.labels[previous] = -1
            if 0 < len(labels) <= previous.stop - previous.start:
                rows = slice(previous.start, previous.start + len(labels))
                self.features[rows] = torch.as_tensor(features, device=self.device)
                self.labels[rows] = torch.as_tensor(labels, device=self.device)
                self.ranges[key] = rows
                return
        if not len(labels):
            return
        end = self.size + len(labels)
        if end > len(self.labels):
            capacity = max(end, 1024, 2 * len(self.labels))
            vectors = self.base.new_empty((capacity, self.base.shape[1]))
            classes = self.base_labels.new_empty(capacity)
            vectors[:self.size] = self.features[:self.size]
            classes[:self.size] = self.labels[:self.size]
            self.features, self.labels = vectors, classes
        rows = slice(self.size, end)
        self.features[rows] = torch.as_tensor(features, device=self.device)
        self.labels[rows] = torch.as_tensor(labels, device=self.device)
        self.ranges[key] = rows
        self.size = end

    @torch.inference_mode()
    def vote(self, features, key, k=5, *, margin_threshold=None, class_count=None, skip_military=False):
        queries = torch.as_tensor(features, device=self.device)
        scores = queries @ self.base.T
        if key in self.excluded:
            scores[:, self.excluded[key]] = -torch.inf
        labels = self.base_labels
        if self.size:
            extra_labels = self.labels[:self.size]
            extra = queries @ self.features[:self.size].T
            extra[:, extra_labels < 0] = -torch.inf
            current = self.ranges.get(key)
            if current is not None:
                extra[:, current] = -torch.inf
            scores = torch.cat((scores, extra), dim=1)
            labels = torch.cat((labels, extra_labels))
        if skip_military:
            scores[:, labels == 0] = -torch.inf
        if margin_threshold is not None:
            # Compare the closest examples across the entire eligible bank,
            # including classes that did not make the top five.
            maxima = torch.stack([scores.masked_fill(labels != c, -torch.inf).amax(dim=1)
                                  for c in (1, 2)], dim=1).cpu().tolist()
        scores, indices = scores.topk(min(k, scores.shape[1]), dim=1)
        neighbor_labels = labels[indices].cpu().tolist()
        results = []
        for classes, similarities in zip(neighbor_labels, scores.cpu().tolist()):
            votes = {}
            for label, score in zip(classes, similarities):
                if score == -float("inf"):
                    continue
                weight = 1 / max(1 - min(max(score, -1), 1), 1e-6)
                votes[label] = votes.get(label, 0) + weight
            if class_count is not None:
                total = sum(votes.values())
                if not total:
                    raise ValueError("No eligible reference examples")
                results.append([votes.get(i, 0.) / total for i in range(class_count)])
                continue
            winner = max(votes, key=lambda label: (votes[label], -label))
            result = (winner, votes[winner] / sum(votes.values()))
            if margin_threshold is not None:
                civil, cargo = maxima[len(results)]
                gap = civil - cargo if np.isfinite([civil, cargo]).all() else None
                result += (civil, cargo, gap, winner == 1 and gap is not None and gap < margin_threshold)
            results.append(result)
        return results
