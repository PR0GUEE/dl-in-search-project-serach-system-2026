"""Lexical search, cosine search over unit vectors, and rank fusion."""

import math
from array import array
from collections import Counter, defaultdict

import numpy as np
from sklearn.cluster import KMeans


def _tokenize(text):
    return "".join(char if char.isalnum() else " " for char in text.lower()).split()


def _rank(scores, k):
    return sorted(scores, key=lambda doc_id: (-scores[doc_id], doc_id))[:max(0, k)]


def take_topk(scores, doc_ids, k):
    """Return the best IDs, breaking score ties by document ID."""
    if k <= 0 or len(scores) == 0:
        return []
    if k < len(scores):
        threshold = np.partition(scores, len(scores) - k)[-k]
        ahead = np.flatnonzero(scores > threshold)
        ties = np.flatnonzero(scores == threshold)
        needed = k - len(ahead)
        if doc_ids is None:
            ties = ties[:needed]
        elif needed < len(ties):
            ties = ties[np.argpartition(doc_ids[ties], needed - 1)[:needed]]
        selected = np.concatenate((ahead, ties))
        scores, doc_ids = scores[selected], selected if doc_ids is None else doc_ids[selected]
    elif doc_ids is None:
        doc_ids = np.arange(len(scores))
    return doc_ids[np.lexsort((doc_ids, -scores))].tolist()


class BM25:
    """Score matching documents using positive IDF and an inverted index."""

    def __init__(self, texts, k1=1.2, b=0.75):
        lengths = []
        postings = defaultdict(lambda: (array('I'), array('I')))
        for doc_id, text in enumerate(texts):
            terms = Counter(_tokenize(text))
            lengths.append(sum(terms.values()))
            for term, frequency in terms.items():
                document_ids, frequencies = postings[term]
                document_ids.append(doc_id)
                frequencies.append(frequency)

        count = len(lengths)
        average_length = (sum(lengths) / count if count else 0) or 1
        length_penalties = k1 * (1 - b + b * np.asarray(lengths) / average_length)
        self.postings = {}
        while postings:
            term, (document_ids, frequencies) = postings.popitem()
            ids, freq = np.asarray(document_ids), np.asarray(frequencies)
            document_frequency = len(ids)
            idf = math.log1p((count - document_frequency + 0.5) / (document_frequency + 0.5))
            weights = idf * freq * (k1 + 1) / (freq + length_penalties[ids])
            self.postings[term] = ids, weights

    def search(self, query, k):
        scores = defaultdict(float)
        for term, query_frequency in Counter(_tokenize(query)).items():
            ids, weights = self.postings.get(term, ((), ()))
            for doc_id, weight in zip(ids, weights, strict=True):
                scores[int(doc_id)] += query_frequency * weight
        return _rank(scores, k)


def _dense_topk(vectors, query, doc_ids, k):
    scores = np.einsum("ij,j->i", vectors, query, dtype=np.float64)
    return take_topk(scores, doc_ids, k)


class DenseIndex:
    """Search all unit vectors by their dot product with a unit query."""

    def __init__(self, vectors):
        self.vectors = np.ascontiguousarray(vectors)

    def search(self, query, k):
        return _dense_topk(self.vectors, query, None, k)

    def rerank(self, query, candidates, k):
        doc_ids = np.asarray(candidates, dtype=np.intp)
        return _dense_topk(self.vectors[doc_ids], query, doc_ids, k)


class IVF:
    """Assign documents to Euclidean cells and score only the probed cells."""

    def __init__(self, vectors, nlist, seed, train_size=None):
        self.vectors = np.ascontiguousarray(vectors)
        training = self.vectors
        if train_size is not None and train_size < len(self.vectors):
            rng = np.random.default_rng(seed)
            rows = np.sort(rng.choice(len(self.vectors), size=train_size, replace=False))
            training = self.vectors[rows]
        self.centroids = KMeans(n_clusters=nlist, n_init=1, random_state=seed).fit(
            training
        ).cluster_centers_

        labels = np.empty(len(self.vectors), dtype=np.intp)
        batch_size = 1024
        for start in range(0, len(self.vectors), batch_size):
            batch = self.vectors[start:start + batch_size]
            labels[start:start + len(batch)] = self._center_scores(batch).argmax(axis=1)
        grouped_ids = np.argsort(labels, kind="stable")
        cell_ends = np.cumsum(np.bincount(labels, minlength=nlist))
        self.postings = np.split(grouped_ids, cell_ends[:-1])

    @property
    def index_bytes(self):
        return self.centroids.nbytes + sum(rows.nbytes for rows in self.postings)

    def _center_scores(self, vectors):
        # Maximizing q·c - ||c||²/2 is equivalent to minimizing ||q-c||².
        half_squared_norms = 0.5 * np.einsum("ij,ij->i", self.centroids, self.centroids)
        return vectors @ self.centroids.T - half_squared_norms

    def candidates(self, query, nprobe):
        center_scores = self._center_scores(np.asarray(query))
        cells = np.argsort(-center_scores, kind="stable")[:max(0, nprobe)]
        if not len(cells):
            return np.empty(0, dtype=np.intp)
        return np.concatenate([self.postings[cell] for cell in cells])

    def search(self, query, k, nprobe):
        doc_ids = self.candidates(query, nprobe)
        return _dense_topk(self.vectors[doc_ids], query, doc_ids, k), len(doc_ids)


def rrf(rankings, k, c=60):
    """Fuse ranked lists by summing reciprocal rank contributions."""
    weights = defaultdict(list)
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            weights[doc_id].append(1 / (c + rank))
    return _rank({doc_id: math.fsum(values) for doc_id, values in weights.items()}, k)
