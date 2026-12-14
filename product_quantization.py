"""Product quantization with asymmetric squared Euclidean distance."""

import numpy as np
from sklearn.cluster import KMeans

from retrieval import take_topk


class PQIndex:
    """Train one codebook per subspace and retain only codebooks and byte codes."""

    def __init__(self, vectors, parts, centers=256, seed=20260605, train_size=None):
        vectors = np.asarray(vectors)
        row_count, dimensions = vectors.shape
        if parts < 1 or dimensions % parts:
            raise ValueError("parts must evenly divide the vector dimension")
        if not 1 <= centers <= 256:
            raise ValueError("centers must be between 1 and 256")

        train_rows = slice(None)
        if train_size is not None and train_size < row_count:
            rng = np.random.default_rng(seed)
            train_rows = np.sort(rng.choice(row_count, size=train_size, replace=False))

        subdim = dimensions // parts
        self.codebooks = np.empty((parts, centers, subdim), dtype=np.float32)
        self.codes = np.empty((row_count, parts), dtype=np.uint8)
        batch_size = 4096
        for part, codebook in enumerate(self.codebooks):
            columns = slice(part * subdim, (part + 1) * subdim)
            training = np.ascontiguousarray(vectors[train_rows, columns], dtype=np.float32)
            codebook[:] = KMeans(
                n_clusters=centers, n_init=1, random_state=seed
            ).fit(training).cluster_centers_

            # Maximizing x·c - ||c||²/2 minimizes the squared L2 distance.
            half_squared_norms = 0.5 * np.einsum("ij,ij->i", codebook, codebook)
            for start in range(0, row_count, batch_size):
                rows = slice(start, start + batch_size)
                batch = np.ascontiguousarray(vectors[rows, columns], dtype=np.float32)
                scores = batch @ codebook.T
                scores -= half_squared_norms
                self.codes[rows, part] = scores.argmax(axis=1)

    @property
    def index_bytes(self):
        return self.codes.nbytes + self.codebooks.nbytes

    def search(self, query, k, candidates=None):
        """Return global document IDs ordered by ADC distance, then by ID."""
        doc_ids = None if candidates is None else np.asarray(candidates, dtype=np.intp)
        count = len(self.codes) if doc_ids is None else len(doc_ids)
        if k <= 0 or count == 0:
            return []

        parts, _, subdim = self.codebooks.shape
        query_parts = np.asarray(query, dtype=np.float64).reshape(parts, 1, subdim)
        differences = self.codebooks - query_parts
        table = np.einsum("pij,pij->pi", differences, differences)
        scores = np.zeros(count, dtype=table.dtype)
        for part, values in enumerate(table):
            codes = self.codes[:, part] if doc_ids is None else self.codes[doc_ids, part]
            scores -= values[codes]

        return take_topk(scores, doc_ids, k)
