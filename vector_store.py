import faiss
import numpy as np

class VectorStore:
    """In-memory FAISS index using normalized vectors and inner-product similarity."""
    def __init__(self):
        self.index = None
        self.metadata = []
        self.dimension = None

    @property
    def size(self):
        return len(self.metadata)

    def add(self, vectors, chunks):
        vectors = np.asarray(vectors, dtype="float32")
        if vectors.ndim != 2 or len(vectors) != len(chunks):
            raise ValueError("Embedding vectors and chunk metadata do not match.")
        if not len(vectors):
            return
        faiss.normalize_L2(vectors)
        if self.index is None:
            self.dimension = vectors.shape[1]
            self.index = faiss.IndexFlatIP(self.dimension)
        elif vectors.shape[1] != self.dimension:
            raise ValueError("Embedding dimensions do not match the existing index.")
        self.index.add(vectors)
        self.metadata.extend(chunks)

    def search(self, query_vector, top_k=4, allowed_sources=None):
        if self.index is None or not self.metadata:
            return []
        vector = np.asarray(query_vector, dtype="float32").reshape(1, -1)
        faiss.normalize_L2(vector)
        # Search all vectors when filtering by document, otherwise only the requested top-K.
        search_k = self.size if allowed_sources else min(max(1, top_k), self.size)
        scores, indices = self.index.search(vector, search_k)
        results = []
        allowed = set(allowed_sources or [])
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            item = self.metadata[int(idx)].copy()
            if allowed and item["source"] not in allowed:
                continue
            item["score"] = float(score)
            results.append(item)
            if len(results) >= top_k:
                break
        return results

    def remove_source(self, source_hash):
        """Rebuild the small in-memory index without the selected document."""
        keep = [i for i, item in enumerate(self.metadata) if item["source_hash"] != source_hash]
        if len(keep) == len(self.metadata):
            return
        if not keep:
            self.index = None
            self.metadata = []
            self.dimension = None
            return
        vectors = np.vstack([self.index.reconstruct(i) for i in keep]).astype("float32")
        new_metadata = [self.metadata[i] for i in keep]
        self.index = faiss.IndexFlatIP(self.dimension)
        self.index.add(vectors)
        self.metadata = new_metadata
