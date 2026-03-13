from __future__ import annotations
from functools import lru_cache
import numpy as np
from sentence_transformers import SentenceTransformer
@lru_cache(maxsize=1)
def _get_model() -> SentenceTransformer:
    return SentenceTransformer("all-MiniLM-L6-v2")
def semantic_similarity(text_a: str, text_b: str) -> float:
    model = _get_model()
    emb = model.encode([text_a, text_b], normalize_embeddings=True)
    return float(np.dot(emb[0], emb[1]))
