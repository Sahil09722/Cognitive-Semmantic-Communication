from __future__ import annotations
from typing import Dict, Tuple
class SemanticDecoder:
    def __init__(self, id2entity: Dict[int, str], id2relation: Dict[int, str]):
        self.id2entity = id2entity
        self.id2relation = id2relation
    def decode(self, encoded_triplet: Tuple[int, int, int]) -> Tuple[str, str, str]:
        h, r, t = encoded_triplet
        return self.id2entity[h], self.id2relation[r], self.id2entity[t]
