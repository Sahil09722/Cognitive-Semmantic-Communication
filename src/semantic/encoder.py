from __future__ import annotations
from typing import Dict, Tuple
class SemanticEncoder:
    def __init__(self, entity2id: Dict[str, int], relation2id: Dict[str, int]):
        self.entity2id = entity2id
        self.relation2id = relation2id
    def encode(self, triplet: Tuple[str, str, str]) -> Tuple[int, int, int]:
        h, r, t = triplet
        return self.entity2id[h], self.relation2id[r], self.entity2id[t]
