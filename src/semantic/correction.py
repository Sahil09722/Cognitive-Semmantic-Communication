from __future__ import annotations
from typing import Dict, Tuple
import torch
class SemanticCorrection:
    def __init__(
        self,
        embedding_model,
        entity2id: Dict[str, int],
        relation2id: Dict[str, int],
        pykeen_entity_to_id: Dict[str, int] = None,
        pykeen_relation_to_id: Dict[str, int] = None,
    ):
        self.model = embedding_model
        # Local pipeline IDs (used generally throughout main)
        self.entity2id = entity2id
        self.relation2id = relation2id
        self.entities = list(entity2id.keys())
        
        # PyKEEN global IDs for scoring
        self.pykeen_entity_to_id = pykeen_entity_to_id or entity2id
        self.pykeen_relation_to_id = pykeen_relation_to_id or relation2id
    def _score(self, h: str, r: str, t: str) -> float:
        if h not in self.pykeen_entity_to_id or r not in self.pykeen_relation_to_id or t not in self.pykeen_entity_to_id:
            return -1.0e18
            
        h_id = self.pykeen_entity_to_id[h]
        r_id = self.pykeen_relation_to_id[r]
        t_id = self.pykeen_entity_to_id[t]
        
        hrt_batch = torch.as_tensor([[h_id, r_id, t_id]], dtype=torch.long)
        score = self.model.score_hrt(hrt_batch)
        return float(score.detach().cpu().item())
    def correct(self, h: str, r: str, t: str) -> Tuple[str, str, str]:
        best = t
        best_score = -1.0e18
        for candidate in self.entities:
            try:
                score = self._score(h, r, candidate)
            except Exception:
                score = -1.0e18
            if score > best_score:
                best_score = score
                best = candidate
        return h, r, best
class IdentityCorrection:
    def correct(self, h: str, r: str, t: str) -> Tuple[str, str, str]:
        return h, r, t



