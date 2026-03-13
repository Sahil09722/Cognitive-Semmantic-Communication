from __future__ import annotations
from pathlib import Path
from typing import Dict, List, Sequence, Tuple
Triplet = Tuple[str, str, str]
def load_triplets(path: str | Path) -> List[Triplet]:
    triplets: List[Triplet] = []
    p = Path(path)
    if not p.exists():
        return triplets
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 3:
                continue
            h, r, t = parts[0], parts[1], parts[2]
            triplets.append((h, r, t))
    return triplets
def build_entity_relation_dict(
    triplets: Sequence[Triplet],
) -> Tuple[Dict[str, int], Dict[str, int]]:
    entities = set()
    relations = set()
    for h, r, t in triplets:
        entities.add(h)
        entities.add(t)
        relations.add(r)
    entity2id = {e: i for i, e in enumerate(sorted(entities))}
    relation2id = {r: i for i, r in enumerate(sorted(relations))}
    return entity2id, relation2id
def ensure_demo_triplets(triplets: Sequence[Triplet]) -> List[Triplet]:
    if triplets:
        return list(triplets)
    return [
        ("Paris", "capital_of", "France"),
        ("France", "located_in", "Europe"),
        ("AlbertEinstein", "influenced", "NielsBohr"),
    ]
