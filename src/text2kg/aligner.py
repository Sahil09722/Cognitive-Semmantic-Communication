from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Set, Tuple

import spacy

Triplet = Tuple[str, str, str]


def _load_nlp():
    try:
        return spacy.load("en_core_web_sm")
    except OSError:
        return spacy.blank("en")


_NLP = _load_nlp()


def _normalize(text: str) -> str:
    return "_".join(text.strip().lower().split())


def _token_set(text: str) -> Set[str]:
    return set(_normalize(text).split("_"))


class Text2KG:
    def __init__(self, kg_entities: Iterable[str], kg_relations: Optional[Iterable[str]] = None):
        self.entities: Set[str] = set(kg_entities)
        self.relations: Set[str] = set(kg_relations or [])
        self.entity_lookup: Dict[str, str] = {_normalize(e): e for e in self.entities}
        self.relation_lookup: Dict[str, str] = {_normalize(r): r for r in self.relations}
        self.entity_tokens: Dict[str, Set[str]] = {k: _token_set(k) for k in self.entity_lookup.keys()}
        self.relation_tokens: Dict[str, Set[str]] = {k: _token_set(k) for k in self.relation_lookup.keys()}

        self.generic_nouns: Set[str] = {
            "capital", "city", "country", "state", "province", "region", "person",
            "company", "organization", "team", "club", "school", "university", "college",
            "river", "mountain", "lake", "island", "language", "religion", "currency",
        }

    def _best_fuzzy(self, query: str, token_index: Dict[str, Set[str]], threshold: float) -> Optional[str]:
        q_tokens = _token_set(query)
        if not q_tokens:
            return None

        best_key = None
        best_score = 0.0
        for key, tokens in token_index.items():
            if not tokens:
                continue
            inter = len(q_tokens.intersection(tokens))
            union = len(q_tokens.union(tokens))
            if union == 0:
                continue
            score = inter / union
            if score > best_score:
                best_score = score
                best_key = key

        if best_key is not None and best_score >= threshold:
            return best_key
        return None

    def _resolve_entity(self, surface: Optional[str]) -> Optional[str]:
        if not surface:
            return None

        key = _normalize(surface)
        if key in self.entity_lookup:
            return self.entity_lookup[key]

        tokens = _token_set(surface)
        if len(tokens) == 1 and next(iter(tokens)) in self.generic_nouns:
            return surface.strip()

        threshold = 0.62 if len(tokens) == 1 else 0.48
        fuzzy = self._best_fuzzy(surface, self.entity_tokens, threshold=threshold)
        if fuzzy is not None:
            return self.entity_lookup[fuzzy]

        return surface.strip()

    def _resolve_relation(self, surface: str) -> str:
        key = _normalize(surface)
        if key in self.relation_lookup:
            return self.relation_lookup[key]

        if key in {"is", "are", "was", "were", "be", "been"}:
            key = "be"

        fuzzy = self._best_fuzzy(key, self.relation_tokens, threshold=0.34)
        if fuzzy is not None:
            return self.relation_lookup[fuzzy]
        return key

    def _score_components(self, h: str, r: str, t: str, parse_strong: bool, sentence_tokens: Set[str]) -> Dict[str, float]:
        entity_ground = 0.5 * float(h in self.entities) + 0.5 * float(t in self.entities)
        relation_ground = float(r in self.relations) if self.relations else 0.5
        triple_tokens = _token_set(f"{h} {r} {t}")
        coverage = len(triple_tokens.intersection(sentence_tokens)) / max(1, len(sentence_tokens))
        parse_score = 1.0 if parse_strong else 0.45
        total = 0.30 * entity_ground + 0.25 * relation_ground + 0.25 * coverage + 0.20 * parse_score

        return {
            "score": total,
            "entity_ground": entity_ground,
            "relation_ground": relation_ground,
            "coverage": coverage,
            "parse_score": parse_score,
        }

    def extract_scored_triplets(self, sentence: str) -> List[Dict]:
        doc = _NLP(sentence)
        sentence_tokens = _token_set(sentence)
        candidates: List[Dict] = []

        for token in doc:
            if token.dep_ != "ROOT":
                continue

            subjects = [c for c in token.children if c.dep_ in {"nsubj", "nsubjpass"}]
            direct_objects = [c for c in token.children if c.dep_ in {"dobj", "obj"}]
            attrs = [c for c in token.children if c.dep_ == "attr"]
            root_rel = self._resolve_relation(token.lemma_ or token.text)

            for s in subjects:
                for o in direct_objects:
                    h = self._resolve_entity(s.text)
                    t = self._resolve_entity(o.text)
                    if h and t:
                        triplet = (h, root_rel, t)
                        metrics = self._score_components(*triplet, parse_strong=True, sentence_tokens=sentence_tokens)
                        candidates.append({"triplet": triplet, **metrics})

            # Copular composition: "X is the capital of Y" -> (X, capital_of, Y)
            for attr in attrs:
                attr_base = attr.lemma_ or attr.text
                for prep in [c for c in attr.children if c.dep_ == "prep"]:
                    pobj = next((x for x in prep.children if x.dep_ in {"pobj", "obj"}), None)
                    if not pobj:
                        continue
                    rel3 = self._resolve_relation(f"{attr_base}_{prep.lemma_ or prep.text}")
                    for s in subjects:
                        h = self._resolve_entity(s.text)
                        t = self._resolve_entity(pobj.text)
                        if h and t:
                            triplet = (h, rel3, t)
                            metrics = self._score_components(*triplet, parse_strong=True, sentence_tokens=sentence_tokens)
                            metrics["score"] += 0.08
                            candidates.append({"triplet": triplet, **metrics})

            for prep in [c for c in token.children if c.dep_ == "prep"]:
                pobj = next((x for x in prep.children if x.dep_ in {"pobj", "obj"}), None)
                if not pobj:
                    continue
                rel2 = self._resolve_relation(f"{token.lemma_ or token.text}_{prep.text}")
                for s in subjects:
                    h = self._resolve_entity(s.text)
                    t = self._resolve_entity(pobj.text)
                    if h and t:
                        triplet = (h, rel2, t)
                        metrics = self._score_components(*triplet, parse_strong=True, sentence_tokens=sentence_tokens)
                        candidates.append({"triplet": triplet, **metrics})

        if not candidates:
            tokens = [t.text for t in doc if not t.is_space and not t.is_punct]
            if len(tokens) >= 3:
                h = self._resolve_entity(tokens[0])
                r = self._resolve_relation(tokens[1])
                t = self._resolve_entity(tokens[-1])
                if h and t:
                    triplet = (h, r, t)
                    metrics = self._score_components(*triplet, parse_strong=False, sentence_tokens=sentence_tokens)
                    candidates.append({"triplet": triplet, **metrics})

        if not candidates:
            return []

        best_by_triplet: Dict[Triplet, Dict] = {}
        for cand in candidates:
            tp = cand["triplet"]
            if tp not in best_by_triplet or cand["score"] > best_by_triplet[tp]["score"]:
                best_by_triplet[tp] = cand

        ranked = sorted(best_by_triplet.values(), key=lambda c: c["score"], reverse=True)
        return ranked

    def extract_triplets(self, sentence: str) -> List[Triplet]:
        return [c["triplet"] for c in self.extract_scored_triplets(sentence)]
