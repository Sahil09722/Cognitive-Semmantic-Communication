from __future__ import annotations
import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple
import yaml
import pandas as pd
from channels.awgn import awgn_channel
from channels.bsc import bsc_channel
from channels.rayleigh import rayleigh_channel
from evaluation.semantic_similarity import semantic_similarity
from generation.kg2text_t5 import KG2Text, RuleBasedKG2Text
from kg_embedding.load_pretrained import load_complex_model
from kg_embedding.train_complex import train_embedding
from semantic.correction import IdentityCorrection, SemanticCorrection
from semantic.decoder import SemanticDecoder
from semantic.encoder import SemanticEncoder
from text2kg.aligner import Text2KG
from utils.dataset_loader import build_entity_relation_dict, ensure_demo_triplets, load_triplets
from utils.graph_utils import (
    bitstream_to_triplet_ids,
    bpsk_demodulate,
    bpsk_modulate,
    triplet_ids_to_bitstream,
)
Triplet = Tuple[str, str, str]

def _repeat_bits(bits: List[int], factor: int) -> List[int]:
    if factor <= 1:
        return [int(b) for b in bits]
    out: List[int] = []
    for b in bits:
        out.extend([int(b)] * factor)
    return out

def _majority_decode(bits: List[int], factor: int) -> List[int]:
    if factor <= 1:
        return [int(b) for b in bits]
    usable = len(bits) - (len(bits) % factor)
    decoded: List[int] = []
    for i in range(0, usable, factor):
        chunk = bits[i : i + factor]
        decoded.append(int(sum(chunk) >= (factor / 2.0)))
    return decoded

def load_config(path: str = "config.yaml") -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)
def _channel_transmit(ids: Tuple[int, int, int], channel: str, p: float, snr: float) -> Tuple[int, int, int]:
    bitstream = triplet_ids_to_bitstream(ids, width=18)
    repetition = 3
    tx_bits = _repeat_bits(bitstream, repetition)
    if channel.upper() == "BSC":
        noisy_bits = bsc_channel(tx_bits, p=p)
    elif channel.upper() == "AWGN":
        noisy_signal = awgn_channel(bpsk_modulate(tx_bits), snr=snr)
        noisy_bits = bpsk_demodulate(noisy_signal)
    elif channel.upper() == "RAYLEIGH":
        noisy_signal = rayleigh_channel(bpsk_modulate(tx_bits))
        noisy_bits = bpsk_demodulate(noisy_signal)
    else:
        raise ValueError(f"Unsupported channel type: {channel}")
    decoded_bits = _majority_decode(noisy_bits, repetition)
    noisy_ids = bitstream_to_triplet_ids(decoded_bits, width=18)
    return int(noisy_ids[0]), int(noisy_ids[1]), int(noisy_ids[2])

def _fallback_triplet(sentence: str, train_triplets: List[Triplet]) -> Triplet:
    sentence_tokens = set(sentence.lower().replace('_', ' ').split())

    def score(tp: Triplet) -> int:
        h, r, t = tp
        tp_tokens = set((h + ' ' + r + ' ' + t).lower().replace('_', ' ').split())
        return len(sentence_tokens.intersection(tp_tokens))

    return max(train_triplets, key=score)
def run_pipeline(
    sentence: str,
    channel: str,
    error_probability: float,
    snr: float,
    use_generator: bool,
    use_correction: bool,
    top_k: int = 1,
    show_candidates: bool = False,
) -> Dict:
    cfg = load_config()
    kg_dir = Path(cfg["dataset"]["kg_dir"])
    train_triplets = ensure_demo_triplets(load_triplets(kg_dir / cfg["dataset"]["train_file"]))
    entity2id, relation2id = build_entity_relation_dict(train_triplets)
    id2entity = {v: k for k, v in entity2id.items()}
    id2relation = {v: k for k, v in relation2id.items()}
    text2kg = Text2KG(kg_entities=entity2id.keys(), kg_relations=relation2id.keys())
    scored_candidates = text2kg.extract_scored_triplets(sentence)
    extracted = [c["triplet"] for c in scored_candidates]
    k = max(1, int(top_k))
    selected_triplets = extracted[:k] if extracted else [_fallback_triplet(sentence, train_triplets)]

    for h, r, t in selected_triplets:
        if h not in entity2id:
            entity2id[h] = len(entity2id)
            id2entity[entity2id[h]] = h
        if t not in entity2id:
            entity2id[t] = len(entity2id)
            id2entity[entity2id[t]] = t
        if r not in relation2id:
            relation2id[r] = len(relation2id)
            id2relation[relation2id[r]] = r
    encoder = SemanticEncoder(entity2id=entity2id, relation2id=relation2id)
    decoder = SemanticDecoder(id2entity=id2entity, id2relation=id2relation)

    encoded_triplets: List[Tuple[int, int, int]] = []
    noisy_triplets: List[Triplet] = []

    for triplet in selected_triplets:
        encoded = encoder.encode(triplet)
        encoded_triplets.append(encoded)

        noisy_ids = _channel_transmit(encoded, channel=channel, p=error_probability, snr=snr)
        clamped_ids = (
            min(max(noisy_ids[0], 0), len(id2entity) - 1),
            min(max(noisy_ids[1], 0), len(id2relation) - 1),
            min(max(noisy_ids[2], 0), len(id2entity) - 1),
        )
        noisy_triplets.append(decoder.decode(clamped_ids))
    correction = IdentityCorrection()
    if use_correction:
        try:
            # Load saved model first
            model = load_complex_model("pretrained/complex_yago3/trained_model.pkl")
            
            # Load PyKEEN dictionaries for accurate scoring
            pykeen_ent_df = pd.read_csv("pretrained/complex_yago3/training_triples/entity_to_id.tsv.gz", sep="\t")
            pykeen_entity_to_id = dict(zip(pykeen_ent_df["label"], pykeen_ent_df["id"]))
            
            pykeen_rel_df = pd.read_csv("pretrained/complex_yago3/training_triples/relation_to_id.tsv.gz", sep="\t")
            pykeen_relation_to_id = dict(zip(pykeen_rel_df["label"], pykeen_rel_df["id"]))
            
            correction = SemanticCorrection(
                embedding_model=model,
                entity2id=entity2id,
                relation2id=relation2id,
                pykeen_entity_to_id=pykeen_entity_to_id,
                pykeen_relation_to_id=pykeen_relation_to_id,
            )
        except Exception:
            # Fallback: train only if pretrained load fails
            try:
                emb_cfg = cfg["embedding"]
                emb_result = train_embedding(
                    kg_dir=str(kg_dir),
                    dimension=int(emb_cfg["dimension"]),
                    epochs=int(emb_cfg["epochs"]),
                    learning_rate=float(emb_cfg["learning_rate"]),
                )
                correction = SemanticCorrection(
                    embedding_model=emb_result.model,
                    entity2id=entity2id,
                    relation2id=relation2id,
                )
            except Exception:
                correction = IdentityCorrection()
    corrected_triplets = [correction.correct(*tp) for tp in noisy_triplets]
    # Default to rule-based generation to avoid slow and error-prone T5 downloads
    generator = RuleBasedKG2Text()
    reconstructed = generator.generate(corrected_triplets)
    reference = sentence
    similarity = semantic_similarity(reference, reconstructed) if reconstructed else 0.0
    result = {
        "input_sentence": sentence,
        "original_triplet": selected_triplets[0],
        "candidate_triplets": extracted[:5],
        "selected_triplets": selected_triplets,
        "encoded": encoded_triplets[0],
        "encoded_triplets": encoded_triplets,
        "channel": channel,
        "noisy_triplet": noisy_triplets[0],
        "noisy_triplets": noisy_triplets,
        "corrected_triplet": corrected_triplets[0],
        "corrected_triplets": corrected_triplets,
        "reconstructed_text": reconstructed,
        "semantic_similarity": similarity,
    }
    if show_candidates:
        result["candidate_scores"] = scored_candidates[:10]

    return result

def main() -> None:
    parser = argparse.ArgumentParser(description="Cognitive semantic communication pipeline")
    parser.add_argument("--sentence", type=str, default="Paris is the capital of France")
    parser.add_argument("--channel", type=str, default="BSC", choices=["BSC", "AWGN", "RAYLEIGH"])
    parser.add_argument("--error-probability", type=float, default=0.03)
    parser.add_argument("--snr", type=float, default=10.0)
    parser.add_argument("--top-k", type=int, default=1)
    parser.add_argument("--show-candidates", action="store_true")
    parser.add_argument("--no-generator", action="store_true")
    parser.add_argument("--no-correction", action="store_true")
    args = parser.parse_args()
    result = run_pipeline(
        sentence=args.sentence,
        channel=args.channel,
        error_probability=args.error_probability,
        snr=args.snr,
        use_generator=not args.no_generator,
        use_correction=not args.no_correction,
        top_k=args.top_k,
        show_candidates=args.show_candidates,
    )
    print(json.dumps(result, indent=2))
if __name__ == "__main__":
    main()
















