from __future__ import annotations
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
from text2kg.aligner import Text2KG
from utils.dataset_loader import build_entity_relation_dict, ensure_demo_triplets, load_triplets
from utils.graph_utils import triplet_ids_to_bitstream
from semantic.encoder import SemanticEncoder
def main() -> None:
    train_path = ROOT / "data" / "YAGO3-10" / "train.txt"
    triplets = ensure_demo_triplets(load_triplets(train_path))
    entity2id, relation2id = build_entity_relation_dict(triplets)
    text2kg = Text2KG(entity2id.keys())
    sentences = [
        "Paris is the capital of France",
        "AlbertEinstein influenced NielsBohr",
        "France located_in Europe",
    ]
    encoder = SemanticEncoder(entity2id, relation2id)
    print("sentence_length,bits_transmitted")
    for sentence in sentences:
        extracted = text2kg.extract_triplets(sentence)
        triplet = extracted[0] if extracted else triplets[0]
        ids = encoder.encode(triplet)
        bit_count = len(triplet_ids_to_bitstream(ids, width=16))
        print(f"{len(sentence.split())},{bit_count}")
if __name__ == "__main__":
    main()
