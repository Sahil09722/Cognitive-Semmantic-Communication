
from __future__ import annotations

import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from main import run_pipeline


def main() -> None:
    users = {
        "user_a": "Paris is the capital of France",
        "user_b": "AlbertEinstein influenced NielsBohr",
        "user_c": "France is located in Europe",
        "user_d": "NielsBohr was born in Denmark",
    }
    channels = ["BSC", "AWGN", "RAYLEIGH"]

    print("user,channel,semantic_similarity,reconstructed")
    for user, sentence in users.items():
        channel = random.choice(channels)
        out = run_pipeline(
            sentence=sentence,
            channel=channel,
            error_probability=0.1,
            snr=8.0,
            use_generator=False,
            use_correction=True,
        )
        reconstructed = out["reconstructed_text"].replace(",", " ")
        print(f"{user},{channel},{out['semantic_similarity']:.4f},{reconstructed}")


if __name__ == "__main__":
    main()
