from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from main import run_pipeline


def evaluate_setting(
    sentences: List[str],
    channel: str,
    noise_value: float,
    use_correction: bool,
) -> Dict:
    sims: List[float] = []

    for sentence in sentences:
        kwargs = {
            "sentence": sentence,
            "channel": channel,
            "error_probability": noise_value if channel == "BSC" else 0.1,
            "snr": noise_value if channel == "AWGN" else 10.0,
            "use_generator": False,
            "use_correction": use_correction,
            "top_k": 1,
        }
        out = run_pipeline(**kwargs)
        sims.append(float(out.get("semantic_similarity", 0.0)))

    return {
        "channel": channel,
        "noise_value": noise_value,
        "use_correction": use_correction,
        "mean_similarity": statistics.fmean(sims) if sims else 0.0,
        "min_similarity": min(sims) if sims else 0.0,
        "max_similarity": max(sims) if sims else 0.0,
    }


def main() -> None:
    sentences = [
        "Paris is the capital of France",
        "Albert Einstein was born in Ulm",
        "Google is headquartered in Mountain View",
        "Python was created by Guido van Rossum",
    ]

    settings: List[Tuple[str, float]] = []
    settings += [("BSC", p) for p in [0.01, 0.05, 0.10, 0.20]]
    settings += [("AWGN", snr) for snr in [5.0, 10.0, 15.0, 20.0]]
    settings += [("RAYLEIGH", 0.0)]

    rows: List[Dict] = []
    for channel, noise_value in settings:
        for use_correction in [False, True]:
            rows.append(evaluate_setting(sentences, channel, noise_value, use_correction))

    rows.sort(key=lambda x: x["mean_similarity"], reverse=True)

    print("rank,channel,noise_or_snr,use_correction,mean,min,max")
    for i, row in enumerate(rows, start=1):
        print(
            f"{i},{row['channel']},{row['noise_value']},{row['use_correction']},"
            f"{row['mean_similarity']:.4f},{row['min_similarity']:.4f},{row['max_similarity']:.4f}"
        )

    best = rows[0] if rows else None
    if best:
        print("\nBest setting:")
        print(json.dumps(best, indent=2))


if __name__ == "__main__":
    main()
