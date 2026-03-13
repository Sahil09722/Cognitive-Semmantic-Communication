from __future__ import annotations
import json
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
from main import run_pipeline
def main() -> None:
    sentence = "Paris is the capital of France"
    channel = "BSC"
    probs = [0.0, 0.05, 0.1, 0.2, 0.3]
    print("p,semantic_similarity,reconstructed")
    for p in probs:
        out = run_pipeline(
            sentence=sentence,
            channel=channel,
            error_probability=p,
            snr=10.0,
            use_generator=False,
            use_correction=True,
        )
        rec = out["reconstructed_text"].replace(",", " ")
        print(f"{p:.2f},{out['semantic_similarity']:.4f},{rec}")
    print("\nSample output JSON:")
    print(json.dumps(out, indent=2))
if __name__ == "__main__":
    main()
