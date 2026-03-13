from __future__ import annotations
from pathlib import Path
import torch

def load_complex_model(model_path: str = "pretrained/complex_yago3/trained_model.pkl"):
    p = Path(model_path)
    if not p.exists():
        raise FileNotFoundError(f"Model not found at: {p}")
    return torch.load(p, map_location="cpu", weights_only=False)
