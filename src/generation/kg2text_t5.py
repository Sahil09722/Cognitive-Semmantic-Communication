from __future__ import annotations
from typing import Iterable, Tuple
import torch
from transformers import T5ForConditionalGeneration, T5Tokenizer
Triplet = Tuple[str, str, str]
class KG2Text:
    def __init__(self, model_name: str = "t5-base", max_length: int = 64):
        self.tokenizer = T5Tokenizer.from_pretrained(model_name)
        self.model = T5ForConditionalGeneration.from_pretrained(model_name)
        self.max_length = max_length
    def generate(self, triplets: Iterable[Triplet]) -> str:
        text = " ; ".join([f"{h} | {r} | {t}" for h, r, t in triplets])
        prompt = f"WebNLG: {text}"
        input_ids = self.tokenizer.encode(prompt, return_tensors="pt")
        with torch.no_grad():
            output = self.model.generate(input_ids, max_length=self.max_length)
        return self.tokenizer.decode(output[0], skip_special_tokens=True)
class RuleBasedKG2Text:
    def generate(self, triplets: Iterable[Triplet]) -> str:
        parts = [f"{h} {r.replace('_', ' ')} {t}" for h, r, t in triplets]
        if not parts:
            return ""
        return ". ".join(parts) + "."
