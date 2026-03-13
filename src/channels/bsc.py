from __future__ import annotations
import random
from typing import Iterable, List
def bsc_channel(bits: Iterable[int], p: float) -> List[int]:
    noisy: List[int] = []
    for b in bits:
        if random.random() < p:
            noisy.append(1 - int(b))
        else:
            noisy.append(int(b))
    return noisy
