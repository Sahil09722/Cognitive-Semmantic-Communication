from __future__ import annotations
from typing import Iterable
import numpy as np
def rayleigh_channel(signal: Iterable[float], noise_std: float = 0.1) -> np.ndarray:
    signal_arr = np.array(list(signal), dtype=np.float32)
    fading = np.random.rayleigh(size=len(signal_arr))
    noise = np.random.normal(0.0, noise_std, len(signal_arr))
    return fading * signal_arr + noise
