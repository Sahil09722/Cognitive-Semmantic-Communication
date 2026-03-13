from __future__ import annotations
from typing import Iterable
import numpy as np
def awgn_channel(signal: Iterable[float], snr: float) -> np.ndarray:
    signal_arr = np.array(list(signal), dtype=np.float32)
    noise_std = 1.0 / max(snr, 1e-6)
    noise = np.random.normal(0.0, noise_std, len(signal_arr))
    return signal_arr + noise
