from __future__ import annotations
from typing import Iterable, List
import numpy as np
def int_to_bits(value: int, width: int = 16) -> List[int]:
    return [(value >> i) & 1 for i in reversed(range(width))]
def bits_to_int(bits: Iterable[int]) -> int:
    out = 0
    for bit in bits:
        out = (out << 1) | int(bit)
    return out
def triplet_ids_to_bitstream(ids: Iterable[int], width: int = 16) -> List[int]:
    stream: List[int] = []
    for v in ids:
        stream.extend(int_to_bits(int(v), width=width))
    return stream
def bitstream_to_triplet_ids(stream: List[int], width: int = 16) -> List[int]:
    if len(stream) % width != 0:
        raise ValueError("Bitstream size must be divisible by width")
    values = []
    for i in range(0, len(stream), width):
        values.append(bits_to_int(stream[i : i + width]))
    return values
def bpsk_modulate(bits: Iterable[int]) -> np.ndarray:
    arr = np.array(list(bits), dtype=np.float32)
    return 2.0 * arr - 1.0
def bpsk_demodulate(signal: np.ndarray) -> List[int]:
    return [int(x > 0.0) for x in signal]
