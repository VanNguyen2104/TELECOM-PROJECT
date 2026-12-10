"""Line coding encoders and decoders for Topic 1 (EE119IU)."""

from typing import Literal
import numpy as np

SchemeName = Literal["nrz_l", "nrz_i", "manchester", "diff_manchester", "ami"]


def _validate_bits(bits: np.ndarray) -> np.ndarray:
    """Validate and convert input bits into a 1D integer array of 0s and 1s."""
    arr = np.asarray(bits)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError("bits must be a non-empty 1D array.")
    if not np.all((arr == 0) | (arr == 1)):
        raise ValueError("bits must contain only 0 and 1.")
    return arr.astype(int)


def encode(bits: np.ndarray, scheme: SchemeName, samples_per_bit: int = 8) -> np.ndarray:
    """Encode a bit sequence into baseband samples for a given line coding scheme."""
    if samples_per_bit < 2 or samples_per_bit % 2 != 0:
        raise ValueError("samples_per_bit must be an even integer >= 2.")

    b = _validate_bits(bits)
    half = samples_per_bit // 2
    out: list[float] = []

    if scheme == "nrz_l":
        # Bit 0 -> +1.0, Bit 1 -> -1.0 (polar NRZ-L)
        for bit in b:
            level = 1.0 if bit == 0 else -1.0
            out.extend([level] * samples_per_bit)

    elif scheme == "nrz_i":
        # Transition at start of bit period for 1; no transition for 0
        level = 1.0
        for bit in b:
            if bit == 1:
                level *= -1.0
            out.extend([level] * samples_per_bit)

    elif scheme == "manchester":
        # IEEE 802.3 convention: 0 -> high-to-low (+1 -> -1), 1 -> low-to-high (-1 -> +1)
        for bit in b:
            first, second = (1.0, -1.0) if bit == 0 else (-1.0, 1.0)
            out.extend([first] * half + [second] * half)

    elif scheme == "diff_manchester":
        # Mid-bit transition always present; start-of-bit transition only for bit 0
        level = 1.0
        for bit in b:
            if bit == 0:
                level *= -1.0
            first = level
            level *= -1.0
            second = level
            out.extend([first] * half + [second] * half)

    elif scheme == "ami":
        # Bit 0 -> 0.0; Bit 1 -> alternating +1.0 and -1.0
        polarity = 1.0
        for bit in b:
            if bit == 0:
                out.extend([0.0] * samples_per_bit)
            else:
                out.extend([polarity] * samples_per_bit)
                polarity *= -1.0

    else:
        raise ValueError(f"Unsupported line coding scheme: {scheme}")

    return np.asarray(out, dtype=float)


def decode(waveform: np.ndarray, scheme: SchemeName, samples_per_bit: int = 8) -> np.ndarray:
    """Decode a noiseless baseband waveform back into a bit sequence."""
    if samples_per_bit < 2 or samples_per_bit % 2 != 0:
        raise ValueError("samples_per_bit must be an even integer >= 2.")

    w = np.asarray(waveform, dtype=float)
    if w.ndim != 1 or w.size == 0 or w.size % samples_per_bit != 0:
        raise ValueError("waveform length must be a non-empty multiple of samples_per_bit.")

    n_bits = w.size // samples_per_bit
    half = samples_per_bit // 2
    bits = np.zeros(n_bits, dtype=int)

    if scheme == "nrz_l":
        for i in range(n_bits):
            seg = w[i * samples_per_bit : (i + 1) * samples_per_bit]
            bits[i] = 0 if np.mean(seg) >= 0.0 else 1

    elif scheme == "nrz_i":
        prev_level = 1.0
        for i in range(n_bits):
            seg = w[i * samples_per_bit : (i + 1) * samples_per_bit]
            cur_level = 1.0 if np.mean(seg) >= 0.0 else -1.0
            bits[i] = 1 if cur_level != prev_level else 0
            prev_level = cur_level

    elif scheme == "manchester":
        for i in range(n_bits):
            start = i * samples_per_bit
            m1 = np.mean(w[start : start + half])
            m2 = np.mean(w[start + half : start + samples_per_bit])
            bits[i] = 0 if m1 > m2 else 1

    elif scheme == "diff_manchester":
        prev_second = 1.0
        for i in range(n_bits):
            start = i * samples_per_bit
            m1 = np.mean(w[start : start + half])
            m2 = np.mean(w[start + half : start + samples_per_bit])
            first_level = 1.0 if m1 >= 0.0 else -1.0
            second_level = 1.0 if m2 >= 0.0 else -1.0
            bits[i] = 0 if first_level != prev_second else 1
            prev_second = second_level

    elif scheme == "ami":
        for i in range(n_bits):
            seg = w[i * samples_per_bit : (i + 1) * samples_per_bit]
            bits[i] = 0 if abs(np.mean(seg)) < 0.5 else 1

    else:
        raise ValueError(f"Unsupported line coding scheme: {scheme}")

    return bits
