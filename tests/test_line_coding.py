"""Unit tests for Topic 1 line coding and channel capacity modules."""

import numpy as np
from line_coding_lab.channel import nyquist_capacity_bps, shannon_capacity_bps
from line_coding_lab.encoders import decode, encode

SCHEMES = ["nrz_l", "nrz_i", "manchester", "diff_manchester", "ami"]


def test_encode_decode_roundtrip_all_schemes() -> None:
    """Verify noiseless encode -> decode recovers original bits for all 5 schemes."""
    bits = np.array([1, 0, 1, 1, 0, 0, 1, 0], dtype=int)
    for scheme in SCHEMES:
        waveform = encode(bits, scheme=scheme, samples_per_bit=8)  # type: ignore[arg-type]
        decoded = decode(waveform, scheme=scheme, samples_per_bit=8)  # type: ignore[arg-type]
        assert np.array_equal(decoded, bits), f"Failed round-trip for {scheme}"


def test_nyquist_and_shannon_formulas() -> None:
    """Check baseline capacity formulas against known analytical values."""
    assert np.isclose(nyquist_capacity_bps(1000.0, levels=2), 2000.0)
    assert np.isclose(shannon_capacity_bps(1000.0, snr_linear=7.0), 3000.0)
