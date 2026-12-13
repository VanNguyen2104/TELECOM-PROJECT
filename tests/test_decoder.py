from itertools import product

import numpy as np
import pytest

from src.linecoding.encoder import encode
from src.linecoding import SCHEMES
from src.linecoding.capacity import limits, measure_rate_ber, select_achieved_rates
from src.linecoding.channel import receive, waveform
from src.linecoding.decoder import decode
from src.linecoding.metrics import measure_errors, polar_ber, summarize


@pytest.mark.parametrize("scheme", SCHEMES)
def test_noiseless_round_trip(scheme):
    for bits in product((0, 1), repeat=5):
        np.testing.assert_array_equal(decode(encode(bits, scheme), scheme), bits)


def test_rejects_invalid_decoder_input():
    with pytest.raises(ValueError):
        decode([0, 1], "NRZ-L")
    with pytest.raises(ValueError):
        limits(0, 10, 2)


def test_capacity_at_unity_linear_snr():
    assert limits(3000, 0, 4) == pytest.approx((12000, 3000))


def test_capacity_picks_highest_passing_measured_rate():
    rates = np.array([250, 500, 750])
    ber_upper = np.array([[0.01, 0.03, 0.05], [0.0005, 0.01, 0.001]])
    np.testing.assert_array_equal(select_achieved_rates(rates, ber_upper, 0.001), [0, 750])


def test_rate_sweep_measures_effect_of_snr():
    rates = np.array([250, 1000])
    mean, ci = measure_rate_ber(1000, [-10, 30], rates, [20, 21, 22], 16, 2000)
    np.testing.assert_array_equal(select_achieved_rates(rates, mean + ci, 0.001), [0, 1000])


@pytest.mark.parametrize("samples_per_bit", [2, 16])
def test_awgn_matches_polar_ber(samples_per_bit):
    rng = np.random.default_rng(12)
    bits = rng.integers(0, 2, 160_000, dtype=np.uint8)
    clean = waveform(encode(bits, "NRZ-L"), samples_per_bit)
    received = receive(clean, samples_per_bit, 2, rng)
    ber = measure_errors(received, bits, samples_per_bit, "NRZ-L") / len(bits)
    assert ber == pytest.approx(polar_ber(2), abs=0.0025)


def test_confidence_interval():
    means, half_widths = summarize([[1, 2], [1, 4], [1, 6]])
    np.testing.assert_allclose(means, [1, 4])
    np.testing.assert_allclose(half_widths, [0, 4.96827542])
