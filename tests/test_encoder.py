import numpy as np
import pytest

from src.linecoding.encoder import encode
from src.linecoding.channel import waveform
from src.linecoding.metrics import signal_metrics, spectrum


@pytest.mark.parametrize(
    ("scheme", "expected"),
    [
        ("NRZ-L", [[1, 1], [-1, -1], [1, 1], [1, 1]]),
        ("NRZ-I", [[1, 1], [1, 1], [-1, -1], [1, 1]]),
        ("Manchester", [[-1, 1], [1, -1], [-1, 1], [-1, 1]]),
        ("Differential Manchester", [[-1, 1], [-1, 1], [1, -1], [-1, 1]]),
        ("AMI", (np.sqrt(2) * np.array([[1, 1], [0, 0], [-1, -1], [1, 1]])).tolist()),
    ],
)
def test_reference_waveforms(scheme, expected):
    np.testing.assert_allclose(encode([1, 0, 1, 1], scheme), expected)


def test_rejects_invalid_encoder_input():
    with pytest.raises(ValueError):
        encode([0, 2], "NRZ-L")
    with pytest.raises(ValueError):
        waveform(encode([1], "AMI"), 3)


def test_manchester_synchronization_and_dc():
    chips = encode(np.tile([1, 0], 128), "Manchester")
    frequency, psd = spectrum(waveform(chips, 16), 16000)
    width, normalized, mean, dc, transitions, longest = signal_metrics(chips, frequency, psd, 1000)
    assert width > 0
    assert normalized == pytest.approx(width / 1000)
    assert mean == 0
    assert dc < 1e-12
    assert transitions == 1
    assert longest == 1
