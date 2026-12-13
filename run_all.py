"""Run the T1 experiments and regenerate their output files."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from scipy import signal

from src.linecoding import SCHEMES
from src.linecoding.capacity import limits, measure_rate_ber
from src.linecoding.channel import receive, waveform
from src.linecoding.encoder import encode
from src.linecoding.metrics import measure_errors, signal_metrics, spectrum
from src.linecoding.plots import plot_ber, plot_capacity, plot_eyes, plot_signals


RESULTS = Path(__file__).resolve().parent / "results"
SAMPLES = 16
SEEDS = tuple(range(49100, 49112))
BITS = 80_000
GUARD = 8
EBN0 = np.arange(13)
LOWPASS_RATIO = 0.45
CAPACITY_TRIAL_BITS = 12_000
CAPACITY_BER_TARGET = 1e-3


def simulate(bit_rate):
    cutoff_filter = signal.firwin(129, LOWPASS_RATIO * bit_rate, fs=SAMPLES * bit_rate)
    counts = np.zeros((len(SEEDS), len(SCHEMES), 2, len(EBN0)), dtype=int)
    measurements = []
    spectra = []
    for run_index, seed in enumerate(SEEDS):
        source, *noise_sources = np.random.SeedSequence(seed).spawn(1 + len(SCHEMES))
        bits = np.random.default_rng(source).integers(0, 2, BITS + 2 * GUARD, dtype=np.uint8)
        run_metrics = []
        run_psds = []
        for index, scheme in enumerate(SCHEMES):
            rng = np.random.default_rng(noise_sources[index])
            chips = encode(bits, scheme)
            wave = waveform(chips, SAMPLES)
            filtered = signal.oaconvolve(wave, cutoff_filter, mode="same")
            frequency, psd = spectrum(wave, SAMPLES * bit_rate)
            run_metrics.append(signal_metrics(chips, frequency, psd, bit_rate))
            run_psds.append(psd)
            for channel_index, clean in enumerate((wave, filtered)):
                for db in EBN0:
                    noisy = receive(clean, SAMPLES, db, rng)
                    counts[run_index, index, channel_index, db] = measure_errors(
                        noisy, bits, SAMPLES, scheme, GUARD
                    )
        measurements.append(run_metrics)
        spectra.append(run_psds)
    return counts, np.array(measurements), frequency, np.mean(spectra, axis=0), cutoff_filter


def run(bit_rate, bandwidth, levels, snr_db):
    if not np.isfinite(bit_rate) or bit_rate <= 0:
        raise ValueError("Bit rate must be positive and finite")
    limits(bandwidth, snr_db, levels)
    figures = RESULTS / "figures"
    tables = RESULTS / "metrics"
    figures.mkdir(parents=True, exist_ok=True)
    tables.mkdir(parents=True, exist_ok=True)
    counts, metrics, frequency, psds, cutoff_filter = simulate(bit_rate)
    plot_signals(figures, tables, bit_rate, frequency, psds, metrics, len(SEEDS))
    plot_ber(figures, tables, counts, SEEDS, BITS, EBN0, LOWPASS_RATIO)
    snrs = np.unique(np.r_[np.linspace(-10, 30, 81), snr_db])
    rates = bandwidth * np.arange(2, 17) / 8
    ber, ci = measure_rate_ber(bandwidth, snrs, rates, SEEDS, SAMPLES, CAPACITY_TRIAL_BITS)
    plot_capacity(figures, tables, bandwidth, levels, snr_db, snrs, rates, ber, ci,
                  CAPACITY_BER_TARGET)
    plot_eyes(figures, bit_rate, cutoff_filter, SAMPLES, SEEDS)
    print(f"Generated figures and tables in {RESULTS}")


if __name__ == "__main__":
    parser = ArgumentParser(description="Regenerate the T1 lab figures and CSV tables.")
    parser.add_argument("--bit-rate", type=float, default=1000, help="Configured bit rate in bit/s")
    parser.add_argument("--bandwidth", type=float, default=1000, help="Channel bandwidth in Hz")
    parser.add_argument("--levels", type=int, default=2, help="Signal levels for the Nyquist bound")
    parser.add_argument("--snr-db", type=float, default=10, help="Channel SNR for the capacity summary")
    args = parser.parse_args()
    try:
        run(args.bit_rate, args.bandwidth, args.levels, args.snr_db)
    except ValueError as error:
        parser.error(str(error))
