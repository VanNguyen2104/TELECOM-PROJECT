"""BER, signal metrics, confidence intervals, and CSV output."""

import csv

import numpy as np
from scipy import signal, special, stats

from .decoder import decode


def measure_errors(received, bits, samples_per_bit, scheme, guard=0):
    chips = received.reshape(len(bits), 2, samples_per_bit // 2).mean(axis=2)
    decisions = decode(chips, scheme)
    region = slice(guard, -guard if guard else None)
    return np.count_nonzero(decisions[region] != bits[region])


def polar_ber(ebn0_db):
    gamma = 10.0 ** (np.asarray(ebn0_db, dtype=float) / 10)
    return 0.5 * special.erfc(np.sqrt(gamma))


def summarize(rates):
    """Mean and two-sided Student t interval across independent runs."""
    rates = np.asarray(rates)
    mean = rates.mean(axis=0)
    half_width = stats.t.ppf(0.975, len(rates) - 1) * rates.std(axis=0, ddof=1) / np.sqrt(len(rates))
    return mean, half_width


def spectrum(wave, sample_rate):
    return signal.welch(wave, fs=sample_rate, nperseg=2048, detrend=False)


def signal_metrics(chips, frequency, psd, bit_rate):
    bin_width = frequency[1] - frequency[0]
    cumulative_power = np.cumsum(psd) * bin_width
    bandwidth = np.interp(0.9 * cumulative_power[-1], cumulative_power, frequency)
    transitions = np.flatnonzero(np.diff(chips.ravel())) + 1
    # Include the leading and trailing transition-free intervals.
    gaps = np.diff(np.r_[0, transitions, chips.size]) / 2
    return bandwidth, bandwidth / bit_rate, chips.mean(), psd[0], len(transitions) / len(chips), gaps.max()


def save_csv(directory, name, columns, rows):
    with (directory / f"{name}.csv").open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(columns)
        writer.writerows(rows)
