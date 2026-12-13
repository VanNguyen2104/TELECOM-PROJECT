"""Generate lab figures and their companion tables."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from . import SCHEMES
from .capacity import limits, select_achieved_rates
from .channel import receive, waveform
from .encoder import encode
from .metrics import polar_ber, save_csv, summarize


DISPLAY_BITS = np.array([1, 0, 1, 1, 0, 0, 0, 1, 0, 1, 1, 0])
METRICS = ("bandwidth_90_hz", "bandwidth_90_over_bit_rate", "mean_voltage_v",
           "psd_dc_v2_per_hz", "transitions_per_bit", "longest_no_transition_bits")


def save_figure(directory, fig, name, caption):
    fig.supxlabel(caption, fontsize=9)
    fig.tight_layout()
    fig.savefig(directory / f"{name}.png", dpi=160)
    plt.close(fig)


def plot_signals(figures, tables, bit_rate, frequency, psds, measurements, runs):
    fig, axes = plt.subplots(len(SCHEMES), 1, figsize=(10, 8), sharex=True)
    time = np.arange(2 * len(DISPLAY_BITS) + 1) * 500 / bit_rate
    for ax, scheme in zip(axes, SCHEMES):
        values = encode(DISPLAY_BITS, scheme).ravel()
        ax.stairs(values, time, baseline=None, label=scheme)
        ax.set(ylabel="Voltage (V)", ylim=(-1.65, 1.65))
        ax.legend(loc="upper right", fontsize=8)
        ax.grid(alpha=0.25)
    axes[0].set_title("Input bits: " + " ".join(map(str, DISPLAY_BITS)))
    axes[-1].set_xlabel("Time (ms)")
    save_figure(figures, fig, "waveforms", "Manchester variants always transition halfway through each bit.")

    fig, ax = plt.subplots(figsize=(9, 5))
    for scheme, psd in zip(SCHEMES, psds):
        ax.semilogy(frequency, psd, label=scheme)
    ax.set(xlabel="Frequency (Hz)", ylabel="One-sided PSD (V²/Hz)")
    ax.legend()
    ax.grid(alpha=0.25)
    save_figure(figures, fig, "welch_psd", "Compare the spectra near DC and across their first lobes.")
    save_csv(tables, "welch_psd", ["frequency_hz", *SCHEMES], zip(frequency, *psds))
    means, ci = summarize(measurements)
    save_csv(tables, "signal_metrics", ["scheme", "runs", *METRICS, *(f"{m}_ci95_half" for m in METRICS)],
             ((scheme, runs, *mean, *half) for scheme, mean, half in zip(SCHEMES, means, ci)))


def plot_ber(figures, tables, counts, seeds, bits_per_trial, ebn0, lowpass_ratio):
    mean, half = summarize(counts / bits_per_trial)
    low = np.maximum(0, mean - half)
    high = np.minimum(1, mean + half)
    channels = ("AWGN", "Low-pass + AWGN")
    save_csv(tables, "ber_runs", ("seed", "scheme", "channel", "ebn0_db", "errors", "bits"),
             ((seed, scheme, channel, db, counts[r, i, j, db], bits_per_trial)
              for r, seed in enumerate(seeds) for i, scheme in enumerate(SCHEMES)
              for j, channel in enumerate(channels) for db in ebn0))
    save_csv(tables, "ber", ("scheme", "channel", "ebn0_db", "ber_mean", "ci95_half",
                     "ci95_low", "ci95_high", "total_errors", "total_bits"),
             ((scheme, channel, db, mean[i, j, db], half[i, j, db], low[i, j, db],
               high[i, j, db], counts[:, i, j, db].sum(), bits_per_trial * len(seeds))
              for i, scheme in enumerate(SCHEMES) for j, channel in enumerate(channels)
              for db in ebn0))

    floor = 0.5 / (bits_per_trial * len(seeds))
    for j, (channel, filename) in enumerate(zip(channels, ("ber_awgn", "ber_lowpass"))):
        fig, ax = plt.subplots(figsize=(9, 5))
        for i, scheme in enumerate(SCHEMES):
            ax.semilogy(ebn0, np.maximum(mean[i, j], floor), ".-", label=scheme)
            lower = np.maximum(low[i, j], floor)
            upper = np.maximum(high[i, j], floor)
            ax.fill_between(ebn0, lower, upper, alpha=0.13)
        ax.set(xlabel="Eb/N0 (dB)", ylabel="BER (errors/bit)", title=channel)
        ax.grid(alpha=0.25)
        ax.legend()
        caption = ("BER falls as Eb/N0 rises in AWGN." if j == 0 else
                   f"A low-pass cutoff of {lowpass_ratio:g} times the bit rate introduces intersymbol interference.")
        save_figure(figures, fig, filename, caption + " Zero counts are shown at the plot floor.")

    theory = polar_ber(ebn0)
    deviation = np.abs(mean[0, 0] - theory)
    save_csv(tables, "validation", ("ebn0_db", "simulated_ber", "theoretical_ber", "absolute_deviation"),
             zip(ebn0, mean[0, 0], theory, deviation))
    index = np.argmax(deviation)
    save_csv(tables, "validation_summary", ("max_absolute_deviation", "ebn0_db"),
             [(deviation[index], ebn0[index])])
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.semilogy(ebn0, np.maximum(mean[0, 0], floor), "o", label="NRZ-L simulation")
    ax.semilogy(ebn0, theory, "-", label="Polar NRZ theory")
    ax.set(xlabel="Eb/N0 (dB)", ylabel="BER (errors/bit)")
    ax.legend()
    ax.grid(alpha=0.25)
    save_figure(figures, fig, "validation", f"Maximum absolute BER deviation: {deviation[index]:.3g}. "
                "Zero simulated counts are shown at the plot floor.")


def plot_capacity(figures, tables, bandwidth, levels, snr_db, snrs, rates, ber, ci, target):
    nyquist, shannon = limits(bandwidth, snrs, levels)
    upper = np.minimum(ber + ci, 1.0)
    achieved = select_achieved_rates(rates, upper, target)
    save_csv(tables, "capacity_ber", ("snr_db", "rate_bps", "ber_mean",
                                     "ci95_half", "ci95_high", "passes_target"),
             ((db, rate, ber[i, j], ci[i, j], upper[i, j], upper[i, j] <= target)
              for i, db in enumerate(snrs) for j, rate in enumerate(rates)))
    save_csv(tables, "capacity", ("snr_db", "bandwidth_hz", "nyquist_levels", "nyquist_bps",
                                  "shannon_bps", "ber_target", "achieved_bps", "gap_to_shannon_bps"),
             ((db, bandwidth, levels, nyquist, cap, target, measured, cap - measured)
              for db, cap, measured in zip(snrs, shannon, achieved)))
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(snrs, shannon / 1000, label="Shannon capacity")
    ax.axhline(nyquist / 1000, color="tab:orange", linestyle="--", label="Nyquist bound")
    ax.step(snrs, achieved / 1000, where="post", label=f"Achieved NRZ-L (BER ≤ {target:g})")
    ax.fill_between(snrs, achieved / 1000, shannon / 1000, alpha=0.13,
                    label="Gap to Shannon")
    ax.set(xlabel="Channel SNR (dB)", ylabel="Rate (kbit/s)",
           title=f"Bandwidth {bandwidth:g} Hz / Nyquist reference: {levels} levels")
    ax.legend()
    ax.grid(alpha=0.25)
    save_figure(figures, fig, "capacity",
                "Achieved rate is the highest tested rate whose upper 95% BER endpoint meets the target.")
    selected = np.searchsorted(snrs, snr_db)
    print(f"At {snr_db:g} dB channel SNR: Nyquist {nyquist:g} bit/s, "
          f"Shannon {shannon[selected]:.2f} bit/s, achieved {achieved[selected]:.2f} bit/s, "
          f"capacity gap {shannon[selected] - achieved[selected]:.2f} bit/s.")


def plot_eyes(figures, bit_rate, cutoff_filter, samples_per_bit, seeds):
    rng = np.random.default_rng(seeds[0])
    bits = rng.integers(0, 2, 120, dtype=np.uint8)
    clean = waveform(encode(bits, "NRZ-L"), samples_per_bit)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, channel, taps in zip(axes, ("AWGN", "Low-pass + AWGN"), (None, cutoff_filter)):
        # Replay the same noise samples to isolate the filter's effect.
        received = receive(clean, samples_per_bit, 12, np.random.default_rng(seeds[1]), taps)
        time = 1000 * np.arange(2 * samples_per_bit) / (bit_rate * samples_per_bit)
        segments = np.array([received[i * samples_per_bit:(i + 2) * samples_per_bit] for i in range(8, 108)])
        ax.plot(time, segments.T, color="tab:blue", alpha=0.12)
        ax.axvline(500 / bit_rate, color="tab:orange", linestyle="--", label="Bit center")
        ax.plot([], [], color="tab:blue", label="Two-bit traces")
        ax.set(xlabel="Time (ms)", title=channel)
        ax.legend()
    axes[0].set_ylabel("Voltage (V)")
    save_figure(figures, fig, "eye_nrz_l", "At 12 dB Eb/N0 the low-pass channel rounds transitions and closes the eye.")
