# Line Coding & Channel Capacity Lab

This EE119IU Topic T1 project shows how five line codes map bits to voltages, how receivers recover those bits in noise, and how bandwidth and channel SNR constrain the data rate.

## Setup and run

Install Python 3.10 or later. From the project directory, run:

```powershell
python -m pip install -r requirements.txt
python -m pytest
python run_all.py
```

The default bit rate is 1,000 bit/s. The capacity experiment defaults to a 1,000 Hz channel, two signal levels, and a channel SNR of 10 dB for the printed summary. To change the settings:

```powershell
python run_all.py --bit-rate 2000 --bandwidth 1500 --levels 4 --snr-db 6
```

The command regenerates the figures and CSV tables in `results/figures/` and `results/metrics/`. The assigned PDF is the project specification.

## Model and metrics

- **Line coding.** NRZ-L maps 0 to negative and 1 to positive voltage. NRZ-I starts at negative voltage and switches for each 1. Manchester maps 1 to a rising transition and 0 to a falling one. Differential Manchester starts with a negative previous level, switches at the bit boundary for a 0, and always switches mid-bit. AMI sends zero volts for 0 and alternates the polarity of successive 1s, starting positive. The AMI pulse amplitude is sqrt(2) V so all schemes have the same expected mean-square voltage for equiprobable bits.
- **Noise and detection.** The receiver has perfect bit timing and knows the initial voltage for differential codes. The transmitter uses rectangular pulses, 16 samples per bit, and equal nominal energy per bit. The Gaussian sample variance is 16 / (2 × Eb/N0), with Eb/N0 expressed as a linear ratio. The hard-decision receiver averages half-bit samples before detection. AMI uses a magnitude threshold halfway between its zero and pulse amplitudes.
- **BER.** Each set of conditions uses 12 seeded trials of 80,000 evaluated bits each. Schemes and channel conditions share the source bits within a trial. The mean and 95% Student t interval are calculated across independent trials. For zero observed errors the CSV retains the actual zero counts and the log plot shows a floor of half one pooled error. A zero-width interval in this case reflects zero observed variation across trials. Rare-error estimates at high Eb/N0 are limited by trial length.
- **Spectrum and synchronization.** SciPy Welch uses 2,048-sample Hann segments, 50% overlap, and no detrending. The 90% bandwidth is the one-sided frequency containing 90% of the estimated power. Dividing by the bit rate gives the normalized bandwidth. The metrics table also includes mean voltage, the Welch bin at DC, average transitions per bit, and the longest transition-free interval, including frame edges and expressed in bit periods. Run means and 95% interval half-widths are included for these measures. The maximum gap depends on frame length and bit pattern.
- **Validation.** Coherent polar NRZ theory gives BER = 0.5 × erfc(sqrt(Eb/N0)). The overlay and CSV compare this with simulated NRZ-L and report the maximum absolute deviation.
- **Capacity.** The Nyquist bound is 2B log2(M). The Shannon capacity is B log2(1 + SNR), with B in Hz, M signal levels, and linear channel SNR. At each SNR, a separate binary NRZ-L experiment tests 15 bit rates from 0.25B to 2B in steps of 0.125B, with a low-pass cutoff of B and 12 trials of 12,000 evaluated bits per condition. The noise calibration uses Eb/N0 = SNR × B / bit rate. The achieved rate is the highest tested rate whose upper 95% BER interval endpoint is at most 0.001. If no rate passes, the reported achieved rate is zero. The gap is Shannon capacity minus the achieved rate. The result depends on the rate grid, receiver, and BER target. The `--levels` setting changes the Nyquist reference curve. The measurement always uses binary NRZ-L.
- **Low-pass extension.** A 129-tap FIR designed with SciPy's default Hamming window has a cutoff at 0.45 times the bit rate. The simulation compensates for filter delay, excludes eight guard bits at each edge, and adds AWGN after filtering. This isolates intersymbol interference under perfect timing. No equalizer, cable-specific model, clock recovery, or error correction is included.

## Default-run results

- Across the 0–12 dB sweep, simulated NRZ-L had a maximum absolute BER deviation of 0.000136 from polar NRZ theory, at 4 dB. See [validation_summary.csv](results/metrics/validation_summary.csv).
- Manchester and Differential Manchester had a maximum transition-free interval of one bit period in every trial. Their 90% bandwidth was about 2.92 times the bit rate, versus 0.83 for polar NRZ-L. See [signal_metrics.csv](results/metrics/signal_metrics.csv).
- At 6 dB Eb/N0, NRZ-L BER increased from 0.00246 in AWGN to 0.05098 with the modeled low-pass channel. See [ber.csv](results/metrics/ber.csv).
- At 1,000 Hz and 10 dB channel SNR, the binary Nyquist bound is 2,000 bit/s and Shannon capacity is 3,459.43 bit/s. The highest tested NRZ-L rate meeting the BER criterion is 1,375 bit/s, giving a capacity gap of 2,084.43 bit/s. See [capacity.csv](results/metrics/capacity.csv) and [capacity_ber.csv](results/metrics/capacity_ber.csv).

## Outputs

| Experiment | Generated files |
| --- | --- |
| Time-domain comparison | `figures/waveforms.png` |
| Spectrum and signal metrics | `figures/welch_psd.png`, `metrics/welch_psd.csv`, `metrics/signal_metrics.csv` |
| AWGN and low-pass BER | `figures/ber_awgn.png`, `figures/ber_lowpass.png`, `metrics/ber.csv`, `metrics/ber_runs.csv` |
| Polar NRZ validation | `figures/validation.png`, `metrics/validation.csv`, `metrics/validation_summary.csv` |
| Channel capacity and rate selection | `figures/capacity.png`, `metrics/capacity.csv`, `metrics/capacity_ber.csv` |
| Low-pass eye diagram | `figures/eye_nrz_l.png` |

## References and AI use

- EE119IU Telecommunication Networks Mini Project Handout, Topic T1.
- B. A. Forouzan, *Data Communications and Networking*, 5th ed., McGraw-Hill, Chapters 3 and 4.
- OpenAI Codex assisted with writing the implementation, tests, and documentation. The unit tests cover known waveforms, noiseless round trips, the capacity formula, and the AWGN theory check. The validation CSV and plot show the comparison for the full sweep.
