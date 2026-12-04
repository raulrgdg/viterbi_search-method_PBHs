#!/usr/bin/env python3
"""Spectrogram of one O3b H1 pack with several injected signals of different chirp mass (signal morphology).

Six chirp masses log-spaced over the search range (light, quasi-monochromatic signals to heavy chirps
that sweep the band just before merging) are injected together into one pack, with the time to merger
of the search (config.t_to_merger_for_mchirp) and a fixed sky position, face-on. Each distance is chosen
so that the optimal SNR (pack PSD) is close to its target value.

Processing as in the v1.3 search (README: --sft-highpass chunk, --map-normalisation bin+sft): the strain
of the whole chunk is high-passed once at FMIN, the SFTs are taken without further filtering, and |SFT| is
normalised per frequency bin (median over time) and then per SFT (median over the band), as
pbh_viterbi.sft.maps.normalized_power. The two floors are measured on the same pack without injections:
a quasi-monochromatic signal stays in one bin for the whole chunk, so a floor measured on the injected
data would contain it and divide it away. Shown as normalised log power (|SFT|^2).
With --labels each track is labelled with its chirp mass.

    python figures/fig_signal_morphology.py --pack 8 --tsft 32
Output: results/plots/fig_signal_morphology.png and a CSV with the injected signals.
"""

import argparse
import csv
from pathlib import Path

import numpy as np
from _common import save, style_axis

import matplotlib.pyplot as plt
from pbh_viterbi.config import FMAX, FMIN, IFO, t_to_merger_for_mchirp
from pbh_viterbi.o3.frames import read_pack_frames
from pbh_viterbi.o3.packs import pack_window
from pbh_viterbi.paths import O3_DIR, PLOTS_DIR, o3_pack_dir
from pbh_viterbi.sft.fast import highpass, sft_matrix
from pbh_viterbi.snr import frame_polarizations, optimal_snr, welch_psd
from pbh_viterbi.waveform.injection import equal_component_masses

# Chirp masses (Msun) of the search grid, ~0.65 dex apart, and target optimal SNRs.
SIGNALS = [(5.02642126e-05, 1000), (2.0e-04, 1000), (1.12468265e-03, 1000), (4.47213595e-03, 1000),
           (2.51188643e-02, 1000), (0.1, 1500)]
SKY = {"ra": 1.0, "dec": 0.5, "pol": 0.2}
FONT_SIZE = 19
# label offsets (Hz) of tracks that start close to each other, keyed by round(log10 Mc, 1)
LABEL_DY_HZ = {-3.7: 2.0, -2.9: -1.2}


def _mass_label(mc):
    exponent = int(np.floor(np.log10(mc)))
    mantissa = mc / 10 ** exponent
    return (rf"${mantissa:.2g}\times10^{{{exponent}}}\,M_\odot$" if round(mantissa, 2) != 1
            else rf"$10^{{{exponent}}}\,M_\odot$")


def label_track(ax, mchirp, t_to_merger, hours_end):
    """Write the chirp mass next to its track (Newtonian frequency)."""
    t_sun = 4.92549094830932e-6

    def freq(t_seconds):
        tau = t_to_merger - t_seconds
        return (5.0 / 256.0 / tau) ** 0.375 / np.pi * (t_sun * mchirp) ** (-0.625)

    f_end = freq(hours_end * 3600.0 - 1.0)
    text = r"$\mathcal{M}=$" + _mass_label(mchirp)
    box = {"boxstyle": "round,pad=0.15", "fc": "black", "ec": "none", "alpha": 0.45}
    if f_end <= FMAX and freq(0.0) >= FMIN:  # whole track in band: label at the start, above the track
        dy = LABEL_DY_HZ.get(round(float(np.log10(mchirp)), 1), 0.6)
        ax.text(0.15, freq(0.0) + dy, text, color="white", fontsize=11, ha="left", va="bottom" if dy > 0 else "top",
                bbox=box)
    else:  # enters the band late (heavy masses): label to the left, arrow to the track
        f_point = 70.0 if mchirp < 0.05 else 116.0
        t_point = t_to_merger - 5.0 / 256.0 * (np.pi * f_point) ** (-8.0 / 3.0) * (t_sun * mchirp) ** (-5.0 / 3.0)
        ax.annotate(text, xy=(t_point / 3600.0, f_point), xytext=(t_point / 3600.0 - 1.5, f_point),
                    color="white", fontsize=11, ha="right", va="center", bbox=box,
                    arrowprops={"arrowstyle": "->", "color": "white", "lw": 1.0})


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pack", type=int, default=8)
    parser.add_argument("--tsft", type=float, default=32.0)
    parser.add_argument("--o3-dir", type=Path, default=O3_DIR)
    parser.add_argument("--output", type=Path, default=PLOTS_DIR / "fig_signal_morphology.png")
    parser.add_argument("--labels", action="store_true", help="Write the chirp mass next to each track.")
    args = parser.parse_args()

    from pycbc.conversions import mchirp_from_mass1_mass2
    from pycbc.detector import Detector

    t_start = pack_window(args.pack)[0]
    raw = read_pack_frames(o3_pack_dir(args.pack, args.o3_dir), t_start)
    sample_rate = 1.0 / raw[0].delta_t
    psds = [welch_psd(s, sample_rate) for s in raw]
    psd_f = np.asarray(psds[0].sample_frequencies)
    psd_v = np.mean(np.vstack([np.asarray(p) for p in psds]), axis=0)

    noise = np.concatenate([np.asarray(s) for s in raw])
    injected = noise.copy()
    detector = Detector(IFO)
    rows = []
    for mchirp, target in SIGNALS:
        m1, m2 = equal_component_masses(mchirp)
        mc = float(mchirp_from_mass1_mass2(m1, m2))
        ttm = t_to_merger_for_mchirp(mc)
        pols = frame_polarizations(m1, m2, 1e-3, t_start, t_to_merger=ttm, sample_rate=sample_rate)
        snr_1kpc = optimal_snr(pols, SKY["ra"], SKY["dec"], SKY["pol"], psd_f, psd_v)
        distance = 1e-3 * snr_1kpc / target  # Mpc; h ~ 1/d
        scale = 1e-3 / distance
        for i, (hp, hc) in enumerate(pols):
            h = np.asarray(detector.project_wave(hp, hc, SKY["ra"], SKY["dec"], SKY["pol"], method="lal"))
            start = int(round((float(hp.start_time) - t_start) * sample_rate))
            n = min(len(h), len(injected) - start)
            injected[start:start + n] += scale * h[:n]
        rows.append({"mchirp": mc, "t_to_merger_s": ttm, "distance_kpc": distance * 1e3, "optimal_snr": target,
                     "snr_at_1kpc": snr_1kpc})
        print(f"Mc={mc:.3g}: t_to_merger={ttm:.4g} s, d={distance * 1e3:.4g} kpc for SNR {target}")

    band = FMAX - FMIN
    # v1.3 search: chunk high-pass, then SFTs without per-segment filtering
    sft_noise = sft_matrix(highpass(noise, sample_rate, FMIN), sample_rate, args.tsft, FMIN, band, prefiltered=True)
    sft_inj = sft_matrix(highpass(injected, sample_rate, FMIN), sample_rate, args.tsft, FMIN, band, prefiltered=True)
    # bin+sft normalisation (maps.normalized_power), floors from the noise-only chunk
    mag_noise = np.abs(sft_noise)
    bin_floor = np.median(mag_noise, axis=1, keepdims=True) / (2 * np.log(2))
    sft_floor = np.median(mag_noise / bin_floor, axis=0, keepdims=True) / (2 * np.log(2))
    power = np.log10((np.abs(sft_inj) / bin_floor / sft_floor) ** 2)
    lo, hi = np.percentile(power, [1, 99.9])
    power = np.clip((power - lo) / (hi - lo), 0, 1)

    n_sft = power.shape[1]
    f0 = round(FMIN * args.tsft) / args.tsft
    plt.rcParams.update({"font.size": FONT_SIZE, "axes.labelsize": FONT_SIZE,
                         "xtick.labelsize": FONT_SIZE, "ytick.labelsize": FONT_SIZE})
    fig, ax = plt.subplots(figsize=(8.6, 5.4), constrained_layout=True)
    image = ax.imshow(power, origin="lower", aspect="auto", interpolation="none", cmap="viridis",
                      extent=[0.0, n_sft * args.tsft / 3600.0, f0, f0 + power.shape[0] / args.tsft])
    ax.set_xlabel("Time (hours)")
    ax.set_ylabel("f (Hz)")
    style_axis(ax)
    hours_end = n_sft * args.tsft / 3600.0
    if args.labels:
        for row in rows:
            label_track(ax, row["mchirp"], row["t_to_merger_s"], hours_end)
    cbar = fig.colorbar(image, ax=ax)
    cbar.set_label("Normalized log SFT power")
    cbar.ax.tick_params(direction="in")
    save(fig, args.output, dpi=400)

    table = args.output.with_suffix(".csv")
    with table.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
