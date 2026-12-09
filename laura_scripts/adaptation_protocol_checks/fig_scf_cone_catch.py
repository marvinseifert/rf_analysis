"""
Figure (9 Dec 2026, Laura): how strongly each zebrafish cone type is driven by each step of the scf, and cumulatively over
the stimulus - which cones are hit most / most likely to adapt because of the stimulus design.

Opsins: polarspike.Opsins (Govardovskii A1 templates incl. beta band; zebrafish LWS 570, MWS 480 (polarspike has 460 - corrected), SWS2 415, SWS1 360 nm).
LEDs: 660, 610, 560, 535, 500, 460, 413, 365 nm (the violet LED is 413 nm; labelled 420 elsewhere), each filtered to a
10 nm band around its peak (modelled as a flat band +-5 nm), each 5 nW at the tissue (03/12/2026).
Absorptions per cone (R*/s) = photon flux density x effective collecting area x relative sensitivity, with light spread
over the stimulated area 2.0 x 1.6 mm and 0.7 um^2 effective collecting area at the opsin peak (the 27 Nov assumptions;
absolute values uncertain ~3x, the RATIOS between cones / LEDs are what matter here).
scf: per repeat 8 LEDs in order 660 -> 365, each 2 s on then 2 s dark; 5 repeats (160 s).
Comparison: full-field white noise / grey = all 8 LEDs, 50% on average.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from polarspike.Opsins import Opsin_template, govardovskii

OUT = Path("/home/laura/Box/SUSSEX/Experiments/Zebrafish/Figures/rf_analysis/adaptation_protocol_checks")
LED = [660, 610, 560, 535, 500, 460, 413, 365]
LED_C = ["darkred", "red", "yellowgreen", "green", "darkcyan", "blue", "indigo", "#5b2c83"]
POWER_W = 5e-9
AREA_UM2 = 2000 * 1600
A_COLLECT = 0.7
H, C = 6.626e-34, 2.998e8
WAVE = np.arange(300, 700)
OT = Opsin_template()
PEAKS = np.array([570, 480, 415, 360])          # green (MWS) 480 nm (Laura 9 Dec; polarspike has 460)
TYPES = OT.opsins_types["Zebrafish"]
CONE_NAME = {"LWS": "red (LWS, 570)", "MWS": "green (MWS, 480)", "SWS2": "blue (SWS2, 415)", "SWS1": "UV (SWS1, 360)"}
CONE_C = {"LWS": "#d62728", "MWS": "#2ca02c", "SWS2": "#1f50c8", "SWS1": "#8e44ad"}
N_REP, ON_S, OFF_S = 5, 2.0, 2.0


def clean(ax):
    ax.spines[["top", "right"]].set_visible(False)


def catch_matrix():
    S = govardovskii(PEAKS, 4)                     # (400 wavelengths, 4 cones), peak-normalised
    S = S / S.max(0, keepdims=True)
    R = np.zeros((4, len(LED)))
    for j, l in enumerate(LED):
        band = (WAVE >= l - 5) & (WAVE <= l + 5)
        lam = WAVE[band] * 1e-9
        photons = POWER_W / band.sum() / (H * C / lam)          # photons/s per 1 nm bin, equal power across the band
        for i in range(4):
            R[i, j] = (photons * S[band, i]).sum() / AREA_UM2 * A_COLLECT
    return S, R


def main():
    S, R = catch_matrix()
    fig = plt.figure(figsize=(19, 12))

    # a spectra
    ax = fig.add_axes([0.05, 0.6, 0.27, 0.3])
    for i, t in enumerate(TYPES):
        ax.plot(WAVE, S[:, i], color=CONE_C[t], lw=2, label=CONE_NAME[t])
        ax.fill_between(WAVE, S[:, i], color=CONE_C[t], alpha=0.07)
    for l, c in zip(LED, LED_C):
        ax.axvspan(l - 5, l + 5, color=c, alpha=0.5, lw=0)
        ax.text(l, 1.04, str(l), ha="center", fontsize=7.5, color=c)
    ax.set_xlim(320, 700); ax.set_ylim(0, 1.12)
    ax.set_xlabel("wavelength (nm)"); ax.set_ylabel("relative sensitivity")
    ax.legend(frameon=False, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=4)
    ax.set_title("a  Zebrafish cone opsins (polarspike) and the 8 LEDs (10 nm bands)", loc="left", fontsize=10.5, pad=14)
    clean(ax)

    # b matrix
    ax = fig.add_axes([0.38, 0.6, 0.25, 0.3])
    Rn = R / R.max(1, keepdims=True)
    im = ax.imshow(np.log10(np.maximum(R, 1)), cmap="Greys", aspect="auto", vmin=0, vmax=np.log10(R.max()))
    for i in range(4):
        for j in range(len(LED)):
            ax.text(j, i, f"{R[i, j]:.0f}\n{100 * Rn[i, j]:.0f}%", ha="center", va="center", fontsize=7,
                    color="white" if R[i, j] > 10 ** (0.6 * np.log10(R.max())) else "black")
    ax.set_xticks(range(len(LED)), LED)
    for t, c in zip(ax.get_xticklabels(), LED_C):
        t.set_color(c)
    ax.set_yticks(range(4), [CONE_NAME[t].split(" (")[0] for t in TYPES])
    for t, ty in zip(ax.get_yticklabels(), TYPES):
        t.set_color(CONE_C[ty])
    ax.set_xlabel("LED (nm), 5 nW each")
    ax.set_title("b  Absorptions per cone per LED step (R*/cone/s;\n    % = of that cone's strongest LED)", loc="left",
                 fontsize=10.5)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02); cb.set_label("log10 R*/s", fontsize=8)

    # c time course over the scf
    t_rep = len(LED) * (ON_S + OFF_S)
    dt = 0.05
    t = np.arange(0, N_REP * t_rep, dt)
    step = ((t % t_rep) // (ON_S + OFF_S)).astype(int)
    on = (t % (ON_S + OFF_S)) < ON_S
    drive = np.where(on[None, :], R[:, step], 0.0)                   # (4, time)
    for i, ty in enumerate(TYPES):
        ax = fig.add_axes([0.05, 0.41 - i * 0.085, 0.58, 0.07])
        for j, c in enumerate(LED_C):
            for r in range(N_REP):
                ax.axvspan(r * t_rep + j * 4, r * t_rep + j * 4 + 2, color=c, alpha=0.1, lw=0)
        ax.fill_between(t, drive[i], step="pre", color=CONE_C[ty], alpha=0.85, lw=0)
        ax.set_xlim(0, N_REP * t_rep); ax.set_ylim(0, R.max() * 1.05)
        ax.text(1.005, 0.5, CONE_NAME[ty].split(" (")[0], transform=ax.transAxes, color=CONE_C[ty], fontsize=9,
                fontweight="bold", va="center")
        ax.tick_params(labelsize=7)
        if i < 3:
            ax.set_xticklabels([])
        else:
            ax.set_xlabel("time in the scf (s; 5 repeats of 32 s)")
        if i == 0:
            ax.set_title("c  Drive to each cone during the scf (R*/s; same scale for all cones)", loc="left", fontsize=10.5)
        ax.set_ylabel("R*/s", fontsize=7.5)
        clean(ax)

    # d cumulative
    ax = fig.add_axes([0.70, 0.6, 0.27, 0.3])
    cum = np.cumsum(drive, 1) * dt
    for i, ty in enumerate(TYPES):
        ax.plot(t, cum[i] / 1e3, color=CONE_C[ty], lw=2, label=CONE_NAME[ty].split(" (")[0])
    for r in range(1, N_REP):
        ax.axvline(r * t_rep, color="#dddddd", lw=0.8)
    ax.set_xlabel("time in the scf (s)"); ax.set_ylabel("cumulative absorptions (x1000 R* per cone)")
    ax.legend(frameon=False, fontsize=8.5)
    ax.set_title("d  Cumulative absorptions over the scf", loc="left", fontsize=10.5)
    clean(ax)

    # e mean rate: scf vs grey / white noise
    ax = fig.add_axes([0.70, 0.1, 0.27, 0.36])
    scf_mean = R.sum(1) * ON_S / t_rep
    grey = 0.5 * R.sum(1)
    x = np.arange(4)
    ax.bar(x - 0.2, scf_mean, 0.38, color=[CONE_C[ty] for ty in TYPES], label="scf (time-averaged)")
    ax.bar(x + 0.2, grey, 0.38, color=[CONE_C[ty] for ty in TYPES], alpha=0.35, hatch="//", edgecolor="white",
           label="grey / white noise mean (all LEDs, 50%)")
    for i in range(4):
        ax.text(x[i] - 0.2, scf_mean[i] * 1.02, f"{scf_mean[i]:.0f}", ha="center", fontsize=8)
        ax.text(x[i] + 0.2, grey[i] * 1.02, f"{grey[i]:.0f}", ha="center", fontsize=8)
        n_hit = int((R[i] > 0.1 * R[i].max()).sum())
        ax.text(x[i], -0.12 * grey.max(), f"{n_hit} LEDs > 10%", ha="center", fontsize=7.5, color=CONE_C[TYPES[i]])
    ax.set_xticks(x, [CONE_NAME[ty].split(" (")[0] for ty in TYPES])
    for tl, ty in zip(ax.get_xticklabels(), TYPES):
        tl.set_color(CONE_C[ty])
    ax.set_ylabel("mean absorptions (R*/cone/s)")
    ax.set_ylim(-0.17 * grey.max(), grey.max() * 1.15)
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    ax.set_title(f"e  Average drive: scf vs grey (grey ~{grey.mean() / scf_mean.mean():.0f}x brighter)", loc="left",
                 fontsize=10.5)
    clean(ax)

    fig.text(0.05, 0.01, "Model: Govardovskii templates (polarspike templates; zebrafish LWS 570 / MWS 480 / SWS2 415 / SWS1 360 nm), "
             "LEDs 5 nW each in 10 nm bands, light over 2.0 x 1.6 mm, 0.7 um^2 collecting area. Absolute R*/s uncertain "
             "~3x; ratios between cones and LEDs are the point. Rods (500 nm) not shown.", fontsize=8.5)
    fig.suptitle("Which cones the scf drives, when, and how much in total (03/12/2026 LED settings)", x=0.05, ha="left",
                 fontsize=13)
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "fig_scf_cone_catch.png", dpi=110)
    np.set_printoptions(suppress=True, precision=0)
    print("R*/s per cone (rows LWS MWS SWS2 SWS1) x LED", LED); print(R)
    print("scf mean", scf_mean.round(0), "grey", grey.round(0), "total per cone over scf", cum[:, -1].round(0))
    print("saved")


if __name__ == "__main__":
    main()
