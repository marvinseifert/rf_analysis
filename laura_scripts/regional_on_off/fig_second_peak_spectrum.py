"""
Is the second (slow) ON peak rod-driven? Spectral test (16 Dec 2026, Laura).

scf (light on from dark, 8 LEDs, 2 s each) presentations where the survey (survey_second_on_peak.py) found a clear second
ON peak: first presentation of 03/12, 22/07 P01, 29/01, 05/03, and 21/04 at 217 min; controls without a peak:
03/12 406 min, 29/01 429 min.
Cells: all cells firing >= 0.5 Hz in the presentation (as in the survey). Population-mean PSTH per LED (10 ms bins,
10 ms smoothing, minus the 500 ms before light on).
Windows (fixed per presentation, from the mean over 460 / 500 / 535 nm so noise maxima do not bias weak LEDs):
  fast   = +-20 ms around the fast ON peak (20-120 ms);
  second = +-40 ms around the second peak (local peak 170-450 ms after the dip), minus the dip (+-20 ms around the
           minimum between the two) -> 'second peak above the dip';
95 % intervals: bootstrap over cells (500).
Spectra are compared with the expected photoreceptor catch for each LED (polarspike Govardovskii A1 templates; LWS 570,
MWS 480, SWS2 415, SWS1 360, ROD 501 nm; LEDs 10 nm bands, equal power - measured 5 nW each on 03/12; other days not
measured, so treat absolute LED ratios there with care). The ratio second / fast removes LED intensity and the shared
saturation: if the second peak has its own photoreceptor (rods), the ratio should peak near 500 nm.
Output: Box Figures/rf_analysis/regional_on_off/second_on_peak_survey/second_peak_spectrum.png + .csv
Run: python fig_second_peak_spectrum.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
from polarspike import Overview  # noqa: E402
from polarspike.Opsins import govardovskii  # noqa: E402
from scipy.ndimage import gaussian_filter1d  # noqa: E402

NAS = Path("/mnt/mea_nas/Laura")
OUT = Path("/home/laura/Box/SUSSEX/Experiments/Zebrafish/Figures/rf_analysis/regional_on_off/second_on_peak_survey")
WL = [660, 610, 560, 535, 500, 460, 413, 365]
LED_C = ["darkred", "red", "yellowgreen", "green", "darkcyan", "blue", "indigo", "#5b2c83"]
REF = [3, 4, 5]                                  # 535 / 500 / 460: where the survey saw the peak
# (label, recording folder, phase, scf stimulus index, has peak)
PRES = [("03/12 0 min", "03_12_2026", "Phase_00", 0, True),
        ("22/07 0 min", "22_07_2026", "Phase_01", 0, True),
        ("29/01 0 min", "29_01_2026", "Phase_00", 0, True),
        ("05/03 0 min", "05_03_2026", "Phase_00", 0, True),
        ("21/04 217 min", "21_04_2026", "Phase_00", 9, True),
        ("03/12 406 min (no peak)", "03_12_2026", "Phase_00", 26, False),
        ("29/01 429 min (no peak)", "29_01_2026", "Phase_00", 13, False)]
PR = {"red LWS 570": (570, "#d62728"), "green MWS 480": (480, "#2ca02c"), "blue SWS2 415": (415, "#1f50c8"),
      "UV SWS1 360": (360, "#8e44ad"), "ROD 501": (501, "black")}
BIN, BASE = 0.01, 0.5
rng = np.random.default_rng(0)


def catch():
    """relative catch (each photoreceptor's max over LEDs = 1) for equal-power 10 nm LEDs."""
    wave = np.arange(300, 700)
    S = govardovskii(np.array([p for p, _ in PR.values()]), len(PR))
    S = S / S.max(0, keepdims=True)
    R = np.zeros((len(PR), len(WL)))
    for j, l in enumerate(WL):
        band = (wave >= l - 5) & (wave <= l + 5)
        photons = 1 / (6.626e-34 * 2.998e8 / (wave[band] * 1e-9))
        R[:, j] = (photons[:, None] * S[band]).sum(0)
    return R / R.max(1, keepdims=True)


def psths(rec, phase, stim):
    root = NAS / f"zebrafish_{rec}" / phase
    r_ = Overview.Recording.load(root / "overview")
    fs = int(r_.sampling_freq)
    st = r_.stimulus_df
    r = st.query(f"stimulus_index=={stim}").iloc[0]
    starts = (r.begin_fr + np.asarray(r.trigger_fr_relative))[::8][:int(r.nr_repeats)]
    sp = pq.read_table(root / "alldata.parquet", filters=[("times", ">=", int(starts[0]) - 2 * fs),
                                                         ("times", "<", int(starts[-1] + 33 * fs))]).to_pandas()
    edges = np.arange(-BASE, 0.8 + BIN / 2, BIN)
    t = (edges[:-1] + BIN / 2) * 1000
    dur = len(starts) * 33
    P = []
    for _, g in sp.groupby("cell_index"):
        x = g.times.values
        if ((x >= starts[0]) & (x < starts[-1] + 33 * fs)).sum() / dur < 0.5:
            continue
        per_led = []
        for j in range(8):
            H = np.array([np.histogram((x - s) / fs - 4 * j, edges)[0] for s in starts], float).mean(0) / BIN
            m = gaussian_filter1d(H, 1)
            per_led.append(m - m[t < 0].mean())
        P.append(per_led)
    return np.array(P), t                      # cells x LED x time


def windows(m, t):
    f = (t >= 20) & (t <= 120)
    i_f = np.flatnonzero(f)[np.argmax(m[f])]
    s = (t >= 170) & (t <= 450)
    i_s = np.flatnonzero(s)[np.argmax(m[s])]
    i_d = i_f + np.argmin(m[i_f:i_s + 1])
    return t[i_f], t[i_d], t[i_s]


def measure(P, t, tf, td, ts):
    w = lambda c, h: (t >= c - h) & (t <= c + h)  # noqa: E731
    fast = P[..., w(tf, 20)].mean(-1)
    second = P[..., w(ts, 40)].mean(-1) - P[..., w(td, 20)].mean(-1)
    return fast, second                           # (..., LED)


def main():
    R = catch()
    rows, cur = [], {}
    for lab, rec, ph, stim, peak in PRES:
        P, t = psths(rec, ph, stim)
        tf, td, ts = windows(P[:, REF].mean((0, 1)), t)
        f, s = measure(P.mean(0), t, tf, td, ts)
        boot = [measure(P[rng.integers(0, len(P), len(P))].mean(0), t, tf, td, ts) for _ in range(500)]
        bf = np.array([b[0] for b in boot]); bs = np.array([b[1] for b in boot])
        br = bs / np.where(np.abs(bf) > 0.5, bf, np.nan)
        cur[lab] = dict(P=P.mean(0), t=t, tf=tf, td=td, ts=ts, f=f, s=s, flo=np.nanpercentile(bf, 2.5, 0),
                        fhi=np.nanpercentile(bf, 97.5, 0), slo=np.nanpercentile(bs, 2.5, 0), shi=np.nanpercentile(bs, 97.5, 0),
                        rlo=np.nanpercentile(br, 2.5, 0), rhi=np.nanpercentile(br, 97.5, 0), peak=peak, n=len(P))
        cs = {k: np.corrcoef(R[i], s)[0, 1] for i, k in enumerate(PR)}
        cf = {k: np.corrcoef(R[i], f)[0, 1] for i, k in enumerate(PR)}
        for j, l in enumerate(WL):
            rows.append(dict(presentation=lab, led=l, n_cells=len(P), fast_Hz=f[j], second_Hz=s[j],
                             second_lo=cur[lab]["slo"][j], second_hi=cur[lab]["shi"][j], ratio=s[j] / f[j] if f[j] > 0.5 else np.nan,
                             t_fast=tf, t_dip=td, t_second=ts))
        print(lab, f"n {len(P)}  t fast {tf:.0f} dip {td:.0f} second {ts:.0f} ms")
        print("   r(second spectrum, catch):", {k: round(v, 2) for k, v in cs.items()})
        print("   r(fast spectrum, catch):  ", {k: round(v, 2) for k, v in cf.items()})
        print("   second/fast:", np.round(s / np.where(f > 0.5, f, np.nan), 2))
    pd.DataFrame(rows).round(3).to_csv(OUT / "second_peak_spectrum.csv", index=False)

    n = len(PRES)
    fig, ax = plt.subplots(n, 4, figsize=(20, 3.0 * n + 1), gridspec_kw=dict(width_ratios=[1.4, 1, 1, 1]))
    x = np.arange(8)
    for i, (lab, *_rest) in enumerate(PRES):
        c = cur[lab]
        a = ax[i, 0]
        for j in range(8):
            a.plot(c["t"], c["P"][j], color=LED_C[j], lw=1.1, label=str(WL[j]))
        a.axvspan(c["ts"] - 40, c["ts"] + 40, color="#eeeeee", zorder=0)
        a.axvline(c["tf"], color="k", lw=0.4, ls=":"); a.axvline(c["td"], color="k", lw=0.4, ls=":")
        a.axhline(0, color="k", lw=0.4); a.set_xlim(-100, 700)
        a.set_ylabel(f"{lab}\n(n {c['n']})\nHz", fontsize=9)
        if i == 0:
            a.legend(fontsize=7, ncol=4, frameon=False, title="LED nm", title_fontsize=7)
            a.set_title("A  mean PSTH per LED (light on at 0)", loc="left")
        a = ax[i, 1]
        a.bar(x - 0.2, c["f"], 0.4, color="#999999", label="fast ON")
        a.bar(x + 0.2, c["s"], 0.4, color=LED_C, label="second peak above dip")
        a.errorbar(x + 0.2, c["s"], [c["s"] - c["slo"], c["shi"] - c["s"]], fmt="none", ecolor="k", lw=0.8)
        a.set_xticks(x, WL, fontsize=7); a.axhline(0, color="k", lw=0.4)
        if i == 0:
            a.legend(fontsize=7, frameon=False); a.set_title("B  amplitude (Hz)", loc="left")
        a = ax[i, 2]
        for k, (pk, col) in PR.items():
            ki = list(PR).index(k)
            a.plot(x, R[ki], color=col, lw=2.2 if k.startswith("ROD") else 1.0, ls="--" if k.startswith("ROD") else "-",
                   label=k if i == 0 else None, alpha=0.8)
        norm = lambda v: v / np.nanmax(v)  # noqa: E731
        a.plot(x, norm(c["f"]), "o-", color="#999999", lw=2, ms=4)
        a.plot(x, norm(c["s"]), "o-", color="#c44e1a", lw=2.5, ms=5)
        a.set_xticks(x, WL, fontsize=7); a.set_ylim(-0.3, 1.1); a.axhline(0, color="k", lw=0.4)
        if i == 0:
            a.legend(fontsize=6.5, frameon=False, loc="lower left")
            a.set_title("C  normalised: fast (grey), second (orange)\nvs photoreceptor catch (equal-power LEDs)", loc="left", fontsize=9)
        a = ax[i, 3]
        r = c["s"] / np.where(c["f"] > 0.5, c["f"], np.nan)
        a.plot(x, r, "o-", color="#c44e1a", lw=2)
        a.fill_between(x, c["rlo"], c["rhi"], color="#c44e1a", alpha=0.15)
        a.axvline(WL.index(500), color="k", lw=0.6, ls="--")
        a.set_xticks(x, WL, fontsize=7); a.axhline(0, color="k", lw=0.4)
        a.set_ylim(-0.3, 1.2)
        if i == 0:
            a.set_title("D  second / fast ON (LED intensity cancels)\nrods -> should peak near 500 nm (dashed)",
                        loc="left", fontsize=9)
    fig.suptitle("Second (slow) ON peak: spectral test. scf light on from dark, all cells >= 0.5 Hz; second peak measured "
                 "as the rise above the dip (grey band in A = window). Bars: 95 % bootstrap over cells. "
                 "LED order assumed 660 -> 365 nm.", fontsize=10, x=0.01, ha="left")
    fig.tight_layout(rect=[0, 0, 1, 0.98])
    fig.savefig(OUT / "second_peak_spectrum.png", dpi=90)
    print("saved", OUT / "second_peak_spectrum.png")


if __name__ == "__main__":
    main()
