"""
Figure F21 (10 Dec 2026, Laura): chirp ON and OFF tuning curves for the three chirp presentations (6.5 / 97.7 / 234.7
min, stims 2 / 9 / 18 - matching scf 0 / 92 / 230 and csteps 0 / 95 / 232 in F9).
Chirp (this protocol): 3 s grey, then a full-field, full-contrast sine sweeping 1 -> 30 Hz exponentially over 30 s
(stimulus phase = 2 pi (F0/beta) (exp(beta tau) - 1); luminance ~ sin(phase): bright half = sin > 0). 3 repeats; the
sine starts 3.01 s after trigger 0 of each repeat (as build_02_categories.chirp_polarity).
Cells: following the chirp in ALL three presentations: firing phase-locked to the sine in its first 10 s (1 -> ~3 Hz),
Rayleigh p < 0.01 (best delay 0-300 ms).
Per cell x presentation: response delay d = the 0-300 ms shift that maximises phase locking in the first 10 s. The sweep
is cut into 15 pieces of 2 s (as extract_chirp_features.py); per piece, spikes are shifted back by d and assigned to the
bright (sin > 0) or dark (sin < 0) half of the stimulus cycle:
  ON  = firing rate in the bright halves - baseline,  OFF = firing rate in the dark halves - baseline
  baseline = firing in the last 2 s of the 3 s grey before the sine (mean of the repeats).
a population chirp PSTH per presentation (mean of cells, 3 repeats, 100 ms bins), frequency on top
b ON and c OFF tuning vs chirp frequency (mean +- sem over cells), one line per presentation
d ON - OFF vs frequency
Note: bright / dark rates are divided by the actual bright / dark time of each piece (1-2 cycles per piece at
1-2 Hz). Above ~10 Hz half a cycle is < 50 ms, so the ON / OFF split depends strongly on d (rough there).
Output: results/F_white_vs_colour_prediction/fig_F21_chirp_tuning.png (+ Box)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from polarspike import Overview

from config import BLOCK_C, FS, INK, OFF_C, ON_C, ROOT, clean, save

CHIRP = {2: "6.5 min", 9: "97.7 min", 18: "234.7 min"}
CC = {2: BLOCK_C[0], 9: BLOCK_C[1], 18: BLOCK_C[2]}     # same block colours as scf / csteps (F9)
F0, F1, DUR = 1.0, 30.0, 30.0
BETA = np.log(F1 / F0) / DUR
EDGES_T = np.linspace(0, DUR, 16)
PIECE_F = np.sqrt((F0 * np.exp(BETA * EDGES_T[:-1])) * (F0 * np.exp(BETA * EDGES_T[1:])))
DELAYS = np.arange(0, 0.31, 0.01)
SINE_T0 = 3.01
_tt = np.linspace(0, DUR, 300001)
BRIGHT_FRAC = np.array([np.mean(np.sin(2 * np.pi * (F0 / BETA) * (np.exp(BETA * _tt[(_tt >= a) & (_tt < b)]) - 1)) > 0)
                        for a, b in zip(EDGES_T[:-1], EDGES_T[1:])])      # fraction of each piece that is bright


def phase(tau):
    return 2 * np.pi * (F0 / BETA) * (np.exp(BETA * tau) - 1)


def main():
    st = Overview.Recording.load(ROOT / "overview").stimulus_df
    starts = {}
    for s in CHIRP:
        r = st.query(f"stimulus_index=={s}").iloc[0]
        starts[s] = (r.begin_fr + np.asarray(r.trigger_fr_relative))[::2][:int(r.nr_repeats)]
    spikes = {}
    for s, t0 in starts.items():
        sp = pq.read_table(ROOT / "alldata.parquet", columns=["cell_index", "times"],
                           filters=[("times", ">=", int(t0[0])), ("times", "<", int(t0[-1] + 34 * FS))]).to_pandas()
        for c, g in sp.groupby("cell_index"):
            spikes[(int(c), s)] = [(g.times.values - a) / FS for a in t0]           # s from each repeat's trigger
    cells = sorted({c for c, _ in spikes})
    rows, ps = [], {}
    edges = np.arange(0, 33.05, 0.1)
    for c in cells:
        ok, rec = True, {}
        for s in CHIRP:
            reps = spikes.get((c, s))
            if reps is None:
                ok = False; break
            tau = np.concatenate([x - SINE_T0 for x in reps])
            low = tau[(tau >= 0) & (tau < 10)]
            if len(low) < 10:
                ok = False; break
            # best delay: maximum phase locking in the first 10 s
            v = [np.abs(np.mean(np.exp(1j * phase(np.clip(low - d, 0, None))))) for d in DELAYS]
            k = int(np.argmax(v)); R = v[k]
            if np.exp(-len(low) * R ** 2) >= 0.01:
                ok = False; break
            d = DELAYS[k]
            base = np.mean([((x >= 1) & (x < 3)).sum() / 2.0 for x in reps])
            on, off = [], []
            for (a, b), fb in zip(zip(EDGES_T[:-1], EDGES_T[1:]), BRIGHT_FRAC):
                t = tau - d
                t = t[(t >= a) & (t < b)]
                bright = np.sin(phase(t)) > 0
                n_rep = len(reps)
                # divide by the ACTUAL bright / dark time in the piece (at 1-2 Hz a 2 s piece holds only 1-2 cycles)
                on.append(bright.sum() / (n_rep * (b - a) * fb) - base)
                off.append((~bright).sum() / (n_rep * (b - a) * (1 - fb)) - base)
            rec[s] = dict(on=np.array(on), off=np.array(off), d=d, R=R, base=base,
                          psth=np.mean([np.histogram(x, edges)[0] for x in reps], 0) / 0.1)
        if ok:
            ps[c] = rec
    n = len(ps)
    print(f"{n} cells follow the chirp in all three presentations; delays (median ms):",
          {CHIRP[s]: round(1000 * np.median([ps[c][s]['d'] for c in ps])) for s in CHIRP})

    fig = plt.figure(figsize=(17, 9))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.15], hspace=0.42, wspace=0.28, left=0.06, right=0.98, top=0.88,
                          bottom=0.08)
    a = fig.add_subplot(gs[0, :])
    t = edges[:-1] + 0.05
    for k, s in enumerate(CHIRP):                       # stacked: each presentation 25 Hz above the previous
        m = np.mean([ps[c][s]["psth"] for c in ps], 0)
        a.plot(t, m + 25 * k, color=CC[s], lw=0.9)
        a.text(0.3, np.mean(m[:20]) + 25 * k + 6, CHIRP[s], color=CC[s], fontsize=9, fontweight="bold")
    a.axvline(SINE_T0, color="#999999", lw=0.6)
    for k, f in enumerate([1, 2, 5, 10, 20, 30]):
        tt = SINE_T0 + np.log(f / F0) / BETA
        a.axvline(tt, color="#eeeeee", lw=0.6, zorder=0)
        a.text(tt, 1.01, f"{f} Hz", transform=a.get_xaxis_transform(), ha="center", fontsize=8, color="#777777")
    a.set_xlim(0, 33); a.set_xlabel("time from chirp trigger (s; 0-3 s grey, then 1 -> 30 Hz sine)")
    a.set_ylabel("population rate (Hz)\n(stacked, +25 Hz each)")
    a.set_title(f"a  Population chirp response (mean of {n} cells, 3 repeats)", loc="left", fontsize=11, pad=16)
    clean(a)
    for j, (key, title, col) in enumerate((("on", "b  ON: firing in the BRIGHT half of the cycle - baseline", ON_C),
                                           ("off", "c  OFF: firing in the DARK half of the cycle - baseline", OFF_C),
                                           (None, "d  ON - OFF", INK))):
        a = fig.add_subplot(gs[1, j])
        for s in CHIRP:
            M = np.array([(ps[c][s]["on"] - ps[c][s]["off"]) if key is None else ps[c][s][key] for c in ps])
            m, se = M.mean(0), M.std(0, ddof=1) / np.sqrt(len(M))
            a.plot(PIECE_F, m, "-o", color=CC[s], ms=3.5, lw=1.5, label=CHIRP[s])
            a.fill_between(PIECE_F, m - se, m + se, color=CC[s], alpha=0.15, lw=0)
        a.axhline(0, color="#999999", lw=0.6)
        a.axvspan(10, 31, color="#f3f3f3", zorder=0)
        a.set_xscale("log"); a.set_xticks([1, 2, 5, 10, 20, 30], ["1", "2", "5", "10", "20", "30"])
        a.set_xlabel("chirp frequency (Hz)"); a.set_ylabel("Hz" if j == 0 else "")
        a.set_title(title, loc="left", fontsize=10.5, color=col if key else INK)
        if j == 0:
            a.legend(frameon=False, fontsize=9)
        if j == 2:
            a.text(0.98, 0.04, "grey: > 10 Hz, ON / OFF split\ndepends on the delay (rough)", transform=a.transAxes,
                   ha="right", fontsize=7.5, color="#777777")
        clean(a)
    fig.suptitle(f"F21  03/12/2026 chirp ON and OFF tuning, three presentations (same {n} cells, following the chirp in "
                 "all three; firing shifted by each cell's response delay; baseline = grey before the sine)",
                 x=0.01, ha="left", fontsize=12)
    save(fig, "fig_F21_chirp_tuning", "F_white_vs_colour_prediction")
    D = pd.DataFrame([dict(cell=c, pres=CHIRP[s], f=f, on=ps[c][s]["on"][k], off=ps[c][s]["off"][k])
                      for c in ps for s in CHIRP for k, f in enumerate(PIECE_F)])
    print(D.groupby(["pres"]).apply(lambda g: g[g.f < 3][["on", "off"]].mean()).round(1).to_string())


if __name__ == "__main__":
    main()
