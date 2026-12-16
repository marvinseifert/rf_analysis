"""
Timing of the two 'second ON' responses (16 Dec 2026, Laura):
  (a) the sharp second peak at the START of a recording (all cells, not surround-linked);
  (b) the broad late ON AFTER noise that is larger in strong-STA-surround cells.
WT recordings with both: 03/12 (after 32 px white noise, 92-95 min), 22/07 P01 (after 32 px noise, 361-363 min),
15/01 (after 12 px noise, 409-412 min). Cells / measures as in fig_surround_split_all_presentations.py (OFF-centre RFs,
QI > 20, SNR >= 20; csteps increments +50..+90 %, scf light on at 460 / 500 / 535 nm; rate change vs before).
Columns: 1 start, strongest vs weakest STA-surround third; 2 after noise, same; 3 overlay of (a) the start mean of all
cells and (b) after-noise strongest - weakest third, with peak times (dots) and the half-maximum span (bars).
Output: Box .../second_on_peak_survey/second_peak_timing.png
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from polarspike import Overview  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fig_surround_split_all_presentations import OUT, RECS, psths, rf_cells  # noqa: E402

PICK = {"03/12": {"csteps": (1, 8), "scf": (0, 7)},
        "22/07": {"csteps": (1, 15), "scf": (0, 16)},
        "15/01": {"csteps": (1, 14), "scf": (0, 13)}}
CA, CB, CW = "#1f4e9c", "#c44e1a", "#888888"


def peak_span(t, y, lo, hi, local=True):
    """time of the max in lo..hi (a real local peak), and the span where y > half that max (contiguous)."""
    w = np.flatnonzero((t >= lo) & (t <= hi))
    i = w[np.argmax(y[w])]
    h = y[i] / 2
    a = i
    while a > 0 and y[a - 1] > h:
        a -= 1
    b = i
    while b < len(y) - 1 and y[b + 1] > h:
        b += 1
    return t[i], y[i], t[a], t[b]


def main():
    keys = [(r, k) for r in PICK for k in ("csteps", "scf")]
    fig, ax = plt.subplots(len(keys), 3, figsize=(17, 2.9 * len(keys) + 1), sharex=True)
    summary = []
    for ri, (rec, kind) in enumerate(keys):
        key, root, fs = RECS[rec]
        sur = rf_cells(rec)
        st = Overview.Recording.load(root / "overview").stimulus_df.sort_values("begin_fr").reset_index(drop=True)
        t0 = st.begin_fr.min()
        cells = sorted(sur)
        s = np.array([sur[c] for c in cells])
        lo, hi = np.percentile(s, [100 / 3, 200 / 3])
        strong = [c for c in cells if sur[c] >= hi]
        weak = [c for c in cells if sur[c] <= lo]
        curves = {}
        for col, stim in enumerate(PICK[rec][kind]):
            row = st[st.stimulus_index == stim].iloc[0]
            P, t = psths(root, fs, st, row, cells, kind)
            mins = (row.begin_fr - t0) / fs / 60
            ps, pw = np.mean([P[c] for c in strong], 0), np.mean([P[c] for c in weak], 0)
            curves[col] = (np.mean([P[c] for c in cells], 0), ps, pw)
            a = ax[ri, col]
            a.plot(t, ps, color=CB if col else CA, lw=1.6, label="strongest surround third")
            a.plot(t, pw, color=CW, lw=1.3, label="weakest surround third")
            a.axhline(0, color="k", lw=0.4)
            a.set_title(f"{rec} {kind}, {'START' if col == 0 else 'AFTER NOISE'} ({mins:.0f} min)", loc="left", fontsize=10)
            if ri == 0:
                a.legend(fontsize=8, frameon=False)
        # overlay
        a = ax[ri, 2]
        start_all = curves[0][0]
        diff = curves[1][1] - curves[1][2]
        ya = peak_span(t, start_all, 170, 450)
        yb = peak_span(t, diff, 150, 500)
        sa, sb = start_all / max(ya[1], 1e-9), diff / max(yb[1], 1e-9)
        a.plot(t, sa, color=CA, lw=1.8, label="(a) start, all cells")
        a.plot(t, sb, color=CB, lw=1.8, label="(b) after noise, strong - weak")
        for (tp, _, t1, t2), c, yy in ((ya, CA, 1.12), (yb, CB, 1.22)):
            a.plot([t1, t2], [yy, yy], color=c, lw=3)
            a.plot(tp, 1.0, "o", color=c, ms=6)
            a.text(t2 + 10, yy, f"peak {tp:.0f} ms, half-max {t1:.0f}-{t2:.0f} ms", color=c, fontsize=8, va="center")
        a.axhline(0, color="k", lw=0.4)
        a.set_ylim(-0.6, 1.35)
        a.set_title("overlay, each scaled to its own second-peak height", loc="left", fontsize=10)
        if ri == 0:
            a.legend(fontsize=8, frameon=False, loc="upper right", bbox_to_anchor=(1, 0.85))
        summary.append((rec, kind, ya, yb))
        print(f"{rec} {kind}: (a) start peak {ya[0]:.0f} ms ({ya[1]:.1f} Hz) half-max {ya[2]:.0f}-{ya[3]:.0f} | "
              f"(b) after noise strong-weak peak {yb[0]:.0f} ms ({yb[1]:.1f} Hz) half-max {yb[2]:.0f}-{yb[3]:.0f}")
        for a in ax[ri]:
            a.axvspan(150, 350, color="#f2f2f2", zorder=0)
            a.set_xlim(-100, 600)
        ax[ri, 0].set_ylabel("rate change (Hz)")
    for a in ax[-1]:
        a.set_xlabel("time after light increase (ms)")
    fig.suptitle("Timing of the two late ON responses. (a) sharp second peak at the start of the recording (blue); "
                 "(b) broad late ON after noise, larger in strong-STA-surround cells (orange = strong - weak third).\n"
                 "OFF-centre RFs, QI > 20. csteps: increments +50..+90 %; scf: light on at 460/500/535 nm. "
                 "Grey band = 150-350 ms window used for 'late ON' in the surround split.", fontsize=10, x=0.01, ha="left")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(OUT / "second_peak_timing.png", dpi=90)
    print("saved", OUT / "second_peak_timing.png")


if __name__ == "__main__":
    main()
