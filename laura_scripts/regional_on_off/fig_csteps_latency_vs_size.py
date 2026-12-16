"""
csteps latency vs step size (16 Dec 2026, Laura): is the EARLY decrement peak (at the P1 latency, ~35-45 ms) a separate
component from the OFF response (~80-90 ms), or just the first spikes of the OFF response?

csteps levels follow each other without grey: CON = +100, -100, +90, -90 ... +10, -10 (2 s each), so jumps are
  decrements -200, -180 ... -20 % (odd steps) and increments +190, +170 ... +30 % (even steps 2-18; step 0 = +110 % from
  the previous repeat's last level, left out).
Per step: population PSTH of OFF-centre RF cells (QI > 20, SNR >= 20), 5 ms bins, 5 ms smoothing, minus the 100 ms
before the step. Peaks: early = max at 15-60 ms; OFF (decrements) = max at 60-160 ms; increments: P1 = max at 15-80 ms.
95 % intervals of peak times and heights: bootstrap over cells (300).
Predictions: two components -> the early decrement peak keeps a ~fixed latency (like P1 to increments) while the OFF peak
gets later and smaller for smaller jumps (contrast-dependent), and the two can be present / absent independently;
one OFF response -> early and OFF peaks shift together and the early peak vanishes with the OFF response.
Presentations: 03/12 start (4 min), after white noise (95 min), after colour noise (232 min); 22/07 start (4 min) and
after noise (361 min); 29/01 start (all cells >= 0.5 Hz, no RF analysis).
Output: Box .../second_on_peak_survey/csteps_latency_vs_size.png + .csv
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from polarspike import Overview  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fig_p1_change_detector as P  # noqa: E402
from fig_on_off_peaks_overview import firing_cells  # noqa: E402
from fig_surround_split_all_presentations import OUT, RECS, rf_cells  # noqa: E402

PRES = [("03/12", "start", 1), ("03/12", "after white noise", 8), ("03/12", "after colour noise", 17),
        ("22/07", "start", 1), ("22/07", "after noise", 15), ("29/01", "start", None)]
DEC = list(range(1, 20, 2))
INC = list(range(2, 20, 2))
rng = np.random.default_rng(0)


def peak(m, t, lo, hi):
    w = (t >= lo) & (t <= hi)
    i = np.flatnonzero(w)[np.argmax(m[w])]
    return t[i], m[i]


def main():
    rows, curves = [], {}
    for rec, when, stim in PRES:
        if rec == "29/01":
            root = Path("/mnt/mea_nas/Laura/zebrafish_29_01_2026/Phase_00")
            ov = Overview.Recording.load(root / "overview"); fs = int(ov.sampling_freq); st = ov.stimulus_df
            row = st[st.stimulus_name == "csteps"].sort_values("begin_fr").iloc[0]
            cells = firing_cells(root, fs, row, 10, 41)
            who = "all cells"
        else:
            key, root, fs = RECS[rec]
            st = Overview.Recording.load(root / "overview").stimulus_df
            row = st[st.stimulus_index == stim].iloc[0]
            cells = sorted(rf_cells(rec))
            who = "OFF-centre RFs"
        C, t = P.csteps(root, fs, row, cells)            # cells x 20 x time
        curves[(rec, when)] = (C.mean(0), t, len(cells), who)
        boot_idx = [rng.integers(0, len(cells), len(cells)) for _ in range(300)]
        for s in DEC + INC:
            m = C[:, s].mean(0)
            jump = P.CON[s] - P.CON[s - 1]
            if s in DEC:
                wins = {"early": (15, 60), "OFF": (60, 160)}
            else:
                wins = {"P1": (15, 80)}
            for nm, (lo, hi) in wins.items():
                tp, hp = peak(m, t, lo, hi)
                bt = np.array([peak(C[b, s].mean(0), t, lo, hi) for b in boot_idx])
                d = dict(recording=rec, when=when, cells=who, n=len(cells), step=s, jump=jump, component=nm, t_peak=tp,
                         t_lo=np.percentile(bt[:, 0], 2.5), t_hi=np.percentile(bt[:, 0], 97.5), height=hp,
                         h_lo=np.percentile(bt[:, 1], 2.5), h_hi=np.percentile(bt[:, 1], 97.5))
                # is the early decrement peak a real local peak (a dip >= 15 % before the OFF peak)?
                if nm == "early":
                    tl, hl = peak(m, t, 60, 160)
                    seg = (t > tp) & (t < tl)
                    d["dip_ratio"] = float(m[seg].min() / hp) if seg.any() and hp > 0 else np.nan
                rows.append(d)
        print(rec, when, "done", flush=True)
    D = pd.DataFrame(rows)
    D.round(3).to_csv(OUT / "csteps_latency_vs_size.csv", index=False)
    for (rec, when), g in D.groupby(["recording", "when"], sort=False):
        print(f"\n{rec} {when}")
        for comp in ("P1", "early", "OFF"):
            x = g[g.component == comp].sort_values("jump", key=abs, ascending=False)
            print(f"  {comp:5s} " + "  ".join(f"{abs(j):3d}%:{tp:3.0f}ms/{h:3.0f}Hz" + (f"(dip {dr:.2f})" if comp == "early" else "")
                                              for j, tp, h, dr in zip(x.jump, x.t_peak, x.height, x.get("dip_ratio", x.jump * np.nan))))

    n = len(PRES)
    fig, ax = plt.subplots(3, n, figsize=(4.4 * n, 13))
    cm_d, cm_i = plt.get_cmap("Blues"), plt.get_cmap("Oranges")
    for k, (rec, when, _) in enumerate(PRES):
        M, t, nc, who = curves[(rec, when)]
        g = D[(D.recording == rec) & (D.when == when)]
        a = ax[0, k]
        for s in DEC:
            j = abs(P.CON[s] - P.CON[s - 1])
            a.plot(t, M[s], color=cm_d(0.25 + 0.75 * j / 200), lw=1.1)
        a.axvspan(15, 60, color="#eeeeee", zorder=0)
        a.axhline(0, color="k", lw=0.4); a.set_xlim(-30, 250); a.set_xlabel("ms after decrement")
        a.set_title(f"{rec} {when}\nDECREMENTS (darker = bigger jump), n {nc} {who}\ngrey = early window 15-60 ms", loc="left", fontsize=9)
        if k == 0:
            a.set_ylabel("rate change (Hz)")
        a = ax[1, k]
        for comp, col, mk in (("P1", "#c44e1a", "o"), ("early", "#1f4e9c", "s"), ("OFF", "#6baed6", "D")):
            x = g[g.component == comp]
            ok = x.height > 5
            a.errorbar(x.jump.abs()[ok], x.t_peak[ok], [x.t_peak[ok] - x.t_lo[ok], x.t_hi[ok] - x.t_peak[ok]], fmt=mk + "-",
                       color=col, ms=5, lw=1.4, capsize=2,
                       label={"P1": "increments: P1", "early": "decrements: early peak", "OFF": "decrements: OFF peak"}[comp])
        a.set_ylim(15, 165); a.set_xlabel("|jump| (% contrast)"); a.invert_xaxis()
        a.set_title("peak LATENCY vs step size (95 % bootstrap; peaks > 5 Hz)", loc="left", fontsize=9)
        if k == 0:
            a.set_ylabel("peak time (ms)"); a.legend(fontsize=7.5, frameon=False)
        a = ax[2, k]
        for comp, col, mk in (("P1", "#c44e1a", "o"), ("early", "#1f4e9c", "s"), ("OFF", "#6baed6", "D")):
            x = g[g.component == comp]
            a.errorbar(x.jump.abs(), x.height, [x.height - x.h_lo, x.h_hi - x.height], fmt=mk + "-", color=col, ms=5, lw=1.4, capsize=2)
        e = g[g.component == "early"]
        for _, r in e.iterrows():
            if np.isfinite(r.dip_ratio) and r.dip_ratio < 0.85:
                a.text(abs(r.jump), r.height + 3, "dip", fontsize=6.5, ha="center", color="#1f4e9c")
        a.axhline(0, color="k", lw=0.4); a.set_xlabel("|jump| (% contrast)"); a.invert_xaxis()
        a.set_title("peak HEIGHT vs step size ('dip' = early decrement peak is\nseparated from the OFF peak by a >= 15 % dip)", loc="left", fontsize=9)
        if k == 0:
            a.set_ylabel("Hz")
    fig.suptitle("csteps: is the early decrement peak separate from the OFF response? Latency and height of P1 (increments), the early "
                 "decrement peak and the OFF peak at every step size.", fontsize=11, x=0.01, ha="left")
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(OUT / "csteps_latency_vs_size.png", dpi=80)
    print("saved")


if __name__ == "__main__":
    main()
