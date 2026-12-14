"""
03/12/2026 summary (11 Dec 2026, Laura): ON vs OFF in the RF, and what the colour channels add.

Data: the ring cache of fig_ring_structure_03_12.py (16 um blocks of the raw pooled kernels, z-scored, centred on the
white pipeline centre; RF = pipeline QI > 10). Only OFF-centre RFs (sign of the 0-48 um time course at its largest
|value| in -300..-30 ms): white 106, 610 38, 500 92, 420 84, 365 49.
Per RF, in 16 um annuli (annulus averages, not disks), window -300..-30 ms:
  ON / OFF amplitude per annulus = largest positive / negative value.
  half-peak radius = outer edge of the farthest annulus still >= half of that lobe's largest amplitude.
  ON peak location  = centre of the annulus with the largest ON amplitude.
  peak times        = OFF in 0-48 um, ON in 0-48 um (only if ON > 4 x the SD of the same course at -800..-530 ms),
                      ON in 112-240 um (same rule).
  disk sum          = STA summed over all blocks within radius R (linear prediction for a spot of radius R); ON if its
                      largest lobe in the window is positive.
Population maps (row 1): radius x time per RF divided by its centre OFF peak, then averaged.
scf check (panels h, i): scf block at 230 min (stim 16, right after the colour noise; CACHE/scf_obs.pkl from
build_06: on / off = rate change after light on / off, net_z = t over 5 repeats). Per LED (610, 500, 420, 365; same LED
as the noise channel), all RFs with QI > 10: Spearman rho between the summed-STA lobe (z, signed) for disks of radius
48 / 112 / 240 / 480 um and scf net_z (paired bootstrap over cells for rho(480) - rho(48)). Panel i: OFF-centre RFs,
% that respond to light ON in scf (on_z > 3), with vs without a significant ON lobe in the 480 um summed STA (> 4 SD),
Fisher exact test.
Examples (each trace scaled to its own largest value): cell 107 (blue / UV ON centre on a white / green OFF centre), cell 40 (diffuse ON at 112-240 um from blue / UV).
Output: Box Figures/rf_analysis/regional_on_off/colour_vs_white_03_12/on_off_summary_03_12.png (+ .csv per RF)
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import fisher_exact, spearmanr  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fig_ring_structure_03_12 as F  # noqa: E402

OUT = F.OUT.parent
L = F.LAGS
WIN = (L >= -300) & (L <= -30)
NUL = (L >= -800) & (L < -800 + 10 * WIN.sum())
FINE = list(zip(F.R_EDGES[:-1], F.R_EDGES[1:]))
DISKS = [48, 112, 240, 480]
EXAMPLES = [(107, (0, 48), "cell 107, centre 0-48 um"), (40, (112, 240), "cell 40, ring 112-240 um")]


def measure():
    st = np.load(F.CACHE_FILE)
    cells = F.cell_table(F.sources())
    rr = F.radius_map()
    rows, disks, maps = [], [], {ch: [] for ch in F.CH}
    for c, info in cells.items():
        for ch in F.CH:
            k = f"{c}_{ch}"
            if k not in st.files or not info["qi"][ch] > F.QI_MIN:
                continue
            z = st[k]
            fc = F.ring_courses(z, rr, FINE)
            cen, mid = F.ring_courses(z, rr, [(0, 48), (112, 240)])
            w = cen[WIN]
            disk = dict(cell=c, led=ch, off_centre=bool(w[np.nanargmax(np.abs(w))] < 0))
            for R in DISKS:
                y = np.nansum(z[:, rr < R], axis=1)
                sd = np.nanstd(y[NUL]); y = y[WIN]
                disk[f"lobe_{R}"] = y[np.nanargmax(np.abs(y))] / sd
                disk[f"on_{R}"] = np.nanmax(y) / sd
            disks.append(disk)
            if not disk["off_centre"]:
                continue                                    # ON-centre RF: not part of panels a-e
            on_p = np.nanmax(fc[:, WIN], axis=1)
            off_p = -np.nanmin(fc[:, WIN], axis=1)
            r50 = {}
            for nm, p in (("on", on_p), ("off", off_p)):
                above = np.flatnonzero(p >= 0.5 * np.nanmax(p))
                r50[nm] = F.R_EDGES[above.max()] + 16
            row = dict(cell=c, ch=ch, qi=info["qi"][ch], off_r50=r50["off"], on_r50=r50["on"],
                       on_peak_r=F.R_EDGES[np.nanargmax(on_p)] + 8, t_off_centre=L[WIN][np.nanargmin(w)])
            for nm, y in (("centre", cen), ("ring", mid)):
                sd = np.nanstd(y[NUL])
                row[f"t_on_{nm}"] = L[WIN][np.nanargmax(y[WIN])] if np.nanmax(y[WIN]) > 4 * sd else np.nan
            for R in DISKS:
                row[f"disk_on_{R}"] = bool(disk[f"lobe_{R}"] > 0)
            rows.append(row)
            maps[ch].append(fc[:, F.SHOW] / off_p.max())
    return pd.DataFrame(rows), pd.DataFrame(disks), {ch: np.nanmean(m, axis=0) for ch, m in maps.items()}, st, cells, rr


def dots(ax, D, col, ypos_of, label_fmt=None):
    """Per channel: individual RFs (small, jittered) + median and interquartile range."""
    rng = np.random.default_rng(0)
    for i, ch in enumerate(F.CH):
        v = D.loc[D.ch == ch, col].dropna().values
        y = ypos_of(i)
        ax.scatter(v, y + rng.uniform(-0.12, 0.12, len(v)), s=6, color=F.LINE[ch], alpha=0.35, lw=0)
        if len(v):
            q1, m, q3 = np.percentile(v, [25, 50, 75])
            ax.plot([q1, q3], [y, y], color=F.LINE[ch], lw=3)
            ax.plot(m, y, "o", color="white", mec=F.LINE[ch], mew=2, ms=7)


def main():
    D, K, maps, st, cells, rr = measure()
    M = K.merge(pd.read_pickle(F.CACHE / "scf_obs.pkl").query("block == 2"), on=["cell", "led"])
    D.to_csv(OUT / "on_off_summary_03_12.csv", index=False)
    n = D.groupby("ch").size()
    t = L[F.SHOW]

    fig = plt.figure(figsize=(19, 14))
    gs = fig.add_gridspec(3, 5, height_ratios=[1, 1.05, 1], hspace=0.5, wspace=0.42)

    # row 1: population radius x time maps
    for j, ch in enumerate(F.CH):
        a = fig.add_subplot(gs[0, j])
        m = maps[ch]
        v = 0.3
        a.imshow(m, cmap=F.CMAP, vmin=-v, vmax=v, aspect="auto", origin="lower",
                 extent=[t[0] - 5, t[-1] + 5, 0, F.R_EDGES[-1]], interpolation="nearest")
        a.set_title(f"{F.LAB[ch]} (n = {n.get(ch, 0)})", color=F.LINE[ch], fontsize=11)
        a.set_xlabel("time rel. spike (ms)")
        if j == 0:
            a.set_ylabel("radius (um)")
    fig.text(0.5, 0.925, "a  Average OFF-centre RF: radius x time (each RF scaled to its centre OFF peak; colour scale "
             "+-30 % of it).  Blue = OFF, red = ON", ha="center", fontsize=11)

    # row 2: size, location, timing, disk sum
    ypos = lambda i: len(F.CH) - 1 - i  # noqa: E731
    yt = [ypos(i) for i in range(len(F.CH))]
    yl = [F.LAB[ch] for ch in F.CH]

    a = fig.add_subplot(gs[1, 0])
    for i, ch in enumerate(F.CH):
        d = D[D.ch == ch]
        y = ypos(i)
        for col, off, mk in (("off_r50", 0.18, "s"), ("on_r50", -0.18, "o")):
            q1, m, q3 = np.percentile(d[col], [25, 50, 75])
            a.plot([q1, q3], [y + off] * 2, color=F.LINE[ch], lw=3)
            a.plot(m, y + off, mk, color="white" if mk == "o" else F.LINE[ch], mec=F.LINE[ch], mew=2, ms=7)
    a.plot([], [], "s", color="grey", ms=7, label="OFF")
    a.plot([], [], "o", color="white", mec="grey", mew=2, ms=7, label="ON")
    a.legend(fontsize=9, loc="lower right")
    a.set_yticks(yt, yl); a.set_xlabel("half-peak radius (um)")
    a.set_title("b  Size: ON reaches further than OFF\n(median, interquartile range)", fontsize=11, loc="left")

    a = fig.add_subplot(gs[1, 1])
    dots(a, D, "on_peak_r", ypos)
    a.set_yticks(yt, yl); a.set_xlabel("distance of strongest ON from centre (um)"); a.set_xlim(0, 300)
    a.set_title("c  Location: red / white ON lobe on\nthe centre, blue / UV ON beside it", fontsize=11, loc="left")

    a = fig.add_subplot(gs[1, 2:4])
    rng = np.random.default_rng(1)
    for i, ch in enumerate(F.CH):
        y = ypos(i)
        for col, off, mk, lab in (("t_off_centre", 0.25, "s", "OFF, centre"), ("t_on_centre", 0, "o", "ON, centre"),
                                  ("t_on_ring", -0.25, "D", "ON, 112-240 um")):
            v = D.loc[D.ch == ch, col].dropna().values
            if len(v) < 3:
                continue
            q1, m, q3 = np.percentile(v, [25, 50, 75])
            a.plot([q1, q3], [y + off] * 2, color=F.LINE[ch], lw=3)
            a.plot(m, y + off, mk, color="white" if mk != "s" else F.LINE[ch], mec=F.LINE[ch], mew=2, ms=7,
                   label=lab if i == 0 else None)
            a.text(-28, y + off, f"n={len(v)}", fontsize=7, va="center", color="0.4")
    a.set_yticks(yt, yl); a.set_xlabel("peak time rel. spike (ms)   (further left = slower)"); a.set_xlim(-310, -20)
    a.set_ylim(-0.6, len(F.CH) + 0.3)
    a.legend(fontsize=9, loc="upper left", ncol=3)
    a.set_title("d  Timing: blue / UV / green ON slower than the OFF centre, red ON lobe faster\n"
                "(median, interquartile range; ON only where significant)", fontsize=11, loc="left")

    a = fig.add_subplot(gs[1, 4])
    for ch in F.CH:
        d = D[D.ch == ch]
        a.plot(DISKS, [d[f"disk_on_{R}"].mean() * 100 for R in DISKS], "o-", color=F.LINE[ch], label=F.LAB[ch], lw=2)
    a.set_xticks(DISKS); a.set_xlabel("spot radius (um)"); a.set_ylabel("% of RFs whose summed STA is ON")
    a.set_ylim(0, 100); a.legend(fontsize=8, loc="upper left")
    a.set_title("e  Summed STA over a spot: ON wins\nin white, rarely in one colour", fontsize=11, loc="left")

    # row 3: examples (each trace scaled to its own largest value), scf check, summary text
    for k, (cell, ring, title) in enumerate(EXAMPLES):
        a = fig.add_subplot(gs[2, k])
        for ch in F.CH:
            key = f"{cell}_{ch}"
            if key not in st.files or not cells[cell]["qi"][ch] > F.QI_MIN:
                continue
            y = F.ring_courses(st[key], rr, [ring])[0][F.SHOW]
            a.plot(t, y / np.nanmax(np.abs(y)), color=F.LINE[ch], lw=1.8, label=f"{F.LAB[ch]} (QI {cells[cell]['qi'][ch]:.0f})")
        a.axhline(0, color="k", lw=0.6)
        a.set_ylim(-1.1, 1.1)
        a.set_xlabel("time rel. spike (ms)"); a.set_ylabel("STA (scaled)")
        a.legend(fontsize=7.5, loc="lower left")
        note = ("blue / UV ON at the SAME place\nas the white / green OFF centre" if k == 0
                else "looks OFF, but the diffuse ON\naround it is mainly blue / UV")
        a.set_title(f"{'fg'[k]}  {title}:\n{note}", fontsize=10, loc="left")

    a = fig.add_subplot(gs[2, 2])
    rng = np.random.default_rng(2)
    for led in F.CH[1:]:
        d = M[M.led == led]
        rhos = [spearmanr(d[f"lobe_{R}"], d.net_z).correlation for R in DISKS]
        idx = np.arange(len(d))
        diff = []
        for _ in range(2000):
            b = d.iloc[rng.choice(idx, len(idx))]
            diff.append(spearmanr(b["lobe_480"], b.net_z).correlation - spearmanr(b["lobe_48"], b.net_z).correlation)
        diff = np.array(diff)
        p = 2 * min((diff <= 0).mean(), (diff >= 0).mean())
        a.plot(DISKS, rhos, "o-", color=F.LINE[led], lw=2,
               label=f"{led} (n={len(d)}): {rhos[-1] - rhos[0]:+.2f}, p={max(p, 1 / 2000):.2f}")
    a.set_xticks(DISKS); a.set_xlabel("spot radius of the summed STA (um)")
    a.set_ylabel("rho with the scf response (same LED)")
    a.set_ylim(0, 0.8); a.legend(fontsize=7.5, loc="lower right", title="rho 480 minus 48 um", title_fontsize=7.5)
    a.set_title("h  scf (230 min) vs summed STA:\nblue / UV rise, red falls with spot\nsize (trend, not significant)", fontsize=10, loc="left")

    a = fig.add_subplot(gs[2, 3])
    X = M[M.off_centre]
    for i, led in enumerate(F.CH[1:]):
        d = X[X.led == led]
        w, wo = d[d.on_480 > 4], d[d.on_480 <= 4]
        kw, kwo = int((w.on_z > 3).sum()), int((wo.on_z > 3).sum())
        p = fisher_exact([[kw, len(w) - kw], [kwo, len(wo) - kwo]])[1]
        a.bar(i - 0.18, 100 * kw / max(len(w), 1), 0.34, color=F.LINE[led])
        a.bar(i + 0.18, 100 * kwo / max(len(wo), 1), 0.34, color="white", edgecolor=F.LINE[led], lw=2)
        for dx, k_, n_ in ((-0.18, kw, len(w)), (0.18, kwo, len(wo))):
            a.text(i + dx, 100 * k_ / max(n_, 1) + 0.8, f"{k_}/{n_}", ha="center", fontsize=6.5, color="0.3")
        top = 100 * max(kw / max(len(w), 1), kwo / max(len(wo), 1))
        a.text(i, top + 5, f"p={p:.2f}", ha="center", fontsize=8)
    from matplotlib.patches import Patch
    a.legend(handles=[Patch(color="grey", label="STA has an ON lobe (480 um)"),
                      Patch(facecolor="white", edgecolor="grey", lw=2, label="no ON lobe")], fontsize=7.5, loc="upper left")
    a.set_xticks(range(4), [F.LAB[l].replace(" ", "\n") for l in F.CH[1:]], fontsize=8)
    a.set_ylim(0, 60); a.set_ylabel("% responding to light ON in scf")
    a.set_title("i  OFF-centre RFs: an STA ON lobe goes\nwith scf light-ON responses to blue / UV", fontsize=10, loc="left")

    a = fig.add_subplot(gs[2, 4]); a.axis("off")
    med = D.groupby("ch")[["off_r50", "on_r50", "on_peak_r"]].median()
    txt = ("ON beyond the OFF centre (updated 14 Dec)\n\n"
           f"Blue / UV ON: a separate input.\n   Diffuse (half-peak radius {med.loc['420', 'on_r50']:.0f} / "
           f"{med.loc['365', 'on_r50']:.0f} um\n   vs OFF {med.loc['white', 'off_r50']:.0f} um), beside the centre,\n"
           "   SLOWER than OFF. In scf steps a late\n   ON (~200 ms) where one linear filter\n"
           "   predicts suppression -> separately\n   rectified ON input.\n\n"
           f"Red ON: fast lobe ON the centre\n   ({med.loc['610', 'on_peak_r']:.0f} um), right after the OFF lobe.\n"
           "   scf steps fit ONE biphasic red\n   filter + threshold (no extra ON).\n\n"
           "Fast burst (~35 ms) in nearly all\n   OFF-centre cells (scf + csteps),\n"
           "   predicted by no STA. Hidden fast ON\n   or any-change response? (open)\n"
           "   Panel i counts it as light ON too.\n\n"
           "OFF: all colours, ~80 um. White adds\nthem up: OFF wins in small areas,\nON in large ones.\n\n"
           "Caveat: white noise 20-90 min, colour\nnoise 133-230 min (different state).")
    a.text(0, 1.05, txt, va="top", fontsize=10)

    fig.suptitle("03/12/2026: ON vs OFF in OFF-centre RFs, and what the colour channels add", fontsize=14, y=0.965)
    fig.savefig(OUT / "on_off_summary_03_12.png", dpi=120, bbox_inches="tight")
    print("saved", OUT / "on_off_summary_03_12.png")
    print(D.groupby("ch")[["off_r50", "on_r50", "on_peak_r", "t_off_centre", "t_on_centre", "t_on_ring"]].median())


if __name__ == "__main__":
    main()
