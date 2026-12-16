"""
Single cells, no averaging (16 Dec 2026, Laura): each OFF-centre RF cell's response to a light increase in every csteps
and scf presentation of 03/12 and 22/07 P01, sorted by STA surround strength; and per cell: late peak (P2a / P2b,
150-450 ms) in the first vs the second (and the after-noise) presentation, against the surround.

Cells: OFF-centre white RFs, QI > 20, SNR >= 20 (fig_surround_split_all_presentations.rf_cells).
Response per cell: csteps increments +50..+90 % / scf light on at 460 / 500 / 535 nm, averaged within each repeat,
5 ms (csteps) / 10 ms (scf) bins, smoothed, minus the time before the step.
Late peak per cell, CROSS-VALIDATED so noise maxima do not create peaks: peak time = max at 150-450 ms of the mean of the
odd repeats; amplitude = mean of the EVEN repeats at that time +-30 ms minus their minimum between P1 (60 ms) and the
peak ('above the dip', >= 0 if no dip); a cell 'has a late peak' if that amplitude >= 3 Hz and the even repeats' own
peak time is within 60 ms of the odd repeats'. Latency is shown only for such cells (from all repeats).
Heat maps: each cell scaled by its largest |response| at 150-450 ms over all presentations (so P1 saturates, late peaks
are visible); dots = cells with a late peak, at their latency.
Outputs: Box .../second_on_peak_survey/single_cells_heatmaps.png, single_cells_first_vs_second.png, single_cells.csv
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from polarspike import Overview  # noqa: E402
from scipy import stats  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fig_second_peak_cell_by_cell import per_repeat  # noqa: E402
from fig_surround_split_all_presentations import OUT, RECS, before, rf_cells  # noqa: E402

RECS_USE = ["03/12", "22/07"]
AFTER_NOISE = {("03/12", "csteps"): 8, ("03/12", "scf"): 7, ("22/07", "csteps"): 15, ("22/07", "scf"): 16}
LATE = (150, 450)
RNG = np.random.default_rng(0)


def late_peak(R, t, null=False):
    w = (t >= LATE[0]) & (t <= LATE[1])
    odd, even = R[0::2].mean(0), R[1::2].mean(0)
    i = np.flatnonzero(w)[np.argmax(odd[w])]
    tp = t[i]
    seg = (t >= 60) & (t <= tp)
    dip = min(even[seg].min(), 0) if seg.any() else 0
    amp = even[np.abs(t - tp) <= 30].mean() - dip
    je = np.flatnonzero(w)[np.argmax(even[w])]
    m = R.mean(0)
    ia = np.flatnonzero(w)[np.argmax(m[w])]
    has = amp >= 3 and abs(t[je] - tp) <= 60
    out = dict(amp=amp, has=has, latency=t[ia] if has else np.nan, raw_mean=m[np.abs(t - t[ia]) <= 30].mean())
    if not null:
        # false-positive rate: same test after shifting each repeat's 150-450 ms segment circularly by a random amount
        # (keeps each repeat's noise and rate, destroys the timing locked to the step); mean over 20 shuffles
        w = np.flatnonzero((t >= LATE[0]) & (t <= LATE[1]))
        hits = 0
        for _ in range(20):
            Rs = R.copy()
            for k in range(len(Rs)):
                Rs[k, w] = np.roll(R[k, w], RNG.integers(len(w)))
            hits += late_peak(Rs, t, null=True)["has"]
        out["null_p"] = hits / 20
    return out


def collect():
    rows, maps = [], {}
    for rec in RECS_USE:
        key, root, fs = RECS[rec]
        sur = rf_cells(rec)
        cells = sorted(sur, key=lambda c: -sur[c])
        st = Overview.Recording.load(root / "overview").stimulus_df.sort_values("begin_fr").reset_index(drop=True)
        t0 = st.begin_fr.min()
        for kind in ("csteps", "scf"):
            pres = []
            for order, i in enumerate(st.index[st.stimulus_name == kind]):
                row = st.loc[i]
                P, t, _ = per_repeat(root, fs, row, kind)
                mins = (row.begin_fr - t0) / fs / 60
                cat = before(st, i)[0]
                M = []
                for c in cells:
                    R = P.get(c)
                    if R is None:
                        R = np.zeros((int(row.nr_repeats), len(t)))
                    lp = late_peak(R, t)
                    rows.append(dict(recording=rec, kind=kind, order=order + 1, stim=int(row.stimulus_index), minutes=round(mins, 1),
                                     before=cat, cell=c, surround=sur[c], **lp))
                    M.append(R.mean(0))
                pres.append(dict(t=t, M=np.array(M), mins=mins, cat=cat, stim=int(row.stimulus_index)))
            maps[(rec, kind)] = (cells, pres)
    return pd.DataFrame(rows), maps


def heatmaps(D, maps):
    keys = list(maps)
    ncol = max(len(maps[k][1]) for k in keys)
    fig, ax = plt.subplots(len(keys), ncol + 1, figsize=(3.3 * ncol + 2, 5.2 * len(keys)),
                           gridspec_kw=dict(width_ratios=[0.35] + [1] * ncol), squeeze=False)
    for r, k in enumerate(keys):
        cells, pres = maps[k]
        t = pres[0]["t"]
        w = (t >= LATE[0]) & (t <= LATE[1])
        scale = np.max([np.abs(p["M"][:, w]).max(1) for p in pres], 0)
        scale[scale < 1] = 1
        s = np.array([D[(D.recording == k[0]) & (D.kind == k[1]) & (D.cell == c)].surround.iloc[0] for c in cells])
        a = ax[r, 0]
        a.barh(np.arange(len(cells)), s, color="#c44e1a", height=0.8)
        a.set_ylim(len(cells) - 0.5, -0.5); a.set_xlabel("surround", fontsize=7); a.tick_params(labelsize=6)
        a.set_ylabel(f"{k[0]} {k[1]}\n{len(cells)} OFF-centre cells, strongest surround at the top", fontsize=9)
        for j in range(ncol):
            a = ax[r, j + 1]
            if j >= len(pres):
                a.axis("off"); continue
            p = pres[j]
            im = a.imshow(p["M"] / scale[:, None], aspect="auto", cmap="RdBu_r", vmin=-1, vmax=1,
                          extent=[t[0], t[-1], len(cells) - 0.5, -0.5], interpolation="nearest")
            d = D[(D.recording == k[0]) & (D.kind == k[1]) & (D.stim == p["stim"])].set_index("cell").loc[cells]
            yy = np.flatnonzero(d.has.values)
            a.plot(d.latency.values[yy], yy, "o", ms=4.5, mfc="k", mec="w", mew=0.9)
            a.axvline(0, color="k", lw=0.5)
            a.set_xlim(-100, 600); a.set_yticks([])
            n = int(d.has.sum())
            a.set_title(f"{p['mins']:.0f} min, after {p['cat']}\n{n}/{len(cells)} with a late peak (chance ~{d.null_p.sum():.0f})", fontsize=8.5)
            if r == len(keys) - 1 or j >= len(maps[keys[min(r + 1, len(keys) - 1)]][1]):
                a.set_xlabel("ms after light increase", fontsize=8)
    cb = fig.colorbar(im, ax=ax[:, -1], fraction=0.02, pad=0.01)
    cb.set_label("response / cell's largest |response| at 150-450 ms (clipped: P1 saturates)")
    fig.suptitle("Single OFF-centre cells, every presentation: response to a light increase (csteps +50..+90 %; scf 460/500/535 nm). "
                 "Rows = cells sorted by STA surround (bar, left); black dots = cell's late peak (150-450 ms, cross-validated, >= 3 Hz).",
                 fontsize=11, x=0.01, ha="left")
    fig.savefig(OUT / "single_cells_heatmaps.png", dpi=80, bbox_inches="tight")
    plt.close(fig)


def scatter(D):
    keys = [(r, k) for r in RECS_USE for k in ("csteps", "scf")]
    fig, ax = plt.subplots(len(keys), 4, figsize=(21, 4.4 * len(keys)))
    for r, (rec, kind) in enumerate(keys):
        d = D[(D.recording == rec) & (D.kind == kind)]
        first = d[d.order == 1].set_index("cell")
        sec = d[d.order == 2].set_index("cell")
        an = d[d.stim == AFTER_NOISE[(rec, kind)]].set_index("cell")
        cells = first.index
        s = first.surround
        lab2 = f"2nd ({sec.minutes.iloc[0]:.0f} min, after {sec.before.iloc[0]})"
        lab3 = f"after noise ({an.minutes.iloc[0]:.0f} min)"
        for j, (other, lab) in enumerate(((sec, lab2), (an, lab3))):
            a = ax[r, j]
            sc = a.scatter(first.amp, other.loc[cells].amp, c=s, cmap="viridis", s=30, edgecolor="k", lw=0.3)
            lim = [min(first.amp.min(), other.amp.min()) - 2, max(first.amp.max(), other.amp.max()) + 2]
            a.plot(lim, lim, color="#999999", lw=0.6, ls="--")
            a.axhline(3, color="#cccccc", lw=0.6); a.axvline(3, color="#cccccc", lw=0.6)
            rho, p = stats.spearmanr(first.amp, other.loc[cells].amp)
            a.set_xlabel(f"late peak, 1st presentation ({first.minutes.iloc[0]:.0f} min) (Hz)")
            a.set_ylabel(f"late peak, {lab} (Hz)")
            a.set_title(f"{rec} {kind}: 1st vs {lab}\nrho {rho:+.2f} (p {p:.2g}), n {len(cells)}", loc="left", fontsize=9)
            if j == 0:
                plt.colorbar(sc, ax=a, fraction=0.04, label="STA surround")
        # latency first vs after noise for cells with a peak in both
        a = ax[r, 2]
        both = first.has & an.loc[cells].has
        only1 = first.has & ~an.loc[cells].has
        a.scatter(first.latency[both], an.loc[cells].latency[both], c=s[both], cmap="viridis", s=40, edgecolor="k", lw=0.4,
                  vmin=s.min(), vmax=s.max())
        a.plot([150, 450], [150, 450], color="#999999", lw=0.6, ls="--")
        a.set_xlim(140, 460); a.set_ylim(140, 460)
        a.set_xlabel("latency, 1st presentation (ms)"); a.set_ylabel(f"latency, {lab3} (ms)")
        a.set_title(f"latency of cells with a late peak in BOTH (n {int(both.sum())})\n"
                    f"peak only at the start: {int(only1.sum())}; only after noise: {int((~first.has & an.loc[cells].has).sum())}",
                    loc="left", fontsize=9)
        # amplitude vs surround in each presentation
        a = ax[r, 3]
        txt = []
        for o, col in zip(sorted(d.order.unique()), plt.get_cmap("viridis")(np.linspace(0, 0.9, d.order.nunique()))):
            x = d[d.order == o]
            rho, p = stats.spearmanr(x.surround, x.amp)
            a.scatter(x.surround, x.amp, s=12, color=col, alpha=0.75,
                      label=f"{x.minutes.iloc[0]:.0f} min ({x.before.iloc[0]}): rho {rho:+.2f}{'*' if p < 0.05 else ''}")
            txt.append(rho)
        a.axhline(3, color="#cccccc", lw=0.6)
        a.set_xlabel("STA surround ON / |centre|"); a.set_ylabel("late peak (Hz)")
        a.legend(fontsize=6.5, frameon=False)
        a.set_title("late peak vs surround, each presentation (* p < 0.05)", loc="left", fontsize=9)
    fig.suptitle("Single cells: late peak (150-450 ms above the dip, cross-validated over repeats) in the first vs later "
                 "presentations, and vs STA surround. OFF-centre RFs, QI > 20.", fontsize=11, x=0.01, ha="left")
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(OUT / "single_cells_first_vs_second.png", dpi=85)
    plt.close(fig)


def quad(D, maps):
    """Cells split at the medians of START P2a (fixed window at the population P2a time) and STA surround; mean response
    of each group in every presentation. Groups are chosen from the start presentation / the STA only, so the later
    presentations are independent data (no peak detection, no selection bias)."""
    from fig_second_peak_cell_by_cell import second, windows
    keys = list(maps)
    ncol = max(len(maps[k][1]) for k in keys)
    fig, ax = plt.subplots(len(keys), ncol, figsize=(3.6 * ncol, 3.3 * len(keys)), squeeze=False, sharex=True)
    G = {("big P2a", "strong surround"): ("#c44e1a", "-"), ("big P2a", "weak surround"): ("#1f4e9c", "-"),
         ("small P2a", "strong surround"): ("#c44e1a", ":"), ("small P2a", "weak surround"): ("#1f4e9c", ":")}
    for r, k in enumerate(keys):
        cells, pres = maps[k]
        t = pres[0]["t"]
        M0 = pres[0]["M"]
        td, ts = windows(M0.mean(0), t)
        p2a = np.array([second(m, t, td, ts) for m in M0])
        s = np.array([D[(D.recording == k[0]) & (D.kind == k[1]) & (D.cell == c)].surround.iloc[0] for c in cells])
        big, strong = p2a >= np.median(p2a), s >= np.median(s)
        idx = {g: np.flatnonzero((big if g[0] == "big P2a" else ~big) & (strong if g[1] == "strong surround" else ~strong))
               for g in G}
        print(k, "P2a vs surround (start):", f"{stats.spearmanr(p2a, s)[0]:+.2f}", {f"{g[0]}/{g[1]}": len(v) for g, v in idx.items()})
        for j in range(ncol):
            a = ax[r, j]
            if j >= len(pres):
                a.axis("off"); continue
            p = pres[j]
            for g, (col, ls) in G.items():
                a.plot(t, p["M"][idx[g]].mean(0), color=col, ls=ls, lw=1.5, label=f"{g[0]}, {g[1]} (n {len(idx[g])})")
            a.axvspan(ts - 40, ts + 40, color="#eeeeee", zorder=0)
            a.axhline(0, color="k", lw=0.4); a.set_xlim(-100, 600)
            a.set_title(f"{k[0]} {k[1]}: {p['mins']:.0f} min, after {p['cat']}", fontsize=8.5, loc="left")
            if r == 0 and j == 0:
                a.legend(fontsize=6.5, frameon=False)
            if j == 0:
                a.set_ylabel("Hz")
    for a in ax[-1]:
        a.set_xlabel("ms after light increase")
    lims = np.array([a.get_ylim() for a in ax.ravel() if a.axison])
    for a in ax.ravel():
        a.set_ylim(lims[:, 0].min(), lims[:, 1].max())
    fig.suptitle("Cells split by their START second peak (P2a, grey band = its window at the start; solid = above median, "
                 "dotted = below) and by STA surround (red = strong, blue = weak half). If P2b is P2a delayed, solid lines "
                 "should keep a (later) late peak; if P2b is surround-driven, red lines should.", fontsize=10, x=0.01, ha="left")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(OUT / "single_cells_p2a_x_surround.png", dpi=85)
    plt.close(fig)


def main():
    D, maps = collect()
    quad(D, maps)
    D.round(3).to_csv(OUT / "single_cells.csv", index=False)
    heatmaps(D, maps)
    scatter(D)
    for (rec, kind), g in D.groupby(["recording", "kind"]):
        first = g[g.order == 1].set_index("cell")
        for o, x in g.groupby("order"):
            x = x.set_index("cell")
            r1 = stats.spearmanr(first.amp, x.amp)[0] if o > 1 else np.nan
            rs, ps = stats.spearmanr(x.surround, x.amp)
            lat = x.latency.dropna()
            print(f"{rec} {kind} #{o} {x.minutes.iloc[0]:5.0f} min after {x.before.iloc[0]:13s}: with peak {int(x.has.sum()):2d}/{len(x)} (chance {x.null_p.sum():.1f})"
                  f"  median latency {lat.median():5.0f} ms  rho(1st) {r1:+.2f}  rho(surround) {rs:+.2f} (p {ps:.3f})"
                  f"  peak cells kept from 1st: {int((x.has & first.has).sum())}/{int(first.has.sum())}")
    print("saved")


if __name__ == "__main__":
    main()
