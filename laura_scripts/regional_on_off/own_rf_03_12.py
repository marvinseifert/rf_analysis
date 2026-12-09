"""
03/12/2026: each channel's OWN centre and surround (9 Dec 2026, Laura) - not the white RF's geometry.
Surround size is measured per cell from the data (no fixed 160 um).

Data: kernel_stack.npz (STAs in 32 um blocks, lags -400..+50 ms), z units (divided by the SD of blocks > 450 um from
the white RF). Cells: those of peak_location.csv (fig_peak_location_03_12.py: white RF + >= 1 colour RF, pipeline QI > 10).

Per cell x channel (white, 610, 500, 420, 365):
  own centre   = strongest |signal| (kernel smoothed 3 x 3 blocks, lags -300..-30 ms) within 250 um of the white RF;
                 an RF only if that peak z > 5. Polarity = its sign; offset = distance from the white centre.
  centre time course = mean STA over the 3 x 3 blocks around the own centre.
  covariance map = for every block, how strongly its STA follows the centre time course (dot product over lags
                 -350..-20 ms; sign: + = same polarity as the centre, - = opposite). z-scored against far blocks.
  radial profile = covariance map averaged in 32 um-wide rings around the own centre; each ring's z = mean / (noise
                 SD / sqrt(blocks in ring)).
  own centre radius r0 = first ring where the profile turns negative (the centre / surround border).
  centre half-max radius = where the profile falls to 50 % of the centre (comparable to the pipeline outline).
  own surround = from r0 out to where the opposite-sign profile has recovered to half of its deepest point (outer
                 half-min edge; a rule that does not grow with the number of blocks in a ring). Present if the summed
                 surround z < -3. Strength = summed opposite covariance over the surround / summed covariance over the centre.
  surround time course = mean STA over the surround rings; its timing = lag of its opposite-sign peak, relative to
                 the centre's peak (negative = peaks further before the spike = slower).
Caveat: the covariance follows the CENTRE's time course, so surround signal with different timing is under-counted.

Outputs (Box Figures/rf_analysis/regional_on_off/colour_vs_white_03_12/):
  own_rf_page_XX.png, own_rf_summary.png, own_rf_03_12.csv
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter

sys.path.insert(0, "/home/laura/PycharmProjects/rf_analysis/laura_scripts/03_12_2026p0_exploration")
from config import CACHE  # noqa: E402
from pipeline_centre import pipeline_centres  # noqa: E402

OUT = Path("/home/laura/Box/SUSSEX/Experiments/Zebrafish/Figures/rf_analysis/regional_on_off/colour_vs_white_03_12")
LAGS = -400 + 10 * np.arange(46)
WIN = (LAGS >= -300) & (LAGS <= -30)
PROJ = (LAGS >= -350) & (LAGS <= -20)
CH = ["white", "610", "500", "420", "365"]
LINE = {"white": "black", "610": "#d62728", "500": "#2ca02c", "420": "#1f3fbf", "365": "#9b30c8"}
LAB = {"white": "white", "610": "610 red", "500": "500 green", "420": "420 blue", "365": "365 UV"}
CW = plt.get_cmap("coolwarm")
RB = np.arange(0, 513, 32)          # ring edges (um)
HALF = 10
PER_PAGE = 8


def measure(K, rr_white, yy, xx):
    """own centre / surround of one kernel (z units). Returns dict or None if no RF."""
    Ks = uniform_filter(K, size=(1, 3, 3))
    zone = rr_white <= 250
    A = np.abs(Ks[WIN][:, zone])
    t, k = np.unravel_index(np.argmax(A), A.shape)
    if A[t, k] <= 5:
        return None
    cy, cx = yy[zone][k], xx[zone][k]
    sign = np.sign(Ks[WIN][t][cy, cx])
    near = (np.abs(yy - cy) <= 1) & (np.abs(xx - cx) <= 1)
    tc_c = K[:, near].mean(1)
    u = tc_c[PROJ] / np.linalg.norm(tc_c[PROJ])                      # centre time course: block . u > 0 = same as centre
    P = np.tensordot(u, K[PROJ], axes=(0, 0))                        # covariance map, + = same as centre
    rr = np.hypot(yy - cy, xx - cx) * 32
    far = rr_white > 450
    sd = P[far].std() + 1e-12
    prof, zr, nb = [], [], []
    for a, b in zip(RB[:-1], RB[1:]):
        m = (rr >= a) & (rr < b) if a > 0 else rr < b
        prof.append(P[m].mean() if m.any() else np.nan)
        zr.append(P[m].mean() / (sd / np.sqrt(m.sum())) if m.any() else np.nan)
        nb.append(m.sum())
    prof, zr, nb = map(np.asarray, (prof, zr, nb))
    neg = np.flatnonzero(prof < 0)
    i0 = int(neg[0]) if len(neg) else len(prof)
    r0 = RB[i0]
    # centre half-max radius (comparable to the pipeline outline): interpolated where the profile falls to 50 %
    pn = prof / prof[0]
    k5 = int(np.argmax(pn < 0.5))
    rc = (RB[:-1] + 16)[k5 - 1] + 32 * (pn[k5 - 1] - 0.5) / (pn[k5 - 1] - pn[k5]) if k5 > 0 else np.nan
    # surround: from r0 to where the opposite profile has recovered to HALF of its deepest point (outer half-min edge)
    last = None
    if i0 < len(prof):
        jm = i0 + int(np.nanargmin(prof[i0:]))
        last = jm
        while last + 1 < len(prof) and prof[last + 1] <= 0.5 * prof[jm]:
            last += 1
    ci = rr < r0
    out = dict(r_half=rc, pol="ON" if sign > 0 else "OFF", peak_z=A[t, k], cy=cy, cx=cx, lag_c=LAGS[WIN][t], r0=r0,
               tc_c=tc_c, prof=prof / max(prof[0], 1e-12), surround=False, r_out=np.nan, strength=np.nan,
               surr_z=np.nan, lag_s=np.nan, tc_s=None)
    if last is not None:
        sm = (rr >= r0) & (rr < RB[last + 1])
        sz = P[sm].sum() / (sd * np.sqrt(sm.sum()))
        if sz < -3:
            tc_s = K[:, sm].mean(1)
            ls = LAGS[WIN][np.argmax(-sign * tc_s[WIN])]
            out.update(surround=True, r_out=RB[last + 1], strength=-P[sm].sum() / P[ci].sum(), surr_z=sz,
                       lag_s=ls, tc_s=tc_s)
    if out["tc_s"] is None:
        out["tc_s"] = K[:, (rr >= r0) & (rr < r0 + 160)].mean(1)
    return out


def main():
    global PC
    PC = pipeline_centres()
    V = pd.read_csv(OUT / "peak_location.csv")          # fig_peak_location_03_12.py: cells with a white + colour RF
    cells = list(dict.fromkeys(V.cell))
    csteps = pd.read_csv(OUT.parent / "cells_03_12.csv").set_index("cell").csteps.reindex(cells).fillna("?")
    ks = np.load(CACHE / "kernel_stack.npz")
    STK = ks["sta"]; kcells = [int(c) for c in ks["cells"]]; leds = [str(l) for l in ks["leds"]]
    loc = pd.read_pickle(CACHE / "scf_pred.pkl").groupby("cell")[["y", "x"]].first()
    H, W = STK.shape[-2:]
    yy, xx = np.mgrid[:H, :W]
    rows, store = [], {}
    for c in cells:
        y0, x0 = int(loc.loc[c, "y"]), int(loc.loc[c, "x"])
        rw = np.hypot(yy - y0, xx - x0) * 32
        store[c] = dict(y0=y0, x0=x0, m={})
        for ch in CH:
            K = STK[kcells.index(c)][leds.index(ch)]
            if not np.isfinite(K).all():
                continue
            K = K / (K[:, rw > 450].std() + 1e-12)
            m = measure(K, rw, yy, xx)
            if m is None:
                continue
            m["K"] = K
            store[c]["m"][ch] = m
            rows.append(dict(cell=c, csteps=csteps[c], channel=ch, polarity=m["pol"], peak_z=m["peak_z"],
                             offset_um=np.nan, dy_um=np.nan, dx_um=np.nan, centre_lag=m["lag_c"],
                             centre_r0_um=m["r0"], centre_halfmax_um=m["r_half"], surround=m["surround"], surround_outer_um=m["r_out"],
                             surround_strength=m["strength"], surround_z=m["surr_z"], surround_lag=m["lag_s"],
                             surround_dlag=m["lag_s"] - m["lag_c"]))
    T = pd.DataFrame(rows)
    # KEY displacement (Laura): distance between the peak of the white centre and the peak of each channel's own RF
    for i, r in T.iterrows():
        mw = store[r.cell]["m"].get("white")
        m = store[r.cell]["m"][r.channel]
        if mw is not None:
            T.loc[i, ["dy_um", "dx_um"]] = (m["cy"] - mw["cy"]) * 32, (m["cx"] - mw["cx"]) * 32
            T.loc[i, "offset_um"] = np.hypot(m["cy"] - mw["cy"], m["cx"] - mw["cx"]) * 32
    T.to_csv(OUT / "own_rf_03_12.csv", index=False)
    N = len(cells)
    print(f"{N} cells")
    for ch in CH:
        q = T[T.channel == ch]
        s = q[q.surround]
        print(f"{ch:5s} RF {len(q):3d} ({100 * len(q) / N:.0f}%) | centre ON/OFF {dict(q.polarity.value_counts())} | "
              f"offset median {q.offset_um.median():.0f} um | centre half-max {q.centre_halfmax_um.median():.0f} / zero-crossing {q.centre_r0_um.median():.0f} um | "
              f"surround {len(s)} ({100 * len(s) / max(len(q), 1):.0f}% of RFs), outer edge median "
              f"{s.surround_outer_um.median():.0f} um (IQR {s.surround_outer_um.quantile(.25):.0f}-"
              f"{s.surround_outer_um.quantile(.75):.0f}), strength {s.surround_strength.median():.2f}, "
              f"timing {s.surround_dlag.median():+.0f} ms")

    # ---------- per-cell pages ----------
    for f in OUT.glob("own_rf_page_*.png"):
        f.unlink()
    for pg in range(0, N, PER_PAGE):
        page = cells[pg:pg + PER_PAGE]
        fig, axs = plt.subplots(len(page), 8, figsize=(23, 2.55 * len(page) + 1.0),
                                gridspec_kw=dict(width_ratios=[1.4, 1.6, 1.6, 1, 1, 1, 1, 1]), squeeze=False)
        for i, c in enumerate(page):
            d = store[c]
            a = axs[i, 0]
            for ch, m in d["m"].items():
                a.plot(RB[:-1] + 16, m["prof"], color=LINE[ch], lw=1.6 if ch == "white" else 1.1, marker=".", ms=3)
                if m["surround"]:
                    a.plot([m["r0"], m["r_out"]], [-0.12 - 0.05 * CH.index(ch)] * 2, color=LINE[ch], lw=3)
            a.axhline(0, color="#999999", lw=0.6)
            a.set_ylim(-0.45, 1.05); a.set_xlim(0, 512)
            a.set_ylabel(f"cell {c}\n[{csteps[c]}]\ncovariance\n(1 = centre)", fontsize=8)
            a.set_title("radial profile from own centre\n(bars = surround found)", fontsize=7.5)
            a.tick_params(labelsize=7); a.spines[["top", "right"]].set_visible(False)
            if i == len(page) - 1:
                a.set_xlabel("distance from own centre (um)", fontsize=7)
            for j, (key, title) in enumerate((("tc_c", "own CENTRE time course"), ("tc_s", "own SURROUND time course"))):
                a = axs[i, 1 + j]
                a.axhline(0, color="#999999", lw=0.5)
                a.axvline(0, color="black", lw=0.8, ls=":")
                for ch, m in d["m"].items():
                    ls = "-" if (key == "tc_c" or m["surround"]) else (0, (1, 2))
                    a.plot(LAGS, m[key], color=LINE[ch], lw=1.6 if ch == "white" else 1.1, ls=ls, label=LAB[ch])
                a.set_xlim(-400, 50); a.tick_params(labelsize=7)
                a.spines[["top", "right"]].set_visible(False)
                a.set_title(title + ("\n(faint dotted = no surround found)" if key == "tc_s" else "\n(z, up = ON)"),
                            fontsize=7.5)
                if i == len(page) - 1:
                    a.set_xlabel("ms before spike (dotted = spike)", fontsize=7)
                if i == 0 and j == 0:
                    a.legend(frameon=False, fontsize=6.5, ncol=2, loc="lower left")
            for j, ch in enumerate(CH):
                a = axs[i, 3 + j]
                a.set_xticks([]); a.set_yticks([])
                K = STK[kcells.index(c)][leds.index(ch)]
                if ch not in d["m"]:
                    a.set_title(f"{LAB[ch]}: no RF", fontsize=7.5, color=LINE[ch])
                    a.axis("off")
                    continue
                m = d["m"][ch]
                M = uniform_filter(m["K"], size=(1, 3, 3))[int(np.argmin(np.abs(LAGS - m["lag_c"])))]
                pad = np.pad(M, HALF, constant_values=np.nan)[d["y0"]:d["y0"] + 2 * HALF + 1,
                                                              d["x0"]:d["x0"] + 2 * HALF + 1]
                v = np.nanmax(np.abs(pad))
                e = (HALF + .5) * 32
                a.imshow(pad, cmap="coolwarm", vmin=-v, vmax=v, extent=[-e, e, e, -e], interpolation="nearest")
                ox, oy = (m["cx"] - d["x0"]) * 32, (m["cy"] - d["y0"]) * 32
                mw = d["m"].get("white")
                dist = np.hypot(m["cx"] - mw["cx"], m["cy"] - mw["cy"]) * 32 if mw else np.nan
                py, px = PC.get(c, (d["y0"], d["x0"]))
                if np.hypot(py - d["y0"], px - d["x0"]) > 2:          # pipeline position off (cells 75, 209)
                    py, px = d["y0"], d["x0"]
                a.plot((px - d["x0"]) * 32, (py - d["y0"]) * 32, "+", color="black", ms=9, mew=1.4)
                a.set_xlim(-e, e); a.set_ylim(e, -e)
                a.set_title(f"{LAB[ch]} @ {m['lag_c']:.0f} ms", fontsize=7.5, color=LINE[ch])
                st = (f"surr to {m['r_out']:.0f} um, x{m['strength']:.2f}, {m['lag_s'] - m['lag_c']:+.0f} ms"
                      if m["surround"] else "no surround")
                a.text(0.5, -0.04, f"{m['pol']} centre, {dist:.0f} um from white peak\n{st}",
                       transform=a.transAxes, ha="center", va="top", fontsize=6.3)
        fig.suptitle(f"03/12/2026: each channel's OWN centre and surround (cells {pg + 1}-{pg + len(page)} of {N}). "
                     "Surround found per cell from the covariance with the centre's time course (radial profile).\n"
                     "Maps: each channel at its own centre's peak time; + = white RF centre (RF pipeline position). 640 um wide.",
                     fontsize=9, x=0.01, ha="left")
        fig.tight_layout(rect=(0, 0, 1, 0.94))
        fig.savefig(OUT / f"own_rf_page_{pg // PER_PAGE + 1:02d}.png", dpi=85)
        plt.close(fig)

    # ---------- summary ----------
    fig, axs = plt.subplots(1, 5, figsize=(22, 4.8))
    a = axs[0]
    for k, ch in enumerate(CH):
        q = T[T.channel == ch]
        on, off = (q.polarity == "ON").sum(), (q.polarity == "OFF").sum()
        a.bar(k, 100 * off / N, color=CW(0.0), edgecolor="black")
        a.bar(k, 100 * on / N, bottom=100 * off / N, color=CW(1.0), edgecolor="black")
        a.text(k, 100 * (on + off) / N + 2, f"{off} OFF\n{on} ON", ha="center", fontsize=8)
    a.set_xticks(range(5), [LAB[c] for c in CH], fontsize=8); a.set_ylim(0, 125)
    a.set_ylabel(f"% of the {N} cells"); a.set_title("own CENTRE: has an RF, and its polarity", fontsize=9)
    a = axs[1]
    a.boxplot([T[T.channel == ch].offset_um for ch in CH], tick_labels=[LAB[c] for c in CH], showfliers=True)
    a.axhline(72, color="#999999", ls="--", lw=0.8)
    a.text(4.6, 74, "white centre radius", fontsize=7, ha="right", color="#666666")
    a.set_ylabel("um"); a.set_title("DISPLACEMENT: own peak to white centre peak\n(32 um blocks: steps of 32 / 45 / 64 um)", fontsize=9)
    a.tick_params(axis="x", labelsize=8)
    a = axs[2]
    for k, ch in enumerate(CH):
        q = T[T.channel == ch]
        s = q.surround.mean() * 100 if len(q) else 0
        a.bar(k, s, color=LINE[ch], edgecolor="black")
        a.text(k, s + 2, f"{q.surround.sum()}/{len(q)}", ha="center", fontsize=8)
    a.set_xticks(range(5), [LAB[c] for c in CH], fontsize=8); a.set_ylim(0, 110)
    a.set_ylabel("% of that channel's RFs"); a.set_title("own SURROUND (opposite polarity) present", fontsize=9)
    a = axs[3]
    S = T[T.surround]
    a.boxplot([S[S.channel == ch].surround_outer_um for ch in CH], tick_labels=[LAB[c] for c in CH])
    for k, ch in enumerate(CH):
        a.scatter(np.full((S.channel == ch).sum(), k + 1) + np.random.uniform(-.15, .15, (S.channel == ch).sum()),
                  S[S.channel == ch].surround_outer_um, s=8, color=LINE[ch], alpha=0.6)
    a.set_ylabel("um from own centre"); a.set_title("surround outer edge (per cell, from the data)", fontsize=9)
    a.tick_params(axis="x", labelsize=8)
    a = axs[4]
    a.boxplot([S[S.channel == ch].surround_dlag for ch in CH], tick_labels=[LAB[c] for c in CH])
    a.axhline(0, color="black", lw=0.6)
    a.set_ylabel("surround peak minus centre peak (ms)\n<- slower | faster ->")
    a.set_title("surround timing vs its own centre", fontsize=9)
    a.tick_params(axis="x", labelsize=8)
    for a in axs:
        a.spines[["top", "right"]].set_visible(False)
    fig.suptitle(f"03/12/2026: each channel's own centre and surround ({N} cells with a white RF and >= 1 colour RF; "
                 "surround size measured per cell from the covariance with the centre)", fontsize=11, x=0.01,
                 ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(OUT / "own_rf_summary.png", dpi=100)
    print("saved")


if __name__ == "__main__":
    main()
