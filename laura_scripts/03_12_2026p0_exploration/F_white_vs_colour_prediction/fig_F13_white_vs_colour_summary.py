"""
Figure F13 (8 Dec 2026, version 3, layout agreed with Laura): white vs colour RFs and the chromatically opponent cells.

a  ON and OFF RFs per channel (QI > 10; sign of the RF centre = largest STA lobe within 64 um, -300..-50 ms, |z| > 3),
   with "X of Y ON" for each channel
b  the opponent cells (ON in one colour and OFF in another, each at an LED with QI > 10): every ON/OFF combination of
   red (610), green (500), violet (420) and UV (365), with the number of cells; all are OFF in white
Example rows: one cell per combination (the strongest: largest min(ON z, |OFF z|)), each with
   covariance RFs (cm_most_important) for 610 / 500 / 420 / 365 nm and white, each scaled to its own max and given the
   sign of its STA (ON = red, OFF = blue), all on one coolwarm axis (-1..1); 640 um window; "weak" = |z| <= 3
   STA at the RF centre (within 64 um), same units for every channel (fraction of bright frames - 0.5; up = ON)
   scf at 230 min (mean of repeats 2-5) and csteps at 232 min (mean of 3 repeats), PSTH 100 ms bins
   moving bar (white bar, 9.6-18 min): firing per direction (background subtracted), one offset line per direction;
   29920 frame triggers = 10 repeats x 8 directions x 374 frames at 60 Hz, spikes from alldata.parquet
Reads CACHE/kernel_stack.npz (build_05), scf_pred.pkl (build_06), the colour and white noise_data_v2.nc, the overview.
Earlier versions (v1 summary panels; v2 four examples) are in the session scratchpad only.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import xarray as xr
from polarspike import Overview
from scipy import stats
from scipy.ndimage import gaussian_filter1d, uniform_filter

from config import CACHE, COLOUR_NC, CON, GREY, INK, OFF_C, ON_C, ROOT, WL, WL_COLOUR, clean, save

L4 = ["610", "500", "420", "365"]
CH = L4 + ["white"]
NAME = {"610": "red", "500": "green", "420": "violet", "365": "UV", "white": "white"}
CH_C = {"white": "black", "610": "red", "500": "green", "420": "blue", "365": "#5b2c83"}
LAGS = -400 + 10 * np.arange(46)
MB_STIM, NREP, NDIR, FPD = 3, 10, 8, 374
# ORIENTATION [MOVING BAR DIRECTIONS] projected direction of each 374-frame block, in presentation order, for recordings
# from 8 Oct 2026 on (alignment_geometry.moving_bar_direction_names).
MB_DIRS = ["up", "down", "left", "right", "up-left", "down-left", "up-right", "down-right"]
ZP, QI = 3, 10


def psth(rec, stim, cell, reps, dur, bin_s=0.1):
    x = rec.get_spikes_triggered([{"stimulus_index": stim, "cell_index": int(cell)}])
    x = x.to_pandas() if hasattr(x, "to_pandas") else x
    edges = np.arange(0, dur + bin_s / 2, bin_s)
    h = np.mean([np.histogram(x[x.repeat == r].times_triggered, edges)[0] for r in reps], 0) / bin_s
    return edges[:-1] + bin_s / 2, gaussian_filter1d(h, 1)


def moving_bar(trig, fs, cell, bin_s=0.1):
    sp = pq.read_table(ROOT / "alldata.parquet", filters=[("cell_index", "==", int(cell)), ("times", ">=", int(trig[0])),
                                                          ("times", "<", int(trig[-1] + fs))]).to_pandas().times.to_numpy()
    k = np.searchsorted(trig, sp, side="right") - 1
    ok = (k >= 0) & (k < NREP * NDIR * FPD)
    k, sp = k[ok], sp[ok]
    t = (sp - trig[(k // FPD) * FPD]) / fs
    d = (k // FPD) % NDIR
    dur = np.median(trig[FPD::FPD][:NDIR] - trig[0:-FPD:FPD][:NDIR]) / fs
    edges = np.arange(0, dur + bin_s / 2, bin_s)
    H = np.stack([np.histogram(t[d == i], edges)[0] / NREP / bin_s for i in range(NDIR)])
    H = gaussian_filter1d(H, 0.8, axis=1)
    return edges[:-1] + bin_s / 2, np.clip(H - np.median(H), 0, None)


def groups(z, q):
    """Opponent cells: {combination label: [cells]}, sorted by size; plus per-cell signs."""
    signs, out = {}, {}
    for c in z.index:
        s = {l: ("ON" if z.loc[c, l] > ZP else "OFF" if z.loc[c, l] < -ZP else None) for l in L4 if q.loc[c, l] > QI}
        s = {k: v for k, v in s.items() if v}
        if "ON" in s.values() and "OFF" in s.values():
            signs[c] = s
            key = " + ".join(f"{NAME[l]} {v}" for l, v in s.items())
            out.setdefault(key, []).append(c)
    return dict(sorted(out.items(), key=lambda kv: -len(kv[1]))), signs


def panel_biphasic(ax, pc):
    """c: how biphasic each channel's centre STA is (opposite lobe within 150 ms / main lobe), RFs with QI > 10."""
    win = (LAGS >= -300) & (LAGS <= -50)
    for k, ch in enumerate(CH):
        bi = []
        for _, r in pc[(pc.channel == ch) & (pc.qi > QI)].iterrows():
            tc = np.asarray(r.tc); i = np.flatnonzero(win)[np.argmax(np.abs(tc[win]))]; sg = np.sign(tc[i])
            near = np.abs(LAGS - LAGS[i]) <= 150
            bi.append(max(0, -(sg * tc[near]).min()) / abs(tc[i]))
        bi = np.array(bi)
        ax.boxplot(bi, positions=[k], widths=0.55, showfliers=False, medianprops=dict(color=INK),
                   boxprops=dict(color=CH_C[ch]), whiskerprops=dict(color=CH_C[ch]), capprops=dict(color=CH_C[ch]))
        ax.text(k, 1.02, f"{100 * (bi > 0.5).mean():.0f}%", ha="center", fontsize=8.5, color=CH_C[ch], fontweight="bold")
    ax.axhline(0.5, color=GREY, lw=0.6, ls=":")
    ax.set_xticks(range(5), CH, fontsize=8.5); ax.set_ylim(0, 1.12)
    ax.set_ylabel("opposite lobe / main lobe")
    ax.set_title("c  Red STAs are usually biphasic\n    (% with opposite lobe > half the main lobe)", loc="left", fontsize=10)
    clean(ax)


def panel_white_speed(ax, pc):
    """d: white vs 500 nm STA peak time, same cells: 03/12 (white = separate, brighter block, 20-90 min; colour 133-230 min)
    and 15/10 (white interleaved in the colour sequence)."""
    win = (LAGS >= -300) & (LAGS <= -50)
    pk = {}
    for _, r in pc[pc.channel.isin(["white", "500"]) & (pc.qi > QI)].iterrows():
        tc = np.asarray(r.tc); i = np.flatnonzero(win)[np.argmax(np.abs(tc[win]))]; y = np.abs(tc)
        den = y[i - 1] - 2 * y[i] + y[i + 1]
        pk[(r.cell, r.channel)] = LAGS[i] + (10 * 0.5 * (y[i - 1] - y[i + 1]) / den if den != 0 else 0)
    cs = [c for (c, ch) in pk if ch == "500" and (c, "white") in pk]
    w03 = np.array([pk[(c, "white")] for c in cs]); c03 = np.array([pk[(c, "500")] for c in cs])
    d = xr.open_dataset("/mnt/mea_nas/Laura/zebrafish_15_10_2026/Phase_00/noise_analysis_colour_QI10/noise_data_v2.nc")
    t = d.time_max.values.astype(float); win2 = (t >= -300) & (t <= -30); base = (t >= -800) & (t <= -500)
    peaks = {}
    for ch in d.channel.values:
        lab = "white" if str(ch).endswith("white") else str(ch).split("led_")[1]
        q_ = d.quality.sel(channel=ch).values; S_ = d.sta_single_pixel.sel(channel=ch).values
        for i, c in enumerate(d.cell_index.values):
            if q_[i] > QI:
                k = S_[i] - np.nanmean(S_[i][base]); sd = np.nanstd(S_[i][base]) + 1e-12
                w = np.flatnonzero(win2)[np.nanargmax(np.abs(k[win2]))]
                if abs(k[w]) > 4 * sd:
                    y = np.abs(k); den = y[w - 1] - 2 * y[w] + y[w + 1]
                    peaks[(c, lab)] = t[w] + (10 * 0.5 * (y[w - 1] - y[w + 1]) / den if den != 0 else 0)
    cs15 = [c for (c, l) in peaks if l == "500" and (c, "white") in peaks]
    w15 = np.array([peaks[(c, "white")] for c in cs15]); c15 = np.array([peaks[(c, "500")] for c in cs15])
    for x0, (w_, c_, lab) in enumerate([(w03, c03, "03/12\nseparate white"), (w15, c15, "15/10\ninterleaved white")]):
        xa, xb = x0 * 2.4, x0 * 2.4 + 1
        for a_, b_ in zip(w_, c_):
            ax.plot([xa, xb], [a_, b_], color="#cccccc", lw=0.5)
        ax.plot([xa, xb], [np.median(w_), np.median(c_)], color=INK, lw=2, marker="o")
        pv = stats.wilcoxon(c_ - w_)[1]
        ptxt = f"p = {pv:.0e}" if pv < 0.001 else f"p = {pv:.1f}"
        ax.text((xa + xb) / 2, -84, lab.replace("\n", ": "), ha="center", va="top", fontsize=8, fontweight="bold")
        ax.text((xa + xb) / 2, -228, f"{np.median(w_):.0f} vs {np.median(c_):.0f} ms\nn = {len(w_)}, {ptxt}", ha="center",
                va="bottom", fontsize=7.5)
    ax.set_xticks([0, 1, 2.4, 3.4], ["white", "500", "white", "500"], fontsize=8)
    ax.set_ylim(-232, -80); ax.set_ylabel("STA peak (ms before spike)")
    ax.set_title("d  White is faster only when it is a separate,\n    brighter block (03/12), not when interleaved (15/10)",
                 loc="left", fontsize=10)
    clean(ax)


def panel_uv_sets(ax):
    """e: UV (365) RFs per colour-noise set: ON / OFF main lobe (build_09 sets_sign.pkl)."""
    s_ = pd.read_pickle(CACHE / "sets_sign.pkl")
    uv = s_[s_.led == "365"]
    tab = uv.groupby("set").sign.value_counts().unstack().fillna(0)
    x = np.arange(4)
    ax.plot(x, tab["ON"].values, "o-", color=ON_C, lw=2, label="UV ON")
    ax.plot(x, tab["OFF"].values, "o-", color=OFF_C, lw=2, label="UV OFF")
    for xi, v in zip(x, tab["ON"].values):
        ax.text(xi, v + 1.5, f"{int(v)}", ha="center", fontsize=8.5, color="#b07800")
    ax.set_xticks(x, ["A\n133-153", "B\n159-179", "C\n184-204", "D\n207-227"], fontsize=8)
    ax.set_xlabel("colour-noise set (min)"); ax.set_ylabel(f"UV RFs (n = {uv.cell.nunique()})")
    ax.legend(frameon=False, fontsize=8.5, loc="center right")
    ax.set_title("e  UV ON fades over the colour noise", loc="left", fontsize=10)
    clean(ax)


def panel_on_location(ax):
    """f: distance of the UV / red ON blob from the 500 nm OFF centre (build_10)."""
    d = pd.read_pickle(CACHE / "uv_red_on_location.pkl")
    for k, (led, col) in enumerate([("610", CH_C["610"]), ("365", CH_C["365"])]):
        v = d[d.led == led].dist_um.to_numpy()
        ax.scatter(np.full(len(v), k) + np.random.default_rng(k).uniform(-0.15, 0.15, len(v)), v, s=16, color=col,
                   alpha=0.8, edgecolor="none", zorder=3)
        ax.plot([k - 0.25, k + 0.25], [np.median(v)] * 2, color=INK, lw=2)
        g = d[d.led == led]
        ax.text(k, 268, f"median {np.median(v):.0f} µm\n{int((v <= 64).sum())}/{len(v)} on centre\nring 1 side: "
                f"{g.quadrant_share.median():.2f}", ha="center", va="bottom", fontsize=7.5, color=col)
    ax.axhspan(0, 64, color="#eeeeee", lw=0, zorder=0)
    ax.text(1.45, 32, "centre\n(≤ 64 µm)", fontsize=7, color=GREY, va="center")
    ax.set_xticks([0, 1], ["red ON", "UV ON"]); ax.set_xlim(-0.5, 1.9); ax.set_ylim(0, 320)
    ax.set_ylabel("ON blob distance from the\n500 nm OFF centre (µm)")
    ax.set_title("f  Red ON sits on the OFF centre;\n    UV ON sits beside it (mostly one side)", loc="left", fontsize=10)
    clean(ax)


def main():
    ks = np.load(CACHE / "kernel_stack.npz")
    cells_k = list(ks["cells"]); leds_k = [str(l) for l in ks["leds"]]
    p = pd.read_pickle(CACHE / "scf_pred.pkl")
    pc = p[p.scale == "centre"]
    z = pc.pivot(index="cell", columns="channel", values="lobe_z")
    q = pc.pivot(index="cell", columns="channel", values="qi")
    G, signs = groups(z, q)
    examples = []
    for key, cs in G.items():
        best = max(cs, key=lambda c: min(max(z.loc[c, l] for l, v in signs[c].items() if v == "ON"),
                                         max(-z.loc[c, l] for l, v in signs[c].items() if v == "OFF")))
        examples.append((key, best, len(cs)))
    cds = xr.open_dataset(ROOT / COLOUR_NC)
    cchan = {str(ch).split("led_")[1].split("_")[0]: ch for ch in cds.channel.values}
    wds = xr.open_dataset(ROOT / "noise_analysis_32px_white_QI10/noise_data_v2.nc")
    rec = Overview.Recording.load(ROOT / "overview")
    row = rec.dataframes["stimulus_df"].set_index("stimulus_index").loc[MB_STIM]
    trig = row.begin_fr + np.asarray(row.trigger_fr_relative)
    fs = row.sampling_freq

    n = len(examples)
    fig = plt.figure(figsize=(29, 9.6 + 3.4 * n))
    H = fig.get_figheight()

    # a: ON / OFF RFs per channel
    ax = fig.add_axes([0.05, 1 - 4.6 / H, 0.25, 3.2 / H])
    for k, ch in enumerate(CH):
        sel = q[ch] > QI
        zz = z.loc[sel, ch]
        on, off = int((zz > ZP).sum()), int((zz < -ZP).sum())
        ax.bar(k - 0.18, on, 0.34, color=ON_C, label="ON" if k == 0 else None)
        ax.bar(k + 0.18, off, 0.34, color=OFF_C, label="OFF" if k == 0 else None)
        ax.text(k, 120, f"{100 * on / max(int(sel.sum()), 1):.0f}% ON\n(n = {int(sel.sum())})", ha="center", va="bottom",
                fontsize=9, color="#b07800" if on else GREY, fontweight="bold")
    ax.set_xticks(range(5), [f"{c}" for c in CH], fontsize=9.5)
    for t, ch in zip(ax.get_xticklabels(), CH):
        t.set_color(CH_C[ch])
    ax.set_ylabel("number of RFs (QI > 10)"); ax.set_ylim(0, 140); ax.set_xlabel("channel (nm)")
    ax.legend(frameon=False, fontsize=8.5, loc="center left", bbox_to_anchor=(0, 0.62))
    ax.set_title("a  ON vs OFF RFs per channel", loc="left", fontsize=10.5, pad=24)
    clean(ax)

    # b: opponent combinations
    ax = fig.add_axes([0.42, 1 - 4.6 / H, 0.22, 3.2 / H])
    keys = list(G)
    for k, key in enumerate(keys):
        ax.barh(k, len(G[key]), color="#2e9e6a", height=0.65)
        ax.text(len(G[key]) + 0.1, k, f"{len(G[key])}", va="center", fontsize=9)
    ax.set_yticks(range(len(keys)), keys, fontsize=8.5); ax.invert_yaxis()
    ax.set_xlabel("cells"); ax.set_xlim(0, max(len(v) for v in G.values()) + 1.2)
    tally = {}
    for c, s in signs.items():
        for l, v in s.items():
            tally[(l, v)] = tally.get((l, v), 0) + 1
    ax.set_title(f"b  The {len(signs)} chromatically opponent cells (all OFF in white):\n    every ON / OFF combination",
                 loc="left", fontsize=10.5)
    clean(ax)
    lines = ["Per colour, among the opponent cells:", ""] + \
            [f"{NAME[l]:>7s} ({l} nm):  ON {tally.get((l, 'ON'), 0):2d}   OFF {tally.get((l, 'OFF'), 0):2d}" for l in L4] + \
            ["", "Red is ON in every opponent cell where it has an RF;", "green and violet are almost always the OFF partner;",
             "UV goes either way.", "", "Examples below: one cell per combination", "(the strongest opponent cell of each).", "",
             "RF maps: covariance RFs, each scaled to its own", "maximum and given the sign of its STA (red = ON,",
             "blue = OFF); one coolwarm axis; 640 um; + = RF centre;", "'weak' = STA |z| <= 3. Moving bar: background",
             "subtracted; two peaks in one direction = responses", "when the bar arrives and when it leaves."]
    fig.text(0.72, 1 - 1.0 / H, "\n".join(lines), fontsize=9, va="top", color=INK, family="monospace")

    # second row of overview panels
    for k, fn in enumerate([lambda a: panel_biphasic(a, pc), lambda a: panel_white_speed(a, pc), panel_uv_sets,
                            panel_on_location]):
        ax = fig.add_axes([0.05 + k * 0.235, 1 - 8.9 / H, 0.17, 3.0 / H])
        fn(ax)
    # example rows
    top = 1 - 9.6 / H
    rh = 3.4 / H
    for i, (key, c, nc) in enumerate(examples):
        y0 = top - (i + 1) * rh
        g = fig.add_gridspec(1, 11, left=0.05, right=0.99, top=y0 + rh - 0.55 / H, bottom=y0 + 0.4 / H, wspace=0.28,
                             width_ratios=[0.9, 0.9, 0.9, 0.9, 0.9, 0.12, 1.6, 1.9, 4.0, 4.0, 2.1])
        loc = pc[pc.cell == c].iloc[0]
        cx = (int(loc.x) * 16 + 8 - 500) * 2.0            # RF centre in um (kernel block -> stimulus frame, 2 um pixels)
        cy = (int(loc.y) * 16 + 8 - 400) * 2.0
        for j, ch in enumerate(CH):
            ax = fig.add_subplot(g[0, j])
            ds_, chan = (wds, wds.channel.values[0]) if ch == "white" else (cds, cchan[ch])
            m = ds_.cm_most_important.sel(cell_index=c, channel=chan, x=slice(cx - 320, cx + 320),
                                          y=slice(cy - 320, cy + 320)).values
            zc = z.loc[c, ch]
            cmap = plt.get_cmap("coolwarm").copy(); cmap.set_bad("#f2f2f2")
            if np.isfinite(m).any() and np.nanmax(np.abs(m)) > 0:
                ax.imshow(np.sign(zc) * m / np.nanmax(np.abs(m)), cmap=cmap, vmin=-1, vmax=1, interpolation="nearest",
                          extent=[-320, 320, 320, -320])
            else:                                   # the RF pipeline stores no covariance map below QI 10
                ax.imshow(np.full((2, 2), np.nan), cmap=cmap, vmin=-1, vmax=1, extent=[-320, 320, 320, -320])
                ax.text(0.5, 0.5, f"QI {q.loc[c, ch]:.1f} < 10\nno covariance RF", transform=ax.transAxes, ha="center",
                        va="center", fontsize=7.5, color=GREY)
            if np.isfinite(m).any() and np.nanmax(np.abs(m)) > 0:
                ax.plot(0, 0, "+", color=INK, ms=5, mew=0.7)
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_color(CH_C[ch]); sp.set_linewidth(1.5)
            sign = ("ON" if zc > 0 else "OFF") + ("" if abs(zc) > ZP else " (weak)")
            qtxt = f"QI {q.loc[c, ch]:.0f}" + (" < 10" if q.loc[c, ch] < QI else "")
            ax.set_title(f"{ch}{'' if ch == 'white' else ' nm'}: {sign}\n{qtxt}", fontsize=8, color=CH_C[ch], pad=3)
            if j == 0:
                ax.text(0, 1.45, f"{key}  ({nc} cell{'s' if nc > 1 else ''}) - example: cell {c}", transform=ax.transAxes,
                        fontsize=10, fontweight="bold", color=INK)
        ax = fig.add_subplot(g[0, 6])
        S = ks["sta"][cells_k.index(c)]
        yy_, xx_ = np.ogrid[:S.shape[2], :S.shape[3]]
        disk = np.hypot(yy_ - int(loc.y), xx_ - int(loc.x)) * 32 <= 64
        for ch in CH:
            if q.loc[c, ch] < QI:                       # only channels with an RF (QI >= 10)
                continue
            ax.plot(LAGS, S[leds_k.index(ch)][:, disk].mean(1), color=CH_C[ch], lw=1.8 if ch == "white" else 1.2)
        ax.axhline(0, color=GREY, lw=0.6); ax.axvline(0, color=GREY, lw=0.6)
        ax.tick_params(labelsize=7)
        if i == 0:
            ax.set_title("STA at the RF centre (up = ON;\nchannels with QI >= 10)", fontsize=9.5, loc="left", pad=8)
        if i == n - 1:
            ax.set_xlabel("time before spike (ms)", fontsize=8)
        clean(ax)
        # overlay: spatial arrangement of every channel's STA (QI >= 10): 50% contour at its own peak, ON solid, OFF dashed
        ax = fig.add_subplot(g[0, 7])
        HALF_B = 10
        for ch in CH:
            if q.loc[c, ch] < QI:
                continue
            k_ = uniform_filter(S[leds_k.index(ch)], size=(1, 2, 2))
            lag_i = int(np.argmin(np.abs(LAGS - pc[(pc.cell == c) & (pc.channel == ch)].iloc[0].lobe_lag)))
            m_ = np.pad(k_[lag_i], HALF_B, constant_values=np.nan)[int(loc.y):int(loc.y) + 2 * HALF_B + 1,
                                                                   int(loc.x):int(loc.x) + 2 * HALF_B + 1]
            sg = np.sign(z.loc[c, ch])
            if not np.isfinite(m_).any():
                continue
            ext = np.nanmax(sg * m_)
            if ext > 0:
                xs_ = (np.arange(m_.shape[1]) - HALF_B) * 32; ys_ = (np.arange(m_.shape[0]) - HALF_B) * 32
                ax.contour(xs_, ys_, np.nan_to_num(sg * m_), levels=[0.5 * ext], colors=[CH_C[ch]],
                           linewidths=1.8 if ch == "white" else 1.3, linestyles="solid" if sg > 0 else "dashed")
        ax.plot(0, 0, "+", color=INK, ms=6)
        ax.set_xlim(-320, 320); ax.set_ylim(320, -320); ax.set_aspect("equal")
        ax.set_xticks([-300, 0, 300]); ax.set_yticks([-300, 0, 300]); ax.tick_params(labelsize=6)
        if i == 0:
            ax.set_title("STA overlay (µm; solid ON,\ndashed OFF; 50% contours)", fontsize=9.5, loc="left", pad=8)
        clean(ax)
        for col_i, (stim, reps, dur, title) in enumerate(
                [(16, [1, 2, 3, 4], 32, "scf, 230 min: PSTH + raster (repeats 2-5)"),
                 (17, [0, 1, 2], 40, "csteps, 232 min: PSTH + raster (3 repeats)")]):
            sub = g[0, 8 + col_i].subgridspec(2, 1, height_ratios=[1, 0.9], hspace=0.06)   # 8, 9
            a_p, a_r = fig.add_subplot(sub[0, 0]), fig.add_subplot(sub[1, 0])
            x = rec.get_spikes_triggered([{"stimulus_index": stim, "cell_index": int(c)}])
            x = x.to_pandas() if hasattr(x, "to_pandas") else x
            for a in (a_p, a_r):
                if stim == 16:
                    for k2, col in enumerate(WL_COLOUR):
                        a.axvspan(4 * k2, 4 * k2 + 2, color=col, alpha=0.15, lw=0)
                else:
                    for k2, cc in enumerate(CON):
                        a.axvspan(2 * k2, 2 * k2 + 2, color=str(0.5 + 0.5 * cc / 100), alpha=0.3, lw=0)
                a.set_xlim(0, dur)
            t, h = psth(rec, stim, c, reps, dur)
            a_p.plot(t, h, color=INK, lw=1)
            a_p.set_ylim(bottom=0); a_p.tick_params(labelsize=6.5); a_p.set_xticks([])
            a_p.set_ylabel("Hz", fontsize=7.5)
            for k3, r in enumerate(reps):
                tt_ = x[x.repeat == r].times_triggered.to_numpy(float)
                a_r.vlines(tt_[tt_ <= dur], len(reps) - k3 - 0.9, len(reps) - k3 - 0.1, color=INK, lw=0.3)
            a_r.set_ylim(0, len(reps)); a_r.set_yticks([len(reps) - k3 - 0.5 for k3 in range(len(reps))],
                                                       [str(r + 1) for r in reps], fontsize=6)
            a_r.tick_params(axis="x", labelsize=7)
            a_r.set_ylabel("repeat", fontsize=7)
            if i == 0:
                a_p.set_title(title, fontsize=9.5, loc="left", pad=14)
                if stim == 16:
                    for k2, w in enumerate(WL):
                        a_p.text(4 * k2 + 1, 1.0, str(w), transform=a_p.get_xaxis_transform(), ha="center", va="bottom",
                                 fontsize=7, color=WL_COLOUR[k2])
            if i == n - 1:
                a_r.set_xlabel("time (s)", fontsize=8)
            for a in (a_p, a_r):
                for sp in ("top", "right"):
                    a.spines[sp].set_visible(False)
        ax = fig.add_subplot(g[0, 10])
        tt, Hm = moving_bar(trig, fs, c)
        step = Hm.max() * 1.05 + 1e-9
        for di in range(NDIR):
            ax.plot(tt, Hm[di] + (NDIR - 1 - di) * step, color=INK, lw=0.9)
        ax.set_yticks([(NDIR - 1 - di) * step for di in range(NDIR)], MB_DIRS, fontsize=6.5)
        ax.set_xlim(0, tt[-1]); ax.tick_params(axis="x", labelsize=7)
        ax.text(1, 1.0, f"line spacing = {step:.0f} Hz", transform=ax.transAxes, ha="right", va="bottom", fontsize=6.5, color=GREY)
        if i == 0:
            ax.set_title("moving bar, 10 min (per direction)", fontsize=9.5, loc="left", pad=14)
        if i == n - 1:
            ax.set_xlabel("time in sweep (s)", fontsize=8)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)

    fig.suptitle("03/12/2026: white vs colour RFs - colour RFs reveal red / UV ON inputs that the white RF never shows",
                 x=0.05, ha="left", fontsize=13)
    save(fig, "fig_F13_white_vs_colour_summary", "F_white_vs_colour_prediction")
    print([(k, c) for k, c, _ in examples])


if __name__ == "__main__":
    main()
