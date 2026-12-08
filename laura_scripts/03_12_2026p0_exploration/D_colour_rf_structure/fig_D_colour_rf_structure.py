"""
Figure D - RF polarity and colour structure (32px white noise 20-90 min; colour noise sets A-D pooled 133-230 min).

a  STA polarity: white noise RFs are OFF in almost every cell; the colour noise has ON RFs (mostly 610 / 365 nm)
b  RF centre position: white vs each colour (same cells, centres from the RF pipeline)
c  Where is the ON input? Cells with a 500 nm OFF centre: OFF at the centre, ON at the centre, ON only in the ring
   60-250 um out, per stimulus (significance vs 40 random far-away spots, 95th percentile)
d  Cell 166: OFF centre (+) and a UV/violet ON patch (x) ~250 um away, white / 500 / 365 nm maps
e  Cell 166: STA in the centre and in the ON patch per stimulus
f  Cell 38, white moving bar (10 min): ON as the bar enters the surround, OFF as it leaves the centre

8 Dec 2026: colour results use sets A-D pooled (set A only on 7 Dec).
Reads CACHE: rf_white.pkl, rf_colour_sign.pkl, uv_ring.pkl (build_03) + STA kernels of cell 166 and the bar file.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import hdf5plugin  # noqa: F401  (needed to read the compressed stimulus files)
import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import xarray as xr
from polarspike import Overview
from scipy.ndimage import gaussian_filter
from scipy.stats import fisher_exact, wilcoxon

from config import (CACHE, COLOUR_A, COLOUR_NC, FS, GREY, GRID, INK, OFF_C, ON_C, ONOFF_C, ROOT, STIMULI, WHITE_32PX, clean, save)

SUB = "D_colour_rf_structure"
LEDS = ["610", "500", "420", "365"]
LED_C = {"white": "#333333", "610": "red", "500": "darkcyan", "420": "indigo", "365": "#5b2c83"}
T = (np.arange(100) - 80) * 10          # kernel bins -> ms from spike
TW = (np.arange(55, 76) - 80) * 10      # window used in uv_ring.pkl


def classify(z, nullmax):
    """ON = bright lobe beats the 95th percentile of the far-away spots and comes after any significant OFF lobe."""
    th = np.quantile(nullmax, .95)
    i_on, i_off = np.argmax(z), np.argmin(z)
    on, off = z[i_on] > th, z[i_off] < -th
    return on and (not off or i_on > i_off), off


def kernel(folder, c):
    k = np.load(ROOT / folder / f"cell_{c}/kernel.npy").astype(np.float32)
    return k - k.mean(0, keepdims=True)


def main():
    fig = plt.figure(figsize=(21, 12.5))
    gs = fig.add_gridspec(2, 6, hspace=.42, wspace=.5)

    # a polarity
    W = pd.read_pickle(CACHE / "rf_white.pkl")
    S = pd.read_pickle(CACHE / "rf_colour_sign.pkl")
    S = S[S.good]
    a = fig.add_subplot(gs[0, :2])
    names = ["white"] + LEDS
    on = [int((W.sign == "ON").sum())] + [int(((S.led == int(l)) & (S.sign == "ON")).sum()) for l in LEDS]
    off = [int((W.sign == "OFF").sum())] + [int(((S.led == int(l)) & (S.sign == "OFF")).sum()) for l in LEDS]
    fr_on = np.array(on) / (np.array(on) + np.array(off))
    a.bar(range(5), 1 - fr_on, .7, color=OFF_C, label="OFF RF")
    a.bar(range(5), fr_on, .7, bottom=1 - fr_on, color=ON_C, label="ON RF")
    for i in range(5):
        a.text(i, 1.02, f"{on[i]} ON / {off[i]} OFF", ha="center", fontsize=8)
    a.set_xticks(range(5)); a.set_xticklabels(["32px white\n(20-90 min)"] + [f"{l} nm\n(133-230 min)" for l in LEDS])
    a.set_ylim(0, 1.1); a.set_ylabel("fraction of RFs (QI > 10)"); clean(a)
    a.set_title("a  STA polarity (blue = OFF, amber = ON): white-noise RFs are all OFF;\nthe colour noise has ON RFs, most often at 365 nm (UV)")

    # b centre positions
    w = xr.open_dataset(ROOT / "noise_analysis_32px_white_QI10/noise_data_v2.nc")
    cds = xr.open_dataset(ROOT / COLOUR_NC)
    shift = np.array([(w.x.size - cds.x.size) / 2, (w.y.size - cds.y.size) / 2])      # the two canvases are padded differently
    pw = w.positions.isel(channel=0).values.astype(float) - shift
    qw = w.quality.isel(channel=0).values
    pc, qc = cds.positions.values.astype(float), cds.quality.values
    um = float(w.x[1] - w.x[0])
    a = fig.add_subplot(gs[0, 2:4])
    dist = {}
    for j, l in enumerate(LEDS):
        ok = (qw > 10) & (qc[:, j] > 10)
        dist[l] = (ok, np.hypot(*(pw - pc[:, :, j]).T) * um)
        v = dist[l][1][ok]
        a.boxplot(v, positions=[j], widths=.5, showfliers=False, medianprops=dict(color=INK))
        a.scatter(np.full(len(v), j) + np.random.default_rng(j).uniform(-.15, .15, len(v)), v, s=10, color=LED_C[l], alpha=.7)
        a.text(j, -12, f"n = {ok.sum()}", ha="center", fontsize=8)
    txt = []
    for l in ("610", "365"):
        j = LEDS.index(l)
        ok = (qw > 10) & (qc[:, 1] > 10) & (qc[:, j] > 10)
        d5, dj = dist["500"][1][ok], dist[l][1][ok]
        txt.append(f"white-500 {np.median(d5):.0f} vs white-{l} {np.median(dj):.0f} um (same {ok.sum()} cells, p = {wilcoxon(d5, dj).pvalue:.2g})")
    a.set_xticks(range(4)); a.set_xticklabels([f"{l} nm" for l in LEDS]); a.set_ylim(-20, 200)
    a.set_ylabel("distance from the white-noise RF centre (um)"); a.grid(axis="y", color=GRID, lw=.6); clean(a)
    a.set_title("b  White RF centres sit closest to the 500 / 420 nm centres\n" + "\n".join(txt), fontsize=9)

    # c ring test
    U = pd.read_pickle(CACHE / "uv_ring.pkl")
    rows = []
    for _, r in U.iterrows():
        c_on, c_off = classify(r.dz, r.null_dmax)
        g_on, _ = classify(r.gz, r.null_gmax)
        rows.append(dict(led=r.led, centre_off=c_off, centre_on=c_on, ring_only=g_on and not c_on))
    R = pd.DataFrame(rows).groupby("led").mean().reindex(["white"] + LEDS)
    n = U.cell.nunique()
    k365, k500 = int(round(R.loc["365", "ring_only"] * n)), int(round(R.loc["500", "ring_only"] * n))
    p = fisher_exact([[k365, n - k365], [k500, n - k500]])[1]
    a = fig.add_subplot(gs[0, 4:])
    for k, (col, lab, colr) in enumerate([("centre_off", "OFF at the 500 nm centre", OFF_C), ("centre_on", "ON at the centre", ONOFF_C),
                                          ("ring_only", "ON only in the ring (60-250 um)", ON_C)]):
        a.bar(np.arange(5) + (k - 1) * .27, R[col], .25, color=colr, label=lab)
    a.axhline(.05, color=GREY, ls=":", lw=1)
    a.set_xticks(range(5)); a.set_xticklabels(["white"] + [f"{l} nm" for l in LEDS]); a.set_ylim(0, 1.3)
    a.set_ylabel(f"fraction of {n} cells with a 500 nm OFF RF"); a.legend(frameon=False, fontsize=8, loc="upper center", ncol=2); clean(a)
    k610 = int(round(R.loc["610", "ring_only"] * n)); k420 = int(round(R.loc["420", "ring_only"] * n))
    a.set_title(f"c  ON input only in the ring around the 500 nm OFF centre\nring-only ON: 365 nm {k365}/{n}, 420 nm {k420}/{n}, 610 nm {k610}/{n}"
                f" vs 500 nm {k500}/{n} (365 vs 500 p = {p:.2g}); dotted = chance")

    # d, e cell 166
    c, (y, x) = 166, (350, 27)
    K = {"white": kernel(WHITE_32PX, c), "500": kernel(COLOUR_A["500"], c), "420": kernel(COLOUR_A["420"], c), "365": kernel(COLOUR_A["365"], c)}
    yy, xx = np.ogrid[:800, :1000]
    rr = np.hypot(yy - y, xx - x)
    om = gaussian_filter(K["white"][68:72].mean(0), 10)
    om[(rr < 60) | (rr > 250)] = -np.inf
    oy, ox = np.unravel_index(np.argmax(om), om.shape)
    H = 220
    ys, xs = slice(y - H, y + H), slice(0, 2 * H)
    for j, (led, L) in enumerate([("white", 70), ("500", 65), ("365", 68)]):
        a = fig.add_subplot(gs[1, j])
        m = gaussian_filter(K[led][L], 4)[ys, xs]
        v = np.abs(m).max()
        a.imshow(m, cmap="RdBu_r", vmin=-v, vmax=v)
        a.plot(x - xs.start, y - ys.start, "+", color="k", ms=10, mew=1.5)
        a.plot(ox - xs.start, oy - ys.start, "x", color=ON_C, ms=10, mew=2.5)
        a.set_xticks([]); a.set_yticks([])
        a.set_title(("d  Cell 166: " if j == 0 else "") + f"{led}{' nm' if led != 'white' else ' noise'}, {T[L]} ms\n"
                    + ("red = brighter, blue = darker before spike" if j == 0 else ""), fontsize=9)
    cen, pat = rr < 30, np.hypot(yy - oy, xx - ox) < 30
    for j, (mask, name) in enumerate([(cen, "OFF centre (+)"), (pat, f"ON patch (x, {2 * np.hypot(oy - y, ox - x):.0f} um away)")]):
        a = fig.add_subplot(gs[1, 3]) if j == 0 else a
        for led, k in K.items():
            tc = k[:, mask].mean(1)
            a.plot(T, tc / tc[:30].std(), color=LED_C[led], lw=1.6 if led in ("white", "365") else 1, ls="-" if j == 0 else "--",
                   label=f"{led}{' nm' if led != 'white' else ''}" if j == 0 else None)
    a.axhline(0, color=GREY, lw=.8); a.axvline(0, color=GREY, ls=":"); a.set_xlim(-400, 100); a.set_ylim(-55, 40)
    a.set_xlabel("time from spike (ms)"); a.set_ylabel("STA (z vs pre-spike part)"); a.legend(frameon=False, fontsize=7.5, loc="lower left"); clean(a)
    a.set_title("e  Cell 166: centre (solid) is OFF, mostly 500 nm;\npatch (dashed) is ON in white, 420 and 365 nm", fontsize=9)

    # f cell 38 moving bar
    f = h5py.File(STIMULI / "moving_bar_bigger_1000x800.h5", "r")
    dirs = [d.decode() for d in f["Directions"][:]]
    s0, cnt = f["Direction_Start_Frame"][:], f["Direction_Frame_Count"][:]
    u = U[(U.cell == 38)].iloc[0]
    cy, cx = int(u.y), int(u.x)
    st = Overview.Recording.load(ROOT / "overview").stimulus_df.query("stimulus_index==3").iloc[0]
    trig = st.begin_fr + np.asarray(st.trigger_fr_relative)
    n_fr = 2992
    nrep = len(trig) // n_fr
    dt = np.median(np.diff(trig)) / FS
    sp = pq.read_table(ROOT / "alldata.parquet", filters=[("cell_index", "==", 38), ("times", ">=", int(trig[0])),
                                                          ("times", "<=", int(trig[-1]) + FS)]).to_pandas().times.values
    counts = np.zeros(n_fr)
    for kk in range(nrep):
        tr = trig[kk * n_fr:(kk + 1) * n_fr + 1]
        fr = np.searchsorted(tr, sp, side="right") - 1
        counts += np.bincount(fr[(fr >= 0) & (fr < n_fr)], minlength=n_fr)[:n_fr]
    rate = gaussian_filter(counts / nrep / dt, 2)
    covered = f["Noise"][:, cy, cx] > 0
    a = fig.add_subplot(gs[1, 4:])
    for j, dname in enumerate(["left_to_right", "right_to_left"]):
        d = dirs.index(dname)
        s, e = s0[d], s0[d] + cnt[d]
        on = np.where(covered[s:e])[0]
        t = (np.arange(e - s) - on[0]) * dt * 1000          # ms from the bar reaching the centre
        a.plot(t, rate[s:e] + j * 0, color=[OFF_C, "#0b2f5e"][j], lw=1.6, label=dname.replace("_", " "))
        a.axvspan(0, (on[-1] - on[0]) * dt * 1000, color=GREY, alpha=.15 if j == 0 else 0, lw=0)
    a.set_xlim(-800, 1200); a.set_xlabel("time from the bar's leading edge reaching the OFF centre (ms)")
    a.set_ylabel("rate (Hz, 9 repeats)"); a.legend(frameon=False, fontsize=8); clean(a)
    a.text(-700, a.get_ylim()[1] * .9, "ON: bar enters\nthe surround", fontsize=8.5, color=INK)
    a.text(520, a.get_ylim()[1] * .9, "OFF: bar leaves\nthe centre", fontsize=8.5, color=INK)
    a.set_title("f  Cell 38, white bar (200 um, 480 um/s) at 10 min: a peak before the bar reaches the\n"
                "centre (ON surround) and one after it leaves (OFF centre); grey = bar over the centre", fontsize=9)

    fig.suptitle("Figure D  03/12/2026: RF polarity and colour structure. Mid-wavelength OFF centres with short-wavelength ON input beside them "
                 "(colour noise sets A-D pooled)", fontsize=12, x=.01, ha="left")
    fig.subplots_adjust(left=.05, right=.99, top=.89, bottom=.07)
    save(fig, "fig_D_colour_rf_structure", SUB)


if __name__ == "__main__":
    main()
