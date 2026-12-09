"""
15/10/2026: independent re-computation of the colour STAs at each cell's RF centre, per 20-min repeat (9 Dec 2026).
Not the RF pipeline: stimulus value (+1 bright / -1 dark) of the 32 px checker at the RF centre, read from the noise file
(32px_15Hz_20mins_shuffle_x4.h5, 18000 frames, played x4 with colours white, 610, 500, 420 switching every 900 frames),
averaged over the frames before each spike (frame-resolution STA, lag 0..12 frames = 0..800 ms), only spikes whose
12-frame window lies inside one colour block. RF centre = peak of the pipeline's 500 nm kernel (white if no 500 RF).
Cells: the 11 opponent cells (420 opposite to 500/white in the pipeline) + 6 cells with 500/white RFs only.
Output: Box Figures/rf_analysis/chromatic_RFs/check_15_10_420/independent_sta_by_repeat.png + printed signs.
"""
from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401
import matplotlib.pyplot as plt
import numpy as np
import pyarrow.parquet as pq
from polarspike import Overview

ROOT = Path("/mnt/mea_nas/Laura/zebrafish_15_10_2026/Phase_00")
NOISE = "/mnt/mea_nas/Laura/stimuli/stimuli_Oct_2026/32px_15Hz_20mins_shuffle_x4.h5"
OUT = Path("/home/laura/Box/SUSSEX/Experiments/Zebrafish/Figures/rf_analysis/chromatic_RFs/check_15_10_420")
ORDER = ["white", "610", "500", "420"]
COL = {"white": "black", "610": "red", "500": "green", "420": "blue"}
OPP = [14, 209, 272, 267, 55, 42]
L = 12
FS = 20000


def rf_centre(c):
    for ch in ("led_500", "white"):
        k = ROOT / f"32px_15Hz_20mins_shuffle_x4_{ch}_idx_5" / f"cell_{c}" / "kernel.npy"
        if k.exists():
            K = np.load(k, mmap_mode="r")
            m = np.abs(np.asarray(K[62:78], np.float32) - np.asarray(K[:20], np.float32).mean(0)).mean(0)
            return np.unravel_index(np.argmax(m), m.shape)


def main():
    import xarray as xr
    d = xr.open_dataset(ROOT / "noise_analysis_colour_QI10/noise_data_v2.nc")
    q = d.quality.to_pandas()
    q.columns = [str(c).split("x4_")[1] for c in q.columns]
    opp = [int(c) for c in q.index if q.loc[c, "led_420"] > 10]
    one = [int(c) for c in q.sort_values("led_500", ascending=False).index if q.loc[c, "led_420"] <= 10][:6]
    cells = opp + one
    st = Overview.Recording.load(ROOT / "overview").stimulus_df
    r = st.query("stimulus_index==5").iloc[0]
    trig = r.begin_fr + np.asarray(r.trigger_fr_relative)
    sp = pq.read_table(ROOT / "alldata.parquet", columns=["cell_index", "times"],
                       filters=[("times", ">=", int(trig[0])), ("times", "<", int(trig[-1]))]).to_pandas()
    res = {}
    with h5py.File(NOISE, "r") as h:
        N = h["Noise"]
        for c in cells:
            y, x = rf_centre(c)
            p = np.where(N[:, y, x] > 127, 1.0, -1.0)
            t = sp[sp.cell_index == c].times.values
            k = np.searchsorted(trig, t, side="right") - 1
            f = k % 18000; rep = k // 18000
            blk_start = (f // 900) * 900
            ok = (f - L >= blk_start) & (k < 4 * 18000)
            colour = np.array(ORDER)[(f // 900) % 4]
            out = {}
            for col in ORDER:
                for rr in range(4):
                    sel = ok & (colour == col) & (rep == rr)
                    if sel.sum() < 30:
                        continue
                    sta = np.array([p[f[sel] - lag].mean() for lag in range(L + 1)])
                    out[(col, rr)] = (sta, int(sel.sum()))
            res[c] = (out, (y, x))
            print(c, "done", flush=True)
    fig, axs = plt.subplots(3, 6, figsize=(20, 10.5))
    lags_ms = np.arange(L + 1) * 1000 / 15
    for ax, c in zip(axs.flat, cells):
        out, (y, x) = res[c]
        for (col, rr), (sta, n) in out.items():
            if col == "610":
                continue
            ax.plot(-lags_ms, sta, color=COL[col], lw=1, alpha=0.35 + 0.15 * rr)
        ax.axhline(0, color="#ccc"); ax.set_xlim(-800, 0)
        signs = []
        for col in ("white", "500", "420"):
            s = [np.sign(out[(col, rr)][0][1:5][np.argmax(np.abs(out[(col, rr)][0][1:5]))]) for rr in range(4) if (col, rr) in out]
            signs.append(f"{col}: " + "".join("+" if v > 0 else "-" for v in s))
        ax.set_title(f"cell {c} {'(420 RF)' if c in opp else '(no 420 RF)'}\n" + "  ".join(signs), fontsize=8.5)
        ax.tick_params(labelsize=7)
    for ax in axs.flat[len(cells):]:
        ax.axis("off")
    fig.supxlabel("time before spike (ms)"); fig.supylabel("stimulus at RF centre before spikes (+1 bright, -1 dark)")
    fig.suptitle("15/10/2026: STAs recomputed independently at the RF centre, each of the 4 repeats as a separate line "
                 "(black white, green 500, blue 420; signs per repeat in titles)", fontsize=12)
    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "independent_sta_by_repeat.png", dpi=110)
    for c in cells:
        out, _ = res[c]
        line = []
        for col in ("white", "500", "420"):
            s = [out[(col, rr)][0][1:5][np.argmax(np.abs(out[(col, rr)][0][1:5]))] for rr in range(4) if (col, rr) in out]
            line.append(f"{col} " + " ".join(f"{v:+.2f}" for v in s))
        print(c, "|", " | ".join(line))
    print("saved")


if __name__ == "__main__":
    main()
