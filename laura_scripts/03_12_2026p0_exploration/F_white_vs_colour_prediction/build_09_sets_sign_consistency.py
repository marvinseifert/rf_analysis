"""
Is the direction (ON / OFF) of each colour STA the same in every colour-noise set (A 133-153, B 159-179, C 184-204,
D 207-227 min)? (8 Dec 2026, Laura.)

For every cell x LED with a pooled colour RF (QI > 10 in noise_analysis_colour_ABCD_QI10), per set: the set's own kernel
(A_/B_/C_/D_..._colour_led_<nm>_idx_12..15), summed within 64 um of the RF centre (the location used in build_06), mean
removed; main lobe = largest |value| in -300..-50 ms; z = lobe / SD of the same sum at -800..-500 ms (well before the
spike). Only a small crop around the RF centre is read from each memory-mapped kernel.
Sign per set: ON (z > 3), OFF (z < -3) or unclear. Pooled sign: scf_pred.pkl (centre scale).

Output: CACHE/sets_sign.pkl (one row per cell x LED x set: z, lag, sign) and a printed summary.
Resumable: one part file per cell x LED in CACHE/sets_sign/; stops starting new pairs after 8 min - re-run until it
prints the summary.
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from config import CACHE, ROOT

L4 = ["610", "500", "420", "365"]
SETS = {"A": 12, "B": 13, "C": 14, "D": 15}
R_PX = 32                          # 64 um at 2 um per kernel pixel
T_LAGS = -800 + 10 * np.arange(100)
WIN = (T_LAGS >= -300) & (T_LAGS <= -50)
BASE = (T_LAGS >= -800) & (T_LAGS <= -500)
ZP = 3


def main():
    p = pd.read_pickle(CACHE / "scf_pred.pkl")
    pc = p[p.scale == "centre"]
    pairs = pc[pc.channel.isin(L4) & (pc.qi > 10)]
    part = CACHE / "sets_sign"
    part.mkdir(exist_ok=True)
    t_start = time.time()
    print(len(pairs), "cell x LED pairs with a pooled colour RF", flush=True)
    yy, xx = np.ogrid[-R_PX:R_PX + 1, -R_PX:R_PX + 1]
    disk = np.hypot(yy, xx) <= R_PX
    for _, r in pairs.iterrows():
        f_out = part / f"cell_{r.cell}_{r.channel}.pkl"
        if f_out.exists():
            continue
        if time.time() - t_start > 480:
            print("time limit, re-run to continue", flush=True)
            return
        rows = []
        cy, cx = int(r.y) * 16 + 8, int(r.x) * 16 + 8            # kernel pixel of the RF centre
        for s, idx in SETS.items():
            f = ROOT / f"{s}_32px_15Hz_20mins_shuffle_x4_colour_led_{r.channel}_idx_{idx}" / f"cell_{r.cell}" / "kernel.npy"
            if not f.exists():
                rows.append(dict(cell=r.cell, led=r.channel, set=s, z=np.nan, lag=np.nan, sign="no kernel"))
                continue
            k = np.load(f, mmap_mode="r")
            y0, x0 = max(0, cy - R_PX), max(0, cx - R_PX)
            crop = np.asarray(k[:, y0:cy + R_PX + 1, x0:cx + R_PX + 1], dtype=np.float64)
            dsk = disk[(y0 - (cy - R_PX)):(y0 - (cy - R_PX)) + crop.shape[1], (x0 - (cx - R_PX)):(x0 - (cx - R_PX)) + crop.shape[2]]
            tc = crop[:, dsk].sum(1)
            tc = tc - tc[BASE].mean()
            sd = tc[BASE].std() + 1e-12
            i = np.flatnonzero(WIN)[np.argmax(np.abs(tc[WIN]))]
            z = tc[i] / sd
            rows.append(dict(cell=r.cell, led=r.channel, set=s, z=z, lag=T_LAGS[i],
                             sign="ON" if z > ZP else "OFF" if z < -ZP else "unclear"))
        pd.DataFrame(rows).to_pickle(f_out)
    d = pd.concat([pd.read_pickle(part / f"cell_{r.cell}_{r.channel}.pkl") for _, r in pairs.iterrows()], ignore_index=True)
    pooled = pc.set_index(["cell", "channel"]).lobe_z
    d["pooled"] = ["ON" if pooled[(c, l)] > ZP else "OFF" if pooled[(c, l)] < -ZP else "unclear" for c, l in zip(d.cell, d.led)]
    d.to_pickle(CACHE / "sets_sign.pkl")

    print("\nper cell x LED: do the sets with a clear lobe agree?")
    for l in L4 + ["all"]:
        x = d if l == "all" else d[d.led == l]
        g = x.groupby(["cell", "led"])
        res = []
        for (c, ll), gg in g:
            clear = gg[gg.sign.isin(["ON", "OFF"])].sign
            res.append(dict(pooled=gg.pooled.iloc[0], n_clear=len(clear), agree=clear.nunique() <= 1,
                            flips=clear.nunique() > 1, same_as_pooled=(clear == gg.pooled.iloc[0]).all() if len(clear) else np.nan))
        R = pd.DataFrame(res)
        print(f"  {l:>4}: {len(R)} pairs | clear in all 4 sets: {(R.n_clear == 4).sum()} | sets disagree (ON in one, OFF in "
              f"another): {R.flips.sum()} | pooled ON: {(R.pooled == 'ON').sum()}, of these flip: {R[R.pooled == 'ON'].flips.sum()}")
    flips = []
    for (c, ll), gg in d.groupby(["cell", "led"]):
        clear = gg[gg.sign.isin(["ON", "OFF"])]
        if clear.sign.nunique() > 1:
            flips.append((c, ll, gg.pooled.iloc[0], " ".join(f"{a}:{b}({z:+.1f})" for a, b, z in zip(gg.set, gg.sign, gg.z))))
    print("\ncell x LED where the sets disagree:")
    for f_ in flips:
        print("  cell", f_[0], f_[1], "nm, pooled", f_[2], "|", f_[3])


if __name__ == "__main__":
    main()
