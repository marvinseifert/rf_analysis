"""
Colour of the STA SURROUND vs the colour of P1 / P2a / P2b (16 Dec 2026, Laura): is the ON surround blue-green without
red, like the late ON peaks? Which colour's surround predicts P2b?

03/12 colour noise (32 px; ONE LED at a time, switching every 900 frames: 610, 500, 420, 365, 365, 413, 500, 610 per
file, so each colour STA comes from DIFFERENT spikes (the LED blocks): z units are only roughly comparable between LEDs
(similar time per LED, but firing differs between blocks); sets A-D pooled, 133-230 min). Cells: the OFF-centre white RFs used everywhere
(fig_surround_split_all_presentations.rf_cells, n 61). ALL four colour kernels are read for every cell (also where the
pipeline QI <= 10, so weak channels are not dropped), centred on the white pipeline centre, 16 um blocks, z-scored per
channel by its own -800..-500 ms SD (fig_ring_structure_03_12.read_blocks).
Per cell and LED (z units, -300..-30 ms): centre OFF = -min of the 0-48 um ring; centre ON = max of 0-48 um;
  surround ON = max of 112-240 um; surround OFF = -min of 112-240 um; surround ON time.
Compared with the scf spectra of P1, P2a (start) and P2b (92 min) of the strongest-surround third (p2b_spectrum.csv,
LEDs 610 / 500 / 413 (= '420') / 365) and correlated per cell with P1 / P2a / P2b (three_on_peaks_cells.csv: fixed
windows; P2b = 92-95 min after white noise) and with the late peak at 229-232 min (after this colour noise;
single_cells.csv, cross-validated amplitude).
Output: Box .../second_on_peak_survey/colour_surround_03_12.png + .csv; cache Phase_00/exploration_cache/colour_surround_all.npz
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fig_ring_structure_03_12 as r03  # noqa: E402
from fig_ring_structure_03_12 import LAGS, radius_map, read_blocks, ring_courses  # noqa: E402
from fig_surround_split_all_presentations import OUT, rf_cells  # noqa: E402

LEDS = ["610", "500", "420", "365"]
LED_C = {"610": "#d62728", "500": "#2ca02c", "420": "#1f3fbf", "365": "#8e44ad"}
SCF_LED = {"610": 610, "500": 500, "420": 413, "365": 365}
CACHE = r03.CACHE / "colour_surround_all.npz"
RR = radius_map()
SEARCH = (LAGS >= -300) & (LAGS <= -30)


def build(cells):
    src = r03.sources()
    w, wname = src["white"][0], src["white"][1]
    store = dict(np.load(CACHE)) if CACHE.exists() else {}
    for c in cells:
        x_um, y_um = r03.position_um(w, wname, c)
        for led in LEDS:
            key = f"{c}_{led}"
            if key in store:
                continue
            d, name, kdir, border = src[led]
            cx, cy = r03.um_to_kernel_px(d, border, x_um, y_um)
            kp = kdir / f"cell_{c}" / "kernel.npy"
            if not kp.exists():
                continue
            z = read_blocks(kp, cx, cy)[0]
            store[key] = np.stack(ring_courses(z, RR, [(0, 48), (48, 112), (112, 240)])).astype(np.float32)
        np.savez(CACHE, **store)
    return store


def main():
    sur_white = rf_cells("03/12")
    cells = sorted(sur_white)
    store = build(cells)
    pooled = np.load(r03.CACHE_FILE)
    ts_white = {}
    for c in cells:
        _, wsur = ring_courses(pooled[f"{c}_white"], RR, [(0, 48), (112, 240)])
        ts_white[c] = LAGS[SEARCH][np.nanargmax(wsur[SEARCH])]
    rows = []
    for c in cells:
        for led in LEDS:
            if f"{c}_{led}" not in store:
                continue
            cen, near, sur = store[f"{c}_{led}"]
            if np.isnan(cen[SEARCH]).all() or np.isnan(sur[SEARCH]).all():      # centre outside the colour canvas
                continue
            rows.append(dict(cell=c, led=led, centre_off=-np.nanmin(cen[SEARCH]), centre_on=np.nanmax(cen[SEARCH]),
                             surround_on=np.nanmax(sur[SEARCH]), surround_off=-np.nanmin(sur[SEARCH]),
                             t_surround_on=LAGS[SEARCH][np.nanargmax(sur[SEARCH])], t_centre_off=LAGS[SEARCH][np.nanargmin(cen[SEARCH])],
                             surround_on_fixed=np.nanmean(sur[np.abs(LAGS - ts_white[c]) <= 30]),
                             slow_surround=np.nanmean(sur[(LAGS >= -300) & (LAGS <= -150)]),
                             white_surround=sur_white[c]))
    C = pd.DataFrame(rows)
    C.round(4).to_csv(OUT / "colour_surround_03_12.csv", index=False)
    print(C.groupby("led")[["centre_off", "centre_on", "surround_on", "surround_off", "t_surround_on", "t_centre_off"]].median().round(2))
    print("cells with all 4:", (C.groupby("cell").size() == 4).sum())

    # responses per cell
    T = pd.read_csv(OUT / "three_on_peaks_cells.csv")
    T = T[T.recording == "03/12"]
    S = pd.read_csv(OUT / "single_cells.csv")
    S = S[(S.recording == "03/12") & (S.stim.isin([16, 17]))]          # scf 229 / csteps 232, after colour noise
    W = {m: C.pivot(index="cell", columns="led", values=m) for m in ("centre_off", "centre_on", "surround_on", "surround_on_fixed", "slow_surround")}
    resp = {}
    for kind in ("csteps", "scf"):
        t = T[T.kind == kind].set_index("cell")
        resp[f"P1 start {kind}"] = t.P1_start
        resp[f"P2a start {kind}"] = t.P2a_start
        resp[f"P2b 92-95 min {kind}"] = t.P2b_after
        resp[f"late peak 229-232 min {kind}"] = S[S.kind == kind].set_index("cell").amp

    fig = plt.figure(figsize=(24, 16))
    gs = fig.add_gridspec(2, 4, height_ratios=[1, 1.5], hspace=0.3, wspace=0.3, left=0.11, right=0.98, top=0.9, bottom=0.07)
    x = np.arange(4)
    # A population colour spectra of STA parts (median z, with IQR)
    a = fig.add_subplot(gs[0, 0])
    for m, col, ls in (("centre_off", "k", "-"), ("centre_on", "#888888", "--"), ("surround_on", "#c44e1a", "-"),
                       ("surround_on_fixed", "#c44e1a", ":"), ("slow_surround", "#e08a00", "--")):
        M = W[m][LEDS]
        med = M.median()
        a.plot(x, med.values, "o" + ls, color=col, lw=2, label=m.replace("_", " "))
        a.fill_between(x, M.quantile(0.25).values, M.quantile(0.75).values, color=col, alpha=0.1)
    a.set_xticks(x, [f"{l} nm" for l in LEDS]); a.set_ylabel("z (own LED blocks; roughly comparable)")
    a.legend(fontsize=8, frameon=False)
    a.set_title(f"A  STA parts per LED, median (IQR), n {W['centre_off'].shape[0]} OFF-centre cells", loc="left", fontsize=10)
    # B normalised: surround ON vs P1 / P2a / P2b (scf, strongest third)
    a = fig.add_subplot(gs[0, 1])
    P = pd.read_csv(OUT / "p2b_spectrum.csv")
    P = P[(P.recording == "03/12") & (P.third == "strong")]
    sel = [SCF_LED[l] for l in LEDS]
    for (when, col, nm) in (("start", "#555555", "P1 start"), ("start", "#1f4e9c", "P2a start"), ("after noise", "#c44e1a", "P2b 92 min")):
        v = P[P.when == when].set_index("led").loc[sel]["P1_Hz" if nm.startswith("P1") else "late_Hz"].values
        a.plot(x, v / np.max(v), "o-", color=col, lw=1.6, label=f"{nm} (scf)")
    for m, col, ls in (("surround_on", "#c44e1a", "--"), ("centre_off", "k", ":")):
        med = W[m][LEDS].median().values
        a.plot(x, med / med.max(), "s" + ls, color=col, lw=2.2, ms=7, label=f"STA {m.replace('_', ' ')}")
    a.axhline(0, color="k", lw=0.4); a.set_ylim(-1, 1.15)
    a.set_xticks(x, ["610", "500", "413/420", "365"]); a.legend(fontsize=7.5, frameon=False, loc="lower left")
    a.set_title("B  normalised spectra: STA surround ON vs P1 / P2a / P2b\n(P2b 413 and 365 nm are noisy, n 20)", loc="left", fontsize=10)
    # C surround ON per cell, each LED vs white surround
    a = fig.add_subplot(gs[0, 2])
    for led in LEDS:
        v = W["surround_on"][led]
        r, p = stats.spearmanr(pd.Series(sur_white).loc[v.index], v, nan_policy="omit")
        a.scatter(pd.Series(sur_white).loc[v.index], v, s=14, color=LED_C[led], alpha=0.7, label=f"{led}: rho {r:+.2f}{'*' if p < 0.05 else ''}")
    a.set_xlabel("white STA surround ON / |centre| (20-90 min)"); a.set_ylabel("colour STA surround ON (z, 133-230 min)")
    a.legend(fontsize=8, frameon=False)
    a.set_title("C  which LED carries the white surround?", loc="left", fontsize=10)
    # D surround ON timing per LED
    a = fig.add_subplot(gs[0, 3])
    for i, led in enumerate(LEDS):
        d = C[(C.led == led) & (C.surround_on > 1.5)]
        a.scatter(np.full(len(d), i) + np.random.default_rng(i).uniform(-0.15, 0.15, len(d)), d.t_surround_on, s=14,
                  color=LED_C[led], alpha=0.7)
        a.plot([i - 0.25, i + 0.25], [d.t_surround_on.median()] * 2, color="k", lw=2)
        a.text(i, -20, f"n {len(d)}", ha="center", fontsize=8)
        d2 = C[C.led == led]
        a.plot([i - 0.25, i + 0.25], [d2.t_centre_off.median()] * 2, color="k", lw=1, ls=":")
    a.set_xticks(x, [f"{l} nm" for l in LEDS]); a.set_ylabel("time before spike (ms)"); a.set_ylim(-310, -10)
    a.set_title("D  surround ON peak time (cells with surround ON > 1.5 z; bar = median;\ndotted = median centre OFF time)",
                loc="left", fontsize=10)
    # E correlation matrix: each LED's surround ON (and centre ON) vs each response
    a = fig.add_subplot(gs[1, :3])
    preds = [(f"surround ON {l}", W["surround_on"][l]) for l in LEDS] + \
            [(f"surround at white-surround time {l}", W["surround_on_fixed"][l]) for l in LEDS] + \
            [(f"slow surround -300..-150 {l}", W["slow_surround"][l]) for l in LEDS] + \
            [(f"centre ON {l}", W["centre_on"][l]) for l in LEDS] + \
            [("white surround", pd.Series(sur_white))]
    names = list(resp)
    R = np.full((len(preds), len(names)), np.nan); Pv = np.full_like(R, np.nan)
    for i, (pn, pv) in enumerate(preds):
        for j, rn in enumerate(names):
            idx = pv.dropna().index.intersection(resp[rn].dropna().index)
            if len(idx) > 8:
                R[i, j], Pv[i, j] = stats.spearmanr(pv.loc[idx], resp[rn].loc[idx])
    im = a.imshow(R, cmap="RdBu_r", vmin=-0.6, vmax=0.6, aspect="auto")
    for i in range(R.shape[0]):
        for j in range(R.shape[1]):
            a.text(j, i, f"{R[i, j]:+.2f}{'*' if Pv[i, j] < 0.05 else ''}", ha="center", va="center", fontsize=8)
    a.set_xticks(range(len(names)), names, rotation=20, ha="right", fontsize=8)
    a.set_yticks(range(len(preds)), [p[0] for p in preds], fontsize=8.5)
    plt.colorbar(im, ax=a, fraction=0.02, label="Spearman rho (cells)")
    a.set_title("E  which part of the colour STA predicts each response? (* p < 0.05; P2b at 92-95 min comes BEFORE the colour noise, "
                "the late peak at 229-232 min right after it)", loc="left", fontsize=10)
    # F text
    a = fig.add_subplot(gs[1, 3]); a.axis("off")
    med = {m: W[m][LEDS].median() for m in W}
    lines = ["median z per LED (610 / 500 / 420 / 365):"]
    for m in W:
        lines.append(f"  {m:12s} " + " / ".join(f"{v:.1f}" for v in med[m].values))
    for m in ("surround_on",):
        v = med[m].values
        lines.append(f"\n{m}: 610 / 500 = {v[0] / v[1]:.2f}")
    v = med["centre_off"].values
    lines.append(f"centre_off: 610 / 500 = {v[0] / v[1]:.2f}")
    a.text(0, 1, "\n".join(lines), va="top", family="monospace", fontsize=9)
    a.set_title("F  numbers", loc="left", fontsize=10)
    fig.suptitle("03/12: colour of the STA surround (colour noise, 133-230 min) vs the colour of P1 / P2a / P2b, and which colour's "
                 "surround predicts the late ON. OFF-centre white RFs, all four colour kernels read for every cell.",
                 fontsize=11, x=0.01, ha="left")
    fig.savefig(OUT / "colour_surround_03_12.png", dpi=85)
    for i, (pn, _) in enumerate(preds):
        print(f"{pn:18s}", " ".join(f"{R[i, j]:+.2f}{'*' if Pv[i, j] < 0.05 else ' '}" for j in range(len(names))))
    print(names)
    print("saved")


if __name__ == "__main__":
    main()
