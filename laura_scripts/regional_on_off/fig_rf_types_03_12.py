"""
03/12/2026 Phase_00 (14 Dec 2026, Laura): TYPES of RF (per cell, not averages) and how the colour channels explain them.

Data: ring cache of fig_ring_structure_03_12.py (16 um blocks, z units, centred on the white pipeline centre;
RF = pipeline QI > 10). White noise 20-90 min, colour noise 133-230 min.
Per RF, time courses averaged over the centre (0-48 um) and the surround ring (112-240 um):
  main lobe       = largest |value| of the centre course at -300..-30 ms (sign = centre polarity).
  early ON lobe   = opposite-sign peak BEFORE the main lobe (-400 ms .. main lobe).
  fast ON lobe    = opposite-sign peak AFTER the main lobe (main lobe .. 0 ms).
  surround ON     = opposite-sign peak of the 112-240 um ring at -300..-30 ms.
  A lobe counts if it is > 4 x the SD of the same course at -800..-530 ms (no spike-related signal there).
  Amplitudes are relative to the main lobe of the same channel.
White types: A = no fast ON lobe, B = fast ON lobe (OFF-centre RFs only).
Colour route (cells with a red AND a green RF): which colour channels have a fast ON (ON centre, or a fast ON lobe
  after the OFF): none / red (+ UV) only / red + green or blue.
Output: Box .../colour_vs_white_03_12/rf_types_03_12.png + rf_types_03_12.csv (one row per RF)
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
import fig_ring_structure_03_12 as F  # noqa: E402

OUT = F.OUT.parent
L = F.LAGS
WIN = (L >= -300) & (L <= -30)
NUL = (L >= -800) & (L < -800 + 10 * WIN.sum())
SHOW = (L >= -400) & (L <= 0)
RINGS = [(0, 48), (112, 240)]
COLS = ["610", "500", "420", "365"]
ROUTES = ["no colour fast ON", "red (+ UV) fast ON only", "red + green / blue fast ON"]
ROUTE_C = {ROUTES[0]: "0.45", ROUTES[1]: "#d62728", ROUTES[2]: "#b8860b"}
SUR_X = 5                                        # surround drawn x 5


def features(z, rr):
    cen, sur = F.ring_courses(z, rr, RINGS)
    w = cen[WIN]
    i = np.nanargmax(np.abs(w))
    sign = np.sign(w[i])
    main = np.abs(w[i])
    mt = L[WIN][i]
    o = dict(centre=("OFF" if sign < 0 else "ON"), main_amp=main, main_t=mt)
    sd = np.nanstd(cen[NUL])
    for nm, m in (("early", (L >= -400) & (L < mt)), ("fast", (L > mt) & (L <= 0))):
        y = -sign * cen[m]
        k = np.nanargmax(y)
        o[f"{nm}_on"] = y[k] / main
        o[f"{nm}_on_t"] = L[m][k]
        o[f"{nm}_on_sig"] = bool(y[k] > 4 * sd)
    y = -sign * sur[WIN]
    k = np.nanargmax(y)
    o["sur_on"] = y[k] / main
    o["sur_on_t"] = L[WIN][k]
    o["sur_on_sig"] = bool(y[k] > 4 * np.nanstd(sur[NUL]))
    # courses scaled to the main lobe, sign kept (OFF centre -> negative main lobe)
    return o, cen[SHOW] / main, sur[SHOW] / main


def collect():
    st = np.load(F.CACHE_FILE)
    cells = F.cell_table(F.sources())
    rr = F.radius_map()
    rows, cour = [], {}
    for c, info in cells.items():
        for ch in F.CH:
            k = f"{c}_{ch}"
            if k not in st.files or not info["qi"][ch] > F.QI_MIN:
                continue
            o, ce, su = features(st[k], rr)
            rows.append(dict(cell=c, ch=ch, qi=info["qi"][ch], **o))
            cour[(c, ch)] = (ce, su)
    D = pd.DataFrame(rows)
    D["colour_fast"] = (D.centre == "ON") | D.fast_on_sig
    W = D[(D.ch == "white") & (D.centre == "OFF")].set_index("cell")
    typ = pd.Series(np.where(W.fast_on_sig, "B", "A"), index=W.index, name="type")
    Fm = D[D.ch != "white"].pivot(index="cell", columns="ch", values="colour_fast")
    route = {}
    for c in W.index:
        if c not in Fm.index or pd.isna(Fm.loc[c].get("610")) or pd.isna(Fm.loc[c].get("500")):
            continue
        f = [ch for ch in COLS if Fm.loc[c].get(ch) is True]
        route[c] = ROUTES[0] if not f else ROUTES[1] if set(f) <= {"610", "365"} else ROUTES[2]
    D["type"] = D.cell.map(typ)
    D["route"] = D.cell.map(route)
    return D, cour


def main():
    D, cour = collect()
    D.to_csv(OUT / "rf_types_03_12.csv", index=False)
    W = D[(D.ch == "white") & (D.centre == "OFF")].set_index("cell")
    t = L[SHOW]

    fig = plt.figure(figsize=(17, 15))
    fig.suptitle("03/12/2026: RF types (one cell at a time) and the colour channels behind them", fontsize=14,
                 x=0.03, ha="left", y=0.985)
    gs = fig.add_gridspec(4, 5, height_ratios=[1.05, 1, 1, 1], hspace=0.55, wspace=0.28,
                          left=0.06, right=0.98, top=0.93, bottom=0.05)

    # a: all white RFs share a transient OFF centre, early ON lobe, faint ON surround
    top = gs[0, :].subgridspec(1, 4, width_ratios=[1, 0.75, 1.7, 1], wspace=0.45)
    a = fig.add_subplot(top[0])
    for typ, ls in (("A", "-"), ("B", "-")):
        cs = [c for c in W.index if W.loc[c, "type"] == typ]
        m = np.nanmean([cour[(c, "white")][0] for c in cs], axis=0)
        a.plot(t, m, color="k" if typ == "A" else "#d62728", lw=2, label=f"type {typ} centre (n = {len(cs)})")
        s = np.nanmean([cour[(c, "white")][1] for c in cs], axis=0)
        a.plot(t, s * SUR_X, color="k" if typ == "A" else "#d62728", lw=1.2, ls="--")
    a.axhline(0, color="0.6", lw=0.6)
    a.set_xlabel("time before spike (ms)"); a.set_ylabel("white STA (scaled to OFF peak)")
    a.set_title("a  White RF types (mean)\nsolid = centre 0-48 um\ndashed = surround 112-240 um (x 5)",
                fontsize=10, loc="left")
    a.legend(fontsize=7.5, frameon=False, loc="lower left")
    a.annotate("early ON", (-240, 0.2), fontsize=8, ha="center")
    a.annotate("OFF", (-125, -0.95), fontsize=8, ha="center")
    a.annotate("fast ON\n(type B)", (-50, 0.22), fontsize=8, ha="center", color="#d62728")

    # b: shared features, % of white OFF-centre RFs
    a = fig.add_subplot(top[1])
    feats = [("early ON\nlobe", "early_on_sig"), ("surround\nON", "sur_on_sig")]
    for k, (lab, col) in enumerate(feats):
        for j, typ in enumerate("AB"):
            x = W[W.type == typ]
            a.bar(k + (j - 0.5) * 0.38, 100 * x[col].mean(), 0.36, color="k" if typ == "A" else "#d62728",
                  label=f"type {typ}" if k == 0 else None)
    a.set_xticks(range(2), [f[0] for f in feats], fontsize=8.5)
    a.set_ylabel("% of white OFF-centre RFs"); a.set_ylim(0, 105)
    a.set_title(f"b  Shared by all white RFs\n(n = {len(W)}; OFF centre ~80 um;\nOFF peak A "
                f"{W[W.type == 'A'].main_t.median():.0f}, B {W[W.type == 'B'].main_t.median():.0f} ms)",
                fontsize=10, loc="left")
    a.legend(fontsize=8, frameon=False)

    # c: the fast ON lobe is a continuum, coloured by colour route
    a = fig.add_subplot(top[2])
    rt = W.route
    for k, r in enumerate(ROUTES):
        x = W[rt == r]
        jit = (np.random.default_rng(k).random(len(x)) - 0.5) * 0.3
        for typ, fc in (("A", "white"), ("B", ROUTE_C[r])):
            q = x[x.type == typ]
            a.scatter(q.fast_on, k + jit[x.type.values == typ], s=28, facecolor=fc, edgecolor=ROUTE_C[r], lw=1.2)
        a.text(0.97, k, f"n = {len(x)}\n(A {int((x.type == 'A').sum())}, B {int((x.type == 'B').sum())})",
               fontsize=8, va="center")
    rest = W[rt.isna()]
    jit = (np.random.default_rng(9).random(len(rest)) - 0.5) * 0.3
    a.scatter(rest.fast_on, 3 + jit, s=20, facecolor=np.where(rest.type == "B", "0.6", "white"), edgecolor="0.6")
    a.text(0.97, 3, f"n = {len(rest)}\n(no red or\ngreen RF)", fontsize=8, va="center")
    a.set_yticks(range(4), ["no colour\nfast ON", "red (+ UV)\nfast ON only", "red + green / blue\nfast ON",
                            "colour route\nunknown"], fontsize=8.5)
    a.set_ylim(3.6, -0.6); a.set_xlim(-0.08, 1.15)
    a.set_xlabel("white fast ON lobe (relative to the OFF peak)")
    a.set_title("c  White fast ON lobe per cell, by which colours carry a fast ON\n"
                "filled = type B (lobe > 4 SD), open = type A", fontsize=10, loc="left")

    # d: red fast ON strength vs white fast lobe
    a = fig.add_subplot(top[3])
    R = D[D.ch == "610"].set_index("cell")
    red_on = pd.Series(np.where(R.centre == "ON", 1.0, np.where(R.fast_on_sig, R.fast_on, 0.0)), index=R.index)
    j = W.join(red_on.rename("red_on"), how="inner")
    a.scatter(j.red_on, j.fast_on, s=24, c=np.where(j.type == "B", "#d62728", "k"), alpha=0.8)
    rho, p = stats.spearmanr(j.red_on, j.fast_on)
    a.set_xlabel("red fast ON (relative to red main lobe;\n1 = red ON centre, 0 = none)")
    a.set_ylabel("white fast ON lobe")
    a.set_title(f"d  Red fast ON vs white fast lobe\n(rho {rho:.2f}, p {p:.0e}, n = {len(j)})",
                fontsize=10, loc="left")

    # rows 1-3: per colour route, centre and surround courses per channel
    for k, r in enumerate(ROUTES):
        cs = sorted(set(D[D.route == r].cell))
        for jx, ch in enumerate(F.CH):
            a = fig.add_subplot(gs[k + 1, jx])
            have = [c for c in cs if (c, ch) in cour]
            if have:
                ce = np.array([cour[(c, ch)][0] for c in have])
                su = np.array([cour[(c, ch)][1] for c in have])
                m, se = np.nanmean(ce, 0), np.nanstd(ce, 0) / np.sqrt(len(have))
                a.fill_between(t, m - se, m + se, color=F.LINE[ch], alpha=0.2, lw=0)
                a.plot(t, m, color=F.LINE[ch], lw=2)
                a.plot(t, np.nanmean(su, 0) * SUR_X, color=F.LINE[ch], lw=1.2, ls="--")
                x = D[(D.ch == ch) & D.cell.isin(have)]
                txt = (f"ON centre {int((x.centre == 'ON').sum())}, fast ON {int(x.colour_fast.sum())}, "
                       f"early ON {int(x.early_on_sig.sum())}\nsurround ON {int(x.sur_on_sig.sum())} of {len(x)}")
                a.text(0.02, 0.03, txt, transform=a.transAxes, fontsize=7.5, va="bottom")
            a.axhline(0, color="0.6", lw=0.6)
            a.set_ylim(-1.25, 0.9)
            a.set_title(f"{F.LAB[ch]} (n = {len(have)})", fontsize=10, color=F.LINE[ch], loc="left")
            if jx == 0:
                a.set_ylabel(f"{'efg'[k]}  {r}\n\nSTA (scaled to main lobe)", fontsize=9.5, color=ROUTE_C[r])
            if k == 2:
                a.set_xlabel("time before spike (ms)")
    fig.text(0.06, 0.008, "Rows e-g: cells with a red AND a green RF, grouped by which colours carry a fast ON (ON "
             "centre or ON lobe after the OFF). Solid = centre 0-48 um (mean +- SE), dashed = surround 112-240 um x 5.\n"
             "Each RF scaled to its own main lobe (ON-centre RFs: main lobe = +1). White noise 20-90 min, colour noise "
             "133-230 min.", fontsize=8.5)
    fig.savefig(OUT / "rf_types_03_12.png", dpi=110)
    print("saved", OUT / "rf_types_03_12.png")
    print(pd.crosstab(D[D.ch == "white"].route, D[D.ch == "white"].type))


if __name__ == "__main__":
    main()
