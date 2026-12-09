"""
03/12/2026 (9 Dec 2026, Laura): which chromatic opponencies exist and how often - by the polarity of each colour RF's
PEAK (peak_opposite.csv, fig_peak_location_03_12.py: strongest point within 320 um of the white peak; RF = pipeline QI > 10).
One sign per colour per cell (610 / 500 / 420 / 365; white ignored). A cell is OPPONENT if at least one colour peak is ON
and at least one is OFF. Combination = which colours are ON and which are OFF (colours without an RF left out).
For each opponent combination the ON peaks are also marked as at the centre (within the cell's white centre radius of
the white peak) or beside it.
(Yesterday's F13 used the sign of each colour's STA summed within 64 um of the RF centre, |z| > 3 - effectively the same
"dominant polarity at the centre", on a slightly different cell set.)
a  opponency combinations, number of cells
b  per colour: among opponent cells, how often each colour is ON / OFF
c  all cells: opponent vs all-OFF vs all-ON
Output: Box Figures/rf_analysis/regional_on_off/colour_vs_white_03_12/opponency.png
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, "/home/laura/PycharmProjects/rf_analysis/laura_scripts/03_12_2026p0_exploration")
from config import INK, OFF_C, ON_C, clean  # noqa: E402

OUT = Path("/home/laura/Box/SUSSEX/Experiments/Zebrafish/Figures/rf_analysis/regional_on_off/colour_vs_white_03_12")
COL = ["610", "500", "420", "365"]
NAME = {"610": "red", "500": "green", "420": "blue", "365": "UV"}
CH_C = {"610": "red", "500": "green", "420": "blue", "365": "#5b2c83"}


def main():
    P = pd.read_csv(OUT / "peak_opposite.csv")
    C = P[P.channel.isin(COL)]
    S = C.pivot(index="cell", columns="channel", values="polarity").reindex(columns=COL)
    D = C.pivot(index="cell", columns="channel", values="dist_um").reindex(columns=COL)
    RC = C.groupby("cell").r_centre.first()
    rows = []
    for c, s in S.iterrows():
        on = [ch for ch in COL if s[ch] == "ON"]
        off = [ch for ch in COL if s[ch] == "OFF"]
        typ = "opponent" if on and off else "all ON" if on else "all OFF"
        lab = (" + ".join(NAME[x] for x in on) + " ON  |  " + " + ".join(NAME[x] for x in off) + " OFF") if typ == "opponent" else typ
        beside = [ch for ch in on if D.loc[c, ch] > RC[c]]
        rows.append(dict(cell=c, type=typ, combo=lab, n_rf=len(on) + len(off), on=on, off=off, on_beside=beside))
    T = pd.DataFrame(rows)
    T.to_csv(OUT / "opponency.csv", index=False)
    O = T[T.type == "opponent"]
    N = len(T)

    fig = plt.figure(figsize=(17, 8.5))
    # a: combinations
    ax = fig.add_axes([0.25, 0.1, 0.38, 0.78])
    cnt = O.combo.value_counts().sort_values()
    y = np.arange(len(cnt))
    for i, (lab, n) in enumerate(cnt.items()):
        g = O[O.combo == lab]
        nb = int(g.on_beside.str.len().gt(0).sum())
        ax.barh(i, n - nb, color="#6a3d9a")
        ax.barh(i, nb, left=n - nb, color="#b39ddb")
        ax.text(n + 0.15, i, f"{n}   (cell{'s' if n > 1 else ''} {', '.join(str(c) for c in g.cell)})", va="center", fontsize=8)
    ax.set_yticks(y, cnt.index, fontsize=9.5)
    ax.set_xlabel("number of cells")
    ax.set_xlim(0, cnt.max() + 6)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for c in ("#6a3d9a", "#b39ddb")],
              labels=["ON peak(s) at the centre", "an ON peak beside the centre"], frameon=False, fontsize=9,
              loc="lower right")
    ax.set_title(f"a  Opponent combinations by peak polarity ({len(O)} opponent cells of {N})", loc="left", fontsize=11)
    clean(ax)

    # b: per colour among opponent cells
    ax = fig.add_axes([0.71, 0.5, 0.26, 0.38])
    for k, ch in enumerate(COL):
        n_on = sum(ch in v for v in O.on); n_off = sum(ch in v for v in O.off)
        ax.bar(k - 0.18, n_off, 0.34, color=OFF_C); ax.bar(k + 0.18, n_on, 0.34, color=ON_C)
        ax.text(k - 0.18, n_off + 0.3, str(n_off), ha="center", fontsize=9)
        ax.text(k + 0.18, n_on + 0.3, str(n_on), ha="center", fontsize=9)
    ax.set_xticks(range(4), [f"{ch}\n{NAME[ch]}" for ch in COL])
    for t, ch in zip(ax.get_xticklabels(), COL):
        t.set_color(CH_C[ch])
    ax.set_ylabel("opponent cells")
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for c in (OFF_C, ON_C)], labels=["OFF peak", "ON peak"],
              frameon=False, fontsize=9)
    ax.set_title("b  Each colour's role in the opponent cells", loc="left", fontsize=11)
    clean(ax)

    # c: overall
    ax = fig.add_axes([0.71, 0.1, 0.26, 0.26])
    tv = T.type.value_counts().reindex(["all OFF", "opponent", "all ON"]).fillna(0).astype(int)
    ax.barh(range(3), tv.values, color=[OFF_C, "#6a3d9a", ON_C])
    for i, v in enumerate(tv.values):
        ax.text(v + 0.5, i, f"{v} ({100 * v / N:.0f}%)", va="center", fontsize=9)
    ax.set_yticks(range(3), tv.index)
    ax.set_xlim(0, tv.max() * 1.25); ax.set_xlabel("cells")
    ax.set_title(f"c  All {N} cells with >= 1 colour RF", loc="left", fontsize=11)
    clean(ax)

    fig.suptitle("03/12/2026: chromatic opponency by the polarity of each colour RF's PEAK (610 / 500 / 420 / 365 nm; RF = pipeline QI > 10; "
                 "one sign per colour; colours without an RF left out)", x=0.02, ha="left", fontsize=12.5)
    fig.savefig(OUT / "opponency.png", dpi=105, bbox_inches="tight")
    print(tv.to_dict()); print(cnt.sort_values(ascending=False).to_string())


if __name__ == "__main__":
    main()
