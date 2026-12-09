"""
Traceable flow (9 Dec 2026, Laura): every cell with a measured surround, followed from left to right:
csteps class -> white-noise STA (= centre sign) -> surround -> predicted full-field step polarity.
Ribbons keep the csteps-class colour all the way, so each group can be traced.
Surround (white STA, ring 100-250 um, z > 3): none / same sign only / opposite sign weaker than the centre / opposite
sign stronger than the centre (area-weighted ratio > 1). Prediction: the surround's polarity if 'opposite, stronger',
otherwise the centre's.
  python fig_flow_paths.py              all 15 recordings (surround measured on a sample: all ON-only cells, all ON-STA
                                        cells, 60 random OFF-only and 60 random ON-OFF cells with OFF STAs)
  python fig_flow_paths.py 03_12_2026   one recording (every cell)
Uses fig_flow_summary.load().
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, Polygon

from fig_flow_summary import OUT, load

CLS_C = {"ON": "#f2a900", "ON-OFF": "#8c8c8c", "OFF": "#2580e0"}
CLS_L = {"ON": "ON only", "ON-OFF": "ON-OFF", "OFF": "OFF only"}
NODE_C = {"ON": "#f2a900", "OFF": "#2580e0", "none": "#e6e6e6", "same": "#cfe0f5", "opp_weak": "#d9d9d9",
          "opp_strong": "#555555"}
COLS = [("type", "csteps class"), ("sta", "white STA\n(= centre sign)"), ("surr", "surround\n(ring 100-250 um)"),
        ("pred", "predicted\nstep response")]
ORDER = {"type": ["ON", "ON-OFF", "OFF"], "sta": ["ON", "OFF"],
         "surr": ["opp_strong", "opp_weak", "same", "none"], "pred": ["ON", "OFF"]}
LAB = {"type": CLS_L, "sta": {"ON": "ON STA", "OFF": "OFF STA"},
       "surr": {"opp_strong": "opposite sign,\nSTRONGER than centre", "opp_weak": "opposite sign,\nweaker than centre",
                "same": "same sign only", "none": "no surround"},
       "pred": {"ON": "ON", "OFF": "OFF"}}
GAP, W = 0.025, 0.08


def band(ax, x0, a0, a1, x1, b0, b1, col):
    xs = np.linspace(x0, x1, 40)
    s = (1 - np.cos(np.linspace(0, np.pi, 40))) / 2
    top, bot = a1 + (b1 - a1) * s, a0 + (b0 - a0) * s
    ax.add_patch(Polygon(np.c_[np.r_[xs, xs[::-1]], np.r_[top, bot[::-1]]], color=col, alpha=0.45, lw=0))


def main():
    rec = sys.argv[1] if len(sys.argv) > 1 else None
    D, recs = load(rec)
    X = D[D.type.isin(["ON", "ON-OFF", "OFF"]) & D.sta.isin(["ON", "OFF"]) & D.ring_cat.notna()].copy()
    opp_any = X.ring_cat.isin(["opposite", "both"])
    X["surr"] = np.select([opp_any & (X.aw > 1), opp_any, X.ring_cat == "same"], ["opp_strong", "opp_weak", "same"], "none")
    flip = {"ON": "OFF", "OFF": "ON"}
    X["pred"] = np.where(X.surr == "opp_strong", X.sta.map(flip), X.sta)
    n = len(X)
    paths = X.groupby(["type", "sta", "surr", "pred"]).size()
    keyfn = lambda p: tuple(ORDER[c].index(v) for c, v in zip(["type", "sta", "surr", "pred"], p))
    paths = paths.loc[sorted(paths.index, key=keyfn)]
    xs = np.linspace(0, 1, len(COLS)) * (1 - W)
    fig, ax = plt.subplots(figsize=(17, 11))
    scale = (1 - GAP * 4) / n
    node_pos = {}
    for ci, (c, _) in enumerate(COLS):
        y = 1.0
        for v in ORDER[c]:
            cnt = int((X[c] == v).sum())
            if cnt == 0:
                continue
            h = cnt * scale
            node_pos[(c, v)] = [y - h, y, y]          # bottom, top, running fill position (from the top)
            y -= h + GAP
    # ribbons: each path, in the same order in every column
    seg = {}
    for p, cnt in paths.items():
        h = cnt * scale
        ys = []
        for c, v in zip([k for k, _ in COLS], p):
            nb = node_pos[(c, v)]
            ys.append((nb[2] - h, nb[2]))
            nb[2] -= h
        for i in range(len(COLS) - 1):
            band(ax, xs[i] + W, ys[i][0], ys[i][1], xs[i + 1], ys[i + 1][0], ys[i + 1][1], CLS_C[p[0]])
    for ci, (c, title) in enumerate(COLS):
        for v in ORDER[c]:
            if (c, v) not in node_pos:
                continue
            b, t, _ = node_pos[(c, v)]
            col = CLS_C[v] if c == "type" else NODE_C[v]
            ax.add_patch(FancyBboxPatch((xs[ci], b), W, t - b, boxstyle="round,pad=0,rounding_size=0.004", color=col,
                                        ec="#666666", lw=0.6))
            cnt = int((X[c] == v).sum())
            txt = f"{LAB[c][v]}\n{cnt} ({100 * cnt / n:.0f}%)"
            dark = (c in ("type", "sta", "pred") and v != "ON-OFF") or v == "opp_strong"
            if t - b > 0.05:
                ax.text(xs[ci] + W / 2, (b + t) / 2, txt, ha="center", va="center", fontsize=9, fontweight="bold",
                        color="white" if dark and not (c != "type" and v == "ON") else "black")
            else:
                ax.text(xs[ci] + W + 0.006 if ci < len(COLS) - 1 else xs[ci] - 0.006, (b + t) / 2, txt.replace("\n", " "),
                        ha="left" if ci < len(COLS) - 1 else "right", va="center", fontsize=8)
        ax.text(xs[ci] + W / 2, 1.025, title, ha="center", va="bottom", fontsize=11, fontweight="bold")
    # agreement of prediction with the actual csteps class (for ON-only and OFF-only cells)
    pure = X[X.type.isin(["ON", "OFF"])]
    agree = (pure.pred == pure.type).mean() * 100
    oo = X[X.type == "ON-OFF"]
    ax.text(xs[-1] + W + 0.012, 0.5, f"Prediction vs csteps:\n\nON-only + OFF-only cells:\n{agree:.0f}% predicted "
            f"correctly\n(n = {len(pure)})\n\nON-OFF cells (n = {len(oo)}):\npredicted ON {100 * (oo.pred == 'ON').mean():.0f}%"
            f" / OFF {100 * (oo.pred == 'OFF').mean():.0f}%\n(they respond to both)", fontsize=9.5, va="center")
    ax.set_xlim(-0.02, 1.2); ax.set_ylim(min(v[0] for v in node_pos.values()) - 0.02, 1.08)
    ax.axis("off")
    for c_, lab in CLS_L.items():
        ax.plot([], [], color=CLS_C[c_], lw=8, alpha=0.6, label=f"{lab} cells (csteps)")
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, -0.06), ncol=3, fontsize=9.5)
    sub = ("every cell with a measured surround" if rec else
           "cells with a measured surround: all ON-only and ON-STA cells, 60 random OFF-only and 60 random ON-OFF cells "
           "with OFF STAs (so group sizes are not population proportions)")
    fig.suptitle(f"{rec.replace('_', '/') if rec else f'All {len(recs)} recordings'}: follow each cell from its step "
                 f"response to its centre, surround and predicted step response\n({sub}; n = {n})", x=0.01, ha="left",
                 fontsize=12)
    fig.text(0.01, 0.01, "Surround from the white STA, ring 100-250 um, significant if z > 3. 'Stronger' = area-weighted "
             "opposite surround / centre > 1. Predicted step response = the surround's polarity if the opposite surround "
             "is stronger, otherwise the centre's.", fontsize=8.5)
    name = f"flow_paths_{rec}" if rec else "flow_paths_all_recordings"
    fig.savefig(OUT / f"{name}.png", dpi=110, bbox_inches="tight")
    print("saved", name, n, f"agree {agree:.0f}%")


if __name__ == "__main__":
    main()
