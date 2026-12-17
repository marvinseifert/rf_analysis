"""
16/12/2026 (17 Dec 2026, Laura): example cells - csteps responses in every block across the recording.
Blocks fall into three groups separated by the noise stimuli (fig_tuning_shape_similarity.py):
  start (#0, #2, #4) | after white noise (#7-#15) | after colour noise (#22-#29; #29 after 25 min dark).
Per cell: left = mean PSTH of every block (rows, time order; 0.1 s bins; colour scale per cell); grey bars on top = OFF
steps (light steps down), white = ON steps. Right = OFF and ON tuning, one line per group (mean ± SEM over the group's
repeats). Level = the level stepped to (ON from -(X+10) %, OFF from +X %).
Example choice (cells responsive in >= 8 of 15 blocks with stable spike amplitude, strongest responses first): change score = 1 - correlation
between the cell's start and after-colour-noise tuning (OFF and ON together); 2 most changed, 2 typical (around the
median), 2 most stable.
Output: Box Figures/rf_analysis/recording_16_12_2026/fig_csteps_example_cells.png
"""
import sys
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from fig_tuning_shape_similarity_on_off import stable_cells  # noqa: E402

ROOT = Path("/mnt/mea_nas/Laura/zebrafish_16_12_2026/Phase_00")
OUT = Path("/home/laura/Box/SUSSEX/Experiments/Zebrafish/Figures/rf_analysis/recording_16_12_2026")
CACHE = ROOT / "fff_tuning_all_blocks_cache.pkl"
CON = [100, -100, 90, -90, 80, -80, 70, -70, 60, -60, 50, -50, 40, -40, 30, -30, 20, -20, 10, -10]
LEV = [100, 90, 80, 70, 60, 50, 40, 30, 20, 10]
GROUPS = {"start": [0, 2, 4], "after white noise": [7, 9, 11, 12, 13, 15],
          "after colour noise": [22, 23, 24, 25, 27, 29]}
GROUP_C = {"start": "#333333", "after white noise": "#2580e0", "after colour noise": "#e08214"}
BLOCKS = [b for bs in GROUPS.values() for b in bs]
LABEL = {0: "30 min grey", 2: "after scf", 4: "after chirp", 7: "after white noise", 9: "after scf", 11: "5 min grey",
         12: "5 min grey", 13: "5 min grey", 15: "after scf", 22: "after colour noise", 23: "5 min grey",
         24: "5 min grey", 25: "5 min grey", 27: "after scf", 29: "after 25 min dark"}
OFF_COLS = [f"step_{-l}" for l in LEV]
ON_COLS = [f"step_{l}" for l in LEV]
N_EACH = 2


def clean(ax):
    ax.spines[["top", "right"]].set_visible(False)


def pick_cells(d):
    stable = stable_cells()  # spike amplitude within 20 % of the start (fig_unit_stability.py)
    nresp = d.groupby(["cell", "stim"]).resp.first().groupby("cell").sum()
    strength = d.groupby("cell")[OFF_COLS + ON_COLS].mean().abs().max(1)
    tun = d.groupby(["cell", "stim"])[OFF_COLS + ON_COLS].mean()
    score = {}
    for c in nresp.index[nresp >= 8]:
        if c not in stable:
            continue
        a = tun.loc[c].loc[GROUPS["start"]].mean().to_numpy()
        b = tun.loc[c].loc[GROUPS["after colour noise"]].mean().to_numpy()
        score[c] = 1 - np.corrcoef(a, b)[0, 1]
    s = pd.Series(score)
    # among the strongest half, so examples are clear
    strong = s[strength.reindex(s.index) >= strength.reindex(s.index).median()].sort_values()
    mid = len(strong) // 2
    picks = {"most changed": list(strong.index[-N_EACH:][::-1]),
             "typical": list(strong.index[mid - N_EACH // 2: mid - N_EACH // 2 + N_EACH]),
             "most stable": list(strong.index[:N_EACH])}
    print(f"{len(s)} amplitude-stable cells responsive in >= 8 blocks, {len(strong)} in the strongest half")
    return picks, s


def main():
    D = pd.read_pickle(CACHE)
    d = D[(D.fam == "csteps") & D.stim.isin(BLOCKS)]
    picks, score = pick_cells(d)
    cells = [(k, c) for k, cs in picks.items() for c in cs]
    t_min = d.groupby("stim")["min"].first()
    n = len(cells)
    fig = plt.figure(figsize=(18, 3.3 * n + 1.2))
    H = 0.93 / (n + 0.3)
    for r, (kind, c) in enumerate(cells):
        y0 = 0.955 - (r + 1) * H
        x = d[d.cell == c]
        # PSTH image
        ax = fig.add_axes([0.10, y0 + 0.012, 0.44, H * 0.72])
        img = np.stack([np.mean(np.stack(x[x.stim == b].psth.to_numpy()), 0) for b in BLOCKS])
        ax.imshow(img, aspect="auto", cmap="Greys", interpolation="nearest", extent=(0, 40, len(BLOCKS), 0),
                  vmin=0, vmax=np.percentile(img, 99.5))
        k = 0
        for g, bs in GROUPS.items():
            if k:
                ax.axhline(k, color=GROUP_C[g], lw=1.5)
            ax.plot([-0.4, -0.4], [k + 0.1, k + len(bs) - 0.1], color=GROUP_C[g], lw=4, clip_on=False)
            k += len(bs)
        ax.set_yticks(np.arange(len(BLOCKS)) + 0.5,
                      [f"#{b} {t_min[b]:.0f} min, {LABEL[b]}" for b in BLOCKS], fontsize=6.5)
        ax.set_xlim(0, 40)
        # step bar on top: grey = OFF steps, white = ON steps
        for i, cc in enumerate(CON):
            ax.add_patch(plt.Rectangle((2 * i, -0.9), 2, 0.7, color="#bbbbbb" if cc < 0 else "white",
                                       ec="#888888", lw=0.4, clip_on=False))
        ax.set_ylim(len(BLOCKS), -1)
        ax.tick_params(axis="x", labelsize=7.5)
        if r == n - 1:
            ax.set_xlabel("time in csteps repeat (s)")
        ax.set_title(f"cell {c}  ({kind}; change score {score[c]:.2f})", loc="left", fontsize=10, pad=12)
        # tuning per group
        for j, (cols, lab) in enumerate(((OFF_COLS, "OFF"), (ON_COLS, "ON"))):
            ax = fig.add_axes([0.62 + j * 0.19, y0 + 0.012, 0.15, H * 0.72])
            for g, bs in GROUPS.items():
                v = x[x.stim.isin(bs)][cols]
                ax.errorbar(LEV, v.mean(), v.sem(), color=GROUP_C[g], marker="o", ms=3, lw=1.5, capsize=1.5,
                            label=g)
            ax.axhline(0, color="#999999", lw=0.5)
            ax.set_xticks(LEV[::3])
            ax.invert_xaxis()
            ax.tick_params(labelsize=7.5)
            ax.set_ylabel(f"{lab} response (Hz)", fontsize=8.5, color="#2580e0" if lab == "OFF" else "#b07800")
            if r == n - 1:
                ax.set_xlabel("level stepped to (%)", fontsize=8.5)
            if r == 0 and j == 0:
                ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(0.0, 1.32), ncol=3)
            clean(ax)
    fig.text(0.10, 0.004, textwrap.fill("Left: mean PSTH per csteps block (rows in time order; darker = more spikes, scale per cell); "
             "bar on top: grey = OFF steps (light down), white = ON steps (light up). Right: tuning per group (mean ± SEM "
             "over repeats); response = Hz change 0-0.5 s after the step vs 0.5 s before. Cells with stable spike amplitude "
             "only (within 20 % of the start; fig_unit_stability.py).", 200), fontsize=8.5)
    fig.suptitle("16/12/2026: example cells - csteps responses across the recording", x=0.10, y=0.995, ha="left", fontsize=13)
    out = OUT / "fig_csteps_example_cells.png"
    fig.savefig(out, dpi=110)
    print(picks, "\n->", out)


if __name__ == "__main__":
    main()
