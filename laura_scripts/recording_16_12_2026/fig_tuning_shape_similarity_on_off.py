"""
16/12/2026 (17 Dec 2026, Laura): tuning shape similarity between blocks (as fig_tuning_shape_similarity.py) separately
for the OFF steps and the ON steps, for csteps and scf.
Shown: raw r_AB with r_AA (repeats of one block) on the diagonal (single-repeat tuning curves, mean over cells): 100 % = as similar as two
repeats of the same block.
Cells: responsive in >= 1 block, AND spike amplitude stable (circus amplitude within 20 % of the start window in both
later windows; fig_unit_stability.py), AND a clear response of that polarity (mean |response| >= 2 Hz over all blocks;
uses all blocks equally, so no group is favoured).
Output: Box Figures/rf_analysis/recording_16_12_2026/fig_tuning_shape_similarity_on_off.png
"""
import sys
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import fig_tuning_shape_similarity as F  # noqa: E402
import fig_unit_stability as U  # noqa: E402

GROUPS = {"csteps": {"start": [0, 2, 4], "after white noise": [7, 9, 11, 12, 13, 15],
                     "after colour noise": [22, 23, 24, 25, 27, 29]},
          "scf": {"start": [1], "after white noise": [8, 14], "after colour noise": [26, 30]}}
MIN_HZ = 2.0


def stable_cells():
    st, amp, cells = U.load()
    ok = []
    for c in cells:
        t = st[c] / U.FS / 60
        meds = []
        for t0, t1 in U.GROUP_T.values():
            sel = (t >= t0) & (t < t1)
            meds.append(np.median(amp[c][sel]) if sel.sum() >= 50 else np.nan)
        if np.all(np.isfinite(meds)) and all(abs(m / meds[0] - 1) <= 0.2 for m in meds[1:]):
            ok.append(c)
    return set(ok)


def group_means(blocks, S, fam):
    idx = {b: i for i, b in enumerate(blocks)}
    G = GROUPS[fam]
    out = {}
    ks = list(G)
    for i in range(3):
        for j in range(i, 3):
            v = [S[idx[a], idx[b]] for a in G[ks[i]] for b in G[ks[j]] if a != b]
            out[(i, j)] = np.nanmean(v) if v else np.nan
    return out


MIN_DIAG = 0.05  # row mode: rows whose own repeat match is below this are greyed out (division unstable)


def main(mode="raw"):
    """mode "raw": raw r, boxed diagonal = repeat match. mode "row": each row divided by its own diagonal
    (1 = block B matches block A as well as A's own repeats match each other; not symmetric)."""
    D = pd.read_pickle(F.CACHE)
    stable = stable_cells()
    print("amplitude-stable cells:", len(stable))
    fig = plt.figure(figsize=(22, 21))
    full = dict(F.COLS)
    for row, fam in enumerate(("csteps", "scf")):
        d0 = D[D.fam == fam]
        resp = set(d0[d0.resp].cell.unique())
        half = len(full[fam]) // 2
        for j, (pol, cols) in enumerate((("OFF", full[fam][:half]), ("ON", full[fam][half:]))):
            strength = d0.groupby("cell")[cols].mean().abs().mean(1)
            cells = sorted(resp & stable & set(strength.index[strength >= MIN_HZ]))
            d = d0[d0.cell.isin(cells)]
            F.COLS[fam] = cols
            blocks, t, S = F.similarity(d, fam, norm="raw")
            F.COLS[fam] = full[fam]
            n = len(blocks)
            R = S.copy()
            if mode == "row":
                dg_raw = np.diag(R).copy()
                S = R / dg_raw[:, None]
                S[dg_raw < MIN_DIAG, :] = np.nan
            if fam == "csteps":
                ax = fig.add_axes([0.14 + j * 0.49, 0.53, 0.31, 0.36])
            else:
                ax = fig.add_axes([0.17 + j * 0.49, 0.15, 0.22, 0.22])
            vmax = np.nanpercentile(S, 98) if mode == "raw" else 1.2
            cmap = plt.get_cmap("Blues").copy()
            cmap.set_bad("#e6e6e6")
            im = ax.imshow(np.ma.masked_invalid(S), cmap=cmap, vmin=0, vmax=vmax)
            for a in range(n):
                for b in range(n):
                    if mode == "row" and not np.isfinite(S[a, b]) and b == 0:
                        ax.text((n - 1) / 2, a, f"repeat match only {np.diag(R)[a]:.2f} - too noisy to scale",
                                ha="center", va="center", fontsize=7 if n > 6 else 9, color="#777777")
                    if np.isfinite(S[a, b]):
                        ax.text(b, a, f"{S[a, b]:.2f}".replace("0.", ".").replace("-.", "-."), ha="center",
                                va="center", fontsize=6.5 if n > 6 else 10,
                                color="white" if S[a, b] > 0.7 * vmax else "black",
                                fontweight="bold" if a == b else None)
                ax.add_patch(plt.Rectangle((a - 0.5, a - 0.5), 1, 1, fill=False, ec="black", lw=1.2))
            labs = [F.block_label(fam, b, tt) for b, tt in zip(blocks, t)]
            ax.set_xticks(range(n), [f"#{b} {tt:.0f} min" for b, tt in zip(blocks, t)], rotation=90, fontsize=7.5 if n > 6 else 9)
            ax.set_yticks(range(n), labs, fontsize=7.5 if n > 6 else 9)
            for lab_set in (ax.get_xticklabels(), ax.get_yticklabels()):
                for tl, b in zip(lab_set, blocks):
                    tl.set_color(F.COND_C[F.COND[fam][b]])
                    tl.set_fontweight("bold")
            cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
            cb.set_label("match between single repeats (r)" if mode == "raw" else
                         "match relative to the row block's own repeats (1 = no change)", fontsize=8.5)
            gm = group_means(blocks, S, fam)
            f0 = lambda v: "-" if not np.isfinite(v) else f"{v:.2f}"  # noqa: E731
            dg = np.diag(R)
            G_ = GROUPS[fam]
            rel = {g: np.nanmean([dg[blocks.index(b)] for b in bs]) for g, bs in G_.items()}
            gtxt0 = ("repeat match (boxed diagonal): start {:.2f}, after white noise {:.2f}, after colour noise {:.2f}"
                     .format(*rel.values()))
            if mode == "row":
                gtxt0 = gtxt0.replace("(boxed diagonal)", "(raw r, = 1 after scaling)")
            gtxt = (f"between blocks: within start {f0(gm[(0, 0)])}, after white noise {f0(gm[(1, 1)])}, after colour noise "
                    f"{f0(gm[(2, 2)])}\nstart vs after white noise {f0(gm[(0, 1)])}, start vs after colour noise "
                    f"{f0(gm[(0, 2)])}, white vs colour {f0(gm[(1, 2)])}")
            letter = "abcd"[row * 2 + j]
            ax.set_title(f"{letter}  {fam} {pol} steps only (n = {len(cells)} cells)\n{gtxt0}\n{gtxt}", loc="left",
                         fontsize=9.5, color=F.COND_C["noise"] if pol == "OFF" else "#b07800")
            print(fam, pol, len(cells), {k: f0(v) for k, v in gm.items()})
    foot_row = ("Each row is divided by its own diagonal (that block's repeat-to-repeat match): a square = how well the "
                "column block matches the row block, relative to how well the row block matches itself; 1 = no change "
                "beyond the row block's repeat noise. Not symmetric (each row uses its own diagonal). Rows whose repeat "
                f"match is below {MIN_DIAG} are greyed (dividing by ~0 gives meaningless numbers). ")
    fig.text(0.07, 0.008, textwrap.fill((foot_row if mode == "row" else "") +
        "Each square = correlation between two blocks' single-repeat tuning curves (OFF steps only, or ON steps only), "
        "mean over cells. Boxed diagonal = two repeats of the SAME block = the best match possible given repeat noise; "
        "compare each square with the diagonal values of its two blocks (similar = no change beyond noise). Raw values "
        "are shown in the main version because ON reliability differs a lot between blocks (early ON responses are "
        "stronger). Cells: spike amplitude stable within 20 % across the recording, and mean OFF (or ON) "
        "response >= 2 Hz. csteps: levels 10-90 % (100 % steps left out). scf groups: start #1; after white noise #8, #14; after colour noise #26, #30. Tick colour = "
        "what came before the block.", 230), fontsize=8.5)
    fig.suptitle("16/12/2026: tuning shape match between blocks - OFF and ON steps separately (amplitude-stable "
                 "cells)" + (", each row scaled to its own repeat match" if mode == "row" else ""), x=0.07, ha="left",
                 fontsize=13)
    out = F.OUT / ("fig_tuning_shape_similarity_on_off.png" if mode == "raw" else
                   "fig_tuning_shape_similarity_on_off_row_scaled.png")
    fig.savefig(out, dpi=110)
    print("->", out)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "raw")
