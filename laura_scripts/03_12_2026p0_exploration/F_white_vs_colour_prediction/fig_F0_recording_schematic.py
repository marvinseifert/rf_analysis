"""
Figure F0 (8 Dec 2026): plain-language schematic of the factors at play in the 03/12/2026 recording.
Top: stimulus timeline (from the recording's stimulus_df). Middle: when each factor in the retina acts. Bottom: factors
that come from how we measure (stimulus and analysis). Text only summarises results in this folder (F1-F5) and the main
summary; interpretations are marked "probably" / "?".
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import FancyBboxPatch, Rectangle
from polarspike import Overview

from config import CACHE, EMPTY_HEADSTAGE_MIN, GREY, INK, OFF_C, ON_C, ROOT, save

W8 = ["660", "610", "560", "535", "500", "460", "420", "365"]
LED_C = {"610": "red", "500": "green", "420": "blue", "365": "#5b2c83"}
T = 416


def kind(name):
    n = name.lower()
    if n in ("scf", "csteps", "chirp"):
        return "fff"
    if "colour" in n:
        return "colour"
    if "white" in n:
        return "white"
    if "660" in n:
        return "red660"
    if "500nm" in n:
        return "fff500"
    return "other"


COL = {"fff": "#444444", "white": "#bdbdbd", "other": "#ececec", "red660": "#8b0000", "fff500": "#2e9e6a"}


def key_changes(fig, axs):
    """Four small data panels: long vs short wavelength balance, no overall decline, OFF decrease, first-flash ON."""
    fig.text(0.04, 0.525, "KEY CHANGES IN THE DATA", fontsize=10, fontweight="bold", color=INK)
    f = pd.read_pickle(CACHE / "fff_features.pkl")
    cons = pd.read_pickle(CACHE / "fff_consistency.pkl")
    blocks = {0: "0", 7: "92", 16: "230"}
    cells = set.intersection(*[set(cons[(cons.family == "scf") & (cons.stim == b) & cons.resp].cell) for b in blocks])
    d = f[(f.fam == "scf") & f.stim.isin(blocks) & f.cell.isin(cells)].copy()
    d["on"] = d[[f"on_{w}" for w in W8]].mean(1)
    d["off"] = d[[f"off_{w}" for w in W8]].mean(1)

    # 1 red bias
    ax = axs[0]
    x = pd.read_csv(CACHE / "cross_recording.csv")
    x = x[(x.recording.astype(str) == "03_12_2026") & (x.fam == "scf")].sort_values("t_min")
    pre = x[x.t_min < 259]
    ax.plot(pre.t_min, pre.red_uv, "o-", color="#b30000", ms=6)
    post = x[x.t_min >= 259]
    ax.plot(post.t_min, post.red_uv, "o", mfc="white", mec="#b30000", ms=6)
    ax.axhline(0, color=GREY, lw=0.6)
    ax.set_xticks([0, 92, 230, 406]); ax.set_xlabel("time (min)")
    ax.set_ylabel("← short (420/365)   long (660/610) →", fontsize=8)
    ax.set_title("1. Long-wavelength (red) responses grow\n(long vs short wavelength balance)", loc="left", fontsize=9.5)
    ax.text(406, post.red_uv.iloc[0] - 0.12, "after re-seat", fontsize=7, ha="right", color=GREY)

    # 4 ON boost
    ax = axs[3]
    for k, (b, lab, c) in enumerate([(0, "0 min (no noise before)", "#9dc8f7"), (7, "92 min (after white noise)", "#7a7a7a"),
                                     (16, "230 min (after colour noise)", "#1b64be")]):
        m = d[d.stim == b].groupby("rep").on.mean()
        ax.plot(m.index + 1, m.values, "o-", color=c, ms=4, label=lab)
    ax.set_xticks(range(1, 6)); ax.set_xlabel("scf repeat (32 s each)"); ax.set_ylabel("ON response (Hz)", fontsize=8)
    ax.set_ylim(bottom=0); ax.legend(frameon=False, fontsize=6.5, loc="lower left")
    ax.set_title("4. Big ON response to the first flash\nafter any noise (660 nm, repeat 1)", loc="left", fontsize=9.5)

    # 3 OFF decrease
    ax = axs[2]
    off = d.groupby(["stim", "cell"]).off.mean().unstack(0)
    med = off.median()
    ax.bar(range(3), [med[b] for b in blocks], color=["#9dc8f7", "#7a7a7a", "#1b64be"])
    for k, b in enumerate(blocks):
        ax.text(k, med[b] + 0.15, f"{med[b]:.1f}", ha="center", fontsize=8)
    ax.set_xticks(range(3), ["0 min", "92 min\n(after white)", "230 min\n(after colour)"], fontsize=8)
    ax.set_ylabel("OFF response (Hz, median)", fontsize=8)
    ax.set_title(f"3. OFF responses halve after\nthe white noise (same {len(cells)} cells)", loc="left", fontsize=9.5)

    # 2 no overall decline: responsive cells per full-field block
    ax = axs[1]
    for fam, stims, mk, c in [("scf", [0, 7, 16, 26], "o", "#257de0"), ("csteps", [1, 8, 17, 27], "s", "#0b2f5e")]:
        n = [int(cons[(cons.family == fam) & (cons.stim == st) & cons.resp].cell.nunique()) for st in stims]
        t = [0, 92, 230, 406]
        ax.plot(t[:3], n[:3], mk + "-", color=c, ms=6, label=fam)
        ax.plot(t[3], n[3], mk, mfc="white", mec=c, ms=6)
    ax.set_ylim(0, 130); ax.set_xticks([0, 92, 230, 406]); ax.set_xlabel("time (min)")
    ax.set_ylabel("cells responding\n(reliable over repeats)", fontsize=8)
    ax.legend(frameon=False, fontsize=7, loc="lower left")
    ax.text(406, 50, "after re-seat", fontsize=7, ha="right", color=GREY)
    ax.text(92, 50, "OFF dip", fontsize=7, ha="center", color=OFF_C)
    ax.set_title("2. No overall decline: the retina\nstays responsive (it drifts)", loc="left", fontsize=9.5)

    for ax in axs:
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(labelsize=7.5)


def main():
    stim = Overview.Recording.load(ROOT / "overview").dataframes["stimulus_df"]
    stim = stim.assign(t0=stim.begin_fr / stim.sampling_freq / 60, t1=stim.end_fr / stim.sampling_freq / 60)

    fig = plt.figure(figsize=(16, 15))
    ax0 = fig.add_axes([0.04, 0.855, 0.94, 0.08])
    ax1 = fig.add_axes([0.04, 0.565, 0.94, 0.28], sharex=ax0)
    ax2 = fig.add_axes([0.02, 0.01, 0.96, 0.235])
    mini = [fig.add_axes([0.05 + k * 0.245, 0.31, 0.19, 0.17]) for k in range(4)]

    # ------------------------------------------------------------ timeline
    for _, r in stim.iterrows():
        k = kind(str(r.stimulus_name))
        if k == "colour":
            for j, l in enumerate(LED_C):
                ax0.add_patch(Rectangle((r.t0, 0.1 + 0.2 * j), r.t1 - r.t0, 0.2, color=LED_C[l], alpha=0.55, lw=0))
        else:
            ax0.add_patch(Rectangle((r.t0, 0.1), r.t1 - r.t0, 0.8, color=COL[k], lw=0))
    for a, b in EMPTY_HEADSTAGE_MIN:
        ax0.axvspan(a, b, color="#b30000", lw=0)
    lab = [(30, 0.5, "white noise A", INK), (59, 0.5, "B", INK), (82, 0.5, "C", INK), (180, -0.3, "colour noise A-D (one LED at a time)", INK),
           (330, -0.3, "4px red (660 nm) noise and moving bar", INK)]
    for x, y, t, c in lab:
        ax0.text(x, y, t, ha="center", va="center", fontsize=8.5, color=c)
    for t, s in [(0, "full-field\n0 min"), (92.4, "full-field\n92 min"), (229.5, "full-field\n230 min"), (406.4, "full-field\n406 min")]:
        ax0.text(min(t + 3, 405), -0.12, s, ha="center", va="top", fontsize=8, color=INK)
    ax0.text(258, 1.05, "chip re-seated", color="#b30000", fontsize=8, ha="center", va="bottom")
    ax0.text(404.5, 1.05, "chip re-seated", color="#b30000", fontsize=8, ha="center", va="bottom")
    ax0.text(115, 0.5, "other noise\n(not analysed)", ha="center", va="center", fontsize=7.5, color=GREY)
    ax0.set_xlim(-3, T); ax0.set_ylim(-0.75, 1.3); ax0.axis("off")
    ax0.set_title("03/12/2026: what we think is going on (plain-language summary, 8 Dec 2026)", loc="left", fontsize=13, pad=14)

    # ------------------------------------------------------------ factors in the retina, over time
    ax1.set_ylim(0, 6); ax1.set_xlim(-3, T)
    ax1.axis("off")
    ax1.text(-3, 5.85, "WHAT HAPPENS IN THE RETINA, AND WHEN", fontsize=10, fontweight="bold", color=INK)

    def lane(y, x0, x1, colr, title, text, tx=None, fade=False):
        if fade:
            for k in range(20):
                ax1.add_patch(Rectangle((x0 + (x1 - x0) * k / 20, y), (x1 - x0) / 20, 0.32, color=colr, alpha=0.75 * (1 - k / 20), lw=0))
        else:
            ax1.add_patch(Rectangle((x0, y), x1 - x0, 0.32, color=colr, alpha=0.75, lw=0))
        tx = x1 + 4 if tx is None else tx
        ax1.text(tx, y + 0.16, f"$\\bf{{{title}}}$  {text}", va="center", fontsize=8.5, color=INK)

    lane(5.0, 0, 95, "#b30000", "1.\\ Red\\ (long-wavelength)\\ responses\\ start\\ weak", "and grow over ~1.5 h; short-wavelength responses stay the same\n"
         "(the retina was not dark-adapted and the RPE was on; probably re-adapting to the light - not tested)", fade=True)
    ax1.add_patch(Rectangle((0, 4.15), 413, 0.32, color="#888888", alpha=0.75, lw=0))
    ax1.text(0, 3.8, "$\\bf{2.\\ Slow\\ drift\\ all\\ day\\ (not\\ a\\ decline).}$  Responses keep changing, but cells stay responsive: the same cell often changes type between full-field blocks;\n"
             "the white RF gets slower during the white noise. RFs only predict responses measured close in time.",
             fontsize=8.5, color=INK, va="top")
    lane(2.75, 19.7, 98, OFF_C, "3.\\ Bright\\ white\\ noise\\ tires\\ the\\ OFF\\ pathway", "", tx=102)
    ax1.text(102, 2.55, "OFF responses (535-365 nm, and to white decrements) are about half their usual size for at least\n"
             "5 min afterwards (not after the dim colour noise). This makes the 92 min block look 'more ON'.",
             fontsize=8.5, color=INK, va="top")
    for t in (92.4, 229.5):
        ax1.add_patch(Rectangle((t, 1.55), 1.5, 0.32, color=ON_C, lw=0))
    ax1.text(236, 1.71, "$\\bf{4.\\ Big\\ ON\\ response\\ to\\ the\\ first\\ flash}$  after ANY noise block (the 660 nm step that starts the scf)",
             fontsize=8.5, va="center", color=INK)
    for a, b in EMPTY_HEADSTAGE_MIN:
        ax1.add_patch(Rectangle((a, 0.55), b - a, 0.32, color="#b30000", lw=0))
    ax1.text(262, 0.71, "$\\bf{5.\\ Chip\\ re-seated}$  - after this the 'same' unit may be a different cell\n"
             "(only blocks before 259 min are compared)", fontsize=8.5, va="center", color=INK)

    # ------------------------------------------------------------ factors from how we measure
    ax2.set_xlim(0, 100); ax2.set_ylim(0, 30); ax2.axis("off")
    ax2.text(0.5, 29, "WHAT COMES FROM HOW WE MEASURE", fontsize=10, fontweight="bold", color=INK)
    boxes = [
        ("6. Colour hides ON inputs",
         "Most cells get a strong OFF input from\ngreen / blue light (500, 420 nm) and a weaker\n"
         "ON input from red or UV (610, 365 nm).\nWhite noise turns all colours on together,\nso the OFF input wins and every white RF\n"
         "looks OFF. Colour noise shows the ON part.", "#eaf4ff", OFF_C),
        ("7. ON and OFF are separate one-way\n    pathways",
         "Each pathway can only make the cell fire\nmore, not less. Noise averages the two, so\nthe RF shows only the stronger one (OFF).\n"
         "A 2 s step drives each pathway on its own,\nso the same cell can fire to light ON and\nOFF steps. A linear RF cannot predict that.",
         "#fff4d6", ON_C),
        ("8. Each stimulus puts the retina in a\n    different state",
         "White noise: all 8 LEDs, ~8x brighter than\ncolour noise (1 LED at a time).\nNoise flickers fast (15 Hz) around a mean;\n"
         "scf steps up from dark, csteps step around\nthe mean. Small 32 um squares vs the whole\nscreen (which also drives the surround).",
         "#f1f1f1", GREY),
        ("9. Limits of the data",
         "Colour noise has only 4 of the 8 LEDs.\nscf has only 5 repeats (the noisiest block).\nRF and full-field blocks are hours apart.\n"
         "Light adaptation to the bright noise can't\nbe separated from the slow drift here.", "#f1f1f1", GREY),
    ]
    for k, (title, text, fc, ec) in enumerate(boxes):
        x = 0.5 + k * 25
        ax2.add_patch(FancyBboxPatch((x, 7.2), 23.5, 19.5, boxstyle="round,pad=0.4", fc=fc, ec=ec, lw=1.2))
        ax2.text(x + 1, 25.6, title, fontsize=9.5, fontweight="bold", va="top", color=INK)
        ax2.text(x + 1, 21.8, text, fontsize=8.5, va="top", color=INK, linespacing=1.35)
    ax2.text(0.5, 3.8, "Bottom line:", fontsize=10, fontweight="bold", color=INK)
    ax2.text(11, 3.8, "white RFs look OFF because colour (6) and one-way pathways (7) hide the ON inputs. Full-field responses "
             "also depend on when they\nare measured (1-4). Colour RFs measured just before a full-field block predict it best; "
             "the white RF misses almost all ON responses.", fontsize=9, va="center", color=INK)
    key_changes(fig, mini)
    save(fig, "fig_F0_recording_schematic", "F_white_vs_colour_prediction")


if __name__ == "__main__":
    main()
