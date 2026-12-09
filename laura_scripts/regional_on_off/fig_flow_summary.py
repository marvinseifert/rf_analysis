"""
Flow summary figures (9 Dec 2026, Laura): csteps class -> white-noise STA sign -> ON surround vs OFF centre.
  python fig_flow_summary.py            all 15 recordings with a white-noise RF
  python fig_flow_summary.py 03_12_2026 one recording, plus its chromatic panel (colour ON at the centre / in the ring)

Left: cells with csteps QI > 0.5, by csteps class (ON only / ON-OFF / OFF only; on_off_by_region_cells.csv).
Middle: of each class, white STA ON / OFF / no clear white RF (QI <= 10 or no clear STA; sta_vs_csteps_cells.csv).
Right: area-weighted ON surround / OFF centre of the OFF-STA cells (surround_ring_test.csv; all recordings: random
sample of OFF-only and ON-OFF cells + all ON-only; 03/12: every cell). > 1 = a full-field step could drive the ON surround
more than the OFF centre (rough linear estimate).
Chromatic panel (03/12 only, pooled colour noise sets A-D): % of the OFF-STA cells of each class with a colour ON lobe at
the RF centre (scf_pred.pkl lobe z > 3, 64 um) and with that colour ON in the ring 96-256 um (ring z > 3; F18 method,
kernel_stack.npz).
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch, Polygon

OUT = Path("/home/laura/Box/SUSSEX/Experiments/Zebrafish/Figures/rf_analysis/regional_on_off")
AREA = (250 ** 2 - 100 ** 2) / 50 ** 2
CLS = [("ON", "ON only", "#f2a900"), ("ON-OFF", "ON-OFF", "#8c8c8c"), ("OFF", "OFF only", "#2580e0"),
       ("no clear step response", "no clear step\nresponse", "#e6e6e6")]
STA = [("ON", "ON STA", "#f2a900"), ("OFF", "OFF STA", "#2580e0"), ("none", "no clear\nwhite RF", "#eeeeee")]
LEDS = ["610", "500", "420", "365"]
LED_C = {"610": "red", "500": "green", "420": "blue", "365": "#5b2c83"}
GAP = 0.04
MIN_H = 0.075          # small groups are drawn at least this tall (noted on the figure)


def load(rec=None):
    C = pd.read_csv(OUT / "on_off_by_region_cells.csv")
    S = pd.read_csv(OUT / "sta_vs_csteps_cells.csv")
    R = pd.read_csv(OUT / "surround_ring_test_v2.csv")
    recs = sorted(S.recording.unique()) if rec is None else [rec]
    C = C[C.recording.isin(recs)]
    D = C.merge(S[["recording", "cell", "sta"]], on=["recording", "cell"], how="left")
    D["sta"] = D.sta.fillna("none")
    R = R.assign(aw=lambda x: x.antagonism * AREA, same_aw=lambda x: x.same * AREA)
    R["agree"] = R.same_aw > R.aw
    if rec is None:      # all recordings: only the random sample of surround_ring_test.py (same seed), not the extra 03/12 cells
        A = S[S.sta == "OFF"]
        rng = np.random.default_rng(0)
        keep = [A[A.csteps == "ON"]]
        for g in ("OFF", "ON-OFF"):
            x = A[A.csteps == g]
            keep.append(x.iloc[rng.choice(len(x), min(60, len(x)), replace=False)])
        keep = pd.concat(keep + [S[(S.sta == "ON") & (S.csteps != "csteps QI <= 0.5")]])
        R = R.merge(keep[["recording", "cell"]], on=["recording", "cell"])
    opp_, same_ = R.ring_opp_z > 3, R.ring_same_z > 3
    R["ring_cat"] = np.select([opp_ & ~same_, opp_ & same_, same_ & ~opp_], ["opposite", "both", "same"], "none")
    D = D.merge(R[["recording", "cell", "aw", "same_aw", "agree", "centre_sign", "ring_cat", "ring_opp_z"]],
                on=["recording", "cell"],
                how="left")
    D.loc[D.centre_sign.notna() & (D.centre_sign != D.sta), ["aw", "same_aw", "agree", "ring_cat", "ring_opp_z"]] = np.nan   # centre = STA sign
    return D, recs


def band(ax, x0, y0a, y0b, x1, y1a, y1b, col):
    xs = np.linspace(x0, x1, 30)
    s = (1 - np.cos(np.linspace(0, np.pi, 30))) / 2
    top = y0b + (y1b - y0b) * s
    bot = y0a + (y1a - y0a) * s
    ax.add_patch(Polygon(np.c_[np.r_[xs, xs[::-1]], np.r_[top, bot[::-1]]], color=col, alpha=0.35, lw=0))


def flow(ax, D):
    n = len(D)
    y = 1.0
    right_y = 1.0
    blocks = {}
    for k, lab, col in CLS:
        x = D[D.type == k]
        if len(x) == 0:
            continue
        subs = [len(x[x.sta == s_]) / n * (1 - GAP * 4) for s_, _, _ in STA]
        subs = [max(v, MIN_H) if v > 0 else 0 for v in subs]
        h = sum(subs)
        ax.add_patch(FancyBboxPatch((0, y - h), 0.22, h, boxstyle="round,pad=0,rounding_size=0.01", color=col))
        ax.text(0.11, y - h / 2, f"{lab}\n{len(x)} ({100 * len(x) / n:.0f}%)", ha="center", va="center", fontsize=9,
                fontweight="bold", color="black" if k != "OFF" else "white")
        yy = y
        for s, slab, scol in STA:
            xs = x[x.sta == s]
            if len(xs) == 0:
                continue
            hs = max(len(xs) / n * (1 - GAP * 4), MIN_H)
            ry = right_y
            band(ax, 0.22, yy - hs, yy, 0.55, ry - hs, ry, scol if s != "none" else "#cccccc")
            ax.add_patch(FancyBboxPatch((0.55, ry - hs), 0.2, hs, boxstyle="round,pad=0,rounding_size=0.005",
                                        color=scol, ec="#999999", lw=0.5))
            if hs > 0.03:
                ax.text(0.65, ry - hs / 2, f"{slab.replace(chr(10), ' ')}: {len(xs)}", ha="center", va="center",
                        fontsize=8.5, color="white" if s == "OFF" else "black")
            else:      # small box: label to the right
                ax.text(0.765, ry - hs / 2, f"{slab.replace(chr(10), ' ')}: {len(xs)}", ha="left", va="center",
                        fontsize=8, color="#333333")
            blocks[(k, s)] = (ry - hs, ry, xs)
            yy -= hs
            right_y -= hs
        right_y -= GAP / 2
        y -= h + GAP
    ax.set_xlim(-0.02, 0.95); ax.set_ylim(min(y, right_y) - 0.02, 1.02)
    ax.axis("off")
    ax.text(0.11, 1.03, "csteps class\n(QI > 0.5)", ha="center", va="bottom", fontsize=10, fontweight="bold")
    ax.text(0.65, 1.03, "white-noise STA\n(QI > 10)", ha="center", va="bottom", fontsize=10, fontweight="bold")
    return blocks


def surround(ax, blocks, ylim, ax_flow=None):
    from matplotlib.patches import ConnectionPatch, Rectangle
    ccol = {k: c for k, _, c in CLS}
    cname = {k: lab.replace("\n", " ") for k, lab, _ in CLS}
    for (k, s), (y0, y1, xs) in blocks.items():
        if s not in ("ON", "OFF") or k == "no clear step response" or xs.aw.notna().sum() == 0:
            continue
        edge = ccol[k] if k != "no clear step response" else "#bbbbbb"
        ax.add_patch(Rectangle((0.052, y0), 59, y1 - y0, fill=False, ec=edge, lw=2.2, zorder=5, clip_on=False))
        ax.text(0.06, y1 - 0.003, f" {cname[k]}, {s} STA", ha="left",
                va="top", fontsize=7.5, color="black",
                fontweight="bold", zorder=6, bbox=dict(fc="white", ec=edge, lw=1, pad=1.5))
        if ax_flow is not None:
            ym = (y0 + y1) / 2
            ax.add_artist(ConnectionPatch(xyA=(0.755, ym), coordsA=ax_flow.transData, xyB=(0.05, ym),
                                          coordsB=ax.transData, arrowstyle="-|>", color=edge, lw=1.8,
                                          mutation_scale=14, zorder=4))
        xv = xs.dropna(subset=["aw"])
        v = xv.aw.clip(lower=0.05)
        sig = (xv.ring_opp_z > 3).values
        agree = xs.agree.dropna()
        ym = (y0 + y1) / 2
        ax.axhspan(y0, y1, color="#f6f6f6", lw=0)
        if len(v):
            jit = np.random.default_rng(len(v)).uniform(-0.35, 0.35, len(v)) * (y1 - y0) * 0.8 / 0.7
            dc = "#f2a900" if s == "OFF" else "#2580e0"
            ax.scatter(v[sig], (ym + jit)[sig], s=14, color=dc, alpha=0.85)                       # significant ring
            ax.scatter(v[~sig], (ym + jit)[~sig], s=14, facecolors="none", edgecolors=dc, lw=0.9)  # not significant
            ax.plot([np.median(v)] * 2, [y0 + 0.1 * (y1 - y0), y1 - 0.1 * (y1 - y0)], color="black", lw=2)
            pass
        else:
            ax.text(0.3, ym, "not measured", va="center", fontsize=8, color="#999999")
    ax.axvline(1, color="#999999", ls="--", lw=1)
    ax.set_xscale("log"); ax.set_xlim(0.05, 60); ax.set_ylim(*ylim)
    ax.set_yticks([])
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.set_xlabel("opposite-sign surround / centre\n(area-weighted, white STA)")
    ax.set_title("Opposite-sign surround vs centre\n(amber = ON surround, blue = OFF;\nopen = surround not significant)",
                 fontsize=10, fontweight="bold")


def table_panel(fig, blocks, ax_flow, x0):
    """One row per STA group (aligned with its box in the flow):
    a) centre sign (= STA sign); b) surround: none / same sign only / opposite sign (opposite only or both), ring 100-250 um,
    z > 3; c/d) opposite-surround / centre (area-weighted) - median over cells WITH a significant opposite surround;
    prediction: step polarity = surround polarity if a significant opposite surround is stronger than the centre (ratio > 1),
    otherwise the centre polarity; compared with the csteps class of the group."""
    from matplotlib.patches import Circle, ConnectionPatch
    pol_c = {"ON": "#f2a900", "OFF": "#2580e0"}
    cname = {k: lab.replace("\n", " ") for k, lab, _ in CLS}
    ccol = {k: c for k, _, c in CLS}
    cols = dict(centre=x0, surr=x0 + 0.05, ratio=x0 + 0.2, pred=x0 + 0.285)
    ytop = fig.transFigure.inverted().transform(ax_flow.transData.transform((0, 1.03)))[1]
    heads = [("centre", "a) centre"), ("surr", "b) surround?  c) polarity vs centre\n(% of cells; ring 100-250 um)"),
             ("ratio", "d) opposite surr. /\ncentre (median)"), ("pred", "predicted step response\n(% of cells) vs csteps")]
    for key, h in heads:
        fig.text(cols[key], ytop, h, fontsize=9, fontweight="bold", va="bottom")
    for (k, s_), (b0, b1, xs) in blocks.items():
        if s_ not in ("ON", "OFF") or k == "no clear step response":
            continue
        x = xs.dropna(subset=["aw", "ring_cat"])
        if len(x) == 0:
            continue
        opp = "ON" if s_ == "OFF" else "OFF"
        ym = (b0 + b1) / 2
        yf = fig.transFigure.inverted().transform(ax_flow.transData.transform((0, ym)))[1]
        fig.add_artist(ConnectionPatch(xyA=(0.755, ym), coordsA=ax_flow.transData, xyB=(cols["centre"] - 0.004, yf),
                                       coordsB=fig.transFigure, arrowstyle="-|>", color=ccol[k], lw=1.6, mutation_scale=13))
        # a) centre
        ca = fig.add_axes([cols["centre"], yf - 0.016, 0.032 * fig.get_figheight() / fig.get_figwidth(), 0.032])
        ca.set_xlim(-1, 1); ca.set_ylim(-1, 1); ca.set_aspect("equal"); ca.axis("off")
        ca.add_patch(Circle((0, 0), 0.9, color=pol_c[s_]))
        fig.text(cols["centre"] + 0.022, yf, f"{s_}", va="center", fontsize=9, fontweight="bold")
        # b/c) surround type bar
        n = len(x)
        none = 100 * (x.ring_cat == "none").mean(); same = 100 * (x.ring_cat == "same").mean()
        oppo = 100 * x.ring_cat.isin(["opposite", "both"]).mean()
        ba = fig.add_axes([cols["surr"], yf - 0.009, 0.14, 0.018])
        left = 0
        for val, col, alpha, lab in ((oppo, pol_c[opp], 1.0, f"opposite ({opp})"), (same, pol_c[s_], 0.4, f"same ({s_})"),
                                     (none, "#e6e6e6", 1.0, "none")):
            ba.barh(0, val, left=left, color=col, alpha=alpha, height=1)
            if val >= 14:
                ba.text(left + val / 2, 0, f"{val:.0f}", ha="center", va="center", fontsize=7.5,
                        color="white" if col == pol_c[opp] else "black")
            left += val
        ba.set_xlim(0, 100); ba.set_ylim(-0.5, 0.5); ba.axis("off")
        fig.text(cols["surr"], yf + 0.013, f"{cname[k]}, {s_} STA (n = {n})", fontsize=7.5, color="#444444")
        # d) ratio among cells with a significant opposite surround
        so = x[x.ring_cat.isin(["opposite", "both"])]
        if len(so):
            med = so.aw.median()
            fig.text(cols["ratio"], yf, f"{med:.2f}" + (f"  ({opp} > {s_})" if med > 1 else f"  ({s_} > {opp})"),
                     va="center", fontsize=9, fontweight="bold" if med > 1 else "normal")
            fig.text(cols["ratio"], yf - 0.013, f"n = {len(so)}", va="center", fontsize=7, color="#666666")
        else:
            fig.text(cols["ratio"], yf, "-", va="center", fontsize=9)
        # prediction: surround polarity if a significant opposite surround is stronger than the centre
        pred = np.where(x.ring_cat.isin(["opposite", "both"]) & (x.aw > 1), opp, s_)
        p_on = 100 * np.mean(pred == "ON")
        pa = fig.add_axes([cols["pred"], yf - 0.009, 0.075, 0.018])
        pa.barh(0, p_on, color=pol_c["ON"], height=1); pa.barh(0, 100 - p_on, left=p_on, color=pol_c["OFF"], height=1)
        for lft, val in ((0, p_on), (p_on, 100 - p_on)):
            if val >= 15:
                pa.text(lft + val / 2, 0, f"{val:.0f}", ha="center", va="center", fontsize=7.5, color="white")
        pa.set_xlim(0, 100); pa.set_ylim(-0.5, 0.5); pa.axis("off")
        fig.text(cols["pred"] + 0.08, yf, f"csteps: {cname[k]}", va="center", fontsize=8.5, color=ccol[k] if k != "ON-OFF" else "#555555",
                 fontweight="bold")
    fig.text(cols["surr"], 0.075, "b/c) opposite sign = surround polarity (solid); same sign as the centre (pale); none = grey."
             "\nd) only cells with a significant opposite surround (n below).  Prediction: the surround's polarity\nif it is "
             "stronger than the centre (ratio > 1), otherwise the centre's; amber = ON, blue = OFF.", fontsize=8)


def icons(fig, ax2, blocks, x_fig):
    """Per STA group: a centre-surround symbol (inner disk = centre polarity = STA sign, ring = opposite polarity; ring
    drawn thicker when the median opposite-surround/centre ratio is > 1) and a plain-language comparison."""
    from matplotlib.patches import Circle, Wedge
    pol_c = {"ON": "#f2a900", "OFF": "#2580e0"}
    fig.canvas.draw()
    for (k, s_), (b0, b1, xs) in blocks.items():
        if s_ not in ("ON", "OFF") or k == "no clear step response":
            continue
        v = xs.aw.dropna()
        if len(v) == 0:
            continue
        med = np.median(v)
        opp = "ON" if s_ == "OFF" else "OFF"
        ym = (b0 + b1) / 2
        yfig = fig.transFigure.inverted().transform(ax2.transData.transform((1, ym)))[1]
        size = 0.036
        ia = fig.add_axes([x_fig, yfig - size / 2, size * fig.get_figheight() / fig.get_figwidth(), size])
        ia.set_xlim(-1.1, 1.1); ia.set_ylim(-1.1, 1.1); ia.set_aspect("equal"); ia.axis("off")
        ring_w = 0.55 if med > 1 else 0.25          # thick ring = surround stronger than centre
        ia.add_patch(Wedge((0, 0), 1.0, 0, 360, width=ring_w, color=pol_c[opp], alpha=0.9))
        ia.add_patch(Circle((0, 0), 1.0 - ring_w - 0.05, color=pol_c[s_]))
        rel = "<" if med > 1 else ">"
        word = "stronger" if med > 1 else "weaker"
        sig_ = xs.dropna(subset=["aw"]).ring_opp_z.values > 3
        fig.text(x_fig + 0.03, yfig + 0.008, f"{s_} centre {rel} {opp} surround\nmedian {med:.2f}; > 1 and significant "
                 f"in {100 * np.mean((v.values > 1) & sig_):.0f}% (n = {len(v)})", va="center", fontsize=8.5,
                 fontweight="bold" if med > 1 else "normal")
        # surround categories (ring 100-250 um, z > 3): opposite only / both / same sign only / no clear ring
        rc = xs.ring_cat.dropna()
        if len(rc):
            ba = fig.add_axes([x_fig + 0.03, yfig - 0.022, 0.13, 0.011])
            left = 0
            cols = {"opposite": pol_c[opp], "both": "#9a9a9a", "same": pol_c[s_], "none": "#e8e8e8"}
            alph = {"opposite": 1.0, "both": 1.0, "same": 0.45, "none": 1.0}
            for cat in ("opposite", "both", "same", "none"):
                f = 100 * (rc == cat).mean()
                ba.barh(0, f, left=left, color=cols[cat], alpha=alph[cat], height=1)
                if f >= 12:
                    ba.text(left + f / 2, 0, f"{f:.0f}", ha="center", va="center", fontsize=6.5,
                            color="white" if cat in ("opposite", "both") else "black")
                left += f
            ba.set_xlim(0, 100); ba.set_ylim(-0.5, 0.5); ba.axis("off")


def balance(fig, blocks, ylim, ax_flow, rect):
    """Right part: per STA group, centre vs surround in centre units (area-weighted, white STA; centre = 1),
    and the 'winner' = centre (1) vs the opposite-sign ring (Laura 9 Dec: the definition that also counted the same-sign
    ring was dropped)."""
    from matplotlib.patches import ConnectionPatch, Rectangle
    x0, y0, W, H = rect
    axc = fig.add_axes([x0 + W * 0.06, y0, W * 0.5, H])
    axw = fig.add_axes([x0 + W * 0.8, y0, W * 0.18, H])
    ccol = {k: c for k, _, c in CLS}
    cname = {k: lab.replace("\n", " ") for k, lab, _ in CLS}
    pol_c = {"ON": "#f2a900", "OFF": "#2580e0"}
    for (k, s_), (b0, b1, xs) in blocks.items():
        if s_ not in ("ON", "OFF") or k == "no clear step response":
            continue
        x = xs.dropna(subset=["aw", "same_aw"])
        if len(x) == 0:
            continue
        opp = "ON" if s_ == "OFF" else "OFF"
        ym, hh = (b0 + b1) / 2, (b1 - b0)
        bh = min(hh * 0.24, 0.0135)
        edge = ccol[k]
        for ax in (axc, axw):
            ax.add_patch(Rectangle((-10, b0), 100, hh, fill=False, ec=edge, lw=2, zorder=5, clip_on=True))
        vals = [("centre", 1.0, None, s_, 1.0),
                ("ring, same sign", x.same_aw.median(), x.same_aw.quantile([.25, .75]).values, s_, 0.45),
                ("ring, opposite sign", x.aw.median(), x.aw.quantile([.25, .75]).values, opp, 1.0)]
        for j, (lab, v, iq, pol, alpha) in enumerate(vals):
            yy = ym + (1 - j) * bh * 1.15
            axc.barh(yy, v, bh, color=pol_c[pol], alpha=alpha, zorder=6)
            if iq is not None:
                axc.plot(iq, [yy, yy], color="#333333", lw=1, zorder=7)
            axc.text(-0.08, yy, f"{lab}", ha="right", va="center", fontsize=7, zorder=7)
            axc.text(min(max(v, iq[1] if iq is not None else v) + 0.08, 3.45), yy, f"{v:.2f}", va="center", fontsize=7.5,
                     zorder=7, clip_on=False)
        # winner per cell, two definitions
        for wj, (wlab, tot_c) in enumerate((("centre vs\nopposite ring", pd.Series(1.0, index=x.index)),)):
            win = np.where(tot_c >= x.aw, s_, opp)
            p_on = 100 * np.mean(win == "ON")
            yy = ym
            axw.barh(yy, p_on, bh * 1.2, color=pol_c["ON"], zorder=6)
            axw.barh(yy, 100 - p_on, bh * 1.2, left=p_on, color=pol_c["OFF"], zorder=6)
            axw.text(p_on / 2, yy, f"{p_on:.0f}" if p_on >= 12 else "", ha="center", va="center", fontsize=7, zorder=7)
            axw.text(p_on + (100 - p_on) / 2, yy, f"{100 - p_on:.0f}" if p_on <= 88 else "", ha="center", va="center",
                     fontsize=7, color="white", zorder=7)
            axw.text(-3, yy, wlab, ha="right", va="center", fontsize=6.5, zorder=7)
        axw.text(101, ym, f"n = {len(x)}", ha="left", va="center", fontsize=7.5)
        axc.text(-1.1, b1 - hh * 0.03, f" {cname[k]}, {s_} STA", ha="left", va="top", fontsize=7.5, fontweight="bold",
                 zorder=7)
        fig.add_artist(ConnectionPatch(xyA=(0.755, ym), coordsA=ax_flow.transData, xyB=(-1.1, ym), coordsB=axc.transData,
                                       arrowstyle="-|>", color=edge, lw=1.6, mutation_scale=13, zorder=4))
    for ax in (axc, axw):
        ax.set_ylim(*ylim); ax.set_yticks([])
        ax.spines[["top", "right", "left"]].set_visible(False)
    axc.set_xlim(-1.1, 3.4); axc.set_xticks([0, 1, 2, 3])
    for b in axc.patches:
        b.set_clip_on(True)
    axc.axvline(0, color="#999999", lw=0.6); axc.axvline(1, color="#cccccc", lw=0.6, ls=":")
    axc.set_xlabel("strength in centre units\n(area-weighted, white STA; bar = median, line = IQR)", fontsize=8.5)
    axc.set_title("Centre vs surround\n(amber = ON, blue = OFF)", fontsize=10, fontweight="bold")
    axw.set_xlim(0, 100); axw.set_xlabel("% of cells", fontsize=8.5)
    axw.set_title("Winner: centre vs opposite ring\n(% of cells; amber = ON wins,\nblue = OFF wins)", fontsize=10,
                  fontweight="bold")


def chromatic(fig, D, rect):
    """03/12. ON-OFF and OFF-only columns: % of the OFF-STA cells with each colour ON (up) / OFF (down) at the RF centre
    (top row; scf_pred lobe z, QI > 10) and in the surround ring (bottom row; ring z, F18 method), |z| > 3.
    ON-only column: the 2 cells individually - colour z at the centre and in the ring (up = ON, down = OFF)."""
    sys.path.insert(0, "/home/laura/PycharmProjects/rf_analysis/laura_scripts/03_12_2026p0_exploration")
    sys.path.insert(0, "/home/laura/PycharmProjects/rf_analysis/laura_scripts/03_12_2026p0_exploration/F_white_vs_colour_prediction")
    from config import CACHE
    from fig_F18_white_surround_source import cell_stats
    ks = np.load(CACHE / "kernel_stack.npz")
    STK = ks["sta"]; cells = list(ks["cells"]); leds = [str(l) for l in ks["leds"]]
    p = pd.read_pickle(CACHE / "scf_pred.pkl")
    pc = p[p.scale == "centre"]
    z = pc.pivot(index="cell", columns="channel", values="lobe_z")
    q = pc.pivot(index="cell", columns="channel", values="qi")
    loc = pc.groupby("cell")[["y", "x"]].first()
    X = D[(D.sta == "OFF") & D.type.isin(["ON", "ON-OFF", "OFF"]) & D.cell.isin(cells)]
    rows = []
    for _, r in X.iterrows():
        st = cell_stats(STK[cells.index(r.cell)], int(loc.loc[r.cell, "y"]), int(loc.loc[r.cell, "x"]), leds)
        for l in LEDS:
            good = q.loc[r.cell, l] > 10
            zc = z.loc[r.cell, l] if good else np.nan
            rows.append(dict(type=r.type, cell=int(r.cell), aw=r.aw, led=l, zc=zc, zr=st[l]["z"],
                             centre_on=bool(good and zc > 3), centre_off=bool(good and zc < -3),
                             ring_on=bool(st[l]["z"] > 3), ring_off=bool(st[l]["z"] < -3)))
    T = pd.DataFrame(rows)
    x0, y0, W, H = rect
    cw = W / 0.82
    # ON-only column: each cell
    on_cells = sorted(T[T.type == "ON"].cell.unique())
    for ci, c in enumerate(on_cells[:2]):
        t = T[T.cell == c].set_index("led")
        ax = fig.add_axes([x0, y0 + (1 - ci) * H / 2, W, H / 2 * 0.62])
        xs = np.arange(4)
        zc = t.loc[LEDS, "zc"].values; zr = t.loc[LEDS, "zr"].values
        ax.bar(xs - 0.19, np.nan_to_num(zc), 0.36, color=[LED_C[l] for l in LEDS], label="RF centre")
        ax.bar(xs + 0.19, zr, 0.36, color=[LED_C[l] for l in LEDS], alpha=0.4, hatch="//", edgecolor="white",
               label="surround ring")
        for xi, v in zip(xs, zc):
            if np.isnan(v):
                ax.text(xi - 0.19, 0.5, "no RF", ha="center", fontsize=6.5, rotation=90, color="#888888")
        ax.axhline(0, color="#333333", lw=0.8)
        ax.axhline(3, color="#bbbbbb", lw=0.6, ls=":"); ax.axhline(-3, color="#bbbbbb", lw=0.6, ls=":")
        ax.set_xticks(xs, LEDS, fontsize=8)
        for t_, l in zip(ax.get_xticklabels(), LEDS):
            t_.set_color(LED_C[l])
        lim = max(8, np.nanmax(np.abs(np.r_[zc, zr])) * 1.15)
        ax.set_ylim(-lim, lim)
        ax.text(3.55, lim * 0.85, "ON", fontsize=8.5, fontweight="bold", color="#b07800", ha="left")
        ax.text(3.55, -lim * 0.85, "OFF", fontsize=8.5, fontweight="bold", color="#2580e0", ha="left")
        ax.set_ylabel("colour STA z", fontsize=8.5)
        ax.spines[["top", "right"]].set_visible(False)
        aw_ = t.aw.iloc[0]
        ax.set_title(f"ON-only cell {c} (OFF white STA)\nwhite ON surround / OFF centre {aw_:.2f}", fontsize=9.5,
                     fontweight="bold", loc="left")
        if c == 49:      # the cell that fits: violet/red ON surround around a green/violet OFF centre (Laura: border)
            from matplotlib.patches import Rectangle
            bb = ax.get_position()
            fig.add_artist(Rectangle((bb.x0 - 0.035, bb.y0 - 0.035), bb.width + 0.06, bb.height + 0.095,
                                     transform=fig.transFigure, fill=False, ec="#f2a900", lw=2.5))
        if ci == 1:
            from matplotlib.patches import Patch
            ax.legend(handles=[Patch(color="#777777", label="RF centre (64 um)"),
                               Patch(facecolor="#777777", alpha=0.4, hatch="//", edgecolor="white",
                                     label="surround ring (96-256 um)")], frameon=False, fontsize=7.5, ncol=2,
                      loc="upper left", bbox_to_anchor=(0, -0.14))
    return T


def main():
    rec = sys.argv[1] if len(sys.argv) > 1 else None
    D, recs = load(rec)
    chrom = rec == "03_12_2026"
    fig = plt.figure(figsize=(27 if chrom else 21, 14))
    top = 0.1
    fw = 21 / (27 if chrom else 21)
    ax = fig.add_axes([0.02 * fw, top, 0.47 * fw, 0.88 - top])
    blocks = flow(ax, D)
    table_panel(fig, blocks, ax, x0=0.52 * fw)

    txt = []
    for k, lab, _ in CLS[:3]:
        x = D[D.type == k]
        if len(x):
            on, off = (x.sta == "ON").sum(), (x.sta == "OFF").sum()
            txt.append(f"{lab}: {on} ON / {off} OFF STA")
    if chrom:
        T = chromatic(fig, D, [0.855, 0.42, 0.12, 0.44])
        fig.text(0.84, 0.935, "Colour inputs of the 2 ON-only cells\n(colour noise A-D; solid = RF centre,\nhatched = "
                 "surround ring; up = ON, down = OFF)", fontsize=10, fontweight="bold", va="top")
    title = (f"{rec.replace('_', '/')}: csteps class -> white STA -> centre and surround (cells with csteps QI > 0.5)"
             if rec else f"All {len(recs)} recordings with a white-noise RF: csteps class -> white STA -> centre and surround "
             f"(cells with csteps QI > 0.5)")
    fig.suptitle(title, x=0.02, ha="left", fontsize=13)
    fig.text(0.02, 0.008,
             "ON-OFF = significant response to both increments and decrements. Surround: per-pixel ring (100-250 um) of the "
             "opposite sign to the centre (<= 50 um) x area ratio 21;\n> 1 = the opposite surround could win for full-field "
             "steps.\n"
             "Small groups are drawn taller than their share so the numbers are readable"
             + ("." if rec else "; surround: OFF-STA cells = sample (all ON-only, 60 random OFF-only and ON-OFF), ON-STA cells = all."),
             fontsize=8)
    name = f"flow_summary_{rec}" if rec else "flow_summary_all_recordings"
    fig.savefig(OUT / f"{name}.png", dpi=110)
    print("\n".join(txt)); print("saved", name)


if __name__ == "__main__":
    main()
