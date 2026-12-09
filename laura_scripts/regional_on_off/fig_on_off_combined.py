"""
Combined figure (9 Dec 2026, Laura): per recording, grouped by retinal region, bar height = NUMBER of cells.
Top: white-noise STA polarity (QI > 10, clear STA; sta_on_off_by_region.csv). "no white RF" where the recording has none.
Bottom: csteps classes (first csteps, QI > 0.5; ON-OFF = significant response to both increments and decrements, transient
test p < 0.05; on_off_by_region.csv).
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = Path("/home/laura/Box/SUSSEX/Experiments/Zebrafish/Figures/rf_analysis/regional_on_off")
ON_C, OFF_C, ONOFF_C, NONE_C = "#f2a900", "#2580e0", "#8c8c8c", "#e6e6e6"


def main():
    cs = pd.read_csv(OUT / "on_off_by_region.csv")
    sta = pd.read_csv(OUT / "sta_on_off_by_region.csv").set_index("recording")
    cs = cs.sort_values(["region", "recording"]).reset_index(drop=True)
    x = np.arange(len(cs))
    lab = [f"{r.region}\n{r.recording}" for r in cs.itertuples()]
    bounds = [i for i in range(1, len(cs)) if cs.region[i] != cs.region[i - 1]]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(16, 10.5), sharex=True)

    on = np.array([sta.sta_ON.get(r, np.nan) for r in cs.recording], float)
    off = np.array([sta.sta_OFF.get(r, np.nan) for r in cs.recording], float)
    a1.bar(x, np.nan_to_num(off), color=OFF_C, width=0.8, label="OFF STA")
    a1.bar(x, np.nan_to_num(on), bottom=np.nan_to_num(off), color=ON_C, width=0.8, label="ON STA")
    for i in range(len(x)):
        if np.isnan(on[i]):
            a1.text(i, 3, "no white\nRF", ha="center", fontsize=7, color="#999999")
        else:
            tot = on[i] + off[i]
            a1.text(i, tot + 2, f"{int(on[i])}/{int(tot)} ON\n({100 * on[i] / tot:.0f}%)", ha="center", va="bottom",
                    fontsize=7, color="#7a5a00")
    a1.set_ylabel("white-noise RFs (cells)")
    a1.set_ylim(0, np.nanmax(on + off) * 1.18)
    a1.legend(frameon=False, ncol=2, loc="upper left")
    a1.set_title("a  White-noise STA polarity (QI > 10, clear STA)", loc="left", fontsize=11)

    bottom = np.zeros(len(cs))
    for k, col, lb in (("OFF", OFF_C, "OFF only"), ("ON-OFF", ONOFF_C, "ON-OFF (responds to both)"),
                       ("ON", ON_C, "ON only"), ("no clear step response", NONE_C, "no clear step response")):
        v = cs[k].values if k in cs else np.zeros(len(cs))
        a2.bar(x, v, bottom=bottom, color=col, width=0.8, label=lb)
        bottom += v
    for i, r in enumerate(cs.itertuples()):
        a2.text(i, r.n + 2, f"{getattr(r, '_9', 0) if False else int(cs.loc[i, 'ON-OFF'])}/{int(r.n)}\n"
                f"({cs.loc[i, '%ON-OFF']:.0f}%)", ha="center", va="bottom", fontsize=7, color="#444444")
    a2.set_ylabel("cells with csteps QI > 0.5")
    a2.set_ylim(0, cs.n.max() * 1.18)
    a2.legend(frameon=False, ncol=4, loc="upper left")
    a2.set_title("b  csteps response classes (first csteps; label = ON-OFF cells / all)", loc="left", fontsize=11)
    a2.set_xticks(x, lab, rotation=70, ha="right", fontsize=8)
    for a in (a1, a2):
        for b in bounds:
            a.axvline(b - 0.5, color="#cccccc", lw=0.8)
        a.spines[["top", "right"]].set_visible(False)
    fig.suptitle("ON / OFF across recordings, grouped by retinal region (bar height = number of cells)", x=0.01,
                 ha="left", fontsize=13)
    fig.tight_layout()
    fig.savefig(OUT / "on_off_sta_and_csteps_by_region.png", dpi=110)
    print("saved")


if __name__ == "__main__":
    main()
