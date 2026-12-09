"""
ON vs OFF cells across retinal regions (9 Dec 2026, Laura): is the high ON fraction of 15/10 (dorsal nasal) regional?

Measure, the same for every recording: the FIRST csteps presentation (white contrast steps +-100..+-10 %, 2 s each).
Per cell: ON response = firing change 0-0.5 s after each increment vs 0.5 s before; OFF = same after each decrement
(one value per step and repeat). Type (Laura's definition, 9 Dec): ON-OFF if BOTH responses are significantly > 0
(one-sided Wilcoxon over the 50-100 % steps x repeats, 0-250 ms after vs 250 ms before, p < 0.05), however unequal; ON / OFF if only one is; otherwise no clear step
response. Cells: csteps quality index (Baden QI from the master file) > 0.5, as in the clustering (chance ~0.33 with 3 repeats).
Sources: retina_master.sqlite (clustering recordings; regions from master_stimulus_selection.json, Laura 19 Nov 2026);
22/10 P0 and 03/12 from their overviews (not in the master file; 03/12 region unknown).
Output: Box Figures/rf_analysis/regional_on_off/on_off_by_region.png + .csv
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy import stats

sys.path.insert(0, "/home/laura/PycharmProjects/polarspike/polarspike/Laura_scripts")
import clustering_data_extraction_all_functions as st  # noqa: E402
from polarspike import Overview  # noqa: E402

DB = "/mnt/mea_nas/Laura/RGC_clustering/master_data_extraction/retina_master.sqlite"
SEL = "/mnt/mea_nas/Laura/RGC_clustering/master_data_extraction/master_stimulus_selection.json"
OUT = Path("/home/laura/Box/SUSSEX/Experiments/Zebrafish/Figures/rf_analysis/regional_on_off")
CON = [100, -100, 90, -90, 80, -80, 70, -70, 60, -60, 50, -50, 40, -40, 30, -30, 20, -20, 10, -10]
QI_MIN, P_SIG = 0.5, 0.05   # QI 0.5 as in the clustering (fff_threshold); with 3 repeats chance is ~0.33
EXTRA = {"22_10_2026/Phase_00": (Path("/mnt/mea_nas/Laura/zebrafish_22_10_2026/Phase_00"), "dorsal temporal"),
         "03_12_2026/Phase_00": (Path("/mnt/mea_nas/Laura/zebrafish_03_12_2026/Phase_00"), "unknown (03/12)")}


def polarity(times_s_by_rep):
    """mean ON / OFF response (Hz) and one-sided p values: is the response to increments / decrements > 0?
    (one value per step and repeat: 10 contrasts x repeats; Wilcoxon signed-rank)"""
    on_v, off_v, on_hi, off_hi = [], [], [], []
    for x in times_s_by_rep:
        cnt = lambda a, b: ((x >= a) & (x < b)).sum()
        for i, c in enumerate(CON):
            v = (cnt(2 * i, 2 * i + .5) - cnt(2 * i - .5, 2 * i)) * 2
            (on_v if c > 0 else off_v).append(v)
            # significance on the transient: 0-250 ms after vs 250 ms before (responses here are often < 100 ms)
            vt = (cnt(2 * i, 2 * i + .25) - cnt(2 * i - .25, 2 * i)) * 4
            (on_hi if c >= 50 else off_hi if c <= -50 else []).append(vt)
    def p_pos(v):
        v = np.asarray(v, float)
        return stats.wilcoxon(v, alternative="greater")[1] if np.any(v != 0) else 1.0
    return np.mean(on_v), np.mean(off_v), p_pos(on_hi), p_pos(off_hi)     # test on the 50-100 % steps


def from_master():
    regions = json.load(open(SEL))["regions"]
    db = st.MasterDataset(DB)
    stim = pd.read_sql("select recording, stimulus_index, role, group_number, selected from stimuli", db.con
                       if hasattr(db, "con") else __import__("sqlite3").connect(DB))
    obs = pd.read_sql("select recording, stimulus_index, cell_index, qi from observations",
                      __import__("sqlite3").connect(DB))
    recs = pd.read_sql("select recording, phase from recordings", __import__("sqlite3").connect(DB))
    rows = []
    for _, rr in recs.iterrows():
        rec, ph = rr.recording, rr.phase
        cs = stim[(stim.recording == rec) & (stim.role == "csteps") & (stim.selected == 1)].sort_values("group_number")
        if cs.empty:
            continue
        si = int(cs.iloc[0].stimulus_index)
        md = db.stimulus_metadata(rec, si)
        trig = np.array([int(v) for v in str(md["trigger_fr_relative"]).strip("[]").split()])
        begin, fs, nrep = int(md["begin_fr"]), float(md["sampling_freq"]), int(md["nr_repeats"])
        starts = begin + trig[::10][:nrep]
        o = obs[(obs.recording == rec) & (obs.stimulus_index == si)]
        for _, oc in o.iterrows():
            if not np.isfinite(oc.qi) or oc.qi <= QI_MIN:
                continue
            sp = db.spikes(rec, int(oc.cell_index), si)
            on, off, p_on, p_off = polarity([(sp - s) / fs for s in starts])
            rows.append(dict(recording=rec, phase=ph, region=regions.get(f"{rec}/{ph}", "not listed"),
                             cell=int(oc.cell_index), on=on, off=off, p_on=p_on, p_off=p_off))
        print(rec, flush=True)
    return pd.DataFrame(rows)


def from_overview(key, root, region):
    rec = Overview.Recording.load(root / "overview")
    s = rec.stimulus_df
    si = int(s[s.stimulus_name.str.startswith("csteps")].stimulus_index.min())
    r = s.query(f"stimulus_index=={si}").iloc[0]
    starts = (r.begin_fr + np.asarray(r.trigger_fr_relative))[::10][:int(r.nr_repeats)]
    sp = pq.read_table(root / "alldata.parquet", columns=["cell_index", "times"],
                       filters=[("times", ">=", int(starts[0]) - 20000), ("times", "<", int(starts[-1]) + 41 * 20000)]).to_pandas()
    rows = []
    edges = np.arange(0, 40.05, 0.1)
    for c, g in sp.groupby("cell_index"):
        reps = [(g.times.values - s0) / 20000 for s0 in starts]
        m = np.array([np.histogram(x, edges)[0] for x in reps], float)
        if m.sum() < 20:
            continue
        mm = m.mean(0)
        qi = np.var(mm) / np.mean(np.var(m, 1)) if np.mean(np.var(m, 1)) > 0 else 0     # Baden-style QI (unsmoothed)
        if qi <= QI_MIN:
            continue
        on, off, p_on, p_off = polarity(reps)
        rows.append(dict(recording=key.split("/")[0], phase=key.split("/")[1], region=region, cell=int(c), on=on, off=off,
                         p_on=p_on, p_off=p_off))
    print(key, flush=True)
    return pd.DataFrame(rows)


def main():
    D = pd.concat([from_master()] + [from_overview(k, *v) for k, v in EXTRA.items()], ignore_index=True)
    D["pi"] = (D.on.clip(lower=0) - D.off.clip(lower=0)) / (D.on.clip(lower=0) + D.off.clip(lower=0) + 1e-9)
    # Laura's definition (9 Dec 2026): a cell that responds at all to both increments and decrements is ON-OFF,
    # whichever response is larger. Significant = one-sided Wilcoxon p < 0.01 over steps x repeats.
    sig_on, sig_off = D.p_on < P_SIG, D.p_off < P_SIG
    D["type"] = np.select([sig_on & sig_off, sig_on, sig_off], ["ON-OFF", "ON", "OFF"], "no clear step response")
    OUT.mkdir(parents=True, exist_ok=True)
    D.to_csv(OUT / "on_off_by_region_cells.csv", index=False)
    T = D.groupby(["region", "recording"]).type.value_counts().unstack().fillna(0).astype(int)
    T["n"] = T.sum(1)
    for k in ("ON", "OFF", "ON-OFF", "no clear step response"):
        T[f"%{k}"] = (100 * T.get(k, 0) / T.n).round(0)
    T = T.sort_index()
    T.to_csv(OUT / "on_off_by_region.csv")
    print(T.to_string())
    fig, ax = plt.subplots(figsize=(15, 6.5))
    lab = [f"{rg}\n{rc}" for rg, rc in T.index]
    x = np.arange(len(T))
    bottom = np.zeros(len(T))
    for k, col in (("OFF", "#2580e0"), ("ON-OFF", "#9b9b9b"), ("ON", "#f2a900"), ("no clear step response", "#eeeeee")):
        v = T[f"%{k}"].values
        ax.bar(x, v, bottom=bottom, color=col, label=k, width=0.8)
        bottom += v
    for i, n in enumerate(T.n):
        ax.text(i, 101, str(n), ha="center", fontsize=7.5)
    ax.set_xticks(x, lab, rotation=70, ha="right", fontsize=7.5)
    ax.set_ylabel("% of responsive cells (first csteps)"); ax.set_ylim(0, 106)
    ax.legend(frameon=False, ncol=3, loc="upper left", bbox_to_anchor=(0, 1.1))
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("ON / ON-OFF / OFF cells per recording (ON-OFF = significant response to both increments and decrements, "
                 "p < 0.05), by region (number = cells with csteps QI > 0.5)",
                 loc="left", fontsize=11, pad=24)
    fig.tight_layout()
    fig.savefig(OUT / "on_off_by_region.png", dpi=110)
    print("saved")


if __name__ == "__main__":
    main()
