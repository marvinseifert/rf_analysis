"""
How each cell's full-field responses change across the recording: per-cell profiles, 6 categories, chirp ON/OFF.

Cells: reliable scf response (build_01 'resp') in >= 2 of the 0 / 92 / 230 min blocks (81 cells on 7 Dec 2026).
Per block: scf ON / OFF per LED and per wavelength group (long 660/610, medium 560/535/500, short 460/420/365),
ON/OFF index (ON - OFF)/(ON + OFF) for scf (oi_<b>) and csteps (cs_oi_<b>), response-weighted mean wavelength
(on_/off_centroid_<b>), long-vs-short balance, response type (ON, OFF, ON-OFF, opponent, weak; per wavelength group,
repeat-level test: > 2 sem and > 2 Hz, 1.5x rule), chirp polarity (chf_<b>: cos(firing phase - 135 deg) in the first 4 s of the sine,
cells locked to the sine with Rayleigh p < 0.01; + = fires in the bright half = ON) and mean chirp PSTH (chirp_psth_<b>).
Categories: Ward clustering of max-normalised trajectories (blocks 0-2) of scf ON/OFF x long/medium/short + csteps
ON/OFF, cut at 6 groups, named A-F by their mean profile (names checked by eye on 7 Dec 2026).

Output: CACHE/categories.pkl (one row per cell)
--no-rep1 (8 Dec 2026): scf features from repeats 2-5 only (repeat 1 has the first-flash artefact at 660 nm after each noise
block); clusters are named by their overlap with the original categories (overlap table printed); chirp columns copied
from categories.pkl (chirp unaffected). Output: CACHE/categories_reps2to5.pkl (categories.pkl is not touched).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from polarspike import Overview
from scipy.cluster.hierarchy import fcluster, linkage

from config import CACHE, CHIRP, CON, CSTEPS, FS, GROUPS, ROOT, SCF, WL

# cluster number (fcluster, k = 6) -> category; checked against the mean profiles on 7 Dec 2026 (sizes 21/22/17/11/5/5)
NAMES = {6: "A. Stable OFF, colour shift", 3: "B. Weak at start, become strong OFF", 1: "C. Strong OFF, lose OFF",
         4: "D. OFF -> ON switchers", 2: "E. ON -> OFF switchers", 5: "F. ON-OFF, lose ON"}
EXPECTED_SIZES = {6: 21, 3: 22, 1: 17, 4: 11, 2: 5, 5: 5}


def index(a, b):
    a, b = np.clip(a, 0, None), np.clip(b, 0, None)
    return (a - b) / (a + b + 1e-9)


def sig(v):
    m, s = v.mean(), v.std(ddof=1) / np.sqrt(len(v))
    return m if m > 2 * s and m > 2 else 0


def response_type(reps):
    """Cell type in one block from the 5 repeats, per wavelength group (long / medium / short): ON, OFF, ON-OFF or '-'
    (ON if > 1.5x OFF, ...); cell = opponent (ON in one group, OFF in another), ON, OFF, ON-OFF or weak."""
    if not len(reps):
        return "weak"
    t = []
    for ws in GROUPS.values():
        on = sig(np.mean([reps[f"on_{w}"].values for w in ws], 0))
        off = sig(np.mean([reps[f"off_{w}"].values for w in ws], 0))
        t.append("ON" if on > 0 and on > 1.5 * off else "OFF" if off > 0 and off > 1.5 * on else "ON-OFF" if on > 0 and off > 0 else "-")
    if "ON" in t and "OFF" in t:
        return "opponent"
    if all(v == "-" for v in t):
        return "weak"
    if all(v in ("OFF", "-") for v in t):
        return "OFF"
    if all(v in ("ON", "-") for v in t):
        return "ON"
    return "ON-OFF"


def chirp_polarity(cells):
    """cos(phase - 135 deg) of firing in the first 4 s of the chirp sine (1 -> ~1.6 Hz); NaN if not locked.
    Also returns each cell's mean chirp PSTH per block (Hz, 100 ms bins, 0-33 s from the chirp trigger)."""
    st = Overview.Recording.load(ROOT / "overview").stimulus_df
    k = np.log(30) / 30
    out, psth = {}, {}
    edges = np.arange(0, 33.05, 0.1)
    for b, s in enumerate(CHIRP):
        r = st.query(f"stimulus_index=={s}").iloc[0]
        starts = (r.begin_fr + np.asarray(r.trigger_fr_relative))[::2][:3]        # trigger 0 = 3 s grey, sine at +3.01 s
        sp = pq.read_table(ROOT / "alldata.parquet", filters=[("cell_index", "in", list(cells)), ("times", ">=", int(starts[0])),
                                                               ("times", "<", int(starts[-1] + 34 * FS))]).to_pandas()
        for c, g in sp.groupby("cell_index"):
            psth[(c, b)] = np.mean([np.histogram((g.times.values - t0) / FS, edges)[0] for t0 in starts], 0) / 0.1
            z = []
            for t0 in starts:
                tau = (g.times.values - t0) / FS - 3.01
                tau = tau[(tau >= 0) & (tau < 4)]
                z += list(np.exp(1j * 2 * np.pi * (np.exp(k * tau) - 1) / k))
            if not z:
                continue
            v = np.mean(z)
            if np.exp(-len(z) * abs(v) ** 2) < 0.01:                                # Rayleigh test
                out[(c, b)] = np.cos(np.angle(v) - np.radians(135))
    return out, psth


NO_REP1 = "--no-rep1" in sys.argv


def main():
    F = pd.read_pickle(CACHE / "fff_features.pkl")
    if NO_REP1:
        F = F[(F.fam != "scf") | (F.rep >= 1)]
    C = pd.read_pickle(CACHE / "fff_consistency.pkl")
    M = F.groupby(["fam", "block", "cell"]).mean(numeric_only=True)
    resp = {(f, s): set(C[(C.family == f) & (C.stim == s) & C.resp].cell) for f, ss in (("scf", SCF), ("csteps", CSTEPS)) for s in ss}
    cells = sorted(c for c in set().union(*[resp[("scf", SCF[b])] for b in (0, 1, 2)])
                   if sum(c in resp[("scf", SCF[b])] for b in (0, 1, 2)) >= 2 and all(("scf", b, c) in M.index for b in (0, 1, 2)))
    print(len(cells), "cells")
    rows = []
    for c in cells:
        d = dict(cell=c)
        for b in range(4):
            if ("scf", b, c) not in M.index:
                continue
            r = M.loc[("scf", b, c)]
            for g, ws in GROUPS.items():
                d[f"on_{g}_{b}"] = np.mean([r[f"on_{w}"] for w in ws])
                d[f"off_{g}_{b}"] = np.mean([r[f"off_{w}"] for w in ws])
            for w in WL:
                d[f"on{w}_{b}"], d[f"off{w}_{b}"] = r[f"on_{w}"], r[f"off_{w}"]
            d[f"base_{b}"] = r["base"]
            d[f"scf_resp_{b}"] = c in resp[("scf", SCF[b])]
            d[f"type_{b}"] = response_type(F[(F.fam == "scf") & (F.block == b) & (F.cell == c)])
            if ("csteps", b, c) in M.index:
                q = M.loc[("csteps", b, c)]
                d[f"cs_on_{b}"] = np.mean([q[f"step_{x}"] for x in CON if x > 0])
                d[f"cs_off_{b}"] = np.mean([q[f"step_{x}"] for x in CON if x < 0])
        rows.append(d)
    D = pd.DataFrame(rows).set_index("cell")
    for b in range(4):
        D[f"oi_{b}"] = index(D[[f"on_{g}_{b}" for g in GROUPS]].clip(lower=0).sum(1), D[[f"off_{g}_{b}" for g in GROUPS]].clip(lower=0).sum(1))
        D[f"cs_oi_{b}"] = index(D[f"cs_on_{b}"], D[f"cs_off_{b}"])
        for k in ("on", "off"):
            v = np.clip(D[[f"{k}{w}_{b}" for w in WL]].values, 0, None)
            s = v.sum(1)
            D[f"{k}_centroid_{b}"] = np.where(s > 2, (v * np.array(WL)).sum(1) / np.where(s > 0, s, 1), np.nan)
            D[f"{k}_lvs_{b}"] = index(D[f"{k}_long_{b}"], D[f"{k}_short_{b}"])
    # categories
    feat = [f"{k}_{g}_{b}" for b in (0, 1, 2) for k in ("on", "off") for g in GROUPS] + [f"cs_{k}_{b}" for b in (0, 1, 2) for k in ("on", "off")]
    X = D[feat].fillna(0).values
    X = X / (np.abs(X).max(1, keepdims=True) + 1e-9)
    cl = fcluster(linkage(X, "ward"), 6, "maxclust")
    if NO_REP1:
        old = pd.read_pickle(CACHE / "categories.pkl")
        tab = pd.crosstab(pd.Series(cl, index=D.index, name="new cluster"), old.cat.reindex(D.index).rename("original category"))
        print(tab.to_string())
        from scipy.optimize import linear_sum_assignment
        r, c = linear_sum_assignment(-tab.to_numpy())
        names = {tab.index[i]: tab.columns[j] for i, j in zip(r, c)}
        D["cat"] = [names[k] for k in cl]
        D["cat_original"] = old.cat.reindex(D.index)
        moved = (D.cat != D.cat_original).sum()
        print(f"{moved} of {len(D)} cells changed category compared with the original (all 5 repeats)")
        for col in [f"chf_{b}" for b in range(4)] + [f"chirp_psth_{b}" for b in range(4)]:
            D[col] = old[col].reindex(D.index)
        D.to_pickle(CACHE / "categories_reps2to5.pkl")
        print(D.cat.value_counts())
        return
    sizes = {k: int((cl == k).sum()) for k in NAMES}
    if sizes != EXPECTED_SIZES:
        print("WARNING: cluster sizes changed", sizes, "- check the category names against the profiles")
    D["cat"] = [NAMES[k] for k in cl]
    # chirp polarity
    ch, chp = chirp_polarity(D.index)
    for b in range(4):
        D[f"chf_{b}"] = [ch.get((c, b), np.nan) for c in D.index]
        D[f"chirp_psth_{b}"] = [chp.get((c, b)) for c in D.index]
    D.to_pickle(CACHE / "categories.pkl")
    print(D.cat.value_counts())


if __name__ == "__main__":
    main()
