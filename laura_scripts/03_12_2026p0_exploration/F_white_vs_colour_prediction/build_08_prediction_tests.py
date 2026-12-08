"""
Prediction tests for the white vs colour STA summary (8 Dec 2026). Needs build_06 (scf_pred.pkl, scf_obs.pkl) and
B_fullfield_changes/build_01 (fff_features.pkl, fff_consistency.pkl). Fast (cache only).

Full-field measures (per cell, mean of 5 repeats, t over repeats):
  scf    net = ON - OFF Hz (0-0.5 s after light on minus after light off) per LED
  csteps net = mean response to the +50..+100% steps minus to the -50..-100% steps; inc / dec kept separately

Output CACHE/prediction_tests.pkl, a dict of DataFrames:
  grid         predictor (white / colour) x test block (scf 92, scf 230, csteps 95, csteps 232) x scale:
               Spearman rho (all cell x LED), sign correct, measured ON -> predicted ON, measured OFF -> predicted OFF
               colour predictor: that LED's STA for the scf, the sum of the 4 colour STAs (raw, then z) for csteps
  ceiling      split-half reliability of each block (repeats 1,3,5 vs 2,4; Spearman-Brown) and sqrt = ceiling for rho
  between      Spearman rho of the same measure between blocks (scf 0/92/230/406, csteps 0/95/232/408)
  repeats      scf ON - OFF (Hz, mean of 8 LEDs) per repeat and block, responsive cells (fff_consistency resp)
  csteps_class per cell x csteps block: inc_z, dec_z, class (ON only / OFF only / ON-OFF / none; |t| > 4.30, 3 repeats), white lobe z,
               has an ON colour lobe (any LED, centre or wide, z > 3)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from scipy import stats

from build_06_scf_prediction import LAGS, WIN
from config import CACHE

L = ["610", "500", "420", "365"]
W8 = ["660", "610", "560", "535", "500", "460", "420", "365"]
T, ZP = 2.78, 3            # |t| over 5 repeats (scf: 4 df, p < 0.05); |z| for a predicted sign
T_CS = 4.30                # csteps have 3 repeats (2 df, p < 0.05); fixed 8 Dec (was 2.78)
CS = [100, 90, 80, 70, 60, 50]
POS, NEG = [f"step_{c}" for c in CS], [f"step_{-c}" for c in CS]
BLOCKS = {"scf 92": ("scf", 7), "scf 230": ("scf", 16), "csteps 95": ("csteps", 8), "csteps 232": ("csteps", 17)}


def csteps_obs(f):
    d = f[f.fam == "csteps"].copy()
    d["inc"], d["dec"] = d[POS].mean(1), d[NEG].mean(1)
    d["net"] = d.inc - d.dec
    g = d.groupby(["cell", "stim"])
    tz = lambda s: s.mean() / (s.std(ddof=1) / np.sqrt(s.count()) + 1e-9)
    return pd.DataFrame(dict(net=g.net.mean(), z=g.net.apply(tz), inc=g.inc.mean(), dec=g.dec.mean(),
                             inc_z=g.inc.apply(tz), dec_z=g.dec.apply(tz))).reset_index()


def colour_sum(p, scale):
    """z of the summed raw colour STAs (4 LEDs), largest lobe in -300..-50 ms."""
    out = {}
    for c, g in p[(p.scale == scale) & p.channel.isin(L)].groupby("cell"):
        g = g.set_index("channel")
        if len(g) < 4:
            continue
        raw = sum(g.loc[l, "tc"] * g.loc[l, "null_sd"] for l in L)
        z = raw / np.sqrt(sum(g.loc[l, "null_sd"] ** 2 for l in L))
        out[c] = z[np.flatnonzero(WIN)[np.argmax(np.abs(z[WIN]))]]
    return pd.Series(out)


def scores(obs_sign, obs_z, pz, t_crit=T):
    ok = np.isfinite(pz)
    obs_sign, obs_z, pz = obs_sign[ok], obs_z[ok], pz[ok]
    sig = np.abs(obs_z) > t_crit
    on, off, has = sig & (obs_sign > 0), sig & (obs_sign < 0), np.abs(pz) > ZP
    return dict(n=int(ok.sum()), n_sig=int(sig.sum()), n_on=int(on.sum()), n_off=int(off.sum()),
                rho=stats.spearmanr(obs_z, pz)[0], correct=(np.sign(pz[sig & has]) == obs_sign[sig & has]).mean(),
                on_hit=(pz[on] > ZP).mean(), off_hit=(pz[off] < -ZP).mean())


def main():
    p = pd.read_pickle(CACHE / "scf_pred.pkl")
    o = pd.read_pickle(CACHE / "scf_obs.pkl")
    f = pd.read_pickle(CACHE / "fff_features.pkl")
    cons = pd.read_pickle(CACHE / "fff_consistency.pkl")
    cells = p.cell.unique()
    co = csteps_obs(f[f.cell.isin(cells)])

    grid = []
    for scale in ["centre", "wide"]:
        pp = p[p.scale == scale]
        w = pp[pp.channel == "white"].set_index("cell").lobe_z
        col = pp[pp.channel.isin(L)].set_index(["cell", "channel"]).lobe_z
        csum = colour_sum(p, scale)
        for name, (fam, stim) in BLOCKS.items():
            if fam == "scf":
                ob = o[(o.stim == stim) & o.led.isin(L)]
                s, z = np.sign(ob.net.to_numpy()), ob.net_z.to_numpy()
                preds = {"white": np.array([w.get(c, np.nan) for c in ob.cell]),
                         "colour": np.array([col.get((c, l), np.nan) for c, l in zip(ob.cell, ob.led)])}
            else:
                ob = co[co.stim == stim]
                s, z = np.sign(ob.net.to_numpy()), ob.z.to_numpy()
                preds = {"white": w.reindex(ob.cell).to_numpy(), "colour": csum.reindex(ob.cell).to_numpy()}
            for who, pz in preds.items():
                grid.append(dict(scale=scale, block=name, predictor=who, **scores(s, z, pz, T if fam == "scf" else T_CS)))

    ceiling = []
    for name, (fam, stim) in BLOCKS.items():
        d = f[(f.fam == fam) & (f.stim == stim) & f.cell.isin(cells)]
        a, b = [], []
        for _, g in d.groupby("cell"):
            for reps, out in (([0, 2, 4], a), ([1, 3], b)):
                h = g[g.rep.isin(reps)]
                out.append([h[f"on_{l}"].mean() - h[f"off_{l}"].mean() for l in L] if fam == "scf"
                           else [h[POS].mean(1).mean() - h[NEG].mean(1).mean()])
        r = stats.spearmanr(np.concatenate(a), np.concatenate(b))[0]
        ceiling.append(dict(block=name, split_half=r, reliability=2 * r / (1 + r), ceiling=np.sqrt(2 * r / (1 + r))))

    x = o[o.led.isin(L)].pivot_table(index=["cell", "led"], columns="stim", values="net").corr(method="spearman")
    y = co.pivot_table(index="cell", columns="stim", values="net").corr(method="spearman")
    between = pd.concat([pd.DataFrame([dict(fam=fam, stim_a=a, stim_b=b, rho=m.loc[a, b]) for a in m.index for b in m.columns])
                         for fam, m in (("scf", x), ("csteps", y))], ignore_index=True)

    rows = []
    for stim in [0, 7, 16, 26]:
        resp = cons[(cons.family == "scf") & (cons.stim == stim) & cons.resp].cell
        d = f[(f.fam == "scf") & (f.stim == stim) & f.cell.isin(resp)]
        idx = d[[f"on_{l}" for l in W8]].mean(1) - d[[f"off_{l}" for l in W8]].mean(1)
        for (c, rep), v in d.assign(idx=idx).groupby(["cell", "rep"]).idx.mean().items():
            rows.append(dict(stim=stim, cell=c, rep=rep, on_minus_off=v))
    repeats = pd.DataFrame(rows)

    pc = p[p.channel.isin(L)]
    has_on = (pc.lobe_z > ZP).groupby(pc.cell).any()
    wz = p[(p.scale == "centre") & (p.channel == "white")].set_index("cell").lobe_z
    cc = co[co.stim.isin([1, 8, 17])].copy()
    cc["cls"] = np.select([(cc.inc_z > T_CS) & (cc.dec_z > T_CS), cc.inc_z > T_CS, cc.dec_z > T_CS],
                          ["ON-OFF", "ON only", "OFF only"], "none")
    cc["white_z"] = wz.reindex(cc.cell).to_numpy()
    cc["colour_on_lobe"] = has_on.reindex(cc.cell).to_numpy()

    out = dict(grid=pd.DataFrame(grid), ceiling=pd.DataFrame(ceiling), between=between, repeats=repeats, csteps_class=cc)
    pd.to_pickle(out, CACHE / "prediction_tests.pkl")
    print(out["grid"].round(2).to_string())
    print(out["ceiling"].round(2).to_string())


if __name__ == "__main__":
    main()
