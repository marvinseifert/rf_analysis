"""
*** 14 Dec 2026: NOT VALID - calibration failed. 30/30 simulated ONE-filter (LN) cells showed a significant "extra"
excitatory direction (binary, 67 ms piecewise-constant centre/ring signals violate the Gaussian assumption of STC; adjacent
15 ms lags are nearly identical). Real cells had SMALLER extra eigenvalues than their own simulations (29/30). Do not use
the results (stc_on_off_03_12.csv); kept for the record. Use the ON-peak vs OFF-peak map size test instead. ***

03/12/2026 (11 Dec 2026, Laura): is the ON in the RF a SEPARATE (separately rectified) input, or the second phase of
one biphasic filter? Spike-triggered covariance (STC) per noise channel (white, 610, 500, 420, 365).

Why STC: with binary noise any response to one checker at one delay looks linear, so 'fires to darkening and to
brightening' cannot be told apart from 'one biphasic filter' with the STA or with single transitions. A cell with ONE
linear filter + nonlinearity (LN) depends on the stimulus only through the STA direction: after projecting the STA out,
the spike-triggered covariance equals the stimulus covariance. A cell with two separately rectified inputs
(e.g. OFF centre + ON with other dynamics / place / cones) has a second EXCITATORY direction (more variance before
spikes than in the stimulus) -> significant positive eigenvalue.

Stimulus per cell (2 x 28 dims): mean contrast (+1 bright / -1 dark checker) in the centre disk (0-48 um) and in the
ring 112-240 um around the cell's white pipeline centre, read at the EXACT spike time minus 0, 15, ..., 405 ms (not per
frame: frame binning lets spikes fall anywhere in a 67 ms frame, which by itself creates a second, time-shifted STC
direction even for a one-filter cell). Sampled on the 8 px (16 um) grid of the shuffled 32 px checks.
Frames: white = 32px white noise A, B, C (stim 4, 5, 6). Colour = colour noise A-D (stim 12-15), LED changes every 900
frames: 610, 500, 420, 365, 365, 413(=420), 500, 610 (stimuli.txt), restarting in each file. Only spikes whose 8-frame
history lies inside one block of that LED (and frame >= 7 for white).
STC: whitened by the stimulus covariance of the same frames, STA projected out, eigenvalues of (C_spike - C_stim).
Null: spike times circularly shifted within the eligible time of each file (N_SHIFT shifts); a positive / negative
eigenvalue is significant if above the 99th / below the 1st percentile of the null largest / smallest eigenvalue.
Calibration ('sim' channel): for the first N_SIM white cells, model spikes from ONE linear filter (the cell's own white
centre + ring STA from the ring cache) + squared threshold nonlinearity + Poisson, same spike count, same test. A sound
test gives ~1 % extra directions for these.
RFs: pipeline QI > 10 in that channel.

Run (heavy: reads 7 noise movies, ~25 s each; one at a time):
    python stc_on_off_03_12.py build       -> CACHE/stc_on_off.npz (sufficient statistics + null eigenvalues)
    python stc_on_off_03_12.py analyse     -> Box regional_on_off/colour_vs_white_03_12/stc_on_off_03_12.csv + figure
"""
import sys
from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fig_ring_structure_03_12 as F  # noqa: E402

STIM_DIR = Path("/mnt/mea_nas/Laura/stimuli/stimuli_Nov_2026")
WHITE_SETS = {4: "A", 5: "B", 6: "C"}
COLOUR_SETS = {12: "A", 13: "B", 14: "C", 15: "D"}
PATTERN = ["610", "500", "420", "365", "365", "420", "500", "610"]   # 413 = the 420 LED
BLOCK_FR = 900
LAG_MS = np.arange(0, 406, 15)          # 28 lags
NLAG = len(LAG_MS)
SAMPLE_FS = 20000
GRID = 8                                   # px; grid points at 4 + 8k
CENTRE_UM, RING_UM = (0, 48), (112, 240)
N_SHIFT = 30
N_SIM = 30
N_PRIOR = 60000
CACHE_FILE = F.CACHE / "stc_on_off.npz"
OUT = F.OUT.parent
rng = np.random.default_rng(0)


def masks_for(cx, cy, gy, gx):
    """Grid-point masks (on the 100 x 125 grid) of the centre disk and the ring around kernel pixel (cx, cy)."""
    r_um = np.hypot(gy[:, None] - cy, gx[None, :] - cx) * 2.0
    return (r_um < CENTRE_UM[1]), (r_um >= RING_UM[0]) & (r_um < RING_UM[1])


def vectors(t, trig, Xc, Xr):
    """Stimulus vectors at sample times t: centre and ring signal at t - LAG_MS (frame lookup), shape (len(t), 2 NLAG)."""
    lag_s = (LAG_MS * SAMPLE_FS / 1000).astype(np.int64)
    fr = np.searchsorted(trig, t[:, None] - lag_s[None, :], side="right") - 1
    fr = np.clip(fr, 0, len(Xc) - 1)
    return np.hstack([Xc[fr], Xr[fr]]).astype(np.float64)


def eligible_intervals(trig, nf, colour):
    """{channel: (starts, ends)} in samples where the whole 405 ms history lies inside one block of that channel."""
    hist = int(LAG_MS[-1] * SAMPLE_FS / 1000) + 1
    if not colour:
        return {"white": (np.array([trig[0] + hist]), np.array([trig[nf - 1] + (trig[nf - 1] - trig[nf - 2])]))}
    out = {}
    nb = nf // BLOCK_FR
    for ch in F.CH[1:]:
        st_, en_ = [], []
        for b in range(nb):
            if PATTERN[b % len(PATTERN)] != ch:
                continue
            a, e = trig[b * BLOCK_FR] + hist, trig[min((b + 1) * BLOCK_FR, nf - 1)]
            if e > a:
                st_.append(a); en_.append(e)
        out[ch] = (np.array(st_), np.array(en_))
    return out


def inside(t, iv):
    k = np.searchsorted(iv[0], t, side="right") - 1
    ok = k >= 0
    ok[ok] &= t[ok] < iv[1][k[ok]]
    return ok


def shift_within(t, iv, d):
    """Circularly shift times by d samples in the concatenated eligible time of intervals iv."""
    lens = iv[1] - iv[0]
    cum = np.concatenate([[0], np.cumsum(lens)])
    k = np.searchsorted(iv[0], t, side="right") - 1
    u = (cum[k] + (t - iv[0][k]) + d) % cum[-1]
    k2 = np.searchsorted(cum, u, side="right") - 1
    return iv[0][k2] + (u - cum[k2])


def random_times(iv, n):
    lens = (iv[1] - iv[0]).astype(float)
    k = rng.choice(len(lens), n, p=lens / lens.sum())
    return iv[0][k] + (rng.random(n) * lens[k]).astype(np.int64)


def sim_filter(cell):
    """One-filter model: the cell's own white centre and ring STA (ring cache, 10 ms) read at LAG_MS."""
    z = np.load(F.CACHE_FILE)[f"{cell}_white"]
    cen, ring = F.ring_courses(z, F.radius_map(), [CENTRE_UM, RING_UM])
    lag_index = np.searchsorted(F.LAGS, -LAG_MS)
    lag_index = np.clip(lag_index, 0, len(F.LAGS) - 1)
    k = np.concatenate([cen[lag_index], ring[lag_index]])
    return np.nan_to_num(k)


def build():
    from polarspike import Overview
    src = F.sources()
    cells = F.cell_table(src)
    wd, _, _, wb = src["white"]
    centre_px = {c: F.um_to_kernel_px(wd, wb, *info["centre_um"]) for c, info in cells.items()}
    want = {c: [ch for ch in F.CH if info["qi"][ch] > F.QI_MIN] for c, info in cells.items()}
    sim_cells = [c for c in sorted(cells) if "white" in want[c]][:N_SIM]
    sim_k = {c: sim_filter(c) for c in sim_cells}
    st = Overview.Recording.load(F.ROOT / "overview").stimulus_df
    D = 2 * NLAG
    acc = {}
    real_n = {}
    for si, letter in list(WHITE_SETS.items()) + list(COLOUR_SETS.items()):
        colour = si in COLOUR_SETS
        r = st.query(f"stimulus_index=={si}").iloc[0]
        trig = (r.begin_fr + np.asarray(r.trigger_fr_relative)).astype(np.int64)
        with h5py.File(STIM_DIR / f"{letter}_32px_15Hz_20mins_shuffle_x4.h5", "r") as h:
            G = h["Noise"][:, GRID // 2::GRID, GRID // 2::GRID]
        G = np.where(G > 127, 1, -1).astype(np.int8)
        nf = G.shape[0]
        trig = trig[:nf]
        gy = np.arange(G.shape[1]) * GRID + GRID // 2
        gx = np.arange(G.shape[2]) * GRID + GRID // 2
        ivs = eligible_intervals(trig, nf, colour)
        sp = pq.read_table(F.ROOT / "alldata.parquet", columns=["cell_index", "times"],
                           filters=[("times", ">=", int(trig[0])), ("times", "<", int(trig[-1]))]).to_pandas()
        for c, chans in want.items():
            chans = [ch for ch in chans if ch in ivs]
            if c in sim_cells and not colour:
                chans = chans + ["sim"]
            if not chans:
                continue
            cx, cy = centre_px[c]
            mc, mr = masks_for(cx, cy, gy, gx)
            if mc.sum() == 0 or mr.sum() == 0:
                continue
            Xc = G[:, mc].mean(1, dtype=np.float32)
            Xr = G[:, mr].mean(1, dtype=np.float32)
            t_all = sp.loc[sp.cell_index == c, "times"].values.astype(np.int64)
            for ch in chans:
                iv = ivs["white" if ch == "sim" else ch]
                if ch == "sim":
                    # one-filter model on a 5 ms grid, same number of spikes as the real cell in this file
                    grid_t = np.arange(iv[0][0], iv[1][0], SAMPLE_FS // 200)
                    g = vectors(grid_t, trig, Xc, Xr) @ sim_k[c]
                    g = (g - g.mean()) / g.std()
                    rate = np.clip(g - 1.0, 0, None) ** 2
                    n_real = real_n[(c, "white", letter)]
                    lam = rate / rate.sum() * n_real
                    t = np.repeat(grid_t, rng.poisson(lam))
                else:
                    t = t_all[inside(t_all, iv)]
                    real_n[(c, ch, letter)] = len(t)
                if len(t) == 0:
                    continue
                V = vectors(t, trig, Xc, Xr)
                tp = random_times(iv, N_PRIOR // (4 if colour else 3))
                P = vectors(tp, trig, Xc, Xr)
                a = acc.setdefault((c, ch), dict(n=0.0, s=np.zeros(D), ss=np.zeros((D, D)), m=0.0, ps=np.zeros(D),
                                                 pss=np.zeros((D, D)), null_s=np.zeros((N_SHIFT, D)),
                                                 null_ss=np.zeros((N_SHIFT, D, D))))
                a["n"] += len(V); a["s"] += V.sum(0); a["ss"] += V.T @ V
                a["m"] += len(P); a["ps"] += P.sum(0); a["pss"] += P.T @ P
                tot = int((iv[1] - iv[0]).sum())
                for i in range(N_SHIFT):
                    Vs = vectors(shift_within(t, iv, int(rng.integers(SAMPLE_FS, tot - SAMPLE_FS))), trig, Xc, Xr)
                    a["null_s"][i] += Vs.sum(0); a["null_ss"][i] += Vs.T @ Vs
        print("set", letter, "colour" if colour else "white", "done", flush=True)
    out = {}
    for (c, ch), a in acc.items():
        for k, v in a.items():
            out[f"{c}_{ch}_{k}"] = v
    np.savez(CACHE_FILE, **out)
    print("saved", CACHE_FILE, len(acc), "cell x channel")


def stc(n, s, ss, mu_p, C_p):
    """Whitened STC with the STA projected out -> (eigenvalues, eigenvectors in raw space, STA raw, whitening)."""
    mu = s / n
    C_s = ss / n - np.outer(mu, mu)
    sta = mu - mu_p
    ev, U = np.linalg.eigh(C_p)
    W = U @ np.diag(ev ** -0.5) @ U.T
    Winv = U @ np.diag(ev ** 0.5) @ U.T
    u = W @ sta
    u /= np.linalg.norm(u)
    P = np.eye(len(u)) - np.outer(u, u)
    M = P @ W @ (C_s - C_p) @ W @ P
    lam, E = np.linalg.eigh(M)
    return lam, Winv @ E, sta


def analyse():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    Z = np.load(CACHE_FILE)
    keys = sorted({tuple(k.split("_")[:2]) for k in Z.files})
    rows, vecs = [], {}
    for c, ch in keys:
        g = lambda k: Z[f"{c}_{ch}_{k}"]  # noqa: E731
        n, m = float(g("n")), float(g("m"))
        if n < 300:
            continue
        mu_p = g("ps") / m
        C_p = g("pss") / m - np.outer(mu_p, mu_p)
        lam, Ev, sta = stc(n, g("s"), g("ss"), mu_p, C_p)
        nmax, nmin = [], []
        for i in range(N_SHIFT):
            ns = g("null_s")[i]; nss = g("null_ss")[i]
            l0, _, _ = stc(n, ns, nss, mu_p, C_p)
            nmax.append(l0.max()); nmin.append(l0.min())
        hi, lo = np.percentile(nmax, 99), np.percentile(nmin, 1)
        top = Ev[:, np.argmax(lam)]
        # orient the excitatory vector so its centre part correlates positively with the STA's centre part
        if np.dot(top[:NLAG], sta[:NLAG]) < 0:
            top = -top
        cen_w = np.linalg.norm(top[:NLAG]) ** 2 / np.linalg.norm(top) ** 2
        rows.append(dict(cell=int(c), ch=ch, n_spikes=n, lam_max=lam.max(), null99=hi, lam_min=lam.min(), null1=lo,
                         extra_exc=bool(lam.max() > hi), extra_sup=bool(lam.min() < lo),
                         exc_centre_share=cen_w, sta_centre_sign=np.sign(sta[np.argmax(np.abs(sta[:NLAG]))])))
        vecs[(int(c), ch)] = (sta, top)
    R = pd.DataFrame(rows)
    R.to_csv(OUT / "stc_on_off_03_12.csv", index=False)
    pd.set_option("display.width", 200)
    print(R.groupby("ch")[["extra_exc", "extra_sup"]].mean().round(2).join(R.groupby("ch").size().rename("n")))
    print("\nexcitatory direction: share in the centre (vs ring), median where significant")
    print(R[R.extra_exc].groupby("ch").exc_centre_share.median().round(2))
    np.save(OUT / "stc_on_off_vectors_03_12.npy", {f"{k[0]}_{k[1]}": v for k, v in vecs.items()}, allow_pickle=True)
    return R, vecs


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in ("build", "analyse"):
        sys.exit(__doc__)
    build() if sys.argv[1] == "build" else analyse()
