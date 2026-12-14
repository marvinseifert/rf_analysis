"""
03/12/2026 Phase_00 (14 Dec 2026, Laura): is the ON a separate SURROUND (a ring, empty at the centre) or one large
DIFFUSE ON field that also covers the centre but is hidden there by the stronger OFF?

Per RF (white + 4 colours; OFF-centre RFs, RF = pipeline QI > 10; cells with > 5 % of the 240 um disk off the stimulus
left out), the radius x time map M(r, t) (16 um annuli 0-480 um, lags -400..-30 ms; ring cache of
fig_ring_structure_03_12.py; each ring's mean over lags +10..+190 ms subtracted = post-spike baseline, see
far_rings_03_12.py) is split into two parts, each = spatial profile x time course:
    M(r, t) ~ - u_off(r) * f_off(t) + u_on(r) * f_on(t),   u_off, u_on >= 0
The ON time course f_on is FIXED to the measured ring time course at 160-320 um (where the OFF has faded): with a
free f_on the fit collapses onto the OFF time course (two same-timed parts that only reshape the OFF profile; first
run 14 Dec). Fitted by alternating least squares (profiles: non-negative least squares per ring; f_off: least squares).
Question answered: is that outer ON signal also present at the centre, under the OFF? Two versions:
  A 'OFF filter free': f_off unconstrained (may be biphasic and so absorb the early ON lobe at the centre)
    -> conservative test for ON at the centre.
  B 'monophasic': f_off >= 0 and f_on clipped >= 0 (the OFF part cannot carry any ON).
Measures of the ON profile u_on: centre ratio = mean u_on over 0-48 um / max u_on (1 = peaks at the centre, 0 = empty
  centre = ring); peak radius; half-peak radius (also for u_off). Variance explained by the two parts.
Output: Box .../colour_vs_white_03_12/on_off_split_03_12.png + .csv
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.optimize import nnls  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fig_ring_structure_03_12 as F  # noqa: E402

OUT = F.OUT.parent
L = F.LAGS
TW = (L >= -400) & (L <= -30)
POST = (L >= 10) & (L <= 190)
EDGES = np.arange(0, 481, 16)
RC = (EDGES[:-1] + EDGES[1:]) / 2
N_ITER = 300


def ring_map(z, rr):
    rings = F.ring_courses(z, rr, list(zip(EDGES[:-1], EDGES[1:])))
    rings = rings - np.nanmean(rings[:, POST], axis=1, keepdims=True)
    return rings[:, TW]


def split(M, mono):
    """M (rings x time) -> u_off, u_on (rings), f_off, f_on (time), variance explained.
    The ON time course is FIXED to the measured ring time course at 160-320 um (where the OFF has faded); a free ON
    time course collapses onto the OFF one (degenerate: two same-timed parts just reshape the OFF profile)."""
    R, T = M.shape
    ok = ~np.isnan(M).any(axis=1)
    X = M[ok]
    ring = X[(RC[ok] >= 160) & (RC[ok] <= 320)].mean(0)
    if not ring.max() > 0:
        return None
    f_on = np.clip(ring, 0, None) if mono else ring.copy()
    f_on = f_on / np.abs(f_on).max()
    cen = X[:3].mean(0)
    f_off = np.clip(-cen, 0, None) if mono else -cen
    f_off = f_off / (np.abs(f_off).max() + 1e-12)
    for _ in range(N_ITER):
        B = np.stack([-f_off, f_on], axis=1)                       # T x 2
        U = np.array([nnls(B, x)[0] for x in X])                   # rows x 2, >= 0
        resid = X - U[:, 1:] * f_on                                # remove the ON part
        f_off = -(U[:, 0] @ resid) / (U[:, 0] @ U[:, 0] + 1e-12)   # least squares for the OFF time course
        if mono:
            f_off = np.clip(f_off, 0, None)
        f_off = f_off / (np.abs(f_off).max() + 1e-12)
    B = np.stack([-f_off, f_on], axis=1)
    U = np.array([nnls(B, x)[0] for x in X])
    fit = U[:, :1] * -f_off + U[:, 1:] * f_on
    ve = 1 - np.sum((X - fit) ** 2) / np.sum((X - X.mean()) ** 2)
    u_off, u_on = np.full(R, np.nan), np.full(R, np.nan)
    u_off[ok], u_on[ok] = U[:, 0], U[:, 1]
    return u_off, u_on, f_off, f_on, ve


def profile_stats(u):
    if not np.nanmax(u) > 0:
        return np.nan, np.nan, np.nan
    m = np.nanmax(u)
    cr = np.nanmean(u[RC < 48]) / m
    pk = RC[np.nanargmax(u)]
    above = np.flatnonzero(u >= 0.5 * m)
    return cr, pk, EDGES[above.max() + 1]


def main():
    T = pd.read_csv(OUT / "rf_types_03_12.csv")
    T["ch"] = T.ch.astype(str)
    st = np.load(F.CACHE_FILE)
    rr = F.radius_map()
    rows, prof = [], {}
    for _, r in T[T.centre == "OFF"].iterrows():
        key = f"{int(r.cell)}_{r.ch}"
        if key not in st.files:
            continue
        z = st[key]
        if np.isnan(z[50][rr < 240]).mean() > 0.05:
            continue
        M = ring_map(z, rr)
        M = M / -np.nanmin(M[:3])                                  # scale: centre OFF peak = -1
        for ver, mono in (("A", False), ("B", True)):
            res = split(M, mono)
            if res is None:
                continue
            u_off, u_on, f_off, f_on, ve = res
            cr, pk, r50 = profile_stats(u_on)
            _, pk_off, r50_off = profile_stats(u_off)
            t = L[TW]
            rows.append(dict(cell=int(r.cell), ch=r.ch, version=ver, ve=ve, on_amp=np.nanmax(u_on),
                             on_centre_ratio=cr, on_peak_r=pk, on_r50=r50, off_r50=r50_off,
                             f_on_peak_t=t[np.argmax(f_on)], f_off_peak_t=t[np.argmax(f_off)],
                             white_type=r.get("type", np.nan)))
            prof[(int(r.cell), r.ch, ver)] = (u_off, u_on, f_off, f_on)
    D = pd.DataFrame(rows)
    D.to_csv(OUT / "on_off_split_03_12.csv", index=False)
    # an ON part only counts if it is not negligible: max u_on >= 5 % of the centre OFF
    D["on_real"] = D.on_amp >= 0.05

    chans = F.CH
    fig, ax = plt.subplots(4, 5, figsize=(21, 15), gridspec_kw=dict(hspace=0.55, wspace=0.3))
    fig.suptitle("03/12/2026: each RF split into an OFF part and an ON part (spatial profile x time course): is the ON "
                 "a ring around the centre or a diffuse field that also covers the centre?", fontsize=13, x=0.03, ha="left")
    t = L[TW]
    for j, ch in enumerate(chans):
        col = F.LINE[ch]
        for k, ver in enumerate(("A", "B")):
            x = D[(D.ch == ch) & (D.version == ver) & D.on_real]
            a = ax[k, j]
            if len(x):
                U_off = np.array([prof[(c, ch, ver)][0] for c in x.cell])
                U_on = np.array([prof[(c, ch, ver)][1] for c in x.cell])
                U_off = U_off / np.nanmax(U_off, axis=1, keepdims=True)
                U_on = U_on / np.nanmax(U_on, axis=1, keepdims=True)
                for U, c2, lab in ((U_off, "#1f5fa8", "OFF part"), (U_on, "#c0392b", "ON part")):
                    m = np.nanmean(U, 0)
                    se = np.nanstd(U, 0) / np.sqrt(len(U))
                    a.fill_between(RC, m - se, m + se, color=c2, alpha=0.2, lw=0)
                    a.plot(RC, m, color=c2, lw=2, label=lab)
                n_centre = int((x.on_centre_ratio >= 0.5).sum())
                a.text(0.97, 0.75, f"ON peaks at / covers centre\n(centre >= half of max): {n_centre} / {len(x)}\n"
                       f"median ON half-peak radius {x.on_r50.median():.0f} um\n(OFF {x.off_r50.median():.0f} um)",
                       transform=a.transAxes, ha="right", va="top", fontsize=8)
            a.set_ylim(0, 1.1)
            a.set_xlabel("radius (um)")
            if j == 0:
                a.set_ylabel(f"version {ver}: {'OFF filter free' if ver == 'A' else 'monophasic'}\n"
                             "profile (each scaled to its max)")
            a.set_title(f"{F.LAB[ch]}  (n = {len(x)} with an ON part)", fontsize=10.5, loc="left", color=col)
            if j == 0 and k == 0:
                a.legend(fontsize=8, frameon=False, loc="center right")
        # row 3: centre ratio distribution, both versions
        a = ax[2, j]
        for ver, c2 in (("A", "0.3"), ("B", col)):
            v = D[(D.ch == ch) & (D.version == ver) & D.on_real].on_centre_ratio.dropna()
            a.hist(v, bins=np.linspace(0, 1, 11), histtype="step", lw=2, color=c2, label=f"version {ver} (n {len(v)})")
        a.axvline(0.5, color="0.5", ls=":", lw=1)
        a.set_xlabel("ON at the centre / ON max\n(0 = ring, 1 = peaks at the centre)")
        if j == 0:
            a.set_ylabel("RFs")
        a.legend(fontsize=8, frameon=False, loc="upper center")
        # row 4: mean time courses (version A)
        a = ax[3, j]
        x = D[(D.ch == ch) & (D.version == "A") & D.on_real]
        if len(x):
            for idx, c2, lab in ((2, "#1f5fa8", "OFF part"), (3, "#c0392b", "ON part")):
                m = np.mean([prof[(c, ch, "A")][idx] for c in x.cell], axis=0)
                a.plot(t, m, color=c2, lw=2, label=lab)
            a.set_title(f"version A time courses: ON peaks {x.f_on_peak_t.median():.0f} ms, "
                        f"OFF {x.f_off_peak_t.median():.0f} ms", fontsize=9.5, loc="left")
        a.axhline(0, color="0.6", lw=0.6)
        a.set_xlabel("time rel. spike (ms)")
        if j == 0:
            a.set_ylabel("time course (peak = 1)")
            a.legend(fontsize=8, frameon=False)
    fig.text(0.03, 0.01, "Model per RF: map(r, t) ~ -OFF profile(r) x OFF time course(t) + ON profile(r) x ON time course(t), "
             "profiles >= 0. Version A: time courses free (the OFF part may be biphasic). Version B: both time courses "
             "one-signed. ON time course fixed to the measured 160-320 um ring time course.\nRFs counted only if the ON part reaches >= 5 % of the centre OFF. Rings 0-480 um, post-spike "
             "baseline. White noise 20-90 min, colour noise 133-230 min.", fontsize=9)
    fig.savefig(OUT / "on_off_split_03_12.png", dpi=100, bbox_inches="tight")
    print("saved", OUT / "on_off_split_03_12.png")
    S = D[D.on_real].groupby(["ch", "version"]).agg(n=("cell", "size"), ve=("ve", "median"),
                                                    centre_ratio=("on_centre_ratio", "median"),
                                                    covers_centre=("on_centre_ratio", lambda v: np.mean(v >= 0.5)),
                                                    on_peak_r=("on_peak_r", "median"), on_r50=("on_r50", "median"),
                                                    off_r50=("off_r50", "median"), t_on=("f_on_peak_t", "median"))
    print(S.round(2).to_string())
    print("RFs without an ON part (< 5 %):", D[~D.on_real].groupby(["ch", "version"]).size().to_dict())


if __name__ == "__main__":
    main()
