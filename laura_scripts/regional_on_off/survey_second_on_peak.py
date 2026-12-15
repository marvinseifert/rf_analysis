"""
Survey: which csteps and scf presentations, in every recording on the NAS, show the SECOND (slow, ~200-350 ms) ON peak
after a light increase (15 Dec 2026, Laura). Open question (to-do): surround? rods / dark-adaptation state? other?

Every recording with an overview + alldata.parquet; duplicates of the same recording sorted twice are skipped
(phases whose stimuli start at the same frame; 22/07 uses the 10 kHz Phase_01 re-sort, 14/08 Phase_00).
Cells: all sorted cells firing >= 0.5 Hz in that presentation (no RF selection, so every recording is treated alike).
csteps: increments to +50..+100 % (levels follow each other every 2 s), 5 ms bins, 10 ms smoothing, rate change vs the
  200 ms before the step; scf: light on (from dark) at 460, 500 and 535 nm, 10 ms bins, vs the 500 ms before.
  LED order assumed = Nov protocol (660 610 560 535 500 460 420 365) for every recording.
Population-mean PSTH per presentation:
  fast ON = max 20-120 ms; second peak = max 170-450 ms that is a real local peak (not the window's first bin = tail of an
  earlier peak) AFTER a dip (min between the fast peak and that max); prominence = second - dip; 95 % interval of the
  prominence by bootstrap over cells (300 resamples).
  no ON = fast ON < 5 Hz (no clear response);  YES = prominence lower bound >= 2 Hz, second >= 5 Hz and >= 15 % of fast;
  weak = lower bound > 1 Hz, second >= 2 Hz and >= 8 % of fast;  no = otherwise.
Outputs (Box Figures/rf_analysis/regional_on_off/second_on_peak_survey/): survey_csteps.png, survey_scf.png (small PSTHs,
one row per recording, one column per presentation, title coloured by the call), second_on_peak_survey.csv.
Run:  python survey_second_on_peak.py          (cache: per-presentation mean PSTHs in second_on_peak_survey.pkl)
"""
import pickle
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
from polarspike import Overview  # noqa: E402
from scipy.ndimage import gaussian_filter1d  # noqa: E402

NAS = Path("/mnt/mea_nas/Laura")
OUT = Path("/home/laura/Box/SUSSEX/Experiments/Zebrafish/Figures/rf_analysis/regional_on_off/second_on_peak_survey")
CACHE = OUT / "second_on_peak_survey.pkl"
SKIP = {("22_07_2026", "Phase_00"), ("14_08_2026", "Phase_01")}      # same recordings as 22/07 P01 / 14/08 P00
CON = [100, -100, 90, -90, 80, -80, 70, -70, 60, -60, 50, -50, 40, -40, 30, -30, 20, -20, 10, -10]
INC = [i for i, c in enumerate(CON) if c >= 50 and i > 0]          # step 0 (+100 % from before the stimulus) left out
SCF_POS = [3, 4, 5]                                                  # 535, 500, 460 nm (light on at 4i s)
KIND = {"csteps": dict(per=10, span=41, bin=0.005, base=0.2, events=[2 * i for i in INC]),
        "scf": dict(per=8, span=33, bin=0.01, base=0.5, events=[4 * i for i in SCF_POS])}
FAST, SECOND = (20, 120), (170, 450)
CALL_COL = {"YES": "#1f4e9c", "weak": "#e08a00", "no": "#999999", "no ON": "#cccccc"}
rng = np.random.default_rng(0)


def recordings():
    seen, out = {}, []
    for ov in sorted(NAS.glob("zebrafish_*/Phase_*/overview")):
        ph = ov.parent
        key = (ph.parent.name.replace("zebrafish_", ""), ph.name)
        if key in SKIP or not (ph / "alldata.parquet").exists():
            continue
        rec = Overview.Recording.load(ov)
        st = rec.stimulus_df
        sig = (int(st.begin_fr.min()), len(st))
        if sig in seen:                       # same stimulus start + count as an earlier phase -> a re-sort
            print("skip duplicate", key, "=", seen[sig])
            continue
        seen[sig] = key
        out.append((key, ph, st, int(rec.sampling_freq)))
    return out


def presentation_psths(ph, st, fs, stim, kind):
    k = KIND[kind]
    r = st.query(f"stimulus_index=={stim}").iloc[0]
    starts = (r.begin_fr + np.asarray(r.trigger_fr_relative))[::k["per"]][:int(r.nr_repeats)]
    sp = pq.read_table(ph / "alldata.parquet", filters=[("times", ">=", int(starts[0]) - 2 * fs),
                                                       ("times", "<", int(starts[-1] + k["span"] * fs))]).to_pandas()
    edges = np.arange(-k["base"], 0.6 + k["bin"] / 2, k["bin"])
    t = (edges[:-1] + k["bin"] / 2) * 1000
    dur = len(starts) * k["span"]
    P = []
    for _, g in sp.groupby("cell_index"):
        x = g.times.values
        if ((x >= starts[0]) & (x < starts[-1] + k["span"] * fs)).sum() / dur < 0.5:
            continue
        H = np.array([np.histogram((x - s) / fs - ev, edges)[0] for s in starts for ev in k["events"]], float)
        m = gaussian_filter1d(H.mean(0) / k["bin"], 2 if kind == "csteps" else 1)
        P.append(m - m[t < 0].mean())
    mins = (starts[0] - st.begin_fr.min()) / fs / 60
    return np.array(P), t, mins, int(r.nr_repeats)


def peak_stats(m, t):
    f = (t >= FAST[0]) & (t <= FAST[1])
    s = (t >= SECOND[0]) & (t <= SECOND[1])
    fast = m[f].max()
    i_f = np.flatnonzero(f)[np.argmax(m[f])]
    i_s = np.flatnonzero(s)[np.argmax(m[s])]
    if i_s == np.flatnonzero(s)[0]:          # max at the window start = tail of an earlier peak, not a peak
        return fast, m[i_s], t[i_s], 0.0
    dip = m[i_f:i_s + 1].min() if i_s > i_f else m[i_s]
    return fast, m[i_s], t[i_s], m[i_s] - dip


def call(P, t):
    fast, second, t_sec, prom = peak_stats(P.mean(0), t)
    boot = [peak_stats(P[rng.integers(0, len(P), len(P))].mean(0), t)[3] for _ in range(300)]
    lo = np.percentile(boot, 2.5)
    if fast < 5:
        verdict = "no ON"                     # no clear fast ON response at all (dim / silent presentation)
    elif lo >= 2 and second >= 5 and second >= 0.15 * fast:
        verdict = "YES"
    elif lo > 1 and second >= 2 and second >= 0.08 * fast:
        verdict = "weak"
    else:
        verdict = "no"
    return dict(fast=fast, second=second, t_second=t_sec, prominence=prom, prom_lo=lo, ratio=second / fast if fast > 0 else np.nan,
                call=verdict)


def build():
    store = pickle.load(open(CACHE, "rb")) if CACHE.exists() else {}
    for key, ph, st, fs in recordings():
        for kind in KIND:
            for stim in st[st.stimulus_name == kind].stimulus_index:
                k = (key, kind, int(stim))
                if k in store:
                    continue
                try:
                    store[k] = presentation_psths(ph, st, fs, int(stim), kind)
                except Exception as e:      # noqa: BLE001  (missing triggers etc.)
                    print("failed", k, e)
                    continue
        print(key, "done")
        OUT.mkdir(parents=True, exist_ok=True)
        pickle.dump(store, open(CACHE, "wb"))
    return store


def main():
    store = build()
    rows = []
    for (key, kind, stim), (P, t, mins, nrep) in store.items():
        if len(P) < 5:
            continue
        rows.append(dict(recording=key[0], phase=key[1], kind=kind, stim=stim, minutes=round(mins, 1), n_cells=len(P),
                         repeats=nrep, **call(P, t)))
    df = pd.DataFrame(rows).sort_values(["recording", "phase", "kind", "minutes"])
    df["order"] = df.groupby(["recording", "phase", "kind"]).cumcount() + 1
    df.round(3).to_csv(OUT / "second_on_peak_survey.csv", index=False)
    # date order for the figures
    df["date"] = pd.to_datetime(df.recording, format="%d_%m_%Y")
    recs = df.sort_values("date")[["recording", "phase"]].drop_duplicates().apply(tuple, axis=1).tolist()
    for kind in KIND:
        sub = df[df.kind == kind]
        ncol = sub.order.max()
        fig, ax = plt.subplots(len(recs), ncol, figsize=(2.6 * ncol, 1.25 * len(recs)), squeeze=False)
        for a in ax.ravel():
            a.axis("off")
        for i, rp in enumerate(recs):
            ax[i, 0].text(-0.45, 0.5, f"{rp[0][:5].replace('_', '/')}/{rp[0][8:]}\n{rp[1]}", transform=ax[i, 0].transAxes,
                          ha="right", va="center", fontsize=8)
            for _, r in sub[(sub.recording == rp[0]) & (sub.phase == rp[1])].iterrows():
                P, t, *_ = store[((r.recording, r.phase), kind, int(r.stim))]
                a = ax[i, int(r.order) - 1]
                a.axis("on")
                a.axvspan(*SECOND, color="#eef2f8", zorder=0)
                a.plot(t, P.mean(0), color=CALL_COL[r.call], lw=1)
                a.axhline(0, color="k", lw=0.4)
                a.set_xlim(-100, 600)
                a.set_xticks([0, 200, 400]); a.set_yticks([])
                a.tick_params(labelsize=6)
                a.set_title(f"{r.minutes:.0f} min  {r.call}  ({r.second:.0f}/{r.fast:.0f} Hz)", fontsize=7,
                            color=CALL_COL[r.call], pad=2)
        what = "csteps increments +50..+100 %" if kind == "csteps" else "scf light on at 460 / 500 / 535 nm"
        fig.suptitle(f"Second ON peak survey, {what}: population-mean PSTH (all cells >= 0.5 Hz), one row per recording "
                     "(date order),\none column per presentation (time = min since the first stimulus). "
                     "Blue = YES (dip, then a second peak at 170-450 ms >= 5 Hz and >= 15 % of the fast ON, prominence clearly above noise); "
                     "orange = weak; grey = no; light grey = no ON response (fast ON < 5 Hz). Title: second / fast ON (Hz). Shaded = 170-450 ms.",
                     fontsize=9, x=0.01, ha="left")
        fig.tight_layout(rect=[0.06, 0, 1, 1 - 0.9 / (1.25 * len(recs))])
        fig.savefig(OUT / f"survey_{kind}.png", dpi=90)
        plt.close(fig)
    print(df.groupby(["kind", "call"]).size())
    first = df[df.order == 1].pivot_table(index=["recording", "phase"], columns="kind", values="call", aggfunc="first")
    print(first.to_string())


if __name__ == "__main__":
    main()
