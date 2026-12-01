"""Chirp features: which chirp frequencies does each cell follow? (v2, 1 Dec 2026)

The old version (wavelet power, 'threshold frequency' / 'max-power frequency') is in
laura_scripts/legacy/Seaborn/fff_feature_pipeline/extract_chirp_features.py. It was replaced
because its threshold frequency was 0 Hz for 37-60 % of cells and did not relate to whether the
cell followed the chirp, and its preferred frequency was ~5 Hz for almost every cell.

Method (same as stimulus_frequency_exploration/chirp/chirp_max_following_frequency.py):

Chirp = full-field sine, 1 -> 30 Hz, exponential sweep over 30 s. Each repeat = 3 s grey then the
chirp; the chirp starts at trigger 1, 3, 5 and ends at the next trigger. Timing comes from the
triggers, and each repeat's measured duration (~30.02 s) is stretched to the nominal 30 s, so the
stimulus phase stays correct up to 30 Hz. This works at any sampling rate (10 kHz for 22/07).

Following = spikes locked to the phase of the flicker. The chirp is cut into 15 pieces of 2 s
(each ~25 % of the frequency range). Per piece: phase-locking amplitude |sum exp(i*phase)| over
all spikes of all repeats, using the best response delay between 0 and 300 ms.
Chance = the same spikes shifted in time by 5-25 s inside the chirp (keeps bursts, breaks the link
to the phase), 300 shifts, same delay search. A piece counts as followed when the real value beats
99 % of the shifts.

Output columns (one row per cell, every cell of the recording):
  chirp_follows                         True when >= 2 neighbouring pieces are followed
  chirp_max_following_frequency         top frequency (Hz) of the highest such run; NaN if not following
  chirp_strongest_following_frequency   centre frequency (Hz) of the followed piece where locking is
                                        strongest relative to chance; NaN if not following
  chirp_n_followed_pieces               number of followed pieces (0-15)
  chirp_n_spikes, chirp_n_repeats, chirp_stimulus_index
"""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

F0, F1, DUR = 1.0, 30.0, 30.0             # chirp: 1 -> 30 Hz over 30 s
BETA = np.log(F1 / F0) / DUR
N_PIECES = 15
EDGES_T = np.linspace(0, DUR, N_PIECES + 1)
EDGES_F = F0 * np.exp(BETA * EDGES_T)
PIECE_F = np.sqrt(EDGES_F[:-1] * EDGES_F[1:])
DELAYS = np.arange(0, 0.31, 0.01)          # response delay 0-300 ms


def chirp_phase(tau):
    return 2 * np.pi * (F0 / BETA) * (np.exp(BETA * tau) - 1)


def locking(tau_list):
    """tau_list: spike times in chirp time (s), one array per repeat. Returns |Z| per piece,
    taking the best delay (0-300 ms) per piece."""
    tau = np.concatenate(tau_list)
    if tau.size == 0:
        return np.zeros(N_PIECES)
    piece = np.clip(np.searchsorted(EDGES_T, tau, side="right") - 1, 0, N_PIECES - 1)
    z = np.exp(1j * chirp_phase(np.clip(tau[None, :] - DELAYS[:, None], 0, None)))   # (delay, spike)
    out = np.zeros((len(DELAYS), N_PIECES))
    for k in range(len(DELAYS)):
        out[k] = np.abs(np.bincount(piece, weights=z[k].real, minlength=N_PIECES)
                        + 1j * np.bincount(piece, weights=z[k].imag, minlength=N_PIECES))
    return out.max(axis=0)


def highest_followed(sig):
    """Top edge (Hz) of the highest run of >= 2 neighbouring followed pieces (single pieces ignored)."""
    best = np.nan
    for i in range(1, N_PIECES):
        if sig[i] and sig[i - 1]:
            best = EDGES_F[i + 1]
    return best


def chirp_windows(overview_path, stimulus_id):
    """(start, end) sample numbers of each chirp repeat, from the triggers."""
    with open(overview_path, "rb") as fh:
        recording = pickle.load(fh)
    sd = recording.stimulus_df
    row = sd[sd.stimulus_index == stimulus_id].iloc[0]
    if str(row.stimulus_name).strip() != "chirp":
        raise ValueError(f"stimulus {stimulus_id} is {row.stimulus_name!r}, not chirp")
    trig = np.asarray(row.trigger_fr_relative, dtype=np.int64) + int(row.begin_fr)
    starts, ends = trig[1::2], trig[2::2]
    n = min(len(starts), len(ends))
    starts, ends = starts[:n], ends[:n]
    dur_s = (ends - starts) / float(row.sampling_freq)
    if np.any(np.abs(dur_s - DUR) > 0.5):
        raise ValueError(f"chirp repeats last {np.round(dur_s, 3)} s, expected ~{DUR} s "
                         f"(check triggers / sampling_freq {row.sampling_freq})")
    cells = np.sort(recording.spikes_df["cell_index"].dropna().astype(int).unique())
    return starts, ends, cells


def calculate_chirp_features(overview_path, stimulus_id, n_shifts=300, seed=1, p_level=99):
    overview_path = Path(overview_path)
    starts, ends, cells = chirp_windows(overview_path, stimulus_id)
    spikes = pd.read_parquet(overview_path.parent / "alldata.parquet", columns=["cell_index", "times"])
    spikes = spikes[(spikes.times >= starts[0]) & (spikes.times < ends[-1])]
    by_cell = {int(c): g.times.to_numpy() for c, g in spikes.groupby("cell_index")}
    rng = np.random.default_rng(seed)

    rows = []
    for cell in tqdm(cells, desc="Chirp following", unit="cell"):
        t = by_cell.get(int(cell), np.array([], dtype=np.int64))
        reps = [(t[(t >= s) & (t < e)] - s) / (e - s) * DUR for s, e in zip(starts, ends)]
        n_spikes = int(sum(len(x) for x in reps))
        row = dict(cell_index=int(cell), chirp_stimulus_index=int(stimulus_id), chirp_n_spikes=n_spikes,
                   chirp_n_repeats=len(reps), chirp_follows=False, chirp_n_followed_pieces=0,
                   chirp_max_following_frequency=np.nan, chirp_strongest_following_frequency=np.nan)
        if n_spikes > 0:
            real = locking(reps)
            null = np.empty((n_shifts, N_PIECES))
            for k in range(n_shifts):
                null[k] = locking([(x + rng.uniform(5, 25)) % DUR for x in reps])
            sig = real > np.percentile(null, p_level, axis=0)
            top = highest_followed(sig)
            row["chirp_n_followed_pieces"] = int(sig.sum())
            if np.isfinite(top):
                ratio = real / np.maximum(np.median(null, axis=0), 1e-9)
                ratio[~sig] = -np.inf
                row.update(chirp_follows=True, chirp_max_following_frequency=float(top),
                           chirp_strongest_following_frequency=float(PIECE_F[np.argmax(ratio)]))
        rows.append(row)
    return pd.DataFrame(rows)
