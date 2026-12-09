"""
4px 660 nm moving bar (03/12/2026 stim 25), step 1 (9 Dec 2026): where the bar is in every frame.
Stimulus: /mnt/mea_nas/Laura/stimuli/stimuli_Nov_2026/4px_13fps_moving_bar_ON_OFF.h5 (17740 frames, 800 x 1000, played as
stored, one trigger per frame, 2 repeats). Frames 0-8999: bright bar on black (ON; values 0 / 128 edge / 255);
frames 9000-17739: dark bar on white (OFF). Segment table inside the file (8 directions per polarity).
Per frame, bar coverage in 8 x 8 px blocks (16 um; 100 x 125 blocks): ON part = mean(frame)/255, OFF part =
mean(255 - frame)/255; adaptation frames (uniform background) give 0. Same frame coordinates as the noise kernels
(both played as stored; kernel pixel = stimulus pixel).
Output: CACHE/bar4px_coverage.npz  cov (17740, 100, 125) uint8 (x 255), polarity (17740,) 1 = ON frame, -1 = OFF frame
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import h5py
import hdf5plugin  # noqa: F401  (needed to read the compressed frames)
import numpy as np

from config import CACHE

F = "/mnt/mea_nas/Laura/stimuli/stimuli_Nov_2026/4px_13fps_moving_bar_ON_OFF.h5"
B = 8


def main():
    with h5py.File(F, "r") as h:
        N = h["Noise"]
        n = N.shape[0]
        starts = h["Direction_Start_Frame"][:]
        pol = np.zeros(n, np.int8)
        for s, c, p in zip(starts, h["Direction_Frame_Count"][:], h["Segment_Polarity"][:]):
            pol[s:s + c] = 1 if p.decode() == "ON" else -1
        cov = np.zeros((n, 800 // B, 1000 // B), np.uint8)
        for a in range(0, n, 500):
            x = N[a:a + 500].astype(np.float32)
            p = pol[a:a + 500]
            x = np.where(p[:, None, None] == 1, x, np.where(p[:, None, None] == -1, 255 - x, 0))
            cov[a:a + 500] = np.round(x.reshape(len(x), 800 // B, B, 1000 // B, B).mean((2, 4))).astype(np.uint8)
            print(a, flush=True)
    np.savez(CACHE / "bar4px_coverage.npz", cov=cov, polarity=pol)
    print("saved", cov.shape, "ON frames", (pol == 1).sum(), "OFF frames", (pol == -1).sum())


if __name__ == "__main__":
    main()
