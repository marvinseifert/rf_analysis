# Blocked scripts (14 Dec 2026)

`fig_rectified_off_prediction_03_12.py`: predicts the white csteps responses from each cell's STA, comparing one linear
filter with a rectified OFF centre + linear surround. **Its results are not valid**: summing the cached white STA
(ring_structure_blocks.npz) over large areas picks up a slow, non-causal offset (still present AFTER the spike, ~1 % of
the centre peak per ring, the same at every radius), which accumulates into a drift in the predicted drive. The noise
file and the rf_torch STA sum were checked and are clean; a likely cause is zero-padding of STA windows that run past
the stimulus (spikes near the start / end of sets A, B, C). Re-use only after the STAs are recomputed (spikes whose
window leaves the stimulus excluded, stimulus mean subtracted) or with a post-spike baseline and a small surround
(<= 240-320 um). See `regional_on_off/far_rings_03_12.py` for the offset (panel f).

Note: it imports fig_ring_structure_03_12 / fig_csteps_linear_test_03_12 from its own folder, so copy it back into
`regional_on_off/` before running it again.
