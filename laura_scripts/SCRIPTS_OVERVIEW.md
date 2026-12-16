# Scripts overview

**Covers:** `combined_analysis/`, `laura_scripts/` and the top-level `legacy/`.
**Written:** 19/11/2026. Everything runs on Linux.

**"v2"** means the fixed RF pipeline: RF maps the right way round, correct outline sizes, and files named `noise_data_v2.nc`. Full details of the v2 changes are in [`Alignment_pipeline/V2_CHANGES.md`](Alignment_pipeline/V2_CHANGES.md).

---

## 1. `combined_analysis/`

The RF analysis pipeline (shared with Marvin) and its conversion tools.

| Script | What it does |
|---|---|
| `RF_pipeline.py` | Runs the full RF analysis for a new recording (v2): STAs → quality → RF maps → outlines → stats. Writes `noise_analysis/noise_data_v2.nc`. |
| `reduce_all.py` | The RF-map functions `RF_pipeline.py` uses (covariance/RMS maps, outlines), v2 version. |
| `convert_noise_data_v2.py` | Converts an old `noise_data.nc` into `noise_data_v2.nc` without recomputing anything. |
| `convert_all_noise_data_v2.sh` | Runs the converter on every `noise_analysis*` folder of one recording. |
| `relabel_pixel_size_settings.py` | Changes a recording's stimulus pixel size in its settings (e.g. 2.5 → 2.0 µm). Keeps `_orig_2.5um` backups. |
| `pool_sta_channels.py` | (2 Dec 2026) Adds up the STAs (`kernel.npy`, spike-summed) of several noise sets of one recording into a new pooled channel folder, e.g. `32px_..._A_B_combined`; checks the sets match first (`CHECK_ONLY`). Load it in `RF_pipeline.py` with `rec_object.add_pooled_channel(folder_name, name, colour)` (new method in `organize/configs.py`). |
| `RF_pipeline_colour_sequence.py` | RF pipeline for interleaved colour noise (LED switching every N frames): every colour becomes its own channel. Run `rf_torch/main_sta_colour_sequence.py` first for the per-colour STAs (25 Nov 2026). |
| `RF_L_shaped.py` | One-off: RF analysis of the L-shaped noise (14/08/2026, Phase_01). |
| `clustering_pipeline.py` | Marvin's script: clusters cells by their RF and response features. Reads v1 data. Do not edit. |
| `clustering_pipeline_v2.py` | Copy of the above for v2 data, with Linux paths. *Not yet run.* |
| `combined_plotting.py` | Marvin's script: example plots of all analyses for one recording. Reads v1 data. Do not edit. |
| `combined_plotting_v2.py` | Copy of the above for v2 data, with Linux paths. *Not yet run.* |

---

## 2. `laura_scripts/`

Laura's analysis scripts. The v2 versions keep the normal script names; the v1 versions are in `laura_scripts/legacy/`.

### `Alignment_pipeline/`: aligning RFs to the cone mosaic

The alignment uses the projection photo and clicks on the electrodes.

| Script | What it does |
|---|---|
| `RF_alignment.py` | Main interactive alignment: electrode and stimulus-edge clicks (CELL 1), population overlays (CELL 3), top-N single cells (CELL 4). |
| `alignment_recordings.py` | Per-recording settings for `RF_alignment.py` (paths, window size, channel), plus path helpers for the plotting scripts. |
| `alignment_geometry.py` | Shared rules: the stimulus → projection transform by date (it changed on 8/10/2026), the moving-bar direction tables, and the conversion of RF angles to the polar-plot frame. |
| `plot_population_overlays_all_recordings.py` | One figure showing the population covariance RFs on the cone mosaic for every recording. |
| `plot_top_quality_cells.py` | The top-N quality cells of one recording/channel on the cone mosaic. |
| `cone_rf_connectivity_functions.py` | Functions for single-cell RF ↔ cone-mosaic connectivity. |
| `run_single_cell_cone_rf_connectivity_plot_cell.py` | Runs those functions: loads the data once, then `plot_cell(cell_index)`. |
| `ORIENTATION.md` | Explains every rotation and flip between the stimulus, the projection and the cone image. |
| `V2_CHANGES.md` / `.odt` | What was wrong in v1, what was fixed, the status of the data, and open issues. |

#### `Alignment_pipeline/electrode_tools/`

Early electrode-alignment prototypes from March/April 2026. Most of their data is gone.

| Script | What it does |
|---|---|
| `MEA_electrode_alignment.py` | Finds the electrodes from an MEA recording of a moving bar passing over them. |
| `MEA_electrode_image_analysis_MS.py` | Makes a mean image from the projection video and tests electrode autocorrelation. |
| `electrode_overlay_analysis.py` | Draws a synthetic 100 µm electrode grid over the tissue image. |

### `6px_subunit_exploration/`: looking for cone / subunit input in single RFs (20 Nov 2026)

Started on 14/08/2026, 6px noise (12 µm pixels shuffled in 2 µm steps). Figures go to Box `Figures/rf_analysis/6px_subunit_exploration/`. Run with `MPLBACKEND=Agg`.

| Script | What it does |
|---|---|
| `plot_cells_with_stas.py` | Top-N quality cells (covariance and RMS) and the most "subunit-like" cells on the cone mosaic, each with its STAs: single pixel and the top 3 % weighted STA from `RF_analysis/weighted_STA.py`. All panels are centred on the pipeline RF centre. |
| `subunit_tools.py` | Shared "subunit" score: counts separate peaks in the RF centre that rise clearly above the map's noise. |
| `compare_6px_8px_subunit_cells.py` | Checks whether the small spots in each RF repeat between the 6px and 8px noise, against a rotated-map chance level. |
| `check_duplicate_units.py` | Checks whether two cells are one neuron counted twice: shared spikes, firing together at 0 lag, peak electrode, template and STA similarity. |
| `plot_neighbour_rf_overlap.py` | A cell plus its 1, 2 and 3 nearest neighbours: the actual RF maps overlaid in colour, plus a figure with the RFs in greyscale and overlapping pixels coloured (also shown on the cones). |

#### Added 23 Nov 2026: can 6px noise see cone / bipolar input at all?

Results: the 6px checker (11.7 µm at 1.9476 µm/px) has ~2 % stimulus power at 10-15 µm periods and a zero at 11.7 µm. Simulations: single-cone-type RFs are detectable, dense all-cone pooling mostly not; 4px resolves UV/blue cones, 2px everything (lower SNR). Real cells: no reproducible structure < 10 µm beyond RF shape (shape-twin control). At 15-50 µm, 12/45 cells beat their shape twin (p = 1.5e-6), but the spots are point-like (single cone or small bipolar, not separable at 6px); only cell 282's central hot spot clearly reproduces across independent halves (not seen in 8px, where the cell is weak). Figures: Box `Figures/rf_analysis/6px_subunit_exploration/` (colour checks: `Figures/rf_analysis/6px_subunit_exploration/colour_noise_checks/`).

| Script | What it does |
|---|---|
| `stimulus_power_spectrum.py` | Spatial power spectrum of the actual 6px frames vs the sinc² prediction; power in the 10-15 µm cone band; grid-shift histogram. |
| `cone_bump_power_and_split_half.py` | (1) Half-split of fine structure (map - 6 µm blur) in all quality >= 10 cells, independent sequence halves, shifted-spike and elliptical "smooth twin" controls. (2) Cone-bump power simulation (8 cells x 4 RF types x 20 placements) with a position test. Old schematic mosaic: see the note in the docstring. Its JSON feeds the scripts below. ~50 min. |
| `shape_twin_control.py` | Stricter control: twin = the cell's own map smoothed 4 µm (same RF shape, no fine detail). Only 2/13 cells pass, by tiny margins. |
| `cone_bump_checker_size.py` | Same cell simulated with synthetic shuffled 2/4/6 px noise, Laura's row mosaic (UV-B / R-G / G-R / B-UV rows), RFs on all cones or one cone type; maps, position-test power and SNR; mosaic schematic in the figure. |
| `colour_noise_checks.py` | 15/10 and 22/10 interleaved colour noise (32px): single colour vs white quality, chromatic offset of RF centres (shift and magnification), adaptation after a colour switch.  **FLAG (updated 9 Dec 2026): on 15/10 the 420 nm responses are opposite to 460/500 nm** in the same cells (STA opposite to 500 nm and to the interleaved white in 9/9 cells, mirror-image time course; the scf 420 nm step is also opposite to both 460 and 500 nm, which agree with each other). NOT an inverted channel (same noise file and frames for every LED; the Arduino only switches LEDs) and not the analysis (block timing and colour order checked). Cause unknown: real violet vs blue/green opposition in this retina (15/10 has many ON cells in every channel) or a different LED in the 420 slot that day. Keep 15/10 out of pooled 500-vs-420 comparisons. |
| `bipolar_scale_split_half.py` | Half-split at bipolar scale (15-50 µm band, Gaussian 3 - 8 µm) against shape twins (own map smoothed 10 µm), all cells. |
| `bipolar_spots_on_cones.py` | The reproducible 15-50 µm spots of chosen cells on the aligned cone image, their width vs single-cone / bipolar references through the same blur, and the covariance map overlaid. |
| `band_controls_on_cones.py` | Same band display for a cell and its controls on the cone image: covariance map, STA map, halves A/B, shape twin, shifted-spike halves (+ chance r from 20 shifts). |
| `compare_6px_8px_hotspot.py` | Does a cell's 6px hot spot appear in the independent 8px noise (maps, bands, halves, chance)? |

### `SNMF/`: testing sNMF / subunits against fair noise controls (20 Nov 2026)

14/08/2026 6px shuffled noise, using the per-cell `snippets.h5` from rf_torch `main_sta_snippets_all.py`. Result: RF shapes reproduce in independent halves (reliable to ~19 µm detail in cell 150), but no structure smaller than the RF beats chance. Two traps found: the shuffle makes even pure-noise sNMF modules smooth (Moran's I cut-off useless), and the 30-min sequence is played 3× identically (any spike split shares frames: split by half of the noise *sequence* instead). Figures go to Box `Figures/rf_analysis/SNMF/`. Run with `MPLBACKEND=Agg`, one at a time.

| Script | What it does |
|---|---|
| `random_control_snippets.py` | Control snippets for chosen cells: random times (`--mode random`) or the cell's real spike train shifted in time (`--mode shifted`, keeps bursts; the fair control). `--seed` for independent sets. Saves under new names, never touches the real snippets. |
| `snmf_real_vs_random.py` | sNMF (as `s_nmf/gollisch_pipeline.py`) on real spikes vs random times; Moran's I of every module. Crops zero-filled edge columns. |
| `snmf_one_time_course.py` | Same, but one time course for all pixels (removes the RF imprint) and two ways of judging modules: (a) shape vs random modules, (b) use before spikes. |
| `snmf_consistency.py` | Split-half reproducibility of sNMF modules for several r, real vs random (note: random halves share frames because of the 3 repeats). |
| `stc_minus_random.py` | Spike-triggered covariance minus control covariance (cancels the shuffle correlation); `--control shifted`, `--crop-um`. Chance from two control sets. |
| `split_half_blobs.py` | RF map from two halves of the spikes (recording halves, and independent noise-sequence halves) and whether the blobs come back; shifted spike train as chance. |
| `rf_resolution_test.py` | Fourier ring correlation of two independent half-maps: the finest detail size that is reliable. |
| `snippets_cell58_03_12.py` | (15 Dec) 03/12 4px shuffle vs no-shuffle (stim 20-23): 60 x 60 px snippets around cell 58 + time-shifted control snippets, into each stimulus folder's cell_58/. |
| `snmf_cell58_shuffle_vs_no_shuffle.py` | (15 Dec) sNMF on those snippets, real vs shifted spikes; empty modules dropped (Moran's I = 1 artefact). Result: no subunits; shuffle gives smooth modules even for shifted spikes. |
| `plot_bar_stimulus_design.py` | Design sketch (no data): random-bar stimuli (single bar, few bars, 1D flickering bars across / along the cone rows) on a schematic mosaic. |

### `chromatic_RFs/`: RFs of interleaved colour noise

#### `chromatic_RFs/spatial_offsets/` (25 Nov 2026)

| Script | What it does |
|---|---|
| `plot_chromatic_rfs.py` | Per-cell RF maps, outlines + overlay, RGB composites and STA kernels for every colour (15/10 P0, 22/10 P1), grouped by quality. Optional rows: STA frames (`--sta-frames`) and every scf / csteps PSTH (`--fff`). Rewrite of the lost script behind `Figures/rf_analysis/chromatic_RFs/spatial_offsets/RF_colour_offsets.pptx`. |

#### `chromatic_RFs/frequency_offsets/`: speed / timing per colour (27 Nov 2026)

Results in `frequency_offsets/results/` (not in git - copy on Box, see .gitignore). Figure: Box `Figures/rf_analysis/ (stimulus_frequency_exploration, chromatic_RFs/frequency_offsets, OSI/edge_checks) colour_noise_comparison.png`.

| Script | What it does |
|---|---|
| `colour_noise_comparison.py` | Own 8-px-block STAs per colour for 22/10 P1 (10 Hz; 413/500/610 nm) and 15/10 P0 (15 Hz; white/610/500/420 nm, plus white alone): RF above chance per colour (spikes shifted by whole colour cycles), signal ÷ noise, half width, integration time, peak time. ~6.5 min, GPU.  **FLAG (updated 9 Dec 2026): on 15/10 the 420 nm responses are opposite to 460/500 nm** in the same cells (STA opposite to 500 nm and to the interleaved white in 9/9 cells, mirror-image time course; the scf 420 nm step is also opposite to both 460 and 500 nm, which agree with each other). NOT an inverted channel (same noise file and frames for every LED; the Arduino only switches LEDs) and not the analysis (block timing and colour order checked). Cause unknown: real violet vs blue/green opposition in this retina (15/10 has many ON cells in every channel) or a different LED in the 420 slot that day. Keep 15/10 out of pooled 500-vs-420 comparisons. |
| `colour_timing_detail.py` | Finer timing in the 15/10 colour noise (interpolated peak, half-height crossings, centre of mass), same cells across colours; polarity per colour (colour opponency).  **FLAG (updated 9 Dec 2026): on 15/10 the 420 nm responses are opposite to 460/500 nm** in the same cells (STA opposite to 500 nm and to the interleaved white in 9/9 cells, mirror-image time course; the scf 420 nm step is also opposite to both 460 and 500 nm, which agree with each other). NOT an inverted channel (same noise file and frames for every LED; the Arduino only switches LEDs) and not the analysis (block timing and colour order checked). Cause unknown: real violet vs blue/green opposition in this retina (15/10 has many ON cells in every channel) or a different LED in the 420 slot that day. Keep 15/10 out of pooled 500-vs-420 comparisons. |
| `plot_colour_noise_comparison.py` | The colour figure. |

### `regional_on_off/`: ON vs OFF across regions, and 03/12 white vs colour RFs (9 Dec 2026)
Figures + CSVs on Box `Figures/rf_analysis/regional_on_off/` (03/12 colour work in `colour_vs_white_03_12/`). Superseded
scripts are in `legacy/regional_on_off_superseded_2026_12_09/` (README there).

| Script | What it does |
|---|---|
| `on_off_by_region.py` | csteps (first presentation) ON / OFF / ON-OFF per cell, 22 recordings, by retinal region. |
| `sta_on_off_by_region.py`, `sta_vs_csteps_cells.py` | white STA sign per cell vs csteps class. |
| `fig_flow_summary.py` | csteps -> white STA flow + centre / surround table (all recordings and 03/12). |
| `fig_cell_heatmap.py`, `fig_cells_03_12_heatmap.py` | one row per cell: csteps, white STA, centre, surround (coolwarm). |
| `surround_ring_test.py`, `fig_surround_ring_test.py`, `cm_surround.py` | opposite-sign surround: fixed 100-250 um ring (all-cells run paused, resumable with `--all-cells`) and from the covariance map. |
| `cells_03_12.py` | 03/12 per-cell table: pipeline centre radius, centre / ring signal per channel (base for the others). |
| `transition_test_03_12.py` | hidden ON+OFF at the RF centre (spike-triggered transitions vs the marginal expectation). |
| `fig_white_rfs_03_12.py` | all 03/12 white RFs: covariance map (normal and +-15 %), STA at the surround time, centre vs ring time course. |
| `csteps_psth_03_12.py` | csteps PSTHs by white-RF group (ON latency in ON-OFF cells without a surround). |
| `own_rf_03_12.py` | each channel's own centre and data-driven surround (radial covariance profile; white surround reaches ~320 um). |
| `pipeline_centre.py` | RF pipeline position (`positions`, 2 um) -> kernel_stack block coordinates. |
| `fig_peak_location_03_12.py` | MAIN 03/12 colour figure: peak of each RF (white, 610, 500, 420, 365) - rotated average maps, polarity, opposite lobe, distance. RF = pipeline QI > 10 and colour RF within 500 um of the white RF. Writes peak_location / peak_opposite CSVs. |
| `fig_opponency_03_12.py` | chromatic opponency combinations by peak polarity (15 / 84 cells). |
| `fig_opponent_cells_pipeline_maps_03_12.py` | the opponent cells (+ 2 all-OFF): pipeline covariance maps, outline overlay, RGB, sta_single_pixel, scf / csteps 230 min. |
| `fig_opponent_cells_03_12.py` | same cells with kernel_stack maps at the peak time (32 um blocks) and z-scored STAs; provides `resp_panel`. |
| `fig_rf_nuances_03_12.py` | draft: what the peak figure hides (biphasic shape, where / when opposite lobes are). |
| `fig_15_10_on_cells.py`, `fig_csteps_examples.py`, `fig_on_off_combined.py` | earlier 9 Dec figures (15/10 ON cells, csteps examples, combined ON / OFF). |
| `fig_peak_location_cm_03_12.py` | (10 Dec) the peak-location figure from the pipeline covariance maps (centroid of \|cm\|, polarity from sta_single_pixel) + biphasic panel. |
| `fig_ring_structure_03_12.py` | (11 Dec) one figure per cell (117 cells, white or any colour QI > 10): white / 610 / 500 / 420 / 365 columns with the pipeline-method OFF-peak and ON-peak RF maps + rings, radius x time, ring-annulus time courses, and a colour comparison column. `build` (chunked, re-run until done) then `figures [cell ...]`. Cache exploration_cache/ring_structure_blocks.npz. |
| `fig_on_off_summary_03_12.py` | (11 Dec) summary of ON vs OFF in OFF-centre RFs from the ring cache: population radius x time per channel, half-peak radius ON vs OFF, ON location, timing, summed-STA sign vs spot size, examples 107 / 40, scf (230 min) check (rho vs spot size, ON-lobe vs scf light-ON, Fisher). -> colour_vs_white_03_12/on_off_summary_03_12.png + .csv |
| `fig_scf_linear_test_03_12.py` | (14 Dec) is the ON in OFF-centre RFs part of one linear filter? Colour-noise STA (ring cache, 240 um disk) -> predicted scf step ON/OFF; vs measured scf 230 min (reps 2-5), early (30-100 ms) / late (150-350 ms) light-ON response by STA group. -> colour_vs_white_03_12/scf_linear_test_03_12.png + .csv |
| `fig_csteps_linear_test_03_12.py` | (14 Dec) white version of the scf linear test: white-noise STA -> predicted csteps increment/decrement (±60-90 %), csteps 95 min and 0 min, early/late increment response by STA group. -> colour_vs_white_03_12/csteps_linear_test_03_12.png + .csv |
| `fig_csteps_burst_rasters_03_12.py` | (14 Dec) single-cell rasters + PSTHs of the fast (~35 ms) csteps burst in OFF-centre cells, increments vs decrements (`--block 8` 95 min / `1` 0 min). -> csteps_burst_rasters_03_12[_0min].png |
| `fig_fast_burst_03_12.py` | (14 Dec) population PSTHs of the fast burst: csteps every step size (incl. +10 % from -20 %), 0 and 95 min, peak time vs swing size; scf 230 min per LED. -> fast_burst_03_12.png |
| `fig_rf_types_03_12.py` | (14 Dec) per-cell RF features (early ON lobe, fast ON lobe after the OFF, surround ON) -> white types A (no fast ON) / B (fast ON) and colour routes (which colours carry a fast ON). -> rf_types_03_12.png + .csv (used by later scripts) |
| `fig_rf_type_examples_03_12.py` | (14 Dec) two example cells side by side (`--cells A B`): OFF / ON peak maps, radius x time, centre / surround courses for white + 4 colours; warns for stimulus-edge cells. -> rf_type_examples_03_12_<A>_<B>.png |
| `fig_surround_late_on_03_12.py` | (14 Dec) STA surround ON strength vs late (150-350 ms) step response after light increases AND decreases (white csteps 95 min, scf 230 min per LED), strongest vs weakest third PSTHs. -> surround_vs_late_on_03_12.png + .csv |
| `far_rings_03_12.py` | (14 Dec) ring STAs out to 1000 um from the full white kernels, post-spike vs early baseline; shows the non-causal STA offset. Cache exploration_cache/far_rings_white.npz. -> far_rings_03_12.png + .csv |
| `fig_on_off_split_03_12.py` | (14 Dec) each RF's radius x time map split into OFF part + ON part (profile x time course; ON time course fixed to the 160-320 um ring): is the ON a ring or a diffuse field covering the centre? -> on_off_split_03_12.png + .csv |
| `table_rf_features_03_12.py` | (14 Dec) table of RF peak time, location and size per polarity, white + each colour (post-spike baseline removed); ON lobes split before / after the OFF. -> rf_features_03_12 csv |
| `fig_surround_late_on_03_12.py` | (15 Dec) now also `start`: the same strongest / weakest surround-third test with csteps / scf at 0 min (late ON NOT related to surround at 0 min). -> surround_vs_late_on_03_12_0min.png |
| `fig_ring_structure_13_08.py` | (15 Dec) 03/12-style white ring figures (OFF / ON peak maps, radius x time, ring courses) for 13/08 blue-cone ablation P00 / P02, QI > 20, + overview pages. `SOURCES` also reads 14/08, 15/01 (12px, 5 um px resampled), 22/07 P01, 22/10 (1024 x 800). `build <key>` fills a ring cache per recording. -> Box cone_ablation_exploration/blue_cone_ablation/13_08_2026_white_ring_structure/ |
| `fig_rf_structure_blue_ablation_13_08.py` | (15 Dec) RF structure of 3 wild types (03/12, 15/01, 22/07) vs 13/08 P00 / P02 and 22/10 red-cone KO: centre / surround courses, radial profile, ON-centre share, early ON lobe, fast ON rebound, surround, OFF timing. -> rf_structure_ablation_ko_vs_wt.png + .csv (used by the scripts below) |
| `fig_fast_on_rebound_sta_13_08.py` | (15 Dec) the fast ON rebound in the STA: mean centre course, per-cell heat maps sorted by rebound, largest / median / 25th pct examples per recording. -> fast_on_rebound_sta_examples.png |
| `fig_rebound_vs_flash_13_08.py` | (15 Dec) first csteps + first scf per recording: population step / flash responses, rebound vs no-rebound cells, scf ON per LED. -> rebound_vs_flash_responses.png + .csv |
| `fig_csteps_scf_blocks.py` | (15 Dec) csteps every step size + scf every LED, one column per block, per recording (`03_12 14_08 13_08_P00 13_08_P02 22_04_ND 22_07 15_01`). -> csteps_scf_blocks_<rec>[_all_cells].png |
| `fig_second_on_peak_decay.py` | (15 Dec) the second (slow, ~200-300 ms) ON peak repeat by repeat over the whole recording, 03/12 + 22/07, vs the fast ON. -> second_on_peak_decay.png + .csv |
| `survey_second_on_peak.py` | (15 Dec) every csteps / scf presentation of every recording: is there a second ON peak? (YES / weak / no / no ON). -> Box rf_analysis/regional_on_off/second_on_peak_survey/ (survey_csteps.png, survey_scf.png, csv) |
| `fig_surround_split_all_presentations.py` | (15 Dec) every csteps / scf presentation of 7 recordings: strongest vs weakest STA-surround third, late ON (150-350 ms) vs surround, by what came before (start / coarse noise / fine noise / bars). -> second_on_peak_survey/surround_split_*.png |
| `fig_second_peak_spectrum.py` | (16 Dec) scf start presentations: spectrum of the sharp second ON peak (P2a, 460-535 nm only) vs the fast ON (P1) and photoreceptor catch. -> second_peak_spectrum.png |
| `fig_surround_across_noise_files_03_12.py` | (16 Dec) 03/12 STA per 20 min white-noise file (A/B/C): centre per spike -30 %, surround unchanged. -> surround_across_noise_files_03_12.png |
| `fig_second_peak_timing.py` | (16 Dec) timing of P2a (start) vs P2b (after noise, strong - weak surround third), 03/12 / 22/07 / 15/01. -> second_peak_timing.png |
| `fig_second_peak_cell_by_cell.py` | (16 Dec) per cell: start P2a vs after-noise late ON vs STA surround (partial correlations, split-half reliability). -> second_peak_cell_by_cell.png |
| `fig_three_on_peaks_summary.py` | (16 Dec) P1 / P2a / P2b summary: examples, timing, spectrum, STA links (fast centre ON lobe, surround), P1 over the recording. -> three_on_peaks_summary.png; also provides `sta_cells` |
| `fig_p2b_spectrum.py` | (16 Dec) scf spectrum of P2b (after noise) vs P2a and P1, strongest / weakest surround third (no red in P2b; P1 shifts to red after noise). -> p2b_spectrum.png |
| `fig_second_peak_single_cells.py` | (16 Dec) single cells, every presentation (heat maps sorted by surround), cross-validated late peaks with time-shift null, start-P2a x surround split. -> single_cells_*.png |
| `fig_colour_surround_03_12.py` | (16 Dec) 03/12 colour-STA centre / surround per LED for every OFF-centre cell vs P1 / P2a / P2b (colour surround at noise level; colour STAs from separate LED blocks). -> colour_surround_03_12.png |
| `fig_p1_change_detector.py` | (16 Dec) csteps increments vs decrements, scf light on vs off per LED, per-cell P1 spectrum vs colour-STA centre; also provides the csteps / scf PSTH helpers. -> p1_change_detector.png |
| `fig_on_off_peaks_overview.py` | (16 Dec) ONE overview figure: P1 / OFF / P2a / P2b in 03/12 (responses, spectrum, STA, noise), other WT recordings, blue-cone ablation (13/08) and red-cone KO. -> on_off_peaks_overview.png |
| `fig_csteps_latency_vs_size.py` | (16 Dec) csteps: latency and height of P1, the early decrement peak and the OFF peak at every step size. -> csteps_latency_vs_size.png |
| `fig_off_ringing_03_12.py` | (16 Dec) the ~20 Hz ringing after decrements: rasters, ISIs, per-cell period vs rate, pair synchrony vs shift predictor. -> off_ringing_03_12.png |
| `fig_lobe_vs_transient_imbalance.py` | (16 Dec) per cell: does (increment - decrement fast burst) predict the STA fast centre ON lobe? -> lobe_vs_transient_imbalance.png |
| (legacy) `fig_rectified_off_prediction_03_12.py` | (14 Dec) BLOCKED, moved to `legacy/regional_on_off_blocked_2026_12_14/` (README: STA offset).  |
| `fig_opponent_cells_pipeline_maps_03_12.py` | (10 Dec) opponent cells with pipeline cm maps (2 um), outline overlay, RGB \|cm\|, sta_single_pixel, scf / csteps 230 min. |
| `chromatic_offsets.py` | (10 Dec) colour RF centre offsets per recording (`--recording 03_12_2026 / 15_10_2026 / 22_10_2026`, `--ref 500 / white`); colour vs white positions compared in each canvas' um coordinates (canvases differ in size). |
| `fig_chromatic_offsets_summary.py` | (10 Dec) FINAL offset summary: 3 recordings x (relative to white / green) x (QI > 10 / > 20), polar plots + zoomed average-shift arrows. |
| `fig_chromatic_offsets_by_polarity_03_12.py` | (10 Dec) 03/12 offsets split by RF-centre polarity (`20` or `10` = QI threshold): UV ON displaced, UV OFF not. |

Also in `03_12_2026p0_exploration/F_white_vs_colour_prediction/` (10 Dec): `fig_F21_chirp_tuning.py` (chirp ON / OFF tuning, 3
presentations), `fig_F22_scf_sensitivity_adjusted.py` (scf tuning + PSTHs corrected by the csteps contrast sensitivity),
`fig_F23_phase_gradient_vs_dsi_osi.py` (moving-bar DSI / OSI for 03/12 + phase gradient read from the phase_analysis plots).

Also in `03_12_2026p0_exploration/` (15 Dec): `E_practical/build_15..17` + `fig_E2..E7` (RF quality vs minutes of 32px white /
colour noise, per cell, across recordings, unique vs repeated frames) and `H_4px_shuffle_vs_no_shuffle/build_18_4px_shuffle_vs_no_shuffle.py`
(did 4px no-shuffle noise give RFs? cell 58 only).

### Other folders added 2-9 Dec 2026
- `recording_02_12_2026/`: headless overview / STA runs for the 02/12 recording.
- `recording_03_12_2026/fix_colour_spike_scaling_03_12.py`: writes `noise_data_v2_spikefix.nc` (colour STAs normalised by each colour's own spikes).
- `chromatic_RFs/check_15_10_420/`: 15/10 420 nm checks (spike counts, STA per repeat).
- `03_12_2026p0_exploration/G_4px_bar_reverse_correlation/`: 4px 660 nm moving bar reverse correlation (03/12 stim 25).
- `adaptation_protocol_checks/`: fff repeats, response timing, recovery and drift for the adaptation protocol.
- `ND_22_04_2026/`: tuning curves.

### `Cone_imaging/`: cone mosaic spacing

Uses the dragonfly (sws1 mCherry) images.

| Script | What it does |
|---|---|
| `mCherry_image_autocorrelation_analysis.py` | Cone spacing (µm) from the image autocorrelation. |
| `mCherry_image_analysis_mulitple_ROIs.py` | The same for several chosen ROIs, plus a nearest-neighbour check. |

### `Elongated receptive fields/`: RF elongation (tilt) and orientation

| Script | What it does |
|---|---|
| `Angle_histogram.py` | Histograms of RF long-axis angles (and tilt) across recordings. |
| `chirp_plots_by_tilt.py` | Chirp responses grouped by RF elongation. |
| `ff_plots_by_tilt.py` | Full-field flash (SCF) responses grouped by RF elongation. |
| `elongation_cells_poster.py` | Poster panel of the most elongated RFs, pooled across recordings. |

#### `Elongated receptive fields/RF_cone_row_angle_prediction/`: RF orientation vs predicted cone rows (19 Nov 2026)

Cone rows are assumed to radiate from the optic nerve head (ONH); each RF's long axis is compared with the line ONH -> RF centre. Final figure: Box `Figures/rf_analysis/Elongated receptive fields/RF_cone_row_angle_prediction/FINAL/`.

| Script | What it does |
|---|---|
| `click_optic_nerve_head.py` | Click the ONH on a recording's cone image (`--recording DD_MM_YYYY`); saves to `optic_nerve_head_positions.json`. |
| `rf_cone_row_angle.py` | Shared loading/geometry (RF centres and axes, ONH and row direction in the aligned cone-image frame, edge flag); run on its own it writes the per-cell table `rf_vs_cone_row_angle_all_recordings_cells.csv`. |
| `summary_figure.py` | The final summary figure (landscape): cone images + covariance RFs, RF axes vs radiating rows, histograms, across-recording test, pooled elongated/round histograms. |
| `supporting_analyses/rf_orientation_field.py` | Smoothed RF orientation field vs circles around the ONH, with a shuffle test (source of 14/05 p = 0.027). |
| `supporting_analyses/rf_position_arc_test.py` | Do RF centres line up in arcs around the ONH (neighbour-pair test, calibrated on synthetic data)? No consistent effect. |
| `supporting_analyses/check_rf_angle_reliability.py` | Stored RF angle vs an independent map measurement, and same cell across noise stimuli vs different cells. |

**Added 23 Nov 2026 (per-cell tests, measured rows, mosaic regularity).** The across-recording test in `summary_figure.py` (p = 0.007) compares MEAN row directions, which is not meaningful where rows fan out from a nearby ONH (4 of 7 recordings); use the per-cell within-recording shuffle instead (p = 0.009, all cells). Results: RFs are under-represented ALONG their own row (about 10 % vs 13-17 % chance), not "along or across"; the bias is present only over regular (crystalline) mosaic (score +0.29, p < 0.001) and absent over disrupted mosaic and the larval patch (< 200 µm from the ONH); in 15/05 with traced rows, regular-patch RFs lie squarely ACROSS the real rows (35 % at 75-90°, 3 % along), and disrupted-patch RFs follow the rows predicted from the surrounding intact mosaic better than the imaged ones (suggesting mostly post-recording distortion). The 60-75° peak against ONH-radial rows is mostly the rows' twist away from radial (about 10-15° in 15/05), not the lattice diagonal. Moving bars/edges add little (few cells orientation-tuned; mixed relation to rows). No cell-type or clear colour specificity. Figures in the same Box folder.

| Script | What it does |
|---|---|
| `summary_figure_per_cell.py` | Corrected summary figure in the same style as `summary_figure.py` (unchanged): per-cell tests (within-recording shuffle, fake ONH positions), per-recording % across own row with row spread. |
| `supporting_analyses/rf_row_strict_tests.py` | The two per-cell tests on their own, all and elongated cells. |
| `supporting_analyses/rf_row_angle_distribution.py` | Along / oblique / across fractions and the "along OR across" (cos 4θ) vs "across > along" (cos 2θ) tests; stimulus-grid control. |
| `supporting_analyses/rf_vs_measured_rows_15_05.py` | 15/05: RF axes vs the rows traced on the cone image (`Imaging/20260515_dragonfly_microscope/15_05_2026_cones_rows.csv`); traced vs ONH-radial rows. |
| `supporting_analyses/cone_lattice_angles_15_05.py` | 15/05: labelled-cone lattice directions relative to the traced rows (same-row neighbours ~12 µm, adjacent-row diagonals at ~66-69° folded). |
| `supporting_analyses/rf_row_bias_by_mosaic_regularity.py` | **Key figure.** Crystalline vs disrupted (cone_regularity_index median split) vs larval patch (4 recordings), RF-size-matched check and adjusted regression, and 15/05 traced rows: imaged vs predicted pre-distortion rows. |
| `supporting_analyses/rf_row_bias_by_cell_type_and_mosaic.py` | Cell-type groupings within crystalline vs disrupted mosaic: every type shows the bias over crystalline mosaic, none over disrupted; no type differences. |
| `supporting_analyses/rf_alignment_vs_properties_crystalline.py` | Crystalline cells lying across their row vs oblique ones: 19 response / RF properties, within-recording ranks, FDR; nothing survives correction. |
| `supporting_analyses/expansion_vs_contraction.py` | Preferred motion DIRECTION vs outward-from-ONH (bars: DSI >= 0.15; edges: DSI shuffle p < 0.05), by region. Crystalline bar cells prefer INWARD motion (8 % outward, p = 0.001 vs a shuffle that is itself inward-biased); edges: too few cells. Not looming-like. |
| `supporting_analyses/expansion_vs_contraction_central_onh.py` | Same test in the recordings with the ONH near the array centre (14/05, 14/08), where a shared preferred direction cannot fake inward/outward; maps of preferred-direction arrows. 14/05: 12 of 13 DS bar cells prefer INWARD (contracting) motion (mean cos -0.70 vs shuffle -0.11, p < 0.001); 14/08: -0.26 (p = 0.16). Small n. |
| `supporting_analyses/direction_preference_summary.py` | Summary figure (Box Figures/rf_analysis/Elongated receptive fields/RF_cone_row_angle_prediction/direction_preference_summary.png): A moving-bar DS cells by mosaic region vs within-recording shuffle baselines (crystalline -0.62, p = 0.001; disrupted -0.27, p = 0.19; larval 3 cells; crystalline - disrupted -0.35, p = 0.005, region labels shuffled within recording); B/C central-ONH maps 14/05 and 14/08 with preferred-direction arrows; caveats and interpretation box. |
| `supporting_analyses/schematic_rf_row_alignment_ideas.py` | Schematic summary figure (no data): the alignment (A-C), computational ideas (D-I) and tentative conclusions. |
| `supporting_analyses/computational_hypotheses.py` | Five computational hypotheses with existing data + summary figure: lattice anti-aliasing (right direction, wrong scale), ring vs spoke population sensitivity (+5.6 %, crystalline only), moving bars prefer motion along the rows in crystalline cells (p = 0.002), RF ~5 % wider across rows, colour-sampling advantage of a regular mosaic only 1-3 % at RF scale. |
| `supporting_analyses/rf_row_bias_by_cell_type.py` | Bias by RF polarity, RF size, contrast-step polarity, transience, chirp frequency; 15° bins with shuffle chance. |
| `supporting_analyses/rf_row_bias_by_colour.py` | Bias by colour preference and strict colour opponency (single chromatic flashes). |
| `supporting_analyses/bar_orientation_vs_cone_rows.py` | Moving-bar preferred motion axis vs own row and RF axis (peak response; per-cell within-recording shuffle). |
| `supporting_analyses/plot_bar_rows_schematic.py` | Explainer figure: row mosaic, RF and bar alternatives, whole-retina schematic, real data in the row frame. |

### `OSI/`: moving-bar direction and orientation selectivity

The bar directions are chosen by recording date. In some recordings the moving bar may not have covered the whole array.

| Script | What it does |
|---|---|
| `OS_analysis.py` | OSI/DSI for all cells of one or more recordings: tables, a tilt-vs-OSI scatter plot, and polar plots showing the RF long axis. |
| `OS_analysis_stimulus_filtered_cells.py` | The same, with an optional list of cells to keep for each recording. |
| `moving_edge_analysis.py` | Per-cell summary figures for 1–4 weighted moving bar/edge stimuli (H5 files). Timing from the real triggers since 2 Dec 2026 (old version in `legacy/OSI/moving_edge_analysis_before_timing_fix_2026-12-02.py`). |
| `moving_bar_dsi_osi.py` | (2 Dec 2026) Big moving bar: responding cells, DSI / OSI with a direction-shuffle test, histograms and example cells (polar + raster), timing from the triggers. `--rec --idx --phase`. |
| `moving_bar_vs_rf_and_rows.py` | Preferred bar motion axis vs RF long axis and (predicted, ONH-radial) cone-row axis for one recording, with example polar plots. Run after `moving_bar_dsi_osi.py`. |
| `moving_bar_rows_pooled.py` | The same for the 5 aligned recordings with a bar, pooled (shuffles within recording). Result 2 Dec: motion closer to the rows than chance in 4/5 recordings (pooled 41° vs 47°, p < 0.001); no consistent link to the RF axis. |
| `edge_tuning_population.py` | Moving edges in the aligned recordings (22/07, 14/08, 07/08; 7 conditions): responding cells, DSI / OSI, motion vs rows and RF axis. Edges drive 2-19 % of cells, almost none tuned, no row link. |
| `moving_stim_by_mosaic_region.py` | Bar and edges split crystalline / disrupted / larval patch (as `rf_row_bias_by_mosaic_regularity.py`). No difference between crystalline and disrupted. |

Results of these in `OSI/results/` (not in git - see .gitignore); figures on Box `Figures/rf_analysis/OSI/`.
| `edge_tuning_table.py` | (23/11/2026) Moving-edge OSI/DSI for every cell and condition (22/07 ON/OFF 13 and 60 fps, 14/08 ON/OFF 13 fps; 07/08 skipped: triggers do not fit whole repeats), with a direction-label shuffle test; reuses `moving_edge_analysis.py` functions. Output: Box `Figures/rf_analysis/OSI/edge_tuning_table.csv`. |
| `edge_orientation_vs_cone_rows.py` | (23/11/2026) Significantly orientation-tuned edge cells vs their own cone row and RF axis (within-recording shuffle); only 3-10 % of cells tuned (14/08 at chance). |

#### `OSI/edge_checks/`: are the moving edges responding? (27 Nov 2026)

These checks use the real trigger times. (The 27 Nov reason given here, that "13 fps" files played at ~12 fps, was wrong: they play at 13 fps on average, frames alternating 4 / 5 projector refreshes, so the median interval misleads. Only 21/07's "13 fps" files really played at 60 fps.) Results in `edge_checks/results/` (not in git - copy on Box, see .gitignore).

| Script | What it does |
|---|---|
| `edge_reliability.py` | Repeat-to-repeat reliability of each cell's response per stimulus vs chance (each repeat shifted separately). 22/07 edges: up to 44 reliable cells; 07/08, 12/08, 14/08 (20 px files): ~none. |
| `plot_edge_examples.py` | Raster + PSTH per direction for example cells (22/07 cells 148, 28, 232). |
| `edge_row_modulation.py` | Repeat-locked firing at the cone-row crossing rate (1.5-6 Hz) during slow sweeps: no evidence. |
| `first_look_4px_bars.py` | (2 Dec 2026) First look at the Nov 2026 4px ON/OFF bars straight after sorting: responding cells per sweep and repeat-locked modulation at cone-row rates. `--rec --idx`. |

### `RF_analysis/`: general RF plotting and STA tools

| Script | What it does |
|---|---|
| `receptive_field_functions.py` | RF plotting functions (multi-panel RF maps etc.) used by other scripts. |
| `receptive_field_functions_old.py` | An older version of the above. Kept but not used. |
| `main_rf_analysis_LS.py` | Loads a recording's RF data and plots the RFs with those functions. |
| `merged_stimuli_RFs.py` | Combines two 12 px white-noise runs (15/05) into one RF per cell. |
| `Adding_kernals.py` | One-off: adds the kernels of two noise channels (15/05 → combined_kernels). |
| `weighted_STA.py` | Recomputes STAs and covariance maps for chosen cells (weighted STA). |

### `Scratch/`: tests and quick ideas

None of these are part of a pipeline.

| Script | What it does |
|---|---|
| `test.py` | RMS maps from individual kernels compared with combined kernels (15/05). |
| `test_rms_cm_single_plot.py` | The RMS and covariance maps of single cells side by side. |
| `test_datashader_plots.py` | Grids of top-quality RFs drawn with datashader. Uses the 19/02 recording, whose data is now missing. |
| `colour_coding_idea.py` | An idea, notes only: label cells short/long/white from their SCF spikes. |

### `Seaborn/fff_feature_pipeline/`: one table of per-cell features

The table combines RF, full-field, moving-stimulus and cone features.

| Script | What it does |
|---|---|
| `README.txt` | How to run the pipeline. |
| `build_fff_dataset.py` | Runs all the extractors for one recording and writes `fff_features_v2.csv` and `fff_data_v2.nc`. |
| `fff_common.py` | Shared helpers for the extractors (spike loading, PSTHs). |
| `extract_scf_features.py` | Single chromatic flash (SCF) features. |
| `extract_csteps_features.py` | Contrast-step features. |
| `extract_chirp_features.py` | Chirp features (frequency and amplitude responses). |
| `extract_moving_bar_features.py` | Moving-bar OSI, DSI and preferred direction (direction table chosen by date). |
| `extract_moving_edge_features.py` | The same for weighted moving bars/edges (direction labels from the H5 files). |
| `extract_cone_regularity.py` | Cone-mosaic regularity (spacing, crystallinity) around each RF centre. |
| `crystallinity_index_visualisation.py` | Shows cone mosaics for RFs from low to high crystallinity. |
| `seaborn_plots.py` | Seaborn plots comparing RF and full-field traits across recordings. |
| `__init__.py` | Makes the folder importable. |

### `stimulus_frequency_exploration/`: choosing the noise frame rate (27 Nov 2026)

Which noise rate (frame length) is best for RFs: signal ÷ noise vs temporal blur. Mainly 15/10/2026 (32px white noise at 5/10/15/20 Hz, 20 min each) plus the 20 Hz clustering recordings. All outputs in `stimulus_frequency_exploration/results/` (not in git - copy on Box: `SUSSEX/Experiments/Zebrafish/Figures/rf_analysis/`); figures in Box `Figures/rf_analysis/ (stimulus_frequency_exploration, chromatic_RFs/frequency_offsets, OSI/edge_checks) `. Agreed conclusions: memory note / conclusion box in `frame_rate_concept.png`.

| Folder / script | What it does |
|---|---|
| `rate_comparison_15_10/quality_null_by_rate.py` | Per cell and rate: RF quality from own STAs (8-px blocks) and chance quality from time-shifted spikes. Basis of the chance correction. ~3.5 min, GPU. |
| `rate_comparison_15_10/retina_health_bracket_stimuli.py` | Response reliability (QI) and firing of scf/csteps/chirp before (6–8) and after (13–15) the noise → per-cell health change. |
| `rate_comparison_15_10/plot_noise_rate_summary.py` | Chance- and health-corrected RF quality per rate linked to chirp frequencies (`noise_rate_summary.png`); also writes `noise_rate_corrected_quality.csv` (best rate, chirp frequencies, ON/OFF). |
| `rate_comparison_15_10/rf_timecourse_by_noise_rate.py` | RF-centre time courses per rate: peak time, half width, frames per width; same 27 cells (`rf_timecourse_by_noise_rate_same_cells.png`). |
| `rate_comparison_15_10/signal_noise_by_rate.py` | Signal per spike vs noise per rate (same 27 cells): noise follows spike count, not frames. |
| `chirp/chirp_max_following_frequency.py` | Replacement chirp measure: highest / strongest followed frequency from phase locking vs time-shifted chance (the fff `chirp_threshold_frequency` is broken). |
| `response_width_integration/timecourse_measures.py` | Shared functions: half-height width + peak time, integration time (main lobe; both lobes). |
| `response_width_integration/width_and_integration.py` | Width and integration time for the 20 Hz recordings (clustering selection + 15/05) and 15/10 per rate. |
| `repeat_number/colour_repeats_vs_rf.py` | Colour-sequence noise (15/10, 22/10): RF from 1..all repeats per colour; noise x sqrt(spikes) shows the colour sequences are frame-limited -> new noise versions beat repeats. |
| `repeat_number/repeats_vs_rf.py` | How much the 2nd and 3rd identical 20-min repeats of 32px_15Hz_20mins_shuffle_x4 add (14/08, 07/08): RF yield, signal ÷ noise, time course, centre size, surround, map agreement for 20 / 40 / 60 min. ~2.5 min, GPU. |
| `summary_figures/plot_frame_rate_concept.py` | The summary figure `frame_rate_concept.png` (schematic, measured numbers, per-recording widths, conclusion). |
| `summary_figures/plot_sta_blur_schematic.py` | Schematic of how frames blur the STA time course (`sta_blur_schematic.png`). |

Run order if regenerating: `quality_null_by_rate` → `retina_health_bracket_stimuli` → `chirp_max_following_frequency` → `plot_noise_rate_summary` → `rf_timecourse_by_noise_rate` → `signal_noise_by_rate` → `width_and_integration` → `plot_frame_rate_concept`.

Old version kept in `legacy/stimulus_frequency_exploration/`.

### `Subunits/`: RF subunits with Gollisch semi-NMF

| Script | What it does |
|---|---|
| `subunit_sparsity_plots.py` | The subunits of one cell for several sparsity values (used by the s_nmf examples). |
| `subunit_analysis_drafts.py` | Drafts of the subunit analysis. Its orientation differs from the RF scripts. |
| `subunit_functions_old.py` | Older subunit plotting functions. Kept but not used. |

### `Summary_figures/`

| Script | What it does |
|---|---|
| `summary_plot_single_cell.py` | Per-cell summary: RFs on the cones, STA, SCF, contrast steps, chirp and moving bar. |
| `poster_plot_12panel.py` | 12-panel poster figure. |

### `legacy/`: Laura's v1 scripts (backup only)

These are the scripts from before 18/11/2026, in the same folder layout. They read the old `noise_data.nc`.

| Folder | Contents |
|---|---|
| `README.md` | What is in this folder and which imports were changed. |
| `Alignment_pipeline/` | v1 `RF_alignment.py`, `cone_rf_connectivity_functions.py`, `run_single_cell_cone_rf_connectivity_plot_cell.py` |
| `Elongated receptive fields/` | v1 `Angle_histogram.py`, `chirp_plots_by_tilt.py`, `elongation_cells_poster.py`, `ff_plots_by_tilt.py` |
| `OSI/` | v1 `OS_analysis.py`, `OS_analysis_stimulus_filtered_cells.py`, `moving_edge_analysis.py` |
| `RF_analysis/` | v1 `main_rf_analysis_LS.py`, `merged_stimuli_RFs.py`, `receptive_field_functions.py`, `weighted_STA.py` |
| `Scratch/` | v1 `test.py`, `test_datashader_plots.py`, `test_rms_cm_single_plot.py` |
| `Seaborn/fff_feature_pipeline/` | v1 `build_fff_dataset.py`, `crystallinity_index_visualisation.py`, `extract_cone_regularity.py`, `seaborn_plots.py` |
| `Summary_figures/` | v1 `poster_plot_12panel.py`, `summary_plot_single_cell.py` |

`SCRIPTS_OVERVIEW.md` is this file.

---

## 3. `legacy/` (top level): v1 shared RF pipeline files (backup only)

| File | What it does |
|---|---|
| `README.md` | What is in this folder and why. |
| `combined_analysis/RF_pipeline.py` | The v1 pipeline driver. Writes the old `noise_data.nc`. |
| `combined_analysis/reduce_all.py` | The v1 RF-map functions. Their maps have x and y swapped, and the outlines are 1.41× too large. |
| `loading/load_sta.py` | v1 STA loading. |
| `stats/summary.py` | v1 RF stats. Do not use: it would multiply areas by pixel size². |
