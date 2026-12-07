"""
rf_pipeline_colour_03_12.py - RF pipeline (v2) for the 32px colour-sequence noise of 03/12/2026, set A only
(stim 12, A_32px_15Hz_20mins_shuffle_x4_colour; LEDs 610, 500, 420, 365). 7 Dec 2026.

Same steps and settings as combined_analysis/RF_pipeline_colour_sequence.py (quality threshold 10,
600 um cut-out, 10 degree bins), with matplotlib's Agg backend so it can run in the background.

COVARIANCE ONLY: the per-colour STAs (Laura's main_sta_LS_colour_sequence_noise.py) are made from
the spikes during that colour only (spike_counts.npy in each LED folder), but reduce_all.py uses all
spikes of stim 12 (~4x more). So rms and sta_single_pixel in the output are mis-scaled; quality and
cm_most_important are not affected.

    python laura_scripts/recording_03_12_2026/rf_pipeline_colour_03_12.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # the sanity figure in sta_2d_cov_collapse crashed (Qt) when run in the background

from combined_analysis.reduce_all import circular_reduction, sta_2d_cov_collapse
from location.x_array import x_y_and_scale
from organize.configs import (
    Analysis_Pipeline,
    Circular_Reduction_Config,
    Collapse_2d_Config,
    Recording_Config,
)
from rf_analysis.calculate_quality import calculate_rf_quality
from stats.summary import calculate_stats

ROOT = Path("/mnt/mea_nas/Laura/zebrafish_03_12_2026/Phase_00")
STIMULUS_ID = 12
COLOURS = ["610", "500", "420", "365"]
ANALYSIS_FOLDER = "noise_analysis_colour_setA_QI10"
QUALITY_THRESHOLD = 10.0
CUT_SIZE_UM = 600

if __name__ == "__main__":
    rec_object = Recording_Config(root_path=ROOT)
    rec_object.add_colour_sequence_channels(
        stimulus_id=STIMULUS_ID, colours=COLOURS, plot_colours={"365": "purple"}
    )
    for name in rec_object.channel_names:
        print(name, "->", rec_object.channel_configs[name].root_path, flush=True)

    pipeline = Analysis_Pipeline(ANALYSIS_FOLDER, recording_config=rec_object, other_configs=[])
    pipeline.save()
    pipeline.add_config(
        Collapse_2d_Config(
            recording_config=pipeline.configs[Recording_Config],
            cut_size_um=x_y_and_scale(CUT_SIZE_UM, CUT_SIZE_UM),
            threshold=QUALITY_THRESHOLD,
        )
    )
    pipeline.add_config(Circular_Reduction_Config(degree_bins=10))
    pipeline.schedule([calculate_rf_quality])
    pipeline.schedule([sta_2d_cov_collapse])
    pipeline.schedule([circular_reduction])
    pipeline.schedule([calculate_stats])
    pipeline.run()
    pipeline.save()
    print(f"Done: {ROOT / ANALYSIS_FOLDER / 'noise_data_v2.nc'}")
