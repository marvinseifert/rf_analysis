"""
rf_pipeline_colour_pooled_03_12.py - RF pipeline (v2) for the 32px colour-sequence noise of 03/12/2026, sets A+B+C+D
pooled per LED (610, 500, 420, 365). 7 Dec 2026.

The pooled folders <A-folder-stem>_A_B_C_D_combined (one per LED) are made by overnight_colour_pool.sh with
combined_analysis/pool_sta_channels.py (kernels summed over the 4 sets; spike_counts.npy summed too).
Same settings as rf_pipeline_colour_03_12.py (quality threshold 10, 600 um cut-out, 10 degree bins).

COVARIANCE ONLY: the per-colour kernels use only the spikes during that colour, but reduce_all.py takes the spike
count of the whole stimuli (pooling_info.json), so rms and sta_single_pixel are mis-scaled (use spike_counts.npy, as
plot_chromatic_rfs.py does); quality and cm_most_important are not affected.

    python laura_scripts/recording_03_12_2026/rf_pipeline_colour_pooled_03_12.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

from combined_analysis.reduce_all import circular_reduction, sta_2d_cov_collapse
from location.x_array import x_y_and_scale
from organize.configs import Analysis_Pipeline, Circular_Reduction_Config, Collapse_2d_Config, Recording_Config
from rf_analysis.calculate_quality import calculate_rf_quality
from stats.summary import calculate_stats

ROOT = Path("/mnt/mea_nas/Laura/zebrafish_03_12_2026/Phase_00")
LEDS = {"610": "red", "500": "green", "420": "blue", "365": "purple"}
POOLED = "32px_15Hz_20mins_shuffle_x4_colour_led_{}_A_B_C_D_combined"
ANALYSIS_FOLDER = "noise_analysis_colour_ABCD_QI10"
QUALITY_THRESHOLD = 10.0
CUT_SIZE_UM = 600

if __name__ == "__main__":
    rec_object = Recording_Config(root_path=ROOT)
    for led, colour in LEDS.items():
        rec_object.add_pooled_channel(folder_name=POOLED.format(led), name=POOLED.format(led), colour=colour)
    pipeline = Analysis_Pipeline(ANALYSIS_FOLDER, recording_config=rec_object, other_configs=[])
    pipeline.save()
    pipeline.add_config(Collapse_2d_Config(recording_config=pipeline.configs[Recording_Config],
                                           cut_size_um=x_y_and_scale(CUT_SIZE_UM, CUT_SIZE_UM), threshold=QUALITY_THRESHOLD))
    pipeline.add_config(Circular_Reduction_Config(degree_bins=10))
    pipeline.schedule([calculate_rf_quality])
    pipeline.schedule([sta_2d_cov_collapse])
    pipeline.schedule([circular_reduction])
    pipeline.schedule([calculate_stats])
    pipeline.run()
    pipeline.save()
    print(f"Done: {ROOT / ANALYSIS_FOLDER / 'noise_data_v2.nc'}")
