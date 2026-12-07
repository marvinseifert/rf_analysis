"""
rf_pipeline_03_12.py - RF pipeline (v2) for the pooled noise channels of 03/12/2026 (6 Dec 2026).

Same settings as the 22/07 Phase_01 run (noise_analysis_QI10): quality threshold 10,
800 x 800 um cut-out, 10 degree bins. Each pooled channel gets its OWN analysis folder:
the projector moved between the 32px white noise (stim 4-6) and the 4px 660 nm noise
(stim 20, 22, 23), and RF_pipeline averages positions across the channels of one run,
so the two must not be combined until the shift is corrected.

    python rf_pipeline_03_12.py 4px     # 4px_15Hz_20mins_shuffle_x4_660nm_A_B_C_combined
    python rf_pipeline_03_12.py 32px    # 32px_15Hz_20mins_shuffle_x4_A_B_C_combined

Pooled channels come from combined_analysis/pool_sta_channels.py. Heavy: run on its own.
calculate_rf_quality writes quality.nc / quality.npy into the pooled STA folder.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # no windows: the sanity figure in sta_2d_cov_collapse crashed (Qt) when run in the background

from organize.configs import (
    Recording_Config,
    Analysis_Pipeline,
    Circular_Reduction_Config,
    Collapse_2d_Config,
)
from location.x_array import x_y_and_scale
from combined_analysis.reduce_all import sta_2d_cov_collapse, circular_reduction
from rf_analysis.calculate_quality import calculate_rf_quality
from stats.summary import calculate_stats

ROOT = Path("/mnt/mea_nas/Laura/zebrafish_03_12_2026/Phase_00")
CHANNELS = {
    "4px": dict(folder="4px_15Hz_20mins_shuffle_x4_660nm_A_B_C_combined",
                analysis="noise_analysis_4px_660nm_QI10", colour="red"),
    "32px": dict(folder="32px_15Hz_20mins_shuffle_x4_A_B_C_combined",
                 analysis="noise_analysis_32px_white_QI10", colour="black"),
}

if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "4px"
    ch = CHANNELS[which]

    rec_object = Recording_Config(root_path=ROOT)
    rec_object.add_pooled_channel(folder_name=ch["folder"], name=ch["folder"], colour=ch["colour"])

    pipeline = Analysis_Pipeline(ch["analysis"], recording_config=rec_object, other_configs=[])
    pipeline.save()
    collapse_2d_config = Collapse_2d_Config(
        recording_config=pipeline.configs[Recording_Config],
        cut_size_um=x_y_and_scale(800, 800),
        threshold=10.0,
    )
    circular_reduction_config = Circular_Reduction_Config(degree_bins=10)
    pipeline.add_config(collapse_2d_config)
    pipeline.add_config(circular_reduction_config)

    pipeline.schedule([calculate_rf_quality])
    pipeline.schedule([sta_2d_cov_collapse])
    pipeline.schedule([circular_reduction])
    pipeline.schedule([calculate_stats])
    pipeline.run()
    pipeline.save()
    print(f"Done: {ROOT / ch['analysis'] / 'noise_data_v2.nc'}")
