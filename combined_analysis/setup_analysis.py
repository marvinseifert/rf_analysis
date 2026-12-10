from pathlib import Path
from organize.configs import (
    Recording_Config,
    Analysis_Pipeline,
    Circular_Reduction_Config,
    Collapse_2d_Config,
    Phase_Analysis_Config,
)
from location.x_array import x_y_and_scale
from combined_analysis.reduce_all import sta_2d_cov_collapse, circular_reduction
from phase.phase_analysis import calc_phase_stats
from rf_analysis.calculate_quality import calculate_rf_quality
from stats.summary import calculate_stats

rec_object = Recording_Config(
    root_path=Path("/mnt/nas_a/Marvin/chicken_14_05_2025/Phase_00"),
)
rec_object.add_channel(stimulus_id=7, name="460nm", colour="blue")
rec_object.add_channel(stimulus_id=4, name="535nm", colour="green")
rec_object.add_channel(stimulus_id=3, name="610nm", colour="red")
# %%
pipeline = Analysis_Pipeline("analysis_test", recording_config=rec_object)

# # #
# # # # %%
pipeline.save()

# # %%
# pipeline = Analysis_Pipeline.load(
#     Path(
#         "/run/user/1000/gvfs/smb-share:server=mea_nas_25.local,share=root/Marvin/chicken_13_11_2025/Phase_00/noise_analysis/tasks_configs.json"
#     )
# )
#

# # %%
collapse_2d_config = Collapse_2d_Config(
    recording_config=pipeline.configs[Recording_Config],
    cut_size_um=x_y_and_scale(800, 800),
    threshold=10,
)
circular_reduction_config = Circular_Reduction_Config(
    degree_bins=10,
)
phase_analysis_config = Phase_Analysis_Config(
    n_components=2,
    smoothing_sigma=2.0,
)

pipeline.add_config(collapse_2d_config)
pipeline.add_config(phase_analysis_config)
pipeline.add_config(circular_reduction_config)
pipeline.schedule([calculate_rf_quality])
pipeline.schedule([sta_2d_cov_collapse])
pipeline.schedule([circular_reduction])
pipeline.schedule([calc_phase_stats])
pipeline.schedule([calculate_stats])
pipeline._finished_tasks = ["calculate_rf_quality"]
pipeline.run()
#
pipeline.save()
# pipeline.add_config(circular_reduction_config)
# # %%
# pipeline.schedule([sta_2d_cov_collapse])
# %%
# pipeline.schedule([calculate_stats])
