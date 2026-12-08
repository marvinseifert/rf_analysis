"""
03/12/2026 Phase_00 exploration (7 Dec 2026): shared paths, constants and figure style.

One subfolder per summary figure. Run order (build scripts cache results on the NAS in CACHE; figure scripts only
read the cache, except fig_A/fig_D which also read a few STA kernels):
    B_fullfield_changes/build_01_fullfield.py     scf / csteps per-repeat responses + reliability, per-minute rates
    B_fullfield_changes/build_02_categories.py    per-cell change profiles, 6 categories, chirp ON/OFF phase
    D_colour_rf_structure/build_03_rf_colour.py   STA polarity (white + colour noise set A), UV ON beside the OFF centre
    C_cross_recording/build_04_cross_recording.py scf / csteps ON/OFF and colour balance in every recording on the NAS
    F_white_vs_colour_prediction/build_05..08    white vs colour STAs as predictors of scf / csteps (own summary
                                                  document 03_12_2026p0_white_vs_colour_prediction.html; 05 and 07 run in
                                                  8-min chunks, re-run until they say saved)
    <subfolder>/fig_*.py                          summary figures A-F
Figures go to results/<subfolder>/ (gitignored) and the same subfolder in BOX_RESULTS; the summary document sits at
the top of both.
"""
import os
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path("/mnt/mea_nas/Laura/zebrafish_03_12_2026/Phase_00")
CACHE = Path(os.environ.get("EXPLORATION_CACHE", ROOT / "exploration_cache"))   # env override for testing
NAS_LAURA = Path("/mnt/mea_nas/Laura")
STIMULI = NAS_LAURA / "stimuli/stimuli_Nov_2026"
HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
BOX_RESULTS = Path("/home/laura/Box/SUSSEX/Experiments/Zebrafish/Figures/rf_analysis/03_12_2026p0_exploration")
FS = 20000

# stimulus indices of the repeated full-field blocks (0, 92, 230, 406 min)
SCF = [0, 7, 16, 26]
CSTEPS = [1, 8, 17, 27]
CHIRP = [2, 9, 18, 28]
BLOCK_MIN = [0, 92, 230, 406]
BLOCK_LABEL = ["0 min (start)", "92 min (after white noise)", "230 min (after colour noise)", "406 min (after chip re-seat)"]
WL = [660, 610, 560, 535, 500, 460, 420, 365]
WL_COLOUR = ["darkred", "red", "yellowgreen", "green", "darkcyan", "blue", "indigo", "#5b2c83"]
GROUPS = {"long": [660, 610], "medium": [560, 535, 500], "short": [460, 420, 365]}
CON = [100, -100, 90, -90, 80, -80, 70, -70, 60, -60, 50, -50, 40, -40, 30, -30, 20, -20, 10, -10]  # csteps contrasts
WHITE_32PX = "32px_15Hz_20mins_shuffle_x4_A_B_C_combined"
# colour noise sets A-D pooled per LED (overnight 7-8 Dec 2026), 133-230 min. Set A only (7 Dec numbers):
#   COLOUR_A = {l: f"A_32px_15Hz_20mins_shuffle_x4_colour_led_{l}_idx_12" ...}, COLOUR_NC = "noise_analysis_colour_setA_QI10"
COLOUR_A = {l: f"32px_15Hz_20mins_shuffle_x4_colour_led_{l}_A_B_C_D_combined" for l in ["610", "500", "420", "365"]}
COLOUR_NC = "noise_analysis_colour_ABCD_QI10/noise_data_v2.nc"
COLOUR_LABEL = "colour noise sets A-D pooled, 133-230 min"
EMPTY_HEADSTAGE_MIN = [(257.08, 259.0), (403.25, 405.75)]   # chip out of the headstage (re-seated) -> unit identity breaks

# style: blue/green, no pink; ON = amber, OFF = blue
INK, GREY, GRID = "#333333", "#999999", "#e3e3e3"
ON_C, OFF_C, ONOFF_C = "#f2a600", "#257de0", "#2e9e6a"
BLOCK_C = ["#9dc8f7", "#7a7a7a", "#1b64be", "#0b2f5e"]
plt.rcParams.update({"font.size": 9, "axes.edgecolor": GREY, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
                     "axes.titlesize": 10, "axes.titlelocation": "left"})


def clean(ax, left=True):
    for s in ("top", "right") + (() if left else ("left",)):
        ax.spines[s].set_visible(False)


def save(fig, name, sub):
    """Save a figure as PNG in results/<sub>/ (gitignored) and in the same subfolder of the Box Figures copy."""
    for d in (RESULTS / sub, BOX_RESULTS / sub):
        d.mkdir(parents=True, exist_ok=True)
        fig.savefig(d / f"{name}.png", dpi=110)
    print("saved", name)
