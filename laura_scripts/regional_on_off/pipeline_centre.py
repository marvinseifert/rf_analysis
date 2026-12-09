"""
RF centre from the RF pipeline database (noise_analysis_32px_white_QI10/noise_data_v2.nc, `positions`, 2 um pixels on the
padded canvas) converted to kernel_stack block coordinates (32 um blocks, fractional):
    block = (position - 200 px canvas border - 7.5) / 16       (kernel 800 x 1000 px padded to 1200 x 1400;
                                                                block k covers kernel px 16k..16k+15, centre 16k + 7.5)
Checked 9 Dec 2026 against the strongest-block positions of kernel_stack (scf_pred.pkl): agree to within ~1 block.
"""
import sys

import xarray as xr

sys.path.insert(0, "/home/laura/PycharmProjects/rf_analysis/laura_scripts/03_12_2026p0_exploration")
from config import ROOT  # noqa: E402


def pipeline_centres():
    """{cell: (y_block, x_block)} (floats) for every cell in the white RF pipeline output."""
    d = xr.open_dataset(ROOT / "noise_analysis_32px_white_QI10/noise_data_v2.nc")
    p = d.positions.isel(channel=0)
    out = {}
    for c in d.cell_index.values:
        x, y = p.sel(cell_index=c, pos_dim="x").item(), p.sel(cell_index=c, pos_dim="y").item()
        out[int(c)] = ((y - 200 - 7.5) / 16, (x - 200 - 7.5) / 16)
    return out
