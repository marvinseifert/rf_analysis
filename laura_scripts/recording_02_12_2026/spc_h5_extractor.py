"""
spc_h5_extractor.py - read Spyking-Circus results with h5py instead of the circus package (2 Dec 2026).

Why: on the Linux PC `import circus` fails (libmpi.so.40 missing), and polarspike's Extractors module
imports circus at the top. The recording is sorted on another PC, so circus is only needed here to READ
the results. This module stubs the circus imports and gives a drop-in Extractor_SPC replacement whose
get_spikes() reproduces polarspike's Extractor_SPC exactly:
  - UNMERGED alldata.result.hdf5 (load_data(params, "results") without extension),
  - cells numbered in the order h5py lists spiketimes keys (alphabetical: temp_0, temp_1, temp_10, ...),
  - centres = probe geometry of each template's electrode from alldata.clusters.hdf5 (template order,
    exactly as polarspike does it, including its quirks).
Verified against 14/08/2026 (polarspike-made alldata.parquet): identical spike times and cell indices.

parquet_path: where alldata.parquet is written (polarspike writes it next to the results; Laura wants
everything in Phase_00, so it can be given separately).
"""
import sys
import types
from pathlib import Path

import h5py
import numpy as np
import polars as pl

# --- stub the circus modules so polarspike.Extractors can be imported without MPI -------------------
for name in ["circus", "circus.shared", "circus.shared.parser", "circus.shared.files",
             "circus.shared.probes"]:
    if name not in sys.modules:
        sys.modules[name] = types.ModuleType(name)
sys.modules["circus.shared.parser"].CircusParser = None
sys.modules["circus.shared.files"].load_data = None
sys.modules["circus.shared"].probes = sys.modules["circus.shared.probes"]

from polarspike import Extractors  # noqa: E402


def read_probe_geometry(prb_file):
    ns = {}
    exec(Path(prb_file).read_text(), ns)
    return ns["channel_groups"][1]["geometry"]


class Extractor_SPC_h5(Extractors.Extractor_SPC):
    def __init__(self, result_dat_file, prb_file, parquet_path=None, stimulus_df=None):
        """result_dat_file: the sorted alldata.dat (results are alldata.result.hdf5 next to it)."""
        super().__init__(str(parquet_path if parquet_path else result_dat_file), stimulus_df)
        self.dat_file = Path(result_dat_file)
        self.prb_file = Path(prb_file)
        self.spikes = {}

    def get_spikes(self):
        stem = self.dat_file.with_suffix("")
        with h5py.File(f"{stem}.result.hdf5", "r") as f:
            keys = list(f["spiketimes"].keys())  # same order circus' load_data inserts them
            array = [np.asarray(f["spiketimes"][k][()]).ravel() for k in keys]
        nr_spikes = [len(a) for a in array]
        array_combined = np.concatenate(array)
        cell_idx = np.repeat(np.arange(0, len(keys), 1, dtype=int), nr_spikes)

        self.spikes["nr_cells"] = len(keys)
        self.spikes["cell_indices"] = np.linspace(0, len(keys), len(keys), dtype=int)

        geometry = read_probe_geometry(self.prb_file)
        with h5py.File(f"{stem}.clusters.hdf5", "r") as f:
            electrodes = np.asarray(f["electrodes"][()])
        self.spikes["centres"] = np.array([geometry[int(e)] for e in electrodes], dtype=float)

        df = pl.from_numpy(np.vstack([cell_idx, array_combined]).T, schema=["cell_index", "times"])
        df.write_parquet(str(self.file.with_suffix(".parquet")))
