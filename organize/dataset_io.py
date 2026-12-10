"""
Shared, robust NetCDF IO for the analysis pipeline.

Pipeline tasks repeatedly read ``noise_data.nc`` and write it straight back, often on
network mounts (``/mnt/nas_b/...``) where HDF5 file locking and slow handle release cause
intermittent failures. To make this robust:

* HDF5 file locking is disabled (also set ``HDF5_USE_FILE_LOCKING=FALSE`` in the shell for
  a hard guarantee, since the library reads it at import time).
* Writes are **atomic**: the dataset is written to a temp file in the same directory and
  then ``os.replace``-d onto the target, so a reader never sees a half-written file and an
  interrupted write cannot corrupt the existing one.
* Reads are eager (``load_dataset``), so no lazy file handle lingers in xarray's cache.
* Both reads and writes retry a few times on transient OS/HDF errors.
"""

from __future__ import annotations

import os

# Must be set before the HDF5 library is imported by the netCDF4 backend.
os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

import time
import uuid
from pathlib import Path

import numpy as np
import xarray as xr

# Encoding keys inherited from an already-written file that conflict with re-compressing:
# ``contiguous`` is incompatible with ``zlib`` (compression needs chunked storage) and a
# stale ``chunksizes`` may not match a variable's new shape. Some HDF5 builds (notably
# Windows wheels) reject these conflicts outright, so we always drop them before writing.
_STALE_ENCODING_KEYS = (
    "contiguous",
    "chunksizes",
    "zlib",
    "complevel",
    "original_shape",
)

# Transient errors seen on network mounts; retried with backoff.
_TRANSIENT_ERRORS = (OSError, RuntimeError)


def _with_retries(operation, retries: int, retry_delay: float):
    last_error = None
    for attempt in range(retries):
        try:
            return operation()
        except _TRANSIENT_ERRORS as error:
            last_error = error
            time.sleep(retry_delay * (attempt + 1))
    raise last_error


def _clear_stale_encoding(variable: xr.Variable) -> None:
    for key in _STALE_ENCODING_KEYS:
        variable.encoding.pop(key, None)


def _build_encoding(data: xr.Dataset | xr.DataArray, complevel: int):
    """Deflate numeric variables only; leave vlen string/object variables uncompressed."""
    if isinstance(data, xr.DataArray):
        if data.name is not None and np.issubdtype(data.dtype, np.number):
            return {data.name: {"zlib": True, "complevel": complevel}}
        return None
    return {
        name: {"zlib": True, "complevel": complevel}
        for name, var in data.data_vars.items()
        if np.issubdtype(var.dtype, np.number)
    }


def save_dataset_netcdf(
    data: xr.Dataset | xr.DataArray,
    path,
    complevel: int = 4,
    retries: int = 4,
    retry_delay: float = 0.5,
) -> None:
    """
    Write a Dataset or DataArray to NetCDF atomically and portably.

    Stale inherited ``encoding`` is dropped and only numeric variables are compressed (see
    module docstring). The write goes to a temp file in the same directory and is then
    atomically ``os.replace``-d onto ``path``; transient OS/HDF errors are retried.

    A ``DataArray`` is written as-is (not converted to a Dataset) so files such as
    ``quality.nc`` round-trip through ``load_dataarray_netcdf`` / ``xr.load_dataarray``.
    """
    path = Path(path)

    if isinstance(data, xr.DataArray):
        _clear_stale_encoding(data.variable)
        for coord in data.coords.values():
            _clear_stale_encoding(coord.variable)
    else:
        for variable in data.variables.values():
            _clear_stale_encoding(variable)
    encoding = _build_encoding(data, complevel)

    def _write():
        tmp_path = path.parent / f".{path.name}.{uuid.uuid4().hex}.tmp"
        try:
            data.to_netcdf(tmp_path, engine="netcdf4", encoding=encoding)
            os.replace(tmp_path, path)
        except BaseException:
            # Never leave a partial temp file behind.
            try:
                tmp_path.unlink()
            except FileNotFoundError:
                pass
            raise

    _with_retries(_write, retries, retry_delay)


def load_dataset_netcdf(path, retries: int = 4, retry_delay: float = 0.5) -> xr.Dataset:
    """Eagerly load a Dataset (closes the file handle), retrying on transient errors."""
    return _with_retries(lambda: xr.load_dataset(path), retries, retry_delay)


def load_dataarray_netcdf(
    path, retries: int = 4, retry_delay: float = 0.5
) -> xr.DataArray:
    """Eagerly load a DataArray (closes the file handle), retrying on transient errors."""
    return _with_retries(lambda: xr.load_dataarray(path), retries, retry_delay)