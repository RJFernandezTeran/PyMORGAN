"""Loading stage of the 1-D pipeline: readers and their registry.

A *loader* maps a file path to the seven fields consumed by
:class:`pymorgan.oneD.Dataset1D`::

    Zavg_R, delays, probe, Units, Nscans, Zss_R, Zstdv

==========  ===========================================================
Field       Meaning / shape
==========  ===========================================================
Zavg_R      Averaged signal, ``[Ndelays x Npixels x Ndetectors]``
delays      Delay axis, ``[Ndelays]``
probe       Spectral (probe) axis, ``[Npixels]``
Units       Unit dictionary (see ``helpers.units2dic``)
Nscans      Number of scans, or ``numpy.nan`` if unavailable
Zss_R       Single-scan signal, ``[Ndelays x Npixels x Ndetectors x Nscans]``
Zstdv       Standard deviation of the signal, ``[Ndelays x Npixels]``
==========  ===========================================================

New instrument formats are added by decorating a reader with
:func:`register_loader`.
"""

from __future__ import annotations

import re
import warnings
from collections.abc import Callable, Sequence
from os import PathLike
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from pymorgan import helpers as hlp

from ..log import get_logger

logger = get_logger(__name__)

LoaderResult = tuple[Any, Any, Any, dict, Any, Any, Any]
Loader = Callable[[str], LoaderResult]

_LOADERS: dict[str, Loader] = {}
_LOADER_ALIASES: dict[str, str] = {"ufs": "Helios_UFS"}


def register_loader(*names: str) -> Callable[[Loader], Loader]:
    """Register ``fn`` under one or more data-type names."""

    def decorator(fn: Loader) -> Loader:
        for name in names:
            _LOADERS[name] = fn
        return fn

    return decorator


def get_loader(name: str) -> Loader:
    """Return the loader registered for ``name`` or raise ``KeyError``."""
    if name in _LOADERS:
        return _LOADERS[name]
    alias = _LOADER_ALIASES.get(str(name).strip().lower())
    if alias and alias in _LOADERS:
        return _LOADERS[alias]
    raise KeyError(
        f"No 1-D loader registered for {name!r}. Available: {available_loaders()}"
    )


def available_loaders() -> list[str]:
    """Return the sorted list of registered data-type names."""
    return sorted(_LOADERS)


# --------------------------------------------------------------------------- #
#                    Browser registry: globs / dir detectors                  #
# --------------------------------------------------------------------------- #
# A 1-D data type is either *file-based* (a dataset is a single file, found by a
# glob) or *directory-based* (a dataset is a folder whose name matches a marker
# file inside it). The GUI dataset browser consults this registry to decide
# whether a sub-folder is a loadable dataset (shown as ``<name>``) or a plain
# navigable folder (shown as ``[name]``).
_DATATYPE_GLOBS: dict[str, str] = {"PDAT": "*.pdat"}
_DATASET_DETECTORS: dict[str, Callable[[Path], bool]] = {}
_DATASET_DESCRIBERS: dict[str, Callable[[Path], dict]] = {}
_DATASET_FILE_FILTERS: dict[str, Callable[[Path], bool]] = {}


def register_dataset_glob(name: str, pattern: str) -> None:
    """Declare ``name`` as a file-based format whose datasets match ``pattern``."""
    _DATATYPE_GLOBS[name] = pattern


def register_dataset_detector(
    *names: str,
) -> Callable[[Callable[[Path], bool]], Callable[[Path], bool]]:
    """Register a ``folder -> bool`` predicate marking a directory-based dataset."""

    def decorator(fn: Callable[[Path], bool]) -> Callable[[Path], bool]:
        for name in names:
            _DATASET_DETECTORS[name] = fn
        return fn

    return decorator


def register_dataset_describer(
    *names: str,
) -> Callable[[Callable[[Path], dict]], Callable[[Path], dict]]:
    """Register a ``folder -> dict`` describing per-dataset selection options.

    The dict is advisory metadata the GUI uses to configure selectors (e.g.
    ``{"n_spectra": int, "n_slowmod": int}``). Returns ``None`` when no
    describer is registered for the data type.
    """

    def decorator(fn: Callable[[Path], dict]) -> Callable[[Path], dict]:
        for name in names:
            _DATASET_DESCRIBERS[name] = fn
        return fn

    return decorator


def register_dataset_file_filter(
    *names: str,
) -> Callable[[Callable[[Path], bool]], Callable[[Path], bool]]:
    """Register a ``file_path -> bool`` predicate filtering dataset browser files."""

    def decorator(fn: Callable[[Path], bool]) -> Callable[[Path], bool]:
        for name in names:
            _DATASET_FILE_FILTERS[name] = fn
        return fn

    return decorator


def is_dataset_file_status(name: str, file_path: str | PathLike) -> tuple[bool, bool]:
    """Whether ``file_path`` is a candidate/valid dataset file for type ``name``.

    Returns ``(is_candidate, is_valid)``.
    """
    fn = _DATASET_FILE_FILTERS.get(name)
    if fn is None:
        return True, True
    try:
        res = fn(Path(file_path))
        if isinstance(res, tuple):
            return bool(res[0]), bool(res[1])
        if res:
            return True, True
        return False, False
    except OSError:
        return False, False


def is_dataset_file(name: str, file_path: str | PathLike) -> bool:
    """Whether ``file_path`` is an averaged dataset file for type ``name``."""
    _, valid = is_dataset_file_status(name, file_path)
    return valid


def dataset_glob(name: str) -> str | None:
    """Return the file glob for a file-based format, or ``None``."""
    return _DATATYPE_GLOBS.get(name)


def is_directory_format(name: str) -> bool:
    """Whether ``name`` stores each dataset as a directory (has a detector)."""
    return name in _DATASET_DETECTORS


def is_dataset_dir_status(name: str, folder: str | PathLike) -> tuple[bool, bool]:
    """Whether ``folder`` is a candidate/valid dataset of type ``name``.

    Returns ``(is_candidate, is_valid)``.
    """
    fn = _DATASET_DETECTORS.get(name)
    if not fn:
        return False, False
    try:
        res = fn(Path(folder))
        if isinstance(res, tuple):
            return bool(res[0]), bool(res[1])
        elif res:
            return True, True
        else:
            return False, False
    except OSError:
        return False, False


def is_dataset_dir(name: str, folder: str | PathLike) -> bool:
    """Whether ``folder`` is a loadable dataset of type ``name``."""
    _, valid = is_dataset_dir_status(name, folder)
    return valid


def describe_dataset(name: str, folder: str | PathLike) -> dict | None:
    """Return per-dataset selection metadata, or ``None`` if unavailable."""
    fn = _DATASET_DESCRIBERS.get(name)
    if fn is None:
        return None
    try:
        return fn(Path(folder))
    except (OSError, ValueError):
        return None


# --------------------------------------------------------------------------- #
#                                  Readers                                     #
# --------------------------------------------------------------------------- #
def _decode_text_file(path: Path) -> str:
    """Decode a text data file, stripping UTF-8/UTF-16 BOMs and falling back to Latin-1."""
    raw = path.read_bytes()
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        return raw.decode("utf-16")
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return raw.decode("latin-1")


def _split_pdat_row(line: str, sep_hint: str | None = None) -> list[str]:
    """Split a PDAT row on comma/semicolon/tab or whitespace and trim empty trailing fields."""
    stripped = line.strip()
    if not stripped:
        return []
    if sep_hint is not None:
        fields = [tok.strip().strip("\"'") for tok in stripped.split(sep_hint)]
    elif "," in stripped:
        fields = [tok.strip().strip("\"'") for tok in stripped.split(",")]
    elif ";" in stripped:
        fields = [tok.strip().strip("\"'") for tok in stripped.split(";")]
    elif "\t" in stripped:
        fields = [tok.strip().strip("\"'") for tok in stripped.split("\t")]
    else:
        fields = [tok.strip("\"'") for tok in stripped.split()]
    while fields and fields[-1] == "":
        fields.pop()
    return fields


def _is_unit_header(header_line: str) -> tuple[str, str, str | None] | None:
    """Return ``(time_unit, probe_unit, signal_unit)`` for a 2- or 3-unit PDAT header."""
    cleaned = header_line.strip().rstrip(",;\t ").strip("\"'").strip()
    if "*" not in cleaned:
        return None
    parts = [tok.strip().strip("\"'").strip() for tok in cleaned.split("*")]
    if len(parts) not in (2, 3) or not all(parts):
        return None
    u_t = parts[0]
    u_l = parts[1]
    u_z = parts[2] if len(parts) == 3 else None
    try:
        float(u_t)
        return None  # numeric expression rather than a unit string
    except ValueError:
        return u_t, u_l, u_z


def _parse_pdat_content(
    text: str,
    *,
    require_unit_header: bool,
    source: str,
) -> tuple[tuple[str, str, str | None] | None, np.ndarray]:
    """Parse PDAT/PDATN text into optional ``(unitsT, unitsL, unitsZ)`` and a 2-D float array."""
    cleaned = text.replace("\ufeff", "").replace("\u200b", "").replace("\u200c", "").replace("\u200d", "")
    lines = [ln for ln in cleaned.splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
    if not lines:
        raise ValueError(f"Empty PDAT file: {source}")

    unit_tuple = _is_unit_header(lines[0])
    if unit_tuple is not None:
        data_lines = lines[1:]
    elif require_unit_header:
        raise ValueError(
            f"Invalid PDAT unit header in {source!r}: expected '<time_unit>*<probe_unit>' "
            f"or '<time_unit>*<probe_unit>*<signal_unit>', got {lines[0]!r}"
        )
    else:
        data_lines = lines

    if len(data_lines) < 2:
        raise ValueError(f"PDAT file {source!r} must contain at least a probe row and one delay row")

    sample = "\n".join(data_lines[: min(5, len(data_lines))])
    if "," in sample:
        sep_hint: str | None = ","
    elif ";" in sample:
        sep_hint = ";"
    elif "\t" in sample:
        sep_hint = "\t"
    else:
        sep_hint = None

    rows: list[list[float]] = []
    expected_cols: int | None = None
    for row_idx, ln in enumerate(data_lines, start=1):
        tokens = _split_pdat_row(ln, sep_hint=sep_hint)
        if not tokens:
            continue
        try:
            vals = [float(tok) for tok in tokens]
        except ValueError as exc:
            raise ValueError(f"Non-numeric entry in {source!r} at data row {row_idx}: {exc}") from exc
        if expected_cols is None:
            expected_cols = len(vals)
            if expected_cols < 2:
                raise ValueError(f"PDAT file {source!r} must have at least 2 columns (got {expected_cols})")
        elif len(vals) != expected_cols:
            raise ValueError(
                f"Ragged row in {source!r} at data row {row_idx}: expected {expected_cols} columns, got {len(vals)}"
            )
        rows.append(vals)

    if len(rows) < 2:
        raise ValueError(f"PDAT file {source!r} must contain at least a probe row and one delay row")

    return unit_tuple, np.asarray(rows, dtype=float)


@register_loader("PDAT")
def read_PDAT(datafilename: str) -> LoaderResult:
    """Read a PyMORGAN ``.pdat`` file.

    The first line holds two or three axis units separated by ``*``
    (``<time>*<probe>`` or ``<time>*<probe>*<signal>``); the first data row is
    the probe axis (leading 0), and every later row is a delay followed by the
    signal at each probe coordinate.
    """
    src_path = Path(datafilename)
    unit_tuple, data = _parse_pdat_content(
        _decode_text_file(src_path),
        require_unit_header=True,
        source=str(src_path),
    )
    assert unit_tuple is not None
    unitsT, unitsL, unitsZ_hdr = unit_tuple
    unitsZ = unitsZ_hdr if unitsZ_hdr is not None else "x1E3"

    delays = data[1:, 0]
    probe = data[0, 1:]
    Zavg_R = data[1:, 1:]  # already in mOD, no rescaling

    # Generalise to multiple detectors: [Ndelays x Npixels x Ndetectors].
    Zavg_R = Zavg_R[..., np.newaxis]

    # PDATs hold averaged data only, so there is no single-scan information.
    Nscans = np.nan
    Zss_R = np.nan * np.zeros_like(Zavg_R[..., np.newaxis])

    # Optional sibling ".pdatn" holding the per-point standard deviations in the
    # identical PDAT layout (with or without a unit header line). When present
    # it supplies the noise; otherwise the standard deviation is unknown.
    nfile = src_path.with_suffix(".pdatn")
    if nfile.exists():
        _, ndata = _parse_pdat_content(
            _decode_text_file(nfile),
            require_unit_header=False,
            source=str(nfile),
        )
        expected_shape = (delays.size, probe.size)
        got_shape = ndata[1:, 1:].shape
        if got_shape != expected_shape:
            raise ValueError(
                f"Noise file {nfile.name!r} has data shape {got_shape}, expected {expected_shape}"
            )
        Zstdv = ndata[1:, 1:][..., np.newaxis]
    else:
        Zstdv = np.zeros_like(Zavg_R)

    Units = hlp.units2dic(unitsL, unitsT, unitsZ)
    Units["cal_source"] = "Dataset probe axis (PDAT header)"
    return Zavg_R, delays, probe, Units, Nscans, Zss_R, Zstdv


def write_pdat(
    path: str | PathLike,
    delays: np.ndarray,
    probe: np.ndarray,
    z_data: np.ndarray,
    *,
    time_unit: str = "ps",
    probe_unit: str = "cm^{-1}",
    signal_unit: str | None = None,
    noise: np.ndarray | None = None,
) -> Path:
    """Write a 1-D transient spectroscopy slice to a PyMORGAN ``.pdat`` (and optional ``.pdatn``) file.

    Parameters
    ----------
    path : str or Path
        Target file path (.pdat extension added if omitted).
    delays : ndarray, shape [Ndelays]
        Delay axis values.
    probe : ndarray, shape [Npixels]
        Probe spectral axis values.
    z_data : ndarray, shape [Ndelays x Npixels]
        Signal data matrix.
    time_unit : str, default "ps"
        Delay timescale unit string (e.g. "ps", "ns", "fs", "s").
    probe_unit : str, default "cm^{-1}"
        Probe spectral unit string (e.g. "cm^{-1}", "nm", "eV", "eV_bind_O1s").
    signal_unit : str, optional
        Optional 3rd signal unit token (e.g. "deltaI") appended as ``*<signal_unit>``.
    noise : ndarray, optional
        Standard deviation / noise matrix [Ndelays x Npixels]. If supplied, writes a sibling ``.pdatn`` file.

    Returns
    -------
    Path
        The written .pdat file path.
    """
    target = Path(path)
    if target.suffix.lower() != ".pdat":
        target = target.with_suffix(".pdat")
    target.parent.mkdir(parents=True, exist_ok=True)

    delays_arr = np.asarray(delays, dtype=float).ravel()
    probe_arr = np.asarray(probe, dtype=float).ravel()
    z_mat = np.asarray(z_data, dtype=float)
    if z_mat.ndim == 3 and z_mat.shape[2] == 1:
        z_mat = z_mat[:, :, 0]

    header_line = f"{time_unit}*{probe_unit}*{signal_unit}" if signal_unit else f"{time_unit}*{probe_unit}"
    table = np.empty((z_mat.shape[0] + 1, z_mat.shape[1] + 1), dtype=float)
    table[0, 0] = 0.0
    table[0, 1:] = probe_arr
    table[1:, 0] = delays_arr
    table[1:, 1:] = z_mat

    with open(target, "w", newline="") as f:
        f.write(f"{header_line}\n")
        np.savetxt(f, table, delimiter=",", fmt="%.18g")

    if noise is not None:
        noise_mat = np.asarray(noise, dtype=float)
        if noise_mat.ndim == 3 and noise_mat.shape[2] == 1:
            noise_mat = noise_mat[:, :, 0]
        n_table = np.empty((noise_mat.shape[0] + 1, noise_mat.shape[1] + 1), dtype=float)
        n_table[0, 0] = 0.0
        n_table[0, 1:] = probe_arr
        n_table[1:, 0] = delays_arr
        n_table[1:, 1:] = noise_mat

        pdatn_path = target.with_suffix(".pdatn")
        with open(pdatn_path, "w", newline="") as f:
            f.write(f"{header_line}\n")
            np.savetxt(f, n_table, delimiter=",", fmt="%.18g")

    return target


def export_pdat(
    dataset,
    path: str | PathLike,
    *,
    detector: int | None = None,
    use_corrected: bool = True,
    write_noise: bool = True,
) -> list[Path]:
    """Export a :class:`pymorgan.oneD.Dataset1D` to ``.pdat`` (and optional ``.pdatn``) files.

    If the dataset has multiple detectors and ``detector`` is None, exports one
    ``.pdat`` per detector with a ``_DET{i}`` filename suffix.

    Returns the list of exported Paths.
    """
    base_pdat_path = Path(path)
    if base_pdat_path.suffix.lower() != ".pdat":
        base_pdat_path = base_pdat_path.with_suffix(".pdat")

    delays = np.asarray(dataset.delays, dtype=float)
    noise_arr = dataset.noise_array() if write_noise else None

    l_tok = str(dataset.units.get("L", "")).strip()
    lbl = dataset.units.get("unitsL_lbl", "")
    if l_tok.lower().startswith(("ev_bind", "ev_kin")):
        probe_unit = l_tok
    elif lbl == "Wavenumber":
        probe_unit = "in^{-1}" if l_tok == "in-1" else "cm^{-1}"
    elif lbl == "Wavelength":
        probe_unit = "nm"
    elif lbl == "Energy":
        probe_unit = "eV"
    elif lbl == "Frequency":
        probe_unit = "THz"
    else:
        probe_unit = dataset.units.get("unitsL_ltx", "nm").replace("$", "")

    t_tok = dataset.units.get("T") or dataset.units.get("unitsT_ltx", "ps")
    time_unit = "us" if t_tok in ("us", r"$\mu$s") else str(t_tok).replace("$", "")

    z_tok = str(dataset.units.get("Z") or dataset.units.get("unitsZ") or "").strip()
    signal_unit = z_tok if z_tok not in ("", "x1E3", "mOD") else None

    z_all = np.asarray(dataset.Z if use_corrected else dataset.Zavg_R, dtype=float)
    n_det = dataset.n_detectors

    if detector is not None:
        det_indices = [int(detector)]
    else:
        det_indices = list(range(n_det))

    exported: list[Path] = []
    for d in det_indices:
        det_num = d + 1
        if n_det > 1 and detector is None:
            base_stem = base_pdat_path.stem
            if re.search(r"_DET\d+", base_stem, flags=re.IGNORECASE):
                target_stem = re.sub(r"_DET\d+", f"_DET{det_num}", base_stem, flags=re.IGNORECASE)
            else:
                target_stem = f"{base_stem}_DET{det_num}"
            pdat_path = base_pdat_path.with_name(target_stem + ".pdat")
        else:
            pdat_path = base_pdat_path

        probe_d = np.asarray(dataset._detector_probe(d), dtype=float)
        z_d = z_all[:, :, d] if z_all.ndim == 3 else z_all

        noise_d = None
        if noise_arr is not None:
            n_arr = np.asarray(noise_arr, dtype=float)
            noise_d = n_arr[:, :, d] if n_arr.ndim == 3 else n_arr

        written = write_pdat(
            pdat_path,
            delays,
            probe_d,
            z_d,
            time_unit=time_unit,
            probe_unit=probe_unit,
            signal_unit=signal_unit,
            noise=noise_d,
        )
        exported.append(written)

    return exported


def _json_safe_value(val: Any) -> tuple[bool, Any]:
    """Recursively convert JSON-safe values and drop non-serializable arrays."""
    from ..hdf5_meta import json_safe_value

    return json_safe_value(val)


def _json_safe_units(mapping: dict[str, Any]) -> dict[str, Any]:
    """Filter a units dictionary so nested dicts containing ndarrays never break json.dumps."""
    from ..hdf5_meta import json_safe_units

    return json_safe_units(mapping)


def save_1D_hdf5(dataset, path: str | PathLike) -> Path:
    """Save a :class:`pymorgan.oneD.Dataset1D` instance to a FAIR/NeXus HDF5 archive."""
    import json

    from ..hdf5_meta import (
        create_compressed_dataset,
        json_safe_units,
        serialize_chirp_fit,
        write_fair_root_attrs,
    )

    target = Path(path)
    if target.suffix.lower() not in (".h5", ".hdf5"):
        target = target.with_suffix(".h5")
    target.parent.mkdir(parents=True, exist_ok=True)

    units_dict = dataset.units if isinstance(dataset.units, dict) else {}
    t_unit = str(units_dict.get("unitsT_ltx", "ps")).replace("$", "")
    l_unit = str(units_dict.get("unitsL_ltx", "cm-1")).replace("$", "")
    l_lbl = str(units_dict.get("unitsL_lbl", "Probe"))
    z_unit = str(units_dict.get("unitsZ_ltx", "mOD")).replace("$", "")

    with h5py.File(target, "w") as f:
        write_fair_root_attrs(
            f,
            pymorgan_format="1D",
            source=getattr(dataset, "source", None),
            original_data_type=getattr(dataset, "data_type", None),
            units=units_dict,
            dataset=dataset,
            format_version="2.0",
        )

        create_compressed_dataset(
            f,
            "delays",
            np.asarray(dataset.delays, dtype=float),
            units=t_unit,
            long_name=str(units_dict.get("unitsT_lbl", "Delay")),
        )
        create_compressed_dataset(
            f,
            "probe",
            np.asarray(dataset.probe, dtype=float),
            units=l_unit,
            long_name=l_lbl,
        )
        if dataset.Zavg_R is not None:
            create_compressed_dataset(
                f,
                "Zavg_R",
                np.asarray(dataset.Zavg_R, dtype=float),
                units=z_unit,
                long_name="Raw averaged signal",
            )
        if dataset.Zavg_C is not None:
            create_compressed_dataset(
                f,
                "Zavg_C",
                np.asarray(dataset.Zavg_C, dtype=float),
                units=z_unit,
                long_name="Background-corrected averaged signal",
            )
        if dataset.Zss_R is not None:
            create_compressed_dataset(
                f,
                "Zss_R",
                np.asarray(dataset.Zss_R, dtype=float),
                units=z_unit,
                long_name="Raw single-scan signal",
            )
        if dataset.Zss_C is not None:
            create_compressed_dataset(
                f,
                "Zss_C",
                np.asarray(dataset.Zss_C, dtype=float),
                units=z_unit,
                long_name="Background-corrected single-scan signal",
            )
        if dataset.Zstdv is not None:
            create_compressed_dataset(
                f,
                "Zstdv",
                np.asarray(dataset.Zstdv, dtype=float),
                units=z_unit,
                long_name="Signal standard deviation",
            )
        if dataset.bkg_avg is not None:
            create_compressed_dataset(
                f,
                "bkg_avg",
                np.asarray(dataset.bkg_avg, dtype=float),
                units=z_unit,
                long_name="Subtracted averaged background spectrum",
            )
        if dataset.bkg_ss is not None:
            create_compressed_dataset(
                f,
                "bkg_ss",
                np.asarray(dataset.bkg_ss, dtype=float),
                units=z_unit,
                long_name="Subtracted single-scan background spectra",
            )
        counts = getattr(dataset, "counts", None)
        if counts is not None:
            create_compressed_dataset(
                f,
                "counts",
                np.asarray(counts, dtype=float),
                units="counts",
                long_name="Detector probe counts / intensity",
            )

        f.attrs["nscans"] = float(dataset.nscans) if np.isfinite(dataset.nscans) else -1.0
        f.attrs["data_type"] = str(dataset.data_type or "PDAT")

        units_serializable = json_safe_units(units_dict, drop_keys={"counts"})
        f.attrs["units_json"] = json.dumps(units_serializable)
        if getattr(dataset, "mask_ranges", None):
            f.attrs["mask_ranges_json"] = json.dumps(
                [[float(a), float(b)] for a, b in dataset.mask_ranges]
            )
        if getattr(dataset, "scan_ids", None):
            f.attrs["scan_ids_json"] = json.dumps(list(dataset.scan_ids))
        chirp_json = serialize_chirp_fit(getattr(dataset, "chirp_fit", None))
        if chirp_json is not None:
            f.attrs["chirp_fit_json"] = chirp_json
        scatter_params = getattr(dataset, "_scatter_removal_params", None)
        if scatter_params is not None:
            from ..hdf5_meta import json_safe_value

            ok_sc, clean_sc = json_safe_value(scatter_params)
            if ok_sc:
                f.attrs["scatter_params_json"] = json.dumps(clean_sc)

    return target


@register_loader("HDF5")
def read_1D_hdf5(path: str | PathLike) -> LoaderResult:
    """Read a Dataset1D from an HDF5 file written by save_1D_hdf5."""
    import json

    p = Path(path)
    with h5py.File(p, "r") as f:
        if f.attrs.get("pymorgan_format") == "2D" or ("pump" in f and "Z_R" in f and "delays" in f):
            raise ValueError(
                f"File {p.name} is a 2D PyMORGAN HDF5 archive; use load_2D / load_2D_hdf5."
            )
        # Auto-delegate if this is a PyMESS acquisition file opened via HDF5 loader
        if "delays" not in f and "data" in f and (
            "data/delays_fs" in f or classify_pymess_h5(p) in ("pump_probe", "shaper_t2_scan")
        ):
            return read_PyMESS_PP(str(p))

        delays = np.asarray(f["delays"][:], dtype=float)
        probe = np.asarray(f["probe"][:], dtype=float)
        Zavg_R = np.asarray(f["Zavg_R"][:], dtype=float) if "Zavg_R" in f else None

        Zss_R = np.asarray(f["Zss_R"][:], dtype=float) if "Zss_R" in f else None
        Zstdv = np.asarray(f["Zstdv"][:], dtype=float) if "Zstdv" in f else np.zeros_like(Zavg_R)
        counts = np.asarray(f["counts"][:], dtype=float) if "counts" in f else None

        nscans_attr = f.attrs.get("nscans", -1.0)
        nscans = float(nscans_attr) if nscans_attr > 0 else np.nan

        units_json = f.attrs.get("units_json", "{}")
        try:
            Units = json.loads(units_json)
        except Exception:
            Units = hlp.units2dic("cm^{-1}", "ps", "x1E3")
        orig_dt = f.attrs.get("original_data_type")
        if orig_dt and "original_data_type" not in Units:
            Units["original_data_type"] = str(orig_dt)

        scan_ids = None
        if "scan_ids_json" in f.attrs:
            try:
                scan_ids = json.loads(f.attrs["scan_ids_json"])
            except Exception:
                pass

    return Zavg_R, delays, probe, Units, nscans, Zss_R, Zstdv, scan_ids, counts


def load_1D_hdf5(path: str | PathLike):
    """Load an HDF5 archive into a fully restored :class:`pymorgan.oneD.Dataset1D`."""
    import json

    from ..hdf5_meta import deserialize_chirp_fit, restore_dataset_history
    from .dataset import Dataset1D

    p = Path(path)
    with h5py.File(p, "r") as f:
        if f.attrs.get("pymorgan_format") == "2D" or ("pump" in f and "Z_R" in f and "delays" in f):
            raise ValueError(
                f"File {p.name} is a 2D PyMORGAN HDF5 archive; use load_2D_hdf5."
            )
        delays = np.asarray(f["delays"][:], dtype=float)
        probe = np.asarray(f["probe"][:], dtype=float)
        Zavg_R = np.asarray(f["Zavg_R"][:], dtype=float) if "Zavg_R" in f else None
        Zavg_C = np.asarray(f["Zavg_C"][:], dtype=float) if "Zavg_C" in f else None
        Zss_R = np.asarray(f["Zss_R"][:], dtype=float) if "Zss_R" in f else None
        Zss_C = np.asarray(f["Zss_C"][:], dtype=float) if "Zss_C" in f else None
        Zstdv = np.asarray(f["Zstdv"][:], dtype=float) if "Zstdv" in f else None
        bkg_avg = np.asarray(f["bkg_avg"][:], dtype=float) if "bkg_avg" in f else None
        bkg_ss = np.asarray(f["bkg_ss"][:], dtype=float) if "bkg_ss" in f else None
        counts = np.asarray(f["counts"][:], dtype=float) if "counts" in f else None

        nscans_attr = f.attrs.get("nscans", -1.0)
        nscans = float(nscans_attr) if nscans_attr > 0 else np.nan
        data_type = str(f.attrs.get("data_type", "HDF5"))
        source = str(f.attrs.get("source", str(p)))

        units_json = f.attrs.get("units_json", "{}")
        try:
            units = json.loads(units_json)
        except Exception:
            units = hlp.units2dic("cm^{-1}", "ps", "x1E3")
        orig_dt = f.attrs.get("original_data_type")
        if orig_dt and "original_data_type" not in units:
            units["original_data_type"] = str(orig_dt)

        scan_ids = None
        if "scan_ids_json" in f.attrs:
            try:
                scan_ids = json.loads(f.attrs["scan_ids_json"])
            except Exception:
                pass

        mask_ranges = None
        if "mask_ranges_json" in f.attrs:
            try:
                mask_ranges = [tuple(r) for r in json.loads(f.attrs["mask_ranges_json"])]
            except Exception:
                pass

        chirp_fit = None
        if "chirp_fit_json" in f.attrs:
            try:
                chirp_fit = deserialize_chirp_fit(f.attrs["chirp_fit_json"])
            except Exception:
                pass

        scatter_params = None
        if "scatter_params_json" in f.attrs:
            try:
                scatter_params = json.loads(f.attrs["scatter_params_json"])
            except Exception:
                pass

        ds = Dataset1D(
            Zavg_R,
            delays,
            probe,
            units,
            nscans=nscans,
            Zss_R=Zss_R,
            Zstdv=Zstdv,
            source=source,
            data_type=data_type,
            scan_ids=scan_ids,
            counts=counts,
        )
        ds.Zavg_C = Zavg_C
        ds.Zss_C = Zss_C
        ds.bkg_avg = bkg_avg
        ds.bkg_ss = bkg_ss
        ds.mask_ranges = mask_ranges
        ds.chirp_fit = chirp_fit
        ds._scatter_removal_params = scatter_params
        restore_dataset_history(f, ds)
    return ds


register_dataset_glob("HDF5", "*.h5")


def _pymorgan_hdf5_is_file(p: Path) -> bool:
    if not p.is_file() or p.suffix.lower() not in {".h5", ".hdf5"}:
        return False
    try:
        if not h5py.is_hdf5(p):
            return False
        with h5py.File(p, "r") as f:
            if f.attrs.get("pymorgan_format") == "2D":
                return False
            if "delays" in f and "probe" in f and "Zavg_R" in f:
                return True
            if "pump" in f and "Z_R" in f:
                return False
    except Exception:
        return False
    return classify_pymess_h5(p) in ("pump_probe", "shaper_t2_scan")


register_dataset_file_filter("HDF5")(_pymorgan_hdf5_is_file)





def _stub_loader(name: str) -> Loader:
    """Build a placeholder loader that fails loudly until implemented."""

    def loader(path: str) -> LoaderResult:
        raise NotImplementedError(
            f"The {name!r} 1-D loader is not implemented yet (requested file: {path}). "
            f"Implement it here and register it via @register_loader({name!r})."
        )

    loader.__name__ = f"load_{name}"
    return loader


# --------------------------------------------------------------------------- #
#                             UniGE nsTA reader                                #
# --------------------------------------------------------------------------- #
register_dataset_glob("UniGE_nsTA", "*.dat")


@register_dataset_file_filter("UniGE_nsTA")
def _unige_nsta_is_file(path: Path) -> bool:
    """Whether path is a UniGE nsTA transient dataset file.

    Checks if the file starts with header comments (%) and contains nsTA metadata
    (e.g. "ps-ta" or "Delay, pixel, TA signal"). Excludes probe-only calibration
    files (e.g. HOLMIUM.dat, WL.dat).
    """
    if path.suffix.lower() != ".dat":
        return False
    try:
        with open(path, encoding="utf-8", errors="ignore") as f:
            header_sample = f.read(2048).lower()
        if not header_sample.startswith("%"):
            return False
        # Exclude probe-only / calibration files (% pixel signal...)
        if "pixel\tsignal\trms signal" in header_sample or "pixel  signal" in header_sample:
            return False
        if "reference" in header_sample and "delay" not in header_sample:
            return False
        return (
            ("ps-ta" in header_sample)
            or ("delay, pixel, ta signal" in header_sample)
            or ("fifo-stresing-ccd" in header_sample)
            or ("dl-mach-xo-delay" in header_sample)
        )
    except Exception:
        return False


@register_loader("UniGE_nsTA")
def read_UniGE_nsTA(datafilename: str) -> LoaderResult:
    """Read a UniGE nanosecond Transient Absorption (.dat) file.

    Header lines start with '%' and contain metadata.
    Data rows contain:
    - Column 0: delay value (seconds, converted to ns)
    - Column 1: pixel index (0 to Npixels-1)
    - Column 2: TA signal
    - Column 3: rms
    - Column 4: error (noise)
    - Column 5: n samples / accumulation counts

    Returns
    -------
    Zavg_R, delays, probe, Units, Nscans, Zss_R, Zstdv, scan_ids, counts
    """
    from collections import Counter

    import scipy.io as sio

    path = Path(datafilename)
    if not path.is_file():
        raise FileNotFoundError(f"UniGE nsTA file not found: {datafilename}")

    import pandas as pd

    try:
        df = pd.read_csv(path, comment="%", sep=r"\s+", header=None, engine="c")
        if df.empty or df.shape[1] < 6:
            raise ValueError(f"Insufficient columns or empty data in UniGE nsTA file: {datafilename}")
        alldata = df.to_numpy(dtype=float)
    except Exception:
        with open(path, encoding="utf-8", errors="ignore") as f:
            text = f.read().replace("\x00", "")

        lines = text.splitlines()
        data_lines = [l for l in lines if not l.startswith("%") and l.strip()]
        if not data_lines:
            raise ValueError(f"No data rows found in UniGE nsTA file: {datafilename}") from None

        parsed_rows = [[float(x) for x in l.split()] for l in data_lines]
        col_counts = Counter(len(r) for r in parsed_rows)
        expected_cols = col_counts.most_common(1)[0][0]

        valid_rows = [r for r in parsed_rows if len(r) == expected_cols]
        if not valid_rows or expected_cols < 6:
            raise ValueError(
                f"Could not parse valid data rows from UniGE nsTA file: {datafilename}"
            ) from None

        alldata = np.array(valid_rows, dtype=float)

    if alldata.ndim != 2 or alldata.shape[0] == 0:
        raise ValueError(f"No valid data rows found in UniGE nsTA file: {datafilename}")

    # Delays in seconds -> convert to nanoseconds (x 1e9)
    delays_ns = alldata[:, 0] * 1e9
    delays, u_idx, dID = np.unique(delays_ns, return_index=True, return_inverse=True)
    Ndelays = len(delays)
    if Ndelays == 0:
        raise ValueError(f"No delay points found in UniGE nsTA file: {datafilename}")

    total_rows = alldata.shape[0]
    Npixels = total_rows // Ndelays
    valid_len = Ndelays * Npixels

    # Fast vectorized extraction of signal, rms, noise, and accumulation counts
    tmpsignal = alldata[:valid_len, 2].reshape(Ndelays, Npixels)
    tmprms = alldata[:valid_len, 3].reshape(Ndelays, Npixels)
    tmpnoise = alldata[:valid_len, 4].reshape(Ndelays, Npixels)
    cts = alldata[:valid_len:Npixels, 5]

    # Filter out delays with zero counts (matching LoadData_nsTAUniGE.m)
    rmv_idx = cts == 0
    if np.any(rmv_idx):
        keep_idx = ~rmv_idx
        tmpsignal = tmpsignal[keep_idx, :]
        tmprms = tmprms[keep_idx, :]
        tmpnoise = tmpnoise[keep_idx, :]
        delays = delays[keep_idx]
        cts = cts[keep_idx]
        Ndelays = len(delays)

    # Probe wavelength calibration lookup (pix2lam.mat or CalibratedProbe.csv)
    probe = None
    cal_source = None
    cal_level = None
    csv_candidates = [
        (path.parent / "CalibratedProbe.csv", "data folder", "datadir"),
        (path.parent / "calib" / "CalibratedProbe.csv", "calib folder", "datadir"),
        (path.parent.parent / "CalibratedProbe.csv", "root folder", "rootdir"),
        (path.parent.parent / "calib" / "CalibratedProbe.csv", "parent calib folder", "rootdir"),
    ]
    for cand, loc, lvl in csv_candidates:
        if cand.is_file():
            try:
                cand_probe = np.loadtxt(cand, delimiter=",").ravel().astype(float)
                if len(cand_probe) == Npixels:
                    probe = cand_probe
                    cal_source = f"CalibratedProbe.csv ({loc})"
                    cal_level = lvl
                    break
            except Exception:
                pass

    if probe is None or len(probe) != Npixels:
        mat_candidates = [
            (path.parent / "pix2lam.mat", "data folder", "datadir"),
            (path.parent / "calib" / "pix2lam.mat", "calib folder", "datadir"),
            (path.parent.parent / "pix2lam.mat", "root folder", "rootdir"),
            (path.parent.parent / "calib" / "pix2lam.mat", "parent calib folder", "rootdir"),
        ]
        for cand, loc, lvl in mat_candidates:
            if cand.is_file():
                try:
                    mat = sio.loadmat(cand)
                    if "lam" in mat:
                        cand_probe = mat["lam"].ravel().astype(float)
                        if len(cand_probe) == Npixels:
                            probe = cand_probe
                            cal_source = f"pix2lam.mat ({loc})"
                            cal_level = lvl
                            break
                except Exception:
                    pass

    if probe is None or len(probe) != Npixels:
        probe = np.arange(1, Npixels + 1, dtype=float)
        cal_source = "Pixel indices (uncalibrated)"

    # Automatically cut edge pixels containing noise/nonsense (>100 mOD signal, >20 mOD noise, or empty <0.01 mOD)
    max_s = np.max(np.abs(tmpsignal), axis=0)
    max_n = np.max(np.abs(tmpnoise), axis=0)

    trim_start = 0
    while trim_start < Npixels:
        if max_s[trim_start] < 0.01 or max_s[trim_start] > 100.0 or max_n[trim_start] > 20.0:
            trim_start += 1
        else:
            break

    trim_end = Npixels - 1
    while trim_end > trim_start:
        if max_s[trim_end] < 0.01 or max_s[trim_end] > 100.0 or max_n[trim_end] > 20.0:
            trim_end -= 1
        else:
            break

    if trim_start > 0 or trim_end < Npixels - 1:
        keep_pix = slice(trim_start, trim_end + 1)
        tmpsignal = tmpsignal[:, keep_pix]
        tmprms = tmprms[:, keep_pix]
        tmpnoise = tmpnoise[:, keep_pix]
        probe = probe[keep_pix]

    # Reverse probe & data axes if wavelength decreases with pixel index
    if len(probe) > 1 and probe[0] >= probe[-1]:
        probe = np.flip(probe)
        tmpsignal = np.flip(tmpsignal, axis=1)
        tmprms = np.flip(tmprms, axis=1)
        tmpnoise = np.flip(tmpnoise, axis=1)

    Zavg_R = tmpsignal[..., np.newaxis]
    Zstdv = tmpnoise[..., np.newaxis]
    Nscans = np.nan
    Zss_R = np.full((Ndelays, len(probe), 1, 1), np.nan)
    scan_ids = None

    Units = hlp.units2dic("nm", "ns", "x1E3")
    Units["counts"] = cts
    Units["rms"] = tmprms
    Units["error"] = tmpnoise
    Units["cal_source"] = cal_source
    Units["cal_level"] = cal_level
    return Zavg_R, delays, probe, Units, Nscans, Zss_R, Zstdv, scan_ids, cts




# --------------------------------------------------------------------------- #
#                             UniGE fsTA reader                                #
# --------------------------------------------------------------------------- #
register_dataset_glob("UniGE_fsTA", "*.dat")


@register_dataset_file_filter("UniGE_fsTA")
def _unige_fsta_is_file(path: Path) -> bool:
    """Whether path is a UniGE fsTA transient dataset file.

    Checks if the file starts with header comments (%) and contains transient TA
    delay/program metadata (% time-delays, % program-name, step-scan-ta).
    Returns False for calibration/non-transient files (e.g. WLCORR, BLANK, etc.).
    """
    if path.suffix.lower() != ".dat":
        return False
    try:
        with open(path, encoding="utf-8", errors="ignore") as f:
            header_sample = f.read(2048)
        if not header_sample.startswith("%"):
            return False
        return (
            ("% time-delays" in header_sample)
            or ("% program-name" in header_sample)
            or ("step-scan-ta" in header_sample)
        )
    except Exception:
        return False


@register_loader("UniGE_fsTA")
def read_UniGE_fsTA(datafilename: str) -> LoaderResult:
    """Read a UniGE step-scan femtosecond Transient Absorption (.dat) file.

    Header lines start with '%' and contain dataset metadata.
    Data rows contain:
    - Column 0: delay value (seconds, converted to ps)
    - Column 1: accumulation count
    - Columns 2..N: alternating Signal (uOD) and Error (uOD) pairs for each pixel

    Returns
    -------
    Zavg_R, delays, probe, Units, Nscans, Zss_R, Zstdv, scan_ids
    """
    from collections import Counter

    import scipy.io as sio

    path = Path(datafilename)
    if not path.is_file():
        raise FileNotFoundError(f"UniGE fsTA file not found: {datafilename}")

    import pandas as pd

    try:
        df = pd.read_csv(path, comment="%", sep=r"\s+", header=None, engine="c")
        if df.empty or df.shape[1] < 4:
            raise ValueError(f"Insufficient columns or empty data in UniGE fsTA file: {datafilename}")
        alldata = df.to_numpy(dtype=float)
    except Exception:
        with open(path, encoding="utf-8", errors="ignore") as f:
            text = f.read().replace("\x00", "")

        lines = text.splitlines()
        data_lines = [l for l in lines if not l.startswith("%") and l.strip()]
        if not data_lines:
            raise ValueError(f"No data rows found in UniGE fsTA file: {datafilename}") from None

        parsed_rows = [[float(x) for x in l.split()] for l in data_lines]
        col_counts = Counter(len(r) for r in parsed_rows)
        expected_cols = col_counts.most_common(1)[0][0]

        valid_rows = [r for r in parsed_rows if len(r) == expected_cols]
        if not valid_rows or expected_cols < 4:
            raise ValueError(
                f"Could not parse valid data rows from UniGE fsTA file: {datafilename}"
            ) from None

        alldata = np.array(valid_rows, dtype=float)

    if alldata.ndim != 2 or alldata.shape[0] == 0:
        raise ValueError(f"No valid data rows found in UniGE fsTA file: {datafilename}")

    # Delays in seconds -> convert to picoseconds (x 1e12)
    delays_ps = alldata[:, 0] * 1e12
    delays, u_idx, dID = np.unique(delays_ps, return_index=True, return_inverse=True)
    Ndelays = len(delays)
    if Ndelays == 0:
        raise ValueError(f"No delay points found in UniGE fsTA file: {datafilename}")

    Ncols = alldata.shape[1]
    Npixels = (Ncols - 2) // 2

    # Probe wavelength calibration lookup (CalibratedProbe.csv preferred, then pix2lam.mat)
    probe = None
    cal_source = None
    cal_level = None
    csv_candidates = [
        (path.parent / "CalibratedProbe.csv", "data folder", "datadir"),
        (path.parent / "calib" / "CalibratedProbe.csv", "calib folder", "datadir"),
        (path.parent.parent / "CalibratedProbe.csv", "root folder", "rootdir"),
        (path.parent.parent / "calib" / "CalibratedProbe.csv", "parent calib folder", "rootdir"),
    ]
    for cand, loc, lvl in csv_candidates:
        if cand.is_file():
            try:
                cand_probe = np.loadtxt(cand, delimiter=",").ravel().astype(float)
                if len(cand_probe) == Npixels:
                    probe = cand_probe
                    cal_source = f"CalibratedProbe.csv ({loc})"
                    cal_level = lvl
                    break
            except Exception:
                pass

    if probe is None or len(probe) != Npixels:
        mat_candidates = [
            (path.parent / "pix2lam.mat", "data folder", "datadir"),
            (path.parent / "calib" / "pix2lam.mat", "calib folder", "datadir"),
            (path.parent.parent / "pix2lam.mat", "root folder", "rootdir"),
            (path.parent.parent / "calib" / "pix2lam.mat", "parent calib folder", "rootdir"),
        ]
        for cand, loc, lvl in mat_candidates:
            if cand.is_file():
                try:
                    mat = sio.loadmat(cand)
                    if "lam" in mat:
                        cand_probe = mat["lam"].ravel().astype(float)
                        if len(cand_probe) == Npixels:
                            probe = cand_probe
                            cal_source = f"pix2lam.mat ({loc})"
                            cal_level = lvl
                            break
                except Exception:
                    pass

    if probe is None or len(probe) != Npixels:
        probe = np.arange(1, Npixels + 1, dtype=float)
        cal_source = "Pixel indices (uncalibrated)"

    # Pixel trimming calculation (0-based indexing)
    if probe[0] >= probe[-1]:
        remove_pix = np.concatenate([np.arange(0, 50), np.arange(Npixels - 96, Npixels)])
    else:
        remove_pix = np.concatenate([np.arange(0, 25), np.arange(Npixels - 11, Npixels)])

    remove_pix = np.unique(remove_pix[(remove_pix >= 0) & (remove_pix < Npixels)])

    total_rows = alldata.shape[0]
    Nscans = total_rows // Ndelays

    if Nscans >= 1:
        n_rows = Nscans * Ndelays
        valid_data = alldata[:n_rows, :]
        scandata = np.zeros((Ndelays, Npixels, Nscans), dtype=float)
        scan_err = np.zeros((Ndelays, Npixels, Nscans), dtype=float)

        for s in range(Nscans):
            IDs = s * Ndelays + np.arange(Ndelays)
            # Signal (col 2, 4, 6...) and Error (col 3, 5, 7...) divided by 1e3 (uOD -> mOD)
            tmp_sig = valid_data[IDs, 2::2] / 1e3
            tmp_err = valid_data[IDs, 3::2] / 1e3
            scandata[dID[IDs], :, s] = tmp_sig
            scan_err[dID[IDs], :, s] = tmp_err

        rawsignal = np.nanmean(scandata, axis=2)
        noise = np.nanmean(scan_err, axis=2)

        keep_pix = np.ones(Npixels, dtype=bool)
        keep_pix[remove_pix] = False

        probe = probe[keep_pix]
        rawsignal = rawsignal[:, keep_pix]
        noise = noise[:, keep_pix]
        scandata = scandata[:, keep_pix, :]
        scan_err = scan_err[:, keep_pix, :]
    else:
        Nscans = np.nan
        rawsignal = np.zeros((Ndelays, Npixels), dtype=float)
        noise = np.zeros((Ndelays, Npixels), dtype=float)
        scandata = np.full((Ndelays, Npixels, 1), np.nan)

    # Reverse probe & data axes if wavelength decreases with pixel index
    if probe[0] >= probe[-1]:
        probe = np.flip(probe)
        rawsignal = np.flip(rawsignal, axis=1)
        noise = np.flip(noise, axis=1)
        if not np.isnan(Nscans):
            scandata = np.flip(scandata, axis=1)

    Zavg_R = rawsignal[..., np.newaxis]  # [Ndelays x Npixels x 1]
    Zstdv = noise[..., np.newaxis]
    Zss_R = (
        scandata[:, :, np.newaxis, :]
        if not np.isnan(Nscans)
        else np.full((Ndelays, len(probe), 1, 1), np.nan)
    )
    scan_ids = list(range(int(Nscans))) if not np.isnan(Nscans) else None

    Units = hlp.units2dic("nm", "ps", "x1E3")
    Units["cal_source"] = cal_source
    Units["cal_level"] = cal_level
    return Zavg_R, delays, probe, Units, Nscans, Zss_R, Zstdv, scan_ids


# --------------------------------------------------------------------------- #
#                             UoS IRpp reader                                 #
# --------------------------------------------------------------------------- #
def _parse_uos_lg(lg_file: Path) -> tuple[list[float], list[float]]:
    """Parse spectrograph grating code and central wavelength from a UoS .LG log file."""
    gratings = []
    cwls = []
    if lg_file.is_file():
        try:
            lines = lg_file.read_text(encoding="utf-8", errors="ignore").splitlines()
            for line in lines:
                if "grating grooves/mm" in line.lower():
                    try:
                        gratings.append(float(line.split(":")[-1].strip()))
                    except ValueError:
                        pass
                elif "central wavelength nm" in line.lower():
                    try:
                        cwls.append(float(line.split(":")[-1].strip()))
                    except ValueError:
                        pass
        except Exception:
            pass
    return gratings, cwls


def _estimate_uos_probe(grating_code: float, cwl: float, n_pix: int = 96) -> np.ndarray:
    """Estimate spectrograph probe wavenumber axis (cm^-1) from grating code and CWL (nm)."""
    if grating_code == 0:
        ppnm = 0.168
    elif grating_code == 1:
        ppnm = 0.14
    elif grating_code == 2:
        ppnm = 0.068
    else:
        ppnm = 0.14

    pix = np.flip(np.arange(1, n_pix + 1, dtype=float))
    probe_nm = pix / ppnm + cwl + 60.0 - n_pix / (2.0 * ppnm)
    return 1e7 / probe_nm


@register_dataset_detector("UoS_IRpp")
def _uos_irpp_is_dataset(folder: Path) -> tuple[bool, bool]:
    """Whether folder is a University of Sheffield TRIR dataset folder.

    Returns (is_candidate, is_valid) tuple. A dataset is candidate if it
    contains .2D and .DT files. It is valid for 1D TRIR if its main .2D file
    (matching the .DT file stem) is non-empty.
    """
    folder = Path(folder)
    if not folder.is_dir():
        return False, False
    twod_files = list(folder.glob("*.2D")) + list(folder.glob("*.2d"))
    dt_files = list(folder.glob("*.DT")) + list(folder.glob("*.dt"))
    if not twod_files or not dt_files:
        return False, False

    dt_stems = {f.stem.lower() for f in dt_files}
    main_twod = [f for f in twod_files if f.stem.lower() in dt_stems]
    if not main_twod:
        main_twod = twod_files

    is_candidate = True
    is_valid = any(f.stat().st_size > 0 for f in main_twod) and any(f.stat().st_size > 0 for f in dt_files)
    return is_candidate, is_valid


@register_loader("UoS_IRpp")
def read_UoS_IRpp(
    path: str,
    *,
    load_single_scans: bool | None = None,
) -> LoaderResult:
    """Read a University of Sheffield TRIR dataset folder or file (.2D / .DT)."""
    p = Path(path)
    folder = p if p.is_dir() else p.parent

    twod_files = sorted(list(folder.glob("*.2D")) + list(folder.glob("*.2d")))
    dt_files = sorted(list(folder.glob("*.DT")) + list(folder.glob("*.dt")))
    lg_files = sorted(list(folder.glob("*.LG")) + list(folder.glob("*.lg")))

    twod_files = [f for f in twod_files if f.stat().st_size > 0]
    dt_files = [f for f in dt_files if f.stat().st_size > 0]

    if not twod_files or not dt_files:
        raise FileNotFoundError(
            f"Could not find valid .2D and .DT data files in UoS dataset folder: {folder}"
        )

    target_stem = p.stem.upper()
    twod_file = next((f for f in twod_files if f.stem.upper() == target_stem), twod_files[0])
    dt_file = next((f for f in dt_files if f.stem.upper() == target_stem), dt_files[0])

    delays_raw = np.loadtxt(dt_file).ravel().astype(float)
    raw_data = np.loadtxt(twod_file).astype(float)

    if raw_data.ndim < 2 or raw_data.shape[0] == 0:
        raise ValueError(f"Invalid data matrix shape in UoS dataset file {twod_file}: {raw_data.shape}")

    # Scan detection (resets in delay vector)
    dT = np.diff(delays_raw)
    new_scan_idx = np.where(dT < 0)[0] + 1
    n_scans = len(new_scan_idx) + 1

    if n_scans > 1:
        n_delays = len(delays_raw) // n_scans
        delays_mat = delays_raw[: n_delays * n_scans].reshape(n_scans, n_delays).T
        delays = np.mean(delays_mat, axis=1)
        raw_data = raw_data[: n_delays * n_scans, :]
    else:
        n_delays = len(delays_raw)
        delays = delays_raw

    # Convert delay timescale if in fs or large ps
    if np.max(delays) > 5000.0:
        delays = delays / 1000.0
        units_T = "ns"
    else:
        units_T = "ps"

    total_pixels = raw_data.shape[1]
    if total_pixels >= 192:
        n_detectors = 2
        pixels_per_det = 96
    else:
        n_detectors = 1
        pixels_per_det = total_pixels

    if n_scans > 1:
        scans_reshaped = raw_data.reshape(n_scans, n_delays, total_pixels).transpose(1, 2, 0)
        Zss_R = np.zeros((n_delays, pixels_per_det, n_detectors, n_scans), dtype=float)
        for d in range(n_detectors):
            Zss_R[:, :, d, :] = scans_reshaped[:, d * pixels_per_det : (d + 1) * pixels_per_det, :]
        Zavg_R = np.nanmean(Zss_R, axis=-1)
        Zstdv = np.nanstd(Zss_R, axis=-1, ddof=1) if n_scans > 1 else np.zeros_like(Zavg_R)
        scan_ids = list(range(n_scans))
    else:
        Zavg_R = np.zeros((n_delays, pixels_per_det, n_detectors), dtype=float)
        for d in range(n_detectors):
            Zavg_R[:, :, d] = raw_data[:, d * pixels_per_det : (d + 1) * pixels_per_det]
        Zstdv = np.zeros_like(Zavg_R)
        Zss_R = np.full((n_delays, pixels_per_det, n_detectors, 1), np.nan)
        scan_ids = None

    Nscans_val = n_scans if n_scans > 1 else np.nan

    # Probe wavenumber calibration lookup
    cal_file = folder / "CalibratedProbe.csv"
    cal_loc = "data folder"
    cal_lvl = "datadir"
    if not cal_file.is_file():
        cal_file = folder.parent / "CalibratedProbe.csv"
        cal_loc = "root folder"
        cal_lvl = "rootdir"

    probe = None
    cal_source = None
    cal_level = None
    if cal_file.is_file():
        try:
            tmp_probe = np.loadtxt(cal_file, delimiter=",").ravel().astype(float)
            if n_detectors == 2 and len(tmp_probe) >= 192:
                probe = np.column_stack([tmp_probe[:96], tmp_probe[96:192]])
                cal_source = f"CalibratedProbe.csv ({cal_loc})"
                cal_level = cal_lvl
            elif len(tmp_probe) >= pixels_per_det:
                probe = tmp_probe[:pixels_per_det]
                cal_source = f"CalibratedProbe.csv ({cal_loc})"
                cal_level = cal_lvl
        except Exception:
            probe = None

    if probe is None:
        lg_file = lg_files[0] if lg_files else None
        gratings, cwls = _parse_uos_lg(lg_file) if lg_file else ([], [])
        if len(gratings) >= n_detectors and len(cwls) >= n_detectors and all(c > 0 for c in cwls[:n_detectors]):
            probe_cols = [
                _estimate_uos_probe(gratings[d], cwls[d], pixels_per_det)
                for d in range(n_detectors)
            ]
            probe = np.column_stack(probe_cols) if n_detectors > 1 else probe_cols[0]
            cal_source = f"Estimated from log file ({lg_file.name})"
        else:
            pix = np.arange(1, pixels_per_det + 1, dtype=float)
            probe = np.column_stack([pix] * n_detectors) if n_detectors > 1 else pix
            cal_source = "Pixel indices (uncalibrated)"

    Units = hlp.units2dic("cm^{-1}", units_T, "x1E3")
    Units["cal_source"] = cal_source
    Units["cal_level"] = cal_level
    return Zavg_R, delays, probe, Units, Nscans_val, Zss_R, Zstdv, scan_ids


# --------------------------------------------------------------------------- #
#                             RAL IRpp reader                                 #
# --------------------------------------------------------------------------- #
register_dataset_glob("RAL_IRpp", "*.csv")


@register_dataset_detector("RAL_IRpp")
def _ral_irpp_is_dataset(folder: Path) -> tuple[bool, bool]:
    """Whether folder is a Rutherford Appleton Laboratory (RAL LIFEtime/Ultra) dataset folder."""
    folder = Path(folder)
    if not folder.is_dir():
        return False, False
    avg_files = list(folder.glob("*Avg Diff spec*.csv")) + list(folder.glob("*avg diff spec*.csv"))
    if not avg_files:
        return False, False
    is_candidate = True
    is_valid = any(f.stat().st_size > 0 for f in avg_files)
    return is_candidate, is_valid


@register_dataset_file_filter("RAL_IRpp")
def _ral_irpp_is_file(path: Path) -> bool:
    """Whether path is a RAL IRpp CSV file."""
    if path.suffix.lower() != ".csv":
        return False
    name_lower = path.name.lower()
    return "avg diff spec" in name_lower or "cycle" in name_lower


@register_loader("RAL_IRpp")
def read_RAL_IRpp(
    path: str | PathLike,
    *,
    load_single_scans: bool | None = None,
) -> LoaderResult:
    """Read a Rutherford Appleton Laboratory (CLF Ultra / LIFEtime) IRpp dataset.

    Supports dual-detector arrays (2 detectors of 128 pixels each, 256 pixels total)
    and single-cycle scans (Run * Cycle*.csv). Delays are extracted from column headers
    and sorted into ascending order.
    """
    import pandas as pd

    from ..settings import get_settings

    p = Path(path)
    folder = p if p.is_dir() else p.parent

    # 1. Locate the average difference spectrum file
    if p.is_file() and "avg diff spec" in p.name.lower():
        avg_file = p
    else:
        avg_files = sorted(
            list(folder.glob("*Avg Diff spec*.csv")) + list(folder.glob("*avg diff spec*.csv"))
        )
        avg_files = [f for f in avg_files if f.stat().st_size > 0]
        if not avg_files:
            raise FileNotFoundError(
                f"Could not find valid 'Avg Diff spec' CSV file in RAL dataset folder: {folder}"
            )
        avg_file = avg_files[0]

    df_avg = pd.read_csv(avg_file)
    if df_avg.shape[1] < 2:
        raise ValueError(f"RAL dataset file {avg_file} must have at least 2 columns: {df_avg.shape}")

    delays_raw = np.array([float(c) for c in df_avg.columns[1:]], dtype=float)
    sort_idx = np.argsort(delays_raw)
    delays = delays_raw[sort_idx]

    # Convert delay timescale if in fs or large ps
    if np.max(delays) > 5000.0:
        delays = delays / 1000.0
        units_T = "ns"
    else:
        units_T = "ps"

    raw_mat = df_avg.iloc[:, 1:].to_numpy(dtype=float)
    raw_mat = np.where(np.isneginf(raw_mat) | np.isposinf(raw_mat), np.nan, raw_mat)

    total_pixels = raw_mat.shape[0]
    if total_pixels >= 256:
        n_detectors = 2
        pixels_per_det = 128
    elif total_pixels >= 192:
        n_detectors = 2
        pixels_per_det = 96
    else:
        n_detectors = 1
        pixels_per_det = total_pixels

    s = get_settings()
    load_single = s.load_single_scans if load_single_scans is None else load_single_scans

    # 2. Check for cycle files (single scans)
    cycle_files = sorted(
        list(folder.glob("*Cycle*.csv")) + list(folder.glob("*cycle*.csv"))
    )
    cycle_files = [f for f in cycle_files if f.stat().st_size > 0]
    n_scans = len(cycle_files)

    if load_single and n_scans > 1:
        n_delays = len(delays)
        Zss_R = np.full((n_delays, pixels_per_det, n_detectors, n_scans), np.nan, dtype=float)
        for s_idx, c_path in enumerate(cycle_files):
            try:
                df_c = pd.read_csv(c_path)
                ion = df_c.iloc[:total_pixels, 1::3].to_numpy(dtype=float)
                ioff = df_c.iloc[:total_pixels, 2::3].to_numpy(dtype=float)
                with np.errstate(divide="ignore", invalid="ignore"):
                    da = -np.log10(ion / ioff)
                da = np.where(np.isneginf(da) | np.isposinf(da), np.nan, da)
                if da.shape[1] == n_delays:
                    da_sorted = da[:, sort_idx]
                    for d in range(n_detectors):
                        Zss_R[:, :, d, s_idx] = da_sorted[
                            d * pixels_per_det : (d + 1) * pixels_per_det, :
                        ].T
            except Exception:
                logger.debug("Failed to read cycle file %s.", c_path, exc_info=True)

        Zavg_R = np.zeros((len(delays), pixels_per_det, n_detectors), dtype=float)
        for d in range(n_detectors):
            Zavg_R[:, :, d] = raw_mat[d * pixels_per_det : (d + 1) * pixels_per_det, sort_idx].T
        Zstdv = np.nanstd(Zss_R, axis=-1, ddof=1)
        scan_ids = list(range(n_scans))
        Nscans_val = n_scans
    else:
        Zavg_R = np.zeros((len(delays), pixels_per_det, n_detectors), dtype=float)
        for d in range(n_detectors):
            Zavg_R[:, :, d] = raw_mat[d * pixels_per_det : (d + 1) * pixels_per_det, sort_idx].T
        Zstdv = np.zeros_like(Zavg_R)
        Zss_R = np.full((len(delays), pixels_per_det, n_detectors, 1), np.nan)
        scan_ids = None
        Nscans_val = n_scans if n_scans > 1 else np.nan

    # 3. Probe calibration lookup
    cal_file = folder / "CalibratedProbe.csv"
    cal_loc = "data folder"
    cal_lvl = "datadir"
    if not cal_file.is_file():
        cal_file = folder.parent / "CalibratedProbe.csv"
        cal_loc = "root folder"
        cal_lvl = "rootdir"

    probe = None
    cal_source = None
    cal_level = None
    if cal_file.is_file():
        try:
            tmp_probe = np.loadtxt(cal_file, delimiter=",").ravel().astype(float)
            if n_detectors == 2 and len(tmp_probe) >= 256:
                probe = np.column_stack([tmp_probe[:128], tmp_probe[128:256]])
                cal_source = f"CalibratedProbe.csv ({cal_loc})"
                cal_level = cal_lvl
            elif n_detectors == 2 and len(tmp_probe) >= 192:
                probe = np.column_stack([tmp_probe[:96], tmp_probe[96:192]])
                cal_source = f"CalibratedProbe.csv ({cal_loc})"
                cal_level = cal_lvl
            elif len(tmp_probe) >= pixels_per_det:
                probe = tmp_probe[:pixels_per_det]
                cal_source = f"CalibratedProbe.csv ({cal_loc})"
                cal_level = cal_lvl
        except Exception:
            probe = None

    if probe is None:
        pix = np.arange(1, pixels_per_det + 1, dtype=float)
        probe = np.column_stack([pix] * n_detectors) if n_detectors > 1 else pix
        cal_source = "Pixel indices (uncalibrated)"

    Units = hlp.units2dic("cm^{-1}", units_T, "x1E3")
    Units["cal_source"] = cal_source
    Units["cal_level"] = cal_level

    # Check for metadata in Run * info.txt
    info_files = sorted(list(folder.glob("*info.txt")) + list(folder.glob("*Info.txt")))
    if info_files:
        try:
            lines = info_files[0].read_text(encoding="utf-8", errors="ignore").splitlines()
            for line in lines:
                if ":" in line:
                    k, v = line.split(":", 1)
                    k_clean = k.strip().lower().replace(" ", "_")
                    Units[f"info_{k_clean}"] = v.strip()
        except Exception:
            pass

    return Zavg_R, delays, probe, Units, Nscans_val, Zss_R, Zstdv, scan_ids


register_loader("RAL_TRIR")(read_RAL_IRpp)
register_loader("RAL_LIFEtime")(read_RAL_IRpp)
register_dataset_glob("RAL_TRIR", "*.csv")
register_dataset_glob("RAL_LIFEtime", "*.csv")
register_dataset_detector("RAL_TRIR")(_ral_irpp_is_dataset)
register_dataset_detector("RAL_LIFEtime")(_ral_irpp_is_dataset)
register_dataset_file_filter("RAL_TRIR")(_ral_irpp_is_file)
register_dataset_file_filter("RAL_LIFEtime")(_ral_irpp_is_file)



# --------------------------------------------------------------------------- #
#                         MESS_TRIR / MESS_TRUVIS reader                       #
# --------------------------------------------------------------------------- #
# Directory-based transient-IR format written by the MESS acquisition software
# (UniGE). A dataset is a folder whose files are prefixed with the folder name::
#
#   <name>/<name>_delays.csv            delay axis (fs; converted to ps/ns)
#   <name>/<name>_wavenumbers.csv       TRIR probe axis (cm^-1), one per line
#   <name>/<name>_wavelengths.csv       TRUVIS probe axis (nm), one per line
#   <name>/<name>_signal_sp{S}_sm{M}_du0.csv        signal  [Ndelays x Npixels]
#   <name>/<name>_signal_noise_sp{S}_sm{M}_du0.csv  noise   [Ndelays x Npixels]
#   <name>/<name>_Nspectra.csv          number of spectrometer windows (sp)
#   <name>/<name>_slowModulation.csv    first line = number of slow-mod states (sm)
#   <name>/CalibratedProbe.csv          optional probe override (else parent dir)
#   <name>/temp/<name>_signal_sp{S}_sm{M}_du0_{scan}.csv   per-scan signal
#
# The signal is already a computed Delta-A in mOD (so ``unitsZ='x1E3'``).
# ``spectrum`` (sp) and ``slowmod`` (sm) select the file; ``anisotropy`` combines
# slow-modulation polarisation states.

_MESS_ANISOTROPY_MODES = (
    "NONE",
    "UV anisotropy",
    "IR anisotropy",
    "UV magic angle",
    "IR magic angle",
    "UniGE Magic Angle (calc.)",
    "UniGE Magic Angle (exp.)",
    "UniGE Anisotropy",
    "UniGE MA check",
    "UniGE Pol. diff. (Par-Perp)",
)

# Public alias for the GUI / external callers.
MESS_ANISOTROPY_MODES = _MESS_ANISOTROPY_MODES


def _mess_read_int(path: Path, default: int | None = None) -> int | None:
    """Read a single integer from the first numeric token of ``path``."""
    if not path.is_file():
        return default
    with open(path) as f:
        line = f.readline().strip()
    try:
        return int(float(line.split(",")[0]))
    except (ValueError, IndexError):
        return default


def _mess_state_counts(folder: Path, name: str) -> tuple[int, int]:
    """Return ``(n_spectra, n_slowmod)`` for a MESS_TRIR dataset folder."""
    n_spectra = _mess_read_int(folder / f"{name}_Nspectra.csv")
    if n_spectra is None:
        sad = folder / f"{name}_spectraAndDatastates.csv"
        if sad.is_file():
            col0 = np.atleast_2d(np.loadtxt(sad, delimiter=","))[:, 0]
            n_spectra = int(np.unique(col0).size)
    n_slowmod = _mess_read_int(folder / f"{name}_slowModulation.csv", default=1)
    return max(int(n_spectra or 1), 1), max(int(n_slowmod or 1), 1)


def _mess_load_2d(path: Path) -> np.ndarray:
    """Load a ``[Ndelays x Npixels]`` CSV as a 2-D float array."""
    return np.atleast_2d(np.loadtxt(path, delimiter=",")).astype(float)


def _mess_read_state(folder: Path, name: str, sp: int, sm: int) -> tuple[np.ndarray, np.ndarray]:
    """Read the ``(signal, noise)`` arrays for spectrum ``sp``, slow-mod ``sm``."""
    end = f"_sp{sp}_sm{sm}_du0.csv"
    sig = _mess_load_2d(folder / f"{name}_signal{end}")
    nfile = folder / f"{name}_signal_noise{end}"
    noi = _mess_load_2d(nfile) if nfile.is_file() else np.zeros_like(sig)
    return sig, noi


def _aniso_r(par, perp):
    """Anisotropy ``r = (par - perp) / (par + 2*perp)``."""
    return (par - perp) / (par + 2.0 * perp)


def _aniso_r_noise(par, perp, par_n, perp_n):
    """Propagated noise of :func:`_aniso_r` using analytic error propagation."""
    D = par + 2.0 * perp
    return (
        np.abs((D - (par - perp)) / D**2) * par_n
        + np.abs((-D - 2.0 * (par - perp)) / D**2) * perp_n
    )


def _mess_combine(folder, name, sp, sm, anisotropy, n_slowmod):
    """Return the ``(signal, noise)`` for the requested selection / combination.

    ``anisotropy='NONE'`` reads the single ``(sp, sm)`` state directly. The other
    modes combine slow-modulation polarisation states at a fixed ``sp`` (the
    slow-mod index ``sm`` is then ignored). Magic-angle/anisotropy formulas and
    the first-three-delays baseline subtraction are applied.
    """
    if anisotropy == "NONE":
        return _mess_read_state(folder, name, sp, sm)

    if n_slowmod < 2:
        raise ValueError(
            f"Anisotropy mode {anisotropy!r} needs >= 2 slow-modulation states; "
            f"this dataset has {n_slowmod}."
        )

    def S(m):
        return _mess_read_state(folder, name, sp, m)

    def bl(a):  # subtract the mean of the first three delays (per pixel)
        return a - np.mean(a[:3, :], axis=0)

    if anisotropy == "UV anisotropy":
        (par, par_n), (perp, perp_n) = S(1), S(0)
        return _aniso_r(par, perp), _aniso_r_noise(par, perp, par_n, perp_n)
    if anisotropy == "IR anisotropy":
        (par, par_n), (perp, perp_n) = S(0), S(1)
        return _aniso_r(par, perp), _aniso_r_noise(par, perp, par_n, perp_n)
    if anisotropy == "UV magic angle":
        (par, par_n), (perp, perp_n) = S(1), S(0)
        return (par + 2.0 * perp) / 3.0, (par_n + 2.0 * perp_n) / 3.0
    if anisotropy == "IR magic angle":
        (par, par_n), (perp, perp_n) = S(0), S(1)
        return (par + 2.0 * perp) / 3.0, (par_n + 2.0 * perp_n) / 3.0
    if anisotropy == "UniGE Magic Angle (calc.)":
        (par, par_n), (perp, perp_n) = S(0), S(2)
        par, perp = bl(par), bl(perp)
        return (par + 2.0 * perp) / 3.0, (par_n + 2.0 * perp_n) / 3.0
    if anisotropy == "UniGE Magic Angle (exp.)":
        MA, MA_n = S(1)
        return bl(MA), MA_n
    if anisotropy == "UniGE Anisotropy":
        (par, par_n), (perp, perp_n) = S(0), S(2)
        par, perp = bl(par), bl(perp)
        return _aniso_r(par, perp), _aniso_r_noise(par, perp, par_n, perp_n)
    if anisotropy == "UniGE MA check":
        (par, par_n), (perp, perp_n) = S(0), S(2)
        par, perp = bl(par), bl(perp)
        MA, MA_n = S(1)
        MA = bl(MA)
        return MA - (par + 2.0 * perp) / 3.0, MA_n + (par_n + 2.0 * perp_n) / 3.0
    if anisotropy == "UniGE Pol. diff. (Par-Perp)":
        (par, par_n), (perp, perp_n) = S(0), S(2)
        return par - perp, par_n + perp_n
    raise ValueError(f"Unknown anisotropy mode {anisotropy!r}. Valid: {_MESS_ANISOTROPY_MODES}")


def _delay_reducer(delays: np.ndarray):
    """Return ``(unique_sorted_delays, reduce_fn)``.

    ``reduce_fn`` maps any ``[Ndelays x Npixels]`` array onto the unique, sorted
    delay grid, averaging rows that share a delay (grouping duplicates by mean and sorting).
    """
    uniq, inv = np.unique(delays, return_inverse=True)
    counts = np.bincount(inv, minlength=uniq.size).astype(float)

    def reduce(arr: np.ndarray) -> np.ndarray:
        out = np.zeros((uniq.size, arr.shape[1]), dtype=float)
        np.add.at(out, inv, arr)
        return out / counts[:, None]

    return uniq, reduce


def _scan_index(path: Path) -> int:
    """Trailing integer of a per-scan temp file (``..._du0_{scan}.csv``)."""
    try:
        return int(path.stem.rsplit("_", 1)[1])
    except (IndexError, ValueError):
        return 0


def _mess_single_scans(folder, name, sp, sm, anisotropy, reduce, npix, load_single):
    """Return ``(Nscans, Zss_R)`` from the ``temp/`` per-scan signal files.

    ``Nscans`` is always reported (counted from the temp folder). The per-scan arrays are loaded into ``Zss_R`` only when ``load_single``
    is true and ``anisotropy='NONE'`` (per-scan anisotropy combination is not
    reconstructed here). Otherwise ``Zss_R`` is a NaN placeholder.
    """
    tempdir = folder / "temp"
    if not tempdir.is_dir():
        # Lab-1 layout keeps the temp folder beside the dataset ("<name>temp").
        alt = folder.parent / f"{name}temp"
        tempdir = alt if alt.is_dir() else tempdir
    placeholder = np.full((reduce(np.zeros((1, npix))).shape[0], npix, 1, 1), np.nan)
    if not tempdir.is_dir():
        return np.nan, placeholder, None
    files = sorted(tempdir.glob(f"{name}_signal_sp{sp}_sm{sm}_du0_*.csv"), key=_scan_index)
    nscans = len(files)
    scan_ids = [_scan_index(f) for f in files]
    if nscans == 0:
        return np.nan, placeholder, None
    if not (load_single and anisotropy == "NONE"):
        return nscans, placeholder, scan_ids
    stack = [reduce(_mess_load_2d(f)) for f in files]  # each [Ndelays x Npixels]
    zss = np.stack(stack, axis=-1)[:, :, np.newaxis, :]  # [Ndelays x Npixels x 1 x Nscans]
    return nscans, zss, scan_ids


def _mess_probe_calibration(folder):
    """Locate a ``CalibratedProbe.csv`` override for a MESS dataset folder.

    Returns ``(path, level)`` where ``level`` is ``"datadir"`` for a file inside
    the dataset folder (level 2, preferred — lets each measurement carry its own
    calibration), ``"rootdir"`` for one in the parent/root folder (level 1), or
    ``(None, None)`` when neither exists (the dataset's own wavenumbers /
    wavelengths axis is then used).
    """
    folder = Path(folder)
    cand_data = folder / "CalibratedProbe.csv"
    if cand_data.is_file():
        return cand_data, "datadir"
    cand_root = folder.parent / "CalibratedProbe.csv"
    if cand_root.is_file():
        return cand_root, "rootdir"
    return None, None


def mess_calibration_status(folder) -> str:
    """One-line probe-calibration status for the status bar after a MESS load."""
    _path, level = _mess_probe_calibration(folder)
    if level == "datadir":
        return "Calibration loaded (datadir)"
    if level == "rootdir":
        return "Calibration loaded (rootdir)"
    return "Using dataset probe calibration"


def _find_mess_sample_info_file(path: Path | str) -> Path | None:
    """Locate a sample_info.txt file accompanying a dataset path or folder."""
    p = Path(path)
    folder = p.parent if p.is_file() else p
    if not folder.is_dir():
        return None

    stem = p.stem if p.is_file() else folder.name
    base_name = stem.split("-")[0].split("_CORRECTED")[0]

    candidates = [
        folder / f"{folder.name}_SampleInfo.txt",
        folder / f"{folder.name}_sample_info.txt",
        folder / f"{base_name}_SampleInfo.txt",
        folder / f"{base_name}_sample_info.txt",
        folder / "SampleInfo.txt",
        folder / "sample_info.txt",
        folder / "Sample_Info.txt",
        folder / "sampleinfo.txt",
    ]
    for c in candidates:
        if c.is_file():
            return c

    for child in folder.glob("*.txt"):
        name_lower = child.name.lower()
        if "sample" in name_lower and "info" in name_lower:
            return child

    return None


def parse_mess_sample_info(path: Path | str) -> str:
    """Parse a MESS sample_info.txt file into a clean summary string.

    Only non-empty key-value entries and comments are included.
    """
    p = Path(path)
    if not p.is_file():
        return ""
    try:
        content = p.read_text(encoding="utf-8", errors="replace").strip()
    except Exception:
        return ""
    if not content:
        return ""

    lines = [line.strip() for line in content.splitlines()]
    parsed_parts = []
    in_comments = False
    comments = []

    for line in lines:
        if not line:
            continue
        if line.lower().startswith("additional comments"):
            in_comments = True
            continue
        if in_comments:
            if line:
                comments.append(line)
        else:
            if ":" in line:
                k, v = line.split(":", 1)
                k = k.strip()
                v = v.strip()
                if v:
                    parsed_parts.append(f"{k}: {v}")
            elif "\t" in line:
                k, v = line.split("\t", 1)
                k = k.strip()
                v = v.strip()
                if v:
                    parsed_parts.append(f"{k}: {v}")

    if comments:
        parsed_parts.append("Additional comments: " + ", ".join(comments))

    return "\n".join(parsed_parts)


def _read_mess(
    path: str,
    *,
    probe_suffix: str,
    units_L: str,
    spectrum: int = 0,
    slowmod: int = 0,
    anisotropy: str = "NONE",
    load_single_scans: bool | None = None,
) -> LoaderResult:
    """Shared reader for the MESS directory formats (TRIR / TRUVIS).

    The two formats are identical apart from the probe axis: TRIR stores it as
    ``<name>_wavenumbers.csv`` (cm^-1) and TRUVIS as ``<name>_wavelengths.csv``
    (nm). ``probe_suffix`` selects the file (``"wavenumbers"`` / ``"wavelengths"``)
    and ``units_L`` the axis unit (``"cm^{-1}"`` / ``"nm"``).

    Parameters
    ----------
    path
        Path to the dataset *folder* (its name prefixes every file inside).
    spectrum, slowmod
        Spectrometer-window (``sp``) and slow-modulation (``sm``) indices to
        load. ``slowmod`` is ignored when ``anisotropy != 'NONE'``.
    anisotropy
        Polarisation combination; one of :data:`_MESS_ANISOTROPY_MODES`.
    load_single_scans
        Whether to load the ``temp/`` per-scan arrays into ``Zss_R``. ``None``
        defers to the active ``Settings.load_single_scans`` (default off).
    """
    folder = Path(path)
    name = folder.name
    delays_file = folder / f"{name}_delays.csv"
    if not delays_file.is_file():
        raise FileNotFoundError(f"{folder} is not a MESS dataset (missing {delays_file.name}).")

    if load_single_scans is None:
        try:
            from pymorgan.settings import get_settings

            load_single_scans = bool(getattr(get_settings(), "load_single_scans", False))
        except Exception:
            load_single_scans = False

    n_spectra, n_slowmod = _mess_state_counts(folder, name)
    sp = int(np.clip(spectrum, 0, n_spectra - 1))
    sm = int(np.clip(slowmod, 0, n_slowmod - 1))

    delays = np.loadtxt(delays_file, delimiter=",").ravel().astype(float)

    # Probe axis: a calibrated-probe file overrides the acquisition axis
    # (dataset folder = level 2, takes precedence over the root folder = level 1);
    # otherwise the format-specific file (wavenumbers / wavelengths) is used.
    cal_path, cal_level = _mess_probe_calibration(folder)
    if cal_path is not None:
        probe = np.loadtxt(cal_path, delimiter=",").ravel().astype(float)
        loc = "data folder" if cal_level == "datadir" else "root folder"
        cal_source = f"CalibratedProbe.csv ({loc})"
    else:
        probe = (
            np.loadtxt(folder / f"{name}_{probe_suffix}.csv", delimiter=",").ravel().astype(float)
        )
        cal_source = f"Dataset probe axis ({name}_{probe_suffix}.csv)"

    rawsignal, noise = _mess_combine(folder, name, sp, sm, anisotropy, n_slowmod)

    # Delay-unit heuristic: large magnitudes mean femtoseconds -> convert
    # to picoseconds; otherwise the axis is assumed to be in nanoseconds.
    tmax = float(np.nanmax(np.abs(delays))) if delays.size else 0.0
    if tmax >= 1000.0:
        delays = delays / 1000.0
        unitsT = "ps"
    else:
        unitsT = "ns"

    # Remove duplicate delays (averaging) and sort ascending, applied identically
    # to signal, noise and (below) each single scan so they stay aligned.
    uniq_delays, reduce = _delay_reducer(delays)
    rawsignal = reduce(rawsignal)
    noise = reduce(noise)
    delays = uniq_delays

    Zavg_R = rawsignal[..., np.newaxis]  # [Ndelays x Npixels x 1]
    Zstdv = noise[..., np.newaxis]

    nscans, Zss_R, scan_ids = _mess_single_scans(
        folder, name, sp, sm, anisotropy, reduce, probe.size, load_single_scans
    )
    Nscans = nscans

    Units = hlp.units2dic(units_L, unitsT, "x1E3")
    Units["cal_source"] = cal_source
    Units["cal_level"] = cal_level
    info_file = _find_mess_sample_info_file(folder)
    if info_file is not None:
        info_str = parse_mess_sample_info(info_file)
        if info_str:
            Units["sample_info"] = info_str
    return Zavg_R, delays, probe, Units, Nscans, Zss_R, Zstdv, scan_ids


@register_loader("MESS_TRIR")
def read_MESS_TRIR(
    path: str,
    *,
    spectrum: int = 0,
    slowmod: int = 0,
    anisotropy: str = "NONE",
    load_single_scans: bool | None = None,
) -> LoaderResult:
    """Read a MESS transient-IR dataset folder (probe axis in cm^-1)."""
    return _read_mess(
        path,
        probe_suffix="wavenumbers",
        units_L="cm^{-1}",
        spectrum=spectrum,
        slowmod=slowmod,
        anisotropy=anisotropy,
        load_single_scans=load_single_scans,
    )


@register_loader("MESS_TRUVIS")
def read_MESS_TRUVIS(
    path: str,
    *,
    spectrum: int = 0,
    slowmod: int = 0,
    anisotropy: str = "NONE",
    load_single_scans: bool | None = None,
) -> LoaderResult:
    """Read a MESS transient-UV/Vis (TA) dataset folder (probe axis in nm)."""
    return _read_mess(
        path,
        probe_suffix="wavelengths",
        units_L="nm",
        spectrum=spectrum,
        slowmod=slowmod,
        anisotropy=anisotropy,
        load_single_scans=load_single_scans,
    )


def _is_mess_dataset(folder: Path) -> bool:
    """A MESS dataset folder contains ``<name>/<name>_delays.csv``."""
    folder = Path(folder)
    return (folder / f"{folder.name}_delays.csv").is_file()


@register_dataset_detector("MESS_TRIR")
def _mess_is_trir(folder: Path) -> bool:
    """A TRIR dataset is a MESS folder with **no** ``_wavelengths.csv``.

    TRIR and TRUVIS share the directory layout and differ only in the probe
    axis (cm⁻¹ vs nm). They are mutually exclusive by that file: a folder
    without a wavelengths axis is TRIR (it carries ``_wavenumbers.csv``).
    """
    folder = Path(folder)
    return (
        _is_mess_dataset(folder)
        and not (folder / f"{folder.name}_wavelengths.csv").is_file()
        and not (folder / f"{folder.name}_bins.csv").is_file()
    )


@register_dataset_detector("MESS_TRUVIS")
def _mess_is_truvis(folder: Path) -> bool:
    """A TRUVIS dataset is a MESS folder with **no** ``_wavenumbers.csv``.

    The complement of :func:`_mess_is_trir`: a folder without a wavenumbers
    axis is TRUVIS (it carries ``_wavelengths.csv``, in nm).
    """
    folder = Path(folder)
    return _is_mess_dataset(folder) and not (folder / f"{folder.name}_wavenumbers.csv").is_file()


@register_dataset_describer("MESS_TRIR", "MESS_TRUVIS")
def _mess_describe(folder: Path) -> dict:
    """Selection metadata for the GUI: spectrum / slow-mod counts and modes."""
    folder = Path(folder)
    n_spectra, n_slowmod = _mess_state_counts(folder, folder.name)
    return {
        "n_spectra": n_spectra,
        "n_slowmod": n_slowmod,
        "anisotropy_modes": list(_MESS_ANISOTROPY_MODES),
    }


# --------------------------------------------------------------------------- #
#                      PyMESS Pump-Probe HDF5 reader                          #
# --------------------------------------------------------------------------- #
register_dataset_glob("PyMESS_PP", "*.h5")


def _pymess_attr_str(val: Any) -> str:
    """Safely convert an HDF5 attribute value to a decoded string."""
    if isinstance(val, (bytes, np.bytes_)):
        return val.decode("utf-8", errors="replace")
    return str(val)


def classify_pymess_h5(filepath: str | Path) -> str:
    """Classify a PyMESS .h5 file into one of:
      - 'pump_probe': Standard 1D Pump-Probe (delay stage scan)
      - 'shaper_t2_scan': 1D Pump-Probe recorded in the 2D tab via 1-pulse shaper delay scan
      - '2d_time_domain': True 2D Time-Domain spectrum (2-pulse shaper t1 scan)
      - '2d_freq_domain': True 2D Frequency-Domain spectrum (shaper frequency scan)
      - 'other': Calibration, magic angle, find_t0, aborted empty file, or non-PyMESS HDF5
    """
    p = Path(filepath)
    if p.suffix.lower() != ".h5" or not p.is_file():
        return "other"
    try:
        if not h5py.is_hdf5(p):
            return "other"
        with h5py.File(p, "r") as f:
            meta = f["metadata"].attrs if "metadata" in f else {}
            mtype = _pymess_attr_str(meta.get("measurement_type", "")).strip().lower()

            # 1. Standard 1D Pump-Probe tab
            if mtype == "pump_probe":
                return "pump_probe"
            if (
                not mtype
                and "data/delays_fs" in f
                and (
                    "data/delta_A" in f
                    or "data/intensity" in f
                    or "data/individual_scans" in f
                    or "data/slow_modulation" in f
                )
            ):
                if (
                    "2D_Spectra" not in f
                    and "data/omega1_axis" not in f
                    and "data/angles_deg" not in f
                    and "data/interferogram" not in f
                ):
                    return "pump_probe"

            # 2. 2D Spectra tab (can be a 1-pulse shaper t2 scan OR a true 2D spectrum)
            if mtype == "2d_spectra" or "2D_Spectra" in f:
                # Verify that the file contains non-empty measurement data
                has_valid_data = False
                if "data/interferograms_raw" in f:
                    ds_iraw = f["data/interferograms_raw"]
                    if ds_iraw.ndim >= 2 and ds_iraw.size > 0:
                        arr_iraw = np.asarray(ds_iraw)
                        if not np.all(np.isnan(arr_iraw)):
                            has_valid_data = True
                if not has_valid_data and "data/slow_modulation" in f and isinstance(f["data/slow_modulation"], h5py.Group):
                    for k in f["data/slow_modulation"].keys():
                        ds_sm = f["data/slow_modulation"][k]
                        if isinstance(ds_sm, h5py.Dataset) and ds_sm.size > 0 and not np.all(np.isnan(np.asarray(ds_sm))):
                            has_valid_data = True
                            break
                if not has_valid_data and "data/individual_scans" in f:
                    ds_ind = f["data/individual_scans"]
                    if isinstance(ds_ind, h5py.Dataset) and ds_ind.size > 0 and not np.all(np.isnan(np.asarray(ds_ind))):
                        has_valid_data = True
                if not has_valid_data and "data/signals" in f and isinstance(f["data/signals"], h5py.Group):
                    for k in f["data/signals"].keys():
                        ds_sig = f["data/signals"][k]
                        if isinstance(ds_sig, h5py.Dataset) and ds_sig.size > 0 and not np.all(np.isnan(np.asarray(ds_sig))):
                            has_valid_data = True
                            break
                if not has_valid_data and "scans" in f:
                    for k in f["scans"].keys():
                        grp = f["scans"][k]
                        if isinstance(grp, h5py.Group) and (
                            "interferograms_raw" in grp or "interferogram" in grp
                        ):
                            has_valid_data = True
                            break
                if not has_valid_data and "data/surface_absorptive" in f:
                    surf = np.asarray(f["data/surface_absorptive"])
                    if surf.ndim >= 2 and surf.size > 0 and not np.all(np.isnan(surf)):
                        if "data/omega1_axis" in f and f["data/omega1_axis"].size > 0:
                            has_valid_data = True
                if not has_valid_data:
                    return "other"

                domain_mode = _pymess_attr_str(meta.get("domain_mode", "")).strip().lower()
                scan_mode = _pymess_attr_str(meta.get("scan_mode", "")).strip().lower()
                preset_name = _pymess_attr_str(meta.get("preset_name", "")).strip().lower()
                fast_mod = _pymess_attr_str(meta.get("fast_modulation", "")).strip().lower()

                shaper_attrs = {}
                if "metadata/shaper" in f:
                    shaper_attrs = f["metadata/shaper"].attrs
                elif "2D_Spectra" in f:
                    for sk in sorted(f["2D_Spectra"].keys()):
                        sgrp = f["2D_Spectra"][sk]
                        if isinstance(sgrp, h5py.Group) and "shaper" in sgrp:
                            shaper_attrs = sgrp["shaper"].attrs
                            break

                shaper_mode_attr = _pymess_attr_str(shaper_attrs.get("shaper_mode", "")).strip().lower()
                mode_attr = _pymess_attr_str(shaper_attrs.get("mode", "")).strip().lower()
                domain_attr = _pymess_attr_str(shaper_attrs.get("domain", "")).strip().lower()
                if shaper_mode_attr in ("time", "freq", "frequency") or shaper_mode_attr.startswith("freq"):
                    shaper_mode = shaper_mode_attr
                elif mode_attr in ("time", "freq", "frequency") or mode_attr.startswith("freq"):
                    shaper_mode = mode_attr
                elif domain_attr:
                    shaper_mode = domain_attr
                else:
                    shaper_mode = mode_attr

                try:
                    shaper_form = int(shaper_attrs.get("form", -1))
                except (ValueError, TypeError):
                    shaper_form = -1
                if shaper_form == -1:
                    pform_str = _pymess_attr_str(shaper_attrs.get("pulse_form", "")).strip().lower()
                    if "single" in pform_str or "1-pulse" in pform_str or "compression" in pform_str:
                        shaper_form = 0
                    elif "double" in pform_str or "2-pulse" in pform_str or "t1" in pform_str:
                        shaper_form = 1

                # 2a. Explicit Frequency-Domain 2D
                if (
                    domain_mode == "frequency_domain"
                    or "freq" in domain_mode
                    or "freq" in scan_mode
                    or shaper_mode.startswith("freq")
                    or "frequency" in preset_name
                ):
                    return "2d_freq_domain"

                # Fallback for Frequency-Domain 2D where metadata/shaper was not written:
                # 1) in FD mode, t1_delays_fs holds the scanned pump frequencies == omega1_axis, OR
                # 2) in the new PyMESS schema, t1_delays_fs is empty/[0.0] while omega1_axis holds the pump frequencies
                if "data/omega1_axis" in f:
                    w1_arr = np.asarray(f["data/omega1_axis"]).squeeze()
                    if w1_arr.ndim == 1 and w1_arr.size > 1 and not np.all(np.isnan(w1_arr)):
                        if "data/t1_delays_fs" not in f or f["data/t1_delays_fs"].size <= 1:
                            return "2d_freq_domain"
                        t1_arr = np.asarray(f["data/t1_delays_fs"]).squeeze()
                        if (
                            t1_arr.ndim == 1
                            and t1_arr.shape == w1_arr.shape
                            and np.allclose(t1_arr, w1_arr, equal_nan=True)
                        ):
                            return "2d_freq_domain"

                # 2b. Explicit Time-Domain shaper mode
                if shaper_mode.startswith("time"):
                    if shaper_form == 0:
                        return "shaper_t2_scan"
                    if shaper_form == 1:
                        return "2d_time_domain"

                # 2c. Check rotating frame in shaper_attrs (>100 cm-1 indicates 2-pulse TD 2D scan)
                for rf_key in ("effective_rotating_frame_cm1", "rotating_frame_cm1", "rotating_frame_scanned_cm1"):
                    if rf_key in shaper_attrs:
                        try:
                            if float(shaper_attrs[rf_key]) > 100.0:
                                return "2d_time_domain"
                        except (ValueError, TypeError):
                            pass

                # 2d. Fallbacks when metadata/shaper is absent (e.g. scan stopped early)
                if "data/omega1_axis" in f:
                    w1_arr = np.asarray(f["data/omega1_axis"]).squeeze()
                    if w1_arr.ndim == 1 and w1_arr.size > 1 and not np.all(np.isnan(w1_arr)):
                        # A non-zero rotating frame (e.g. 1800 cm-1) indicates a 2-pulse TD 2D scan
                        if float(w1_arr[0]) > 100.0:
                            return "2d_time_domain"

                stem_low = p.stem.lower()
                if "freqdomain" in stem_low or "freq_domain" in stem_low:
                    return "2d_freq_domain"
                if "timedomain" in stem_low or "time_domain" in stem_low or "td_2d" in stem_low:
                    return "2d_time_domain"
                if "t2scan" in stem_low or "chirp" in stem_low:
                    return "shaper_t2_scan"

                if (
                    "t2" in preset_name
                    or "chirp" in preset_name
                    or "single pulse" in preset_name
                    or "1-pulse" in preset_name
                ):
                    return "shaper_t2_scan"

                if ("pp" in fast_mod or "scatter" in fast_mod) and shaper_form != 1:
                    return "shaper_t2_scan"
                if "2d" in fast_mod or domain_mode == "time_domain" or "time" in scan_mode:
                    return "2d_time_domain"

            return "other"
    except Exception:
        return "other"


def _load_calibrated_probe_csv_array(
    csv_path: Path, n_pix: int | None = None
) -> np.ndarray | None:
    """Parse a ``CalibratedProbe.csv`` vector (1D or 2-column ``[pixel, value]``).

    Returns a finite 1D ``float64`` array (matching ``n_pix`` when given), or
    ``None`` if parsing fails or the length mismatches.
    """
    raw: np.ndarray | None = None
    for skip in (0, 1):
        for delim in (",", None):
            try:
                raw = np.loadtxt(csv_path, delimiter=delim, dtype=np.float64, skiprows=skip)
                break
            except Exception:
                continue
        if raw is not None:
            break
    if raw is None:
        return None

    arr = np.asarray(raw, dtype=np.float64)
    if arr.ndim == 2 and arr.shape[1] == 2:
        if (n_pix is not None and arr.shape[0] == n_pix) or (n_pix is None and arr.shape[0] > 2):
            arr = arr[:, 1]
    arr = arr.ravel()
    if arr.size == 0 or not bool(np.all(np.isfinite(arr))):
        return None
    if n_pix is not None and arr.size != n_pix:
        return None
    return arr


def find_pymess_calibrated_probe_csv(
    path: str | PathLike, n_pix: int
) -> tuple[np.ndarray, Path, str, str] | None:
    """Locate a matching ``CalibratedProbe.csv`` for a PyMESS dataset file or folder.

    Returns ``(probe_array, csv_path, location_label, cal_level)`` in priority
    order (data folder -> calib -> Cal+Chirp -> root folder -> parent calib ->
    parent Cal+Chirp), or ``None`` if no matching file exists.
    """
    p = Path(path)
    folder = p.parent if (p.is_file() or p.suffix.lower() in (".h5", ".hdf5")) else p
    if not folder.is_dir():
        return None

    csv_candidates = [
        (folder / "CalibratedProbe.csv", "data folder", "datadir"),
        (folder / "calib" / "CalibratedProbe.csv", "calib folder", "datadir"),
        (folder / "Cal+Chirp" / "CalibratedProbe.csv", "Cal+Chirp folder", "datadir"),
        (folder.parent / "CalibratedProbe.csv", "root folder", "rootdir"),
        (folder.parent / "calib" / "CalibratedProbe.csv", "parent calib folder", "rootdir"),
        (folder.parent / "Cal+Chirp" / "CalibratedProbe.csv", "Cal+Chirp folder", "rootdir"),
    ]
    for cand, loc_label, cal_level in csv_candidates:
        if cand.is_file():
            arr = _load_calibrated_probe_csv_array(cand, n_pix=n_pix)
            if arr is not None:
                return arr, cand, loc_label, cal_level
    return None


def _is_physical_probe_axis(axis: np.ndarray | None) -> bool:
    """Return True when ``axis`` holds physical nm/cm-1 values rather than pixel indices."""
    if axis is None:
        return False
    arr = np.asarray(axis, dtype=np.float64).ravel()
    if arr.size < 2 or not bool(np.all(np.isfinite(arr))):
        return False
    diffs = np.diff(arr)
    if float(np.min(arr)) <= 2.0 and np.allclose(np.abs(diffs), 1.0, atol=5e-2):
        return False
    if float(np.min(arr)) < 100.0:
        return False
    return True


def _detect_pymess_probe_units(
    probe: np.ndarray, meta_dict: dict[str, str] | None = None
) -> tuple[str, str]:
    """Detect ``(unitsL, display_L)`` for a PyMESS probe axis."""
    arr = np.asarray(probe, dtype=np.float64).ravel()
    if arr.size == 0 or not _is_physical_probe_axis(arr):
        return "px", "px"

    probe_mean = float(np.nanmean(arr))
    if meta_dict and probe_mean <= 2000.0:
        cwn_str = str(meta_dict.get("spectrometer_cwn_cm1", "")).strip()
        cwl_str = str(meta_dict.get("spectrometer_cwl_nm", "")).strip()
        try:
            cwl_nm = float(cwl_str) if cwl_str else 0.0
        except (ValueError, TypeError):
            cwl_nm = 0.0
        if 850.0 <= cwl_nm <= 2000.0 and not cwn_str:
            return "nm", "nm"
        setup_str = f"{meta_dict.get('setup_id', '')} {meta_dict.get('setup_name', '')}".lower()
        if "nir" in setup_str:
            return "nm", "nm"

    if probe_mean > 1200.0:
        return "cm^{-1}", "cm-1"
    return "nm", "nm"


def _format_pymess_cal_source(
    cal_kind: str, cal_loc: str | None, display_L: str, unitsL: str
) -> str:
    """Build a human-readable calibration source string for PyMESS datasets."""
    if cal_kind == "csv":
        return f"CalibratedProbe.csv ({cal_loc})"
    if unitsL == "px" or cal_kind == "pixel":
        return "Uncalibrated pixel indices"
    if cal_kind == "embedded_csv":
        return f"Embedded CalibratedProbe.csv ({display_L})"
    if cal_kind == "dataset":
        return f"PyMESS spectral calibration ({display_L})"
    if cal_kind == "sibling":
        return f"PyMESS sibling HDF5 calibration ({display_L})"
    return "Uncalibrated pixel indices"


def _resolve_pymess_probe_axis(
    f: h5py.File,
    path: Path,
    n_pix: int,
    *,
    prefer_omega3: bool = False,
    default_zero_based: bool = False,
) -> tuple[np.ndarray, str, str | None, str | None]:
    """Resolve the probe spectral axis for any PyMESS HDF5 file.

    Priority order:
    1. External ``CalibratedProbe.csv`` (data folder -> calib -> Cal+Chirp -> parent dirs).
    2. Internal physical spectral axis dataset inside the ``.h5`` file.
    3. Sibling ``.h5`` file in the same directory with a valid physical axis.
    4. Uncalibrated pixel indices fallback.

    Returns ``(probe_axis, source_kind, cal_loc, cal_level)`` where ``source_kind``
    is one of ``'csv'``, ``'embedded_csv'``, ``'dataset'``, ``'sibling'``, or ``'pixel'``.
    """
    csv_match = find_pymess_calibrated_probe_csv(path, n_pix)
    if csv_match is not None:
        arr, _csv_path, loc_label, cal_level = csv_match
        return arr, "csv", loc_label, cal_level

    keys = (
        ("data/omega3_axis", "data/wavelengths", "2D_Spectra/scan_001/omega3_axis_cm1")
        if prefer_omega3
        else ("data/wavelengths", "data/omega3_axis", "2D_Spectra/scan_001/omega3_axis_cm1")
    )
    raw_uncal: np.ndarray | None = None
    meta_cal_src = (
        _pymess_attr_str(f["metadata"].attrs.get("probe_calibration_source", ""))
        if "metadata" in f
        else ""
    )
    for ds_key in keys:
        if ds_key in f:
            try:
                arr = np.asarray(f[ds_key], dtype=np.float64).squeeze()
                if arr.ndim == 1 and arr.size == n_pix and not np.all(np.isnan(arr)):
                    if _is_physical_probe_axis(arr):
                        ds_cal_src = _pymess_attr_str(f[ds_key].attrs.get("calibration_source", ""))
                        is_embedded = (
                            meta_cal_src == "CalibratedProbe.csv"
                            or ds_cal_src == "CalibratedProbe.csv"
                        )
                        return arr, ("embedded_csv" if is_embedded else "dataset"), None, None
                    if raw_uncal is None:
                        raw_uncal = arr
            except Exception:
                continue

    if path.parent.is_dir():
        try:
            for sib in sorted(path.parent.glob("*.h5")):
                if sib == path or not sib.is_file():
                    continue
                try:
                    with h5py.File(sib, "r") as sf:
                        for ds_key in ("data/omega3_axis", "data/wavelengths"):
                            if ds_key in sf:
                                arr = np.asarray(sf[ds_key], dtype=np.float64).squeeze()
                                if (
                                    arr.ndim == 1
                                    and arr.size == n_pix
                                    and not np.all(np.isnan(arr))
                                    and _is_physical_probe_axis(arr)
                                ):
                                    return arr, "sibling", None, None
                except Exception:
                    continue
        except Exception:
            pass

    if raw_uncal is not None:
        return raw_uncal, "pixel", None, None
    start = 0 if default_zero_based else 1
    return np.arange(start, start + n_pix, dtype=np.float64), "pixel", None, None


def _resolve_pymess_omega3_axis(
    f: h5py.File, path: Path, n_pix: int
) -> tuple[np.ndarray, str]:
    """Resolve the probe spectral axis (omega3 / wavelengths) for a PyMESS HDF5 file.

    Returns ``(probe_axis, source_kind)`` where ``source_kind`` is one of
    ``'csv'``, ``'dataset'``, ``'sibling'``, or ``'pixel'``.
    """
    probe, kind, _loc, _lvl = _resolve_pymess_probe_axis(
        f, path, n_pix, prefer_omega3=True, default_zero_based=False
    )
    return probe, ("dataset" if kind == "embedded_csv" else kind)


def _infer_pymess_h5_npixels(f: h5py.File) -> int:
    """Infer the probe detector pixel count from an open PyMESS or PyMORGAN HDF5 file."""
    if "delays" in f and "probe" in f and "data" not in f:
        if "Zavg_R" in f and isinstance(f["Zavg_R"], h5py.Dataset) and f["Zavg_R"].ndim >= 2:
            return int(f["Zavg_R"].shape[1])
        return int(f["probe"].size)

    if "data" in f and isinstance(f["data"], h5py.Group):
        dgrp = f["data"]
        for key in (
            "delta_A",
            "intensity",
            "interferograms_raw",
            "surface_absorptive",
            "interferograms_cube",
            "surface_absorptive_cube",
            "individual_scans",
            "probe_shots",
            "probe_spectrum",
        ):
            if key in dgrp and isinstance(dgrp[key], h5py.Dataset):
                ds = dgrp[key]
                if ds.ndim >= 2 and ds.shape[-1] > 1:
                    return int(ds.shape[-1])
                if ds.ndim == 1 and ds.size > 1:
                    return int(ds.size)

        if "slow_modulation" in dgrp and isinstance(dgrp["slow_modulation"], h5py.Group):
            sm_grp = dgrp["slow_modulation"]
            for key in sorted(sm_grp.keys()):
                ds = sm_grp[key]
                if isinstance(ds, h5py.Dataset) and ds.ndim >= 2 and ds.shape[-1] > 1:
                    return int(ds.shape[-1])

        if "signals" in dgrp and isinstance(dgrp["signals"], h5py.Group):
            sig_grp = dgrp["signals"]
            for key in sorted(sig_grp.keys()):
                ds = sig_grp[key]
                if isinstance(ds, h5py.Dataset) and ds.ndim >= 2 and ds.shape[-1] > 1:
                    return int(ds.shape[-1])

    for grp_name in ("scans", "2D_Spectra"):
        if grp_name in f and isinstance(f[grp_name], h5py.Group):
            grp = f[grp_name]
            for sk in sorted(grp.keys()):
                sgrp = grp[sk]
                if isinstance(sgrp, h5py.Group):
                    for key in ("interferograms_raw", "interferogram", "surface_absorptive"):
                        if key in sgrp and isinstance(sgrp[key], h5py.Dataset):
                            ds = sgrp[key]
                            if ds.ndim >= 2 and ds.shape[-1] > 1:
                                return int(ds.shape[-1])

    for axis_key in ("data/wavelengths", "data/omega3_axis", "2D_Spectra/scan_001/omega3_axis_cm1"):
        if axis_key in f and isinstance(f[axis_key], h5py.Dataset):
            ds = f[axis_key]
            if ds.ndim >= 1 and ds.size > 1:
                return int(ds.size)

    raise ValueError("Could not determine the probe pixel count from the HDF5 file.")


def embed_calibrated_probe_h5(
    h5_path: str | PathLike,
    csv_path: str | PathLike | None = None,
    *,
    backup_original: bool = True,
) -> dict[str, Any]:
    """Permanently embed a ``CalibratedProbe.csv`` probe axis inside an ``.h5`` dataset file.

    Supports PyMESS 1D (``pump_probe``, ``shaper_t2_scan``), PyMESS 2D (time-domain
    and frequency-domain), PyMESS calibration HDF5 files, and PyMORGAN native 1D
    HDF5 archives.
    """
    import json
    from datetime import datetime

    p = Path(h5_path)
    if not p.is_file():
        raise FileNotFoundError(f"HDF5 file not found: {h5_path}")
    if not h5py.is_hdf5(p):
        raise ValueError(f"File is not a valid HDF5 archive: {p.name}")

    subtype = classify_pymess_h5(p)
    with h5py.File(p, "r") as f_ro:
        is_native_pymorgan = "delays" in f_ro and "probe" in f_ro and "data" not in f_ro
        n_pix = _infer_pymess_h5_npixels(f_ro)
        meta_dict = (
            {str(k): _pymess_attr_str(v) for k, v in f_ro["metadata"].attrs.items()}
            if "metadata" in f_ro
            else {}
        )

    if csv_path is not None:
        resolved_csv = Path(csv_path)
        if not resolved_csv.is_file():
            raise FileNotFoundError(f"Calibration CSV file not found: {csv_path}")
        probe_arr = _load_calibrated_probe_csv_array(resolved_csv, n_pix=n_pix)
        if probe_arr is None:
            raw_arr = _load_calibrated_probe_csv_array(resolved_csv, n_pix=None)
            if raw_arr is None:
                raise ValueError(
                    f"Could not parse numeric calibration values from {resolved_csv.name}."
                )
            raise ValueError(
                f"Calibration length mismatch: {resolved_csv.name} has {raw_arr.size} values, "
                f"expected {n_pix} pixels for {p.name}."
            )
    else:
        csv_match = find_pymess_calibrated_probe_csv(p, n_pix)
        if csv_match is None:
            folder = p.parent
            cand_paths = [
                folder / "CalibratedProbe.csv",
                folder / "calib" / "CalibratedProbe.csv",
                folder / "Cal+Chirp" / "CalibratedProbe.csv",
                folder.parent / "CalibratedProbe.csv",
                folder.parent / "calib" / "CalibratedProbe.csv",
                folder.parent / "Cal+Chirp" / "CalibratedProbe.csv",
            ]
            for cand in cand_paths:
                if cand.is_file():
                    raw_arr = _load_calibrated_probe_csv_array(cand, n_pix=None)
                    if raw_arr is not None:
                        raise ValueError(
                            f"Found {cand} with {raw_arr.size} values, "
                            f"but {p.name} has {n_pix} pixels."
                        )
            raise FileNotFoundError(
                f"No CalibratedProbe.csv found for {p.name} (expected {n_pix} pixels)."
            )
        probe_arr, resolved_csv, _loc_label, _cal_level = csv_match

    unitsL, display_L = _detect_pymess_probe_units(probe_arr, meta_dict)
    cal_source = f"Embedded CalibratedProbe.csv ({display_L})"
    updated_keys: list[str] = []

    with h5py.File(p, "r+") as f:
        if is_native_pymorgan:
            if backup_original and "original_probe" not in f and "probe" in f:
                orig = np.asarray(f["probe"][:], dtype=np.float64)
                f.create_dataset("original_probe", data=orig, dtype=np.float64)

            if "probe" in f and isinstance(f["probe"], h5py.Dataset):
                if f["probe"].shape == probe_arr.shape and f["probe"].dtype == np.float64:
                    f["probe"][:] = probe_arr
                else:
                    del f["probe"]
                    f.create_dataset("probe", data=probe_arr, dtype=np.float64)
            else:
                f.create_dataset("probe", data=probe_arr, dtype=np.float64)
            updated_keys.append("probe")

            try:
                cur_units = json.loads(f.attrs.get("units_json", "{}"))
            except Exception:
                cur_units = {}
            cur_T = cur_units.get("T") or cur_units.get("unitsT_ltx", "ps")
            cur_Z = cur_units.get("Z") or cur_units.get("unitsZ", "x1E3")
            cur_units.update(hlp.units2dic(unitsL, cur_T, cur_Z))
            cur_units["cal_source"] = cal_source
            cur_units.pop("cal_level", None)
            serializable = _json_safe_units(cur_units)
            f.attrs["units_json"] = json.dumps(serializable)
            f.flush()
        else:
            is_2d_or_shaper_t2 = (
                subtype in ("shaper_t2_scan", "2d_time_domain", "2d_freq_domain")
                or ("data/omega3_axis" in f and "data/delays_fs" not in f)
                or "2D_Spectra" in f
            )
            target_keys: list[str] = []
            if is_2d_or_shaper_t2:
                target_keys.append("data/omega3_axis")
                if "data/wavelengths" in f:
                    target_keys.append("data/wavelengths")
                if "2D_Spectra" in f and isinstance(f["2D_Spectra"], h5py.Group):
                    for sk in sorted(f["2D_Spectra"].keys()):
                        sub_k = f"2D_Spectra/{sk}/omega3_axis_cm1"
                        if sub_k in f:
                            target_keys.append(sub_k)
            else:
                target_keys.append("data/wavelengths")
                if "data/omega3_axis" in f:
                    target_keys.append("data/omega3_axis")

            if backup_original:
                cal_grp = f.require_group("calibration")
                if "original_probe_axis" not in cal_grp:
                    for cand_k in target_keys:
                        if cand_k in f and isinstance(f[cand_k], h5py.Dataset):
                            orig = np.asarray(f[cand_k][()], dtype=np.float64).squeeze()
                            if orig.ndim == 1 and orig.size == n_pix and not np.all(np.isnan(orig)):
                                cal_grp.create_dataset(
                                    "original_probe_axis", data=orig, dtype=np.float64
                                )
                                break

            f.require_group("data")
            for key in target_keys:
                if key in f and isinstance(f[key], h5py.Dataset):
                    ds = f[key]
                    if ds.shape == probe_arr.shape and ds.dtype == np.float64:
                        ds[:] = probe_arr
                    else:
                        old_attrs = dict(ds.attrs)
                        del f[key]
                        ds = f.create_dataset(key, data=probe_arr, dtype=np.float64)
                        for ak, av in old_attrs.items():
                            try:
                                ds.attrs[ak] = av
                            except Exception:
                                pass
                else:
                    if key in f:
                        del f[key]
                    ds = f.create_dataset(key, data=probe_arr, dtype=np.float64)

                ds.attrs["units"] = display_L
                ds.attrs["calibration_source"] = "CalibratedProbe.csv"
                ds.attrs["calibration_file"] = resolved_csv.name
                updated_keys.append(key)

            meta_grp = f.require_group("metadata")
            meta_grp.attrs["probe_calibration_source"] = "CalibratedProbe.csv"
            meta_grp.attrs["probe_calibration_file"] = resolved_csv.name
            meta_grp.attrs["probe_calibration_unit"] = display_L
            meta_grp.attrs["probe_calibration_embedded_at"] = datetime.now().isoformat(
                timespec="seconds"
            )
            f.flush()

    return {
        "h5_path": p,
        "csv_path": resolved_csv,
        "probe": probe_arr,
        "unitsL": unitsL,
        "display_unit": display_L,
        "cal_source": cal_source,
        "datasets_updated": updated_keys,
    }


@register_dataset_file_filter("PyMESS_PP")
def _pymess_pp_is_file(path: Path | str) -> bool:
    """Verify if path is a valid PyMESS 1D pump-probe or shaper t2-scan HDF5 file."""
    return classify_pymess_h5(path) in ("pump_probe", "shaper_t2_scan")


@register_dataset_describer("PyMESS_PP")
def _pymess_pp_describe(path: Path) -> dict:
    """Selection metadata for PyMESS pump-probe and shaper t2-scan files."""
    p = Path(path)
    if not p.is_file() or p.suffix.lower() != ".h5":
        return {"n_spectra": 1, "n_slowmod": 1}
    try:
        subtype = classify_pymess_h5(p)
        with h5py.File(p, "r") as f:
            meta = {str(k): _pymess_attr_str(v) for k, v in f.get("metadata", {}).attrs.items()}
            is_slow_mod = str(meta.get("slow_modulation_enabled", "False")).lower() in ("true", "1")
            k_slow = int(meta.get("slow_modulation_num_states", 1)) if is_slow_mod else 1
            raw_state_names = meta.get("slow_modulation_state_names", "")
            state_names = (
                [s.strip() for s in str(raw_state_names).split(",") if s.strip()]
                if raw_state_names
                else []
            )
            if "data/slow_modulation" in f and isinstance(f["data/slow_modulation"], h5py.Group):
                sm_grp = f["data/slow_modulation"]
                st_ds_keys = sorted(
                    [
                        k
                        for k in sm_grp.keys()
                        if k.startswith("state_")
                        and not k.endswith("_individual_scans")
                        and isinstance(sm_grp[k], h5py.Dataset)
                    ]
                )
                if len(st_ds_keys) >= 2:
                    k_slow = max(k_slow, len(st_ds_keys))
                    if not state_names or len(state_names) != len(st_ds_keys):
                        state_names = [re.sub(r"^state_\d+_", "", k) or k for k in st_ds_keys]
                elif (
                    "delta_A_parallel" in sm_grp
                    and "delta_A_perpendicular" in sm_grp
                ):
                    k_slow = max(k_slow, 2)
                    if not state_names:
                        state_names = ["Parallel", "Perpendicular"]

            for grp_name in ("scans", "data"):
                if grp_name in f and isinstance(f[grp_name], h5py.Group):
                    st_keys = sorted(
                        [
                            k
                            for k in f[grp_name].keys()
                            if k.startswith("state_")
                            and not k.endswith("_individual_scans")
                        ]
                    )
                    if len(st_keys) >= 2:
                        k_slow = max(k_slow, len(st_keys))
                        if not state_names:
                            state_names = [
                                _pymess_attr_str(f[grp_name][k].attrs.get("state_name", k))
                                for k in st_keys
                            ]

            if k_slow <= 1 and "data/signals" in f and isinstance(f["data/signals"], h5py.Group):
                sig_grp = f["data/signals"]
                sig_keys = sorted(
                    [
                        k
                        for k in sig_grp.keys()
                        if k.startswith("signal_")
                        and not k.endswith("_noise")
                        and isinstance(sig_grp[k], h5py.Dataset)
                    ]
                )
                if len(sig_keys) >= 2:
                    k_slow = len(sig_keys)
                    state_names = [
                        _pymess_attr_str(sig_grp[k].attrs.get("label", k))
                        for k in sig_keys
                    ]

            g_val = 1.0
            for g_key in ("g_factor", "G_factor", "gfactor"):
                if g_key in meta:
                    try:
                        g_val = float(meta[g_key])
                        break
                    except (ValueError, TypeError):
                        pass

            return {
                "n_spectra": 1,
                "n_slowmod": max(1, k_slow),
                "state_names": state_names,
                "is_pymess": True,
                "pymess_subtype": subtype,
                "g_factor": g_val,
            }
    except Exception:
        return {"n_spectra": 1, "n_slowmod": 1}


def _pymess_parse_float(val: Any) -> float | None:
    """Parse an HDF5 attribute into a finite float, or ``None`` if empty/invalid."""
    if val is None:
        return None
    s = _pymess_attr_str(val).strip()
    if not s or s.lower() in ("none", "nan", "inf", "-inf", "+inf"):
        return None
    try:
        x = float(s)
    except (ValueError, TypeError):
        return None
    return x if np.isfinite(x) else None


def _pymess_parse_int(val: Any) -> int | None:
    """Parse an HDF5 attribute into an integer, or ``None`` if empty/invalid."""
    x = _pymess_parse_float(val)
    if x is None:
        return None
    r = round(x)
    return int(r) if abs(x - r) < 1e-9 else int(x)


def _pymess_parse_bool(val: Any) -> bool | None:
    """Parse an HDF5 boolean/string attribute, returning ``None`` if unrecognized."""
    if val is None:
        return None
    if isinstance(val, (bool, np.bool_)):
        return bool(val)
    s = _pymess_attr_str(val).strip().lower()
    if s in ("true", "1", "yes", "on"):
        return True
    if s in ("false", "0", "no", "off"):
        return False
    return None


def _pymess_format_rep_rate(hz: float) -> str:
    """Format laser repetition rate in Hz or kHz."""
    if hz >= 1000.0:
        return f"{hz / 1000.0:g} kHz"
    return f"{hz:g} Hz"


def _pymess_format_timestamp(meta_dict: dict[str, str]) -> str:
    """Format PyMESS ``timestamp`` or ``date``/``time_hhmmss`` into ``YYYY-MM-DD HH:MM:SS``."""
    ts = str(meta_dict.get("timestamp", "") or "").strip()
    if re.fullmatch(r"\d{8}_\d{6}", ts):
        d, t = ts[:8], ts[9:]
        return f"{d[:4]}-{d[4:6]}-{d[6:8]} {t[:2]}:{t[2:4]}:{t[4:6]}"
    date_s = str(meta_dict.get("date", "") or "").strip()
    time_s = str(meta_dict.get("time_hhmmss", "") or "").strip()
    if re.fullmatch(r"\d{8}", date_s):
        d_fmt = f"{date_s[:4]}-{date_s[4:6]}-{date_s[6:8]}"
        if re.fullmatch(r"\d{6}", time_s):
            return f"{d_fmt} {time_s[:2]}:{time_s[2:4]}:{time_s[4:6]}"
        return d_fmt
    return ts


def _extract_pymess_metadata_bundle(
    f: h5py.File,
) -> tuple[dict[str, str], dict[str, str], dict[str, str], list[int] | None]:
    """Extract PyMESS ``metadata``, ``shaper``, ``fast_modulation`` attrs and ``t2_n_batches``."""
    meta_dict: dict[str, str] = {}
    if "metadata" in f:
        for k, v in f["metadata"].attrs.items():
            meta_dict[str(k)] = _pymess_attr_str(v)

    shaper_dict: dict[str, str] = {}
    if "metadata/shaper" in f and isinstance(f["metadata/shaper"], h5py.Group):
        for k, v in f["metadata/shaper"].attrs.items():
            shaper_dict[str(k)] = _pymess_attr_str(v)
    elif "2D_Spectra" in f and isinstance(f["2D_Spectra"], h5py.Group):
        for sk in sorted(f["2D_Spectra"].keys()):
            sgrp = f["2D_Spectra"][sk]
            if (
                isinstance(sgrp, h5py.Group)
                and "shaper" in sgrp
                and isinstance(sgrp["shaper"], h5py.Group)
            ):
                for k, v in sgrp["shaper"].attrs.items():
                    shaper_dict[str(k)] = _pymess_attr_str(v)
                break

    fast_mod_dict: dict[str, str] = {}
    if "metadata/fast_modulation" in f and isinstance(f["metadata/fast_modulation"], h5py.Group):
        for k, v in f["metadata/fast_modulation"].attrs.items():
            fast_mod_dict[str(k)] = _pymess_attr_str(v)

    t2_n_batches: list[int] | None = None
    if "data/t2_n_batches" in f and isinstance(f["data/t2_n_batches"], h5py.Dataset):
        try:
            arr = np.asarray(f["data/t2_n_batches"][:]).ravel()
            vals = [
                int(round(float(x)))
                for x in arr
                if np.isfinite(float(x)) and int(round(float(x))) > 0
            ]
            if vals:
                t2_n_batches = vals
        except Exception:
            pass
    if t2_n_batches is None and meta_dict.get("t2_n_batches_csv"):
        vals = []
        for item in str(meta_dict["t2_n_batches_csv"]).split(","):
            iv = _pymess_parse_int(item)
            if iv is not None and iv > 0:
                vals.append(iv)
        if vals:
            t2_n_batches = vals

    return meta_dict, shaper_dict, fast_mod_dict, t2_n_batches


def _format_pymess_sample_info(
    meta_dict: dict[str, str],
    *,
    mode: str,
    shaper_attrs: dict[str, Any] | None = None,
    fast_mod_attrs: dict[str, Any] | None = None,
    t2_n_batches: Sequence[int] | None = None,
    is_slow_mod: bool = False,
    k_slow: int = 1,
    state_names: Sequence[str] | None = None,
    w0_cm1: float | None = None,
    n_t2: int | None = None,
) -> tuple[str, str]:
    """Build consistent ``(compact_info, full_info)`` summaries from PyMESS HDF5 metadata."""
    meta = {str(k): _pymess_attr_str(v).strip() for k, v in (meta_dict or {}).items()}
    shaper = {str(k): _pymess_attr_str(v).strip() for k, v in (shaper_attrs or {}).items()}
    fast_mod = {str(k): _pymess_attr_str(v).strip() for k, v in (fast_mod_attrs or {}).items()}

    compact: list[str] = []

    # 1. Mode (non-standard modes)
    if mode == "shaper_t2_scan":
        compact.append("Mode: Shaper t\u2082 Scan (2D tab)")
    elif mode == "2d_freq_domain":
        compact.append("Mode: Frequency-Domain 2D")
    elif mode == "2d_time_domain":
        if w0_cm1 is not None and np.isfinite(w0_cm1):
            compact.append(f"Mode: Time-Domain 2D (\u03c9\u2080 = {w0_cm1:.1f} cm\u207b\u00b9)")
        else:
            compact.append("Mode: Time-Domain 2D")

    # 2-4. Sample, Solvent & Sample Details
    sample_id = meta.get("sample_id", "")
    if sample_id and sample_id.lower() != "none":
        compact.append(f"Sample: {sample_id}")

    solvent = meta.get("solvent", "")
    if solvent and solvent.lower() != "none":
        compact.append(f"Solvent: {solvent}")

    sample_details: list[str] = []
    conc = meta.get("concentration_od", "")
    if conc and conc.lower() != "none":
        sample_details.append(f"OD {conc}")
    pathlen = meta.get("cell_pathlength", "")
    if pathlen and pathlen.lower() != "none":
        sample_details.append(f"Path {pathlen}")
    temp = meta.get("temperature", "")
    if temp and temp.lower() != "none":
        sample_details.append(f"Temp {temp}")
    if sample_details:
        compact.append(f"Sample Details: {' \u00b7 '.join(sample_details)}")

    # 5. Acquisition (Nscans x Nbatches x Nshots @ rep_rate)
    acq_summary = meta.get("acquisition_summary", "")
    n_scans = _pymess_parse_int(meta.get("num_scans"))
    if n_scans is None or n_scans <= 0:
        m_sc = re.search(r"(\d+)\s*scans?", acq_summary, flags=re.IGNORECASE)
        if m_sc:
            n_scans = int(m_sc.group(1))
        else:
            n_scans = _pymess_parse_int(meta.get("num_scans_completed"))
    if n_scans is not None and n_scans <= 0:
        n_scans = None

    n_shots = _pymess_parse_int(meta.get("shots_per_batch"))
    if n_shots is None or n_shots <= 0:
        m_sh = re.search(r"(\d+)\s*shots?", acq_summary, flags=re.IGNORECASE)
        n_shots = int(m_sh.group(1)) if m_sh else None
    if n_shots is not None and n_shots <= 0:
        n_shots = None

    batch_vals: list[int] = [int(b) for b in (t2_n_batches or []) if int(b) > 0]
    if not batch_vals and meta.get("t2_n_batches_csv"):
        for item in meta["t2_n_batches_csv"].split(","):
            iv = _pymess_parse_int(item)
            if iv is not None and iv > 0:
                batch_vals.append(iv)

    batch_part = ""
    if mode == "pump_probe":
        nb = _pymess_parse_int(meta.get("num_batches"))
        if nb is None or nb <= 0:
            m_b = re.search(r"(\d+)\s*batch(?:es)?", acq_summary, flags=re.IGNORECASE)
            nb = int(m_b.group(1)) if m_b else None
        if nb is not None and nb > 0:
            batch_part = f"{nb} batch" if nb == 1 else f"{nb} batches"
    elif mode in ("shaper_t2_scan", "2d_time_domain", "2d_freq_domain"):
        if batch_vals:
            if len(set(batch_vals)) == 1:
                b = batch_vals[0]
                per_t2 = mode.startswith("2d_") and (
                    len(batch_vals) > 1 or (n_t2 is not None and n_t2 > 1)
                )
                suffix = "/t\u2082" if per_t2 else ""
                batch_part = f"{b} batch{'' if b == 1 else 'es'}{suffix}"
            else:
                batch_part = f"{min(batch_vals)}\u2013{max(batch_vals)} batches/t\u2082"
        else:
            nb = _pymess_parse_int(meta.get("num_batches"))
            if nb is not None and nb > 0:
                per_t2 = mode.startswith("2d_") and (n_t2 is not None and n_t2 > 1)
                suffix = "/t\u2082" if per_t2 else ""
                batch_part = f"{nb} batch{'' if nb == 1 else 'es'}{suffix}"
            else:
                m_b = re.search(r"(\d+)\s*batch(?:es)?", acq_summary, flags=re.IGNORECASE)
                if m_b:
                    nb = int(m_b.group(1))
                    if nb > 1 or (nb == 1 and mode == "shaper_t2_scan"):
                        batch_part = f"{nb} batch" if nb == 1 else f"{nb} batches"

    rep_hz = _pymess_parse_float(meta.get("rep_rate_hz"))
    rep_str = _pymess_format_rep_rate(rep_hz) if (rep_hz is not None and rep_hz > 0) else ""

    acq_parts: list[str] = []
    if n_scans is not None:
        acq_parts.append(f"{n_scans} scan" if n_scans == 1 else f"{n_scans} scans")
    if batch_part:
        acq_parts.append(batch_part)
    if n_shots is not None:
        acq_parts.append(f"{n_shots} shot" if n_shots == 1 else f"{n_shots} shots")
    if acq_parts and rep_str:
        compact.append(f"Acquisition: {' \u00d7 '.join(acq_parts)} @ {rep_str}")
    elif acq_parts:
        compact.append(f"Acquisition: {' \u00d7 '.join(acq_parts)}")
    elif rep_str:
        compact.append(f"Acquisition: {rep_str}")

    # 6. Scan mode & noise-weighted averaging (1D pump-probe)
    scan_mode = meta.get("scan_mode", "")
    noise_w = _pymess_parse_bool(meta.get("noise_weighted"))
    if mode == "pump_probe":
        if scan_mode:
            suffix = " (noise-weighted)" if noise_w is True else ""
            compact.append(f"Scan Mode: {scan_mode}{suffix}")
        elif noise_w is True:
            compact.append("Averaging: Noise-weighted")

    # 7. Pump wavelength / wavenumber & power (skip zero/unset values)
    pump_wl = _pymess_parse_float(meta.get("pump_wl_nm") or meta.get("pump_wavelength_nm"))
    pump_wn = _pymess_parse_float(meta.get("pump_wn_cm1"))
    pump_pwr = _pymess_parse_float(meta.get("pump_power_mw") or meta.get("pump_power"))
    pump_pwr_unit = meta.get("pump_power_unit", "") or "mW"
    pump_source = meta.get("pump_source", "").lower()
    prefer_wn = ("cm" in pump_source) or ("\u1e7d" in pump_source)

    pump_parts: list[str] = []
    if prefer_wn and pump_wn is not None and pump_wn > 0:
        pump_parts.append(f"{pump_wn:g} cm\u207b\u00b9")
    elif pump_wl is not None and pump_wl > 0:
        pump_parts.append(f"{pump_wl:.1f} nm")
    elif pump_wn is not None and pump_wn > 0:
        pump_parts.append(f"{pump_wn:g} cm\u207b\u00b9")
    if pump_pwr is not None and pump_pwr > 0:
        pump_parts.append(f"{pump_pwr:g} {pump_pwr_unit}")
    if pump_parts:
        compact.append(f"Pump: {', '.join(pump_parts)}")

    # 8. Polarization, Waveplates & Slow Mod / States
    pump_pol = meta.get("pump_polarization", "")
    probe_pol = meta.get("probe_polarization", "")
    if pump_pol and probe_pol:
        compact.append(f"Polarization: Pump {pump_pol}, Probe {probe_pol}")
    elif pump_pol:
        compact.append(f"Pump Polarization: {pump_pol}")
    elif probe_pol:
        compact.append(f"Probe Polarization: {probe_pol}")

    wp_pos = meta.get("waveplate_positions", "")
    if wp_pos:
        compact.append(f"Waveplates: {wp_pos}")

    if mode in ("pump_probe", "shaper_t2_scan") and is_slow_mod:
        cadence = meta.get("slow_modulation_cadence", "") or "unknown cadence"
        compact.append(f"Slow Mod: {k_slow} states ({cadence})")
    elif mode.startswith("2d_") and state_names:
        compact.append(f"States: {', '.join(str(s) for s in state_names)}")

    # 9. Fast Modulation
    fast_mod_str = meta.get("fast_modulation", "") or fast_mod.get("preset_name", "") or fast_mod.get("preset_id", "")
    if fast_mod_str:
        compact.append(f"Fast Mod: {fast_mod_str}")

    # 10. Pulse Shaper (compact)
    sh_mode_low = shaper.get("mode", "").lower()
    sh_sub_low = shaper.get("shaper_mode", "").lower()
    is_fd_shaper = (mode == "2d_freq_domain") or sh_mode_low.startswith("freq") or sh_sub_low.startswith("freq")
    if mode in ("shaper_t2_scan", "2d_time_domain", "2d_freq_domain") and shaper:
        sh_parts: list[str] = []
        n_frames = _pymess_parse_int(shaper.get("num_frames"))
        pc = _pymess_parse_int(shaper.get("phase_cycle"))
        mask_len = _pymess_parse_int(shaper.get("mask_sequence_length"))
        amp = _pymess_parse_float(shaper.get("amplitude"))

        if is_fd_shaper:
            shape_name = shaper.get("shape_name", "")
            width = _pymess_parse_float(shaper.get("width"))
            unit_name = shaper.get("unit_name", "").replace("cm-1", "cm\u207b\u00b9")
            if shape_name:
                if width is not None and width > 0:
                    w_txt = f"{width:g} {unit_name}".strip()
                    sh_parts.append(f"{shape_name} {w_txt}")
                else:
                    sh_parts.append(shape_name)
            if n_frames is not None and n_frames > 0:
                sh_parts.append(f"{n_frames}-fr PC" if pc == 1 else f"{n_frames}-fr")
            if mask_len is not None and mask_len > 0:
                sh_parts.append(f"{mask_len} masks")
            if amp is not None and amp > 0:
                sh_parts.append(f"{amp:g}% amp")
        else:
            pulse_form = shaper.get("pulse_form", "")
            if pulse_form:
                sh_parts.append(pulse_form)
            if n_frames is not None and n_frames > 0:
                sh_parts.append(f"{n_frames}-fr PC" if pc == 1 else f"{n_frames}-fr")
            if mask_len is not None and mask_len > 0:
                sh_parts.append(f"{mask_len} masks")
            carrier_wn = _pymess_parse_float(shaper.get("carrier_wavenumber_cm1"))
            if carrier_wn is not None and carrier_wn > 0:
                if carrier_wn > 500 or abs(carrier_wn - round(carrier_wn)) < 0.05:
                    sh_parts.append(f"{carrier_wn:.0f} cm\u207b\u00b9")
                else:
                    sh_parts.append(f"{carrier_wn:g} cm\u207b\u00b9")
            if amp is not None and amp > 0:
                sh_parts.append(f"{amp:g}% amp")
            corr_flags: list[str] = []
            if _pymess_parse_int(shaper.get("bragg_correct")) == 1:
                corr_flags.append("Bragg")
            if _pymess_parse_int(shaper.get("linear_correction")) == 1:
                corr_flags.append("Lin")
            gvd = _pymess_parse_float(shaper.get("dispersion_gvd_fs2"))
            tod = _pymess_parse_float(shaper.get("dispersion_tod_fs3"))
            fod = _pymess_parse_float(shaper.get("dispersion_fod_fs4"))
            if _pymess_parse_int(shaper.get("dispersion_correct")) == 1 and any(
                v is not None and v != 0.0 for v in (gvd, tod, fod)
            ):
                corr_flags.append("Disp")
            if corr_flags:
                sh_parts.append("/".join(corr_flags))
        if sh_parts:
            compact.append(f"Shaper: {' \u00b7 '.join(sh_parts)}")

    # 11. Spectrometer
    spec_sum = meta.get("spectrometer_summary", "")
    if spec_sum:
        compact.append(f"Spectrometer: {spec_sum}")
    else:
        spec_parts: list[str] = []
        spec_cwn = _pymess_parse_float(meta.get("spectrometer_cwn_cm1"))
        spec_cwl = _pymess_parse_float(meta.get("spectrometer_cwl_nm"))
        if spec_cwn is not None and spec_cwn > 0 and spec_cwl is not None and spec_cwl > 0:
            spec_parts.append(f"{spec_cwn:.1f} cm\u207b\u00b9 ({spec_cwl:.0f} nm)")
        elif spec_cwn is not None and spec_cwn > 0:
            spec_parts.append(f"{spec_cwn:.1f} cm\u207b\u00b9")
        elif spec_cwl is not None and spec_cwl > 0:
            spec_parts.append(f"{spec_cwl:.1f} nm")
        spec_gr = meta.get("spectrometer_grating", "")
        if spec_gr:
            spec_parts.append(spec_gr)
        spec_slit = _pymess_parse_float(meta.get("spectrometer_slit_um"))
        if spec_slit is not None and spec_slit > 0:
            spec_parts.append(f"Slit {spec_slit:g} \u00b5m")
        if spec_parts:
            compact.append(f"Spectrometer: {' \u00b7 '.join(spec_parts)}")

    # 12. Referencing / B-matrix
    dis_ref = _pymess_parse_bool(meta.get("disable_referencing"))
    use_b = _pymess_parse_bool(meta.get("use_b_matrix"))
    b_mode = meta.get("b_matrix_update_mode", "")
    if dis_ref is True:
        compact.append("Referencing: Disabled")
    elif use_b is True:
        compact.append(f"Referencing: B-matrix ({b_mode})" if b_mode else "Referencing: B-matrix On")
    elif use_b is False:
        compact.append("Referencing: Standard (no B-matrix)")

    # 13. Stage (pump-probe)
    if mode == "pump_probe":
        stage_id = meta.get("stage_id", "")
        stage_t0 = _pymess_parse_float(meta.get("stage_t0_mm"))
        if stage_id and stage_t0 is not None:
            compact.append(f"Stage: {stage_id} (t\u2080 = {stage_t0:g} mm)")
        elif stage_id:
            compact.append(f"Stage: {stage_id}")
        elif stage_t0 is not None:
            compact.append(f"Stage t\u2080: {stage_t0:g} mm")

    # 14. Setup short ID & PyMESS version
    raw_setup_id = meta.get("setup_id", "")
    raw_setup_name = meta.get("setup_name", "")
    setup_short = ""
    if raw_setup_id and raw_setup_id.lower() not in ("setup_unknown", "unknown"):
        setup_short = raw_setup_id
    elif raw_setup_name and raw_setup_name.lower() != "ultrafast spectroscopy setup":
        setup_short = raw_setup_name

    ver = meta.get("pymess_version", "").lstrip("vV")
    if setup_short and ver:
        compact.append(f"Setup: {setup_short} (PyMESS v{ver})")
    elif setup_short:
        compact.append(f"Setup: {setup_short}")
    elif ver:
        compact.append(f"PyMESS: v{ver}")

    # 15. Comments
    comments = meta.get("comments", "")
    if comments and comments.lower() != "none":
        compact.append(f"Comments: {comments}")

    # ------------------------------------------------------------------ #
    # Extended ("show all available info") metadata lines                 #
    # ------------------------------------------------------------------ #
    extra: list[str] = []

    preset_name = meta.get("preset_name", "")
    if preset_name:
        extra.append(f"Preset: {preset_name}")
    exp_mode = meta.get("experiment_mode", "")
    if exp_mode:
        extra.append(f"Experiment Mode: {exp_mode}")
    if mode != "pump_probe":
        if scan_mode:
            suffix = " (noise-weighted)" if noise_w is True else ""
            extra.append(f"Scan Mode: {scan_mode}{suffix}")
        elif noise_w is True:
            extra.append("Averaging: Noise-weighted")

    batches_mode = meta.get("n_batches_mode", "")
    if batches_mode:
        extra.append(f"Batches Mode: {batches_mode}")
    if len(batch_vals) > 1:
        extra.append(f"Batches per t\u2082: {', '.join(str(b) for b in batch_vals)}")
    tot_b = _pymess_parse_int(meta.get("total_batches_per_scan"))
    if tot_b is not None and tot_b > 0:
        extra.append(f"Total Batches/Scan: {tot_b}")

    save_as = meta.get("save_as", "")
    sig_type = meta.get("signal_type", "")
    sig_unit = meta.get("signal_unit", "")
    if save_as:
        extra.append(f"Signal: {save_as}")
    elif sig_type:
        extra.append(f"Signal: {sig_type} ({sig_unit})" if sig_unit else f"Signal: {sig_type}")

    abs_formula = meta.get("absorbance_formula", "")
    if abs_formula:
        extra.append(f"Absorbance Formula: {abs_formula}")

    if fast_mod:
        cyc = _pymess_parse_int(fast_mod.get("cycle_length"))
        fm_desc = fast_mod.get("description", "")
        fm_inv = _pymess_parse_bool(fast_mod.get("invert_pp_signal"))
        if cyc is not None or fm_desc:
            fm_txt = f"{cyc} shots" if cyc is not None else ""
            if fm_desc:
                fm_txt = f"{fm_txt} \u2014 {fm_desc}" if fm_txt else fm_desc
            if fm_inv is True:
                fm_txt += " (inverted)"
            extra.append(f"Fast Mod Cycle: {fm_txt}")

    slow_enabled = is_slow_mod or (_pymess_parse_bool(meta.get("slow_modulation_enabled")) is True)
    if slow_enabled:
        sm_chan = meta.get("slow_modulation_channel", "")
        sm_type = meta.get("slow_modulation_mod_type", "")
        sm_names = meta.get("slow_modulation_state_names", "")
        if sm_chan or sm_type:
            ch_txt = f"{sm_chan} ({sm_type})" if (sm_chan and sm_type) else (sm_chan or sm_type)
            extra.append(f"Slow Mod Channel: {ch_txt}")
        if sm_names:
            extra.append(f"Slow Mod States: {sm_names}")

    t2_stage = meta.get("t2_stage_id", "")
    t1_stage = meta.get("t1_stage_id", "")
    linked_stage = meta.get("linked_stage_id", "")
    stage_sum = meta.get("stage_summary", "")
    if t2_stage:
        extra.append(f"Stage (t\u2082): {t2_stage}")
    if t1_stage:
        extra.append(f"Stage (t\u2081): {t1_stage}")
    if linked_stage:
        extra.append(f"Linked Stage: {linked_stage}")
    if stage_sum:
        extra.append(f"Stage Summary: {stage_sum}")
    rel_del = _pymess_parse_float(meta.get("relative_delay_fs"))
    if rel_del is not None and rel_del != 0.0:
        extra.append(f"Relative Delay: {rel_del:g} fs")
    cont_ori = meta.get("contour_orientation", "")
    if cont_ori:
        extra.append(f"Contour Orientation: {cont_ori}")

    if shaper:
        sh_m_parts = [
            p for p in (shaper.get("mode", ""), shaper.get("shaper_mode", ""), shaper.get("pulse_form", "")) if p
        ]
        if sh_m_parts:
            extra.append(f"Shaper Mode: {' / '.join(sh_m_parts)}")

        final_fs = _pymess_parse_float(shaper.get("final_fs"))
        step_fs = _pymess_parse_float(shaper.get("step_fs"))
        if not is_fd_shaper and final_fs is not None and final_fs > 0 and step_fs is not None and step_fs > 0:
            extra.append(f"Shaper t\u2081: 0\u2013{final_fs:g} fs (\u0394t\u2081 = {step_fs:g} fs)")

        rf_eff = _pymess_parse_float(
            shaper.get("effective_rotating_frame_cm1") or shaper.get("rotating_frame_cm1")
        )
        rf_scan = _pymess_parse_float(shaper.get("rotating_frame_scanned_cm1"))
        rf_fix = _pymess_parse_float(shaper.get("rotating_frame_fixed_cm1"))
        if not is_fd_shaper and any(v is not None for v in (rf_eff, rf_scan, rf_fix)):
            rf_str = f"eff {rf_eff:g} cm\u207b\u00b9" if rf_eff is not None else ""
            rf_split = []
            if rf_scan is not None:
                rf_split.append(f"scanned {rf_scan:g}")
            if rf_fix is not None:
                rf_split.append(f"fixed {rf_fix:g}")
            if rf_split:
                rf_str = f"{rf_str} ({', '.join(rf_split)} cm\u207b\u00b9)".strip()
            if rf_str:
                extra.append(f"Rotating Frame: {rf_str}")

        if is_fd_shaper:
            f_first = _pymess_parse_float(shaper.get("first"))
            f_last = _pymess_parse_float(shaper.get("last"))
            f_bins = _pymess_parse_int(shaper.get("num_freq_bins"))
            f_unit = shaper.get("unit_name", "").replace("cm-1", "cm\u207b\u00b9")
            if f_first is not None and f_last is not None and f_bins is not None and f_bins > 1:
                u_txt = f" {f_unit}" if f_unit else ""
                extra.append(f"Shaper Window: {f_first:g}\u2013{f_last:g}{u_txt} ({f_bins} bins)")
            shape_nm = shaper.get("shape_name", "")
            f_width = _pymess_parse_float(shaper.get("width"))
            if shape_nm:
                if f_width is not None and f_width > 0:
                    w_txt = f"{f_width:g} {f_unit}".strip()
                    extra.append(f"Shaper Pulse: {shape_nm} (width {w_txt})")
                else:
                    extra.append(f"Shaper Pulse: {shape_nm}")

        cyc_parts: list[str] = []
        nf = _pymess_parse_int(shaper.get("num_frames"))
        if nf is not None and nf > 0:
            cyc_parts.append(f"{nf} frames")
        pc = _pymess_parse_int(shaper.get("phase_cycle"))
        if pc is not None:
            cyc_parts.append(f"phase cycle {'On' if pc == 1 else 'Off'}")
        ch = _pymess_parse_int(shaper.get("chop"))
        if ch is not None:
            cyc_parts.append(f"chop {'On' if ch == 1 else 'Off'}")
        ml = _pymess_parse_int(shaper.get("mask_sequence_length"))
        if ml is not None and ml > 0:
            cyc_parts.append(f"{ml} masks")
        dr = _pymess_parse_int(shaper.get("direction"))
        if dr is not None:
            cyc_parts.append(f"dir {dr}")
        if cyc_parts:
            extra.append(f"Shaper Cycling: {', '.join(cyc_parts)}")

        c_wn = _pymess_parse_float(shaper.get("carrier_wavenumber_cm1"))
        c_mhz = _pymess_parse_float(shaper.get("carrier_frequency_mhz"))
        amp = _pymess_parse_float(shaper.get("amplitude"))
        p_amp = _pymess_parse_float(shaper.get("peak_amplitude"))
        car_parts: list[str] = []
        if c_wn is not None and c_wn > 0:
            c_txt = f"{c_wn:.1f} cm\u207b\u00b9"
            if c_mhz is not None and c_mhz > 0:
                c_txt += f" ({c_mhz:g} MHz)"
            car_parts.append(c_txt)
        if amp is not None and amp > 0:
            a_txt = f"amp {amp:g}%"
            if p_amp is not None and p_amp > 0:
                a_txt += f" (peak {p_amp:g}%)"
            car_parts.append(a_txt)
        if car_parts:
            extra.append(f"Shaper Carrier: {', '.join(car_parts)}")

        bc = _pymess_parse_int(shaper.get("bragg_correct"))
        bc_pct = _pymess_parse_float(shaper.get("bragg_correction_pct"))
        lc = _pymess_parse_int(shaper.get("linear_correction"))
        dc = _pymess_parse_int(shaper.get("dispersion_correct"))
        corr_det: list[str] = []
        if bc is not None:
            bc_txt = f"Bragg {'On' if bc == 1 else 'Off'}"
            if bc == 1 and bc_pct is not None:
                bc_txt += f" ({bc_pct:g}%)"
            corr_det.append(bc_txt)
        if lc is not None:
            corr_det.append(f"Linear {'On' if lc == 1 else 'Off'}")
        if dc is not None:
            corr_det.append(f"Dispersion {'On' if dc == 1 else 'Off'}")
        if corr_det:
            extra.append(f"Shaper Corrections: {', '.join(corr_det)}")

        d_lam = _pymess_parse_float(shaper.get("dispersion_lambda_nm"))
        gvd = _pymess_parse_float(shaper.get("dispersion_gvd_fs2"))
        tod = _pymess_parse_float(shaper.get("dispersion_tod_fs3"))
        fod = _pymess_parse_float(shaper.get("dispersion_fod_fs4"))
        any_disp_nz = any(v is not None and v != 0.0 for v in (gvd, tod, fod))
        if (dc == 1 or any_disp_nz) and any(v is not None for v in (d_lam, gvd, tod, fod)):
            d_parts: list[str] = []
            if d_lam is not None and d_lam > 0:
                d_parts.append(f"\u03bb\u2080 = {d_lam:g} nm")
            if gvd is not None:
                d_parts.append(f"GVD = {gvd:g} fs\u00b2")
            if tod is not None:
                d_parts.append(f"TOD = {tod:g} fs\u00b3")
            if fod is not None:
                d_parts.append(f"FOD = {fod:g} fs\u2074")
            if d_parts:
                extra.append(f"Shaper Dispersion: {', '.join(d_parts)}")

        s_mhz = _pymess_parse_float(shaper.get("sampling_frequency_mhz"))
        l_samp = _pymess_parse_int(shaper.get("length_samples"))
        if (s_mhz is not None and s_mhz > 0) or (l_samp is not None and l_samp > 0):
            sp_parts = []
            if s_mhz is not None and s_mhz > 0:
                sp_parts.append(f"{s_mhz:g} MHz")
            if l_samp is not None and l_samp > 0:
                sp_parts.append(f"{l_samp} samples")
            extra.append(f"Shaper Sampling: {', '.join(sp_parts)}")

        p1 = _pymess_parse_float(shaper.get("calibration_p1"))
        p2 = _pymess_parse_float(shaper.get("calibration_p2"))
        p3 = _pymess_parse_float(shaper.get("calibration_p3"))
        if p1 is not None and p2 is not None and p3 is not None:
            extra.append(f"Shaper Calibration: p\u2081={p1:g}, p\u2082={p2:g}, p\u2083={p3:g}")

        ft = shaper.get("file_timestamp", "")
        if ft:
            extra.append(f"Mask Timestamp: {ft}")

    det_name = meta.get("detector_name", "")
    det_type = meta.get("detector_type", "")
    det_pix = _pymess_parse_int(meta.get("detector_num_pixels"))
    if det_name or det_type or (det_pix is not None and det_pix > 0):
        det_desc = " / ".join(x for x in (det_name, det_type) if x)
        if det_pix is not None and det_pix > 0:
            det_str = f"{det_desc} ({det_pix} px)" if det_desc else f"{det_pix} px"
        else:
            det_str = det_desc
        extra.append(f"Detector: {det_str}")
    det_on = meta.get("detector_on_time", "")
    if det_on:
        extra.append(f"Detector On: {det_on}")

    ts_fmt = _pymess_format_timestamp(meta)
    if ts_fmt:
        extra.append(f"Recorded: {ts_fmt}")
    if raw_setup_name and raw_setup_name != setup_short:
        extra.append(f"Setup Name: {raw_setup_name}")
    lab = meta.get("setup_laboratory", "")
    if lab:
        extra.append(f"Laboratory: {lab}")

    cal_file = meta.get("probe_calibration_file", "")
    cal_at = meta.get("probe_calibration_embedded_at", "")
    if cal_file:
        extra.append(f"Embedded Cal: {cal_file} ({cal_at})" if cal_at else f"Embedded Cal: {cal_file}")

    # Any future / unknown non-empty metadata attributes
    handled_or_internal = {
        "sample_id",
        "solvent",
        "concentration_od",
        "cell_pathlength",
        "temperature",
        "scan_mode",
        "noise_weighted",
        "pump_polarization",
        "probe_polarization",
        "waveplate_positions",
        "slow_modulation_cadence",
        "slow_modulation_enabled",
        "slow_modulation_num_states",
        "slow_modulation_state_names",
        "slow_modulation_state_devices",
        "slow_modulation_state_targets",
        "slow_modulation_channel",
        "slow_modulation_mod_type",
        "fast_modulation",
        "fast_modulation_preset_dict",
        "spectrometer_summary",
        "spectrometer_cwl_nm",
        "spectrometer_cwn_cm1",
        "spectrometer_grating",
        "spectrometer_slit_um",
        "disable_referencing",
        "use_b_matrix",
        "b_matrix_update_mode",
        "stage_id",
        "stage_t0_mm",
        "setup_id",
        "setup_name",
        "setup_laboratory",
        "pymess_version",
        "comments",
        "preset_name",
        "experiment_mode",
        "n_batches_mode",
        "total_batches_per_scan",
        "save_as",
        "signal_type",
        "signal_unit",
        "absorbance_formula",
        "t2_stage_id",
        "t1_stage_id",
        "linked_stage_id",
        "stage_summary",
        "relative_delay_fs",
        "contour_orientation",
        "detector_name",
        "detector_type",
        "detector_num_pixels",
        "detector_on_time",
        "probe_calibration_file",
        "probe_calibration_embedded_at",
        "probe_calibration_source",
        "probe_calibration_unit",
        "log_notes",
        "filename_stem",
        "date",
        "time_hhmmss",
        "timestamp",
        "detector_powered",
        "save_indiv_scans",
        "save_single_batch",
        "t2_delays_fs_csv",
        "t2_delay_fs",
        "t2_n_batches_csv",
        "n_t2_delays",
        "n_t2_delays_configured",
        "interferometer_config",
        "shaper_summary",
        "pump_power_unit",
        "pump_source",
        "pump_wl_nm",
        "pump_wavelength_nm",
        "pump_wn_cm1",
        "pump_power_mw",
        "pump_power",
        "measurement_type",
        "domain_mode",
        "acquisition_summary",
        "num_scans",
        "num_scans_completed",
        "num_batches",
        "shots_per_batch",
        "rep_rate_hz",
    }
    skip_prefixes = (
        "auto_close_",
        "auto_off_",
        "auto_update_",
        "spectrometer_calib_",
        "wp1_",
        "wp2_",
    )
    for k in sorted(meta.keys()):
        if k in handled_or_internal or k.startswith(skip_prefixes) or "_waveplate_" in k:
            continue
        v = meta[k]
        if v and v.lower() != "none":
            extra.append(f"{k}: {v}")

    full = compact + extra
    return "\n".join(compact), "\n".join(full)


def _read_pymess_shaper_t2_scan(
    f: h5py.File,
    path: Path,
    *,
    load_single_scans: bool = True,
) -> LoaderResult:
    """Read a PyMESS 1-pulse shaper t2-delay scan recorded in the 2D tab as a 1D dataset."""
    if "data/t1_delays_fs" not in f and "data/t2_delays_fs" not in f:
        raise ValueError(
            f"File {path.name} is missing /data/t1_delays_fs for shaper t2 scan."
        )

    t1_arr = (
        np.asarray(f["data/t1_delays_fs"][:], dtype=np.float64).ravel()
        if "data/t1_delays_fs" in f
        else np.array([], dtype=np.float64)
    )
    t2_arr = (
        np.asarray(f["data/t2_delays_fs"][:], dtype=np.float64).ravel()
        if "data/t2_delays_fs" in f
        else np.array([], dtype=np.float64)
    )
    if t1_arr.size <= 1 and t2_arr.size > 1:
        raw_delays = t2_arr
        scan_along_t2 = True
    else:
        raw_delays = t1_arr
        scan_along_t2 = False

    delays = raw_delays / 1000.0
    unitsT = "ps"

    def _squeeze_t2_mat(arr: np.ndarray) -> np.ndarray:
        a = np.asarray(arr, dtype=np.float64)
        if a.ndim == 3:
            if scan_along_t2 and a.shape[1] == 1:
                return a[:, 0, :]
            if a.shape[0] == 1:
                return a[0, :, :]
            if a.shape[2] == 1:
                return a[:, :, 0]
            return a[0, :, :]
        return a

    meta_dict, shaper_dict, fast_mod_dict, t2_n_batches = _extract_pymess_metadata_bundle(f)

    is_slow_mod = str(meta_dict.get("slow_modulation_enabled", "False")).lower() in ("true", "1")
    k_slow = int(meta_dict.get("slow_modulation_num_states", 1)) if is_slow_mod else 1
    raw_state_names = meta_dict.get("slow_modulation_state_names", "")
    state_names = (
        [s.strip() for s in str(raw_state_names).split(",") if s.strip()]
        if raw_state_names
        else []
    )

    # 1. Check for /data/slow_modulation state_00_*, state_01_* datasets (new PyMESS schema)
    sm_ds_list: list[tuple[str, np.ndarray]] = []
    sm_indiv_list: list[list[np.ndarray]] = []
    if "data/slow_modulation" in f and isinstance(f["data/slow_modulation"], h5py.Group):
        sm_grp = f["data/slow_modulation"]
        st_ds_keys = sorted(
            [
                k
                for k in sm_grp.keys()
                if k.startswith("state_")
                and not k.endswith("_individual_scans")
                and isinstance(sm_grp[k], h5py.Dataset)
            ]
        )
        if len(st_ds_keys) >= 2:
            for k in st_ds_keys:
                s_mat = _squeeze_t2_mat(sm_grp[k][:])
                sm_ds_list.append((k, s_mat))
                s_scans_k: list[np.ndarray] = []
                ind_k = f"{k}_individual_scans"
                if (
                    load_single_scans
                    and ind_k in sm_grp
                    and isinstance(sm_grp[ind_k], h5py.Dataset)
                ):
                    ind_arr = np.asarray(sm_grp[ind_k][:], dtype=np.float64)
                    if ind_arr.ndim in (3, 4) and ind_arr.shape[0] >= 1:
                        for s_i in range(ind_arr.shape[0]):
                            sc_mat = _squeeze_t2_mat(ind_arr[s_i])
                            if sc_mat.shape == s_mat.shape and not np.all(np.isnan(sc_mat)):
                                s_scans_k.append(sc_mat)
                sm_indiv_list.append(s_scans_k)

    # 2. Check for explicit state_0, state_1... subgroups in /scans or /data (legacy layout)
    state_groups: list[tuple[str, h5py.Group]] = []
    if not sm_ds_list:
        for parent_key in ("scans", "data"):
            if parent_key in f and isinstance(f[parent_key], h5py.Group):
                st_keys = sorted([k for k in f[parent_key].keys() if k.startswith("state_")])
                if st_keys:
                    state_groups = [
                        (k, f[parent_key][k])
                        for k in st_keys
                        if isinstance(f[parent_key][k], h5py.Group)
                    ]
                    if state_groups:
                        break

    if sm_ds_list:
        is_slow_mod = True
        k_slow = len(sm_ds_list)
        if not state_names or len(state_names) != k_slow:
            state_names = [re.sub(r"^state_\d+_", "", k) or k for k, _ in sm_ds_list]
        Zavg_R = np.stack([mat for _, mat in sm_ds_list], axis=2)
        valid_rows = ~np.all(np.isnan(Zavg_R[:, :, 0]), axis=1)
        if not np.all(valid_rows):
            last_valid = np.where(valid_rows)[0]
            if len(last_valid) > 0:
                cut_idx = int(last_valid[-1]) + 1
                Zavg_R = Zavg_R[:cut_idx, :, :]
                delays = delays[:cut_idx]
        n_repeats = min((len(sc) for sc in sm_indiv_list), default=0)
        if load_single_scans and n_repeats >= 1:
            Nscans = n_repeats
            Zss_R = np.zeros(
                (Zavg_R.shape[0], Zavg_R.shape[1], k_slow, n_repeats), dtype=np.float64
            )
            for s_idx in range(k_slow):
                for r_idx in range(n_repeats):
                    Zss_R[:, :, s_idx, r_idx] = sm_indiv_list[s_idx][r_idx][: len(delays), :]
            with np.errstate(all="ignore"):
                Zstdv = (
                    np.nan_to_num(np.nanstd(Zss_R, axis=3, ddof=1), nan=0.0)
                    if n_repeats > 1
                    else np.zeros_like(Zavg_R)
                )
        else:
            Nscans = 1
            Zss_R = Zavg_R[:, :, :, np.newaxis]
            Zstdv = np.zeros_like(Zavg_R)
    elif state_groups and len(state_groups) >= 2:
        is_slow_mod = True
        k_slow = len(state_groups)
        if not state_names or len(state_names) != k_slow:
            state_names = [
                _pymess_attr_str(grp.attrs.get("state_name", k)) for k, grp in state_groups
            ]
        state_avg_list: list[np.ndarray] = []
        state_scans_list: list[list[np.ndarray]] = []
        for _, grp in state_groups:
            s_scans: list[np.ndarray] = []
            for sk in sorted(grp.keys()):
                if sk.startswith("scan_") and isinstance(grp[sk], h5py.Group):
                    for dname in ("interferogram", "interferograms_raw", "delta_A"):
                        if dname in grp[sk]:
                            s_scans.append(_squeeze_t2_mat(grp[sk][dname][:]))
                            break
            if "interferograms_raw" in grp:
                s_avg = _squeeze_t2_mat(grp["interferograms_raw"][:])
            elif "interferogram" in grp:
                s_avg = _squeeze_t2_mat(grp["interferogram"][:])
            elif "delta_A" in grp:
                s_avg = _squeeze_t2_mat(grp["delta_A"][:])
            elif s_scans:
                s_avg = np.nanmean(np.stack(s_scans, axis=0), axis=0)
            else:
                raise ValueError(f"State group in {path.name} contains no interferogram matrix.")
            state_avg_list.append(s_avg)
            state_scans_list.append(s_scans if s_scans else [s_avg])

        Zavg_R = np.stack(state_avg_list, axis=2)
        valid_rows = ~np.all(np.isnan(Zavg_R[:, :, 0]), axis=1)
        if not np.all(valid_rows):
            last_valid = np.where(valid_rows)[0]
            if len(last_valid) > 0:
                cut_idx = int(last_valid[-1]) + 1
                Zavg_R = Zavg_R[:cut_idx, :, :]
                delays = delays[:cut_idx]

        n_repeats = min(len(sc) for sc in state_scans_list)
        if load_single_scans and n_repeats >= 1:
            Nscans = n_repeats
            Zss_R = np.zeros(
                (Zavg_R.shape[0], Zavg_R.shape[1], k_slow, n_repeats), dtype=np.float64
            )
            for s_idx in range(k_slow):
                for r_idx in range(n_repeats):
                    Zss_R[:, :, s_idx, r_idx] = state_scans_list[s_idx][r_idx][: len(delays), :]
            Zstdv = (
                np.nanstd(Zss_R, axis=3, ddof=1)
                if n_repeats > 1
                else np.zeros_like(Zavg_R)
            )
        else:
            Nscans = 1
            Zss_R = Zavg_R[:, :, :, np.newaxis]
            Zstdv = np.zeros_like(Zavg_R)
    else:
        # Standard single-state shaper t2 scan
        if "data/interferograms_raw" in f:
            z_2d = _squeeze_t2_mat(f["data/interferograms_raw"][:])
        elif "2D_Spectra/scan_001/interferograms_raw" in f:
            z_2d = _squeeze_t2_mat(f["2D_Spectra/scan_001/interferograms_raw"][:])
        else:
            raise ValueError(
                f"File {path.name} is missing /data/interferograms_raw for shaper t2 scan."
            )

        # Collect individual sweeps if available
        scan_list: list[np.ndarray] = []
        if load_single_scans:
            if "data/individual_scans" in f and isinstance(f["data/individual_scans"], h5py.Dataset):
                ind_arr = np.asarray(f["data/individual_scans"][:], dtype=np.float64)
                if ind_arr.ndim in (3, 4) and ind_arr.shape[0] >= 1:
                    for s_i in range(ind_arr.shape[0]):
                        s_mat = _squeeze_t2_mat(ind_arr[s_i])
                        if s_mat.shape == z_2d.shape:
                            scan_list.append(s_mat)
            if not scan_list and "scans" in f and isinstance(f["scans"], h5py.Group):
                for sk in sorted(f["scans"].keys()):
                    if sk.startswith("scan_") and isinstance(f["scans"][sk], h5py.Group):
                        for dname in ("interferogram", "interferograms_raw", "delta_A"):
                            if dname in f["scans"][sk]:
                                arr = _squeeze_t2_mat(f["scans"][sk][dname][:])
                                if arr.shape == z_2d.shape:
                                    scan_list.append(arr)
                                break
            if not scan_list and "data/signals" in f and isinstance(f["data/signals"], h5py.Group):
                sig_grp = f["data/signals"]
                num_keys = sorted(
                    [k for k in sig_grp.keys() if k.isdigit()], key=lambda x: int(x)
                )
                for nk in num_keys:
                    arr = _squeeze_t2_mat(sig_grp[nk][:])
                    if arr.shape == z_2d.shape:
                        scan_list.append(arr)

        valid_rows = ~np.all(np.isnan(z_2d), axis=1)
        if not np.all(valid_rows):
            last_valid = np.where(valid_rows)[0]
            if len(last_valid) > 0:
                cut_idx = int(last_valid[-1]) + 1
                z_2d = z_2d[:cut_idx, :]
                delays = delays[:cut_idx]
                scan_list = [s[:cut_idx, :] for s in scan_list]

        Zavg_R = z_2d[:, :, np.newaxis]
        if load_single_scans and len(scan_list) > 0:
            Nscans = len(scan_list)
            Zss_R = np.stack(scan_list, axis=-1)[:, :, np.newaxis, :]
            Zstdv = (
                np.nanstd(Zss_R, axis=3, ddof=1)
                if Nscans > 1
                else np.zeros_like(Zavg_R)
            )
        else:
            Nscans = 1
            Zss_R = Zavg_R[:, :, :, np.newaxis]
            Zstdv = np.zeros_like(Zavg_R)

    n_pix = Zavg_R.shape[1]
    probe, cal_kind, cal_loc, cal_level = _resolve_pymess_probe_axis(
        f, path, n_pix, prefer_omega3=True, default_zero_based=False
    )
    unitsL, display_L = _detect_pymess_probe_units(probe, meta_dict)

    Units = hlp.units2dic(unitsL, unitsT, "x1E3")
    Units["cal_source"] = _format_pymess_cal_source(cal_kind, cal_loc, display_L, unitsL)
    if cal_level is not None:
        Units["cal_level"] = cal_level

    if is_slow_mod and k_slow > 1:
        if state_names and len(state_names) == k_slow:
            Units["detectors"] = state_names
        else:
            Units["detectors"] = [f"State_{i}" for i in range(k_slow)]

    Units["pymess_metadata"] = meta_dict
    Units["pymess_subtype"] = "shaper_t2_scan"
    for g_key in ("g_factor", "G_factor", "gfactor"):
        if g_key in meta_dict:
            try:
                Units["g_factor"] = float(meta_dict[g_key])
                break
            except (ValueError, TypeError):
                pass
    if "sample_id" in meta_dict and meta_dict["sample_id"]:
        Units["sample"] = meta_dict["sample_id"]
    for wl_key in ("pump_wl_nm", "pump_wavelength_nm"):
        if wl_key in meta_dict and meta_dict[wl_key]:
            Units["pump_wl"] = meta_dict[wl_key]
            break

    if "data/intensity" in f:
        counts = _squeeze_t2_mat(f["data/intensity"][:])
        Units["counts"] = counts[: len(delays)]
    elif "data/integrated_channel" in f:
        counts = np.asarray(f["data/integrated_channel"][:], dtype=np.float64).squeeze()
        Units["counts"] = counts[: len(delays)]
    elif "data/pump_interferogram" in f:
        counts = np.asarray(f["data/pump_interferogram"][:], dtype=np.float64).squeeze()
        if counts.ndim == 1:
            Units["counts"] = counts[: len(delays)]

    if "calibration" in f:
        calib_dict = {}
        for k in f["calibration"].keys():
            if isinstance(f["calibration"][k], h5py.Dataset):
                try:
                    calib_dict[k] = np.asarray(f["calibration"][k][:], dtype=np.float64)
                except Exception:
                    pass
        Units["pymess_calibration"] = calib_dict

    compact_info, full_info = _format_pymess_sample_info(
        meta_dict,
        mode="shaper_t2_scan",
        shaper_attrs=shaper_dict,
        fast_mod_attrs=fast_mod_dict,
        t2_n_batches=t2_n_batches,
        is_slow_mod=is_slow_mod,
        k_slow=k_slow,
        state_names=state_names,
    )
    if compact_info:
        Units["sample_info"] = compact_info
    if full_info:
        Units["sample_info_full"] = full_info

    if Nscans > 0:
        Units["scan_ids"] = list(range(Nscans))

    return Zavg_R, delays, probe, Units, Nscans, Zss_R, Zstdv


@register_loader("PyMESS_PP")
def read_PyMESS_PP(
    datafilename: str,
    *,
    load_single_scans: bool = True,
    **kwargs,
) -> LoaderResult:
    """Read a PyMESS pump-probe or shaper t2-scan (.h5) transient absorption file.

    Handles standard single-condition scans as well as 1-pulse shaper t2 scans
    recorded in the 2D tab and multi-state slow modulation (e.g. polarization
    cycling, anisotropy, TOPAS stepping, mapped to Ndetectors).

    Parameters
    ----------
    datafilename : str
        Path to the PyMESS HDF5 (.h5) file.
    load_single_scans : bool, optional
        Whether to load individual scan passes (default: True).

    Returns
    -------
    LoaderResult : tuple
        (Zavg_R, delays, probe, Units, Nscans, Zss_R, Zstdv)
    """
    path = Path(datafilename)
    if not path.is_file():
        raise FileNotFoundError(f"PyMESS HDF5 file not found: {datafilename}")

    subtype = classify_pymess_h5(path)

    try:
        f = h5py.File(path, "r", swmr=True)
    except Exception:
        f = h5py.File(path, "r")

    with f:
        if subtype == "shaper_t2_scan" or (
            "data/t1_delays_fs" in f
            and "data/delays_fs" not in f
            and ("data/interferograms_raw" in f or "data/slow_modulation" in f)
            and subtype not in ("2d_time_domain", "2d_freq_domain")
        ):
            return _read_pymess_shaper_t2_scan(
                f, path, load_single_scans=load_single_scans
            )

        if "data" not in f or "data/delays_fs" not in f:
            # Auto-delegate if this is a PyMORGAN native HDF5 dataset opened via PyMESS loader
            if "delays" in f and "probe" in f:
                return read_1D_hdf5(str(path))
            raise ValueError(
                f"File {path.name} is not a valid PyMESS pump-probe dataset (missing /data/delays_fs)."
            )
        if (
            "data/delta_A" not in f
            and "data/intensity" not in f
            and "data/individual_scans" not in f
            and "data/slow_modulation" not in f
        ):
            raise ValueError(
                f"File {path.name} is not a valid PyMESS pump-probe dataset (missing /data/delta_A)."
            )

        # 1. Delays: PyMESS stores in femtoseconds (fs) -> Convert to picoseconds (ps)
        raw_delays = np.asarray(f["data/delays_fs"][:], dtype=np.float64)
        delays = raw_delays / 1000.0
        unitsT = "ps"

        # 2. Check for Slow Modulation & extract signal matrices
        meta_dict, shaper_dict, fast_mod_dict, _ = _extract_pymess_metadata_bundle(f)

        is_slow_mod = str(meta_dict.get("slow_modulation_enabled", "False")).lower() in ("true", "1")
        k_slow = int(meta_dict.get("slow_modulation_num_states", 1)) if is_slow_mod else 1
        raw_state_names = meta_dict.get("slow_modulation_state_names", "")
        state_names = (
            [s.strip() for s in str(raw_state_names).split(",") if s.strip()]
            if raw_state_names
            else []
        )

        indiv_scans = (
            np.asarray(f["data/individual_scans"][:], dtype=np.float64)
            if "data/individual_scans" in f and f["data/individual_scans"].ndim == 3
            else None
        )

        # Check /data/slow_modulation for state_00_*, state_01_* datasets (new PyMESS schema)
        sm_state_datasets: list[tuple[str, np.ndarray]] = []
        if "data/slow_modulation" in f and isinstance(f["data/slow_modulation"], h5py.Group):
            sm_grp = f["data/slow_modulation"]
            st_ds_keys = sorted(
                [
                    k
                    for k in sm_grp.keys()
                    if k.startswith("state_")
                    and not k.endswith("_individual_scans")
                    and isinstance(sm_grp[k], h5py.Dataset)
                ]
            )
            if len(st_ds_keys) >= 2:
                for k in st_ds_keys:
                    sm_state_datasets.append((k, np.asarray(sm_grp[k][:], dtype=np.float64)))

        # Check /data/signals for multi-signal fast modulation datasets (when slow modulation is not active)
        sig_state_datasets: list[tuple[str, np.ndarray, np.ndarray | None]] = []
        if not is_slow_mod and not sm_state_datasets and "data/signals" in f and isinstance(f["data/signals"], h5py.Group):
            sig_grp = f["data/signals"]
            sig_keys = sorted(
                [
                    k
                    for k in sig_grp.keys()
                    if k.startswith("signal_")
                    and not k.endswith("_noise")
                    and isinstance(sig_grp[k], h5py.Dataset)
                ]
            )
            if len(sig_keys) >= 2:
                for sk in sig_keys:
                    s_lbl = _pymess_attr_str(sig_grp[sk].attrs.get("label", sk))
                    s_arr = np.asarray(sig_grp[sk][:], dtype=np.float64)
                    n_key = f"{sk}_noise"
                    n_arr = (
                        np.asarray(sig_grp[n_key][:], dtype=np.float64)
                        if n_key in sig_grp and isinstance(sig_grp[n_key], h5py.Dataset)
                        else None
                    )
                    sig_state_datasets.append((s_lbl, s_arr, n_arr))

        if is_slow_mod and k_slow > 1 and indiv_scans is not None and indiv_scans.shape[0] >= k_slow:
            n_total_scans = indiv_scans.shape[0]
            n_repeats = n_total_scans // k_slow
            Nscans = n_repeats

            # Trim incomplete trailing delays if file is actively acquiring
            valid_rows = ~np.all(np.isnan(indiv_scans[0]), axis=1)
            if not np.all(valid_rows):
                last_valid = np.where(valid_rows)[0]
                if len(last_valid) > 0:
                    cut_idx = int(last_valid[-1]) + 1
                    indiv_scans = indiv_scans[:, :cut_idx, :]
                    delays = delays[:cut_idx]

            Ndelays, Npixels = indiv_scans.shape[1], indiv_scans.shape[2]

            # Allocate Zavg_R: [Ndelays, Npixels, k_slow]
            Zavg_R = np.zeros((Ndelays, Npixels, k_slow), dtype=np.float64)
            # Allocate Zss_R: [Ndelays, Npixels, k_slow, n_repeats]
            Zss_R = np.zeros((Ndelays, Npixels, k_slow, n_repeats), dtype=np.float64)

            for s_idx in range(k_slow):
                sweeps = indiv_scans[s_idx : n_repeats * k_slow : k_slow, :, :]
                if s_idx < len(sm_state_datasets) and sm_state_datasets[s_idx][1].shape == (Ndelays, Npixels):
                    Zavg_R[:, :, s_idx] = sm_state_datasets[s_idx][1]
                else:
                    with np.errstate(all="ignore"):
                        Zavg_R[:, :, s_idx] = np.nanmean(sweeps, axis=0) if n_repeats > 1 else sweeps[0]
                Zss_R[:, :, s_idx, :] = np.transpose(sweeps, (1, 2, 0))

            with np.errstate(all="ignore"):
                Zstdv = (
                    np.nan_to_num(np.nanstd(Zss_R, axis=3, ddof=1), nan=0.0)
                    if n_repeats > 1
                    else np.zeros_like(Zavg_R)
                )
            if not load_single_scans:
                Nscans = 1
                Zss_R = Zavg_R[:, :, :, np.newaxis]
        elif len(sm_state_datasets) >= 2:
            is_slow_mod = True
            k_slow = len(sm_state_datasets)
            if not state_names or len(state_names) != k_slow:
                state_names = [re.sub(r"^state_\d+_", "", k) or k for k, _ in sm_state_datasets]
            s_mats = [mat for _, mat in sm_state_datasets]
            valid_rows = ~np.all(np.isnan(s_mats[0]), axis=1)
            if not np.all(valid_rows):
                last_valid = np.where(valid_rows)[0]
                if len(last_valid) > 0:
                    cut_idx = int(last_valid[-1]) + 1
                    s_mats = [m[:cut_idx, :] for m in s_mats]
                    delays = delays[:cut_idx]
            Zavg_R = np.stack(s_mats, axis=2)
            Zstdv = np.zeros_like(Zavg_R)
            Nscans = 1
            Zss_R = Zavg_R[:, :, :, np.newaxis]
        elif len(sig_state_datasets) >= 2:
            is_slow_mod = True
            k_slow = len(sig_state_datasets)
            state_names = [lbl for lbl, _, _ in sig_state_datasets]
            s_mats = [mat for _, mat, _ in sig_state_datasets]
            n_mats = [
                nmat if nmat is not None else np.zeros_like(mat)
                for _, mat, nmat in sig_state_datasets
            ]
            valid_rows = ~np.all(np.isnan(s_mats[0]), axis=1)
            if not np.all(valid_rows):
                last_valid = np.where(valid_rows)[0]
                if len(last_valid) > 0:
                    cut_idx = int(last_valid[-1]) + 1
                    s_mats = [m[:cut_idx, :] for m in s_mats]
                    n_mats = [nm[:cut_idx, :] for nm in n_mats]
                    delays = delays[:cut_idx]
            Zavg_R = np.stack(s_mats, axis=2)
            Zstdv = np.stack(n_mats, axis=2)
            Nscans = 1
            Zss_R = Zavg_R[:, :, :, np.newaxis]
        elif (
            "data/slow_modulation/delta_A_parallel" in f
            and "data/slow_modulation/delta_A_perpendicular" in f
        ):
            d_par = np.asarray(f["data/slow_modulation/delta_A_parallel"][:], dtype=np.float64)
            d_perp = np.asarray(f["data/slow_modulation/delta_A_perpendicular"][:], dtype=np.float64)
            valid_rows = ~np.all(np.isnan(d_par), axis=1)
            if not np.all(valid_rows):
                last_valid = np.where(valid_rows)[0]
                if len(last_valid) > 0:
                    cut_idx = int(last_valid[-1]) + 1
                    d_par = d_par[:cut_idx, :]
                    d_perp = d_perp[:cut_idx, :]
                    delays = delays[:cut_idx]

            Zavg_R = np.stack([d_par, d_perp], axis=2)
            Zstdv = np.zeros_like(Zavg_R)
            Nscans = 1
            Zss_R = Zavg_R[:, :, :, np.newaxis]
            is_slow_mod = True
            k_slow = 2
            if not state_names:
                state_names = ["Parallel", "Perpendicular"]
        else:
            if "data/delta_A" in f:
                delta_A = np.asarray(f["data/delta_A"][:], dtype=np.float64)
            elif "data/intensity" in f:
                delta_A = np.asarray(f["data/intensity"][:], dtype=np.float64)
            elif indiv_scans is not None:
                delta_A = np.nanmean(indiv_scans, axis=0)
            else:
                raise ValueError(
                    f"File {path.name} is not a valid PyMESS pump-probe dataset (missing primary matrix)."
                )
            valid_rows = ~np.all(np.isnan(delta_A), axis=1)
            if not np.all(valid_rows):
                last_valid = np.where(valid_rows)[0]
                if len(last_valid) > 0:
                    cut_idx = int(last_valid[-1]) + 1
                    delta_A = delta_A[:cut_idx, :]
                    delays = delays[:cut_idx]

            Zavg_R = delta_A[:, :, np.newaxis]

            noise_key = (
                "data/delta_A_noise"
                if "data/delta_A_noise" in f
                else ("data/intensity_noise" if "data/intensity_noise" in f else None)
            )
            if noise_key is not None:
                noise_mat = np.asarray(f[noise_key][:], dtype=np.float64)
                if not np.all(valid_rows):
                    noise_mat = noise_mat[:len(delays), :]
                Zstdv = noise_mat[:, :, np.newaxis]
            else:
                Zstdv = np.zeros_like(Zavg_R)

            if load_single_scans and indiv_scans is not None:
                if not np.all(valid_rows):
                    indiv_scans = indiv_scans[:, :len(delays), :]
                Nscans = int(indiv_scans.shape[0])
                Zss_R = np.transpose(indiv_scans, (1, 2, 0))[:, :, np.newaxis, :]
            else:
                Nscans = 1
                Zss_R = Zavg_R[:, :, :, np.newaxis]

        # 3. Resolve Probe / Spectral Axis & Units Dictionary
        n_pix = int(Zavg_R.shape[1])
        probe, cal_kind, cal_loc, cal_level = _resolve_pymess_probe_axis(
            f, path, n_pix, prefer_omega3=False, default_zero_based=True
        )
        unitsL, display_L = _detect_pymess_probe_units(probe, meta_dict)

        Units = hlp.units2dic(unitsL, unitsT, "x1E3")
        Units["cal_source"] = _format_pymess_cal_source(cal_kind, cal_loc, display_L, unitsL)
        if cal_level is not None:
            Units["cal_level"] = cal_level
        if is_slow_mod and k_slow > 1:
            if state_names and len(state_names) == k_slow:
                Units["detectors"] = state_names
            else:
                Units["detectors"] = [f"State_{i}" for i in range(k_slow)]

        Units["pymess_metadata"] = meta_dict
        for g_key in ("g_factor", "G_factor", "gfactor"):
            if g_key in meta_dict:
                try:
                    Units["g_factor"] = float(meta_dict[g_key])
                    break
                except (ValueError, TypeError):
                    pass
        if "sample_id" in meta_dict and meta_dict["sample_id"]:
            Units["sample"] = meta_dict["sample_id"]
        for wl_key in ("pump_wl_nm", "pump_wavelength_nm"):
            if wl_key in meta_dict and meta_dict[wl_key]:
                Units["pump_wl"] = meta_dict[wl_key]
                break

        # 5. Raw Intensity / Accumulation Counts (if present)
        if "data/intensity" in f:
            counts = np.asarray(f["data/intensity"][:], dtype=np.float64)
            if not np.all(valid_rows):
                counts = counts[:len(delays), :]
            Units["counts"] = counts

        # 6. Calibration metadata (B-matrix and dark noise backgrounds)
        if "calibration" in f:
            calib_dict = {}
            for k in f["calibration"].keys():
                if isinstance(f["calibration"][k], h5py.Dataset):
                    try:
                        calib_dict[k] = np.asarray(f["calibration"][k][()], dtype=np.float64)
                    except Exception:
                        pass
            Units["pymess_calibration"] = calib_dict

        # 7. Format a human-readable sample info summary
        compact_info, full_info = _format_pymess_sample_info(
            meta_dict,
            mode="pump_probe",
            shaper_attrs=shaper_dict,
            fast_mod_attrs=fast_mod_dict,
            is_slow_mod=is_slow_mod,
            k_slow=k_slow,
            state_names=state_names,
        )
        if compact_info:
            Units["sample_info"] = compact_info
        if full_info:
            Units["sample_info_full"] = full_info

        if Nscans > 0:
            Units["scan_ids"] = list(range(Nscans))

    return Zavg_R, delays, probe, Units, Nscans, Zss_R, Zstdv


def load_pymess_anisotropy(
    datafilename: str | Path,
    G_factor: float = 1.0,
    threshold_mOD: float = 0.05,
) -> dict[str, Any]:
    """Load a slow-modulated polarization scan and unpack into Parallel, Perpendicular, Isotropic, and Anisotropy datasets.

    Parameters
    ----------
    datafilename : str or Path
        Path to the PyMESS HDF5 (.h5) file.
    G_factor : float, optional
        Instrumental G-factor (I_par / I_perp sensitivity ratio). Default is 1.0.
    threshold_mOD : float, optional
        Minimum isotropic signal in mOD below which anisotropy is clamped to NaN
        to prevent noise divergence. Default is 0.05 mOD.

    Returns
    -------
    dict of str -> Dataset1D
        Dictionary containing:
        - 'parallel': Dataset1D of Parallel transient absorption
        - 'perpendicular': Dataset1D of Perpendicular transient absorption
        - 'isotropic': Dataset1D of Isotropic transient absorption
        - 'anisotropy': Dataset1D of Time-resolved polarization anisotropy r(t)
    """
    path = Path(datafilename)
    if not path.is_file():
        raise FileNotFoundError(f"PyMESS HDF5 file not found: {datafilename}")

    with h5py.File(path, "r", swmr=True) as f:
        meta, shaper_dict, fast_mod_dict, t2_n_batches = _extract_pymess_metadata_bundle(f)
        is_slow_mod_aniso = _pymess_parse_bool(meta.get("slow_modulation_enabled")) is True
        raw_state_names = meta.get("slow_modulation_state_names", "")
        raw_state_list = (
            [s.strip() for s in str(raw_state_names).split(",") if s.strip()]
            if raw_state_names
            else []
        )
        k_slow_aniso = (
            (_pymess_parse_int(meta.get("slow_modulation_num_states")) or len(raw_state_list) or 2)
            if is_slow_mod_aniso
            else 1
        )
        aniso_mode = (
            "shaper_t2_scan"
            if ("data/t1_delays_fs" in f and "data/delays_fs" not in f)
            else "pump_probe"
        )
        compact_info, full_info = _format_pymess_sample_info(
            meta,
            mode=aniso_mode,
            shaper_attrs=shaper_dict,
            fast_mod_attrs=fast_mod_dict,
            t2_n_batches=t2_n_batches,
            is_slow_mod=is_slow_mod_aniso,
            k_slow=k_slow_aniso,
            state_names=raw_state_list,
        )
        state_names = [s.lower() for s in raw_state_list]

        par_idx, perp_idx = None, None
        for idx, nm in enumerate(state_names):
            if "par" in nm and par_idx is None:
                par_idx = idx
            elif "perp" in nm and perp_idx is None:
                perp_idx = idx

        # Default fallback to channels 0 and 1 if not explicitly named
        if par_idx is None or perp_idx is None:
            par_idx, perp_idx = 0, 1

        # Check if pre-calculated surfaces exist in data/slow_modulation
        cal_source_resolved: str | None = None
        cal_level_resolved: str | None = None
        if (
            "data/slow_modulation/delta_A_parallel" in f
            and "data/slow_modulation/delta_A_perpendicular" in f
            and G_factor == 1.0
        ):
            d_par = np.asarray(f["data/slow_modulation/delta_A_parallel"][:], dtype=np.float64)
            d_perp = np.asarray(f["data/slow_modulation/delta_A_perpendicular"][:], dtype=np.float64)
            raw_delays = np.asarray(f["data/delays_fs"][:], dtype=np.float64)
            delays = raw_delays / 1000.0
            probe, cal_kind, cal_loc, cal_level_resolved = _resolve_pymess_probe_axis(
                f, path, d_par.shape[1], prefer_omega3=False, default_zero_based=True
            )
            unitsL, display_L = _detect_pymess_probe_units(probe, meta)
            cal_source_resolved = _format_pymess_cal_source(cal_kind, cal_loc, display_L, unitsL)

            d_iso = np.asarray(f["data/slow_modulation/isotropic"][:], dtype=np.float64)
            aniso = np.asarray(f["data/slow_modulation/anisotropy"][:], dtype=np.float64)
            if threshold_mOD > 0:
                with np.errstate(invalid="ignore"):
                    aniso = np.where(np.abs(d_iso) >= threshold_mOD, aniso, np.nan)
        else:
            Zavg_R, delays, probe, Units, Nscans, Zss_R, Zstdv = read_PyMESS_PP(str(path))
            if Zavg_R.shape[2] < 2:
                raise ValueError(
                    f"File {path.name} does not contain at least 2 modulation states for anisotropy."
                )

            d_par = Zavg_R[:, :, par_idx]
            d_perp = Zavg_R[:, :, perp_idx]
            unitsL = Units.get("L", Units.get("unitsL_lbl", "nm"))
            if unitsL in ("Wavenumber", "cm-1"):
                unitsL = "cm^{-1}"
            elif unitsL == "Wavelength":
                unitsL = "nm"
            elif unitsL == "Pixel":
                unitsL = "px"
            cal_source_resolved = Units.get("cal_source")
            cal_level_resolved = Units.get("cal_level")

            # Calculate Isotropic: (Par + 2 * G * Perp) / 3
            d_iso = (d_par + 2.0 * G_factor * d_perp) / 3.0

            # Calculate Anisotropy: (Par - G * Perp) / (Par + 2 * G * Perp)
            denom = d_par + 2.0 * G_factor * d_perp
            with np.errstate(divide="ignore", invalid="ignore"):
                aniso = (d_par - G_factor * d_perp) / denom
                if threshold_mOD > 0:
                    aniso = np.where(np.abs(d_iso) >= threshold_mOD, aniso, np.nan)

    from pymorgan.oneD.dataset import Dataset1D

    def _make_ds(data_2d: np.ndarray, name: str, unit_z: str = "x1E3") -> Dataset1D:
        u = hlp.units2dic(unitsL, "ps", unit_z)
        u["cal_source"] = cal_source_resolved or f"PyMESS {name}"
        if cal_level_resolved is not None:
            u["cal_level"] = cal_level_resolved
        u["sample"] = str(meta.get("sample_id", "Unknown"))
        u["pymess_metadata"] = meta
        if compact_info:
            u["sample_info"] = compact_info
        if full_info:
            u["sample_info_full"] = full_info
        z_3d = data_2d[:, :, np.newaxis]
        z_ss = z_3d[:, :, :, np.newaxis]
        return Dataset1D(
            z_3d,
            delays.copy(),
            probe.copy(),
            u,
            1,
            z_ss,
            np.zeros_like(z_3d),
            data_type="PyMESS_PP",
        )

    return {
        "parallel": _make_ds(d_par, "Parallel ΔA (mOD)", "x1E3"),
        "perpendicular": _make_ds(d_perp, "Perpendicular ΔA (mOD)", "x1E3"),
        "isotropic": _make_ds(d_iso, "Isotropic ΔA (mOD)", "x1E3"),
        "anisotropy": _make_ds(aniso, "Polarization Anisotropy r(t)", "dimensionless"),
    }


# --------------------------------------------------------------------------- #
#                             HARPIA reader                                    #
# --------------------------------------------------------------------------- #
register_dataset_glob("HARPIA_TA", "*.dat")


def _is_harpia_main_file(path: Path) -> bool:
    """Whether ``path`` is a HARPIA-TA dataset file (excluding matrix, stats, FluDep, etc.)."""
    if not path.is_file() or path.suffix.lower() != ".dat":
        return False
    stem = path.stem
    if stem.lower().endswith(("_matrix", "_stats")):
        return False
    if re.search(r"(?:^|_)fludep(?:_\d+)?$", stem, re.IGNORECASE):
        return False
    try:
        with open(path, encoding="utf-8", errors="ignore") as f:
            header_sample = f.read(2048)
        if "Pump-probe" not in header_sample and "Wavelength" not in header_sample:
            return False
        return True
    except Exception:
        return False


@register_dataset_file_filter("HARPIA_TA")
def _harpia_file_filter(path: Path) -> bool:
    """Filter files for dataset listing so only main HARPIA dataset files are shown."""
    return _is_harpia_main_file(Path(path))


@register_loader("HARPIA_TA")
def read_HARPIA(datafilename: str) -> LoaderResult:
    """Read a Light Conversion HARPIA-TA transient absorption data file (.dat).

    The file format consists of headers followed by repeated blocks:
    Line 0: Mode / reference info (e.g., 'Pump-probe, Not referenced, ...')
    Line 1: Background header specification
    Line 2: Measurement header specification
    Line 3: 'Wavelength: <val1>\\t<val2>...' (probe axis in nm)

    Followed by blocks starting with 'Background, scan S, Delay ...' or
    'Measurement, scan S, Delay ...', a 'Pump=...' line, and 4 array lines for:
    1. Sample Pumped (SmplPumped)
    2. Reference Pumped (RefPumped)
    3. Sample Unpumped (SmplUnpumped)
    4. Reference Unpumped (RefUnpumped)

    Returns
    -------
    Zavg_R, delays, probe, Units, Nscans, Zss_R, Zstdv, scan_ids
    """
    path = Path(datafilename)
    if not path.is_file():
        raise FileNotFoundError(f"HARPIA file not found: {datafilename}")

    with open(path, encoding="utf-8", errors="ignore") as f:
        lines = [line.strip() for line in f if line.strip()]

    if len(lines) < 4:
        raise ValueError(f"File {datafilename} does not contain valid HARPIA header lines.")

    header0 = lines[0]
    if "Pump-probe" not in header0 and "Wavelength" not in lines[3]:
        raise ValueError(f"File {datafilename} is not a valid HARPIA-TA data file.")

    is_referenced = "Not referenced" not in header0

    probe_str = lines[3].split(":", 1)[1] if ":" in lines[3] else lines[3]
    probe = np.fromstring(probe_str, sep="\t").astype(float)
    if probe.size == 0:
        raise ValueError(f"Could not parse wavelength probe axis from line 4 in {datafilename}.")
    Npixels = len(probe)

    bcks: dict[int, dict[str, np.ndarray]] = {}
    meas: dict[int, list[dict[str, Any]]] = {}
    seen_delays_per_scan: dict[int, set[float]] = {}
    skipped_blocks = 0

    header_re = re.compile(
        r"^(Background|Measurement)\s*,\s*scan\s*(\d+)\s*,\s*Delay\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)",
        re.IGNORECASE,
    )

    idx = 4
    while idx < len(lines):
        line = lines[idx]
        m = header_re.match(line)
        if not m:
            idx += 1
            continue

        kind = m.group(1).capitalize()
        scan_num = int(m.group(2))
        try:
            delay_val = float(m.group(3))
        except ValueError:
            skipped_blocks += 1
            idx += 1
            continue

        cur_idx = idx + 1
        pump_val = 0.0
        if cur_idx < len(lines) and lines[cur_idx].startswith("Pump="):
            try:
                pump_val = float(lines[cur_idx].split("=")[1])
            except (IndexError, ValueError):
                pass
            cur_idx += 1

        data_arrays: list[np.ndarray] = []
        valid_block = True
        for _ in range(4):
            if cur_idx >= len(lines):
                valid_block = False
                break
            dline = lines[cur_idx]
            if header_re.match(dline) or dline.startswith("Background") or dline.startswith("Measurement"):
                valid_block = False
                break
            toks = dline.split("\t")
            if len(toks) != Npixels:
                valid_block = False
                cur_idx += 1
                break
            try:
                arr = np.fromstring(dline, sep="\t").astype(float)
                if len(arr) != Npixels or not np.all(np.isfinite(arr)):
                    valid_block = False
                    cur_idx += 1
                    break
                data_arrays.append(arr)
            except Exception:
                valid_block = False
                cur_idx += 1
                break
            cur_idx += 1

        if not valid_block or len(data_arrays) != 4:
            skipped_blocks += 1
            logger.warning(
                "Skipping corrupted %s block for scan %d (around line %d) in HARPIA file '%s'",
                kind,
                scan_num,
                idx,
                path.name,
            )
            idx = cur_idx
            continue

        sp, rp, su, ru = data_arrays
        entry = {
            "delay": delay_val,
            "pump": pump_val,
            "sp": sp,
            "rp": rp,
            "su": su,
            "ru": ru,
        }

        if kind == "Background":
            if scan_num not in bcks:
                bcks[scan_num] = entry
        else:
            delays_set = seen_delays_per_scan.setdefault(scan_num, set())
            already_seen = any(np.isclose(delay_val, d, atol=1e-5, rtol=1e-5) for d in delays_set)
            if already_seen:
                skipped_blocks += 1
                logger.warning(
                    "Skipping duplicate/spliced delay %.4f in scan %d (around line %d) in HARPIA file '%s'",
                    delay_val,
                    scan_num,
                    idx,
                    path.name,
                )
                idx = cur_idx
                continue
            delays_set.add(delay_val)
            meas.setdefault(scan_num, []).append(entry)

        idx = cur_idx

    if skipped_blocks > 0:
        warnings.warn(
            f"HARPIA file '{path.name}': skipped {skipped_blocks} corrupted or duplicate measurement block(s).",
            UserWarning,
            stacklevel=2,
        )

    if not meas:
        raise ValueError(f"No measurement blocks found in HARPIA file {datafilename}.")

    scans = sorted(meas.keys())
    Nscans = len(scans)

    # Master delay grid: unique delays across all scans, sorted ascending
    all_delays = sorted({m["delay"] for s in scans for m in meas[s]})
    delays = np.array(all_delays, dtype=float)
    Ndelays = len(delays)
    unitsT = "ps"

    # Probe wavelength calibration lookup (CalibratedProbe.csv preferred, then line 4 header)
    cal_source = "Embedded HARPIA probe axis"
    cal_level = None
    cal_candidates = [
        (path.parent / "CalibratedProbe.csv", "data folder", "datadir"),
        (path.parent / "calib" / "CalibratedProbe.csv", "calib folder", "datadir"),
        (path.parent.parent / "CalibratedProbe.csv", "root folder", "rootdir"),
        (path.parent.parent / "calib" / "CalibratedProbe.csv", "parent calib folder", "rootdir"),
    ]
    for cand, loc, lvl in cal_candidates:
        if cand.is_file():
            try:
                cal_probe = np.loadtxt(cand, delimiter=",").ravel().astype(float)
                if len(cal_probe) == Npixels:
                    probe = cal_probe
                    cal_source = f"CalibratedProbe.csv ({loc})"
                    cal_level = lvl
                    break
            except Exception:
                pass

    fallback_bck = next(
        iter(bcks.values()),
        {"sp": np.zeros(Npixels), "rp": np.zeros(Npixels), "su": np.zeros(Npixels), "ru": np.zeros(Npixels)},
    )

    Zss_R = np.full((Ndelays, Npixels, 1, Nscans), np.nan, dtype=float)

    for s_idx, scan in enumerate(scans):
        bck = bcks.get(scan, fallback_bck)
        m_list = meas[scan]
        scan_delay_groups: dict[int, list[np.ndarray]] = {}

        for m in m_list:
            b_sp, b_rp, b_su, b_ru = bck["sp"], bck["rp"], bck["su"], bck["ru"]
            m_sp, m_rp, m_su, m_ru = m["sp"], m["rp"], m["su"], m["ru"]

            if is_referenced:
                denom_p = m_rp - b_rp
                denom_u = m_ru - b_ru
                tp = (m_sp - b_sp) / np.where(denom_p == 0, np.nan, denom_p)
                tu = (m_su - b_su) / np.where(denom_u == 0, np.nan, denom_u)
            else:
                tp = m_sp - b_sp
                tu = m_su - b_su

            with np.errstate(divide="ignore", invalid="ignore"):
                ratio = np.where((tp > 0) & (tu > 0), tu / tp, np.nan)
                da = 1000.0 * np.log10(ratio)
                da = np.nan_to_num(da, nan=0.0, posinf=0.0, neginf=0.0)

            d_matches = np.where(np.isclose(delays, m["delay"], atol=1e-5, rtol=1e-5))[0]
            if len(d_matches) > 0:
                d_i = int(d_matches[0])
                scan_delay_groups.setdefault(d_i, []).append(da)

        for d_i, da_list in scan_delay_groups.items():
            if len(da_list) == 1:
                Zss_R[d_i, :, 0, s_idx] = da_list[0]
            else:
                Zss_R[d_i, :, 0, s_idx] = np.mean(da_list, axis=0)

    with np.errstate(divide="ignore", invalid="ignore"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            Zavg_R = np.nanmean(Zss_R, axis=-1)
        if Nscans > 1:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=RuntimeWarning)
                Zstdv = np.nanstd(Zss_R, axis=-1, ddof=1)
            Zstdv = np.nan_to_num(Zstdv, nan=0.0)
        else:
            Zstdv = np.zeros_like(Zavg_R)

    # Reverse probe & data axes if wavelength decreases with pixel index
    if len(probe) > 1 and probe[0] >= probe[-1]:
        probe = np.flip(probe)
        Zavg_R = np.flip(Zavg_R, axis=1)
        Zstdv = np.flip(Zstdv, axis=1)
        Zss_R = np.flip(Zss_R, axis=1)

    scan_ids = [s - 1 for s in scans]

    Units = hlp.units2dic("nm", unitsT, "x1E3")
    Units["cal_source"] = cal_source
    Units["cal_level"] = cal_level
    if skipped_blocks > 0:
        Units["corrupted_blocks_skipped"] = skipped_blocks
    return Zavg_R, delays, probe, Units, Nscans, Zss_R, Zstdv, scan_ids




# --------------------------------------------------------------------------- #
#                 Per-scan recombination (noise-weighted average)             #
# --------------------------------------------------------------------------- #
def parse_scan_selection(text: str, nmax: int) -> list[int]:
    """Parse a 1-based scan selection string into sorted 0-based indices.

    Accepts space- and/or comma-separated singles and ``a-b`` ranges, e.g.
    ``"1-4 6 9"`` or ``"1-3, 5"``. Out-of-range or malformed tokens raise
    ``ValueError``. Returns the unique indices in ascending order.
    """
    import re

    wanted: set[int] = set()
    for tok in re.split(r"[\s,]+", text.strip()):
        if not tok:
            continue
        m = re.fullmatch(r"(\d+)-(\d+)", tok)
        if m:
            a, b = int(m.group(1)), int(m.group(2))
            if a > b:
                a, b = b, a
            wanted.update(range(a, b + 1))
        elif re.fullmatch(r"\d+", tok):
            wanted.add(int(tok))
        else:
            raise ValueError(f"Invalid token {tok!r}. Use e.g. '1-4 6 9'.")
    if any(v < 1 or v > nmax for v in wanted):
        raise ValueError(f"Scan numbers must be between 1 and {nmax}.")
    return sorted(v - 1 for v in wanted)


def mess_recalc_average(
    path: str,
    scan_indices,
    *,
    spectrum: int = 0,
    slowmod: int = 0,
    noise_weighted: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Recompute the average over selected MESS scans.

    Reads the per-scan signal and per-scan noise from ``<folder>/temp`` and
    combines the selected ``scan_indices`` (0-based). When ``noise_weighted=True``
    (default), combines scans by inverse-variance weighting (weight ``1/noise**2``),
    matching the acquisition's averaged data: selecting every scan reproduces
    the main-directory ``_signal`` / ``_signal_noise`` files. When ``False``,
    computes the direct arithmetic mean and propagates the per-scan noise.
    Returns ``(Zavg_R, Zstdv)`` shaped ``[Ndelays x Npixels x 1]`` and aligned
    to the dataset's (deduplicated, sorted) delay axis.
    """
    folder = Path(path)
    name = folder.name
    scan_indices = [int(k) for k in scan_indices]
    if not scan_indices:
        raise ValueError("No scans selected.")

    delays = np.loadtxt(folder / f"{name}_delays.csv", delimiter=",").ravel().astype(float)
    # The unique/sort mapping is scale-invariant, so the raw delays reproduce the
    # same row alignment used by the reader (which works on ps/ns delays).
    _, reduce = _delay_reducer(delays)

    tempdir = folder / "temp"
    if not tempdir.is_dir():
        alt = folder.parent / f"{name}temp"
        tempdir = alt if alt.is_dir() else tempdir
    if not tempdir.is_dir():
        raise FileNotFoundError(f"No temp/ folder with per-scan data in {folder}.")

    sp, sm = int(spectrum), int(slowmod)
    files = sorted(tempdir.glob(f"{name}_signal_sp{sp}_sm{sm}_du0_*.csv"), key=_scan_index)

    sigs, nois = [], []
    for k in scan_indices:
        if k < 0 or k >= len(files):
            raise IndexError(f"Scan index {k + 1} is out of bounds (found {len(files)} scan files).")
        sf = files[k]
        nf = tempdir / sf.name.replace("signal", "signal_noise")
        if not sf.is_file() or not nf.is_file():
            raise FileNotFoundError(
                f"Missing per-scan files for scan {k + 1} in {tempdir}."
            )
        sigs.append(reduce(_mess_load_2d(sf)))
        nois.append(reduce(_mess_load_2d(nf)))

    S = np.stack(sigs, axis=-1)  # [Ndelays x Npixels x Ksel]
    Nz = np.stack(nois, axis=-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        if noise_weighted:
            w = 1.0 / np.where(Nz == 0, np.nan, Nz) ** 2
            wsum = np.nansum(w, axis=-1)
            avg = np.nansum(S * w, axis=-1) / wsum
            comb = np.sqrt(1.0 / wsum)
        else:
            avg = np.nanmean(S, axis=-1)
            k_valid = np.sum(np.isfinite(Nz) & (Nz > 0), axis=-1)
            if np.any(k_valid > 0):
                comb = np.sqrt(np.nansum(np.where(Nz > 0, Nz, 0.0) ** 2, axis=-1)) / np.where(k_valid == 0, 1.0, k_valid)
            elif len(scan_indices) > 1:
                comb = np.nanstd(S, axis=-1, ddof=1)
            else:
                comb = np.zeros_like(avg)
        avg = np.nan_to_num(avg, nan=0.0)
        comb = np.nan_to_num(comb, nan=0.0)
    return avg[..., np.newaxis], comb[..., np.newaxis]


# --------------------------------------------------------------------------- #
#                             Helios TA & UFS readers                         #
# --------------------------------------------------------------------------- #
register_dataset_glob("Helios_TA", "*.csv")
register_dataset_glob("Helios_UFS", "*.ufs")


def _is_helios_main_file(path: Path) -> bool:
    """Whether ``path`` is an averaged Helios dataset file (excluding single scans and aux files)."""
    if not path.is_file() or not path.name.lower().endswith(".csv"):
        return False
    stem = path.stem
    if stem.lower() in ("calibratedprobe", "w0", "calibratedpump"):
        return False
    if re.search(r"_scan\d+$", stem, re.IGNORECASE):
        return False
    if re.search(r"(-bg|-chirp|-CORRECTED)$", stem, re.IGNORECASE):
        return False
    return True


def _has_valid_ufs_header(path: Path) -> bool:
    """Return True if ``path`` begins with a Surface Xplorer ``Version1``/``Version2`` header."""
    import struct

    try:
        with open(path, "rb") as fh:
            head = fh.read(24)
        if len(head) < 12:
            return False
        (ver_len,) = struct.unpack_from(">i", head, 0)
        if ver_len < 8 or ver_len > 20 or len(head) < 4 + ver_len:
            return False
        ver = head[4 : 4 + ver_len].decode("utf-8", errors="ignore")
        return ver.startswith(("Version1", "Version2"))
    except OSError:
        return False


def _is_helios_ufs_main_file(path: Path) -> bool:
    """Whether ``path`` is a main averaged Surface Xplorer ``.ufs`` file."""
    if not path.is_file() or path.suffix.lower() != ".ufs":
        return False
    stem = path.stem
    if re.search(r"_scan\d+$", stem, re.IGNORECASE):
        return False
    if re.search(r"(-bg|-chirp|-CORRECTED)$", stem, re.IGNORECASE):
        return False
    return _has_valid_ufs_header(path)


@register_dataset_file_filter("Helios_TA")
def _helios_file_filter(path: Path) -> bool:
    """Filter files for dataset listing so only averaged dataset files are shown."""
    return _is_helios_main_file(Path(path))


@register_dataset_file_filter("Helios_UFS")
def _helios_ufs_file_filter(path: Path) -> bool:
    """Filter ``.ufs`` files so only averaged Surface Xplorer datasets are shown."""
    return _is_helios_ufs_main_file(Path(path))


def _find_helios_main_csv(folder: Path, dataset_name: str | None = None) -> Path:
    """Find the main averaged dataset CSV file in ``folder``."""
    folder = Path(folder)
    if dataset_name:
        cand = folder / dataset_name
        if not cand.suffix:
            cand = cand.with_suffix(".csv")
        if cand.is_file():
            return cand

    default_cand = folder / f"{folder.name}.csv"
    if default_cand.is_file() and _is_helios_main_file(default_cand):
        return default_cand

    main_files = sorted(
        [f for f in folder.glob("*.csv") if _is_helios_main_file(f)],
        key=lambda f: f.name.lower(),
    )
    if main_files:
        return main_files[0]

    raise FileNotFoundError(f"No valid Helios TA averaged dataset (.csv) found in {folder}.")


def _find_helios_main_ufs(folder: Path, dataset_name: str | None = None) -> Path:
    """Find the main averaged Surface Xplorer ``.ufs`` file in ``folder``."""
    folder = Path(folder)
    if dataset_name:
        cand = folder / dataset_name
        if not cand.suffix:
            cand = cand.with_suffix(".ufs")
        if cand.is_file() and _has_valid_ufs_header(cand):
            return cand

    default_cand = folder / f"{folder.name}.ufs"
    if _is_helios_ufs_main_file(default_cand):
        return default_cand

    main_files = sorted(
        [f for f in folder.glob("*.ufs") if _is_helios_ufs_main_file(f)],
        key=lambda f: f.name.lower(),
    )
    if main_files:
        return main_files[0]

    # Fall back to processed Surface Xplorer files (-bg, -chirp, -CORRECTED) when no raw .ufs exists.
    fallback_files = sorted(
        [
            f
            for f in folder.glob("*.ufs")
            if f.is_file()
            and not re.search(r"_scan\d+$", f.stem, re.IGNORECASE)
            and _has_valid_ufs_header(f)
        ],
        key=lambda f: f.name.lower(),
    )
    if fallback_files:
        return fallback_files[0]

    raise FileNotFoundError(f"No valid Surface Xplorer dataset (.ufs) found in {folder}.")


def _parse_ufs_metadata_string(raw_meta: str) -> tuple[dict[str, str], str, str]:
    """Parse trailing Surface Xplorer metadata text into ``(fields, compact_info, full_info)``."""
    fields: dict[str, str] = {}
    if not raw_meta:
        return fields, "", ""

    normalized = raw_meta.replace("\r\n", "\r").replace("\r", "\n")
    lines = [ln.strip() for ln in normalized.splitlines() if ln.strip()]
    comments: list[str] = []
    in_comments = False
    for line in lines:
        if line.lower().startswith("comments:"):
            in_comments = True
            rest = line.split(":", 1)[1].strip()
            if rest:
                comments.append(rest)
            continue
        if ":" in line and not in_comments:
            key, val = line.split(":", 1)
            fields[key.strip()] = val.strip()
        elif in_comments:
            comments.append(line)
        elif ":" in line:
            key, val = line.split(":", 1)
            fields[key.strip()] = val.strip()

    if comments:
        fields["Comments"] = "\n".join(comments)

    compact_parts: list[str] = []
    for k in (
        "Sample",
        "Solvent",
        "Pump wavelength (nm)",
        "Pump energy (uJ)",
        "Cuvette length (mm)",
        "Date",
    ):
        if fields.get(k):
            compact_parts.append(f"{k}: {fields[k]}")
    if not compact_parts:
        for k, v in fields.items():
            if k != "Comments" and v:
                compact_parts.append(f"{k}: {v}")

    compact = "\n".join(compact_parts)
    full_parts = list(compact_parts)
    for k, v in fields.items():
        if k != "Comments" and k not in {
            "Sample",
            "Solvent",
            "Pump wavelength (nm)",
            "Pump energy (uJ)",
            "Cuvette length (mm)",
            "Date",
        } and v:
            full_parts.append(f"{k}: {v}")
    if comments:
        full_parts.append("Comments:\n" + "\n".join(f"  {c}" for c in comments))
    full = "\n".join(full_parts)
    return fields, compact, full


def _find_ufs_trailing_note(buf: bytes) -> tuple[str, int]:
    """Locate a trailing length-prefixed UFS metadata note, returning ``(text, offset)``."""
    import struct

    total = len(buf)
    for marker in (b"Converted from", b"Date:", b"Sample:"):
        start = 0
        while True:
            idx = buf.find(marker, start)
            if idx < 0:
                break
            if idx >= 4:
                (n_bytes,) = struct.unpack_from(">i", buf, idx - 4)
                if 0 < n_bytes < 20000 and idx + n_bytes <= total:
                    tail = buf[idx : idx + n_bytes]
                    if tail.startswith(marker):
                        return tail.decode("utf-8", errors="replace"), idx - 4
            start = idx + 1
    return "", total


def _fallback_converted_ufs_matrix(
    buf: bytes,
    after_z_lbl: int,
    float_dtype: str,
    n_ax1: int,
    n_ax2: int,
) -> tuple[str, np.ndarray, str] | None:
    """Recover matrix + metadata from third-party ``csv->ufs`` files missing ``(n1, n2)``."""
    item_sz = 8 if float_dtype == ">f8" else 4
    n_cells = n_ax1 * n_ax2
    if n_cells <= 0:
        return None
    total = len(buf)

    def _plausible_score(arr_1d: np.ndarray) -> float:
        absv = np.abs(arr_1d)
        ok = np.isfinite(arr_1d) & (absv < 1e2) & ((arr_1d == 0.0) | (absv > 1e-300))
        return float(np.mean(ok))

    note, note_offset = _find_ufs_trailing_note(buf)
    if note and note_offset < total:
        offset = note_offset - n_cells * item_sz
        if offset >= after_z_lbl and offset + n_cells * item_sz <= total:
            raw = np.frombuffer(buf, dtype=float_dtype, count=n_cells, offset=offset).astype(
                np.float64
            )
            if _plausible_score(raw) > 0.8:
                return "", raw.reshape((n_ax1, n_ax2)), note

    for pad in (0, 4, 8, 12, 16):
        offset = after_z_lbl + pad
        if offset >= 0 and offset + n_cells * item_sz <= total:
            raw = np.frombuffer(buf, dtype=float_dtype, count=n_cells, offset=offset).astype(
                np.float64
            )
            if _plausible_score(raw) > 0.8:
                return "", raw.reshape((n_ax1, n_ax2)), note
    return None


def parse_ufs(file_path: Path | str) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Parse a Surface Xplorer ``.ufs`` binary file into ``(delays, probe, sig_mod, meta)``.

    Supports ``Version2`` (64-bit big-endian IEEE floats ``>f8``) and ``Version1``
    (32-bit big-endian floats ``>f4``). Converts ``DA`` / ``OD`` signal values to
    ``mOD`` (``* 1000.0``) unless ``z_unit`` already indicates ``mOD``, sorts
    descending probe axes ascending, tracks interpolated padding quality, and
    includes a fallback for third-party ``csv -> ufs`` conversion outputs.
    """
    import struct

    p = Path(file_path)
    buf = p.read_bytes()
    pos = 0
    total = len(buf)

    def _read_str() -> str:
        nonlocal pos
        if pos + 4 > total:
            raise ValueError(f"Truncated UFS string header in {p}")
        (n_bytes,) = struct.unpack_from(">i", buf, pos)
        pos += 4
        if n_bytes < 0 or pos + n_bytes > total:
            raise ValueError(f"Invalid UFS string length {n_bytes} in {p}")
        text = buf[pos : pos + n_bytes].decode("utf-8", errors="replace")
        pos += n_bytes
        return text

    def _read_farray(float_dtype: str) -> np.ndarray:
        nonlocal pos
        if pos + 4 > total:
            raise ValueError(f"Truncated UFS array header in {p}")
        (count,) = struct.unpack_from(">i", buf, pos)
        pos += 4
        item_sz = 8 if float_dtype == ">f8" else 4
        if count < 0 or pos + count * item_sz > total:
            raise ValueError(f"Invalid UFS array count {count} in {p}")
        arr = np.frombuffer(buf, dtype=float_dtype, count=count, offset=pos).astype(np.float64)
        pos += count * item_sz
        return arr

    ver = _read_str()
    if ver.startswith("Version2"):
        float_dtype = ">f8"
    elif ver.startswith("Version1"):
        float_dtype = ">f4"
    else:
        raise ValueError(f"Unsupported Surface Xplorer UFS version {ver!r} in {p}")

    item_sz = 8 if float_dtype == ">f8" else 4
    ax1_lbl = _read_str()
    ax1_unit = _read_str()
    ax1 = _read_farray(float_dtype)
    ax2_lbl = _read_str()
    ax2_unit = _read_str()
    ax2 = _read_farray(float_dtype)
    z_lbl = _read_str()
    after_z_lbl = pos

    raw_meta = ""
    try:
        z_unit = _read_str()
        if pos + 8 > total:
            raise ValueError(f"Truncated UFS matrix dimensions in {p}")
        n1, n2 = struct.unpack_from(">ii", buf, pos)
        pos += 8
        if n1 < 0 or n2 < 0 or pos + n1 * n2 * item_sz > total:
            raise ValueError(f"Invalid UFS matrix shape ({n1}, {n2}) in {p}")
        if sorted((n1, n2)) != sorted((len(ax1), len(ax2))):
            raise ValueError(
                f"UFS matrix dimensions ({n1}, {n2}) do not match axes ({len(ax1)}, {len(ax2)}) in {p}"
            )
        mat = (
            np.frombuffer(buf, dtype=float_dtype, count=n1 * n2, offset=pos)
            .astype(np.float64)
            .reshape((n1, n2))
        )
        pos += n1 * n2 * item_sz

        if pos + 4 <= total:
            (meta_len,) = struct.unpack_from(">i", buf, pos)
            if 0 <= meta_len <= total - (pos + 4):
                raw_meta = _read_str()
    except (ValueError, struct.error):
        fallback = _fallback_converted_ufs_matrix(buf, after_z_lbl, float_dtype, len(ax1), len(ax2))
        if fallback is None:
            raise
        z_unit, mat, raw_meta = fallback

    # Determine spectral (probe) vs delay axis
    ax1_is_time = "time" in ax1_lbl.lower() or ax1_unit.strip().lower() in ("ps", "ns", "fs")
    ax2_is_time = "time" in ax2_lbl.lower() or ax2_unit.strip().lower() in ("ps", "ns", "fs")
    if ax1_is_time and not ax2_is_time:
        delays = ax1
        probe = ax2
        sig = mat if mat.shape == (len(delays), len(probe)) else mat.T
        probe_lbl, probe_unit = ax2_lbl, ax2_unit
        time_unit = ax1_unit or "ps"
    else:
        probe = ax1
        delays = ax2
        sig = mat.T if mat.shape == (len(probe), len(delays)) else mat
        probe_lbl, probe_unit = ax1_lbl, ax1_unit
        time_unit = ax2_unit or "ps"

    if sig.shape != (len(delays), len(probe)):
        raise ValueError(
            f"UFS signal dimensions {sig.shape} do not match delays ({len(delays)}) x probe ({len(probe)}) in {p}"
        )

    is_mod = "mod" in z_unit.lower() or "mod" in z_lbl.lower()
    sig_working = sig.copy() if is_mod else sig * 1000.0

    # Treat non-finite, extreme padding (>= 1e2 OD / 1e5 mOD), and subnormal fragments as invalid
    is_subnormal = (sig != 0.0) & (np.abs(sig) < 1e-300)
    is_absurd = np.isfinite(sig_working) & (np.abs(sig_working) >= 1e5)
    invalid_mask = (~np.isfinite(sig_working)) | is_subnormal | is_absurd
    n_filled = int(np.count_nonzero(invalid_mask))
    filled_fraction = float(n_filled / sig_working.size) if sig_working.size else 0.0
    if n_filled:
        sig_working = np.where(invalid_mask, np.nan, sig_working)

    sig_mod = _interpolate_nonfinite_2d(sig_working)

    if probe.size > 1 and np.all(np.isfinite(probe)) and probe[0] > probe[-1]:
        if np.all(np.diff(probe) <= 0):
            order = np.argsort(probe)
            probe = probe[order]
            sig_mod = sig_mod[:, order]

    fields, compact_info, full_info = _parse_ufs_metadata_string(raw_meta)

    pu_low = (probe_unit or "").strip().lower()
    pl_low = (probe_lbl or "").strip().lower()
    if "cm" in pu_low or "wavenumber" in pl_low:
        units_L = "cm^{-1}"
    elif "ev" in pu_low or "energy" in pl_low:
        units_L = "eV"
    elif pu_low in ("px", "pix", "pixel", "pixels") or "pixel" in pl_low:
        units_L = "px"
    else:
        units_L = "nm"

    tu_low = (time_unit or "ps").strip().lower()
    if tu_low in ("fs", "ps", "ns", "us", "ms", "s"):
        units_T = tu_low
    else:
        units_T = "ps"

    meta = {
        "version": ver,
        "ax1_lbl": ax1_lbl,
        "ax1_unit": ax1_unit,
        "ax2_lbl": ax2_lbl,
        "ax2_unit": ax2_unit,
        "z_lbl": z_lbl,
        "z_unit": z_unit,
        "unitsL": units_L,
        "unitsT": units_T,
        "raw_metadata": raw_meta,
        "fields": fields,
        "sample_info": compact_info,
        "sample_info_full": full_info,
        "ufs_quality": {
            "filled_fraction": filled_fraction,
            "n_filled": n_filled,
            "status": "ok" if n_filled == 0 else "cleaned",
        },
    }
    return delays, probe, sig_mod, meta


def _interpolate_nonfinite_2d(sig_mod: np.ndarray) -> np.ndarray:
    """Replace ``+-inf`` with ``NaN`` and linearly interpolate any non-finite entries."""
    sig_mod = np.where(np.isfinite(sig_mod), sig_mod, np.nan)
    if np.isnan(sig_mod).any():
        import pandas as pd

        sig_df = pd.DataFrame(sig_mod)
        sig_mod = (
            sig_df.interpolate(method="linear", limit_direction="both", axis=0)
            .interpolate(method="linear", limit_direction="both", axis=1)
            .to_numpy(dtype=float)
        )
    return sig_mod


def parse_helios_csv(file_path: Path | str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Parse a single Helios CSV file into delays, probe, and signal (in mOD, NaN-interpolated)."""
    import pandas as pd

    df = pd.read_csv(file_path, header=None, on_bad_lines="skip", engine="c")
    raw_arr = df.to_numpy()
    num_arr = np.asarray(pd.to_numeric(raw_arr.ravel(), errors="coerce")).reshape(raw_arr.shape)
    num_df = pd.DataFrame(num_arr)
    if num_df.empty or num_df.shape[0] < 2 or num_df.shape[1] < 2:
        raise ValueError(f"Invalid Helios TA data file format: {file_path}")

    delays = num_df.iloc[0, 1:].dropna().to_numpy(dtype=float)
    valid_rows = num_df.iloc[1:, :].dropna(subset=[0])
    probe = valid_rows.iloc[:, 0].to_numpy(dtype=float)
    sig = valid_rows.iloc[:, 1 : 1 + len(delays)].to_numpy(dtype=float)

    if sig.shape != (len(probe), len(delays)):
        raise ValueError(f"Helios TA signal matrix dimensions mismatch in {file_path}")

    # Convert Delta-A to mOD (x 1000) and transpose to [Ndelays x Npixels]
    return delays, probe, _interpolate_nonfinite_2d(sig.T * 1000.0)


@register_loader("Helios_UFS")
def read_Helios_UFS(datafilename: str, dataset_name: str | None = None) -> LoaderResult:
    """Read a Surface Xplorer ``.ufs`` dataset (averaged file and sibling ``_scan*.ufs``)."""
    path = Path(datafilename)
    if path.is_dir():
        main_file = _find_helios_main_ufs(path, dataset_name)
        folder = path
    elif path.is_file():
        main_file = path
        folder = path.parent
    else:
        raise FileNotFoundError(f"Surface Xplorer UFS path not found: {datafilename}")

    main_stem = main_file.stem
    delays, probe, Zavg_2d, meta = parse_ufs(main_file)

    scan_pattern = re.compile(rf"^{re.escape(main_stem)}_scan(\d+)\.ufs$", re.IGNORECASE)
    scan_entries: list[tuple[int, Path]] = []
    for f in folder.iterdir():
        if f.is_file():
            m = scan_pattern.match(f.name)
            if m and _has_valid_ufs_header(f):
                scan_entries.append((int(m.group(1)), f))
    scan_entries.sort(key=lambda x: x[0])

    Zavg_R = Zavg_2d[..., np.newaxis]

    if scan_entries:
        scan_signals = []
        scan_ids = []
        for scan_num, scan_file in scan_entries:
            try:
                _, _, s_sig, _ = parse_ufs(scan_file)
                if s_sig.shape == Zavg_2d.shape:
                    scan_signals.append(s_sig)
                    scan_ids.append(scan_num)
            except Exception:
                logger.debug("Skipping unreadable UFS scan %s", scan_file, exc_info=True)
        if scan_signals:
            Nscans: Any = len(scan_signals)
            Zss_3d = np.stack(scan_signals, axis=-1)
            Zss_R = Zss_3d[:, :, np.newaxis, :]
            if Nscans > 1:
                Zstdv_2d = np.nanstd(Zss_3d, axis=-1, ddof=1)
            else:
                Zstdv_2d = np.zeros_like(Zavg_2d)
            Zstdv = Zstdv_2d[..., np.newaxis]
        else:
            Nscans = np.nan
            Zss_R = np.full((*Zavg_R.shape, 1), np.nan)
            Zstdv = np.zeros_like(Zavg_R)
            scan_ids = None
    else:
        Nscans = np.nan
        Zss_R = np.full((*Zavg_R.shape, 1), np.nan)
        Zstdv = np.zeros_like(Zavg_R)
        scan_ids = None

    Units = hlp.units2dic(meta["unitsL"], meta["unitsT"], "x1E3")
    Units["cal_source"] = "Dataset probe axis (UFS)"
    if meta.get("ufs_quality"):
        Units["ufs_quality"] = meta["ufs_quality"]
        frac = float(meta["ufs_quality"].get("filled_fraction", 0.0))
        if frac > 0.2:
            logger.warning(
                "UFS file %s had %.1f%% invalid/padded cells interpolated.",
                main_file.name,
                frac * 100.0,
            )
    if meta.get("sample_info"):
        Units["sample_info"] = meta["sample_info"]
    if meta.get("sample_info_full"):
        full_info = meta["sample_info_full"]
        if meta.get("ufs_quality") and float(meta["ufs_quality"].get("filled_fraction", 0.0)) > 0.2:
            pct = float(meta["ufs_quality"]["filled_fraction"]) * 100.0
            full_info = f"{full_info}\nUFS quality: {pct:.1f}% padded/invalid cells interpolated"
        Units["sample_info_full"] = full_info
    elif meta.get("ufs_quality") and float(meta["ufs_quality"].get("filled_fraction", 0.0)) > 0.2:
        pct = float(meta["ufs_quality"]["filled_fraction"]) * 100.0
        Units["sample_info_full"] = f"UFS quality: {pct:.1f}% padded/invalid cells interpolated"
    if meta.get("fields"):
        Units["ufs_metadata"] = meta["fields"]
    return Zavg_R, delays, probe, Units, Nscans, Zss_R, Zstdv, scan_ids


@register_loader("Helios_TA")
def read_Helios_TA(datafilename: str, dataset_name: str | None = None) -> LoaderResult:
    """Read Helios transient absorption dataset (``.csv`` or ``.ufs`` averaged file and single scans)."""
    path = Path(datafilename)
    if path.is_file() and path.suffix.lower() == ".ufs":
        return read_Helios_UFS(datafilename, dataset_name=dataset_name)
    if path.is_dir():
        try:
            main_file = _find_helios_main_csv(path, dataset_name)
        except FileNotFoundError:
            main_ufs = _find_helios_main_ufs(path, dataset_name)
            return read_Helios_UFS(str(main_ufs), dataset_name=dataset_name)
        folder = path
    elif path.is_file():
        main_file = path
        folder = path.parent
    else:
        raise FileNotFoundError(f"Helios dataset path not found: {datafilename}")

    main_stem = main_file.stem
    delays, probe, Zavg_2d = parse_helios_csv(main_file)

    scan_pattern = re.compile(rf"^{re.escape(main_stem)}_scan(\d+)\.csv$", re.IGNORECASE)
    scan_entries: list[tuple[int, Path]] = []
    for f in folder.iterdir():
        if f.is_file():
            m = scan_pattern.match(f.name)
            if m:
                scan_entries.append((int(m.group(1)), f))
    scan_entries.sort(key=lambda x: x[0])

    Zavg_R = Zavg_2d[..., np.newaxis]  # [Ndelays x Npixels x 1]

    if scan_entries:
        Nscans = len(scan_entries)
        scan_signals = []
        scan_ids = []
        for scan_num, scan_file in scan_entries:
            _, _, s_sig = parse_helios_csv(scan_file)
            scan_signals.append(s_sig)
            scan_ids.append(scan_num)

        Zss_3d = np.stack(scan_signals, axis=-1)  # [Ndelays x Npixels x Nscans]
        Zss_R = Zss_3d[:, :, np.newaxis, :]  # [Ndelays x Npixels x 1 x Nscans]

        if Nscans > 1:
            Zstdv_2d = np.nanstd(Zss_3d, axis=-1, ddof=1)
        else:
            Zstdv_2d = np.zeros_like(Zavg_2d)
        Zstdv = Zstdv_2d[..., np.newaxis]
    else:
        Nscans = np.nan
        Zss_R = np.full((*Zavg_R.shape, 1), np.nan)
        Zstdv = np.zeros_like(Zavg_R)
        scan_ids = None

    Units = hlp.units2dic("nm", "ps", "x1E3")
    Units["cal_source"] = "Dataset probe axis (CSV header)"

    sibling_ufs = main_file.with_suffix(".ufs")
    if sibling_ufs.is_file() and _has_valid_ufs_header(sibling_ufs):
        try:
            _, _, _, ufs_meta = parse_ufs(sibling_ufs)
            if ufs_meta.get("sample_info"):
                Units["sample_info"] = ufs_meta["sample_info"]
            if ufs_meta.get("sample_info_full"):
                Units["sample_info_full"] = ufs_meta["sample_info_full"]
        except Exception:
            pass

    return Zavg_R, delays, probe, Units, Nscans, Zss_R, Zstdv, scan_ids


@register_dataset_detector("Helios_TA")
def _helios_is_dataset(folder: Path) -> bool:
    """Whether ``folder`` is a Helios TA dataset directory (CSV or UFS)."""
    try:
        _find_helios_main_csv(folder)
        return True
    except FileNotFoundError:
        try:
            _find_helios_main_ufs(folder)
            return True
        except FileNotFoundError:
            return False


@register_dataset_detector("Helios_UFS")
def _helios_ufs_is_dataset(folder: Path) -> bool:
    """Whether ``folder`` contains a Surface Xplorer ``.ufs`` dataset."""
    try:
        _find_helios_main_ufs(folder)
        return True
    except FileNotFoundError:
        return False


# --------------------------------------------------------------------------- #
#                            Exported TXT TA reader                           #
# --------------------------------------------------------------------------- #
def _find_exported_txt_files(path: Path | str) -> tuple[Path, Path, Path]:
    """Locate (signal_file, time_file, probe_file) for an Exported TXT dataset."""
    p = Path(path)
    if p.is_file():
        folder = p.parent
    elif p.is_dir():
        folder = p
    else:
        raise FileNotFoundError(f"Exported TXT dataset path not found: {path}")

    try:
        files = {f.name.lower(): f for f in folder.iterdir() if f.is_file()}
    except OSError:
        raise FileNotFoundError(f"Cannot access directory: {folder}") from None

    sig_file = None
    for cand in ["ta.txt", "signal.txt"]:
        if cand in files:
            sig_file = files[cand]
            break

    time_file = None
    for cand in ["time.txt", "delays.txt", "delay.txt", "times.txt"]:
        if cand in files:
            time_file = files[cand]
            break

    probe_file = None
    for cand in ["wavelength.txt", "wavelengths.txt", "wavenumber.txt", "wavenumbers.txt", "probe.txt"]:
        if cand in files:
            probe_file = files[cand]
            break

    if not sig_file or not time_file or not probe_file:
        missing = []
        if not sig_file:
            missing.append("TA.txt")
        if not time_file:
            missing.append("time.txt")
        if not probe_file:
            missing.append("wavelength.txt/wavenumber.txt")
        raise FileNotFoundError(
            f"Missing required Exported TXT file(s) in {folder}: {', '.join(missing)}"
        )

    return sig_file, time_file, probe_file


@register_loader("Exported_TXT")
def read_Exported_TXT(datafilename: str) -> LoaderResult:
    """Read an Exported TXT transient absorption dataset (TA.txt, time.txt, wavelength.txt)."""
    sig_file, time_file, probe_file = _find_exported_txt_files(datafilename)

    def _parse_unit(filepath: Path, default: str) -> str:
        header_line = ""
        try:
            with open(filepath, encoding="utf-8", errors="ignore") as f:
                for line in f:
                    line_s = line.strip()
                    if line_s.startswith("#"):
                        header_line = line_s
                        break
                    elif line_s:
                        break
        except OSError:
            pass

        unit = default
        if header_line and "/" in header_line:
            parts = header_line.split("/")
            raw_unit = parts[-1].strip().lower()
            if "ps" in raw_unit:
                unit = "ps"
            elif "ns" in raw_unit:
                unit = "ns"
            elif "fs" in raw_unit:
                unit = "fs"
            elif "cm-1" in raw_unit or "cm^-1" in raw_unit:
                unit = "cm^{-1}"
            elif "nm" in raw_unit:
                unit = "nm"
            elif "ev" in raw_unit:
                unit = "eV"

        return unit

    units_T = _parse_unit(time_file, "ps")
    default_L = "cm^{-1}" if "wavenumber" in probe_file.name.lower() else "nm"
    units_L = _parse_unit(probe_file, default_L)

    delays = np.loadtxt(time_file)
    probe = np.loadtxt(probe_file)
    Zavg_2d = np.loadtxt(sig_file)

    if delays.ndim != 1:
        delays = np.squeeze(delays)
    if probe.ndim != 1:
        probe = np.squeeze(probe)

    n_delays = len(delays)
    n_probe = len(probe)

    if Zavg_2d.shape == (n_probe, n_delays):
        Zavg_2d = Zavg_2d.T
    elif Zavg_2d.shape != (n_delays, n_probe):
        raise ValueError(
            f"Shape mismatch in Exported TXT dataset: TA matrix shape {Zavg_2d.shape} "
            f"does not match delays length ({n_delays}) and probe length ({n_probe})."
        )

    Zavg_R = Zavg_2d[..., np.newaxis]  # [Ndelays x Npixels x 1]

    Nscans = np.nan
    Zss_R = np.full((*Zavg_R.shape, 1), np.nan)
    Zstdv = np.zeros_like(Zavg_R)

    Units = hlp.units2dic(units_L, units_T, "x1E3")
    Units["cal_source"] = f"Exported text file ({probe_file.name})"
    return Zavg_R, delays, probe, Units, Nscans, Zss_R, Zstdv


@register_dataset_detector("Exported_TXT")
def _exported_txt_is_dataset(folder: Path) -> bool:
    """Whether ``folder`` is an Exported TXT dataset directory."""
    try:
        _find_exported_txt_files(folder)
        return True
    except (FileNotFoundError, OSError):
        return False


# --------------------------------------------------------------------------- #
#                PhaseTech QuickControl (1D & shared utilities)               #
# --------------------------------------------------------------------------- #
register_dataset_glob("QuickControl_PP", "*.info")

_QUICKCONTROL_INFO_MARKERS: frozenset[str] = frozenset(
    {
        "QC Version",
        "MONO1 Wavelength",
        "Detector Pixels",
        "Pump Type",
        "Detection Mode",
        "Delays",
        "Delay List",
        "1D Average",
        "Domain",
        "Step Size (fs)",
        "Final Delay (fs)",
        "Waiting Time Delays",
        "Waiting Time Delay List",
        "Waiting Time (fs)",
    }
)

_QC_1D_POL_RE = re.compile(r"^_(PAR|PER)#(\d+)$", re.IGNORECASE)
_QC_1D_UNPOL_RE = re.compile(r"^_?#(\d+)$")
_QC_2D_MULTI_POL_RE = re.compile(r"^_T(\d+)_(PAR|PER)#(\d+)$", re.IGNORECASE)
_QC_2D_MULTI_UNPOL_RE = re.compile(r"^_T(\d+)_?#(\d+)$", re.IGNORECASE)
_QC_GROOVES_RE = re.compile(r"(\d+(?:\.\d+)?)\s*g\s*/\s*mm", re.IGNORECASE)


def parse_quickcontrol_info(filepath: str | PathLike) -> dict[str, str]:
    """Parse a PhaseTech QuickControl ``.info`` tab-delimited header file."""
    p = Path(filepath)
    if not p.is_file():
        return {}
    try:
        with open(p, "rb") as fh:
            raw_bytes = fh.read(262_144)
    except OSError:
        return {}
    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        text = raw_bytes.decode("latin-1", errors="replace")

    info: dict[str, str] = {}
    for line in text.splitlines():
        if not line.strip() or "\t" not in line:
            continue
        key, _, val = line.partition("\t")
        k_clean = key.strip()
        if k_clean:
            info[k_clean] = val.strip()
    return info


def _quickcontrol_exp_kind(info: dict[str, str]) -> str | None:
    """Return ``'1d'`` or ``'2d'`` when ``info`` is a valid QuickControl header, else ``None``."""
    exp = info.get("Experiment Type", "").strip().upper()
    if exp not in ("1D", "2D"):
        return None
    if not any(k in info for k in _QUICKCONTROL_INFO_MARKERS):
        return None
    return exp.lower()


def _find_quickcontrol_1d_scans(info_path: Path) -> dict[str, list[Path]]:
    """Discover 1D ``.scan`` files sharing ``info_path.stem``, grouped by polarisation."""
    import glob

    prefix = info_path.stem
    folder = info_path.parent
    par: list[tuple[int, Path]] = []
    per: list[tuple[int, Path]] = []
    unpol: list[tuple[int, Path]] = []

    try:
        candidates = list(folder.glob(f"{glob.escape(prefix)}*.scan"))
    except OSError:
        candidates = []

    for f in candidates:
        if not f.is_file() or len(f.name) <= len(prefix) + 5:
            continue
        if f.name[: len(prefix)] != prefix or f.name[-5:].lower() != ".scan":
            continue
        rest = f.name[len(prefix) : -5]
        m_pol = _QC_1D_POL_RE.match(rest)
        if m_pol:
            pol = m_pol.group(1).upper()
            idx = int(m_pol.group(2))
            if pol == "PAR":
                par.append((idx, f))
            else:
                per.append((idx, f))
            continue
        m_unpol = _QC_1D_UNPOL_RE.match(rest)
        if m_unpol:
            unpol.append((int(m_unpol.group(1)), f))

    par.sort(key=lambda item: (item[0], item[1].name))
    per.sort(key=lambda item: (item[0], item[1].name))
    unpol.sort(key=lambda item: (item[0], item[1].name))
    return {
        "par": [p for _, p in par],
        "per": [p for _, p in per],
        "unpol": [p for _, p in unpol],
    }


def _find_quickcontrol_2d_scans(
    info_path: Path,
) -> tuple[list[int], dict[int, dict[str, list[Path]]]]:
    """Discover 2D ``.scan`` files sharing ``info_path.stem``, grouped by waiting-time index."""
    import glob

    prefix = info_path.stem
    folder = info_path.parent
    multi: dict[int, dict[str, list[tuple[int, Path]]]] = {}
    single_par: list[tuple[int, Path]] = []
    single_per: list[tuple[int, Path]] = []
    single_unpol: list[tuple[int, Path]] = []

    try:
        candidates = list(folder.glob(f"{glob.escape(prefix)}*.scan"))
    except OSError:
        candidates = []

    for f in candidates:
        if not f.is_file() or len(f.name) <= len(prefix) + 5:
            continue
        if f.name[: len(prefix)] != prefix or f.name[-5:].lower() != ".scan":
            continue
        rest = f.name[len(prefix) : -5]
        m_mp = _QC_2D_MULTI_POL_RE.match(rest)
        if m_mp:
            t_idx = int(m_mp.group(1))
            pol = "par" if m_mp.group(2).upper() == "PAR" else "per"
            s_idx = int(m_mp.group(3))
            bucket = multi.setdefault(t_idx, {"par": [], "per": [], "unpol": []})
            bucket[pol].append((s_idx, f))
            continue
        m_mu = _QC_2D_MULTI_UNPOL_RE.match(rest)
        if m_mu:
            t_idx = int(m_mu.group(1))
            s_idx = int(m_mu.group(2))
            bucket = multi.setdefault(t_idx, {"par": [], "per": [], "unpol": []})
            bucket["unpol"].append((s_idx, f))
            continue
        m_sp = _QC_1D_POL_RE.match(rest)
        if m_sp:
            if m_sp.group(1).upper() == "PAR":
                single_par.append((int(m_sp.group(2)), f))
            else:
                single_per.append((int(m_sp.group(2)), f))
            continue
        m_su = _QC_1D_UNPOL_RE.match(rest)
        if m_su:
            single_unpol.append((int(m_su.group(1)), f))

    if multi:
        t_sorted = sorted(multi.keys())
        out: dict[int, dict[str, list[Path]]] = {}
        for t_idx in t_sorted:
            b = multi[t_idx]
            out[t_idx] = {
                k: [p for _, p in sorted(v, key=lambda item: (item[0], item[1].name))]
                for k, v in b.items()
            }
        return t_sorted, out

    if single_par or single_per or single_unpol:
        out_single = {
            "par": [p for _, p in sorted(single_par, key=lambda item: (item[0], item[1].name))],
            "per": [p for _, p in sorted(single_per, key=lambda item: (item[0], item[1].name))],
            "unpol": [p for _, p in sorted(single_unpol, key=lambda item: (item[0], item[1].name))],
        }
        return [1], {1: out_single}

    return [], {}


def classify_quickcontrol_info(filepath: str | PathLike) -> tuple[str | None, bool]:
    """Classify a QuickControl ``.info`` file into ``(kind, has_scans)``.

    Parameters
    ----------
    filepath : str or PathLike
        Candidate ``.info`` path.

    Returns
    -------
    tuple of (str or None, bool)
        ``kind`` is ``'1d'``, ``'2d'``, or ``None`` if not a QuickControl
        header. ``has_scans`` indicates whether at least one companion
        ``.scan`` file is present on disk.
    """
    p = Path(filepath)
    if not p.is_file() or p.suffix.lower() != ".info":
        return None, False
    info = parse_quickcontrol_info(p)
    kind = _quickcontrol_exp_kind(info)
    if kind == "1d":
        scans = _find_quickcontrol_1d_scans(p)
        return "1d", bool(scans["par"] or scans["per"] or scans["unpol"])
    if kind == "2d":
        t_indices, _ = _find_quickcontrol_2d_scans(p)
        return "2d", len(t_indices) > 0
    return None, False


def _resolve_quickcontrol_info_path(
    path: str | PathLike, expected_kind: str | None = None
) -> Path:
    """Resolve a ``.info`` path from an ``.info`` file, bare prefix, sibling file, or folder."""
    p = Path(path)

    if p.is_file() and p.suffix.lower() == ".info":
        return p

    cand_direct = Path(f"{p}.info")
    if cand_direct.is_file():
        return cand_direct

    if p.is_dir():
        info_files = sorted(p.glob("*.info"), key=lambda f: f.name.lower())
        matched: list[Path] = []
        for f in info_files:
            kind, _ = classify_quickcontrol_info(f)
            if kind is not None and (expected_kind is None or kind == expected_kind):
                matched.append(f)
        named = p / f"{p.name}.info"
        if named in matched:
            return named
        if len(matched) == 1:
            return matched[0]
        if len(matched) > 1:
            names = ", ".join(m.stem for m in matched[:5])
            raise ValueError(
                f"Folder {p.name!r} contains multiple QuickControl datasets ({names}); "
                "please specify the target .info file directly."
            )
        raise FileNotFoundError(f"No QuickControl .info dataset found in folder: {path}")

    parent = p.parent
    if parent.is_dir():
        matches: list[tuple[int, int, Path]] = []
        for cand in parent.glob("*.info"):
            stem = cand.stem
            if p.name == stem or (
                p.name.startswith(stem)
                and len(p.name) > len(stem)
                and p.name[len(stem)] in (".", "_", "#")
            ):
                kind, _ = classify_quickcontrol_info(cand)
                type_match = 1 if (expected_kind is None or kind == expected_kind) else 0
                matches.append((type_match, len(stem), cand))
        if matches:
            matches.sort(key=lambda item: (item[0], item[1]), reverse=True)
            return matches[0][2]

    raise FileNotFoundError(f"QuickControl .info file not found for: {path}")


def _expected_quickcontrol_axis0(info: dict[str, str], kind: str) -> np.ndarray | None:
    """Infer the expected axis-0 coordinate vector from QuickControl ``.info`` metadata."""
    if kind == "1d":
        raw_list = info.get("Delays") or info.get("Delay List") or ""
        if raw_list.strip():
            try:
                vals = [float(x.strip()) for x in raw_list.split(",") if x.strip()]
                if vals:
                    return np.asarray(vals, dtype=np.float64)
            except ValueError:
                pass
        return None

    if kind == "2d":
        domain = info.get("Domain", "Time").strip().lower()
        if domain.startswith("time"):
            try:
                step_fs = float(info.get("Step Size (fs)", "0") or 0.0)
                final_fs = float(info.get("Final Delay (fs)", "-1") or -1.0)
            except ValueError:
                return None
            if step_fs > 0.0 and final_fs >= 0.0:
                n_steps = int(round(final_fs / step_fs)) + 1
                if n_steps >= 1:
                    return np.arange(n_steps, dtype=np.float64) * step_fs
    return None


def _expected_quickcontrol_scan_rows(info: dict[str, str], kind: str) -> int | None:
    """Infer the expected number of body rows per ``.scan`` file from ``.info`` metadata."""
    axis0 = _expected_quickcontrol_axis0(info, kind)
    return int(axis0.size) if axis0 is not None else None


def _resolve_quickcontrol_probe_axis(
    info: dict[str, str],
    n_pix: int,
    info_path: Path,
    *,
    check_csv_override: bool = True,
    force_wavenumbers: bool = False,
) -> tuple[np.ndarray, str, str, str, str | None]:
    """Compute the QuickControl probe axis from ``CalibratedProbe.csv`` or monochromator metadata.

    Returns ``(probe, unitsL, display_L, cal_source, cal_level)``.
    """
    try:
        cwl_nm = float(info.get("MONO1 Wavelength", "0") or 0.0)
    except ValueError:
        cwl_nm = 0.0

    if check_csv_override:
        cal_candidates = [
            (info_path.parent / "CalibratedProbe.csv", "data folder", "datadir"),
            (info_path.parent / "calib" / "CalibratedProbe.csv", "calib folder", "datadir"),
            (info_path.parent.parent / "CalibratedProbe.csv", "root folder", "rootdir"),
            (
                info_path.parent.parent / "calib" / "CalibratedProbe.csv",
                "parent calib folder",
                "rootdir",
            ),
        ]
        for cand_path, loc, level in cal_candidates:
            if cand_path.is_file():
                try:
                    cal_arr = np.loadtxt(cand_path, delimiter=",").ravel().astype(np.float64)
                    if cal_arr.size == n_pix:
                        p_mean = float(np.nanmean(cal_arr)) if cal_arr.size > 0 else 0.0
                        if p_mean > 1200.0 or cwl_nm > 1200.0:
                            return cal_arr, "cm^{-1}", "cm-1", f"CalibratedProbe.csv ({loc})", level
                        if force_wavenumbers and np.all(np.isfinite(cal_arr)) and np.all(cal_arr > 0.0):
                            return 1.0e7 / cal_arr, "cm^{-1}", "cm-1", f"CalibratedProbe.csv ({loc})", level
                        return cal_arr, "nm", "nm", f"CalibratedProbe.csv ({loc})", level
                except Exception:
                    pass

    if cwl_nm > 0.0 and n_pix > 0:
        try:
            binning = max(1, int(float(info.get("Detector Binning", "1") or 1.0)))
        except ValueError:
            binning = 1
        try:
            f_mm = float(info.get("MONO Focal Length", "0") or 0.0)
        except ValueError:
            f_mm = 0.0
        try:
            dev_deg = float(info.get("MONO Deviation Angle", "0") or 0.0)
        except ValueError:
            dev_deg = 0.0
        try:
            pitch_um = float(info.get("MONO Pixel Pitch", "0") or 0.0)
        except ValueError:
            pitch_um = 0.0
        try:
            grooves = float(info.get("MONO Grating Grooves", "0") or 0.0)
        except ValueError:
            grooves = 0.0

        if grooves <= 0.0:
            m_gr = _QC_GROOVES_RE.search(info.get("MONO1 Grating", ""))
            if m_gr:
                try:
                    grooves = float(m_gr.group(1))
                except ValueError:
                    grooves = 0.0

        pix = np.arange(n_pix, dtype=np.float64)
        p_centre = 0.5 * float(n_pix - 1)
        wl_nm: np.ndarray | None = None
        cal_desc = ""

        if f_mm > 0.0 and pitch_um > 0.0 and grooves > 0.0:
            d_nm = 1.0e6 / grooves
            gamma = np.deg2rad(0.5 * dev_deg)
            cos_g = float(np.cos(gamma))
            ratio = cwl_nm / (2.0 * d_nm * cos_g) if cos_g != 0.0 else 2.0
            if abs(ratio) <= 1.0:
                theta = float(np.arcsin(ratio))
                alpha = theta - gamma
                beta0 = theta + gamma
                dx_mm = (pitch_um / 1000.0) * float(binning)
                wl_nm = d_nm * (np.sin(alpha) + np.sin(beta0 + np.arctan((pix - p_centre) * dx_mm / f_mm)))
                cal_desc = f"QuickControl Czerny-Turner ({grooves:g} g/mm, {cwl_nm:.1f} nm)"

        if wl_nm is None and grooves > 0.0:
            disp_nm_per_px = (7.7 * 30.0 / grooves) * float(binning)
            wl_nm = cwl_nm + (pix - p_centre) * disp_nm_per_px
            cal_desc = f"QuickControl linear grating ({grooves:g} g/mm, {cwl_nm:.1f} nm)"

        if wl_nm is not None and np.all(np.isfinite(wl_nm)) and np.all(wl_nm > 0.0):
            if cwl_nm > 1200.0 or force_wavenumbers:
                return 1.0e7 / wl_nm, "cm^{-1}", "cm-1", cal_desc, None
            return wl_nm, "nm", "nm", cal_desc, None

    probe_px = np.arange(1, n_pix + 1, dtype=np.float64)
    return probe_px, "px", "px", "Uncalibrated (pixel index)", None


def _has_quickcontrol_single_beam_jump(body_sig: np.ndarray, footer_sig: np.ndarray) -> bool:
    """Return True when ``footer_sig`` looks like a single-beam spectrum rather than OD data."""
    if body_sig.size == 0 or footer_sig.size == 0:
        return False
    p95 = float(np.nanpercentile(np.abs(body_sig), 95))
    bmax = float(np.nanmax(np.abs(body_sig)))
    fmax = float(np.nanmax(footer_sig))
    fmin = float(np.nanmin(footer_sig))
    return (
        p95 < 0.5
        and fmin >= -0.05 * max(1.0, fmax)
        and fmax > max(1.0, 10.0 * bmax)
    )


def _has_quickcontrol_trailing_footer_row(raw: np.ndarray) -> bool:
    """Structural fallback to detect a QuickControl trailing summary/footer row."""
    n_total = int(raw.shape[0])
    if n_total < 2:
        return False

    col0 = raw[:, 0]
    last0 = float(col0[-1])

    if np.isclose(last0, 0.0, atol=1e-6):
        is_uniform_neg_to_zero = False
        if n_total >= 4:
            d_body = np.diff(col0[:-1])
            if np.all(d_body > 0.0) and col0[-2] < 0.0:
                step_med = float(np.median(d_body))
                if (
                    step_med > 0.0
                    and np.max(np.abs(d_body - step_med)) <= 0.02 * step_med
                    and abs((last0 - float(col0[-2])) - step_med) <= 0.05 * step_med
                ):
                    is_uniform_neg_to_zero = True
        if not is_uniform_neg_to_zero:
            return True

    if n_total >= 3:
        d_body = np.diff(col0[:-1])
        if np.all(d_body > 0.0) and last0 <= float(col0[-2]):
            return True
        if np.all(d_body < 0.0) and last0 >= float(col0[-2]):
            return True

    if n_total >= 4:
        d_body = np.diff(col0[:-1])
        step_med = float(np.median(d_body))
        if abs(step_med) > 1e-9 and np.max(np.abs(d_body - step_med)) <= 0.02 * abs(step_med):
            last_step = last0 - float(col0[-2])
            if abs(last_step - step_med) > 0.10 * abs(step_med):
                return True

    if n_total >= 4 and _has_quickcontrol_single_beam_jump(raw[:-1, 1:], raw[-1, 1:]):
        return True

    return False


def _read_quickcontrol_scan_matrix(
    scan_path: Path,
    *,
    expected_n_rows: int | None = None,
) -> tuple[np.ndarray, np.ndarray, float, np.ndarray | None, bool]:
    """Read a QuickControl ``.scan`` file into ``(axis0, signal_mOD, footer_col0, footer_raw, is_partial)``.

    Completed QuickControl ``.scan`` files store ``N_steps + 1`` rows: the body
    rows contain differential absorbance in OD, followed by a trailing summary
    row (``0.0`` in older builds, or ``[T2_encoder_fs, I_probe_px...]`` in newer
    builds). The trailing row is stripped and body OD values are scaled to mOD.
    """
    raw = np.loadtxt(scan_path, dtype=np.float64)
    if raw.ndim == 1:
        raw = raw[np.newaxis, :]
    if raw.shape[1] < 2:
        raise ValueError(f"Invalid QuickControl scan matrix shape {raw.shape} in {scan_path.name}.")

    footer_col0 = float("nan")
    footer_raw: np.ndarray | None = None
    is_partial = False

    if expected_n_rows is not None and expected_n_rows >= 1:
        if raw.shape[0] > expected_n_rows:
            body = raw[:expected_n_rows, :]
            footer_row = raw[expected_n_rows, :]
            footer_col0 = float(footer_row[0])
            footer_raw = footer_row[1:].astype(np.float64)
        else:
            strip_partial_footer = False
            if raw.shape[0] >= 3:
                d_body = np.diff(raw[:-1, 0])
                last0 = float(raw[-1, 0])
                if (np.all(d_body > 0.0) and last0 <= float(raw[-2, 0])) or (
                    np.all(d_body < 0.0) and last0 >= float(raw[-2, 0])
                ):
                    strip_partial_footer = True
                elif _has_quickcontrol_single_beam_jump(raw[:-1, 1:], raw[-1, 1:]):
                    strip_partial_footer = True
            if strip_partial_footer:
                body = raw[:-1, :]
                footer_col0 = float(raw[-1, 0])
                footer_raw = raw[-1, 1:].astype(np.float64)
            else:
                body = raw
            is_partial = body.shape[0] < expected_n_rows
    else:
        if _has_quickcontrol_trailing_footer_row(raw):
            body = raw[:-1, :]
            footer_col0 = float(raw[-1, 0])
            footer_raw = raw[-1, 1:].astype(np.float64)
        else:
            body = raw

    axis0 = body[:, 0].astype(np.float64)
    signal_mOD = body[:, 1:].astype(np.float64) * 1000.0
    return axis0, signal_mOD, footer_col0, footer_raw, is_partial


def _extract_quickcontrol_footer_probe_spectrum(
    footer_raw_2d: np.ndarray | None,
) -> np.ndarray | None:
    """Return the averaged single-beam probe spectrum from ``footer_raw_2d`` when present."""
    if footer_raw_2d is None or footer_raw_2d.size == 0:
        return None
    with np.errstate(invalid="ignore"):
        avg = np.nanmean(footer_raw_2d, axis=-1)
    if not np.any(np.isfinite(avg)):
        return None
    peak = float(np.nanmax(avg))
    vmin = float(np.nanmin(avg))
    if peak > 0.1 and vmin >= -0.05 * peak:
        return np.nan_to_num(avg, nan=0.0)
    return None


def _stack_quickcontrol_scans(
    scan_files: list[Path],
    n_rows_ref: int | None = None,
    n_pix_ref: int | None = None,
    *,
    expected_n_rows: int | None = None,
    expected_axis0: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, bool]:
    """Stack ``scan_files`` into ``(axis0, stack_3d, footer_col0_1d, footer_raw_2d, has_partial_scan)``.

    ``stack_3d`` has shape ``(n_rows, n_pix, n_scans)`` in mOD. Incomplete
    scans (including when the first scan is partial) are padded with NaN to
    the reference row count.
    """
    parsed = [
        (sf, *_read_quickcontrol_scan_matrix(sf, expected_n_rows=expected_n_rows))
        for sf in scan_files
    ]
    if not parsed:
        raise ValueError("No QuickControl scan files to stack.")

    if n_pix_ref is None:
        n_pix_ref = int(parsed[0][2].shape[1])

    for sf, _ax0, sig, _fc, _fr, _part in parsed:
        if sig.shape[1] != n_pix_ref:
            raise ValueError(
                f"Pixel count mismatch in {sf.name}: expected {n_pix_ref}, got {sig.shape[1]}."
            )

    max_rows_observed = max(int(sig.shape[0]) for _, _, sig, _, _, _ in parsed)
    if n_rows_ref is None:
        if expected_n_rows is not None and expected_n_rows >= 1:
            n_rows_ref = int(expected_n_rows)
        else:
            n_rows_ref = max_rows_observed

    assert n_rows_ref is not None and n_pix_ref is not None

    axis0_ref: np.ndarray | None = None
    best_ax0: np.ndarray | None = None
    for _sf, ax0, _sig, _fc, _fr, _part in parsed:
        if best_ax0 is None or len(ax0) > len(best_ax0):
            best_ax0 = ax0
        if len(ax0) >= n_rows_ref:
            axis0_ref = ax0[:n_rows_ref].copy()
            break

    if axis0_ref is None:
        assert best_ax0 is not None
        if expected_axis0 is not None and expected_axis0.size >= n_rows_ref:
            axis0_ref = expected_axis0[:n_rows_ref].astype(np.float64, copy=True)
            n_copy = min(len(best_ax0), n_rows_ref)
            axis0_ref[:n_copy] = best_ax0[:n_copy]
        elif len(best_ax0) < n_rows_ref:
            axis0_ref = np.empty(n_rows_ref, dtype=np.float64)
            axis0_ref[: len(best_ax0)] = best_ax0
            step = float(np.median(np.diff(best_ax0))) if len(best_ax0) >= 2 else 1.0
            last_val = float(best_ax0[-1]) if len(best_ax0) > 0 else 0.0
            n_extra = n_rows_ref - len(best_ax0)
            axis0_ref[len(best_ax0) :] = last_val + step * np.arange(1, n_extra + 1, dtype=np.float64)
        else:
            axis0_ref = best_ax0[:n_rows_ref].copy()

    mats: list[np.ndarray] = []
    footer_cols: list[float] = []
    footer_rows: list[np.ndarray] = []
    has_partial_scan = False

    for _sf, _ax0, sig, f_col0, f_raw, is_partial in parsed:
        if is_partial:
            has_partial_scan = True
        if sig.shape[0] == n_rows_ref:
            mats.append(sig)
        elif sig.shape[0] < n_rows_ref:
            has_partial_scan = True
            padded = np.full((n_rows_ref, n_pix_ref), np.nan, dtype=np.float64)
            padded[: sig.shape[0], :] = sig
            mats.append(padded)
        else:
            mats.append(sig[:n_rows_ref, :])
        footer_cols.append(f_col0)
        if f_raw is not None and f_raw.size == n_pix_ref:
            footer_rows.append(f_raw)

    footer_raw_2d = np.stack(footer_rows, axis=-1) if footer_rows else None
    return (
        axis0_ref,
        np.stack(mats, axis=-1),
        np.asarray(footer_cols, dtype=np.float64),
        footer_raw_2d,
        has_partial_scan,
    )


def _pad_scan_stack_rows(stack: np.ndarray, n_rows: int) -> np.ndarray:
    """NaN-pad a 3D scan stack ``(rows, pix, scans)`` along axis 0 to ``n_rows``."""
    if stack.shape[0] >= n_rows:
        return stack
    out = np.full((n_rows, stack.shape[1], stack.shape[2]), np.nan, dtype=np.float64)
    out[: stack.shape[0], :, :] = stack
    return out


def _format_quickcontrol_sample_info(
    info: dict[str, str],
    *,
    mode_line: str | None = None,
    state_names: list[str] | None = None,
) -> str:
    """Build a clean human-readable metadata summary from a QuickControl ``.info`` dict."""
    lines: list[str] = []
    if mode_line:
        lines.append(mode_line)
    if info.get("Comment"):
        lines.append(f"Comment: {info['Comment']}")
    if info.get("Date and Time"):
        lines.append(f"Acquired: {info['Date and Time']}")
    if info.get("Pump Type"):
        lines.append(f"Pump Type: {info['Pump Type']}")
    if info.get("Detection Mode"):
        lines.append(f"Detection Mode: {info['Detection Mode']}")
    if state_names:
        lines.append(f"Polarisation States: {', '.join(state_names)}")
    if info.get("UV/Visible Pump", "").strip().upper() == "TRUE":
        uv_delay = info.get("UV/Visible Delay", "")
        lines.append(
            f"UV/Visible Pump: Enabled ({uv_delay} fs)" if uv_delay else "UV/Visible Pump: Enabled"
        )
    if info.get("MONO1 Wavelength"):
        try:
            cwl = float(info["MONO1 Wavelength"])
            if cwl > 0:
                grating = info.get("MONO1 Grating", "")
                lines.append(
                    f"Monochromator: {cwl:.1f} nm ({grating})"
                    if grating
                    else f"Monochromator: {cwl:.1f} nm"
                )
        except ValueError:
            pass
    if info.get("QC Version"):
        lines.append(f"QuickControl Version: {info['QC Version']}")
    return "\n".join(lines)


@register_dataset_file_filter("QuickControl_PP")
def _quickcontrol_pp_is_file(path: Path | str) -> tuple[bool, bool]:
    """Return ``(is_candidate, is_valid)`` for a QuickControl 1D ``.info`` dataset."""
    kind, has_scans = classify_quickcontrol_info(path)
    if kind != "1d":
        return False, False
    return True, has_scans


@register_dataset_describer("QuickControl_PP")
def _describe_quickcontrol_pp(path: Path | str) -> dict | None:
    """Return polarisation channel metadata for a QuickControl 1D dataset."""
    try:
        info_path = _resolve_quickcontrol_info_path(path, expected_kind="1d")
    except (FileNotFoundError, ValueError):
        return None
    kind, has_scans = classify_quickcontrol_info(info_path)
    if kind != "1d" or not has_scans:
        return None
    scans = _find_quickcontrol_1d_scans(info_path)
    if scans["par"] and scans["per"]:
        state_names = ["Magic Angle", "Parallel", "Perpendicular"]
    elif scans["par"]:
        state_names = ["Parallel"]
    elif scans["per"]:
        state_names = ["Perpendicular"]
    else:
        state_names = ["Signal"]
    return {
        "n_spectra": 1,
        "n_slowmod": len(state_names),
        "state_names": state_names,
        "is_quickcontrol": True,
    }


@register_loader("QuickControl_PP")
def read_QuickControl_PP(
    datafilename: str,
    *,
    load_single_scans: bool = True,
    **kwargs,
) -> LoaderResult:
    """Read a PhaseTech QuickControl 1D pump-probe dataset (``.info`` + ``.scan``).

    When both parallel (``_PAR#``) and perpendicular (``_PER#``) scan series are
    present, the isotropic Magic Angle signal ``(PAR + 2 * PER) / 3`` is placed
    at channel 0 so it is active by default, followed by ``Parallel`` (channel 1)
    and ``Perpendicular`` (channel 2).

    Parameters
    ----------
    datafilename : str
        Path to ``<prefix>.info``, bare ``<prefix>``, a sibling ``.scan`` file,
        or a folder containing a single 1D QuickControl dataset.
    load_single_scans : bool, optional
        Whether to populate the 4D single-scan array ``Zss_R`` (default: True).

    Returns
    -------
    LoaderResult : tuple
        ``(Zavg_R, delays, probe, Units, Nscans, Zss_R, Zstdv)``
    """
    info_path = _resolve_quickcontrol_info_path(datafilename, expected_kind="1d")
    info = parse_quickcontrol_info(info_path)
    kind = _quickcontrol_exp_kind(info)
    if kind == "2d":
        raise ValueError(
            f"File {info_path.name} is a 2D QuickControl dataset; use data_type='QuickControl_2D'."
        )
    if kind != "1d":
        raise ValueError(f"File {info_path.name} is not a valid QuickControl 1D .info header.")

    scans = _find_quickcontrol_1d_scans(info_path)
    has_par = len(scans["par"]) > 0
    has_per = len(scans["per"]) > 0
    has_unpol = len(scans["unpol"]) > 0

    if not (has_par or has_per or has_unpol):
        raise ValueError(f"No 1D .scan files found for QuickControl dataset {info_path.stem!r}.")

    expected_axis0 = _expected_quickcontrol_axis0(info, "1d")
    expected_rows = int(expected_axis0.size) if expected_axis0 is not None else None
    footer_spec_parts: list[np.ndarray] = []

    if has_par and has_per:
        raw_delays_par, par_stack, _, par_f_raw, par_part = _stack_quickcontrol_scans(
            scans["par"],
            n_rows_ref=expected_rows,
            expected_n_rows=expected_rows,
            expected_axis0=expected_axis0,
        )
        n_pix = int(par_stack.shape[1])
        raw_delays_per, per_stack, _, per_f_raw, per_part = _stack_quickcontrol_scans(
            scans["per"],
            n_rows_ref=expected_rows,
            n_pix_ref=n_pix,
            expected_n_rows=expected_rows,
            expected_axis0=expected_axis0,
        )
        n_par = par_stack.shape[-1]
        n_per = per_stack.shape[-1]
        n_delays = max(int(par_stack.shape[0]), int(per_stack.shape[0]))
        par_stack = _pad_scan_stack_rows(par_stack, n_delays)
        per_stack = _pad_scan_stack_rows(per_stack, n_delays)
        if len(raw_delays_per) > len(raw_delays_par) or (
            par_part and not per_part and len(raw_delays_per) == len(raw_delays_par)
        ):
            raw_delays = raw_delays_per
        else:
            raw_delays = raw_delays_par
        if par_f_raw is not None:
            footer_spec_parts.append(par_f_raw)
        if per_f_raw is not None:
            footer_spec_parts.append(per_f_raw)
        n_common = min(n_par, n_per)

        import warnings

        with warnings.catch_warnings(), np.errstate(invalid="ignore"):
            warnings.simplefilter("ignore", RuntimeWarning)
            avg_par = np.nanmean(par_stack, axis=-1)
            avg_per = np.nanmean(per_stack, axis=-1)
            avg_ma = (avg_par + 2.0 * avg_per) / 3.0

            ss_par_common = par_stack[:, :, :n_common]
            ss_per_common = per_stack[:, :, :n_common]
            ss_ma_common = (ss_par_common + 2.0 * ss_per_common) / 3.0

            Zavg_R = np.stack([avg_ma, avg_par, avg_per], axis=2)
            std_ma = (
                np.nanstd(ss_ma_common, axis=-1, ddof=1)
                if n_common > 1
                else np.zeros_like(avg_ma)
            )
            std_par = (
                np.nanstd(par_stack, axis=-1, ddof=1) if n_par > 1 else np.zeros_like(avg_par)
            )
            std_per = (
                np.nanstd(per_stack, axis=-1, ddof=1) if n_per > 1 else np.zeros_like(avg_per)
            )
        Zstdv = np.stack([std_ma, std_par, std_per], axis=2)
        Nscans: int | float = int(n_common)
        if load_single_scans and n_common >= 1:
            Zss_R = np.stack([ss_ma_common, ss_par_common, ss_per_common], axis=2)
        else:
            Zss_R = np.full((*Zavg_R.shape, 1), np.nan, dtype=np.float64)
        detectors = ["Magic Angle", "Parallel", "Perpendicular"]
    else:
        if has_par:
            chan_files = scans["par"]
            detectors = ["Parallel"]
        elif has_per:
            chan_files = scans["per"]
            detectors = ["Perpendicular"]
        else:
            chan_files = scans["unpol"]
            detectors = ["Signal"]

        raw_delays, ch_stack, _, ch_f_raw, _ = _stack_quickcontrol_scans(
            chan_files,
            n_rows_ref=expected_rows,
            expected_n_rows=expected_rows,
            expected_axis0=expected_axis0,
        )
        if ch_f_raw is not None:
            footer_spec_parts.append(ch_f_raw)
        n_delays, n_pix, n_ch = ch_stack.shape
        import warnings

        with warnings.catch_warnings(), np.errstate(invalid="ignore"):
            warnings.simplefilter("ignore", RuntimeWarning)
            avg_ch = np.nanmean(ch_stack, axis=-1)
            std_ch = np.nanstd(ch_stack, axis=-1, ddof=1) if n_ch > 1 else np.zeros_like(avg_ch)
        Zavg_R = avg_ch[:, :, np.newaxis]
        Zstdv = std_ch[:, :, np.newaxis]
        Nscans = int(n_ch)
        if load_single_scans and n_ch >= 1:
            Zss_R = ch_stack[:, :, np.newaxis, :]
        else:
            Zss_R = np.full((*Zavg_R.shape, 1), np.nan, dtype=np.float64)

    delay_unit_raw = info.get("Delay Units", "fs").strip().lower()
    if delay_unit_raw == "fs":
        delays = raw_delays / 1000.0
        unitsT = "ps"
    elif delay_unit_raw == "ns":
        delays = raw_delays
        unitsT = "ns"
    else:
        delays = raw_delays
        unitsT = "ps"

    probe, unitsL, _display_L, cal_source, cal_level = _resolve_quickcontrol_probe_axis(
        info, n_pix, info_path, check_csv_override=True
    )

    spec_arr: np.ndarray | None = None
    spec_file = info_path.parent / f"{info_path.stem}.spec"
    if spec_file.is_file():
        try:
            cand_spec = np.loadtxt(spec_file, dtype=np.float64).ravel()
            if cand_spec.size == n_pix:
                spec_arr = cand_spec
        except Exception:
            spec_arr = None
    if spec_arr is None and footer_spec_parts:
        spec_arr = _extract_quickcontrol_footer_probe_spectrum(
            np.concatenate(footer_spec_parts, axis=-1)
        )

    if probe.size > 1 and not np.all(np.diff(probe) >= 0):
        p_order = np.argsort(probe)
        probe = probe[p_order]
        Zavg_R = Zavg_R[:, p_order, :]
        Zstdv = Zstdv[:, p_order, :]
        if Zss_R is not None and Zss_R.ndim == 4 and Zss_R.shape[1] == n_pix:
            Zss_R = Zss_R[:, p_order, :, :]
        if spec_arr is not None and spec_arr.size == p_order.size:
            spec_arr = spec_arr[p_order]

    Units = hlp.units2dic(unitsL, unitsT, "x1E3")
    Units["cal_source"] = cal_source
    if cal_level is not None:
        Units["cal_level"] = cal_level
    Units["detectors"] = detectors
    Units["quickcontrol_info"] = info
    if isinstance(Nscans, int) and Nscans > 0:
        Units["scan_ids"] = list(range(Nscans))
    if spec_arr is not None:
        Units["probe_spectrum"] = spec_arr

    sample_info = _format_quickcontrol_sample_info(info, state_names=detectors)
    if sample_info:
        Units["sample_info"] = sample_info

    return Zavg_R, delays, probe, Units, Nscans, Zss_R, Zstdv



