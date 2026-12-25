"""Self-contained VPT2/GVPT2 2D-IR simulation engine & recipe loader.

Reads compact ``eigenstates.json`` / ``eigenstates.h5`` files produced by
``orca_vpt2_2dir`` (plus lightweight ``.2dir.toml`` simulation recipes) and
synthesizes full :class:`~pymorgan.twoD.Dataset2D` cubes on the fly using
BLAS-vectorized Liouville-pathway sums. Requires no dependency on
``orca_vpt2_2dir``.
"""

from __future__ import annotations

import json
import os
import time
import tomllib
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field, replace
from os import PathLike
from pathlib import Path
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import expm
from scipy.special import wofz

ProgressCallback = Callable[[int, int, str], bool | None]


class Vpt2SimulationCancelled(Exception):
    """Raised when a VPT2/GVPT2 2D-IR simulation is aborted by the user."""


def _check_progress(
    cb: ProgressCallback | None,
    done: int,
    total: int,
    message: str,
) -> None:
    if cb is not None and cb(done, max(total, 1), message) is False:
        raise Vpt2SimulationCancelled("VPT2 2D-IR simulation aborted by user.")


PYMORGAN_EIGENSTATES_SCHEMA = "vpt2_eigenstates_v1"
PYMORGAN_RECIPE_SCHEMA = "vpt2_2dir_recipe_v1"

Polarization = Literal["ZZZZ", "ZZXX", "ZXXZ", "MA"]
Lineshape = Literal["lorentzian", "voigt"]

_VALID_POLARIZATIONS: tuple[Polarization, ...] = ("ZZZZ", "ZZXX", "ZXXZ", "MA")
_VALID_LINESHAPES: tuple[Lineshape, ...] = ("lorentzian", "voigt")

_C_LIGHT_CM_S = 2.99792458e10
_TWO_PI_C_FS = 2.0 * np.pi * _C_LIGHT_CM_S * 1.0e-15
_AU_DIPOLE_TO_DEBYE = 2.54174647319
_IR_KM_MOL_PER_CM1_D2 = 2.5066432004625194  # A [km/mol] = factor * nu [cm^-1] * |mu [D]|^2
_KM_MOL_CM_TO_EPSILON = 100.0 / np.log(10.0)


@dataclass(frozen=True)
class Vpt2Eigenstates:
    """Compact VPT2/GVPT2 eigenstate and 3D transition dipole container."""

    method: str
    zero_point_energy_cm1: float
    x_matrix_cm1: NDArray[np.float64]
    energies_1q_cm1: NDArray[np.float64]
    energies_2q_cm1: NDArray[np.float64]
    eigvecs_1q: NDArray[np.float64]
    eigvecs_2q: NDArray[np.float64]
    mu_01_au: NDArray[np.float64]
    mu_02_au: NDArray[np.float64]
    mu_12_au: NDArray[np.float64]
    labels_1q: tuple[str, ...]
    labels_2q: tuple[str, ...]
    energies_polyad_cm1: NDArray[np.float64] | None = None
    mu_polyad_au: NDArray[np.float64] | None = None
    polyad_occupations: NDArray[np.float64] | None = None
    fermi_resonances: tuple[dict[str, Any], ...] = ()
    dd_resonances: tuple[dict[str, Any], ...] = ()
    harmonic_active: dict[str, Any] | None = None
    simulation_defaults: dict[str, Any] = field(default_factory=dict)
    source_path: str | None = None

    @property
    def has_polyad(self) -> bool:
        return self.mu_polyad_au is not None

    @property
    def mu_01_debye(self) -> NDArray[np.float64]:
        return self.mu_01_au * _AU_DIPOLE_TO_DEBYE

    @property
    def mu_02_debye(self) -> NDArray[np.float64]:
        return self.mu_02_au * _AU_DIPOLE_TO_DEBYE

    @property
    def ir_intensities_1q_km_mol(self) -> NDArray[np.float64]:
        return (
            _IR_KM_MOL_PER_CM1_D2
            * np.maximum(self.energies_1q_cm1, 0.0)
            * np.sum(self.mu_01_debye**2, axis=-1)
        )

    @property
    def ir_intensities_2q_km_mol(self) -> NDArray[np.float64]:
        if len(self.mu_02_au) == 0:
            return np.zeros(0, dtype=np.float64)
        return (
            _IR_KM_MOL_PER_CM1_D2
            * np.maximum(self.energies_2q_cm1, 0.0)
            * np.sum(self.mu_02_debye**2, axis=-1)
        )


@dataclass(frozen=True)
class Vpt2SimConfig:
    """Parameters controlling on-the-fly VPT2 2D-IR synthesis."""

    pump_range_cm1: tuple[float, float] = (1600.0, 1800.0)
    probe_range_cm1: tuple[float, float] = (1600.0, 1800.0)
    use_resolution: bool = True
    resolution_cm1: float = 0.5
    n_pump: int = 251
    n_probe: int = 251
    lineshape: Lineshape = "lorentzian"
    gamma_cm1: float = 5.0
    sigma_cm1: float = 0.0
    waiting_times_fs: tuple[float, ...] = (0.0, 100.0, 250.0, 500.0, 2000.0)
    include_interstate_coherences: bool = False
    interstate_dephasing_cm1: float = 15.0
    full_polyad_response: bool = True
    ffcf_delta_cm1: float = 0.0
    ffcf_tau_c_fs: float = 500.0
    cross_peak_correlation: float = 0.0
    population_lifetime_fs: float | None = None
    kubo_n_time: int = 201
    polarizations: tuple[Polarization, ...] = ("MA",)
    include_components: bool = False
    include_diagonal: bool = False
    include_diff: bool = False
    shifts_1q_cm1: tuple[float, ...] = ()

    def grid_axes(self) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        p0, p1 = float(self.pump_range_cm1[0]), float(self.pump_range_cm1[1])
        r0, r1 = float(self.probe_range_cm1[0]), float(self.probe_range_cm1[1])
        if p0 >= p1:
            p1 = p0 + 100.0
        if r0 >= r1:
            r1 = r0 + 100.0
        if self.use_resolution and self.resolution_cm1 > 0.0:
            res = float(self.resolution_cm1)
            n_pu = max(2, int(round((p1 - p0) / res)) + 1)
            n_pr = max(2, int(round((r1 - r0) / res)) + 1)
        else:
            n_pu = max(2, int(self.n_pump))
            n_pr = max(2, int(self.n_probe))
        return (
            np.linspace(p0, p1, n_pu, dtype=np.float64),
            np.linspace(r0, r1, n_pr, dtype=np.float64),
        )

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["pump_range_cm1"] = list(self.pump_range_cm1)
        d["probe_range_cm1"] = list(self.probe_range_cm1)
        d["waiting_times_fs"] = list(self.waiting_times_fs)
        d["polarizations"] = list(self.polarizations)
        d["shifts_1q_cm1"] = list(self.shifts_1q_cm1)
        return d

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> Vpt2SimConfig:
        valid_fields = set(cls.__dataclass_fields__)
        kwargs: dict[str, Any] = {}
        for k, v in raw.items():
            if k not in valid_fields:
                continue
            if k in ("pump_range_cm1", "probe_range_cm1"):
                kwargs[k] = (float(v[0]), float(v[1]))
            elif k in ("waiting_times_fs", "shifts_1q_cm1"):
                kwargs[k] = tuple(float(x) for x in v)
            elif k == "polarizations":
                kwargs[k] = tuple(str(x).upper() for x in v if str(x).upper() in _VALID_POLARIZATIONS) or ("ZZZZ",)
            else:
                kwargs[k] = v
        return cls(**kwargs)


# --------------------------------------------------------------------------- #
#                           Detection & I/O                                   #
# --------------------------------------------------------------------------- #
def _decode_str(val: Any) -> str:
    if isinstance(val, (bytes, np.bytes_)):
        return val.decode("utf-8", errors="replace")
    return str(val)


def is_vpt2_recipe_file(path: Path) -> bool:
    """Return True if ``path`` is a ``.2dir.toml`` VPT2 simulation recipe."""
    name_low = path.name.lower()
    if not path.is_file() or not name_low.endswith(".toml") or name_low.endswith(".pmrecipe.toml"):
        return False
    if name_low.endswith(".2dir.toml"):
        return True
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
        if data.get("pymorgan_schema") == PYMORGAN_RECIPE_SCHEMA:
            return True
        if "eigenstates" in data and isinstance(data.get("grid"), dict):
            return True
    except Exception:
        return False
    return False


def is_vpt2_eigenstates_file(path: Path) -> bool:
    """Return True if ``path`` is a VPT2/GVPT2 ``eigenstates.json`` or ``eigenstates.h5``."""
    if not path.is_file():
        return False
    suf = path.suffix.lower()
    if suf == ".json":
        try:
            # Fast peek avoids parsing huge unrelated JSON files
            head = path.read_text(encoding="utf-8", errors="ignore")[:8192]
            if PYMORGAN_EIGENSTATES_SCHEMA in head:
                return True
            if "energies_1q_cm1" not in head:
                return False
            data = json.loads(path.read_text(encoding="utf-8"))
            return all(
                k in data for k in ("energies_1q_cm1", "energies_2q_cm1", "mu_01_au", "mu_12_au")
            )
        except Exception:
            return False
    if suf in (".h5", ".hdf5"):
        try:
            import h5py

            if not h5py.is_hdf5(path):
                return False
            with h5py.File(path, "r") as f:
                pm_fmt = _decode_str(f.attrs.get("pymorgan_format", ""))
                if pm_fmt in ("1D", "2D"):
                    return False
                if _decode_str(f.attrs.get("pymorgan_schema", "")) == PYMORGAN_EIGENSTATES_SCHEMA:
                    return True
                return all(
                    k in f for k in ("energies_1q_cm1", "energies_2q_cm1", "mu_01_au", "mu_12_au")
                )
        except Exception:
            return False
    return False


def is_vpt2_sim_file(path: Path | str) -> bool:
    """Return True if ``path`` is a ``.2dir.toml`` recipe or VPT2 eigenstates file."""
    p = Path(path)
    return is_vpt2_recipe_file(p) or is_vpt2_eigenstates_file(p)


def load_vpt2_eigenstates(path: str | PathLike) -> Vpt2Eigenstates:
    """Load VPT2/GVPT2 eigenstates from JSON or HDF5."""
    in_path = Path(path).expanduser().resolve()
    if not in_path.is_file():
        raise FileNotFoundError(f"VPT2 eigenstates file not found: {in_path}")

    suf = in_path.suffix.lower()
    if suf == ".json":
        data = json.loads(in_path.read_text(encoding="utf-8"))
        return Vpt2Eigenstates(
            method=str(data.get("method", "hdcpt2")),
            zero_point_energy_cm1=float(data.get("zero_point_energy_cm1", 0.0)),
            x_matrix_cm1=np.asarray(data["x_matrix_cm1"], dtype=np.float64),
            energies_1q_cm1=np.asarray(data["energies_1q_cm1"], dtype=np.float64),
            energies_2q_cm1=np.asarray(data["energies_2q_cm1"], dtype=np.float64),
            eigvecs_1q=np.asarray(data["eigvecs_1q"], dtype=np.float64),
            eigvecs_2q=np.asarray(data["eigvecs_2q"], dtype=np.float64),
            mu_01_au=np.asarray(data["mu_01_au"], dtype=np.float64),
            mu_02_au=np.asarray(
                data.get("mu_02_au", np.zeros((0, 3), dtype=np.float64)), dtype=np.float64
            ),
            mu_12_au=np.asarray(data["mu_12_au"], dtype=np.float64),
            labels_1q=tuple(str(x) for x in data.get("labels_1q", [])),
            labels_2q=tuple(str(x) for x in data.get("labels_2q", [])),
            energies_polyad_cm1=(
                np.asarray(data["energies_polyad_cm1"], dtype=np.float64)
                if data.get("energies_polyad_cm1") is not None
                else None
            ),
            mu_polyad_au=(
                np.asarray(data["mu_polyad_au"], dtype=np.float64)
                if data.get("mu_polyad_au") is not None
                else None
            ),
            polyad_occupations=(
                np.asarray(data["polyad_occupations"], dtype=np.float64)
                if data.get("polyad_occupations") is not None
                else None
            ),
            fermi_resonances=tuple(data.get("fermi_resonances", []) or []),
            dd_resonances=tuple(data.get("dd_resonances", []) or []),
            harmonic_active=(
                dict(data["harmonic_active"]) if isinstance(data.get("harmonic_active"), dict) else None
            ),
            simulation_defaults=(
                dict(data["simulation_defaults"])
                if isinstance(data.get("simulation_defaults"), dict)
                else {}
            ),
            source_path=str(in_path),
        )

    if suf in (".h5", ".hdf5"):
        import h5py

        with h5py.File(in_path, "r") as f:
            fermi_raw = json.loads(_decode_str(f.attrs.get("fermi_resonances_json", "[]")))
            dd_raw = json.loads(_decode_str(f.attrs.get("dd_resonances_json", "[]")))
            sim_defs = json.loads(_decode_str(f.attrs.get("simulation_defaults_json", "{}")))
            harm_act = (
                json.loads(_decode_str(f.attrs["harmonic_active_json"]))
                if "harmonic_active_json" in f.attrs
                else None
            )
            return Vpt2Eigenstates(
                method=_decode_str(f.attrs.get("method", "hdcpt2")),
                zero_point_energy_cm1=float(f.attrs.get("zero_point_energy_cm1", 0.0)),
                x_matrix_cm1=np.asarray(f["x_matrix_cm1"][:], dtype=np.float64),
                energies_1q_cm1=np.asarray(f["energies_1q_cm1"][:], dtype=np.float64),
                energies_2q_cm1=np.asarray(f["energies_2q_cm1"][:], dtype=np.float64),
                eigvecs_1q=np.asarray(f["eigvecs_1q"][:], dtype=np.float64),
                eigvecs_2q=np.asarray(f["eigvecs_2q"][:], dtype=np.float64),
                mu_01_au=np.asarray(f["mu_01_au"][:], dtype=np.float64),
                mu_02_au=(
                    np.asarray(f["mu_02_au"][:], dtype=np.float64)
                    if "mu_02_au" in f
                    else np.zeros((0, 3), dtype=np.float64)
                ),
                mu_12_au=np.asarray(f["mu_12_au"][:], dtype=np.float64),
                labels_1q=tuple(_decode_str(x) for x in f["labels_1q"][:]),
                labels_2q=tuple(_decode_str(x) for x in f["labels_2q"][:]),
                energies_polyad_cm1=(
                    np.asarray(f["energies_polyad_cm1"][:], dtype=np.float64)
                    if "energies_polyad_cm1" in f
                    else None
                ),
                mu_polyad_au=(
                    np.asarray(f["mu_polyad_au"][:], dtype=np.float64)
                    if "mu_polyad_au" in f
                    else None
                ),
                polyad_occupations=(
                    np.asarray(f["polyad_occupations"][:], dtype=np.float64)
                    if "polyad_occupations" in f
                    else None
                ),
                fermi_resonances=tuple(fermi_raw),
                dd_resonances=tuple(dd_raw),
                harmonic_active=harm_act,
                simulation_defaults=sim_defs if isinstance(sim_defs, dict) else {},
                source_path=str(in_path),
            )

    raise ValueError(f"Unsupported VPT2 eigenstates format: {in_path.suffix!r}")


# --------------------------------------------------------------------------- #
#                 Occupations, Shifts, Regions & Pathways                     #
# --------------------------------------------------------------------------- #
def _build_mode_occupations(eig: Vpt2Eigenstates) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    n_1q = len(eig.energies_1q_cm1)
    n_2q = len(eig.energies_2q_cm1)
    n_exc = n_1q + n_2q
    expected_2q = n_1q * (n_1q + 1) // 2
    if (
        n_1q > 0
        and n_2q == expected_2q
        and eig.eigvecs_1q.shape == (n_exc, n_1q)
        and eig.eigvecs_2q.shape == (n_exc, n_2q)
    ):
        n_basis = np.zeros((n_exc, n_1q), dtype=np.float64)
        for m in range(n_1q):
            n_basis[m, m] = 1.0
        row = n_1q
        for m in range(n_1q):
            for n in range(m, n_1q):
                n_basis[row, m] += 1.0
                n_basis[row, n] += 1.0
                row += 1
        return (eig.eigvecs_1q**2).T @ n_basis, (eig.eigvecs_2q**2).T @ n_basis

    occ_1q = np.eye(n_1q, dtype=np.float64)
    occ_2q = np.zeros((n_2q, max(n_1q, 1)), dtype=np.float64)
    if n_1q > 0:
        row = 0
        for m in range(n_1q):
            for n in range(m, n_1q):
                if row < n_2q:
                    occ_2q[row, m] += 1.0
                    occ_2q[row, n] += 1.0
                row += 1
    return occ_1q, occ_2q


def _classify_diagonal_esa(
    eig: Vpt2Eigenstates,
    *,
    full_polyad_response: bool,
) -> NDArray[np.bool_]:
    occ_1q, occ_2q = _build_mode_occupations(eig)
    n_1q = len(eig.energies_1q_cm1)
    if full_polyad_response:
        if eig.energies_polyad_cm1 is not None:
            e_exc = np.asarray(eig.energies_polyad_cm1[1:], dtype=np.float64)
        else:
            e_exc = np.concatenate([eig.energies_1q_cm1, eig.energies_2q_cm1])
        n_first = len(e_exc)
        if eig.polyad_occupations is not None and eig.polyad_occupations.shape == (n_first, n_1q):
            occ_exc = np.asarray(eig.polyad_occupations, dtype=np.float64)
        else:
            occ_base = np.vstack([occ_1q, occ_2q])
            if n_first > occ_base.shape[0]:
                occ_exc = np.zeros((n_first, occ_base.shape[1]), dtype=np.float64)
                occ_exc[: occ_base.shape[0], :] = occ_base
            else:
                occ_exc = occ_base[:n_first]
        e_c = e_exc
        occ_c = occ_exc
    else:
        e_exc = np.asarray(eig.energies_1q_cm1, dtype=np.float64)
        e_c = np.asarray(eig.energies_2q_cm1, dtype=np.float64)
        occ_exc = occ_1q
        occ_c = occ_2q

    n_d, n_c = len(e_exc), len(e_c)
    esa_is_diag = np.zeros((n_d, n_c), dtype=bool)
    if n_d == 0 or n_c == 0:
        return esa_is_diag

    for d in range(n_d):
        w3_vec = e_c - e_exc[d]
        dn_mat = occ_c - occ_exc[d][None, :]
        costs = ((w3_vec[:, None] - e_exc[None, :]) / 150.0) ** 2 + np.sum(
            (dn_mat[:, None, :] - occ_exc[None, :, :]) ** 2, axis=-1
        )
        esa_is_diag[d, :] = np.argmin(costs, axis=1) == d
        if full_polyad_response:
            esa_is_diag[d, e_c <= e_exc[d]] = False
    return esa_is_diag


def apply_fundamental_shifts(
    eig: Vpt2Eigenstates,
    shifts_1q_cm1: Sequence[float] | None,
) -> Vpt2Eigenstates:
    """Propagate per-mode 1q frequency shifts to 1q, 2q, and polyad energies."""
    if not shifts_1q_cm1:
        return eig
    n_1q = len(eig.energies_1q_cm1)
    s_vec = np.zeros(n_1q, dtype=np.float64)
    n_copy = min(n_1q, len(shifts_1q_cm1))
    s_vec[:n_copy] = np.asarray(shifts_1q_cm1[:n_copy], dtype=np.float64)
    if not np.any(s_vec != 0.0):
        return eig

    occ_1q, occ_2q = _build_mode_occupations(eig)
    new_e1 = eig.energies_1q_cm1 + occ_1q @ s_vec
    new_e2 = eig.energies_2q_cm1 + occ_2q @ s_vec
    new_ep: NDArray[np.float64] | None = None
    if eig.energies_polyad_cm1 is not None:
        new_ep = eig.energies_polyad_cm1.copy()
        n_exc = len(new_ep) - 1
        if eig.polyad_occupations is not None and eig.polyad_occupations.shape == (n_exc, n_1q):
            new_ep[1:] += eig.polyad_occupations @ s_vec
        else:
            occ_base = np.vstack([occ_1q, occ_2q])
            m = min(n_exc, occ_base.shape[0])
            new_ep[1 : 1 + m] += occ_base[:m] @ s_vec
    return replace(
        eig,
        energies_1q_cm1=new_e1,
        energies_2q_cm1=new_e2,
        energies_polyad_cm1=new_ep,
    )


def compute_vpt2_full_range(
    eig: Vpt2Eigenstates,
    *,
    full_polyad_response: bool = True,
    pad_cm1: float = 75.0,
    min_span_cm1: float = 160.0,
    step_round_cm1: float = 5.0,
) -> tuple[float, float]:
    """Compute a square pump/probe range covering all anharmonic bands."""
    freqs = [float(x) for x in eig.energies_1q_cm1]
    if not freqs:
        if len(eig.energies_2q_cm1) > 0:
            freqs = [float(x) for x in eig.energies_2q_cm1]
        else:
            return (0.0, float(min_span_cm1))

    mu01_sq_max = float(np.max(np.sum(eig.mu_01_au**2, axis=-1))) if len(eig.mu_01_au) else 0.0
    fermi_2q = {int(fr["idx_2q"]) for fr in eig.fermi_resonances if "idx_2q" in fr}
    for idx2, e2 in enumerate(eig.energies_2q_cm1):
        mu02_sq = float(np.sum(eig.mu_02_au[idx2] ** 2)) if len(eig.mu_02_au) > idx2 else 0.0
        if idx2 in fermi_2q or (mu01_sq_max > 0.0 and mu02_sq >= 0.02 * mu01_sq_max):
            freqs.append(float(e2))

    lo_base, hi_base = min(freqs), max(freqs)
    use_polyad = bool(
        full_polyad_response
        and eig.energies_polyad_cm1 is not None
        and eig.mu_polyad_au is not None
    )
    esa_is_diag = _classify_diagonal_esa(eig, full_polyad_response=use_polyad)

    if use_polyad:
        assert eig.energies_polyad_cm1 is not None and eig.mu_polyad_au is not None
        e_exc = eig.energies_polyad_cm1[1:]
        mu0_sq = np.sum(eig.mu_polyad_au[0, 1:] ** 2, axis=-1)
        mu_ac_sq = np.sum(eig.mu_polyad_au[1:, 1:] ** 2, axis=-1)
        m0_max = float(np.max(mu0_sq)) if len(mu0_sq) else 0.0
        for a in range(len(e_exc)):
            if e_exc[a] < lo_base - 5.0 or e_exc[a] > hi_base + 5.0:
                continue
            row_max = float(np.max(mu_ac_sq[a])) if len(e_exc) else 0.0
            is_bright = m0_max > 0.0 and mu0_sq[a] >= 0.01 * m0_max
            for c in range(len(e_exc)):
                if e_exc[c] <= e_exc[a]:
                    continue
                w3 = float(e_exc[c] - e_exc[a])
                if esa_is_diag[a, c] or (
                    is_bright
                    and row_max > 0.0
                    and mu_ac_sq[a, c] >= 0.01 * row_max
                    and (lo_base - 250.0 <= w3 <= hi_base + 250.0)
                ):
                    freqs.append(w3)
    else:
        mu_12_sq = np.sum(eig.mu_12_au**2, axis=-1)
        for a, ea in enumerate(eig.energies_1q_cm1):
            row_max = float(np.max(mu_12_sq[a])) if len(eig.energies_2q_cm1) else 0.0
            for c, ec in enumerate(eig.energies_2q_cm1):
                w3 = float(ec - ea)
                if esa_is_diag[a, c] or (
                    row_max > 0.0
                    and mu_12_sq[a, c] >= 0.01 * row_max
                    and (lo_base - 250.0 <= w3 <= hi_base + 250.0)
                ):
                    freqs.append(w3)

    lo = max(0.0, float(min(freqs)) - float(pad_cm1))
    hi = float(max(freqs)) + float(pad_cm1)
    if hi - lo < min_span_cm1:
        mid = 0.5 * (lo + hi)
        lo = max(0.0, mid - 0.5 * float(min_span_cm1))
        hi = mid + 0.5 * float(min_span_cm1)
    if step_round_cm1 > 0.0:
        sr = float(step_round_cm1)
        lo = max(0.0, float(np.floor(lo / sr) * sr))
        hi = float(np.ceil(hi / sr) * sr)
    return (float(lo), float(hi))


def build_vpt2_region_presets(
    eig: Vpt2Eigenstates,
    *,
    full_polyad_response: bool = True,
    pad_cm1: float = 75.0,
    min_span_cm1: float = 140.0,
    cluster_gap_cm1: float = 350.0,
) -> list[dict[str, Any]]:
    """Build suggested diagonal and asymmetric cross-peak window presets."""
    use_polyad = bool(full_polyad_response and eig.has_polyad)
    lo_full, hi_full = compute_vpt2_full_range(
        eig, full_polyad_response=use_polyad, pad_cm1=pad_cm1
    )
    regions: list[dict[str, Any]] = [
        {
            "name": "Full Anharmonic Region",
            "pump_range_cm1": [float(lo_full), float(hi_full)],
            "probe_range_cm1": [float(lo_full), float(hi_full)],
        }
    ]
    centers = [float(x) for x in eig.energies_1q_cm1]
    mu01_sq_max = float(np.max(np.sum(eig.mu_01_au**2, axis=-1))) if len(eig.mu_01_au) else 0.0
    fermi_2q = {int(fr["idx_2q"]) for fr in eig.fermi_resonances if "idx_2q" in fr}
    for idx2, e2 in enumerate(eig.energies_2q_cm1):
        mu02_sq = float(np.sum(eig.mu_02_au[idx2] ** 2)) if len(eig.mu_02_au) > idx2 else 0.0
        if idx2 in fermi_2q or (mu01_sq_max > 0.0 and mu02_sq >= 0.02 * mu01_sq_max):
            centers.append(float(e2))

    centers = sorted(centers)
    if len(centers) < 2:
        return regions
    clusters: list[list[float]] = [[centers[0]]]
    for c in centers[1:]:
        if c - clusters[-1][-1] <= float(cluster_gap_cm1):
            clusters[-1].append(c)
        else:
            clusters.append([c])
    if len(clusters) < 2:
        return regions

    def _win(vals: list[float]) -> list[float]:
        lo = max(0.0, min(vals) - float(pad_cm1))
        hi = max(vals) + float(pad_cm1)
        if hi - lo < float(min_span_cm1):
            mid = 0.5 * (lo + hi)
            lo = max(0.0, mid - 0.5 * float(min_span_cm1))
            hi = mid + 0.5 * float(min_span_cm1)
        return [
            max(0.0, float(np.floor(lo / 5.0) * 5.0)),
            float(np.ceil(hi / 5.0) * 5.0),
        ]

    win_list = [_win(cl) for cl in clusters]
    if len(clusters) == 2:
        labels = [
            f"Low-Freq ({win_list[0][0]:.0f}-{win_list[0][1]:.0f} cm^-1)",
            f"High-Freq ({win_list[1][0]:.0f}-{win_list[1][1]:.0f} cm^-1)",
        ]
    else:
        labels = [f"Region {i} ({w[0]:.0f}-{w[1]:.0f} cm^-1)" for i, w in enumerate(win_list, 1)]
    for lbl, w in zip(labels, win_list, strict=True):
        regions.append({"name": lbl, "pump_range_cm1": w, "probe_range_cm1": w})
    for i in range(len(win_list)):
        for j in range(i + 1, len(win_list)):
            regions.append(
                {
                    "name": f"Cross-Peaks: {labels[i]} -> {labels[j]}",
                    "pump_range_cm1": win_list[i],
                    "probe_range_cm1": win_list[j],
                }
            )
            regions.append(
                {
                    "name": f"Cross-Peaks: {labels[j]} -> {labels[i]}",
                    "pump_range_cm1": win_list[j],
                    "probe_range_cm1": win_list[i],
                }
            )
    return regions


def default_config_for_eigenstates(eig: Vpt2Eigenstates) -> Vpt2SimConfig:
    """Create a sensible default :class:`Vpt2SimConfig` from eigenstate metadata."""
    defs = eig.simulation_defaults or {}
    use_polyad = bool(defs.get("full_polyad_response", eig.has_polyad) and eig.has_polyad)
    regions = defs.get("regions") or build_vpt2_region_presets(eig, full_polyad_response=use_polyad)
    full_rng = defs.get("full_omega_range_cm1")
    if full_rng and len(full_rng) == 2:
        p_rng = (float(full_rng[0]), float(full_rng[1]))
    else:
        p_rng = compute_vpt2_full_range(eig, full_polyad_response=use_polyad)
    # Default to highest-frequency cluster for wide multi-region molecules (> 1200 cm^-1)
    diag_regs = [r for r in regions[1:] if r.get("pump_range_cm1") == r.get("probe_range_cm1")]
    if len(diag_regs) >= 2 and (p_rng[1] - p_rng[0]) > 1200.0:
        hi = diag_regs[-1]["pump_range_cm1"]
        init_rng = (float(hi[0]), float(hi[1]))
    else:
        init_rng = p_rng
    pols = tuple(
        str(p).upper()
        for p in defs.get("polarizations", ("MA",))
        if str(p).upper() in _VALID_POLARIZATIONS
    ) or ("MA",)
    t2s = tuple(float(x) for x in defs.get("waiting_times_fs", (0.0, 100.0, 250.0, 500.0, 2000.0)))
    return Vpt2SimConfig(
        pump_range_cm1=init_rng,
        probe_range_cm1=init_rng,
        use_resolution=True,
        resolution_cm1=float(defs.get("resolution_cm1", 0.5)),
        n_pump=int(defs.get("n_points", 251)),
        n_probe=int(defs.get("n_points", 251)),
        lineshape=("voigt" if defs.get("lineshape") == "voigt" else "lorentzian"),
        gamma_cm1=float(defs.get("gamma_cm1", 5.0)),
        sigma_cm1=float(defs.get("sigma_cm1", 0.0)),
        waiting_times_fs=t2s,
        include_interstate_coherences=bool(defs.get("include_interstate_coherences", False)),
        interstate_dephasing_cm1=float(defs.get("interstate_dephasing_cm1", 15.0)),
        full_polyad_response=use_polyad,
        polarizations=pols,  # type: ignore[arg-type]
        include_components=bool(defs.get("include_components", False)),
        include_diagonal=bool(defs.get("include_diagonal", False)),
        include_diff=bool(defs.get("include_diff", False)),
    )


# --------------------------------------------------------------------------- #
#                       TOML Recipe Load / Save                               #
# --------------------------------------------------------------------------- #
def load_vpt2_recipe(
    path: str | PathLike,
) -> tuple[Vpt2Eigenstates, Vpt2SimConfig, Path, str, list[dict[str, Any]]]:
    """Load a ``.2dir.toml`` recipe and its referenced eigenstates archive."""
    rec_path = Path(path).expanduser().resolve()
    data = tomllib.loads(rec_path.read_text(encoding="utf-8"))
    raw_eig = str(data.get("eigenstates", "eigenstates.json"))
    eig_path = Path(raw_eig)
    if not eig_path.is_absolute():
        eig_path = (rec_path.parent / eig_path).resolve()
    eig = load_vpt2_eigenstates(eig_path)

    grid = data.get("grid", {}) or {}
    dyn = data.get("dynamics", {}) or {}
    states = data.get("states", {}) or {}
    regions = list(data.get("regions", []) or []) or build_vpt2_region_presets(
        eig, full_polyad_response=bool(dyn.get("full_polyad_response", eig.has_polyad))
    )
    def_cfg = default_config_for_eigenstates(eig)

    p_raw = grid.get("pump_range_cm1", list(def_cfg.pump_range_cm1))
    r_raw = grid.get("probe_range_cm1", list(def_cfg.probe_range_cm1))
    pols = tuple(
        str(p).upper()
        for p in states.get("polarizations", list(def_cfg.polarizations))
        if str(p).upper() in _VALID_POLARIZATIONS
    ) or ("MA",)
    shifts = tuple(float(x) for x in data.get("shifts_1q_cm1", ()))
    cfg = Vpt2SimConfig(
        pump_range_cm1=(float(p_raw[0]), float(p_raw[1])),
        probe_range_cm1=(float(r_raw[0]), float(r_raw[1])),
        use_resolution=bool(grid.get("use_resolution", True)),
        resolution_cm1=float(grid.get("resolution_cm1", 0.5)),
        n_pump=int(grid.get("n_pump", 251)),
        n_probe=int(grid.get("n_probe", 251)),
        lineshape=("voigt" if dyn.get("lineshape") == "voigt" else "lorentzian"),
        gamma_cm1=float(dyn.get("gamma_cm1", def_cfg.gamma_cm1)),
        sigma_cm1=float(dyn.get("sigma_cm1", def_cfg.sigma_cm1)),
        waiting_times_fs=tuple(
            float(x) for x in dyn.get("waiting_times_fs", list(def_cfg.waiting_times_fs))
        ),
        include_interstate_coherences=bool(dyn.get("include_interstate_coherences", False)),
        interstate_dephasing_cm1=float(dyn.get("interstate_dephasing_cm1", 15.0)),
        full_polyad_response=bool(dyn.get("full_polyad_response", eig.has_polyad) and eig.has_polyad),
        ffcf_delta_cm1=float(dyn.get("ffcf_delta_cm1", 0.0)),
        ffcf_tau_c_fs=float(dyn.get("ffcf_tau_c_fs", 500.0)),
        cross_peak_correlation=float(dyn.get("cross_peak_correlation", 0.0)),
        population_lifetime_fs=(
            float(dyn["population_lifetime_fs"])
            if dyn.get("population_lifetime_fs") is not None
            else None
        ),
        polarizations=pols,  # type: ignore[arg-type]
        include_components=bool(states.get("include_components", def_cfg.include_components)),
        include_diagonal=bool(states.get("include_diagonal", def_cfg.include_diagonal)),
        include_diff=bool(states.get("include_diff", def_cfg.include_diff)),
        shifts_1q_cm1=shifts,
    )
    sample_name = str(data.get("sample_name") or rec_path.stem.removesuffix(".2dir"))
    return eig, cfg, eig_path, sample_name, regions


def save_vpt2_recipe(
    path: str | PathLike,
    cfg: Vpt2SimConfig,
    eigenstates_path: str | PathLike,
    *,
    sample_name: str | None = None,
    regions: Sequence[dict[str, Any]] | None = None,
) -> Path:
    """Save a portable ``.2dir.toml`` VPT2 simulation recipe."""
    import tomlkit

    out_path = Path(path)
    if not out_path.name.lower().endswith(".toml"):
        out_path = out_path.with_name(out_path.name + ".2dir.toml")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    eig_p = Path(eigenstates_path).expanduser().resolve()
    try:
        rel_eig = Path(os.path.relpath(str(eig_p), str(out_path.parent.resolve()))).as_posix()
    except (OSError, ValueError):
        rel_eig = str(eig_p)

    doc = tomlkit.document()
    doc.add("pymorgan_schema", PYMORGAN_RECIPE_SCHEMA)
    doc.add("sample_name", str(sample_name or out_path.stem.removesuffix(".2dir")))
    doc.add("eigenstates", rel_eig)
    if cfg.shifts_1q_cm1 and any(x != 0.0 for x in cfg.shifts_1q_cm1):
        doc.add("shifts_1q_cm1", [float(x) for x in cfg.shifts_1q_cm1])

    grid = tomlkit.table()
    grid.add("pump_range_cm1", [float(cfg.pump_range_cm1[0]), float(cfg.pump_range_cm1[1])])
    grid.add("probe_range_cm1", [float(cfg.probe_range_cm1[0]), float(cfg.probe_range_cm1[1])])
    grid.add("use_resolution", bool(cfg.use_resolution))
    grid.add("resolution_cm1", float(cfg.resolution_cm1))
    grid.add("n_pump", int(cfg.n_pump))
    grid.add("n_probe", int(cfg.n_probe))
    doc.add("grid", grid)

    dyn = tomlkit.table()
    dyn.add("lineshape", str(cfg.lineshape))
    dyn.add("gamma_cm1", float(cfg.gamma_cm1))
    dyn.add("sigma_cm1", float(cfg.sigma_cm1))
    dyn.add("waiting_times_fs", [float(x) for x in cfg.waiting_times_fs])
    dyn.add("include_interstate_coherences", bool(cfg.include_interstate_coherences))
    dyn.add("interstate_dephasing_cm1", float(cfg.interstate_dephasing_cm1))
    dyn.add("full_polyad_response", bool(cfg.full_polyad_response))
    dyn.add("ffcf_delta_cm1", float(cfg.ffcf_delta_cm1))
    dyn.add("ffcf_tau_c_fs", float(cfg.ffcf_tau_c_fs))
    dyn.add("cross_peak_correlation", float(cfg.cross_peak_correlation))
    if cfg.population_lifetime_fs is not None:
        dyn.add("population_lifetime_fs", float(cfg.population_lifetime_fs))
    doc.add("dynamics", dyn)

    states = tomlkit.table()
    states.add("polarizations", [str(p) for p in cfg.polarizations])
    states.add("include_components", bool(cfg.include_components))
    states.add("include_diagonal", bool(cfg.include_diagonal))
    states.add("include_diff", bool(cfg.include_diff))
    doc.add("states", states)

    if regions:
        aot = tomlkit.aot()
        for reg in regions:
            tbl = tomlkit.table()
            tbl.add("name", str(reg["name"]))
            tbl.add("pump_range_cm1", [float(x) for x in reg["pump_range_cm1"]])
            tbl.add("probe_range_cm1", [float(x) for x in reg["probe_range_cm1"]])
            aot.append(tbl)
        doc.add("regions", aot)

    out_path.write_text(tomlkit.dumps(doc), encoding="utf-8")
    return out_path.resolve()


# --------------------------------------------------------------------------- #
#                       Core BLAS 2D-IR / 1D-IR Math                          #
# --------------------------------------------------------------------------- #
def orientational_average(
    u1: NDArray[np.float64],
    u2: NDArray[np.float64],
    u3: NDArray[np.float64],
    u4: NDArray[np.float64],
    polarization: Polarization = "ZZZZ",
) -> NDArray[np.float64]:
    d12 = np.sum(u1 * u2, axis=-1)
    d34 = np.sum(u3 * u4, axis=-1)
    if polarization == "MA":
        return (d12 * d34) / 9.0
    d13 = np.sum(u1 * u3, axis=-1)
    d24 = np.sum(u2 * u4, axis=-1)
    d14 = np.sum(u1 * u4, axis=-1)
    d23 = np.sum(u2 * u3, axis=-1)
    p1 = d12 * d34
    p2 = d13 * d24
    p3 = d14 * d23
    if polarization == "ZZZZ":
        return (p1 + p2 + p3) / 15.0
    if polarization == "ZZXX":
        return (4.0 * p1 - p2 - p3) / 30.0
    return (-p1 - p2 + 4.0 * p3) / 30.0


def _complex_lineshape(
    dw: NDArray[np.float64],
    lineshape: Lineshape,
    gamma_cm1: float,
    sigma_cm1: float,
) -> NDArray[np.complex128]:
    g = max(float(gamma_cm1), 1.0e-6)
    if lineshape == "lorentzian" or sigma_cm1 <= 1.0e-12:
        return 1.0 / (g - 1j * dw)
    scale = np.sqrt(2.0) * float(sigma_cm1)
    return (np.sqrt(np.pi) / scale) * wofz((dw + 1j * g) / scale)


def _kubo_2d_kernels(
    dw1: NDArray[np.float64],
    dw3: NDArray[np.float64],
    cfg: Vpt2SimConfig,
    t2_fs: float,
    eta1: float,
    eta3: float,
    eta13: float,
) -> tuple[NDArray[np.complex128], NDArray[np.complex128]]:
    n_t = int(cfg.kubo_n_time)
    if n_t % 2 == 0:
        n_t += 1
    g_bar = _TWO_PI_C_FS * max(float(cfg.gamma_cm1), 1.0e-6)
    s_bar = (
        _TWO_PI_C_FS * float(cfg.sigma_cm1)
        if cfg.lineshape == "voigt" and cfg.sigma_cm1 > 1.0e-12
        else 0.0
    )
    d_bar = _TWO_PI_C_FS * float(cfg.ffcf_delta_cm1)
    lam_c = 1.0 / max(float(cfg.ffcf_tau_c_fs), 1.0e-6)
    eta_min = max(min(eta1, eta3), 0.0)
    ratio_sq = (d_bar / lam_c) ** 2
    lo_t, hi_t = 10.0, 5.0e6
    for _ in range(60):
        mid = 0.5 * (lo_t + hi_t)
        g_dyn = ratio_sq * (np.expm1(-lam_c * mid) + lam_c * mid) + 0.5 * (s_bar * mid) ** 2
        if g_bar * mid + eta_min * g_dyn > 18.5:
            hi_t = mid
        else:
            lo_t = mid
    t = np.linspace(0.0, hi_t, n_t, dtype=np.float64)
    dt = t[1] - t[0]
    w_s = np.ones(n_t, dtype=np.float64)
    w_s[1:-1:2] = 4.0
    w_s[2:-2:2] = 2.0
    w_cm = _TWO_PI_C_FS * (dt / 3.0) * w_s
    g_base = ratio_sq * (np.expm1(-lam_c * t) + lam_c * t) + 0.5 * (s_bar * t) ** 2
    env1 = w_cm * np.exp(-g_bar * t - eta1 * g_base)
    env3 = w_cm * np.exp(-g_bar * t - eta3 * g_base)
    e3 = env3[:, None] * np.exp(1j * _TWO_PI_C_FS * t[:, None] * dw3[None, :])
    e1_nr = env1[:, None] * np.exp(1j * _TWO_PI_C_FS * t[:, None] * dw1[None, :])
    e1_r = env1[:, None] * np.exp(-1j * _TWO_PI_C_FS * t[:, None] * dw1[None, :])
    if eta13 == 0.0 or (d_bar == 0.0 and s_bar == 0.0):
        g3 = np.sum(e3, axis=0)
        return np.outer(g3, np.sum(e1_r, axis=0)), np.outer(g3, np.sum(e1_nr, axis=0))
    u = -np.expm1(-lam_c * t)
    cross = np.clip(
        eta13 * ((s_bar**2) * np.outer(t, t) + ratio_sq * np.exp(-lam_c * t2_fs) * np.outer(u, u)),
        -50.0,
        50.0,
    )
    return e3.T @ (np.exp(cross) @ e1_r), e3.T @ (np.exp(-cross) @ e1_nr)


def _build_propagator(
    n_first: int, cfg: Vpt2SimConfig, t2_fs: float
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    has_t1 = cfg.population_lifetime_fs is not None and cfg.population_lifetime_fs > 0.0
    has_deph = cfg.interstate_dephasing_cm1 > 0.0
    if not (has_t1 or has_deph):
        return (
            np.eye(n_first, dtype=np.float64),
            np.ones(n_first, dtype=np.float64),
            np.ones((n_first, n_first), dtype=np.float64),
        )
    k_mat = np.zeros((n_first, n_first), dtype=np.float64)
    if has_t1:
        assert cfg.population_lifetime_fs is not None
        np.fill_diagonal(k_mat, -1.0 / float(cfg.population_lifetime_fs))
    p_mat = expm(t2_fs * k_mat)
    s_vec = np.sum(p_mat, axis=0)
    diag_k = np.diag(k_mat)
    deph_rate = _TWO_PI_C_FS * max(float(cfg.interstate_dephasing_cm1), 0.0)
    d_coh = np.exp(0.5 * (diag_k[:, None] + diag_k[None, :]) * t2_fs - deph_rate * t2_fs)
    np.fill_diagonal(d_coh, 1.0)
    return p_mat, s_vec, d_coh


def _slice_work_units(eff_eig: Vpt2Eigenstates, cfg: Vpt2SimConfig) -> int:
    """Return progress work units for a single ``(t2, polarization)`` slice."""
    if float(cfg.ffcf_delta_cm1) > 0.0:
        mu_0a = (
            eff_eig.mu_polyad_au[0, 1:, :]
            if (
                cfg.full_polyad_response
                and eff_eig.has_polyad
                and eff_eig.mu_polyad_au is not None
            )
            else eff_eig.mu_01_au
        )
        return max(1, int(np.count_nonzero(np.any(mu_0a != 0.0, axis=-1))))
    return 1


def simulate_vpt2_2dir_slice(
    eig: Vpt2Eigenstates,
    cfg: Vpt2SimConfig,
    *,
    polarization: Polarization,
    waiting_time_fs: float,
    w1: NDArray[np.float64] | None = None,
    w3: NDArray[np.float64] | None = None,
    esa_is_diag: NDArray[np.bool_] | None = None,
    progress_callback: ProgressCallback | None = None,
    step_offset: int = 0,
    total_steps: int = 1,
    stage_prefix: str = "",
) -> dict[str, NDArray[np.float64]]:
    """Compute a single 2D-IR map ``[Nprobe, Npump]`` decomposed by pathway."""
    prefix = stage_prefix or f"Simulating {polarization} (t2 = {waiting_time_fs:g} fs)"
    if w1 is None or w3 is None:
        w1, w3 = cfg.grid_axes()
    n_pu, n_pr = len(w1), len(w3)
    n_1q = len(eig.energies_1q_cm1)
    is_full = bool(cfg.full_polyad_response and eig.has_polyad)

    if is_full:
        assert eig.mu_polyad_au is not None
        e_exc = (
            eig.energies_polyad_cm1[1:]
            if eig.energies_polyad_cm1 is not None
            else np.concatenate([eig.energies_1q_cm1, eig.energies_2q_cm1])
        )
        e_c = e_exc
        mu_0a = eig.mu_polyad_au[0, 1:, :] * _AU_DIPOLE_TO_DEBYE
        mu_ac_all = eig.mu_polyad_au[1:, 1:, :] * _AU_DIPOLE_TO_DEBYE
    else:
        e_exc = eig.energies_1q_cm1
        e_c = eig.energies_2q_cm1
        mu_0a = eig.mu_01_au * _AU_DIPOLE_TO_DEBYE
        mu_ac_all = eig.mu_12_au * _AU_DIPOLE_TO_DEBYE

    n_first = len(e_exc)
    n_c = len(e_c)
    if esa_is_diag is None:
        esa_is_diag = _classify_diagonal_esa(eig, full_polyad_response=is_full)

    p_mat, s_bleach, d_coh = _build_propagator(n_first, cfg, float(waiting_time_fs))
    phase_factor = -1j * _TWO_PI_C_FS * float(waiting_time_fs)
    inc_coh = bool(cfg.include_interstate_coherences)
    use_kubo = float(cfg.ffcf_delta_cm1) > 0.0

    gsb_se_diag = np.zeros((n_pr, n_pu), dtype=np.float64)
    gsb_se_cross = np.zeros((n_pr, n_pu), dtype=np.float64)
    esa_diag = np.zeros((n_pr, n_pu), dtype=np.float64)
    esa_cross = np.zeros((n_pr, n_pu), dtype=np.float64)

    if use_kubo and n_first > 0:
        s_gd = np.zeros((n_pr, n_pu), dtype=np.complex128)
        s_gc = np.zeros((n_pr, n_pu), dtype=np.complex128)
        s_ed = np.zeros((n_pr, n_pu), dtype=np.complex128)
        s_ec = np.zeros((n_pr, n_pu), dtype=np.complex128)
        occ_1q, occ_2q = _build_mode_occupations(eig)
        if is_full:
            if eig.polyad_occupations is not None and eig.polyad_occupations.shape == (n_first, n_1q):
                occ_exc = eig.polyad_occupations
            else:
                occ_base = np.vstack([occ_1q, occ_2q])
                occ_exc = (
                    np.pad(occ_base, ((0, n_first - occ_base.shape[0]), (0, 0)))
                    if n_first > occ_base.shape[0]
                    else occ_base[:n_first]
                )
            occ_c = occ_exc
        else:
            occ_exc, occ_c = occ_1q, occ_2q
        n_m = occ_exc.shape[1]
        rho = float(np.clip(cfg.cross_peak_correlation, -1.0, 1.0))
        c_mode = (1.0 - rho) * np.eye(n_m) + rho * np.ones((n_m, n_m))
        cache: dict[tuple[float, ...], tuple[NDArray[np.complex128], NDArray[np.complex128]]] = {}
        bright_indices = [a for a in range(n_first) if np.any(mu_0a[a] != 0.0)]
        n_sub = max(len(bright_indices), 1)
        last_poll = time.perf_counter()
        kubo_evals = 0
        cur_sub_idx = 0

        def _kubo(c1: float, c3: float, dn1: NDArray[np.float64], dn3: NDArray[np.float64]):
            nonlocal kubo_evals, last_poll
            e1_v = max(float(dn1 @ c_mode @ dn1), 0.0)
            e3_v = max(float(dn3 @ c_mode @ dn3), 0.0)
            lim = float(np.sqrt(e1_v * e3_v))
            e13_v = float(np.clip(dn1 @ c_mode @ dn3, -lim, lim))
            key = (round(c1, 8), round(c3, 8), round(e1_v, 8), round(e3_v, 8), round(e13_v, 8))
            hit = cache.get(key)
            if hit is None:
                kubo_evals += 1
                now = time.perf_counter()
                if progress_callback is not None and (now - last_poll) >= 0.05:
                    last_poll = now
                    _check_progress(
                        progress_callback,
                        step_offset + cur_sub_idx,
                        total_steps,
                        f"{prefix} — Kubo FFCF state {cur_sub_idx + 1}/{n_sub} ({kubo_evals} kernels)",
                    )
                hit = _kubo_2d_kernels(w1 - c1, w3 - c3, cfg, float(waiting_time_fs), e1_v, e3_v, e13_v)
                if len(cache) >= 32:
                    cache.clear()
                cache[key] = hit
            return hit

        for sub_idx, a in enumerate(bright_indices):
            cur_sub_idx = sub_idx
            _check_progress(
                progress_callback,
                step_offset + sub_idx,
                total_steps,
                f"{prefix} — Kubo FFCF state {sub_idx + 1}/{n_sub}",
            )
            ea, ua = float(e_exc[a]), mu_0a[a]
            dn_0a = occ_exc[a]
            sa = float(s_bleach[a])
            if sa != 0.0:
                for b in range(n_first):
                    ub = mu_0a[b]
                    if not np.any(ub != 0.0):
                        continue
                    wg = float(orientational_average(ua, ua, ub, ub, polarization))
                    if wg != 0.0:
                        kr, knr = _kubo(ea, float(e_exc[b]), dn_0a, occ_exc[b])
                        if b == a:
                            s_gd -= (sa * wg) * (kr + knr)
                        else:
                            s_gc -= (sa * wg) * (kr + knr)
            for d in range(n_first):
                pda = float(p_mat[d, a])
                if pda == 0.0:
                    continue
                ed, ud, dn_0d = float(e_exc[d]), mu_0a[d], occ_exc[d]
                if np.any(ud != 0.0):
                    ws = float(orientational_average(ua, ua, ud, ud, polarization))
                    if ws != 0.0:
                        kr, knr = _kubo(ea, ed, dn_0a, dn_0d)
                        if d == a:
                            s_gd -= (pda * ws) * (kr + knr)
                        else:
                            s_gc -= (pda * ws) * (kr + knr)
                for c in range(n_c):
                    ec = float(e_c[c])
                    if is_full and ec <= ed:
                        continue
                    udc = mu_ac_all[d, c]
                    if not np.any(udc != 0.0):
                        continue
                    we = float(orientational_average(ua, ua, udc, udc, polarization))
                    if we != 0.0:
                        kr, knr = _kubo(ea, ec - ed, dn_0a, occ_c[c] - dn_0d)
                        if d == a and esa_is_diag[d, c]:
                            s_ed += (pda * we) * (kr + knr)
                        else:
                            s_ec += (pda * we) * (kr + knr)
            if not inc_coh:
                _check_progress(
                    progress_callback,
                    step_offset + sub_idx + 1,
                    total_steps,
                    f"{prefix} — Kubo FFCF state {sub_idx + 1}/{n_sub}",
                )
                continue
            for b in range(n_first):
                if b == a:
                    continue
                eb, ub = float(e_exc[b]), mu_0a[b]
                if not np.any(ub != 0.0) or d_coh[a, b] == 0.0:
                    continue
                ph_ba = float(d_coh[a, b]) * np.exp(phase_factor * (eb - ea))
                ph_ab = float(d_coh[a, b]) * np.exp(phase_factor * (ea - eb))
                dn_0b = occ_exc[b]
                wr1 = float(orientational_average(ua, ub, ua, ub, polarization))
                if wr1 != 0.0:
                    kr, _ = _kubo(ea, eb, dn_0a, dn_0b)
                    s_gc -= (wr1 * ph_ba) * kr
                wr4 = float(orientational_average(ua, ub, ub, ua, polarization))
                if wr4 != 0.0:
                    _, knr = _kubo(ea, ea, dn_0a, dn_0a)
                    s_gc -= (wr4 * ph_ab) * knr
                e_ab_max = max(ea, eb)
                for c in range(n_c):
                    ec = float(e_c[c])
                    if is_full and ec <= e_ab_max:
                        continue
                    uac, ubc = mu_ac_all[a, c], mu_ac_all[b, c]
                    if not (np.any(uac != 0.0) and np.any(ubc != 0.0)):
                        continue
                    wr3 = float(orientational_average(ua, ub, ubc, uac, polarization))
                    if wr3 != 0.0:
                        kr, _ = _kubo(ea, ec - ea, dn_0a, occ_c[c] - dn_0a)
                        s_ec += (wr3 * ph_ba) * kr
                    wr6 = float(orientational_average(ua, ub, uac, ubc, polarization))
                    if wr6 != 0.0:
                        _, knr = _kubo(ea, ec - eb, dn_0a, occ_c[c] - dn_0b)
                        s_ec += (wr6 * ph_ab) * knr
            _check_progress(
                progress_callback,
                step_offset + sub_idx + 1,
                total_steps,
                f"{prefix} — Kubo FFCF state {sub_idx + 1}/{n_sub}",
            )
        if not bright_indices:
            _check_progress(progress_callback, step_offset + 1, total_steps, prefix)
        gsb_se_diag = np.real(s_gd)
        gsb_se_cross = np.real(s_gc)
        esa_diag = np.real(s_ed)
        esa_cross = np.real(s_ec)
    elif n_first > 0:
        _check_progress(progress_callback, step_offset, total_steps, prefix)
        g1_arr = _complex_lineshape(w1[None, :] - e_exc[:, None], cfg.lineshape, cfg.gamma_cm1, cfg.sigma_cm1)
        g3_arr = _complex_lineshape(w3[None, :] - e_exc[:, None], cfg.lineshape, cfg.gamma_cm1, cfg.sigma_cm1)
        g1_sum_re = 2.0 * np.real(g1_arr)
        g3_re = np.real(g3_arr)

        w_00 = orientational_average(
            mu_0a[:, None, :], mu_0a[:, None, :], mu_0a[None, :, :], mu_0a[None, :, :], polarization
        )
        m_pop = w_00.T * s_bleach[None, :] + p_mat * w_00.T
        diag_vec = np.diag(m_pop).copy()
        if np.any(diag_vec != 0.0):
            gsb_se_diag = -(g3_re.T * diag_vec[None, :]) @ g1_sum_re
        m_cross = m_pop.copy()
        np.fill_diagonal(m_cross, 0.0)
        if np.any(m_cross != 0.0):
            gsb_se_cross = -g3_re.T @ (m_cross @ g1_sum_re)

        if n_c > 0:
            _check_progress(progress_callback, step_offset, total_steps, f"{prefix} — ESA")
            v3_diag_cols: list[NDArray[np.float64]] = []
            g1_diag_rows: list[NDArray[np.float64]] = []
            u3_cross_acc = np.zeros((n_pr, n_first), dtype=np.float64)
            for d in range(n_first):
                p_row = p_mat[d, :]
                if not np.any(p_row != 0.0):
                    continue
                u_dc = mu_ac_all[d]
                if not np.any(u_dc != 0.0):
                    continue
                w_ad = orientational_average(
                    mu_0a[:, None, :], mu_0a[:, None, :], u_dc[None, :, :], u_dc[None, :, :], polarization
                )
                if is_full:
                    w_ad = np.where((e_c > e_exc[d])[None, :], w_ad, 0.0)
                wp = p_row[:, None] * w_ad
                if not np.any(wp != 0.0):
                    continue
                g3_esa_re = np.real(
                    _complex_lineshape(w3[:, None] - (e_c[None, :] - e_exc[d]), cfg.lineshape, cfg.gamma_cm1, cfg.sigma_cm1)
                )
                w_diag_c = np.where(esa_is_diag[d], wp[d], 0.0)
                if np.any(w_diag_c != 0.0):
                    v3_diag_cols.append(g3_esa_re @ w_diag_c)
                    g1_diag_rows.append(g1_sum_re[d])
                wp_cross = wp.copy()
                wp_cross[d, esa_is_diag[d]] = 0.0
                if np.any(wp_cross != 0.0):
                    u3_cross_acc += g3_esa_re @ wp_cross.T
            if v3_diag_cols:
                esa_diag = np.column_stack(v3_diag_cols) @ np.vstack(g1_diag_rows)
            if np.any(u3_cross_acc != 0.0):
                esa_cross = u3_cross_acc @ g1_sum_re

        if inc_coh and n_first > 1:
            _check_progress(progress_callback, step_offset, total_steps, f"{prefix} — coherences")
            bright = np.flatnonzero(np.any(mu_0a != 0.0, axis=-1))
            n_b = len(bright)
            if n_b > 1:
                eb_vec = e_exc[bright]
                ub_arr = mu_0a[bright]
                g1_b = g1_arr[bright]
                g3_b = g3_arr[bright]
                ph_ba = d_coh[np.ix_(bright, bright)] * np.exp(
                    phase_factor * (eb_vec[None, :] - eb_vec[:, None])
                )
                np.fill_diagonal(ph_ba, 0.0)
                ph_ab = ph_ba.T

                w_r1 = orientational_average(
                    ub_arr[:, None, :], ub_arr[None, :, :], ub_arr[:, None, :], ub_arr[None, :, :], polarization
                )
                m_r1 = (w_r1 * ph_ba).T
                if np.any(m_r1 != 0.0):
                    gsb_se_cross -= np.real(g3_b.T @ (m_r1 @ g1_b.conj()))

                w_r4 = orientational_average(
                    ub_arr[:, None, :], ub_arr[None, :, :], ub_arr[None, :, :], ub_arr[:, None, :], polarization
                )
                c_r4 = np.sum(w_r4 * ph_ab, axis=1)
                if np.any(c_r4 != 0.0):
                    gsb_se_cross -= np.real((g3_b.T * c_r4[None, :]) @ g1_b)

                if n_c > 0:
                    esa_cplx_cache: dict[int, NDArray[np.complex128]] = {}

                    def _g3_cplx(i_loc: int) -> NDArray[np.complex128]:
                        arr = esa_cplx_cache.get(i_loc)
                        if arr is None:
                            arr = _complex_lineshape(
                                w3[:, None] - (e_c[None, :] - eb_vec[i_loc]),
                                cfg.lineshape,
                                cfg.gamma_cm1,
                                cfg.sigma_cm1,
                            )
                            esa_cplx_cache[i_loc] = arr
                        return arr

                    v3_r3 = np.zeros((n_pr, n_b), dtype=np.complex128)
                    u3_r6 = np.zeros((n_pr, n_b), dtype=np.complex128)
                    for i_a in range(n_b):
                        a = int(bright[i_a])
                        ea = float(eb_vec[i_a])
                        u_ac = mu_ac_all[a]
                        if not np.any(u_ac != 0.0):
                            continue
                        w_r3_c = np.zeros(n_c, dtype=np.complex128)
                        for i_b in range(n_b):
                            if i_b == i_a or ph_ba[i_a, i_b] == 0.0:
                                continue
                            u_bc = mu_ac_all[int(bright[i_b])]
                            if not np.any(u_bc != 0.0):
                                continue
                            wv = orientational_average(ub_arr[i_a], ub_arr[i_b], u_bc, u_ac, polarization)
                            if is_full:
                                wv = np.where(e_c > max(ea, float(eb_vec[i_b])), wv, 0.0)
                            if np.any(wv != 0.0):
                                w_r3_c += ph_ba[i_a, i_b] * wv
                        if np.any(w_r3_c != 0.0):
                            v3_r3[:, i_a] = _g3_cplx(i_a) @ w_r3_c
                    for i_b in range(n_b):
                        b = int(bright[i_b])
                        eb = float(eb_vec[i_b])
                        u_bc = mu_ac_all[b]
                        if not np.any(u_bc != 0.0):
                            continue
                        w_r6_b = np.zeros((n_c, n_b), dtype=np.complex128)
                        for i_a in range(n_b):
                            if i_a == i_b or ph_ab[i_a, i_b] == 0.0:
                                continue
                            u_ac = mu_ac_all[int(bright[i_a])]
                            if not np.any(u_ac != 0.0):
                                continue
                            wv = orientational_average(ub_arr[i_a], ub_arr[i_b], u_ac, u_bc, polarization)
                            if is_full:
                                wv = np.where(e_c > max(float(eb_vec[i_a]), eb), wv, 0.0)
                            if np.any(wv != 0.0):
                                w_r6_b[:, i_a] = ph_ab[i_a, i_b] * wv
                        if np.any(w_r6_b != 0.0):
                            u3_r6 += _g3_cplx(i_b) @ w_r6_b
                    if np.any(v3_r3 != 0.0):
                        esa_cross += np.real(v3_r3 @ g1_b.conj())
                    if np.any(u3_r6 != 0.0):
                        esa_cross += np.real(u3_r6 @ g1_b)
        _check_progress(progress_callback, step_offset + 1, total_steps, prefix)
    else:
        _check_progress(progress_callback, step_offset + 1, total_steps, prefix)

    gsb_se = gsb_se_diag + gsb_se_cross
    esa = esa_diag + esa_cross
    diagonal = gsb_se_diag + esa_diag
    cross_peaks = gsb_se_cross + esa_cross
    return {
        "signal": gsb_se + esa,
        "gsb_se": gsb_se,
        "esa": esa,
        "diagonal": diagonal,
        "cross_peaks": cross_peaks,
    }


def _make_vpt2_1d_overlay_dict(
    w_1d: NDArray[np.float64], eps_1d: NDArray[np.float64]
) -> dict[str, Any]:
    """Build a top-panel overlay dict labeled as ``epsilon_calc`` (``M^-1 cm^-1``)."""
    return {
        "X": w_1d,
        "Y": eps_1d,
        "ylabel_lbl": r"$\varepsilon_{\mathrm{calc}}$",
        "ylabel_ltx": r"M$^{-1}$ cm$^{-1}$",
    }


def synthesize_vpt2_1d_spectrum(
    eig: Vpt2Eigenstates,
    cfg: Vpt2SimConfig,
    omega_range: tuple[float, float] | None = None,
    n_points: int = 1000,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Simulate a 1D anharmonic IR molar extinction spectrum ``epsilon_calc`` (``M^-1 cm^-1``) matching ``cfg``."""
    eff_eig = apply_fundamental_shifts(eig, cfg.shifts_1q_cm1)
    if omega_range is None:
        lo = min(float(cfg.pump_range_cm1[0]), float(cfg.probe_range_cm1[0]))
        hi = max(float(cfg.pump_range_cm1[1]), float(cfg.probe_range_cm1[1]))
    else:
        lo, hi = float(omega_range[0]), float(omega_range[1])
    w = np.linspace(lo, hi, max(2, int(n_points)), dtype=np.float64)
    freqs = np.concatenate([eff_eig.energies_1q_cm1, eff_eig.energies_2q_cm1])
    ints = np.concatenate([eff_eig.ir_intensities_1q_km_mol, eff_eig.ir_intensities_2q_km_mol])
    if len(freqs) == 0:
        return w, np.zeros_like(w)
    g = np.real(_complex_lineshape(w[:, None] - freqs[None, :], cfg.lineshape, cfg.gamma_cm1, cfg.sigma_cm1)) / np.pi
    return w, (g @ ints) * _KM_MOL_CM_TO_EPSILON


def _format_sample_info(
    eig: Vpt2Eigenstates,
    cfg: Vpt2SimConfig,
    sample_name: str,
    n_pu: int,
    n_pr: int,
    elapsed_s: float | None = None,
) -> str:
    freqs_str = ", ".join(f"{float(e):.1f}" for e in eig.energies_1q_cm1)
    lines = [
        f"Sample: {sample_name}",
        f"Source: VPT2_SIM ({eig.method}, full_polyad={cfg.full_polyad_response})",
        f"1q fundamentals (cm^-1): [{freqs_str}]",
        f"Pump: [{cfg.pump_range_cm1[0]:.1f}, {cfg.pump_range_cm1[1]:.1f}] cm^-1 ({n_pu} pts)",
        f"Probe: [{cfg.probe_range_cm1[0]:.1f}, {cfg.probe_range_cm1[1]:.1f}] cm^-1 ({n_pr} pts)",
        f"Lineshape: {cfg.lineshape} (gamma={cfg.gamma_cm1:.2f}, sigma={cfg.sigma_cm1:.2f} cm^-1)",
        f"Coherences: {cfg.include_interstate_coherences} (deph={cfg.interstate_dephasing_cm1:.1f} cm^-1)",
        f"t2 (fs): {[round(float(x), 1) for x in cfg.waiting_times_fs]}",
    ]
    if elapsed_s is not None:
        lines.append(f"Last simulation time: {float(elapsed_s):.3f} s")
    return "\n".join(lines)


def synthesize_vpt2_dataset(
    eig: Vpt2Eigenstates,
    cfg: Vpt2SimConfig,
    *,
    source_path: str | PathLike | None = None,
    eigenstates_path: str | PathLike | None = None,
    sample_name: str | None = None,
    regions: Sequence[dict[str, Any]] | None = None,
    progress_callback: ProgressCallback | None = None,
):
    """Synthesize a full :class:`~pymorgan.twoD.Dataset2D` cube in memory."""
    from .. import helpers as hlp
    from .dataset import Dataset2D

    t0 = time.perf_counter()
    eff_eig = apply_fundamental_shifts(eig, cfg.shifts_1q_cm1)
    w1, w3 = cfg.grid_axes()
    n_pu, n_pr = len(w1), len(w3)
    t2_arr = np.asarray(
        sorted({float(t) for t in cfg.waiting_times_fs}) or [0.0], dtype=np.float64
    )
    n_t2 = len(t2_arr)
    delays_ps = t2_arr * 1.0e-3
    pols = tuple(dict.fromkeys(p for p in cfg.polarizations if p in _VALID_POLARIZATIONS)) or ("ZZZZ",)
    include_diff = bool(cfg.include_diff and "ZZZZ" in pols and "ZZXX" in pols)
    esa_is_diag = _classify_diagonal_esa(
        eff_eig, full_polyad_response=bool(cfg.full_polyad_response and eff_eig.has_polyad)
    )

    state_names: list[str] = []
    for pol in pols:
        state_names.append(f"{pol} (Total)")
        if cfg.include_components:
            state_names.extend([f"{pol} (GSB+SE)", f"{pol} (ESA)", f"{pol} (Cross-Peaks Only)"])
        if cfg.include_diagonal:
            state_names.append(f"{pol} (Diagonal Only)")
    diff_name = "Diff (ZZZZ - 3*ZZXX)"
    if include_diff:
        state_names.append(diff_name)

    units_per_slice = _slice_work_units(eff_eig, cfg)
    n_slices = n_t2 * len(pols)
    total_units = max(1, n_slices * units_per_slice)
    _check_progress(
        progress_callback,
        0,
        total_units,
        f"Preparing {n_pu}×{n_pr} grid ({n_t2} t2 × {len(pols)} pol)…",
    )

    states_data: dict[str, NDArray[np.float64]] = {
        sname: np.empty((n_pu, n_pr, n_t2), dtype=np.float64) for sname in state_names
    }

    for i_t2, t2_fs in enumerate(t2_arr):
        z_zzzz: NDArray[np.float64] | None = None
        z_zzxx: NDArray[np.float64] | None = None
        for i_pol, pol in enumerate(pols):
            slice_idx = i_t2 * len(pols) + i_pol
            offset = slice_idx * units_per_slice
            prefix = f"Simulating {pol} at t2 = {t2_fs:g} fs (slice {slice_idx + 1}/{n_slices})"
            res = simulate_vpt2_2dir_slice(
                eff_eig,
                cfg,
                polarization=pol,
                waiting_time_fs=float(t2_fs),
                w1=w1,
                w3=w3,
                esa_is_diag=esa_is_diag,
                progress_callback=progress_callback,
                step_offset=offset,
                total_steps=total_units,
                stage_prefix=prefix,
            )
            states_data[f"{pol} (Total)"][:, :, i_t2] = res["signal"].T
            if cfg.include_components:
                states_data[f"{pol} (GSB+SE)"][:, :, i_t2] = res["gsb_se"].T
                states_data[f"{pol} (ESA)"][:, :, i_t2] = res["esa"].T
                states_data[f"{pol} (Cross-Peaks Only)"][:, :, i_t2] = res["cross_peaks"].T
            if cfg.include_diagonal:
                states_data[f"{pol} (Diagonal Only)"][:, :, i_t2] = res["diagonal"].T
            if include_diff:
                if pol == "ZZZZ":
                    z_zzzz = res["signal"]
                elif pol == "ZZXX":
                    z_zzxx = res["signal"]
            _check_progress(progress_callback, offset + units_per_slice, total_units, prefix)
        if include_diff and z_zzzz is not None and z_zzxx is not None:
            states_data[diff_name][:, :, i_t2] = (z_zzzz - 3.0 * z_zzxx).T

    elapsed_s = max(0.0, time.perf_counter() - t0)
    s_name = str(
        sample_name
        or (Path(source_path).stem.removesuffix(".2dir") if source_path else None)
        or (Path(eigenstates_path).parent.name if eigenstates_path else "VPT2 Simulation")
    )
    info = _format_sample_info(eff_eig, cfg, s_name, n_pu, n_pr, elapsed_s=elapsed_s)
    units = hlp.units2dic("cm-1", "ps", "int2D")
    units["unitsL"] = "cm-1"
    units["unitsZ_lbl"] = "2D Signal"
    units["unitsZ_ltx"] = r"D$^4$ cm$^2$"
    units["is_frequency_domain"] = True
    units["sample_info"] = info
    units["sample_info_full"] = info
    units["vpt2_config"] = cfg.to_dict()
    units["vpt2_sample_name"] = s_name
    units["vpt2_eigenstates_path"] = str(eigenstates_path or eig.source_path or "")
    units["vpt2_recipe_path"] = (
        str(source_path)
        if (source_path and str(source_path).lower().endswith(".toml"))
        else ""
    )
    units["vpt2_regions"] = list(regions) if regions else build_vpt2_region_presets(
        eig, full_polyad_response=cfg.full_polyad_response
    )
    units["vpt2_last_elapsed_s"] = float(elapsed_s)
    lo_1d = min(float(w1[0]), float(w3[0]))
    hi_1d = max(float(w1[-1]), float(w3[-1]))
    w_1d, y_1d = synthesize_vpt2_1d_spectrum(
        eig, cfg, omega_range=(lo_1d, hi_1d), n_points=max(1000, n_pu, n_pr)
    )
    units["vpt2_1d_spectrum"] = _make_vpt2_1d_overlay_dict(w_1d, y_1d)

    active = state_names[0]
    return Dataset2D(
        states_data[active].copy(),
        w1,
        w3,
        delays_ps,
        units,
        freq_units="cm-1",
        source=str(source_path or eigenstates_path or eig.source_path or ""),
        data_type="VPT2_SIM",
        datatype="FreqDomain",
        is_frequency_domain=True,
        cal_source="VPT2 Anharmonic Simulation (cm-1)",
        state_names=state_names,
        states_data=states_data,
        active_state=active,
    )


def load_vpt2_sim_tuple(path: str | PathLike, progress_tracker=None):
    """Loader returning the 11-tuple consumed by :meth:`Dataset2D.from_file`."""
    p = Path(path).expanduser().resolve()
    if progress_tracker is not None and progress_tracker.was_canceled():
        raise Vpt2SimulationCancelled("VPT2 2D-IR simulation aborted by user.")
    if is_vpt2_recipe_file(p):
        eig, cfg, eig_path, sample_name, regions = load_vpt2_recipe(p)
        src_p = p
    else:
        eig = load_vpt2_eigenstates(p)
        cfg = default_config_for_eigenstates(eig)
        eig_path = p
        sample_name = p.parent.name
        regions = eig.simulation_defaults.get("regions") or build_vpt2_region_presets(
            eig, full_polyad_response=cfg.full_polyad_response
        )
        src_p = p

    cb: ProgressCallback | None = None
    if progress_tracker is not None:
        def _tracker_cb(done: int, total: int, msg: str) -> bool:
            if progress_tracker.was_canceled():
                return False
            if progress_tracker.total != total:
                progress_tracker.total = total
                if progress_tracker.is_gui and progress_tracker.dialog is not None:
                    try:
                        progress_tracker.dialog.setMaximum(total)
                    except Exception:
                        pass
            timing = progress_tracker.format_timing(done, total)
            progress_tracker.update(done, f"{msg}\n({timing})")
            return not progress_tracker.was_canceled()

        cb = _tracker_cb

    ds = synthesize_vpt2_dataset(
        eig,
        cfg,
        source_path=src_p,
        eigenstates_path=eig_path,
        sample_name=sample_name,
        regions=regions,
        progress_callback=cb,
    )
    ds.units["state_names"] = ds.state_names
    ds.units["states_data"] = ds.states_data
    ds.units["active_state"] = ds.active_state
    return (
        ds.Z_R,
        ds.pump,
        ds.probe,
        ds.delays,
        ds.units,
        "cm-1",
        "FreqDomain",
        False,
        None,
        None,
        None,
    )
