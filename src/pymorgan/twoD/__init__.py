"""Unified interface for two-dimensional time-resolved data (2D-IR / 2D-EV).

Organised by stage, mirroring :mod:`pymorgan.oneD`:

* :mod:`pymorgan.twoD.load` — readers and the loader registry,
* :mod:`pymorgan.twoD.process` — reference-t2 background subtraction,
* :mod:`pymorgan.twoD.plot` — Dataset2D-aware map plotting,
* :mod:`pymorgan.twoD.analyse` — slice / diagonal extraction (CLS to come),

tied together by :class:`Dataset2D`.
"""

from .analyse import (
    PSAMetrics,
    PSAResult,
    center_line_slope,
    compute_peak_metrics,
    diagonal,
    get_slice_at_probe,
    get_slice_at_pump,
    get_slice_integrate_probe,
    get_slice_integrate_pump,
    nodal_line_slope,
    pump_slice_amplitude,
    slice_at,
)
from .dataset import Dataset2D, load_2D
from .load import (
    available_map_loaders,
    get_map_loader,
    is_map_dataset_dir,
    is_map_dataset_file,
    is_map_dataset_file_status,
    is_map_directory_format,
    load_2D_hdf5,
    map_dataset_glob,
    read_2D_hdf5,
    read_P2DAT,
    read_PyMESS_2D,
    read_QuickControl_2D,
    read_RAL_Proc,
    read_RAL_RAW,
    read_UoS_2DIR,
    register_map_dataset_file_filter,
    register_map_loader,
    save_2D_hdf5,
    save_P2DAT,
    write_P2DAT,
)
from .plot import Map2DAxes, plot_map, plot_psa, plot_scan_map_array
from .process import background_correct
from .sim_vpt2 import (
    Vpt2Eigenstates,
    Vpt2SimConfig,
    Vpt2SimulationCancelled,
    load_vpt2_eigenstates,
    load_vpt2_recipe,
    save_vpt2_recipe,
    synthesize_vpt2_dataset,
)

__all__ = [
    "Dataset2D",
    "load_2D",
    "register_map_loader",
    "register_map_dataset_file_filter",
    "get_map_loader",
    "available_map_loaders",
    "read_P2DAT",
    "read_PyMESS_2D",
    "read_QuickControl_2D",
    "read_UoS_2DIR",
    "read_RAL_RAW",
    "read_RAL_Proc",
    "read_2D_hdf5",
    "save_2D_hdf5",
    "load_2D_hdf5",
    "write_P2DAT",
    "save_P2DAT",
    "background_correct",
    "plot_map",
    "plot_psa",
    "plot_scan_map_array",
    "Map2DAxes",
    "slice_at",
    "diagonal",
    "center_line_slope",
    "nodal_line_slope",
    "pump_slice_amplitude",
    "PSAResult",
    "PSAMetrics",
    "compute_peak_metrics",
    "get_slice_at_pump",
    "get_slice_at_probe",
    "get_slice_integrate_pump",
    "get_slice_integrate_probe",
    "map_dataset_glob",
    "is_map_dataset_dir",
    "is_map_dataset_file",
    "is_map_dataset_file_status",
    "is_map_directory_format",
    "Vpt2Eigenstates",
    "Vpt2SimConfig",
    "Vpt2SimulationCancelled",
    "load_vpt2_eigenstates",
    "load_vpt2_recipe",
    "save_vpt2_recipe",
    "synthesize_vpt2_dataset",
]


