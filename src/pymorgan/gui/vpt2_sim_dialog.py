"""Interactive VPT2/GVPT2 2D-IR Simulator Dialog for PyMORGAN."""

from __future__ import annotations

import html
import time
from pathlib import Path
from typing import Any

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qtagg import NavigationToolbar2QT as NavigationToolbar
from matplotlib.figure import Figure
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QRadioButton,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ..twoD.sim_vpt2 import (
    Vpt2Eigenstates,
    Vpt2SimConfig,
    Vpt2SimulationCancelled,
    _make_vpt2_1d_overlay_dict,
    _slice_work_units,
    apply_fundamental_shifts,
    build_vpt2_region_presets,
    default_config_for_eigenstates,
    load_vpt2_eigenstates,
    load_vpt2_recipe,
    save_vpt2_recipe,
    simulate_vpt2_2dir_slice,
    synthesize_vpt2_1d_spectrum,
    synthesize_vpt2_dataset,
)


def _format_t2_list(values: tuple[float, ...] | list[float]) -> str:
    return ", ".join(f"{float(v):g}" for v in values)


def _parse_t2_list(text: str) -> tuple[float, ...]:
    vals: list[float] = []
    for tok in text.replace(";", ",").split(","):
        s = tok.strip()
        if not s:
            continue
        vals.append(float(s))
    return tuple(sorted(set(vals))) or (250.0,)


class Vpt2SimDialog(QDialog):
    """Interactive simulator turning compact VPT2 eigenstates into 2D-IR datasets."""

    def __init__(
        self,
        parent: QWidget | None = None,
        initial_path: str | Path | None = None,
        *,
        initial_config: Vpt2SimConfig | None = None,
        sample_name: str | None = None,
        regions: list[dict[str, Any]] | None = None,
    ):
        super().__init__(parent)
        self.setWindowTitle("VPT2/GVPT2 2D-IR Simulator")
        self.resize(1180, 760)

        self._eig: Vpt2Eigenstates | None = None
        self._eig_path: Path | None = None
        self._recipe_path: Path | None = None
        self._sample_name: str = sample_name or "VPT2 Simulation"
        self._regions: list[dict[str, Any]] = list(regions) if regions else []
        self._last_preview_map: np.ndarray | None = None
        self._is_simulating: bool = False
        self._abort_requested: bool = False
        self._last_elapsed_s: float = 0.0

        self._build_ui()
        if initial_path:
            self.load_source(initial_path, config_override=initial_config, sample_override=sample_name, regions_override=regions)

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)

        # Top file picker row
        top_row = QHBoxLayout()
        self.path_edit = QLineEdit()
        self.path_edit.setPlaceholderText("Select a .2dir.toml recipe or eigenstates.json / .h5 file…")
        self.path_edit.setReadOnly(True)
        self.btn_browse = QPushButton("Browse…")
        self.btn_browse.clicked.connect(self._on_browse)
        top_row.addWidget(QLabel("Source:"))
        top_row.addWidget(self.path_edit, 1)
        top_row.addWidget(self.btn_browse)
        root.addLayout(top_row)

        self.summary_lbl = QLabel("No VPT2 eigenstate file loaded.")
        self.summary_lbl.setWordWrap(True)
        root.addWidget(self.summary_lbl)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        root.addWidget(splitter, 1)

        # Left controls panel
        ctrl_w = QWidget()
        ctrl_l = QVBoxLayout(ctrl_w)
        ctrl_l.setContentsMargins(0, 0, 4, 0)

        # Regions & Axes
        grp_reg = QGroupBox("Spectral Region && Grid")
        reg_l = QVBoxLayout(grp_reg)
        self.cb_region = QComboBox()
        self.cb_region.currentIndexChanged.connect(self._on_region_selected)
        reg_l.addWidget(self.cb_region)

        grid_ax = QGridLayout()
        self.sp_pu_min = self._make_wavenumber_spin(0.0)
        self.sp_pu_max = self._make_wavenumber_spin(4000.0)
        self.sp_pr_min = self._make_wavenumber_spin(0.0)
        self.sp_pr_max = self._make_wavenumber_spin(4000.0)
        self.chk_link_axes = QCheckBox("Link Pump = Probe")
        self.chk_link_axes.setChecked(True)
        self.sp_pu_min.valueChanged.connect(self._sync_linked_axes)
        self.sp_pu_max.valueChanged.connect(self._sync_linked_axes)
        self.sp_pr_min.valueChanged.connect(self._update_grid_estimate)
        self.sp_pr_max.valueChanged.connect(self._update_grid_estimate)
        self.chk_link_axes.toggled.connect(self._sync_linked_axes)

        grid_ax.addWidget(QLabel("Pump (cm⁻¹):"), 0, 0)
        grid_ax.addWidget(self.sp_pu_min, 0, 1)
        grid_ax.addWidget(self.sp_pu_max, 0, 2)
        grid_ax.addWidget(QLabel("Probe (cm⁻¹):"), 1, 0)
        grid_ax.addWidget(self.sp_pr_min, 1, 1)
        grid_ax.addWidget(self.sp_pr_max, 1, 2)
        grid_ax.addWidget(self.chk_link_axes, 2, 0, 1, 3)
        reg_l.addLayout(grid_ax)

        res_row = QHBoxLayout()
        self.rb_res = QRadioButton("Resolution (cm⁻¹):")
        self.rb_bins = QRadioButton("Nbins (pu × pr):")
        self.rb_res.setChecked(True)
        self.sp_res = QDoubleSpinBox()
        self.sp_res.setRange(0.05, 50.0)
        self.sp_res.setDecimals(2)
        self.sp_res.setSingleStep(0.1)
        self.sp_res.setValue(0.5)
        self.sp_n_pu = QSpinBox()
        self.sp_n_pu.setRange(16, 6000)
        self.sp_n_pu.setValue(251)
        self.sp_n_pr = QSpinBox()
        self.sp_n_pr.setRange(16, 6000)
        self.sp_n_pr.setValue(251)
        self.rb_res.toggled.connect(self._update_grid_estimate)
        self.sp_res.valueChanged.connect(self._update_grid_estimate)
        self.sp_n_pu.valueChanged.connect(self._update_grid_estimate)
        self.sp_n_pr.valueChanged.connect(self._update_grid_estimate)
        res_row.addWidget(self.rb_res)
        res_row.addWidget(self.sp_res)
        reg_l.addLayout(res_row)
        bins_row = QHBoxLayout()
        bins_row.addWidget(self.rb_bins)
        bins_row.addWidget(self.sp_n_pu)
        bins_row.addWidget(self.sp_n_pr)
        reg_l.addLayout(bins_row)

        self.grid_est_lbl = QLabel("Grid: —")
        reg_l.addWidget(self.grid_est_lbl)
        ctrl_l.addWidget(grp_reg)

        # Lineshape & Dynamics
        grp_dyn = QGroupBox("Lineshape && Dynamics")
        dyn_f = QFormLayout(grp_dyn)
        self.cb_lineshape = QComboBox()
        self.cb_lineshape.addItems(["lorentzian", "voigt"])
        self.sp_gamma = QDoubleSpinBox()
        self.sp_gamma.setRange(0.1, 200.0)
        self.sp_gamma.setDecimals(2)
        self.sp_gamma.setValue(5.0)
        self.sp_sigma = QDoubleSpinBox()
        self.sp_sigma.setRange(0.0, 200.0)
        self.sp_sigma.setDecimals(2)
        self.sp_sigma.setValue(0.0)
        self.ed_t2 = QLineEdit("0, 100, 250, 500, 2000")
        self.ed_t2.textChanged.connect(self._update_grid_estimate)
        self.chk_coh = QCheckBox("Include Interstate Coherences")
        self.sp_deph = QDoubleSpinBox()
        self.sp_deph.setRange(0.0, 500.0)
        self.sp_deph.setDecimals(1)
        self.sp_deph.setValue(15.0)
        self.chk_polyad = QCheckBox("Full Polyad Response (1q+2q Fermi/ESA)")
        self.chk_polyad.setChecked(True)
        self.sp_ffcf_d = QDoubleSpinBox()
        self.sp_ffcf_d.setRange(0.0, 200.0)
        self.sp_ffcf_d.setDecimals(2)
        self.sp_ffcf_d.setValue(0.0)
        self.sp_ffcf_tc = QDoubleSpinBox()
        self.sp_ffcf_tc.setRange(1.0, 1e6)
        self.sp_ffcf_tc.setDecimals(1)
        self.sp_ffcf_tc.setValue(500.0)
        self.sp_rho = QDoubleSpinBox()
        self.sp_rho.setRange(-1.0, 1.0)
        self.sp_rho.setDecimals(2)
        self.sp_rho.setSingleStep(0.1)
        self.sp_rho.setValue(0.0)
        self.sp_t1 = QDoubleSpinBox()
        self.sp_t1.setRange(0.0, 1e6)
        self.sp_t1.setDecimals(0)
        self.sp_t1.setSpecialValueText("∞ (none)")
        self.sp_t1.setValue(0.0)

        dyn_f.addRow("Lineshape:", self.cb_lineshape)
        dyn_f.addRow("γ HWHM (cm⁻¹):", self.sp_gamma)
        dyn_f.addRow("σ Gauss (cm⁻¹):", self.sp_sigma)
        dyn_f.addRow("t₂ delays (fs):", self.ed_t2)
        dyn_f.addRow(self.chk_coh)
        dyn_f.addRow("Γ_coh (cm⁻¹):", self.sp_deph)
        dyn_f.addRow(self.chk_polyad)
        dyn_f.addRow("Kubo Δ (cm⁻¹):", self.sp_ffcf_d)
        dyn_f.addRow("Kubo τc (fs):", self.sp_ffcf_tc)
        dyn_f.addRow("Cross-corr ρ:", self.sp_rho)
        dyn_f.addRow("T₁ (fs):", self.sp_t1)
        ctrl_l.addWidget(grp_dyn)

        # Polarizations & Components
        grp_st = QGroupBox("Polarisations && Output States")
        st_l = QGridLayout(grp_st)
        self.chk_zzzz = QCheckBox("ZZZZ")
        self.chk_zzxx = QCheckBox("ZZXX")
        self.chk_zxxz = QCheckBox("ZXXZ")
        self.chk_ma = QCheckBox("MA")
        self.chk_ma.setChecked(True)
        self.chk_comp = QCheckBox("GSB+SE / ESA / Cross-Peaks")
        self.chk_diag = QCheckBox("Diagonal Only")
        self.chk_diff = QCheckBox("Diff (ZZZZ - 3*ZZXX)")
        for chk in (
            self.chk_zzzz,
            self.chk_zzxx,
            self.chk_zxxz,
            self.chk_ma,
            self.chk_comp,
            self.chk_diag,
            self.chk_diff,
        ):
            chk.toggled.connect(self._update_grid_estimate)
        st_l.addWidget(self.chk_zzzz, 0, 0)
        st_l.addWidget(self.chk_zzxx, 0, 1)
        st_l.addWidget(self.chk_zxxz, 0, 2)
        st_l.addWidget(self.chk_ma, 0, 3)
        st_l.addWidget(self.chk_comp, 1, 0, 1, 2)
        st_l.addWidget(self.chk_diag, 1, 2, 1, 2)
        st_l.addWidget(self.chk_diff, 2, 0, 1, 4)
        ctrl_l.addWidget(grp_st)

        # 1q Fundamental shifts table
        grp_sh = QGroupBox("Fundamental Frequency Shifts (cm⁻¹)")
        sh_l = QVBoxLayout(grp_sh)
        self.tbl_shifts = QTableWidget(0, 4)
        self.tbl_shifts.setHorizontalHeaderLabels(["State", "Calc ω", "IR", "Δω Shift"])
        self.tbl_shifts.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.tbl_shifts.setMinimumHeight(110)
        btn_reset_sh = QPushButton("Reset Shifts")
        btn_reset_sh.clicked.connect(self._reset_shifts)
        sh_l.addWidget(self.tbl_shifts)
        sh_l.addWidget(btn_reset_sh)
        ctrl_l.addWidget(grp_sh, 1)

        splitter.addWidget(ctrl_w)

        # Right preview panel
        prev_w = QWidget()
        prev_l = QVBoxLayout(prev_w)
        prev_ctrl = QHBoxLayout()
        self.cb_prev_pol = QComboBox()
        self.cb_prev_pol.addItems(["MA", "ZZZZ", "ZZXX", "ZXXZ"])
        self.cb_prev_comp = QComboBox()
        self.cb_prev_comp.addItems(["Total", "GSB+SE", "ESA", "Cross-Peaks Only", "Diagonal Only", "Diff (ZZZZ - 3*ZZXX)"])
        self.cb_prev_t2 = QComboBox()
        self.cb_prev_pol.currentIndexChanged.connect(lambda _idx: self.update_preview())
        self.cb_prev_comp.currentIndexChanged.connect(lambda _idx: self.update_preview())
        self.cb_prev_t2.currentIndexChanged.connect(lambda _idx: self.update_preview())
        self.btn_preview = QPushButton("Update Preview")
        self.btn_preview.clicked.connect(self.update_preview)
        prev_ctrl.addWidget(QLabel("Preview:"))
        prev_ctrl.addWidget(self.cb_prev_pol)
        prev_ctrl.addWidget(self.cb_prev_comp)
        prev_ctrl.addWidget(QLabel("t₂ (fs):"))
        prev_ctrl.addWidget(self.cb_prev_t2)
        prev_ctrl.addWidget(self.btn_preview)
        prev_l.addLayout(prev_ctrl)

        self.fig = Figure(figsize=(6.4, 5.8))
        self.canvas = FigureCanvas(self.fig)
        self.toolbar = NavigationToolbar(self.canvas, prev_w)
        prev_l.addWidget(self.toolbar)
        prev_l.addWidget(self.canvas, 1)
        splitter.addWidget(prev_w)
        splitter.setSizes([450, 730])

        # Progress & timing bar row
        prog_row = QHBoxLayout()
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 1000)
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(True)
        self.progress_bar.setFormat("%p%")
        self.progress_bar.setMaximumWidth(260)
        self.progress_lbl = QLabel("Ready.")
        self.btn_abort = QPushButton("Abort")
        self.btn_abort.setEnabled(False)
        self.btn_abort.setToolTip("Cancel the running 2D-IR simulation (Esc)")
        self.btn_abort.clicked.connect(self.request_abort)
        prog_row.addWidget(self.progress_bar, 1)
        prog_row.addWidget(self.progress_lbl, 2)
        prog_row.addWidget(self.btn_abort)
        root.addLayout(prog_row)

        # Bottom action buttons
        bot_row = QHBoxLayout()
        self.chk_push_1d = QCheckBox("Overlay simulated 1D IR in 2D Tab")
        self.chk_push_1d.setChecked(True)
        self.chk_push_1d.toggled.connect(lambda _checked: self.update_preview())
        self.btn_send = QPushButton("Send to 2D Tab")
        self.btn_send.setDefault(True)
        self.btn_send.clicked.connect(self._on_send_to_tab)
        self.btn_save_rec = QPushButton("Save Recipe (.2dir.toml)…")
        self.btn_save_rec.clicked.connect(self._on_save_recipe)
        self.btn_export = QPushButton("Export Region (.h5 / .p2dat)…")
        self.btn_export.clicked.connect(self._on_export_region)
        self.btn_close = QPushButton("Close")
        self.btn_close.clicked.connect(self.reject)
        bot_row.addWidget(self.chk_push_1d)
        bot_row.addStretch(1)
        bot_row.addWidget(self.btn_send)
        bot_row.addWidget(self.btn_save_rec)
        bot_row.addWidget(self.btn_export)
        bot_row.addWidget(self.btn_close)
        root.addLayout(bot_row)

    @staticmethod
    def _make_wavenumber_spin(val: float) -> QDoubleSpinBox:
        sp = QDoubleSpinBox()
        sp.setRange(0.0, 10000.0)
        sp.setDecimals(1)
        sp.setSingleStep(5.0)
        sp.setValue(val)
        return sp

    def _on_browse(self) -> None:
        start = str(self._recipe_path.parent if self._recipe_path else (self._eig_path.parent if self._eig_path else Path.cwd()))
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Open VPT2 Recipe or Eigenstates",
            start,
            "VPT2 2D-IR (*.2dir.toml *.toml *.json *.h5 *.hdf5);;All files (*)",
        )
        if path:
            self.load_source(path)

    def load_source(
        self,
        path: str | Path,
        *,
        config_override: Vpt2SimConfig | None = None,
        sample_override: str | None = None,
        regions_override: list[dict[str, Any]] | None = None,
    ) -> None:
        p = Path(path).expanduser().resolve()
        try:
            if p.name.lower().endswith(".toml"):
                eig, cfg, eig_path, sample_name, regions = load_vpt2_recipe(p)
                self._recipe_path = p
            else:
                eig = load_vpt2_eigenstates(p)
                cfg = default_config_for_eigenstates(eig)
                eig_path = p
                sample_name = p.parent.name
                regions = list(eig.simulation_defaults.get("regions", []) or []) or build_vpt2_region_presets(
                    eig, full_polyad_response=cfg.full_polyad_response
                )
                self._recipe_path = None
        except Exception as exc:
            QMessageBox.critical(self, "Load failed", str(exc))
            return

        self._eig = eig
        self._eig_path = eig_path
        self._sample_name = sample_override or sample_name
        self._regions = list(regions_override) if regions_override else list(regions)
        self.path_edit.setText(str(p))

        eff_cfg = config_override if config_override is not None else cfg
        self.summary_lbl.setText(
            f"<b>{html.escape(self._sample_name)}</b> — method={eig.method}, "
            f"{len(eig.energies_1q_cm1)} 1q fundamentals, {len(eig.energies_2q_cm1)} 2q states, "
            f"{len(eig.fermi_resonances)} Fermi, {len(eig.dd_resonances)} DD, "
            f"polyad={'yes' if eig.has_polyad else 'no'}"
        )

        self.cb_region.blockSignals(True)
        self.cb_region.clear()
        self.cb_region.addItem("Custom / Active Range")
        for reg in self._regions:
            self.cb_region.addItem(str(reg["name"]))
        self.cb_region.blockSignals(False)

        self._apply_config_to_widgets(eff_cfg)
        self._populate_shifts_table(eff_cfg.shifts_1q_cm1)
        self._update_grid_estimate()
        self.update_preview()

    def _apply_config_to_widgets(self, cfg: Vpt2SimConfig) -> None:
        self.chk_link_axes.blockSignals(True)
        self.chk_link_axes.setChecked(
            abs(cfg.pump_range_cm1[0] - cfg.probe_range_cm1[0]) < 1e-6
            and abs(cfg.pump_range_cm1[1] - cfg.probe_range_cm1[1]) < 1e-6
        )
        self.chk_link_axes.blockSignals(False)
        for sp, val in (
            (self.sp_pu_min, cfg.pump_range_cm1[0]),
            (self.sp_pu_max, cfg.pump_range_cm1[1]),
            (self.sp_pr_min, cfg.probe_range_cm1[0]),
            (self.sp_pr_max, cfg.probe_range_cm1[1]),
        ):
            sp.blockSignals(True)
            sp.setValue(float(val))
            sp.blockSignals(False)
        self.rb_res.setChecked(bool(cfg.use_resolution))
        self.rb_bins.setChecked(not cfg.use_resolution)
        self.sp_res.setValue(float(cfg.resolution_cm1))
        self.sp_n_pu.setValue(int(cfg.n_pump))
        self.sp_n_pr.setValue(int(cfg.n_probe))
        self.cb_lineshape.setCurrentText(cfg.lineshape)
        self.sp_gamma.setValue(float(cfg.gamma_cm1))
        self.sp_sigma.setValue(float(cfg.sigma_cm1))
        self.ed_t2.setText(_format_t2_list(cfg.waiting_times_fs))
        self.chk_coh.setChecked(bool(cfg.include_interstate_coherences))
        self.sp_deph.setValue(float(cfg.interstate_dephasing_cm1))
        self.chk_polyad.setChecked(bool(cfg.full_polyad_response and self._eig is not None and self._eig.has_polyad))
        self.chk_polyad.setEnabled(bool(self._eig is not None and self._eig.has_polyad))
        self.sp_ffcf_d.setValue(float(cfg.ffcf_delta_cm1))
        self.sp_ffcf_tc.setValue(float(cfg.ffcf_tau_c_fs))
        self.sp_rho.setValue(float(cfg.cross_peak_correlation))
        self.sp_t1.setValue(float(cfg.population_lifetime_fs or 0.0))
        self.chk_zzzz.setChecked("ZZZZ" in cfg.polarizations)
        self.chk_zzxx.setChecked("ZZXX" in cfg.polarizations)
        self.chk_zxxz.setChecked("ZXXZ" in cfg.polarizations)
        self.chk_ma.setChecked("MA" in cfg.polarizations)
        self.chk_comp.setChecked(bool(cfg.include_components))
        self.chk_diag.setChecked(bool(cfg.include_diagonal))
        self.chk_diff.setChecked(bool(cfg.include_diff))
        if cfg.polarizations:
            self.cb_prev_pol.blockSignals(True)
            idx_pol = self.cb_prev_pol.findText(str(cfg.polarizations[0]))
            if idx_pol >= 0:
                self.cb_prev_pol.setCurrentIndex(idx_pol)
            self.cb_prev_pol.blockSignals(False)
        if self.cb_prev_comp.currentText() == "Diff (ZZZZ - 3*ZZXX)" and not (
            cfg.include_diff and "ZZZZ" in cfg.polarizations and "ZZXX" in cfg.polarizations
        ):
            self.cb_prev_comp.blockSignals(True)
            self.cb_prev_comp.setCurrentText("Total")
            self.cb_prev_comp.blockSignals(False)
        self._refresh_t2_preview_combo(cfg.waiting_times_fs)

    def _populate_shifts_table(self, shifts: tuple[float, ...]) -> None:
        if self._eig is None:
            self.tbl_shifts.setRowCount(0)
            return
        n = len(self._eig.energies_1q_cm1)
        self.tbl_shifts.setRowCount(n)
        ir_vals = self._eig.ir_intensities_1q_km_mol
        for i in range(n):
            lbl = self._eig.labels_1q[i] if i < len(self._eig.labels_1q) else f"1_{i}"
            for col, text in (
                (0, lbl),
                (1, f"{float(self._eig.energies_1q_cm1[i]):.2f}"),
                (2, f"{float(ir_vals[i]):.1f}"),
            ):
                it = QTableWidgetItem(text)
                it.setFlags(it.flags() & ~Qt.ItemFlag.ItemIsEditable)
                self.tbl_shifts.setItem(i, col, it)
            sh = float(shifts[i]) if i < len(shifts) else 0.0
            self.tbl_shifts.setItem(i, 3, QTableWidgetItem(f"{sh:.2f}"))

    def _reset_shifts(self) -> None:
        for i in range(self.tbl_shifts.rowCount()):
            self.tbl_shifts.setItem(i, 3, QTableWidgetItem("0.00"))

    def _read_shifts(self) -> tuple[float, ...]:
        out: list[float] = []
        for i in range(self.tbl_shifts.rowCount()):
            it = self.tbl_shifts.item(i, 3)
            try:
                out.append(float(it.text()) if it is not None else 0.0)
            except ValueError:
                out.append(0.0)
        return tuple(out)

    def _sync_linked_axes(self) -> None:
        linked = self.chk_link_axes.isChecked()
        self.sp_pr_min.setEnabled(not linked)
        self.sp_pr_max.setEnabled(not linked)
        if linked:
            self.sp_pr_min.blockSignals(True)
            self.sp_pr_max.blockSignals(True)
            self.sp_pr_min.setValue(self.sp_pu_min.value())
            self.sp_pr_max.setValue(self.sp_pu_max.value())
            self.sp_pr_min.blockSignals(False)
            self.sp_pr_max.blockSignals(False)
        self._update_grid_estimate()

    def _on_region_selected(self, idx: int) -> None:
        if idx <= 0 or idx - 1 >= len(self._regions):
            return
        reg = self._regions[idx - 1]
        pu = reg["pump_range_cm1"]
        pr = reg["probe_range_cm1"]
        same = abs(float(pu[0]) - float(pr[0])) < 1e-6 and abs(float(pu[1]) - float(pr[1])) < 1e-6
        self.chk_link_axes.blockSignals(True)
        self.chk_link_axes.setChecked(same)
        self.chk_link_axes.blockSignals(False)
        self.sp_pr_min.setEnabled(not same)
        self.sp_pr_max.setEnabled(not same)
        for sp, val in (
            (self.sp_pu_min, pu[0]),
            (self.sp_pu_max, pu[1]),
            (self.sp_pr_min, pr[0]),
            (self.sp_pr_max, pr[1]),
        ):
            sp.blockSignals(True)
            sp.setValue(float(val))
            sp.blockSignals(False)
        self._update_grid_estimate()

    def _refresh_t2_preview_combo(self, t2s: tuple[float, ...]) -> None:
        cur = self.cb_prev_t2.currentText()
        self.cb_prev_t2.blockSignals(True)
        self.cb_prev_t2.clear()
        for v in t2s:
            self.cb_prev_t2.addItem(f"{float(v):g}")
        idx = self.cb_prev_t2.findText(cur)
        if idx >= 0:
            self.cb_prev_t2.setCurrentIndex(idx)
        elif self.cb_prev_t2.count() > 0:
            self.cb_prev_t2.setCurrentIndex(min(2, self.cb_prev_t2.count() - 1))
        self.cb_prev_t2.blockSignals(False)

    def current_config(self) -> Vpt2SimConfig:
        pols: list[str] = []
        if self.chk_zzzz.isChecked():
            pols.append("ZZZZ")
        if self.chk_zzxx.isChecked():
            pols.append("ZZXX")
        if self.chk_zxxz.isChecked():
            pols.append("ZXXZ")
        if self.chk_ma.isChecked():
            pols.append("MA")
        if not pols:
            pols = ["MA"]
        t2s = _parse_t2_list(self.ed_t2.text())
        self._refresh_t2_preview_combo(t2s)
        t1_val = self.sp_t1.value()
        return Vpt2SimConfig(
            pump_range_cm1=(float(self.sp_pu_min.value()), float(self.sp_pu_max.value())),
            probe_range_cm1=(float(self.sp_pr_min.value()), float(self.sp_pr_max.value())),
            use_resolution=self.rb_res.isChecked(),
            resolution_cm1=float(self.sp_res.value()),
            n_pump=int(self.sp_n_pu.value()),
            n_probe=int(self.sp_n_pr.value()),
            lineshape=("voigt" if self.cb_lineshape.currentText() == "voigt" else "lorentzian"),
            gamma_cm1=float(self.sp_gamma.value()),
            sigma_cm1=float(self.sp_sigma.value()),
            waiting_times_fs=t2s,
            include_interstate_coherences=self.chk_coh.isChecked(),
            interstate_dephasing_cm1=float(self.sp_deph.value()),
            full_polyad_response=self.chk_polyad.isChecked(),
            ffcf_delta_cm1=float(self.sp_ffcf_d.value()),
            ffcf_tau_c_fs=float(self.sp_ffcf_tc.value()),
            cross_peak_correlation=float(self.sp_rho.value()),
            population_lifetime_fs=(float(t1_val) if t1_val > 0.0 else None),
            polarizations=tuple(pols),  # type: ignore[arg-type]
            include_components=self.chk_comp.isChecked(),
            include_diagonal=self.chk_diag.isChecked(),
            include_diff=self.chk_diff.isChecked(),
            shifts_1q_cm1=self._read_shifts(),
        )

    def _estimate_ram_gb(self, cfg: Vpt2SimConfig) -> tuple[int, int, int, int, float]:
        w1, w3 = cfg.grid_axes()
        n_pu, n_pr = len(w1), len(w3)
        n_t2 = len(cfg.waiting_times_fs)
        per_pol = 1 + (3 if cfg.include_components else 0) + (1 if cfg.include_diagonal else 0)
        n_states = len(cfg.polarizations) * per_pol + (
            1 if (cfg.include_diff and "ZZZZ" in cfg.polarizations and "ZZXX" in cfg.polarizations) else 0
        )
        ram_gb = (n_pu * n_pr * n_t2 * max(n_states, 1) * 8) / (1024**3)
        return n_pu, n_pr, n_t2, n_states, ram_gb

    def _update_grid_estimate(self) -> None:
        use_res = self.rb_res.isChecked()
        self.sp_res.setEnabled(use_res)
        self.sp_n_pu.setEnabled(not use_res)
        self.sp_n_pr.setEnabled(not use_res)
        cfg = self.current_config()
        n_pu, n_pr, n_t2, n_states, ram_gb = self._estimate_ram_gb(cfg)
        self.grid_est_lbl.setText(
            f"Grid: {n_pu} × {n_pr} × {n_t2} t₂ | {n_states} states | est. {ram_gb:.2f} GB RAM"
        )

    def request_abort(self) -> None:
        """Request cancellation of the currently running VPT2 simulation."""
        if self._is_simulating:
            self._abort_requested = True
            self.btn_abort.setEnabled(False)
            self.progress_lbl.setText("Aborting simulation…")

    def reject(self) -> None:
        """Abort any active simulation on Esc/Close rather than closing mid-loop."""
        if self._is_simulating:
            self.request_abort()
            return
        super().reject()

    def _set_busy(self, busy: bool) -> None:
        self._is_simulating = busy
        self.btn_abort.setEnabled(busy)
        for btn in (
            self.btn_preview,
            self.btn_send,
            self.btn_export,
            self.btn_save_rec,
            self.btn_browse,
        ):
            btn.setEnabled(not busy)

    def _make_progress_callback(self, t0: float):
        last_ui = 0.0

        def _cb(done: int, total: int, msg: str) -> bool:
            nonlocal last_ui
            if self._abort_requested:
                return False
            now = time.perf_counter()
            if done > 0 and done < total and (now - last_ui) < 0.04:
                return not self._abort_requested
            last_ui = now
            QApplication.processEvents()
            if self._abort_requested:
                return False
            el = max(0.0, now - t0)
            frac = min(1.0, max(0.0, done / max(total, 1)))
            self.progress_bar.setValue(int(round(frac * 1000)))
            if 0 < done < total and el >= 0.05:
                eta = el * (total - done) / done
                timing = f"{el:.2f} s elapsed | ETA ~{eta:.2f} s"
            else:
                timing = f"{el:.2f} s elapsed"
            self.progress_lbl.setText(f"{msg} — {timing}")
            QApplication.processEvents()
            return not self._abort_requested

        return _cb

    def update_preview(self) -> None:
        if self._eig is None or self._is_simulating:
            return
        cfg = self.current_config()
        eff_eig = apply_fundamental_shifts(self._eig, cfg.shifts_1q_cm1)
        # Keep interactive preview snappy (cap preview axis at 251 points)
        w1_full, w3_full = cfg.grid_axes()
        w1 = np.linspace(w1_full[0], w1_full[-1], min(len(w1_full), 251))
        w3 = np.linspace(w3_full[0], w3_full[-1], min(len(w3_full), 251))
        try:
            t2_fs = float(self.cb_prev_t2.currentText()) if self.cb_prev_t2.currentText() else 250.0
        except ValueError:
            t2_fs = 250.0
        pol = self.cb_prev_pol.currentText()
        comp = self.cb_prev_comp.currentText()

        self._abort_requested = False
        t0 = time.perf_counter()
        self._set_busy(True)
        self.progress_bar.setValue(0)
        cb = self._make_progress_callback(t0)
        u = _slice_work_units(eff_eig, cfg)
        try:
            if comp == "Diff (ZZZZ - 3*ZZXX)":
                s1 = simulate_vpt2_2dir_slice(
                    eff_eig,
                    cfg,
                    polarization="ZZZZ",
                    waiting_time_fs=t2_fs,
                    w1=w1,
                    w3=w3,
                    progress_callback=cb,
                    step_offset=0,
                    total_steps=2 * u,
                    stage_prefix=f"Preview ZZZZ (t₂ = {t2_fs:g} fs)",
                )
                s2 = simulate_vpt2_2dir_slice(
                    eff_eig,
                    cfg,
                    polarization="ZZXX",
                    waiting_time_fs=t2_fs,
                    w1=w1,
                    w3=w3,
                    progress_callback=cb,
                    step_offset=u,
                    total_steps=2 * u,
                    stage_prefix=f"Preview ZZXX (t₂ = {t2_fs:g} fs)",
                )
                z = s1["signal"] - 3.0 * s2["signal"]
            else:
                res = simulate_vpt2_2dir_slice(
                    eff_eig,
                    cfg,
                    polarization=pol,  # type: ignore[arg-type]
                    waiting_time_fs=t2_fs,
                    w1=w1,
                    w3=w3,
                    progress_callback=cb,
                    step_offset=0,
                    total_steps=u,
                    stage_prefix=f"Preview {pol} ({comp}, t₂ = {t2_fs:g} fs)",
                )
                key_map = {
                    "Total": "signal",
                    "GSB+SE": "gsb_se",
                    "ESA": "esa",
                    "Cross-Peaks Only": "cross_peaks",
                    "Diagonal Only": "diagonal",
                }
                z = res[key_map[comp]]

            self._last_preview_map = z
            import pymorgan as pm

            from .. import helpers as hlp
            from ..twoD.dataset import Dataset2D
            from .theme import is_dark_palette, style_figure

            pm.apply_style()
            p_units = hlp.units2dic("cm-1", "ps", "int2D")
            p_units["unitsL"] = "cm-1"
            p_units["unitsZ_lbl"] = "2D Signal"
            p_units["unitsZ_ltx"] = r"D$^4$ cm$^2$"
            p_units["is_frequency_domain"] = True
            preview_ds = Dataset2D(
                np.ascontiguousarray(z.T[:, :, np.newaxis]),
                w1,
                w3,
                np.array([t2_fs * 1.0e-3], dtype=np.float64),
                p_units,
                freq_units="cm-1",
                data_type="VPT2_SIM",
                datatype="FreqDomain",
                is_frequency_domain=True,
            )

            top_spectrum = None
            if self.chk_push_1d.isChecked():
                lo_1d = min(float(w1[0]), float(w3[0]))
                hi_1d = max(float(w1[-1]), float(w3[-1]))
                w_1d, y_1d = synthesize_vpt2_1d_spectrum(
                    self._eig, cfg, omega_range=(lo_1d, hi_1d), n_points=600
                )
                top_spectrum = _make_vpt2_1d_overlay_dict(w_1d, y_1d)

            style_kw: dict[str, Any] = {}
            parent = self.parent()
            pc = getattr(parent, "twoD_plot_controls", None) if parent is not None else None
            if pc is not None:
                raw_kw = pc.contour_kwargs()
                for k in (
                    "cmap_ID",
                    "ShowLines",
                    "Nskip",
                    "white_levels",
                    "text_white_bg",
                    "Nlevels",
                    "filled",
                    "secondary_axis",
                    "invert_pump",
                    "invert_probe",
                ):
                    if k in raw_kw and raw_kw[k] is not None:
                        style_kw[k] = raw_kw[k]

            self.fig.clear()
            ax = self.fig.add_subplot(111)
            pm.twoD.plot_map(
                preview_ds,
                t2_fs * 1.0e-3,
                ax=ax,
                top_spectrum=top_spectrum,
                top_label=None,
                **style_kw,
            )
            sq_chk = getattr(parent, "twoD_PC_square", None) if parent is not None else None
            if sq_chk is not None:
                ax.set_aspect("equal" if sq_chk.isChecked() else "auto")
            elif abs((w1[-1] - w1[0]) - (w3[-1] - w3[0])) <= 1e-6:
                ax.set_aspect("equal")
            else:
                ax.set_aspect("auto")
            try:
                self.fig.set_layout_engine(None)
                self.fig.tight_layout()
            except Exception:
                pass
            style_figure(self.fig, is_dark_palette())
            self.canvas.draw_idle()

            self._last_elapsed_s = max(0.0, time.perf_counter() - t0)
            self.progress_bar.setValue(1000)
            self.progress_lbl.setText(
                f"Preview ready ({len(w1)}×{len(w3)}, t₂ = {t2_fs:g} fs) in {self._last_elapsed_s:.2f} s"
            )
        except Vpt2SimulationCancelled:
            el = max(0.0, time.perf_counter() - t0)
            self.progress_bar.setValue(0)
            self.progress_lbl.setText(f"Preview simulation aborted after {el:.2f} s.")
        finally:
            self._set_busy(False)

    def _synthesize_checked(self):
        if self._eig is None or self._is_simulating:
            return None
        cfg = self.current_config()
        n_pu, n_pr, n_t2, n_states, ram_gb = self._estimate_ram_gb(cfg)
        if ram_gb > 3.5:
            ans = QMessageBox.warning(
                self,
                "Large Simulation Cube",
                f"Requested grid ({n_pu}×{n_pr}×{n_t2} t₂, {n_states} states) needs ~{ram_gb:.2f} GB RAM.\nContinue?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if ans != QMessageBox.StandardButton.Yes:
                return None
        self._abort_requested = False
        t0 = time.perf_counter()
        self._set_busy(True)
        self.progress_bar.setValue(0)
        cb = self._make_progress_callback(t0)
        try:
            ds = synthesize_vpt2_dataset(
                self._eig,
                cfg,
                source_path=(self._recipe_path or self._eig_path),
                eigenstates_path=self._eig_path,
                sample_name=self._sample_name,
                regions=self._regions,
                progress_callback=cb,
            )
            self._last_elapsed_s = float(ds.units.get("vpt2_last_elapsed_s", time.perf_counter() - t0))
            self.progress_bar.setValue(1000)
            self.progress_lbl.setText(
                f"Simulated {ds.Z.shape[0]}×{ds.Z.shape[1]}×{ds.Z.shape[2]} "
                f"({len(ds.state_names)} states) in {self._last_elapsed_s:.2f} s"
            )
            return ds
        except Vpt2SimulationCancelled:
            el = max(0.0, time.perf_counter() - t0)
            self.progress_bar.setValue(0)
            self.progress_lbl.setText(f"Simulation aborted after {el:.2f} s.")
            return None
        finally:
            self._set_busy(False)

    def _on_send_to_tab(self) -> None:
        ds = self._synthesize_checked()
        if ds is None:
            return
        overlay = None
        if self.chk_push_1d.isChecked() and self._eig is not None:
            cfg = self.current_config()
            lo = min(cfg.pump_range_cm1[0], cfg.probe_range_cm1[0])
            hi = max(cfg.pump_range_cm1[1], cfg.probe_range_cm1[1])
            w_1d, y_1d = synthesize_vpt2_1d_spectrum(
                self._eig,
                cfg,
                omega_range=(lo, hi),
                n_points=max(1000, len(ds.pump), len(ds.probe)),
            )
            overlay = _make_vpt2_1d_overlay_dict(w_1d, y_1d)
        parent = self.parent()
        if parent is not None and hasattr(parent, "apply_vpt2_simulated_dataset"):
            parent.apply_vpt2_simulated_dataset(
                ds,
                overlay_1d=overlay,
                include_1d=self.chk_push_1d.isChecked(),
                source_path=str(self._recipe_path or self._eig_path or ""),
            )
        self.accept()

    def _on_save_recipe(self) -> None:
        if self._eig is None or self._eig_path is None:
            return
        default_dir = str(self._recipe_path.parent if self._recipe_path else self._eig_path.parent)
        out_path, _ = QFileDialog.getSaveFileName(
            self,
            "Save VPT2 2D-IR Recipe",
            str(Path(default_dir) / f"{self._eig_path.parent.name}.2dir.toml"),
            "VPT2 2D-IR Recipe (*.2dir.toml *.toml)",
        )
        if not out_path:
            return
        try:
            saved = save_vpt2_recipe(
                out_path,
                self.current_config(),
                self._eig_path,
                sample_name=self._sample_name,
                regions=self._regions,
            )
            self._recipe_path = saved
            QMessageBox.information(self, "Recipe Saved", f"Saved recipe to:\n{saved}")
        except Exception as exc:
            QMessageBox.critical(self, "Save Failed", str(exc))

    def _on_export_region(self) -> None:
        if self._eig is None or self._is_simulating:
            return
        default_dir = str(self._recipe_path.parent if self._recipe_path else (self._eig_path.parent if self._eig_path else Path.cwd()))
        out_path, selected_filter = QFileDialog.getSaveFileName(
            self,
            "Export Simulated 2D-IR Region",
            str(Path(default_dir) / "region_2dir.h5"),
            "PyMORGAN 2D HDF5 (*.h5);;Legacy P2DAT (*.p2dat)",
        )
        if not out_path:
            return
        ds = self._synthesize_checked()
        if ds is None:
            return
        try:
            self.progress_lbl.setText(f"Writing {Path(out_path).name}…")
            QApplication.processEvents()
            p = Path(out_path)
            if p.suffix.lower() == ".p2dat" or "P2DAT" in selected_filter:
                ds.to_p2dat(p)
            else:
                ds.to_hdf5(p)
            self.progress_lbl.setText(
                f"Exported {p.name} (simulated in {self._last_elapsed_s:.2f} s)"
            )
            QMessageBox.information(self, "Export Complete", f"Exported region to:\n{p}")
        except Exception as exc:
            QMessageBox.critical(self, "Export Failed", str(exc))
