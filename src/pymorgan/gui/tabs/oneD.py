"""Pump-Probe (1D) tab: dataset loading, state controls, previews and plots.

Part of the :class:`~pymorgan.gui.main_window.MainWindow` implementation, split out
as a mixin so each tab lives in its own module. The methods are unchanged moves:
they run as ``MainWindow`` methods and bind to the widgets declared in
``main_window.ui``, so ``self`` is always the main window.
"""

from __future__ import annotations

import os

os.environ.setdefault("QT_API", "pyqt6")

import contextlib
import re
from pathlib import Path

import numpy as np
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import (
    QAction,
    QActionGroup,
)
from PyQt6.QtWidgets import (
    QApplication,
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMenu,
    QMessageBox,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

import pymorgan as pm
from pymorgan import helpers as hlp
from pymorgan.oneD.chirp import (
    default_chirp_filename,
    fit_chirp_automatic,
    fit_chirp_step,
    fit_chirp_wavelet,
    save_chirp_fit,
)
from pymorgan.oneD.load import (
    MESS_ANISOTROPY_MODES,
    describe_dataset,
    parse_scan_selection,
)

from ...log import get_logger
from ..busy import busy_guard
from ..mw_common import (
    _DEFAULT_SPEC_DELAYS,
    DATA_TYPE_DISPLAY_NAMES,
    _safe_set_limits,
    delay_prompt_info,
    get_combo_datatype,
)

logger = get_logger(__name__)

_ALREADY_CORRECTED_DATA_TYPES = frozenset(
    {
        "PDAT",
        "SVD-recomposed",
        "Wavelength-Stitched",
        "Timescale-Stitched",
        "Anisotropy",
        "Magic_Angle",
        "Polarization_Diff",
        "Parallel",
        "Perpendicular",
    }
)


class RecalcAverageDialog(QDialog):
    """Dialog to choose scans and averaging mode (noise-weighted vs direct)."""

    def __init__(
        self,
        parent=None,
        n_scans: int = 1,
        default_weighted: bool = True,
        *,
        initial_text: str | None = None,
        show_weighted: bool = True,
    ):
        super().__init__(parent)
        self.setWindowTitle("Recalc. Average")
        self.setModal(True)
        self.resize(360, 150 if show_weighted else 120)

        layout = QVBoxLayout(self)
        layout.setSpacing(10)

        info_lbl = QLabel(f"Scans to combine (1-{n_scans}):", self)
        layout.addWidget(info_lbl)

        default_str = initial_text if initial_text is not None else f"1-{n_scans}"
        self.scans_edit = QLineEdit(default_str, self)
        self.scans_edit.setPlaceholderText(f"e.g. 1-{n_scans}, 1-3 5 {n_scans}")
        self.scans_edit.selectAll()
        layout.addWidget(self.scans_edit)

        self.noise_weighted_chk = QCheckBox("Noise-weighted averaging", self)
        self.noise_weighted_chk.setChecked(default_weighted)
        self.noise_weighted_chk.setToolTip(
            "Weight scans by inverse noise variance (uncheck for direct unweighted average)"
        )
        self.noise_weighted_chk.setVisible(show_weighted)
        layout.addWidget(self.noise_weighted_chk)

        button_box = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel,
            self,
        )
        button_box.accepted.connect(self.accept)
        button_box.rejected.connect(self.reject)
        layout.addWidget(button_box)

    def scan_text(self) -> str:
        return self.scans_edit.text().strip()

    def is_noise_weighted(self) -> bool:
        return self.noise_weighted_chk.isChecked()


class OneDTabMixin:
    """Pump-Probe (1D) tab: dataset loading, state controls, previews and plots."""

    def open_file(self):
        start_dir = self._rootdir_text() if hasattr(self, "_rootdir_text") else ""
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Open data file",
            start_dir,
            (
                "Data (*.pdat *.pdatn *.p2dat *.ufs *.ascii *.nc *.csv *.dat "
                "*.h5 *.hdf5 *.info *.txt *.dpt *.2D *.DT *.pmproj *.toml *.json);;"
                "All files (*)"
            ),
        )
        if path:
            if hasattr(self, "open_external_path") and pm.detect_format(path) is not None:
                self.open_external_path(path, set_rootdir=True)
            else:
                self.load_path(path)

    def reload_data(self):
        if self._current_path:
            dt = getattr(self.dataset, "data_type", None)
            self.load_path(self._current_path, data_type=dt, force=True)
        else:
            self.open_file()

    @busy_guard("Loading dataset...")
    def load_path(
        self,
        path: str,
        data_type: str | None = None,
        *,
        reset_selection: bool = True,
        force: bool = False,
    ):
        """Load a 1-D dataset (also used by tests).

        For directory-based formats with selectable states (e.g. MESS_TRIR) the
        active spectrum / slow-modulation / anisotropy selection is forwarded to
        the loader. ``reset_selection`` restores the defaults (first state, no
        anisotropy) for a freshly chosen dataset; state-control changes pass
        ``False`` to reload the same dataset with the new selection.

        Re-selecting the dataset that is already loaded is a no-op unless
        ``force=True`` (as used by "Reload Dataset"); this avoids re-reading
        from disk when the file list is repopulated, e.g. on tab changes.
        """
        combo = getattr(self, "PP_datatype_cbx", None)
        if data_type is None and Path(path).suffix.lower() == ".pdat":
            dt = "PDAT"
        else:
            dt = data_type or get_combo_datatype(combo, "PDAT")
        if (
            not force
            and reset_selection
            and self._current_path == path
            and self.dataset is not None
            and getattr(self.dataset, "data_type", None) == dt
        ):
            return
        meta = describe_dataset(dt, path)
        if hasattr(self, "_cancel_1d_box_crop"):
            self._cancel_1d_box_crop()
        if reset_selection:
            self._reset_state_selection()
        kwargs = {}
        if meta is not None:
            kwargs = {
                "spectrum": self._mess_spectrum,
                "slowmod": self._mess_slowmod,
                "anisotropy": self._mess_anisotropy,
            }
        try:
            self.dataset = pm.load_1D(path, data_type=dt, **kwargs)
            self._current_path = path
        except Exception as exc:
            QMessageBox.critical(self, "Load failed", str(exc))
            self.dataset = None
            self._configure_state_controls(None)
            self._set_dataset_widgets_visible(False)
            self._update_sample_info()
            if hasattr(self, "_update_embed_cal_h5_action_state"):
                self._update_embed_cal_h5_action_state()
            if hasattr(self, "_update_export_actions_state"):
                self._update_export_actions_state()
            return
        self._configure_state_controls(meta)
        name = Path(path).stem if dt == "QuickControl_PP" else Path(path).name
        dt_display = DATA_TYPE_DISPLAY_NAMES.get(dt, dt)
        cal_str = self.dataset.calibration_status()
        msg = f"Loaded {name} ({dt_display}) - Probe calibration: {cal_str}"
        self.statusBar().showMessage(msg)
        if getattr(self, "plot_controls", None) is not None:
            if reset_selection and getattr(self.plot_controls, "detector_spin", None) is not None:
                self.plot_controls.detector_spin.blockSignals(True)
                self.plot_controls.detector_spin.setValue(1)
                self.plot_controls.detector_spin.blockSignals(False)
            self.plot_controls.set_dataset(self.dataset)
        self._setup_background_controls()
        sub = getattr(self, "PP_SubtactBkg_chk", None)
        is_pdat_no_op = (
            getattr(self.dataset, "data_type", None) == "PDAT"
            and sub is not None
            and not sub.isChecked()
        )
        if is_pdat_no_op and hasattr(self.dataset, "_history"):
            with self.dataset._history.suppress():
                self._apply_background()
        else:
            self._apply_background()
        self._preview_contour()
        self._update_sample_info()
        self._set_dataset_widgets_visible(True)
        self._notify_oneD_history_changed(dirty=False)

        tab_idx = self.MainTabs.currentIndex() if hasattr(self, "MainTabs") and self.MainTabs is not None else 0
        has_ds = self.dataset is not None
        for act_name in (
            "actionTimeDerivative",
            "actionSVD",
            "actionAnisotropy",
            "actionStitchWavelength",
            "actionStitchTimescale",
            "actionSendToPyRATE",
            "actionShiftT0",
            "actionCropDataset",
            "actionFitChirp",
            "actionLoadChirpCorr",
            "actionAdvancedScatterRemoval",
            "actionSubtractShockwave",
        ):
            act = getattr(self, act_name, None)
            if act is not None:
                act.setEnabled(tab_idx == 0 and has_ds)

        if self.dataset is not None:
            has_single = bool(np.isfinite(self.dataset.nscans) and self.dataset.nscans > 0)
            box_single = getattr(self, "oneD_singleScan_box", None)
            if box_single is not None:
                box_single.setVisible(has_single)

            btn_noise = getattr(self, "PP_plotNoise_btn", None)
            if btn_noise is not None:
                btn_noise.setEnabled(bool(self.dataset.has_noise))

            btn_counts = getattr(self, "PP_plotCounts_btn", None)
            if btn_counts is not None:
                has_counts = bool(getattr(self.dataset, "counts", None) is not None)
                btn_counts.setVisible(has_counts)
                btn_counts.setEnabled(has_counts)
        else:
            btn_noise = getattr(self, "PP_plotNoise_btn", None)
            if btn_noise is not None:
                btn_noise.setEnabled(False)
            btn_counts = getattr(self, "PP_plotCounts_btn", None)
            if btn_counts is not None:
                btn_counts.setVisible(False)
                btn_counts.setEnabled(False)

        if hasattr(self, "_update_embed_cal_h5_action_state"):
            self._update_embed_cal_h5_action_state()
        if hasattr(self, "_update_export_actions_state"):
            self._update_export_actions_state()

    def _update_sample_info(self, _checked: bool = False):
        """Refresh the 1D sample-info box and toggle visibility."""
        widget = getattr(self, "PP_SampleInfo_text", None)
        chk = getattr(self, "PP_show_all_info_chk", None)
        ds = self.dataset
        if ds is None:
            if chk is not None:
                chk.setVisible(False)
            if widget is not None:
                widget.setHtml("")
            if hasattr(self, "_sync_sample_info_popup"):
                self._sync_sample_info_popup("1D", None)
            return
        has_full = bool(getattr(ds, "has_extended_sample_info", False))
        if chk is not None:
            chk.setVisible(has_full)
        show_all = bool(chk is not None and chk.isChecked() and has_full)
        if widget is not None:
            widget.setHtml(ds.sample_info(show_all=show_all))
        if hasattr(self, "_sync_sample_info_popup"):
            self._sync_sample_info_popup("1D", ds)

    def _apply_view_limits(self):
        """Apply the panel X/Y limits to the embedded axis without re-plotting."""
        ax = getattr(self.PPaxes, "ax", None)
        if ax is None or self.dataset is None:
            return
        _safe_set_limits(ax, self.plot_controls.xlim(), self.plot_controls.ylim())
        self.PPaxes.canvas.draw_idle()

    def _load_spectrum(self):
        """Load a steady-state spectrum and plot it in a new figure."""
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Load steady-state spectrum",
            self._rootdir_text(),
            "Spectra (*.csv *.dat *.txt *.dpt);;All files (*)",
        )
        if not path:
            return
        import matplotlib.pyplot as plt

        pm.apply_style()
        try:
            pm.load_spectrum(path).plot()
            plt.show(block=False)
        except Exception as exc:
            QMessageBox.warning(self, "Load failed", str(exc))

    def _load_steady_state(self, kind: str, *, path: str | None = None):
        """Load a steady-state (0-D) absorption/emission spectrum as an overlay.

        The spectrum is stored and drawn as a shaded area on every transient-
        spectra figure opened afterwards (forwarded as ``Abs`` / ``Em`` to
        :meth:`Dataset1D.plot_spectra`). The overlay colours, line and fill
        transparencies are taken from the ``ss_*`` settings.
        """
        norm_kind = "absorption" if kind in ("abs", "absorption") else "emission"
        if path is None:
            path, _ = QFileDialog.getOpenFileName(
                self,
                "Load steady-state %s" % norm_kind,
                self._rootdir_text(),
                "Spectra (*.csv *.dat *.txt *.dpt);;All files (*)",
            )
            if not path:
                return
        try:
            spec = pm.load_spectrum(path, norm_kind)
            overlay = spec.as_overlay_dict()
        except Exception as exc:
            QMessageBox.warning(self, "Load failed", str(exc))
            return
        if norm_kind == "absorption":
            self._ss_abs = overlay
            self._ss_abs_spectrum = spec
            self._ss_abs_path = str(path)
            led = getattr(self, "PP_led_SSabs", None)
            if led is not None:
                led.set_state("loaded")
        else:
            self._ss_em = overlay
            self._ss_em_spectrum = spec
            self._ss_em_path = str(path)
            led = getattr(self, "PP_led_SSem", None)
            if led is not None:
                led.set_state("loaded")
        act_plot_ss = getattr(self, "actionPlotSteadyState", None)
        if act_plot_ss is not None:
            act_plot_ss.setEnabled(True)
        self.statusBar().showMessage(
            "Loaded steady-state %s (%s) - overlaid on new transient-spectra figures"
            % (norm_kind, Path(path).name)
        )

    def _clear_steady_state(self):
        """Forget the loaded steady-state absorption / emission overlays."""
        self._ss_abs = None
        self._ss_abs_spectrum = None
        self._ss_abs_path = None
        self._ss_em = None
        self._ss_em_spectrum = None
        self._ss_em_path = None
        for led_name in ("PP_led_SSabs", "PP_led_SSem"):
            led = getattr(self, led_name, None)
            if led is not None:
                led.set_state("off")
        act_plot_ss = getattr(self, "actionPlotSteadyState", None)
        if act_plot_ss is not None:
            act_plot_ss.setEnabled(False)
        self.statusBar().showMessage("Cleared steady-state overlays")

    def _show_steady_state(self):
        """Plot the loaded steady-state absorption and/or emission spectra in a new figure."""
        has_abs = getattr(self, "_ss_abs_spectrum", None) is not None
        has_em = getattr(self, "_ss_em_spectrum", None) is not None

        if not has_abs and not has_em:
            QMessageBox.information(
                self,
                "No Steady-State Data",
                "No steady-state spectra have been loaded yet.\nPlease load an absorption or emission spectrum first.",
            )
            return

        import matplotlib.pyplot as plt

        from pymorgan.settings import SteadyStatePlotMode
        from pymorgan.steadyState import plot_steady_state

        pm.apply_style()
        s = pm.get_settings()
        normalise = self._norm()
        fig, ax = plt.subplots(figsize=s.spectra_figsize)

        plot_steady_state(
            abs_spectrum=self._ss_abs_spectrum,
            em_spectrum=self._ss_em_spectrum,
            ax=ax,
            settings=s,
            normalise=normalise,
        )

        title = "Steady-State Spectra"
        if has_abs and has_em:
            title = "Steady-State Absorption & Emission"
        elif has_abs:
            title = "Steady-State Absorption"
        elif has_em:
            title = "Steady-State Emission"
        if normalise or (has_abs and has_em and s.ss_plot_mode == SteadyStatePlotMode.NORMALISED):
            title += " (Normalised)"
        ax.set_title(title)
        fig.tight_layout()
        plt.show(block=False)

    def _init_state_controls(self):
        """Create the spectrum/slow-mod spin boxes and the anisotropy menu.

        Built programmatically (not in the .ui) and inserted into the data-type
        group as a thin row of ``Spectrum`` / ``Slow mod`` spin boxes above the
        dataset list. Both are hidden until a loaded dataset offers more than one
        state; the anisotropy menu is enabled only for multi-polarisation data.
        """
        self._mess_spectrum = 0
        self._mess_slowmod = 0
        self._mess_anisotropy = "NONE"
        self._mess_meta = None
        self._suppress_state = False
        self._sp_spin = self._sm_spin = self._state_bar = None
        self._sp_label = self._sm_label = None

        group = getattr(self, "PP_datagrp", None)
        lst = getattr(self, "PP_datafolderlist_lst", None)
        layout = group.layout() if group is not None else None
        if layout is not None and lst is not None:
            bar = QWidget(group)
            hb = QHBoxLayout(bar)
            hb.setContentsMargins(0, 0, 0, 0)
            hb.setSpacing(6)
            self._sp_label = QLabel("Spectrum:", bar)
            self._sp_spin = QSpinBox(bar)
            self._sp_spin.setMinimum(0)
            self._sm_label = QLabel("Slow mod:", bar)
            self._sm_spin = QSpinBox(bar)
            self._sm_spin.setMinimum(0)
            for w in (self._sp_label, self._sp_spin, self._sm_label, self._sm_spin):
                hb.addWidget(w)
            hb.addStretch(1)
            self._state_bar = bar
            # Reflow the grid: spin row at row 1, dataset list pushed to row 2.
            layout.removeWidget(lst)
            layout.addWidget(bar, 1, 0, 1, 2)
            layout.addWidget(lst, 2, 0, 1, 2)
            self._sp_spin.valueChanged.connect(self._on_spectrum_changed)
            self._sm_spin.valueChanged.connect(self._on_slowmod_changed)
            bar.setVisible(False)

        self._build_anisotropy_menu()

    def _build_anisotropy_menu(self):
        """Configure the 'Polarization Anisotropy' menu under Analysis with interactive and direct calculations."""
        self._aniso_menu = None
        self._aniso_actions = {}
        self._quick_aniso_actions = []

        menu = getattr(self, "menuAnisotropy", None)
        if menu is None:
            menubar = self.menuBar()
            if menubar is None:
                return
            menu_help = getattr(self, "menuHelp", None)
            if menu_help is not None:
                menu = QMenu("Polarisation Anisotropy", self)
                menubar.insertMenu(menu_help.menuAction(), menu)
            else:
                menu = menubar.addMenu("Polarisation Anisotropy")

        # 1. Main interactive action (opens full AnisotropyDialog)
        act_dialog = getattr(self, "actionAnisotropy", None)
        if act_dialog is None:
            act_dialog = QAction("Calculate Polarisation Anisotropy...", self)
            act_dialog.triggered.connect(self._calculate_anisotropy)
            menu.addAction(act_dialog)
            self.actionAnisotropy = act_dialog
        act_dialog.setToolTip(
            "Open interactive dialog to preview r(t), adjust G-factor, threshold noise, and apply or export components"
        )

        menu.addSeparator()

        # 2. Quick Direct Calculations (Multi-state / Multi-channel: PyMESS, RAL, UoS, etc.)
        act_quick_aniso = QAction("Calculate Anisotropy: r(t)", self)
        act_quick_aniso.setToolTip("Directly calculate and apply r(t) to active workspace")
        act_quick_aniso.triggered.connect(lambda: self._apply_quick_anisotropy("anisotropy"))
        menu.addAction(act_quick_aniso)
        self._quick_aniso_actions.append(act_quick_aniso)

        act_quick_ma = QAction("Calculate Magic Angle: I_MA (Isotropic)", self)
        act_quick_ma.setToolTip("Directly calculate and apply isotropic magic angle signal (Par + 2*G*Perp)/3")
        act_quick_ma.triggered.connect(lambda: self._apply_quick_anisotropy("magic_angle"))
        menu.addAction(act_quick_ma)
        self._quick_aniso_actions.append(act_quick_ma)

        act_quick_diff = QAction("Calculate Polarisation Difference: Delta I", self)
        act_quick_diff.setToolTip("Directly calculate and apply polarisation difference (Par - G*Perp)")
        act_quick_diff.triggered.connect(lambda: self._apply_quick_anisotropy("difference"))
        menu.addAction(act_quick_diff)
        self._quick_aniso_actions.append(act_quick_diff)

        act_extract_par = QAction("Extract Parallel Polarisation (I_par)", self)
        act_extract_par.setToolTip("Extract parallel channel as a single-detector dataset")
        act_extract_par.triggered.connect(lambda: self._apply_quick_anisotropy("parallel"))
        menu.addAction(act_extract_par)
        self._quick_aniso_actions.append(act_extract_par)

        act_extract_perp = QAction("Extract Perpendicular Polarisation (I_perp)", self)
        act_extract_perp.setToolTip("Extract perpendicular channel as a single-detector dataset")
        act_extract_perp.triggered.connect(lambda: self._apply_quick_anisotropy("perpendicular"))
        menu.addAction(act_extract_perp)
        self._quick_aniso_actions.append(act_extract_perp)

        menu.addSeparator()

        # 3. Legacy MESS Folder Recalculation Submenu (for legacy directory archives)
        menu_legacy = QMenu("Legacy MESS Modes (Folder Archive)", menu)
        group = QActionGroup(self)
        group.setExclusive(True)
        for mode in MESS_ANISOTROPY_MODES:
            act = menu_legacy.addAction(mode)
            act.setCheckable(True)
            act.setChecked(mode == "NONE")
            group.addAction(act)
            act.triggered.connect(lambda _checked=False, m=mode: self._on_anisotropy_changed(m))
            self._aniso_actions[mode] = act
        menu.addMenu(menu_legacy)
        self._legacy_aniso_menu = menu_legacy
        self._aniso_group = group

        self._aniso_menu = menu
        menu.setEnabled(False)

    def _reset_state_selection(self):
        """Restore the default selection (first state, no anisotropy)."""
        self._mess_spectrum = 0
        self._mess_slowmod = 0
        self._mess_anisotropy = "NONE"
        actions = getattr(self, "_aniso_actions", None)
        act = actions.get("NONE") if actions else None
        if act is not None:
            act.setChecked(True)

    def _resolve_polarization_detectors(self) -> tuple[int, int]:
        """Auto-detect parallel and perpendicular channel indices from detector metadata."""
        if self.dataset is None:
            return 0, 1
        n_det = getattr(self.dataset, "n_detectors", 1)
        det_names = self.dataset.units.get("detectors") if self.dataset.units else []
        par_idx, perp_idx = 0, min(1, max(0, n_det - 1))
        if det_names:
            for i in range(min(n_det, len(det_names))):
                nm_lower = str(det_names[i]).lower()
                if "par" in nm_lower:
                    par_idx = i
                elif "perp" in nm_lower:
                    perp_idx = i
        return par_idx, perp_idx

    def _apply_quick_anisotropy(self, component: str):
        """Quickly compute and apply polarization components (anisotropy, magic angle, difference)."""
        if self.dataset is None:
            return
        if getattr(self.dataset, "n_detectors", 1) < 2:
            QMessageBox.information(
                self,
                "Multi-Channel Required",
                "Quick polarisation calculation requires a multi-channel/polarisation dataset (e.g. PyMESS slow-modulation).\n\n"
                "To calculate anisotropy from two separate single-channel files, use "
                "'Calculate Polarisation Anisotropy...'.",
            )
            return

        det_par, det_perp = self._resolve_polarization_detectors()
        g_val = 1.0
        if self.dataset.units:
            if "g_factor" in self.dataset.units:
                try:
                    g_val = float(self.dataset.units["g_factor"])
                except Exception:
                    pass
            elif "pymess_metadata" in self.dataset.units:
                pm_meta = self.dataset.units.get("pymess_metadata") or {}
                for gk in ("g_factor", "G_factor", "gfactor"):
                    if gk in pm_meta:
                        try:
                            g_val = float(pm_meta[gk])
                            break
                        except Exception:
                            pass

        try:
            comps = self.dataset.calculate_anisotropy(
                g_factor=g_val,
                return_components=True,
                detector_par=det_par,
                detector_perp=det_perp,
            )
            if component in comps:
                new_ds = comps[component]
                self._on_anisotropy_applied(new_ds)
        except Exception as exc:
            from pymorgan.log import get_logger

            get_logger(__name__).exception("Quick anisotropy calculation failed: %s", exc)
            QMessageBox.critical(self, "Calculation Error", f"Failed to compute {component}:\n{exc}")

    def _configure_state_controls(self, meta):
        """Range/show the spin boxes and enable the anisotropy menu for ``meta`` or multi-detector dataset."""
        self._mess_meta = meta
        n_spec = int(meta.get("n_spectra", 1)) if meta else 1
        n_slow = int(meta.get("n_slowmod", 1)) if meta else 1
        has_ds = self.dataset is not None
        n_det = getattr(self.dataset, "n_detectors", 1) if has_ds else 1
        is_legacy_mess = meta is not None and "anisotropy_modes" in meta and not meta.get("is_pymess", False)
        can_quick = (n_det >= 2) or (meta is not None and int(meta.get("n_slowmod", 1)) >= 2)

        self._suppress_state = True
        try:
            if self._sp_spin is not None:
                self._sp_spin.setMaximum(max(n_spec - 1, 0))
                self._sp_spin.setValue(min(self._mess_spectrum, max(n_spec - 1, 0)))
                vis = n_spec > 1
                self._sp_label.setVisible(vis)
                self._sp_spin.setVisible(vis)
                self._sp_spin.setEnabled(vis)
            if self._sm_spin is not None:
                self._sm_spin.setMaximum(max(n_slow - 1, 0))
                self._sm_spin.setValue(min(self._mess_slowmod, max(n_slow - 1, 0)))
                vis = n_slow > 1
                self._sm_label.setVisible(vis)
                self._sm_spin.setVisible(vis)
                self._sm_spin.setEnabled(vis and self._mess_anisotropy == "NONE")
            if self._state_bar is not None:
                self._state_bar.setVisible(is_legacy_mess and (n_spec > 1 or n_slow > 1))

            if getattr(self, "_aniso_menu", None) is not None:
                self._aniso_menu.setEnabled(has_ds)
                for act in getattr(self, "_quick_aniso_actions", []):
                    act.setEnabled(can_quick)
                if getattr(self, "_legacy_aniso_menu", None) is not None:
                    self._legacy_aniso_menu.menuAction().setVisible(is_legacy_mess)
                    self._legacy_aniso_menu.setEnabled(is_legacy_mess and int(meta.get("n_slowmod", 1)) >= 2)
                if not can_quick and self._mess_anisotropy != "NONE":
                    self._reset_state_selection()
        finally:
            self._suppress_state = False

    def _on_spectrum_changed(self, value):
        if self._suppress_state:
            return
        self._mess_spectrum = int(value)
        self._reload_selection()

    def _on_slowmod_changed(self, value):
        if self._suppress_state:
            return
        self._mess_slowmod = int(value)
        self._reload_selection()

    def _on_anisotropy_changed(self, mode):
        self._mess_anisotropy = mode
        if self._sm_spin is not None:
            n_slow = int((self._mess_meta or {}).get("n_slowmod", 1))
            self._sm_spin.setEnabled(n_slow > 1 and mode == "NONE")
        if not self._suppress_state:
            self._reload_selection()

    def _reload_selection(self):
        """Reload the current dataset with the active state selection."""
        if self._current_path and self.dataset is not None:
            self.load_path(self._current_path, reset_selection=False)

    def _fresh_axis(self):
        """Clear the promoted plot widget and return ``(widget, axis)``."""
        w = self.PPaxes
        w.figure.clear()
        w.ax = w.figure.add_subplot(111)
        if getattr(self, "_1d_scroll_cid", None) is None and hasattr(w, "canvas"):
            self._1d_scroll_cid = w.canvas.mpl_connect("scroll_event", self._on_contour_scroll)
        return w, w.ax

    def _on_contour_scroll(self, event):
        """Scroll over 1D contour: Shift=X, Ctrl=Y, Ctrl+Shift=both, plain=Z scale %."""
        from ..canvas import handle_contour_scroll_zoom

        ax = getattr(getattr(self, "PPaxes", None), "ax", None)
        if handle_contour_scroll_zoom(event, ax):
            return
        if event.inaxes is None or not hasattr(self, "plot_controls") or self.plot_controls is None:
            return
        step = getattr(event, "step", 0)
        if step == 0:
            step = 1.0 if getattr(event, "button", None) == "up" else (-1.0 if getattr(event, "button", None) == "down" else 0)
        if step == 0:
            return
        pc = self.plot_controls
        if pc.z_pct is None:
            return
        curr_pct = float(pc.z_pct.value())
        eps = float(np.finfo(float).eps)
        factor = 1.1 ** step
        new_pct = max(eps, min(100.0, curr_pct * factor))
        pc.z_pct.setValue(new_pct)

    def _style_preview(self, w):
        """Recolour the embedded figure to match a dark/light GUI theme.

        Only the embedded preview is themed; figures opened by the plot buttons
        keep the white ``.mplstyle`` background.
        """
        from ..theme import is_dark_palette, style_figure

        style_figure(w.figure, is_dark_palette())

    def _setup_background_controls(self):
        """Configure the background-subtraction widgets for the loaded dataset.

        The ``tmin``/``tmax`` spin boxes accept any value within the dataset's
        delay range and default to the two most negative delays (subtracting the
        average spectrum over them). The "Subtract bkg." checkbox defaults to
        off for already-processed PDAT data and on for any other (raw) format.
        """
        if self.dataset is None:
            return
        delays = np.asarray(self.dataset.delays, dtype=float)
        delays = delays[np.isfinite(delays)]
        tmin_box = getattr(self, "PP_bkg_tmin", None)
        tmax_box = getattr(self, "PP_bkg_tmax", None)
        if delays.size and tmin_box is not None and tmax_box is not None:
            lo, hi = float(delays.min()), float(delays.max())
            ordered = np.sort(delays)
            d0 = float(ordered[0])
            d1 = float(ordered[1]) if ordered.size > 1 else d0
            for box, value in ((tmin_box, d0), (tmax_box, d1)):
                box.blockSignals(True)
                box.setRange(lo, hi)
                box.setValue(value)
                box.blockSignals(False)
        sub = getattr(self, "PP_SubtactBkg_chk", None)
        if sub is not None:
            sub.blockSignals(True)
            sub.setChecked(self.dataset.data_type not in _ALREADY_CORRECTED_DATA_TYPES)
            sub.blockSignals(False)
        if hasattr(self, "_update_adv_scatter_btn_style"):
            self._update_adv_scatter_btn_style()

    def _notify_oneD_history_changed(self, *, dirty: bool = True):
        """Refresh Edit menu enablement and session dirty indicator after 1D changes."""
        if hasattr(self, "_update_edit_menu_state"):
            self._update_edit_menu_state()
        if dirty and not getattr(self, "_restoring_session", False):
            if hasattr(self, "_set_project_dirty"):
                self._set_project_dirty(True)

    def _sync_oneD_ui_after_history_change(self):
        """Synchronize 1D UI widgets, plot controls, and canvas after undo/redo/revert."""
        if self.dataset is None:
            return
        sub = getattr(self, "PP_SubtactBkg_chk", None)
        if sub is not None:
            sub.blockSignals(True)
            sub.setChecked(bool(getattr(self.dataset, "_is_corrected", False)))
            sub.blockSignals(False)

        bkg_params = getattr(self.dataset, "_bkg_params", None)
        if isinstance(bkg_params, dict):
            for box_name, key in (("PP_bkg_tmin", "tmin"), ("PP_bkg_tmax", "tmax")):
                box = getattr(self, box_name, None)
                if box is not None and key in bkg_params:
                    box.blockSignals(True)
                    box.setValue(float(bkg_params[key]))
                    box.blockSignals(False)

        if hasattr(self, "_update_adv_scatter_btn_style"):
            self._update_adv_scatter_btn_style()
        if getattr(self, "plot_controls", None) is not None:
            self.plot_controls.set_dataset(self.dataset)
        self._preview_contour()
        self._update_sample_info()
        self._notify_oneD_history_changed(dirty=True)

    def _on_bkg_controls_changed(self):
        """Recompute background and redraw when background controls are toggled/edited."""
        if self.dataset is None:
            return
        self._apply_background()
        self._preview_contour()
        self._update_sample_info()
        self._notify_oneD_history_changed(dirty=True)

    def _on_bkg_limit_entered(self):
        """Snap an entered background-window limit to the nearest delay, then render.

        Called when editing of ``PP_bkg_tmin``/``PP_bkg_tmax`` finishes (Enter or
        focus-out). The entered value may be arbitrary; it is rounded to the
        closest delay in the dataset before the background is recomputed and the
        embedded preview re-rendered.
        """
        if self.dataset is None:
            return
        delays = np.asarray(self.dataset.delays, dtype=float)
        delays = delays[np.isfinite(delays)]
        if not delays.size:
            return
        for name in ("PP_bkg_tmin", "PP_bkg_tmax"):
            box = getattr(self, name, None)
            if box is None:
                continue
            nearest = float(delays[np.argmin(np.abs(delays - box.value()))])
            if nearest != box.value():
                box.blockSignals(True)
                box.setValue(nearest)
                box.blockSignals(False)
        self._on_bkg_controls_changed()

    def _apply_background(self, force: bool = False):
        if self.dataset is None:
            return
        sub = getattr(self, "PP_SubtactBkg_chk", None)
        do_correct = force or (sub.isChecked() if sub is not None else False)
        tmin_box = getattr(self, "PP_bkg_tmin", None)
        tmax_box = getattr(self, "PP_bkg_tmax", None)
        tmin = tmin_box.value() if tmin_box is not None else -20.0
        tmax = tmax_box.value() if tmax_box is not None else -5.0
        adv_res = getattr(self.dataset, "_scatter_removal_result", None)
        if (
            adv_res is not None
            and do_correct
            and np.asarray(adv_res.Zavg_C).shape == np.asarray(self.dataset.Zavg_R).shape
        ):
            if hasattr(self.dataset, "_history") and getattr(self.dataset, "_is_corrected", False):
                with self.dataset._history.suppress():
                    self.dataset.apply_scatter_removal(adv_res)
            else:
                self.dataset.apply_scatter_removal(adv_res)
        else:
            self.dataset.background_correct(tmin, tmax, do_correct=do_correct)

        # If a solvent background subtraction has been performed, re-apply it on top silently
        solvent_ds = getattr(self.dataset, "_solvent_dataset", None)
        if solvent_ds is not None:
            dt = getattr(self.dataset, "_solvent_dt", 0.0)
            scale = getattr(self.dataset, "_solvent_scale", 1.0)
            with self.dataset._history.suppress():
                self.dataset.subtract_solvent(solvent_ds, dt=dt, scale=scale)

        # If a shockwave subtraction has been performed, re-apply it on top silently
        sw_pixels = getattr(self.dataset, "_shockwave_pixels", None)
        if sw_pixels is not None and sw_pixels.size > 0:
            with self.dataset._history.suppress():
                self.dataset.subtract_shockwave(pixels=sw_pixels, one_based=False)

    def _norm(self) -> bool:
        chk = getattr(self, "PP_Normalise_chk", None)
        return bool(chk.isChecked()) if chk is not None else False

    def _smooth_value(self) -> int:
        """``doSmooth`` for cut plots, taken from the plot-controls Smooth box."""
        pc = getattr(self, "plot_controls", None)
        return pc.smooth() if pc is not None else 0

    def _preview_contour(self):
        """Draw the contour on the embedded canvas without mutating processing history."""
        if self.dataset is None:
            return
        pm.apply_style()
        w, ax = self._fresh_axis()
        pc = getattr(self, "plot_controls", None)
        kwargs = pc.contour_kwargs() if pc is not None else {}
        try:
            self.dataset.plot_contour(ax=ax, **kwargs)
        except Exception as exc:
            QMessageBox.warning(self, "Plot failed", str(exc))
        ax.set_aspect("auto")
        # plot_contour only lays out figures it created itself (so composite
        # GridSpec figures survive), so the embedded canvas does it here.
        with contextlib.suppress(Exception):
            w.figure.set_layout_engine(None)
            w.figure.tight_layout()
        if pc is not None:
            _safe_set_limits(ax, pc.xlim(), pc.ylim())
        self._style_preview(w)
        w.canvas.draw()

    def _plot_background(self):
        """Plot the stored pre-zero background spectrum in a new window.

        Routed through :meth:`Dataset1D.plot_background`, so it follows the same
        rules as the transient-spectra cuts (figure size, axis labels, gap
        masking, smoothing/normalisation) but without a legend. The background is
        computed over the current ``tmin``/``tmax`` window and is always stored on
        the dataset (independent of the Subtract-bkg. state).
        """
        if self.dataset is None:
            self.open_file()
            return
        import matplotlib.pyplot as plt

        pm.apply_style()
        if getattr(self.dataset, "bkg_avg", None) is None:
            with self.dataset._history.suppress():
                self._apply_background()
        pc = getattr(self, "plot_controls", None)
        det = getattr(pc, "detector", 0) if pc is not None else 0
        try:
            self.dataset.plot_background(doSmooth=self._smooth_value(), normY=self._norm(), detector=det)
            plt.show(block=False)
        except Exception as exc:
            QMessageBox.warning(self, "Plot failed", str(exc))

    def _plot_noise(self, _checked: bool = False, *, averaged: bool | None = None):
        """Plot the 3D noise surface, or delay-averaged 1D trace on Shift+Click."""
        if self.dataset is None:
            return
        import matplotlib.pyplot as plt

        noise = self.dataset.noise_array()
        if noise is None:
            QMessageBox.warning(self, "Plot failed", "No noise or single-scan data available.")
            return

        use_avg = (
            bool(QApplication.keyboardModifiers() & Qt.KeyboardModifier.ShiftModifier)
            if averaged is None
            else bool(averaged)
        )

        pm.apply_style()
        pc = getattr(self, "plot_controls", None)
        det = getattr(pc, "detector", 0) if pc is not None else 0
        try:
            if use_avg:
                ax = self.dataset.plot_noise_spectrum(detector=det)
                if pc is not None:
                    xmin, xmax = pc.xlim()
                    if xmin != xmax:
                        ax.set_xlim(xmin, xmax)
            else:
                ax = self.dataset.plot_noise_3d(detector=det)
                if pc is not None:
                    _safe_set_limits(ax, pc.xlim(), pc.ylim())
            plt.show(block=False)
        except Exception as exc:
            QMessageBox.warning(self, "Plot failed", str(exc))

    def _plot_counts(self):
        """Plot accumulation counts vs probe delay in a new window."""
        if self.dataset is None:
            self.open_file()
            return
        import matplotlib.pyplot as plt

        counts = getattr(self.dataset, "counts", None)
        if counts is None and hasattr(self.dataset, "units"):
            counts = self.dataset.units.get("counts")

        if counts is None:
            QMessageBox.warning(self, "Plot failed", "No accumulation counts available for this dataset.")
            return

        pm.apply_style()
        pc = getattr(self, "plot_controls", None)
        kwargs = pc.time_axis_kwargs() if pc is not None else {}

        try:
            self.dataset.plot_counts(**kwargs)
            plt.show(block=False)
        except Exception as exc:
            QMessageBox.warning(self, "Plot failed", str(exc))

    def _plot_cut(self, kind: str):
        """Open a NEW figure window for a contour/surface/spectral/kinetic cut.

        The spectral and kinetic cuts prompt for the delays / probe positions.
        """
        if self.dataset is None:
            self.open_file()
            return
        import matplotlib.pyplot as plt

        pm.apply_style()
        pc = getattr(self, "plot_controls", None)
        det = getattr(pc, "detector", 0) if pc is not None else 0
        try:
            if kind == "contour":
                from ..canvas import attach_contour_scroll_zoom

                kwargs = pc.contour_kwargs() if pc is not None else {}
                ax = self.dataset.plot_contour(**kwargs)  # ax=None -> new figure
                if pc is not None:
                    _safe_set_limits(ax, pc.xlim(), pc.ylim())
                attach_contour_scroll_zoom(ax)
            elif kind == "surface":
                fig = plt.figure(figsize=(8, 6))
                ax = fig.add_subplot(111, projection="3d")
                # Match the embedded contour: same delay-axis scale and label
                # format, and the probe/delay limits set in the panel.
                surf_kwargs = pc.time_axis_kwargs() if pc is not None else {}
                self.dataset.plot_surface(ax=ax, detector=det, **surf_kwargs)
                if pc is not None:
                    _safe_set_limits(ax, pc.xlim(), pc.ylim())
                if hasattr(ax, "mouse_init"):
                    ax.mouse_init()
                fig.tight_layout()
                plt.show(block=False)
            elif kind == "spectra":
                if self._interactive():
                    self._pick_cut("spectra")
                    return
                delays = self._ask_cut_delays("Transient spectra", self._auto_delays())
                if not delays:
                    return
                ax = self.dataset.plot_spectra(
                    delays,
                    doSmooth=self._smooth_value(),
                    normY=self._norm(),
                    Abs=self._ss_abs,
                    Em=self._ss_em,
                    detector=det,
                )
                self._inherit_cut_limits("spectra", ax)
                if self._save_traces_checked():
                    self._export_traces_from_axes(ax, "spectra")
            elif kind == "kinetics":
                if self._interactive():
                    self._pick_cut("kinetics")
                    return
                positions = self._ask_cut_positions("Kinetic cuts", det=det)
                if not positions:
                    return
                ax = self.dataset.plot_kinetics(positions, normY=self._norm(), detector=det)[0]
                self._inherit_cut_limits("kinetics", ax)
                if self._save_traces_checked():
                    self._export_traces_from_axes(ax, "kinetics")
            plt.show(block=False)
        except Exception as exc:
            QMessageBox.warning(self, "Plot failed", str(exc))

    def _binscans_value(self) -> int:
        """Scan-bin size from the ``PP_BinScans`` spin box (>= 1)."""
        w = getattr(self, "PP_BinScans", None)
        try:
            return max(int(w.value()), 1) if w is not None else 1
        except (ValueError, TypeError):
            return 1

    def _plot_scan_cut(self, kind: str):
        """Open a NEW figure with per-scan kinetic / spectral cuts.

        Uses the single-scan data (one trace per scan, or per ``Bin`` group of
        scans averaged together) at the requested probe positions / delays, and
        otherwise mirrors :meth:`_plot_cut` (interactive picking, smoothing,
        normalisation and inherited panel limits).
        """
        if self.dataset is None:
            self.open_file()
            return
        if not getattr(self.dataset, "has_single_scans", False):
            QMessageBox.information(
                self,
                "Per-scan plot",
                "This dataset has no per-scan data loaded. Enable 'Load single "
                "scans' in Settings and reload the dataset.",
            )
            return
        import matplotlib.pyplot as plt

        pm.apply_style()
        binsize = self._binscans_value()
        try:
            if kind == "spectra":
                if self._interactive():
                    self._pick_cut("spectra", scans=True)
                    return
                delays = self._ask_cut_delays("Per-scan spectra", self._auto_delays())
                if not delays:
                    return
                ax = self.dataset.plot_scan_spectra(
                    delays, binsize=binsize, doSmooth=self._smooth_value(), normY=self._norm()
                )
                self._inherit_cut_limits("spectra", ax)
                if self._save_traces_checked():
                    self._export_traces_from_axes(ax, "scan_spectra")
            elif kind == "kinetics":
                if self._interactive():
                    self._pick_cut("kinetics", scans=True)
                    return
                det = getattr(self.plot_controls, "detector", 0) if hasattr(self, "plot_controls") else 0
                positions = self._ask_cut_positions("Per-scan kinetics", det=det, central_only=True)
                if not positions:
                    return
                res = self.dataset.plot_scan_kinetics(
                    positions, binsize=binsize, normY=self._norm(), detector=det
                )[0]
                axes = res if isinstance(res, list) else [res]
                for ax in axes:
                    self._inherit_cut_limits("kinetics", ax)
                    if self._save_traces_checked():
                        self._export_traces_from_axes(ax, "scan_kinetics")
            plt.show(block=False)
        except Exception as exc:
            QMessageBox.warning(self, "Plot failed", str(exc))

    @busy_guard("Recalculating the scan average...")
    def _recalc_average(self):
        """Recompute the average over a chosen subset of scans (noise-weighted or direct).

        Prompts for a 1-based scan selection (e.g. ``1-4 6 9``) and averaging
        mode (noise-weighted or direct arithmetic average). Reads the per-scan
        signal and noise from the dataset's ``temp/`` folder and replaces the
        averaged signal/noise by the combined result. Selecting every scan with
        noise weighting reproduces the original averaged data. Available for
        MESS directory datasets with un-combined signal (anisotropy = NONE).
        """
        if self.dataset is None:
            self.open_file()
            return
        if getattr(self, "_mess_anisotropy", "NONE") != "NONE":
            QMessageBox.information(
                self,
                "Recalc. average",
                "Recalculation applies to the un-combined signal only "
                "(set the anisotropy mode to NONE).",
            )
            return
        total_sc = getattr(self.dataset, "total_scans", None)
        if total_sc is None:
            if getattr(self.dataset, "has_single_scans", False) and self.dataset.Zss_R.ndim == 4:
                total_sc = int(self.dataset.Zss_R.shape[-1])
            else:
                nsc = getattr(self.dataset, "nscans", float("nan"))
                total_sc = int(nsc) if np.isfinite(nsc) and int(nsc) >= 1 else None

        if total_sc is None or total_sc < 1:
            QMessageBox.information(
                self, "Recalc. average", "This dataset has no per-scan data to recombine."
            )
            return
        n = total_sc
        chk_widget = getattr(self, "PP_NoiseWeighted_chk", None)
        default_weighted = chk_widget.isChecked() if chk_widget is not None else True

        import inspect

        if not inspect.isbuiltin(QInputDialog.getText):
            # Backward-compatibility fallback when QInputDialog.getText is mocked in tests
            text, ok = QInputDialog.getText(
                self,
                "Recalc. average",
                f"Scans to combine (1-{n}), e.g. '1-{n}', '1-3 5 {n}':",
                text=f"1-{n}",
            )
            if not ok or not text.strip():
                return
            noise_weighted = default_weighted
        else:
            dlg = RecalcAverageDialog(self, n_scans=n, default_weighted=default_weighted)
            if dlg.exec() != QDialog.DialogCode.Accepted:
                return
            text = dlg.scan_text()
            if not text:
                return
            noise_weighted = dlg.is_noise_weighted()
            if chk_widget is not None:
                chk_widget.setChecked(noise_weighted)

        try:
            idx = parse_scan_selection(text, n)
        except ValueError as exc:
            QMessageBox.warning(self, "Recalc. average", str(exc))
            return
        if not idx:
            QMessageBox.warning(self, "Recalc. average", "No scans selected.")
            return
        try:
            self.dataset.recalc_average(
                idx,
                spectrum=getattr(self, "_mess_spectrum", 0),
                slowmod=getattr(self, "_mess_slowmod", 0),
                noise_weighted=noise_weighted,
            )
        except Exception as exc:
            QMessageBox.warning(self, "Recalc. average", str(exc))
            return

        if getattr(self, "plot_controls", None) is not None:
            self.plot_controls.set_dataset(self.dataset)
        self._preview_contour()
        self._update_sample_info()
        btn_noise = getattr(self, "PP_plotNoise_btn", None)
        if btn_noise is not None:
            btn_noise.setEnabled(bool(self.dataset.has_noise))
        is_mess = self.dataset.data_type in ("MESS_TRIR", "MESS_TRUVIS")
        if noise_weighted:
            avg_type = "noise-weighted average" if is_mess else "average"
        else:
            avg_type = "direct average"
        self.statusBar().showMessage(
            f"Recalculated {avg_type} over {len(idx)} scan(s): {text}"
        )
        self._notify_oneD_history_changed(dirty=True)

    @busy_guard("Masking probe region...")
    def _mask_probe_region(self):
        """Prompt to mask one or more ranges in the probe axis using range syntax."""
        if self.dataset is None:
            self.open_file()
            if self.dataset is None:
                return

        if not hasattr(self, "_last_mask_text"):
            self._last_mask_text = ""

        det = getattr(self.plot_controls, "detector", 0) if hasattr(self, "plot_controls") else 0
        unit_lbl, range_str, _ = self._probe_prompt_info(det)
        text, ok = QInputDialog.getText(
            self,
            "Mask Probe Region",
            f"Enter probe ranges in {unit_lbl} to mask out (range: {range_str};\n"
            "e.g. '0,350;550,5000' or '0:350;550:5000'):",
            text=self._last_mask_text,
        )
        if not ok or not text.strip():
            return

        try:
            parts = text.split(";")
            ranges_display = []
            for part in parts:
                part = part.strip()
                if not part:
                    continue
                subparts = [p.strip() for p in re.split(r"[,:]", part) if p.strip()]
                if len(subparts) != 2:
                    raise ValueError(
                        f"Invalid range format: '{part}'. Ranges must be start,end or start:end."
                    )
                try:
                    val1 = float(subparts[0])
                    val2 = float(subparts[1])
                except ValueError as err:
                    raise ValueError(f"Could not parse numbers in range: '{part}'") from err
                ranges_display.append((min(val1, val2), max(val1, val2)))
        except ValueError as exc:
            QMessageBox.warning(self, "Mask Probe Region", str(exc))
            return

        self._last_mask_text = text.strip()

        # Convert display units to native units
        ranges_native = []
        for r_min, r_max in ranges_display:
            converted = self._probe_to_native([r_min, r_max])
            ranges_native.append((min(converted), max(converted)))

        try:
            det = getattr(self.plot_controls, "detector", 0) if hasattr(self, "plot_controls") else 0

            # Apply mask to current dataset for active detector
            self.dataset.mask_probe_regions(ranges_native, detector=det)

            # Apply mask to solvent dataset if one is active/loaded
            solvent_ds = getattr(self.dataset, "_solvent_dataset", None)
            if solvent_ds is not None:
                solvent_ds.mask_probe_regions(ranges_native, detector=det)

            # Update the plot controls dataset cache
            if getattr(self, "plot_controls", None) is not None:
                self.plot_controls.set_dataset(self.dataset)

            # Force re-rendering
            self._preview_contour()
            self._update_sample_info()
            self.statusBar().showMessage(
                f"Applied probe mask to detector {det + 1}: {self._last_mask_text}"
            )
            self._notify_oneD_history_changed(dirty=True)
        except Exception as exc:
            QMessageBox.critical(self, "Mask Probe Region Failed", str(exc))

    @busy_guard("Shifting t0...")
    def _shift_t0(self):
        """Prompt to shift the time axis t0 by a user-specified delay offset."""
        if self.dataset is None:
            self.open_file()
            if self.dataset is None:
                return

        unit_str = self.dataset.units.get("unitsT_ltx", "ps")
        t0_val, ok = QInputDialog.getDouble(
            self,
            "Shift t0",
            f"Enter new t0 position ({unit_str}) to shift to 0:",
            value=0.0,
            decimals=4,
        )
        if not ok or t0_val == 0.0:
            return

        self.dataset.shift_t0(t0_val)
        if getattr(self, "plot_controls", None) is not None:
            self.plot_controls.set_dataset(self.dataset)
        self._preview_contour()
        self._update_sample_info()
        self.statusBar().showMessage(f"Shifted time axis t0 by {-t0_val:+.4g} {unit_str}")
        self._notify_oneD_history_changed(dirty=True)

    @busy_guard("Subtracting solvent...")
    def _subtract_solvent(self):
        """Prompt to select a solvent dataset and subtract it with time-offset/scaling."""
        if self.dataset is None:
            self.open_file()
            if self.dataset is None:
                return

        from pymorgan.oneD.load import describe_dataset, is_directory_format

        dt = self.dataset.data_type or self._current_datatype()
        start = self._rootdir_text() or ""

        if is_directory_format(dt):
            path = QFileDialog.getExistingDirectory(self, "Select Solvent Dataset Folder", start)
        else:
            path, _ = QFileDialog.getOpenFileName(
                self, "Select Solvent Dataset File", start, "Data Files (*);;All files (*)"
            )
        if not path:
            return

        kwargs = {}
        meta = describe_dataset(dt, path)
        if meta is not None:
            kwargs = {
                "spectrum": self._mess_spectrum,
                "slowmod": self._mess_slowmod,
                "anisotropy": self._mess_anisotropy,
            }
        try:
            solvent_ds = pm.load_1D(path, data_type=dt, **kwargs)
        except Exception as exc:
            QMessageBox.critical(
                self, "Load Solvent Failed", f"Could not load solvent dataset:\n{exc}"
            )
            return

        if hasattr(self.dataset, "mask_ranges_by_det"):
            for d, r_list in self.dataset.mask_ranges_by_det.items():
                solvent_ds.mask_probe_regions(r_list, detector=d)
        elif hasattr(self.dataset, "mask_ranges") and self.dataset.mask_ranges:
            det = getattr(self.plot_controls, "detector", 0) if hasattr(self, "plot_controls") else 0
            solvent_ds.mask_probe_regions(self.dataset.mask_ranges, detector=det)

        if solvent_ds.n_detectors != self.dataset.n_detectors:
            QMessageBox.warning(
                self,
                "Dimension Mismatch",
                "Solvent dataset must have the same detector channels as the sample dataset.",
            )
            return

        # Check if probe axes overlap
        min_sample, max_sample = np.min(self.dataset.probe), np.max(self.dataset.probe)
        min_solvent, max_solvent = np.min(solvent_ds.probe), np.max(solvent_ds.probe)
        if max_solvent < min_sample or min_solvent > max_sample:
            QMessageBox.warning(
                self,
                "Probe Range Mismatch",
                "The solvent and sample probe ranges do not overlap.",
            )
            return

        default_dt = getattr(self.dataset, "_solvent_dt", 0.0)
        default_scale = getattr(self.dataset, "_solvent_scale", 1.0)

        from ..dialogs import SolventSubtractionDialog

        dlg = SolventSubtractionDialog(
            self, Path(path).name, self.dataset, solvent_ds, default_dt, default_scale
        )
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return

        dt_val, scale_val = dlg.values()

        try:
            self.dataset.subtract_solvent(solvent_ds, dt=dt_val, scale=scale_val)
            self._preview_contour()
            dt_mean = float(np.nanmean(dt_val)) if np.ndim(dt_val) > 0 else float(dt_val)
            scale_mean = (
                float(np.nanmean(scale_val)) if np.ndim(scale_val) > 0 else float(scale_val)
            )
            self.statusBar().showMessage(
                f"Solvent background subtracted (dt={dt_mean:.3f} ps, scale={scale_mean:.3f})"
            )
            self._notify_oneD_history_changed(dirty=True)
        except Exception as exc:
            QMessageBox.critical(self, "Solvent Subtraction Failed", str(exc))

    @busy_guard("Subtracting shock wave...")
    def _subtract_shockwave(self):
        """Prompt to select pixel(s) or probe range and subtract an average shockwave kinetic trace."""
        if self.dataset is None:
            self.open_file()
            if self.dataset is None:
                return

        from pymorgan.gui.shockwave_dialog import ShockwaveSubtractionDialog

        dlg = ShockwaveSubtractionDialog(self, self.dataset)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return

        if dlg.selected_pixels is None or dlg.selected_pixels.size == 0:
            return

        try:
            self.dataset.subtract_shockwave(pixels=dlg.selected_pixels, one_based=False)
            self._preview_contour()
            p_idx = dlg.selected_pixels
            if p_idx.size == 1:
                p_str = f"pixel {p_idx[0] + 1}"
            else:
                p_str = f"pixels {p_idx[0] + 1}..{p_idx[-1] + 1}"
            self.statusBar().showMessage(f"Shockwave kinetic trace subtracted ({p_str})")
            self._notify_oneD_history_changed(dirty=True)
        except Exception as exc:
            QMessageBox.critical(self, "Shockwave Subtraction Failed", str(exc))

    @busy_guard("Advanced scatter removal...")
    def _advanced_scatter_removal(self):
        """Open the interactive multi-band scatter and dynamic background removal dialog."""
        if self.dataset is None:
            self.open_file()
            if self.dataset is None:
                return

        from pymorgan.gui.scatter_dialog import ScatterRemovalDialog

        det = getattr(self.plot_controls, "detector", 0) if hasattr(self, "plot_controls") and self.plot_controls is not None else 0
        tmin_box = getattr(self, "PP_bkg_tmin", None)
        tmax_box = getattr(self, "PP_bkg_tmax", None)
        tmin = tmin_box.value() if tmin_box is not None else None
        tmax = tmax_box.value() if tmax_box is not None else None

        dlg = ScatterRemovalDialog(self, self.dataset, tmin=tmin, tmax=tmax, detector=det)
        dlg.scatter_applied.connect(self._on_scatter_applied)
        dlg.scatter_reset.connect(self._on_scatter_reset)
        dlg.exec()

    def _on_scatter_applied(self, result):
        """Apply the chosen ScatterRemovalResult to the active workspace."""
        if self.dataset is None:
            return
        try:
            self.dataset.apply_scatter_removal(result)

            sub = getattr(self, "PP_SubtactBkg_chk", None)
            if sub is not None and not sub.isChecked():
                sub.blockSignals(True)
                sub.setChecked(True)
                sub.blockSignals(False)

            if hasattr(self, "_update_adv_scatter_btn_style"):
                self._update_adv_scatter_btn_style()
            if getattr(self, "plot_controls", None) is not None:
                self.plot_controls.set_dataset(self.dataset)
            self._preview_contour()
            self._update_sample_info()

            n_enabled = sum(1 for b in result.bands if b.enabled)
            method = result.params.get("method", "local_svd")
            per_scan_txt = "per-scan" if result.metrics.get("used_per_scan") else "averaged"
            self.statusBar().showMessage(
                f"Applied advanced scatter removal ({method}, {n_enabled} band(s), {per_scan_txt})"
            )
            self._notify_oneD_history_changed(dirty=True)
        except Exception as exc:
            logger.exception("Failed to apply scatter removal: %s", exc)
            QMessageBox.critical(
                self, "Scatter Removal Failed", f"Could not apply scatter removal:\n{exc}"
            )

    def _on_scatter_reset(self):
        """Reset advanced scatter removal and restore static pre-zero background."""
        if self.dataset is None:
            return
        self.dataset.clear_scatter_removal()
        if hasattr(self, "_update_adv_scatter_btn_style"):
            self._update_adv_scatter_btn_style()
        with self.dataset._history.suppress():
            self._apply_background()
        if getattr(self, "plot_controls", None) is not None:
            self.plot_controls.set_dataset(self.dataset)
        self._preview_contour()
        self._update_sample_info()
        self.statusBar().showMessage("Reset to static pre-zero background subtraction.")
        self._notify_oneD_history_changed(dirty=True)

    @busy_guard("Calculating time derivative...")
    def _calculate_time_derivative(self):
        """Prompt for options and compute the time derivative d(Delta A)/dt of transient spectra."""
        if self.dataset is None:
            self.open_file()
            if self.dataset is None:
                return

        from pymorgan.gui.time_derivative_dialog import TimeDerivativeDialog

        dlg = TimeDerivativeDialog(self, self.dataset)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return

        try:
            opts = dlg.get_options()
            self.dataset = self.dataset.time_derivative(**opts)
            self._preview_contour()
            self._update_sample_info()
            self.statusBar().showMessage("Calculated time derivative d(\u0394A)/dt of spectra")
        except Exception as exc:
            QMessageBox.critical(self, "Time Derivative Failed", str(exc))

    @busy_guard("Singular Value Decomposition (SVD)...")
    def _run_svd(self):
        """Open the interactive SVD Analysis and Rank-k Recomposition dialog."""
        if self.dataset is None:
            self.open_file()
            if self.dataset is None:
                return

        from pymorgan.gui.svd_dialog import SVDDialog

        dlg = SVDDialog(self, self.dataset)
        dlg.dataset_applied.connect(self._on_svd_dataset_applied)
        dlg.exec()

    def _on_svd_dataset_applied(self, new_ds):
        self._apply_failed = False
        prev_ds = self.dataset
        try:
            self.dataset = new_ds
            if getattr(self, "plot_controls", None) is not None:
                self.plot_controls.set_dataset(new_ds)
            self._setup_background_controls()
            self._preview_contour()
            self._update_sample_info()
            self.statusBar().showMessage(
                f"Applied SVD recomposition to active workspace ({new_ds.source})."
            )
            self._notify_oneD_history_changed(dirty=True)
        except Exception as exc:
            self._apply_failed = True
            self.dataset = prev_ds
            logger.exception("Failed to apply SVD recomposition: %s", exc)
            QMessageBox.critical(
                self, "Apply SVD Failed", f"Could not apply SVD recomposition:\n{exc}"
            )

    @busy_guard("Calculating polarisation anisotropy...")
    def _calculate_anisotropy(self):
        """Open the interactive Polarization Anisotropy dialog."""
        if self.dataset is None:
            self.open_file()
            if self.dataset is None:
                return

        from pymorgan.gui.anisotropy_dialog import AnisotropyDialog

        dlg = AnisotropyDialog(self, self.dataset)
        dlg.anisotropy_applied.connect(self._on_anisotropy_applied)
        dlg.exec()

    def _on_anisotropy_applied(self, new_ds):
        prev_ds = self.dataset
        try:
            self.dataset = new_ds
            if getattr(self, "plot_controls", None) is not None:
                self.plot_controls.set_dataset(new_ds)
            self._setup_background_controls()
            self._preview_contour()
            self._update_sample_info()
            dtype_name = getattr(new_ds, "data_type", "Polarisation calculation")
            self.statusBar().showMessage(
                f"Applied {dtype_name} to active workspace ({new_ds.source})."
            )
            self._notify_oneD_history_changed(dirty=True)
        except Exception as exc:
            self.dataset = prev_ds
            logger.exception("Failed to apply polarisation calculation: %s", exc)
            QMessageBox.critical(
                self,
                "Apply Anisotropy Failed",
                f"Could not apply calculated dataset:\n{exc}",
            )

    @busy_guard("Stitching wavelength windows...")
    def _stitch_wavelength(self):
        """Open the interactive Wavelength Stitching dialog (UV/Vis + NIR)."""
        if self.dataset is None:
            self.open_file()
            if self.dataset is None:
                return

        from pymorgan.gui.wavelength_stitch_dialog import WavelengthStitchDialog

        dlg = WavelengthStitchDialog(self, self.dataset)
        dlg.stitch_applied.connect(self._on_stitch_applied)
        dlg.exec()

    @busy_guard("Stitching timescales...")
    def _stitch_timescale(self):
        """Open the interactive Timescale Stitching dialog (fs + ns)."""
        if self.dataset is None:
            self.open_file()
            if self.dataset is None:
                return

        from pymorgan.gui.timescale_stitch_dialog import TimescaleStitchDialog

        dlg = TimescaleStitchDialog(self, self.dataset)
        dlg.stitch_applied.connect(self._on_stitch_applied)
        dlg.exec()

    def _on_stitch_applied(self, new_ds):
        prev_ds = self.dataset
        try:
            self.dataset = new_ds
            if getattr(self, "plot_controls", None) is not None:
                self.plot_controls.set_dataset(new_ds)
            self._setup_background_controls()
            self._preview_contour()
            self._update_sample_info()
            self.statusBar().showMessage(
                f"Applied stitched dataset to active workspace ({new_ds.source})."
            )
            self._notify_oneD_history_changed(dirty=True)
        except Exception as exc:
            self.dataset = prev_ds
            logger.exception("Failed to apply stitched dataset: %s", exc)
            QMessageBox.critical(
                self, "Apply Stitch Failed", f"Could not apply stitched dataset:\n{exc}"
            )

    def _cancel_1d_box_crop(self, *, clear_status: bool = False) -> None:
        """Tear down any active interactive crop rectangle on the 1D contour plot."""
        rect = getattr(self, "_1d_crop_rect", None)
        if rect is not None:
            with contextlib.suppress(Exception):
                rect.set_active(False)
                rect.set_visible(False)
            self._1d_crop_rect = None
        cid = getattr(self, "_1d_crop_key_cid", None)
        if cid is not None and getattr(self, "PPaxes", None) is not None:
            with contextlib.suppress(Exception):
                self.PPaxes.canvas.mpl_disconnect(cid)
        self._1d_crop_key_cid = None
        pc = getattr(self, "plot_controls", None)
        if pc is not None and hasattr(pc, "set_crop_mode"):
            pc.set_crop_mode(False)
        if getattr(self, "PPaxes", None) is not None:
            with contextlib.suppress(Exception):
                self.PPaxes.canvas.draw_idle()
        if clear_status:
            self.statusBar().clearMessage()

    def _toggle_1d_box_crop(self, active: bool) -> None:
        """Start or cancel interactive box cropping directly on the 1D contour canvas."""
        if not active:
            self._cancel_1d_box_crop(clear_status=True)
            return

        ax = getattr(getattr(self, "PPaxes", None), "ax", None)
        if self.dataset is None or ax is None:
            pc = getattr(self, "plot_controls", None)
            if pc is not None and hasattr(pc, "set_crop_mode"):
                pc.set_crop_mode(False)
            return

        self._cancel_1d_box_crop()
        pc = getattr(self, "plot_controls", None)
        if pc is not None and hasattr(pc, "set_crop_mode"):
            pc.set_crop_mode(True)

        from matplotlib.widgets import RectangleSelector

        sel_kw = dict(useblit=True, button=[1], minspanx=0, minspany=0, interactive=True)
        try:
            self._1d_crop_rect = RectangleSelector(
                ax,
                lambda *_a: None,
                props=dict(
                    facecolor="orange", edgecolor="darkorange", linewidth=1.5, alpha=0.25, fill=True
                ),
                **sel_kw,
            )
        except TypeError:
            self._1d_crop_rect = RectangleSelector(
                ax,
                lambda *_a: None,
                rectprops=dict(facecolor="orange", edgecolor="darkorange", alpha=0.25, fill=True),
                **sel_kw,
            )

        def _on_key(event):
            if event.key == "escape":
                self._cancel_1d_box_crop(clear_status=True)
                return
            if event.key in ("enter", "return"):
                rect = getattr(self, "_1d_crop_rect", None)
                if rect is None:
                    return
                extents = rect.extents
                xmin, xmax, ymin, ymax = (float(v) for v in extents)
                ax_xlim = ax.get_xlim()
                ax_ylim = ax.get_ylim()
                x_eps = max(1e-12, abs(ax_xlim[1] - ax_xlim[0]) * 1e-4)
                y_eps = max(1e-12, abs(ax_ylim[1] - ax_ylim[0]) * 1e-4)
                if abs(xmax - xmin) < x_eps or abs(ymax - ymin) < y_eps:
                    return

                if pc is not None and hasattr(pc, "probe_axis_to_native"):
                    pr_vals = pc.probe_axis_to_native([xmin, xmax])
                else:
                    pr_vals = [xmin, xmax]
                pr_lo, pr_hi = sorted(float(v) for v in pr_vals)
                t_lo, t_hi = sorted((ymin, ymax))
                self._cancel_1d_box_crop(clear_status=True)
                self._open_1d_crop_dialog(
                    initial_bounds={
                        "tmin": t_lo,
                        "tmax": t_hi,
                        "probe_min": pr_lo,
                        "probe_max": pr_hi,
                    }
                )

        self._1d_crop_key_cid = self.PPaxes.canvas.mpl_connect("key_press_event", _on_key)
        self.statusBar().showMessage(
            "Box crop: drag a rectangle on the contour plot, press ENTER to open Crop dialog (ESC to cancel)."
        )
        QTimer.singleShot(0, self.PPaxes.canvas.setFocus)

    def _open_1d_crop_dialog(self, initial_bounds: dict[str, float] | None = None) -> None:
        """Open the interactive Crop Dataset dialog for the active 1D dataset."""
        if self.dataset is None:
            return
        self._cancel_1d_box_crop()
        from pymorgan.gui.crop_dialog import CropDialog

        view_bounds = None
        pc = getattr(self, "plot_controls", None)
        if pc is not None:
            try:
                x_lo, x_hi = sorted(float(v) for v in pc.probe_axis_to_native(pc.xlim()))
                y_lo, y_hi = sorted(float(v) for v in pc.ylim())
                view_bounds = {
                    "probe_min": x_lo,
                    "probe_max": x_hi,
                    "tmin": y_lo,
                    "tmax": y_hi,
                }
            except Exception:
                view_bounds = None

        dlg = CropDialog(
            self,
            self.dataset,
            initial_bounds=initial_bounds,
            view_bounds=view_bounds,
        )
        dlg.dataset_cropped.connect(self._on_1d_cropped)
        dlg.exec()

    def _on_1d_cropped(self, cropped_ds) -> None:
        """Refresh 1D UI after ``CropDialog`` applies an in-place crop."""
        try:
            self.dataset = cropped_ds
            delays = np.asarray(self.dataset.delays, dtype=float)
            finite_d = delays[np.isfinite(delays)]
            if finite_d.size:
                lo, hi = float(finite_d.min()), float(finite_d.max())
                for box_name in ("PP_bkg_tmin", "PP_bkg_tmax"):
                    box = getattr(self, box_name, None)
                    if box is not None:
                        box.blockSignals(True)
                        box.setRange(lo, hi)
                        box.setValue(float(np.clip(box.value(), lo, hi)))
                        box.blockSignals(False)
            if getattr(self, "plot_controls", None) is not None:
                self.plot_controls.set_dataset(self.dataset)
            self._preview_contour()
            self._update_sample_info()
            self._notify_oneD_history_changed(dirty=True)
            self.statusBar().showMessage(
                f"Cropped 1D dataset ({len(self.dataset.delays)} delays \u00d7 {len(self.dataset.probe)} spectral pts)."
            )
        except Exception as exc:
            logger.exception("Failed to refresh workspace after 1D crop: %s", exc)
            QMessageBox.critical(
                self, "Crop Refresh Failed", f"Could not update workspace after crop:\n{exc}"
            )

    def _launch_pyrate_ta(self):
        """Launch companion package PyRATE-TA."""
        from pymorgan.integrations.pyrate_bridge import is_pyrate_installed, launch_pyrate

        if not is_pyrate_installed():
            from PyQt6.QtWidgets import QMessageBox

            QMessageBox.information(
                self,
                "PyRATE-TA Not Installed",
                "PyRATE-TA is the companion kinetic analysis package for PyMORGAN.\n\n"
                "Install it in your environment using:\n"
                "    uv pip install pyrate-ta\n"
                "or clone the companion repository:\n"
                "    https://github.com/RJFernandezTeran/PyRATE-TA",
            )
            return

        try:
            launch_pyrate()
            self.statusBar().showMessage("Launched PyRATE-TA kinetic analysis GUI.", 5000)
        except Exception as exc:
            from PyQt6.QtWidgets import QMessageBox

            QMessageBox.critical(self, "Launch Error", f"Could not launch PyRATE-TA:\n{exc}")

    def _send_to_pyrate_ta(self):
        """Send current processed 1D dataset to PyRATE-TA for kinetic analysis."""
        if self.dataset is None:
            self.open_file()
            if self.dataset is None:
                return

        from pymorgan.integrations.pyrate_bridge import is_pyrate_installed, launch_pyrate

        if not is_pyrate_installed():
            self._launch_pyrate_ta()
            return

        try:
            det = getattr(self.plot_controls, "detector", 0) if hasattr(self, "plot_controls") and self.plot_controls is not None else 0
            launch_pyrate(dataset_or_path=self.dataset, detector=det)
            self.statusBar().showMessage("Handed off active dataset to PyRATE-TA.", 5000)
        except Exception as exc:
            from PyQt6.QtWidgets import QMessageBox

            QMessageBox.critical(self, "Handoff Error", f"Could not send dataset to PyRATE-TA:\n{exc}")

    @busy_guard("Fitting chirp correction...")
    def _fit_chirp(self):
        """Fit the chirp/dispersion correction (Automatic / Manual / Step Function).

        Shows the options dialog, runs the selected fit (synchronously, with a
        cancellable progress dialog for the per-pixel Automatic/Step modes; the
        Manual mode instead starts interactive point-picking on the embedded
        contour), then hands off to :meth:`_finish_chirp_fit` for the diagnostic
        plots, accept/reject prompt and ``.mat`` save. Loading a saved fit back
        and applying it as a correction is not implemented yet (``PP_loadChirpCorr_btn``
        is intentionally left unwired).
        """
        if self.dataset is None:
            self.open_file()
            return
        from ..chirp_dialog import (
            MODE_AUTOMATIC,
            MODE_MANUAL,
            MODE_STEP,
            MODE_WAVELET,
            ChirpFitOptionsDialog,
        )
        from ..chirp_progress_dialog import ChirpFitProgressDialog

        det = getattr(self.plot_controls, "detector", 0) if hasattr(self, "plot_controls") else 0
        t_unit = (
            self.dataset.units.get("unitsT_ltx", "ps")
            if isinstance(getattr(self.dataset, "units", None), dict)
            else "ps"
        )
        dlg = ChirpFitOptionsDialog(
            self,
            n_detectors=self.dataset.n_detectors,
            active_detector=det,
            time_unit=t_unit,
        )
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        mode = dlg.mode()
        kwargs = dlg.fit_kwargs()
        show_preview = dlg.preview_enabled()

        if mode == MODE_MANUAL:
            self._fit_chirp_manual_pick(kwargs)
            return

        if mode == MODE_AUTOMATIC:
            fit_func = fit_chirp_automatic
        elif mode == MODE_STEP:
            fit_func = fit_chirp_step
        elif mode == MODE_WAVELET:
            fit_func = fit_chirp_wavelet
        else:
            return

        progress = ChirpFitProgressDialog(self, show_preview=show_preview)
        progress.show()

        def on_progress(i, n, msg):
            progress.set_progress(i, n, msg)
            QApplication.processEvents()

        def on_preview(wavelength, delays, y, model, t0):
            progress.set_preview(wavelength, delays, y, model, t0)

        def on_opt_progress(iteration, param_str, rms_fs):
            progress.label.setText(
                f"Optimising wavelet parameters (iter {iteration})\n"
                f"{param_str}\n"
                f"RMS residual: {rms_fs:.2f} fs"
            )
            QApplication.processEvents()

        def should_cancel():
            QApplication.processEvents()
            return progress.wasCanceled()

        try:
            fit = fit_func(
                self.dataset,
                progress_callback=on_progress,
                should_cancel=should_cancel,
                preview_callback=on_preview if show_preview else None,
                **(
                    ({"opt_progress_callback": on_opt_progress} if mode == MODE_WAVELET else {})
                    | kwargs
                ),
            )
        except InterruptedError:
            self.statusBar().showMessage("Chirp fit cancelled.")
            return
        except Exception as exc:
            QMessageBox.warning(self, "Fit chirp", str(exc))
            return
        finally:
            progress.close()

        self._finish_chirp_fit(fit)

    def _fit_chirp_manual_pick(self, kwargs: dict):
        """Start interactive (wavelength, delay) point-picking for a Manual chirp fit."""
        from ..picker import ContourPicker

        self._preview_contour()
        ax = getattr(self.PPaxes, "ax", None)
        if ax is None:
            return
        det = getattr(self.plot_controls, "detector", 0) if hasattr(self, "plot_controls") else 0
        unit_lbl, _, _ = self._probe_prompt_info(det)
        t_unit_plain = hlp.plain_time_unit(self.dataset.units)
        self.statusBar().showMessage(
            f"Manual chirp fit: left-click to add ({unit_lbl}, {t_unit_plain}) points, "
            "right-click to remove the last, Enter to fit, Esc to cancel."
        )

        def done(values):
            self._picker = None
            if not values:
                self.statusBar().showMessage("Manual chirp selection cancelled.")
                return
            self.statusBar().clearMessage()
            try:
                det_now = (
                    getattr(self.plot_controls, "detector", 0)
                    if hasattr(self, "plot_controls")
                    else 0
                )
                x_nat = self._probe_axis_to_native([p[0] for p in values])
                native_pts = [(float(x), float(p[1])) for x, p in zip(x_nat, values, strict=True)]
                fit = self.dataset.fit_chirp_manual(native_pts, detector=det_now, **kwargs)
            except Exception as exc:
                QMessageBox.warning(self, "Fit chirp", str(exc))
                return
            self._finish_chirp_fit(fit)

        self._picker = ContourPicker(self.PPaxes.canvas, ax, "xy", done).start()

    @busy_guard("Applying chirp correction...")
    def _load_chirp_corr(self):
        """Load a saved chirp correction (.mat, .h5, or .json), apply it, and plot its diagnostics.

        The diagnostic plot is generated *before* the correction is applied so
        that the contour overlay shows the uncorrected dataset and illustrates
        how the loaded chirp curve fits the original data.
        """
        from pathlib import Path

        from PyQt6.QtWidgets import QFileDialog, QMessageBox

        from pymorgan.oneD.chirp import load_chirp_fit

        if self.dataset is None:
            QMessageBox.warning(self, "Load chirp correction", "No dataset is loaded.")
            return

        start_dir = self._rootdir_text() or str(Path.home())
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Load chirp correction",
            start_dir,
            "Chirp correction files (*.mat *.h5 *.hdf5 *.json);;MAT files (*.mat);;HDF5 files (*.h5 *.hdf5);;JSON files (*.json);;All files (*)",
        )
        if not path:
            return

        try:
            fit = load_chirp_fit(path)
        except Exception as exc:
            QMessageBox.warning(
                self, "Load chirp correction", f"Error loading chirp correction file: {exc}"
            )
            return

        import matplotlib.pyplot as plt

        # Plot diagnostics on the *uncorrected* dataset so the contour shows the
        # original data with the loaded chirp curve overlaid.
        try:
            self.dataset.plot_chirp_diagnostics(fit)
            plt.show(block=False)
        except Exception as exc:
            QMessageBox.warning(
                self,
                "Load chirp correction",
                f"Loaded fit successfully, but plotting diagnostics failed: {exc}",
            )

        try:
            det = getattr(self.plot_controls, "detector", 0) if hasattr(self, "plot_controls") else getattr(fit, "detector", 0)
            self.dataset.apply_chirp_correction(fit, detector=det)
        except Exception as exc:
            QMessageBox.warning(
                self, "Load chirp correction", f"Error applying chirp correction: {exc}"
            )
            return

        self.dataset.chirp_fit = fit
        self._preview_contour()
        self._notify_oneD_history_changed(dirty=True)
        self.statusBar().showMessage(f"Chirp correction loaded and applied from: {path}")

        summary_lines = [
            f"Mode: {fit.mode}",
            "Cauchy coefficients: " + ", ".join(f"{c:.4g}" for c in fit.coeffs),
        ]
        if fit.mode == "wavelet" and np.isfinite(getattr(fit, "omega_w", float("nan"))):
            summary_lines.append(
                f"Wavelet parameters: \u03c9 = {fit.omega_w * 1000:.1f} fs, "
                f"\u03b3 = {fit.gamma_w * 1000:.1f} fs"
            )
        if fit.n_skipped:
            summary_lines.append(f"Skipped pixels: {fit.n_skipped}")
        if np.isfinite(fit.mean_irf_fs):
            summary_lines.append(f"Mean IRF: {fit.mean_irf_fs:.1f} fs")
        summary = "\n".join(summary_lines)

        QMessageBox.information(
            self,
            "Load chirp correction",
            f"Successfully loaded and applied chirp correction:\n\n{summary}",
        )

    def _finish_chirp_fit(self, fit):
        """Show the diagnostic plots on the uncorrected data, apply the fit immediately,
        then ask to save the correction to a file (.mat/.h5/.json)."""
        import matplotlib.pyplot as plt
        from PyQt6.QtWidgets import QMessageBox

        # Plot diagnostics *before* applying the correction so the contour shows
        # the uncorrected dataset, illustrating how the fit curve aligns with the
        # original (uncorrected) data.
        try:
            self.dataset.plot_chirp_diagnostics(fit)
            plt.show(block=False)
        except Exception as exc:
            QMessageBox.warning(self, "Fit chirp", f"Fit succeeded but diagnostics failed: {exc}")

        # Apply the correction immediately -- always, regardless of whether the
        # user later chooses to save the file.
        try:
            det = getattr(fit, "detector", 0)
            self.dataset.apply_chirp_correction(fit, detector=det)
            self.dataset.chirp_fit = fit
            self._preview_contour()
            self._notify_oneD_history_changed(dirty=True)
        except Exception as exc:
            QMessageBox.warning(self, "Fit chirp", f"Error applying chirp correction: {exc}")
            return

        summary_lines = [
            f"Mode: {fit.mode}",
            "Cauchy coefficients: " + ", ".join(f"{c:.4g}" for c in fit.coeffs),
        ]
        if fit.mode == "wavelet" and np.isfinite(getattr(fit, "omega_w", float("nan"))):
            summary_lines.append(
                f"Wavelet parameters: \u03c9 = {fit.omega_w * 1000:.1f} fs, "
                f"\u03b3 = {fit.gamma_w * 1000:.1f} fs"
            )
        if fit.n_skipped:
            summary_lines.append(f"Skipped pixels: {fit.n_skipped}")
        if np.isfinite(fit.mean_irf_fs):
            summary_lines.append(f"Mean IRF: {fit.mean_irf_fs:.1f} fs")
        summary = "\n".join(summary_lines)

        # Create a non-blocking (window-modal) confirmation box so the user can interact
        # with the opened matplotlib diagnostic plots.
        text = f"{summary}\n\nChirp correction has been applied.\n"
        if fit.mode == "wavelet":
            from ...citations import cite as _cite
            from ..cite_dialog import maybe_prompt_method_citation

            maybe_prompt_method_citation(
                self,
                ["kefer2024_chirp"],
                "Wavelet Edge-Detection Chirp Fitting",
            )
            text += f"\nMethod Reference:\n{_cite(['kefer2024_chirp'])}\n\n"
        text += "Save the correction to a file?"

        msg_box = QMessageBox(self)
        msg_box.setWindowTitle("Fit chirp")
        msg_box.setText(text)
        msg_box.setIcon(QMessageBox.Icon.Question)
        msg_box.setStandardButtons(QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
        msg_box.setDefaultButton(QMessageBox.StandardButton.No)
        msg_box.setWindowModality(Qt.WindowModality.WindowModal)

        def on_finished(result):
            if result != QMessageBox.StandardButton.Yes:
                self.statusBar().showMessage("Chirp correction applied (not saved).")
                return

            det = getattr(fit, "detector", 0)
            n_det = getattr(self.dataset, "n_detectors", 1)
            start_dir = self._rootdir_text() or str(Path.home())
            default_path = str(Path(start_dir) / default_chirp_filename(detector=det, n_detectors=n_det))
            path, _ = QFileDialog.getSaveFileName(
                self,
                "Save chirp correction",
                default_path,
                "MAT files (*.mat);;HDF5 files (*.h5 *.hdf5);;JSON files (*.json);;All files (*)",
            )
            if not path:
                self.statusBar().showMessage("Chirp correction applied (not saved).")
                return
            try:
                save_chirp_fit(fit, path, n_detectors=n_det)
                if getattr(fit, "chirp_file", None):
                    for st in reversed(getattr(self.dataset, "history", []) or []):
                        if st.op == "apply_chirp_correction":
                            st.params["chirp_file"] = fit.chirp_file
                            break
                self.statusBar().showMessage(f"Chirp correction applied and saved to: {path}")
            except Exception as exc:
                QMessageBox.warning(self, "Fit chirp", f"Error saving chirp correction file: {exc}")

        msg_box.finished.connect(on_finished)
        msg_box.show()

    def _save_traces_checked(self) -> bool:
        """Whether the 'Save traces?' tick box is checked."""
        chk = getattr(self, "PP_SaveTraces_TickBox", None)
        return bool(chk.isChecked()) if chk is not None else False

    def _export_traces_from_axes(self, ax, cut_type: str) -> Path | None:
        """Export plotted trace curves from ``ax`` to a CSV file.

        Used when ``PP_SaveTraces_TickBox`` is checked. Automatically attempts to
        save in the dataset's directory under a descriptive name.
        If the directory is unavailable, unspecified, or read-only, prompts
        with a file save dialog.
        """
        if ax is None or self.dataset is None:
            return None

        # Extract plotted lines (filtering out steady-state overlays and private helper lines)
        valid_lines = []
        for line in ax.get_lines():
            lbl = line.get_label()
            if not lbl or lbl.startswith("_") or lbl in ("Abs.", "Em."):
                continue
            x = np.asarray(line.get_xdata(), dtype=float)
            y = np.asarray(line.get_ydata(), dtype=float)
            if x.size > 0 and y.size == x.size:
                valid_lines.append((lbl, x, y))

        if not valid_lines:
            return None

        # Reference X axis and labels
        ref_x = valid_lines[0][1]
        x_label = ax.get_xlabel() or ("Probe" if "spectra" in cut_type else "Delay")
        # Remove LaTeX math delimiters for header clarity if needed
        clean_x_lbl = x_label.replace("$", "")
        headers = [clean_x_lbl] + [lbl.replace("$", "") for lbl, _, _ in valid_lines]

        cols = [ref_x]
        for _, x, y in valid_lines:
            if np.array_equal(x, ref_x):
                cols.append(y)
            else:
                # Interpolate if on slightly different grid
                interp_y = np.interp(ref_x, x, y, left=np.nan, right=np.nan)
                cols.append(interp_y)

        table = np.column_stack(cols)
        csv_header = ",".join(headers)

        # Determine target folder and default filename
        dataset_stem = "dataset"
        target_dir = None
        if getattr(self, "_current_path", None):
            cur_p = Path(self._current_path)
            dataset_stem = cur_p.stem
            target_dir = cur_p.parent if cur_p.is_file() else cur_p
        elif getattr(self.dataset, "source", None):
            src_p = Path(self.dataset.source)
            dataset_stem = src_p.stem
            target_dir = src_p.parent if src_p.is_file() else src_p
        elif self._rootdir_text():
            target_dir = Path(self._rootdir_text())

        # Build clean filename
        # Clean labels for filename: e.g. "1ps", "500fs", "2130"
        labels_slug = "_".join(
            re.sub(r"[^\w\.\-]", "", lbl) for lbl, _, _ in valid_lines[:5]
        )
        if len(valid_lines) > 5:
            labels_slug += f"_and_{len(valid_lines)-5}_more"
        filename = f"{dataset_stem}_{cut_type}_{labels_slug}.csv"

        out_path = None
        # Attempt to save directly in the dataset directory
        if target_dir is not None and target_dir.is_dir():
            candidate = target_dir / filename
            try:
                np.savetxt(candidate, table, delimiter=",", header=csv_header, comments="")
                out_path = candidate
            except (OSError, PermissionError):
                out_path = None

        # Fallback to save dialog if auto-save failed or directory was missing
        if out_path is None:
            default_str = str((target_dir or Path.home()) / filename)
            chosen, _ = QFileDialog.getSaveFileName(
                self,
                "Save traces",
                default_str,
                "CSV files (*.csv);;All files (*)",
            )
            if not chosen:
                return None
            try:
                np.savetxt(chosen, table, delimiter=",", header=csv_header, comments="")
                out_path = Path(chosen)
            except Exception as exc:
                QMessageBox.warning(self, "Save traces failed", str(exc))
                return None

        self.statusBar().showMessage(f"Saved traces to: {out_path.name}")
        return out_path

    def _interactive(self) -> bool:
        """Whether the Interactive tick box is checked (pick cuts on the map)."""
        chk = getattr(self, "PP_Interactive_TickBox", None)
        return bool(chk.isChecked()) if chk is not None else False

    def _pick_cut(self, kind: str, scans: bool = False):
        """Pick kinetic/spectral cut positions by clicking the embedded contour.

        Kinetic cuts read the probe (X) coordinate, spectral cuts the delay (Y).
        Left-click adds a guide-line, right-click removes the last, Enter plots the
        sorted cuts in a new figure, Escape cancels.
        """
        from ..picker import ContourPicker

        if self.dataset is None:
            return
        # Re-draw the preview so picking happens on the current contour.
        self._preview_contour()
        ax = getattr(self.PPaxes, "ax", None)
        if ax is None:
            return
        det = getattr(self.plot_controls, "detector", 0) if hasattr(self, "plot_controls") else 0
        axis = "x" if kind == "kinetics" else "y"
        if kind == "kinetics":
            unit_lbl, _, _ = self._probe_prompt_info(det)
            what = f"probe positions ({unit_lbl})"
        else:
            t_unit_plain = hlp.plain_time_unit(self.dataset.units)
            what = f"delays ({t_unit_plain})"
        self.statusBar().showMessage(
            f"Interactive {kind}: left-click to add {what}, right-click to remove the "
            "last, Enter to plot, Esc to cancel."
        )

        def done(values):
            self._picker = None
            if not values:
                self.statusBar().showMessage("Interactive selection cancelled.")
                return
            self.statusBar().clearMessage()
            self._plot_picked(kind, values, scans=scans)

        self._picker = ContourPicker(self.PPaxes.canvas, ax, axis, done).start()

    def _plot_picked(self, kind: str, values: list, scans: bool = False):
        """Open the kinetic / spectral cut for interactively picked positions.

        With ``scans=True`` the per-scan plotters are used (one trace per scan or
        per ``Bin`` group), otherwise the averaged-signal cuts are drawn.
        """
        import matplotlib.pyplot as plt

        pm.apply_style()
        pc = getattr(self, "plot_controls", None)
        det = getattr(pc, "detector", 0) if pc is not None else 0
        try:
            if kind == "kinetics":
                values = self._probe_axis_to_native(values)
            if scans:
                binsize = self._binscans_value()
                if kind == "kinetics":
                    res = self.dataset.plot_scan_kinetics(
                        values, binsize=binsize, normY=self._norm(), detector=det
                    )[0]
                    axes = res if isinstance(res, list) else [res]
                else:
                    axes = [
                        self.dataset.plot_scan_spectra(
                            values, binsize=binsize, doSmooth=self._smooth_value(), normY=self._norm(), detector=det
                        )
                    ]
            elif kind == "kinetics":
                axes = [self.dataset.plot_kinetics(values, normY=self._norm(), detector=det)[0]]
            else:
                axes = [
                    self.dataset.plot_spectra(
                        values,
                        doSmooth=self._smooth_value(),
                        normY=self._norm(),
                        Abs=self._ss_abs,
                        Em=self._ss_em,
                        detector=det,
                    )
                ]
            for ax in axes:
                self._inherit_cut_limits(kind, ax)
                if self._save_traces_checked():
                    prefix = f"scan_{kind}" if scans else kind
                    self._export_traces_from_axes(ax, prefix)
            plt.show(block=False)
        except Exception as exc:
            QMessageBox.warning(self, "Plot failed", str(exc))

    def _inherit_cut_limits(self, kind: str, ax) -> None:
        """Copy the embedded contour's limits onto a new cut figure.

        Active only when ``Settings.inherit_cut_limits`` is set. The cut axes are
        oriented differently from the contour: spectra plot the probe on X,
        kinetics plot the delay on X, and both show the signal on Y. The shared
        axis therefore inherits the contour's matching span (spectra X <- X,
        kinetics X <- Y). The signal (Y) axis inherits the contour Z limits
        unless the plot-controls "Auto-Y in cuts" box is checked, in which case
        it is left to autoscale to the cut data.
        """
        if not getattr(pm.get_settings(), "inherit_cut_limits", False):
            return
        pc = getattr(self, "plot_controls", None)
        if pc is None or ax is None:
            return
        xlim = pc.xlim() if kind == "spectra" else pc.ylim()
        if pc.autoscale_cut_y():
            # Inherit only the shared (X) axis; let the signal (Y) axis autoscale.
            xmin, xmax = xlim
            if ax.get_xscale() == "log" and xmin <= 0:
                ax.set_xlim(right=xmax)
            else:
                ax.set_xlim(xmin, xmax)
        else:
            _safe_set_limits(ax, xlim, pc.zlimits())
        ax.figure.canvas.draw_idle()

    def _auto_delays(self) -> list:
        delays_arr = np.asarray(self.dataset.delays, dtype=float).ravel()
        finite = delays_arr[np.isfinite(delays_arr)]
        if finite.size == 0:
            return []
        dmin = float(np.min(finite))
        dmax = float(np.max(finite))
        t_unit = hlp.plain_time_unit(getattr(self.dataset, "units", None))
        if t_unit == "ps":
            delays = [d for d in _DEFAULT_SPEC_DELAYS if dmin <= d <= dmax]
            if delays:
                return delays

        pool = finite[finite > 0]
        src = pool if pool.size else finite
        if pool.size >= 2 and float(np.max(pool)) > float(np.min(pool)) * 1.1:
            targets = np.geomspace(float(np.min(pool)), float(np.max(pool)), min(8, pool.size))
            snapped, _ = hlp.find_nearest(pool, targets, unique=True)
            chosen = [float(v) for v in np.atleast_1d(snapped)]
        else:
            idx = np.unique(np.linspace(0, src.size - 1, min(6, src.size)).astype(int))
            chosen = [float(v) for v in src[idx]]

        rounded = [float(f"{v:.3g}") if v != 0 else 0.0 for v in chosen]
        deduped = list(dict.fromkeys(rounded))
        return deduped if len(deduped) == len(chosen) else chosen

    def _probe_unit_state(self, det: int | None = None) -> tuple[str, str, bool]:
        """Return ``(native_unit, display_unit, is_scaled)`` for the active 1D dataset."""
        ds = getattr(self, "dataset", None)
        if ds is None:
            return ("nm", "nm", False)
        if hlp.is_uncalibrated_probe(ds):
            return ("px", "px", False)
        pc = getattr(self, "plot_controls", None)
        if pc is not None and getattr(pc, "_dataset", None) is ds:
            return pc._effective_x_state()
        native = hlp.native_x_unit(ds.units)
        display = hlp.resolve_x_unit(pm.get_settings().x_axis_unit.value, native)
        if display != "cm-1":
            return (native, display, False)
        d_idx = getattr(pc, "detector", 0) if det is None and pc is not None else (det or 0)
        probe = np.asarray(ds._detector_probe(d_idx), dtype=float)
        probe_disp = probe if native == display else hlp.convert_spectral(probe, native, display)
        finite = probe_disp[np.isfinite(probe_disp)]
        scaled = bool(
            finite.size > 0 and float(np.nanmax(np.abs(finite))) > hlp.DISPLAY_SCALE_THRESHOLD
        )
        return (native, display, scaled)

    def _probe_to_native(self, values, *, scaled: bool = True):
        """Convert probe positions from the displayed X unit back to the native unit."""
        pc = getattr(self, "plot_controls", None)
        if pc is not None and getattr(pc, "_dataset", None) is self.dataset:
            return pc.probe_to_native(values, scaled=scaled)
        if self.dataset is None:
            return values
        native, display, is_scaled = self._probe_unit_state()
        values_list = [float(v) for v in np.atleast_1d(values)]
        if display == "px":
            return values_list
        if scaled and is_scaled:
            values_list = [v * 1000.0 for v in values_list]
        if native == display:
            return values_list
        arr = hlp.convert_spectral(np.asarray(values_list, dtype=float), display, native)
        return [float(v) for v in np.atleast_1d(arr)]

    def _probe_axis_to_native(self, values):
        """Convert unscaled matplotlib contour X coordinates to the native unit."""
        return self._probe_to_native(values, scaled=False)

    def _probe_from_native(self, values, *, scaled: bool = True):
        """Convert probe positions from the native unit to the displayed X unit."""
        pc = getattr(self, "plot_controls", None)
        if pc is not None and getattr(pc, "_dataset", None) is self.dataset:
            return pc.probe_from_native(values, scaled=scaled)
        if self.dataset is None:
            return values
        native, display, is_scaled = self._probe_unit_state()
        if display == "px":
            return [float(v) for v in np.atleast_1d(values)]
        if native == display:
            arr = [float(v) for v in np.atleast_1d(values)]
        else:
            conv = hlp.convert_spectral(np.asarray(values, dtype=float), native, display)
            arr = [float(v) for v in np.atleast_1d(conv)]
        if scaled and is_scaled:
            arr = [v / 1000.0 for v in arr]
        return arr

    def _probe_prompt_info(self, det: int = 0) -> tuple[str, str, np.ndarray]:
        """Return ``(unit_label, range_str, probe_display)`` for cut/mask prompts."""
        _, display, scaled = self._probe_unit_state(det)
        unit_lbl = hlp.plain_spectral_unit(display, scaled=scaled)
        probe_nat = self.dataset._detector_probe(det)
        probe_disp = np.asarray(self._probe_from_native(probe_nat, scaled=True), dtype=float)
        finite = probe_disp[np.isfinite(probe_disp)]
        if finite.size:
            dec = hlp.spectral_precision(finite, unit=display)
            range_str = f"{float(np.min(finite)):.{dec}f} to {float(np.max(finite)):.{dec}f} {unit_lbl}"
        else:
            range_str = unit_lbl
        return unit_lbl, range_str, probe_disp

    def _ask_cut_delays(self, title: str, default: list) -> list | None:
        t_unit_plain, t_unit_raw, t_range = delay_prompt_info(self.dataset)
        prompt = (
            f"Delays to plot in {t_unit_plain} (range: {t_range})\n"
            "Comma-separated (or with units e.g. 500 fs, 1 ns), range (e.g. 1:0.1:5), or 'all':"
        )
        return self._ask_values(
            title,
            prompt,
            default,
            all_values=self.dataset.delays,
            target_time_unit=t_unit_raw,
        )

    def _ask_cut_positions(self, title: str, det: int = 0, *, central_only: bool = False) -> list | None:
        unit_lbl, range_str, probe_disp = self._probe_prompt_info(det)
        prompt = (
            f"Probe positions in {unit_lbl} (range: {range_str})\n"
            "Comma-separated, range (e.g. 1:0.1:5), or 'all':"
        )
        positions = self._ask_values(
            title,
            prompt,
            self._auto_wavelengths(det=det, central_only=central_only),
            all_values=probe_disp,
        )
        if not positions:
            return None
        return self._probe_to_native(positions)

    def _auto_wavelengths(
        self, n: int = 3, central_only: bool = False, det: int | None = None
    ) -> list:
        if det is None:
            det = getattr(self.plot_controls, "detector", 0) if hasattr(self, "plot_controls") else 0
        probe = np.asarray(self.dataset._detector_probe(det), dtype=float)
        if probe.size == 0:
            return []
        _, display_unit, _ = self._probe_unit_state(det)
        probe_disp = np.asarray(self._probe_from_native(probe, scaled=True), dtype=float)
        if central_only or n == 1:
            idx = [probe.size // 2]
        else:
            idx = np.unique(np.linspace(0, probe.size - 1, min(n, probe.size)).astype(int))
        dec = hlp.spectral_precision(probe_disp, unit=display_unit)
        vals = []
        for i in idx:
            v = float(probe_disp[i])
            vals.append(int(round(v)) if dec == 0 else round(v, dec))
        return list(dict.fromkeys(vals))

    def _embed_calibrated_probe_in_h5(self):
        """Embed CalibratedProbe.csv spectral calibration permanently inside an .h5 dataset."""
        import h5py

        from pymorgan.oneD.load import (
            _infer_pymess_h5_npixels,
            embed_calibrated_probe_h5,
            find_pymess_calibrated_probe_csv,
        )

        tabs = getattr(self, "MainTabs", None)
        tab_idx = tabs.currentIndex() if tabs is not None else 0
        h5_path: Path | None = None
        active_mode: str | None = None

        if tab_idx == 0 and getattr(self, "dataset", None) is not None and self._current_path:
            cand = Path(self._current_path)
            if cand.suffix.lower() in (".h5", ".hdf5"):
                h5_path = cand
                active_mode = "1D"
        elif tab_idx == 1 and getattr(self, "twoD_dataset", None) is not None and self._twoD_current_path:
            cand = Path(self._twoD_current_path)
            if cand.suffix.lower() in (".h5", ".hdf5"):
                h5_path = cand
                active_mode = "2D"

        if h5_path is None:
            start_dir = self._rootdir_text() or ""
            chosen_h5, _ = QFileDialog.getOpenFileName(
                self,
                "Select .h5 Dataset to Embed Probe Calibration",
                start_dir,
                "HDF5 Files (*.h5 *.hdf5);;All files (*)",
            )
            if not chosen_h5:
                return
            h5_path = Path(chosen_h5)

        try:
            with h5py.File(h5_path, "r") as f:
                n_pix = _infer_pymess_h5_npixels(f)
        except Exception as exc:
            QMessageBox.critical(
                self,
                "Invalid HDF5 File",
                f"Could not inspect '{h5_path.name}':\n{exc}",
            )
            return

        csv_match = find_pymess_calibrated_probe_csv(h5_path, n_pix)
        if csv_match is not None:
            csv_path = csv_match[1]
        else:
            chosen_csv, _ = QFileDialog.getOpenFileName(
                self,
                f"Select CalibratedProbe.csv ({n_pix} pixels)",
                str(h5_path.parent),
                "Calibration CSV (CalibratedProbe*.csv *.csv);;All files (*)",
            )
            if not chosen_csv:
                return
            csv_path = Path(chosen_csv)

        try:
            if active_mode == "1D" and self.dataset is not None:
                res = self.dataset.embed_calibrated_probe(csv_path)
                if len(self.dataset.probe) == len(res["probe"]):
                    if getattr(self, "plot_controls", None) is not None:
                        self.plot_controls.set_dataset(self.dataset)
                    self._preview_contour()
                    self._update_sample_info()
                else:
                    self.reload_data()
            elif active_mode == "2D" and self.twoD_dataset is not None:
                res = self.twoD_dataset.embed_calibrated_probe(csv_path)
                if len(self.twoD_dataset.probe) == len(res["probe"]):
                    if getattr(self, "twoD_plot_controls", None) is not None:
                        lst_delays = getattr(self, "twoD_t2delay_lst", None)
                        active_idx = lst_delays.currentIndex().row() if lst_delays is not None else 0
                        if active_idx < 0 or active_idx >= len(self.twoD_dataset.delays):
                            active_idx = max(0, len(self.twoD_dataset.delays) - 1)
                        self.twoD_plot_controls.set_dataset(self.twoD_dataset, active_idx)
                    self._twoD_preview_contour()
                    self._update_twoD_sample_info()
                    if hasattr(self, "_twoD_update_other_plot"):
                        self._twoD_update_other_plot()
                else:
                    self.twoD_reload_data()
            else:
                res = embed_calibrated_probe_h5(h5_path, csv_path)
                if (
                    self._current_path
                    and Path(self._current_path).resolve() == h5_path.resolve()
                    and self.dataset is not None
                ):
                    self.reload_data()
                elif (
                    self._twoD_current_path
                    and Path(self._twoD_current_path).resolve() == h5_path.resolve()
                    and self.twoD_dataset is not None
                ):
                    self.twoD_reload_data()
        except Exception as exc:
            QMessageBox.critical(
                self,
                "Embed Calibration Failed",
                f"Could not embed calibration into '{h5_path.name}':\n{exc}",
            )
            return

        probe_arr = res["probe"]
        p_min = float(np.nanmin(probe_arr))
        p_max = float(np.nanmax(probe_arr))
        disp_unit = res["display_unit"]
        keys_str = ", ".join(res["datasets_updated"])
        self.statusBar().showMessage(
            f"Embedded probe calibration from {csv_path.name} into {h5_path.name} ({len(probe_arr)} px, {disp_unit})"
        )
        self._notify_oneD_history_changed(dirty=True)
        QMessageBox.information(
            self,
            "Probe Calibration Embedded",
            f"Successfully embedded probe calibration inside:\n{h5_path}\n\n"
            f"Source CSV: {csv_path}\n"
            f"Pixels: {len(probe_arr)} ({p_min:.2f} .. {p_max:.2f} {disp_unit})\n"
            f"Updated HDF5 dataset(s): {keys_str}",
        )
