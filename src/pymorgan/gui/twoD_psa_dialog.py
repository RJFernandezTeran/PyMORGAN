"""Interactive Pump Slice Amplitude (PSA) dialog for PyMORGAN 2D tab."""

from __future__ import annotations

import os

os.environ.setdefault("QT_API", "pyqt6")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qtagg import NavigationToolbar2QT as NavigationToolbar
from matplotlib.gridspec import GridSpec
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

import pymorgan as pm

from ..citations import REFERENCES
from ..twoD.analyse import (
    PSAResult,
    _coerce_spectrum_xy,
    compute_peak_metrics,
    pump_slice_amplitude,
)
from ..twoD.analyse import (
    diagonal as extract_diagonal,
)
from ..twoD.plot import plot_psa
from .cite_dialog import copy_citations_to_clipboard, maybe_prompt_method_citation
from .theme import is_dark_palette, style_figure


def _parse_regions_text(text: str) -> list[tuple[float, float]] | None:
    """Parse comma-separated ``lo-hi`` intervals (e.g. ``'1590-1603, 1707-1720'``)."""
    raw = text.strip()
    if not raw:
        return None
    regions: list[tuple[float, float]] = []
    for chunk in raw.split(","):
        part = chunk.strip()
        if not part:
            continue
        for sep in ("–", "—", ":", "..", "-"):
            if sep in part:
                # Handle leading minus signs carefully by splitting on sep after char 0
                if sep == "-":
                    idx = part.find("-", 1)
                    if idx > 0:
                        lo, hi = float(part[:idx].strip()), float(part[idx + 1 :].strip())
                        regions.append((min(lo, hi), max(lo, hi)))
                        break
                else:
                    a, b = part.split(sep, 1)
                    lo, hi = float(a.strip()), float(b.strip())
                    regions.append((min(lo, hi), max(lo, hi)))
                    break
        else:
            raise ValueError(f"Could not parse baseline interval {part!r}; use 'lo-hi'.")
    return regions or None


class TwoDPSADialog(QDialog):
    """Interactive dialog for Pump Slice Amplitude (PSA) analysis (Baiz 2021)."""

    def __init__(
        self,
        parent,
        dataset,
        *,
        active_delay_idx: int = 0,
        ftir_overlay=None,
        initial_psa_kwargs: dict | None = None,
    ):
        super().__init__(parent)
        self.dataset = dataset
        self._ftir_overlay = ftir_overlay
        self._ftir_label: str = "FTIR"
        self._last_result: PSAResult | None = None
        self._prompted = False

        delays = np.asarray(dataset.delays, dtype=float)
        self._initial_delay_idx = int(np.clip(active_delay_idx, 0, max(delays.size - 1, 0)))

        units = dataset.units if isinstance(getattr(dataset, "units", None), dict) else {}
        self._t_unit = str(units.get("unitsT", "ps"))
        self._native_unit = str(units.get("unitsL", "cm-1"))

        self.setWindowTitle("Pump Slice Amplitude (PSA) — PyMORGAN")
        screen = QApplication.primaryScreen()
        avail = screen.availableGeometry() if screen else None
        w = min(1240, avail.width() - 40) if avail else 1240
        h = min(825, avail.height() - 50) if avail else 825
        self.resize(max(980, w), max(680, h))

        self._init_ui()
        if initial_psa_kwargs:
            self._apply_initial_kwargs(initial_psa_kwargs)
        self._recompute_and_plot()

    # ------------------------------------------------------------------ #
    #                             UI setup                               #
    # ------------------------------------------------------------------ #

    def _init_ui(self) -> None:
        dark = is_dark_palette()
        root = QHBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(10)

        pump = np.asarray(self.dataset.pump, dtype=float)
        probe = np.asarray(self.dataset.probe, dtype=float)
        if probe.ndim > 1:
            probe = probe[:, 0]
        p_min, p_max = float(np.nanmin(pump)), float(np.nanmax(pump))
        pr_min, pr_max = float(np.nanmin(probe)), float(np.nanmax(probe))
        p_span = max(p_max - p_min, 1.0)

        # ---------------- Left control pane ----------------
        ctrl_scroll = QScrollArea()
        ctrl_scroll.setWidgetResizable(True)
        ctrl_scroll.setFrameShape(QFrame.Shape.NoFrame)
        ctrl_scroll.setFixedWidth(365)
        ctrl_container = QWidget()
        ctrl = QVBoxLayout(ctrl_container)
        ctrl.setContentsMargins(2, 2, 4, 2)
        ctrl.setSpacing(5)

        # 1. Delay & Mode
        g_delay = QGroupBox("Delay && Mode")
        l_delay = QVBoxLayout(g_delay)
        l_delay.setContentsMargins(8, 6, 8, 6)
        l_delay.setSpacing(3)
        row_mode = QHBoxLayout()
        self.rb_single = QRadioButton("Single t\u2082")
        self.rb_multi = QRadioButton("Multi-t\u2082 overlay")
        self.rb_single.setChecked(True)
        row_mode.addWidget(self.rb_single)
        row_mode.addWidget(self.rb_multi)
        l_delay.addLayout(row_mode)

        f_delay = QFormLayout()
        self.cb_t2 = QComboBox()
        for idx, t2_val in enumerate(self.dataset.delays):
            self.cb_t2.addItem(f"{idx + 1}: {float(t2_val):.3g} {self._t_unit}")
        self.cb_t2.setCurrentIndex(self._initial_delay_idx)
        f_delay.addRow("Active t\u2082:", self.cb_t2)
        l_delay.addLayout(f_delay)
        ctrl.addWidget(g_delay)

        # 2. Probe (w3) sampling window
        g_win = QGroupBox("Probe (\u03c9\u2083) Sampling Window")
        l_win = QVBoxLayout(g_win)
        l_win.setContentsMargins(8, 6, 8, 6)
        l_win.setSpacing(3)
        self.bg_win = QButtonGroup(self)
        self.rb_win_full = QRadioButton("Full \u03c9\u2083 range (Baiz 2021 default)")
        self.rb_win_fixed = QRadioButton(f"Fixed \u03c9\u2083 range ({self._native_unit})")
        self.rb_win_diag = QRadioButton("Diagonal band (\u03c9\u2081 \u2212 \u0394\u208b \u2026 \u03c9\u2081 + \u0394\u208a)")
        for b in (self.rb_win_full, self.rb_win_fixed, self.rb_win_diag):
            self.bg_win.addButton(b)
        self.rb_win_full.setChecked(True)
        l_win.addWidget(self.rb_win_full)

        l_win.addWidget(self.rb_win_fixed)
        row_fix = QHBoxLayout()
        row_fix.setContentsMargins(20, 0, 0, 0)
        self.sp_w3_min = QDoubleSpinBox()
        self.sp_w3_min.setRange(pr_min - 500.0, pr_max + 500.0)
        self.sp_w3_min.setDecimals(1)
        self.sp_w3_min.setValue(pr_min)
        self.sp_w3_max = QDoubleSpinBox()
        self.sp_w3_max.setRange(pr_min - 500.0, pr_max + 500.0)
        self.sp_w3_max.setDecimals(1)
        self.sp_w3_max.setValue(pr_max)
        row_fix.addWidget(QLabel("Min:"))
        row_fix.addWidget(self.sp_w3_min)
        row_fix.addWidget(QLabel("Max:"))
        row_fix.addWidget(self.sp_w3_max)
        l_win.addLayout(row_fix)

        l_win.addWidget(self.rb_win_diag)
        row_diag = QHBoxLayout()
        row_diag.setContentsMargins(20, 0, 0, 0)
        default_bw = round(min(40.0, 0.25 * p_span), 1)
        self.sp_diag_below = QDoubleSpinBox()
        self.sp_diag_below.setRange(0.0, max(500.0, p_span))
        self.sp_diag_below.setDecimals(1)
        self.sp_diag_below.setValue(default_bw)
        self.sp_diag_below.setSuffix(f" {self._native_unit}")
        self.sp_diag_above = QDoubleSpinBox()
        self.sp_diag_above.setRange(0.0, max(500.0, p_span))
        self.sp_diag_above.setDecimals(1)
        self.sp_diag_above.setValue(round(default_bw * 0.6, 1))
        self.sp_diag_above.setSuffix(f" {self._native_unit}")
        row_diag.addWidget(QLabel("\u0394\u208b:"))
        row_diag.addWidget(self.sp_diag_below)
        row_diag.addWidget(QLabel("\u0394\u208a:"))
        row_diag.addWidget(self.sp_diag_above)
        l_win.addLayout(row_diag)
        ctrl.addWidget(g_win)

        # 3. Baseline subtraction
        g_base = QGroupBox("Baseline Subtraction")
        l_base = QVBoxLayout(g_base)
        l_base.setContentsMargins(8, 6, 8, 6)
        l_base.setSpacing(3)
        f_base = QFormLayout()
        self.cb_base = QComboBox()
        self.cb_base.addItems(
            ["Linear (1st order)", "Constant", "Quadratic (2nd order)", "None"]
        )
        f_base.addRow("Model:", self.cb_base)
        self.sp_edge = QSpinBox()
        self.sp_edge.setRange(2, 40)
        self.sp_edge.setValue(10)
        self.sp_edge.setSuffix(" % per edge")
        f_base.addRow("Edge region:", self.sp_edge)
        l_base.addLayout(f_base)

        row_cust = QHBoxLayout()
        self.chk_custom_regions = QCheckBox("Custom:")
        self.le_regions = QLineEdit()
        self.le_regions.setPlaceholderText(
            f"{p_min:.0f}-{p_min + 0.1 * p_span:.0f}, {p_max - 0.1 * p_span:.0f}-{p_max:.0f}"
        )
        self.le_regions.setEnabled(False)
        row_cust.addWidget(self.chk_custom_regions)
        row_cust.addWidget(self.le_regions, stretch=1)
        l_base.addLayout(row_cust)

        self.chk_show_raw = QCheckBox("Show raw PSA (dotted)")
        self.chk_show_raw.setChecked(True)
        self.chk_shade_base = QCheckBox("Shade baseline regions")
        self.chk_shade_base.setChecked(True)
        l_base.addWidget(self.chk_show_raw)
        l_base.addWidget(self.chk_shade_base)
        ctrl.addWidget(g_base)

        # 4. Overlays & Analysis
        g_ov = QGroupBox("Overlays && Analysis")
        l_ov = QVBoxLayout(g_ov)
        l_ov.setContentsMargins(8, 6, 8, 6)
        l_ov.setSpacing(3)

        row_d = QHBoxLayout()
        self.chk_diag = QCheckBox("Diagonal slice (magenta)")
        self.chk_diag.setChecked(True)
        self.sp_diag_offset = QDoubleSpinBox()
        self.sp_diag_offset.setRange(-2.0, 2.0)
        self.sp_diag_offset.setSingleStep(0.05)
        self.sp_diag_offset.setValue(0.0)
        self.sp_diag_offset.setPrefix("offset ")
        row_d.addWidget(self.chk_diag)
        row_d.addWidget(self.sp_diag_offset)
        l_ov.addLayout(row_d)

        row_ft = QHBoxLayout()
        self.chk_ftir = QCheckBox("FTIR overlay (grey)")
        self.chk_ftir.setChecked(self._ftir_overlay is not None)
        self.btn_load_ftir = QPushButton("Load FTIR\u2026")
        self.btn_load_ftir.setFixedWidth(88)
        row_ft.addWidget(self.chk_ftir)
        row_ft.addStretch()
        row_ft.addWidget(self.btn_load_ftir)
        l_ov.addLayout(row_ft)

        f_ov = QFormLayout()
        self.sp_ftir_shift = QDoubleSpinBox()
        self.sp_ftir_shift.setRange(-500.0, 500.0)
        self.sp_ftir_shift.setDecimals(1)
        self.sp_ftir_shift.setSingleStep(0.5)
        self.sp_ftir_shift.setValue(0.0)
        self.sp_ftir_shift.setSuffix(f" {self._native_unit}")
        f_ov.addRow("FTIR shift \u0394\u03c9:", self.sp_ftir_shift)

        self.sp_ratio_thr = QSpinBox()
        self.sp_ratio_thr.setRange(1, 50)
        self.sp_ratio_thr.setValue(10)
        self.sp_ratio_thr.setSuffix(" % of max")
        f_ov.addRow("Ratio threshold:", self.sp_ratio_thr)
        l_ov.addLayout(f_ov)

        self.chk_norm = QCheckBox("Normalise spectra")
        self.chk_norm.setChecked(True)
        self.chk_mu_ratio = QCheckBox("Show |\u03bc\u2080\u2081|\u00b2 ratio panel (PSA / FTIR)")
        self.chk_mu_ratio.setChecked(False)
        l_ov.addWidget(self.chk_norm)
        l_ov.addWidget(self.chk_mu_ratio)
        ctrl.addWidget(g_ov)

        # 5. Actions
        g_act = QGroupBox("Actions")
        l_act = QGridLayout(g_act)
        l_act.setContentsMargins(8, 6, 8, 6)
        l_act.setSpacing(5)
        self.btn_push_top = QPushButton("Show on 2D Top Spectrum")
        self.btn_push_top.setStyleSheet(
            "QPushButton { background-color: #2563eb; color: white; font-weight: bold; "
            "padding: 6px; border-radius: 4px; }"
        )
        self.btn_save_csv = QPushButton("Save CSV\u2026")
        self.btn_save_pdat = QPushButton("Export Multi-t\u2082 PDAT\u2026")
        self.btn_pop_out = QPushButton("Pop Out Plot")
        l_act.addWidget(self.btn_push_top, 0, 0, 1, 2)
        l_act.addWidget(self.btn_save_csv, 1, 0)
        l_act.addWidget(self.btn_save_pdat, 1, 1)
        l_act.addWidget(self.btn_pop_out, 2, 0, 1, 2)
        ctrl.addWidget(g_act)

        ctrl.addStretch()
        ctrl_scroll.setWidget(ctrl_container)
        root.addWidget(ctrl_scroll)

        # ---------------- Right plot + metrics + citation ----------------
        right = QVBoxLayout()
        right.setSpacing(6)

        plot_frame = QFrame()
        plot_frame.setFrameShape(QFrame.Shape.StyledPanel)
        if dark:
            plot_frame.setStyleSheet(
                "QFrame { background-color: #2b2b2b; border: 1px solid #4b5563; border-radius: 4px; }"
            )
        else:
            plot_frame.setStyleSheet(
                "QFrame { background-color: white; border: 1px solid #d1d5db; border-radius: 4px; }"
            )
        pf_layout = QVBoxLayout(plot_frame)
        pf_layout.setContentsMargins(4, 4, 4, 4)
        pf_layout.setSpacing(2)

        self.fig = plt.figure(figsize=(8.0, 4.9))
        self.canvas = FigureCanvas(self.fig)
        self.canvas.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.toolbar = NavigationToolbar(self.canvas, self)
        pf_layout.addWidget(self.toolbar)
        pf_layout.addWidget(self.canvas, stretch=1)
        right.addWidget(plot_frame, stretch=1)

        # Live Peak Metrics table
        self.g_metrics = QGroupBox(f"Peak Metrics ({p_min:.0f}\u2013{p_max:.0f} {self._native_unit})")
        lm = QVBoxLayout(self.g_metrics)
        lm.setContentsMargins(6, 4, 6, 6)
        self.tbl_metrics = QTableWidget(3, 4)
        self.tbl_metrics.setHorizontalHeaderLabels(
            [
                "Spectrum",
                f"COM ({self._native_unit})",
                f"Peak Max ({self._native_unit})",
                f"FWHM ({self._native_unit})",
            ]
        )
        self.tbl_metrics.verticalHeader().setVisible(False)
        self.tbl_metrics.setAlternatingRowColors(True)
        self.tbl_metrics.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.tbl_metrics.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.tbl_metrics.setFixedHeight(112)
        lm.addWidget(self.tbl_metrics)
        right.addWidget(self.g_metrics)

        # Persistent Citation Banner
        cite_box = QFrame()
        if dark:
            cite_box.setStyleSheet(
                "QFrame { background-color: #1e293b; border: 1px solid #334155; border-radius: 4px; }"
            )
            cite_fg = "#dbeafe"
            btn_ss = (
                "QPushButton { background-color: #0f172a; border: 1px solid #475569; "
                "color: #93c5fd; padding: 4px 10px; border-radius: 3px; font-size: 8.5pt; }"
            )
        else:
            cite_box.setStyleSheet(
                "QFrame { background-color: #eff6ff; border: 1px solid #bfdbfe; border-radius: 4px; }"
            )
            cite_fg = "#1e3a8a"
            btn_ss = (
                "QPushButton { background-color: white; border: 1px solid #93c5fd; "
                "color: #1e40af; padding: 4px 10px; border-radius: 3px; font-size: 8.5pt; }"
            )
        cb_layout = QHBoxLayout(cite_box)
        cb_layout.setContentsMargins(10, 6, 10, 6)
        cb_layout.setSpacing(8)
        self.lbl_cite = QLabel()
        self.lbl_cite.setWordWrap(True)
        self.lbl_cite.setOpenExternalLinks(True)
        self.lbl_cite.setStyleSheet(
            f"border: none; background: transparent; font-size: 8.5pt; color: {cite_fg};"
        )
        cb_layout.addWidget(self.lbl_cite, stretch=1)

        self.btn_copy_cite = QPushButton("Copy Citation")
        self.btn_copy_bib = QPushButton("Copy BibTeX")
        for b in (self.btn_copy_cite, self.btn_copy_bib):
            b.setStyleSheet(btn_ss)
        cb_layout.addWidget(self.btn_copy_cite)
        cb_layout.addWidget(self.btn_copy_bib)
        right.addWidget(cite_box)

        root.addLayout(right, stretch=1)

        # Wire signals
        self._sync_control_states()
        for w in (
            self.rb_single,
            self.rb_multi,
            self.rb_win_full,
            self.rb_win_fixed,
            self.rb_win_diag,
            self.chk_custom_regions,
            self.chk_show_raw,
            self.chk_shade_base,
            self.chk_diag,
            self.chk_ftir,
            self.chk_norm,
            self.chk_mu_ratio,
        ):
            w.toggled.connect(self._on_control_changed)
        self.cb_t2.currentIndexChanged.connect(self._on_control_changed)
        self.cb_base.currentIndexChanged.connect(self._on_control_changed)
        for sp in (
            self.sp_w3_min,
            self.sp_w3_max,
            self.sp_diag_below,
            self.sp_diag_above,
            self.sp_edge,
            self.sp_diag_offset,
            self.sp_ftir_shift,
            self.sp_ratio_thr,
        ):
            sp.valueChanged.connect(self._on_control_changed)
        self.le_regions.editingFinished.connect(self._on_control_changed)

        self.btn_load_ftir.clicked.connect(self._load_ftir)
        self.btn_push_top.clicked.connect(self._push_to_main_top_spectrum)
        self.btn_save_csv.clicked.connect(self._save_csv)
        self.btn_save_pdat.clicked.connect(self._export_multi_pdat)
        self.btn_pop_out.clicked.connect(self._pop_out_plot)
        self.btn_copy_cite.clicked.connect(
            lambda: copy_citations_to_clipboard(self._active_citation_keys(), as_bibtex=False)
        )
        self.btn_copy_bib.clicked.connect(
            lambda: copy_citations_to_clipboard(self._active_citation_keys(), as_bibtex=True)
        )

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if not self._prompted:
            self._prompted = True
            QTimer.singleShot(
                0,
                lambda: maybe_prompt_method_citation(
                    self, ["valentine2021_psa"], "Pump Slice Amplitude (PSA)"
                ),
            )

    # ------------------------------------------------------------------ #
    #                         Control helpers                            #
    # ------------------------------------------------------------------ #

    def _active_citation_keys(self) -> tuple[str, ...]:
        if self.chk_mu_ratio.isChecked() and self.chk_ftir.isChecked() and self._ftir_overlay is not None:
            return ("valentine2021_psa", "grechko2012_tds")
        return ("valentine2021_psa",)

    def _update_citation_banner(self) -> None:
        val_ref = REFERENCES["valentine2021_psa"]
        txt = (
            f"<b>Please cite:</b> {val_ref.format_authors_acs()} "
            f"<i>{val_ref.journal}</i> <b>{val_ref.year}</b>, "
            f"<i>{val_ref.volume}</i>({val_ref.issue}), {val_ref.pages} \u00b7 "
            f"<a href='{val_ref.doi_url}'>DOI: {val_ref.doi}</a>"
        )
        if "grechko2012_tds" in self._active_citation_keys():
            gr_ref = REFERENCES["grechko2012_tds"]
            txt += (
                f"<br/><b>|\u03bc\u2080\u2081|\u00b2 ratio:</b> {gr_ref.format_authors_acs()} "
                f"<i>{gr_ref.journal}</i> <b>{gr_ref.year}</b>, "
                f"<i>{gr_ref.volume}</i>({gr_ref.issue}), {gr_ref.pages} \u00b7 "
                f"<a href='{gr_ref.doi_url}'>DOI: {gr_ref.doi}</a>"
            )
        self.lbl_cite.setText(txt)

    def _sync_control_states(self) -> None:
        is_single = self.rb_single.isChecked()
        self.cb_t2.setEnabled(is_single)
        self.sp_w3_min.setEnabled(self.rb_win_fixed.isChecked())
        self.sp_w3_max.setEnabled(self.rb_win_fixed.isChecked())
        self.sp_diag_below.setEnabled(self.rb_win_diag.isChecked())
        self.sp_diag_above.setEnabled(self.rb_win_diag.isChecked())
        self.le_regions.setEnabled(self.chk_custom_regions.isChecked())
        self.sp_edge.setEnabled(
            not self.chk_custom_regions.isChecked() and self.cb_base.currentText() != "None"
        )
        self.sp_diag_offset.setEnabled(self.chk_diag.isChecked() and is_single)
        self.sp_ftir_shift.setEnabled(self.chk_ftir.isChecked() and is_single)
        self.chk_mu_ratio.setEnabled(
            is_single and self.chk_ftir.isChecked() and self._ftir_overlay is not None
        )
        self.sp_ratio_thr.setEnabled(self.chk_mu_ratio.isChecked() and self.chk_mu_ratio.isEnabled())

    def current_psa_kwargs(self) -> dict:
        """Return PSA computation kwargs reflecting current dialog controls."""
        base_map = {
            "Linear (1st order)": "linear",
            "Constant": "constant",
            "Quadratic (2nd order)": "quadratic",
            "None": "none",
        }
        baseline = base_map.get(self.cb_base.currentText(), "linear")
        probe_range = None
        if self.rb_win_fixed.isChecked():
            probe_range = (float(self.sp_w3_min.value()), float(self.sp_w3_max.value()))
        diag_window = None
        if self.rb_win_diag.isChecked():
            diag_window = (
                float(self.sp_diag_below.value()),
                float(self.sp_diag_above.value()),
            )
        baseline_regions = None
        if self.chk_custom_regions.isChecked() and self.le_regions.text().strip():
            baseline_regions = _parse_regions_text(self.le_regions.text())
        return {
            "probe_range": probe_range,
            "diag_window": diag_window,
            "baseline": baseline,
            "baseline_regions": baseline_regions,
            "edge_fraction": float(self.sp_edge.value()) / 100.0,
            "notify_citation": False,
        }

    def _apply_initial_kwargs(self, kw: dict) -> None:
        if kw.get("probe_range") is not None:
            lo, hi = kw["probe_range"]
            self.rb_win_fixed.setChecked(True)
            self.sp_w3_min.setValue(float(lo))
            self.sp_w3_max.setValue(float(hi))
        elif kw.get("diag_window") is not None:
            dw = kw["diag_window"]
            self.rb_win_diag.setChecked(True)
            if np.isscalar(dw):
                self.sp_diag_below.setValue(float(dw))
                self.sp_diag_above.setValue(float(dw))
            else:
                self.sp_diag_below.setValue(float(dw[0]))
                self.sp_diag_above.setValue(float(dw[1]))
        base = str(kw.get("baseline", "linear")).lower()
        rev = {
            "linear": "Linear (1st order)",
            "constant": "Constant",
            "quadratic": "Quadratic (2nd order)",
            "none": "None",
        }
        if base in rev:
            self.cb_base.setCurrentText(rev[base])
        if kw.get("edge_fraction") is not None:
            self.sp_edge.setValue(int(round(float(kw["edge_fraction"]) * 100)))
        if kw.get("baseline_regions"):
            self.chk_custom_regions.setChecked(True)
            self.le_regions.setText(
                ", ".join(f"{a:.4g}-{b:.4g}" for a, b in kw["baseline_regions"])
            )
        self._sync_control_states()

    def _on_control_changed(self, *_args) -> None:
        self._sync_control_states()
        self._recompute_and_plot()

    # ------------------------------------------------------------------ #
    #                         Core computation                           #
    # ------------------------------------------------------------------ #

    def _compute_result(self, *, force_multi: bool = False) -> PSAResult:
        kw = self.current_psa_kwargs()
        if force_multi or self.rb_multi.isChecked():
            return pump_slice_amplitude(self.dataset, t2=None, **kw)
        idx = max(0, self.cb_t2.currentIndex())
        t2_val = float(self.dataset.delays[idx])
        return pump_slice_amplitude(self.dataset, t2=t2_val, **kw)

    def _diagonal_overlay(self, t2_val: float):
        freq, sig = extract_diagonal(self.dataset, t2=t2_val)
        return (freq, np.asarray(sig, dtype=float) * (-1.0 if np.nanmin(sig) < -np.nanmax(sig) else 1.0))

    def _populate_metrics_table(self, res: PSAResult, diag_xy, ftir_xy) -> None:
        rows: list[tuple[str, object]] = []
        y_psa = res._slice_1d(0)
        rows.append(("PSA (baseline-sub.)", compute_peak_metrics(res.pump, y_psa)))
        if diag_xy is not None:
            dx, dy = diag_xy
            rows.append(("Diagonal slice", compute_peak_metrics(dx, dy)))
        if ftir_xy is not None:
            fx, fy, _ = _coerce_spectrum_xy(ftir_xy)
            shift = float(self.sp_ftir_shift.value())
            rows.append(("FTIR", compute_peak_metrics(fx + shift, fy)))

        self.tbl_metrics.setRowCount(len(rows))
        for r, (label, m) in enumerate(rows):
            self.tbl_metrics.setItem(r, 0, QTableWidgetItem(label))
            for c, val in enumerate((m.com, m.peak_max_interp, m.fwhm), start=1):
                txt = f"{val:.1f}" if np.isfinite(val) else "—"
                it = QTableWidgetItem(txt)
                it.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self.tbl_metrics.setItem(r, c, it)

    def _draw_into_figure(self, fig) -> PSAResult:
        res = self._compute_result()
        self._last_result = res
        is_single = not res.is_multi_t2
        diag_xy = None
        ftir_xy = None
        if is_single:
            t2_val = float(res.delays[0])
            if self.chk_diag.isChecked():
                diag_xy = self._diagonal_overlay(t2_val)
            if self.chk_ftir.isChecked() and self._ftir_overlay is not None:
                ftir_xy = self._ftir_overlay

        show_ratio = bool(is_single and self.chk_mu_ratio.isChecked() and ftir_xy is not None)
        fig.clear()
        if show_ratio:
            gs = GridSpec(2, 1, height_ratios=[2.1, 1.0], hspace=0.14)
            ax = fig.add_subplot(gs[0])
            ax_r = fig.add_subplot(gs[1], sharex=ax)
        else:
            ax = fig.add_subplot(111)
            ax_r = None

        plot_psa(
            res,
            data=self.dataset,
            diagonal=diag_xy,
            ftir=ftir_xy,
            show_raw=self.chk_show_raw.isChecked(),
            show_baseline_regions=self.chk_shade_base.isChecked(),
            ftir_shift=float(self.sp_ftir_shift.value()),
            diag_offset=float(self.sp_diag_offset.value()),
            normalize=self.chk_norm.isChecked(),
            show_dipole_ratio=show_ratio,
            ftir_threshold=float(self.sp_ratio_thr.value()) / 100.0,
            ax=ax,
            ax_ratio=ax_r,
        )
        fig.subplots_adjust(
            left=0.10,
            right=0.97,
            top=0.90,
            bottom=0.11 if show_ratio else 0.13,
        )
        self._populate_metrics_table(res, diag_xy, ftir_xy)
        self._update_citation_banner()
        return res

    def _recompute_and_plot(self) -> None:
        try:
            self._draw_into_figure(self.fig)
            if is_dark_palette():
                style_figure(self.fig, dark=True)
            self.canvas.draw_idle()
        except ValueError as exc:
            self.lbl_cite.setText(f"<span style='color:#dc2626;'>Input error: {exc}</span>")
        except Exception as exc:
            QMessageBox.warning(self, "PSA Error", str(exc))

    # ------------------------------------------------------------------ #
    #                             Actions                                #
    # ------------------------------------------------------------------ #

    def _load_ftir(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select FTIR / Reference Spectrum",
            "",
            "Spectra (*.csv *.dat *.txt *.dpt *.pdat);;All files (*)",
        )
        if not path:
            return
        try:
            if path.lower().endswith(".pdat"):
                ds = pm.load_1D(path)
                self._ftir_overlay = (ds.probe, ds.Z.mean(axis=0))
            else:
                spec = pm.load_spectrum(path)
                self._ftir_overlay = spec
            self.chk_ftir.setChecked(True)
            self._sync_control_states()
            self._recompute_and_plot()
        except Exception as exc:
            QMessageBox.warning(self, "Load FTIR failed", str(exc))

    def _push_to_main_top_spectrum(self) -> None:
        try:
            kw = self.current_psa_kwargs()
        except ValueError as exc:
            QMessageBox.warning(self, "Invalid settings", str(exc))
            return
        parent = self.parent()
        if parent is not None and hasattr(parent, "_apply_twoD_psa_top_spectrum"):
            parent._apply_twoD_psa_top_spectrum(kw)

    def _save_csv(self) -> None:
        if self._last_result is None:
            return
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Save PSA CSV",
            "psa_spectrum.csv",
            "CSV Files (*.csv);;All files (*)",
        )
        if not path:
            return
        try:
            self._last_result.save_csv(path, include_citation=True)
        except Exception as exc:
            QMessageBox.warning(self, "Save CSV failed", str(exc))

    def _export_multi_pdat(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Export Multi-t\u2082 PSA (.pdat)",
            "psa_multi_t2.pdat",
            "PDAT Files (*.pdat);;All files (*)",
        )
        if not path:
            return
        try:
            res_all = self._compute_result(force_multi=True)
            ds1d = res_all.to_1d_dataset()
            ds1d.to_pdat(path)
        except Exception as exc:
            QMessageBox.warning(self, "Export PDAT failed", str(exc))

    def _pop_out_plot(self) -> None:
        try:
            pm.apply_style()
            fig = plt.figure(figsize=(7.8, 5.2 if self.chk_mu_ratio.isChecked() else 4.6))
            self._draw_into_figure(fig)
            plt.show(block=False)
        except Exception as exc:
            QMessageBox.warning(self, "Pop Out failed", str(exc))


__all__ = ["TwoDPSADialog"]
