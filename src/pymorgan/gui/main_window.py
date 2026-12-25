"""Main window: the original Qt Designer layout wired to the PyMORGAN pipeline.

The shell is loaded from ``main_window.ui`` (the ported original design with its
Pump-Probe / 2D-IR / Calibration tabs and the promoted ``PPaxes`` plot widget).
The Pump-Probe controls are connected to the 1-D pipeline. Wiring is defensive:
each connection is made only if the named widget exists, so the window still
loads if the layout changes.
"""

from __future__ import annotations

import os

os.environ.setdefault("QT_API", "pyqt6")

from pathlib import Path

import numpy as np
from PyQt6 import uic
from PyQt6.QtCore import QEvent, Qt, QTimer, QUrl
from PyQt6.QtGui import (
    QAction,
    QDesktopServices,
    QKeySequence,
    QShortcut,
    QStandardItemModel,
)
from PyQt6.QtWidgets import (
    QApplication,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
)

import pymorgan as pm

from ..log import get_logger

# Kept importable from this module for backwards compatibility: these moved to
# ``mw_common``/``dialogs`` when the per-tab mixins were split out.
from .mw_common import (  # noqa: F401
    _DATASET_WIDGETS,
    _DATASET_WIDGETS_2D,
    _ISDIR_ROLE,
    _PATH_ROLE,
    _RENDER_DEBOUNCE_MS,
    DATA_TYPE_DISPLAY_NAMES,
    _safe_set_limits,
    get_combo_datatype,
    populate_datatype_combo,
    set_combo_datatype,
)
from .tabs import CalibrationTabMixin, DatasetBrowserMixin, OneDTabMixin, TwoDTabMixin

logger = get_logger(__name__)

# Greyed-out look for disabled buttons (unimplemented features, and every
# button while a long operation runs -- see gui/busy.py).
_DISABLED_LIGHT_BG, _DISABLED_LIGHT_FG, _DISABLED_LIGHT_BORDER = "#ececec", "#9a9a9a", "#d4d4d4"
_DISABLED_DARK_BG, _DISABLED_DARK_FG, _DISABLED_DARK_BORDER = "#3a3a3a", "#7a7a7a", "#4a4a4a"

_UI_FILE = Path(__file__).with_name("main_window.ui")
_ICON_DIR = Path(__file__).with_name("icons")
_BUTTON_ICONS = {
    "RefreshDir_btn": "refresh_md.png",
    "GoToToday_btn": "today_md.png",
    "UpDir_btn": "uparrow_md.png",
    "BrowseRootdir_btn": "screensearch_md.png",
}
_BUTTON_ICONS_DARK = {
    "RefreshDir_btn": "refresh_md_dark.png",
    "GoToToday_btn": "today_md_dark.png",
    "UpDir_btn": "uparrow_md_dark.png",
    "BrowseRootdir_btn": "screensearch_md_dark.png",
}

# Menu-action icons (applied programmatically, like _BUTTON_ICONS, to avoid
# embedding fragile file paths in the .ui).
_ACTION_ICONS = {
    "actionOpen": "upload_md.png",
    "actionReload": "refresh_md.png",
    "actionSetRoot": "screensearch_md.png",
    "actionToday": "today_md.png",
    "actionExportFigure": "saveas_md.png",
    "actionExportData": "save_md.png",
    "actionExportPDAT": "savefile_md.png",
    "actionExportP2DAT": "savefile_md.png",
    "actionLoadSpectrum": "upload_md.png",
    "actionPlotSteadyState": "gui.png",
    "actionAbout": "gui.png",
    "actionSendToPyRATE": "pyrate_ta.ico",
    "actionLaunchPyRATE": "pyrate_ta.ico",
    "actionEmbedProbeCalH5": "save_md.png",
}
_ACTION_ICONS_DARK = {
    "actionOpen": "upload_md_dark.png",
    "actionReload": "refresh_md_dark.png",
    "actionSetRoot": "screensearch_md_dark.png",
    "actionToday": "today_md_dark.png",
    "actionExportFigure": "saveas_md_dark.png",
    "actionExportData": "save_md_dark.png",
    "actionExportPDAT": "savefile_md_dark.png",
    "actionExportP2DAT": "savefile_md_dark.png",
    "actionLoadSpectrum": "upload_md_dark.png",
    "actionPlotSteadyState": "gui.png",
    "actionAbout": "gui.png",
    "actionSendToPyRATE": "pyrate_ta.ico",
    "actionLaunchPyRATE": "pyrate_ta.ico",
    "actionEmbedProbeCalH5": "save_md_dark.png",
}


def _resolve_icon_path(fname: str, dark: bool = False) -> Path:
    """Resolve an icon filename in :data:`_ICON_DIR`, preferring ``*_dark`` in dark mode."""
    p = _ICON_DIR / fname
    if dark and not p.stem.endswith("_dark"):
        dark_candidate = _ICON_DIR / f"{p.stem}_dark{p.suffix}"
        if dark_candidate.exists():
            return dark_candidate
    return p


class MainWindow(
    DatasetBrowserMixin,
    OneDTabMixin,
    TwoDTabMixin,
    CalibrationTabMixin,
    QMainWindow,
):
    """PyMORGAN main window."""

    def __init__(self, *, init_rootdir: bool = True):
        super().__init__()
        from .console import apply_windows_taskbar_icon, load_app_icon
        from .theme import install_qfont_pointsize_guard

        install_qfont_pointsize_guard()

        _pm_icon = load_app_icon(_ICON_DIR / "pymorgan.ico", _ICON_DIR / "pirate-hat.png")
        if not _pm_icon.isNull():
            self.setWindowIcon(_pm_icon)
        self._load_ui()
        self.setAcceptDrops(True)
        # Default geometry as declared in main_window.ui, captured before any
        # user-driven resize so that View -> Restore Default Window Size works.
        self._default_size = self.size()
        self.setWindowTitle(f"PyMORGAN v{pm.__version__}")
        self._load_project_settings()
        pm.apply_style()
        self._apply_icons()
        self._apply_tab_theme()

        self.dataset = None
        self.twoD_dataset = None
        self._twoD_overlay = None
        self._twoD_current_path = None
        self._twoD_pop_window = None
        self._oneD_sample_info_dlg = None
        self._twoD_sample_info_dlg = None
        self._current_path = None
        self._picker = None

        self._ss_abs = None
        self._ss_abs_spectrum = None
        self._ss_abs_path = None
        self._ss_em = None
        self._ss_em_spectrum = None
        self._ss_em_path = None
        self._twoD_overlay_path = None
        self._current_project_path = None
        self._project_dirty = False
        self._restoring_session = False
        self._base_window_title = self.windowTitle() or "PyMORGAN"

        self._wire()

        self._build_menus()
        self._init_state_controls()
        self._setup_browser_controls()
        if init_rootdir:
            self._init_rootdir()
        self._init_plot_controls()
        self._init_spectral_diffusion_controls()
        self._init_twoD_other_plot()
        self._retain_hidden_space()
        self._set_dataset_widgets_visible(False)
        self._set_twoD_dataset_widgets_visible(False)
        if hasattr(self, "twoD_interactive_chk") and self.twoD_interactive_chk is not None:
            self.twoD_interactive_chk.setChecked(True)

        self._apply_button_aesthetics()
        self._apply_button_tooltips_and_states()
        self._update_edit_menu_state()
        apply_windows_taskbar_icon(
            self,
            _ICON_DIR / "pymorgan.ico",
            app_id="PyMORGAN.GUI",
            display_name="PyMORGAN",
        )
        if (
            "PYTEST_CURRENT_TEST" not in os.environ
            and os.environ.get("QT_QPA_PLATFORM", "").lower() != "offscreen"
        ):
            QTimer.singleShot(1500, self._start_bg_update_check)

    def _start_bg_update_check(self):
        """Perform a quiet, non-blocking background check for updates."""
        try:
            if (
                not self.isVisible()
                or "PYTEST_CURRENT_TEST" in os.environ
                or os.environ.get("QT_QPA_PLATFORM", "").lower() == "offscreen"
            ):
                return
            from .updater import check_for_updates_background

            check_for_updates_background(
                self,
                github_url="https://github.com/RJFernandezTeran/PyMORGAN",
                current_version=pm.__version__,
                app_name="PyMORGAN",
            )
        except Exception:
            pass

    def _load_ui(self):
        """Load the Qt Designer UI, using a compiled module when possible.

        If ``main_window_ui.py`` is available (including inside a frozen
        PyInstaller archive) it is imported directly (fastest path).  In an
        editable git checkout, if ``main_window.ui`` has been modified since
        ``main_window_ui.py`` was last written, ``PyQt6.uic.compileUi`` is run
        in-process to regenerate it without spawning any subprocess.
        """
        import sys

        if not getattr(sys, "frozen", False):
            ui_compiled = Path(__file__).with_name("main_window_ui.py")
            repo_root = Path(__file__).resolve().parents[3]
            is_dev_checkout = (repo_root / "pyproject.toml").is_file() and (
                repo_root / ".git"
            ).exists()
            if (
                is_dev_checkout
                and _UI_FILE.exists()
                and (
                    not ui_compiled.exists()
                    or _UI_FILE.stat().st_mtime > ui_compiled.stat().st_mtime
                )
            ):
                try:
                    import io

                    buf = io.StringIO()
                    uic.compileUi(str(_UI_FILE), buf)
                    compiled_src = buf.getvalue().replace(
                        str(_UI_FILE), "src/pymorgan/gui/main_window.ui"
                    )
                    ui_compiled.write_text(compiled_src, encoding="utf-8")
                    logger.debug("main_window_ui.py recompiled in-process from main_window.ui")
                    mod_name = f"{__package__}.main_window_ui"
                    if mod_name in sys.modules:
                        del sys.modules[mod_name]
                except Exception:
                    logger.warning(
                        "Could not recompile main_window.ui in-process; falling back.",
                        exc_info=True,
                    )

        try:
            from .main_window_ui import Ui_MainWindow

            ui = Ui_MainWindow()
            ui.setupUi(self)
            for attr, val in ui.__dict__.items():
                setattr(self, attr, val)
            return
        except Exception:
            logger.warning("Could not load compiled UI; falling back to uic.loadUi.", exc_info=True)
        uic.loadUi(str(_UI_FILE), self)

    def _apply_button_tooltips_and_states(self):
        """Configure descriptive tooltips for connected buttons and disable unimplemented stubs."""
        # 1. Unimplemented stub buttons -> disable and explain in tooltip
        stubs = {}
        for btn_name, tooltip in stubs.items():
            btn = getattr(self, btn_name, None)
            if btn is not None:
                btn.setToolTip(tooltip)
                btn.setEnabled(False)

        # 2. Connected & working buttons -> ensure informative tooltips
        tooltips = {
            "RefreshDir_btn": "Refresh data directory file listing",
            "GoToToday_btn": "Navigate to today's data directory",
            "UpDir_btn": "Navigate up one parent directory level",
            "BrowseRootdir_btn": "Browse and select root data directory",
            "PP_reloadData_btn": "Reload current 1D dataset from file",
            "PP_fitChirp_btn": "Fit chirp/dispersion correction polynomial curve",
            "PP_loadChirpCorr_btn": "Load chirp correction parameters from file",
            "PP_subtractSolvent_btn": "Subtract scaled solvent background dataset",
            "PP_subtractShockwave_btn": "Subtract shockwave kinetic artefact trace",
            "PP_advScatter_btn": "Open interactive multi-band scatter and background removal dialog",
            "PP_plotBkg_btn": "Plot fitted background subtraction curve",
            "PP_maskProbe_btn": "Mask specific probe wavelength ranges",
            "PP_shiftT0_btn": "Shift delay time axis so a chosen point becomes the new t0",
            "PP_plotNoise_btn": "Plot 3D noise surface across probe pixels and delays (Shift+Click: delay-averaged noise trace vs probe axis)",
            "PP_plotCounts_btn": "Plot total accumulation counts vs probe delay",
            "PP_CtrPlot_btn": "Open 2D contour plot window of 1D dataset",
            "PP_kineticsPlot_btn": "Plot kinetic decay traces at selected probe wavelengths",
            "PP_SurfPlot_btn": "Open 3D surface plot window of 1D dataset",
            "PP_trSpecPlot_btn": "Plot transient spectra at selected delay times",
            "PP_ScanKinetics_btn": "Plot kinetics across individual dataset scans",
            "PP_ScanSpectra_btn": "Plot transient spectra across individual dataset scans",
            "PP_RecalcAvg_btn": "Recalculate dataset average excluding unselected scans",
            "PP_NoiseWeighted_chk": "Weight scans by inverse noise variance (uncheck for direct unweighted average)",
            "PP_LoadSSabs_btn": "Load steady-state absorption spectrum from file",
            "PP_LoadSSem_btn": "Load steady-state emission spectrum from file",
            "PP_ShowSSbutton": "Plot loaded steady-state absorption and/or emission spectra",
            "PP_ClearSSbutton": "Clear currently loaded steady-state spectra",
            "PC_restore": "Restore default zoom and axis limits for 1D plots",
            "PC_cropBox": "Interactive box crop: drag a rectangle on the contour plot, press Enter to open Crop dialog (Esc or click again to cancel)",
            "twoD_reloadData_btn": "Reload current 2D dataset from file",
            "twoD_apply_changes_btn": "Apply phase and FT settings and reload 2D dataset",
            "twoD_save_probe_cal_btn": "Save probe wavelength calibration to file",
            "twoD_contour_btn": "Open 2D contour plot window at current t2 delay",
            "twoD_kinetics_btn": "Plot 2D kinetics at selected pump/probe peak coordinates",
            "twoD_surf_btn": "Open 3D surface plot window of 2D spectrum",
            "twoD_slices_btn": "Plot 1D pump/probe slices at cursor position",
            "twoD_PlotScanContours_btn": "Plot an array of 2D contour maps across individual (or binned) scans at the selected t2 delay",
            "twoD_RecalcAvg_btn": "Recalculate 2D dataset average across selected scans",
            "twoD_apply_reprocess_btn": "Reprocess phasing and FT data",
            "twoD_plot_sd_kinetics_btn": "Plot spectral diffusion centre line slope (CLS) kinetics",
            "twoD_timedomain_fit_btn": "Fit 2D time-domain signals",
            "twoD_spectral_diffusion_btn": "Analyse 2D spectral diffusion (CLS/ellipticity) dynamics",
            "twoD_make_gif_btn": "Export animated GIF or video movie of 2D contour plots vs t2 delay",
            "twoD_gaussian_fit_btn": "Fit 2D Gaussian models with GSB/ESA pairs and cross-peaks",
            "twoD_subtract_spectra_btn": "Subtract reference 2D dataset spectrum with scaling",
            "twoD_integral_dynamics_btn": "Integrate 2D spectral volume ROI across population delays",
            "twoD_PC_restore": "Restore default zoom and axis limits for 2D preview",
            "twoD_PC_sync": "Synchronise 2D plot axis limits across subtabs",
            "twoD_PC_cropBox": "Interactive box crop: drag a rectangle on the 2D contour plot, press Enter to open Crop dialog (Esc or click again to cancel)",
            "PP_sampleInfo_popup_btn": "Open full sample info in a larger window (read-only, copyable)",
            "twoD_sampleInfo_popup_btn": "Open full sample info in a larger window (read-only, copyable)",
        }
        for btn_name, tooltip in tooltips.items():
            btn = getattr(self, btn_name, None)
            if btn is not None:
                btn.setToolTip(tooltip)

    def _apply_button_aesthetics(self):
        """Apply theme-responsive signature stylesheets for every individual button based on light/dark mode."""
        from .theme import is_dark_palette

        dark = is_dark_palette()

        def style(
            light_bg: str,
            light_text: str,
            light_border: str,
            light_hover: str,
            dark_bg: str,
            dark_text: str,
            dark_border: str,
            dark_hover: str,
            font_size: str = "8.5pt",
        ) -> str:
            # A disabled button keeps its per-button colours unless the sheet
            # says otherwise, so every style ends with a neutral grey
            # :disabled rule (also killing the hover effect).
            if dark:
                return (
                    f"QPushButton {{ font-weight: bold; font-size: {font_size}; color: {dark_text}; background-color: {dark_bg}; border: 1px solid {dark_border}; border-radius: 4px; padding: 4px 6px; }}"
                    f"QPushButton:hover:enabled {{ background-color: {dark_hover}; border-color: {dark_text}; }}"
                    f"QPushButton:pressed {{ background-color: {dark_border}; }}"
                    f"QPushButton:disabled {{ color: {_DISABLED_DARK_FG}; background-color: {_DISABLED_DARK_BG}; border: 1px solid {_DISABLED_DARK_BORDER}; }}"
                )
            else:
                return (
                    f"QPushButton {{ font-weight: bold; font-size: {font_size}; color: {light_text}; background-color: {light_bg}; border: 1px solid {light_border}; border-radius: 4px; padding: 4px 6px; }}"
                    f"QPushButton:hover:enabled {{ background-color: {light_hover}; border-color: {light_text}; }}"
                    f"QPushButton:pressed {{ background-color: {light_border}; }}"
                    f"QPushButton:disabled {{ color: {_DISABLED_LIGHT_FG}; background-color: {_DISABLED_LIGHT_BG}; border: 1px solid {_DISABLED_LIGHT_BORDER}; }}"
                )

        def toggle_style(
            l_bg: str,
            l_txt: str,
            l_border: str,
            d_bg: str,
            d_txt: str,
            d_border: str,
            font_size: str = "8.5pt",
        ) -> str:
            if dark:
                return (
                    f"QPushButton {{ font-weight: bold; font-size: {font_size}; color: #94a3b8; background-color: #1e293b; border: 1px solid #334155; border-radius: 4px; padding: 4px 6px; }}"
                    f"QPushButton:hover:enabled {{ background-color: #334155; color: #f8fafc; }}"
                    f"QPushButton:checked {{ color: {d_txt}; background-color: {d_bg}; border: 1px solid {d_border}; }}"
                    f"QPushButton:checked:hover {{ background-color: {d_border}; color: #ffffff; }}"
                    f"QPushButton:disabled {{ color: {_DISABLED_DARK_FG}; background-color: {_DISABLED_DARK_BG}; border: 1px solid {_DISABLED_DARK_BORDER}; }}"
                )
            else:
                return (
                    f"QPushButton {{ font-weight: bold; font-size: {font_size}; color: #475569; background-color: #f1f5f9; border: 1px solid #cbd5e1; border-radius: 4px; padding: 4px 6px; }}"
                    f"QPushButton:hover:enabled {{ background-color: #e2e8f0; color: #0f172a; }}"
                    f"QPushButton:checked {{ color: {l_txt}; background-color: {l_bg}; border: 1px solid {l_border}; }}"
                    f"QPushButton:checked:hover {{ background-color: {l_border}; color: {l_txt}; }}"
                    f"QPushButton:disabled {{ color: {_DISABLED_LIGHT_FG}; background-color: {_DISABLED_LIGHT_BG}; border: 1px solid {_DISABLED_LIGHT_BORDER}; }}"
                )

        def order_toggle_style() -> str:
            if dark:
                return (
                    "QPushButton { font-weight: bold; font-size: 10.5pt; color: #e2e8f0; background-color: #1e293b; border: 1px solid #334155; border-radius: 4px; padding: 0px; }"
                    "QPushButton:hover:enabled { background-color: #334155; color: #f8fafc; }"
                    "QPushButton:checked { color: #7dd3fc; background-color: #0c4a6e; border: 1px solid #0284c7; }"
                    "QPushButton:checked:hover:enabled { background-color: #0284c7; color: #ffffff; }"
                    f"QPushButton:disabled {{ color: {_DISABLED_DARK_FG}; background-color: {_DISABLED_DARK_BG}; border: 1px solid {_DISABLED_DARK_BORDER}; }}"
                )
            return (
                "QPushButton { font-weight: bold; font-size: 10.5pt; color: #1e293b; background-color: #f1f5f9; border: 1px solid #cbd5e1; border-radius: 4px; padding: 0px; }"
                "QPushButton:hover:enabled { background-color: #e2e8f0; color: #0f172a; }"
                "QPushButton:checked { color: #0369a1; background-color: #e0f2fe; border: 1px solid #7dd3fc; }"
                "QPushButton:checked:hover:enabled { background-color: #bae6fd; color: #0369a1; }"
                f"QPushButton:disabled {{ color: {_DISABLED_LIGHT_FG}; background-color: {_DISABLED_LIGHT_BG}; border: 1px solid {_DISABLED_LIGHT_BORDER}; }}"
            )

        def crop_toggle_style() -> str:
            if dark:
                return (
                    "QPushButton { font-weight: bold; font-size: 10.5pt; color: #e2e8f0; background-color: #1e293b; border: 1px solid #334155; border-radius: 4px; padding: 0px; }"
                    "QPushButton:hover:enabled { background-color: #334155; color: #f8fafc; }"
                    "QPushButton:checked { color: #fde68a; background-color: #92400e; border: 1px solid #f59e0b; }"
                    "QPushButton:checked:hover:enabled { background-color: #d97706; color: #ffffff; }"
                    f"QPushButton:disabled {{ color: {_DISABLED_DARK_FG}; background-color: {_DISABLED_DARK_BG}; border: 1px solid {_DISABLED_DARK_BORDER}; }}"
                )
            return (
                "QPushButton { font-weight: bold; font-size: 10.5pt; color: #1e293b; background-color: #f1f5f9; border: 1px solid #cbd5e1; border-radius: 4px; padding: 0px; }"
                "QPushButton:hover:enabled { background-color: #e2e8f0; color: #0f172a; }"
                "QPushButton:checked { color: #9a3412; background-color: #fef3c7; border: 1px solid #f59e0b; }"
                "QPushButton:checked:hover:enabled { background-color: #fde68a; color: #7c2d12; }"
                f"QPushButton:disabled {{ color: {_DISABLED_LIGHT_FG}; background-color: {_DISABLED_LIGHT_BG}; border: 1px solid {_DISABLED_LIGHT_BORDER}; }}"
            )

        import colorsys

        from matplotlib.colors import to_hex, to_rgb

        s = pm.get_settings()

        def ss_style(color_spec: str, font_size: str = "8.5pt") -> str:
            try:
                r, g, b = to_rgb(color_spec)
            except Exception:
                r, g, b = (0.2, 0.4, 0.8)
            alpha = float(getattr(s, "ss_fill_alpha", 0.05))
            # Clip alpha to sensible bounds so tint is visible but soft
            alpha = max(0.01, min(0.5, alpha))
            h, l, s_val = colorsys.rgb_to_hls(r, g, b)

            if dark:
                base = (0.118, 0.161, 0.231)  # #1e293b
                bg = tuple(c * alpha + base[i] * (1.0 - alpha) for i, c in enumerate((r, g, b)))
                bdr_a = min(1.0, alpha + 0.30)
                bdr = tuple(c * bdr_a + base[i] * (1.0 - bdr_a) for i, c in enumerate((r, g, b)))
                hov_a = min(1.0, alpha + 0.12)
                hov = tuple(c * hov_a + base[i] * (1.0 - hov_a) for i, c in enumerate((r, g, b)))
                press_a = min(1.0, alpha + 0.20)
                press = tuple(
                    c * press_a + base[i] * (1.0 - press_a) for i, c in enumerate((r, g, b))
                )
                text_color = to_hex(colorsys.hls_to_rgb(h, 0.80, min(1.0, max(0.4, s_val))))
            else:
                base = (1.0, 1.0, 1.0)
                bg = tuple(c * alpha + 1.0 * (1.0 - alpha) for c in (r, g, b))
                bdr_a = min(1.0, alpha + 0.20)
                bdr = tuple(c * bdr_a + 1.0 * (1.0 - bdr_a) for c in (r, g, b))
                hov_a = min(1.0, alpha + 0.10)
                hov = tuple(c * hov_a + 1.0 * (1.0 - hov_a) for c in (r, g, b))
                press_a = min(1.0, alpha + 0.18)
                press = tuple(c * press_a + 1.0 * (1.0 - press_a) for c in (r, g, b))
                text_color = to_hex(colorsys.hls_to_rgb(h, 0.25, min(1.0, max(0.4, s_val))))

            hex_bg = to_hex(bg)
            hex_border = to_hex(bdr)
            hex_hover = to_hex(hov)
            hex_pressed = to_hex(press)
            dis_fg = _DISABLED_DARK_FG if dark else _DISABLED_LIGHT_FG
            dis_bg = _DISABLED_DARK_BG if dark else _DISABLED_LIGHT_BG
            dis_bdr = _DISABLED_DARK_BORDER if dark else _DISABLED_LIGHT_BORDER
            return (
                f"QPushButton {{ font-weight: bold; font-size: {font_size}; color: {text_color}; background-color: {hex_bg}; border: 1px solid {hex_border}; border-radius: 4px; padding: 4px 6px; }}"
                f"QPushButton:hover:enabled {{ background-color: {hex_hover}; border-color: {hex_border}; }}"
                f"QPushButton:pressed {{ background-color: {hex_pressed}; }}"
                f"QPushButton:disabled {{ color: {dis_fg}; background-color: {dis_bg}; border: 1px solid {dis_bdr}; }}"
            )

        # Signature distinct colour for every button function
        button_map = {
            # --- 2D Other Plots Mode Toggle Buttons ---
            "twoD_other_btn_TD": toggle_style(
                "#dbeafe", "#1e40af", "#3b82f6", "#1e3a8a", "#93c5fd", "#3b82f6"
            ),
            "twoD_other_btn_PH": toggle_style(
                "#f3e8ff", "#6b21a8", "#a855f7", "#3b0764", "#e9d5ff", "#a855f7"
            ),
            "twoD_other_btn_CAL": toggle_style(
                "#d1fae5", "#065f46", "#10b981", "#064e3b", "#6ee7b7", "#10b981"
            ),
            # --- Main Plots & Cuts Buttons ---
            # 1. Contour Plot: Dark Navy (Light: Sky Blue tint, Dark: Slate Navy with Sky Cyan text)
            "PP_CtrPlot_btn": style(
                "#d6eaf8",
                "#1b4f72",
                "#aed6f1",
                "#aed6f1",
                "#1e293b",
                "#38bdf8",
                "#0284c7",
                "#0369a1",
                "9pt",
            ),
            "twoD_contour_btn": style(
                "#d6eaf8",
                "#1b4f72",
                "#aed6f1",
                "#aed6f1",
                "#1e293b",
                "#38bdf8",
                "#0284c7",
                "#0369a1",
                "9pt",
            ),
            # 2. Plot Kinetics: Forest Green (Light: Mint tint, Dark: Emerald Slate with Mint text)
            "PP_kineticsPlot_btn": style(
                "#d5f5e3",
                "#196f3d",
                "#abebc6",
                "#abebc6",
                "#064e3b",
                "#6ee7b7",
                "#059669",
                "#047857",
                "9pt",
            ),
            "twoD_kinetics_btn": style(
                "#d5f5e3",
                "#196f3d",
                "#abebc6",
                "#abebc6",
                "#064e3b",
                "#6ee7b7",
                "#059669",
                "#047857",
                "9pt",
            ),
            "twoD_plot_sd_kinetics_btn": style(
                "#d5f5e3",
                "#196f3d",
                "#abebc6",
                "#abebc6",
                "#064e3b",
                "#6ee7b7",
                "#059669",
                "#047857",
            ),
            # 3. 3D Surface Plot: Dark Red / Crimson (Light: Rose tint, Dark: Crimson Slate with Coral text)
            "PP_SurfPlot_btn": style(
                "#fadbd8",
                "#78281f",
                "#f5b7b1",
                "#f5b7b1",
                "#450a0a",
                "#fca5a5",
                "#dc2626",
                "#b91c1c",
                "9pt",
            ),
            "twoD_surf_btn": style(
                "#fadbd8",
                "#78281f",
                "#f5b7b1",
                "#f5b7b1",
                "#450a0a",
                "#fca5a5",
                "#dc2626",
                "#b91c1c",
                "9pt",
            ),
            # 4. Plot Spectra / Slices: Royal Blue (Light: Soft Royal tint, Dark: Indigo Slate with Blue text)
            "PP_trSpecPlot_btn": style(
                "#ebf5fb",
                "#21618c",
                "#aed6f1",
                "#aed6f1",
                "#172554",
                "#93c5fd",
                "#3b82f6",
                "#1d4ed8",
                "9pt",
            ),
            "twoD_slices_btn": style(
                "#ebf5fb",
                "#21618c",
                "#aed6f1",
                "#aed6f1",
                "#172554",
                "#93c5fd",
                "#3b82f6",
                "#1d4ed8",
                "9pt",
            ),
            # --- 1D Preprocess & Utility Buttons ---
            "PP_reloadData_btn": style(
                "#e6f4f1",
                "#115e59",
                "#99f6e4",
                "#ccfbf1",
                "#134e4a",
                "#5eead4",
                "#14b8a6",
                "#0f766e",
            ),
            "PP_fitChirp_btn": style(
                "#f3e8ff",
                "#6b21a8",
                "#e9d5ff",
                "#ddd6fe",
                "#3b0764",
                "#e9d5ff",
                "#a855f7",
                "#7e22ce",
            ),
            "PP_loadChirpCorr_btn": style(
                "#ebdef0",
                "#5b2c6f",
                "#d7bde2",
                "#d7bde2",
                "#2e1065",
                "#ddd6fe",
                "#8b5cf6",
                "#6d28d9",
            ),
            "PP_subtractSolvent_btn": style(
                "#f1f5f9",
                "#334155",
                "#cbd5e1",
                "#e2e8f0",
                "#334155",
                "#e2e8f0",
                "#64748b",
                "#475569",
            ),
            "PP_subtractShockwave_btn": style(
                "#e2e8f0",
                "#1e293b",
                "#94a3b8",
                "#cbd5e1",
                "#1e293b",
                "#cbd5e1",
                "#475569",
                "#334155",
            ),
            "PP_plotBkg_btn": style(
                "#e0f2fe",
                "#0369a1",
                "#bae6fd",
                "#bae6fd",
                "#0c4a6e",
                "#7dd3fc",
                "#0284c7",
                "#0369a1",
            ),
            "PP_advScatter_btn": style(
                "#e0f2fe",
                "#0369a1",
                "#bae6fd",
                "#bae6fd",
                "#0c4a6e",
                "#7dd3fc",
                "#0284c7",
                "#0369a1",
            ),
            "PP_maskProbe_btn": style(
                "#ffedd5",
                "#9a3412",
                "#fed7aa",
                "#fed7aa",
                "#431407",
                "#fdba74",
                "#ea580c",
                "#c2410c",
            ),
            "PP_shiftT0_btn": style(
                "#ffedd5",
                "#9a3412",
                "#fed7aa",
                "#fed7aa",
                "#431407",
                "#fdba74",
                "#ea580c",
                "#c2410c",
            ),
            "PP_plotNoise_btn": style(
                "#f5f3ff",
                "#6d28d9",
                "#ddd6fe",
                "#ddd6fe",
                "#3b0764",
                "#c084fc",
                "#9333ea",
                "#7e22ce",
            ),
            "PP_plotCounts_btn": style(
                "#e0f2fe",
                "#0369a1",
                "#bae6fd",
                "#bae6fd",
                "#0c4a6e",
                "#38bdf8",
                "#0284c7",
                "#0369a1",
            ),
            "PP_ScanKinetics_btn": style(
                "#e6f4f1",
                "#115e59",
                "#99f6e4",
                "#ccfbf1",
                "#134e4a",
                "#5eead4",
                "#14b8a6",
                "#0f766e",
            ),
            "PP_ScanSpectra_btn": style(
                "#e0f2fe",
                "#075985",
                "#bae6fd",
                "#bae6fd",
                "#0c4a6e",
                "#38bdf8",
                "#0284c7",
                "#0369a1",
            ),
            "PP_RecalcAvg_btn": style(
                "#d1fae5",
                "#065f46",
                "#a7f3d0",
                "#a7f3d0",
                "#064e3b",
                "#34d399",
                "#10b981",
                "#059669",
            ),
            "twoD_PlotScanContours_btn": style(
                "#e0f2fe",
                "#075985",
                "#bae6fd",
                "#bae6fd",
                "#0c4a6e",
                "#38bdf8",
                "#0284c7",
                "#0369a1",
            ),
            "twoD_RecalcAvg_btn": style(
                "#d1fae5",
                "#065f46",
                "#a7f3d0",
                "#a7f3d0",
                "#064e3b",
                "#34d399",
                "#10b981",
                "#059669",
            ),
            "PP_LoadSSabs_btn": ss_style(getattr(s, "ss_abs_color", "b")),
            "PP_LoadSSem_btn": ss_style(getattr(s, "ss_em_color", "r")),
            "PP_ShowSSbutton": style(
                "#dbeafe",
                "#1e40af",
                "#bfdbfe",
                "#bfdbfe",
                "#1e3a8a",
                "#60a5fa",
                "#3b82f6",
                "#1d4ed8",
            ),
            "PP_ClearSSbutton": style(
                "#ffe4e6",
                "#9f1239",
                "#fecdd3",
                "#fecdd3",
                "#4c0519",
                "#fda4af",
                "#f43f5e",
                "#e11d48",
            ),
            # --- 2D Preprocess & Phasing ---
            "twoD_reloadData_btn": style(
                "#e6f4f1",
                "#115e59",
                "#99f6e4",
                "#ccfbf1",
                "#134e4a",
                "#5eead4",
                "#14b8a6",
                "#0f766e",
            ),
            "twoD_apply_changes_btn": style(
                "#d5f5e3",
                "#196f3d",
                "#abebc6",
                "#abebc6",
                "#064e3b",
                "#6ee7b7",
                "#059669",
                "#047857",
            ),
            "twoD_save_probe_cal_btn": style(
                "#ccfbf1",
                "#0f766e",
                "#99f6e4",
                "#99f6e4",
                "#134e4a",
                "#2dd4bf",
                "#14b8a6",
                "#0f766e",
            ),
            "twoD_apply_reprocess_btn": style(
                "#d5f5e3",
                "#196f3d",
                "#abebc6",
                "#abebc6",
                "#064e3b",
                "#6ee7b7",
                "#059669",
                "#047857",
            ),
            # --- 2D Analysis Group ---
            "twoD_integral_dynamics_btn": style(
                "#d5f5e3",
                "#196f3d",
                "#abebc6",
                "#abebc6",
                "#064e3b",
                "#6ee7b7",
                "#059669",
                "#047857",
            ),
            "twoD_gaussian_fit_btn": style(
                "#d6eaf8",
                "#1b4f72",
                "#aed6f1",
                "#aed6f1",
                "#1e293b",
                "#38bdf8",
                "#0284c7",
                "#0369a1",
            ),
            "twoD_timedomain_fit_btn": style(
                "#ebdef0",
                "#5b2c6f",
                "#d7bde2",
                "#d7bde2",
                "#2e1065",
                "#ddd6fe",
                "#8b5cf6",
                "#6d28d9",
            ),
            "twoD_subtract_spectra_btn": style(
                "#fadbd8",
                "#78281f",
                "#f5b7b1",
                "#f5b7b1",
                "#450a0a",
                "#fca5a5",
                "#dc2626",
                "#b91c1c",
            ),
            "twoD_spectral_diffusion_btn": style(
                "#fdebd0",
                "#7e5109",
                "#f9e79f",
                "#f9e79f",
                "#451a03",
                "#fde047",
                "#ca8a04",
                "#a16207",
            ),
            "twoD_make_gif_btn": style(
                "#e5e8e8",
                "#2c3e50",
                "#d5dbdb",
                "#d5dbdb",
                "#334155",
                "#e2e8f0",
                "#64748b",
                "#475569",
            ),
            # --- Calibration Files & Aux ---
            "cal_spec_btn_load_probe": style(
                "#fdebd0",
                "#7e5109",
                "#f9e79f",
                "#f9e79f",
                "#451a03",
                "#fde047",
                "#ca8a04",
                "#a16207",
            ),
            "cal_spec_btn_load_solvent": style(
                "#fdebd0",
                "#7e5109",
                "#f9e79f",
                "#f9e79f",
                "#451a03",
                "#fde047",
                "#ca8a04",
                "#a16207",
            ),
            "cal_spec_btn_load_cal": style(
                "#fdebd0",
                "#7e5109",
                "#f9e79f",
                "#f9e79f",
                "#451a03",
                "#fde047",
                "#ca8a04",
                "#a16207",
            ),
            "cal_shaper_btn_load_pump": style(
                "#fdebd0",
                "#7e5109",
                "#f9e79f",
                "#f9e79f",
                "#451a03",
                "#fde047",
                "#ca8a04",
                "#a16207",
            ),
            "cal_shaper_btn_load_solvent": style(
                "#fdebd0",
                "#7e5109",
                "#f9e79f",
                "#f9e79f",
                "#451a03",
                "#fde047",
                "#ca8a04",
                "#a16207",
            ),
            "cal_shaper_btn_load_cal": style(
                "#fdebd0",
                "#7e5109",
                "#f9e79f",
                "#f9e79f",
                "#451a03",
                "#fde047",
                "#ca8a04",
                "#a16207",
            ),
            "cal_shaper_btn_load_mask": style(
                "#fdebd0",
                "#7e5109",
                "#f9e79f",
                "#f9e79f",
                "#451a03",
                "#fde047",
                "#ca8a04",
                "#a16207",
            ),
            "cal_shaper_btn_load_masks": style(
                "#fdebd0",
                "#7e5109",
                "#f9e79f",
                "#f9e79f",
                "#451a03",
                "#fde047",
                "#ca8a04",
                "#a16207",
            ),
            "cal_btn_merge": style(
                "#fdebd0",
                "#7e5109",
                "#f9e79f",
                "#f9e79f",
                "#451a03",
                "#fde047",
                "#ca8a04",
                "#a16207",
            ),
            "cal_btn_split": style(
                "#fdebd0",
                "#7e5109",
                "#f9e79f",
                "#f9e79f",
                "#451a03",
                "#fde047",
                "#ca8a04",
                "#a16207",
            ),
            "cal_btn_add_w0": style(
                "#fdebd0",
                "#7e5109",
                "#f9e79f",
                "#f9e79f",
                "#451a03",
                "#fde047",
                "#ca8a04",
                "#a16207",
            ),
            "cal_btn_del_w0": style(
                "#fdebd0",
                "#7e5109",
                "#f9e79f",
                "#f9e79f",
                "#451a03",
                "#fde047",
                "#ca8a04",
                "#a16207",
            ),
            "cal_btn_save_csv": style(
                "#fdebd0",
                "#7e5109",
                "#f9e79f",
                "#f9e79f",
                "#451a03",
                "#fde047",
                "#ca8a04",
                "#a16207",
            ),
            "cal_spec_btn_do_fit": style(
                "#ebdef0",
                "#5b2c6f",
                "#d7bde2",
                "#d7bde2",
                "#2e1065",
                "#ddd6fe",
                "#8b5cf6",
                "#6d28d9",
            ),
            "cal_shaper_btn_do_fit": style(
                "#ebdef0",
                "#5b2c6f",
                "#d7bde2",
                "#d7bde2",
                "#2e1065",
                "#ddd6fe",
                "#8b5cf6",
                "#6d28d9",
            ),
            "cal_spec_btn_save": style(
                "#d5f5e3",
                "#196f3d",
                "#abebc6",
                "#abebc6",
                "#064e3b",
                "#6ee7b7",
                "#059669",
                "#047857",
            ),
            "cal_shaper_btn_save": style(
                "#d5f5e3",
                "#196f3d",
                "#abebc6",
                "#abebc6",
                "#064e3b",
                "#6ee7b7",
                "#059669",
                "#047857",
            ),
            "cal_apply_probe_btn": style(
                "#d5f5e3",
                "#196f3d",
                "#abebc6",
                "#abebc6",
                "#064e3b",
                "#6ee7b7",
                "#059669",
                "#047857",
            ),
            "cal_apply_shaper_btn": style(
                "#d5f5e3",
                "#196f3d",
                "#abebc6",
                "#abebc6",
                "#064e3b",
                "#6ee7b7",
                "#059669",
                "#047857",
            ),
            "cal_save_settings_btn": style(
                "#d5f5e3",
                "#196f3d",
                "#abebc6",
                "#abebc6",
                "#064e3b",
                "#6ee7b7",
                "#059669",
                "#047857",
            ),
            # --- Subtractions & Reset ---
            "cal_spec_btn_reset": style(
                "#fadbd8",
                "#78281f",
                "#f5b7b1",
                "#f5b7b1",
                "#450a0a",
                "#fca5a5",
                "#dc2626",
                "#b91c1c",
            ),
            "cal_shaper_btn_reset": style(
                "#fadbd8",
                "#78281f",
                "#f5b7b1",
                "#f5b7b1",
                "#450a0a",
                "#fca5a5",
                "#dc2626",
                "#b91c1c",
            ),
            # --- Navigation & Restores ---
            "RefreshDir_btn": style(
                "#f1f5f9",
                "#334155",
                "#cbd5e1",
                "#e2e8f0",
                "#334155",
                "#e2e8f0",
                "#64748b",
                "#475569",
            ),
            "GoToToday_btn": style(
                "#f1f5f9",
                "#334155",
                "#cbd5e1",
                "#e2e8f0",
                "#334155",
                "#e2e8f0",
                "#64748b",
                "#475569",
            ),
            "UpDir_btn": style(
                "#f1f5f9",
                "#334155",
                "#cbd5e1",
                "#e2e8f0",
                "#334155",
                "#e2e8f0",
                "#64748b",
                "#475569",
            ),
            "BrowseRootdir_btn": style(
                "#f1f5f9",
                "#334155",
                "#cbd5e1",
                "#e2e8f0",
                "#334155",
                "#e2e8f0",
                "#64748b",
                "#475569",
            ),
            "PC_restore": style(
                "#f1f5f9",
                "#334155",
                "#cbd5e1",
                "#e2e8f0",
                "#334155",
                "#e2e8f0",
                "#64748b",
                "#475569",
            ),
            "twoD_PC_restore": style(
                "#f1f5f9",
                "#334155",
                "#cbd5e1",
                "#e2e8f0",
                "#334155",
                "#e2e8f0",
                "#64748b",
                "#475569",
            ),
            "twoD_PC_sync": style(
                "#f1f5f9",
                "#334155",
                "#cbd5e1",
                "#e2e8f0",
                "#334155",
                "#e2e8f0",
                "#64748b",
                "#475569",
            ),
            "twoD_PC_pumpOrder": order_toggle_style(),
            "twoD_PC_probeOrder": order_toggle_style(),
            "PC_cropBox": crop_toggle_style(),
            "twoD_PC_cropBox": crop_toggle_style(),
        }

        # Apply mapped styles
        for btn_name, st in button_map.items():
            btn = getattr(self, btn_name, None)
            if btn is not None:
                btn.setStyleSheet(st)

        # Fallback for any unmapped QPushButtons
        fallback_style = style(
            "#f1f5f9", "#334155", "#cbd5e1", "#e2e8f0", "#334155", "#e2e8f0", "#64748b", "#475569"
        )
        for btn in self.findChildren(QPushButton):
            if not btn.styleSheet():
                btn.setStyleSheet(fallback_style)

        # Ensure UpDir_btn is wide enough
        if hasattr(self, "UpDir_btn") and self.UpDir_btn is not None:
            self.UpDir_btn.setMinimumWidth(self.UpDir_btn.sizeHint().width() + 10)

        self._adv_scatter_idle_style = button_map["PP_advScatter_btn"]
        self._adv_scatter_active_style = style(
            "#dbeafe",
            "#1e40af",
            "#3b82f6",
            "#bfdbfe",
            "#1e3a8a",
            "#93c5fd",
            "#60a5fa",
            "#1d4ed8",
        )

        # Compact icon-only pop-out buttons for 1D & 2D Sample Info panels
        popup_fg = "#e2e8f0" if dark else "#334155"
        popup_bg = "#334155" if dark else "#f1f5f9"
        popup_border = "#64748b" if dark else "#cbd5e1"
        popup_hover = "#475569" if dark else "#e2e8f0"
        popup_pressed = "#64748b" if dark else "#cbd5e1"
        popup_style = (
            f"QToolButton {{ color: {popup_fg}; background-color: {popup_bg}; border: 1px solid {popup_border}; border-radius: 4px; padding: 1px; }}"
            f"QToolButton:hover:enabled {{ background-color: {popup_hover}; border-color: {popup_fg}; }}"
            f"QToolButton:pressed {{ background-color: {popup_pressed}; }}"
        )
        popup_icon = self._make_popup_icon(popup_fg)
        from PyQt6.QtCore import QSize

        for _pbtn_name in ("PP_sampleInfo_popup_btn", "twoD_sampleInfo_popup_btn"):
            _pbtn = getattr(self, _pbtn_name, None)
            if _pbtn is not None:
                _pbtn.setStyleSheet(popup_style)
                _pbtn.setIcon(popup_icon)
                _pbtn.setIconSize(QSize(14, 14))
                _pbtn.setText("")

        self._update_adv_scatter_btn_style()

    @staticmethod
    def _make_popup_icon(color: str):
        """Render a crisp 16x16 vector pop-out / open-in-window icon."""
        from PyQt6.QtCore import QPointF
        from PyQt6.QtGui import QColor, QIcon, QPainter, QPen, QPixmap

        pix = QPixmap(16, 16)
        pix.fill(Qt.GlobalColor.transparent)
        painter = QPainter(pix)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        pen = QPen(QColor(color), 1.5, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
        painter.setPen(pen)
        # Open frame on bottom-left
        painter.drawPolyline([
            QPointF(7.0, 3.5),
            QPointF(3.0, 3.5),
            QPointF(3.0, 13.0),
            QPointF(12.5, 13.0),
            QPointF(12.5, 9.0),
        ])
        # Diagonal arrow pointing top-right
        painter.drawLine(QPointF(7.0, 9.0), QPointF(13.0, 3.0))
        painter.drawPolyline([
            QPointF(9.2, 3.0),
            QPointF(13.0, 3.0),
            QPointF(13.0, 6.8),
        ])
        painter.end()
        return QIcon(pix)

    def _update_adv_scatter_btn_style(self):
        """Highlight ``PP_advScatter_btn`` while advanced scatter removal is active."""
        btn = getattr(self, "PP_advScatter_btn", None)
        if btn is None:
            return
        ds = getattr(self, "dataset", None)
        active = ds is not None and getattr(ds, "_scatter_removal_params", None) is not None
        st = getattr(
            self,
            "_adv_scatter_active_style" if active else "_adv_scatter_idle_style",
            None,
        )
        if st:
            btn.setStyleSheet(st)

    def closeEvent(self, event):
        try:
            if hasattr(self, "_cancel_pending_twoD_shot_rotation"):
                self._cancel_pending_twoD_shot_rotation()
            if hasattr(self, "_next_twoD_op_seq"):
                self._next_twoD_op_seq()
        except Exception:
            pass
        try:
            lst = getattr(self, "PP_datafolderlist_lst", None)
            if lst is not None:
                lst.removeEventFilter(self)
        except Exception:
            pass
        try:
            lst_2d = getattr(self, "twoD_datafolderlist_lst", None)
            if lst_2d is not None:
                lst_2d.removeEventFilter(self)
        except Exception:
            pass
        pop_win = getattr(self, "_twoD_pop_window", None)
        if pop_win is not None:
            pop_win.close()
            pop_win.deleteLater()
            self._twoD_pop_window = None
        for _attr in ("_oneD_sample_info_dlg", "_twoD_sample_info_dlg"):
            info_dlg = getattr(self, _attr, None)
            if info_dlg is not None:
                info_dlg.close()
                info_dlg.deleteLater()
                setattr(self, _attr, None)
        file_open_filter = getattr(self, "_file_open_filter", None)
        if file_open_filter is not None:
            app_inst = QApplication.instance()
            if app_inst is not None:
                app_inst.removeEventFilter(file_open_filter)
            self._file_open_filter = None
        super().closeEvent(event)

    def dragEnterEvent(self, event):
        mime = event.mimeData() if event is not None else None
        if mime is not None and mime.hasUrls():
            for url in mime.urls():
                if url.isLocalFile():
                    local = url.toLocalFile()
                    if local and Path(local).exists():
                        event.acceptProposedAction()
                        return
        super().dragEnterEvent(event)

    def dropEvent(self, event):
        mime = event.mimeData() if event is not None else None
        if mime is not None and mime.hasUrls():
            for url in mime.urls():
                if url.isLocalFile():
                    local = url.toLocalFile()
                    if local and Path(local).exists():
                        self.open_external_path(local)
                        event.acceptProposedAction()
                        return
        super().dropEvent(event)

    def handle_reload(self):
        """Reload the dataset for the currently active tab (1D or 2D)."""
        tabs = getattr(self, "MainTabs", None)
        current_tab_idx = tabs.currentIndex() if tabs is not None else 0
        if current_tab_idx == 1:
            self.twoD_reload_data()
        else:
            self.reload_data()

    def eventFilter(self, obj, event):
        try:
            if event is not None and event.type() == QEvent.Type.KeyPress:
                key = event.key()
                if key in (Qt.Key.Key_Up, Qt.Key.Key_Down):
                    focus_w = QApplication.focusWidget()
                    from PyQt6.QtWidgets import (
                        QAbstractSpinBox,
                        QComboBox,
                        QLineEdit,
                        QPlainTextEdit,
                        QTextEdit,
                    )

                    if focus_w is not None and isinstance(
                        focus_w, (QLineEdit, QTextEdit, QPlainTextEdit, QAbstractSpinBox, QComboBox)
                    ):
                        return False

                    lst_1d = getattr(self, "PP_datafolderlist_lst", None)
                    lst_2d = getattr(self, "twoD_datafolderlist_lst", None)
                    if obj in (lst_1d, lst_2d):
                        tabs = getattr(self, "MainTabs", None)
                        current_tab_idx = tabs.currentIndex() if tabs is not None else 0
                        if current_tab_idx in (0, 1):
                            if self._navigate_dataset_browser(forward=(key == Qt.Key.Key_Down)):
                                return True
        except Exception:
            pass
        return False

    def keyPressEvent(self, event):
        key = event.key()
        if key in (Qt.Key.Key_Up, Qt.Key.Key_Down):
            focus_w = QApplication.focusWidget()
            from PyQt6.QtWidgets import (
                QAbstractSpinBox,
                QComboBox,
                QLineEdit,
                QPlainTextEdit,
                QTextEdit,
            )

            if focus_w is not None and isinstance(
                focus_w, (QLineEdit, QTextEdit, QPlainTextEdit, QAbstractSpinBox, QComboBox)
            ):
                super().keyPressEvent(event)
                return

            tabs = getattr(self, "MainTabs", None)
            current_tab_idx = tabs.currentIndex() if tabs is not None else 0
            if current_tab_idx in (0, 1):
                if self._navigate_dataset_browser(forward=(key == Qt.Key.Key_Down)):
                    event.accept()
                    return

        super().keyPressEvent(event)

    def _navigate_dataset_browser(self, forward: bool) -> bool:
        """Navigate to the next/previous dataset item in the active tab's browser list."""
        tabs = getattr(self, "MainTabs", None)
        current_tab_idx = tabs.currentIndex() if tabs is not None else 0

        if current_tab_idx == 0:
            lst = getattr(self, "PP_datafolderlist_lst", None)
            model = getattr(self, "_folder_model", None)
        elif current_tab_idx == 1:
            lst = getattr(self, "twoD_datafolderlist_lst", None)
            model = getattr(self, "_twoD_folder_model", None)
        else:
            return False

        if lst is None or model is None or model.rowCount() == 0:
            return False

        curr_index = lst.currentIndex()
        curr_row = curr_index.row() if curr_index.isValid() else -1

        if forward:
            start_row = curr_row + 1 if curr_row >= 0 else 0
            step = 1
            stop_row = model.rowCount()
        else:
            start_row = curr_row - 1 if curr_row >= 0 else model.rowCount() - 1
            step = -1
            stop_row = -1

        target_row = None
        # First pass: look for non-directory dataset item
        for r in range(start_row, stop_row, step):
            item = model.item(r)
            if item is not None and item.isEnabled():
                is_dir = item.data(Qt.ItemDataRole.UserRole + 2)
                if not is_dir:
                    target_row = r
                    break

        # Fallback pass: any enabled item if no non-dir dataset found
        if target_row is None:
            for r in range(start_row, stop_row, step):
                item = model.item(r)
                if item is not None and item.isEnabled():
                    target_row = r
                    break

        if target_row is not None and target_row != curr_row:
            new_index = model.index(target_row, 0)
            lst.setCurrentIndex(new_index)
            lst.scrollTo(new_index)
            return True

        return False

    @staticmethod
    def _load_project_settings():
        """Load the project settings.toml so data_dir/profile/... are active."""
        try:
            pm.load_settings()
        except Exception:
            logger.warning(
                "Could not load settings.toml; the built-in defaults are used.", exc_info=True
            )

    def _apply_tab_theme(self):
        """Apply a dark tab style sheet to MainTabs when the palette is dark.

        The .ui ships a light tab gradient with no text colour; in dark mode that
        is unreadable, so override it at runtime. Light mode keeps the .ui style.
        """
        from .theme import dark_tab_stylesheet, is_dark_palette

        tabs = getattr(self, "MainTabs", None)
        if tabs is not None:
            if not hasattr(self, "_light_tab_stylesheet"):
                self._light_tab_stylesheet = tabs.styleSheet()
            if is_dark_palette():
                tabs.setStyleSheet(dark_tab_stylesheet())
            else:
                tabs.setStyleSheet(self._light_tab_stylesheet)

    def _apply_icons(self):
        """Restore the window, toolbar-button, and menu-action icons for the active theme."""
        from PyQt6.QtCore import QSize
        from PyQt6.QtGui import QIcon

        from .console import load_app_icon
        from .theme import is_dark_palette

        dark = is_dark_palette()
        app_icon = load_app_icon(_ICON_DIR / "pymorgan.ico", _ICON_DIR / "pirate-hat.png")
        if not app_icon.isNull():
            self.setWindowIcon(app_icon)
        btn_icons = _BUTTON_ICONS_DARK if dark else _BUTTON_ICONS
        for name, fname in btn_icons.items():
            widget = getattr(self, name, None)
            path = _resolve_icon_path(fname, dark=dark)
            if widget is not None and path.exists() and hasattr(widget, "setIcon"):
                widget.setIcon(QIcon(str(path)))
                widget.setIconSize(QSize(20, 20))
        act_icons = _ACTION_ICONS_DARK if dark else _ACTION_ICONS
        for name, fname in act_icons.items():
            action = getattr(self, name, None)
            path = _resolve_icon_path(fname, dark=dark)
            if action is not None and path.exists() and hasattr(action, "setIcon"):
                action.setIcon(QIcon(str(path)))

    # ----------------------------------------------------------------- #
    #                              Wiring                               #
    # ----------------------------------------------------------------- #
    def _wire(self):
        combo = getattr(self, "PP_datatype_cbx", None)
        if combo is not None:
            default_type = getattr(pm.get_settings(), "default_oneD_datatype", "PDAT")
            populate_datatype_combo(combo, pm.available_loaders(), default_type)

        # Dataset browser: root folder (typed or selected) + a list of files
        # matching the selected data type's extension.
        self._folder_model = QStandardItemModel(self)
        lst = getattr(self, "PP_datafolderlist_lst", None)
        if lst is not None:
            lst.setModel(self._folder_model)
            # Load on selection change: single click AND arrow-key navigation.
            lst.selectionModel().currentChanged.connect(self._on_dataset_activated)
            # Double-click enters a folder ([..]/[name]); datasets load on selection.
            lst.doubleClicked.connect(self._on_item_double_clicked)
            lst.installEventFilter(self)
        if combo is not None:
            combo.currentTextChanged.connect(self.refresh_dataset_list)
        self._connect_text("RootDir_field", self._on_rootdir_changed)
        self._connect("RefreshDir_btn", self._force_refresh_dataset_lists)
        self._connect("UpDir_btn", self._go_up_dir)
        self._connect("GoToToday_btn", self._go_to_today)
        self._connect("BrowseRootdir_btn", self.browse_rootdir)

        # Store references for Phasing/FT tab hide/show
        self._twoD_phasingft_tab_widget = getattr(self, "twoD_phasingft_tab", None)
        self._twoD_phasingft_tab_title = ""
        subtabs = getattr(self, "twoD_subtabs", None)
        if subtabs is not None and self._twoD_phasingft_tab_widget is not None:
            for i in range(subtabs.count()):
                if subtabs.widget(i) == self._twoD_phasingft_tab_widget:
                    self._twoD_phasingft_tab_title = subtabs.tabText(i)
                    break

        # 2D dataset browser model & list
        self._twoD_folder_model = QStandardItemModel(self)
        lst_2d = getattr(self, "twoD_datafolderlist_lst", None)
        if lst_2d is not None:
            lst_2d.setModel(self._twoD_folder_model)
            lst_2d.selectionModel().currentChanged.connect(self._on_twoD_dataset_activated)
            lst_2d.doubleClicked.connect(self._on_twoD_item_double_clicked)
            lst_2d.installEventFilter(self)

        # Wire up 2D tab (VPT2_SIM is gated behind the hidden enable_vpt2 flag)
        combo_2d = getattr(self, "twoD_datatype_cbx", None)
        if combo_2d is not None:
            default_type_2d = getattr(pm.get_settings(), "default_twoD_datatype", "P2DAT")
            loaders_2d = [
                n
                for n in pm.twoD.available_map_loaders()
                if self._vpt2_mode_enabled() or n != "VPT2_SIM"
            ]
            if not self._vpt2_mode_enabled() and default_type_2d == "VPT2_SIM":
                default_type_2d = "P2DAT"
            populate_datatype_combo(combo_2d, loaders_2d, default_type_2d)
            combo_2d.currentTextChanged.connect(self._on_twoD_datatype_changed)
            self._on_twoD_datatype_changed(combo_2d.currentText())

        # Set t2 delay field title
        delay_lbl = getattr(self, "twoD_t2delay_lbl", None)
        if delay_lbl is not None:
            delay_lbl.setText("t2 delay")

        # Set gap spacing in selectors layout
        selectors_layout = getattr(self, "twoD_selectors_layout", None)
        if selectors_layout is not None:
            selectors_layout.setSpacing(6)

        # Wire "Apply and reprocess" button and live shot-rotation spinner in Phasing/FT sub-tab
        self._connect("twoD_apply_reprocess_btn", self.twoD_reprocess_data)
        _shot_rot = getattr(self, "twoD_shot_rotation", None)
        if _shot_rot is not None:
            _shot_rot.setKeyboardTracking(False)
            _shot_rot.valueChanged.connect(self._on_twoD_shot_rotation_changed)

        self._twoD_delay_model = QStandardItemModel(self)
        lst_delays = getattr(self, "twoD_t2delay_lst", None)
        if lst_delays is not None:
            lst_delays.setModel(self._twoD_delay_model)
            lst_delays.selectionModel().currentChanged.connect(self._on_twoD_delay_activated)

        self._connect("twoD_reloadData_btn", self.twoD_reload_data)

        # Connect scatter delay subtraction widgets
        _scat_chk = getattr(self, "twoD_sub_scat_chk", None)
        if _scat_chk is not None:
            _scat_chk.toggled.connect(self._on_twoD_scat_controls_changed)
        _scat_delay = getattr(self, "twoD_sub_scat_delay", None)
        if _scat_delay is not None:
            _scat_delay.valueChanged.connect(self._on_twoD_scat_controls_changed)

        # Initialize Phasing/FT tab visibility
        if combo_2d is not None:
            self._on_twoD_datatype_changed(combo_2d.currentText())

        # Connect overlay checkbox and place "Include PSA" beside it on the same row
        # so the 2D Process panel does not gain extra vertical height.
        self._twoD_psa_kwargs: dict | None = None
        _include_ftir = getattr(self, "twoD_include_ftir_chk", None)
        if _include_ftir is not None:
            _include_ftir.toggled.connect(self._on_twoD_include_ftir_toggled)
            _parent_w = _include_ftir.parentWidget()
            _parent_lay = _parent_w.layout() if _parent_w is not None else None
            if _parent_lay is not None and not hasattr(self, "twoD_include_psa_chk"):
                from PyQt6.QtWidgets import QCheckBox, QGridLayout, QHBoxLayout

                self.twoD_include_psa_chk = QCheckBox("Include PSA", _parent_w)
                self.twoD_include_psa_chk.setToolTip(
                    "Show Pump Slice Amplitude (PSA) of the active t\u2082 delay in the top marginal panel"
                )
                self.twoD_include_psa_chk.toggled.connect(self._on_twoD_include_psa_toggled)
                if isinstance(_parent_lay, QGridLayout):
                    _norm_chk = getattr(self, "twoD_normalise_chk", None)
                    _parent_lay.removeWidget(_include_ftir)
                    if _norm_chk is not None:
                        _parent_lay.removeWidget(_norm_chk)
                    _row_lay = QHBoxLayout()
                    _row_lay.setContentsMargins(0, 0, 0, 0)
                    _row_lay.setSpacing(6)
                    _row_lay.addWidget(_include_ftir)
                    _row_lay.addWidget(self.twoD_include_psa_chk)
                    if _norm_chk is not None:
                        _row_lay.addWidget(_norm_chk)
                    _row_lay.addStretch(1)
                    _parent_lay.addLayout(_row_lay, 2, 0, 1, 2)
                else:
                    _parent_lay.addWidget(self.twoD_include_psa_chk)

        # Connect probe autocalibration checkbox
        _auto_cal_chk = getattr(self, "twoD_auto_cal_chk", None)
        if _auto_cal_chk is not None:
            _auto_cal_chk.toggled.connect(self._on_twoD_auto_cal_toggled)

        # Connect 1D & 2D sample info "show all available info" toggles and pop-up buttons
        _pp_show_all_chk = getattr(self, "PP_show_all_info_chk", None)
        if _pp_show_all_chk is not None:
            _pp_show_all_chk.setVisible(False)
            _pp_show_all_chk.toggled.connect(self._update_sample_info)
        _pp_popup_btn = getattr(self, "PP_sampleInfo_popup_btn", None)
        if _pp_popup_btn is not None:
            _pp_popup_btn.clicked.connect(lambda *_: self._show_sample_info_popup("1D"))

        _show_all_info_chk = getattr(self, "twoD_show_all_info_chk", None)
        if _show_all_info_chk is not None:
            _show_all_info_chk.setVisible(False)
            _show_all_info_chk.toggled.connect(self._update_twoD_sample_info)
        _twoD_popup_btn = getattr(self, "twoD_sampleInfo_popup_btn", None)
        if _twoD_popup_btn is not None:
            _twoD_popup_btn.clicked.connect(lambda *_: self._show_sample_info_popup("2D"))

        self._connect("twoD_contour_btn", lambda: self._plot_twoD_cut("contour"))
        self._connect("twoD_kinetics_btn", self._on_twoD_kinetics_clicked)
        self._connect("twoD_surf_btn", lambda: self._plot_twoD_cut("surface"))
        self._connect("twoD_slices_btn", self._on_twoD_slices_clicked)
        self._connect("twoD_PlotScanContours_btn", self._twoD_plot_scan_contours)
        self._connect("twoD_RecalcAvg_btn", self._twoD_recalc_average)
        self._connect("twoD_spectral_diffusion_btn", self._on_twoD_spectral_diffusion_clicked)
        self._connect("twoD_timedomain_fit_btn", self._on_twoD_timedomain_fit_clicked)
        self._connect("twoD_make_gif_btn", self._on_twoD_make_gif_clicked)
        self._connect("twoD_save_probe_cal_btn", self._twoD_save_probe_cal)
        self._connect("twoD_apply_changes_btn", self.twoD_reprocess_data)
        self._connect("twoD_PC_sync", self._on_twoD_sync_limits)

        # Wire up subtabs currentChanged
        _subtabs = getattr(self, "twoD_subtabs", None)
        if _subtabs is not None:
            _subtabs.currentChanged.connect(self._on_twoD_subtabs_changed)
        _proc_scroll = getattr(self, "twoD_processplot_scroll", None)
        if _proc_scroll is not None:
            _proc_scroll.viewport().setAutoFillBackground(False)

        self._connect("PP_reloadData_btn", self.reload_data)
        self._connect("PP_CtrPlot_btn", lambda: self._plot_cut("contour"))
        self._connect("PP_SurfPlot_btn", lambda: self._plot_cut("surface"))
        self._connect("PP_trSpecPlot_btn", lambda: self._plot_cut("spectra"))
        self._connect("PP_kineticsPlot_btn", lambda: self._plot_cut("kinetics"))
        self._connect("PP_ScanKinetics_btn", lambda: self._plot_scan_cut("kinetics"))
        self._connect("PP_ScanSpectra_btn", lambda: self._plot_scan_cut("spectra"))
        self._connect("PP_RecalcAvg_btn", self._recalc_average)
        self._connect("PP_plotBkg_btn", self._plot_background)
        self._connect("PP_plotNoise_btn", self._plot_noise)
        self._connect("PP_plotCounts_btn", self._plot_counts)
        self._connect("PP_fitChirp_btn", self._fit_chirp)
        self._connect("PP_loadChirpCorr_btn", self._load_chirp_corr)
        self._connect("PP_subtractSolvent_btn", self._subtract_solvent)
        self._connect("PP_subtractShockwave_btn", self._subtract_shockwave)
        self._connect("PP_advScatter_btn", self._advanced_scatter_removal)
        self._connect("PP_maskProbe_btn", self._mask_probe_region)
        self._connect("PP_shiftT0_btn", self._shift_t0)
        self._connect("PP_LoadSSabs_btn", lambda _=False: self._load_steady_state("absorption"))
        self._connect("PP_LoadSSem_btn", lambda _=False: self._load_steady_state("emission"))
        self._connect("PP_ShowSSbutton", self._show_steady_state)
        self._connect("PP_ClearSSbutton", self._clear_steady_state)

        # Background-subtraction controls re-render the embedded preview. The
        # tmin/tmax limits recompute only on commit (Enter / focus-out), where the
        # entered value is first snapped to the nearest delay; the checkbox is live.
        for _name in ("PP_bkg_tmin", "PP_bkg_tmax"):
            _box = getattr(self, _name, None)
            if _box is not None and hasattr(_box, "editingFinished"):
                _box.editingFinished.connect(self._on_bkg_limit_entered)
        _sub = getattr(self, "PP_SubtactBkg_chk", None)
        if _sub is not None and hasattr(_sub, "toggled"):
            _sub.toggled.connect(self._on_bkg_controls_changed)

        self._filter_shortcut = QShortcut(QKeySequence("Ctrl+F"), self)
        self._filter_shortcut.activated.connect(self._focus_dataset_filter)

        _quick = getattr(self, "PP_QuickPlots_chk", None)
        if _quick is not None and hasattr(_quick, "toggled"):
            _quick.blockSignals(True)
            _quick.setChecked(bool(pm.get_settings().quick_plots))
            _quick.blockSignals(False)
            _quick.toggled.connect(self._on_quick_plots_toggled)

        tabs = getattr(self, "MainTabs", None)
        if tabs is not None:
            tabs.currentChanged.connect(self._on_main_tabs_changed)
            self._on_main_tabs_changed(tabs.currentIndex())

    def _connect(self, name: str, slot):
        widget = getattr(self, name, None)
        if widget is not None and hasattr(widget, "clicked"):
            widget.clicked.connect(slot)

    def _connect_text(self, name: str, slot):
        widget = getattr(self, name, None)
        if widget is not None and hasattr(widget, "editingFinished"):
            widget.editingFinished.connect(slot)

    def _on_quick_plots_toggled(self, checked: bool):
        """Toggle quick_plots setting and refresh preview."""
        pm.update_settings(quick_plots=checked)
        self._rerender_preview()

    # ----------------------------------------------------------------- #
    #                              Menus                                #
    # ----------------------------------------------------------------- #
    def _build_menus(self):
        """Connect the menu actions defined in the .ui to their handlers.

        The actions, shortcuts, separators and menu structure now live in
        ``main_window.ui``; here we wire each action (bound by objectName
        via ``uic.loadUi`` or compiled UI) to its slot.
        """
        wiring = {
            # File
            "actionOpen": self.open_file,
            "actionReload": self.handle_reload,
            "actionSetRoot": self.browse_rootdir,
            "actionToday": self._go_to_today,
            "actionLoadSpectrum": self._load_spectrum,
            "actionLoadAbsorption": lambda _=False: self._load_steady_state("absorption"),
            "actionLoadEmission": lambda _=False: self._load_steady_state("emission"),
            "actionPlotSteadyState": self._show_steady_state,
            "actionClearSteadyState": self._clear_steady_state,
            "actionExportFigure": self._export_figure,
            "actionExportData": self._export_data,
            "actionExportPDAT": self._export_pdat,
            "actionExportP2DAT": self._export_p2dat,
            "actionQuit": self.close,
            # Pre-processing
            "actionShiftT0": self._shift_t0,
            "actionCropDataset": self._crop_dataset,
            "actionFitChirp": self._fit_chirp,
            "actionLoadChirpCorr": self._load_chirp_corr,
            "actionEmbedProbeCalH5": self._embed_calibrated_probe_in_h5,
            "actionAdvancedScatterRemoval": self._advanced_scatter_removal,
            "actionSubtractShockwave": self._subtract_shockwave,
            "actionTimeDerivative": self._calculate_time_derivative,
            "actionStitchWavelength": self._stitch_wavelength,
            "actionStitchTimescale": self._stitch_timescale,
            # Analysis
            "actionSVD": self._run_svd,
            "actionAnisotropy": self._calculate_anisotropy,
            "actionTwoDGaussianFit": self._open_2d_gaussian_fit_dialog,
            "actionTwoDSubtraction": self._open_2d_subtraction_dialog,
            "actionTwoDIntegralDynamics": self._open_2d_integral_dynamics_dialog,
            "actionTwoDSpectralDiffusion": self._on_twoD_spectral_diffusion_clicked,
            "actionTwoDMakeGif": self._on_twoD_make_gif_clicked,
            "actionSendToPyRATE": self._send_to_pyrate_ta,
            "actionLaunchPyRATE": self._launch_pyrate_ta,
            # View
            "actionSettings": self._open_settings_dialog,
            "actionRestoreWindowSize": self._restore_default_window_size,
            # Help
            "actionManual": self._open_manual,
            "actionAbout": self._about,
        }
        for name, slot in wiring.items():
            action = getattr(self, name, None)
            if action is not None:
                action.triggered.connect(slot)

        menu_export = getattr(self, "menuExport", None)
        if menu_export is not None and not hasattr(self, "actionExportHDF5"):
            from PyQt6.QtGui import QAction

            act_h5 = QAction("Export HDF5 (.h5)...", self)
            act_h5.setToolTip("Export the active 1D or 2D dataset in FAIR/NeXus HDF5 format")
            act_h5.triggered.connect(self._export_hdf5)
            menu_export.addAction(act_h5)
            self.actionExportHDF5 = act_h5

            act_glot = QAction("Export Glotaran (.ascii / .nc)...", self)
            act_glot.setToolTip(
                "Export the active 1D dataset to Glotaran ASCII or NetCDF4 (.nc)"
            )
            act_glot.triggered.connect(self._export_glotaran)
            menu_export.addAction(act_glot)
            self.actionExportGlotaran = act_glot
            self._update_export_actions_state()

        menu_2d = getattr(self, "menuTwoDAnalysis", None)
        if menu_2d is not None and not hasattr(self, "actionVpt2Simulator"):
            act_sim = QAction("Simulate 2D-IR from VPT2 Eigenstates...", self)
            act_sim.setShortcut(QKeySequence("Ctrl+Shift+M"))
            act_sim.setToolTip(
                "Synthesise 2D-IR spectra on the fly from ORCA_2DIR eigenstates.json / .2dir.toml recipes"
            )
            act_sim.triggered.connect(lambda _=False: self._open_vpt2_sim_dialog())
            sep = menu_2d.addSeparator()
            menu_2d.addAction(act_sim)
            self._vpt2_menu_separator = sep
            self.actionVpt2Simulator = act_sim
            self._sync_vpt2_ui_visibility()

        menu_help = getattr(self, "menuHelp", None)
        if menu_help is not None and not hasattr(self, "actionCheckUpdates"):
            about_act = getattr(self, "actionAbout", None)

            act_sphinx = QAction("Web Documentation (Sphinx)...", self)
            act_sphinx.setShortcut(QKeySequence("Ctrl+F1"))
            act_sphinx.setToolTip(
                "Open the interactive PyData Sphinx HTML documentation (local build or GitHub Pages)"
            )
            act_sphinx.triggered.connect(self._open_sphinx_docs)
            if about_act is not None:
                menu_help.insertAction(about_act, act_sphinx)
            else:
                menu_help.addAction(act_sphinx)
            self.actionSphinxDocs = act_sphinx

            act_upd = QAction("Check for Updates (Release / Bleeding Edge)...", self)
            act_upd.setToolTip(
                "Check GitHub for new releases or sync bleeding-edge updates from the main branch"
            )
            act_upd.triggered.connect(self._check_for_updates)
            if about_act is not None:
                menu_help.insertAction(about_act, act_upd)
                menu_help.insertSeparator(about_act)
            else:
                menu_help.addAction(act_upd)
            self.actionCheckUpdates = act_upd

        # Backward compatibility alias for legacy references to menuSpectra
        if not hasattr(self, "menuSpectra") or self.menuSpectra is None:
            self.menuSpectra = getattr(self, "menuPreProcessing", None)

        if hasattr(self, "actionReload") and self.actionReload is not None:
            self.actionReload.setShortcut(QKeySequence(Qt.Key.Key_F5))

        self._build_workflow_menus()

    def _build_workflow_menus(self):
        """Inject File workflow actions (Recent Folders, Batch, Sessions) and Edit menu."""
        menu_file = getattr(self, "menuFile", None)
        if menu_file is not None and not hasattr(self, "menuRecentFolders"):
            ss_menu = getattr(self, "menuSteadyState", None)
            anchor = ss_menu.menuAction() if ss_menu is not None else getattr(self, "actionQuit", None)

            self.menuRecentFolders = QMenu("Recent Folders", self)
            if anchor is not None:
                menu_file.insertMenu(anchor, self.menuRecentFolders)
                menu_file.insertSeparator(anchor)
            else:
                menu_file.addMenu(self.menuRecentFolders)

            self.actionOpenProject = QAction("Open Project (.pmproj)...", self)
            self.actionOpenProject.triggered.connect(self._open_project_dialog)

            self.actionSaveProject = QAction("Save Project", self)
            self.actionSaveProject.setShortcut(QKeySequence("Ctrl+S"))
            self.actionSaveProject.triggered.connect(self._save_project)

            self.actionSaveProjectAs = QAction("Save Project As...", self)
            self.actionSaveProjectAs.setShortcut(QKeySequence("Ctrl+Shift+S"))
            self.actionSaveProjectAs.triggered.connect(self._save_project_as)

            self.actionBatchProcess = QAction("Batch Process Folder...", self)
            self.actionBatchProcess.triggered.connect(self._open_batch_dialog)

            for act in (
                self.actionOpenProject,
                self.actionSaveProject,
                self.actionSaveProjectAs,
            ):
                if anchor is not None:
                    menu_file.insertAction(anchor, act)
                else:
                    menu_file.addAction(act)
            if anchor is not None:
                menu_file.insertSeparator(anchor)
                menu_file.insertAction(anchor, self.actionBatchProcess)
                menu_file.insertSeparator(anchor)
            else:
                menu_file.addAction(self.actionBatchProcess)

            self._rebuild_recent_dirs_menu()

        menubar = self.menuBar() if hasattr(self, "menuBar") else None
        preproc_menu = getattr(self, "menuPreProcessing", None)
        if menubar is not None and not hasattr(self, "menuEdit"):
            self.menuEdit = QMenu("&Edit", self)
            if preproc_menu is not None:
                menubar.insertMenu(preproc_menu.menuAction(), self.menuEdit)
            else:
                menubar.addMenu(self.menuEdit)

            self.actionUndo = QAction("Undo", self)
            self.actionUndo.setShortcut(QKeySequence("Ctrl+Z"))
            self.actionUndo.triggered.connect(self._edit_undo)

            self.actionRedo = QAction("Redo", self)
            self.actionRedo.setShortcuts([QKeySequence("Ctrl+Shift+Z"), QKeySequence("Ctrl+Y")])
            self.actionRedo.triggered.connect(self._edit_redo)

            self.actionResetToRaw = QAction("Reset Dataset to Raw", self)
            self.actionResetToRaw.triggered.connect(self._edit_reset_to_raw)

            self.actionProcessingHistory = QAction("Processing History...", self)
            self.actionProcessingHistory.triggered.connect(self._open_processing_history_dialog)

            self.actionCopyPythonScript = QAction("Copy Python Script to Clipboard", self)
            self.actionCopyPythonScript.triggered.connect(self._copy_python_script)

            self.actionExportPythonScript = QAction("Export Python Script (.py)...", self)
            self.actionExportPythonScript.triggered.connect(self._export_python_script)

            self.menuEdit.addAction(self.actionUndo)
            self.menuEdit.addAction(self.actionRedo)
            self.menuEdit.addSeparator()
            self.menuEdit.addAction(self.actionResetToRaw)
            self.menuEdit.addAction(self.actionProcessingHistory)
            self.menuEdit.addSeparator()
            self.menuEdit.addAction(self.actionCopyPythonScript)
            self.menuEdit.addAction(self.actionExportPythonScript)

    def _rebuild_recent_dirs_menu(self):
        """Populate File -> Recent Folders submenu from ``settings.recent_dirs``."""
        menu = getattr(self, "menuRecentFolders", None)
        if menu is None:
            return
        menu.clear()
        dirs = list(getattr(pm.get_settings(), "recent_dirs", []) or [])
        if not dirs:
            empty_act = QAction("(Empty)", self)
            empty_act.setEnabled(False)
            menu.addAction(empty_act)
        else:
            for d in dirs:
                act = QAction(str(d), self)
                act.triggered.connect(lambda _=False, path=str(d): self._open_recent_dir(path))
                menu.addAction(act)
        menu.addSeparator()
        clear_act = QAction("Clear Recent", self)
        clear_act.setEnabled(bool(dirs))
        clear_act.triggered.connect(self._clear_recent_dirs)
        menu.addAction(clear_act)

    def _open_recent_dir(self, folder_path: str):
        if not Path(folder_path).is_dir():
            QMessageBox.warning(self, "Recent Folder Missing", f"Folder no longer exists:\n{folder_path}")
            return
        if hasattr(self, "RootDir_field") and self.RootDir_field is not None:
            self.RootDir_field.setText(folder_path)
            self._on_rootdir_changed()

    def _clear_recent_dirs(self):
        pm.settings.clear_recent_dirs()
        self._sync_rootdir_completer()
        self._rebuild_recent_dirs_menu()

    def _active_history_dataset(self):
        tabs = getattr(self, "MainTabs", None)
        idx = tabs.currentIndex() if tabs is not None else 0
        if idx == 1:
            return getattr(self, "twoD_dataset", None)
        if idx == 0:
            return getattr(self, "dataset", None)
        return None

    def _update_edit_menu_state(self):
        if not hasattr(self, "actionUndo"):
            return
        ds = self._active_history_dataset()
        hist = getattr(ds, "_history", None) if ds is not None else None
        can_undo = bool(ds is not None and getattr(ds, "can_undo", False))
        can_redo = bool(ds is not None and getattr(ds, "can_redo", False))
        has_steps = bool(ds is not None and getattr(ds, "history", []))

        undo_lbl = hist.undo_label if hist is not None else ""
        redo_lbl = hist.redo_label if hist is not None else ""
        self.actionUndo.setText(f"Undo {undo_lbl}" if (can_undo and undo_lbl) else "Undo")
        self.actionUndo.setEnabled(can_undo)
        self.actionRedo.setText(f"Redo {redo_lbl}" if (can_redo and redo_lbl) else "Redo")
        self.actionRedo.setEnabled(can_redo)
        self.actionResetToRaw.setEnabled(has_steps)
        self.actionProcessingHistory.setEnabled(ds is not None)
        self.actionCopyPythonScript.setEnabled(ds is not None)
        self.actionExportPythonScript.setEnabled(ds is not None)

    def _sync_active_history_ui(self, ds):
        if ds is None:
            return
        if ds is getattr(self, "twoD_dataset", None):
            self._sync_twoD_ui_after_history_change()
        else:
            self._sync_oneD_ui_after_history_change()

    def _edit_undo(self):
        ds = self._active_history_dataset()
        if ds is None or not getattr(ds, "can_undo", False):
            return
        if ds.undo():
            self._sync_active_history_ui(ds)

    def _edit_redo(self):
        ds = self._active_history_dataset()
        if ds is None or not getattr(ds, "can_redo", False):
            return
        if ds.redo():
            self._sync_active_history_ui(ds)

    def _edit_reset_to_raw(self):
        ds = self._active_history_dataset()
        if ds is None:
            return
        ds.reset_to_raw()
        self._sync_active_history_ui(ds)

    def _open_processing_history_dialog(self):
        ds = self._active_history_dataset()
        if ds is None:
            return
        from .history_dialog import ProcessingHistoryDialog

        dlg = ProcessingHistoryDialog(
            ds,
            self,
            on_reverted=lambda: self._sync_active_history_ui(ds),
            default_dir=self._rootdir_text(),
        )
        dlg.exec()
        self._update_edit_menu_state()

    def _copy_python_script(self):
        ds = self._active_history_dataset()
        if ds is None or not hasattr(ds, "to_python_script"):
            return
        script = ds.to_python_script()
        cb = QApplication.clipboard()
        if cb is not None:
            cb.setText(script)
        self.statusBar().showMessage("Copied reproducible Python script to clipboard.")

    def _export_python_script(self):
        ds = self._active_history_dataset()
        if ds is None or not hasattr(ds, "to_python_script"):
            return
        src = getattr(ds, "source", None)
        default_path = str(Path(src).with_suffix(".py")) if src else str(Path(self._rootdir_text() or ".") / "reproduce.py")
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Export Python Script",
            default_path,
            "Python Scripts (*.py);;All Files (*)",
        )
        if not path:
            return
        Path(path).write_text(ds.to_python_script(), encoding="utf-8")
        self.statusBar().showMessage(f"Saved Python script to {path}")

    def _open_batch_dialog(self, recipe_path: str | Path | None = None):
        from .batch_dialog import BatchProcessDialog

        default_dir = self._rootdir_text()
        if not default_dir and recipe_path is not None:
            default_dir = str(Path(recipe_path).parent)
        dlg = BatchProcessDialog(
            self,
            active_dataset=self._active_history_dataset(),
            default_dir=default_dir,
            initial_recipe=recipe_path,
        )
        dlg.exec()

    def open_recipe(self, path: str | Path) -> None:
        """Open the batch processing dialog pre-loaded with a ``.pmrecipe.toml`` file."""
        self._open_batch_dialog(recipe_path=Path(path))

    def _set_project_dirty(self, dirty: bool):
        self._project_dirty = bool(dirty)
        base = getattr(self, "_base_window_title", "PyMORGAN")
        proj = getattr(self, "_current_project_path", None)
        suffix = f" - {Path(proj).name}" if proj is not None else ""
        star = "*" if self._project_dirty else ""
        self.setWindowTitle(f"{base}{suffix}{star}")

    def _interactive_relocate_path(self, role: str, missing_path: Path) -> Path | None:
        msg = QMessageBox(self)
        msg.setWindowTitle("Missing Project File")
        msg.setIcon(QMessageBox.Icon.Warning)
        msg.setText(f"Could not locate {role}:\n{missing_path}")
        btn_relocate = msg.addButton("Relocate...", QMessageBox.ButtonRole.AcceptRole)
        msg.addButton("Skip", QMessageBox.ButtonRole.RejectRole)
        msg.exec()
        if msg.clickedButton() is not btn_relocate:
            return None
        if role == "root_dir":
            chosen = QFileDialog.getExistingDirectory(self, f"Relocate {role}", str(missing_path.parent))
        else:
            chosen, _ = QFileDialog.getOpenFileName(self, f"Relocate {role}", str(missing_path.parent), "All Files (*)")
        return Path(chosen) if chosen else None

    def open_project(
        self,
        path: str | Path,
        *,
        relocate_callback=None,
        interactive: bool = True,
    ) -> list[str]:
        """Load and restore a ``.pmproj`` session file."""
        from ..project import ProjectSession

        cb = relocate_callback if relocate_callback is not None else (
            self._interactive_relocate_path if interactive else None
        )
        session = ProjectSession.load(path)
        warnings_list = session.apply_to_main_window(self, relocate_callback=cb)
        if warnings_list:
            self.statusBar().showMessage(
                f"Opened project {Path(path).name} ({len(warnings_list)} warning(s))"
            )
        else:
            self.statusBar().showMessage(f"Opened project {Path(path).name}")
        return warnings_list

    def _open_project_dialog(self):
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Open Project Session",
            self._rootdir_text(),
            "PyMORGAN Projects (*.pmproj);;All Files (*)",
        )
        if not path:
            return
        try:
            self.open_project(path, interactive=True)
        except Exception as exc:
            QMessageBox.critical(self, "Open Project Failed", str(exc))

    def _save_project(self):
        proj = getattr(self, "_current_project_path", None)
        if proj is None:
            self._save_project_as()
            return
        from ..project import ProjectSession

        target = Path(proj)
        session = ProjectSession.from_main_window(self, base_dir=target.parent)
        session.save(target)
        self._current_project_path = target
        self._set_project_dirty(False)
        self.statusBar().showMessage(f"Saved project to {target}")

    def _save_project_as(self):
        from ..project import ProjectSession

        default_dir = self._rootdir_text() or ""
        default_name = (
            Path(self._current_project_path).name
            if getattr(self, "_current_project_path", None)
            else "session.pmproj"
        )
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Save Project Session As",
            str(Path(default_dir) / default_name) if default_dir else default_name,
            "PyMORGAN Projects (*.pmproj);;All Files (*)",
        )
        if not path:
            return
        target = Path(path)
        if target.suffix.lower() != ".pmproj":
            target = target.with_suffix(".pmproj")
        session = ProjectSession.from_main_window(self, base_dir=target.parent)
        session.save(target)
        self._current_project_path = target
        self._set_project_dirty(False)
        self.statusBar().showMessage(f"Saved project to {target}")

    # --- Menu slots ---------------------------------------------------- #
    def _restore_default_window_size(self):
        """Reset the main window to the default size declared in ``main_window.ui``.

        The window is un-maximised/un-minimised first (resizing a maximised
        window has no visible effect), then resized and re-centred on the
        screen it currently occupies.  The target size is clipped to the
        available screen area to remain usable on low-resolution displays.
        """
        from PyQt6.QtCore import QSize

        default = getattr(self, "_default_size", None)
        if default is None or not default.isValid():
            default = QSize(1100, 880)

        if self.isMaximized() or self.isFullScreen() or self.isMinimized():
            self.showNormal()

        screen = self.screen() or QApplication.primaryScreen()
        width, height = default.width(), default.height()
        if screen is not None:
            available = screen.availableGeometry()
            width = min(width, available.width())
            height = min(height, available.height())

        self.resize(width, height)
        if screen is not None:
            frame = self.frameGeometry()
            frame.moveCenter(screen.availableGeometry().center())
            self.move(frame.topLeft())

    def _open_settings_dialog(self):
        """Show the Aesthetics/Settings panel in a modal dialog.

        Changes take effect immediately (live preview).  "Save permanently"
        writes the current settings to ``settings.toml`` so they are restored
        on the next launch; "Close" keeps them for the current session only.
        """
        from .settings_panel import SettingsPanel

        old_load_single = bool(getattr(pm.get_settings(), "load_single_scans", False))

        dlg = QDialog(self)
        dlg.setWindowTitle("Aesthetics & Settings")
        layout = QVBoxLayout(dlg)
        panel = SettingsPanel(dlg)
        panel.changed.connect(self._rerender_preview)
        layout.addWidget(panel)

        # Force layout update to compute default size hint correctly
        layout.activate()
        hint = dlg.sizeHint()

        # Make the dialog 20% broader and 30% taller than default size hint,
        # but ensure it is at least 550x800 to fully fit all Aesthetics settings.
        width = max(int(hint.width() * 1.2), 550)
        height = max(int(hint.height() * 1.3), 800)

        # Cap the height to 90% of the screen geometry to prevent overflow on low-res screens
        screen = self.screen()
        if screen:
            screen_h = screen.availableGeometry().height()
            height = min(height, int(screen_h * 0.9))

        dlg.resize(width, height)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Close
        )
        # Re-label the Save button so the intent is unambiguous.
        save_btn = buttons.button(QDialogButtonBox.StandardButton.Save)
        save_btn.setText("Save permanently")

        def _save_settings():
            cfg = pm.settings_path()
            try:
                pm.save_settings(cfg)
                self.statusBar().showMessage(f"Settings saved to {cfg}", 4000)
            except Exception as exc:  # noqa: BLE001
                QMessageBox.warning(self, "Save failed", str(exc))

        buttons.accepted.connect(_save_settings)
        buttons.rejected.connect(dlg.reject)
        layout.addWidget(buttons)
        dlg.exec()

        if bool(getattr(pm.get_settings(), "load_single_scans", False)) != old_load_single:
            self.reload_data()
            if getattr(self, "twoD_dataset", None) is not None:
                self.twoD_reload_data()

    def _export_figure(self):
        """Save the embedded preview figure to an image/PDF."""
        if self.dataset is None:
            QMessageBox.information(self, "Export figure", "Load a dataset first.")
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Save figure", "", "PNG (*.png);;PDF (*.pdf);;SVG (*.svg)"
        )
        if not path:
            return
        from .theme import style_figure

        fig = self.PPaxes.figure
        try:
            # Always export on a white background, regardless of the GUI theme,
            # then restore the on-screen (possibly dark) styling.
            style_figure(fig, dark=False)
            fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white", edgecolor="white")
            self.statusBar().showMessage(f"Saved figure to {path}")
        except Exception as exc:
            QMessageBox.warning(self, "Export failed", str(exc))
        finally:
            self._style_preview(self.PPaxes)
            self.PPaxes.canvas.draw_idle()

    def _export_data(self):
        """Export the processed signal (detector 0) as a delays x probe CSV."""
        if self.dataset is None:
            QMessageBox.information(self, "Export data", "Load a dataset first.")
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Export processed data", "", "CSV (*.csv);;All files (*)"
        )
        if not path:
            return
        try:
            z = np.asarray(self.dataset.Z)[:, :, 0]  # [Ndelays x Npixels]
            probe = np.asarray(self.dataset.probe, dtype=float)
            delays = np.asarray(self.dataset.delays, dtype=float)
            table = np.empty((z.shape[0] + 1, z.shape[1] + 1))
            table[0, 0] = np.nan
            table[0, 1:] = probe
            table[1:, 0] = delays
            table[1:, 1:] = z
            np.savetxt(
                path,
                table,
                delimiter=",",
                header="delay\\probe (mOD); first row = probe axis, first col = delays",
            )
            self.statusBar().showMessage(f"Exported data to {path}")
        except Exception as exc:
            QMessageBox.warning(self, "Export failed", str(exc))

    def _export_pdat(self):
        """Export the current 1D dataset as PDAT [+.pdatn (noise) file]."""
        if self.dataset is None:
            QMessageBox.information(self, "Export PDAT", "Load a dataset first.")
            return

        import re

        n_det = getattr(self.dataset, "n_detectors", 1)

        default_dir = self._rootdir_text() or ""
        stem = Path(self._current_path).stem if self._current_path else "dataset"
        if not stem.endswith("_PROCESSED"):
            stem = f"{stem}_PROCESSED"

        if n_det > 1:
            if not re.search(r"_DET\d+", stem, flags=re.IGNORECASE):
                default_name = f"{stem}_DET1.pdat"
            else:
                default_name = f"{stem}.pdat"
        else:
            default_name = f"{stem}.pdat"

        default_path = os.path.join(default_dir, default_name)

        path, _ = QFileDialog.getSaveFileName(
            self, "Export PDAT data", default_path, "PDAT (*.pdat);;All files (*)"
        )
        if not path:
            return
        try:
            exported_paths = self.dataset.to_pdat(path, use_corrected=True)
            msg_path = "\n".join(str(p) for p in exported_paths)
            QMessageBox.information(
                self, "Export complete", f"PDAT file(s) exported at:\n{msg_path}"
            )
            self.statusBar().showMessage(f"Exported PDAT to {exported_paths[0]}")
        except Exception as exc:
            QMessageBox.warning(self, "Export failed", str(exc))

    def _export_p2dat(self):
        """Export the current 2D dataset as a P2DAT file."""
        if self.twoD_dataset is None:
            QMessageBox.information(self, "Export P2DAT", "Load a 2D dataset first.")
            return

        default_dir = self._rootdir_text() or ""
        default_name = "dataset_PROCESSED.p2dat"
        if self._twoD_current_path:
            default_name = Path(self._twoD_current_path).name + "_PROCESSED.p2dat"

        default_path = os.path.join(default_dir, default_name)

        path, _ = QFileDialog.getSaveFileName(
            self, "Export P2DAT data", default_path, "P2DAT (*.p2dat);;All files (*)"
        )
        if not path:
            return
        try:
            Z = np.asarray(self.twoD_dataset.Z)
            pump = np.asarray(self.twoD_dataset.pump)
            probe = np.asarray(self.twoD_dataset.probe)
            delays = np.asarray(self.twoD_dataset.delays)

            PUMP, PROBE = np.meshgrid(pump, probe, indexing="ij")
            pump_flat = PUMP.ravel(order="F")
            probe_flat = PROBE.ravel(order="F")

            n_rows = len(pump_flat) + 1
            n_cols = 2 + len(delays)

            out = np.zeros((n_rows, n_cols))
            out[0, 0] = 0.0
            out[0, 1] = 0.0
            out[0, 2:] = delays
            out[1:, 0] = pump_flat
            out[1:, 1] = probe_flat

            for i in range(len(delays)):
                out[1:, 2 + i] = Z[:, :, i].ravel(order="F")

            np.savetxt(path, out, delimiter=",", fmt="%.18g")

            QMessageBox.information(self, "Export complete", f"P2DAT file exported at: {path}")
            self.statusBar().showMessage(f"Exported P2DAT to {path}")
        except Exception as exc:
            QMessageBox.warning(self, "Export failed", str(exc))

    def _export_hdf5(self):
        """Export the active 1D or 2D dataset as a FAIR/NeXus HDF5 (.h5) file."""
        tabs = getattr(self, "MainTabs", None)
        index = tabs.currentIndex() if tabs is not None else 0
        default_dir = self._rootdir_text() or ""

        if index == 1:
            ds_2d = getattr(self, "twoD_dataset", None)
            if ds_2d is None:
                QMessageBox.information(self, "Export HDF5", "Load a 2D dataset first.")
                return
            default_name = (
                f"{Path(self._twoD_current_path).stem}_2D.h5"
                if getattr(self, "_twoD_current_path", None)
                else "dataset_2D.h5"
            )
            path, _ = QFileDialog.getSaveFileName(
                self,
                "Export 2D HDF5",
                os.path.join(default_dir, default_name),
                "HDF5 (*.h5 *.hdf5);;All files (*)",
            )
            if not path:
                return
            try:
                out_path = ds_2d.to_hdf5(path)
                QMessageBox.information(
                    self, "Export complete", f"2D HDF5 file exported at: {out_path}"
                )
                self.statusBar().showMessage(f"Exported 2D HDF5 to {out_path}")
            except Exception as exc:
                QMessageBox.warning(self, "Export failed", str(exc))
            return

        ds_1d = getattr(self, "dataset", None)
        if ds_1d is None:
            QMessageBox.information(self, "Export HDF5", "Load a 1D dataset first.")
            return
        default_name = (
            f"{Path(self._current_path).stem}.h5"
            if getattr(self, "_current_path", None)
            else "dataset.h5"
        )
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Export 1D HDF5",
            os.path.join(default_dir, default_name),
            "HDF5 (*.h5 *.hdf5);;All files (*)",
        )
        if not path:
            return
        try:
            out_path = pm.save_1D_hdf5(ds_1d, path)
            QMessageBox.information(
                self, "Export complete", f"1D HDF5 file exported at: {out_path}"
            )
            self.statusBar().showMessage(f"Exported 1D HDF5 to {out_path}")
        except Exception as exc:
            QMessageBox.warning(self, "Export failed", str(exc))

    def _export_glotaran(self):
        """Export the active 1D dataset to Glotaran ASCII (.ascii) or NetCDF4 (.nc)."""
        ds_1d = getattr(self, "dataset", None)
        if ds_1d is None:
            QMessageBox.information(self, "Export Glotaran", "Load a 1D dataset first.")
            return
        default_dir = self._rootdir_text() or ""
        default_name = (
            f"{Path(self._current_path).stem}.ascii"
            if getattr(self, "_current_path", None)
            else "dataset.ascii"
        )
        path, selected_filter = QFileDialog.getSaveFileName(
            self,
            "Export Glotaran",
            os.path.join(default_dir, default_name),
            "Glotaran ASCII (*.ascii);;Glotaran NetCDF4 (*.nc);;All files (*)",
        )
        if not path:
            return
        try:
            suffix = Path(path).suffix.lower()
            if suffix == ".nc" or (not suffix and "NetCDF" in (selected_filter or "")):
                if suffix != ".nc":
                    path = f"{path}.nc"
                out_path = ds_1d.to_glotaran_nc(path)
            else:
                if suffix not in (".ascii", ".dat", ".txt"):
                    path = f"{path}.ascii"
                out_path = ds_1d.to_glotaran_ascii(path)
            QMessageBox.information(
                self, "Export complete", f"Glotaran file exported at: {out_path}"
            )
            self.statusBar().showMessage(f"Exported Glotaran file to {out_path}")
        except Exception as exc:
            QMessageBox.warning(self, "Export failed", str(exc))

    def _update_export_actions_state(self):
        """Enable/disable Export HDF5 and Export Glotaran actions for current tab & dataset."""
        tabs = getattr(self, "MainTabs", None)
        index = tabs.currentIndex() if tabs is not None else 0
        has_1d = index == 0 and getattr(self, "dataset", None) is not None
        has_2d = index == 1 and getattr(self, "twoD_dataset", None) is not None

        act_h5 = getattr(self, "actionExportHDF5", None)
        if act_h5 is not None:
            act_h5.setEnabled(bool(has_1d or has_2d))
        act_glot = getattr(self, "actionExportGlotaran", None)
        if act_glot is not None:
            act_glot.setEnabled(bool(has_1d))
        act_crop = getattr(self, "actionCropDataset", None)
        if act_crop is not None:
            act_crop.setEnabled(bool(has_1d or has_2d))

    def _update_embed_cal_h5_action_state(self):
        """Enable the embed-calibration action only when an .h5 dataset is active."""
        act = getattr(self, "actionEmbedProbeCalH5", None)
        if act is None:
            return
        tabs = getattr(self, "MainTabs", None)
        index = tabs.currentIndex() if tabs is not None else 0
        if index == 0:
            path = getattr(self, "_current_path", None) or ""
            enabled = getattr(self, "dataset", None) is not None and Path(path).suffix.lower() in (
                ".h5",
                ".hdf5",
            )
        elif index == 1:
            path = getattr(self, "_twoD_current_path", None) or ""
            enabled = getattr(self, "twoD_dataset", None) is not None and Path(
                path
            ).suffix.lower() in (".h5", ".hdf5")
        else:
            enabled = False
        act.setEnabled(bool(enabled))

    def _crop_dataset(self):
        """Open the interactive Crop Dataset dialog for the active 1D or 2D tab."""
        tabs = getattr(self, "MainTabs", None)
        idx = tabs.currentIndex() if tabs is not None else 0
        if idx == 0 and getattr(self, "dataset", None) is not None:
            self._open_1d_crop_dialog()
        elif idx == 1 and getattr(self, "twoD_dataset", None) is not None:
            self._open_2d_crop_dialog()

    def _on_main_tabs_changed(self, index: int):
        """Enable / disable actions and menus based on current tab index."""
        if index != 0 and hasattr(self, "_cancel_1d_box_crop"):
            self._cancel_1d_box_crop()
        if index != 1 and hasattr(self, "_cancel_2d_box_crop"):
            self._cancel_2d_box_crop()
        act_1d = getattr(self, "actionExportPDAT", None)
        act_2d = getattr(self, "actionExportP2DAT", None)
        if act_1d is not None:
            act_1d.setEnabled(index == 0)
        if act_2d is not None:
            act_2d.setEnabled(index == 1)

        has_1d_ds = index == 0 and getattr(self, "dataset", None) is not None
        for act_name in (
            "actionTimeDerivative",
            "actionSVD",
            "actionAnisotropy",
            "actionStitchWavelength",
            "actionStitchTimescale",
            "actionSendToPyRATE",
            "actionShiftT0",
            "actionFitChirp",
            "actionLoadChirpCorr",
            "actionAdvancedScatterRemoval",
            "actionSubtractShockwave",
        ):
            act = getattr(self, act_name, None)
            if act is not None:
                act.setEnabled(has_1d_ds)

        self._update_embed_cal_h5_action_state()
        self._update_export_actions_state()

        menu_aniso = getattr(self, "_aniso_menu", None)
        if menu_aniso is not None:
            menu_aniso.setEnabled(has_1d_ds)

        menu_2d = getattr(self, "menuTwoDAnalysis", None)
        if menu_2d is not None:
            menu_2d.setEnabled(index == 1)
        for act_name in (
            "actionTwoDGaussianFit",
            "actionTwoDSubtraction",
            "actionTwoDIntegralDynamics",
            "actionTwoDSpectralDiffusion",
            "actionTwoDMakeGif",
        ):
            act = getattr(self, act_name, None)
            if act is not None:
                act.setEnabled(index == 1)

        act_plot_ss = getattr(self, "actionPlotSteadyState", None)
        if act_plot_ss is not None:
            has_ss = (
                getattr(self, "_ss_abs_spectrum", None) is not None
                or getattr(self, "_ss_em_spectrum", None) is not None
            )
            act_plot_ss.setEnabled(has_ss)

        if index == 0 and getattr(self, "plot_controls", None) is not None:
            self.plot_controls.sync_from_settings()
        elif index == 2:
            self._ensure_calibration_initialized()
        # Keep the dataset browser of the newly shown tab in sync with the
        # (shared) root folder and its current contents on disk.
        self._sync_dataset_lists(index)
        self._update_edit_menu_state()

    def _open_manual(self):
        """Open the bundled manual PDF with the system default application."""
        manual = Path(pm.__file__).resolve().parent.parent.parent / "docs" / "main.pdf"
        if not manual.is_file():
            QDesktopServices.openUrl(QUrl("https://rjfernandezteran.github.io/PyMORGAN/main.pdf"))
            return
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(manual)))

    def _open_sphinx_docs(self):
        """Open the Sphinx HTML documentation (local build if present, otherwise GitHub Pages)."""
        local_html = (
            Path(pm.__file__).resolve().parent.parent.parent
            / "docs"
            / "_build"
            / "html"
            / "index.html"
        )
        if local_html.is_file():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(local_html)))
        else:
            QDesktopServices.openUrl(QUrl("https://rjfernandezteran.github.io/PyMORGAN/"))

    def _check_for_updates(self):
        """Interactive check for new GitHub releases or bleeding-edge main branch updates."""
        from .updater import check_for_updates_interactive

        check_for_updates_interactive(
            self,
            github_url="https://github.com/RJFernandezTeran/PyMORGAN",
            current_version=pm.__version__,
            app_name="PyMORGAN",
            status_callback=lambda msg: (
                self.statusBar().showMessage(msg, 4000) if msg else self.statusBar().clearMessage()
            ),
        )

    @staticmethod
    def _vpt2_mode_enabled() -> bool:
        from ..settings import vpt2_mode_enabled

        return vpt2_mode_enabled()

    def _sync_vpt2_ui_visibility(self) -> None:
        """Show or hide VPT2 menu action, shortcut, and 2D dropdown entry live."""
        enabled = self._vpt2_mode_enabled()
        sep = getattr(self, "_vpt2_menu_separator", None)
        if sep is not None:
            sep.setVisible(enabled)
        act = getattr(self, "actionVpt2Simulator", None)
        if act is not None:
            act.setVisible(enabled)
            act.setEnabled(enabled)
        combo_2d = getattr(self, "twoD_datatype_cbx", None)
        if combo_2d is not None:
            current_dt = get_combo_datatype(combo_2d, "P2DAT")
            loaders_2d = [
                n
                for n in pm.twoD.available_map_loaders()
                if enabled or n != "VPT2_SIM"
            ]
            if not enabled and current_dt == "VPT2_SIM":
                current_dt = "P2DAT"
            populate_datatype_combo(combo_2d, loaders_2d, current_dt)

    def _toggle_vpt2_mode_secret(self) -> str:
        """Hidden toggle invoked by 5-clicking the About dialog title."""
        new_state = not self._vpt2_mode_enabled()
        if not new_state:
            os.environ.pop("PYMORGAN_ENABLE_VPT2", None)
        pm.update_settings(enable_vpt2=new_state)
        try:
            pm.save_settings()
        except Exception:
            logger.debug("Could not persist enable_vpt2 to settings.toml", exc_info=True)
        self._sync_vpt2_ui_visibility()
        msg = (
            "VPT2 2D-IR Simulator mode ENABLED."
            if new_state
            else "VPT2 2D-IR Simulator mode HIDDEN."
        )
        sb = self.statusBar()
        if sb is not None:
            sb.showMessage(msg, 5000)
        return msg

    def _about(self):
        """Show the modern dark-themed About dialog."""
        from pymorgan.__about__ import __author__, __email__

        from .about_dialog import ModernAboutDialog

        email = __email__.replace("[at]", "@")
        icons_dir = Path(__file__).with_name("icons")
        banner_path = icons_dir / "window.png"
        icon_path = icons_dir / "pirate-hat.png"
        manual_path = Path(pm.__file__).resolve().parent.parent.parent / "docs" / "main.pdf"
        sphinx_path = (
            Path(pm.__file__).resolve().parent.parent.parent
            / "docs"
            / "_build"
            / "html"
            / "index.html"
        )

        dlg = ModernAboutDialog(
            parent=self,
            title="About PyMORGAN",
            app_name="PyMORGAN",
            version=pm.__version__,
            subtitle="Multidimensional Optical Spectroscopy Graphical Analysis Interface",
            description=(
                "PyMORGAN provides interactive plotting and analysis of ultrafast "
                "time-resolved spectroscopy (1-D, 2-D and steady-state) data."
            ),
            author=__author__,
            department="Department of Physical Chemistry",
            institution="University of Geneva, Switzerland",
            contact_email=email,
            website_url="https://www.unige.ch/sciences/chifi/fernandez-teran/",
            license_name="AGPL-3.0 License",
            github_url="https://github.com/RJFernandezTeran/PyMORGAN",
            banner_path=str(banner_path) if banner_path.exists() else None,
            icon_path=str(icon_path) if icon_path.exists() else None,
            manual_pdf_path=str(manual_path) if manual_path.exists() else None,
            docs_html_path=str(sphinx_path) if sphinx_path.exists() else None,
            docs_url="https://rjfernandezteran.github.io/PyMORGAN/",
            ai_credit=(
                "Developed with AI assistance from <b>Google Antigravity</b>. "
                "All algorithms, calculations, and outputs have been manually reviewed to ensure "
                "scientific accuracy, and the entire repository is continuously tested and verified."
            ),
            trademark_notice=(
                "Third-party product names (including QuickControl / PhaseTech Spectroscopy, "
                "HARPIA / Light Conversion, Helios / Ultrafast Systems, and OPUS / Bruker) "
                "are trademarks or registered trademarks of their respective owners. PyMORGAN "
                "is an independent open-source project and is not affiliated with or endorsed "
                "by these vendors."
            ),
            on_secret_clicks=self._toggle_vpt2_mode_secret,
        )
        dlg.exec()

    def _retain_hidden_space(self):
        """Reserve layout space for the dataset widgets even while hidden.

        With the responsive layouts, hiding these widgets before a dataset is
        loaded would otherwise collapse the layout and make it jump to the
        correct proportions only once data appears. ``retainSizeWhenHidden``
        keeps the pre-load arrangement identical to the loaded one.
        """
        for name in _DATASET_WIDGETS + _DATASET_WIDGETS_2D:
            widget = getattr(self, name, None)
            if widget is not None:
                sp = widget.sizePolicy()
                sp.setRetainSizeWhenHidden(True)
                widget.setSizePolicy(sp)

    def _set_dataset_widgets_visible(self, visible: bool):
        """Show the dataset-dependent panels and plot area only when loaded."""
        for name in _DATASET_WIDGETS:
            widget = getattr(self, name, None)
            if widget is not None:
                widget.setVisible(visible)

    def _set_twoD_dataset_widgets_visible(self, visible: bool):
        """Show the 2D dataset-dependent panels and plot area only when loaded."""
        for name in _DATASET_WIDGETS_2D:
            widget = getattr(self, name, None)
            if widget is not None:
                widget.setVisible(visible)
        if not visible and hasattr(self, "twoD_singleScan_box") and self.twoD_singleScan_box is not None:
            self.twoD_singleScan_box.setVisible(False)

    def _sample_info_popup_title(self, mode: str, ds) -> str:
        path = self._current_path if mode == "1D" else self._twoD_current_path
        src = path or getattr(ds, "source", None)
        if src:
            return Path(str(src)).name
        return f"{mode} Dataset"

    def _show_sample_info_popup(self, mode: str):
        """Open a large, read-only, copyable pop-up with the full sample info text."""
        from .dialogs import SampleInfoDialog

        ds = self.dataset if mode == "1D" else self.twoD_dataset
        if ds is None:
            return
        attr = "_oneD_sample_info_dlg" if mode == "1D" else "_twoD_sample_info_dlg"
        dlg = getattr(self, attr, None)
        if dlg is None:
            dlg = SampleInfoDialog(self)
            setattr(self, attr, dlg)
        dlg.set_content(self._sample_info_popup_title(mode, ds), ds.sample_info(show_all=True))
        dlg.show()
        dlg.raise_()
        dlg.activateWindow()

    def _sync_sample_info_popup(self, mode: str, ds) -> None:
        """Keep an open Sample Info pop-up window synchronized with the active dataset."""
        attr = "_oneD_sample_info_dlg" if mode == "1D" else "_twoD_sample_info_dlg"
        dlg = getattr(self, attr, None)
        if dlg is None:
            return
        if ds is None:
            dlg.close()
            return
        if dlg.isVisible():
            dlg.set_content(self._sample_info_popup_title(mode, ds), ds.sample_info(show_all=True))

    def _init_plot_controls(self):
        """Bind the plot-controls panel (``PC_box``, declared in the .ui)."""
        from .plot_controls import PlotControlsPanel, PlotControlsPanel2D

        # Contour re-plots cannot be updated artist-by-artist (the level set
        # itself changes), so rapid control changes -- a Z-scale slider drag
        # emits one signal per step -- are coalesced into a single render.
        self._render_timer = QTimer(self)
        self._render_timer.setSingleShot(True)
        self._render_timer.setInterval(_RENDER_DEBOUNCE_MS)
        self._render_timer.timeout.connect(self._rerender_preview)
        self._twoD_render_timer = QTimer(self)
        self._twoD_render_timer.setSingleShot(True)
        self._twoD_render_timer.setInterval(_RENDER_DEBOUNCE_MS)
        self._twoD_render_timer.timeout.connect(self._twoD_rerender_preview)

        if getattr(self, "PC_box", None) is None:
            self.plot_controls = None
        else:
            self.plot_controls = PlotControlsPanel(self)
            self.plot_controls.renderRequested.connect(self._render_timer.start)
            self.plot_controls.limitsChanged.connect(self._apply_view_limits)
            self.plot_controls.cropBoxToggled.connect(self._toggle_1d_box_crop)

        if getattr(self, "twoD_PC_box", None) is None:
            self.twoD_plot_controls = None
        else:
            self.twoD_plot_controls = PlotControlsPanel2D(self)
            self.twoD_plot_controls.renderRequested.connect(self._twoD_render_timer.start)
            self.twoD_plot_controls.limitsChanged.connect(self._twoD_apply_view_limits)
            self.twoD_plot_controls.cropBoxToggled.connect(self._toggle_2d_box_crop)

    def _rerender_preview(self):
        """Re-draw the embedded contour (Z scale or a global setting changed)."""
        if hasattr(self, "_apply_button_aesthetics"):
            self._apply_button_aesthetics()
        if hasattr(self, "_apply_icons"):
            self._apply_icons()
        if hasattr(self, "_apply_tab_theme"):
            self._apply_tab_theme()
        current_tab_idx = self.MainTabs.currentIndex()
        if current_tab_idx == 0:
            if self.plot_controls is not None:
                self.plot_controls.sync_from_settings()
            if self.dataset is not None:
                self._preview_contour()
        elif current_tab_idx == 1:
            if self.twoD_plot_controls is not None:
                self.twoD_plot_controls.sync_from_settings()
            if self.twoD_dataset is not None:
                self._twoD_preview_contour()

    # ----------------------------------------------------------------- #
    #                     Shared prompts / helpers                      #
    # ----------------------------------------------------------------- #

    def _ask_values(
        self,
        title: str,
        label: str,
        default: list,
        all_values: list | np.ndarray | None = None,
        *,
        target_time_unit: str | None = None,
    ) -> list | None:
        """Prompt for cuts: numbers, range expressions (``1:0.1:5``) or ``all``.

        The parsing lives in :func:`pymorgan.gui.dialogs.ask_values` so that
        every window asking "which delays?" -- here and in PyRATE-TA -- accepts
        exactly the same syntax.
        """
        from .dialogs import ask_values

        return ask_values(
            self, title, label, default, all_values, target_time_unit=target_time_unit
        )
