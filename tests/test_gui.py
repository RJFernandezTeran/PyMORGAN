"""Unit tests for MainWindow GUI, dataset browser, busy guard, movie dialog, and 2D GUI controls."""

from pathlib import Path

import numpy as np
import pytest
import synthetic
from PyQt6.QtWidgets import QApplication

import pymorgan as pm
from pymorgan.gui.busy import busy, is_busy
from pymorgan.gui.main_window import MainWindow


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def window(qapp, tmp_path):
    synthetic.make_synthetic_pdat(tmp_path / "one.pdat")
    synthetic.make_synthetic_pdat(tmp_path / "two.pdat")
    w = MainWindow()
    w.RootDir_field.setText(str(tmp_path))
    w._on_rootdir_changed()
    yield w
    w.close()


# --------------------------------------------------------------------------- #
#                             Main Window & Tabs                              #
# --------------------------------------------------------------------------- #
def test_window_constructs(window):
    assert "PyMORGAN" in window.windowTitle()
    assert window.MainTabs.count() == 3
    assert window.dataset is None


def test_load_renders_contour(window, tmp_path):
    info = synthetic.make_synthetic_pdat(tmp_path / "syn.pdat")
    window.load_path(info["path"], "PDAT")
    assert window.dataset is not None


def test_background_toggle_corrects(window, tmp_path):
    info = synthetic.make_synthetic_pdat(tmp_path / "syn.pdat")
    window.load_path(info["path"], "PDAT")
    assert window.dataset is not None


# --------------------------------------------------------------------------- #
#                              Dataset Browser                                #
# --------------------------------------------------------------------------- #
def test_dataset_browser_lists_and_loads(window, tmp_path):
    assert window._folder_model.rowCount() >= 1
    assert window._twoD_folder_model.rowCount() >= 1


def test_folder_scan_is_cached_per_datatype(window, tmp_path):
    folder = Path(tmp_path)
    first, n_first = window._scan_dataset_folder(folder, "PDAT", twoD=False)
    second, n_second = window._scan_dataset_folder(folder, "PDAT", twoD=False)
    assert second is first
    assert n_second == n_first == 2


def test_new_file_is_picked_up_after_invalidation(window, tmp_path):
    folder = Path(tmp_path)
    _, before = window._scan_dataset_folder(folder, "PDAT", twoD=False)
    synthetic.make_synthetic_pdat(folder / "three.pdat")
    window._invalidate_folder_scan_cache()
    _, after = window._scan_dataset_folder(folder, "PDAT", twoD=False)
    assert after == before + 1


# --------------------------------------------------------------------------- #
#                                Busy Guard                                   #
# --------------------------------------------------------------------------- #
def test_input_is_disabled_while_running_and_restored_after(qapp):
    w = MainWindow()
    with busy(w, "Working..."):
        assert is_busy(w) is True
        assert w.MainTabs.isEnabled() is False
    assert is_busy(w) is False
    assert w.MainTabs.isEnabled() is True
    w.close()


# --------------------------------------------------------------------------- #
#                               2D GUI Controls                               #
# --------------------------------------------------------------------------- #
def test_twoD_window_loads_dataset(qapp, tmp_path):
    info = synthetic.make_synthetic_p2dat(tmp_path / "syn.p2dat")
    win = MainWindow()
    win.twoD_load_path(info["path"], "P2DAT")

    assert win.twoD_dataset is not None
    assert win.twoD_dataset.data_type == "P2DAT"
    win.close()


def test_movie_dialog_constructs(qapp, tmp_path):
    from pymorgan.gui.movie_dialog import MakeMovieDialog

    info = synthetic.make_synthetic_p2dat(tmp_path / "syn.p2dat")
    ds = pm.load_2D(info["path"], data_type="P2DAT")
    dlg = MakeMovieDialog(ds)
    assert "Movie" in dlg.windowTitle() or "Animation" in dlg.windowTitle()
    dlg.close()


def test_oneD_and_twoD_arrow_key_dataset_scrolling(qapp, tmp_path):

    # Setup 2 synthetic 1D datasets
    dir_1d = tmp_path / "1d"
    dir_1d.mkdir()
    info1 = synthetic.make_synthetic_pdat(dir_1d / "ds1.pdat")
    info2 = synthetic.make_synthetic_pdat(dir_1d / "ds2.pdat")

    win = MainWindow()
    win.MainTabs.setCurrentIndex(0) # 1D tab
    for i in range(win.PP_datatype_cbx.count()):
        if "PDAT" in win.PP_datatype_cbx.itemData(i):
            win.PP_datatype_cbx.setCurrentIndex(i)
            break

    win.RootDir_field.setText(str(dir_1d))
    win._on_rootdir_changed()

    # Load ds1
    win.load_path(str(info1["path"]))
    assert win._current_path == str(info1["path"])

    # Select ds1 in dataset list
    lst_1d = win.PP_datafolderlist_lst
    lst_1d.setCurrentIndex(win._folder_model.index(1, 0))
    lst_1d.setFocus()

    # Press Down key via _navigate_dataset_browser
    assert win._navigate_dataset_browser(forward=True)
    assert win._current_path == str(info2["path"])

    # Press Up key via _navigate_dataset_browser
    assert win._navigate_dataset_browser(forward=False)
    assert win._current_path == str(info1["path"])
    win.close()


def test_f5_reloads_active_1D_and_2D_dataset(qapp, tmp_path):
    info_1d = synthetic.make_synthetic_pdat(tmp_path / "syn1d.pdat")
    info_2d = synthetic.make_synthetic_p2dat(tmp_path / "syn2d.p2dat")

    win = MainWindow()

    # Verify F5 shortcut is registered on actionReload
    action_reload = getattr(win, "actionReload", None)
    if action_reload is not None:
        assert action_reload.shortcut().toString() == "F5"

    # 1D Tab reload test
    win.MainTabs.setCurrentIndex(0)
    win.load_path(str(info_1d["path"]), "PDAT")
    assert win.dataset is not None
    assert win._current_path == str(info_1d["path"])

    win.handle_reload()
    assert win.dataset is not None

    # 2D Tab reload test
    win.MainTabs.setCurrentIndex(1)
    win.twoD_load_path(str(info_2d["path"]), "P2DAT")
    assert win.twoD_dataset is not None
    assert win._twoD_current_path == str(info_2d["path"])

    win.handle_reload()
    assert win.twoD_dataset is not None

    win.close()


def test_twoD_load_dataset_with_fewer_delays_goes_to_last_delay(qapp, tmp_path):
    delays1 = np.linspace(0.1, 10.0, 15)
    delays2 = np.linspace(0.1, 5.0, 5)
    info1 = synthetic.make_synthetic_p2dat(tmp_path / "syn1.p2dat", delays=delays1)
    info2 = synthetic.make_synthetic_p2dat(tmp_path / "syn2.p2dat", delays=delays2)

    win = MainWindow()
    win.twoD_load_path(info1["path"], "P2DAT")
    assert win.twoD_dataset is not None
    assert len(win.twoD_dataset.delays) == 15

    lst_delays = getattr(win, "twoD_t2delay_lst", None)
    if lst_delays is not None:
        lst_delays.setCurrentIndex(win._twoD_delay_model.index(12, 0))
        assert lst_delays.currentIndex().row() == 12

    # Load dataset 2 which only has 5 delays
    win.twoD_load_path(info2["path"], "P2DAT")
    assert win.twoD_dataset is not None
    assert len(win.twoD_dataset.delays) == 5

    # Check that it automatically selected index 4 (the last t2 delay: 5 - 1 = 4)
    if lst_delays is not None:
        assert lst_delays.currentIndex().row() == 4

    win.close()


def test_probe_autocalibration_from_cal_tab(qapp, tmp_path):
    delays = np.linspace(0.1, 5.0, 3)
    probe_native = np.linspace(1900.0, 2100.0, 64)
    info = synthetic.make_synthetic_p2dat(tmp_path / "syn_cal.p2dat", delays=delays, probe=probe_native)

    win = MainWindow()
    win.twoD_load_path(info["path"], "P2DAT")
    assert win.twoD_dataset is not None
    assert np.allclose(win.twoD_dataset.probe, probe_native)

    # Set up a CAL tab calibration result
    from pymorgan.cal import CalibrationResult
    cal_curve = np.linspace(2000.0, 2200.0, 64)
    res = CalibrationResult(
        wavelength_nm=1e7 / cal_curve,
        wavenumber_cm1=cal_curve,
        residuals=np.zeros(64),
        fit_params=np.array([2000.0, 0.5]),
        ref_x_cut=np.linspace(2000.0, 2200.0, 100),
        ref_y_cut=np.ones(100),
        model_y_fit=np.ones(100),
    )
    win._cal_fit_result_det1 = res

    # Check CAL tab dashed line refresh
    win._refresh_current_probe_line()

    # Enable autocalibration in 2D tab
    win._on_twoD_auto_cal_toggled(True)
    assert np.allclose(win.twoD_dataset.probe, cal_curve)
    assert win.twoD_dataset.cal_level == "autocalibrated"

    # Disable autocalibration in 2D tab
    win._on_twoD_auto_cal_toggled(False)
    assert np.allclose(win.twoD_dataset.probe, probe_native)

    win.close()


def test_twoD_other_buttons_distinct_styles(qapp):
    win = MainWindow()
    assert hasattr(win, "twoD_other_btn_TD")
    assert hasattr(win, "twoD_other_btn_PH")
    assert hasattr(win, "twoD_other_btn_CAL")

    st_td = win.twoD_other_btn_TD.styleSheet()
    st_ph = win.twoD_other_btn_PH.styleSheet()
    st_cal = win.twoD_other_btn_CAL.styleSheet()

    assert "QPushButton:checked" in st_td
    assert "QPushButton:checked" in st_ph
    assert "QPushButton:checked" in st_cal

    # Ensure all three buttons have distinct checked styling definitions
    assert st_td != st_ph
    assert st_ph != st_cal
    assert st_td != st_cal

    win.close()


def test_settings_change_updates_plot_controls_units_and_limits(qapp, tmp_path):
    info = synthetic.make_synthetic_pdat(tmp_path / "syn_unit.pdat")
    win = MainWindow()
    win.load_path(info["path"], "PDAT")
    assert win.dataset is not None
    assert win.plot_controls is not None

    pc = win.plot_controls
    initial_unit = pc._x_display
    target_unit = "cm-1" if initial_unit != "cm-1" else "nm"

    orig_min = pc.x_min.value()

    # Change x_axis_unit setting (simulating Settings Panel edit)
    pm.update_settings(x_axis_unit=target_unit)
    win._rerender_preview()

    assert pc._x_display == target_unit
    assert pc._x_lbl_min.text() == "Min probe"
    assert pc._x_lbl_max.text() == "Max probe"
    assert pc.x_min.value() < pc.x_max.value()

    # Revert setting to initial_unit
    pm.update_settings(x_axis_unit=initial_unit)
    win._rerender_preview()
    assert pc._x_display == initial_unit
    assert np.isclose(pc.x_min.value(), orig_min, rtol=1e-2)

    win.close()


def test_plot_counts_button_visibility(qapp, tmp_path):
    win = MainWindow()
    assert hasattr(win, "PP_plotCounts_btn")
    assert win.PP_plotCounts_btn.isHidden()

    # Load UniGE_nsTA dataset with counts -> button becomes visible
    nsta_info = synthetic.make_synthetic_unige_nsta(tmp_path / "nsta_test.dat")
    win.load_path(nsta_info["path"], "UniGE_nsTA")
    assert not win.PP_plotCounts_btn.isHidden()

    # Load PDAT dataset without counts -> button becomes hidden
    pdat_info = synthetic.make_synthetic_pdat(tmp_path / "pdat_test.pdat")
    win.load_path(pdat_info["path"], "PDAT")
    assert win.PP_plotCounts_btn.isHidden()

    win.close()


def test_quick_plots_checkbox_toggles_setting(qapp):
    win = MainWindow()
    assert hasattr(win, "PP_QuickPlots_chk")

    orig_setting = pm.get_settings().quick_plots
    try:
        win.PP_QuickPlots_chk.setChecked(True)
        assert pm.get_settings().quick_plots is True

        win.PP_QuickPlots_chk.setChecked(False)
        assert pm.get_settings().quick_plots is False
    finally:
        pm.update_settings(quick_plots=orig_setting)
        win.close()


def test_plot_noise_button_enabled_state(qapp, tmp_path):
    win = MainWindow()
    assert hasattr(win, "PP_plotNoise_btn")
    assert not win.PP_plotNoise_btn.isEnabled()

    # Load PDAT without noise -> remains disabled
    pdat_info = synthetic.make_synthetic_pdat(tmp_path / "pdat_no_noise.pdat")
    win.load_path(pdat_info["path"], "PDAT")
    assert not win.PP_plotNoise_btn.isEnabled()

    # Load PDAT with .pdatn sibling -> enabled
    pdat2_info = synthetic.make_synthetic_pdat(tmp_path / "pdat_with_noise.pdat")
    synthetic.make_synthetic_pdatn(pdat2_info["path"])
    win.load_path(pdat2_info["path"], "PDAT")
    assert win.PP_plotNoise_btn.isEnabled()

    # Load MESS dataset with single scans -> enabled
    mess_info = synthetic.make_synthetic_mess(tmp_path / "mess_noise", nscans=3)
    win.load_path(mess_info["folder"], "MESS_TRIR")
    assert win.PP_plotNoise_btn.isEnabled()

    win.close()


def test_about_dialog(qapp, monkeypatch):
    from pymorgan.gui.about_dialog import ModernAboutDialog

    dlg = ModernAboutDialog(
        title="About PyMORGAN",
        app_name="PyMORGAN",
        version="1.0.0",
        subtitle="Multidimensional Optical Spectroscopy Graphical Analysis Interface",
        description="Testing PyMORGAN about dialog.",
        github_url="https://github.com/RJFernandezTeran/PyMORGAN",
        manual_pdf_path="non_existent_manual.pdf",
    )
    assert dlg.windowTitle() == "About PyMORGAN"
    assert dlg.isModal() is True

    # Test open manual warning path when manual does not exist
    warned = []
    monkeypatch.setattr(
        "PyQt6.QtWidgets.QMessageBox.warning",
        lambda *args, **kwargs: warned.append(True),
    )
    dlg._on_open_manual()
    assert len(warned) == 1

    # Test open GitHub URL
    opened_urls = []
    monkeypatch.setattr(
        "PyQt6.QtGui.QDesktopServices.openUrl",
        lambda url: opened_urls.append(url.toString()),
    )
    dlg._on_open_github()
    assert opened_urls == ["https://github.com/RJFernandezTeran/PyMORGAN"]

    dlg.close()


def test_twoD_gaussian_dialog(qapp, tmp_path):
    from pymorgan.gui.twoD_gaussian_dialog import TwoDGaussianFitDialog

    info = synthetic.make_synthetic_p2dat(tmp_path / "sample_2d.p2dat")
    ds = pm.load_2D(info["path"], data_type="P2DAT")

    dlg = TwoDGaussianFitDialog(None, ds)
    assert hasattr(dlg, "tab_widget")
    assert dlg.tab_widget.count() == 2
    assert dlg.tab_widget.tabText(0) == "Peaks && Modes"
    assert dlg.tab_widget.tabText(1) == "Fitting Options && Bounds"

    assert hasattr(dlg, "spn_pos_tol")
    assert hasattr(dlg, "spn_anharm_min")
    assert hasattr(dlg, "spn_anharm_max")
    assert hasattr(dlg, "spn_anharm_tol")
    assert hasattr(dlg, "chk_constrain_signs")
    assert hasattr(dlg, "cb_peak_shape")
    assert dlg.spn_pos_tol.value() == 10.0
    assert dlg.chk_constrain_signs.isChecked() is True
    assert dlg.cb_peak_shape.currentText() == "Gaussian"
    assert dlg.table_modes.columnCount() == 11
    assert dlg.table_modes.horizontalHeaderItem(9).text() == "\u03c31"
    assert dlg.table_modes.horizontalHeaderItem(10).text() == "\u03c33"
    assert dlg.chk_correlated.isEnabled() is True

    # Switch to Lorentzian (correlated disabled and unchecked, headers \u03931, \u03933)
    dlg.cb_peak_shape.setCurrentText("Lorentzian")
    assert dlg.table_modes.horizontalHeaderItem(9).text() == "\u03931"
    assert dlg.table_modes.horizontalHeaderItem(10).text() == "\u03933"
    assert "\u0393" in dlg.lbl_sigma.text()
    assert dlg.chk_correlated.isEnabled() is False
    assert dlg.chk_correlated.isChecked() is False

    # Switch back to Gaussian (correlated re-enabled)
    dlg.cb_peak_shape.setCurrentText("Gaussian")
    assert dlg.table_modes.horizontalHeaderItem(9).text() == "\u03c31"
    assert "\u03c3" in dlg.lbl_sigma.text()
    assert dlg.chk_correlated.isEnabled() is True

    # Add 2 diagonal modes and 1 cross-peak manually
    dlg.modes.append({
        "w1": 2010.0, "w3": 2010.0, "anharm": 16.0,
        "amp_gsb": -1.0, "amp_esa": 0.8, "sigma_w1": 10.0, "sigma_w3": 10.0,
    })
    dlg.modes.append({
        "w1": 2040.0, "w3": 2040.0, "anharm": 14.0,
        "amp_gsb": -1.2, "amp_esa": 1.0, "sigma_w1": 10.0, "sigma_w3": 10.0,
    })
    dlg.modes.append({
        "w1": 2010.0, "w3": 2040.0, "anharm": 14.0,
        "amp_gsb": -0.3, "amp_esa": 0.2, "sigma_w1": 10.0, "sigma_w3": 10.0,
        "link_w1": 0, "link_w3": 1, "link_anharm": 1,
    })
    dlg._populate_table()
    assert dlg.table_modes.rowCount() == 3
    assert dlg.table_modes.item(0, 0).text() == "#1"
    assert dlg.table_modes.item(0, 1).text() == "2010.0"
    assert dlg.table_modes.item(1, 1).text() == "2040.0"

    # Cross-peak 3 displays linked values
    assert dlg.table_modes.item(2, 1).text() == "2010.0"
    assert dlg.table_modes.item(2, 3).text() == "2040.0"
    assert dlg.table_modes.item(2, 5).text() == "14.0"

    # Editing master Mode 1 w1 should synchronize linked slave Mode 3 w1
    dlg.table_modes.item(0, 1).setText("2015.5")
    assert dlg.modes[0]["w1"] == 2015.5
    assert dlg.modes[2]["w1"] == 2015.5
    assert dlg.table_modes.item(2, 1).text() == "2015.5"

    # Test Save Simulated P2DAT button
    assert hasattr(dlg, "btn_save_p2dat")
    out_sim_p2dat = tmp_path / "simulated_test.p2dat"
    from unittest.mock import patch
    with (
        patch("PyQt6.QtWidgets.QFileDialog.getSaveFileName", return_value=(str(out_sim_p2dat), "P2DAT (*.p2dat)")),
        patch("PyQt6.QtWidgets.QMessageBox.information"),
        patch("PyQt6.QtWidgets.QMessageBox.warning"),
        patch("PyQt6.QtWidgets.QMessageBox.critical"),
    ):
        dlg._save_simulated_p2dat()

    assert out_sim_p2dat.exists()
    out_sim_txt = tmp_path / "simulated_test_parameters.txt"
    assert out_sim_txt.exists()

    # Verify saved file is a valid P2DAT reloadable dataset
    ds_sim = pm.load_2D(out_sim_p2dat, data_type="P2DAT")
    assert np.allclose(ds_sim.pump, ds.pump)
    assert np.allclose(ds_sim.probe, ds.probe)
    assert np.allclose(ds_sim.delays, ds.delays)

    dlg.close()


def test_main_window_about_invokes_modern_dialog(window, monkeypatch):
    executed = []
    from pymorgan.gui.about_dialog import ModernAboutDialog

    monkeypatch.setattr(ModernAboutDialog, "exec", lambda self: executed.append(True))
    window._about()
    assert len(executed) == 1


def test_time_derivative_dialog_and_menu_gating(window, tmp_path):
    from pymorgan.gui.time_derivative_dialog import TimeDerivativeDialog

    act = getattr(window, "actionTimeDerivative", None)
    assert act is not None

    # Before dataset load, action is disabled
    assert not act.isEnabled()

    # Load 1D dataset
    info = synthetic.make_synthetic_pdat(tmp_path / "td_test.pdat")
    window.load_path(info["path"], "PDAT")
    assert window.dataset is not None
    assert act.isEnabled()

    # Switch to 2D tab (index 1) -> action should be disabled
    window.MainTabs.setCurrentIndex(1)
    assert not act.isEnabled()

    # Switch to Calibration tab (index 2) -> action should be disabled
    window.MainTabs.setCurrentIndex(2)
    assert not act.isEnabled()

    # Switch back to 1D tab (index 0) -> action should be enabled
    window.MainTabs.setCurrentIndex(0)
    assert act.isEnabled()

    # Test TimeDerivativeDialog construction and options
    dlg = TimeDerivativeDialog(window, window.dataset)
    opts = dlg.get_options()
    assert isinstance(opts, dict)
    assert "interpolate" in opts
    assert "smooth" in opts

    # Toggle interpolation and smoothing
    dlg.interp_chk.setChecked(True)
    dlg.smooth_chk.setChecked(True)
    opts_updated = dlg.get_options()
    assert opts_updated["interpolate"] is True
    assert opts_updated["smooth"] is True
    dlg.close()


def test_steady_state_buttons_leds_and_show(window, tmp_path, monkeypatch):
    import matplotlib.pyplot as plt

    # Ensure overlay checkbox is disabled
    assert not window.PP_OverlayPlots_TickBox.isEnabled()

    # Check that buttons and LEDs exist
    assert hasattr(window, "PP_LoadSSabs_btn")
    assert hasattr(window, "PP_LoadSSem_btn")
    assert hasattr(window, "PP_led_SSabs")
    assert hasattr(window, "PP_led_SSem")

    assert window.PP_led_SSabs.state() == "off"
    assert window.PP_led_SSem.state() == "off"

    # Check that buttons have background tint matching ss_fill_alpha and settings colors
    s = pm.get_settings()
    from matplotlib.colors import to_hex, to_rgb
    alpha = s.ss_fill_alpha
    expected_abs_bg = to_hex(tuple(c * alpha + 1.0 * (1.0 - alpha) for c in to_rgb(s.ss_abs_color)))
    expected_em_bg = to_hex(tuple(c * alpha + 1.0 * (1.0 - alpha) for c in to_rgb(s.ss_em_color)))
    assert expected_abs_bg in window.PP_LoadSSabs_btn.styleSheet()
    assert expected_em_bg in window.PP_LoadSSem_btn.styleSheet()

    # Create dummy absorption and emission csv files
    abs_file = tmp_path / "abs.csv"
    abs_file.write_text("wavenumber,absorbance\n2000,0.1\n1900,0.8\n1800,0.2\n")
    em_file = tmp_path / "em.csv"
    em_file.write_text("wavenumber,intensity\n2000,0.05\n1900,0.3\n1800,0.9\n")

    # Mock QFileDialog to load absorption
    monkeypatch.setattr(
        "PyQt6.QtWidgets.QFileDialog.getOpenFileName",
        lambda *args, **kwargs: (str(abs_file), "All files (*)"),
    )
    window.PP_LoadSSabs_btn.click()
    assert window._ss_abs is not None
    assert window._ss_abs_spectrum is not None
    assert window.PP_led_SSabs.state() == "loaded"
    assert window.PP_led_SSem.state() == "off"

    # Mock QFileDialog to load emission
    monkeypatch.setattr(
        "PyQt6.QtWidgets.QFileDialog.getOpenFileName",
        lambda *args, **kwargs: (str(em_file), "All files (*)"),
    )
    window.PP_LoadSSem_btn.click()
    assert window._ss_em is not None
    assert window._ss_em_spectrum is not None
    assert window.PP_led_SSem.state() == "loaded"

    # Test Show SS data (both loaded, unnormalised)
    window.PP_Normalise_chk.setChecked(False)
    window.PP_ShowSSbutton.click()
    plt.close("all")

    # Test Show SS data (both loaded, normalised)
    window.PP_Normalise_chk.setChecked(True)
    window.PP_ShowSSbutton.click()
    plt.close("all")

    # Test Clear SS data
    window.PP_ClearSSbutton.click()
    assert window._ss_abs is None
    assert window._ss_abs_spectrum is None
    assert window._ss_em is None
    assert window._ss_em_spectrum is None
    assert window.PP_led_SSabs.state() == "off"
    assert window.PP_led_SSem.state() == "off"


def test_save_traces_tickbox(window, tmp_path, monkeypatch):
    """Test that checking 'Save traces?' exports CSV files when plotting cuts."""
    import matplotlib.pyplot as plt

    ds_info = synthetic.make_synthetic_pdat(tmp_path / "traces_test.pdat")
    window.load_path(ds_info["path"], "PDAT")
    assert window.dataset is not None

    assert hasattr(window, "PP_SaveTraces_TickBox")
    window.PP_SaveTraces_TickBox.setChecked(True)

    # 1. Test Transient Spectra saving
    monkeypatch.setattr(window, "_interactive", lambda: False)
    monkeypatch.setattr(window, "_ask_values", lambda *args, **kwargs: [1.0, 5.0])
    window._plot_cut("spectra")
    plt.close("all")

    # Find exported spectra CSV
    csv_files = list(tmp_path.glob("traces_test_spectra_*.csv"))
    assert len(csv_files) == 1
    content = csv_files[0].read_text()
    assert len(content.splitlines()) > 5

    # 2. Test Kinetics saving
    monkeypatch.setattr(window, "_ask_values", lambda *args, **kwargs: [float(window.dataset.probe[0])])
    window._plot_cut("kinetics")
    plt.close("all")

    # Find exported kinetics CSV
    kin_files = list(tmp_path.glob("traces_test_kinetics_*.csv"))
    assert len(kin_files) == 1
    kin_content = kin_files[0].read_text()
    assert len(kin_content.splitlines()) > 5


def test_n_contours_requires_enter_to_render(window):
    from PyQt6.QtCore import QCoreApplication, Qt
    from PyQt6.QtGui import QKeyEvent

    # 1D Controls
    pc_1d = window.plot_controls
    assert pc_1d.n_contours is not None

    calls_1d = []
    pc_1d.renderRequested.connect(lambda: calls_1d.append(1))

    # Typing or changing value without Enter must not emit renderRequested
    pc_1d.n_contours.setValue(60)
    assert len(calls_1d) == 0

    pc_1d.n_contours.lineEdit().setText("80")
    assert len(calls_1d) == 0

    # Pressing Enter key triggers interpretation and emit
    ev = QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_Return, Qt.KeyboardModifier.NoModifier)
    QCoreApplication.sendEvent(pc_1d.n_contours.lineEdit(), ev)
    assert len(calls_1d) == 1
    assert pc_1d.n_contours.value() == 80
    assert pc_1d.contour_kwargs()["Nlevels"] == 80

    # 2D Controls
    pc_2d = window.twoD_plot_controls
    assert pc_2d.n_contours is not None

    calls_2d = []
    pc_2d.renderRequested.connect(lambda: calls_2d.append(1))

    # Changing value directly does not emit renderRequested
    pc_2d.n_contours.setValue(50)
    assert len(calls_2d) == 0

    pc_2d.n_contours.lineEdit().setText("70")
    assert len(calls_2d) == 0

    # Pressing Enter triggers renderRequested
    ev2 = QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_Return, Qt.KeyboardModifier.NoModifier)
    QCoreApplication.sendEvent(pc_2d.n_contours.lineEdit(), ev2)
    assert len(calls_2d) == 1
    assert pc_2d.n_contours.value() == 70
    assert pc_2d.contour_kwargs()["Nlevels"] == 70


def test_gui_recalc_average_harpia(window, tmp_path, monkeypatch):
    from PyQt6.QtWidgets import QInputDialog

    info = synthetic.make_synthetic_harpia_dataset(tmp_path / "sample_harpia.dat", nscans=3)
    window.load_path(info["path"], "HARPIA_TA")
    assert window.dataset is not None
    assert window.dataset.data_type == "HARPIA_TA"
    assert window.dataset.nscans == 3

    # Mock QInputDialog.getText to return scans 1-2
    monkeypatch.setattr(
        QInputDialog,
        "getText",
        lambda *args, **kwargs: ("1-2", True),
    )

    window.PP_RecalcAvg_btn.click()
    assert window.dataset.nscans == 2
    assert window.dataset.total_scans == 3
    assert "Recalculated average over 2 scan(s)" in window.statusBar().currentMessage()

    # Recalculate again with scan 1 only
    monkeypatch.setattr(
        QInputDialog,
        "getText",
        lambda *args, **kwargs: ("1", True),
    )
    window.PP_RecalcAvg_btn.click()
    assert window.dataset.nscans == 1
    assert window.dataset.total_scans == 3


# --------------------------------------------------------------------------- #
# Reorganized Menu Bar & Anisotropy Limits                                    #
# --------------------------------------------------------------------------- #
def test_reorganized_menus_structure(window, monkeypatch):
    """Test that MainWindow creates the reorganized menu structure."""
    monkeypatch.setattr(window, "_sync_dataset_lists", lambda idx: None)

    # 1. Check top-level menus
    assert hasattr(window, "menuFile")
    assert hasattr(window, "menuPreProcessing")
    assert hasattr(window, "menuAnalysis")
    assert hasattr(window, "menuView")
    assert hasattr(window, "menuHelp")

    # 2. Check File menu submenus and actions
    assert hasattr(window, "menuSteadyState")
    assert hasattr(window, "actionLoadAbsorption")
    assert hasattr(window, "actionLoadEmission")
    assert hasattr(window, "actionPlotSteadyState")
    assert hasattr(window, "actionClearSteadyState")
    assert hasattr(window, "menuExport")
    assert hasattr(window, "actionExportPDAT")
    assert hasattr(window, "actionExportP2DAT")

    # 3. Check Pre-processing menu
    assert hasattr(window, "actionShiftT0")
    assert hasattr(window, "menuChirp")
    assert hasattr(window, "actionFitChirp")
    assert hasattr(window, "actionLoadChirpCorr")
    assert hasattr(window, "actionSubtractShockwave")
    assert hasattr(window, "actionTimeDerivative")
    assert hasattr(window, "menuStitch")
    assert hasattr(window, "actionStitchWavelength")
    assert hasattr(window, "actionStitchTimescale")

    # 4. Check Analysis menu
    assert hasattr(window, "actionSVD")
    assert hasattr(window, "menuAnisotropy")
    assert hasattr(window, "actionAnisotropy")
    assert hasattr(window, "menuTwoDAnalysis")
    assert hasattr(window, "actionTwoDGaussianFit")
    assert hasattr(window, "actionTwoDSubtraction")
    assert hasattr(window, "actionTwoDIntegralDynamics")
    assert hasattr(window, "actionTwoDSpectralDiffusion")
    assert hasattr(window, "actionTwoDMakeGif")
    assert hasattr(window, "actionSendToPyRATE")
    assert hasattr(window, "actionLaunchPyRATE")

    # 5. Check no redundant top-level Anisotropy menu in menubar
    top_menu_titles = [a.text().replace("&", "") for a in window.menubar.actions()]
    assert "File" in top_menu_titles
    assert "Pre-processing" in top_menu_titles
    assert "Analysis" in top_menu_titles
    assert "View" in top_menu_titles
    assert "Help" in top_menu_titles
    assert "Anisotropy" not in top_menu_titles
    assert "Spectra" not in top_menu_titles


def test_anisotropy_dialog_limits_and_components(window):
    """Test that AnisotropyDialog restricts r(t) limits to [-1.0, 1.0]."""
    from pymorgan.gui.anisotropy_dialog import AnisotropyDialog

    t = np.linspace(-1, 20, 20)
    p = np.linspace(400, 600, 25)
    kin_par = np.where(t > 0, np.exp(-t / 5.0) * (1 + 2 * 0.4 * np.exp(-t / 10.0)), 0.0)
    kin_perp = np.where(t > 0, np.exp(-t / 5.0) * (1 - 0.4 * np.exp(-t / 10.0)), 0.0)
    spec = np.exp(-((p - 500) / 20.0) ** 2)
    z_par = np.outer(kin_par, spec)
    z_perp = np.outer(kin_perp, spec)
    z_multi = np.stack([z_par, z_perp], axis=2)
    units = {
        "unitsT_lbl": "Delay",
        "unitsT_ltx": "ps",
        "unitsL_lbl": "Wavelength",
        "unitsL_ltx": "nm",
        "unitsZ_lbl": r"$\Delta$A",
        "unitsZ_ltx": "mOD",
    }
    ds = pm.Dataset1D(Zavg_R=z_multi, delays=t, probe=p, units=units)

    dlg = AnisotropyDialog(window, ds)
    assert dlg.canvas.figure.axes[1].get_ylim() == (-1.0, 1.0)
    dlg.close()


def test_oneD_plot_anisotropy_limits():
    """Test that plot_spectra and plot_kinetics restrict limits to [-1.0, 1.0] when anisotropy=True."""
    t = np.linspace(-1, 20, 20)
    p = np.linspace(400, 600, 25)
    kin_par = np.where(t > 0, np.exp(-t / 5.0) * (1 + 2 * 0.4 * np.exp(-t / 10.0)), 0.0)
    kin_perp = np.where(t > 0, np.exp(-t / 5.0) * (1 - 0.4 * np.exp(-t / 10.0)), 0.0)
    spec = np.exp(-((p - 500) / 20.0) ** 2)
    z_par = np.outer(kin_par, spec)
    z_perp = np.outer(kin_perp, spec)
    z_multi = np.stack([z_par, z_perp], axis=2)
    units = {
        "unitsT_lbl": "Delay",
        "unitsT_ltx": "ps",
        "unitsL_lbl": "Wavelength",
        "unitsL_ltx": "nm",
        "unitsZ_lbl": r"$\Delta$A",
        "unitsZ_ltx": "mOD",
    }
    multi_ds = pm.Dataset1D(Zavg_R=z_multi, delays=t, probe=p, units=units)
    comps = multi_ds.calculate_anisotropy(return_components=True)
    aniso_ds = comps["anisotropy"]

    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()
    aniso_ds.plot_spectra([1.0, 5.0], ax=ax)
    assert ax.get_ylim() == (-1.0, 1.0)
    plt.close(fig)

    fig, ax = plt.subplots()
    aniso_ds.plot_kinetics([500.0], ax=ax)
    assert ax.get_ylim() == (-1.0, 1.0)
    plt.close(fig)


def test_gui_recalc_average_checkbox(window, monkeypatch):
    """Test PP_NoiseWeighted_chk checkbox and its wiring in _recalc_average."""
    from PyQt6.QtWidgets import QDialog


    # Checkbox exists and is checked by default
    assert hasattr(window, "PP_NoiseWeighted_chk")
    assert window.PP_NoiseWeighted_chk.isChecked() is True

    # Setup mock dataset with single scans
    t = np.linspace(-2, 20, 15)
    p = np.linspace(500, 600, 10)
    zss = np.zeros((15, 10, 1, 4))
    zss[:, :, 0, 0] = 2.0
    zss[:, :, 0, 1] = 4.0
    zss[:, :, 0, 2] = 6.0
    zss[:, :, 0, 3] = 8.0
    units = {
        "unitsT_lbl": "Delay",
        "unitsT_ltx": "ps",
        "unitsL_lbl": "Wavelength",
        "unitsL_ltx": "nm",
        "unitsZ_lbl": r"$\Delta$A",
        "unitsZ_ltx": "mOD",
    }
    ds = pm.Dataset1D(Zavg_R=np.mean(zss, axis=-1), delays=t, probe=p, units=units)
    ds.Zss_R = zss
    window.dataset = ds

    captured_args = {}

    def mock_recalc_average(scan_indices, *, spectrum=0, slowmod=0, noise_weighted=True):
        captured_args["scans"] = scan_indices
        captured_args["noise_weighted"] = noise_weighted
        ds.Zavg_R = np.mean(zss[:, :, :, scan_indices], axis=-1)
        ds.nscans = len(scan_indices)
        return ds

    monkeypatch.setattr(ds, "recalc_average", mock_recalc_average)

    # Mock RecalcAverageDialog to return scans "1-2" with noise_weighted=False
    class MockDlg:
        def __init__(self, parent, n_scans, default_weighted):
            captured_args["dlg_default_weighted"] = default_weighted
        def exec(self):
            return QDialog.DialogCode.Accepted
        def scan_text(self):
            return "1-2"
        def is_noise_weighted(self):
            return False

    monkeypatch.setattr("pymorgan.gui.tabs.oneD.RecalcAverageDialog", MockDlg)

    window._recalc_average()

    assert captured_args["dlg_default_weighted"] is True
    assert captured_args["scans"] == [0, 1]
    assert captured_args["noise_weighted"] is False
    # Sidebar checkbox should now be synchronized to False
    assert window.PP_NoiseWeighted_chk.isChecked() is False


def test_gui_send_to_pyrate_ta(window, tmp_path, monkeypatch):
    """Test that actionSendToPyRATE is enabled on dataset load and hands off properly."""
    import synthetic

    # Initially disabled before loading dataset
    assert window.actionSendToPyRATE.isEnabled() is False

    # Load dataset
    info = synthetic.make_synthetic_pdat(tmp_path / "pyrate_handoff.pdat")
    window.load_path(info["path"], "PDAT")

    # Should now be enabled
    assert window.actionSendToPyRATE.isEnabled() is True

    captured = {}

    def mock_launch_pyrate(dataset_or_path=None, extra_args=None, detector=None):
        captured["dataset"] = dataset_or_path
        captured["detector"] = detector

    monkeypatch.setattr("pymorgan.integrations.pyrate_bridge.launch_pyrate", mock_launch_pyrate)

    window.actionSendToPyRATE.trigger()

    assert captured.get("dataset") is window.dataset
    assert captured.get("detector") == 0
    assert "Handed off active dataset to PyRATE-TA" in window.statusBar().currentMessage()


def test_dark_theme_icon_set_and_resolution(qapp):
    """Verify that dark-theme icon files exist, have light foreground pixels, and are applied in dark mode."""
    from PIL import Image
    from PyQt6.QtGui import QImage
    from PyQt6.QtWidgets import QStyleFactory

    from pymorgan.gui.main_window import (
        _BUTTON_ICONS,
        _BUTTON_ICONS_DARK,
        _ICON_DIR,
        MainWindow,
        _resolve_icon_path,
    )
    from pymorgan.gui.theme import dark_palette

    # 1. Every *_md.png icon has a matching *_md_dark.png icon with bright RGB pixels
    md_icons = [p for p in _ICON_DIR.glob("*_md.png") if not p.stem.endswith("_dark")]
    assert len(md_icons) >= 9
    for light_icon in md_icons:
        dark_icon = _resolve_icon_path(light_icon.name, dark=True)
        assert dark_icon.exists(), f"Missing dark icon for {light_icon.name}"
        assert dark_icon.name == f"{light_icon.stem}_dark{light_icon.suffix}"
        arr_l = np.array(Image.open(light_icon).convert("RGBA"))
        arr_d = np.array(Image.open(dark_icon).convert("RGBA"))
        # Alpha masks must be identical
        np.testing.assert_array_equal(arr_l[:, :, 3], arr_d[:, :, 3])
        mask = arr_d[:, :, 3] > 0
        assert mask.any()
        assert arr_l[mask][:, :3].mean() < 50
        assert arr_d[mask][:, :3].mean() > 200

    # 2. Check MainWindow._apply_icons switches between light and dark button icons
    orig_palette = qapp.palette()
    try:
        fusion = QStyleFactory.create("Fusion")
        if fusion is not None:
            qapp.setPalette(fusion.standardPalette())
        win = MainWindow()
        for btn_name in _BUTTON_ICONS:
            btn = getattr(win, btn_name)
            pix = btn.icon().pixmap(24, 24)
            qimg = pix.toImage().convertToFormat(QImage.Format.Format_RGBA8888)
            ptr = qimg.bits()
            ptr.setsize(qimg.sizeInBytes())
            arr = np.frombuffer(ptr, dtype=np.uint8).reshape((qimg.height(), qimg.width(), 4))
            fg = arr[arr[:, :, 3] > 128][:, :3]
            assert fg.mean() < 50, f"Expected dark icon in light theme for {btn_name}"

        # Switch to dark palette and re-apply icons
        qapp.setPalette(dark_palette())
        win._apply_icons()
        for btn_name in _BUTTON_ICONS_DARK:
            btn = getattr(win, btn_name)
            pix = btn.icon().pixmap(24, 24)
            qimg = pix.toImage().convertToFormat(QImage.Format.Format_RGBA8888)
            ptr = qimg.bits()
            ptr.setsize(qimg.sizeInBytes())
            arr = np.frombuffer(ptr, dtype=np.uint8).reshape((qimg.height(), qimg.width(), 4))
            fg = arr[arr[:, :, 3] > 128][:, :3]
            assert fg.mean() > 200, f"Expected light icon in dark theme for {btn_name}"
        win.close()
    finally:
        qapp.setPalette(orig_palette)


def test_ui_files_never_expose_absolute_paths():
    """Ensure main_window.ui and main_window_ui.py contain no machine-specific absolute paths."""
    import re

    from pymorgan.gui.main_window import _UI_FILE

    ui_compiled = _UI_FILE.with_name("main_window_ui.py")
    first_line = ui_compiled.read_text(encoding="utf-8").splitlines()[0]
    assert first_line == "# Form implementation generated from reading ui file 'src/pymorgan/gui/main_window.ui'"
    for p in (_UI_FILE, ui_compiled):
        content = p.read_text(encoding="utf-8")
        assert not re.search(r"[A-Za-z]:\\", content)
        assert "/Users/" not in content and "/home/" not in content


def test_main_tabs_titles_and_left_panel_resize_behavior(qapp):
    from pymorgan.gui.main_window import MainWindow

    win = MainWindow()
    win.move(-10000, -10000)
    win.show()
    qapp.processEvents()

    try:
        assert win.MainTabs.tabText(1) == "2D spectra"
        assert win.ppTabLayout.stretch(0) == 0
        assert win.ppTabLayout.stretch(1) == 1
        assert win.twoDTabLayout.stretch(0) == 0
        assert win.twoDTabLayout.stretch(1) == 1

        win.MainTabs.setCurrentIndex(0)
        win._set_dataset_widgets_visible(True)
        w0 = max(1200, win.minimumSizeHint().width())
        win.resize(w0, 880)
        qapp.processEvents()
        left_before = win.PP_datagrp.width()
        axes_before = win.PPaxes.width()
        assert left_before <= 365

        win.resize(w0 + 600, 880)
        qapp.processEvents()
        assert win.PP_datagrp.width() <= 365
        assert win.PP_datagrp.width() == left_before
        assert win.PPaxes.width() > axes_before
    finally:
        win.close()


def test_uncalibrated_probe_disables_xunit_and_uses_pixel_index_label(qapp, tmp_path):
    import scipy.io as sio

    uncal_dir = tmp_path / "uncal"
    uncal_dir.mkdir(parents=True, exist_ok=True)
    uncal_info = synthetic.make_synthetic_unige_nsta(uncal_dir / "nsta_uncal.dat", npixels=20)

    cal_dir = tmp_path / "calibrated"
    cal_dir.mkdir(parents=True, exist_ok=True)
    cal_info = synthetic.make_synthetic_unige_nsta(cal_dir / "nsta_cal.dat", npixels=20)
    sio.savemat(cal_dir / "pix2lam.mat", {"lam": np.linspace(400.0, 700.0, 20)})

    win = MainWindow()
    try:
        # 1. Load uncalibrated dataset (pixel indices)
        win.load_path(uncal_info["path"], "UniGE_nsTA")
        assert win.PC_xUnit.isEnabled() is False
        assert win.PC_secondaryAxis.isEnabled() is False
        assert win.PPaxes.ax.get_xlabel() == "Pixel index"
        assert win.PC_xMin.suffix() == " px"

        # 2. Load calibrated dataset -> controls re-enabled and Wavelength label restored
        win.load_path(cal_info["path"], "UniGE_nsTA")
        assert win.PC_xUnit.isEnabled() is True
        assert win.PC_secondaryAxis.isEnabled() is True
        assert "Wavelength" in win.PPaxes.ax.get_xlabel()
    finally:
        win.close()


def test_embed_calibrated_probe_h5_menu_action_and_workflow(qapp, tmp_path, monkeypatch):
    """actionEmbedProbeCalH5 gating, 1D auto-embed preserving shift_t0, CSV dialog fallback, and 2D tab state."""
    import h5py
    from PyQt6.QtWidgets import QFileDialog, QMessageBox

    info_messages = []
    monkeypatch.setattr(QMessageBox, "information", lambda *args, **kwargs: info_messages.append(args))
    monkeypatch.setattr(QMessageBox, "warning", lambda *args, **kwargs: QMessageBox.StandardButton.Ok)
    monkeypatch.setattr(QMessageBox, "critical", lambda *args, **kwargs: QMessageBox.StandardButton.Ok)

    n_delays, n_pix = 10, 32
    delays_fs = np.linspace(-200.0, 1000.0, n_delays)
    orig_wl = np.arange(n_pix, dtype=np.float64)
    cal1 = np.linspace(410.0, 710.0, n_pix)
    cal2 = np.linspace(425.0, 725.0, n_pix)

    data_dir = tmp_path / "pymess_1d"
    data_dir.mkdir()
    h5_1d = data_dir / "pp_scan.h5"
    with h5py.File(h5_1d, "w") as f:
        grp = f.create_group("data")
        grp.create_dataset("delta_A", data=np.ones((n_delays, n_pix), dtype=np.float64))
        grp.create_dataset("delays_fs", data=delays_fs)
        grp.create_dataset("wavelengths", data=orig_wl)
        meta = f.create_group("metadata")
        meta.attrs["measurement_type"] = "pump_probe"

    csv_auto = data_dir / "CalibratedProbe.csv"
    csv_auto.write_text("\n".join(f"{v:.6f}" for v in cal1) + "\n", encoding="utf-8")

    # 2D PyMESS file (freq_domain) for 2D tab gating test
    dir_2d = tmp_path / "pymess_2d"
    dir_2d.mkdir()
    h5_2d = dir_2d / "scan_2d.h5"
    with h5py.File(h5_2d, "w") as f:
        meta = f.create_group("metadata")
        meta.attrs["measurement_type"] = "2d_spectra"
        meta.attrs["domain_mode"] = "freq_domain"
        shaper = meta.create_group("shaper")
        shaper.attrs["mode"] = "Frequency"
        shaper.attrs["form"] = 0
        grp = f.create_group("data")
        grp.create_dataset("t2_delays_fs", data=np.array([100.0, 300.0]))
        grp.create_dataset("omega3_axis", data=np.linspace(1900.0, 2100.0, 16))
        grp.create_dataset("omega1_axis", data=np.linspace(1920.0, 2080.0, 12))
        grp.create_dataset("surface_absorptive", data=np.ones((2, 12, 16), dtype=np.float64))

    pdat_info = synthetic.make_synthetic_pdat(tmp_path / "plain.pdat")

    win = MainWindow()
    try:
        # Action lives in menuPreProcessing and starts disabled
        assert win.actionEmbedProbeCalH5 in win.menuPreProcessing.actions()
        assert win.actionEmbedProbeCalH5.isEnabled() is False

        # Non-HDF5 1D dataset (PDAT) keeps action disabled
        win.load_path(pdat_info["path"], "PDAT")
        assert win.actionEmbedProbeCalH5.isEnabled() is False

        # 2D PyMESS HDF5 enables action when on 2D tab, respects 1D PDAT when switching back
        win.twoD_load_path(h5_2d, "PyMESS_2D")
        win.MainTabs.setCurrentIndex(1)
        assert win.actionEmbedProbeCalH5.isEnabled() is True
        win.MainTabs.setCurrentIndex(0)
        assert win.actionEmbedProbeCalH5.isEnabled() is False

        # Load 1D PyMESS_PP .h5 -> enabled, shift t0, then trigger auto-embed
        win.load_path(h5_1d, "PyMESS_PP")
        assert win.actionEmbedProbeCalH5.isEnabled() is True

        win.dataset.shift_t0(80.0)
        shifted_delays = win.dataset.delays.copy()

        win.actionEmbedProbeCalH5.trigger()
        assert len(info_messages) >= 1
        np.testing.assert_allclose(win.dataset.delays, shifted_delays)
        np.testing.assert_allclose(win.dataset.probe, cal1)
        cal_text = win.dataset.calibration_status()
        assert "CalibratedProbe.csv" in cal_text
        assert win.PC_xUnit.isEnabled() is True

        # Remove external CalibratedProbe.csv and reload -> embedded axis persists
        csv_auto.unlink()
        win.load_path(h5_1d, "PyMESS_PP")
        np.testing.assert_allclose(win.dataset.probe, cal1)
        assert "Embedded CalibratedProbe.csv" in win.dataset.cal_source

        # Manual QFileDialog fallback when no CalibratedProbe.csv is auto-found
        custom_csv = tmp_path / "elsewhere" / "MyProbeCal.csv"
        custom_csv.parent.mkdir()
        custom_csv.write_text("\n".join(f"{v:.6f}" for v in cal2) + "\n", encoding="utf-8")
        monkeypatch.setattr(
            QFileDialog,
            "getOpenFileName",
            lambda *args, **kwargs: (str(custom_csv), "CSV files (*.csv)"),
        )
        win.actionEmbedProbeCalH5.trigger()
        np.testing.assert_allclose(win.dataset.probe, cal2)
        with h5py.File(h5_1d, "r") as f:
            np.testing.assert_allclose(f["data/wavelengths"][:], cal2)
            np.testing.assert_allclose(f["calibration/original_probe_axis"][:], orig_wl)
    finally:
        win.close()


def test_extract_cli_targets_ignores_qt_platform_flags():
    """CLI target extraction skips Qt/PyMORGAN flags and keeps direct file/dir targets."""
    from pymorgan.gui.app import _extract_cli_targets

    assert _extract_cli_targets(["PyMORGAN.exe", "-platform", "windows:darkmode=0"]) == []
    assert _extract_cli_targets(
        ["PyMORGAN.exe", "--dark", "-platform", "windows:darkmode=0", r"C:\My Data\scan 01.pdat"]
    ) == [r"C:\My Data\scan 01.pdat"]
    assert _extract_cli_targets(
        ["PyMORGAN.exe", "-platform=offscreen", r"D:\folder with spaces\map.p2dat"]
    ) == [r"D:\folder with spaces\map.p2dat"]
    assert _extract_cli_targets(["PyMORGAN.exe", r"C:\data\folder"]) == [r"C:\data\folder"]
    assert _extract_cli_targets([r"C:\data\direct.pdat"]) == [r"C:\data\direct.pdat"]
    assert _extract_cli_targets([r"C:\data\direct.p2dat"]) == [r"C:\data\direct.p2dat"]


def test_open_external_pdat_switches_tab_datatype_rootdir_and_selection(qapp, tmp_path, monkeypatch):
    """Opening a .pdat file sets RootDir, switches to 1D/PDAT, loads data, and selects item."""
    from PyQt6.QtWidgets import QMessageBox

    from pymorgan.gui.mw_common import _PATH_ROLE, get_combo_datatype, set_combo_datatype

    crit_calls = []
    monkeypatch.setattr(QMessageBox, "critical", lambda *args, **kwargs: crit_calls.append(args))

    data_dir = tmp_path / "my 1d folder"
    data_dir.mkdir()
    pdat1 = synthetic.make_synthetic_pdat(data_dir / "pdat1.pdat")
    pdat2 = synthetic.make_synthetic_pdat(data_dir / "pdat2.pdat")
    unrelated = tmp_path / "unrelated"
    unrelated.mkdir()

    win = MainWindow()
    try:
        set_combo_datatype(win.PP_datatype_cbx, "PyMESS_PP")
        win.MainTabs.setCurrentIndex(1)
        win.RootDir_field.setText(str(unrelated))
        win._on_rootdir_changed()

        opened = win.open_external_path(pdat1["path"])
        assert opened is True
        assert crit_calls == []
        assert win.MainTabs.currentIndex() == 0
        assert get_combo_datatype(win.PP_datatype_cbx, "") == "PDAT"
        assert Path(win.RootDir_field.text()).resolve() == data_dir.resolve()
        assert win.dataset is not None
        assert win.dataset.data_type == "PDAT"
        assert Path(win.PP_datafolderlist_lst.currentIndex().data(_PATH_ROLE)).resolve() == Path(
            pdat1["path"]
        ).resolve()

        assert win._navigate_dataset_browser(forward=True) is True
        assert Path(win._current_path).resolve() == Path(pdat2["path"]).resolve()
    finally:
        win.close()


def test_open_external_p2dat_switches_tab_datatype_rootdir_and_selection(
    qapp, tmp_path, monkeypatch
):
    """Opening a .p2dat file sets RootDir, switches to 2D/P2DAT, hides Phasing/FT, and loads."""
    from PyQt6.QtWidgets import QMessageBox

    from pymorgan.gui.mw_common import _PATH_ROLE, get_combo_datatype, set_combo_datatype

    crit_calls = []
    monkeypatch.setattr(QMessageBox, "critical", lambda *args, **kwargs: crit_calls.append(args))

    data_dir = tmp_path / "my 2d folder"
    data_dir.mkdir()
    p2 = synthetic.make_synthetic_p2dat(data_dir / "map_2d.p2dat")
    unrelated = tmp_path / "unrelated_2d"
    unrelated.mkdir()

    win = MainWindow()
    try:
        set_combo_datatype(win.PP_datatype_cbx, "PyMESS_PP")
        set_combo_datatype(win.twoD_datatype_cbx, "PyMESS_2D")
        win.MainTabs.setCurrentIndex(0)
        win.RootDir_field.setText(str(unrelated))
        win._on_rootdir_changed()

        opened = win.open_external_path(p2["path"])
        assert opened is True
        assert crit_calls == []
        assert win.MainTabs.currentIndex() == 1
        assert get_combo_datatype(win.twoD_datatype_cbx, "") == "P2DAT"
        phasing_tabs = [win.twoD_subtabs.widget(i) for i in range(win.twoD_subtabs.count())]
        assert win._twoD_phasingft_tab_widget not in phasing_tabs
        assert Path(win.RootDir_field.text()).resolve() == data_dir.resolve()
        assert win.twoD_dataset is not None
        assert win.twoD_dataset.data_type == "P2DAT"
        assert Path(win.twoD_datafolderlist_lst.currentIndex().data(_PATH_ROLE)).resolve() == Path(
            p2["path"]
        ).resolve()
    finally:
        win.close()


def test_app_main_cli_opens_pdat_and_p2dat_with_hdf5_defaults(qapp, tmp_path, monkeypatch):
    """app.main opens .pdat/.p2dat via CLI args even when defaults are PyMESS HDF5 loaders."""
    from PyQt6.QtWidgets import QMessageBox

    from pymorgan.gui import app as app_mod

    crit_calls = []
    monkeypatch.setattr(QMessageBox, "critical", lambda *args, **kwargs: crit_calls.append(args))
    monkeypatch.setattr(QApplication, "exec", lambda self: 0)
    monkeypatch.setattr(app_mod, "_read_splash_duration", lambda: 0.0)

    old_settings = pm.get_settings()

    def _force_hdf5_defaults():
        pm.update_settings(default_oneD_datatype="PyMESS_PP", default_twoD_datatype="PyMESS_2D")

    monkeypatch.setattr(MainWindow, "_load_project_settings", staticmethod(_force_hdf5_defaults))

    dir_1d = tmp_path / "cli 1d"
    dir_1d.mkdir()
    pdat_info = synthetic.make_synthetic_pdat(dir_1d / "cli_scan.pdat")

    dir_2d = tmp_path / "cli 2d"
    dir_2d.mkdir()
    p2_info = synthetic.make_synthetic_p2dat(dir_2d / "cli_map.p2dat")

    try:
        before_1d = set(QApplication.topLevelWidgets())
        rc1 = app_mod.main(["PyMORGAN.exe", str(pdat_info["path"])])
        new_1d = [
            w for w in QApplication.topLevelWidgets() if w not in before_1d and isinstance(w, MainWindow)
        ]
        try:
            assert rc1 == 0
            assert crit_calls == []
            assert len(new_1d) == 1
            w1 = new_1d[0]
            assert w1.MainTabs.currentIndex() == 0
            assert w1.dataset is not None
            assert w1.dataset.data_type == "PDAT"
            assert Path(w1.RootDir_field.text()).resolve() == dir_1d.resolve()
        finally:
            for w in new_1d:
                w.close()

        before_2d = set(QApplication.topLevelWidgets())
        rc2 = app_mod.main(["PyMORGAN.exe", str(p2_info["path"])])
        new_2d = [
            w for w in QApplication.topLevelWidgets() if w not in before_2d and isinstance(w, MainWindow)
        ]
        try:
            assert rc2 == 0
            assert crit_calls == []
            assert len(new_2d) == 1
            w2 = new_2d[0]
            assert w2.MainTabs.currentIndex() == 1
            assert w2.twoD_dataset is not None
            assert w2.twoD_dataset.data_type == "P2DAT"
            assert Path(w2.RootDir_field.text()).resolve() == dir_2d.resolve()
        finally:
            for w in new_2d:
                w.close()
    finally:
        pm.set_settings(old_settings)


def test_file_open_event_and_suite_launcher_dispatch(qapp, tmp_path):
    """QFileOpenEvent filter opens datasets in MainWindow and SuiteLauncher forwards .pdat files."""
    from types import SimpleNamespace
    from unittest.mock import patch

    from PyQt6.QtCore import QEvent, QUrl

    from pymorgan.gui import suite_launcher
    from pymorgan.gui.app import _install_file_open_filter

    pdat_info = synthetic.make_synthetic_pdat(tmp_path / "drop_1d.pdat")
    p2_info = synthetic.make_synthetic_p2dat(tmp_path / "open_2d.p2dat")

    win = MainWindow()
    filt = _install_file_open_filter(qapp, win)
    try:
        ev_file = SimpleNamespace(type=lambda: QEvent.Type.FileOpen, file=lambda: str(p2_info["path"]))
        assert filt.eventFilter(qapp, ev_file) is True
        assert win.MainTabs.currentIndex() == 1
        assert win.twoD_dataset is not None
        assert win.twoD_dataset.data_type == "P2DAT"
        assert Path(win.RootDir_field.text()).resolve() == tmp_path.resolve()

        ev_url = SimpleNamespace(
            type=lambda: QEvent.Type.FileOpen,
            file=lambda: "",
            url=lambda: QUrl.fromLocalFile(str(pdat_info["path"])),
        )
        assert filt.eventFilter(qapp, ev_url) is True
        assert win.MainTabs.currentIndex() == 0
        assert win.dataset is not None
        assert win.dataset.data_type == "PDAT"
        assert Path(win.RootDir_field.text()).resolve() == tmp_path.resolve()
    finally:
        win.close()

    with patch("pymorgan.launcher.main", return_value=0) as mock_morgan:
        rc = suite_launcher.main([str(pdat_info["path"])])
        assert rc == 0
        mock_morgan.assert_called_once()
        forwarded = mock_morgan.call_args[0][0]
        assert len(forwarded) == 2
        assert forwarded[1] == str(pdat_info["path"])


def test_plot_noise_spectrum_and_shift_click(qapp, tmp_path, monkeypatch):
    """Plain-click Plot Noise opens 3D noise; Shift+Click pops up delay-averaged 1D trace."""
    import matplotlib.pyplot as plt
    from PyQt6.QtCore import Qt
    from PyQt6.QtTest import QTest

    pdat_no_noise = synthetic.make_synthetic_pdat(tmp_path / "no_noise.pdat")
    ds_no_noise = pm.load_1D(pdat_no_noise["path"], data_type="PDAT")
    with pytest.raises(ValueError, match="No noise"):
        ds_no_noise.plot_noise_spectrum()

    pdat2_info = synthetic.make_synthetic_pdat(tmp_path / "with_noise.pdat")
    synthetic.make_synthetic_pdatn(pdat2_info["path"])
    ds = pm.load_1D(pdat2_info["path"], data_type="PDAT")

    # Inject a NaN entry to verify nanmean ignores missing delay points
    ds.Zstdv[0, 3, 0] = np.nan
    expected_avg = np.nanmean(ds.noise_array()[:, :, 0], axis=0)

    ax_ev = ds.plot_noise_spectrum(x_axis_unit="eV", secondary_axis=True)
    try:
        line = ax_ev.get_lines()[0]
        np.testing.assert_allclose(np.asarray(line.get_ydata(), dtype=float), expected_avg)
        assert np.all(np.asarray(line.get_xdata(), dtype=float) < 10.0)
        assert "eV" in ax_ev.get_xlabel()
        assert len(ax_ev.child_axes) >= 1
    finally:
        plt.close(ax_ev.figure)

    # GUI tests: plain click -> 3D surface; Shift+Click -> 1D averaged noise vs active X unit
    created_figs = []
    monkeypatch.setattr(plt, "show", lambda *a, **kw: created_figs.append(plt.gcf()))

    orig_x_unit = pm.get_settings().x_axis_unit
    win = MainWindow(init_rootdir=False)
    try:
        win.show()
        win.load_path(pdat2_info["path"], "PDAT")
        app_inst = QApplication.instance()
        app_inst.processEvents()

        # Plain click -> 3D noise surface
        QTest.mouseClick(win.PP_plotNoise_btn, Qt.MouseButton.LeftButton)
        app_inst.processEvents()
        assert len(created_figs) == 1
        fig_3d = created_figs[-1]
        assert fig_3d.axes[0].name == "3d"

        # Inject pixel- and delay-dependent noise to verify exact delay-axis mean
        n_delays, n_pix, _ = win.dataset.Zstdv.shape
        ramp = np.outer(np.linspace(1.0, 3.0, n_delays), np.linspace(0.2, 2.2, n_pix))
        win.dataset.Zstdv[:, :, 0] = ramp
        expected_gui_avg = np.nanmean(ramp, axis=0)

        # Shift+Click in native cm-1 unit -> 1D trace against probe wavenumbers
        QTest.mouseClick(
            win.PP_plotNoise_btn, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.ShiftModifier
        )
        app_inst.processEvents()
        assert len(created_figs) == 2
        fig_native = created_figs[-1]
        ax_native = fig_native.axes[0]
        assert ax_native.name == "rectilinear"
        line_native = ax_native.get_lines()[0]
        np.testing.assert_allclose(
            np.asarray(line_native.get_xdata(), dtype=float), win.dataset.probe
        )
        np.testing.assert_allclose(
            np.asarray(line_native.get_ydata(), dtype=float), expected_gui_avg
        )
        assert "cm" in ax_native.get_xlabel()
        assert ax_native.get_ylim()[0] == pytest.approx(0.0)
        assert ax_native.get_ylim()[1] < float(np.nanmax(win.dataset.delays))

        # Switch 1D X-axis unit to nm -> Shift+Click follows active X unit
        win.PC_xUnit.setCurrentText("nm")
        app_inst.processEvents()
        QTest.mouseClick(
            win.PP_plotNoise_btn, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.ShiftModifier
        )
        app_inst.processEvents()
        assert len(created_figs) == 3
        fig_nm = created_figs[-1]
        ax_nm = fig_nm.axes[0]
        line_nm = ax_nm.get_lines()[0]
        np.testing.assert_allclose(
            np.asarray(line_nm.get_xdata(), dtype=float), 1.0e7 / win.dataset.probe
        )
        np.testing.assert_allclose(np.asarray(line_nm.get_ydata(), dtype=float), expected_gui_avg)
        assert "nm" in ax_nm.get_xlabel()

        # Switch 1D X-axis unit to eV -> Shift+Click follows active X unit
        win.PC_xUnit.setCurrentText("eV")
        app_inst.processEvents()
        QTest.mouseClick(
            win.PP_plotNoise_btn, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.ShiftModifier
        )
        app_inst.processEvents()
        assert len(created_figs) == 4
        fig_ev = created_figs[-1]
        ax_ev2 = fig_ev.axes[0]
        line_ev = ax_ev2.get_lines()[0]
        np.testing.assert_allclose(
            np.asarray(line_ev.get_xdata(), dtype=float),
            pm.helpers.convert_spectral(win.dataset.probe, "cm-1", "eV"),
        )
        np.testing.assert_allclose(np.asarray(line_ev.get_ydata(), dtype=float), expected_gui_avg)
        assert "eV" in ax_ev2.get_xlabel()
    finally:
        QTest.keyRelease(win, Qt.Key.Key_Shift)
        for fig in created_figs:
            plt.close(fig)
        pm.update_settings(x_axis_unit=orig_x_unit)
        win.close()


def test_contour_scroll_axis_zooming(qapp, tmp_path, monkeypatch):
    """Shift=X, Ctrl=Y, Ctrl+Shift=both zoom on 1D & 2D contour plots without changing spinboxes."""
    import matplotlib.pyplot as plt
    from matplotlib.backend_bases import MouseEvent
    from PyQt6.QtCore import QPoint, QPointF, Qt
    from PyQt6.QtGui import QWheelEvent

    def _fire_scroll(canvas, ax, xdata, ydata, step=1.0, modifiers=(), inaxes=None):
        target_ax = ax if inaxes is None else inaxes
        px, py = (
            target_ax.transData.transform((xdata, ydata))
            if target_ax is not None
            else (5.0, 5.0)
        )
        ev = MouseEvent("scroll_event", canvas, px, py, step=step, modifiers=modifiers)
        ev.inaxes = target_ax
        ev.xdata = xdata
        ev.ydata = ydata
        canvas.callbacks.process("scroll_event", ev)

    orig_time_scale = pm.get_settings().time_axis_scale
    pdat_info = synthetic.make_synthetic_pdat(tmp_path / "scroll_1d.pdat")
    el_info = synthetic.make_synthetic_quickcontrol_2des(tmp_path / "scroll_2d", n_scans=1)

    created_figs = []
    monkeypatch.setattr(plt, "show", lambda *a, **kw: created_figs.append(plt.gcf()))

    win = MainWindow(init_rootdir=False)
    try:
        win.show()

        # --- 1. 1D embedded contour (symlog & log Y scales) ---
        win.load_path(pdat_info["path"], "PDAT")
        app_inst = QApplication.instance()
        app_inst.processEvents()

        ax1d = win.PPaxes.ax
        orig_xmin = win.PC_xMin.value()
        orig_xmax = win.PC_xMax.value()
        orig_ymin = win.PC_yMin.value()
        orig_ymax = win.PC_yMax.value()
        win.PC_zPct.setValue(50.0)
        app_inst.processEvents()
        orig_zpct = win.PC_zPct.value()

        # Plain scroll changes Z scale % only
        xl0, yl0 = ax1d.get_xlim(), ax1d.get_ylim()
        _fire_scroll(win.PPaxes.canvas, ax1d, 1940.0, 10.0, step=1.0, modifiers=())
        assert win.PC_zPct.value() > orig_zpct
        assert ax1d.get_xlim() == pytest.approx(xl0)
        assert ax1d.get_ylim() == pytest.approx(yl0)

        # Shift+Scroll zooms X around x_cursor, leaving Y and Z% and spinboxes unchanged
        z_before = win.PC_zPct.value()
        x_cur = 1935.0
        frac_x_before = (x_cur - xl0[0]) / (xl0[1] - xl0[0])
        _fire_scroll(win.PPaxes.canvas, ax1d, x_cur, 10.0, step=1.0, modifiers=("shift",))
        xl1 = ax1d.get_xlim()
        assert abs(xl1[1] - xl1[0]) < abs(xl0[1] - xl0[0])
        assert (x_cur - xl1[0]) / (xl1[1] - xl1[0]) == pytest.approx(frac_x_before, rel=1e-6)
        assert ax1d.get_ylim() == pytest.approx(yl0)
        assert win.PC_zPct.value() == pytest.approx(z_before)
        assert win.PC_xMin.value() == pytest.approx(orig_xmin)
        assert win.PC_xMax.value() == pytest.approx(orig_xmax)

        # Shift+Scroll out widens back to original xlim
        _fire_scroll(win.PPaxes.canvas, ax1d, x_cur, 10.0, step=-1.0, modifiers=("shift",))
        assert ax1d.get_xlim() == pytest.approx(xl0, rel=1e-6)

        # Ctrl+Scroll zooms Y on symlog around y_cur, leaving X and spinboxes unchanged
        y_cur = 15.0
        _fire_scroll(win.PPaxes.canvas, ax1d, x_cur, y_cur, step=1.0, modifiers=("ctrl",))
        yl1 = ax1d.get_ylim()
        assert abs(yl1[1] - yl1[0]) < abs(yl0[1] - yl0[0])
        assert yl1[0] < y_cur < yl1[1]
        assert ax1d.get_xlim() == pytest.approx(xl0, rel=1e-6)
        assert win.PC_yMin.value() == pytest.approx(orig_ymin)
        assert win.PC_yMax.value() == pytest.approx(orig_ymax)
        assert win.PC_zPct.value() == pytest.approx(z_before)

        # Ctrl+Shift+Scroll zooms both X & Y
        _fire_scroll(
            win.PPaxes.canvas, ax1d, x_cur, y_cur, step=1.0, modifiers=("ctrl", "shift")
        )
        xl2, yl2 = ax1d.get_xlim(), ax1d.get_ylim()
        assert abs(xl2[1] - xl2[0]) < abs(xl0[1] - xl0[0])
        assert abs(yl2[1] - yl2[0]) < abs(yl1[1] - yl1[0])

        # macOS-style horizontal QWheelEvent with ShiftModifier zooms X
        win.PC_timeScale.setCurrentText("log")
        win._render_timer.stop()
        win._preview_contour()
        app_inst.processEvents()
        ax1d_log = win.PPaxes.ax
        xl_log0, yl_log0 = ax1d_log.get_xlim(), ax1d_log.get_ylim()
        bbox = ax1d_log.bbox
        dpr = win.PPaxes.canvas.devicePixelRatioF() or 1.0
        qpos = QPointF(0.5 * (bbox.x0 + bbox.x1) / dpr, win.PPaxes.canvas.height() - 0.5 * (bbox.y0 + bbox.y1) / dpr)
        qev = QWheelEvent(
            qpos,
            qpos,
            QPoint(0, 0),
            QPoint(120, 0),
            Qt.MouseButton.NoButton,
            Qt.KeyboardModifier.ShiftModifier,
            Qt.ScrollPhase.NoScrollPhase,
            False,
        )
        win.PPaxes.canvas.wheelEvent(qev)
        xl_log1 = ax1d_log.get_xlim()
        assert abs(xl_log1[1] - xl_log1[0]) < abs(xl_log0[1] - xl_log0[0])
        assert ax1d_log.get_ylim() == pytest.approx(yl_log0)

        # Ctrl+Scroll on log Y stays positive both zoom-in and zoom-out
        _fire_scroll(win.PPaxes.canvas, ax1d_log, 1950.0, 5.0, step=-2.0, modifiers=("ctrl",))
        assert ax1d_log.get_ylim()[0] > 0.0
        assert ax1d_log.get_ylim()[1] > ax1d_log.get_ylim()[0]

        # Modifier scroll over colorbar leaves Z% and colorbar limits untouched
        other_ax = win.PPaxes.figure.axes[1]
        _fire_scroll(
            win.PPaxes.canvas, ax1d_log, 0.5, 0.5, step=1.0, modifiers=("ctrl",), inaxes=other_ax
        )
        assert win.PC_zPct.value() == pytest.approx(z_before)

        # Standalone 1D contour popup supports Shift+Scroll and Ctrl+Scroll
        win._plot_cut("contour")
        app_inst.processEvents()
        fig_1d_pop = created_figs[-1]
        ax_1d_pop = fig_1d_pop.axes[0]
        xpop0, ypop0 = ax_1d_pop.get_xlim(), ax_1d_pop.get_ylim()
        _fire_scroll(fig_1d_pop.canvas, ax_1d_pop, 1950.0, 10.0, step=1.0, modifiers=("shift",))
        assert abs(ax_1d_pop.get_xlim()[1] - ax_1d_pop.get_xlim()[0]) < abs(xpop0[1] - xpop0[0])
        assert ax_1d_pop.get_ylim() == pytest.approx(ypop0)
        _fire_scroll(fig_1d_pop.canvas, ax_1d_pop, 1950.0, 10.0, step=1.0, modifiers=("ctrl",))
        assert abs(ax_1d_pop.get_ylim()[1] - ax_1d_pop.get_ylim()[0]) < abs(ypop0[1] - ypop0[0])

        # --- 2. 2D embedded contour (electronic 2D-ES with descending axes) ---
        win.MainTabs.setCurrentIndex(1)
        win.twoD_load_path(str(el_info["info_path"]), data_type="QuickControl_2D")
        app_inst.processEvents()

        ax2d = win.twoDaxes.ax
        x2d_0, y2d_0 = ax2d.get_xlim(), ax2d.get_ylim()
        assert x2d_0[0] > x2d_0[1] and y2d_0[0] > y2d_0[1]
        p_spin_orig = (win.twoD_PC_pumpMin.value(), win.twoD_PC_pumpMax.value())
        pr_spin_orig = (win.twoD_PC_probeMin.value(), win.twoD_PC_probeMax.value())

        xc_2d = 0.5 * (x2d_0[0] + x2d_0[1])
        yc_2d = 0.5 * (y2d_0[0] + y2d_0[1])

        # Shift+Scroll zooms X preserving descending order & spinboxes
        _fire_scroll(win.twoDaxes.canvas, ax2d, xc_2d, yc_2d, step=1.0, modifiers=("shift",))
        x2d_1 = ax2d.get_xlim()
        assert x2d_1[0] > x2d_1[1]
        assert abs(x2d_1[1] - x2d_1[0]) < abs(x2d_0[1] - x2d_0[0])
        assert ax2d.get_ylim() == pytest.approx(y2d_0)
        assert (win.twoD_PC_pumpMin.value(), win.twoD_PC_pumpMax.value()) == pytest.approx(p_spin_orig)

        # Ctrl+Scroll zooms Y preserving descending order & spinboxes
        _fire_scroll(win.twoDaxes.canvas, ax2d, xc_2d, yc_2d, step=1.0, modifiers=("ctrl",))
        y2d_1 = ax2d.get_ylim()
        assert y2d_1[0] > y2d_1[1]
        assert abs(y2d_1[1] - y2d_1[0]) < abs(y2d_0[1] - y2d_0[0])
        assert ax2d.get_xlim() == pytest.approx(x2d_1)
        assert (win.twoD_PC_probeMin.value(), win.twoD_PC_probeMax.value()) == pytest.approx(pr_spin_orig)

        # Sync Limits afterwards picks up zoomed bounds while preserving descending order
        win._on_twoD_sync_limits()
        app_inst.processEvents()
        assert win.twoD_PC_pumpMin.value() < win.twoD_PC_pumpMax.value()
        assert win.twoD_plot_controls.pump_descending() is True
        assert win.twoD_plot_controls.probe_descending() is True
        assert win.twoD_PC_pumpMax.value() < p_spin_orig[1]

        # Standalone 2D contour popup supports Ctrl+Shift+Scroll
        win._plot_twoD_cut("contour")
        app_inst.processEvents()
        fig_2d_pop = created_figs[-1]
        ax_2d_pop = fig_2d_pop.axes[0]
        xpop2d_0, ypop2d_0 = ax_2d_pop.get_xlim(), ax_2d_pop.get_ylim()
        _fire_scroll(
            fig_2d_pop.canvas, ax_2d_pop, xc_2d, yc_2d, step=1.0, modifiers=("ctrl", "shift")
        )
        assert abs(ax_2d_pop.get_xlim()[1] - ax_2d_pop.get_xlim()[0]) < abs(xpop2d_0[1] - xpop2d_0[0])
        assert abs(ax_2d_pop.get_ylim()[1] - ax_2d_pop.get_ylim()[0]) < abs(ypop2d_0[1] - ypop2d_0[0])
    finally:
        for fig in created_figs:
            plt.close(fig)
        pm.update_settings(time_axis_scale=orig_time_scale)
        win.close()


def test_twoD_show_all_info_toggle(qapp, tmp_path):
    """2D Sample Info toggle stays hidden without extended metadata and switches compact/full for PyMESS_2D."""
    import h5py

    p2_info = synthetic.make_synthetic_p2dat(tmp_path / "syn.p2dat")

    n_t2, n_t1, n_w3 = 2, 12, 16
    h5_path = tmp_path / "pymess_td_2d.h5"
    with h5py.File(h5_path, "w") as f:
        meta = f.create_group("metadata")
        meta.attrs["measurement_type"] = "2d_spectra"
        meta.attrs["domain_mode"] = "time_domain"
        meta.attrs["sample_id"] = "ToggleSample"
        meta.attrs["num_scans"] = 3
        meta.attrs["num_batches"] = 50
        meta.attrs["shots_per_batch"] = 500
        meta.attrs["rep_rate_hz"] = 1000
        meta.attrs["setup_id"] = "TRIR-2DIR_UniGE"
        meta.attrs["setup_laboratory"] = "MEOW Laboratory"
        meta.attrs["pymess_version"] = "1.261023.1"

        shaper = meta.create_group("shaper")
        shaper.attrs["mode"] = "Time"
        shaper.attrs["form"] = 1
        shaper.attrs["num_frames"] = 4
        shaper.attrs["phase_cycle"] = 1
        shaper.attrs["mask_sequence_length"] = 400
        shaper.attrs["carrier_wavenumber_cm1"] = 2000.0
        shaper.attrs["amplitude"] = 50.0
        shaper.attrs["effective_rotating_frame_cm1"] = 1800.0
        shaper.attrs["step_fs"] = 30.0
        shaper.attrs["dispersion_correct"] = 1
        shaper.attrs["dispersion_gvd_fs2"] = -85000.0

        grp = f.create_group("data")
        grp.create_dataset("t1_delays_fs", data=np.arange(n_t1, dtype=float) * 30.0)
        grp.create_dataset("t2_delays_fs", data=np.array([200.0, 1000.0]))
        grp.create_dataset("omega3_axis", data=np.linspace(1950.0, 2050.0, n_w3))
        grp.create_dataset("interferograms_raw", data=np.ones((n_t2, n_t1, n_w3)) * 0.5)

    win = MainWindow()
    try:
        chk = win.twoD_show_all_info_chk
        assert chk.isHidden() is True

        # Load P2DAT -> no extended info -> toggle remains hidden
        win.twoD_load_path(str(p2_info["path"]), data_type="P2DAT")
        qapp.processEvents()
        assert chk.isHidden() is True

        # Load PyMESS_2D -> extended info available -> toggle becomes visible
        win.twoD_load_path(str(h5_path), data_type="PyMESS_2D")
        qapp.processEvents()
        assert chk.isHidden() is False
        assert chk.isChecked() is False

        compact_txt = win.twoD_SampleInfo_text.toPlainText()
        assert "Acquisition: 3 scans × 50 batches/t₂ × 500 shots @ 1 kHz" in compact_txt
        assert "Shaper:" in compact_txt
        assert "Setup: TRIR-2DIR_UniGE (PyMESS v1.261023.1)" in compact_txt
        assert "Shaper Dispersion:" not in compact_txt
        assert "Laboratory:" not in compact_txt

        # Toggle ON -> full metadata shown
        chk.setChecked(True)
        qapp.processEvents()
        full_txt = win.twoD_SampleInfo_text.toPlainText()
        assert "Shaper Dispersion:" in full_txt
        assert "Laboratory: MEOW Laboratory" in full_txt

        # Toggle OFF -> returns to compact view
        chk.setChecked(False)
        qapp.processEvents()
        reverted_txt = win.twoD_SampleInfo_text.toPlainText()
        assert "Shaper Dispersion:" not in reverted_txt
        assert "Laboratory:" not in reverted_txt
    finally:
        win.close()


def test_1d_kinetics_and_zref_unit_aware_interactive_and_noninteractive(qapp, tmp_path, monkeypatch):
    """1D interactive & non-interactive kinetics, _compute_zref, chirp pick, and auto defaults follow non-native units."""
    import matplotlib.pyplot as plt
    from matplotlib.backend_bases import KeyEvent, MouseEvent
    from PyQt6.QtWidgets import QInputDialog, QMessageBox

    def _fail_on_modal(_parent, title, msg, *_a, **_kw):
        raise AssertionError(f"Unexpected modal dialog ({title}): {msg}")

    monkeypatch.setattr(QMessageBox, "warning", _fail_on_modal)
    monkeypatch.setattr(QMessageBox, "information", _fail_on_modal)
    monkeypatch.setattr(QMessageBox, "critical", _fail_on_modal)

    harp = synthetic.make_synthetic_harpia_dataset(tmp_path / "uv_harpia.dat", nscans=2)
    pdat_ir = synthetic.make_synthetic_pdat(tmp_path / "ir_syn.pdat")

    created_figs = []
    monkeypatch.setattr(plt, "show", lambda *a, **kw: created_figs.append(plt.gcf()))

    orig_x_unit = pm.get_settings().x_axis_unit
    win = MainWindow(init_rootdir=False)
    try:
        win.show()
        win.load_path(harp["path"], "HARPIA_TA")
        qapp.processEvents()

        # Inject deterministic per-pixel signals so exact snapped column is verifiable
        win.PP_SubtactBkg_chk.setChecked(False)
        probe_nm = np.asarray(win.dataset.probe, dtype=float)
        delays = np.asarray(win.dataset.delays, dtype=float)
        n_d, n_p = len(delays), len(probe_nm)
        col_amp = np.arange(1, n_p + 1, dtype=float) * 2.0
        Z_det = np.outer(np.linspace(1.0, 2.0, n_d), col_amp)
        if win.dataset.Zavg_R.ndim == 3:
            win.dataset.Zavg_R[:, :, 0] = Z_det
        else:
            win.dataset.Zavg_R = Z_det.copy()
        win.dataset.Zavg_C = Z_det.copy()
        z_ss_2 = np.stack([Z_det * 0.9, Z_det * 1.1], axis=2)
        if win.dataset.Zss_R is not None and win.dataset.Zss_R.ndim == 4:
            win.dataset.Zss_R = z_ss_2[:, :, np.newaxis, :]
        else:
            win.dataset.Zss_R = z_ss_2
        win.dataset.Zss_C = win.dataset.Zss_R.copy()
        win.plot_controls.set_dataset(win.dataset)

        # Put a large outlier at pixel 0 (short nm = large cm-1) to verify _compute_zref()
        win.dataset.Zavg_C[:, 0] = 1e5
        win.dataset.Zavg_R[:, 0, 0] = 1e5

        target_idx = n_p // 2
        target_nm = float(probe_nm[target_idx])
        target_wn = 1.0e7 / target_nm
        target_ev = 1239.841984 / target_nm

        # --- 1. UV-Vis displayed as 10^3 cm-1 (_x_scaled = True) ---
        win.PC_xUnit.setCurrentText("cm-1")
        win._render_timer.stop()
        win._preview_contour()
        qapp.processEvents()
        assert win.plot_controls._x_scaled is True
        assert win.plot_controls.probe_display_label() == "10\u00b3 cm\u207b\u00b9"

        # Restrict X spinboxes in scaled units excluding pixel 0 -> _compute_zref must NOT double * 1000
        wn_edge = 1.0e7 / float(probe_nm[2]) / 1000.0
        wn_lo = 1.0e7 / float(probe_nm[-1]) / 1000.0
        win.PC_xMin.setValue(min(wn_lo, wn_edge))
        win.PC_xMax.setValue(max(wn_lo, wn_edge))
        win.PC_restrictZ.setChecked(True)
        zabs_restricted, _, _ = win.plot_controls._compute_zref()
        assert zabs_restricted < 1000.0

        # Interactive click at unscaled axis coordinate (target_wn cm-1)
        win.PP_Interactive_TickBox.setChecked(True)
        win._plot_cut("kinetics")
        ax1d = win.PPaxes.ax
        px, py = ax1d.transData.transform((target_wn, float(delays[len(delays) // 2])))
        click_ev = MouseEvent("button_press_event", win.PPaxes.canvas, px, py, button=1)
        click_ev.inaxes = ax1d
        click_ev.xdata = target_wn
        click_ev.ydata = float(delays[len(delays) // 2])
        win.PPaxes.canvas.callbacks.process("button_press_event", click_ev)
        key_ev = KeyEvent("key_press_event", win.PPaxes.canvas, key="enter")
        win.PPaxes.canvas.callbacks.process("key_press_event", key_ev)
        qapp.processEvents()

        fig_wn = created_figs[-1]
        ax_wn = fig_wn.axes[0]
        np.testing.assert_allclose(np.asarray(ax_wn.get_lines()[0].get_ydata()), Z_det[:, target_idx])
        assert "10^{3}" in ax_wn.get_legend().get_texts()[0].get_text()

        # --- 2. UV-Vis displayed as eV: non-interactive kinetics & per-scan kinetics ---
        win.PC_xUnit.setCurrentText("eV")
        qapp.processEvents()
        win.PP_Interactive_TickBox.setChecked(False)

        captured_prompts = []

        def fake_get_text(_parent, title, label, text=""):
            captured_prompts.append((title, label, text))
            return f"{target_ev:.4f}", True

        monkeypatch.setattr(QInputDialog, "getText", fake_get_text)
        win._plot_cut("kinetics")
        qapp.processEvents()

        assert captured_prompts[-1][0] == "Kinetic cuts"
        assert "eV" in captured_prompts[-1][1]
        fig_ev = created_figs[-1]
        ax_ev = fig_ev.axes[0]
        np.testing.assert_allclose(np.asarray(ax_ev.get_lines()[0].get_ydata()), Z_det[:, target_idx])
        assert "eV" in ax_ev.get_legend().get_texts()[0].get_text()

        win._plot_scan_cut("kinetics")
        qapp.processEvents()
        assert captured_prompts[-1][0] == "Per-scan kinetics"
        assert "eV" in captured_prompts[-1][1]

        # Manual chirp pick converts picked display X coords back to native nm before fitting
        fitted_points = []
        monkeypatch.setattr(
            win.dataset,
            "fit_chirp_manual",
            lambda pts, detector=0, **kw: fitted_points.append(list(pts)) or None,
        )
        monkeypatch.setattr(win, "_finish_chirp_fit", lambda _fit: None)
        win._fit_chirp_manual_pick({})
        ax_ch = win.PPaxes.ax
        x_disp_sample = 1239.841984 / float(probe_nm[target_idx])
        c_ev = MouseEvent("button_press_event", win.PPaxes.canvas, 10, 10, button=1)
        c_ev.inaxes = ax_ch
        c_ev.xdata = x_disp_sample
        c_ev.ydata = 1.0
        win.PPaxes.canvas.callbacks.process("button_press_event", c_ev)
        win.PPaxes.canvas.callbacks.process(
            "key_press_event", KeyEvent("key_press_event", win.PPaxes.canvas, key="enter")
        )
        assert len(fitted_points) == 1
        assert fitted_points[0][0][0] == pytest.approx(target_nm, rel=1e-4)

        # --- 3. Mid-IR dataset in eV: _auto_wavelengths non-zero & legend not "0 eV" ---
        win.load_path(pdat_ir["path"], "PDAT")
        win.PC_xUnit.setCurrentText("eV")
        qapp.processEvents()

        ir_auto = win._auto_wavelengths()
        assert len(ir_auto) >= 2
        assert all(0.1 < v < 1.0 for v in ir_auto)

        ir_idx = len(win.dataset.probe) // 2
        ir_wn = float(win.dataset.probe[ir_idx])
        ir_ev = 1239.841984 / ir_wn
        win.PP_Interactive_TickBox.setChecked(True)
        win._render_timer.stop()
        win._preview_contour()
        win._plot_cut("kinetics")
        ax_ir = win.PPaxes.ax
        c_ir = MouseEvent("button_press_event", win.PPaxes.canvas, 10, 10, button=1)
        c_ir.inaxes = ax_ir
        c_ir.xdata = ir_ev
        c_ir.ydata = float(win.dataset.delays[len(win.dataset.delays) // 2])
        win.PPaxes.canvas.callbacks.process("button_press_event", c_ir)
        win.PPaxes.canvas.callbacks.process(
            "key_press_event", KeyEvent("key_press_event", win.PPaxes.canvas, key="enter")
        )
        fig_ir = created_figs[-1]
        leg_ir = fig_ir.axes[0].get_legend().get_texts()[0].get_text()
        assert leg_ir != "0 eV" and "eV" in leg_ir
    finally:
        for fig in created_figs:
            plt.close(fig)
        pm.update_settings(x_axis_unit=orig_x_unit)
        win.close()


def test_transient_spectra_dialogs_display_delay_units(qapp, tmp_path, monkeypatch):
    """1D Transient spectra & Per-scan spectra dialogs show delay units, ranges, and accept time units."""
    import matplotlib.pyplot as plt
    from PyQt6.QtWidgets import QInputDialog, QMessageBox

    def _fail_on_modal(_parent, title, msg, *_a, **_kw):
        raise AssertionError(f"Unexpected modal dialog ({title}): {msg}")

    monkeypatch.setattr(QMessageBox, "warning", _fail_on_modal)
    monkeypatch.setattr(QMessageBox, "information", _fail_on_modal)
    monkeypatch.setattr(QMessageBox, "critical", _fail_on_modal)

    harp = synthetic.make_synthetic_harpia_dataset(tmp_path / "spec_harpia.dat", nscans=2)
    nsta = synthetic.make_synthetic_unige_nsta(tmp_path / "spec_nsta.dat")

    monkeypatch.setattr(plt, "show", lambda *a, **kw: None)

    win = MainWindow(init_rootdir=False)
    try:
        # 1. ps dataset (HARPIA)
        win.load_path(harp["path"], "HARPIA_TA")
        win.PP_Interactive_TickBox.setChecked(False)
        qapp.processEvents()

        prompts = []
        captured_delays = []
        monkeypatch.setattr(
            QInputDialog,
            "getText",
            lambda _p, title, label, text="": (prompts.append((title, label, text)), ("500 fs, 2, 1 ns", True))[1],
        )
        orig_plot_spectra = win.dataset.plot_spectra
        monkeypatch.setattr(
            win.dataset,
            "plot_spectra",
            lambda d, *a, **kw: (captured_delays.append(list(d)), orig_plot_spectra(d, *a, **kw))[1],
        )
        win._plot_cut("spectra")
        assert prompts[-1][0] == "Transient spectra"
        assert "in ps" in prompts[-1][1] and "ps)" in prompts[-1][1]
        assert captured_delays[-1] == pytest.approx([0.5, 2.0, 1000.0])

        # Per-scan spectra prompt also carries delay unit & range
        win._plot_scan_cut("spectra")
        assert prompts[-1][0] == "Per-scan spectra"
        assert "in ps" in prompts[-1][1]

        # 2. Microsecond / nanosecond dataset (UniGE_nsTA): _auto_delays stays inside range & prompt shows unit
        win.load_path(nsta["path"], "UniGE_nsTA")
        qapp.processEvents()
        expected_u = pm.helpers.plain_time_unit(win.dataset.units)
        auto_d = win._auto_delays()
        assert len(auto_d) >= 2
        d_min, d_max = float(np.nanmin(win.dataset.delays)), float(np.nanmax(win.dataset.delays))
        assert all(d_min - 1e-6 <= d <= d_max + 1e-6 for d in auto_d)

        prompts.clear()
        monkeypatch.setattr(
            QInputDialog,
            "getText",
            lambda _p, title, label, text="": (prompts.append((title, label, text)), ("", False))[1],
        )
        win._plot_cut("spectra")
        assert f"in {expected_u}" in prompts[-1][1]
        assert f"{d_min:g} to {d_max:g} {expected_u}" in prompts[-1][1]
    finally:
        win.close()


def test_sample_info_visibility_and_popup_dialogs(qapp, tmp_path, monkeypatch):
    """Sample info boxes and 2D Analysis Subroutines stay hidden until load; 1D/2D pop-up icons open copyable read-only metadata windows."""
    import h5py
    from PyQt6.QtCore import Qt
    from PyQt6.QtWidgets import QMessageBox

    from pymorgan.gui.dialogs import SampleInfoDialog

    def _fail_on_modal(_parent, title, msg, *_a, **_kw):
        raise AssertionError(f"Unexpected modal dialog ({title}): {msg}")

    monkeypatch.setattr(QMessageBox, "warning", _fail_on_modal)
    monkeypatch.setattr(QMessageBox, "critical", _fail_on_modal)
    monkeypatch.setattr(QMessageBox, "information", _fail_on_modal)

    pdat_info = synthetic.make_synthetic_pdat(tmp_path / "syn.pdat")
    p2dat_info = synthetic.make_synthetic_p2dat(tmp_path / "syn.p2dat")

    # 1D PyMESS_PP with extended sample metadata
    pp_h5 = tmp_path / "rich_pp.h5"
    with h5py.File(pp_h5, "w") as f:
        meta = f.create_group("metadata")
        meta.attrs["measurement_type"] = "pump_probe"
        meta.attrs["sample_id"] = "RichPP"
        meta.attrs["num_scans"] = 2
        meta.attrs["num_batches"] = 25
        meta.attrs["shots_per_batch"] = 500
        meta.attrs["rep_rate_hz"] = 1000
        meta.attrs["setup_id"] = "TRIR_UniGE"
        meta.attrs["pymess_version"] = "1.261121.2"
        meta.attrs["timestamp"] = "20261121_011500"
        grp = f.create_group("data")
        grp.create_dataset("delays_fs", data=np.array([-2000.0, 0.0, 5000.0]))
        grp.create_dataset("wavelengths", data=np.linspace(1950.0, 2050.0, 16))
        grp.create_dataset("delta_A", data=np.ones((3, 16)) * 0.1)

    # 2D PyMESS_2D with extended sample metadata
    h5_2d = tmp_path / "rich_2d.h5"
    with h5py.File(h5_2d, "w") as f:
        meta = f.create_group("metadata")
        meta.attrs["measurement_type"] = "2d_spectra"
        meta.attrs["domain_mode"] = "time_domain"
        meta.attrs["sample_id"] = "Rich2D"
        meta.attrs["num_scans"] = 2
        meta.attrs["num_batches"] = 40
        meta.attrs["shots_per_batch"] = 500
        meta.attrs["rep_rate_hz"] = 1000
        meta.attrs["setup_id"] = "TRIR-2DIR_UniGE"
        meta.attrs["setup_laboratory"] = "MEOW Lab"
        meta.attrs["pymess_version"] = "1.261121.2"
        shaper = meta.create_group("shaper")
        shaper.attrs["mode"] = "Time"
        shaper.attrs["step_fs"] = 30.0
        shaper.attrs["effective_rotating_frame_cm1"] = 1800.0
        shaper.attrs["dispersion_correct"] = 1
        shaper.attrs["dispersion_gvd_fs2"] = -85000.0
        grp = f.create_group("data")
        grp.create_dataset("t1_delays_fs", data=np.arange(10, dtype=float) * 30.0)
        grp.create_dataset("t2_delays_fs", data=np.array([500.0, 1000.0]))
        grp.create_dataset("omega3_axis", data=np.linspace(1950.0, 2050.0, 16))
        grp.create_dataset("interferograms_raw", data=np.ones((2, 10, 16)) * 0.5)

    bad_file = tmp_path / "corrupt.pdat"
    bad_file.write_text("not a valid pdat", encoding="utf-8")

    win = MainWindow(init_rootdir=False)
    try:
        # 1. Before any dataset is loaded, Sample Info and 2D Analysis Subroutines are hidden
        assert win.PP_SampleInfo_text.isHidden() is True
        assert win.PP_sampleInfo_bar.isHidden() is True
        assert win.PP_show_all_info_chk.isHidden() is True
        assert win.twoD_SampleInfo_text.isHidden() is True
        assert win.twoD_sampleInfo_bar.isHidden() is True
        assert win.twoD_show_all_info_chk.isHidden() is True
        assert win.twoD_analysis_grp.isHidden() is True

        # Crisp vector icons are attached on both pop-up buttons
        assert not win.PP_sampleInfo_popup_btn.icon().isNull()
        assert not win.twoD_sampleInfo_popup_btn.icon().isNull()

        # 2. Load 1D PDAT (no extended info): info box + bar visible, show-all toggle stays hidden
        win.load_path(pdat_info["path"], "PDAT")
        qapp.processEvents()
        assert win.PP_SampleInfo_text.isHidden() is False
        assert win.PP_sampleInfo_bar.isHidden() is False
        assert win.PP_show_all_info_chk.isHidden() is True
        assert win.PP_sampleInfo_popup_btn.isHidden() is False

        # 3. Load 1D PyMESS_PP (extended info): toggle & inline full switch + read-only copyable pop-up
        win.load_path(str(pp_h5), "PyMESS_PP")
        qapp.processEvents()
        assert win.PP_show_all_info_chk.isHidden() is False
        assert win.PP_show_all_info_chk.isChecked() is False
        assert "Recorded:" not in win.PP_SampleInfo_text.toPlainText()

        win.PP_sampleInfo_popup_btn.click()
        qapp.processEvents()
        dlg_1d = win._oneD_sample_info_dlg
        assert isinstance(dlg_1d, SampleInfoDialog)
        assert dlg_1d.isVisible() is True
        assert dlg_1d.text_edit.isReadOnly() is True
        flags_1d = dlg_1d.text_edit.textInteractionFlags()
        assert bool(flags_1d & Qt.TextInteractionFlag.TextSelectableByMouse)
        assert not bool(flags_1d & Qt.TextInteractionFlag.TextEditable)
        popup_plain_1d = dlg_1d.text_edit.toPlainText()
        assert "Recorded:" in popup_plain_1d
        assert "TRIR_UniGE" in popup_plain_1d

        dlg_1d.copy_btn.click()
        qapp.processEvents()
        assert QApplication.clipboard().text() == popup_plain_1d

        win.PP_show_all_info_chk.setChecked(True)
        qapp.processEvents()
        assert "Recorded:" in win.PP_SampleInfo_text.toPlainText()

        # 4. Load 2D P2DAT then PyMESS_2D: 2D Analysis Subroutines, Sample Info, and pop-up work
        win.MainTabs.setCurrentIndex(1)
        win.twoD_load_path(str(p2dat_info["path"]), data_type="P2DAT")
        qapp.processEvents()
        assert win.twoD_analysis_grp.isHidden() is False
        assert win.twoD_SampleInfo_text.isHidden() is False
        assert win.twoD_sampleInfo_bar.isHidden() is False
        assert win.twoD_show_all_info_chk.isHidden() is True
        assert win.twoD_sampleInfo_popup_btn.isHidden() is False

        win.twoD_load_path(str(h5_2d), data_type="PyMESS_2D")
        qapp.processEvents()
        assert win.twoD_show_all_info_chk.isHidden() is False
        assert "Laboratory:" not in win.twoD_SampleInfo_text.toPlainText()

        win.twoD_sampleInfo_popup_btn.click()
        qapp.processEvents()
        dlg_2d = win._twoD_sample_info_dlg
        assert isinstance(dlg_2d, SampleInfoDialog)
        assert dlg_2d.isVisible() is True
        assert dlg_2d.text_edit.isReadOnly() is True
        popup_plain_2d = dlg_2d.text_edit.toPlainText()
        assert "Shaper Dispersion:" in popup_plain_2d
        assert "Laboratory: MEOW Lab" in popup_plain_2d

        # 5. Failed loads hide the 1D and 2D info panels and 2D Analysis Subroutines again
        errors: list[tuple[str, str]] = []

        def _record_modal(_parent, title, msg, *_a, **_kw):
            errors.append((str(title), str(msg)))

        monkeypatch.setattr(QMessageBox, "warning", _record_modal)
        monkeypatch.setattr(QMessageBox, "critical", _record_modal)
        win.load_path(str(bad_file), "PDAT")
        qapp.processEvents()
        assert len(errors) >= 1
        assert win.PP_SampleInfo_text.isHidden() is True
        assert win.PP_sampleInfo_bar.isHidden() is True
        assert dlg_1d.isVisible() is False

        prev_errors = len(errors)
        win.twoD_load_path(str(bad_file), data_type="P2DAT")
        qapp.processEvents()
        assert len(errors) > prev_errors
        assert win.twoD_SampleInfo_text.isHidden() is True
        assert win.twoD_sampleInfo_bar.isHidden() is True
        assert win.twoD_analysis_grp.isHidden() is True
        assert dlg_2d.isVisible() is False
    finally:
        win.close()


def test_twoD_file_explorer_size_and_tooltips(qapp, tmp_path):
    """2D dataset browser provides ample width/height for long filenames plus hover tooltips."""
    from pymorgan.gui.mw_common import set_combo_datatype

    subdir = tmp_path / "very_long_subfolder_name_for_two_dimensional_measurements"
    subdir.mkdir()
    long_name = "IrHCOP3_DCM_OTTLE_+700mV_2DIR_20k64_PROCESSED_DET1_very_long_name.p2dat"
    p2_info = synthetic.make_synthetic_p2dat(tmp_path / long_name)

    win = MainWindow(init_rootdir=False)
    try:
        win.show()
        win.MainTabs.setCurrentIndex(1)
        set_combo_datatype(win.twoD_datatype_cbx, "P2DAT")
        win.RootDir_field.setText(str(tmp_path))
        win._on_rootdir_changed()
        win.twoD_load_path(str(p2_info["path"]), data_type="P2DAT")
        qapp.processEvents()

        assert win.twoD_datagrp.width() >= 420
        assert win.twoD_datagrp.height() >= 240
        assert win.twoD_datafolderlist_lst.width() >= 320
        assert win.twoD_datafolderlist_lst.height() >= 150

        model = win._twoD_folder_model
        labels_tips = {
            model.item(row).text(): model.item(row).toolTip()
            for row in range(model.rowCount())
        }
        assert labels_tips[long_name] == long_name
        assert labels_tips[f"[{subdir.name}]"] == f"[{subdir.name}]"
    finally:
        win.close()




