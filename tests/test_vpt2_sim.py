"""Tests for PyMORGAN's native VPT2/GVPT2 2D-IR simulator and recipe loader."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

import pymorgan as pm
from pymorgan.twoD.sim_vpt2 import (
    Vpt2Eigenstates,
    Vpt2SimConfig,
    Vpt2SimulationCancelled,
    apply_fundamental_shifts,
    load_vpt2_recipe,
    save_vpt2_recipe,
    simulate_vpt2_2dir_slice,
    synthesize_vpt2_dataset,
)


def _make_2mode_eig() -> Vpt2Eigenstates:
    e1 = np.array([860.0, 1700.0], dtype=np.float64)
    e2 = np.array([1710.0, 2555.0, 3375.0], dtype=np.float64)
    mu01 = np.array([[0.12, 0.0, 0.0], [0.0, 0.22, 0.0]], dtype=np.float64)
    mu12 = np.zeros((2, 3, 3), dtype=np.float64)
    mu12[0, 0] = [np.sqrt(2.0) * 0.12, 0.0, 0.0]
    mu12[0, 1] = [0.0, 0.22, 0.0]
    mu12[1, 1] = [0.12, 0.0, 0.0]
    mu12[1, 2] = [0.0, np.sqrt(2.0) * 0.22, 0.0]
    return Vpt2Eigenstates(
        method="hdcpt2",
        zero_point_energy_cm1=1280.0,
        x_matrix_cm1=np.array([[-10.0, -5.0], [-5.0, -25.0]]),
        energies_1q_cm1=e1,
        energies_2q_cm1=e2,
        eigvecs_1q=np.vstack([np.eye(2), np.zeros((3, 2))]),
        eigvecs_2q=np.vstack([np.zeros((2, 3)), np.eye(3)]),
        mu_01_au=mu01,
        mu_02_au=np.zeros((3, 3), dtype=np.float64),
        mu_12_au=mu12,
        labels_1q=("1_0", "1_1"),
        labels_2q=("2_0", "1_0_1_1", "2_1"),
    )


def test_vpt2_rectangular_decomposition_coherences_and_shifts() -> None:
    eig = _make_2mode_eig()
    cfg = Vpt2SimConfig(
        pump_range_cm1=(800.0, 920.0),
        probe_range_cm1=(1630.0, 1770.0),
        use_resolution=False,
        n_pump=41,
        n_probe=51,
        waiting_times_fs=(0.0, 250.0),
        include_interstate_coherences=False,
        polarizations=("ZZZZ", "ZZXX"),
        include_components=True,
        include_diagonal=True,
        include_diff=True,
    )
    ds = synthesize_vpt2_dataset(eig, cfg, sample_name="asymmetric")
    assert ds.data_type == "VPT2_SIM"
    assert ds.Z.shape == (41, 51, 2)
    assert "Diff (ZZZZ - 3*ZZXX)" in ds.state_names
    assert "ZZZZ (Cross-Peaks Only)" in ds.state_names
    assert "ZZZZ (Diagonal Only)" in ds.state_names

    sl = simulate_vpt2_2dir_slice(eig, cfg, polarization="ZZZZ", waiting_time_fs=250.0)
    np.testing.assert_allclose(sl["gsb_se"] + sl["esa"], sl["signal"], rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(sl["diagonal"] + sl["cross_peaks"], sl["signal"], rtol=1e-12, atol=1e-14)

    # Toggle interstate coherences changes the spectrum at t2 > 0
    cfg_coh = Vpt2SimConfig(
        pump_range_cm1=(800.0, 920.0),
        probe_range_cm1=(1630.0, 1770.0),
        use_resolution=False,
        n_pump=41,
        n_probe=51,
        include_interstate_coherences=True,
        interstate_dephasing_cm1=10.0,
    )
    sl_coh = simulate_vpt2_2dir_slice(eig, cfg_coh, polarization="ZZZZ", waiting_time_fs=250.0)
    assert float(np.max(np.abs(sl_coh["signal"] - sl["signal"]))) > 0.0

    # Fundamental shift propagates to 1q and 2q via occupations
    shifted = apply_fundamental_shifts(eig, (10.0, -20.0))
    np.testing.assert_allclose(shifted.energies_1q_cm1, [870.0, 1680.0])
    np.testing.assert_allclose(shifted.energies_2q_cm1, [1730.0, 2545.0, 3335.0])


def test_vpt2_recipe_roundtrip_and_auto_detect(tmp_path: Path) -> None:
    eig = _make_2mode_eig()
    eig_path = tmp_path / "sub" / "eigenstates.json"
    eig_path.parent.mkdir(parents=True, exist_ok=True)
    import json

    eig_path.write_text(
        json.dumps(
            {
                "pymorgan_schema": "vpt2_eigenstates_v1",
                "method": eig.method,
                "zero_point_energy_cm1": eig.zero_point_energy_cm1,
                "x_matrix_cm1": eig.x_matrix_cm1.tolist(),
                "energies_1q_cm1": eig.energies_1q_cm1.tolist(),
                "energies_2q_cm1": eig.energies_2q_cm1.tolist(),
                "eigvecs_1q": eig.eigvecs_1q.tolist(),
                "eigvecs_2q": eig.eigvecs_2q.tolist(),
                "mu_01_au": eig.mu_01_au.tolist(),
                "mu_02_au": eig.mu_02_au.tolist(),
                "mu_12_au": eig.mu_12_au.tolist(),
                "labels_1q": list(eig.labels_1q),
                "labels_2q": list(eig.labels_2q),
            }
        ),
        encoding="utf-8",
    )

    cfg = Vpt2SimConfig(
        pump_range_cm1=(800.0, 920.0),
        probe_range_cm1=(1630.0, 1770.0),
        use_resolution=True,
        resolution_cm1=2.0,
        gamma_cm1=6.5,
        shifts_1q_cm1=(5.0, -10.0),
    )
    rec_path = save_vpt2_recipe(tmp_path / "my.2dir.toml", cfg, eig_path, sample_name="demo")
    m_rec = pm.detect_format(rec_path)
    assert m_rec is not None and m_rec.dimension == "2D" and m_rec.data_type == "VPT2_SIM"
    m_eig = pm.detect_format(eig_path)
    assert m_eig is not None and m_eig.dimension == "2D" and m_eig.data_type == "VPT2_SIM"

    _, cfg2, eig_p2, name2, _ = load_vpt2_recipe(rec_path)
    assert eig_p2 == eig_path.resolve()
    assert name2 == "demo"
    assert cfg2.pump_range_cm1 == (800.0, 920.0)
    assert cfg2.probe_range_cm1 == (1630.0, 1770.0)
    assert cfg2.shifts_1q_cm1 == (5.0, -10.0)

    ds = pm.load_auto(rec_path)
    assert ds.data_type == "VPT2_SIM"
    assert ds.state_names == ["MA (Total)"]
    assert "vpt2_1d_spectrum" in ds.units
    assert ds.Z.shape == (61, 71, 5)


def test_vpt2_default_config_is_ma_only() -> None:
    cfg = Vpt2SimConfig()
    assert cfg.polarizations == ("MA",)
    assert cfg.include_components is False
    assert cfg.include_diagonal is False
    assert cfg.include_diff is False


def test_vpt2_1d_epsilon_calc_units() -> None:
    from pymorgan.twoD.sim_vpt2 import synthesize_vpt2_1d_spectrum

    eig = _make_2mode_eig()
    cfg = Vpt2SimConfig(gamma_cm1=5.0, sigma_cm1=0.0, lineshape="lorentzian")
    w_1d, eps_1d = synthesize_vpt2_1d_spectrum(eig, cfg, omega_range=(500.0, 3800.0), n_points=8000)
    expected_int = (100.0 / np.log(10.0)) * float(
        np.sum(eig.ir_intensities_1q_km_mol) + np.sum(eig.ir_intensities_2q_km_mol)
    )
    num_int = float(np.trapezoid(eps_1d, w_1d))
    assert num_int == pytest.approx(expected_int, rel=0.01)


def test_real_orca_2dir_recipes_load_auto() -> None:
    phcocl_rec = Path(
        r"c:\Users\ricar\switchdrive\Ambizione UniGE\Scripts\ORCA_2DIR\testMolecules"
        r"\09_phcocl_explicit_hb\chcl3_2x_hb\r2scan3c\phcocl_2xCHCl3_r2scan3c_scaled.2dir.toml"
    )
    ir_rec = Path(
        r"c:\Users\ricar\switchdrive\Ambizione UniGE\Scripts\ORCA_2DIR\testMolecules"
        r"\Ir-complexes\gxtb_cosmo\02_VC_HCl\02_VC_HCl_gxtb_cosmo.2dir.toml"
    )
    if not (phcocl_rec.is_file() and ir_rec.is_file()):
        pytest.skip("ORCA_2DIR example recipes not present.")
    for rec in (phcocl_rec, ir_rec):
        m = pm.detect_format(rec)
        assert m is not None and m.dimension == "2D" and m.data_type == "VPT2_SIM"
        ds = pm.load_auto(rec)
        assert ds.Z.ndim == 3 and ds.Z.shape[2] == 5
        assert ds.state_names == ["MA (Total)"]
        assert "vpt2_1d_spectrum" in ds.units
        assert np.isfinite(ds.Z).all()


def test_vpt2_sim_dialog_headless_send_to_mainwindow() -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PyQt6.QtWidgets import QApplication

    from pymorgan.gui.main_window import MainWindow
    from pymorgan.gui.vpt2_sim_dialog import Vpt2SimDialog

    app = QApplication.instance() or QApplication([])
    _ = app
    rec = Path(
        r"c:\Users\ricar\switchdrive\Ambizione UniGE\Scripts\ORCA_2DIR\testMolecules"
        r"\Ir-complexes\gxtb_cosmo\02_VC_HCl\02_VC_HCl_gxtb_cosmo.2dir.toml"
    )
    if not rec.is_file():
        pytest.skip("ORCA_2DIR example recipe not present.")

    win = MainWindow(init_rootdir=False)
    try:
        dlg = Vpt2SimDialog(win, initial_path=rec)
        assert dlg.chk_ma.isChecked()
        assert not dlg.chk_comp.isChecked()
        assert not dlg.chk_zzzz.isChecked()
        assert not dlg.chk_zzxx.isChecked()
        assert not dlg.chk_diff.isChecked()
        assert dlg.cb_prev_pol.currentText() == "MA"
        import re

        from PyQt6.QtWidgets import QGroupBox

        for grp in dlg.findChildren(QGroupBox):
            assert not re.search(r"(?<!&)&(?!&)", grp.title()), grp.title()
        dlg.rb_bins.setChecked(True)
        dlg.sp_n_pu.setValue(41)
        dlg.sp_n_pr.setValue(41)
        dlg.update_preview()
        # Main contour axis + top 1D IR divider axis + right colorbar axis
        assert len(dlg.fig.axes) == 3
        top_ylabels = [ax.get_ylabel() for ax in dlg.fig.axes]
        assert any(r"\varepsilon_{\mathrm{calc}}" in lbl and "M$^{-1}$ cm$^{-1}$" in lbl for lbl in top_ylabels)
        dlg._on_send_to_tab()
        assert win.twoD_dataset is not None
        assert win.twoD_dataset.data_type == "VPT2_SIM"
        assert win.twoD_dataset.Z.shape == (41, 41, 5)
        assert win.twoD_include_ftir_chk.isChecked() is True
        assert win._twoD_overlay is not None
        assert hasattr(win, "_twoD_vpt2_edit_btn") and not win._twoD_vpt2_edit_btn.isHidden()

        # Direct browser-style load also auto-enables simulated 1D IR overlay
        win.twoD_include_ftir_chk.blockSignals(True)
        win.twoD_include_ftir_chk.setChecked(False)
        win.twoD_include_ftir_chk.blockSignals(False)
        win._twoD_overlay = None
        win.twoD_load_path(str(rec), data_type="VPT2_SIM")
        assert win.twoD_include_ftir_chk.isChecked() is True
        assert win._twoD_overlay is not None
    finally:
        win.close()


def test_vpt2_progress_callback_and_abort() -> None:
    eig = _make_2mode_eig()
    cfg = Vpt2SimConfig(
        pump_range_cm1=(800.0, 920.0),
        probe_range_cm1=(1630.0, 1770.0),
        use_resolution=False,
        n_pump=25,
        n_probe=25,
        waiting_times_fs=(0.0, 250.0),
        polarizations=("ZZZZ", "ZZXX"),
    )
    events: list[tuple[int, int, str]] = []

    def _rec(done: int, total: int, msg: str) -> bool:
        events.append((done, total, msg))
        return True

    ds = synthesize_vpt2_dataset(eig, cfg, sample_name="prog", progress_callback=_rec)
    assert len(events) >= 4
    dones = [e[0] for e in events]
    assert dones == sorted(dones)
    assert events[-1][0] == events[-1][1]
    assert float(ds.units["vpt2_last_elapsed_s"]) >= 0.0
    assert "Last simulation time:" in ds.units["sample_info"]

    # Abort in analytical BLAS mode
    calls = 0

    def _abort_on_second(done: int, total: int, msg: str) -> bool:
        nonlocal calls
        calls += 1
        return calls < 2

    with pytest.raises(Vpt2SimulationCancelled):
        synthesize_vpt2_dataset(eig, cfg, sample_name="abort", progress_callback=_abort_on_second)

    # Abort in Kubo FFCF mode
    cfg_kubo = Vpt2SimConfig(
        pump_range_cm1=(800.0, 920.0),
        probe_range_cm1=(1630.0, 1770.0),
        use_resolution=False,
        n_pump=15,
        n_probe=15,
        waiting_times_fs=(0.0, 250.0),
        polarizations=("ZZZZ",),
        ffcf_delta_cm1=8.0,
        ffcf_tau_c_fs=500.0,
        kubo_n_time=31,
    )
    kubo_calls = 0

    def _abort_kubo(done: int, total: int, msg: str) -> bool:
        nonlocal kubo_calls
        kubo_calls += 1
        return kubo_calls < 3

    with pytest.raises(Vpt2SimulationCancelled):
        synthesize_vpt2_dataset(eig, cfg_kubo, sample_name="kubo_abort", progress_callback=_abort_kubo)

    # Also verify instant abort on real Kubo FFCF recipe (ffcf_delta_cm1 > 0) if present
    kubo_rec = Path(
        r"c:\Users\ricar\switchdrive\Ambizione UniGE\Scripts\ORCA_2DIR\testMolecules"
        r"\Ir-complexes\r2scan3c\02_VC_HCl\dual_gxtb\02_VC_HCl_dual_r2scan3c_gxtb.2dir.toml"
    )
    if kubo_rec.is_file():
        k_eig, k_cfg, _, _, _ = load_vpt2_recipe(kubo_rec)
        real_calls = 0

        def _abort_real_kubo(done: int, total: int, msg: str) -> bool:
            nonlocal real_calls
            real_calls += 1
            return real_calls < 2

        with pytest.raises(Vpt2SimulationCancelled):
            synthesize_vpt2_dataset(
                k_eig, k_cfg, sample_name="real_kubo_abort", progress_callback=_abort_real_kubo
            )


def test_vpt2_dialog_progress_and_abort_button() -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PyQt6.QtWidgets import QApplication

    from pymorgan.gui.main_window import MainWindow
    from pymorgan.gui.vpt2_sim_dialog import Vpt2SimDialog

    app = QApplication.instance() or QApplication([])
    _ = app
    rec = Path(
        r"c:\Users\ricar\switchdrive\Ambizione UniGE\Scripts\ORCA_2DIR\testMolecules"
        r"\Ir-complexes\gxtb_cosmo\02_VC_HCl\02_VC_HCl_gxtb_cosmo.2dir.toml"
    )
    if not rec.is_file():
        pytest.skip("ORCA_2DIR example recipe not present.")

    win = MainWindow(init_rootdir=False)
    try:
        dlg = Vpt2SimDialog(win, initial_path=rec)
        assert hasattr(dlg, "progress_bar")
        assert hasattr(dlg, "progress_lbl")
        assert hasattr(dlg, "btn_abort")
        assert not dlg.btn_abort.isEnabled()

        dlg.rb_bins.setChecked(True)
        dlg.sp_n_pu.setValue(31)
        dlg.sp_n_pr.setValue(31)
        dlg.update_preview()
        assert dlg.progress_bar.value() == 1000
        assert " in " in dlg.progress_lbl.text() and " s" in dlg.progress_lbl.text()

        # Abort mid-synthesis leaves win.twoD_dataset untouched and resets dialog state
        assert win.twoD_dataset is None
        orig_make_cb = dlg._make_progress_callback

        def _aborting_cb(t0: float):
            inner = orig_make_cb(t0)
            seen = 0

            def _wrapped(done: int, total: int, msg: str) -> bool:
                nonlocal seen
                seen += 1
                if seen == 2:
                    dlg.request_abort()
                return inner(done, total, msg)

            return _wrapped

        dlg._make_progress_callback = _aborting_cb  # type: ignore[method-assign]
        dlg._on_send_to_tab()
        assert win.twoD_dataset is None
        assert not dlg._is_simulating
        assert not dlg.btn_abort.isEnabled()
        assert dlg.progress_bar.value() == 0
        assert "aborted" in dlg.progress_lbl.text().lower()

        # Restore normal callback and send successfully
        dlg._make_progress_callback = orig_make_cb  # type: ignore[method-assign]
        dlg._on_send_to_tab()
        assert win.twoD_dataset is not None
        assert dlg.progress_bar.value() == 1000
        assert " in " in dlg.progress_lbl.text() and " s" in dlg.progress_lbl.text()
    finally:
        win.close()


def test_progress_tracker_cancel_in_twoD_load_path(monkeypatch) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PyQt6.QtWidgets import QApplication, QMessageBox

    from pymorgan.gui.main_window import MainWindow
    from pymorgan.twoD import progress as progress_mod

    app = QApplication.instance() or QApplication([])
    _ = app
    rec = Path(
        r"c:\Users\ricar\switchdrive\Ambizione UniGE\Scripts\ORCA_2DIR\testMolecules"
        r"\Ir-complexes\gxtb_cosmo\02_VC_HCl\02_VC_HCl_gxtb_cosmo.2dir.toml"
    )
    if not rec.is_file():
        pytest.skip("ORCA_2DIR example recipe not present.")

    # Direct load_2D cancellation
    tracker = progress_mod.ProgressTracker(1, title="Test", is_gui=False)
    tracker.cancel()
    assert tracker.was_canceled()
    with pytest.raises(Vpt2SimulationCancelled):
        pm.load_2D(rec, data_type="VPT2_SIM", progress_tracker=tracker)

    # GUI twoD_load_path catches cancellation cleanly without QMessageBox.critical
    class _PreCanceledTracker(progress_mod.ProgressTracker):
        def __init__(self, *args, **kwargs):
            kwargs["is_gui"] = False
            super().__init__(*args, **kwargs)
            self.cancel()

    critical_called = False

    def _fail_if_critical(*args, **kwargs):
        nonlocal critical_called
        critical_called = True

    monkeypatch.setattr(progress_mod, "ProgressTracker", _PreCanceledTracker)
    monkeypatch.setattr(QMessageBox, "critical", _fail_if_critical)

    win = MainWindow(init_rootdir=False)
    try:
        sentinel = object()
        win.twoD_dataset = sentinel  # type: ignore[assignment]
        win.twoD_load_path(str(rec), data_type="VPT2_SIM")
        assert not critical_called
        assert win.twoD_dataset is sentinel
        assert "cancelled" in win.statusBar().currentMessage().lower()
    finally:
        win.close()


def test_vpt2_hidden_from_top_level_and_settings_gui(monkeypatch) -> None:
    from pymorgan.settings import Settings, _loader_choices, vpt2_mode_enabled

    hidden_names = (
        "Vpt2Eigenstates",
        "Vpt2SimConfig",
        "Vpt2SimulationCancelled",
        "load_vpt2_eigenstates",
        "load_vpt2_recipe",
        "save_vpt2_recipe",
        "synthesize_vpt2_dataset",
    )
    for name in hidden_names:
        assert name not in pm.__all__
        assert hasattr(pm.twoD, name)

    monkeypatch.delenv("PYMORGAN_ENABLE_VPT2", raising=False)
    assert "enable_vpt2" not in Settings.field_specs()
    assert Settings.field_sections()["enable_vpt2"] == "gui"
    with pm.use_settings(enable_vpt2=False):
        assert vpt2_mode_enabled() is False
        assert "VPT2_SIM" not in _loader_choices("twoD")
        monkeypatch.setenv("PYMORGAN_ENABLE_VPT2", "1")
        assert vpt2_mode_enabled() is True
        assert "VPT2_SIM" in _loader_choices("twoD")


def test_vpt2_autodetect_still_works_when_hidden(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("PYMORGAN_ENABLE_VPT2", raising=False)
    eig = _make_2mode_eig()
    eig_path = tmp_path / "eigenstates.json"
    eig_path.write_text(
        __import__("json").dumps(
            {
                "schema": "vpt2_eigenstates_v1",
                "method": "hdcpt2",
                "zero_point_energy_cm1": eig.zero_point_energy_cm1,
                "x_matrix_cm1": eig.x_matrix_cm1.tolist(),
                "energies_1q_cm1": eig.energies_1q_cm1.tolist(),
                "energies_2q_cm1": eig.energies_2q_cm1.tolist(),
                "eigvecs_1q": eig.eigvecs_1q.tolist(),
                "eigvecs_2q": eig.eigvecs_2q.tolist(),
                "mu_01_au": eig.mu_01_au.tolist(),
                "mu_02_au": eig.mu_02_au.tolist(),
                "mu_12_au": eig.mu_12_au.tolist(),
                "labels_1q": list(eig.labels_1q),
                "labels_2q": list(eig.labels_2q),
            }
        ),
        encoding="utf-8",
    )
    rec = tmp_path / "sample.2dir.toml"
    save_vpt2_recipe(rec, Vpt2SimConfig(), eig_path, sample_name="demo")
    with pm.use_settings(enable_vpt2=False):
        match = pm.detect_format(rec)
        assert match.data_type == "VPT2_SIM"


def test_vpt2_gui_hidden_by_default_and_about_five_click_toggle(monkeypatch) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    monkeypatch.delenv("PYMORGAN_ENABLE_VPT2", raising=False)

    from PyQt6.QtCore import QPointF, Qt
    from PyQt6.QtGui import QMouseEvent
    from PyQt6.QtWidgets import QApplication, QLabel, QMessageBox

    from pymorgan.gui.about_dialog import ModernAboutDialog
    from pymorgan.gui.main_window import MainWindow

    app = QApplication.instance() or QApplication([])
    assert app is not None

    monkeypatch.setattr(pm, "save_settings", lambda *a, **kw: None)
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **kw: QMessageBox.StandardButton.Ok)

    with pm.use_settings(enable_vpt2=False):
        win = MainWindow(init_rootdir=False)
        try:
            assert not win.actionVpt2Simulator.isVisible()
            assert not win.actionVpt2Simulator.isEnabled()
            assert win.twoD_datatype_cbx.findData("VPT2_SIM") < 0

            # Toggle ON via 5 clicks on ModernAboutDialog's title label
            about = ModernAboutDialog(
                parent=win,
                app_name="PyMORGAN",
                version=pm.__version__,
                on_secret_clicks=win._toggle_vpt2_mode_secret,
            )
            lbl = about.findChild(QLabel, "lblTitle")
            assert lbl is not None
            for k in range(5):
                ev = QMouseEvent(
                    QMouseEvent.Type.MouseButtonPress,
                    QPointF(5.0, 5.0),
                    QPointF(5.0, 5.0),
                    Qt.MouseButton.LeftButton,
                    Qt.MouseButton.LeftButton,
                    Qt.KeyboardModifier.NoModifier,
                )
                about.eventFilter(lbl, ev)
                if k < 4:
                    assert not win.actionVpt2Simulator.isVisible()
            assert win.actionVpt2Simulator.isVisible()
            assert win.actionVpt2Simulator.isEnabled()
            assert win.twoD_datatype_cbx.findData("VPT2_SIM") >= 0

            # Toggle OFF again live
            msg = win._toggle_vpt2_mode_secret()
            assert "HIDDEN" in msg
            assert not win.actionVpt2Simulator.isVisible()
            assert not win.actionVpt2Simulator.isEnabled()
            assert win.twoD_datatype_cbx.findData("VPT2_SIM") < 0
            about.close()
        finally:
            win.close()
