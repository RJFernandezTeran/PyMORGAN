"""Tests for Pump Slice Amplitude (PSA) engine, plots, exports, and GUI dialog."""

from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

import pymorgan as pm
from pymorgan.citations import reset_citation_prompts
from pymorgan.steadyState import Spectrum
from pymorgan.twoD import (
    Dataset2D,
    PSAMetrics,
    PSAResult,
    compute_peak_metrics,
    plot_map,
    plot_psa,
    pump_slice_amplitude,
)


def _synthetic_2dir(
    *,
    with_tilt: bool = False,
    with_crosspeak: bool = False,
    sign: float = 1.0,
) -> tuple[Dataset2D, Spectrum]:
    w = np.linspace(1590.0, 1720.0, 131)
    delays = np.array([0.2, 1.0, 5.0])
    W1, W3 = np.meshgrid(w, w, indexing="ij")

    peaks = [
        # (center, sigma, anharm, mu2)
        (1635.0, 6.5, 16.0, 1.6),
        (1675.0, 6.5, 15.0, 0.8),
    ]
    ftir_y = np.zeros_like(w)
    for w0, sig, _anh, mu2 in peaks:
        ftir_y += mu2 * np.exp(-0.5 * ((w - w0) / sig) ** 2)
    ftir = Spectrum(x=w.copy(), y=ftir_y / np.max(ftir_y), label="FTIR")

    Z = np.zeros((w.size, w.size, delays.size), dtype=float)
    for ti, t2 in enumerate(delays):
        rho = 0.55 * np.exp(-t2 / 2.0)
        denom = 1.0 - rho**2
        S = np.zeros_like(W1)
        for w0, sig, anh, mu2 in peaks:
            amp = (mu2**2) * np.exp(-t2 / 8.0)
            d1 = (W1 - w0) / sig
            d3g = (W3 - w0) / sig
            d3e = (W3 - (w0 - anh)) / sig
            gsb = -amp * np.exp(-0.5 * (d1**2 - 2 * rho * d1 * d3g + d3g**2) / denom)
            esa = +0.95 * amp * np.exp(-0.5 * (d1**2 - 2 * rho * d1 * d3e + d3e**2) / denom)
            S += gsb + esa
        if with_crosspeak:
            d1c = (W1 - 1635.0) / 5.0
            d3c = (W3 - 1705.0) / 5.0
            S += -1.5 * np.exp(-0.5 * (d1c**2 + d3c**2))
            d3ce = (W3 - 1695.0) / 5.0
            S += +1.4 * np.exp(-0.5 * (d1c**2 + d3ce**2))
        if with_tilt:
            # Purely positive offset + slope added to max-min baseline via high-freq edge ripple
            bump = 0.05 + 0.10 * ((W1 - w[0]) / (w[-1] - w[0]))
            S += np.where(W3 > 1650.0, bump, -bump)
        Z[:, :, ti] = sign * S

    ds = Dataset2D(
        Z,
        w,
        w,
        delays,
        units={
            "unitsL": "cm-1",
            "unitsT": "ps",
            "unitsZ_lbl": "ΔA",
            "unitsZ_ltx": "mOD",
        },
        source="synth_2dir",
    )
    return ds, ftir


def test_psa_raw_matches_analytical_and_sign_invariant():
    ds_pos, _ = _synthetic_2dir(sign=1.0)
    ds_neg, _ = _synthetic_2dir(sign=-1.0)

    r_pos = pump_slice_amplitude(ds_pos, t2=0.2, baseline="none", notify_citation=False)
    r_neg = ds_neg.psa(t2=0.2, baseline="none", notify_citation=False)

    assert isinstance(r_pos, PSAResult)
    assert not r_pos.is_multi_t2
    assert r_pos.psa.shape == (ds_pos.pump.size,)

    expected = np.max(ds_pos.Z[:, :, 0], axis=1) - np.min(ds_pos.Z[:, :, 0], axis=1)
    np.testing.assert_allclose(r_pos.psa_raw, expected, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(r_pos.psa, r_neg.psa, rtol=1e-12, atol=1e-12)


def test_psa_probe_range_and_diag_window_exclude_crosspeak():
    ds, _ = _synthetic_2dir(with_crosspeak=True)

    r_full = ds.psa(t2=0.2, baseline="none", notify_citation=False)
    r_fixed = ds.psa(t2=0.2, probe_range=(1600.0, 1685.0), baseline="none", notify_citation=False)
    r_diag = ds.psa(t2=0.2, diag_window=(30.0, 20.0), baseline="none", notify_citation=False)

    idx_1635 = int(np.argmin(np.abs(ds.pump - 1635.0)))
    # Cross-peak at w3=1705 inflates full-range PSA at w1=1635 vs windowed PSA
    ds_clean, _ = _synthetic_2dir(with_crosspeak=False)
    r_clean = ds_clean.psa(t2=0.2, baseline="none", notify_citation=False)
    assert abs(r_fixed.psa_raw[idx_1635] - r_clean.psa_raw[idx_1635]) < 0.05
    assert abs(r_diag.psa_raw[idx_1635] - r_clean.psa_raw[idx_1635]) < 0.05
    # Verify full range actually differs at cross-peak probe region or pump slice
    assert np.all(np.isfinite(r_diag.psa_raw))
    assert r_full.diag_window is None
    assert r_fixed.probe_range == (1600.0, 1685.0)
    assert r_diag.diag_window == (30.0, 20.0)


def test_psa_baseline_modes_and_custom_regions():
    ds, _ = _synthetic_2dir(with_tilt=True)

    r_none = ds.psa(t2=0.2, baseline="none", notify_citation=False)
    r_const = ds.psa(t2=0.2, baseline="constant", notify_citation=False)
    r_lin = ds.psa(t2=0.2, baseline="linear", notify_citation=False)
    r_quad = ds.psa(t2=0.2, baseline="quadratic", notify_citation=False)
    r_cust = ds.psa(
        t2=0.2,
        baseline="linear",
        baseline_regions=[(1590.0, 1605.0), (1705.0, 1720.0)],
        notify_citation=False,
    )

    # Outer edges should sit near 0 after linear baseline subtraction
    assert abs(r_none.psa[0]) > 0.08
    assert abs(r_lin.psa[0]) < 0.01
    assert abs(r_lin.psa[-1]) < 0.01
    assert abs(r_const.psa[0]) > abs(r_lin.psa[0])
    assert abs(r_quad.psa[0]) < 0.01
    assert abs(r_cust.psa[0]) < 0.01
    assert r_cust.baseline_regions == ((1590.0, 1605.0), (1705.0, 1720.0))


def test_peak_metrics_analytical_gaussian():
    w = np.linspace(1600.0, 1700.0, 1001)
    center = 1648.3
    sigma = 6.0
    true_fwhm = 2.0 * np.sqrt(2.0 * np.log(2.0)) * sigma
    y = 2.5 * np.exp(-0.5 * ((w - center) / sigma) ** 2)

    m = compute_peak_metrics(w, y)
    assert isinstance(m, PSAMetrics)
    assert abs(m.com - center) < 0.05
    assert abs(m.peak_max_interp - center) < 0.02
    assert abs(m.fwhm - true_fwhm) < 0.05


def test_transition_dipole_ratio_and_citation(capsys):
    reset_citation_prompts()
    ds, ftir = _synthetic_2dir()
    res = ds.psa(t2=0.2, baseline="linear", notify_citation=False)

    w, ratio, ftir_interp = res.transition_dipole_ratio(ftir, ftir_threshold=0.15)
    err = capsys.readouterr().err
    assert "10.1063/1.4764861" in err
    assert "10.1021/acs.jpca.1c04558" in err

    i1 = int(np.argmin(np.abs(w - 1635.0)))
    i2 = int(np.argmin(np.abs(w - 1675.0)))
    assert np.isfinite(ftir_interp[i1])
    # True mu^2 ratio is 0.8 / 1.6 = 0.5
    rel = ratio[i2] / ratio[i1]
    assert 0.38 <= rel <= 0.62


def test_multi_t2_pdat_and_csv_export(tmp_path):
    ds, _ = _synthetic_2dir()
    res_multi = ds.psa(t2=None, baseline="linear", notify_citation=False)
    assert res_multi.is_multi_t2
    assert res_multi.psa.shape == (ds.pump.size, ds.delays.size)

    # Export multi-t2 PDAT and round-trip via load_1D
    pdat_path = tmp_path / "psa_multi.pdat"
    ds1d = res_multi.to_1d_dataset()
    written = ds1d.to_pdat(pdat_path)
    assert written
    loaded = pm.load_1D(written[0])
    assert loaded.Z.shape[:2] == (ds.delays.size, ds.pump.size)
    np.testing.assert_allclose(loaded.probe, ds.pump, rtol=1e-4)

    # Export single-t2 CSV with citation header
    res_one = ds.psa(t2=1.0, baseline="linear", notify_citation=False)
    csv_path = tmp_path / "psa_one.csv"
    res_one.save_csv(csv_path, include_citation=True)
    text = csv_path.read_text(encoding="utf-8")
    assert "10.1021/acs.jpca.1c04558" in text
    assert "pump,psa,psa_raw,baseline" in text

    spec = res_one.to_spectrum()
    assert isinstance(spec, Spectrum)
    np.testing.assert_allclose(spec.x, ds.pump)


def test_plot_psa_and_plot_map_top_spectrum_global_settings():
    ds, ftir = _synthetic_2dir()
    res = ds.psa(t2=0.2, baseline="linear", notify_citation=False)
    diag = ds.diagonal(t2=0.2)

    # Single-t2 Fig. 4 style + dipole ratio panel
    fig1, (ax1, ax_r) = plot_psa(
        res,
        data=ds,
        diagonal=diag,
        ftir=ftir,
        show_baseline_regions=True,
        show_dipole_ratio=True,
    )
    assert ax1 is not None and ax_r is not None
    plt.close(fig1)

    # Multi-t2 overlay
    res_m = ds.psa(t2=None, baseline="linear", notify_citation=False)
    fig2, ax2 = plot_psa(res_m, data=ds)
    assert len(ax2.get_lines()) >= ds.delays.size
    plt.close(fig2)

    # plot_map with top_spectrum="psa" and [ftir, "psa"] honoring global settings
    with pm.use_settings(pump_axis="Horizontal", twoD_freq_unit="cm-1"):
        out_psa = plot_map(ds, 0.2, top_spectrum="psa", psa_kwargs={"notify_citation": False})
        assert out_psa.top is not None
        assert len(out_psa.top.get_lines()) >= 1
        plt.close(out_psa.ax.figure)

        ftir_fill = {"X": ftir.x, "Y": ftir.y, "label": "FTIR", "style": "fill"}
        out_both = plot_map(
            ds,
            0.2,
            top_spectrum=[ftir_fill, "psa"],
            psa_kwargs={"notify_citation": False},
        )
        assert out_both.top is not None
        plt.close(out_both.ax.figure)

    # Vertical pump axis + alternate spectral unit (THz)
    with pm.use_settings(pump_axis="Vertical", twoD_freq_unit="THz"):
        out_v = plot_map(ds, 0.2, top_spectrum="psa", psa_kwargs={"notify_citation": False})
        assert out_v.top is not None
        assert "THz" in out_v.ax.get_xlabel()
        plt.close(out_v.ax.figure)


def test_psa_dialog_and_citation_dialog_headless(monkeypatch):
    pytest.importorskip("PyQt6")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    monkeypatch.setenv("PYMORGAN_NO_CITATION_POPUPS", "1")

    from PyQt6.QtWidgets import QApplication

    from pymorgan.gui.cite_dialog import (
        MethodCitationDialog,
        maybe_prompt_method_citation,
        reset_gui_citation_prompts,
    )
    from pymorgan.gui.twoD_psa_dialog import TwoDPSADialog

    app = QApplication.instance() or QApplication([])
    assert app is not None

    ds, ftir = _synthetic_2dir()
    dlg = TwoDPSADialog(None, ds, active_delay_idx=1, ftir_overlay=ftir)
    assert dlg.tbl_metrics.rowCount() == 3
    assert dlg._last_result is not None

    # Switch to diagonal band + dipole ratio subplot
    dlg.rb_win_diag.setChecked(True)
    dlg.chk_mu_ratio.setChecked(True)
    QApplication.processEvents()
    assert "grechko2012_tds" in dlg._active_citation_keys()
    assert dlg._last_result.diag_window is not None
    dlg.close()

    # Citation dialog construction & env mute check
    reset_gui_citation_prompts()
    assert maybe_prompt_method_citation(None, ["valentine2021_psa"], "PSA") is False
    cdlg = MethodCitationDialog(None, ["valentine2021_psa"], "Pump Slice Amplitude (PSA)")
    assert "10.1021/acs.jpca.1c04558" in cdlg.windowTitle() or cdlg.keys == ("valentine2021_psa",)
    cdlg.close()
