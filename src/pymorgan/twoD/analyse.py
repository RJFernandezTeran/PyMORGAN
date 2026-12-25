"""Analysis stage of the 2-D pipeline (scaffold).

Provides simple slice/diagonal extraction now; centre-line-slope (CLS) and
other dynamics analyses will be added here and exposed through the same stage.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..citations import cite as _cite
from ..citations import notify_citation as _notify_citation
from ..log import get_logger
from ..oneD.dataset import Dataset1D

logger = get_logger(__name__)


def slice_at(data, t2):
    """Return ``(pump, probe, map)`` for the 2-D map nearest ``t2``."""
    idx = data.map_index(t2)
    return data.pump, data.probe, data.Z[:, :, idx]


def diagonal(
    data,
    t2: float | None = None,
    offset: float = 0.0,
    method: str = "linear",
    num_points: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(freq, signal)`` along the diagonal or off-diagonal trajectory (w3 = w1 + offset).

    Parameters
    ----------
    data : Dataset2D
        The 2D dataset.
    t2 : float, optional
        Target delay value. If None, extracts cut across all t2 delays as a 2D matrix [Nfreq x Nt2].
    offset : float, default 0.0
        Off-diagonal wavenumber shift along probe axis (w3 = w1 + offset).
    method : str, default 'linear'
        Interpolation method: 'linear', 'cubic', 'nearest', 'slinear', 'pchip'.
    num_points : int, optional
        Number of interpolation points along the cut.

    Returns
    -------
    freq : ndarray
        Pump frequency vector along the cut.
    signal : ndarray
        1D array [Nfreq] if t2 is specified, or 2D array [Nfreq x Nt2] if t2 is None.
    """
    from scipy.interpolate import RegularGridInterpolator

    p_min, p_max = float(np.min(data.pump)), float(np.max(data.pump))
    r_min, r_max = float(np.min(data.probe)), float(np.max(data.probe))

    lo = max(p_min, r_min - offset)
    hi = min(p_max, r_max - offset)

    if not lo < hi:
        raise ValueError(f"No valid overlap for off-diagonal cut with offset={offset}.")

    if num_points is not None and num_points > 1:
        freq = np.linspace(lo, hi, num_points)
    else:
        mask = (data.pump >= lo) & (data.pump <= hi)
        freq = data.pump[mask] if np.any(mask) else np.linspace(lo, hi, 50)

    probe_vals = freq + offset
    points = np.column_stack([freq, probe_vals])
    interp_method = "linear" if method == "spline" else method

    if t2 is not None:
        idx = data.map_index(t2)
        interp = RegularGridInterpolator(
            (data.pump, data.probe), data.Z[:, :, idx], method=interp_method, bounds_error=False, fill_value=0.0
        )
        signal = interp(points)
    else:
        Nt2 = data.n_maps
        signal = np.zeros((len(freq), Nt2), dtype=float)
        for i in range(Nt2):
            interp = RegularGridInterpolator(
                (data.pump, data.probe), data.Z[:, :, i], method=interp_method, bounds_error=False, fill_value=0.0
            )
            signal[:, i] = interp(points)

    return freq, signal


def antidiagonal(
    data,
    centre: tuple[float, float] | None = None,
    t2: float | None = None,
    method: str = "linear",
    num_points: int | None = None,
    *,
    center: tuple[float, float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return anti-diagonal cut passing through centre=(w1_0, w3_0) along w1 + w3 = w1_0 + w3_0.

    Parameters
    ----------
    data : Dataset2D
    centre, center : tuple (w1_0, w3_0)
        Peak centre coordinates.
    t2 : float, optional
    method : str, default 'linear'
    num_points : int, optional

    Returns
    -------
    rel_disp : ndarray
        Relative frequency displacement delta_w along anti-diagonal axis (in cm⁻¹).
    signal : ndarray
        1D array [Nfreq] if t2 is specified, or 2D array [Nfreq x Nt2] if t2 is None.
    """
    from scipy.interpolate import RegularGridInterpolator

    c = centre if centre is not None else center
    if c is None:
        raise TypeError("antidiagonal() missing required argument: 'centre' (or 'center')")
    w1_0, w3_0 = float(c[0]), float(c[1])
    C = w1_0 + w3_0

    p_min, p_max = float(np.min(data.pump)), float(np.max(data.pump))
    r_min, r_max = float(np.min(data.probe)), float(np.max(data.probe))

    w1_lo = max(p_min, C - r_max)
    w1_hi = min(p_max, C - r_min)

    if not w1_lo < w1_hi:
        raise ValueError(f"Anti-diagonal cut through centre={c} falls outside data range.")

    N = num_points if (num_points and num_points > 1) else 50
    w1_pts = np.linspace(w1_lo, w1_hi, N)
    w3_pts = C - w1_pts

    rel_disp = w1_pts - w1_0
    points = np.column_stack([w1_pts, w3_pts])
    interp_method = "linear" if method == "spline" else method

    if t2 is not None:
        idx = data.map_index(t2)
        interp = RegularGridInterpolator(
            (data.pump, data.probe), data.Z[:, :, idx], method=interp_method, bounds_error=False, fill_value=0.0
        )
        signal = interp(points)
    else:
        Nt2 = data.n_maps
        signal = np.zeros((len(rel_disp), Nt2), dtype=float)
        for i in range(Nt2):
            interp = RegularGridInterpolator(
                (data.pump, data.probe), data.Z[:, :, i], method=interp_method, bounds_error=False, fill_value=0.0
            )
            signal[:, i] = interp(points)

    return rel_disp, signal


def compare_diag_antidiag(
    data,
    centre: tuple[float, float] | None = None,
    t2: float | None = None,
    method: str = "cubic",
    *,
    center: tuple[float, float] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract and normalise Diagonal and Anti-Diagonal profiles passing through centre=(w1_0, w3_0).

    Returns
    -------
    rel_disp : ndarray
        Relative frequency displacement delta_w.
    norm_diag : ndarray
        Diagonal profile normalised to peak max = 1.0.
    norm_antidiag : ndarray
        Anti-diagonal profile normalised to peak max = 1.0.
    """
    c = centre if centre is not None else center
    if c is None:
        raise TypeError("compare_diag_antidiag() missing required argument: 'centre' (or 'center')")
    w1_0, w3_0 = float(c[0]), float(c[1])
    offset = w3_0 - w1_0

    w1_d, sig_d = diagonal(data, t2=t2, offset=offset, method=method, num_points=100)
    rel_disp_d = w1_d - w1_0

    rel_disp_a, sig_a = antidiagonal(data, centre=c, t2=t2, method=method, num_points=100)

    disp_min = max(np.min(rel_disp_d), np.min(rel_disp_a))
    disp_max = min(np.max(rel_disp_d), np.max(rel_disp_a))
    rel_disp = np.linspace(disp_min, disp_max, 100)

    if sig_d.ndim == 1:
        norm_diag = np.interp(rel_disp, rel_disp_d, sig_d)
        norm_antidiag = np.interp(rel_disp, rel_disp_a, sig_a)
        max_d = np.max(np.abs(norm_diag)) or 1.0
        max_a = np.max(np.abs(norm_antidiag)) or 1.0
        norm_diag = norm_diag / max_d
        norm_antidiag = norm_antidiag / max_a
    else:
        norm_diag = np.zeros((len(rel_disp), sig_d.shape[1]))
        norm_antidiag = np.zeros((len(rel_disp), sig_a.shape[1]))
        for k in range(sig_d.shape[1]):
            nd = np.interp(rel_disp, rel_disp_d, sig_d[:, k])
            na = np.interp(rel_disp, rel_disp_a, sig_a[:, k])
            max_d = np.max(np.abs(nd)) or 1.0
            max_a = np.max(np.abs(na)) or 1.0
            norm_diag[:, k] = nd / max_d
            norm_antidiag[:, k] = na / max_a

    return rel_disp, norm_diag, norm_antidiag


def integral_dynamics(
    data,
    pump_range: tuple[float, float],
    probe_range: tuple[float, float],
    method: str = "trapezoid",
) -> tuple[np.ndarray, np.ndarray]:
    """Integrate 2D signal over a rectangular ROI (pump_range x probe_range) across all t2 delays.

    Parameters
    ----------
    data : Dataset2D
    pump_range : tuple (pump_min, pump_max)
    probe_range : tuple (probe_min, probe_max)
    method : str, default 'trapezoid'

    Returns
    -------
    delays : ndarray
        t2 population delay values.
    I_t2 : ndarray
        1D array of integrated intensity per t2 delay.
    """
    from scipy.integrate import trapezoid

    p_min, p_max = min(pump_range), max(pump_range)
    r_min, r_max = min(probe_range), max(probe_range)

    p_mask = (data.pump >= p_min) & (data.pump <= p_max)
    r_mask = (data.probe >= r_min) & (data.probe <= r_max)

    if not np.any(p_mask) or not np.any(r_mask):
        raise ValueError(f"Selected ROI [{p_min:.1f}, {p_max:.1f}] x [{r_min:.1f}, {r_max:.1f}] contains no data points.")

    sub_pump = data.pump[p_mask]
    sub_probe = data.probe[r_mask]
    sub_Z = data.Z[p_mask, :, :][:, r_mask, :]

    Nt2 = data.n_maps
    I_t2 = np.zeros(Nt2, dtype=float)

    for i in range(Nt2):
        Z_map = sub_Z[:, :, i]
        if len(sub_pump) > 1 and len(sub_probe) > 1:
            int_probe = trapezoid(Z_map, sub_probe, axis=1)
            total_val = trapezoid(int_probe, sub_pump, axis=0)
        else:
            total_val = float(np.sum(Z_map))
        I_t2[i] = total_val

    return data.delays, I_t2


def _extremum_from_poly(coeffs, x_lo, x_hi, x0, want_min: bool):
    """Stationary point of a polynomial inside ``[x_lo, x_hi]``, nearest ``x0``.

    Returns ``None`` when the polynomial has no stationary point of the right
    kind (minimum vs maximum) inside the window.
    """
    deriv = np.polyder(coeffs)
    if deriv.size < 1 or not np.any(deriv):
        return None
    roots = np.roots(deriv)
    second = np.polyder(deriv)
    candidates = []
    for r in roots:
        if abs(r.imag) > 1e-9:
            continue
        xr = float(r.real)
        if not (x_lo <= xr <= x_hi):
            continue
        curvature = float(np.polyval(second, xr)) if second.size else 0.0
        if want_min and curvature <= 0:
            continue
        if not want_min and curvature >= 0:
            continue
        candidates.append(xr)
    if not candidates:
        return None
    return min(candidates, key=lambda xr: abs(xr - x0))


def _fit_extremum(xs, ys, x0: float, method: str, want_min: bool):
    """Stationary point of a local model fitted to ``(xs, ys)``, anchored at ``x0``.

    ``x0`` is the starting estimate (the fine-grid position); the model is fitted
    to the **measured** points in ``xs`` so the result varies continuously and
    the noise is averaged over several samples. Returns ``None`` if no suitable
    extremum is found inside the window.
    """
    xs = np.asarray(xs, dtype=float)
    ys = np.asarray(ys, dtype=float)
    if xs.size < 3:
        return None
    # Fit in a local frame: absolute wavenumbers (~2000) would make the
    # Vandermonde matrix badly conditioned.
    xl = xs - x0

    order = {"quadratic": 2, "cubic": 3, "quartic": 4}.get(method)
    if order is not None:
        if xl.size < order + 1:
            order = 2
        try:
            coeffs = np.polyfit(xl, ys, order)
        except Exception:
            logger.debug("Polynomial peak refinement failed.", exc_info=True)
            return None
        root = _extremum_from_poly(coeffs, float(xl[0]), float(xl[-1]), 0.0, want_min)
        return None if root is None else x0 + root

    if method in ("gaussian", "lorentzian"):
        import warnings

        from scipy.optimize import curve_fit

        span = float(xl[-1] - xl[0]) or 1.0
        offset = float(np.median([ys[0], ys[-1]]))
        amp = float(ys[int(np.argmin(np.abs(xl)))] - offset) or (-1.0 if want_min else 1.0)

        def gaussian(xv, xc, width, a, c):
            return c + a * np.exp(-0.5 * ((xv - xc) / width) ** 2)

        def lorentzian(xv, xc, width, a, c):
            return c + a / (1.0 + ((xv - xc) / width) ** 2)

        model = gaussian if method == "gaussian" else lorentzian
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")  # a perfect fit has no covariance
                popt, _ = curve_fit(
                    model, xl, ys, p0=[0.0, 0.25 * span, amp, offset], maxfev=2000
                )
        except Exception:
            logger.debug("%s peak refinement failed.", method, exc_info=True)
            return None
        return x0 + popt[0] if xl[0] <= popt[0] <= xl[-1] else None

    return None


def _extremum_from_poly(coeffs, x_lo, x_hi, x0, want_min: bool):
    """Stationary point of a polynomial inside ``[x_lo, x_hi]``, nearest ``x0``.

    Returns ``None`` when the polynomial has no stationary point of the right
    kind (minimum vs maximum) inside the window.
    """
    deriv = np.polyder(coeffs)
    if deriv.size < 1 or not np.any(deriv):
        return None
    roots = np.roots(deriv)
    second = np.polyder(deriv)
    candidates = []
    for r in roots:
        if abs(r.imag) > 1e-9:
            continue
        xr = float(r.real)
        if not (x_lo <= xr <= x_hi):
            continue
        curvature = float(np.polyval(second, xr)) if second.size else 0.0
        if want_min and curvature <= 0:
            continue
        if not want_min and curvature >= 0:
            continue
        candidates.append(xr)
    if not candidates:
        return None
    return min(candidates, key=lambda xr: abs(xr - x0))


def subpixel_peak(x, y, idx, method="quadratic", window: int = 2, want_min: bool | None = None):
    """Refine the extremum of ``y(x)`` near sample ``idx`` to sub-pixel accuracy.

    A local model is least-squares fitted to the data over ``+/-window`` samples
    around ``idx`` and its stationary point is returned, so the result varies
    continuously with the data instead of snapping to the sampling grid. Using
    several points (rather than the classic three-point formula) also averages
    the noise, which matters for the CLS/IvCLS centre lines of real spectra.

    ``method`` is ``"quadratic"``/``"cubic"``/``"quartic"`` (polynomial of that
    order), ``"gaussian"``/``"lorentzian"`` (peak-shape fit), or ``"none"``.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n = y.size
    if n == 0:
        return float("nan")
    idx = int(np.clip(idx, 0, n - 1))
    method = method.value if hasattr(method, "value") else str(method)
    if method == "none" or n < 3:
        return float(x[idx])
    if want_min is None:
        want_min = bool(y[idx] <= np.median(y))

    order = {"quadratic": 2, "cubic": 3, "quartic": 4}.get(method)
    half = max(int(window), -(-(order + 1) // 2) if order else 2)
    lo, hi = max(0, idx - half), min(n, idx + half + 1)
    peak = _fit_extremum(x[lo:hi], y[lo:hi], float(x[idx]), method, want_min)
    return float(peak) if peak is not None else float(x[idx])


def robust_polyfit(x, y):
    """Robust linear fit (y = m * x + c) using MSAC consensus sampling and Tukey's bisquare IRLS."""
    from .process import robust_polyfit as _process_robust_polyfit

    return _process_robust_polyfit(x, y, deg=1)


def _upsample_slice(x, y, factor):
    """Upsample a 1-D slice by *factor* using cubic spline interpolation.

    Returns ``(x_fine, y_fine)`` with ``factor`` times as many points.
    Falls back to the original arrays if *factor* <= 1 or the slice is too
    short for cubic interpolation (< 4 points).
    """
    if factor <= 1 or len(x) < 4:
        return x, y
    from scipy.interpolate import CubicSpline
    try:
        cs = CubicSpline(x, y)
        x_fine = np.linspace(x[0], x[-1], len(x) * factor)
        return x_fine, cs(x_fine)
    except Exception:
        return x, y


def _refine_extremum(x_search, z_search, want_min: bool, method: str, factor: int, window: int = 2):
    """Sub-pixel position (and depth) of the extremum of one slice.

    Two stages, so the answer is never tied to the sampling grid:

    1. the slice is interpolated onto a grid ``factor`` times finer (cubic
       spline) and the extremum is *located* there, already resolving positions
       below the spectral resolution of the axis;
    2. a local model (see :func:`subpixel_peak`) is least-squares fitted to the
       **measured** points around that location and its stationary point is
       returned, which refines the estimate further and averages the noise.

    With ``method="none"`` the fine-grid position is returned as is, so the
    interpolation factor alone still gives sub-pixel resolution.
    """
    x_search = np.asarray(x_search, dtype=float)
    z_search = np.asarray(z_search, dtype=float)
    x_fine, z_fine = _upsample_slice(x_search, z_search, factor)
    fine_idx = int(np.argmin(z_fine)) if want_min else int(np.argmax(z_fine))
    x_peak = float(x_fine[fine_idx])
    z_peak = float(z_fine[fine_idx])

    method = method.value if hasattr(method, "value") else str(method)
    if method == "none" or x_search.size < 3:
        return x_peak, z_peak

    # Measured points within +/-window pixels of the located extremum. The
    # window follows the fine-grid position rather than the nearest sample, so
    # nothing snaps back onto the measured grid.
    step = float(np.median(np.abs(np.diff(x_search)))) or 1.0
    order = {"quadratic": 2, "cubic": 3, "quartic": 4}.get(method, 2)
    half = max(int(window), -(-(order + 1) // 2))
    sel = np.abs(x_search - x_peak) <= half * step
    if np.count_nonzero(sel) < order + 1:  # widen until the fit is determined
        nearest = int(np.argmin(np.abs(x_search - x_peak)))
        lo = max(0, nearest - half)
        sel = np.zeros_like(x_search, dtype=bool)
        sel[lo : lo + 2 * half + 1] = True

    fitted = _fit_extremum(x_search[sel], z_search[sel], x_peak, method, want_min)
    if fitted is not None and float(np.min(x_search)) <= fitted <= float(np.max(x_search)):
        x_peak = float(fitted)
    return x_peak, z_peak


def center_line_slope(
    data,
    inverse=False,
    both=False,
    pump_range=None,
    probe_range=None,
    t2_range=None,
    notify_citation: bool = True,
) -> np.ndarray:
    """Centre-line-slope (CLS) analysis of t2 dynamics."""
    from ..settings import get_settings
    s = get_settings()

    if both:
        cls_keys = ("kwak2007_cls", "kwak2008_cls", "guo2015_lineshape")
        cls_label = "CLS & IvCLS Analysis"
    elif inverse:
        cls_keys = ("kwak2008_cls", "guo2015_lineshape")
        cls_label = "Inverse Center Line Slope (IvCLS)"
    else:
        cls_keys = ("kwak2007_cls", "guo2015_lineshape")
        cls_label = "Center Line Slope (CLS)"
    _notify_citation(cls_keys, method=cls_label, emit=notify_citation)

    # Retrieve configuration parameters
    sd_intensity_threshold = getattr(s, "sd_intensity_threshold", 0.1)
    sd_peak_range = getattr(s, "sd_peak_range", 10.0)
    sd_peak_type = getattr(s, "sd_peak_type", "min")
    sd_interpolation = getattr(s, "sd_interpolation", "quadratic")
    sd_interpolation_factor = int(getattr(s, "sd_interpolation_factor", 4))
    if hasattr(sd_peak_type, "value"):
        sd_peak_type = sd_peak_type.value
    if hasattr(sd_interpolation, "value"):
        sd_interpolation = sd_interpolation.value

    # Caches for visual overlay rendering
    if not hasattr(data, "_cls_cache"):
        data._cls_cache = {}
    if not hasattr(data, "_ivcls_cache"):
        data._ivcls_cache = {}

    delays = data.delays

    cls_slopes = []
    ivcls_slopes = []

    # Range masks
    if pump_range is not None:
        p_min, p_max = pump_range
        pump_mask = (data.pump >= p_min) & (data.pump <= p_max)
    else:
        pump_mask = np.ones_like(data.pump, dtype=bool)

    if probe_range is not None:
        pr_min, pr_max = probe_range
        probe_mask = (data.probe >= pr_min) & (data.probe <= pr_max)
    else:
        probe_mask = np.ones_like(data.probe, dtype=bool)

    for idx, t2 in enumerate(delays):
        if t2_range is not None:
            t2_min, t2_max = t2_range
            if not (t2_min <= t2 <= t2_max):
                data._cls_cache[t2] = None
                data._ivcls_cache[t2] = None
                cls_slopes.append(np.nan)
                ivcls_slopes.append(np.nan)
                continue
        Z_map = data.Z[:, :, idx]
        if pump_range is not None or probe_range is not None:
            sub_Z = Z_map[np.ix_(pump_mask, probe_mask)]
            A_max = np.nanmax(np.abs(sub_Z)) if sub_Z.size > 0 else np.nanmax(np.abs(Z_map))
        else:
            A_max = np.nanmax(np.abs(Z_map))
        threshold_val = sd_intensity_threshold * A_max

        # 1. CLS (slice along probe axis for each pump)
        cls_pts = []
        for i, w1 in enumerate(data.pump):
            if not pump_mask[i]:
                continue
            Z_slice = Z_map[i, :]
            # Search within ±sd_peak_range from the rough peak in the ROI
            roi_indices = np.nonzero(probe_mask)[0]
            if len(roi_indices) == 0:
                continue
            z_roi = Z_slice[roi_indices]
            rough_pk_idx = roi_indices[np.argmin(z_roi)] if sd_peak_type == "min" else roi_indices[np.argmax(z_roi)]
            w_rough = data.probe[rough_pk_idx]

            search_mask = (data.probe >= w_rough - sd_peak_range) & (data.probe <= w_rough + sd_peak_range)
            search_mask = search_mask & probe_mask
            if not np.any(search_mask):
                continue
            indices = np.nonzero(search_mask)[0]
            probe_search = data.probe[indices]
            z_search = Z_slice[indices]

            probe_peak, z_peak = _refine_extremum(
                probe_search, z_search, sd_peak_type == "min",
                sd_interpolation, sd_interpolation_factor,
            )
            if np.abs(z_peak) >= threshold_val:
                cls_pts.append((w1, probe_peak))

        # Store for rendering
        if len(cls_pts) > 1:
            cls_pts_arr = np.array(cls_pts)
            # Fit line using robust_polyfit: probe_peak = m * w1 + c
            m, c = robust_polyfit(cls_pts_arr[:, 0], cls_pts_arr[:, 1])
            data._cls_cache[t2] = {"points": cls_pts_arr, "fit": (m, c)}
            cls_slopes.append(m)
        else:
            data._cls_cache[t2] = None
            cls_slopes.append(np.nan)

        # 2. IvCLS (slice along pump axis for each probe)
        ivcls_pts = []
        for j, w3 in enumerate(data.probe):
            if not probe_mask[j]:
                continue
            Z_slice = Z_map[:, j]
            # Search within ±sd_peak_range from the rough peak in the ROI
            roi_indices = np.nonzero(pump_mask)[0]
            if len(roi_indices) == 0:
                continue
            z_roi = Z_slice[roi_indices]
            rough_pk_idx = roi_indices[np.argmin(z_roi)] if sd_peak_type == "min" else roi_indices[np.argmax(z_roi)]
            w_rough = data.pump[rough_pk_idx]

            search_mask = (data.pump >= w_rough - sd_peak_range) & (data.pump <= w_rough + sd_peak_range)
            search_mask = search_mask & pump_mask
            if not np.any(search_mask):
                continue
            indices = np.nonzero(search_mask)[0]
            pump_search = data.pump[indices]
            z_search = Z_slice[indices]

            pump_peak, z_peak = _refine_extremum(
                pump_search, z_search, sd_peak_type == "min",
                sd_interpolation, sd_interpolation_factor,
            )
            if np.abs(z_peak) >= threshold_val:
                ivcls_pts.append((pump_peak, w3))

        # Store for rendering
        if len(ivcls_pts) > 1:
            ivcls_pts_arr = np.array(ivcls_pts)
            # Fit line using robust_polyfit: pump_peak = m * w3 + c
            m, c = robust_polyfit(ivcls_pts_arr[:, 1], ivcls_pts_arr[:, 0])
            data._ivcls_cache[t2] = {"points": ivcls_pts_arr, "fit": (m, c)}
            ivcls_slopes.append(m)
        else:
            data._ivcls_cache[t2] = None
            ivcls_slopes.append(np.nan)

    # Prepare return arrays
    if both:
        return np.column_stack([delays, cls_slopes, ivcls_slopes])
    elif inverse:
        return np.column_stack([delays, ivcls_slopes])
    else:
        return np.column_stack([delays, cls_slopes])


def nodal_line_slope(
    data,
    pump_range=None,
    probe_range=None,
    t2_range=None,
    notify_citation: bool = True,
) -> np.ndarray:
    """Nodal line slope (NLS) analysis of t2 dynamics."""
    from ..settings import get_settings
    s = get_settings()

    _notify_citation(
        ("kwac2003_nls", "roberts2006_nls", "guo2015_lineshape"),
        method="Nodal Line Slope (NLS)",
        emit=notify_citation,
    )

    sd_peak_range = getattr(s, "sd_peak_range", 10.0)
    sd_interpolation_factor = int(getattr(s, "sd_interpolation_factor", 4))

    # Cache for visual overlay rendering
    if not hasattr(data, "_nls_cache"):
        data._nls_cache = {}

    delays = data.delays
    nls_slopes = []

    # Range masks
    if pump_range is not None:
        p_min, p_max = pump_range
        pump_mask = (data.pump >= p_min) & (data.pump <= p_max)
    else:
        pump_mask = np.ones_like(data.pump, dtype=bool)

    if probe_range is not None:
        pr_min, pr_max = probe_range
        probe_mask = (data.probe >= pr_min) & (data.probe <= pr_max)
    else:
        probe_mask = np.ones_like(data.probe, dtype=bool)

    for idx, t2 in enumerate(delays):
        if t2_range is not None:
            t2_min, t2_max = t2_range
            if not (t2_min <= t2 <= t2_max):
                data._nls_cache[t2] = None
                nls_slopes.append(np.nan)
                continue
        Z_map = data.Z[:, :, idx]

        nls_pts = []
        for i, w1 in enumerate(data.pump):
            if not pump_mask[i]:
                continue
            Z_slice = Z_map[i, :]
            # Search within ±sd_peak_range from the diagonal
            search_mask = (data.probe >= w1 - sd_peak_range) & (data.probe <= w1 + sd_peak_range)
            search_mask = search_mask & probe_mask
            if not np.any(search_mask):
                continue
            indices = np.nonzero(search_mask)[0]
            probe_search = data.probe[indices]
            z_search = Z_slice[indices]

            # Upsample before zero-crossing search for sub-pixel accuracy
            probe_fine, z_fine = _upsample_slice(probe_search, z_search, sd_interpolation_factor)

            # Find zero crossings in search range
            crossings = []
            for k in range(len(probe_fine) - 1):
                v1 = z_fine[k]
                v2 = z_fine[k + 1]
                if v1 * v2 <= 0 and v1 != v2:
                    # Linear interpolation between adjacent fine-grid points
                    w3_val = probe_fine[k] + (-v1 / (v2 - v1)) * (probe_fine[k + 1] - probe_fine[k])
                    crossings.append(w3_val)

            if crossings:
                # Use the crossing closest to the diagonal w1
                closest_w3 = crossings[np.argmin(np.abs(np.array(crossings) - w1))]
                nls_pts.append((w1, closest_w3))

        # Store for rendering
        if len(nls_pts) > 1:
            nls_pts_arr = np.array(nls_pts)
            # Fit line: probe_crossing = m * w1 + c
            m, c = robust_polyfit(nls_pts_arr[:, 0], nls_pts_arr[:, 1])
            data._nls_cache[t2] = {"points": nls_pts_arr, "fit": (m, c)}
            nls_slopes.append(m)
        else:
            data._nls_cache[t2] = None
            nls_slopes.append(np.nan)

    return np.column_stack([delays, nls_slopes])


class SliceDataset1D(Dataset1D):
    """A lightweight adapter wrapping a 2D slice/cut as a 1D dataset.

    Inherits from :class:`~pymorgan.oneD.dataset.Dataset1D` allowing full access
    to 1D processing, kinetics, spectral plotting, cropping, and export.
    """

    def __init__(self, delays, probe, Z_matrix, units, source=None):
        Z_mat = np.asarray(Z_matrix, dtype=float)
        Z_3d = Z_mat[:, :, np.newaxis] if Z_mat.ndim == 2 else Z_mat
        units_dict = dict(units) if isinstance(units, dict) else {}
        if "unitsL_lbl" not in units_dict:
            u_tok = str(units_dict.get("unitsL", "cm-1")).strip()
            lbl_map = {
                "cm-1": "Wavenumber",
                "cm^{-1}": "Wavenumber",
                "cm^-1": "Wavenumber",
                "cm\u207b\u00b9": "Wavenumber",
                "nm": "Wavelength",
                "eV": "Energy",
                "THz": "Frequency",
            }
            if u_tok in lbl_map:
                units_dict["unitsL_lbl"] = lbl_map[u_tok]
        super().__init__(
            Zavg_R=Z_3d,
            delays=np.asarray(delays, dtype=float),
            probe=np.asarray(probe, dtype=float),
            units=units_dict,
            source=source,
            data_type="2D_Slice",
        )
        self.Z_R = Z_mat

    def _detector_slice(self, detector: int = 0):
        return self.Z[:, :, 0] if self.Z.ndim == 3 else self.Z

    def noise_array(self):
        """A 2-D slice carries no per-point noise; always ``None``."""
        return None

    def _noise_array(self):
        """Deprecated alias of :meth:`noise_array`."""
        return self.noise_array()

    def _resolve(self, settings, label_style, delta_a_units):
        from ..oneD.dataset import DeltaAUnits
        from ..settings import get_settings

        s = settings or get_settings()
        style = label_style if label_style is not None else s.label_style.value
        if isinstance(delta_a_units, str):
            delta_a_units = DeltaAUnits(delta_a_units)
        units = s.units_with_convention(self.units, delta_a_units)
        return s, style, units



def get_slice_at_pump(data, pump_wn) -> SliceDataset1D:
    """Return a SliceDataset1D cut along the probe axis at a fixed pump wavenumber."""
    idx = int(np.argmin(np.abs(data.pump - pump_wn)))
    Z_slice = data.Z[idx, :, :].T  # Transpose [Nprobe x Nt2] to [Nt2 x Nprobe]
    return SliceDataset1D(data.delays, data.probe, Z_slice, data.units, data.source)


def get_slice_at_probe(data, probe_wn) -> SliceDataset1D:
    """Return a SliceDataset1D cut along the pump axis at a fixed probe wavenumber."""
    idx = int(np.argmin(np.abs(data.probe - probe_wn)))
    Z_slice = data.Z[:, idx, :].T  # Transpose [Npump x Nt2] to [Nt2 x Npump]
    return SliceDataset1D(data.delays, data.pump, Z_slice, data.units, data.source)


def get_slice_integrate_pump(data, pump_min, pump_max) -> SliceDataset1D:
    """Integrate along the pump axis between pump_min and pump_max, returning a SliceDataset1D."""
    from scipy.integrate import trapezoid
    mask = (data.pump >= min(pump_min, pump_max)) & (data.pump <= max(pump_min, pump_max))
    if not np.any(mask):
        raise ValueError(f"No pump wavenumbers found in range [{pump_min}, {pump_max}]")

    sub_Z = data.Z[mask, :, :]
    sub_pump = data.pump[mask]

    if len(sub_pump) > 1:
        # Integrate along pump axis (axis 0)
        Z_int = trapezoid(sub_Z, sub_pump, axis=0)
    else:
        Z_int = sub_Z[0, :, :]

    return SliceDataset1D(data.delays, data.probe, Z_int.T, data.units, data.source)


def get_slice_integrate_probe(data, probe_min, probe_max) -> SliceDataset1D:
    """Integrate along the probe axis between probe_min and probe_max, returning a SliceDataset1D."""
    from scipy.integrate import trapezoid
    mask = (data.probe >= min(probe_min, probe_max)) & (data.probe <= max(probe_min, probe_max))
    if not np.any(mask):
        raise ValueError(f"No probe wavenumbers found in range [{probe_min}, {probe_max}]")

    sub_Z = data.Z[:, mask, :]
    sub_probe = data.probe[mask]

    if len(sub_probe) > 1:
        # Integrate along probe axis (axis 1)
        Z_int = trapezoid(sub_Z, sub_probe, axis=1)
    else:
        Z_int = sub_Z[:, 0, :]

    return SliceDataset1D(data.delays, data.pump, Z_int.T, data.units, data.source)


# ----------------------------------------------------------------- #
#                        2D Peak Fitting                            #
# ----------------------------------------------------------------- #

def evaluate_2d_gaussian_map(
    pump,
    probe,
    modes: list[dict],
    correlated: bool = False,
    peak_shape: str = "gaussian",
) -> np.ndarray:
    """Evaluate a multi-mode 2D spectrum map (GSB + ESA feature pairs).

    Supports both 2D Gaussian and 2D Lorentzian peak shapes.

    Parameters
    ----------
    pump : array-like, shape (Npump,)
        Pump frequency vector (w1).
    probe : array-like, shape (Nprobe,)
        Probe frequency vector (w3).
    modes : list of dict
        Each dict defines one mode pair with keys:
        - 'w1': pump centre
        - 'w3': probe GSB centre
        - 'anharm': anharmonicity shift along w3 (ESA = w3 - anharm)
        - 'amp_gsb': GSB amplitude
        - 'amp_esa': ESA amplitude
        - 'sigma_w1': width along pump axis (Gaussian std dev σ or Lorentzian HWHM Γ)
        - 'sigma_w3': width along probe axis (Gaussian std dev σ or Lorentzian HWHM Γ)
        - 'rho': (optional) correlation coefficient in [-0.95, 0.95]
        - 'peak_shape': (optional) 'gaussian' or 'lorentzian' (overrides default)
    correlated : bool, default False
        Whether to include correlation (tilted 2D peaks) via rho.
    peak_shape : str, default 'gaussian'
        Default 2D peak shape: 'gaussian' or 'lorentzian'.

    Returns
    -------
    ndarray, shape (Npump, Nprobe)
        Simulated 2D spectrum map.
    """
    P, R = np.meshgrid(np.asarray(pump), np.asarray(probe), indexing="ij")
    Z_sim = np.zeros_like(P, dtype=float)

    for mode in modes:
        w1 = float(mode["w1"])
        w3 = float(mode["w3"])
        anharm = float(mode.get("anharm", 15.0))
        amp_gsb = float(mode.get("amp_gsb", -1.0))
        amp_esa = float(mode.get("amp_esa", 0.8))
        sigma_w1 = max(float(mode.get("sigma_w1", 10.0)), 1e-3)
        sigma_w3 = max(float(mode.get("sigma_w3", 10.0)), 1e-3)
        rho = float(mode.get("rho", 0.0)) if correlated else 0.0
        rho = np.clip(rho, -0.95, 0.95)
        m_shape = str(mode.get("peak_shape", peak_shape)).lower()

        x = P - w1
        y_gsb = R - w3
        y_esa = R - (w3 - anharm)

        if "lorentz" in m_shape:
            # 2D Lorentzian peaks are strictly uncorrelated (homogeneous product)
            S_gsb = 1.0 / ((1.0 + (x / sigma_w1)**2) * (1.0 + (y_gsb / sigma_w3)**2))
            S_esa = 1.0 / ((1.0 + (x / sigma_w1)**2) * (1.0 + (y_esa / sigma_w3)**2))
            Z_sim += amp_gsb * S_gsb + amp_esa * S_esa
        else:
            if correlated and abs(rho) > 1e-4:
                denom = 1.0 - rho**2
                Q_gsb = (1.0 / denom) * (
                    (x / sigma_w1) ** 2
                    - (2.0 * rho * x * y_gsb) / (sigma_w1 * sigma_w3)
                    + (y_gsb / sigma_w3) ** 2
                )
                Q_esa = (1.0 / denom) * (
                    (x / sigma_w1) ** 2
                    - (2.0 * rho * x * y_esa) / (sigma_w1 * sigma_w3)
                    + (y_esa / sigma_w3) ** 2
                )
            else:
                Q_gsb = (x / sigma_w1) ** 2 + (y_gsb / sigma_w3) ** 2
                Q_esa = (x / sigma_w1) ** 2 + (y_esa / sigma_w3) ** 2

            Z_sim += amp_gsb * np.exp(-0.5 * Q_gsb) + amp_esa * np.exp(-0.5 * Q_esa)

    return Z_sim


evaluate_2d_peak_map = evaluate_2d_gaussian_map


def _build_mode_param_map(modes: list[dict], keys: list[str]) -> tuple[dict, int]:
    """Build a mapping for (mode_index, param_key) -> ('free', p_index) or ('link', master_index, master_key)."""
    param_map = {}
    free_count = 0
    n_modes = len(modes)

    for i, m in enumerate(modes):
        for k in keys:
            link_key = f"link_{k}"
            master_idx = m.get(link_key, None)
            if (
                master_idx is not None
                and isinstance(master_idx, (int, np.integer))
                and 0 <= int(master_idx) < n_modes
                and int(master_idx) != i
            ):
                param_map[(i, k)] = ("link", int(master_idx), k)
            else:
                param_map[(i, k)] = ("free", free_count)
                free_count += 1

    return param_map, free_count


def _resolve_mode_params(
    param_map: dict,
    free_values: list[float] | np.ndarray,
    n_modes: int,
    keys: list[str],
) -> list[dict]:
    """Resolve full parameter dictionaries for all modes from free parameter values and link mappings."""
    resolved = [{} for _ in range(n_modes)]
    for (i, k), info in param_map.items():
        if info[0] == "free":
            resolved[i][k] = float(free_values[info[1]])

    # Resolve link chains
    for (i, k), info in param_map.items():
        if info[0] == "link":
            cur_idx, cur_k = info[1], info[2]
            hops = 0
            while (
                (cur_idx, cur_k) in param_map
                and param_map[(cur_idx, cur_k)][0] == "link"
                and hops < n_modes
            ):
                next_info = param_map[(cur_idx, cur_k)]
                cur_idx, cur_k = next_info[1], next_info[2]
                hops += 1
            if (cur_idx, cur_k) in param_map and param_map[(cur_idx, cur_k)][0] == "free":
                resolved[i][k] = float(free_values[param_map[(cur_idx, cur_k)][1]])
            else:
                resolved[i][k] = float(resolved[cur_idx].get(cur_k, 0.0))

    return resolved


def fit_2d_gaussian_map(
    pump,
    probe,
    map_2d: np.ndarray,
    initial_modes: list[dict],
    correlated: bool = False,
    bounds_config: dict | None = None,
    normalize_t2: bool = False,
    peak_shape: str = "gaussian",
    progress_callback=None,
    show_progress: bool = False,
) -> tuple[list[dict], np.ndarray, np.ndarray]:
    """Fit a single 2D map with multi-mode GSB/ESA 2D peaks (Gaussian or Lorentzian).

    Supports parameter linking (e.g. locking cross-peaks to diagonal peaks via
    'link_w1', 'link_w3', 'link_anharm', 'link_sigma_w1', 'link_sigma_w3').

    Parameters
    ----------
    pump, probe : array-like
        Frequency axes.
    map_2d : ndarray, shape (Npump, Nprobe)
        Experimental 2D spectrum map.
    initial_modes : list of dict
        Initial guesses for mode parameters.
    correlated : bool, default False
        Whether to fit correlation coefficient rho.
    bounds_config : dict, optional
        Custom bounds dictionary with keys 'pos_tol', 'anharm_min', 'anharm_max', 'anharm_tol',
        'sigma_min', 'sigma_max', 'constrain_signs', 'peak_shape'.
    normalize_t2 : bool, default False
        If True, scale the map by its maximum amplitude before fitting.
    peak_shape : str, default 'gaussian'
        Default peak shape ('gaussian' or 'lorentzian').
    progress_callback : callable, optional
        Callback function `fn(current_step, total_steps, label)` for progress updates.
    show_progress : bool, default False
        Whether to automatically display a GUI/CLI progress bar.

    Returns
    -------
    fitted_modes : list of dict
    fit_map : ndarray, shape (Npump, Nprobe)
    residual_map : ndarray, shape (Npump, Nprobe)
    """
    from scipy.optimize import least_squares

    from .progress import ProgressTracker

    pump = np.asarray(pump)
    probe = np.asarray(probe)
    map_2d = np.asarray(map_2d)

    scale_factor = float(np.max(np.abs(map_2d))) if (normalize_t2 and np.max(np.abs(map_2d)) > 0) else 1.0
    map_2d_fit = map_2d / scale_factor

    cfg = bounds_config or {}
    active_shape = str(cfg.get("peak_shape", peak_shape)).lower()
    is_correlated = correlated and ("lorentz" not in active_shape)

    param_keys = ["w1", "w3", "anharm", "amp_gsb", "amp_esa", "sigma_w1", "sigma_w3"]
    if is_correlated:
        param_keys.append("rho")

    param_map, n_free = _build_mode_param_map(initial_modes, param_keys)

    p0 = [0.0] * n_free
    bounds_lower = [-np.inf] * n_free
    bounds_upper = [np.inf] * n_free

    w1_min, w1_max = float(np.min(pump)), float(np.max(pump))
    w3_min, w3_max = float(np.min(probe)), float(np.max(probe))
    w1_span = w1_max - w1_min
    w3_span = w3_max - w3_min
    max_amp = float(np.max(np.abs(map_2d_fit))) * 5.0 or 10.0

    for i, m in enumerate(initial_modes):
        w1_init = float(m.get("w1", (w1_min + w1_max) / 2))
        w3_init = float(m.get("w3", (w3_min + w3_max) / 2))
        anharm_init = float(m.get("anharm", 15.0))
        amp_gsb_init = float(m.get("amp_gsb", -1.0)) / scale_factor
        amp_esa_init = float(m.get("amp_esa", 0.8)) / scale_factor
        sigma_w1_init = float(m.get("sigma_w1", 10.0))
        sigma_w3_init = float(m.get("sigma_w3", 10.0))
        rho = float(m.get("rho", 0.0))

        # Position bounds: tight window around initial guess if pos_tol is given
        pos_tol = cfg.get("pos_tol", None)
        pos_tol_w1 = m.get("pos_tol_w1", m.get("pos_tol", cfg.get("pos_tol_w1", pos_tol)))
        pos_tol_w3 = m.get("pos_tol_w3", m.get("pos_tol", cfg.get("pos_tol_w3", pos_tol)))

        if pos_tol_w1 is not None and float(pos_tol_w1) > 0:
            m_w1_min = max(w1_min, w1_init - float(pos_tol_w1))
            m_w1_max = min(w1_max, w1_init + float(pos_tol_w1))
        else:
            m_w1_min = w1_min - 0.2 * w1_span
            m_w1_max = w1_max + 0.2 * w1_span

        if pos_tol_w3 is not None and float(pos_tol_w3) > 0:
            m_w3_min = max(w3_min, w3_init - float(pos_tol_w3))
            m_w3_max = min(w3_max, w3_init + float(pos_tol_w3))
        else:
            m_w3_min = w3_min - 0.2 * w3_span
            m_w3_max = w3_max + 0.2 * w3_span

        # Allow explicit mode-level bounds override
        m_w1_min = float(m.get("w1_min", m_w1_min))
        m_w1_max = float(m.get("w1_max", m_w1_max))
        m_w3_min = float(m.get("w3_min", m_w3_min))
        m_w3_max = float(m.get("w3_max", m_w3_max))

        # Anharmonicity bounds
        anharm_min = float(m.get("anharm_min", cfg.get("anharm_min", 2.0)))
        anharm_max = float(m.get("anharm_max", cfg.get("anharm_max", w3_span)))
        anharm_tol = m.get("anharm_tol", cfg.get("anharm_tol", None))
        if anharm_tol is not None and float(anharm_tol) > 0:
            anharm_min = max(anharm_min, anharm_init - float(anharm_tol))
            anharm_max = min(anharm_max, anharm_init + float(anharm_tol))

        sigma_min = float(m.get("sigma_min", cfg.get("sigma_min", 0.5)))
        sigma_max = float(m.get("sigma_max", cfg.get("sigma_max", max(w1_span, w3_span))))

        # Ensure min < max
        if m_w1_min >= m_w1_max:
            m_w1_min, m_w1_max = min(m_w1_min, m_w1_max) - 1e-4, max(m_w1_min, m_w1_max) + 1e-4
        if m_w3_min >= m_w3_max:
            m_w3_min, m_w3_max = min(m_w3_min, m_w3_max) - 1e-4, max(m_w3_min, m_w3_max) + 1e-4
        if anharm_min >= anharm_max:
            anharm_min, anharm_max = min(anharm_min, anharm_max) - 1e-4, max(anharm_min, anharm_max) + 1e-4
        if sigma_min >= sigma_max:
            sigma_min, sigma_max = min(sigma_min, sigma_max) - 1e-4, max(sigma_min, sigma_max) + 1e-4

        # Clamp initial guesses inside bounds
        w1 = float(np.clip(w1_init, m_w1_min, m_w1_max))
        w3 = float(np.clip(w3_init, m_w3_min, m_w3_max))
        anharm = float(np.clip(anharm_init, anharm_min, anharm_max))
        sigma_w1 = float(np.clip(sigma_w1_init, sigma_min, sigma_max))
        sigma_w3 = float(np.clip(sigma_w3_init, sigma_min, sigma_max))

        # Amplitude sign constraints
        constrain_signs = cfg.get("constrain_signs", True)
        if constrain_signs:
            g_lb = -max_amp if amp_gsb_init <= 0 else 0.0
            g_ub = 0.0 if amp_gsb_init <= 0 else max_amp
            e_lb = 0.0 if amp_esa_init >= 0 else -max_amp
            e_ub = max_amp if amp_esa_init >= 0 else 0.0
        else:
            g_lb, g_ub = -max_amp, max_amp
            e_lb, e_ub = -max_amp, max_amp

        amp_gsb = float(np.clip(amp_gsb_init, g_lb, g_ub))
        amp_esa = float(np.clip(amp_esa_init, e_lb, e_ub))

        val_map = {
            "w1": (w1, m_w1_min, m_w1_max),
            "w3": (w3, m_w3_min, m_w3_max),
            "anharm": (anharm, anharm_min, anharm_max),
            "amp_gsb": (amp_gsb, g_lb, g_ub),
            "amp_esa": (amp_esa, e_lb, e_ub),
            "sigma_w1": (sigma_w1, sigma_min, sigma_max),
            "sigma_w3": (sigma_w3, sigma_min, sigma_max),
            "rho": (rho, -0.95, 0.95),
        }

        for k in param_keys:
            info = param_map[(i, k)]
            if info[0] == "free":
                p_idx = info[1]
                v, lb, ub = val_map[k]
                p0[p_idx] = v
                bounds_lower[p_idx] = lb
                bounds_upper[p_idx] = ub

    max_nfev = 1000
    eval_counter = 0

    tracker = None
    if show_progress and progress_callback is None:
        title_label = "2D Lorentzian Fit" if "lorentz" in active_shape else "2D Gaussian Fit"
        tracker = ProgressTracker(total=100, title=title_label, label=f"Optimizing {title_label}...")

    def residuals(p):
        nonlocal eval_counter
        eval_counter += 1
        pct = min(99, int(100 * eval_counter / 300))
        lbl = f"Fitting 2D map ({active_shape})... (eval {eval_counter})"
        if progress_callback is not None:
            progress_callback(pct, 100, lbl)
        elif tracker is not None and eval_counter % 3 == 0:
            tracker.update(pct, lbl)

        resolved_dicts = _resolve_mode_params(param_map, p, len(initial_modes), param_keys)
        modes = []
        for i_m, r_dict in enumerate(resolved_dicts):
            m_dict = dict(initial_modes[i_m])
            m_dict.update(r_dict)
            m_dict["peak_shape"] = active_shape
            modes.append(m_dict)

        sim = evaluate_2d_gaussian_map(pump, probe, modes, correlated=is_correlated, peak_shape=active_shape)
        return (sim - map_2d_fit).ravel()

    try:
        res = least_squares(residuals, p0, bounds=(bounds_lower, bounds_upper), max_nfev=max_nfev)
        if tracker is not None:
            tracker.update(100, "Fitting complete.")
    finally:
        if tracker is not None:
            tracker.close()

    p_opt = res.x
    opt_resolved = _resolve_mode_params(param_map, p_opt, len(initial_modes), param_keys)
    fitted_modes = []
    for i_m, r_dict in enumerate(opt_resolved):
        m_dict = dict(initial_modes[i_m])
        m_dict.update(r_dict)
        m_dict["amp_gsb"] = r_dict["amp_gsb"] * scale_factor
        m_dict["amp_esa"] = r_dict["amp_esa"] * scale_factor
        m_dict["peak_shape"] = active_shape
        fitted_modes.append(m_dict)

    fit_map = evaluate_2d_gaussian_map(pump, probe, fitted_modes, correlated=is_correlated, peak_shape=active_shape)
    residual_map = map_2d - fit_map
    return fitted_modes, fit_map, residual_map


fit_2d_peak_map = fit_2d_gaussian_map


def fit_2d_gaussian_global(
    pump,
    probe,
    delays,
    cube_3d: np.ndarray,
    initial_modes: list[dict],
    correlated: bool = False,
    bounds_config: dict | None = None,
    normalize_t2: bool = False,
    peak_shape: str = "gaussian",
    progress_callback=None,
    show_progress: bool = False,
) -> tuple[list[dict], list[list[dict]], np.ndarray, np.ndarray]:
    """Fit a 3D dataset cube globally across all population delays t2 with parameter linking support.

    Shared parameters across all delays: w1, w3, anharm, sigma_w1, sigma_w3, (rho).
    Independent parameters per delay: amp_gsb(t2), amp_esa(t2).

    Parameters
    ----------
    pump, probe, delays : array-like
    cube_3d : ndarray, shape (Npump, Nprobe, Nt2)
    initial_modes : list of dict
    correlated : bool, default False
    bounds_config : dict, optional
        Custom bounds dictionary with keys 'pos_tol', 'anharm_min', 'anharm_max', 'anharm_tol',
        'sigma_min', 'sigma_max', 'constrain_signs', 'peak_shape'.
    normalize_t2 : bool, default False
        If True, normalise each t2 delay map by its maximum amplitude before fitting.
    peak_shape : str, default 'gaussian'
        Default peak shape ('gaussian' or 'lorentzian').
    progress_callback : callable, optional
        Callback function `fn(current_step, total_steps, label)` for progress updates.
    show_progress : bool, default False

    Returns
    -------
    shared_modes : list of dict
    all_delay_modes : list of list of dict (shape Nt2, Nmodes)
    fit_cube : ndarray, shape (Npump, Nprobe, Nt2)
    residual_cube : ndarray, shape (Npump, Nprobe, Nt2)
    """
    from scipy.optimize import least_squares

    from .progress import ProgressTracker

    pump = np.asarray(pump)
    probe = np.asarray(probe)
    delays = np.asarray(delays)
    cube_3d = np.asarray(cube_3d)
    Nt2 = cube_3d.shape[2]

    # Pre-calculate per-delay scaling factors
    scales = np.ones(Nt2, dtype=float)
    cube_3d_fit = np.zeros_like(cube_3d)
    for i_t2 in range(Nt2):
        if normalize_t2:
            m_max = float(np.max(np.abs(cube_3d[:, :, i_t2])))
            scales[i_t2] = m_max if m_max > 0 else 1.0
        cube_3d_fit[:, :, i_t2] = cube_3d[:, :, i_t2] / scales[i_t2]

    cfg = bounds_config or {}
    constrain_signs = cfg.get("constrain_signs", True)
    active_shape = str(cfg.get("peak_shape", peak_shape)).lower()
    is_correlated = correlated and ("lorentz" not in active_shape)

    shared_keys = ["w1", "w3", "anharm", "sigma_w1", "sigma_w3"]
    if is_correlated:
        shared_keys.append("rho")

    shared_map, n_free_shared = _build_mode_param_map(initial_modes, shared_keys)
    n_amp_free = len(initial_modes) * 2 * Nt2
    n_total_free = n_free_shared + n_amp_free

    p0 = [0.0] * n_total_free
    bounds_lower = [-np.inf] * n_total_free
    bounds_upper = [np.inf] * n_total_free

    w1_min, w1_max = float(np.min(pump)), float(np.max(pump))
    w3_min, w3_max = float(np.min(probe)), float(np.max(probe))
    w1_span = w1_max - w1_min
    w3_span = w3_max - w3_min
    max_amp = float(np.max(np.abs(cube_3d_fit))) * 5.0 or 10.0

    for i, m in enumerate(initial_modes):
        w1_init = float(m.get("w1", (w1_min + w1_max) / 2))
        w3_init = float(m.get("w3", (w3_min + w3_max) / 2))
        anharm_init = float(m.get("anharm", 15.0))
        sigma_w1_init = float(m.get("sigma_w1", 10.0))
        sigma_w3_init = float(m.get("sigma_w3", 10.0))
        rho = float(m.get("rho", 0.0))

        # Position bounds
        pos_tol = cfg.get("pos_tol", None)
        pos_tol_w1 = m.get("pos_tol_w1", m.get("pos_tol", cfg.get("pos_tol_w1", pos_tol)))
        pos_tol_w3 = m.get("pos_tol_w3", m.get("pos_tol", cfg.get("pos_tol_w3", pos_tol)))

        if pos_tol_w1 is not None and float(pos_tol_w1) > 0:
            m_w1_min = max(w1_min, w1_init - float(pos_tol_w1))
            m_w1_max = min(w1_max, w1_init + float(pos_tol_w1))
        else:
            m_w1_min = w1_min - 0.2 * w1_span
            m_w1_max = w1_max + 0.2 * w1_span

        if pos_tol_w3 is not None and float(pos_tol_w3) > 0:
            m_w3_min = max(w3_min, w3_init - float(pos_tol_w3))
            m_w3_max = min(w3_max, w3_init + float(pos_tol_w3))
        else:
            m_w3_min = w3_min - 0.2 * w3_span
            m_w3_max = w3_max + 0.2 * w3_span

        m_w1_min = float(m.get("w1_min", m_w1_min))
        m_w1_max = float(m.get("w1_max", m_w1_max))
        m_w3_min = float(m.get("w3_min", m_w3_min))
        m_w3_max = float(m.get("w3_max", m_w3_max))

        # Anharmonicity bounds
        anharm_min = float(m.get("anharm_min", cfg.get("anharm_min", 2.0)))
        anharm_max = float(m.get("anharm_max", cfg.get("anharm_max", w3_span)))
        anharm_tol = m.get("anharm_tol", cfg.get("anharm_tol", None))
        if anharm_tol is not None and float(anharm_tol) > 0:
            anharm_min = max(anharm_min, anharm_init - float(anharm_tol))
            anharm_max = min(anharm_max, anharm_init + float(anharm_tol))

        sigma_min = float(m.get("sigma_min", cfg.get("sigma_min", 0.5)))
        sigma_max = float(m.get("sigma_max", cfg.get("sigma_max", max(w1_span, w3_span))))

        if m_w1_min >= m_w1_max:
            m_w1_min, m_w1_max = min(m_w1_min, m_w1_max) - 1e-4, max(m_w1_min, m_w1_max) + 1e-4
        if m_w3_min >= m_w3_max:
            m_w3_min, m_w3_max = min(m_w3_min, m_w3_max) - 1e-4, max(m_w3_min, m_w3_max) + 1e-4
        if anharm_min >= anharm_max:
            anharm_min, anharm_max = min(anharm_min, anharm_max) - 1e-4, max(anharm_min, anharm_max) + 1e-4
        if sigma_min >= sigma_max:
            sigma_min, sigma_max = min(sigma_min, sigma_max) - 1e-4, max(sigma_min, sigma_max) + 1e-4

        w1 = float(np.clip(w1_init, m_w1_min, m_w1_max))
        w3 = float(np.clip(w3_init, m_w3_min, m_w3_max))
        anharm = float(np.clip(anharm_init, anharm_min, anharm_max))
        sigma_w1 = float(np.clip(sigma_w1_init, sigma_min, sigma_max))
        sigma_w3 = float(np.clip(sigma_w3_init, sigma_min, sigma_max))

        val_map = {
            "w1": (w1, m_w1_min, m_w1_max),
            "w3": (w3, m_w3_min, m_w3_max),
            "anharm": (anharm, anharm_min, anharm_max),
            "sigma_w1": (sigma_w1, sigma_min, sigma_max),
            "sigma_w3": (sigma_w3, sigma_min, sigma_max),
            "rho": (rho, -0.95, 0.95),
        }

        for k in shared_keys:
            info = shared_map[(i, k)]
            if info[0] == "free":
                p_idx = info[1]
                v, lb, ub = val_map[k]
                p0[p_idx] = v
                bounds_lower[p_idx] = lb
                bounds_upper[p_idx] = ub

        # Amplitudes per t2 (scaled)
        amp_g_init = float(m.get("amp_gsb", -1.0))
        amp_e_init = float(m.get("amp_esa", 0.8))

        if constrain_signs:
            g_lb = -max_amp if amp_g_init <= 0 else 0.0
            g_ub = 0.0 if amp_g_init <= 0 else max_amp
            e_lb = 0.0 if amp_e_init >= 0 else -max_amp
            e_ub = max_amp if amp_e_init >= 0 else 0.0
        else:
            g_lb, g_ub = -max_amp, max_amp
            e_lb, e_ub = -max_amp, max_amp

        for i_t2 in range(Nt2):
            g_val = float(np.clip(amp_g_init / scales[i_t2], g_lb, g_ub))
            e_val = float(np.clip(amp_e_init / scales[i_t2], e_lb, e_ub))
            idx_amp = n_free_shared + (i * Nt2 + i_t2) * 2
            p0[idx_amp] = g_val
            p0[idx_amp + 1] = e_val
            bounds_lower[idx_amp] = g_lb
            bounds_lower[idx_amp + 1] = e_lb
            bounds_upper[idx_amp] = g_ub
            bounds_upper[idx_amp + 1] = e_ub

    max_nfev = 1500
    eval_counter = 0

    tracker = None
    if show_progress and progress_callback is None:
        title_label = "Global 2D Lorentzian Fit" if "lorentz" in active_shape else "Global 2D Gaussian Fit"
        tracker = ProgressTracker(total=100, title=title_label, label=f"Fitting 3D cube ({active_shape}) across {Nt2} delays...")

    def unpack_modes_for_t2(p, i_t2):
        resolved_shared = _resolve_mode_params(shared_map, p[:n_free_shared], len(initial_modes), shared_keys)
        modes = []
        for i_m, r_dict in enumerate(resolved_shared):
            m_dict = dict(initial_modes[i_m])
            m_dict.update(r_dict)
            idx_amp = n_free_shared + (i_m * Nt2 + i_t2) * 2
            m_dict["amp_gsb"] = float(p[idx_amp])
            m_dict["amp_esa"] = float(p[idx_amp + 1])
            m_dict["peak_shape"] = active_shape
            modes.append(m_dict)
        return modes

    def residuals(p):
        nonlocal eval_counter
        eval_counter += 1
        pct = min(99, int(100 * eval_counter / 400))
        lbl = f"Global fitting across {Nt2} delays ({active_shape})... (eval {eval_counter})"
        if progress_callback is not None:
            progress_callback(pct, 100, lbl)
        elif tracker is not None and eval_counter % 3 == 0:
            tracker.update(pct, lbl)

        res_cube = np.zeros_like(cube_3d_fit)
        for i_t2 in range(Nt2):
            modes_t2 = unpack_modes_for_t2(p, i_t2)
            sim_t2 = evaluate_2d_gaussian_map(pump, probe, modes_t2, correlated=is_correlated, peak_shape=active_shape)
            res_cube[:, :, i_t2] = sim_t2 - cube_3d_fit[:, :, i_t2]
        return res_cube.ravel()

    try:
        res = least_squares(residuals, p0, bounds=(bounds_lower, bounds_upper), max_nfev=max_nfev)
        if tracker is not None:
            tracker.update(100, "Global fitting complete.")
    finally:
        if tracker is not None:
            tracker.close()

    p_opt = res.x
    all_delay_modes = [[] for _ in range(Nt2)]
    fit_cube = np.zeros_like(cube_3d)
    residual_cube = np.zeros_like(cube_3d)

    for i_t2 in range(Nt2):
        modes_t2 = unpack_modes_for_t2(p_opt, i_t2)
        # Rescale amplitudes to real data units
        for m in modes_t2:
            m["amp_gsb"] *= scales[i_t2]
            m["amp_esa"] *= scales[i_t2]
        all_delay_modes[i_t2] = modes_t2

        sim_t2 = evaluate_2d_gaussian_map(pump, probe, modes_t2, correlated=is_correlated, peak_shape=active_shape)
        fit_cube[:, :, i_t2] = sim_t2
        residual_cube[:, :, i_t2] = cube_3d[:, :, i_t2] - sim_t2

    # Construct shared modes summary
    shared_resolved = _resolve_mode_params(shared_map, p_opt[:n_free_shared], len(initial_modes), shared_keys)
    shared_modes = []
    for i_m, r_dict in enumerate(shared_resolved):
        m_dict = dict(initial_modes[i_m])
        m_dict.update(r_dict)
        m_dict["peak_shape"] = active_shape
        shared_modes.append(m_dict)

    return shared_modes, all_delay_modes, fit_cube, residual_cube


fit_2d_peak_global = fit_2d_gaussian_global


# ---------------------------------------------------------------------------
# Pump Slice Amplitude (PSA) — Valentine, Al-Mualem, & Baiz (J. Phys. Chem. A 2021)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PSAMetrics:
    """Summary peak metrics computed from a 1-D spectrum (PSA, diagonal, or FTIR)."""

    com: float
    peak_max: float
    peak_max_interp: float
    fwhm: float
    peak_value: float
    freq_range: tuple[float, float]


def _coerce_spectrum_xy(spectrum) -> tuple[np.ndarray, np.ndarray, str | None]:
    """Coerce a Spectrum, overlay dict, or ``(x, y)`` pair into ``(x, y, label)``."""
    if hasattr(spectrum, "x") and hasattr(spectrum, "y"):
        return (
            np.asarray(spectrum.x, dtype=float),
            np.asarray(spectrum.y, dtype=float),
            getattr(spectrum, "label", None),
        )
    if isinstance(spectrum, dict):
        return (
            np.asarray(spectrum["X"], dtype=float),
            np.asarray(spectrum["Y"], dtype=float),
            spectrum.get("label"),
        )
    x, y = spectrum
    return np.asarray(x, dtype=float), np.asarray(y, dtype=float), None


def compute_peak_metrics(
    freq: np.ndarray,
    signal: np.ndarray,
    freq_range: tuple[float, float] | None = None,
) -> PSAMetrics:
    """Compute Center of Mass (COM), Peak Maximum, and FWHM for a 1-D spectrum.

    Follows Valentine, Al-Mualem, & Baiz (*J. Phys. Chem. A* **2021**, *125*(29),
    6498–6504), Fig. 3 / Table S1.
    """
    x = np.asarray(freq, dtype=float).ravel()
    y = np.asarray(signal, dtype=float).ravel()
    if x.size == 0 or y.size == 0 or x.size != y.size:
        return PSAMetrics(
            com=float("nan"),
            peak_max=float("nan"),
            peak_max_interp=float("nan"),
            fwhm=float("nan"),
            peak_value=float("nan"),
            freq_range=(float("nan"), float("nan")),
        )

    order = np.argsort(x)
    x = x[order]
    y = y[order]

    if freq_range is not None:
        lo, hi = min(float(freq_range[0]), float(freq_range[1])), max(
            float(freq_range[0]), float(freq_range[1])
        )
    else:
        lo, hi = float(np.nanmin(x)), float(np.nanmax(x))

    mask = (x >= lo) & (x <= hi) & np.isfinite(x) & np.isfinite(y)
    wx = x[mask]
    yx = y[mask]
    if wx.size == 0:
        return PSAMetrics(
            com=float("nan"),
            peak_max=float("nan"),
            peak_max_interp=float("nan"),
            fwhm=float("nan"),
            peak_value=float("nan"),
            freq_range=(lo, hi),
        )

    ypos = np.clip(yx, 0.0, None)
    denom = float(np.sum(ypos))
    com = float(np.sum(wx * ypos) / denom) if denom > 0.0 else float("nan")

    imax = int(np.argmax(yx))
    peak_max = float(wx[imax])
    peak_value = float(yx[imax])

    peak_max_interp = peak_max
    if 0 < imax < wx.size - 1:
        x0, x1, x2 = wx[imax - 1], wx[imax], wx[imax + 1]
        y0, y1, y2 = yx[imax - 1], yx[imax], yx[imax + 1]
        # Uniform-safe 3-point quadratic vertex fit
        dx1 = x1 - x0
        dx2 = x2 - x1
        if dx1 > 0 and dx2 > 0:
            denom_q = (x0 - x1) * (x0 - x2) * (x1 - x2)
            if denom_q != 0.0:
                a = (x2 * (y1 - y0) + x1 * (y0 - y2) + x0 * (y2 - y1)) / denom_q
                b = (
                    x2 * x2 * (y0 - y1) + x1 * x1 * (y2 - y0) + x0 * x0 * (y1 - y2)
                ) / denom_q
                if a < 0.0:
                    xv = -b / (2.0 * a)
                    if x0 <= xv <= x2:
                        peak_max_interp = float(xv)

    fwhm = float("nan")
    if peak_value > 0.0 and wx.size >= 2:
        half = 0.5 * peak_value
        left = None
        for i in range(imax, 0, -1):
            if yx[i - 1] <= half <= yx[i]:
                dy = yx[i] - yx[i - 1]
                t = (half - yx[i - 1]) / dy if dy != 0.0 else 0.0
                left = float(wx[i - 1] + t * (wx[i] - wx[i - 1]))
                break
        right = None
        for i in range(imax, wx.size - 1):
            if yx[i] >= half >= yx[i + 1]:
                dy = yx[i] - yx[i + 1]
                t = (yx[i] - half) / dy if dy != 0.0 else 0.0
                right = float(wx[i] + t * (wx[i + 1] - wx[i]))
                break
        if left is not None and right is not None:
            fwhm = float(right - left)

    return PSAMetrics(
        com=com,
        peak_max=peak_max,
        peak_max_interp=peak_max_interp,
        fwhm=fwhm,
        peak_value=peak_value,
        freq_range=(lo, hi),
    )


def _normalize_baseline_mode(baseline: str, poly_order: int) -> tuple[str, int | None]:
    mode = str(baseline).strip().lower()
    if mode in ("none", "off", "false", ""):
        return "none", None
    if mode in ("constant", "const", "offset"):
        return "constant", 0
    if mode in ("linear", "lin"):
        return "linear", 1
    if mode in ("quadratic", "quad"):
        return "quadratic", 2
    if mode == "poly":
        order = int(poly_order)
        if order < 0:
            raise ValueError(f"poly_order must be >= 0, got {poly_order}.")
        return "poly", order
    raise ValueError(
        f"Unknown baseline mode {baseline!r}. Expected 'linear', 'constant', "
        "'quadratic', 'poly', or 'none'."
    )


def _resolve_baseline_regions(
    pump: np.ndarray,
    baseline_regions: Sequence[tuple[float, float]] | None,
    edge_fraction: float,
) -> tuple[tuple[float, float], ...]:
    if baseline_regions is not None:
        regs = []
        for r in baseline_regions:
            a, b = float(r[0]), float(r[1])
            regs.append((min(a, b), max(a, b)))
        return tuple(regs)

    frac = float(edge_fraction)
    if not (0.0 < frac < 0.5):
        raise ValueError(f"edge_fraction must be in (0, 0.5), got {edge_fraction}.")
    ps = np.sort(np.asarray(pump, dtype=float))
    n = ps.size
    if n < 4:
        return ((float(ps[0]), float(ps[0])), (float(ps[-1]), float(ps[-1])))
    k = max(2, int(round(frac * n)))
    k = min(k, n // 2)
    return (
        (float(ps[0]), float(ps[k - 1])),
        (float(ps[n - k]), float(ps[-1])),
    )


def _fit_psa_baseline(
    pump: np.ndarray,
    psa_raw_1d: np.ndarray,
    mode: str,
    order: int | None,
    regions: tuple[tuple[float, float], ...],
) -> np.ndarray:
    if mode == "none" or order is None or not regions:
        return np.zeros_like(psa_raw_1d, dtype=float)

    bmask = np.zeros(pump.size, dtype=bool)
    for lo, hi in regions:
        bmask |= (pump >= lo) & (pump <= hi)
    valid = bmask & np.isfinite(pump) & np.isfinite(psa_raw_1d)
    n_valid = int(np.sum(valid))
    if n_valid == 0:
        return np.zeros_like(psa_raw_1d, dtype=float)

    if order == 0 or n_valid < order + 1:
        const_val = float(np.mean(psa_raw_1d[valid]))
        return np.full_like(psa_raw_1d, const_val, dtype=float)

    x_fit = pump[valid]
    y_fit = psa_raw_1d[valid]
    # Shift/scale for numerical conditioning across high wavenumbers
    xc = float(np.mean(x_fit))
    xs = float(np.std(x_fit)) or 1.0
    coeffs = np.polyfit((x_fit - xc) / xs, y_fit, deg=order)
    return np.polyval(coeffs, (pump - xc) / xs)


@dataclass
class PSAResult:
    """Result container for Pump Slice Amplitude (PSA) analysis.

    For a single requested ``t2``, ``psa``, ``psa_raw``, and ``baseline`` are
    1-D arrays of shape ``(Npump,)`` and ``t2`` holds the resolved waiting time.
    For multi-``t2`` extraction (``t2=None`` or a sequence), those arrays have
    shape ``(Npump, Nt2)`` and ``t2`` is ``None``.
    """

    pump: np.ndarray
    psa: np.ndarray
    psa_raw: np.ndarray
    baseline: np.ndarray
    t2: float | None
    delays: np.ndarray
    baseline_mode: str
    baseline_regions: tuple[tuple[float, float], ...]
    probe_range: tuple[float, float] | None
    diag_window: tuple[float, float] | None
    units: dict[str, Any]
    source: str | None = None
    citation_keys: tuple[str, ...] = ("valentine2021_psa",)

    @property
    def is_multi_t2(self) -> bool:
        return self.psa.ndim == 2

    @property
    def citation(self) -> str:
        return _cite(self.citation_keys)

    def _slice_1d(self, t2_index: int = 0, *, use_raw: bool = False) -> np.ndarray:
        arr = self.psa_raw if use_raw else self.psa
        if arr.ndim == 1:
            return np.asarray(arr, dtype=float)
        idx = int(t2_index)
        if idx < -arr.shape[1] or idx >= arr.shape[1]:
            raise IndexError(
                f"t2_index {t2_index} out of range for {arr.shape[1]} delay(s)."
            )
        return np.asarray(arr[:, idx], dtype=float)

    def peak_metrics(
        self,
        freq_range: tuple[float, float] | None = None,
        t2_index: int = 0,
        *,
        use_raw: bool = False,
    ) -> PSAMetrics:
        """Return COM, Peak Maximum, and FWHM for the selected delay slice."""
        y = self._slice_1d(t2_index=t2_index, use_raw=use_raw)
        return compute_peak_metrics(self.pump, y, freq_range=freq_range)

    def transition_dipole_ratio(
        self,
        ftir,
        *,
        t2_index: int = 0,
        shift: float = 0.0,
        ftir_threshold: float = 0.10,
        normalize: bool = True,
        use_raw: bool = False,
        notify_citation: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute relative transition dipole strength ``|mu_01|^2 ~ PSA / FTIR``.

        Evaluates the shifted FTIR spectrum on ``self.pump`` and divides the
        non-negative PSA over the support where ``FTIR >= ftir_threshold * max(FTIR)``.
        Returns ``(pump, ratio, ftir_interp)``.
        """
        _notify_citation(
            ("valentine2021_psa", "grechko2012_tds"),
            method="PSA / FTIR Transition Dipole Strength Ratio",
            emit=notify_citation,
        )
        psa_1d = self._slice_1d(t2_index=t2_index, use_raw=use_raw)
        fx, fy, _ = _coerce_spectrum_xy(ftir)
        fx_s = np.asarray(fx, dtype=float) + float(shift)
        fy_s = np.asarray(fy, dtype=float)
        order = np.argsort(fx_s)
        fx_s = fx_s[order]
        fy_s = fy_s[order]

        ftir_interp = np.interp(self.pump, fx_s, fy_s, left=np.nan, right=np.nan)
        if not np.any(np.isfinite(ftir_interp)):
            return self.pump.copy(), np.full_like(self.pump, np.nan), ftir_interp

        fmax = float(np.nanmax(ftir_interp))
        if not np.isfinite(fmax) or fmax <= 0.0:
            return self.pump.copy(), np.full_like(self.pump, np.nan), ftir_interp

        thr = float(ftir_threshold) * fmax
        mask = np.isfinite(ftir_interp) & np.isfinite(psa_1d) & (ftir_interp >= thr) & (ftir_interp > 0.0)
        ratio = np.full_like(self.pump, np.nan, dtype=float)
        ratio[mask] = np.clip(psa_1d[mask], 0.0, None) / ftir_interp[mask]

        if normalize and np.any(np.isfinite(ratio)):
            rmax = float(np.nanmax(ratio))
            if np.isfinite(rmax) and rmax > 0.0:
                ratio = ratio / rmax
        return self.pump.copy(), ratio, ftir_interp

    def to_spectrum(
        self,
        t2_index: int = 0,
        *,
        use_raw: bool = False,
        label: str | None = None,
    ):
        """Convert a single delay slice into a :class:`pymorgan.steadyState.Spectrum`."""
        from ..steadyState.dataset import Spectrum, SpectrumKind

        y = self._slice_1d(t2_index=t2_index, use_raw=use_raw)
        t2_val = float(self.delays[0] if self.psa.ndim == 1 else self.delays[int(t2_index)])
        t_unit = self.units.get("unitsT", "ps") if isinstance(self.units, dict) else "ps"
        x_unit = self.units.get("unitsL", "cm-1") if isinstance(self.units, dict) else "cm-1"
        raw_tag = " raw" if use_raw else ""
        return Spectrum(
            x=self.pump.copy(),
            y=y.copy(),
            kind=SpectrumKind.ABSORPTION,
            x_units=x_unit,
            label=label or f"PSA{raw_tag} (t2 = {t2_val:g} {t_unit})",
            source=self.source,
        )

    def to_1d_dataset(self, *, use_raw: bool = False) -> SliceDataset1D:
        """Convert single- or multi-``t2`` PSA into a :class:`SliceDataset1D`.

        The returned dataset supports :meth:`Dataset1D.to_pdat` for direct
        export into PyRATE-TA.
        """
        arr = self.psa_raw if use_raw else self.psa
        z_mat = arr[np.newaxis, :] if arr.ndim == 1 else arr.T.copy()
        units_copy = dict(self.units) if isinstance(self.units, dict) else {}
        units_copy["slice_method"] = "PSA"
        units_copy["citation"] = self.citation
        return SliceDataset1D(
            delays=np.asarray(self.delays, dtype=float).copy(),
            probe=np.asarray(self.pump, dtype=float).copy(),
            Z_matrix=z_mat,
            units=units_copy,
            source=f"{self.source or '2D'} [PSA]",
        )

    def save_csv(
        self,
        path: str | Path,
        *,
        include_citation: bool = True,
        delimiter: str = ",",
    ) -> Path:
        """Export PSA data to CSV with metadata headers and optional citation."""
        out = Path(path)
        t_unit = self.units.get("unitsT", "ps") if isinstance(self.units, dict) else "ps"
        x_unit = self.units.get("unitsL", "cm-1") if isinstance(self.units, dict) else "cm-1"

        lines = [
            "# PyMORGAN Pump Slice Amplitude (PSA) Export",
            f"# Source: {self.source or 'unknown'}",
            f"# Pump unit: {x_unit}",
            f"# Delay unit: {t_unit}",
            f"# Probe range: {self.probe_range if self.probe_range is not None else 'full'}",
            f"# Diagonal window: {self.diag_window if self.diag_window is not None else 'none'}",
            f"# Baseline mode: {self.baseline_mode}",
            f"# Baseline regions: {list(self.baseline_regions)}",
        ]
        if include_citation:
            for cline in self.citation.splitlines():
                lines.append(f"# Citation: {cline}")

        if not self.is_multi_t2:
            lines.append(f"# t2: {float(self.delays[0]):.6g} {t_unit}")
            lines.append(delimiter.join(["pump", "psa", "psa_raw", "baseline"]))
            for i in range(self.pump.size):
                lines.append(
                    delimiter.join(
                        [
                            f"{self.pump[i]:.8g}",
                            f"{self.psa[i]:.8g}",
                            f"{self.psa_raw[i]:.8g}",
                            f"{self.baseline[i]:.8g}",
                        ]
                    )
                )
        else:
            delay_cols = [f"psa_t2_{float(t):.6g}{t_unit}" for t in self.delays]
            lines.append(delimiter.join(["pump"] + delay_cols))
            for i in range(self.pump.size):
                row = [f"{self.pump[i]:.8g}"] + [
                    f"{self.psa[i, j]:.8g}" for j in range(self.delays.size)
                ]
                lines.append(delimiter.join(row))

        out.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return out

    def plot(self, **kwargs):
        """Plot this PSA result via :func:`pymorgan.twoD.plot.plot_psa`."""
        from .plot import plot_psa

        return plot_psa(self, **kwargs)


def pump_slice_amplitude(
    data,
    t2: float | Sequence[float] | np.ndarray | None = None,
    *,
    probe_range: tuple[float, float] | None = None,
    diag_window: tuple[float, float] | float | None = None,
    baseline: str = "linear",
    baseline_regions: Sequence[tuple[float, float]] | None = None,
    edge_fraction: float = 0.10,
    poly_order: int = 1,
    clip_negative: bool = False,
    normalize: bool = False,
    detector: int = 0,
    notify_citation: bool = True,
) -> PSAResult:
    """Compute Pump Slice Amplitude (PSA) spectra from a 2-D dataset.

    For each pump frequency ``w1`` at waiting time ``t2``::

        PSA_raw(w1; t2) = max_{w3 in Omega_3(w1)} S(w1, w3; t2)
                        - min_{w3 in Omega_3(w1)} S(w1, w3; t2)

    as defined by Valentine, Al-Mualem, & Baiz (*J. Phys. Chem. A* **2021**,
    *125*(29), 6498–6504; DOI: ``10.1021/acs.jpca.1c04558``). Because PSA takes
    ``max - min``, it is strictly invariant to GSB/ESA sign conventions.

    Parameters
    ----------
    data : Dataset2D
        2-D spectroscopy dataset with ``pump``, ``probe``, ``delays``, and ``Z``.
    t2 : float, sequence of float, or None, default None
        Single population delay (returns 1-D arrays), sequence of delays, or
        ``None`` to compute across all delays in ``data.delays`` (2-D arrays
        of shape ``(Npump, Nt2)``).
    probe_range : (float, float), optional
        Fixed probe (``w3``) window applied to all pump slices.
    diag_window : float or (below, above), optional
        Diagonal-tracking probe band ``[w1 - below, w1 + above]`` (or symmetric
        ``[w1 - d, w1 + d]`` for a scalar ``d``), intersected with
        ``probe_range`` if both are provided.
    baseline : {"linear", "constant", "quadratic", "poly", "none"}, default "linear"
        Baseline subtraction model fitted to ``baseline_regions`` (or outer
        ``edge_fraction`` edges when ``baseline_regions`` is ``None``).
    baseline_regions : sequence of (lo, hi), optional
        Explicit pump intervals used to fit the baseline.
    edge_fraction : float, default 0.10
        Fraction of the pump axis at each end used for baseline fitting when
        ``baseline_regions`` is ``None``.
    poly_order : int, default 1
        Polynomial degree used when ``baseline="poly"``.
    clip_negative : bool, default False
        If ``True``, clip negative baseline-subtracted values to zero.
    normalize : bool, default False
        If ``True``, normalize each delay's PSA spectrum to unit peak height.
    detector : int, default 0
        Detector index for 4-D datasets.
    notify_citation : bool, default True
        Emit a once-per-session citation reminder for Valentine et al. (2021).
    """
    _notify_citation(
        ("valentine2021_psa",),
        method="Pump Slice Amplitude (PSA)",
        emit=notify_citation,
    )

    pump = np.asarray(data.pump, dtype=float)
    probe = np.asarray(data.probe, dtype=float)
    if probe.ndim > 1:
        d = int(np.clip(detector, 0, probe.shape[1] - 1))
        probe = probe[:, d]

    Z_all = np.asarray(data.Z, dtype=float)
    if Z_all.ndim == 4:
        d = int(np.clip(detector, 0, Z_all.shape[3] - 1))
        Z_cube = Z_all[:, :, :, d]
    elif Z_all.ndim == 3:
        Z_cube = Z_all
    else:
        raise ValueError(f"Expected 3-D or 4-D data.Z for PSA, got shape {Z_all.shape}.")

    all_delays = np.asarray(data.delays, dtype=float)
    if t2 is None:
        single_t2 = False
        delay_indices = list(range(all_delays.size))
    elif np.isscalar(t2):
        single_t2 = True
        delay_indices = [int(data.map_index(float(t2)))]
    else:
        single_t2 = False
        delay_indices = [int(data.map_index(float(tv))) for tv in t2]
        if not delay_indices:
            raise ValueError("t2 sequence must not be empty.")

    resolved_delays = all_delays[delay_indices]

    norm_probe_range: tuple[float, float] | None = None
    base_mask = np.ones(probe.size, dtype=bool)
    if probe_range is not None:
        p0, p1 = float(probe_range[0]), float(probe_range[1])
        norm_probe_range = (min(p0, p1), max(p0, p1))
        base_mask &= (probe >= norm_probe_range[0]) & (probe <= norm_probe_range[1])

    norm_diag_win: tuple[float, float] | None = None
    if diag_window is not None:
        if np.isscalar(diag_window):
            dv = float(diag_window)
            if dv < 0:
                raise ValueError(f"diag_window must be non-negative, got {diag_window}.")
            norm_diag_win = (dv, dv)
        else:
            below, above = float(diag_window[0]), float(diag_window[1])
            if below < 0 or above < 0:
                raise ValueError(
                    f"diag_window bounds must be non-negative, got {diag_window}."
                )
            norm_diag_win = (below, above)

    b_mode, b_order = _normalize_baseline_mode(baseline, poly_order)
    b_regions = (
        _resolve_baseline_regions(pump, baseline_regions, edge_fraction)
        if b_mode != "none"
        else ()
    )

    n_pump = pump.size
    n_t = len(delay_indices)
    psa_raw_mat = np.full((n_pump, n_t), np.nan, dtype=float)
    base_mat = np.zeros((n_pump, n_t), dtype=float)
    psa_mat = np.full((n_pump, n_t), np.nan, dtype=float)

    for j, d_idx in enumerate(delay_indices):
        S = Z_cube[:, :, d_idx]
        if norm_diag_win is None:
            if np.any(base_mask):
                sub = S[:, base_mask]
                with np.errstate(all="ignore"):
                    row_max = np.nanmax(sub, axis=1)
                    row_min = np.nanmin(sub, axis=1)
                psa_raw_1d = row_max - row_min
                psa_raw_1d[~np.isfinite(psa_raw_1d)] = np.nan
            else:
                psa_raw_1d = np.full(n_pump, np.nan, dtype=float)
        else:
            below, above = norm_diag_win
            psa_raw_1d = np.full(n_pump, np.nan, dtype=float)
            for i in range(n_pump):
                w1 = pump[i]
                rmask = base_mask & (probe >= w1 - below) & (probe <= w1 + above)
                if np.any(rmask):
                    sl = S[i, rmask]
                    finite = sl[np.isfinite(sl)]
                    if finite.size > 0:
                        psa_raw_1d[i] = float(np.max(finite) - np.min(finite))

        base_1d = _fit_psa_baseline(pump, psa_raw_1d, b_mode, b_order, b_regions)
        psa_1d = psa_raw_1d - base_1d
        if clip_negative:
            psa_1d = np.where(np.isfinite(psa_1d), np.clip(psa_1d, 0.0, None), np.nan)
        if normalize and np.any(np.isfinite(psa_1d)):
            pmax = float(np.nanmax(psa_1d))
            if np.isfinite(pmax) and pmax > 0.0:
                psa_1d = psa_1d / pmax

        psa_raw_mat[:, j] = psa_raw_1d
        base_mat[:, j] = base_1d
        psa_mat[:, j] = psa_1d

    units_dict = dict(data.units) if isinstance(getattr(data, "units", None), dict) else {}
    src = getattr(data, "source", None)
    if single_t2:
        return PSAResult(
            pump=pump.copy(),
            psa=psa_mat[:, 0],
            psa_raw=psa_raw_mat[:, 0],
            baseline=base_mat[:, 0],
            t2=float(resolved_delays[0]),
            delays=resolved_delays.copy(),
            baseline_mode=b_mode,
            baseline_regions=b_regions,
            probe_range=norm_probe_range,
            diag_window=norm_diag_win,
            units=units_dict,
            source=str(src) if src is not None else None,
        )
    return PSAResult(
        pump=pump.copy(),
        psa=psa_mat,
        psa_raw=psa_raw_mat,
        baseline=base_mat,
        t2=None,
        delays=resolved_delays.copy(),
        baseline_mode=b_mode,
        baseline_regions=b_regions,
        probe_range=norm_probe_range,
        diag_window=norm_diag_win,
        units=units_dict,
        source=str(src) if src is not None else None,
    )
