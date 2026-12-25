"""Plotting stage of the 2-D pipeline.

The main view, :func:`plot_map`, renders a single population-time (t2) map as a
pump-vs-probe contour. It is :class:`~pymorgan.twoD.Dataset2D`-aware and builds
*from a given axis*: a colorbar and an optional steady-state / pump-probe top
panel are appended to the supplied (or freshly created) axis with a divider, so
the whole composite slots into a larger layout. A diagonal (omega_1 = omega_3)
line is drawn only where the pump and probe axes actually overlap.
"""

from __future__ import annotations

from collections import namedtuple

import matplotlib.pyplot as plt
import matplotlib.ticker as tkr
import numpy as np
from mpl_toolkits.axes_grid1 import make_axes_locatable

from pymorgan import helpers as hlp

# Handles to the (main, top, colorbar) axes, so callers can compose further.
Map2DAxes = namedtuple("Map2DAxes", ["ax", "top", "cbar"])

# fmt2Dlabel only understands these delimiters; fall back to "()" otherwise.
_FREQ_DELIMS = ("()", "[]", "/")


def _display_axes_meta(data, units, freq_unit, settings):
    """Return ``(convert, unconvert, unit_ltx, native, target, factor)`` for 2-D axes."""
    raw_native = _freq_unit_token(data, units)
    native = "cm-1" if raw_native in ("cm-1", "cm^{-1}", "cm^-1") else raw_native
    if native not in hlp.SPECTRAL_UNITS:
        native = "cm-1"
    target = freq_unit if freq_unit is not None else getattr(settings, "twoD_freq_unit", native)
    target = target.value if hasattr(target, "value") else str(target)
    if target in (None, "", "native"):
        target = native

    span = np.concatenate([np.asarray(data.pump, dtype=float), np.asarray(data.probe, dtype=float)])
    _, factor, unit_ltx = hlp.to_display_axis(span, native, target)

    def convert(values):
        if values is None:
            return None
        arr = hlp.convert_spectral(np.asarray(values, dtype=float), native, target) / factor
        return arr

    def unconvert(values):
        if values is None:
            return None
        arr = np.asarray(values, dtype=float) * factor
        return hlp.convert_spectral(arr, target, native)

    return convert, unconvert, unit_ltx, native, target, factor


def _display_axes(data, units, freq_unit, settings):
    """Conversion of the spectral axes into the display unit.

    Returns ``(convert, unit_ltx)`` where ``convert`` maps native pump/probe
    values (and anything sharing those axes: limits, overlay points, top
    spectra) into the display unit, applying the 1e3 rescaling of
    :func:`helpers.to_display_axis` when the axis is large enough to need it.
    """
    convert, _, unit_ltx, _, _, _ = _display_axes_meta(data, units, freq_unit, settings)
    return convert, unit_ltx


def display_converter(data, freq_unit=None, settings=None):
    """Callable mapping native pump/probe values onto the displayed axes.

    The GUI keeps its limits in the dataset's own units; use this to place them
    on axes drawn by :func:`plot_map` / :func:`plot_surface` in another unit.
    """
    from ..settings import get_settings

    s = settings or get_settings()
    convert, _ = _display_axes(data, getattr(data, "units", None), freq_unit, s)
    return convert


def native_converter(data, freq_unit=None, settings=None):
    """Callable mapping displayed 2-D axis coordinates back to native ``cm-1``."""
    from ..settings import get_settings

    s = settings or get_settings()
    _, unconvert, _, _, _, _ = _display_axes_meta(
        data, getattr(data, "units", None), freq_unit, s
    )
    return unconvert


def should_invert_2d_axes(data, freq_unit=None, settings=None) -> bool:
    """Return True when displayed 2-D axes should run from high to low value.

    For electronic 2-D spectra (``data.is_electronic``) displayed in energy-like
    units (``10^3 cm-1``, ``eV``, ``THz``, ``in-1``), wavenumbers/energies
    decrease left-to-right and bottom-to-top so wavelength (``nm``) increases.
    """
    from ..settings import get_settings

    s = settings or get_settings()
    _, _, _, _, target, _ = _display_axes_meta(
        data, getattr(data, "units", None), freq_unit, s
    )
    return bool(getattr(data, "is_electronic", False)) and target != "nm"


def ordered_display_limits(
    lim_native,
    data,
    freq_unit=None,
    settings=None,
    *,
    invert_axes: bool | None = None,
) -> tuple[float, float]:
    """Convert native ``(min, max)`` limits to ordered display ``(lo_or_hi, hi_or_lo)``."""
    from ..settings import get_settings

    s = settings or get_settings()
    conv, _, _, _, _, _ = _display_axes_meta(
        data, getattr(data, "units", None), freq_unit, s
    )
    d = np.asarray(conv(lim_native), dtype=float).ravel()
    lo, hi = float(min(d[0], d[1])), float(max(d[0], d[1]))
    inv = (
        should_invert_2d_axes(data, freq_unit, s)
        if invert_axes is None
        else bool(invert_axes)
    )
    return (hi, lo) if inv else (lo, hi)


def _freq_unit_token(data, units, default: str = "cm-1") -> str:
    """Spectral unit for the axis labels.

    ``Dataset2D.units`` is normally the unit dictionary built by the loaders,
    but a dataset may also be constructed with a bare string (``units="mOD"``),
    in which case the spectral unit comes from ``freq_units``.
    """
    if isinstance(units, dict):
        return units.get("unitsL", default)
    return str(getattr(data, "freq_units", None) or default)


def _spectrum_xy(spectrum):
    """Coerce a steady-state/PP overlay into ``(x, y, label)``.

    Accepts a ``pymorgan.Spectrum`` (uses ``.x``/``.y``/``.label``), a mapping
    with ``"X"``/``"Y"`` keys (as produced by ``Spectrum.as_overlay_dict`` /
    ``Dataset1D`` cuts), or an ``(x, y)`` pair.
    """
    if spectrum is None:
        return None, None, None
    if hasattr(spectrum, "x") and hasattr(spectrum, "y"):
        return np.asarray(spectrum.x), np.asarray(spectrum.y), getattr(spectrum, "label", None)
    if isinstance(spectrum, dict):
        return np.asarray(spectrum["X"]), np.asarray(spectrum["Y"]), spectrum.get("label")
    x, y = spectrum
    return np.asarray(x), np.asarray(y), None


def _is_multi_top_spectrum(top_spectrum) -> bool:
    """Return True when ``top_spectrum`` is a collection of overlays (not an ``(x, y)`` pair)."""
    if isinstance(top_spectrum, list):
        return True
    if isinstance(top_spectrum, tuple) and len(top_spectrum) > 0:
        first = top_spectrum[0]
        if isinstance(first, (str, dict)) or (hasattr(first, "x") and hasattr(first, "y")):
            return True
    return False


def _resolve_top_spectrum_item(item, data, t2, detector, psa_kwargs, default_label=None):
    """Resolve one top-spectrum item (including ``'psa'``) into ``(x, y, style_dict)``."""
    if isinstance(item, str) and item.strip().lower() == "psa":
        from .analyse import pump_slice_amplitude

        kw = dict(psa_kwargs or {})
        kw.setdefault("detector", detector)
        res = pump_slice_amplitude(data, t2=t2, **kw)
        return (
            res.pump,
            res.psa,
            {
                "label": default_label or "PSA",
                "ylabel_lbl": "PSA",
                "color": "k",
                "linewidth": 2.0,
                "linestyle": "-",
                "style": "line",
            },
        )
    sx, sy, slabel = _spectrum_xy(item)
    meta = dict(item) if isinstance(item, dict) else {}
    meta.setdefault("label", default_label or slabel)
    return sx, sy, meta


def plot_map(
    data,
    t2,
    ax=None,
    *,
    settings=None,
    label_style: str | None = None,
    freq_label: str | None = None,
    cmap_ID=None,
    ShowLines=True,
    Nskip=2,
    diagonal=True,
    t2_label=True,
    aspect="equal",
    show_xlabel=True,
    show_ylabel=True,
    show_colorbar=True,
    show_colorbar_label=True,
    top_spectrum=None,
    top_label=None,
    top_height=1.2,
    psa_kwargs=None,
    white_levels=None,
    vmin: float | None = None,
    vmax: float | None = None,
    text_white_bg=True,
    cut_plot=False,
    pump_lim=None,
    probe_lim=None,
    cls_points=None,
    ivcls_points=None,
    nls_points=None,
    Nlevels=None,
    quick=None,
    freq_unit=None,
    detector: int = 0,
    filled: bool = True,
    secondary_axis: bool | None = None,
    invert_axes: bool | None = None,
    invert_pump: bool | None = None,
    invert_probe: bool | None = None,
):
    """Plot the 2-D map nearest population time ``t2``.

    Draws one pump-probe correlation map as a filled contour plot with a
    symmetric, zero-centred colour scale. The pump axis runs along X by default
    and along Y when ``Settings.pump_axis`` is ``"Vertical"``; both spectral
    axes are shown in ``freq_unit`` (default ``Settings.twoD_freq_unit``), and
    limits and overlays given in the dataset's own units are converted with
    them.

    The colorbar and the optional top spectrum are appended to ``ax`` with
    :func:`~mpl_toolkits.axes_grid1.make_axes_locatable`, so the call composes
    into a ``GridSpec`` layout (see ``examples/composite_2D.py``).

    Parameters
    ----------
    data : Dataset2D
        Dataset to plot; supplied automatically via ``Dataset2D.plot_map``.
    t2 : float
        Requested population time. Snapped to the nearest measured t2, so an
        approximate value is fine; use :meth:`Dataset2D.map_index` to find out
        which map was chosen.
    ax : matplotlib.axes.Axes, optional
        Axis to draw into; ``None`` creates a 6x6-inch figure.
    settings : Settings, optional
        Settings object to resolve defaults from; defaults to the active one.
    label_style : {"()", "[]", "/", ""}, optional
        Delimiter convention for the axis labels.
    freq_label : str, optional
        Naming convention for the spectral axes (e.g. omega_1 / omega_3 vs
        pump / probe). Defaults to ``Settings.freq_label``.
    cmap_ID : str, optional
        Colourmap specification (e.g. ``"DkRd/Wh/DkBu"``, ``"vik"``, ``"berlin"``). Defaults to
        ``Settings.cmap``.
    ShowLines : bool, default True
        Overlay black contour lines on the filled map.
    Nskip : int, default 2
        Keep every ``Nskip``-th contour line, counting outwards from zero.
    Nlevels : int, optional
        Number of contour levels (rounded up to an even number). Default 30.
        Pass the same value when building a shared colorbar so the bar is
        discretised like the panels.
    diagonal : bool, default True
        Draw the ``omega_1 = omega_3`` diagonal.
    t2_label : bool, default True
        Print the population time in the upper-left corner, formatted according
        to ``Settings.t2_label_style``.
    aspect : str or float, default "equal"
        Axis aspect ratio. ``"equal"`` keeps the diagonal at 45 degrees, which
        is what makes lineshape tilt readable; pass ``None`` to let the panel
        fill its cell instead.
    show_xlabel, show_ylabel : bool, default True
        Draw the X / Y axis labels. Set ``False`` on inner panels of a row or
        column that share an axis.
    show_colorbar : bool, default True
        Append the divider colorbar. Set ``False`` when several panels share one
        externally drawn colorbar.
    show_colorbar_label : bool, default True
        Draw the unit label on the colorbar.
    top_spectrum : Spectrum or dict, optional
        Steady-state (e.g. FTIR) spectrum drawn in a panel above the map,
        sharing the X axis. Accepts a :class:`~pymorgan.steadyState.Spectrum` or
        ``{"X": ..., "Y": ..., "label": ...}``.
    top_label : str, optional
        Legend label for ``top_spectrum``; falls back to the spectrum's own.
    top_height : float, default 1.2
        Height of the top panel, in inches.
    white_levels : float, optional
        Number of central levels forced to white; those levels are also excluded
        from the black contour lines. Defaults to ``Settings.white_levels``.
    vmin, vmax : float, optional
        Explicit colour-scale limits. Given together they override the
        per-map symmetric autoscale — this is how a t2 series is put on one
        common scale so panel-to-panel intensity changes are real.
    text_white_bg : bool, default True
        Draw the t2 label on an opaque rounded box rather than directly on the
        map.
    cut_plot : bool, default False
        Crop the data to ``pump_lim`` / ``probe_lim`` before plotting (rather
        than only setting the view limits), so the colour autoscale and the
        contour levels are computed from the cropped region.
    pump_lim, probe_lim : tuple of float, optional
        ``(min, max)`` limits in the dataset's own spectral unit.
    cls_points, ivcls_points, nls_points : optional
        Centre-line-slope, inverse-CLS and nodal-line-slope point sets to
        overlay, as returned by :meth:`Dataset2D.center_line_slope`,
        :meth:`Dataset2D.doCLS` and :meth:`Dataset2D.nodal_line_slope`. Colours
        and draw style follow the ``cls_*`` / ``overlay_*`` settings.
    filled : bool, default True
        Draw the filled ``contourf`` background. ``False`` gives a line-only map.
    quick : bool, optional
        Draw a single rasterised ``pcolormesh`` and skip the contour-line
        overlay. Defaults to ``Settings.quick_plots``.
    freq_unit : str, optional
        Spectral unit for display. Defaults to ``Settings.twoD_freq_unit``.

    Returns
    -------
    Map2DAxes
        Namedtuple ``(ax, top, cbar)`` holding the main axis, the top-spectrum
        axis and the colorbar axis. ``top`` and ``cbar`` are ``None`` when not
        drawn.

    Examples
    --------
    >>> out = data.plot_map(0.5, ShowLines=True)
    >>> out.ax.set_title("t2 = 0.5 ps")

    A t2 series on one common colour scale, with the colorbar drawn separately:

    >>> vmax = float(np.nanmax(np.abs(data.Z)))
    >>> for ax, t2 in zip(axes, [0.2, 1, 5, 20]):
    ...     data.plot_map(t2, ax=ax, vmin=-vmax, vmax=vmax, show_colorbar=False)
    """
    s, lstyle, flabel, units = data._resolve(settings, label_style, freq_label)
    if cmap_ID is None:
        cmap_ID = s.cmap
    if white_levels is None:
        white_levels = s.white_levels

    idx = data.map_index(t2)
    pump = np.asarray(data.pump, dtype=float)
    probe = np.asarray(data.probe, dtype=float)
    if probe.ndim > 1:
        d = int(np.clip(detector, 0, probe.shape[1] - 1))
        probe = probe[:, d]

    Z_all = np.asarray(data.Z, dtype=float)
    if Z_all.ndim == 4:
        d = int(np.clip(detector, 0, Z_all.shape[3] - 1))
        Zmap = Z_all[:, :, idx, d]
    else:
        Zmap = Z_all[:, :, idx]

    # Everything below works in display units; the cropping just above uses the
    # native axes, so convert once the crop has been applied.
    to_display, _to_native, freq_unit_ltx, native_u, target_u, disp_factor = (
        _display_axes_meta(data, units, freq_unit, s)
    )
    use_sec = (
        bool(secondary_axis)
        if secondary_axis is not None
        else bool(getattr(data, "is_electronic", False) or getattr(s, "secondary_axis", False))
    )
    comp_u = hlp.complementary_unit(target_u) if use_sec else target_u
    has_sec = bool(use_sec and comp_u != target_u)
    default_inv = (
        should_invert_2d_axes(data, freq_unit, s)
        if invert_axes is None
        else bool(invert_axes)
    )
    inv_pump = default_inv if invert_pump is None else bool(invert_pump)
    inv_probe = default_inv if invert_probe is None else bool(invert_probe)

    if cut_plot and pump_lim is not None and probe_lim is not None:
        p_min_v, p_max_v = min(pump_lim), max(pump_lim)
        pr_min_v, pr_max_v = min(probe_lim), max(probe_lim)

        pump_indices = np.nonzero((pump >= p_min_v) & (pump <= p_max_v))[0]
        probe_indices = np.nonzero((probe >= pr_min_v) & (probe <= pr_max_v))[0]

        if len(pump_indices) >= 2 and len(probe_indices) >= 2:
            pump = pump[pump_indices]
            probe = probe[probe_indices]
            Zmap = Zmap[np.ix_(pump_indices, probe_indices)]

    if ax is None:
        _, ax = plt.subplots(figsize=(6.8, 6.2) if has_sec else (6, 6))
    if aspect:
        ax.set_aspect(aspect)

    # Build the colorbar and top panel from this axis so it composes into layouts.
    divider = make_axes_locatable(ax)
    ax_top = None
    cax = None
    if top_spectrum is not None:
        ax_top = divider.append_axes("top", top_height, pad=0.2, sharex=ax)
        ax_top.xaxis.set_tick_params(labelbottom=False)
    if show_colorbar:
        cax = divider.append_axes("right", 0.15, pad=1.08 if has_sec else 0.1)

    if vmin is not None and vmax is not None:
        Zmin = vmin
        Zmax = vmax
    else:
        Zmax = np.nanmax(np.abs(Zmap))
        if not np.isfinite(Zmax) or Zmax == 0:
            Zmax = 1.0  # degenerate (flat/empty) map: avoid non-increasing contour levels
        Zmin = -Zmax

    # Check if pump axis is vertical
    pump_axis_val = s.pump_axis
    if hasattr(pump_axis_val, "value"):
        pump_axis_val = pump_axis_val.value
    is_vertical = pump_axis_val == "Vertical"

    # Convert the axes (and everything plotted against them) for display.
    pump = to_display(pump)
    probe = to_display(probe)
    pump_lim = None if pump_lim is None else to_display(pump_lim)
    probe_lim = None if probe_lim is None else to_display(probe_lim)

    def _order_pair(vals_d, inv: bool):
        lo_v = float(np.nanmin(vals_d))
        hi_v = float(np.nanmax(vals_d))
        if lo_v == hi_v:
            lo_v, hi_v = lo_v - 0.5, hi_v + 0.5
        return (hi_v, lo_v) if inv else (lo_v, hi_v)

    pu_lim_ordered = _order_pair(pump if pump_lim is None else pump_lim, inv_pump)
    pr_lim_ordered = _order_pair(probe if probe_lim is None else probe_lim, inv_probe)

    flabel_delim = lstyle if lstyle in _FREQ_DELIMS else "()"
    pumpAll, probeAll = hlp.fmt2Dlabel(flabel_delim, flabel, freq_unit_ltx)

    if is_vertical:
        X = probe
        Y = pump
        Z_contour = Zmap
        xlabel_str = probeAll
        ylabel_str = pumpAll
        default_xlim = pr_lim_ordered
        default_ylim = pu_lim_ordered
    else:
        X = pump
        Y = probe
        Z_contour = Zmap.T
        xlabel_str = pumpAll
        ylabel_str = probeAll
        default_xlim = pu_lim_ordered
        default_ylim = pr_lim_ordered

    NctrF = Nlevels if Nlevels is not None else getattr(s, "n_contours", 40)
    if NctrF % 2 != 0:
        NctrF += 1
    NctrL = Nlevels if Nlevels is not None else getattr(s, "n_contours", 40)

    if NctrL % 2 != 0:
        NctrL += 1

    nw = int(white_levels) if white_levels else 2
    cm_obj, _ = hlp.CalcCMAP(cmap_ID, NctrF, Nwhite=nw)
    if white_levels:
        cm_obj = hlp.zero_center_cmap(cm_obj, NctrF, int(white_levels))

    ctrLvl_F = np.linspace(Zmin, Zmax, NctrF)
    ctrLvl_L = np.linspace(Zmin, Zmax, NctrL)

    # Exclude white levels from black contour lines
    is_scientific = str(cmap_ID).lower() in (
        "vik",
        "cmc.vik",
        "berlin",
        "cmc.berlin",
        "vik_r",
        "cmc.vik_r",
        "berlin_r",
        "cmc.berlin_r",
    )
    if white_levels and not is_scientific:
        k = int(white_levels)
        if k > 0:
            mid = NctrL // 2
            lo = max(0, mid - k // 2)
            hi = min(NctrL, lo + k)
            mask = np.ones(len(ctrLvl_L), dtype=bool)
            mask[lo:hi] = False
            ctrLvl_L = ctrLvl_L[mask]

    if Nskip > 1:
        lp = ctrLvl_L[ctrLvl_L >= 0]
        ln = ctrLvl_L[ctrLvl_L <= 0]
        # In case mask removal emptied one side, protect slicing
        if len(ln) > 0 and len(lp) > 0:
            ctrLvl_L = np.append(np.flipud(np.flipud(ln)[::Nskip]), lp[::Nskip])

    quick = bool(s.quick_plots if quick is None else quick)
    Z_contour_plot = (
        np.clip(Z_contour, Zmin, Zmax)
        if (vmin is not None and vmax is not None)
        else Z_contour
    )
    if quick:
        # Fast path: a single image, no contour-line overlay (Settings.quick_plots).
        Ctr = ax.pcolormesh(
            X,
            Y,
            Z_contour_plot,
            vmin=Zmin,
            vmax=Zmax,
            cmap=cm_obj,
            shading="nearest",
            rasterized=True,
        )
    elif filled:
        Ctr = ax.contourf(
            X, Y, Z_contour_plot, vmin=Zmin, vmax=Zmax, levels=ctrLvl_F, cmap=cm_obj, extend="neither"
        )
        if ShowLines:
            ax.contour(
                X,
                Y,
                Z_contour_plot,
                vmin=Zmin,
                vmax=Zmax,
                levels=ctrLvl_L,
                locator=tkr.LinearLocator(),
                linewidths=0.5,
                colors="k",
            )
    else:
        Ctr = ax.contour(
            X,
            Y,
            Z_contour_plot,
            vmin=Zmin,
            vmax=Zmax,
            levels=ctrLvl_L,
            locator=tkr.LinearLocator(),
            linewidths=0.75,
            cmap=cm_obj if not ShowLines else None,
            colors="k" if ShowLines else None,
            extend="neither",
        )

    # Diagonal only where the pump and probe ranges overlap.
    if diagonal:
        lo = max(float(np.min(pump)), float(np.min(probe)))
        hi = min(float(np.max(pump)), float(np.max(probe)))
        if lo < hi:
            ax.plot([lo, hi], [lo, hi], "k", linewidth=1)

    if show_colorbar and cax is not None:
        cbar = ax.figure.colorbar(Ctr, cax=cax, ticks=tkr.AutoLocator())
        if show_colorbar_label:
            zstyle = lstyle if lstyle in _FREQ_DELIMS else "()"
            cbar.set_label(
                hlp.fmtZlabel(zstyle, units["unitsZ_lbl"], units["unitsZ_ltx"], twoLines=False)
            )
        cbar.ax.tick_params(axis="y", direction="out")

    if t2_label:
        if text_white_bg:
            props = dict(
                boxstyle="round", edgecolor="0.5", facecolor="w", alpha=0.85, linewidth=0.5
            )
        else:
            props = dict(boxstyle="round", edgecolor="none", facecolor="none", alpha=0.0)
        t2_style = getattr(s, "t2_label_style", None)
        t2_style_val = t2_style.value if hasattr(t2_style, "value") else (t2_style or "t2=")
        only_numbers = t2_style_val == "plain"
        ax.text(
            0.05,
            0.95,
            hlp.print2Ddelay(data.delays[idx], onlyNumbers=only_numbers),
            transform=ax.transAxes,
            fontsize=16,
            verticalalignment="top",
            bbox=props,
        )

    if show_xlabel:
        ax.set_xlabel(xlabel_str)
    if show_ylabel:
        ax.set_ylabel(ylabel_str)
    ax.set_xlim(default_xlim[0], default_xlim[1])
    ax.set_ylim(default_ylim[0], default_ylim[1])

    # Draw CLS, IvCLS, NLS overlays if provided. Their coordinates and fitted
    # centre lines are in the dataset's own units, so both are converted for
    # display -- the fit itself cannot simply be rescaled, because nm/eV/THz are
    # not linear in wavenumber.
    def _overlay(points, is_inverse):
        if points is None:
            return None
        fit = points[2] if len(points) == 3 else None
        xs = np.asarray(points[0], dtype=float)
        ys = np.asarray(points[1], dtype=float)
        line = None
        if fit is not None and xs.size and ys.size:
            m, c = fit
            if is_inverse:  # probe is the independent variable
                y_line = np.linspace(np.min(ys), np.max(ys), 100)
                x_line = m * y_line + c
            else:
                x_line = np.linspace(np.min(xs), np.max(xs), 100)
                y_line = m * x_line + c
            line = (to_display(x_line), to_display(y_line))
        return to_display(xs), to_display(ys), line

    for points, is_inverse, colour in (
        (cls_points, False, s.cls_color),
        (ivcls_points, True, s.ivcls_color),
        (nls_points, False, s.nls_color),
    ):
        overlay = _overlay(points, is_inverse)
        if overlay is None:
            continue
        xs, ys, line = overlay
        _draw_overlay_helper(
            ax,
            xs,
            ys,
            None,
            colour,
            s.overlay_draw_style,
            s.overlay_linewidth,
            is_vertical=is_vertical,
            is_inverse=is_inverse,
            line=line,
        )

    if ax_top is not None:
        items = (
            list(top_spectrum)
            if _is_multi_top_spectrum(top_spectrum)
            else [top_spectrum]
        )
        has_legend = False
        first_meta: dict = {}
        multi = len(items) > 1
        for idx_item, item in enumerate(items):
            item_lbl = top_label if (not multi or idx_item == 0 and isinstance(top_label, str)) else None
            sx, sy, meta = _resolve_top_spectrum_item(
                item, data, t2, detector, psa_kwargs, default_label=item_lbl
            )
            if idx_item == 0:
                first_meta = meta
            if sx is None or sy is None:
                continue
            sx = np.asarray(to_display(sx), dtype=float)
            sy = np.asarray(sy, dtype=float)
            if multi:
                max_abs = float(np.nanmax(np.abs(sy))) if np.any(np.isfinite(sy)) else 0.0
                if np.isfinite(max_abs) and max_abs > 0.0:
                    sy = sy / max_abs
            lbl = meta.get("label")
            draw_style = str(meta.get("style", "line")).lower()
            color = meta.get("color", "0.55" if draw_style == "fill" else "k")
            lw = float(meta.get("linewidth", 0.9 if draw_style == "fill" else 2.0))
            ls = meta.get("linestyle", "-")
            alpha = float(meta.get("alpha", 0.35 if draw_style == "fill" else 1.0))
            if draw_style == "fill":
                ax_top.fill_between(sx, 0, sy, color=color, alpha=alpha, label=lbl, zorder=1)
                ax_top.plot(sx, sy, color=color, linewidth=lw, linestyle=ls, alpha=min(1.0, alpha + 0.45), zorder=2)
            else:
                ax_top.plot(sx, sy, color=color, linewidth=lw, linestyle=ls, alpha=alpha, label=lbl, zorder=3)
            if lbl:
                has_legend = True

        ax_top.axhline(y=0, linestyle="-", color="0.5", linewidth=0.5)
        ax_top.set_xlim(default_xlim[0], default_xlim[1])
        if multi:
            zstyle = lstyle if lstyle in _FREQ_DELIMS else "()"
            ax_top.set_ylabel(hlp.fmtZlabel(zstyle, "Norm. Amp.", "", twoLines=True))
        elif first_meta.get("ylabel_lbl"):
            zstyle = lstyle if lstyle in _FREQ_DELIMS else "()"
            ax_top.set_ylabel(
                hlp.fmtZlabel(
                    zstyle,
                    str(first_meta["ylabel_lbl"]),
                    str(first_meta.get("ylabel_ltx", "")),
                    twoLines=True,
                )
            )
        elif first_meta.get("ylabel"):
            ax_top.set_ylabel(str(first_meta["ylabel"]))
        if has_legend:
            ax_top.legend(
                loc="upper left",
                bbox_to_anchor=(1, 1),
                fontsize=10 if multi else 12,
                frameon=True,
                handlelength=0.9,
            )

    if has_sec:
        span_native = np.concatenate(
            [np.asarray(data.pump, dtype=float), np.asarray(data.probe, dtype=float)]
        )
        _, comp_factor, comp_unit_ltx = hlp.to_display_axis(span_native, native_u, comp_u)

        def _sec_fwd(v, _t=target_u, _c=comp_u, _f=disp_factor, _cf=comp_factor):
            arr = np.maximum(np.asarray(v, dtype=float) * _f, 1.0e-6)
            return hlp.convert_spectral(arr, _t, _c) / _cf

        def _sec_inv(v, _t=target_u, _c=comp_u, _f=disp_factor, _cf=comp_factor):
            arr = np.maximum(np.asarray(v, dtype=float) * _cf, 1.0e-6)
            return hlp.convert_spectral(arr, _c, _t) / _f

        if comp_u == "nm":
            sec_pump_lbl, sec_probe_lbl = hlp.fmt2Dlabel_wavelength(
                flabel_delim, flabel, comp_unit_ltx
            )
        else:
            sec_pump_lbl, sec_probe_lbl = hlp.fmt2Dlabel(
                flabel_delim, flabel, comp_unit_ltx
            )
        sec_xlabel = sec_probe_lbl if is_vertical else sec_pump_lbl
        sec_ylabel = sec_pump_lbl if is_vertical else sec_probe_lbl

        ax.tick_params(top=False, right=False)
        host_top = ax_top if ax_top is not None else ax
        if ax_top is not None:
            ax_top.tick_params(top=False)

        sec_x = host_top.secondary_xaxis("top", functions=(_sec_fwd, _sec_inv))
        sec_x.tick_params(axis="x", top=True, labeltop=True, direction="out")
        sec_x.xaxis.set_major_locator(tkr.MaxNLocator(nbins=6, steps=[1, 2, 2.5, 5, 10]))
        if show_xlabel:
            sec_x.set_xlabel(sec_xlabel, labelpad=6)

        sec_y = ax.secondary_yaxis("right", functions=(_sec_fwd, _sec_inv))
        sec_y.tick_params(axis="y", right=True, labelright=True, direction="out")
        sec_y.yaxis.set_major_locator(tkr.MaxNLocator(nbins=6, steps=[1, 2, 2.5, 5, 10]))
        if show_ylabel:
            sec_y.set_ylabel(sec_ylabel, labelpad=6)

        ax._pymorgan_sec_axes = (sec_x, sec_y)
    else:
        ax._pymorgan_sec_axes = None

    _x_arr = np.asarray(X, dtype=float)
    _y_arr = np.asarray(Y, dtype=float)
    _z_grid = np.asarray(Z_contour)

    def _format_coord(x, y):
        try:
            sec_x_str = ""
            sec_y_str = ""
            if has_sec and comp_u == "nm" and x > 0 and y > 0:
                nx = float(hlp.convert_spectral(x * disp_factor, target_u, "nm"))
                ny = float(hlp.convert_spectral(y * disp_factor, target_u, "nm"))
                if np.isfinite(nx) and np.isfinite(ny):
                    sec_x_str = f" ({nx:.1f} nm)"
                    sec_y_str = f" ({ny:.1f} nm)"
            if (
                _x_arr.size == 0
                or _y_arr.size == 0
                or x < np.nanmin(_x_arr)
                or x > np.nanmax(_x_arr)
                or y < np.nanmin(_y_arr)
                or y > np.nanmax(_y_arr)
            ):
                return f"x={x:.4g}{sec_x_str}, y={y:.4g}{sec_y_str}"
            ix = int(np.nanargmin(np.abs(_x_arr - x)))
            iy = int(np.nanargmin(np.abs(_y_arr - y)))
            val = _z_grid[iy, ix]
            if np.ma.is_masked(val) or np.isnan(val):
                return f"x={x:.4g}{sec_x_str}, y={y:.4g}{sec_y_str}, z=NaN"
            return f"x={x:.4g}{sec_x_str}, y={y:.4g}{sec_y_str}, z={val:.4g}"
        except Exception:
            return f"x={x:.4g}, y={y:.4g}"

    ax.format_coord = _format_coord

    return Map2DAxes(ax=ax, top=ax_top, cbar=cax)


def _draw_overlay_helper(
    ax,
    x_raw,
    y_raw,
    fit_params,
    colour,
    style,
    lw,
    is_vertical=False,
    is_inverse=False,
    line=None,
):
    from ..settings import OverlayDrawStyle

    style_val = style.value if hasattr(style, "value") else style

    # 1. Plot the points if style is Points or Both
    if style_val in (OverlayDrawStyle.POINTS, OverlayDrawStyle.BOTH, "Points", "Both"):
        x_plot = y_raw if is_vertical else x_raw
        y_plot = x_raw if is_vertical else y_raw
        ax.plot(x_plot, y_plot, "o", color=colour, markersize=lw * 3, zorder=5)

    # 2. Plot the line if style is Lines or Both (using idealized best-fit line)
    if style_val in (OverlayDrawStyle.LINES, OverlayDrawStyle.BOTH, "Lines", "Both"):
        if line is not None:
            # Pre-computed centre line (already in display units).
            x_line, y_line = line
            x_plot = y_line if is_vertical else x_line
            y_plot = x_line if is_vertical else y_line
            ax.plot(x_plot, y_plot, "-", color=colour, linewidth=lw, zorder=5)
        elif fit_params is not None and len(x_raw) > 0:
            m, c = fit_params
            if is_inverse:
                # independent variable is probe (y_raw)
                y_line = np.linspace(np.min(y_raw), np.max(y_raw), 100)
                x_line = m * y_line + c
            else:
                # independent variable is pump (x_raw)
                x_line = np.linspace(np.min(x_raw), np.max(x_raw), 100)
                y_line = m * x_line + c

            x_plot = y_line if is_vertical else x_line
            y_plot = x_line if is_vertical else y_line
            ax.plot(x_plot, y_plot, "-", color=colour, linewidth=lw, zorder=5)
        elif len(x_raw) > 0:
            x_plot = y_raw if is_vertical else x_raw
            y_plot = x_raw if is_vertical else y_raw
            ax.plot(x_plot, y_plot, "-", color=colour, linewidth=lw, zorder=5)


def plot_surface(
    data,
    t2: float,
    ax=None,
    *,
    settings=None,
    label_style: str | None = None,
    freq_label: str | None = None,
    cmap_ID=None,
    rstride: int = 1,
    cstride: int = 1,
    alpha: float = 1.0,
    elev: float = 30.0,
    azim: float = -60.0,
    show_xlabel: bool = True,
    show_ylabel: bool = True,
    show_colorbar: bool = True,
    vmin: float | None = None,
    vmax: float | None = None,
    pump_lim=None,
    probe_lim=None,
    zlim=None,
    freq_unit=None,
    invert_axes: bool | None = None,
    invert_pump: bool | None = None,
    invert_probe: bool | None = None,
):
    """Plot the 2-D spectrum at population time ``t2`` as a true 3D surface plot.

    ``pump_lim`` / ``probe_lim`` (``(min, max)`` in cm-1) and ``zlim`` restrict
    the displayed axes, so the surface can be shown with the same view as the
    contour preview; ``vmin`` / ``vmax`` set the colour scale in the same way as
    :func:`plot_map`. The spectral axes follow ``Settings.pump_axis``, matching
    :func:`plot_map`: pump along X by default, swapped when it is "Vertical", and
    are shown in ``freq_unit`` (default ``Settings.twoD_freq_unit``).

    Parameters
    ----------
    data : Dataset2D
        Dataset to plot; supplied automatically via ``Dataset2D.plot_surface``.
    t2 : float
        Requested population time, snapped to the nearest measured t2.
    ax : mpl_toolkits.mplot3d.axes3d.Axes3D, optional
        3-D axis to draw into (``projection="3d"`` required when supplied).
    settings : Settings, optional
        Settings object to resolve defaults from; defaults to the active one.
    label_style : {"()", "[]", "/", ""}, optional
        Delimiter convention for the axis labels.
    freq_label : str, optional
        Naming convention for the spectral axes; defaults to
        ``Settings.freq_label``.
    cmap_ID : str, optional
        Colourmap specification; defaults to ``Settings.cmap``.
    rstride, cstride : int, default 1
        Row / column downsampling of the surface mesh.
    alpha : float, default 1.0
        Surface opacity.
    elev, azim : float, default 30.0 and -60.0
        Initial camera elevation and azimuth, in degrees.
    show_xlabel, show_ylabel, show_colorbar : bool, default True
        Element visibility.
    vmin, vmax : float, optional
        Explicit colour-scale limits; given together they override the symmetric
        autoscale.
    pump_lim, probe_lim : tuple of float, optional
        ``(min, max)`` view limits in the dataset's own spectral unit.
    zlim : tuple of float, optional
        ``(min, max)`` limits of the signal (Z) axis.
    freq_unit : str, optional
        Spectral unit for display; defaults to ``Settings.twoD_freq_unit``.

    Returns
    -------
    mpl_toolkits.mplot3d.axes3d.Axes3D
        The axis the surface was drawn into.
    """
    s, lstyle, flabel, units = data._resolve(settings, label_style, freq_label)
    if cmap_ID is None:
        cmap_ID = s.cmap

    idx = data.map_index(t2)
    t2_actual = data.delays[idx]
    to_display, freq_unit_ltx = _display_axes(data, units, freq_unit, s)
    pump = to_display(data.pump)
    probe = to_display(data.probe)
    pump_lim = None if pump_lim is None else to_display(pump_lim)
    probe_lim = None if probe_lim is None else to_display(probe_lim)
    Zmap = data.Z[:, :, idx]

    if ax is None:
        fig = plt.figure(figsize=(8, 6))
        ax = fig.add_subplot(111, projection="3d")
    else:
        fig = ax.get_figure()

    # Axis orientation follows Settings.pump_axis, as in plot_map: by default the
    # pump runs along X, and "Vertical" swaps the two spectral axes.
    pump_axis_val = s.pump_axis
    if hasattr(pump_axis_val, "value"):
        pump_axis_val = pump_axis_val.value
    is_vertical = pump_axis_val == "Vertical"

    if is_vertical:
        X, Y = np.meshgrid(probe, pump)
        Z_surface = Zmap
    else:
        X, Y = np.meshgrid(pump, probe)
        Z_surface = Zmap.T

    if vmin is None or vmax is None:
        vmax_abs = np.max(np.abs(Zmap))
        if vmin is None:
            vmin = -vmax_abs
        if vmax is None:
            vmax = vmax_abs

    NctrF = 100
    nw = int(getattr(s, "white_levels", 2) or 2)
    [cm_obj, _] = hlp.CalcCMAP(cmap_ID, NctrF, Nwhite=nw)

    surf = ax.plot_surface(
        X,
        Y,
        Z_surface,
        cmap=cm_obj,
        vmin=vmin,
        vmax=vmax,
        rstride=rstride,
        cstride=cstride,
        alpha=alpha,
        linewidth=0.15,
        edgecolor=(0.2, 0.2, 0.2, 0.15),
        antialiased=True,
    )

    # Make background 3D panes and gridlines semitransparent so surface colourmap is unobscured
    ax.xaxis.pane.set_alpha(0.05)
    ax.yaxis.pane.set_alpha(0.05)
    ax.zaxis.pane.set_alpha(0.05)
    ax.xaxis.pane.set_edgecolor((0.7, 0.7, 0.7, 0.3))
    ax.yaxis.pane.set_edgecolor((0.7, 0.7, 0.7, 0.3))
    ax.zaxis.pane.set_edgecolor((0.7, 0.7, 0.7, 0.3))

    if hasattr(ax, "mouse_init"):
        ax.mouse_init()

    # Same labelling convention as plot_map (Settings.freq_label), so the surface
    # and the contour read identically.
    flabel_delim = lstyle if lstyle in _FREQ_DELIMS else "()"
    pumpAll, probeAll = hlp.fmt2Dlabel(flabel_delim, flabel, freq_unit_ltx)
    if show_xlabel:
        ax.set_xlabel(probeAll if is_vertical else pumpAll, labelpad=8, fontweight="bold")
    if show_ylabel:
        ax.set_ylabel(pumpAll if is_vertical else probeAll, labelpad=8, fontweight="bold")
    ax.set_zlabel(r"$\Delta$A", labelpad=8, fontweight="bold")
    ax.set_title(
        f"2D Surface Plot ($t_2$ = {t2_actual:.2f} ps)", fontsize=11, fontweight="bold", pad=12
    )

    # Axis limits, mapped through the same orientation, so the surface shows the
    # same window as the embedded contour.
    default_inv = (
        should_invert_2d_axes(data, freq_unit, s)
        if invert_axes is None
        else bool(invert_axes)
    )
    inv_pump = default_inv if invert_pump is None else bool(invert_pump)
    inv_probe = default_inv if invert_probe is None else bool(invert_probe)
    inv_x = inv_probe if is_vertical else inv_pump
    inv_y = inv_pump if is_vertical else inv_probe
    x_lim = probe_lim if is_vertical else pump_lim
    y_lim = pump_lim if is_vertical else probe_lim
    if x_lim is not None and None not in x_lim:
        x_lo, x_hi = sorted(float(v) for v in x_lim)
        ax.set_xlim((x_hi, x_lo) if inv_x else (x_lo, x_hi))
    elif inv_x:
        x_lo, x_hi = sorted(float(v) for v in ax.get_xlim())
        ax.set_xlim(x_hi, x_lo)
    if y_lim is not None and None not in y_lim:
        y_lo, y_hi = sorted(float(v) for v in y_lim)
        ax.set_ylim((y_hi, y_lo) if inv_y else (y_lo, y_hi))
    elif inv_y:
        y_lo, y_hi = sorted(float(v) for v in ax.get_ylim())
        ax.set_ylim(y_hi, y_lo)
    if zlim is not None and None not in zlim:
        ax.set_zlim(sorted(float(v) for v in zlim))

    ax.view_init(elev=elev, azim=azim)

    if show_colorbar:
        cbar = fig.colorbar(surf, ax=ax, shrink=0.6, pad=0.1, aspect=15)
        cbar.set_label(r"$\Delta$A", fontweight="bold")

    return ax


def plot_scan_map_array(
    data,
    t2: float,
    *,
    fig=None,
    bin_size: int = 1,
    include_average: bool = True,
    excluded_scans: set[int] | None = None,
    scan_maps: list[tuple[str, list[int], np.ndarray]] | None = None,
    process_kwargs: dict | None = None,
    pump_lim=None,
    probe_lim=None,
    cut_plot: bool = True,
    vmin: float | None = None,
    vmax: float | None = None,
    cmap_ID=None,
    ShowLines: bool = True,
    Nskip: int = 2,
    Nlevels: int | None = None,
    white_levels: float | None = None,
    diagonal: bool = True,
    aspect="equal",
    quick: bool | None = None,
    freq_unit: str | None = None,
    settings=None,
    invert_axes: bool | None = None,
    invert_pump: bool | None = None,
    invert_probe: bool | None = None,
):
    """Plot an array of 2D contour maps across individual (or binned) scans at population time ``t2``.

    Returns ``(fig, axes_list, panel_metadata)`` where ``panel_metadata`` is a list of dicts
    ``{"ax": ax, "label": label, "indices": indices, "is_average": bool, "vmax": float}``.
    """
    import math

    idx = data.map_index(t2)
    t2_actual = float(data.delays[idx])
    excluded = set(int(i) for i in (excluded_scans or set()))

    if scan_maps is None:
        p_kw = dict(process_kwargs or {})
        scan_maps = data.compute_scan_maps_at_t2(t2_actual, t2_idx=idx, bin_size=bin_size, **p_kw)

    panels: list[dict] = []
    for label, indices, z_map in scan_maps:
        panels.append(
            {
                "label": label,
                "indices": list(indices),
                "z_map": np.asarray(z_map, dtype=float),
                "is_average": False,
            }
        )

    if include_average:
        active_indices = [i for i in range(data.nscans) if i not in excluded]
        if not active_indices:
            active_indices = list( getattr(data, "active_scan_indices", None) or range(data.nscans) )

        # If active_indices matches dataset's current active_scan_indices, use data.Z[:, :, idx];
        # otherwise compute the average of the included individual scan maps
        cur_active = sorted(getattr(data, "active_scan_indices", list(range(data.nscans))))
        if sorted(active_indices) == cur_active and data.Z.shape[:2] == (len(data.pump), len(data.probe)):
            avg_map = np.asarray(data.Z[:, :, idx], dtype=float).copy()
        else:
            weighted_sum = None
            total_w = 0
            for _lbl, p_indices, p_zmap in scan_maps:
                inc_in_p = [i for i in p_indices if i in active_indices]
                if inc_in_p:
                    w = len(inc_in_p)
                    zm = np.asarray(p_zmap, dtype=float)
                    weighted_sum = zm * w if weighted_sum is None else (weighted_sum + zm * w)
                    total_w += w
            if weighted_sum is not None and total_w > 0:
                avg_map = weighted_sum / float(total_w)
            else:
                avg_map = np.asarray(data.Z[:, :, idx], dtype=float).copy()

        one_based = sorted(i + 1 for i in active_indices)
        parts: list[str] = []
        if one_based:
            st = pr = one_based[0]
            for v in one_based[1:]:
                if v == pr + 1:
                    pr = v
                else:
                    parts.append(f"{st}" if st == pr else f"{st}\u2013{pr}")
                    st = pr = v
            parts.append(f"{st}" if st == pr else f"{st}\u2013{pr}")
        range_str = " ".join(parts) if parts else f"1\u2013{data.nscans}"
        panels.append(
            {
                "label": f"Average ({range_str})",
                "indices": active_indices,
                "z_map": avg_map,
                "is_average": True,
            }
        )

    n_panels = len(panels)
    if n_panels <= 2:
        n_cols = max(1, n_panels)
    elif n_panels <= 4:
        n_cols = 2
    elif n_panels <= 9:
        n_cols = 3
    else:
        n_cols = 4
    n_rows = int(math.ceil(n_panels / n_cols))

    if fig is None:
        fig_w = max(6.8, 3.8 * n_cols + 0.8)
        fig_h = max(4.2, 3.6 * n_rows + 0.6)
        fig, axes_grid = plt.subplots(n_rows, n_cols, figsize=(fig_w, fig_h), squeeze=False)
    else:
        fig.clear()
        axes_grid = fig.subplots(n_rows, n_cols, squeeze=False)

    pump_arr = np.asarray(data.pump, dtype=float)
    probe_arr = np.asarray(data.probe, dtype=float)
    if probe_arr.ndim > 1:
        probe_arr = probe_arr[:, 0]

    if pump_lim is not None and probe_lim is not None and cut_plot:
        p_lo, p_hi = min(pump_lim), max(pump_lim)
        pr_lo, pr_hi = min(probe_lim), max(probe_lim)
        pu_idx = np.nonzero((pump_arr >= p_lo) & (pump_arr <= p_hi))[0]
        pr_idx = np.nonzero((probe_arr >= pr_lo) & (probe_arr <= pr_hi))[0]
    else:
        pu_idx = np.arange(len(pump_arr))
        pr_idx = np.arange(len(probe_arr))

    panel_vmaxs: list[float] = []
    for p_info in panels:
        zm = p_info["z_map"]
        if len(pu_idx) > 0 and len(pr_idx) > 0 and zm.shape == (len(pump_arr), len(probe_arr)):
            zm_crop = zm[np.ix_(pu_idx, pr_idx)]
        else:
            zm_crop = zm
        vm = float(np.nanmax(np.abs(zm_crop))) if zm_crop.size else 1.0
        if not np.isfinite(vm) or vm <= 0:
            vm = 1.0
        p_info["vmax"] = vm
        if not p_info["is_average"]:
            panel_vmaxs.append(vm)

    if vmin is not None and vmax is not None:
        shared_vmin, shared_vmax = float(vmin), float(vmax)
    else:
        ref_vmax = float(np.median(panel_vmaxs)) if panel_vmaxs else 1.0
        if not np.isfinite(ref_vmax) or ref_vmax <= 0:
            ref_vmax = 1.0
        shared_vmin, shared_vmax = -ref_vmax, ref_vmax

    axes_used = []
    for idx_p, p_info in enumerate(panels):
        r, c = divmod(idx_p, n_cols)
        ax = axes_grid[r][c]
        axes_used.append(ax)

        # Build a lightweight shallow view of data with this panel's Z map at idx
        panel_ds = data.copy(deep=False)
        z_cube = np.zeros(( p_info["z_map"].shape[0], p_info["z_map"].shape[1], 1 ), dtype=float)
        z_cube[:, :, 0] = p_info["z_map"]
        panel_ds.Z_R = z_cube
        panel_ds.Z_C = None
        panel_ds.delays = np.array([t2_actual], dtype=float)

        is_bottom_row = (idx_p + n_cols) >= n_panels
        is_left_col = (c == 0)
        is_last_panel = (idx_p == n_panels - 1)

        plot_map(
            panel_ds,
            t2_actual,
            ax=ax,
            settings=settings,
            cmap_ID=cmap_ID,
            ShowLines=ShowLines,
            Nskip=Nskip,
            Nlevels=Nlevels,
            white_levels=white_levels,
            diagonal=diagonal,
            t2_label=False,
            aspect=aspect,
            show_xlabel=is_bottom_row,
            show_ylabel=is_left_col,
            show_colorbar=is_last_panel,
            show_colorbar_label=is_last_panel,
            vmin=shared_vmin,
            vmax=shared_vmax,
            cut_plot=cut_plot,
            pump_lim=pump_lim,
            probe_lim=probe_lim,
            quick=quick,
            freq_unit=freq_unit,
            secondary_axis=False,
            invert_axes=invert_axes,
            invert_pump=invert_pump,
            invert_probe=invert_probe,
        )

        all_excl = (not p_info["is_average"]) and all(i in excluded for i in p_info["indices"])
        if p_info["is_average"]:
            ax.set_title(p_info["label"], fontsize=10.5, fontweight="bold", color="#1d4ed8")
            for spine in ax.spines.values():
                spine.set_edgecolor("#2563eb")
                spine.set_linewidth(1.6)
        elif all_excl:
            ax.set_title(f"{p_info['label']} [Excluded]", fontsize=10.5, fontweight="bold", color="#dc2626")
            ax.patch.set_alpha(0.55)
            for spine in ax.spines.values():
                spine.set_edgecolor("#dc2626")
                spine.set_linewidth(1.8)
        else:
            ax.set_title(p_info["label"], fontsize=10.5, fontweight="bold", color="#0f172a")

        p_info["ax"] = ax

    # Hide unused grid cells
    for idx_empty in range(n_panels, n_rows * n_cols):
        r, c = divmod(idx_empty, n_cols)
        axes_grid[r][c].set_visible(False)

    return fig, axes_used, panels


def plot_psa(
    psa_result,
    *,
    data=None,
    diagonal=None,
    ftir=None,
    t2_index=None,
    show_raw: bool = True,
    show_baseline_regions: bool = False,
    ftir_shift: float = 0.0,
    diag_offset: float = 0.0,
    normalize: bool = True,
    show_dipole_ratio: bool = False,
    ftir_threshold: float = 0.10,
    freq_lim: tuple[float, float] | None = None,
    freq_unit: str | None = None,
    settings=None,
    ax=None,
    ax_ratio=None,
):
    """Plot Pump Slice Amplitude (PSA) spectra following PyMORGAN's global style.

    Reproduces Valentine, Al-Mualem, & Baiz (*J. Phys. Chem. A* **2021**,
    *125*(29), 6498–6504), Fig. 4: baseline-subtracted PSA (solid), raw PSA
    (dotted), optional diagonal slice (magenta, optional offset), optional
    FTIR reference (grey shaded area, optional shift), optional shaded baseline
    regions, and an optional lower ``|mu_01|^2 ~ PSA / FTIR`` ratio panel.

    Respects global ``Settings`` (``twoD_freq_unit``, ``freq_label``,
    ``label_style``) for axis conversion and labels.
    """
    from matplotlib.gridspec import GridSpec

    from ..settings import get_settings

    s = settings or get_settings()
    flabel = s.freq_label.value if hasattr(s.freq_label, "value") else s.freq_label
    lstyle = s.label_style.value if hasattr(s.label_style, "value") else s.label_style
    flabel_delim = lstyle if lstyle in _FREQ_DELIMS else "()"
    units = psa_result.units if isinstance(getattr(psa_result, "units", None), dict) else {}
    t_unit = units.get("unitsT", "ps")

    pump_native = np.asarray(psa_result.pump, dtype=float)
    target_u = freq_unit or getattr(s, "twoD_freq_unit", None)
    native_u = units.get("unitsL", "cm-1")
    if data is not None:
        to_display, _, unit_ltx, _, disp_u, _ = _display_axes_meta(
            data, units, target_u, s
        )
    else:
        class _Dummy:
            is_electronic = bool(units.get("is_electronic", False))

            def __init__(self, u, p):
                self.units = u
                self.pump = p
                self.probe = p

        to_display, _, unit_ltx, _, disp_u, _ = _display_axes_meta(
            _Dummy(units, pump_native), units, target_u, s
        )

    if disp_u == "nm":
        pump_lbl, _ = hlp.fmt2Dlabel_wavelength(flabel_delim, flabel, unit_ltx)
    else:
        pump_lbl, _ = hlp.fmt2Dlabel(flabel_delim, flabel, unit_ltx)

    x_disp = np.asarray(to_display(pump_native), dtype=float)

    need_ratio = bool(show_dipole_ratio and ftir is not None and not psa_result.is_multi_t2)
    created_fig = False
    if ax is None:
        created_fig = True
        if need_ratio:
            fig = plt.figure(figsize=(7.6, 5.2))
            gs = GridSpec(2, 1, height_ratios=[2.1, 1.0], hspace=0.14)
            ax = fig.add_subplot(gs[0])
            ax_ratio = fig.add_subplot(gs[1], sharex=ax)
        else:
            fig, ax = plt.subplots(figsize=(7.5, 4.4))
    else:
        fig = ax.figure
        if need_ratio and ax_ratio is None:
            divider = make_axes_locatable(ax)
            ax_ratio = divider.append_axes("bottom", size="42%", pad=0.18, sharex=ax)

    is_multi_plot = psa_result.is_multi_t2 and (t2_index is None or not np.isscalar(t2_index))
    if show_baseline_regions and psa_result.baseline_regions:
        for r_idx, (r_lo, r_hi) in enumerate(psa_result.baseline_regions):
            rd = np.asarray(to_display([r_lo, r_hi]), dtype=float)
            ax.axvspan(
                float(np.min(rd)),
                float(np.max(rd)),
                color="#dbeafe",
                alpha=0.55,
                zorder=0,
                label="Baseline regions" if r_idx == 0 else None,
            )

    if is_multi_plot:
        if t2_index is None:
            idxs = list(range(psa_result.delays.size))
        else:
            idxs = [int(i) for i in t2_index]
        cmap = plt.get_cmap("viridis")
        n_sel = max(len(idxs), 1)
        for pos, ti in enumerate(idxs):
            y_i = np.asarray(psa_result.psa[:, ti], dtype=float)
            if normalize and np.any(np.isfinite(y_i)):
                ymax = float(np.nanmax(y_i))
                if np.isfinite(ymax) and ymax > 0:
                    y_i = y_i / ymax
            col = cmap(pos / max(n_sel - 1, 1)) if n_sel > 1 else "k"
            ax.plot(
                x_disp,
                y_i,
                color=col,
                linewidth=1.8,
                label=f"{float(psa_result.delays[ti]):g} {t_unit}",
                zorder=3,
            )
        ax.axhline(0, color="0.5", linewidth=0.7, alpha=0.6)
        ax.set_ylabel("Normalised PSA" if normalize else "PSA (a.u.)")
        ax.set_xlabel(pump_lbl)
        ax.set_title("Pump Slice Amplitude (Multi-$t_2$)", fontweight="bold")
        ax.legend(loc="best", fontsize=8.5, frameon=True)
    else:
        ti = 0 if (not psa_result.is_multi_t2 or t2_index is None) else int(t2_index)
        y_psa = psa_result._slice_1d(t2_index=ti, use_raw=False)
        y_raw = psa_result._slice_1d(t2_index=ti, use_raw=True)
        t2_val = float(psa_result.delays[0] if not psa_result.is_multi_t2 else psa_result.delays[ti])

        scale = 1.0
        if normalize and np.any(np.isfinite(y_psa)):
            pmax = float(np.nanmax(y_psa))
            if np.isfinite(pmax) and pmax > 0:
                scale = pmax

        if ftir is not None:
            fx, fy, flbl = _spectrum_xy(ftir)
            fx_d = np.asarray(to_display(np.asarray(fx, dtype=float) + float(ftir_shift)), dtype=float)
            fy_p = np.asarray(fy, dtype=float)
            if normalize and np.any(np.isfinite(fy_p)):
                fmax = float(np.nanmax(np.abs(fy_p)))
                if np.isfinite(fmax) and fmax > 0:
                    fy_p = fy_p / fmax
            ax.fill_between(
                fx_d,
                0,
                fy_p,
                color="#9ca3af",
                alpha=0.38,
                zorder=1,
                label=flbl or "FTIR",
            )
            ax.plot(fx_d, fy_p, color="#6b7280", linewidth=0.9, alpha=0.8, zorder=2)

        if diagonal is not None:
            dx, dy, dlbl = _spectrum_xy(diagonal)
            dx_d = np.asarray(to_display(np.asarray(dx, dtype=float)), dtype=float)
            dy_p = np.asarray(dy, dtype=float)
            if normalize and np.any(np.isfinite(dy_p)):
                dmax = float(np.nanmax(np.abs(dy_p)))
                if np.isfinite(dmax) and dmax > 0:
                    dy_p = dy_p / dmax
            dy_p = dy_p + float(diag_offset)
            ax.plot(
                dx_d,
                dy_p,
                color="magenta",
                linewidth=1.8,
                zorder=3,
                label=dlbl or "Diagonal slice",
            )

        if show_raw:
            ax.plot(
                x_disp,
                y_raw / scale,
                color="k",
                linewidth=1.25,
                linestyle=":",
                alpha=0.85,
                zorder=4,
                label="PSA (raw)",
            )

        ax.plot(
            x_disp,
            y_psa / scale,
            color="k",
            linewidth=2.2,
            zorder=5,
            label=f"PSA ($t_2$ = {t2_val:g} {t_unit})",
        )

        ax.axhline(0, color="0.5", linewidth=0.8, alpha=0.6)
        ax.set_ylabel("Normalised Amplitude" if normalize else "Amplitude (a.u.)")
        win_txt = (
            f"diag band ({psa_result.diag_window[0]:g}..{psa_result.diag_window[1]:g} {native_u})"
            if psa_result.diag_window is not None
            else (
                f"probe {psa_result.probe_range[0]:g}..{psa_result.probe_range[1]:g} {native_u}"
                if psa_result.probe_range is not None
                else "full probe"
            )
        )
        ax.set_title(
            f"PSA Comparison  ·  $t_2$ = {t2_val:g} {t_unit}  ·  {win_txt}",
            fontsize=10.5,
            fontweight="bold",
            pad=8,
        )
        ax.legend(loc="best", fontsize=8.5, frameon=True, ncol=2)

        if need_ratio and ax_ratio is not None:
            plt.setp(ax.get_xticklabels(), visible=False)
            rx, ratio, _ = psa_result.transition_dipole_ratio(
                ftir,
                t2_index=ti,
                shift=ftir_shift,
                ftir_threshold=ftir_threshold,
                normalize=True,
                notify_citation=False,
            )
            rx_d = np.asarray(to_display(rx), dtype=float)
            ax_ratio.plot(
                rx_d,
                ratio,
                color="#0f766e",
                linewidth=2.0,
                label=r"PSA / FTIR $\propto |\mu_{01}|^2$",
            )
            ax_ratio.fill_between(
                rx_d,
                0,
                ratio,
                where=np.isfinite(ratio),
                color="#99f6e4",
                alpha=0.45,
            )
            ax_ratio.set_ylabel(r"Rel. $|\mu_{01}|^2$")
            ax_ratio.set_xlabel(pump_lbl)
            ax_ratio.set_ylim(0, 1.25)
            ax_ratio.grid(True, linestyle="--", alpha=0.28)
            ax_ratio.legend(loc="upper right", fontsize=8.2, frameon=True)
        else:
            ax.set_xlabel(pump_lbl)

    if freq_lim is not None:
        fd = np.asarray(to_display(list(freq_lim)), dtype=float)
        ax.set_xlim(float(np.min(fd)), float(np.max(fd)))
    else:
        finite_x = x_disp[np.isfinite(x_disp)]
        if finite_x.size >= 2:
            ax.set_xlim(float(np.min(finite_x)), float(np.max(finite_x)))

    if getattr(data, "is_electronic", False) and disp_u != "nm":
        xl = ax.get_xlim()
        if xl[0] < xl[1]:
            ax.set_xlim(xl[1], xl[0])

    ax.grid(True, linestyle="--", alpha=0.28)
    if created_fig:
        if need_ratio:
            fig.subplots_adjust(left=0.11, right=0.96, top=0.91, bottom=0.12)
        else:
            fig.tight_layout()

    if need_ratio and ax_ratio is not None:
        return fig, (ax, ax_ratio)
    return fig, ax

