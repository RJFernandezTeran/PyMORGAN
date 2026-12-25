"""Tests for pymorgan.cite registry, formatting, and once-per-session notices."""

from __future__ import annotations

import numpy as np
import pytest

import pymorgan as pm
from pymorgan.citations import (
    REFERENCES,
    bibtex,
    citation_prompts_enabled,
    cite,
    get_references,
    notify_citation,
    reset_citation_prompts,
    set_citation_prompts,
)
from pymorgan.twoD import Dataset2D


def _make_simple_2d() -> Dataset2D:
    w = np.linspace(1600.0, 1700.0, 41)
    delays = np.array([0.2, 1.0])
    W1, W3 = np.meshgrid(w, w, indexing="ij")
    Z = np.zeros((w.size, w.size, delays.size))
    for i, t2 in enumerate(delays):
        rho = 0.5 * np.exp(-t2 / 1.5)
        d1 = (W1 - 1650.0) / 8.0
        d3 = (W3 - 1650.0) / 8.0
        gsb = -np.exp(-0.5 * (d1**2 - 2 * rho * d1 * d3 + d3**2) / (1 - rho**2))
        d3e = (W3 - 1635.0) / 8.0
        esa = 0.9 * np.exp(-0.5 * (d1**2 - 2 * rho * d1 * d3e + d3e**2) / (1 - rho**2))
        Z[:, :, i] = gsb + esa
    return Dataset2D(Z, w, w, delays, units={"unitsL": "cm-1", "unitsT": "ps"})


def test_all_verified_references_present():
    expected_dois = {
        "valentine2021_psa": "10.1021/acs.jpca.1c04558",
        "grechko2012_tds": "10.1063/1.4764861",
        "kwak2007_cls": "10.1063/1.2772269",
        "kwak2008_cls": "10.1063/1.2927906",
        "kwac2003_nls": "10.1021/jp034727w",
        "roberts2006_nls": "10.1063/1.2232271",
        "guo2015_lineshape": "10.1063/1.4918350",
        "robben2021_kubo": "10.1021/acs.jpcb.1c08764",
        "kefer2024_chirp": "10.1364/AO.532878",
    }
    assert set(REFERENCES.keys()) == set(expected_dois.keys())
    for key, doi in expected_dois.items():
        assert REFERENCES[key].doi == doi

    # Guard against previously misstated author/volume metadata
    guo = REFERENCES["guo2015_lineshape"]
    assert guo.authors == ("Guo, Q.", "Pagano, P.", "Li, Y.-L.", "Kohen, A.", "Cheatum, C. M.")
    kefer = REFERENCES["kefer2024_chirp"]
    assert kefer.volume == "63"
    assert kefer.issue == "22"
    assert kefer.pages == "6046"


def test_cite_bibtex_and_unknown_key():
    txt = cite("valentine2021_psa")
    assert "Valentine, M. L." in txt
    assert "6498-6504" in txt
    assert "10.1021/acs.jpca.1c04558" in txt

    bib = bibtex(["valentine2021_psa", "grechko2012_tds"])
    assert "@article{valentine2021_psa," in bib
    assert "@article{grechko2012_tds," in bib
    assert "doi     = {10.1063/1.4764861}" in bib

    html = get_references("valentine2021_psa")[0].format_html()
    assert 'href="https://doi.org/10.1021/acs.jpca.1c04558"' in html

    with pytest.raises(KeyError):
        cite("nonexistent_key")


def test_notify_citation_once_per_session(capsys):
    reset_citation_prompts()
    set_citation_prompts(True)
    assert citation_prompts_enabled() is True

    first = notify_citation("valentine2021_psa", method="PSA Test")
    second = notify_citation("valentine2021_psa", method="PSA Test")
    err = capsys.readouterr().err

    assert first is True
    assert second is False
    assert err.count("10.1021/acs.jpca.1c04558") == 1

    # Suppressed when emit=False
    reset_citation_prompts()
    assert notify_citation("valentine2021_psa", method="PSA Test", emit=False) is False

    # Suppressed globally
    set_citation_prompts(False)
    try:
        assert notify_citation("valentine2021_psa", method="PSA Test") is False
    finally:
        set_citation_prompts(True)
        reset_citation_prompts()


def test_methods_emit_expected_citations(capsys):
    reset_citation_prompts()
    set_citation_prompts(True)
    ds = _make_simple_2d()

    ds.pump_slice_amplitude(t2=0.2)
    err_psa = capsys.readouterr().err
    assert "10.1021/acs.jpca.1c04558" in err_psa

    # Repeated call does not re-emit
    ds.pump_slice_amplitude(t2=1.0)
    assert capsys.readouterr().err == ""

    ds.center_line_slope(pump_range=(1635, 1665), probe_range=(1635, 1665))
    err_cls = capsys.readouterr().err
    assert "10.1063/1.2772269" in err_cls
    assert "10.1063/1.4918350" in err_cls

    ds.center_line_slope(inverse=True, pump_range=(1635, 1665), probe_range=(1635, 1665))
    err_ivcls = capsys.readouterr().err
    assert "10.1063/1.2927906" in err_ivcls

    ds.nodal_line_slope(pump_range=(1635, 1665), probe_range=(1635, 1665))
    err_nls = capsys.readouterr().err
    assert "10.1021/jp034727w" in err_nls
    assert "10.1063/1.2232271" in err_nls

    # Lazy top-level exports resolve
    assert pm.cite is cite
    assert pm.bibtex is bibtex
    reset_citation_prompts()
