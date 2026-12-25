"""Method citation registry and once-per-session citation prompts for PyMORGAN.

Provides bibliographic metadata verified against Crossref for spectroscopy
analysis methods implemented in PyMORGAN, formatted plain-text / HTML / BibTeX
outputs, and a lightweight once-per-session notification helper.
"""

from __future__ import annotations

import html
import sys
import threading
from collections.abc import Sequence
from dataclasses import dataclass

from .log import get_logger

_logger = get_logger("pymorgan.citations")


@dataclass(frozen=True)
class Reference:
    """Bibliographic record for a cited spectroscopy method paper."""

    key: str
    authors: tuple[str, ...]
    title: str
    journal: str
    year: int
    volume: str
    issue: str
    pages: str
    doi: str
    note: str = ""

    @property
    def doi_url(self) -> str:
        return f"https://doi.org/{self.doi}"

    def format_authors_acs(self) -> str:
        return "; ".join(self.authors)

    def format_authors_bibtex(self) -> str:
        return " and ".join(self.authors)

    def format_text(self) -> str:
        """Format as a single-line plain-text ACS-style citation with DOI."""
        vol_issue = f"{self.volume}({self.issue})" if self.issue else self.volume
        return (
            f"{self.format_authors_acs()} {self.title}. "
            f"{self.journal} {self.year}, {vol_issue}, {self.pages}. "
            f"DOI: {self.doi}"
        )

    def format_html(self) -> str:
        """Format as rich HTML with italics and a clickable DOI link."""
        authors = html.escape(self.format_authors_acs())
        title = html.escape(self.title)
        journal = html.escape(self.journal)
        vol = html.escape(self.volume)
        issue = f"({html.escape(self.issue)})" if self.issue else ""
        pages = html.escape(self.pages)
        url = html.escape(self.doi_url)
        return (
            f"{authors} <i>{title}.</i> "
            f"<b>{journal}</b> {self.year}, <i>{vol}</i>{issue}, {pages}.<br/>"
            f'<a href="{url}">{url}</a>'
        )

    def format_bibtex(self) -> str:
        """Format as a clean BibTeX ``@article`` entry."""
        fields = [
            f"  author  = {{{self.format_authors_bibtex()}}}",
            f"  title   = {{{self.title}}}",
            f"  journal = {{{self.journal}}}",
            f"  year    = {{{self.year}}}",
            f"  volume  = {{{self.volume}}}",
        ]
        if self.issue:
            fields.append(f"  number  = {{{self.issue}}}")
        fields.append(f"  pages   = {{{self.pages}}}")
        fields.append(f"  doi     = {{{self.doi}}}")
        return f"@article{{{self.key},\n" + ",\n".join(fields) + "\n}"


# All entries below were verified directly against the Crossref REST API
# (https://api.crossref.org/works/<DOI>).
REFERENCES: dict[str, Reference] = {
    "valentine2021_psa": Reference(
        key="valentine2021_psa",
        authors=("Valentine, M. L.", "Al-Mualem, Z. A.", "Baiz, C. R."),
        title=(
            "Pump Slice Amplitudes: A Simple and Robust Method for Connecting "
            "Two-Dimensional Infrared and Fourier Transform Infrared Spectra"
        ),
        journal="J. Phys. Chem. A",
        year=2021,
        volume="125",
        issue="29",
        pages="6498-6504",
        doi="10.1021/acs.jpca.1c04558",
        note="Pump Slice Amplitude (PSA)",
    ),
    "grechko2012_tds": Reference(
        key="grechko2012_tds",
        authors=("Grechko, M.", "Zanni, M. T."),
        title=(
            "Quantification of transition dipole strengths using 1D and 2D spectroscopy "
            "for the identification of molecular structures via exciton delocalization: "
            "Application to \u03b1-helices"
        ),
        journal="J. Chem. Phys.",
        year=2012,
        volume="137",
        issue="18",
        pages="184202",
        doi="10.1063/1.4764861",
        note="Transition dipole strength quantification (2D/FTIR ratio)",
    ),
    "kwak2007_cls": Reference(
        key="kwak2007_cls",
        authors=("Kwak, K.", "Park, S.", "Finkelstein, I. J.", "Fayer, M. D."),
        title=(
            "Frequency-frequency correlation functions and apodization in "
            "two-dimensional infrared vibrational echo spectroscopy: A new approach"
        ),
        journal="J. Chem. Phys.",
        year=2007,
        volume="127",
        issue="12",
        pages="124503",
        doi="10.1063/1.2772269",
        note="Center Line Slope (CLS)",
    ),
    "kwak2008_cls": Reference(
        key="kwak2008_cls",
        authors=("Kwak, K.", "Rosenfeld, D. E.", "Fayer, M. D."),
        title=(
            "Taking apart the two-dimensional infrared vibrational echo spectra: "
            "More information and elimination of distortions"
        ),
        journal="J. Chem. Phys.",
        year=2008,
        volume="128",
        issue="20",
        pages="204505",
        doi="10.1063/1.2927906",
        note="Center Line Slope & Inverse CLS (IvCLS)",
    ),
    "kwac2003_nls": Reference(
        key="kwac2003_nls",
        authors=("Kwac, K.", "Cho, M."),
        title=(
            "Two-Color Pump\u2212Probe Spectroscopies of Two- and Three-Level Systems: "
            "2-Dimensional Line Shapes and Solvation Dynamics"
        ),
        journal="J. Phys. Chem. A",
        year=2003,
        volume="107",
        issue="31",
        pages="5903-5912",
        doi="10.1021/jp034727w",
        note="Nodal Line Slope (NLS) formalism",
    ),
    "roberts2006_nls": Reference(
        key="roberts2006_nls",
        authors=("Roberts, S. T.", "Loparo, J. J.", "Tokmakoff, A."),
        title="Characterization of spectral diffusion from two-dimensional line shapes",
        journal="J. Chem. Phys.",
        year=2006,
        volume="125",
        issue="8",
        pages="084502",
        doi="10.1063/1.2232271",
        note="Nodal Line Slope (NLS) spectral diffusion analysis",
    ),
    "guo2015_lineshape": Reference(
        key="guo2015_lineshape",
        authors=("Guo, Q.", "Pagano, P.", "Li, Y.-L.", "Kohen, A.", "Cheatum, C. M."),
        title="Line shape analysis of two-dimensional infrared spectra",
        journal="J. Chem. Phys.",
        year=2015,
        volume="142",
        issue="21",
        pages="212427",
        doi="10.1063/1.4918350",
        note="2D IR CLS/IvCLS/NLS comparison and benchmark",
    ),
    "robben2021_kubo": Reference(
        key="robben2021_kubo",
        authors=("Robben, K. C.", "Cheatum, C. M."),
        title=(
            "Least-Squares Fitting of Multidimensional Spectra to "
            "Kubo Line-Shape Models"
        ),
        journal="J. Phys. Chem. B",
        year=2021,
        volume="125",
        issue="46",
        pages="12876-12891",
        doi="10.1021/acs.jpcb.1c08764",
        note="Direct Kubo 2D-IR lineshape fitting & SIGN metric",
    ),
    "kefer2024_chirp": Reference(
        key="kefer2024_chirp",
        authors=("Kefer, O.", "Buckup, T.", "Kolesnichenko, P. V."),
        title=(
            "Retroactive correction for white-light dispersion as an "
            "edge-detection problem in ultrafast spectroscopies"
        ),
        journal="Appl. Opt.",
        year=2024,
        volume="63",
        issue="22",
        pages="6046",
        doi="10.1364/AO.532878",
        note="Wavelet edge-detection chirp fitting",
    ),
}


_LOCK = threading.Lock()
_PROMPTS_ENABLED = True
_NOTIFIED_PYTHON: set[tuple[str, tuple[str, ...]]] = set()


def _normalize_keys(keys: str | Sequence[str] | None) -> tuple[str, ...]:
    if keys is None:
        return tuple(REFERENCES.keys())
    if isinstance(keys, str):
        return (keys,)
    return tuple(keys)


def get_references(keys: str | Sequence[str] | None = None) -> list[Reference]:
    """Return :class:`Reference` objects for ``keys`` (all if ``None``)."""
    resolved = _normalize_keys(keys)
    refs: list[Reference] = []
    for k in resolved:
        if k not in REFERENCES:
            raise KeyError(
                f"Unknown citation key {k!r}. Available keys: {sorted(REFERENCES)}"
            )
        refs.append(REFERENCES[k])
    return refs


def cite(keys: str | Sequence[str] | None = None) -> str:
    """Return formatted plain-text citation(s) for the requested method keys."""
    return "\n".join(ref.format_text() for ref in get_references(keys))


def bibtex(keys: str | Sequence[str] | None = None) -> str:
    """Return BibTeX entry/entries for the requested method keys."""
    return "\n\n".join(ref.format_bibtex() for ref in get_references(keys))


def set_citation_prompts(enabled: bool) -> None:
    """Globally enable or disable once-per-session Python citation notices."""
    global _PROMPTS_ENABLED
    with _LOCK:
        _PROMPTS_ENABLED = bool(enabled)


def citation_prompts_enabled() -> bool:
    """Return whether once-per-session Python citation notices are enabled."""
    with _LOCK:
        return _PROMPTS_ENABLED


def reset_citation_prompts() -> None:
    """Clear the once-per-session citation prompt cache (useful in tests)."""
    with _LOCK:
        _NOTIFIED_PYTHON.clear()


def notify_citation(
    keys: str | Sequence[str],
    *,
    method: str,
    emit: bool = True,
) -> bool:
    """Emit a concise once-per-session citation notice for ``method``.

    Returns ``True`` if a notice was emitted on this call, ``False`` if it was
    suppressed or already shown earlier in the current Python session.
    """
    if not emit:
        return False
    key_tuple = _normalize_keys(keys)
    refs = get_references(key_tuple)
    token = (method, key_tuple)
    with _LOCK:
        if not _PROMPTS_ENABLED or token in _NOTIFIED_PYTHON:
            return False
        _NOTIFIED_PYTHON.add(token)

    lines = [f"[PyMORGAN Citation] {method} — if used in a publication, please cite:"]
    for ref in refs:
        lines.append(f"  - {ref.format_text()}")
    msg = "\n".join(lines)
    _logger.info(msg)
    sys.stderr.write(msg + "\n")
    return True


__all__ = [
    "Reference",
    "REFERENCES",
    "get_references",
    "cite",
    "bibtex",
    "set_citation_prompts",
    "citation_prompts_enabled",
    "reset_citation_prompts",
    "notify_citation",
]
