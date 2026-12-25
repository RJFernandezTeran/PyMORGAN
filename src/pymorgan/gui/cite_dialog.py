"""Reusable once-per-session citation reminder dialog for PyMORGAN GUI."""

from __future__ import annotations

import os
from collections.abc import Sequence

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QApplication,
    QCheckBox,
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
)

from ..citations import bibtex, cite, get_references
from .theme import is_dark_palette

_SHOWN_GUI_METHODS: set[tuple[str, tuple[str, ...]]] = set()
_SUPPRESS_GUI_PROMPTS = False


def reset_gui_citation_prompts() -> None:
    """Clear the GUI citation reminder cache and re-enable session popups."""
    global _SUPPRESS_GUI_PROMPTS
    _SHOWN_GUI_METHODS.clear()
    _SUPPRESS_GUI_PROMPTS = False


def set_gui_citation_prompts(enabled: bool) -> None:
    """Enable or suppress GUI citation reminder popups for the session."""
    global _SUPPRESS_GUI_PROMPTS
    _SUPPRESS_GUI_PROMPTS = not bool(enabled)


def copy_citations_to_clipboard(keys: str | Sequence[str], *, as_bibtex: bool = False) -> str:
    """Copy plain-text or BibTeX citation(s) to the system clipboard."""
    text = bibtex(keys) if as_bibtex else cite(keys)
    cb = QApplication.clipboard()
    if cb is not None:
        cb.setText(text)
    return text


class MethodCitationDialog(QDialog):
    """Non-intrusive popup reminding users to cite original method paper(s)."""

    def __init__(
        self,
        parent,
        keys: str | Sequence[str],
        method_name: str,
    ):
        super().__init__(parent)
        self.keys = (keys,) if isinstance(keys, str) else tuple(keys)
        self.method_name = method_name
        self.refs = get_references(self.keys)

        self.setWindowTitle(f"Please Cite — {method_name}")
        self.setMinimumWidth(540)
        self.setMaximumWidth(680)
        self._build_ui()

    def _build_ui(self) -> None:
        dark = is_dark_palette()
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 14, 16, 14)
        root.setSpacing(10)

        hdr = QLabel("<b>Citation Reminder</b>")
        hdr.setStyleSheet(
            f"font-size: 11pt; color: {'#f3f4f6' if dark else '#111827'};"
        )
        root.addWidget(hdr)

        noun = "the original paper" if len(self.refs) == 1 else "the original papers"
        intro = QLabel(
            f"You are using <b>{self.method_name}</b> in PyMORGAN. "
            f"If this method contributes to a publication, please cite {noun}:"
        )
        intro.setWordWrap(True)
        intro.setStyleSheet(
            f"font-size: 9.2pt; color: {'#d1d5db' if dark else '#374151'};"
        )
        root.addWidget(intro)

        card = QFrame()
        if dark:
            card.setStyleSheet(
                "QFrame { background-color: #36393f; border: 1px solid #4b5563; "
                "border-radius: 5px; }"
            )
            txt_color = "#f3f4f6"
        else:
            card.setStyleSheet(
                "QFrame { background-color: #f8fafc; border: 1px solid #cbd5e1; "
                "border-radius: 5px; }"
            )
            txt_color = "#0f172a"

        cl = QVBoxLayout(card)
        cl.setContentsMargins(12, 10, 12, 10)
        cl.setSpacing(8)
        for ref in self.refs:
            lbl = QLabel(ref.format_html())
            lbl.setWordWrap(True)
            lbl.setOpenExternalLinks(True)
            lbl.setTextInteractionFlags(
                Qt.TextInteractionFlag.TextSelectableByMouse
                | Qt.TextInteractionFlag.LinksAccessibleByMouse
            )
            lbl.setStyleSheet(
                f"border: none; background: transparent; font-size: 9pt; color: {txt_color};"
            )
            cl.addWidget(lbl)
        root.addWidget(card)

        self.chk_mute = QCheckBox("Don't show citation reminders again this session")
        self.chk_mute.setStyleSheet(
            f"font-size: 8.8pt; color: {'#d1d5db' if dark else '#4b5563'};"
        )
        root.addWidget(self.chk_mute)

        btns = QHBoxLayout()
        self.btn_copy = QPushButton("Copy Citation")
        self.btn_bib = QPushButton("Copy BibTeX")
        self.btn_ok = QPushButton("OK")
        self.btn_ok.setDefault(True)
        self.btn_ok.setFixedWidth(90)
        self.btn_ok.setStyleSheet(
            "QPushButton { background-color: #2563eb; color: white; font-weight: bold; "
            "padding: 5px 12px; border-radius: 4px; }"
        )
        self.btn_copy.clicked.connect(
            lambda: copy_citations_to_clipboard(self.keys, as_bibtex=False)
        )
        self.btn_bib.clicked.connect(
            lambda: copy_citations_to_clipboard(self.keys, as_bibtex=True)
        )
        self.btn_ok.clicked.connect(self.accept)

        btns.addWidget(self.btn_copy)
        btns.addWidget(self.btn_bib)
        btns.addStretch()
        btns.addWidget(self.btn_ok)
        root.addLayout(btns)

    @property
    def suppress_session(self) -> bool:
        return self.chk_mute.isChecked()


def maybe_prompt_method_citation(
    parent,
    keys: str | Sequence[str],
    method_name: str,
) -> bool:
    """Show :class:`MethodCitationDialog` at most once per method per session.

    Returns ``True`` if the dialog was shown, ``False`` if skipped.
    """
    global _SUPPRESS_GUI_PROMPTS
    if _SUPPRESS_GUI_PROMPTS or os.environ.get("PYMORGAN_NO_CITATION_POPUPS") == "1":
        return False
    key_tuple = (keys,) if isinstance(keys, str) else tuple(keys)
    token = (method_name, key_tuple)
    if token in _SHOWN_GUI_METHODS:
        return False
    _SHOWN_GUI_METHODS.add(token)

    dlg = MethodCitationDialog(parent, key_tuple, method_name)
    dlg.exec()
    if dlg.suppress_session:
        _SUPPRESS_GUI_PROMPTS = True
    return True


__all__ = [
    "MethodCitationDialog",
    "copy_citations_to_clipboard",
    "maybe_prompt_method_citation",
    "reset_gui_citation_prompts",
    "set_gui_citation_prompts",
]
