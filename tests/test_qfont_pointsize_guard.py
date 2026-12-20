"""Regression tests for Qt6 QFont point-size normalization and Ctrl+Wheel guard."""

from __future__ import annotations

import re
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest
from PyQt6.QtCore import QPoint, QPointF, Qt, qInstallMessageHandler
from PyQt6.QtGui import QFont, QWheelEvent
from PyQt6.QtWidgets import (
    QApplication,
    QPlainTextEdit,
    QTextBrowser,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from pymorgan.gui.history_dialog import ProcessingHistoryDialog
from pymorgan.gui.theme import ensure_point_size_font, install_qfont_pointsize_guard


@contextmanager
def _capture_qt_messages():
    messages: list[str] = []

    def _handler(_mode, _context, message: str) -> None:
        messages.append(message)

    previous = qInstallMessageHandler(_handler)
    try:
        yield messages
    finally:
        qInstallMessageHandler(previous)


def _assert_no_setpointsize_warning(messages: list[str]) -> None:
    hits = [m for m in messages if "QFont::setPointSize" in m]
    assert not hits, f"Unexpected QFont::setPointSize Qt warning(s): {hits}"


def _make_ctrl_wheel_event(delta_y: int) -> QWheelEvent:
    return QWheelEvent(
        QPointF(10.0, 10.0),
        QPointF(10.0, 10.0),
        QPoint(0, 0),
        QPoint(0, delta_y),
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.ControlModifier,
        Qt.ScrollPhase.NoScrollPhase,
        False,
    )


def test_ensure_point_size_font_converts_pixel_font(qapp):
    px_font = QFont()
    px_font.setPixelSize(12)
    assert px_font.pointSize() == -1
    assert px_font.pointSizeF() == -1.0

    with _capture_qt_messages() as messages:
        norm = ensure_point_size_font(px_font, dpi=96.0)
        assert norm.pointSizeF() == pytest.approx(9.0)
        assert norm.pointSize() == 9
        assert norm.pixelSize() == -1
        # Original font is not mutated.
        assert px_font.pixelSize() == 12
        assert px_font.pointSize() == -1

        # Cloning and re-applying point size must emit no Qt warning.
        cloned = QFont(norm)
        cloned.setPointSize(cloned.pointSize())

        # Default DPI path also yields a valid positive point size.
        norm_default = ensure_point_size_font(px_font)
        assert norm_default.pointSizeF() > 0

    _assert_no_setpointsize_warning(messages)


def test_ensure_point_size_font_preserves_point_font_and_edge_cases(qapp):
    pt_font = QFont()
    pt_font.setPointSizeF(11.5)
    norm_pt = ensure_point_size_font(pt_font)
    assert norm_pt.pointSizeF() == pytest.approx(11.5)
    assert norm_pt is not pt_font

    tiny_px = QFont()
    tiny_px.setPixelSize(1)
    assert ensure_point_size_font(tiny_px, dpi=300.0).pointSizeF() >= 1.0

    # A default-constructed QFont may already be point-sized; test fallback explicitly
    # via a pixel-mode font whose size is converted or negative/zero fallback behavior.
    fallback_font = QFont()
    fallback_font.setPixelSize(12)
    assert ensure_point_size_font(fallback_font, fallback_pt=10.5, dpi=96.0).pointSizeF() == 9.0


def test_install_qfont_pointsize_guard_normalizes_app_font_and_is_idempotent(qapp):
    orig_font = QFont(qapp.font())
    try:
        px_font = QFont(orig_font)
        px_font.setPixelSize(12)
        qapp.setFont(px_font)
        assert qapp.font().pointSize() == -1

        with _capture_qt_messages() as messages:
            install_qfont_pointsize_guard(qapp)
            first_guard = getattr(qapp, "_pymorgan_qfont_wheel_guard", None)
            assert first_guard is not None
            assert qapp.font().pointSize() > 0
            assert qapp.font().pointSizeF() > 0

            install_qfont_pointsize_guard(qapp)
            assert getattr(qapp, "_pymorgan_qfont_wheel_guard", None) is first_guard

        _assert_no_setpointsize_warning(messages)
    finally:
        qapp.setFont(orig_font)


@pytest.mark.parametrize("editor_cls", [QTextEdit, QTextBrowser, QPlainTextEdit])
def test_ctrl_wheel_on_text_editors_normal_pt_style_floors_without_warning(qapp, editor_cls):
    install_qfont_pointsize_guard(qapp)
    widget = editor_cls()
    try:
        widget.setStyleSheet("font-size: 9pt;")
        widget.setPlainText("Sample spectroscopy log text.")
        widget.show()
        qapp.processEvents()

        with _capture_qt_messages() as messages:
            QApplication.sendEvent(widget.viewport(), _make_ctrl_wheel_event(120))
            for _ in range(20):
                QApplication.sendEvent(widget.viewport(), _make_ctrl_wheel_event(-120))
            qapp.processEvents()

        assert widget.font().pointSizeF() >= 6.0
        _assert_no_setpointsize_warning(messages)
    finally:
        widget.close()


@pytest.mark.parametrize("editor_cls", [QTextEdit, QTextBrowser, QPlainTextEdit])
def test_ctrl_wheel_on_text_editors_under_px_parent_qss_emits_no_warning(qapp, editor_cls):
    install_qfont_pointsize_guard(qapp)
    parent = QWidget()
    layout = QVBoxLayout(parent)
    widget = editor_cls(parent)
    layout.addWidget(widget)
    try:
        parent.setStyleSheet("font-size: 12px;")
        widget.setPlainText("Inherited pixel font-size QSS test.")
        parent.show()
        qapp.processEvents()

        with _capture_qt_messages() as messages:
            QApplication.sendEvent(widget.viewport(), _make_ctrl_wheel_event(120))
            for _ in range(20):
                QApplication.sendEvent(widget.viewport(), _make_ctrl_wheel_event(-120))
            qapp.processEvents()

        _assert_no_setpointsize_warning(messages)
    finally:
        parent.close()


@pytest.mark.parametrize("editor_cls", [QTextEdit, QTextBrowser, QPlainTextEdit])
def test_ctrl_wheel_upgrades_direct_pixel_font_on_editor(qapp, editor_cls):
    install_qfont_pointsize_guard(qapp)
    widget = editor_cls()
    try:
        px_font = QFont()
        px_font.setPixelSize(12)
        widget.setFont(px_font)
        widget.setPlainText("Direct pixel QFont test.")
        widget.show()
        qapp.processEvents()

        assert widget.font().pointSize() == -1

        with _capture_qt_messages() as messages:
            QApplication.sendEvent(widget.viewport(), _make_ctrl_wheel_event(120))
            for _ in range(20):
                QApplication.sendEvent(widget.viewport(), _make_ctrl_wheel_event(-120))
            qapp.processEvents()

        assert widget.font().pointSizeF() >= 6.0
        _assert_no_setpointsize_warning(messages)
    finally:
        widget.close()


def test_history_dialog_uses_point_sized_monospace_font(qapp):
    install_qfont_pointsize_guard(qapp)
    dummy = SimpleNamespace(
        source=None,
        history=[],
        can_undo=False,
        can_redo=False,
        to_python_script=lambda: "# sample script",
    )
    with _capture_qt_messages() as messages:
        dlg = ProcessingHistoryDialog(dummy)
        try:
            assert dlg.params_view.font().pointSizeF() > 0
            assert dlg.script_preview.font().pointSizeF() > 0
        finally:
            dlg.close()

    _assert_no_setpointsize_warning(messages)


def test_gui_sources_have_no_font_size_px_rules():
    gui_root = Path(__file__).resolve().parents[1] / "src" / "pymorgan" / "gui"
    pattern = re.compile(r"font-size\s*:\s*\d+(?:\.\d+)?\s*px\b", re.IGNORECASE)
    offenders: list[str] = []
    for path in sorted(gui_root.rglob("*")):
        if path.suffix not in {".py", ".ui"} or not path.is_file():
            continue
        text = path.read_text(encoding="utf-8")
        for lineno, line in enumerate(text.splitlines(), start=1):
            if pattern.search(line):
                rel = path.relative_to(gui_root.parents[2])
                offenders.append(f"{rel}:{lineno}: {line.strip()}")
    assert not offenders, "Found remaining pixel font-size rules in GUI files:\n" + "\n".join(
        offenders
    )
