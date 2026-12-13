"""Console management utilities for GUI launchers."""

from __future__ import annotations

import os
import sys
from pathlib import Path

from pymorgan.log import get_logger

logger = get_logger(__name__)

_HICON_CACHE: dict[tuple[str, int, int], int] = {}


def hide_console() -> bool:
    """Hide the host console/terminal window on Windows if one was allocated.

    Returns True if a console window was found and hidden, False otherwise.
    Safe to call on any platform (no-op on Linux / macOS).
    """
    if sys.platform != "win32":
        return False

    try:
        import ctypes

        kernel32 = ctypes.windll.kernel32
        user32 = ctypes.windll.user32

        hwnd = kernel32.GetConsoleWindow()
        if hwnd != 0:
            # SW_HIDE = 0
            user32.ShowWindow(hwnd, 0)
            logger.debug("Host console window (hwnd=%s) hidden.", hwnd)
            return True
    except Exception as exc:
        logger.debug("Failed to hide console window: %s", exc)

    return False


def set_windows_app_id(app_id: str = "PyMORGAN.GUI") -> None:
    """Set the Windows Application User Model ID so the taskbar displays the correct icon."""
    if sys.platform == "win32":
        try:
            import ctypes

            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(app_id)
        except Exception as exc:
            logger.debug("Could not set Windows AppUserModelID: %s", exc)


def load_app_icon(ico_path: Path | str, png_path: Path | str | None = None):
    """Build a multi-resolution ``QIcon`` from a ``.ico`` and optional high-res ``.png``."""
    from PyQt6.QtCore import Qt
    from PyQt6.QtGui import QIcon, QPixmap

    ico = Path(ico_path)
    icon = QIcon(str(ico)) if ico.is_file() else QIcon()
    existing = {(s.width(), s.height()) for s in icon.availableSizes()}

    if png_path is not None:
        png = Path(png_path)
        if png.is_file():
            pix = QPixmap(str(png))
            if not pix.isNull():
                if (pix.width(), pix.height()) not in existing:
                    icon.addPixmap(pix)
                    existing.add((pix.width(), pix.height()))
                for sz in (20, 24, 40):
                    if (sz, sz) not in existing:
                        icon.addPixmap(
                            pix.scaled(
                                sz,
                                sz,
                                Qt.AspectRatioMode.KeepAspectRatio,
                                Qt.TransformationMode.SmoothTransformation,
                            )
                        )
                        existing.add((sz, sz))
    return icon


def _load_win32_hicon(ico_resolved: str, cx: int, cy: int) -> int:
    """Load and cache a Win32 ``HICON`` for the given ``.ico`` path and dimensions."""
    key = (ico_resolved, cx, cy)
    cached = _HICON_CACHE.get(key)
    if cached:
        return cached

    import ctypes
    from ctypes import wintypes

    user32 = ctypes.WinDLL("user32")
    load_image = user32.LoadImageW
    load_image.argtypes = [
        wintypes.HINSTANCE,
        wintypes.LPCWSTR,
        wintypes.UINT,
        ctypes.c_int,
        ctypes.c_int,
        wintypes.UINT,
    ]
    load_image.restype = wintypes.HANDLE
    handle = load_image(None, ico_resolved, 1, cx, cy, 0x0010)  # IMAGE_ICON, LR_LOADFROMFILE
    if handle:
        _HICON_CACHE[key] = int(handle)
        return int(handle)
    return 0


def _update_window_app_user_model_store(
    hwnd: int,
    *,
    app_id: str | None,
    relaunch_icon: str | None,
    display_name: str | None,
    clear: bool = False,
) -> None:
    """Write or clear ``PKEY_AppUserModel_*`` properties on ``hwnd`` via ``SHGetPropertyStoreForWindow``."""
    import ctypes
    from ctypes import wintypes

    class _GUID(ctypes.Structure):
        _fields_ = [
            ("Data1", wintypes.DWORD),
            ("Data2", wintypes.WORD),
            ("Data3", wintypes.WORD),
            ("Data4", ctypes.c_ubyte * 8),
        ]

    class _PROPERTYKEY(ctypes.Structure):
        _fields_ = [("fmtid", _GUID), ("pid", wintypes.DWORD)]

    class _PROPVARIANT(ctypes.Structure):
        _fields_ = [
            ("vt", wintypes.USHORT),
            ("wReserved1", wintypes.USHORT),
            ("wReserved2", wintypes.USHORT),
            ("wReserved3", wintypes.USHORT),
            ("pwszVal", wintypes.LPWSTR),
            ("pad", ctypes.c_void_p),
        ]

    iid_store = _GUID(
        0x886D8EEB, 0x8CF2, 0x4446, (ctypes.c_ubyte * 8)(0x8D, 0x02, 0xCD, 0xBA, 0x1D, 0xBD, 0xCF, 0x99)
    )
    fmtid_aum = _GUID(
        0x9F4C2855, 0x9F79, 0x4B39, (ctypes.c_ubyte * 8)(0xA8, 0xD0, 0xE1, 0xD4, 0x2D, 0xE1, 0xD5, 0xF3)
    )
    pkey_relaunch_icon = _PROPERTYKEY(fmtid_aum, 3)
    pkey_relaunch_name = _PROPERTYKEY(fmtid_aum, 4)
    pkey_app_id = _PROPERTYKEY(fmtid_aum, 5)

    shell32 = ctypes.WinDLL("shell32")
    get_store = shell32.SHGetPropertyStoreForWindow
    get_store.argtypes = [wintypes.HWND, ctypes.POINTER(_GUID), ctypes.POINTER(ctypes.c_void_p)]
    get_store.restype = ctypes.HRESULT

    store = ctypes.c_void_p()
    hr = get_store(wintypes.HWND(hwnd), ctypes.byref(iid_store), ctypes.byref(store))
    if hr != 0 or not store.value:
        return

    vtable = ctypes.cast(store, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
    set_value = ctypes.WINFUNCTYPE(
        ctypes.HRESULT, ctypes.c_void_p, ctypes.POINTER(_PROPERTYKEY), ctypes.POINTER(_PROPVARIANT)
    )(vtable[6])
    commit = ctypes.WINFUNCTYPE(ctypes.HRESULT, ctypes.c_void_p)(vtable[7])
    release = ctypes.WINFUNCTYPE(wintypes.ULONG, ctypes.c_void_p)(vtable[2])

    try:
        entries = [
            (pkey_app_id, app_id),
            (pkey_relaunch_icon, relaunch_icon),
            (pkey_relaunch_name, display_name),
        ]
        for pkey, val in entries:
            if val is None and not clear:
                continue
            pv = _PROPVARIANT()
            if clear:
                pv.vt = 0  # VT_EMPTY
            else:
                pv.vt = 31  # VT_LPWSTR
                pv.pwszVal = val
            set_value(store, ctypes.byref(pkey), ctypes.byref(pv))
        commit(store)
    finally:
        release(store)


def _stamp_hwnd_icons(
    hwnd: int,
    ico_resolved: str,
    *,
    app_id: str | None = None,
    display_name: str | None = None,
    nudge: bool = False,
) -> None:
    """Apply Win32 class/window ``HICON``s and ``AppUserModel`` property-store metadata."""
    import ctypes
    from ctypes import wintypes

    user32 = ctypes.WinDLL("user32")
    if not user32.IsWindow(wintypes.HWND(hwnd)):
        return

    cx_big, cy_big = user32.GetSystemMetrics(11), user32.GetSystemMetrics(12)  # SM_CXICON / SM_CYICON
    cx_sm, cy_sm = user32.GetSystemMetrics(49), user32.GetSystemMetrics(50)  # SM_CXSMICON / SM_CYSMICON
    h_big = _load_win32_hicon(ico_resolved, cx_big, cy_big)
    h_sm = _load_win32_hicon(ico_resolved, cx_sm, cy_sm)
    if not h_big and not h_sm:
        return

    send_msg = user32.SendMessageW
    send_msg.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
    send_msg.restype = wintypes.LPARAM

    set_class_long = getattr(user32, "SetClassLongPtrW", user32.SetClassLongW)
    set_class_long.argtypes = [wintypes.HWND, ctypes.c_int, ctypes.c_ssize_t]
    set_class_long.restype = ctypes.c_size_t

    hwnd_arg = wintypes.HWND(hwnd)
    if h_big:
        set_class_long(hwnd_arg, -14, h_big)  # GCLP_HICON
        send_msg(hwnd_arg, 0x0080, 1, h_big)  # WM_SETICON, ICON_BIG
    if h_sm:
        set_class_long(hwnd_arg, -34, h_sm)  # GCLP_HICONSM
        send_msg(hwnd_arg, 0x0080, 0, h_sm)  # WM_SETICON, ICON_SMALL

    if nudge and h_big:
        # Briefly swap a temporary CopyIcon handle so Windows 11 Explorer re-queries the taskbar button.
        tmp = user32.CopyIcon(wintypes.HANDLE(h_big))
        if tmp:
            send_msg(hwnd_arg, 0x0080, 1, tmp)
            send_msg(hwnd_arg, 0x0080, 1, h_big)
            user32.DestroyIcon(wintypes.HANDLE(tmp))

    if app_id or display_name or ico_resolved:
        _update_window_app_user_model_store(
            hwnd,
            app_id=app_id,
            relaunch_icon=f"{ico_resolved},0",
            display_name=display_name,
            clear=False,
        )


def apply_windows_taskbar_icon(
    widget,
    ico_path: Path | str,
    *,
    app_id: str | None = None,
    display_name: str | None = None,
) -> None:
    """Ensure a top-level Qt window immediately displays the right Windows taskbar icon."""
    if sys.platform != "win32":
        return
    if os.environ.get("QT_QPA_PLATFORM", "").lower() == "offscreen":
        return

    ico = Path(ico_path)
    if not ico.is_file():
        return
    ico_resolved = str(ico.resolve())

    try:
        from PyQt6.QtCore import QEvent, QObject, QTimer
        from PyQt6.QtGui import QGuiApplication

        if QGuiApplication.platformName().lower() != "windows":
            return
    except Exception:
        return

    if widget.windowIcon().isNull():
        widget.setWindowIcon(load_app_icon(ico))

    class _WinTaskbarIconFilter(QObject):
        def __init__(self, target):
            super().__init__(target)
            self._target = target

        def _apply(self, *, nudge: bool = False) -> None:
            try:
                hwnd_val = int(self._target.winId())
                _stamp_hwnd_icons(
                    hwnd_val,
                    ico_resolved,
                    app_id=app_id,
                    display_name=display_name,
                    nudge=nudge,
                )
            except Exception as exc:
                logger.debug("Windows taskbar icon stamp failed: %s", exc)

        def _post_show_nudge(self) -> None:
            try:
                from PyQt6.QtWidgets import QApplication

                if QApplication.instance() is None or not self._target.isVisible():
                    return
                self._apply(nudge=True)
            except (RuntimeError, Exception):
                pass

        def eventFilter(self, obj, event):  # noqa: N802
            if obj is self._target and event is not None:
                et = event.type()
                if et == QEvent.Type.Show:
                    self._apply(nudge=False)
                    QTimer.singleShot(80, self._post_show_nudge)
                elif et == QEvent.Type.WinIdChange:
                    self._apply(nudge=False)
                elif et == QEvent.Type.Close:
                    try:
                        hwnd_val = int(self._target.winId())
                        _update_window_app_user_model_store(
                            hwnd_val,
                            app_id=None,
                            relaunch_icon=None,
                            display_name=None,
                            clear=True,
                        )
                    except Exception as exc:
                        logger.debug("Windows property store cleanup failed: %s", exc)
            return False

    try:
        old = getattr(widget, "_win_taskbar_icon_filter", None)
        if old is not None:
            widget.removeEventFilter(old)
            old.deleteLater()
        flt = _WinTaskbarIconFilter(widget)
        widget._win_taskbar_icon_filter = flt
        widget.installEventFilter(flt)
        flt._apply(nudge=False)
    except Exception as exc:
        logger.debug("Could not install Windows taskbar icon filter: %s", exc)
