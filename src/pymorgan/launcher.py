"""PyMORGAN startup launcher.

Provides the smart entrypoint that checks whether the TeX Gyre Heros fonts
have been installed in Matplotlib. On the very first run, it installs them
automatically without requiring manual user setup; on all subsequent runs,
the check completes in fractions of a millisecond and launches the GUI directly.
"""

from __future__ import annotations

import sys

from .fonts import are_fonts_installed, install_fonts_twice

install_fonts = install_fonts_twice


def main(argv: list[str] | None = None) -> int:
    """Run font check-and-install on first run, then launch the PyMORGAN GUI."""
    if getattr(sys, "frozen", False):
        import multiprocessing

        multiprocessing.freeze_support()
    args = list(argv) if argv is not None else sys.argv[1:]
    if getattr(sys, "frozen", False) and args and args[0] in ("-m", "-c"):
        return 2
    if args and args[0] == "batch":
        from .batch import cli_main as batch_cli_main

        return batch_cli_main(args[1:])
    if "--install-fonts" in args:
        install_fonts(quiet=False)
        return 0

    try:
        from .gui.console import hide_console, set_windows_app_id

        set_windows_app_id("PyMORGAN.GUI")
        if are_fonts_installed():
            hide_console()
    except Exception:
        pass

    if not are_fonts_installed():
        print("[PyMORGAN] First-time startup: TeX Gyre Heros fonts not detected.")
        print("[PyMORGAN] Automatically configuring fonts into Matplotlib (2 passes)...")
        try:
            install_fonts(quiet=False)
            print("[PyMORGAN] Font configuration complete.\n")
        except Exception as exc:
            print(f"[PyMORGAN] Warning: font installation failed ({exc}). Continuing...\n")

    from .gui.app import main as gui_main

    return gui_main(argv)


if __name__ == "__main__":
    sys.exit(main())
