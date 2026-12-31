"""Light-weight start-up: shows the window icon and a splash screen at once,
then imports the (heavy) scientific stack and builds the main window.

Kept free of numpy/scipy/pandas imports so the splash appears within a second
even on a cold start (first launch after boot, antivirus scanning the files).
Files given on the command line (or dropped on the exe / its shortcut) are
opened after start-up."""
from __future__ import annotations

import sys
from importlib import resources

APP_ID = "nmrmetab.desktop.app"


def _set_app_id():
    """Own taskbar identity on Windows - otherwise the window can be grouped
    under (and shown with the icon of) python.exe / pythonw.exe."""
    if sys.platform.startswith("win"):
        try:
            import ctypes
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(APP_ID)
        except Exception:
            pass


def app_icon():
    from PySide6.QtGui import QIcon
    icon = QIcon()
    data = resources.files("nmrmetab") / "data"
    for name in ("nmrmetab.ico", "icon.png"):
        try:
            p = data / name
            if p.is_file():
                icon.addFile(str(p))
        except Exception:
            pass
    return icon


def _splash(app):
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QColor, QFont, QPainter, QPixmap
    from PySide6.QtWidgets import QSplashScreen
    pm = QPixmap(460, 230)
    pm.fill(QColor("#F8F7F4"))
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing)
    p.setPen(QColor("#C4A478"))
    p.drawRoundedRect(1, 1, 457, 227, 14, 14)
    ic = app_icon().pixmap(96, 96)
    p.drawPixmap(28, 64, ic)
    p.setPen(QColor("#76552A"))
    f = QFont("Segoe UI", 24)
    f.setBold(True)
    p.setFont(f)
    p.drawText(144, 100, "nmrmetab")
    p.setPen(QColor("#6E6457"))
    p.setFont(QFont("Segoe UI", 10))
    try:
        from .. import __version__
    except Exception:
        __version__ = ""
    p.drawText(146, 126, f"NMR and GC-MS metabolomics   {__version__}")
    p.end()
    sp = QSplashScreen(pm, Qt.WindowStaysOnTopHint)
    sp.setWindowIcon(app_icon())
    sp.show()
    sp.showMessage("Loading the scientific libraries...", Qt.AlignBottom | Qt.AlignRight, QColor("#6E6457"))
    app.processEvents()
    return sp


def main(argv=None) -> int:
    argv = list(argv if argv is not None else sys.argv)
    _set_app_id()
    from .. import errorlog
    errorlog.install("gui", session=True)
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication(argv)
    app.setApplicationName("nmrmetab")
    app.setOrganizationName("nmrmetab")
    app.setWindowIcon(app_icon())
    splash = None
    try:
        splash = _splash(app)
    except Exception:
        pass
    from .app import main as app_main
    files = [a for a in argv[1:] if not a.startswith("-")]
    return app_main(splash=splash, files=files)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
