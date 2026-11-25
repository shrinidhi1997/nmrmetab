# PyInstaller spec: nmrmetab.exe (desktop app) + nmrmetab-cli.exe (console), one folder.
# Build:  pyinstaller packaging/nmrmetab.spec --noconfirm
import os
from PyInstaller.utils.hooks import collect_data_files, collect_submodules

root = os.path.abspath(os.path.join(SPECPATH, ".."))
icon = os.path.join(SPECPATH, "nmrmetab.ico")
datas = collect_data_files("nmrmetab", includes=["data/*"])
datas += collect_data_files("pyqtgraph", includes=["**/*.png", "**/*.svg"])
hidden = (collect_submodules("nmrmetab") + collect_submodules("nmrglue")
          + ["sklearn.utils._typedefs", "sklearn.neighbors._partition_nodes",
             "statsmodels.stats.multitest", "statsmodels.stats.multicomp",
             "scipy.special.cython_special", "matplotlib.backends.backend_qtagg"])
excludes = ["tkinter", "PyQt5", "PyQt6", "IPython", "jupyter", "notebook", "pytest",
            "PySide6.QtWebEngineCore", "PySide6.Qt3DCore", "PySide6.QtQuick", "PySide6.QtQml"]

gui = Analysis([os.path.join(SPECPATH, "nmrmetab_gui.py")], pathex=[os.path.join(root, "src")],
               datas=datas, hiddenimports=hidden, excludes=excludes)
cli = Analysis([os.path.join(SPECPATH, "nmrmetab_cli.py")], pathex=[os.path.join(root, "src")],
               datas=datas, hiddenimports=hidden, excludes=excludes)
gui_exe = EXE(PYZ(gui.pure), gui.scripts, [], exclude_binaries=True, name="nmrmetab",
              console=False, icon=icon if os.path.exists(icon) else None)
cli_exe = EXE(PYZ(cli.pure), cli.scripts, [], exclude_binaries=True, name="nmrmetab-cli",
              console=True, icon=icon if os.path.exists(icon) else None)
coll = COLLECT(gui_exe, gui.binaries, gui.datas, cli_exe, cli.binaries, cli.datas,
               strip=False, upx=False, name="nmrmetab")
