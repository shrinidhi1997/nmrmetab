"""Entry point used by PyInstaller to build nmrmetab.exe (desktop app)."""
import multiprocessing
import sys

if __name__ == "__main__":
    multiprocessing.freeze_support()
    from nmrmetab.gui.launch import main
    sys.exit(main())
