"""Console entry point for nmrmetab-cli.exe (same commands as `nmrmetab`)."""
import multiprocessing
import sys

if __name__ == "__main__":
    multiprocessing.freeze_support()
    from nmrmetab.cli import main
    sys.exit(main())
