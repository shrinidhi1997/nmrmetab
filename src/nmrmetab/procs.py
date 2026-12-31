"""Run a long analysis in its own process, so the desktop window can never be
blocked by it (Python threads share one interpreter lock with the window), and a
crash or lack of memory in the analysis cannot take the program down.

``start(fn, *args, **kw)`` - ``fn`` must be importable (top level) and accept
``ctl``: a :class:`Control` with ``progress(i, n, text)``, ``failed(item, exc)``
and ``cancelled()``. No GUI code here."""
from __future__ import annotations

import atexit
import contextlib
import multiprocessing as mp
import os
import pickle
import shutil
import tempfile
import traceback
from pathlib import Path


class Cancelled(Exception):
    """The user stopped the analysis."""


class Control:
    def __init__(self, conn=None, event=None, operation="", folder=None):
        self._conn, self._event, self.operation, self.folder = conn, event, operation, folder
        self.failures: list[dict] = []

    def _send(self, *msg):
        if self._conn is not None:
            try:
                self._conn.send(msg)
            except (OSError, ValueError):       # window closed
                raise Cancelled() from None

    def progress(self, i, n, text=""):
        self.check()
        self._send("progress", int(i), int(n), str(text))

    def failed(self, item, exc):
        """One file failed: log it with its source and carry on with the others.
        ``exc``: exception, or a record made in a worker process."""
        from . import errorlog
        rec = exc if isinstance(exc, dict) else errorlog.record(exc, operation=self.operation, item=item)
        self.failures.append(rec)
        self._send("failed", str(item), rec)

    def cancelled(self) -> bool:
        if self._event is not None and self._event.is_set():
            return True
        parent = mp.parent_process()
        return self._conn is not None and parent is not None and not parent.is_alive()

    def check(self):
        if self.cancelled():
            raise Cancelled()


def _child(conn, event, folder, operation, fn, args, kw):
    from . import errorlog
    errorlog.install("worker")
    errorlog.set_activity(operation)
    ctl = Control(conn, event, operation, folder)
    try:
        res = fn(*args, ctl=ctl, **kw)
        ctl.check()
        out = Path(folder) / "result.pkl"
        with open(out, "wb") as fh:
            pickle.dump(res, fh, protocol=pickle.HIGHEST_PROTOCOL)
        conn.send(("result", str(out)))
    except Cancelled:
        try:
            conn.send(("cancelled",))
        except (OSError, ValueError):
            pass
    except BaseException as exc:
        rec = errorlog.record(exc, operation=operation)
        try:
            conn.send(("error", f"{type(exc).__name__}: {exc}", rec or {"traceback": traceback.format_exc()}))
        except (OSError, ValueError):
            pass
    finally:
        conn.close()


@contextlib.contextmanager
def one_thread_env():
    """Children started inside use one maths thread each: the analysis gains nothing from
    12 BLAS threads per process, but each thread reserves memory."""
    names = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
    old = {n: os.environ.get(n) for n in names}
    os.environ.update({n: "1" for n in names})
    try:
        yield
    finally:
        for n, v in old.items():
            if v is None:
                os.environ.pop(n, None)
            else:
                os.environ[n] = v


class Task:
    """Handle of a running analysis process. ``poll()`` never blocks."""

    def __init__(self, fn, args, kw, operation=""):
        ctx = mp.get_context("spawn")
        self.operation = operation
        self.folder = tempfile.mkdtemp(prefix=f"nmrmetab_{os.getpid()}_")
        self._conn, child = ctx.Pipe(duplex=False)
        self._event = ctx.Event()
        self.process = ctx.Process(target=_child, args=(child, self._event, self.folder, operation, fn, args, kw),
                                   name="nmrmetab-analysis", daemon=False)
        with one_thread_env():
            self.process.start()
        child.close()
        self.ended = False

    def poll(self, limit: int = 200) -> list[tuple]:
        """Messages since the last call: ('progress', i, n, text), ('failed', item, record),
        ('result', path), ('cancelled',), ('error', message, record)."""
        out = []
        try:
            while len(out) < limit and self._conn.poll():
                out.append(self._conn.recv())
        except (EOFError, OSError):
            if not self.ended and not any(m[0] in ("result", "cancelled", "error") for m in out):
                out.append(self._died())
        if any(m[0] in ("result", "cancelled", "error") for m in out):
            self.ended = True
        return out

    def _died(self):
        self.process.join(2)
        code = self.process.exitcode
        if self._event.is_set():
            return ("cancelled",)
        from . import errorlog
        msg = (f"The analysis process stopped unexpectedly (exit code {code}) - most often the computer ran out of "
               "memory. Close other programs or analyse fewer files at once.")
        return ("error", msg, errorlog.record(msg, operation=self.operation, kind="ProcessDied"))

    def cancel(self):
        self._event.set()

    def kill(self):
        if self.process.is_alive():
            self.process.terminate()

    def cleanup(self, keep_data=False):
        """``keep_data``: the shown runs still use their files in the folder; it is
        removed when the program ends (or, if still in use then, at the next start)."""
        try:
            self._conn.close()
        except OSError:
            pass
        if keep_data:
            Path(self.folder, "result.pkl").unlink(missing_ok=True)
            _KEPT.append(self.folder)
        else:
            shutil.rmtree(self.folder, ignore_errors=True)


def start(fn, *args, operation="", **kw) -> Task:
    return Task(fn, args, kw, operation)


def load_result(path):
    """Result written by our own child process into our own temporary folder."""
    with open(path, "rb") as fh:
        return pickle.load(fh)


_KEPT: list = []


@atexit.register
def _remove_kept():
    for f in _KEPT:
        shutil.rmtree(f, ignore_errors=True)


def remove_stale_folders():
    """Delete result folders left in the temporary directory by sessions that have ended."""
    from .errorlog import _pid_alive
    for f in Path(tempfile.gettempdir()).glob("nmrmetab_*_*"):
        pid = f.name.split("_")[1]
        if f.is_dir() and pid.isdigit() and not _pid_alive(int(pid)):
            shutil.rmtree(f, ignore_errors=True)


def n_free_disk_gb(folder) -> float:
    try:
        return shutil.disk_usage(folder).free / 1e9
    except OSError:
        return 0.0


def free_memory_gb() -> float | None:
    try:
        if os.name == "nt":
            import ctypes

            class MS(ctypes.Structure):
                _fields_ = [("n", ctypes.c_ulong), ("load", ctypes.c_ulong)] + \
                           [(k, ctypes.c_ulonglong) for k in ("tot", "avail", "tp", "ap", "tv", "av", "ae")]
            m = MS()
            m.n = ctypes.sizeof(MS)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
            return m.avail / 1e9
        return os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / 1e9
    except Exception:
        return None


def n_workers(n_items: int, gb_each: float = 1.5, most: int = 4) -> int:
    """Processes that fit in the free memory (a 20,000-scan run needs up to 1.5 GB), leaving 1 GB and half the cores to the user."""
    free = free_memory_gb()
    by_mem = most if free is None else int((free - 1.0) // gb_each)
    return max(1, min(n_items, most, max(1, (os.cpu_count() or 2) // 2), by_mem))
