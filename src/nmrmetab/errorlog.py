"""Error log: what went wrong, during which operation, on which file, and where
in the code. Standard library only (imported before the scientific stack).

Two files in ``~/.nmrmetab/logs`` (override: ``NMRMETAB_LOG_DIR``):

* ``errors.jsonl`` - one JSON record per error (time, level, operation, item,
  type, message, source file:line, traceback, process, version);
* ``app.log`` - running text log (rotating).

Everything stays on this computer. ``nmrmetab errors`` prints the log; the
desktop app shows it under Help > Error log."""
from __future__ import annotations

import faulthandler
import json
import logging
import logging.handlers
import os
import platform
import sys
import threading
import time
import traceback
from pathlib import Path

log = logging.getLogger("nmrmetab")
LEVELS = ("error", "freeze", "crash", "warning")
MAX_BYTES = 3_000_000
_listeners: list = []
_lock = threading.Lock()
_state = {"process": "script", "session": None, "crash_fh": None, "installed": False, "activity": ""}


def log_dir() -> Path:
    d = Path(os.environ.get("NMRMETAB_LOG_DIR") or Path.home() / ".nmrmetab" / "logs")
    d.mkdir(parents=True, exist_ok=True)
    return d


def records_file() -> Path:
    return log_dir() / "errors.jsonl"


def _version() -> str:
    try:
        from . import __version__
        return __version__
    except Exception:
        return ""


def _source(frames) -> str:
    """'module.py:123 in function' of the innermost frame that belongs to
    nmrmetab (the place to look at), plus the library frame that raised it."""
    if not frames:
        return ""
    def fmt(f):
        return f"{Path(f.filename).name}:{f.lineno} in {f.name}"
    own = [f for f in frames if "nmrmetab" in Path(f.filename).parts or
           f.filename.replace("\\", "/").startswith("nmrmetab/")]
    last = frames[-1]
    if own and own[-1] is not last:
        return f"{fmt(own[-1])}  (raised in {fmt(last)})"
    return fmt(own[-1] if own else last)


def add_listener(fn):
    """``fn(record)`` is called for every new record, in the thread that logged it."""
    _listeners.append(fn)


def remove_listener(fn):
    if fn in _listeners:
        _listeners.remove(fn)


def set_activity(text: str):
    """Remember what the program is doing; stored with freezes and crashes."""
    _state["activity"] = str(text or "")
    if _state["session"]:
        try:
            _state["session"].write_text(json.dumps({"pid": os.getpid(), "started": _state.get("started"),
                                                     "activity": _state["activity"]}), encoding="utf-8")
        except OSError:
            pass


def record(error, operation: str = "", item: str = "", level: str = "error", tb_text: str | None = None,
           source: str | None = None, kind: str | None = None) -> dict:
    """Store one error. ``error``: exception or message. Never raises."""
    rec = {}
    try:
        if isinstance(error, BaseException):
            frames = traceback.extract_tb(error.__traceback__)
            kind = kind or type(error).__name__
            msg = str(error) or kind
            tb_text = tb_text or "".join(traceback.format_exception(type(error), error, error.__traceback__))
            source = source or _source(frames)
        else:
            msg = str(error)
        rec = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "level": level, "operation": operation or _state["activity"],
               "item": str(item or ""), "type": kind or level, "message": msg, "source": source or "",
               "traceback": tb_text or "", "process": _state["process"], "pid": os.getpid(), "version": _version()}
        with _lock:
            f = records_file()
            if f.exists() and f.stat().st_size > MAX_BYTES:
                f.replace(f.with_name("errors.old.jsonl"))
            with open(f, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        log.log(logging.WARNING if level == "warning" else logging.ERROR, "%s%s%s: %s  [%s]",
                rec["operation"], " - " if rec["operation"] and item else "", item, msg.split("\n")[0], rec["source"])
    except Exception:
        pass
    for fn in list(_listeners):
        try:
            fn(rec)
        except Exception:
            pass
    return rec


def read_records(limit: int | None = None, level: str | None = None) -> list[dict]:
    """Stored records, newest first (damaged lines are skipped)."""
    out = []
    try:
        for line in records_file().read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if isinstance(r, dict) and (level is None or r.get("level") == level):
                out.append(r)
    except OSError:
        pass
    out.reverse()
    return out[:limit] if limit else out


def clear():
    with _lock:
        for n in ("errors.jsonl", "errors.old.jsonl"):
            (log_dir() / n).unlink(missing_ok=True)


def report_text(records) -> str:
    """Readable report of some records (for an e-mail or a bug report)."""
    records = [records] if isinstance(records, dict) else list(records)
    head = f"nmrmetab {_version()} - Python {sys.version.split()[0]} - {platform.platform()}\n"
    parts = []
    for r in records:
        parts.append("\n".join([f"[{r.get('time', '')}] {r.get('level', '').upper()}  {r.get('type', '')}: {r.get('message', '')}",
                                f"  during : {r.get('operation', '')}", f"  file   : {r.get('item', '')}",
                                f"  source : {r.get('source', '')}",
                                f"  process: {r.get('process', '')} (version {r.get('version', '')})",
                                r.get("traceback", "").rstrip()]))
    return head + "\n" + "\n\n".join(parts) + "\n"


# ------------------------------------------------------------------ installation
def _pid_alive(pid: int) -> bool:
    if sys.platform.startswith("win"):
        import ctypes
        k = ctypes.windll.kernel32
        h = k.OpenProcess(0x1000, False, int(pid))
        if not h:
            return False
        code = ctypes.c_ulong()
        k.GetExitCodeProcess(h, ctypes.byref(code))
        k.CloseHandle(h)
        return code.value == 259
    try:
        os.kill(int(pid), 0)
        return True
    except OSError:
        return False


def _check_previous_sessions():
    """A session file left by a dead process = the program crashed or was closed
    by Windows ("Not responding"); turn it into a record."""
    for f in log_dir().glob("session-*.json"):
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            d = {}
        pid = d.get("pid") or f.stem.split("-")[-1]
        try:
            if _pid_alive(int(pid)):
                continue
        except ValueError:
            pass
        crash = f.with_name(f"crash-{pid}.log")
        dump = ""
        try:
            dump = crash.read_text(encoding="utf-8", errors="replace")[-6000:]
            crash.unlink()
        except OSError:
            pass
        record(f"The previous session (started {d.get('started', '?')}) ended without closing normally: it crashed, "
               "was ended in Task Manager, or was closed by Windows while not responding.",
               operation=d.get("activity", ""), level="crash", kind="UncleanExit", tb_text=dump)
        try:
            f.unlink()
        except OSError:
            pass


def install(process: str = "gui", session: bool = False):
    """Catch everything that would otherwise be lost: uncaught exceptions in any
    thread, native crashes, and (``session``) sessions that never ended."""
    _state["process"] = process
    if _state["installed"]:
        return
    _state["installed"] = True
    try:
        h = logging.handlers.RotatingFileHandler(log_dir() / ("app.log" if process == "gui" else f"{process}.log"),
                                                 maxBytes=1_000_000, backupCount=2, encoding="utf-8", delay=True)
        h.setFormatter(logging.Formatter("%(asctime)s %(process)d %(levelname)s %(message)s"))
        log.addHandler(h)
        if log.level == logging.NOTSET:
            log.setLevel(logging.INFO)
    except OSError:
        pass
    every = os.environ.get("NMRMETAB_TRACE_S")       # diagnostics: write what this process does every n seconds
    if every:
        try:
            _state["trace_fh"] = open(log_dir() / f"trace-{process}-{os.getpid()}.log", "w", encoding="utf-8")
            faulthandler.dump_traceback_later(float(every), repeat=True, file=_state["trace_fh"])
        except (OSError, ValueError):
            pass
    old = sys.excepthook

    def hook(tp, exc, tb):
        if not issubclass(tp, KeyboardInterrupt):
            record(exc.with_traceback(tb), operation=_state["activity"] or "user interface")
        if sys.stderr is not None:
            old(tp, exc, tb)

    def thook(a):
        if a.exc_type is not SystemExit and a.exc_value is not None:
            record(a.exc_value, operation=f"background thread {getattr(a.thread, 'name', '')}")

    sys.excepthook = hook
    threading.excepthook = thook
    if session:
        try:
            _check_previous_sessions()
            _state["started"] = time.strftime("%Y-%m-%d %H:%M:%S")
            _state["session"] = log_dir() / f"session-{os.getpid()}.json"
            set_activity("")
            _state["crash_fh"] = open(log_dir() / f"crash-{os.getpid()}.log", "w", encoding="utf-8")
            faulthandler.enable(_state["crash_fh"])
        except Exception:
            pass


def end_session():
    """Normal exit: remove the session marker."""
    f, fh = _state["session"], _state["crash_fh"]
    _state["session"] = _state["crash_fh"] = None
    try:
        if fh:
            faulthandler.disable()
            fh.close()
        if f:
            f.unlink(missing_ok=True)
            f.with_name(f"crash-{os.getpid()}.log").unlink(missing_ok=True)
    except OSError:
        pass


class FreezeWatchdog(threading.Thread):
    """Records where the main thread is stuck when it stops answering.

    The user interface calls ``beat()`` from a timer; after ``limit_s`` without a
    beat one 'freeze' record with the main thread's stack is written."""

    def __init__(self, limit_s: float = 5.0):
        super().__init__(daemon=True, name="freeze-watchdog")
        self.limit = limit_s
        self.last = time.monotonic()
        self.main = threading.main_thread().ident
        self._halt = threading.Event()
        self.frozen_since = None
        self.count = 0

    def beat(self):
        if self.frozen_since is not None:
            log.warning("the window answers again after %.0f s", time.monotonic() - self.frozen_since)
            self.frozen_since = None
        self.last = time.monotonic()

    def stop(self):
        self._halt.set()

    def run(self):
        prev = time.monotonic()
        while not self._halt.wait(0.5):
            now = time.monotonic()
            if now - prev > 3:            # this thread slept too: computer suspended, not a freeze
                self.last = now
            prev = now
            if self.frozen_since is None and now - self.last > self.limit:
                self.frozen_since = self.last
                self.count += 1
                fr = sys._current_frames().get(self.main)
                frames = traceback.extract_stack(fr) if fr is not None else []
                record(f"The window did not respond for more than {self.limit:g} s", level="freeze",
                       kind="NotResponding", source=_source(frames), tb_text="".join(traceback.format_list(frames)))
