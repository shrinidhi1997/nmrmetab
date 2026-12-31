"""Runs an analysis in a separate process on behalf of a tab: progress, Cancel,
locked settings, failed files. The window only looks at a pipe ten times a second."""
from __future__ import annotations

import time

from PySide6.QtCore import QObject, QTimer, Signal
from PySide6.QtWidgets import (QAbstractButton, QAbstractSpinBox, QComboBox, QLineEdit)

from .. import errorlog, procs

RUNNING: set = set()


class ProcessRunner(QObject):
    done = Signal()

    def __init__(self, parent, fn, *args, operation, on_done, on_end=None, **kw):
        """``on_done(result)``; ``on_end(state)`` always runs last ('done' | 'cancelled' | 'error')."""
        super().__init__(parent)
        self.owner, self.operation = parent, operation
        self.on_done, self.on_end = on_done, on_end
        self.failures: list = []
        self._cancel_at = None
        self._last_news, self._warned = time.monotonic(), False
        self.win = parent.window()
        self.task = procs.start(fn, *args, operation=operation, **kw)
        RUNNING.add(self)
        errorlog.set_activity(operation)
        if hasattr(self.win, "set_busy"):
            self.win.set_busy(True, operation + "...", cursor=False)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._poll)
        self.timer.start(100)

    def cancel(self):
        if self._cancel_at is None:
            self._cancel_at = time.monotonic()
            self.task.cancel()
            if hasattr(self.win, "status"):
                self.win.status.setText("Stopping the analysis...")

    def _poll(self):
        last = None
        msgs = self.task.poll()
        now = time.monotonic()
        if msgs:
            self._last_news = now
        elif now - self._last_news > 240 and not self._warned:
            self._warned = True
            errorlog.record("No progress for 4 minutes. The analysis is still running; if this lasts, the computer is "
                            "probably short of memory - press Stop analysis, close other programs and try again.",
                            operation=self.operation, level="warning", kind="NoProgress")
            if hasattr(self.win, "status"):
                self.win.status.setText("No progress for 4 minutes - see Help > Error log")
        for m in msgs:
            if m[0] == "progress":
                last = m
            elif m[0] == "failed":
                self.failures.append(m[2])
                for fn in list(errorlog._listeners):      # written by the child; tell this window
                    fn(m[2])
            elif m[0] == "result":
                self.timer.stop()
                self._load(m[1])
                return
            elif m[0] == "cancelled":
                self._end("cancelled")
                return
            elif m[0] == "error":
                for fn in list(errorlog._listeners) if m[2] and m[2].get("pid") != _pid() else []:
                    fn(m[2])
                self._end("error")
                from .common import error_box
                error_box(self.owner, m[1] + "\n\n" + str((m[2] or {}).get("traceback", "")))
                return
        if last is not None and self._cancel_at is None and hasattr(self.win, "show_progress"):
            self.win.show_progress(*last[1:])
        if self._cancel_at is not None and time.monotonic() - self._cancel_at > 20:
            self.task.kill()
            self._end("cancelled")

    def _load(self, path):
        from .common import run_async

        def ready(res):
            try:
                self.on_done(res)
            finally:
                self._end("done")
        w = run_async(self.owner, procs.load_result, path, on_done=ready, busy_text="Loading the results...")
        w.signals.error.connect(lambda *_: self._end("error"))

    def _end(self, state):
        if self not in RUNNING:
            return
        RUNNING.discard(self)
        self.timer.stop()
        self.task.cleanup(keep_data=state == "done")
        errorlog.set_activity("")
        if hasattr(self.win, "set_busy"):
            self.win.set_busy(False, cursor=False)
        if state == "cancelled" and hasattr(self.win, "status"):
            self.win.status.setText(f"{self.operation}: stopped")
        if self.on_end:
            self.on_end(state)
        self.done.emit()


def _pid():
    import os
    return os.getpid()


def stop_all(wait_s: float = 3.0):
    """Program is closing: ask every analysis to stop, then end it."""
    for r in list(RUNNING):
        r.timer.stop()
        r.task.cancel()
    for r in list(RUNNING):
        r.task.process.join(wait_s)
        r.task.kill()
        r.task.process.join(1)
        r.task.cleanup()
        RUNNING.discard(r)


class Lock:
    """Disables every control below ``root`` except ``keep``; ``release`` restores the previous state."""

    def __init__(self, root, keep=()):
        self.items = [w for cls in (QAbstractButton, QComboBox, QAbstractSpinBox, QLineEdit)
                      for w in root.findChildren(cls) if w not in keep and w.isEnabledTo(root)]
        for w in self.items:
            w.setEnabled(False)

    def release(self):
        for w in self.items:
            try:
                w.setEnabled(True)
            except RuntimeError:
                pass
        self.items = []
