"""Desktop and Start-menu shortcuts for the app (Windows).

The Windows build is a folder (nmrmetab.exe + _internal\\). Copying only the
exe elsewhere breaks it, so users get real shortcuts instead. Created with the
WScript.Shell COM object through PowerShell (no extra Python packages)."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def _target() -> tuple[str, str, str, str]:
    """(target, arguments, working dir, icon) for the running installation."""
    if getattr(sys, "frozen", False):
        exe = Path(sys.executable)
        return str(exe), "", str(exe.parent), f"{exe},0"
    pyw = Path(sys.executable).with_name("pythonw.exe")
    exe = pyw if pyw.exists() else Path(sys.executable)
    from importlib import resources
    ico = resources.files("nmrmetab") / "data" / "nmrmetab.ico"
    return str(exe), "-m nmrmetab.gui.launch", str(Path.home()), str(ico)


def _ps_quote(s: str) -> str:
    return "'" + s.replace("'", "''") + "'"


def create_shortcuts(desktop: bool = True, start_menu: bool = True) -> list[Path]:
    if not sys.platform.startswith("win"):
        raise OSError("shortcuts are only created on Windows")
    target, args, wd, icon = _target()
    folders = []
    if desktop:
        folders.append("[Environment]::GetFolderPath('Desktop')")
    if start_menu:
        folders.append("[Environment]::GetFolderPath('Programs')")
    script = ["$ws = New-Object -ComObject WScript.Shell"]
    for i, f in enumerate(folders):
        script += [f"$p{i} = Join-Path ({f}) 'nmrmetab.lnk'",
                   f"$s = $ws.CreateShortcut($p{i})",
                   f"$s.TargetPath = {_ps_quote(target)}",
                   f"$s.Arguments = {_ps_quote(args)}",
                   f"$s.WorkingDirectory = {_ps_quote(wd)}",
                   f"$s.IconLocation = {_ps_quote(icon)}",
                   "$s.Description = 'nmrmetab - NMR and GC-MS metabolomics'",
                   "$s.Save()",
                   f"Write-Output $p{i}"]
    r = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", "; ".join(script)],
                       capture_output=True, text=True, timeout=60, creationflags=0x08000000)
    if r.returncode != 0:
        raise OSError((r.stderr or r.stdout).strip()[:500])
    return [Path(line.strip()) for line in r.stdout.splitlines() if line.strip().lower().endswith(".lnk")]
