"""Download published experimental data from public repositories (MetaboLights, Zenodo).

``describe(ref)`` gives title, licence and files; ``download(ref, dest, patterns)`` fetches
the chosen files with resume, checks the published MD5 where there is one, and records the
source, licence, size and SHA-256 of every file in ``SOURCES.csv`` next to the data, so the
data can be cited. Standard library only; no GUI imports. ``ref`` is ``MTBLS123``,
``zenodo:123`` (or a Zenodo / MetaboLights address).
"""
from __future__ import annotations

import csv
import datetime
import fnmatch
import hashlib
import http.client
import json
import logging
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path, PurePosixPath

log = logging.getLogger("nmrmetab")

MTBLS_FTP = "https://ftp.ebi.ac.uk/pub/databases/metabolights/studies/public/"
MTBLS_SEARCH = "https://www.ebi.ac.uk/ebisearch/ws/rest/metabolights"
ZENODO = "https://zenodo.org/api/records"
AGENT = {"User-Agent": "python-urllib"}
_UNIT = {"": 1, "K": 1024, "M": 1024 ** 2, "G": 1024 ** 3}
_manifest_lock = threading.Lock()
MANIFEST = "SOURCES.csv"


@dataclass
class RemoteFile:
    name: str               # path inside the study
    url: str
    size: int = 0           # bytes; approximate for MetaboLights
    md5: str = ""


@dataclass
class Dataset:
    ref: str
    title: str = ""
    licence: str = ""
    doi: str = ""
    url: str = ""
    files: list = field(default_factory=list)

    @property
    def size(self) -> int:
        return sum(f.size for f in self.files)

    def select(self, patterns=None) -> list:
        """Files whose path or name matches one of the ``*``/``?`` patterns (all without)."""
        if not patterns:
            return list(self.files)
        pats = [patterns] if isinstance(patterns, str) else list(patterns)
        return [f for f in self.files if any(fnmatch.fnmatch(x.lower(), p.lower()) for p in pats
                                             for x in (f.name, PurePosixPath(f.name).name))]


class ChecksumError(OSError):
    pass


def _open(url, headers=None, timeout=60):
    if not url.startswith("https://"):
        raise ValueError(f"only https downloads are allowed: {url}")
    return urllib.request.urlopen(urllib.request.Request(url, headers={**AGENT, **(headers or {})}), timeout=timeout)


def _text(url, timeout=60) -> str:
    for k in range(3):
        try:
            with _open(url, timeout=timeout) as r:
                return r.read().decode("utf-8", "replace")
        except urllib.error.HTTPError as exc:
            if exc.code < 500 or k == 2:
                raise
        except OSError:
            if k == 2:
                raise
        time.sleep(2 * (k + 1))
    return ""


def parse_ref(ref: str) -> tuple[str, str]:
    s = str(ref).strip()
    m = re.search(r"MTBLS\d+", s, re.I)
    if m:
        return "metabolights", m[0].upper()
    m = re.search(r"zenodo\D*(\d+)\s*/?$", s, re.I)
    if m:
        return "zenodo", m[1]
    raise ValueError(f"not a MetaboLights or Zenodo reference: {ref!r} (use MTBLS123 or zenodo:123)")


def _listing(url) -> list[tuple[str, str]]:
    """(href, size text) rows of an Apache directory index, children only."""
    rows = re.findall(r'href="([^"?]+)">[^<]*</a>\s*</td>\s*<td[^>]*>[^<]*</td>\s*<td[^>]*>\s*([^<]*)</td>', _text(url))
    return [(h, s.strip()) for h, s in rows if not h.startswith(("/", "http", ".."))]


def _bytes(text: str) -> int:
    m = re.match(r"([\d.]+)\s*([KMG]?)", text)
    return int(float(m[1]) * _UNIT[m[2]]) if m else 0


def _walk(base, prefix="", depth=4) -> list[RemoteFile]:
    out = []
    for href, size in _listing(base + prefix):
        if href.endswith("/"):
            if depth:
                out += _walk(base, prefix + href, depth - 1)
        else:
            out.append(RemoteFile(urllib.parse.unquote(prefix + href), base + prefix + href, _bytes(size)))
    return out


def describe(ref: str) -> Dataset:
    kind, i = parse_ref(ref)
    if kind == "zenodo":
        d = json.loads(_text(f"{ZENODO}/{i}"))
        m = d["metadata"]
        return Dataset(f"zenodo:{i}", m["title"], (m.get("license") or {}).get("id", ""), d.get("doi", ""),
                       f"https://zenodo.org/records/{i}",
                       [RemoteFile(f["key"], f["links"]["self"], int(f["size"]),
                                   f.get("checksum", "").removeprefix("md5:")) for f in d.get("files", [])])
    base = f"{MTBLS_FTP}{i}/"
    inv = _text(base + "i_Investigation.txt")

    def tag(name):
        m = re.search(rf"^[^\t\n]*{re.escape(name)}[^\t\n]*\t([^\t\n]*)", inv, re.M)
        return m[1].strip().strip('"') if m else ""
    meta = [RemoteFile(urllib.parse.unquote(h), base + h, _bytes(s)) for h, s in _listing(base)
            if re.match(r"[aism]_.*\.(txt|tsv)$", h)]
    return Dataset(i, tag("Study Title"), tag("License]") or "EMBL-EBI Terms of Use", tag("Study Publication DOI"),
                   f"https://www.ebi.ac.uk/metabolights/{i}", meta + _walk(base, "FILES/"))


def search(text: str, limit: int = 25) -> list[dict]:
    """MetaboLights studies matching ``text`` (e.g. ``"Escherichia coli" AND "GC-MS"``)."""
    q = urllib.parse.urlencode({"query": text, "format": "json", "size": min(limit, 100),
                                "fields": "name,organism,technology_type"})
    out = []
    for e in json.loads(_text(f"{MTBLS_SEARCH}?{q}")).get("entries", []):
        if e["id"].startswith("MTBLS"):
            f = e["fields"]
            out.append({"ref": e["id"], "title": (f.get("name") or [""])[0],
                        "organism": "; ".join(dict.fromkeys(f.get("organism") or []))})
    return out


def _safe(dest: Path, name: str) -> Path:
    """Local path of a remote name; refuses names that would leave ``dest``."""
    parts = [re.sub(r'[<>:"|?*\x00-\x1f]', "_", p).rstrip(". ") for p in name.replace("\\", "/").split("/")]
    if not parts or any(p in ("", "..", ".") for p in parts):
        raise ValueError(f"unsafe file name from the server: {name!r}")
    if ":" in name and re.match(r"^[A-Za-z]:", name):
        raise ValueError(f"unsafe file name from the server: {name!r}")
    return dest / Path(*parts)      # no "..", no absolute part, no drive: always inside dest


def _sha(path, algo="sha256") -> str:
    with open(path, "rb") as fh:
        return hashlib.file_digest(fh, algo).hexdigest()


def fetch(f: RemoteFile, out: Path, retries: int = 5, tick=None) -> Path:
    """One file with resume; complete files are kept. ``.part`` until it is complete. Dropped
    connections are retried; attempts that moved forward do not count as failures.
    ``tick(n_bytes)`` is called for every block; an exception raised there stops the download."""
    if out.exists() and (not f.md5 or _sha(out, "md5") == f.md5):
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    part = out.with_name(out.name + ".part")
    k = wrong = 0
    for _ in range(60):
        if tick:
            tick(0)
        have = part.stat().st_size if part.exists() else 0
        try:
            with _open(f.url, {"Range": f"bytes={have}-"} if have else None) as r:
                resumed = have and r.status == 206
                total = int(r.headers.get("Content-Length") or 0) + (have if resumed else 0)
                with open(part, "ab" if resumed else "wb") as fh:
                    while chunk := r.read(1 << 17):
                        fh.write(chunk)
                        if tick:
                            tick(len(chunk))
            if total and part.stat().st_size != total:
                raise OSError(f"incomplete download ({part.stat().st_size} of {total} bytes)")
            if f.md5 and _sha(part, "md5") != f.md5:
                part.unlink()
                raise ChecksumError("checksum does not match the repository's MD5")
            part.replace(out)
            return out
        except urllib.error.HTTPError as exc:
            if exc.code == 416 and part.exists():
                part.unlink()
            elif exc.code < 500 and exc.code != 429:
                raise
            k += 1
            if k >= retries:
                raise
        except ChecksumError:
            wrong += 1
            if wrong > 1:
                raise
        except (OSError, http.client.HTTPException):
            moved = part.exists() and part.stat().st_size > have
            k = 0 if moved else k + 1
            if k >= retries:
                raise
        time.sleep(3 * (k + 1))
    raise OSError(f"could not download {f.url}")


def record_source(folder: Path, rows: list[dict]):
    """Add rows to ``SOURCES.csv`` (one line per file; a repeated download replaces its line)."""
    path = Path(folder) / MANIFEST
    cols = ["file", "ref", "title", "licence", "doi", "page", "url", "bytes", "sha256", "downloaded"]
    with _manifest_lock:
        old = {}
        if path.exists():
            with open(path, newline="", encoding="utf-8-sig") as fh:
                old = {r["file"]: r for r in csv.DictReader(fh)}
        old.update({r["file"]: r for r in rows})
        with open(path, "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.DictWriter(fh, cols, extrasaction="ignore")
            w.writeheader()
            w.writerows(old.values())


def download(ref, dest, patterns=None, workers: int = 4, progress=None, tick=None) -> dict:
    """Fetch the matching files of a study into ``dest/<ref>``; returns
    ``{"files": [...], "failed": {name: error}, "dataset": Dataset}``."""
    ds = ref if isinstance(ref, Dataset) else describe(ref)
    files = ds.select(patterns)
    dest = Path(dest).resolve()
    folder = dest / ds.ref.replace(":", "_")
    done, failed, rows = [], {}, []

    def one(f):
        p = fetch(f, _safe(folder, f.name), tick=tick)
        return p, {"file": p.relative_to(dest).as_posix(), "ref": ds.ref, "title": ds.title,
                   "licence": ds.licence, "doi": ds.doi, "page": ds.url, "url": f.url, "bytes": p.stat().st_size,
                   "sha256": _sha(p), "downloaded": datetime.date.today().isoformat()}

    with ThreadPoolExecutor(max(1, min(workers, 6))) as ex:
        jobs = [(f, ex.submit(one, f)) for f in files]
        for i, (f, j) in enumerate(jobs):
            try:
                p, row = j.result()
                done.append(p)
                rows.append(row)
            except Exception as exc:
                failed[f.name] = f"{type(exc).__name__}: {exc}"
                log.warning("download failed: %s: %s", f.name, exc)
            if progress:
                progress(i + 1, len(files), f.name)
    dest.mkdir(parents=True, exist_ok=True)
    record_source(dest, rows)
    return {"files": done, "failed": failed, "dataset": ds}


def download_job(ds: Dataset, names: list, dest, ctl) -> dict:
    """:func:`download` of the named files for the desktop window (own process, see
    :mod:`nmrmetab.procs`): progress in MB, can be stopped; a stopped download resumes later."""
    from .procs import Cancelled
    chosen = set(names)
    part = Dataset(ds.ref, ds.title, ds.licence, ds.doi, ds.url, [f for f in ds.files if f.name in chosen])
    total, seen, lock = max(part.size, 1), [0], threading.Lock()

    def tick(n):
        if ctl.cancelled():
            raise Cancelled()
        with lock:
            seen[0] += n

    out = {}
    t = threading.Thread(target=lambda: out.update(download(part, dest, tick=tick)), daemon=True)
    t.start()
    while t.is_alive():
        t.join(0.5)
        if not ctl.cancelled():
            done = min(seen[0], total)
            ctl.progress(done // 1_000_000, total // 1_000_000 + 1, f"{done / 1e6:,.0f} of about {total / 1e6:,.0f} MB")
    ctl.check()
    if not out:
        raise OSError("the download stopped unexpectedly")
    for n, e in out["failed"].items():
        ctl.failed(n, OSError(e))
    return {"files": [str(p) for p in out["files"]], "failed": out["failed"], "folder": str(dest)}


def unzip(path, dest=None, max_bytes: int = 5 * 1024 ** 3) -> Path:
    """Extract an archive safely (no paths outside ``dest``, limited total size)."""
    path = Path(path)
    dest = Path(dest or path.with_suffix(""))
    with zipfile.ZipFile(path) as z:
        items = [i for i in z.infolist() if not i.is_dir()]
        if sum(i.file_size for i in items) > max_bytes:
            raise ValueError(f"{path.name} would unpack to more than {max_bytes / 1e9:.0f} GB")
        for i in items:
            out = _safe(dest, i.filename)
            out.parent.mkdir(parents=True, exist_ok=True)
            with z.open(i) as src, open(out, "wb") as fh:
                while chunk := src.read(1 << 20):
                    fh.write(chunk)
    return dest


def as_dict(ds: Dataset) -> dict:
    return asdict(ds)
