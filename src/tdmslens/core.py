"""Read-only inspection of NI TDMS files: layout, statistics, bounded reads and CSV export.

Every function takes a path and returns plain JSON-ready data (dicts, lists, str,
int, float, bool, None). Sizes of everything returned are capped, so a result is
safe to hand to a language model whatever the file holds.

Indices are sample indices within a channel, counted from 0. For a waveform
channel (one with ``wf_increment``) a time is reported next to each index:
``time_s`` relative to the waveform start and, when the file stores
``wf_start_time``, an absolute ISO 8601 ``time``.
"""

from __future__ import annotations

import csv
import json
import math
import os
import re
import stat
import time
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

import numpy as np
from nptdms import TdmsFile

# --- Limits ------------------------------------------------------------------------
MAX_PAGE = 500                 # channels listed by one info call
DEFAULT_PAGE = 100
MAX_PROPERTIES = 60            # properties shown per object
MAX_TEXT = 300                 # characters shown per property or string value
INFO_PROPERTY_CHARS = 200_000  # property text one info call returns; the rest is counted, not shown
MAX_POINTS = 5000              # values returned by one read
MIN_POINTS = 3                 # a min/max bucket can give three values (lowest, highest, NaN)
DEFAULT_POINTS = 500
MAX_STATS_CHANNELS = 200
MAX_EXPORT_CHANNELS = 200
MAX_EXPORT_CELLS = 200_000_000  # rows x data columns one export writes
MAX_RESULT_CHARS = 2_000_000   # a result larger than this as JSON is refused
MAX_EVENTS = 20                # gaps or excursions listed per channel
STATS_SECONDS = 120.0          # budget for one stats call
READ_SECONDS = 120.0           # budget for one read call
EXPORT_SECONDS = 600.0         # budget for one export call
DEFAULT_EXPORT_ROWS = 1_000_000
MAX_EXPORT_ROWS = 50_000_000
READ_BLOCK = 1 << 20           # samples read from disk at a time
GAP_FACTOR = 1.5               # an interval this many times the nominal one is a gap
NOMINAL_SAMPLE = 10_000        # intervals used to estimate the nominal interval
EXPORT_SUFFIXES = (".csv", ".tsv")
UNC_HOSTS_ENV = "TDMSLENS_UNC_HOSTS"  # servers whose network paths may be opened, comma-separated
TDMS_LEAD_IN = b"TDSm"         # every TDMS file starts with this
MAX_PATH_CHARS = 32_767        # the longest path Windows accepts
MAX_LINK_DEPTH = 40            # links followed while checking a path


class TdmsLensError(ValueError):
    """A request that cannot be served; the message is meant for the caller."""


def _finite_number(v: Any) -> bool:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return False
    try:
        return math.isfinite(float(v))
    except OverflowError:
        return False


# --- Paths -------------------------------------------------------------------------
_REFUSED_ROOTS = ("/proc", "/dev", "/sys")
_NT_NAMESPACE = re.compile(r"^(?:[\\/]{2}[.?][\\/]|\\\?\?\\)")
_UNC = re.compile(r"^[\\/]{2}([^\\/]*)")

# True lets every network path through; the command line sets it, since a person typed the path.
allow_all_unc = False


def _unc_refusal(path: str) -> Optional[str]:
    """Why a Windows network path may not be opened, or None.

    Opening a path on a network server makes Windows sign in to that server with the
    user's credentials, so a path that came from a prompt could hand them to anyone.
    Servers listed in TDMSLENS_UNC_HOSTS are allowed; mapped drive letters are local paths.
    """
    if os.name != "nt" or allow_all_unc:
        return None
    m = _UNC.match(path)
    if not m:
        return None
    host = m.group(1).lower()
    allowed = {h.strip().lower() for h in os.environ.get(UNC_HOSTS_ENV, "").split(",") if h.strip()}
    if host and host in allowed:
        return None
    return (f"Refusing network path {_text(path)}: server {_text(host)!r} is not listed in "
            f"{UNC_HOSTS_ENV}. To allow it, set {UNC_HOSTS_ENV}={_text(host)} where this tool runs, "
            "or use a mapped drive letter.")


def admit_input(raw: Any, name: str = "path") -> str:
    """Return the absolute path of an existing regular file, or raise TdmsLensError."""
    path = _clean_path(raw, name)
    _check_links(path)
    try:
        st = os.stat(path)
    except FileNotFoundError:
        raise TdmsLensError(f"File not found: {_text(path)}") from None
    except (OSError, ValueError) as exc:
        raise TdmsLensError(f"Cannot access {_text(path)}: {_os_reason(exc)}") from None
    if not stat.S_ISREG(st.st_mode):
        raise TdmsLensError(f"{name}: {_text(path)} is not a regular file")
    return path


def admit_output(raw: Any, source: str, overwrite: bool, name: str = "out") -> str:
    """Return the absolute path a CSV export may be written to, or raise TdmsLensError."""
    path = _clean_path(raw, name)
    if not path.lower().endswith(EXPORT_SUFFIXES):
        raise TdmsLensError(f"{name} must end in {' or '.join(EXPORT_SUFFIXES)}: {_text(path)}")
    _check_links(path)
    parent = os.path.dirname(path)
    if not os.path.isdir(parent):
        raise TdmsLensError(f"Directory not found: {_text(parent)}")
    if os.path.lexists(path):
        if os.path.islink(path) or not os.path.isfile(path):
            raise TdmsLensError(f"{_text(path)} exists and is not a regular file")
        if _same_file(path, source):
            raise TdmsLensError(f"{name} is the TDMS file being read")
        if not overwrite:
            raise TdmsLensError(f"{_text(path)} exists; pass overwrite=true to replace it")
    return path


def _clean_path(raw: Any, name: str) -> str:
    """The absolute form of ``raw`` after the rules that need no disk access."""
    if not isinstance(raw, str) or not raw.strip():
        raise TdmsLensError(f"'{name}' must be a non-empty string")
    if len(raw) > MAX_PATH_CHARS:
        raise TdmsLensError(f"'{name}' is {len(raw):,} characters long; paths are at most {MAX_PATH_CHARS:,}")
    path = os.path.expanduser(raw.strip())
    if "\x00" in path:
        raise TdmsLensError(f"'{name}' contains a NUL character")
    if os.name == "nt" and _NT_NAMESPACE.match(path):
        raise TdmsLensError(f"Refusing {_text(path)}: device and namespace paths are not files")
    path = os.path.abspath(path)  # a relative path inside a network folder becomes a network path here
    refusal = _unc_refusal(path)
    if refusal:
        raise TdmsLensError(refusal)
    if _under_refused_root(path):
        raise TdmsLensError(f"Refusing {_text(path)}: device and process paths are not files")
    return path


def _under_refused_root(path: str) -> bool:
    return any(path == r or path.startswith(r + "/") for r in _REFUSED_ROOTS)


def _check_links(path: str) -> None:
    """Refuse a path that leads through a link to a network share or to a device or process path.

    On Windows, links are read with lstat and readlink, which do not follow them, so a
    link to a network share is refused without Windows connecting to it.
    """
    if os.name == "nt":
        _check_links_nt(path, 0)
        return
    try:
        real = os.path.realpath(path)
    except (OSError, ValueError):
        return
    if _under_refused_root(real):
        raise TdmsLensError(f"Refusing {_text(path)}: it leads to a device or process path")


_VERBATIM = re.compile(r"^(?:\\\\\?\\|\\\?\?\\)")  # \\?\ and \??\ prefixes of a link target


def _check_links_nt(path: str, depth: int) -> None:
    if depth > MAX_LINK_DEPTH:
        raise TdmsLensError(f"Refusing {_text(path)}: too many links")
    drive, rest = os.path.splitdrive(path)
    parts = [p for p in re.split(r"[\\/]+", rest) if p]
    current = drive + "\\"
    for i, part in enumerate(parts):
        current = os.path.join(current, part)
        try:
            st = os.lstat(current)
        except (OSError, ValueError):
            return  # missing: nothing further to follow
        if not getattr(st, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
            continue
        try:
            target = os.readlink(current)
        except (OSError, ValueError):
            continue  # a reparse point that is not a link (a cloud placeholder, for example)
        target = _VERBATIM.sub("", target)
        if target[:4].upper() == "UNC\\":
            target = "\\\\" + target[4:]
        elif target[:7].lower() == "volume{":
            return  # a mounted local volume
        if not os.path.isabs(target):
            target = os.path.join(os.path.dirname(current), target)
        target = os.path.abspath(target)
        refusal = _unc_refusal(target)
        if refusal:
            raise TdmsLensError(f"{_text(path)} leads to a network share. {refusal}")
        _check_links_nt(os.path.join(target, *parts[i + 1:]), depth + 1)
        return


def _os_reason(exc: BaseException) -> str:
    return _text(getattr(exc, "strerror", None) or str(exc) or type(exc).__name__)


def clean_path(raw: Any, name: str = "path") -> str:
    """The absolute path for ``raw`` after the rules that need no disk access; nothing is touched."""
    return _clean_path(raw, name)


def _same_file(a: str, b: str) -> bool:
    try:
        return os.path.samefile(a, b)
    except OSError:
        return False


# --- Value formatting --------------------------------------------------------------
def _text(value: str) -> str:
    return value if len(value) <= MAX_TEXT else value[:MAX_TEXT] + f"... ({len(value)} characters)"


def _iso(value: Any) -> Optional[str]:
    try:
        dt = np.datetime64(value, "us")
    except (TypeError, ValueError):
        return None
    if np.isnat(dt):
        return None
    return str(dt) + "Z"


def jsonable(value: Any) -> Any:
    """Convert a numpy or TDMS value to JSON. NaN and infinities become None."""
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.float16, np.float32)):
        f = float(str(value))  # the shortest decimal for that precision: 0.1, not 0.10000000149
        return f if math.isfinite(f) else None
    if isinstance(value, (np.floating, float)):
        f = float(value)
        return f if math.isfinite(f) else None
    if isinstance(value, (np.complexfloating, complex)):
        c = complex(value)
        return [jsonable(c.real), jsonable(c.imag)]
    if isinstance(value, np.datetime64):
        return _iso(value)
    if isinstance(value, (str, np.str_)):
        return _text(str(value))
    if isinstance(value, bytes):
        return _text(value.decode("utf-8", "replace"))
    if hasattr(value, "as_datetime64"):  # nptdms TdmsTimestamp
        return _iso(value.as_datetime64())
    if isinstance(value, (list, tuple, np.ndarray)):
        return [jsonable(v) for v in list(value)[:MAX_POINTS]]
    return _text(str(value))


def finite(obj: Any) -> Any:
    """Replace NaN and infinities anywhere in a result with None, so it is valid JSON."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: finite(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [finite(v) for v in obj]
    return obj


def _properties(props: Dict[str, Any], skip: Iterable[str] = ()) -> Dict[str, Any]:
    """Shown properties; empty-string values (NI writers add many) are left out."""
    skip = set(skip)
    out: Dict[str, Any] = {}
    names = [n for n in props if n not in skip and not (isinstance(props[n], str) and props[n] == "")]
    for name in names[:MAX_PROPERTIES]:
        out[_text(str(name))] = jsonable(props[name])
    if len(names) > MAX_PROPERTIES:
        out["..."] = f"{len(names) - MAX_PROPERTIES} more properties not shown"
    return out


# --- Channel facts -----------------------------------------------------------------
WAVEFORM_KEYS = ("wf_increment", "wf_start_offset", "wf_start_time", "wf_samples", "unit_string",
                 "wf_xname", "wf_xunit_string")


def _kind(dtype: Optional[np.dtype]) -> str:
    if dtype is None:
        return "none"
    if dtype.kind == "b":
        return "bool"
    if dtype.kind in "iu":
        return "integer"
    if dtype.kind == "f":
        return "float"
    if dtype.kind == "c":
        return "complex"
    if dtype.kind == "M":
        return "timestamp"
    return "string" if dtype.kind in "OUS" else "other"


TDMS_EPOCH = np.datetime64("1904-01-01T00:00:00", "us")


def _tidy(x: float) -> float:
    """Drop binary noise from a derived time or rate (1/50 kHz is not exact in binary)."""
    return float(f"{x:.12g}") if math.isfinite(x) else x


class Timing:
    """Sample timing of a waveform channel, or of no channel (``increment`` None)."""

    def __init__(self, props: Dict[str, Any]):
        inc = props.get("wf_increment")
        try:
            inc = float(inc) if inc is not None else None
        except (TypeError, ValueError):
            inc = None
        self.increment = inc if inc is not None and math.isfinite(inc) and inc > 0 else None
        try:
            offset = float(props.get("wf_start_offset", 0.0) or 0.0)
        except (TypeError, ValueError):
            offset = 0.0
        self.offset = offset if math.isfinite(offset) else 0.0
        start = props.get("wf_start_time")
        if hasattr(start, "as_datetime64"):
            start = start.as_datetime64()
        self.start: Optional[np.datetime64] = None
        if start is not None:
            try:
                start = np.datetime64(start, "us")
            except (TypeError, ValueError):
                start = None
            # LabVIEW writes the TDMS epoch itself for a waveform with relative time only
            if start is not None and not np.isnat(start) and start != TDMS_EPOCH:
                self.start = start

    def seconds(self, index: int) -> float:
        return _tidy(self.offset + index * self.increment)

    def at(self, index: int) -> Dict[str, Any]:
        if self.increment is None:
            return {}
        rel = self.offset + index * self.increment
        out: Dict[str, Any] = {"time_s": _tidy(rel)}
        if self.start is not None:
            try:
                out["time"] = _iso(self.start + np.timedelta64(int(round(rel * 1e6)), "us"))
            except (OverflowError, ValueError):
                out["time"] = None  # outside the datetime range
        return out

    def describe(self, length: int) -> Optional[Dict[str, Any]]:
        if self.increment is None:
            return None
        out: Dict[str, Any] = {
            "increment_s": self.increment,
            "sample_rate_hz": _tidy(1.0 / self.increment),
            "start_offset_s": self.offset,
            "duration_s": _tidy(length * self.increment),
        }
        if self.start is not None:
            out["start_time"] = _iso(self.start)
            out["end_time"] = self.at(max(length - 1, 0)).get("time")
        return out


def _channel_dtype(channel) -> Optional[np.dtype]:
    try:
        return np.dtype(channel.dtype)
    except Exception:
        return None


def _channel_summary(channel) -> Dict[str, Any]:
    props = dict(channel.properties)
    length = len(channel)
    dtype = _channel_dtype(channel)
    data_type = getattr(channel, "data_type", None)
    out: Dict[str, Any] = {
        "group": _label(channel.group_name),
        "channel": _label(channel.name),
        "kind": _kind(dtype),
        "tdms_type": getattr(data_type, "__name__", None),
        "length": length,
    }
    unit = props.get("unit_string")
    if unit:
        out["unit"] = jsonable(unit)
    timing = Timing(props).describe(length)
    if timing:
        out["waveform"] = timing
    if getattr(channel, "scaler_data_types", None):
        out["daqmx_scaled"] = True
    rest = _properties(props, skip=("wf_increment", "wf_start_offset", "wf_start_time", "unit_string"))
    if rest:
        out["properties"] = rest
    return out


# --- Opening -----------------------------------------------------------------------
def _check_lead_in(path: str) -> None:
    """Refuse a file that does not start like a TDMS file (an empty file is an empty TDMS file).

    npTDMS would read a few bytes of anything as an empty file, and its error for other
    files quotes their first bytes; neither should reach the caller.
    """
    try:
        with open(path, "rb") as fh:
            head = fh.read(len(TDMS_LEAD_IN))
    except (OSError, ValueError) as exc:
        raise TdmsLensError(f"Cannot read {_text(path)}: {_os_reason(exc)}") from None
    if head and head != TDMS_LEAD_IN:
        raise TdmsLensError(f"{_text(path)} is not a TDMS file (it does not start with the TDMS header)")


def _read_metadata(path: str) -> TdmsFile:
    _check_lead_in(path)
    try:
        return TdmsFile.read_metadata(path)
    except Exception as exc:
        raise TdmsLensError(f"{_text(path)} is not a readable TDMS file: {_reason(exc)}") from None


def _open(path: str) -> TdmsFile:
    _check_lead_in(path)
    try:
        return TdmsFile.open(path)
    except Exception as exc:
        raise TdmsLensError(f"{_text(path)} is not a readable TDMS file: {_reason(exc)}") from None


_BYTES_LITERAL = re.compile(r"""b(?:'(?:[^'\\\n]|\\.)*'|"(?:[^"\\\n]|\\.)*")""")


def _reason(exc: BaseException) -> str:
    """A library error for the caller, without the file bytes some messages quote."""
    text = str(exc).strip() or type(exc).__name__
    return _text(_BYTES_LITERAL.sub("<bytes>", text))


def _label(name: Any) -> str:
    """A group or channel name as shown in results and messages: names can be any length."""
    return _text(str(name))


def _find_channel(f: TdmsFile, group: Any, channel: Any):
    if not isinstance(group, str) or not isinstance(channel, str):
        raise TdmsLensError("'group' and 'channel' must be strings")
    return _channel_index(f, group)[1](channel)


def _channel_index(f: TdmsFile, group: Any):
    """The group's channels by name, and a lookup that raises TdmsLensError for a missing name."""
    if not isinstance(group, str):
        raise TdmsLensError("'group' must be a string")
    groups = {g.name: g for g in f.groups()}
    if group not in groups:
        raise TdmsLensError(f"No group {_label(group)!r}; groups: {_names(groups)}")
    chans = {c.name: c for c in groups[group].channels()}

    def lookup(channel: Any):
        if not isinstance(channel, str):
            raise TdmsLensError("channel names must be strings")
        if channel not in chans:
            raise TdmsLensError(f"No channel {_label(channel)!r} in group {_label(group)!r}; "
                                f"channels: {_names(chans)}")
        return chans[channel]
    return chans, lookup


def _names(items: Dict[str, Any], limit: int = 30) -> str:
    names = list(items)
    shown = ", ".join(repr(_label(n)) for n in names[:limit])
    return shown + (f" and {len(names) - limit} more" if len(names) > limit else "") if names else "(none)"


def _select(f: TdmsFile, group: Optional[str], channels: Optional[Sequence[str]]) -> List[Any]:
    if group is None:
        if channels:
            raise TdmsLensError("'channels' needs 'group'")
        return [c for g in f.groups() for c in g.channels()]
    chans, lookup = _channel_index(f, group)
    if channels:
        return [lookup(c) for c in dict.fromkeys(channels)]
    return list(chans.values())


def _find_channel_group(f: TdmsFile, group: Any) -> None:
    _channel_index(f, group)


def _window(length: int, start: Optional[int], stop: Optional[int]) -> Tuple[int, int]:
    s = 0 if start is None else int(start)
    e = length if stop is None else int(stop)
    if s < 0:
        s = max(length + s, 0)
    if e < 0:
        e = max(length + e, 0)
    return min(s, length), max(min(e, length), min(s, length))


# --- info --------------------------------------------------------------------------
def info(path: str, group: Optional[str] = None, offset: int = 0, limit: int = DEFAULT_PAGE) -> Dict[str, Any]:
    """Groups, channels and properties of a TDMS file, without reading sample data."""
    path = admit_input(path)
    offset = max(int(offset), 0)
    limit = min(max(int(limit), 1), MAX_PAGE)
    f = _read_metadata(path)
    groups = list(f.groups())
    if group is not None:
        _find_channel_group(f, group)
    total = sum(len(g.channels()) for g in groups)
    selected = [c for g in groups if group is None or g.name == group for c in g.channels()]
    page = selected[offset:offset + limit]
    status = f.file_status
    index_path = path + "_index"
    out: Dict[str, Any] = {
        "path": path,
        "size_bytes": os.path.getsize(path),
        "tdms_version": getattr(f, "tdms_version", None),
        "index_file": index_path if os.path.isfile(index_path) else None,
        "properties": _properties(dict(f.properties)),
        "group_count": len(groups),
        "channel_count": total,
        "groups": [{"group": _label(g.name), "channel_count": len(g.channels()),
                    **({"properties": _properties(dict(g.properties))} if g.properties else {})}
                   for g in groups[:MAX_PAGE]],
        "channels": [_channel_summary(c) for c in page],
        "page": {"offset": offset, "limit": limit, "matched": len(selected),
                 "next_offset": offset + limit if offset + limit < len(selected) else None},
    }
    if len(groups) > MAX_PAGE:
        out["groups_not_listed"] = len(groups) - MAX_PAGE
    _limit_properties(out)
    if status.incomplete_final_segment:
        out["incomplete_final_segment"] = True
        out["note"] = ("The last segment is shorter than its header says (the writer was interrupted); "
                       "channel lengths count only the samples present.")
    return finite(out)


def _limit_properties(out: Dict[str, Any]) -> None:
    """Keep the property text of one info result under INFO_PROPERTY_CHARS, file first."""
    left = INFO_PROPERTY_CHARS
    omitted = 0
    for holder in [out] + out["groups"] + out["channels"]:
        props = holder.get("properties")
        if not props:
            continue
        size = len(json.dumps(props, default=str))
        if size <= left:
            left -= size
        else:
            omitted += 1
            holder["properties"] = {"...": f"{len(props)} properties not shown; the result is at its size limit"}
    if omitted:
        out["properties_not_shown"] = {"objects": omitted,
                                       "hint": "ask for one group, or a smaller page with offset/limit"}


# --- stats -------------------------------------------------------------------------
class _Numeric:
    """Streaming statistics of one numeric channel."""

    def __init__(self, low: Optional[float], high: Optional[float]):
        self.count = self.nan = self.posinf = self.neginf = 0
        self.n = 0
        self.mean = 0.0
        self.m2 = 0.0
        self.min = self.max = None
        self.min_at = self.max_at = None
        # runs of one repeated value
        self.run: Optional[Tuple[int, int, Any]] = None   # start, length, value (open run)
        self.best_run: Optional[Tuple[int, int, Any]] = None
        # range check
        self.low, self.high = low, high
        self.below = self.above = 0
        self.first_below = self.first_above = None
        self.excursions = 0
        self.listed: List[Dict[str, Any]] = []
        self.exc_open = False
        self.open_exc: Optional[Dict[str, Any]] = None
        self.worst: Optional[Tuple[float, int, float]] = None  # distance, index, value

    def add(self, data: np.ndarray, base: int) -> None:
        if data.size == 0:
            return
        self.count += data.size
        x = data.astype(np.float64, copy=False)
        nan = np.isnan(x)
        inf = np.isinf(x)
        self.nan += int(nan.sum())
        if inf.any():
            self.posinf += int((x == np.inf).sum())
            self.neginf += int((x == -np.inf).sum())
        pos = np.flatnonzero(~(nan | inf))
        if pos.size:
            fx = x[pos]
            if data.dtype.kind in "iu":  # float64 cannot tell integers above 2**53 apart
                imin, imax = int(np.argmin(data)), int(np.argmax(data))
            else:
                imin, imax = int(pos[np.argmin(fx)]), int(pos[np.argmax(fx)])
            vmin, vmax = data[imin], data[imax]
            if self.min is None or vmin < self.min:
                self.min, self.min_at = vmin, base + imin
            if self.max is None or vmax > self.max:
                self.max, self.max_at = vmax, base + imax
            nb = fx.size
            mb = float(fx.mean())
            m2b = float(((fx - mb) ** 2).sum())
            if self.n == 0:
                self.n, self.mean, self.m2 = nb, mb, m2b
            else:
                n = self.n + nb
                delta = mb - self.mean
                self.mean += delta * nb / n
                self.m2 += m2b + delta * delta * self.n * nb / n
                self.n = n
        self._runs(data, base)
        if self.low is not None or self.high is not None:
            self._range(x, base)

    def _runs(self, data: np.ndarray, base: int) -> None:
        """Track the longest run of one repeated value. NaN never equals itself, so never runs."""
        breaks = np.flatnonzero(data[1:] != data[:-1]) + 1
        starts = np.concatenate(([0], breaks))
        lengths = np.diff(np.append(starts, data.size))
        first_len = int(lengths[0])
        if self.run is not None and data[0] == self.run[2]:
            first = (self.run[0], self.run[1] + first_len, self.run[2])
        else:
            self._offer(self.run)
            first = (base, first_len, data[0])
        if starts.size == 1:
            self.run = first
            return
        self._offer(first)
        closed = lengths[1:-1]
        if closed.size:
            k = int(np.argmax(closed)) + 1
            self._offer((base + int(starts[k]), int(lengths[k]), data[starts[k]]))
        self.run = (base + int(starts[-1]), int(lengths[-1]), data[starts[-1]])

    def _offer(self, run: Optional[Tuple[int, int, Any]]) -> None:
        if run is not None and (self.best_run is None or run[1] > self.best_run[1]):
            self.best_run = run

    def _range(self, x: np.ndarray, base: int) -> None:
        dist = np.full(x.shape, -np.inf)
        if self.low is not None:
            lo = x < self.low
            dist = np.where(lo, self.low - x, dist)
            if lo.any():
                self.below += int(lo.sum())
                if self.first_below is None:
                    self.first_below = base + int(np.argmax(lo))
        if self.high is not None:
            hi = x > self.high
            dist = np.where(hi, x - self.high, dist)
            if hi.any():
                self.above += int(hi.sum())
                if self.first_above is None:
                    self.first_above = base + int(np.argmax(hi))
        mask = dist > -np.inf
        if mask.any():
            k = int(np.argmax(dist))
            if self.worst is None or dist[k] > self.worst[0]:
                self.worst = (float(dist[k]), base + k, float(x[k]))
        edges = np.diff(np.concatenate(([0], mask.astype(np.int8), [0])))
        starts = np.flatnonzero(edges == 1)
        ends = np.flatnonzero(edges == -1)
        if self.exc_open and not (starts.size and starts[0] == 0):
            self._close_exc(base)  # the excursion ended at the chunk boundary
        for s, e in zip(starts, ends):
            k = int(s + np.argmax(dist[s:e]))
            if s == 0 and self.exc_open:
                exc = self.open_exc
                if exc is not None and dist[k] > exc["_dist"]:
                    exc.update(peak=float(x[k]), peak_index=base + k, _dist=float(dist[k]))
            else:
                self.excursions += 1
                self.exc_open = True
                self.open_exc = None if len(self.listed) >= MAX_EVENTS else {
                    "start": base + int(s), "peak": float(x[k]), "peak_index": base + k,
                    "_dist": float(dist[k])}
            if e < x.size:
                self._close_exc(base + int(e))

    def _close_exc(self, stop: int) -> None:
        exc = self.open_exc
        self.open_exc = None
        self.exc_open = False
        if exc is None or len(self.listed) >= MAX_EVENTS:
            return
        exc = {k: v for k, v in exc.items() if not k.startswith("_")}
        exc["length"] = stop - exc["start"]
        self.listed.append(exc)

    def result(self, timing: Timing, end: int) -> Dict[str, Any]:
        self._offer(self.run)
        if self.exc_open:
            self._close_exc(end)
        out: Dict[str, Any] = {"count": self.count, "nan": self.nan}
        if self.posinf or self.neginf:
            out["inf"] = {"positive": self.posinf, "negative": self.neginf}
        if self.n:
            var = self.m2 / self.n
            moments = {"mean": self.mean, "std": math.sqrt(var), "rms": math.sqrt(self.mean * self.mean + var)}
            out.update({
                "min": jsonable(self.min), "min_at": {"index": self.min_at, **timing.at(self.min_at)},
                "max": jsonable(self.max), "max_at": {"index": self.max_at, **timing.at(self.max_at)},
                **{k: v if math.isfinite(v) else None for k, v in moments.items()},
            })
            over = [k for k, v in moments.items() if not math.isfinite(v)]
            if over:
                out["note"] = f"{', '.join(over)} exceed the float64 range for these values"
        if self.best_run is not None and self.best_run[1] > 1:
            start, length, value = self.best_run
            out["longest_constant_run"] = {"value": jsonable(value), "start": start, "length": length,
                                           **timing.at(start)}
        if self.low is not None or self.high is not None:
            at = lambda i: None if i is None else {"index": i, **timing.at(i)}
            out["range_check"] = {
                "low": self.low, "high": self.high,
                "below": self.below, "above": self.above,
                "first_below": at(self.first_below), "first_above": at(self.first_above),
                "worst": None if self.worst is None else
                {"value": self.worst[2], "index": self.worst[1], **timing.at(self.worst[1])},
                "excursions": self.excursions,
                "excursions_listed": [{**e, **timing.at(e["start"])} for e in self.listed],
            }
        return out


class _Times:
    """Streaming checks of a timestamp channel: order, nominal interval and gaps.

    The nominal interval is the median of the first positive intervals; intervals
    are held back until it is known, so every gap in the window is counted.
    """

    HOLD_LIMIT = 4 * READ_BLOCK

    def __init__(self):
        self.count = self.nat = 0
        self.first = self.last = None
        self.min = self.max = None
        self.prev: Optional[Tuple[int, int]] = None
        self.backwards = 0
        self.first_backwards = None
        self.repeats = 0
        self.sample: List[np.ndarray] = []
        self.sampled = 0
        self.held: List[Tuple[np.ndarray, np.ndarray]] = []
        self.held_size = 0
        self.nominal: Optional[int] = None
        self.gaps = 0
        self.gap_list: List[Dict[str, Any]] = []
        self.largest: Optional[Tuple[int, int]] = None

    def add(self, data: np.ndarray, base: int) -> None:
        if data.size == 0:
            return
        self.count += data.size
        us = data.astype("datetime64[us]")
        nat = np.isnat(us)
        self.nat += int(nat.sum())
        idx = np.flatnonzero(~nat)
        if idx.size == 0:
            return
        v = us[idx].astype(np.int64)
        pos = base + idx
        self.min = int(v.min()) if self.min is None else min(self.min, int(v.min()))
        self.max = int(v.max()) if self.max is None else max(self.max, int(v.max()))
        if self.first is None:
            self.first = int(v[0])
        self.last = int(v[-1])
        if self.prev is not None:
            v = np.concatenate(([self.prev[1]], v))
            pos = np.concatenate(([self.prev[0]], pos))
        self.prev = (int(pos[-1]), int(v[-1]))
        if v.size < 2:
            return
        dt = np.diff(v)
        at = pos[1:]
        back = dt < 0
        if back.any():
            if self.first_backwards is None:
                self.first_backwards = int(at[np.argmax(back)])
            self.backwards += int(back.sum())
        self.repeats += int((dt == 0).sum())
        if self.nominal is None:
            if self.sampled < NOMINAL_SAMPLE:
                fwd = dt[dt > 0][:NOMINAL_SAMPLE - self.sampled]
                self.sample.append(fwd)
                self.sampled += fwd.size
            self.held.append((dt, at))
            self.held_size += dt.size
            if self.sampled >= NOMINAL_SAMPLE or self.held_size >= self.HOLD_LIMIT:
                self._settle()
        else:
            self._gaps(dt, at)

    def _settle(self) -> None:
        sample = np.concatenate(self.sample) if self.sample else np.empty(0, np.int64)
        self.nominal = int(np.median(sample)) if sample.size else 0
        held, self.held, self.sample = self.held, [], []
        for dt, at in held:
            self._gaps(dt, at)

    def _gaps(self, dt: np.ndarray, at: np.ndarray) -> None:
        if not self.nominal:
            return
        big = np.flatnonzero(dt > GAP_FACTOR * self.nominal)
        if not big.size:
            return
        self.gaps += int(big.size)
        k = int(big[np.argmax(dt[big])])
        if self.largest is None or dt[k] > self.largest[1]:
            self.largest = (int(at[k]), int(dt[k]))
        for i in big[:MAX_EVENTS - len(self.gap_list)]:
            self.gap_list.append({"index": int(at[i]), "interval_s": int(dt[i]) / 1e6})

    def result(self) -> Dict[str, Any]:
        if self.nominal is None:
            self._settle()
        us = lambda v: None if v is None else _iso(np.datetime64(v, "us"))
        out: Dict[str, Any] = {"count": self.count, "invalid": self.nat,
                               "first": us(self.first), "last": us(self.last),
                               "min": us(self.min), "max": us(self.max),
                               "backwards_steps": self.backwards, "repeated_values": self.repeats}
        if self.first_backwards is not None:
            out["first_backwards_at"] = self.first_backwards
        if self.nominal:
            out["nominal_interval_s"] = self.nominal / 1e6
            out["gaps"] = {"rule": f"interval > {GAP_FACTOR} x nominal", "count": self.gaps,
                           "listed": self.gap_list,
                           "largest": None if self.largest is None else
                           {"index": self.largest[0], "interval_s": self.largest[1] / 1e6}}
        return out


class _Other:
    def __init__(self, kind: str):
        self.kind = kind
        self.count = 0
        self.true = 0
        self.empty = 0
        self.distinct: set = set()
        self.distinct_capped = False

    def add(self, data: np.ndarray, base: int) -> None:
        self.count += data.size
        if self.kind == "bool":
            self.true += int(np.count_nonzero(data))
        elif self.kind == "string":
            for v in data:
                s = "" if v is None else str(v)
                if not s:
                    self.empty += 1
                if len(self.distinct) < 1000:
                    self.distinct.add(s)
                elif s not in self.distinct:
                    self.distinct_capped = True

    def result(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {"count": self.count}
        if self.kind == "bool":
            out.update({"true": self.true, "false": self.count - self.true})
        elif self.kind == "string":
            out.update({"empty": self.empty,
                        "distinct": f"more than {len(self.distinct)}" if self.distinct_capped
                        else len(self.distinct),
                        "examples": [_text(s) for s in sorted(self.distinct)[:10]]})
        else:
            out["note"] = f"no statistics for {self.kind} data"
        return out


def stats(path: str, group: Optional[str] = None, channels: Optional[Sequence[str]] = None,
          start: Optional[int] = None, stop: Optional[int] = None,
          low: Optional[float] = None, high: Optional[float] = None,
          seconds: float = STATS_SECONDS) -> Dict[str, Any]:
    """Exact statistics over every sample of the chosen channels, streamed from disk.

    Numeric channels: count, NaN/inf counts, min/max with where they occur, mean,
    population std, RMS, the longest run of one repeated value (a stuck sensor), and
    with ``low``/``high`` the samples outside that range. Timestamp channels: order,
    nominal interval and gaps. Strings and booleans: counts.
    """
    path = admit_input(path)
    for name, v in (("low", low), ("high", high)):
        if v is not None and not _finite_number(v):
            raise TdmsLensError(f"'{name}' must be a finite number")
    low = None if low is None else float(low)
    high = None if high is None else float(high)
    if low is not None and high is not None and low > high:
        raise TdmsLensError("'low' is greater than 'high'")
    deadline = time.monotonic() + max(float(seconds), 1.0)
    with _open(path) as f, np.errstate(over="ignore", invalid="ignore"):
        chosen = _select(f, group, channels)
        if not chosen:
            raise TdmsLensError("No channels to summarise")
        if len(chosen) > MAX_STATS_CHANNELS:
            raise TdmsLensError(f"{len(chosen)} channels selected; name a group or at most "
                                f"{MAX_STATS_CHANNELS} channels")
        jobs = []
        for ch in chosen:
            length = len(ch)
            s, e = _window(length, start, stop)
            kind = _kind(_channel_dtype(ch))
            if kind in ("integer", "float"):
                acc: Any = _Numeric(low, high)
            elif kind == "timestamp":
                acc = _Times()
            else:
                acc = _Other(kind)
            jobs.append((ch, s, e, acc, kind))
        truncated = None
        for ch, s, e, acc, kind in jobs:
            pos = s
            while pos < e:
                if time.monotonic() > deadline:
                    truncated = {"channel": _label(ch.name), "group": _label(ch.group_name), "at_index": pos}
                    break
                n = min(READ_BLOCK, e - pos)
                try:
                    data = np.asarray(ch.read_data(pos, n))
                except Exception as exc:
                    raise TdmsLensError(f"Reading {_label(ch.group_name)}/{_label(ch.name)} at sample {pos} failed: "
                                        f"{_reason(exc)}") from None
                if data.size == 0:
                    break
                acc.add(data, pos)
                pos += data.size
            if truncated:
                break
        results = []
        for ch, s, e, acc, kind in jobs:
            timing = Timing(dict(ch.properties))
            entry: Dict[str, Any] = {"group": _label(ch.group_name), "channel": _label(ch.name), "kind": kind,
                                     "window": {"start": s, "stop": e}}
            unit = ch.properties.get("unit_string")
            if unit:
                entry["unit"] = jsonable(unit)
            if truncated and acc.count < e - s:
                entry["incomplete"] = True
            if isinstance(acc, _Numeric):
                entry.update(acc.result(timing, s + acc.count))
            else:
                entry.update(acc.result())
            results.append(entry)
    out: Dict[str, Any] = {"path": path, "channels": results}
    if truncated:
        out["stopped_early"] = {"reason": f"time budget of {seconds:g} s used", **truncated,
                                "hint": "narrow the window with start/stop or pick fewer channels"}
    return finite(out)


# --- read --------------------------------------------------------------------------
def read(path: str, group: str, channel: str, start: Optional[int] = None, stop: Optional[int] = None,
         max_points: int = DEFAULT_POINTS, mode: str = "minmax", seconds: float = READ_SECONDS) -> Dict[str, Any]:
    """Samples of one channel in [start, stop), at most ``max_points`` values.

    When the window holds more samples than that: ``minmax`` returns the lowest and
    highest sample of each equal bucket, in time order, so spikes are never dropped;
    ``decimate`` returns every k-th sample.
    """
    path = admit_input(path)
    if mode not in ("minmax", "decimate"):
        raise TdmsLensError("'mode' must be 'minmax' or 'decimate'")
    max_points = min(max(int(max_points), MIN_POINTS), MAX_POINTS)
    deadline = time.monotonic() + max(float(seconds), 1.0)
    with _open(path) as f, np.errstate(over="ignore", invalid="ignore"):
        ch = _find_channel(f, group, channel)
        length = len(ch)
        s, e = _window(length, start, stop)
        n = e - s
        timing = Timing(dict(ch.properties))
        kind = _kind(_channel_dtype(ch))
        out: Dict[str, Any] = {"path": path, "group": _label(group), "channel": _label(channel), "kind": kind,
                               "length": length, "window": {"start": s, "stop": e}}
        unit = ch.properties.get("unit_string")
        if unit:
            out["unit"] = jsonable(unit)
        if timing.increment is not None:
            out["waveform"] = timing.describe(length)
        stopped: Optional[int] = None
        if n <= max_points:
            data = _read_range(ch, s, n)
            out.update({"reduced": False, "values": jsonable(data),
                        "index": {"start": s, "step": 1}})
        elif mode == "decimate" or kind not in ("integer", "float"):
            step = math.ceil(n / max_points)
            idx, vals = [], []
            if step > READ_BLOCK:  # read only the samples kept
                for i in range(s, e, step):
                    if time.monotonic() > deadline:
                        stopped = i
                        break
                    data = _read_range(ch, i, 1)
                    if data.size == 0:
                        break
                    idx.append(i)
                    vals.extend(data.tolist() if data.dtype.kind not in "Mc" else list(data))
            else:
                block = (READ_BLOCK // step) * step
                pos = s
                while pos < e:
                    if time.monotonic() > deadline:
                        stopped = pos
                        break
                    data = _read_range(ch, pos, min(block, e - pos))
                    if data.size == 0:
                        break
                    picked = data[::step]
                    idx.extend(range(pos, pos + data.size, step))
                    vals.extend(picked.tolist() if picked.dtype.kind not in "Mc" else list(picked))
                    pos += data.size
            out.update({"reduced": "decimate", "step": step, "indices": idx, "values": jsonable(vals)})
            if mode == "minmax":
                out["note"] = f"{kind} data cannot be min/max reduced; decimated instead"
        else:
            # up to three points per bucket: its lowest, its highest and, if it has one, a NaN (null)
            per = 2 if kind == "integer" else 3
            bucket = math.ceil(n / max(1, max_points // per))
            block = (READ_BLOCK // bucket) * bucket if bucket <= READ_BLOCK else READ_BLOCK
            idx, vals = [], []
            current: Optional[_Bucket] = None
            bucket_end = s
            pos = s
            while pos < e:
                if time.monotonic() > deadline:
                    stopped = pos
                    break
                data = _read_range(ch, pos, min(block, e - pos))
                if data.size == 0:
                    break
                off = 0
                while off < data.size:
                    if pos + off >= bucket_end:
                        if current:
                            current.emit(idx, vals)
                        current = _Bucket()
                        bucket_end = min(bucket_end + bucket, e)
                    take = min(data.size - off, bucket_end - (pos + off))
                    current.add(data[off:off + take], pos + off)
                    off += take
                pos += data.size
            if current:
                current.emit(idx, vals)
            out.update({"reduced": "minmax", "bucket": bucket, "indices": idx, "values": jsonable(vals)})
        if stopped is not None:
            out["stopped_early"] = {"reason": f"time budget of {seconds:g} s used", "at_index": stopped,
                                    "hint": "narrow the window with start/stop"}
        if timing.increment is not None and out.get("indices"):
            out["time_s"] = [timing.seconds(i) for i in out["indices"]]
    return finite(out)


class _Bucket:
    """The lowest and highest sample of one min/max bucket and its first NaN, fed in pieces."""

    def __init__(self) -> None:
        self.low: Optional[Tuple[Any, int, Any]] = None   # (compare value, index, raw value)
        self.high: Optional[Tuple[Any, int, Any]] = None
        self.nan: Optional[Tuple[int, Any]] = None

    def add(self, raw: np.ndarray, base: int) -> None:
        if raw.size == 0:
            return
        if raw.dtype.kind in "iu":  # compared as integers: int64 extremes stay exact
            seg, ok = raw, None
        else:
            seg = raw.astype(np.float64)
            bad = np.isnan(seg)
            if bad.any():
                if self.nan is None:
                    i = int(np.argmax(bad))
                    self.nan = (base + i, raw[i])
                if bad.all():
                    return
                ok = ~bad
            else:
                ok = None
        if ok is None:
            lo, hi = int(np.argmin(seg)), int(np.argmax(seg))
        else:  # among the non-NaN samples only, so an all-infinite rest cannot pick a NaN
            where = np.flatnonzero(ok)
            lo, hi = int(where[np.argmin(seg[where])]), int(where[np.argmax(seg[where])])
        if self.low is None or seg[lo] < self.low[0]:  # strict: the first of equal values stays
            self.low = (seg[lo], base + lo, raw[lo])
        if self.high is None or seg[hi] > self.high[0]:
            self.high = (seg[hi], base + hi, raw[hi])

    def emit(self, idx: List[int], vals: List[Any]) -> None:
        picks = {}
        for item in (self.low, self.high):
            if item is not None:
                picks[item[1]] = item[2]
        if self.nan is not None:
            picks[self.nan[0]] = self.nan[1]
        for i in sorted(picks):
            idx.append(i)
            vals.append(picks[i])


def _read_range(ch, start: int, count: int) -> np.ndarray:
    if count <= 0:
        return np.empty(0)
    try:
        return np.asarray(ch.read_data(start, count))
    except Exception as exc:
        raise TdmsLensError(f"Reading {_label(ch.group_name)}/{_label(ch.name)} at sample {start} failed: "
                            f"{_reason(exc)}") from None


# --- export ------------------------------------------------------------------------
def export_csv(path: str, out: str, group: str, channels: Optional[Sequence[str]] = None,
               start: Optional[int] = None, stop: Optional[int] = None, step: int = 1,
               max_rows: int = DEFAULT_EXPORT_ROWS, overwrite: bool = False,
               seconds: float = EXPORT_SECONDS) -> Dict[str, Any]:
    """Write channels of one group to a CSV file, one column per channel.

    The first column is the sample index; when every exported channel shares the
    same waveform timing a ``time_s`` column follows it. Shorter channels leave
    empty cells. The file is written next to its destination and moved into place
    when complete, so an interrupted export never leaves a partial file at ``out``.
    """
    src = admit_input(path)
    dest = admit_output(out, src, bool(overwrite))
    if not isinstance(group, str):
        raise TdmsLensError("'group' must be a string")
    step = int(step)
    if step < 1:
        raise TdmsLensError("'step' must be at least 1")
    max_rows = min(max(int(max_rows), 1), MAX_EXPORT_ROWS)
    deadline = time.monotonic() + max(float(seconds), 1.0)
    delim = "\t" if dest.lower().endswith(".tsv") else ","
    with _open(src) as f:
        chosen = _select(f, group, channels)
        if not chosen:
            raise TdmsLensError(f"Group {_label(group)!r} has no channels")
        if len(chosen) > MAX_EXPORT_CHANNELS:
            raise TdmsLensError(f"{len(chosen)} channels selected; export at most {MAX_EXPORT_CHANNELS} "
                                "channels at a time")
        lengths = [len(c) for c in chosen]
        s, e = _window(max(lengths), start, stop)
        timings = [Timing(dict(c.properties)) for c in chosen]
        shared = timings[0] if all(
            t.increment is not None and t.increment == timings[0].increment and t.offset == timings[0].offset
            for t in timings) else None
        rows_wanted = len(range(s, e, step))
        cell_rows = max(1, MAX_EXPORT_CELLS // len(chosen))
        rows = min(rows_wanted, max_rows, cell_rows)
        tmp = _new_temp(dest)
        written = 0
        stopped = None
        try:
            with open(tmp, "w", newline="", encoding="utf-8") as fh:
                w = csv.writer(fh, delimiter=delim)
                header = ["index"] + (["time_s"] if shared else [])
                header += [_safe_text(c.name) for c in chosen]
                w.writerow(header)
                block_rows = max(1, READ_BLOCK // (step * len(chosen)))  # samples held per block
                row0 = 0
                while row0 < rows:
                    if time.monotonic() > deadline:
                        stopped = f"time budget of {seconds:g} s used"
                        break
                    nrows = min(block_rows, rows - row0)
                    a = s + row0 * step
                    b = a + (nrows - 1) * step + 1
                    cols = []
                    for c, length in zip(chosen, lengths):
                        if a >= length:
                            cols.append(None)
                            continue
                        data = _read_range(c, a, min(b, length) - a)[::step]
                        cols.append(data)
                    for r in range(nrows):
                        i = a + r * step
                        row: List[Any] = [i]
                        if shared:
                            row.append(repr(shared.seconds(i)))
                        for col in cols:
                            row.append(_cell(col[r]) if col is not None and r < col.size else "")
                        w.writerow(row)
                    written += nrows
                    row0 += nrows
            if overwrite:
                if os.path.exists(dest):
                    try:
                        os.chmod(tmp, stat.S_IMODE(os.stat(dest).st_mode))
                    except OSError:
                        pass
                os.replace(tmp, dest)
            else:
                _move_new(tmp, dest)
        except TdmsLensError:
            raise
        except (OSError, ValueError) as exc:  # ValueError: a name Windows will not accept
            raise TdmsLensError(f"Could not write {_text(dest)}: {_os_reason(exc)}"
                                + (" (is it open in another program?)" if os.name == "nt"
                                   and isinstance(exc, PermissionError) else "")) from None
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)
    result: Dict[str, Any] = {
        "path": src, "out": dest, "rows": written, "columns": len(chosen) + 1 + (1 if shared else 0),
        "channels": [_label(c.name) for c in chosen], "window": {"start": s, "stop": e, "step": step},
        "bytes": os.path.getsize(dest),
    }
    if rows_wanted > written:
        reason = stopped or (f"max_rows is {max_rows}" if rows == max_rows else
                             f"an export writes at most {MAX_EXPORT_CELLS:,} cells; export fewer channels")
        result["truncated"] = {"rows_in_window": rows_wanted, "reason": reason}
    return finite(result)


def _move_new(tmp: str, dest: str) -> None:
    """Move the finished export to ``dest`` only if nothing has been created there meanwhile."""
    exists = TdmsLensError(f"{_text(dest)} was created while exporting; it was left as it is. "
                           "Pass overwrite=true to replace it.")
    if os.name == "nt":
        try:
            os.rename(tmp, dest)  # Windows: fails if dest exists
        except FileExistsError:
            raise exists from None
        return
    try:
        os.link(tmp, dest)  # POSIX: fails if dest exists; the finally block removes tmp
    except FileExistsError:
        raise exists from None
    except OSError:  # no hard links on this file system: the check below leaves a short window
        if os.path.lexists(dest):
            raise exists from None
        os.rename(tmp, dest)


def _new_temp(dest: str) -> str:
    """Create an empty file next to ``dest``; created like any new file, so the umask applies."""
    folder = os.path.dirname(dest)
    for _ in range(100):
        tmp = os.path.join(folder, f".tdmslens-{os.urandom(6).hex()}.partial")
        try:
            os.close(os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666))
            return tmp
        except FileExistsError:
            continue
        except (OSError, ValueError) as exc:
            raise TdmsLensError(f"Could not write in {_text(folder)}: {_os_reason(exc)}") from None
    raise TdmsLensError(f"Could not create a temporary file in {_text(folder)}")


def _cell(v: Any) -> str:
    if isinstance(v, (np.float16, np.float32)):
        return str(v) if np.isfinite(v) else ("nan" if np.isnan(v) else ("inf" if v > 0 else "-inf"))
    if isinstance(v, (np.floating, float)):
        f = float(v)
        return repr(f) if math.isfinite(f) else ("nan" if math.isnan(f) else ("inf" if f > 0 else "-inf"))
    if isinstance(v, np.datetime64):
        return _iso(v) or ""
    if isinstance(v, (np.complexfloating, complex)):
        return repr(complex(v))
    if isinstance(v, (np.bool_, bool)):
        return "true" if v else "false"
    if isinstance(v, bytes):
        return _safe_text(v.decode("utf-8", "replace"))
    if isinstance(v, (str, np.str_)):
        return _safe_text(str(v))
    return str(v)


_FORMULA_START = ("=", "+", "-", "@", "\t", "\r")


# A formula character right after a separator: a spreadsheet that splits on ; or tab (many
# locales) would start a cell there.
_SEPARATED_FORMULA = re.compile(r"""([,;\t]\s*"?)([=+\-@])""")


def _safe_text(value: str) -> str:
    """Text a spreadsheet will not run as a formula.

    A leading = + - @ tab or CR gets a quote, and so does one of = + - @ that follows a
    comma, semicolon or tab inside the text.
    """
    value = _SEPARATED_FORMULA.sub(r"\1'\2", value)
    return "'" + value if value.startswith(_FORMULA_START) else value
