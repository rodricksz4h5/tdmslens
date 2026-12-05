"""The four agent tools: names, descriptions, JSON schemas and argument checking.

Both front ends (the MCP server and the Hermes plugin) use these, so an agent sees
the same tools and the same answers in either. ``call`` returns a dict; it raises
``TdmsLensError`` for a request it cannot serve.
"""

from __future__ import annotations

import json
import math
import os
from typing import Any, Callable, Dict, List, Optional

from . import core
from .core import TdmsLensError

PathCheck = Callable[[str], None]

_INDEX = {"type": "integer", "description": "Sample index; negative counts from the end."}

INFO = {
    "name": "tdms_info",
    "description": (
        "Describe a local NI TDMS file (LabVIEW, DAQmx, VeriStand, FlexLogger) without reading its samples: "
        "file, group and channel properties; each channel's data type, length and unit; and for waveform "
        "channels the sample rate, start time and duration. Use it first to learn the group and channel "
        "names the other tdms_ tools take. Channels are listed a page at a time."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Path to a .tdms file."},
            "group": {"type": "string", "description": "List only this group's channels."},
            "offset": {"type": "integer", "minimum": 0, "description": "First channel of the page (default 0)."},
            "limit": {"type": "integer", "minimum": 1, "maximum": core.MAX_PAGE,
                      "description": f"Channels per page (default {core.DEFAULT_PAGE})."},
        },
        "required": ["path"],
        "additionalProperties": False,
    },
}

STATS = {
    "name": "tdms_stats",
    "description": (
        "Exact statistics over every sample of TDMS channels, streamed from disk (not a preview). Numeric "
        "channels: count, NaN and infinity counts, min and max with the index and time where they occur, "
        "mean, standard deviation, RMS, and the longest run of one repeated value (a stuck or saturated "
        "sensor). With low and/or high: how many samples fall outside, the first and worst ones, and the "
        "excursions. Timestamp channels: order, nominal interval and gaps. Use start/stop to limit the "
        "window. Without group, every channel in the file."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Path to a .tdms file."},
            "group": {"type": "string", "description": "Group to summarise."},
            "channels": {"type": "array", "items": {"type": "string"}, "maxItems": core.MAX_STATS_CHANNELS,
                         "description": "Channels of that group (default: all of them)."},
            "start": dict(_INDEX, description="First sample index (default 0); negative counts from the end."),
            "stop": dict(_INDEX, description="Index after the last sample (default: the end)."),
            "low": {"type": "number", "description": "Lowest acceptable value for the range check."},
            "high": {"type": "number", "description": "Highest acceptable value for the range check."},
        },
        "required": ["path"],
        "additionalProperties": False,
    },
}

READ = {
    "name": "tdms_read",
    "description": (
        "Read samples of one TDMS channel. Returns at most max_points values: a window with more samples "
        "is reduced, by default to the lowest and highest sample of each equal bucket (mode 'minmax', "
        "so spikes and dropouts stay visible), or to every k-th sample (mode 'decimate'). Indices, and "
        "times for waveform channels, are returned with the values."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Path to a .tdms file."},
            "group": {"type": "string"},
            "channel": {"type": "string"},
            "start": dict(_INDEX, description="First sample index (default 0); negative counts from the end."),
            "stop": dict(_INDEX, description="Index after the last sample (default: the end)."),
            "max_points": {"type": "integer", "minimum": core.MIN_POINTS, "maximum": core.MAX_POINTS,
                           "description": f"Most values to return (default {core.DEFAULT_POINTS})."},
            "mode": {"type": "string", "enum": ["minmax", "decimate"],
                     "description": "How to reduce a long window (default minmax)."},
        },
        "required": ["path", "group", "channel"],
        "additionalProperties": False,
    },
}

EXPORT = {
    "name": "tdms_export",
    "description": (
        "Write channels of one TDMS group to a new CSV (or .tsv) file: an index column, a time_s column "
        "when the channels share waveform timing, then one column per channel. Will not replace an "
        "existing file unless overwrite is true, and never writes over the TDMS file. Use step to keep "
        f"every n-th sample. Stops at max_rows (default {core.DEFAULT_EXPORT_ROWS:,})."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Path to a .tdms file."},
            "out": {"type": "string", "description": "CSV file to write (.csv or .tsv)."},
            "group": {"type": "string"},
            "channels": {"type": "array", "items": {"type": "string"},
                         "description": "Channels of that group (default: all of them)."},
            "start": dict(_INDEX, description="First sample index (default 0); negative counts from the end."),
            "stop": dict(_INDEX, description="Index after the last sample (default: the end)."),
            "step": {"type": "integer", "minimum": 1, "description": "Keep every n-th sample (default 1)."},
            "max_rows": {"type": "integer", "minimum": 1, "maximum": core.MAX_EXPORT_ROWS},
            "overwrite": {"type": "boolean", "description": "Replace out if it exists (default false)."},
        },
        "required": ["path", "out", "group"],
        "additionalProperties": False,
    },
}

SCHEMAS = [INFO, STATS, READ, EXPORT]
READ_ONLY = {"tdms_info", "tdms_stats", "tdms_read"}


# --- Argument checking -------------------------------------------------------------
def _unknown(args: Dict[str, Any], schema: Dict[str, Any]) -> None:
    extra = sorted(set(args) - set(schema["parameters"]["properties"]), key=str)
    if extra:
        shown = ", ".join(core._label(k) for k in extra[:10])
        more = f" and {len(extra) - 10} more" if len(extra) > 10 else ""
        raise TdmsLensError(f"Unknown argument(s) for {schema['name']}: {shown}{more}")
    missing = [k for k in schema["parameters"]["required"] if args.get(k) is None]
    if missing:
        raise TdmsLensError(f"{schema['name']} needs: {', '.join(missing)}")


def _int(args: Dict[str, Any], key: str, default: Optional[int] = None) -> Optional[int]:
    v = args.get(key)
    if v is None:
        return default
    if isinstance(v, bool) or not isinstance(v, (int, float)) or (isinstance(v, float) and not v.is_integer()):
        raise TdmsLensError(f"'{key}' must be an integer")
    return int(v)


def _num(args: Dict[str, Any], key: str) -> Optional[float]:
    v = args.get(key)
    if v is None:
        return None
    if not core._finite_number(v):
        raise TdmsLensError(f"'{key}' must be a finite number")
    return float(v)


def _str(args: Dict[str, Any], key: str) -> Optional[str]:
    v = args.get(key)
    if v is None:
        return None
    if not isinstance(v, str):
        raise TdmsLensError(f"'{key}' must be a string")
    return v


def _strs(args: Dict[str, Any], key: str) -> Optional[List[str]]:
    v = args.get(key)
    if v is None:
        return None
    if not isinstance(v, list) or not all(isinstance(x, str) for x in v):
        raise TdmsLensError(f"'{key}' must be a list of strings")
    return v


def _bool(args: Dict[str, Any], key: str) -> bool:
    v = args.get(key, False)
    if not isinstance(v, bool):
        raise TdmsLensError(f"'{key}' must be true or false")
    return v


def call(name: str, args: Dict[str, Any], check_read: Optional[PathCheck] = None,
         check_write: Optional[PathCheck] = None) -> Dict[str, Any]:
    """Run tool ``name``. ``check_read``/``check_write`` may refuse a path by raising.

    The checks run on the absolute path before tdmslens touches the file or follows a link.
    """
    result = _call(name, args, check_read, check_write)
    size = len(json.dumps(result, allow_nan=False))
    if size > core.MAX_RESULT_CHARS:
        raise TdmsLensError(f"The result is {size:,} characters, over the {core.MAX_RESULT_CHARS:,} limit; "
                            "ask for fewer channels, a smaller page or fewer points")
    return result


def _call(name: str, args: Dict[str, Any], check_read: Optional[PathCheck],
          check_write: Optional[PathCheck]) -> Dict[str, Any]:
    if not isinstance(args, dict):
        raise TdmsLensError("Arguments must be an object")
    schema = {s["name"]: s for s in SCHEMAS}.get(name)
    if schema is None:
        raise TdmsLensError(f"Unknown tool {core._label(name)!r}")
    _unknown(args, schema)
    path = core.clean_path(args["path"])
    if check_read:
        check_read(path)
        if os.path.exists(path + "_index"):  # npTDMS reads the index file when it is there
            check_read(path + "_index")
    path = core.admit_input(path)
    channels = _strs(args, "channels")
    if channels is not None:
        limit = core.MAX_STATS_CHANNELS if name == "tdms_stats" else core.MAX_EXPORT_CHANNELS
        if len(set(channels)) > limit:
            raise TdmsLensError(f"{len(set(channels))} channels named; at most {limit} per call")
    if name == "tdms_info":
        return core.info(path, group=_str(args, "group"), offset=_int(args, "offset", 0),
                         limit=_int(args, "limit", core.DEFAULT_PAGE))
    if name == "tdms_stats":
        return core.stats(path, group=_str(args, "group"), channels=channels,
                          start=_int(args, "start"), stop=_int(args, "stop"),
                          low=_num(args, "low"), high=_num(args, "high"))
    if name == "tdms_read":
        return core.read(path, _str(args, "group"), _str(args, "channel"), start=_int(args, "start"),
                         stop=_int(args, "stop"), max_points=_int(args, "max_points", core.DEFAULT_POINTS),
                         mode=_str(args, "mode") or "minmax")
    overwrite = _bool(args, "overwrite")
    out = core.clean_path(args["out"], "out")
    if check_write:
        check_write(out)
    out = core.admit_output(out, path, overwrite)
    return core.export_csv(path, out, _str(args, "group"), channels=channels,
                           start=_int(args, "start"), stop=_int(args, "stop"), step=_int(args, "step", 1),
                           max_rows=_int(args, "max_rows", core.DEFAULT_EXPORT_ROWS), overwrite=overwrite)
