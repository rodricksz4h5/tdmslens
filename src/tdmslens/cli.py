"""Command line: ``tdmslens info|stats|read|export FILE ...``; prints JSON."""

from __future__ import annotations

import argparse
import json
import sys
from typing import List, Optional

from . import __version__, core, tools
from .core import TdmsLensError


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(prog="tdmslens", description="Inspect NI TDMS files; prints JSON.")
    p.add_argument("--version", action="version", version=f"tdmslens {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    i = sub.add_parser("info", help="groups, channels and properties")
    i.add_argument("path")
    i.add_argument("--group")
    i.add_argument("--offset", type=int)
    i.add_argument("--limit", type=int)

    s = sub.add_parser("stats", help="exact statistics over every sample")
    s.add_argument("path")
    s.add_argument("--group")
    s.add_argument("--channel", dest="channels", action="append")
    s.add_argument("--start", type=int)
    s.add_argument("--stop", type=int)
    s.add_argument("--low", type=float)
    s.add_argument("--high", type=float)

    r = sub.add_parser("read", help="samples of one channel, reduced to max-points")
    r.add_argument("path")
    r.add_argument("group")
    r.add_argument("channel")
    r.add_argument("--start", type=int)
    r.add_argument("--stop", type=int)
    r.add_argument("--max-points", dest="max_points", type=int)
    r.add_argument("--mode", choices=["minmax", "decimate"])

    e = sub.add_parser("export", help="write a group's channels to CSV")
    e.add_argument("path")
    e.add_argument("out")
    e.add_argument("group")
    e.add_argument("--channel", dest="channels", action="append")
    e.add_argument("--start", type=int)
    e.add_argument("--stop", type=int)
    e.add_argument("--step", type=int)
    e.add_argument("--max-rows", dest="max_rows", type=int)
    e.add_argument("--overwrite", action="store_true", default=None)

    a = p.parse_args(argv)
    args = {k: v for k, v in vars(a).items() if k != "cmd" and v is not None}
    before = core.allow_all_unc
    core.allow_all_unc = True  # a person typed these paths; the network-path rule guards agent calls
    try:
        result = tools.call(f"tdms_{a.cmd}", args)
    except TdmsLensError as exc:
        print(f"tdmslens: {exc}", file=sys.stderr)
        return 2
    finally:
        core.allow_all_unc = before
    json.dump(result, sys.stdout, indent=2, allow_nan=False)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
