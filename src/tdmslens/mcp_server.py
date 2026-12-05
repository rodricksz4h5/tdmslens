"""MCP server exposing the tdmslens tools over stdio.

Run ``uvx tdmslens-mcp`` (or ``python -m tdmslens.mcp_server`` with ``tdmslens[mcp]``) from any MCP
client: Claude Code, Claude Desktop, Cursor, VS Code, Codex, Hermes and others.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any, Dict, List, Optional

from . import __version__
from . import tools
from .core import TdmsLensError

try:
    from mcp.server.mcpserver import MCPServer
    from mcp.server.mcpserver.exceptions import ToolError
    from mcp.types import ToolAnnotations
except ImportError as exc:  # pragma: no cover - depends on the optional extra
    raise SystemExit("tdmslens-mcp needs the MCP SDK 2.x: pip install tdmslens-mcp") from exc


def _run(name: str, args: Dict[str, Any]) -> str:
    """Run a tool; a request it cannot serve becomes an MCP tool error (isError) with the reason."""
    try:
        return json.dumps(tools.call(name, {k: v for k, v in args.items() if v is not None}), allow_nan=False)
    except TdmsLensError as exc:
        raise ToolError(str(exc)) from None


def build() -> "MCPServer":
    server = MCPServer(
        name="tdmslens", version=__version__,
        instructions=("Inspect NI TDMS measurement files. Call tdms_info first for group and channel names, "
                      "then tdms_stats for exact whole-file statistics and tdms_read for samples."),
    )
    ro = ToolAnnotations(read_only_hint=True, destructive_hint=False, idempotent_hint=True,
                         open_world_hint=False)
    # writes a file, and with overwrite=true replaces one
    rw = ToolAnnotations(read_only_hint=False, destructive_hint=True, idempotent_hint=True,
                         open_world_hint=False)

    @server.tool(name="tdms_info", description=tools.INFO["description"], annotations=ro)
    async def tdms_info(path: str, group: Optional[str] = None, offset: int = 0,
                        limit: int = 100) -> str:
        return await asyncio.to_thread(_run, "tdms_info", dict(path=path, group=group, offset=offset,
                                                                limit=limit))

    @server.tool(name="tdms_stats", description=tools.STATS["description"], annotations=ro)
    async def tdms_stats(path: str, group: Optional[str] = None, channels: Optional[List[str]] = None,
                         start: Optional[int] = None, stop: Optional[int] = None,
                         low: Optional[float] = None, high: Optional[float] = None) -> str:
        return await asyncio.to_thread(_run, "tdms_stats", dict(path=path, group=group, channels=channels,
                                                                 start=start, stop=stop, low=low, high=high))

    @server.tool(name="tdms_read", description=tools.READ["description"], annotations=ro)
    async def tdms_read(path: str, group: str, channel: str, start: Optional[int] = None,
                        stop: Optional[int] = None, max_points: int = 500, mode: str = "minmax") -> str:
        return await asyncio.to_thread(_run, "tdms_read", dict(path=path, group=group, channel=channel,
                                                                start=start, stop=stop,
                                                                max_points=max_points, mode=mode))

    @server.tool(name="tdms_export", description=tools.EXPORT["description"], annotations=rw)
    async def tdms_export(path: str, out: str, group: str, channels: Optional[List[str]] = None,
                          start: Optional[int] = None, stop: Optional[int] = None, step: int = 1,
                          max_rows: int = 1_000_000, overwrite: bool = False) -> str:
        return await asyncio.to_thread(_run, "tdms_export", dict(path=path, out=out, group=group,
                                                                  channels=channels, start=start, stop=stop,
                                                                  step=step, max_rows=max_rows,
                                                                  overwrite=overwrite))

    return server


def main() -> None:
    build().run("stdio")


if __name__ == "__main__":
    main()
