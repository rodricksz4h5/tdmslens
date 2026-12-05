"""The installed tdmslens-mcp command, driven over stdio by the MCP client SDK."""

import asyncio
import json
import os
import shutil
import sys

import numpy as np
import pytest
from nptdms import ChannelObject

mcp = pytest.importorskip("mcp")
from mcp import ClientSession, StdioServerParameters  # noqa: E402
from mcp.client.stdio import stdio_client  # noqa: E402


def _command():
    exe = shutil.which("tdmslens-mcp", path=os.path.dirname(sys.executable))
    if exe:
        return exe, []
    return sys.executable, ["-m", "tdmslens.mcp_server"]


def test_stdio_round_trip(write_tdms, tmp_path):
    path = write_tdms([[ChannelObject("Rig", "P", np.r_[np.zeros(5000), 7.5, np.zeros(4999)],
                                      {"wf_increment": 0.001, "unit_string": "bar"})]])
    cmd, args = _command()

    async def go():
        params = StdioServerParameters(command=cmd, args=args, env={**os.environ, "HOME": str(tmp_path)})
        async with stdio_client(params) as (r, w):
            async with ClientSession(r, w) as s:
                init = await s.initialize()
                tools = (await s.list_tools()).tools
                stats = await s.call_tool("tdms_stats", {"path": path, "high": 5})
                read = await s.call_tool("tdms_read", {"path": path, "group": "Rig", "channel": "P",
                                                       "max_points": 20})
                bad = await s.call_tool("tdms_info", {"path": str(tmp_path / "missing.tdms")})
                return init, tools, stats, read, bad

    init, tools, stats, read, bad = asyncio.run(go())
    assert init.server_info.name == "tdmslens"
    assert {t.name for t in tools} == {"tdms_info", "tdms_stats", "tdms_read", "tdms_export"}
    s = json.loads(stats.content[0].text)["channels"][0]
    assert s["range_check"]["first_above"] == {"index": 5000, "time_s": 5.0}
    r = json.loads(read.content[0].text)
    assert 7.5 in r["values"] and len(r["values"]) <= 20
    assert bad.is_error is True and "File not found" in bad.content[0].text
