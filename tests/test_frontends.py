"""The shared tool layer, the CLI, the MCP server and the Hermes plugin."""

import asyncio
import importlib.util
import json
import os
import sys
import types

import numpy as np
import pytest
from nptdms import ChannelObject

from tdmslens import cli, tools
from tdmslens.core import TdmsLensError

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture
def tdms(write_tdms):
    return write_tdms([[ChannelObject("G", "a", np.arange(10.0), {"unit_string": "V"})]])


# --- tools.call --------------------------------------------------------------------
def test_call_checks_arguments(tdms):
    with pytest.raises(TdmsLensError, match="Unknown argument"):
        tools.call("tdms_info", {"path": tdms, "bogus": 1})
    with pytest.raises(TdmsLensError, match="needs: group, channel"):
        tools.call("tdms_read", {"path": tdms})
    with pytest.raises(TdmsLensError, match="'start' must be an integer"):
        tools.call("tdms_stats", {"path": tdms, "start": 1.5})
    with pytest.raises(TdmsLensError, match="'start' must be an integer"):
        tools.call("tdms_stats", {"path": tdms, "start": True})
    with pytest.raises(TdmsLensError, match="'low' must be a finite number"):
        tools.call("tdms_stats", {"path": tdms, "low": float("nan")})
    with pytest.raises(TdmsLensError, match="'overwrite' must be true or false"):
        tools.call("tdms_export", {"path": tdms, "out": tdms + ".csv", "group": "G", "overwrite": "yes"})
    with pytest.raises(TdmsLensError, match="Unknown tool"):
        tools.call("tdms_delete", {"path": tdms})


def test_call_runs_path_checks_before_reading_and_writing(tdms, tmp_path):
    seen = []

    def deny_read(p):
        seen.append(("r", p))
        raise TdmsLensError("read denied")

    with pytest.raises(TdmsLensError, match="read denied"):
        tools.call("tdms_info", {"path": tdms}, check_read=deny_read)
    assert seen == [("r", os.path.abspath(tdms))]

    def deny_write(p):
        raise TdmsLensError("write denied")
    out = tmp_path / "o.csv"
    with pytest.raises(TdmsLensError, match="write denied"):
        tools.call("tdms_export", {"path": tdms, "out": str(out), "group": "G"}, check_write=deny_write)
    assert not out.exists()


def test_call_checks_index_file(tdms):
    open(tdms + "_index", "wb").close()
    checked = []
    tools.call("tdms_info", {"path": tdms}, check_read=checked.append)
    assert checked == [os.path.abspath(tdms), os.path.abspath(tdms) + "_index"]


def test_schemas_are_closed():
    for s in tools.SCHEMAS:
        assert s["parameters"]["additionalProperties"] is False
        assert set(s["parameters"]["required"]) <= set(s["parameters"]["properties"])


# --- CLI ---------------------------------------------------------------------------
def test_cli(tdms, capsys, tmp_path):
    assert cli.main(["stats", tdms, "--low", "2"]) == 0
    r = json.loads(capsys.readouterr().out)
    assert r["channels"][0]["range_check"]["below"] == 2
    assert cli.main(["read", tdms, "G", "a", "--max-points", "4", "--mode", "decimate"]) == 0
    assert json.loads(capsys.readouterr().out)["values"] == [0.0, 3.0, 6.0, 9.0]
    out = str(tmp_path / "o.csv")
    assert cli.main(["export", tdms, out, "G"]) == 0
    assert cli.main(["export", tdms, out, "G"]) == 2
    assert "exists; pass overwrite=true" in capsys.readouterr().err
    assert cli.main(["export", tdms, out, "G", "--overwrite"]) == 0


# --- MCP ---------------------------------------------------------------------------
def _mcp():
    pytest.importorskip("mcp")
    from tdmslens import mcp_server
    return mcp_server.build()


def test_mcp_tools(tdms, tmp_path):
    server = _mcp()

    async def go():
        listed = await server.list_tools()
        names = {t.name: t for t in listed}
        assert set(names) == {"tdms_info", "tdms_stats", "tdms_read", "tdms_export"}
        assert names["tdms_info"].annotations.read_only_hint is True
        assert names["tdms_export"].annotations.read_only_hint is False
        res = await server.call_tool("tdms_stats", {"path": tdms, "high": 5})
        return res
    res = asyncio.run(go())
    text = _text(res)
    assert json.loads(text)["channels"][0]["range_check"]["above"] == 4

    async def bad():
        return await server.call_tool("tdms_read", {"path": tdms, "group": "G", "channel": "nope"})
    from mcp.server.mcpserver.exceptions import ToolError
    with pytest.raises(ToolError, match="No channel 'nope'"):
        asyncio.run(bad())


def _text(res):
    """MCPServer.call_tool returns content blocks (and maybe structured output)."""
    blocks = res[0] if isinstance(res, tuple) else res
    if hasattr(blocks, "content"):
        blocks = blocks.content
    return blocks[0].text


# --- Hermes plugin -----------------------------------------------------------------
def _load_plugin(monkeypatch, file_safety=None):
    if file_safety is not None:
        agent = types.ModuleType("agent")
        agent.file_safety = file_safety
        monkeypatch.setitem(sys.modules, "agent", agent)
        monkeypatch.setitem(sys.modules, "agent.file_safety", file_safety)
    spec = importlib.util.spec_from_file_location(
        "tdmslens_hermes", os.path.join(ROOT, "hermes", "__init__.py"),
        submodule_search_locations=[os.path.join(ROOT, "hermes")])
    mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "tdmslens_hermes", mod)
    spec.loader.exec_module(mod)
    registered = {}

    class Ctx:
        def register_tool(self, name, toolset, schema, handler, **kw):
            registered[name] = (toolset, schema, handler)
    mod.register(Ctx())
    return registered


def test_hermes_registers_four_tools(monkeypatch, tdms):
    reg = _load_plugin(monkeypatch)
    assert set(reg) == {"tdms_info", "tdms_stats", "tdms_read", "tdms_export"}
    toolset, schema, handler = reg["tdms_info"]
    assert toolset == "tdmslens" and schema["name"] == "tdms_info"
    out = json.loads(handler({"path": tdms}))
    assert out["channels"][0]["unit"] == "V"
    assert json.loads(handler("not a dict"))["ok"] is False


def test_hermes_denylists(monkeypatch, tdms, tmp_path):
    fs = types.ModuleType("agent.file_safety")
    fs.get_read_block_error = lambda p: "Access denied: secret" if p.endswith("secret.tdms") else None
    fs.get_write_denied_error = lambda p, verb="Write": f"{verb} denied: protected" if "prot" in p else None
    fs.is_write_approval_required = lambda p: p.endswith("rc.csv")
    reg = _load_plugin(monkeypatch, fs)
    info = reg["tdms_info"][2]
    export = reg["tdms_export"][2]

    secret = tmp_path / "secret.tdms"
    secret.write_bytes(open(tdms, "rb").read())
    assert json.loads(info({"path": str(secret)}))["error"] == "Access denied: secret"
    r = json.loads(export({"path": tdms, "out": str(tmp_path / "prot.csv"), "group": "G"}))
    assert r == {"ok": False, "error": "Export denied: protected"}
    r = json.loads(export({"path": tdms, "out": str(tmp_path / "rc.csv"), "group": "G"}))
    assert "needs a person's approval" in r["error"]
    assert not (tmp_path / "prot.csv").exists() and not (tmp_path / "rc.csv").exists()
    ok = json.loads(export({"path": tdms, "out": str(tmp_path / "fine.csv"), "group": "G"}))
    assert ok["rows"] == 10


def test_hermes_denylist_failure_refuses(monkeypatch, tdms):
    fs = types.ModuleType("agent.file_safety")

    def broken(p):
        raise RuntimeError("x")
    fs.get_read_block_error = broken
    reg = _load_plugin(monkeypatch, fs)
    r = json.loads(reg["tdms_info"][2]({"path": tdms}))
    assert "read denylist check failed" in r["error"]


def test_plugin_yaml_matches_schemas():
    text = open(os.path.join(ROOT, "hermes", "plugin.yaml"), encoding="utf-8").read()
    for s in tools.SCHEMAS:
        assert f"  - {s['name']}" in text
