"""Regression tests for the independent review's findings (2026-12-05)."""

import json
import os
import stat
import sys
import types

import numpy as np
import pytest
from nptdms import ChannelObject

from tdmslens import core, tools
from tdmslens.core import TdmsLensError


def test_int64_min_max_above_2_53(write_tdms, small_blocks):
    x = np.array([2**62 + 1, 2**62, 2**62 + 3, 2**62 + 2], dtype=np.int64)
    path = write_tdms([[ChannelObject("G", "i", x)]])
    for block in (1, 3, 1 << 20):
        small_blocks(block)
        r = core.stats(path)["channels"][0]
        assert (r["min"], r["min_at"]["index"]) == (2**62, 1)
        assert (r["max"], r["max_at"]["index"]) == (2**62 + 3, 2)


def test_minmax_read_keeps_nan_dropouts(write_tdms, small_blocks):
    x = np.zeros(10_000)
    x[5000:5100] = np.nan
    x[123] = 4.0
    path = write_tdms([[ChannelObject("G", "x", x)]])
    for block in (7, 1 << 20):
        small_blocks(block)
        r = core.read(path, "G", "x", max_points=100)
        assert len(r["values"]) <= 100
        nulls = [i for i, v in zip(r["indices"], r["values"]) if v is None]
        assert nulls and all(5000 <= i < 5100 for i in nulls)
        assert 4.0 in r["values"]


def test_integer_minmax_read_uses_two_points_per_bucket(write_tdms):
    path = write_tdms([[ChannelObject("G", "i", np.arange(10_000, dtype=np.int32))]])
    r = core.read(path, "G", "i", max_points=100)
    assert r["bucket"] == 200 and len(r["values"]) == 100


def test_export_write_failure_is_a_clean_error(write_tdms, tmp_path, monkeypatch):
    path = write_tdms([[ChannelObject("G", "a", np.arange(3.0))]])

    def locked(src, dst):
        raise PermissionError(13, "Access is denied")
    for move in ("replace", "rename", "link"):  # a new file is moved with rename (Windows) or link
        monkeypatch.setattr(core.os, move, locked)
    with pytest.raises(TdmsLensError, match="Could not write .*o.csv: Access is denied"):
        core.export_csv(path, str(tmp_path / "o.csv"), "G")
    assert sorted(os.listdir(tmp_path)) == ["t.tdms"]
    (tmp_path / "o.csv").write_text("old")
    with pytest.raises(TdmsLensError, match="Could not write .*o.csv: Access is denied"):
        core.export_csv(path, str(tmp_path / "o.csv"), "G", overwrite=True)
    assert sorted(os.listdir(tmp_path)) == ["o.csv", "t.tdms"]
    assert (tmp_path / "o.csv").read_text() == "old"


def test_huge_wf_increment_does_not_crash(write_tdms):
    path = write_tdms([[ChannelObject("G", "x", np.arange(5.0), {
        "wf_increment": 1e300, "wf_start_time": np.datetime64("2026-01-01T00:00:00", "us")})]])
    info = core.info(path)
    json.dumps(info, allow_nan=False)
    assert info["channels"][0]["waveform"]["end_time"] is None
    s = core.stats(path)["channels"][0]
    assert s["max_at"]["time"] is None and s["max_at"]["time_s"] == 4e300
    assert core.read(path, "G", "x")["values"] == [0.0, 1.0, 2.0, 3.0, 4.0]


def test_huge_integer_bounds_are_refused(write_tdms):
    path = write_tdms([[ChannelObject("G", "a", np.arange(3.0))]])
    with pytest.raises(TdmsLensError, match="'low' must be a finite number"):
        tools.call("tdms_stats", {"path": path, "low": 10**400})
    with pytest.raises(TdmsLensError, match="'high' must be a finite number"):
        core.stats(path, high=10**400)
    assert core.stats(path, low=1, high=2)["channels"][0]["range_check"]["below"] == 1


def test_export_block_shrinks_with_channel_count(write_tdms, tmp_path, small_blocks, monkeypatch):
    path = write_tdms([[ChannelObject("G", f"c{i}", np.arange(100.0)) for i in range(10)]])
    small_blocks(50)
    seen = []
    real = core._read_range

    def spy(ch, start, count):
        seen.append(count)
        return real(ch, start, count)
    monkeypatch.setattr(core, "_read_range", spy)
    core.export_csv(path, str(tmp_path / "o.csv"), "G")
    assert max(seen) * 10 <= 50


def test_float32_values_are_shortest(write_tdms, tmp_path):
    path = write_tdms([[ChannelObject("G", "f", np.array([0.1, 2.5, np.nan], dtype=np.float32))]])
    out = tmp_path / "o.csv"
    core.export_csv(path, str(out), "G")
    assert out.read_text().splitlines()[1:] == ["0,0.1", "1,2.5", "2,nan"]
    assert core.read(path, "G", "f")["values"] == [0.1, 2.5, None]
    assert core.stats(path)["channels"][0]["max"] == 2.5


@pytest.mark.skipif(os.name == "nt", reason="POSIX permissions")
def test_export_respects_umask(write_tdms, tmp_path):
    path = write_tdms([[ChannelObject("G", "a", np.arange(3.0))]])
    old = os.umask(0o077)
    try:
        core.export_csv(path, str(tmp_path / "o.csv"), "G")
    finally:
        os.umask(old)
    assert stat.S_IMODE(os.stat(tmp_path / "o.csv").st_mode) == 0o600


def test_info_property_text_is_budgeted(write_tdms, monkeypatch):
    monkeypatch.setattr(core, "INFO_PROPERTY_CHARS", 12_000)  # room for two channels' properties
    props = {f"p{i}": "x" * 250 for i in range(20)}
    path = write_tdms([[ChannelObject("G", f"c{i}", np.arange(2.0), props) for i in range(10)]])
    r = core.info(path)
    assert len(json.dumps(r)) < 20_000
    assert r["properties_not_shown"]["objects"] == 8
    assert "..." in r["channels"][2]["properties"]
    assert r["channels"][0]["properties"]["p0"].startswith("x")


def test_hermes_read_check_fails_closed_without_the_function(monkeypatch, write_tdms):
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), "hermes"))
    try:
        import tdmslens_tools as ht
    finally:
        sys.path.pop(0)
    agent = types.ModuleType("agent")
    agent.file_safety = types.ModuleType("agent.file_safety")  # present, but without the function
    monkeypatch.setitem(sys.modules, "agent", agent)
    monkeypatch.setitem(sys.modules, "agent.file_safety", agent.file_safety)
    path = write_tdms([[ChannelObject("G", "a", np.arange(3.0))]])
    r = json.loads(ht.handler("tdms_info")({"path": path}))
    assert r["ok"] is False and "read denylist check failed" in r["error"]


def test_mcp_marks_export_destructive():
    pytest.importorskip("mcp")
    import asyncio
    from tdmslens import mcp_server
    tools_ = {t.name: t for t in asyncio.run(mcp_server.build().list_tools())}
    assert tools_["tdms_export"].annotations.destructive_hint is True
    assert tools_["tdms_read"].annotations.destructive_hint is False
