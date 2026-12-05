import json
import math
import os

import numpy as np
import pytest
from nptdms import ChannelObject, GroupObject, RootObject

from conftest import waveform
from tdmslens import core
from tdmslens.core import TdmsLensError


# --- info --------------------------------------------------------------------------
def test_info_lists_layout_without_samples(write_tdms):
    path = write_tdms([[
        RootObject({"title": "run 7", "operator": "ana"}),
        GroupObject("DAQ", {"rig": "B2"}),
        waveform("DAQ", "V", np.zeros(1000), inc=0.0005, start="2026-03-01T10:00:00", unit="V"),
        ChannelObject("DAQ", "label", np.array(["a", "b"])),
        ChannelObject("Log", "t", np.array(["2026-03-01T10:00:00", "2026-03-01T10:00:01"],
                                            dtype="datetime64[us]")),
    ]])
    r = core.info(path)
    json.dumps(r)
    assert r["group_count"] == 2 and r["channel_count"] == 3
    assert r["properties"] == {"title": "run 7", "operator": "ana"}
    v = r["channels"][0]
    assert (v["group"], v["channel"], v["kind"], v["length"], v["unit"]) == ("DAQ", "V", "float", 1000, "V")
    assert v["waveform"]["sample_rate_hz"] == 2000.0
    assert v["waveform"]["duration_s"] == 0.5
    assert v["waveform"]["start_time"] == "2026-03-01T10:00:00.000000Z"
    assert v["waveform"]["end_time"] == "2026-03-01T10:00:00.499500Z"
    assert [c["kind"] for c in r["channels"]] == ["float", "string", "timestamp"]


def test_info_pages_and_filters(write_tdms):
    path = write_tdms([[ChannelObject("G", f"c{i}", np.arange(3.0)) for i in range(7)]
                       + [ChannelObject("H", "x", np.arange(2.0))]])
    r = core.info(path, group="G", offset=5, limit=5)
    assert [c["channel"] for c in r["channels"]] == ["c5", "c6"]
    assert r["page"] == {"offset": 5, "limit": 5, "matched": 7, "next_offset": None}
    r = core.info(path, limit=3)
    assert r["page"]["next_offset"] == 3
    with pytest.raises(TdmsLensError, match="No group 'Q'; groups: 'G', 'H'"):
        core.info(path, group="Q")


def test_info_caps_properties_and_text(write_tdms):
    props = {f"p{i}": "x" * 1000 for i in range(core.MAX_PROPERTIES + 5)}
    path = write_tdms([[ChannelObject("G", "c", np.arange(3.0), props)]])
    p = core.info(path)["channels"][0]["properties"]
    assert len(p) == core.MAX_PROPERTIES + 1
    assert p["..."] == "5 more properties not shown"
    assert p["p0"].endswith("(1000 characters)") and len(p["p0"]) < 400


def test_info_counts_segments(write_tdms):
    path = write_tdms([[ChannelObject("G", "c", np.arange(10.0))],
                       [ChannelObject("G", "c", np.arange(5.0))]])
    assert core.info(path)["channels"][0]["length"] == 15


def test_info_reports_truncated_final_segment(write_tdms):
    path = write_tdms([[ChannelObject("G", "c", np.arange(100.0))],
                       [ChannelObject("G", "c", np.arange(100.0))]])
    size = os.path.getsize(path)
    with open(path, "r+b") as fh:
        fh.truncate(size - 400)
    r = core.info(path)
    assert r["incomplete_final_segment"] is True
    assert r["channels"][0]["length"] == 150


def test_not_a_tdms_file(tmp_path):
    p = tmp_path / "x.tdms"
    p.write_bytes(b"hello, this is not TDMS at all" * 10)
    with pytest.raises(TdmsLensError, match="not a readable TDMS file"):
        core.info(str(p))


def test_paths_refused(tmp_path):
    with pytest.raises(TdmsLensError, match="File not found"):
        core.info(str(tmp_path / "missing.tdms"))
    with pytest.raises(TdmsLensError, match="not a regular file"):
        core.info(str(tmp_path))
    with pytest.raises(TdmsLensError, match="non-empty string"):
        core.info("  ")
    with pytest.raises(TdmsLensError, match="NUL"):
        core.info("a\x00b")
    if os.name == "nt":
        with pytest.raises(TdmsLensError, match="namespace"):
            core.info(r"\\?\C:\x.tdms")
    else:
        with pytest.raises(TdmsLensError, match="device"):
            core.info("/dev/zero")


# --- stats: against numpy ----------------------------------------------------------
def _oracle_run(x):
    best = (1, 0, x[0])
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and x[j + 1] == x[i]:
            j += 1
        if j - i + 1 > best[0]:
            best = (j - i + 1, i, x[i])
        i = j + 1
    return best


@pytest.mark.parametrize("block", [1, 2, 3, 7, 64, 1 << 20])
@pytest.mark.parametrize("seed", range(6))
def test_numeric_stats_match_numpy(write_tdms, small_blocks, block, seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(1, 400))
    x = np.round(rng.normal(size=n) * 3, 0)  # rounding makes repeated runs
    if n > 10:
        x[rng.integers(0, n, 3)] = np.nan
        x[rng.integers(0, n)] = np.inf
        s = int(rng.integers(0, n - 5))
        x[s:s + 5] = 7.0  # a stuck stretch
    segs = np.array_split(x, int(rng.integers(1, 5)))
    path = write_tdms([[ChannelObject("G", "x", seg)] for seg in segs if seg.size] or
                      [[ChannelObject("G", "x", x)]])
    small_blocks(block)
    r = core.stats(path, group="G", low=-2.0, high=2.0)["channels"][0]
    fin = x[np.isfinite(x)]
    assert r["count"] == n
    assert r["nan"] == int(np.isnan(x).sum())
    if fin.size:
        assert r["min"] == fin.min() and r["max"] == fin.max()
        assert x[r["min_at"]["index"]] == fin.min() and r["min_at"]["index"] == int(np.flatnonzero(x == fin.min())[0])
        assert r["max_at"]["index"] == int(np.flatnonzero(x == fin.max())[0])
        assert math.isclose(r["mean"], fin.mean(), rel_tol=1e-9, abs_tol=1e-9)
        assert math.isclose(r["std"], fin.std(), rel_tol=1e-9, abs_tol=1e-9)
        assert math.isclose(r["rms"], math.sqrt((fin ** 2).mean()), rel_tol=1e-9, abs_tol=1e-9)
    length, start, value = _oracle_run(x)
    if length > 1:
        assert r["longest_constant_run"]["length"] == length
        assert r["longest_constant_run"]["start"] == start
    else:
        assert "longest_constant_run" not in r
    rc = r["range_check"]
    with np.errstate(invalid="ignore"):
        lo, hi = x < -2, x > 2
    assert rc["below"] == int(lo.sum()) and rc["above"] == int(hi.sum())
    out = lo | hi
    starts = np.flatnonzero(np.diff(np.concatenate(([0], out.astype(int), [0]))) == 1)
    ends = np.flatnonzero(np.diff(np.concatenate(([0], out.astype(int), [0]))) == -1)
    assert rc["excursions"] == starts.size
    listed = rc["excursions_listed"]
    assert [e["start"] for e in listed] == starts[:core.MAX_EVENTS].tolist()
    assert [e["length"] for e in listed] == (ends - starts)[:core.MAX_EVENTS].tolist()
    for e in listed:
        seg = x[e["start"]:e["start"] + e["length"]]
        dist = np.maximum(-2 - seg, seg - 2)
        peak = seg[np.argmax(dist)]
        assert e["peak"] == (peak if np.isfinite(peak) else None)


def test_integer_stats_exact(write_tdms, small_blocks):
    x = np.array([5, -3, 2**40, 7, 7, 7, -2**40], dtype=np.int64)
    path = write_tdms([[ChannelObject("G", "i", x)]])
    small_blocks(2)
    r = core.stats(path)["channels"][0]
    assert (r["kind"], r["min"], r["max"]) == ("integer", -2**40, 2**40)
    assert r["longest_constant_run"] == {"value": 7, "start": 3, "length": 3}


def test_stats_window_and_times(write_tdms):
    x = np.arange(100.0)
    path = write_tdms([[waveform("G", "x", x, inc=0.01, start="2026-01-01T00:00:00")]])
    r = core.stats(path, group="G", channels=["x"], start=10, stop=-10)["channels"][0]
    assert r["window"] == {"start": 10, "stop": 90}
    assert (r["count"], r["min"], r["max"]) == (80, 10.0, 89.0)
    assert r["max_at"] == {"index": 89, "time_s": 0.89, "time": "2026-01-01T00:00:00.890000Z"}


def test_stats_timestamp_gaps(write_tdms, small_blocks):
    base = np.datetime64("2026-05-01T00:00:00", "us")
    steps = np.full(999, 10_000, dtype=np.int64)  # 10 ms
    steps[300] = 250_000                          # a 250 ms gap
    steps[700] = -5_000                           # clock stepped back
    steps[800] = 0                                # repeated stamp
    t = base + np.concatenate(([0], np.cumsum(steps))).astype("timedelta64[us]")
    path = write_tdms([[ChannelObject("G", "t", t)]])
    for block in (5, 1 << 20):
        small_blocks(block)
        r = core.stats(path)["channels"][0]
        assert r["kind"] == "timestamp"
        assert r["nominal_interval_s"] == 0.01
        assert r["gaps"]["count"] == 1
        assert r["gaps"]["listed"] == [{"index": 301, "interval_s": 0.25}]
        assert r["backwards_steps"] == 1 and r["first_backwards_at"] == 701
        assert r["repeated_values"] == 1


def test_stats_other_kinds(write_tdms):
    path = write_tdms([[ChannelObject("G", "b", np.array([True, False, True])),
                        ChannelObject("G", "s", np.array(["on", "", "on", "off"])),
                        ChannelObject("G", "c", np.array([1 + 1j]))]])
    r = {c["channel"]: c for c in core.stats(path)["channels"]}
    assert (r["b"]["true"], r["b"]["false"]) == (2, 1)
    assert (r["s"]["empty"], r["s"]["distinct"]) == (1, 3)
    assert r["c"]["note"] == "no statistics for complex data"


class _Clock:
    """time.monotonic that advances one second per call."""
    def __init__(self):
        self.t = 0.0

    def monotonic(self):
        self.t += 1.0
        return self.t


def test_stats_time_budget(write_tdms, small_blocks, monkeypatch):
    path = write_tdms([[ChannelObject("G", "a", np.arange(1000.0)), ChannelObject("G", "b", np.arange(5.0))]])
    small_blocks(10)
    monkeypatch.setattr(core, "time", _Clock())
    r = core.stats(path, seconds=5)
    assert r["stopped_early"]["channel"] == "a"
    assert r["channels"][0]["incomplete"] is True
    assert 0 < r["channels"][0]["count"] < 1000
    assert "incomplete" in r["channels"][1] and r["channels"][1]["count"] == 0


def test_stats_argument_errors(write_tdms):
    path = write_tdms([[ChannelObject("G", "a", np.arange(3.0))]])
    with pytest.raises(TdmsLensError, match="'low' is greater"):
        core.stats(path, low=2, high=1)
    with pytest.raises(TdmsLensError, match="No channel 'zz' in group 'G'; channels: 'a'"):
        core.stats(path, group="G", channels=["zz"])
    with pytest.raises(TdmsLensError, match="needs 'group'"):
        core.stats(path, channels=["a"])


# --- read --------------------------------------------------------------------------
def test_read_small_window_returns_everything(write_tdms):
    path = write_tdms([[waveform("G", "x", np.arange(10.0), inc=0.5)]])
    r = core.read(path, "G", "x", start=2, stop=5)
    assert r["values"] == [2.0, 3.0, 4.0] and r["reduced"] is False
    assert r["index"] == {"start": 2, "step": 1}


@pytest.mark.parametrize("block", [3, 50, 1 << 20])
def test_read_minmax_keeps_spikes(write_tdms, small_blocks, block):
    x = np.zeros(10_000)
    x[1234] = 9.0
    x[8765] = -4.0
    x[5000] = np.nan
    path = write_tdms([[waveform("G", "x", x, inc=0.001)]])
    small_blocks(block)
    r = core.read(path, "G", "x", max_points=40)
    assert r["reduced"] == "minmax" and len(r["values"]) <= 40
    pairs = dict(zip(r["indices"], r["values"]))
    assert pairs[1234] == 9.0 and pairs[8765] == -4.0
    assert r["indices"] == sorted(r["indices"])
    assert r["time_s"][r["indices"].index(1234)] == pytest.approx(1.234)


def test_read_decimate(write_tdms, small_blocks):
    path = write_tdms([[ChannelObject("G", "x", np.arange(1000.0))]])
    small_blocks(7)
    r = core.read(path, "G", "x", max_points=10, mode="decimate")
    assert r["step"] == 100
    assert r["indices"] == list(range(0, 1000, 100)) and r["values"] == [float(i) for i in range(0, 1000, 100)]


def test_read_strings_and_times_are_decimated(write_tdms):
    t = np.datetime64("2026-01-01", "us") + np.arange(50).astype("timedelta64[s]")
    path = write_tdms([[ChannelObject("G", "t", t)]])
    r = core.read(path, "G", "t", max_points=5)
    assert r["reduced"] == "decimate" and "cannot be min/max reduced" in r["note"]
    assert r["values"][1] == "2026-01-01T00:00:10.000000Z"


def test_read_nan_and_inf_are_null(write_tdms):
    path = write_tdms([[ChannelObject("G", "x", np.array([1.0, np.nan, np.inf]))]])
    assert core.read(path, "G", "x")["values"] == [1.0, None, None]


# --- export ------------------------------------------------------------------------
def test_export_round_trip(write_tdms, tmp_path, small_blocks):
    a = np.arange(25.0) / 4
    b = np.arange(25, dtype=np.int32)
    path = write_tdms([[waveform("G", "a", a, inc=0.1), waveform("G", "b", b, inc=0.1)]])
    small_blocks(4)
    out = str(tmp_path / "o.csv")
    r = core.export_csv(path, out, "G", step=3, start=1)
    lines = open(out, encoding="utf-8").read().splitlines()
    assert lines[0] == "index,time_s,a,b"
    assert lines[1] == "1,0.1,0.25,1"
    assert len(lines) - 1 == r["rows"] == len(range(1, 25, 3))
    assert lines[-1].startswith("22,") and lines[-1].endswith(",5.5,22")
    assert not [f for f in os.listdir(tmp_path) if f.endswith(".partial")]


def test_export_uneven_lengths_and_no_shared_time(write_tdms, tmp_path):
    path = write_tdms([[ChannelObject("G", "a", np.arange(4.0)), ChannelObject("G", "s", np.array(["x", "y"]))]])
    out = str(tmp_path / "o.tsv")
    core.export_csv(path, out, "G")
    assert open(out, encoding="utf-8").read().splitlines() == [
        "index\ta\ts", "0\t0.0\tx", "1\t1.0\ty", "2\t2.0\t", "3\t3.0\t"]


def test_export_max_rows(write_tdms, tmp_path):
    path = write_tdms([[ChannelObject("G", "a", np.arange(100.0))]])
    r = core.export_csv(path, str(tmp_path / "o.csv"), "G", max_rows=10)
    assert r["rows"] == 10 and r["truncated"] == {"rows_in_window": 100, "reason": "max_rows is 10"}


def test_export_refusals(write_tdms, tmp_path):
    path = write_tdms([[ChannelObject("G", "a", np.arange(3.0))]])
    existing = tmp_path / "e.csv"
    existing.write_text("keep me")
    with pytest.raises(TdmsLensError, match="exists; pass overwrite=true"):
        core.export_csv(path, str(existing), "G")
    assert existing.read_text() == "keep me"
    core.export_csv(path, str(existing), "G", overwrite=True)
    assert existing.read_text().startswith("index,a")
    with pytest.raises(TdmsLensError, match="must end in"):
        core.export_csv(path, str(tmp_path / "o.tdms"), "G")
    with pytest.raises(TdmsLensError, match="must end in"):
        core.export_csv(path, path, "G", overwrite=True)
    with pytest.raises(TdmsLensError, match="Directory not found"):
        core.export_csv(path, str(tmp_path / "nope" / "o.csv"), "G")
    with pytest.raises(TdmsLensError, match="'step' must be at least 1"):
        core.export_csv(path, str(tmp_path / "o.csv"), "G", step=0)


def test_export_refuses_same_file_even_with_csv_name(write_tdms, tmp_path):
    src = write_tdms([[ChannelObject("G", "a", np.arange(3.0))]], name="data.csv")
    with pytest.raises(TdmsLensError, match="is the TDMS file being read"):
        core.export_csv(src, src, "G", overwrite=True)


@pytest.mark.skipif(os.name == "nt", reason="symlinks need privileges on Windows")
def test_export_refuses_symlink(write_tdms, tmp_path):
    path = write_tdms([[ChannelObject("G", "a", np.arange(3.0))]])
    target = tmp_path / "t.csv"
    target.write_text("x")
    link = tmp_path / "l.csv"
    link.symlink_to(target)
    with pytest.raises(TdmsLensError, match="not a regular file"):
        core.export_csv(path, str(link), "G", overwrite=True)
    assert target.read_text() == "x"


def test_export_failure_leaves_nothing(write_tdms, tmp_path, monkeypatch):
    path = write_tdms([[ChannelObject("G", "a", np.arange(3.0))]])
    out = tmp_path / "o.csv"

    def boom(*a, **k):
        raise TdmsLensError("disk on fire")
    monkeypatch.setattr(core, "_read_range", boom)
    with pytest.raises(TdmsLensError, match="disk on fire"):
        core.export_csv(path, str(out), "G")
    assert os.listdir(tmp_path) == ["t.tdms"]


def test_huge_values_give_valid_json(write_tdms):
    # NI writers accept any double; the variance of +-1e300 does not fit in a float64
    path = write_tdms([[ChannelObject("G", "x", np.array([1e300, -1e300, 0.0]), {"p": float("nan")})]])
    r = core.stats(path)["channels"][0]
    json.dumps(r, allow_nan=False)
    assert (r["min"], r["max"]) == (-1e300, 1e300)
    assert r["std"] is None and r["rms"] is None
    assert r["note"] == "std, rms exceed the float64 range for these values"
    json.dumps(core.info(path), allow_nan=False)


def test_empty_string_properties_left_out(write_tdms):
    path = write_tdms([[ChannelObject("G", "x", np.arange(2.0), {"description": "", "unit_string": "",
                                                                 "kept": "yes"})]])
    c = core.info(path)["channels"][0]
    assert c["properties"] == {"kept": "yes"} and "unit" not in c
