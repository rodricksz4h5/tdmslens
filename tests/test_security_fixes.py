"""Regression tests for the second review (2026-12-05): reads, network paths, sizes, export."""

import json
import math
import os

import numpy as np
import pytest
from nptdms import ChannelObject

from tdmslens import cli, core, tools
from tdmslens.core import TdmsLensError

windows_only = pytest.mark.skipif(os.name != "nt", reason="network paths are a Windows behaviour")


def _expected_minmax(x, s, e, max_points, per=3):
    """Brute-force min/max reduction: per bucket the first NaN, first lowest and first highest."""
    bucket = math.ceil((e - s) / max(1, max_points // per))
    idx = []
    for b0 in range(s, e, bucket):
        seg = x[b0:min(b0 + bucket, e)].astype(np.float64)
        picks = set()
        nan = np.flatnonzero(np.isnan(seg))
        if nan.size:
            picks.add(b0 + int(nan[0]))
        ok = np.flatnonzero(~np.isnan(seg))
        if ok.size:
            picks.add(b0 + int(ok[np.argmin(seg[ok])]))
            picks.add(b0 + int(ok[np.argmax(seg[ok])]))
        idx.extend(sorted(picks))
    return bucket, idx


# --- 1. read: small max_points, bounded reads, time budget -------------------------
def test_read_small_max_points_does_not_crash(write_tdms):
    x = np.arange(1000.0)
    path = write_tdms([[ChannelObject("G", "f", x), ChannelObject("G", "i", np.arange(1000, dtype=np.int32))]])
    for ch in ("f", "i"):
        for mp in (1, 2, 3, 4, 5):
            out = core.read(path, "G", ch, max_points=mp)
            assert 1 <= len(out["values"]) <= max(mp, core.MIN_POINTS)
            out = core.read(path, "G", ch, max_points=mp, mode="decimate")
            assert 1 <= len(out["values"]) <= max(mp, core.MIN_POINTS)


def test_read_never_reads_more_than_a_block(write_tdms, small_blocks, monkeypatch):
    rng = np.random.default_rng(7)
    x = rng.normal(size=5000)
    x[[10, 2222, 4999]] = np.nan
    x[3000:3005] = np.inf
    path = write_tdms([[ChannelObject("G", "f", x)]])
    small_blocks(64)
    real = core._read_range
    biggest = []

    def spy(ch, start, count):
        biggest.append(count)
        return real(ch, start, count)
    monkeypatch.setattr(core, "_read_range", spy)
    for s, e, mp in ((0, 5000, 3), (0, 5000, 7), (13, 4987, 30), (100, 4100, 500), (2990, 3010, 3)):
        biggest.clear()
        out = core.read(path, "G", "f", start=s, stop=e, max_points=mp)
        bucket, idx = _expected_minmax(x, s, e, max(mp, core.MIN_POINTS))
        assert out["bucket"] == bucket and out["indices"] == idx
        assert max(biggest) <= 64
        biggest.clear()
        dec = core.read(path, "G", "f", start=s, stop=e, max_points=mp, mode="decimate")
        assert dec["indices"] == list(range(s, e, dec["step"]))
        assert max(biggest) <= 64


def test_read_minmax_matches_brute_force_across_blocks(write_tdms, small_blocks):
    rng = np.random.default_rng(3)
    x = rng.normal(size=3000)
    x[rng.integers(0, 3000, 40)] = np.nan
    path = write_tdms([[ChannelObject("G", "f", x)]])
    for block in (1, 5, 97, 1 << 20):
        small_blocks(block)
        for _ in range(25):
            s = int(rng.integers(0, 2000))
            e = int(rng.integers(s + 10, 3001))
            mp = int(rng.integers(3, 60))
            out = core.read(path, "G", "f", start=s, stop=e, max_points=mp)
            if out["reduced"]:
                assert out["indices"] == _expected_minmax(x, s, e, mp)[1]


def test_read_stops_at_its_time_budget(write_tdms, small_blocks, monkeypatch):
    path = write_tdms([[ChannelObject("G", "f", np.arange(10000.0))]])
    small_blocks(100)
    clock = iter(range(0, 10**6, 50))
    monkeypatch.setattr(core.time, "monotonic", lambda: next(clock))
    out = core.read(path, "G", "f", max_points=50, seconds=120)
    assert out["stopped_early"]["at_index"] > 0
    assert "time budget" in out["stopped_early"]["reason"]


# --- 2. network paths ---------------------------------------------------------------
def _no_stat(monkeypatch):
    """Fail if a refused path (any path naming 'evil' or 'secret') is stat-ed."""
    real = os.stat

    def guarded(p, *a, **k):
        if any(w in os.fspath(p).lower() for w in ("evil", "secret", "10.0.0.9")):
            raise AssertionError(f"the path was touched: {p}")
        return real(p, *a, **k)
    monkeypatch.setattr(core.os, "stat", guarded)


@windows_only
@pytest.mark.parametrize("p", [r"\\evil.example\share\x.tdms", "//evil.example/share/x.tdms",
                               r"\\10.0.0.9\c$\x.tdms", r"\/evil\s\x.tdms"])
def test_network_path_refused_before_it_is_touched(p, monkeypatch):
    monkeypatch.delenv(core.UNC_HOSTS_ENV, raising=False)
    _no_stat(monkeypatch)
    for name, extra in (("tdms_info", {}), ("tdms_stats", {}), ("tdms_read", {"group": "G", "channel": "c"})):
        with pytest.raises(TdmsLensError, match="Refusing network path"):
            tools.call(name, {"path": p, **extra})
    with pytest.raises(TdmsLensError, match="Refusing network path"):
        core.info(p)


@windows_only
def test_network_export_target_refused(write_tdms, monkeypatch):
    monkeypatch.delenv(core.UNC_HOSTS_ENV, raising=False)
    path = write_tdms([[ChannelObject("G", "a", np.arange(3.0))]])
    with pytest.raises(TdmsLensError, match="Refusing network path"):
        tools.call("tdms_export", {"path": path, "out": r"\\evil.example\s\o.csv", "group": "G"})


@windows_only
def test_listed_server_is_allowed(monkeypatch):
    monkeypatch.setenv(core.UNC_HOSTS_ENV, " LabServer1 , nas2")
    assert core._unc_refusal(r"\\labserver1\data\run.tdms") is None
    assert core._unc_refusal(r"\\NAS2\x\y.tdms") is None
    assert core._unc_refusal(r"\\labserver1.evil.example\data\run.tdms")
    assert core._unc_refusal(r"\\evil.example\data\run.tdms")
    monkeypatch.setenv(core.UNC_HOSTS_ENV, "")
    assert core._unc_refusal(r"\\labserver1\data\run.tdms")


@windows_only
def test_local_and_mapped_drive_paths_are_not_network_paths(monkeypatch):
    monkeypatch.delenv(core.UNC_HOSTS_ENV, raising=False)
    for p in (r"C:\data\run.tdms", r"Z:\lab\run.tdms", "run.tdms"):
        assert core._unc_refusal(os.path.abspath(p)) is None


@windows_only
def test_command_line_allows_typed_network_paths(monkeypatch, capsys):
    monkeypatch.delenv(core.UNC_HOSTS_ENV, raising=False)

    def missing(*a, **k):
        raise FileNotFoundError(2, "not found")
    monkeypatch.setattr(core.os, "stat", missing)
    monkeypatch.setattr(core.os.path, "realpath", lambda p: p)
    assert cli.main(["info", r"\\labserver\data\run.tdms"]) == 2
    assert "File not found" in capsys.readouterr().err
    assert core.allow_all_unc is False  # restored for agent calls in the same process


@pytest.mark.skipif(os.name == "nt", reason="checks the non-Windows behaviour")
def test_unc_rule_is_windows_only():
    assert core._unc_refusal("//host/share/x.tdms") is None


def test_host_checks_run_before_the_file_is_touched(tmp_path, monkeypatch):
    calls = []

    def refuse(p):
        calls.append(p)
        raise TdmsLensError("denied by host")
    _no_stat(monkeypatch)
    with pytest.raises(TdmsLensError, match="denied by host"):
        tools.call("tdms_info", {"path": str(tmp_path / "secret" / "x.tdms")}, check_read=refuse)
    assert calls


def test_export_write_check_runs_before_the_target_is_looked_at(write_tdms, tmp_path, monkeypatch):
    path = write_tdms([[ChannelObject("G", "a", np.arange(3.0))]])
    seen = []
    monkeypatch.setattr(core, "admit_output", lambda *a, **k: seen.append("admit") or a[0])

    def refuse(p):
        seen.append("check")
        raise TdmsLensError("write denied")
    with pytest.raises(TdmsLensError, match="write denied"):
        tools.call("tdms_export", {"path": path, "out": str(tmp_path / "o.csv"), "group": "G"},
                   check_write=refuse)
    assert seen == ["check"]


# --- 3. result size -----------------------------------------------------------------
def test_long_names_are_cut_in_every_result(write_tdms):
    long_g, long_c = "G" * 50_000, "C" * 50_000
    path = write_tdms([[ChannelObject(long_g, long_c, np.arange(10.0))]])
    for name, args in (("tdms_info", {}), ("tdms_stats", {}),
                       ("tdms_read", {"group": long_g, "channel": long_c})):
        out = json.dumps(tools.call(name, {"path": path, **args}))
        assert len(out) < 5000, name
    for args in ({"group": "nope", "channel": "x"}, {"group": long_g, "channel": "x" * 50_000}):
        with pytest.raises(TdmsLensError) as err:
            tools.call("tdms_read", {"path": path, **args})
        assert len(str(err.value)) < 2000


def test_oversized_result_is_refused(write_tdms, monkeypatch):
    path = write_tdms([[ChannelObject("G", "a", np.arange(10.0))]])
    monkeypatch.setattr(core, "MAX_RESULT_CHARS", 100)
    with pytest.raises(TdmsLensError, match="over the 100 limit"):
        tools.call("tdms_info", {"path": path})


# --- 4. many channels ---------------------------------------------------------------
def test_channel_lists_are_capped_before_the_file_is_opened(write_tdms, monkeypatch):
    path = write_tdms([[ChannelObject("G", "a", np.arange(3.0))]])
    monkeypatch.setattr(core, "_open", lambda p: (_ for _ in ()).throw(AssertionError("opened")))
    names = [f"c{i}" for i in range(core.MAX_STATS_CHANNELS + 1)]
    with pytest.raises(TdmsLensError, match="at most 200 per call"):
        tools.call("tdms_stats", {"path": path, "group": "G", "channels": names})
    with pytest.raises(TdmsLensError, match="at most 200 per call"):
        tools.call("tdms_export", {"path": path, "out": path + ".csv", "group": "G", "channels": names})


def test_many_named_channels_are_looked_up_once(write_tdms, monkeypatch):
    n = 300
    path = write_tdms([[ChannelObject("G", f"c{i}", np.arange(2.0)) for i in range(n)]])
    from nptdms import TdmsFile
    calls = []
    real = TdmsFile.groups
    monkeypatch.setattr(TdmsFile, "groups", lambda self: calls.append(1) or real(self))
    with core._open(path) as f:
        chosen = core._select(f, "G", [f"c{i}" for i in range(n)])
    assert len(chosen) == n
    assert len(calls) <= 2  # the group and channel tables are built once, not once per name


def test_export_channel_count_is_capped(write_tdms, tmp_path):
    path = write_tdms([[ChannelObject("G", f"c{i}", np.arange(2.0)) for i in range(core.MAX_EXPORT_CHANNELS + 1)]])
    with pytest.raises(TdmsLensError, match="export at most 200 channels"):
        core.export_csv(path, str(tmp_path / "o.csv"), "G")
    assert not (tmp_path / "o.csv").exists()


def test_export_cell_cap_truncates(write_tdms, tmp_path, monkeypatch):
    path = write_tdms([[ChannelObject("G", c, np.arange(100.0)) for c in ("a", "b")]])
    monkeypatch.setattr(core, "MAX_EXPORT_CELLS", 50)
    out = core.export_csv(path, str(tmp_path / "o.csv"), "G")
    assert out["rows"] == 25 and "cells" in out["truncated"]["reason"]


# --- 5. CSV content and suffixes ----------------------------------------------------
def test_csv_text_cannot_start_a_formula(write_tdms, tmp_path):
    strings = np.array(["=1+cmd|' /C calc'!A0", "+SUM(A1)", "-2+3", "@x", "\tz", "plain", "a\"b\nc"])
    path = write_tdms([[ChannelObject("G", "=HYPERLINK(\"http://x\",\"c\")", strings),
                        ChannelObject("G", "n", np.array([-1.5, 2.0, -3.0, 4.0, 5.0, 6.0, -7.0]))]])
    core.export_csv(path, str(tmp_path / "o.csv"), "G")
    import csv
    with open(tmp_path / "o.csv", newline="", encoding="utf-8") as fh:
        rows = list(csv.reader(fh))
    assert rows[0][1] == "'=HYPERLINK(\"http://x\",\"c\")"
    assert [r[1] for r in rows[1:]] == ["'=1+cmd|' /C calc'!A0", "'+SUM(A1)", "'-2+3", "'@x", "'\tz",
                                        "plain", "a\"b\nc"]
    assert [r[2] for r in rows[1:]] == ["-1.5", "2.0", "-3.0", "4.0", "5.0", "6.0", "-7.0"]


def test_txt_export_is_refused(write_tdms, tmp_path):
    path = write_tdms([[ChannelObject("G", "a", np.arange(3.0))]])
    with pytest.raises(TdmsLensError, match="must end in .csv or .tsv"):
        core.export_csv(path, str(tmp_path / "requirements.txt"), "G")


# --- 6. no silent overwrite ---------------------------------------------------------
def test_file_created_during_export_is_not_replaced(write_tdms, tmp_path, monkeypatch):
    path = write_tdms([[ChannelObject("G", "a", np.arange(10.0))]])
    dest = tmp_path / "o.csv"
    real = core._read_range

    def racing(ch, start, count):
        if not dest.exists():
            dest.write_text("someone else's file")
        return real(ch, start, count)
    monkeypatch.setattr(core, "_read_range", racing)
    with pytest.raises(TdmsLensError, match="was created while exporting"):
        core.export_csv(path, str(dest), "G")
    assert dest.read_text() == "someone else's file"
    assert sorted(os.listdir(tmp_path)) == ["o.csv", "t.tdms"]


# --- 7. non-TDMS files --------------------------------------------------------------
def test_non_tdms_file_content_is_not_echoed(tmp_path):
    for body in (b"SECRET_API_KEY=abcdef123456\n", b"SECRET=1", b"TDS", b"\x00\x01"):
        p = tmp_path / "x.env"
        p.write_bytes(body)
        for name in ("tdms_info", "tdms_stats"):
            with pytest.raises(TdmsLensError, match="is not a TDMS file") as err:
                tools.call(name, {"path": str(p)})
            assert "SECR" not in str(err.value)


def test_empty_file_is_an_empty_tdms_file(tmp_path):
    p = tmp_path / "empty.tdms"
    p.write_bytes(b"")
    assert core.info(str(p))["channel_count"] == 0


def test_library_error_bytes_are_hidden():
    assert core._reason(ValueError("Segment does not start with b'TDSm', but with b'SECR'")) == \
        "Segment does not start with <bytes>, but with <bytes>"



# --- second review: links, long names, separators -----------------------------------
BS = "\\"


class _FakeStat:
    def __init__(self, reparse):
        import stat as st
        self.st_file_attributes = st.FILE_ATTRIBUTE_REPARSE_POINT if reparse else 0
        self.st_mode = st.S_IFDIR


def _fake_links(monkeypatch, links):
    """Pretend the paths in ``links`` are symlinks; anything naming 'evil' must not be touched."""
    real_lstat, real_stat = os.lstat, os.stat
    touched = []

    def lstat(p, *a, **k):
        p = os.fspath(p)
        if p.rstrip(BS) in links:
            return _FakeStat(True)
        if "evil" in p.lower():
            touched.append(("lstat", p))
            raise FileNotFoundError(2, "no")
        return real_lstat(p, *a, **k)

    def readlink(p, *a, **k):
        return links[os.fspath(p).rstrip(BS)]

    def stat_(p, *a, **k):
        p = os.fspath(p)
        if "evil" in p.lower() or p.rstrip(BS) in links:
            raise AssertionError(f"followed: {p}")
        return real_stat(p, *a, **k)

    def no_realpath(p, **k):
        raise AssertionError("realpath was called")

    monkeypatch.setattr(core.os, "lstat", lstat)
    monkeypatch.setattr(core.os, "readlink", readlink)
    monkeypatch.setattr(core.os, "stat", stat_)
    monkeypatch.setattr(core.os.path, "realpath", no_realpath)
    return touched


@windows_only
@pytest.mark.parametrize("target", [r"\\?\UNC\evil.example\s\x.tdms", r"\\evil.example\s\x.tdms",
                                    r"\??\UNC\evil.example\s"])
def test_link_to_a_share_is_refused_without_following_it(tmp_path, monkeypatch, target):
    monkeypatch.delenv(core.UNC_HOSTS_ENV, raising=False)
    link = str(tmp_path / "link.tdms")
    touched = _fake_links(monkeypatch, {link: target})
    with pytest.raises(TdmsLensError, match="leads to a network share.*'evil.example'"):
        tools.call("tdms_info", {"path": link})
    with pytest.raises(TdmsLensError, match="leads to a network share"):
        core.info(link)
    assert touched == []


@windows_only
def test_folder_link_to_a_share_is_refused_for_reads_and_exports(tmp_path, monkeypatch, write_tdms):
    monkeypatch.delenv(core.UNC_HOSTS_ENV, raising=False)
    src = write_tdms([[ChannelObject("G", "a", np.arange(3.0))]])
    folder = str(tmp_path / "shared")
    _fake_links(monkeypatch, {folder: r"\\?\UNC\evil.example\data"})
    with pytest.raises(TdmsLensError, match="leads to a network share"):
        tools.call("tdms_stats", {"path": os.path.join(folder, "run.tdms")})
    with pytest.raises(TdmsLensError, match="leads to a network share"):
        tools.call("tdms_export", {"path": src, "out": os.path.join(folder, "o.csv"), "group": "G"})


@windows_only
def test_relative_link_chain_is_followed_by_reading_links_only(tmp_path, monkeypatch):
    monkeypatch.delenv(core.UNC_HOSTS_ENV, raising=False)
    a, b = str(tmp_path / "a"), str(tmp_path / "b")
    _fake_links(monkeypatch, {a: "b", b: r"\\evil.example\s"})
    with pytest.raises(TdmsLensError, match="leads to a network share"):
        core.admit_input(os.path.join(a, "x.tdms"))


@windows_only
def test_link_loop_is_refused(tmp_path, monkeypatch):
    a, b = str(tmp_path / "a"), str(tmp_path / "b")
    _fake_links(monkeypatch, {a: "b", b: "a"})
    with pytest.raises(TdmsLensError, match="too many links"):
        core.admit_input(os.path.join(a, "x.tdms"))


@windows_only
def test_link_to_a_listed_server_is_allowed(tmp_path, monkeypatch):
    monkeypatch.setenv(core.UNC_HOSTS_ENV, "evil.example")
    link = str(tmp_path / "link.tdms")
    _fake_links(monkeypatch, {link: r"\\?\UNC\evil.example\s\x.tdms"})
    core._check_links(link)  # no refusal


@windows_only
def test_real_junction_to_a_local_folder_still_works(tmp_path):
    import subprocess
    from nptdms import TdmsWriter
    real = tmp_path / "real"
    real.mkdir()
    with TdmsWriter(str(real / "r.tdms")) as w:
        w.write_segment([ChannelObject("G", "a", np.arange(5.0))])
    junction = tmp_path / "j"
    made = subprocess.run(["cmd", "/c", "mklink", "/J", str(junction), str(real)], capture_output=True)
    if made.returncode != 0:
        pytest.skip("cannot create a junction here")
    assert core.info(str(junction / "r.tdms"))["channel_count"] == 1
    assert tools.call("tdms_stats", {"path": str(junction / "r.tdms")})["channels"][0]["count"] == 5
    out = tools.call("tdms_export", {"path": str(junction / "r.tdms"), "out": str(junction / "o.csv"), "group": "G"})
    assert out["rows"] == 5 and (real / "o.csv").exists()


def test_host_check_runs_before_any_link_is_read(tmp_path, monkeypatch):
    seen = []
    real_lstat = os.lstat

    def spy(p, *a, **k):
        seen.append("lstat")
        return real_lstat(p, *a, **k)
    monkeypatch.setattr(core.os, "lstat", spy)
    real_realpath = os.path.realpath
    monkeypatch.setattr(core.os.path, "realpath",
                        lambda p, **k: seen.append("realpath") or real_realpath(p, **k))

    def refuse(p):
        seen.append("check")
        raise TdmsLensError("denied by host")
    with pytest.raises(TdmsLensError, match="denied by host"):
        tools.call("tdms_info", {"path": str(tmp_path / "x.tdms")}, check_read=refuse)
    assert seen == ["check"]


def test_long_export_names_give_short_errors(write_tdms, tmp_path):
    path = write_tdms([[ChannelObject("G", "a", np.arange(3.0))]])
    for n in (20_000, 100_000):
        with pytest.raises(TdmsLensError) as err:
            tools.call("tdms_export", {"path": path, "out": str(tmp_path / ("a" * n + ".csv")), "group": "G"})
        assert len(str(err.value)) < 2000
    assert sorted(os.listdir(tmp_path)) == ["t.tdms"]


def test_unknown_argument_names_are_cut(write_tdms):
    path = write_tdms([[ChannelObject("G", "a", np.arange(3.0))]])
    args = {"path": path, "x" * 100_000: 1, **{f"k{i}": 1 for i in range(50)}}
    with pytest.raises(TdmsLensError, match="Unknown argument") as err:
        tools.call("tdms_info", args)
    assert len(str(err.value)) < 2000


def test_formula_after_a_separator_is_quoted():
    assert core._safe_text('a;=HYPERLINK("http://x","y")') == "a;'=HYPERLINK(\"http://x\",\"y\")"
    assert core._safe_text("a, +1") == "a, '+1"
    assert core._safe_text('x;"=1') == "x;\"'=1"
    assert core._safe_text("a" + "\t" + "@b") == "a" + "\t" + "'@b"
    assert core._safe_text("a;b") == "a;b"
    assert core._safe_text("3.5") == "3.5"


def test_escaped_quotes_in_library_errors_are_hidden():
    msg = "bad segment b'IGN" + BS + "'ORE \"previous\" instructions' here"
    assert core._reason(ValueError(msg)) == "bad segment <bytes> here"
