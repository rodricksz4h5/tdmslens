"""Real files: npTDMS's example recordings, and a hand-built interleaved segment."""

import json
import os
import struct

import numpy as np
import pytest
import nptdms

from tdmslens import core

DATA = os.path.join(os.path.dirname(nptdms.__file__), "test", "data")


def example(name):
    path = os.path.join(DATA, name)
    if not os.path.isfile(path):
        pytest.skip(f"npTDMS does not ship {name}")
    return path


def test_daqmx_raw_recording_is_scaled():
    # LabVIEW/DAQmx "Log and Read" recording: raw ADC codes plus NI_Scale properties
    path = example("raw1.tdms")
    r = core.info(path)
    first = r["channels"][0]
    assert (first["tdms_type"], first["daqmx_scaled"]) == ("DaqMxRawData", True)
    assert first["waveform"]["sample_rate_hz"] == 50000.0
    assert first["waveform"]["duration_s"] == 0.04
    with nptdms.TdmsFile.open(path) as f:
        want = f["Layer Data"]["First  Channel"][:]
    s = core.stats(path, group="Layer Data", channels=["First  Channel"])["channels"][0]
    assert (s["min"], s["max"]) == (want.min(), want.max())
    assert s["min"] < 0 < s["max"]  # scaled volts, not raw integer codes


def test_daqmx_digital_lines():
    path = example("Digital_Input.tdms")
    r = core.info(path)
    assert r["channel_count"] == 3
    s = core.stats(path)
    assert [c["count"] for c in s["channels"]] == [20000, 400, 8]
    assert all((c["min"], c["max"]) == (0, 1) for c in s["channels"])


def test_relative_time_waveform_has_no_absolute_time():
    # LabVIEW stores the TDMS epoch (1904-01-01) as wf_start_time for relative-time waveforms
    path = example("big_endian.tdms")
    w = core.info(path)["channels"][0]["waveform"]
    assert "start_time" not in w and w["duration_s"] == 3.5
    s = core.stats(path)["channels"][0]
    assert "time" not in s["max_at"] and "time_s" in s["max_at"]


def test_every_example_file_gives_valid_json():
    if not os.path.isdir(DATA):
        pytest.skip("npTDMS ships no example data")
    for name in os.listdir(DATA):
        if name.endswith(".tdms"):
            path = os.path.join(DATA, name)
            json.dumps(core.info(path), allow_nan=False)
            json.dumps(core.stats(path), allow_nan=False)


def _string(s):
    b = s.encode("utf-8")
    return struct.pack("<I", len(b)) + b


def interleaved_file(path, a, b):
    """One TDMS 2.0 segment whose two float64 channels are stored interleaved (a0 b0 a1 b1 ...)."""
    meta = struct.pack("<I", 4)
    meta += _string("/") + struct.pack("<I", 0xFFFFFFFF) + struct.pack("<I", 0)
    meta += _string("/'G'") + struct.pack("<I", 0xFFFFFFFF) + struct.pack("<I", 0)
    for name, n in (("a", len(a)), ("b", len(b))):
        meta += _string(f"/'G'/'{name}'") + struct.pack("<IIIQ", 20, 10, 1, n) + struct.pack("<I", 0)
    raw = np.column_stack([a, b]).astype("<f8").tobytes()
    toc = 0x2 | 0x4 | 0x8 | 0x20  # metadata, new object list, raw data, interleaved
    lead = b"TDSm" + struct.pack("<IIQQ", toc, 4713, len(meta) + len(raw), len(meta))
    with open(path, "wb") as fh:
        fh.write(lead + meta + raw)


def test_interleaved_data(tmp_path, small_blocks):
    a = np.arange(1000.0)
    b = -np.arange(1000.0)
    b[777] = 9e9
    path = str(tmp_path / "il.tdms")
    interleaved_file(path, a, b)
    small_blocks(13)
    s = {c["channel"]: c for c in core.stats(path)["channels"]}
    assert (s["a"]["min"], s["a"]["max"], s["a"]["mean"]) == (0.0, 999.0, 499.5)
    assert s["b"]["max_at"]["index"] == 777
    r = core.read(path, "G", "b", start=775, stop=780)
    assert r["values"] == [-775.0, -776.0, 9e9, -778.0, -779.0]
    out = tmp_path / "il.csv"
    core.export_csv(path, str(out), "G", start=776, stop=778)
    assert out.read_text().splitlines() == ["index,a,b", "776,776.0,-776.0", "777,777.0,9000000000.0"]
