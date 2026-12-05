import numpy as np
import pytest
from nptdms import ChannelObject, GroupObject, RootObject, TdmsWriter


@pytest.fixture
def write_tdms(tmp_path):
    """write_tdms(segments, name) -> path. Each segment is a list of npTDMS objects."""
    def _write(segments, name="t.tdms"):
        path = tmp_path / name
        with TdmsWriter(str(path)) as w:
            for seg in segments:
                w.write_segment(seg)
        return str(path)
    return _write


@pytest.fixture
def small_blocks(monkeypatch):
    """Force tiny disk reads so every streaming path crosses many block boundaries."""
    from tdmslens import core

    def _set(n):
        monkeypatch.setattr(core, "READ_BLOCK", n)
    return _set


def waveform(group, name, data, inc=0.001, start=None, unit=None, **props):
    p = {"wf_increment": inc, "wf_start_offset": 0.0, **props}
    if start is not None:
        p["wf_start_time"] = np.datetime64(start, "us")
    if unit:
        p["unit_string"] = unit
    return ChannelObject(group, name, data, p)


__all__ = ["ChannelObject", "GroupObject", "RootObject", "waveform"]
