"""Thin ctypes wrapper over NI's LabWindows/CVI TDMS library (cvitdms.dll)."""
import ctypes as C, os, numpy as np
L = C.CDLL(r"C:\Windows\System32\cvitdms.dll")
L.TDMS_GetLibraryErrorDescription.restype = C.c_char_p
CT = {1: C.c_int8, 2: C.c_int16, 3: C.c_int32, 4: C.c_int64, 5: C.c_uint8, 6: C.c_uint16, 7: C.c_uint32,
      8: C.c_uint64, 9: C.c_float, 10: C.c_double}
NP = {1: np.int8, 2: np.int16, 3: np.int32, 4: np.int64, 5: np.uint8, 6: np.uint16, 7: np.uint32,
      8: np.uint64, 9: np.float32, 10: np.float64}

def chk(rc, what):
    if rc < 0:
        raise RuntimeError(f"{what}: {rc} {L.TDMS_GetLibraryErrorDescription(rc).decode().strip()}")
    return rc

def remove(p):
    for q in (p, p + "_index"):
        if os.path.exists(q):
            os.remove(q)

class Writer:
    def __init__(self, path, fmt=2):
        remove(path)
        self.h = C.c_void_p()
        chk(L.TDMS_CreateFile(path.encode(), fmt, os.path.basename(path).encode(), b"", b"", b"", C.byref(self.h)), "create")
        self.groups = {}
    def group(self, name):
        if name not in self.groups:
            g = C.c_void_p(); chk(L.TDMS_AddChannelGroup(self.h, name.encode(), b"", C.byref(g)), "group")
            self.groups[name] = g
        return self.groups[name]
    def channel(self, group, name, t=10, unit=b""):
        ch = C.c_void_p(); chk(L.TDMS_AddChannel(self.group(group), C.c_int(t), name.encode(), b"", unit, C.byref(ch)), "channel")
        ch.t = t
        return ch
    def prop_double(self, ch, name, v):
        chk(L.TDMS_SetChannelProperty(ch, name.encode(), C.c_int(10), C.c_double(v)), "prop")
    def prop_time(self, ch, name, y, mo, d, h, mi, s, ms):
        chk(L.TDMS_SetChannelPropertyTimestampComponents(ch, name.encode(), C.c_uint(y), C.c_uint(mo), C.c_uint(d),
                                                         C.c_uint(h), C.c_uint(mi), C.c_uint(s), C.c_double(ms)), "tprop")
    def append(self, ch, data, save=0):
        a = np.ascontiguousarray(data, dtype=NP[ch.t])
        chk(L.TDMS_AppendDataValues(ch, a.ctypes.data_as(C.c_void_p), C.c_size_t(a.size), C.c_int(save)), "append")
    def append_multi(self, chans, data2d, interleaved, save=0):
        arr = (C.c_void_p * len(chans))(*[c.value for c in chans])
        t = chans[0].t
        a = np.ascontiguousarray(data2d.T if interleaved else data2d, dtype=NP[t])  # rows=samples if interleaved
        chk(L.TDMS_AppendDataValuesMultiChannel(arr, C.c_size_t(len(chans)), a.ctypes.data_as(C.c_void_p),
                                                C.c_size_t(data2d.size), C.c_int(1 if interleaved else 0), C.c_int(1 if interleaved else save)), "multi")
    def save(self):
        chk(L.TDMS_SaveFile(self.h), "save")
    def close(self):
        chk(L.TDMS_CloseFile(self.h), "close")

def read(path, group, name, t=10):
    h = C.c_void_p()
    chk(L.TDMS_OpenFile(path.encode(), C.c_int(1), C.byref(h)), "open")
    try:
        g = C.c_void_p(); chk(L.TDMS_GetChannelGroupByName(h, group.encode(), C.byref(g)), "getgroup")
        ch = C.c_void_p(); chk(L.TDMS_GetChannelByName(g, name.encode(), C.byref(ch)), "getch")
        n = C.c_uint64(); chk(L.TDMS_GetNumDataValues(ch, C.byref(n)), "num")
        out = np.empty(n.value, dtype=NP[t])
        if n.value:
            chk(L.TDMS_GetDataValues(ch, C.c_size_t(0), C.c_size_t(n.value), out.ctypes.data_as(C.c_void_p)), "get")
        return out
    finally:
        L.TDMS_CloseFile(h)

def defragment(path):
    chk(L.TDMS_DefragmentFile(path.encode()), "defrag")
