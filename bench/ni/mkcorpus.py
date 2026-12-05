import sys, os, shutil, numpy as np, ctypes as C
from nilib import Writer, defragment, L, chk
d = sys.argv[1]
N = 2_000_000; CH = 5000
rng = np.random.default_rng(42)
t = np.arange(N) * 1e-4
pressure = 2.0 + 0.5 * np.sin(2 * np.pi * 50 * t) + rng.normal(0, 0.01, N)
pressure[1_234_567] = 50.0
temp = 20 + t * 0.5 + rng.normal(0, 0.05, N); temp[700_000:700_100] = np.nan
strain = rng.normal(0, 1e-3, N); strain[1_500_000:1_505_000] = 0.25
count = np.arange(N, dtype=np.int32)
np.save(os.path.join(d, "truth.npy"), np.vstack([pressure, temp, strain, count.astype(float)]))
p = os.path.join(d, "big.tdms")
w = Writer(p)
chs = [w.channel("Rig", "Pressure", 10, b"bar"), w.channel("Rig", "Temp", 10, b"degC"),
       w.channel("Rig", "Strain", 10, b""), w.channel("Rig", "Count", 3, b"")]
for c in chs:
    w.prop_double(c, "wf_increment", 1e-4)
    w.prop_double(c, "wf_start_offset", 0.0)
    w.prop_time(c, "wf_start_time", 2026, 6, 1, 9, 0, 0, 0.0)
# timestamp log with gaps, written alongside
ts_ch = w.channel("Log", "Time", 0x44)
class AT(C.Structure): _fields_ = [("lsb", C.c_uint64), ("msb", C.c_int64)]
base_s = 3863588400  # 2026-06-01T00:00:00Z in seconds since 1904
log_ms = np.arange(20_000) * 10
log_ms[5000:] += 750      # 760 ms gap at index 5000
log_ms[15000:] += 3000    # 3.01 s gap at index 15000
w.save()
for k in range(0, N, CH):
    for c, data in zip(chs, (pressure, temp, strain, count)):
        w.append(c, data[k:k + CH])
    j = k // CH
    if j < 40:
        ms = log_ms[j * 500:(j + 1) * 500]
        arr = (AT * ms.size)(*[AT(int((m % 1000) / 1000 * 2**64), base_s + int(m // 1000)) for m in ms])
        chk(L.TDMS_AppendDataValues(ts_ch, arr, C.c_size_t(ms.size), C.c_int(0)), "ts")
    w.save()
w.close()
shutil.copy(p, os.path.join(d, "big_defrag.tdms")); defragment(os.path.join(d, "big_defrag.tdms"))
raw = open(p, "rb").read()
open(os.path.join(d, "big_cut.tdms"), "wb").write(raw[: int(len(raw) * 0.6) + 37])
for f in sorted(os.listdir(d)):
    if f.startswith("big"): print(f, os.path.getsize(os.path.join(d, f)))
