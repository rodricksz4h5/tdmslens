import sys, os, time, math, json, csv, numpy as np
from nilib import read as niread
from tdmslens import core
d = sys.argv[1]
truth = np.load(os.path.join(d, "truth.npy"))
names = ["Pressure", "Temp", "Strain", "Count"]
fails = []
def check(cond, msg):
    if not cond: fails.append(msg); print("FAIL", msg)
for fn in ("big.tdms", "big_defrag.tdms"):
    p = os.path.join(d, fn)
    t0 = time.time(); info = core.info(p); t1 = time.time()
    check(info["channel_count"] == 5, f"{fn} channel count {info['channel_count']}")
    lens = {c["channel"]: c["length"] for c in info["channels"]}
    t2 = time.time(); st = core.stats(p, group="Rig", low=-1.0, high=40.0); t3 = time.time()
    print(fn, f"info {t1-t0:.2f}s stats {t3-t2:.2f}s", "stopped" if "stopped_early" in st else "")
    for i, (nm, r) in enumerate(zip(names, st["channels"])):
        ni = niread(p, "Rig", nm, 3 if nm == "Count" else 10)
        check(np.array_equal(ni.astype(float), truth[i], equal_nan=True), f"{fn} NI read differs from truth {nm}")
        x = ni.astype(float); fin = x[np.isfinite(x)]
        check(lens[nm] == ni.size == r["count"], f"{fn} {nm} count {r['count']} vs {ni.size}")
        check(r["nan"] == int(np.isnan(x).sum()), f"{fn} {nm} nan")
        check(r["min"] == fin.min() and r["max"] == fin.max(), f"{fn} {nm} min/max")
        check(r["max_at"]["index"] == int(np.flatnonzero(x == fin.max())[0]), f"{fn} {nm} max_at")
        check(math.isclose(r["mean"], fin.mean(), rel_tol=1e-9), f"{fn} {nm} mean {r['mean']} {fin.mean()}")
        check(math.isclose(r["std"], fin.std(), rel_tol=1e-7), f"{fn} {nm} std {r['std']} {fin.std()}")
        lo, hi = fin < -1, fin > 40
        check(r["range_check"]["below"] == int((x < -1).sum()) and r["range_check"]["above"] == int((x > 40).sum()), f"{fn} {nm} range")
        print(" ", nm, {k: r.get(k) for k in ("count", "nan", "min", "max")}, "max_at", r["max_at"], "run", r.get("longest_constant_run"))
    lg = core.stats(p, group="Log")["channels"][0]
    print("  Log/Time", {k: lg[k] for k in ("count", "nominal_interval_s", "gaps", "backwards_steps")})
    rd = core.read(p, "Rig", "Pressure", max_points=1000)
    check(1_234_567 in rd["indices"] and 50.0 in rd["values"], f"{fn} read lost spike")
    out = os.path.join(d, fn + ".csv")
    ex = core.export_csv(p, out, "Rig", start=1_234_560, stop=1_234_575, overwrite=True)
    rows = list(csv.reader(open(out)))
    check(rows[0] == ["index", "time_s", "Pressure", "Temp", "Strain", "Count"], "header")
    for row in rows[1:]:
        i = int(row[0])
        for k in range(4):
            check(float(row[2 + k]) == truth[k][i], f"{fn} csv {i} {names[k]}")
    print("  export", ex["rows"], rows[8][:3])
# truncated file
p = os.path.join(d, "big_cut.tdms")
inf_ = core.info(p)
print("cut: incomplete", inf_.get("incomplete_final_segment"), {c["channel"]: c["length"] for c in inf_["channels"]})
try:
    ni = niread(p, "Rig", "Pressure"); print("  NI reads", ni.size)
except Exception as e:
    print("  NI read error:", e)
st = core.stats(p, group="Rig", channels=["Pressure"])["channels"][0]
L = st["count"]
check(np.array_equal(np.asarray(core.read(p, "Rig", "Pressure", start=L - 5)["values"]), truth[0][L - 5:L]), "cut tail values")
print("FAILS:", len(fails))
