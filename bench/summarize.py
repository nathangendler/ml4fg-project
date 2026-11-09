import json
import sys
from pathlib import Path

d = Path(sys.argv[1])
facts = json.load(open(d / "facts.json"))
runs = []
for f in ("bench_L7_cellp90.json", "bench_L7.json", "bench_L42.json"):
    p = d / f
    if p.exists():
        runs += json.load(open(p))["runs"]
cells, peaks, mcs = facts["cells_qc"], facts["peaks_1pct"], facts["metacells"]
settings = {"A": (cells * peaks, "cell"), "B": (0.1 * cells * peaks, "cell"), "C": (mcs * peaks, "metacell")}
T4_EFF = (2e12, 10e12)
PRICE = {"on_demand": 0.54, "spot": 0.18}
print("L K_name K flops/pair best_batch pairs/s effective_GFLOPS")
for r in runs:
    b = r["best"]
    print(r["L"], r["K_name"], r["K"], f"{r['flops_per_pair']:.3g}", b["batch"], f"{b['pairs_per_s']:.0f}", f"{b['pairs_per_s'] * r['flops_per_pair'] / 1e9:.0f}")
print()
print("setting L pad pairs/epoch local_pairs/s local_h t4_h_low t4_h_high usd_ondemand usd_spot")
for s, (n, kind) in settings.items():
    for r in runs:
        if not r["K_name"].startswith(kind + "_"):
            continue
        pps = r["best"]["pairs_per_s"]
        fl = n * r["flops_per_pair"]
        hi, lo = fl / T4_EFF[0] / 3600, fl / T4_EFF[1] / 3600
        print(s, r["L"], r["K_name"].split("_")[1], f"{n:.3g}", f"{pps:.0f}", f"{n / pps / 3600:.1f}",
              f"{lo:.2f}", f"{hi:.2f}", f"{lo * PRICE['on_demand']:.2f}-{hi * PRICE['on_demand']:.2f}",
              f"{lo * PRICE['spot']:.2f}-{hi * PRICE['spot']:.2f}")
