import sys, json, time, torch, torch.nn.functional as F
sys.path.insert(0, sys.argv[1])
import bench
from torch.utils.flop_counter import FlopCounterMode
out = {}
for L,K in [(28,342),(28,387)]:
    out[f"flops_L{L}_K{K}"] = bench.flops_per_pair(L, K, 409)
s = bench.stem(4)
x = torch.randn(8,4,1344)
out["stem4_tokens"] = s(x).shape[-1]
with FlopCounterMode(display=False) as fc:
    y = s(x); y.sum().backward()
out["stem4_fwdbwd_flops_per_region"] = fc.get_total_flops()/8
bench.EXPLICIT_ATTN = True
dev = "mps"
for b in [264*2, 264*4]:
    torch.mps.empty_cache()
    m = bench.Model(409).to(dev); opt = torch.optim.Adam(m.parameters(), 1e-4)
    t,k,bi,yy = bench.make_batch(b, 28, 387, 409, dev)
    def step():
        opt.zero_grad(set_to_none=True)
        F.binary_cross_entropy_with_logits(m(t,k,bi),yy).backward(); opt.step()
    st = bench.time_steps(step, dev, 3, 8)
    out[f"mps_L28_K387_b{b}"] = {"pairs_per_s": b/st, "driver_alloc_GB": torch.mps.driver_allocated_memory()/1e9}
    del m, opt, t, k, bi, yy
print(json.dumps(out, indent=1))
