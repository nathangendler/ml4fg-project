Track M review, efficiency lens (f845be7). VERDICT: GOOD TO GO (one minor kept for the fix pass).
MEASURED: post-stem FLOPs/pair 2.267e8 (explicit attention; CPU counter skips SDPA, reads 1.545e8); stem 2.49e9/region; total ~2.66e8/pair; saved activations 0.81 GB (SDPA) under fp16; explicit vs SDPA max diff 3e-7; stem once per region, K/V once per batch gathered per unit, keys padded to 392; RoPE buffers non-persistent; knockouts need no model change.
| id | sev | finding | fix |
|---|---|---|---|
| E1 | minor | SDPA hides per-TF cross-attention weights needed for 7.3. | Inference-only explicit path returning weights by key position, mapped via key_idx; test vs SDPA. |
| E2 | nit | fp32 RoPE tables promote q,k under autocast. | Cast cos/sin to x.dtype. |
| E3 | nit | Layer-1 self-attention repeated per unit (~4% FLOPs). | Leave. |
| E4 | nit | test_memory rewrites tracked results file. | Env flag. |
| E5 | nit | FlopCounterMode on CPU skips SDPA. | Count with explicit attention or on CUDA in 4.1. |

## Follow-up on 2520ff5
E1/E2 closed. Explicit attention vs SDPA 1.8e-7 fp32, 7.3e-4 fp16; rows sum to 1; unexpressed TFs 0; ~0.7 GB weights for 4 layers; RoPE change exact in fp32. New F1 minor: cross_attention does not enforce eval mode (train-mode call updates BatchNorm running stats, logits differ by up to 1.26). Fix: assert not self.training.
VERDICT: GOOD TO GO (F1 kept for next fix pass)
