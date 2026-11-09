Phase 0 review, environment lens. VERDICT: NOT YET. Mac env rebuilds from scratch identically; editable install, 16/16 tests, facts.json identical; torch MPS fp16 autocast, SDPA with bias and mask, GradScaler mps/cpu, SCBASSET external_indexing + validation_loss early stopping, celltypist, scrublet, leiden, pyfaidx, h5py all MEASURED working.
| id | sev | finding | fix |
|---|---|---|---|
| E1 | major | environment.yml unsolvable on linux-64 (libblas accelerate); step 4.1 install fails. MEASURED dry run. | env/ml4fg-linux-cuda.yml, same pins minus libblas, pytorch=2.14.1=cuda*; DECISIONS. |
| E2 | minor | Without cuda* pin VM may get CPU torch. | Pin; 4.1 asserts torch.cuda.is_available(). |
| E3 | minor | MOODS in plan 0.1 but not file; moods=1.9.4.2 solves on osx-arm64. | Add or drop from 0.1. |
| E4 | minor | test_mps_available fails on VM. | Skip unless darwin; add CUDA counterpart. |
| E5 | minor | VM picks MKL BLAS; phase 1 rerun on VM changes Leiden/metacells. | Decision: phase 1 runs only on Mac; VM reads processed artifacts. |
| E6 | minor | No lock file; transitive deps can drift. | Commit conda list --explicit lock. |
| E7 | nit | No nodefaults channel. | Add. |

## Re-review of b640f85
E1-E6 fixed (linux dry run solves, -e .. resolves to repo root, cuda* pin fails loudly without driver, lock env identical). New E8 minor: env from lock lacks ml4fg package and README gives no lock commands.
VERDICT: NOT YET

## Third look at 2a98803
E8 closed (README lock route followed verbatim: 16 passed, 1 skipped).
VERDICT: GOOD TO GO
