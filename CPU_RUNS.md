# CPU runs of HeCBench's SYCL benchmarks

This branch (`cpu-runs` of amavliut/HeCBench) is the HeCBench tree we use to test AdaptiveCpp's CBS (continuation-based synchronization: how SYCL kernels with barriers run on the CPU) with AdaptiveCpp's generic target and OpenMP host backend. `CPU_RUNS.json` has every benchmark of the test bed: how to build and run it, how long a run takes, whether it works and why not. This file is a short guide to it.

- **Tree:** HeCBench master of 2026-12-17 (873eba565), which includes our merged fixes (laghos-force #599, romberg #607, matern #608, gsplat4d #610), + branch cpu-runs of the fork amavliut/HeCBench (the fixes sent to HeCBench and not merged yet: sss device selection #598 with the maintainer's race fix #605, babelstream #609 (to be replaced by #614), cm #611, logan #612, ans #616; smaller problem sizes for binomial, lid-driven-cavity, match and sosfil; this file and the ignore rules)..
- **Test bed:** 233 of the 567 SYCL benchmarks: every one with a kernel with a work-group barrier (222), and those with work-group collectives only (11). Found by building each benchmark and reading its device code (text search for the ones that do not build); sub-group barriers do not count.
- **Status:** 122 measured, 6 measured-64c-only, 5 to-measure, 27 fails-with-develop, 2 timeout, 6 cannot-run, 65 build-fails.

## Build and run

```
cd src/{name}-sycl && make CC=acpp VENDOR=AdaptiveCpp GPU=no EXTRA_CFLAGS=--acpp-targets=generic -j8 {run.make_args}
cd src/{name}-sycl && OMP_PLACES=cores taskset -c {cpus} ./main {run.args}
```

- ACPP_APPDB_DIR={cache} (empty: cold run with JIT compile; filled: warm run).
- `run.args` are reduced where the Makefile's run too long (`args_default` has the original); `run.dirs` lists what a benchmark needs from `src/`; `run.regex` reads its time; `run_length` tells which time cap fits (short: 60 s per run, long: 600 s).
- To edit a run block: change it in `CPU_RUNS.json`, then regenerate both files (`make_cpu_runs.py` of our workspace).
- Inputs that are not in git (data store, `fetch.sh`, or made by us) are listed in the JSON (`inputs`), with size, md5 and origin.

## Do not work yet

**Run correctly, not measured yet** (5):

- babelstream: fixed in this tree (HeCBench #609, to be replaced by #614 with a 1e-6 tolerance for double: initialize_to_identity for every SYCL implementation, relative dot check): PASS with develop and DPC++ (laptop); was: dot sum added onto garbage with AdaptiveCpp, check too strict for float
- gsplat4d: fixed in HeCBench (#610, merged: wait for the copies before the preprocess check): all checks PASS with develop (laptop); DPC++'s rasterizer check still fails (another issue)
- logan: ran no kernel in its first run: it looked for GPU devices only and returned ("Error: no device found"); the device type is chosen with USE_GPU in branch cpu-runs
- matern: fixed in HeCBench (#608, merged: rows past the 50 sources skip the work instead of returning before the barriers): with args 16 1 7/7 checks FAIL before, PASS after with develop and DPC++ (laptop). With the run args 300 100 the verification alone takes over 10 min on 14 laptop cores: pick smaller args before measuring
- romberg: fixed in HeCBench (#607, merged: a barrier before work-item 0 reads the partial sums): FAIL before, PASS after with develop and DPC++ (laptop); was: warp-synchronous, no barrier

**Fail with AdaptiveCpp develop** (27):

- ans: own check fails ("MISMATCH") with develop and the PR; heap corruption on the laptop
- bh: hangs: tree-building kernels spin until another thread fills in a value (startd[k], locked child cells), which assumes all threads run at once as on a GPU; prints its configuration line, then nothing for 300 s and 600 s (Vera, 64 cores)
- bitpermute: benchmark bug: assumes a warp of 32 (WARP_SZ 32 with sub-group operations); fix: use the real sub-group size. Fails with DPC++ too; passes with DPC++ sub-groups of 32
- bsw: SIGFPE (exit 136) in every run with develop and the PR
- ccsd-trpdrv: 64 cores: own check fails in some runs with develop and the PR (its sums differ from run to run, also on 1 core); 1 core: passes
- dxtc2: benchmark bug: warp-synchronous code, sortColors reads other work-items' ranks without a barrier (works only in GPU lockstep); fix: barriers between the steps, which needs some restructuring (the calls sit in branches). Fails with DPC++ too
- floydwarshall2: "results differ in 3601970 places" with develop too (laptop); develop crashes on Ice Lake; the harness status regex misses the line
- fsm: segfault in every run with develop and the PR alike (Vera check)
- gd: own check fails with develop and the PR: training error off by 5.0e-4, its bound is 1.7e-4
- gemv: benchmark bug: its reductions shift values across a sub-group of 32 lanes (shift_group_left by 16, 8, 4, 2, 1), AdaptiveCpp's CPU sub-groups have 1 lane; its device check prints about 35,000 mismatching rows per run with develop and the PR, but no verdict, so the harness says ok. Fix: use the real sub-group size
- groupnorm: benchmark bug: like rmsnorm, takes the largest supported sub-group size as the warp size; the latest HeCBench also adds a missing barrier (#500). Fails with DPC++ too; the latest version passes with DPC++ when sub-groups are forced to 64
- hbc: develop gives a wrong result, the PR the right one: against the benchmark's CPU reference, develop's RMS error is 144,028 (max 4.4e6), the PR's 0.017 (max 1) (laptop, 4 threads); the prepared fix of the stencil3d bug does not change it. Develop skips most of the work, so it is also much faster (64 cores: kernel 0.13-0.16 s, the PR 1.75 s). hbc prints its errors but no verdict, so the harness records both as ok
- index-shuffle: benchmark bug: assumes a sub-group has at least top_k lanes (segment lane k saves the k-th winner); AdaptiveCpp's CPU sub-groups have 1 lane, so only the first of 4 winners is saved ("token_count[0]=248 expected 1053"); passes with DPC++ (8 lanes). Fix: lanes save winners k = lane, lane + width, ...
- jacobian: benchmark bugs: a missing barrier (fixed in the latest HeCBench, #551) and sub-group reductions that assume 32 lanes. Fails with DPC++ too; the latest version passes with DPC++ sub-groups of 32
- kclique: AdaptiveCpp's JIT fails ("LLVMToHost: opt invocation failed") with develop and the PR
- marchingCubes: segfault (one PR run without crash: own check fails, "Triangles: 0") with develop and the PR alike (Vera check)
- merge: segfault in every run with develop and the PR alike (Vera check)
- moe-align: segfault in every run with develop and the PR alike (Vera check)
- quantAQLM: heap corruption ("malloc(): unsorted double linked list corrupted") or segfault with develop and the PR alike (Vera check)
- quicksort: crashes during the device sort (Vera, 64 cores, measured tree); the latest HeCBench version still gives no result in 300 s with develop (laptop)
- rmsnorm: benchmark bug: takes the largest supported sub-group size (64 on a DPC++ CPU, 1 with AdaptiveCpp) as the warp size, but its kernels run with the sub-group size the compiler picks; fix: use the kernel's real sub-group size. Fails with DPC++ too; passes with DPC++ when sub-groups are forced to 64
- sampling: SIGFPE in every run with develop and the PR alike (Vera check): AdaptiveCpp bug, a zero-byte memcpy divides by zero in the OpenMP backend; fixed by AdaptiveCpp #2381 (open), then it runs to the end
- softmax-online: benchmark bug: its sub-group shuffles assume 32 lanes (a CUDA warp); fix: use the real sub-group size. Fails with DPC++ too (also the latest HeCBench version); passes with DPC++ sub-groups of 32
- stencil3d: develop CBS bug: a loop-header PHI that rotates through the plane indices is not stored on loop entry, the backedge sub-CFG reads an uninitialized slot; segfault with ACPP_ADAPTIVITY_LEVEL=0 in every run, with default adaptivity it depends on the stack contents (Vera check: runs, no own check). Fix prepared for AdaptiveCpp
- wedford: own check fails ("Error at index 0"), heap corruption ("double free or corruption") or segfault, with develop and the PR (Vera check)
- word2vec: segfault during training (~13 % progress) with develop and the PR alike (Vera check); the latest HeCBench version (text8 corpus from fetch.sh) still segfaults
- wyllie: hangs or crashes: barrier inside a while loop whose trip count differs per work-item (undefined in SYCL); laptop with 1000 elements: core dump, with 100000: no result in 60 s; no result in 300 s and 600 s (Vera, 64 cores)

**No result within the time cap** (2):

- frna: 64c: over 600 s per run; 1c: over 600 s per run
- prna: 64c: over 600 s per run; 1c: over 600 s per run

**Cannot run here** (6):

- bha: needs sub-groups of several lanes ("the kernel needs 32 or 64"); AdaptiveCpp's CPU sub-groups have 1
- bsc: needs sub-groups of several lanes ("the kernels need 32 or 64"); AdaptiveCpp's CPU sub-groups have 1
- grep: needs about 29 GB of memory
- gsplat3d: needs sub-groups of several lanes ("supports neither sub-group size 32 nor 64"); AdaptiveCpp's CPU sub-groups have 1
- hisparse: needs sub-groups of several lanes ("is not 4, 8, 16, 32, or 64"); AdaptiveCpp's CPU sub-groups have 1
- lanczos: needs sub-groups of several lanes ("unsupported sub-group size 1"); AdaptiveCpp's CPU sub-groups have 1

**Do not build with AdaptiveCpp as they are** (65), by the first error (full errors in the JSON):

- a DPC++ extension (sycl::ext) (25): adamw, addBiasResidualLayerNorm, adjacent, blockexchange, bscan, filter, fma, graphExecution, hadamard, kda, mpc, nbnxm, nlll, phmm, putget, quantBnB, quantVLLM, reverse, rowwiseMoments, segsort, stencil-tc, stiff-ode, topk, trimul, zmddft
- a DPC++ compiler flag in the Makefile (16): attention-paged, attentionMultiHeadKVCache, bgmv, blas-zgemm, blockScan, curlcurl, dp, dropout, f16sp, lut-gemm, mace, mlaDecode, oziMMU, qkv, shampoo, vdi
- a header or library that is not installed or not found (10): bm3d, bmf, dp4a, miniDGS, miniFE, seam-carving, slu, ssm, ssm2, xlqc
- other (6): axhelm, clock, daphne, dwconv1d, sad, snicit
- other compile error (4): awbarrier, compute-score, quant3MatMul, rmsnorm-quant
- needs an Intel library (oneMKL, oneDPL, oneCCL, dpct) (4): gibbs, lzss, sort, twell

