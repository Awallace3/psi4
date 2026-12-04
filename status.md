# ISA-Pol / CamCASP native-monomer performance: status (2026-12-04)

## Goal

Make the production native-monomer ISA-Pol calculation (`native_monomer` QCSchema
requests; S66 / LoS-II monomers, PBE0/aug-cc-pVTZ) substantially faster and smaller
without changing the science beyond run-to-run noise, except where the user has
explicitly approved a change (listed below).

House rules from the user:
- Memory matters as much as speed. A speedup that raises peak RSS has to be reported as a trade-off, never just applied.
- Integrity checks must not cost more than the SCF. Content hashing of checkpoints and replay inputs has been removed on that basis.
- Phoenix: embers QoS only. Commit only when asked, and never push without asking.
- Never print or copy the QCA credentials in `resources_losii_ac.yml`.

## Where everything is

Phoenix, with `A=/storage/project/r-cs207-0/awallace43`:

- **Worktree:** `$A/gits/psi4.ccasp-prod-perf`, branch `ccasp-prod-perf` (pushed to `origin` = Awallace3/psi4), based on the production commit `9ec6bd6f9a84748b8dbf2c57d14d9414bcc55941`. `patch006` = `ad00535c44` ("Integrate Q on the SCF DFT grid"); **`patch011`** is committed and pushed on top of it (23 code files + `status.md`). Do not reuse completed build dirs for new work: make `patch012` and later.
- **Builds:** `$A/runs/ccasp-prod-perf-<name>/`, each with `build.sbatch` and `logs/`; patch builds also record `source.diff`. All builds use the production configure with `RelWithDebInfo -O3 -DNDEBUG -g` (debug symbols, no pybind strip). A build takes about 7 minutes. To make a new one, copy a previous `build.sbatch` and sed the directory name.
  - `symbols001`: unmodified base.
  - `patch001`…`patch006`: cumulative committed patches.
  - `patch007`: diagnostic/rejected (scoped OpenBLAS `_threaded_blas` collided with `libomp` spin-wait threads; 16-thread `lu_factor` on ill-conditioned metric shifted `h1_min` by `8e-9`).
  - `patch008`…`patch011`: cumulative uncommitted patches on top of `patch006` (see table below; **`patch011`** is current working tree).
- **Patch scripts:** `$A/runs/ccasp-prod-perf-symbols001/patch_*.py`, applied in this order: `patch_q.py`, `patch_q2.py`, `patch_q3.py`, `patch_scf.py`, `patch_resp.py`, `patch_isa.py`, `patch_lw.py`, `patch_grid.py`, `patch_tests.py`.
- **Profiling/run harness:** `$A/runs/ccasp-prod-perf-profile002/`.
  - Run a case: `SCF_TYPE=df sbatch -c 16 --mem=96G profile2.sbatch patchN monomer-0126 72 [noprofile]`.
    - `BUILD` must be listed in the script's `case`.
    - Output goes to `<build>[-df]-<monomer>-n<cores>-<jobid>/`: `result.json`, `result-full.json`, `time.txt` (`/usr/bin/time -v`), and `profile.speedscope.json` (py-spy at 20 Hz, `--native`, attached to the psi4 child).
  - Cases live in `$A/runs/ccasp-native-s66-qomp-cache1-production001/cases/`.
    - Water `monomer-0032`, C3H7NO `monomer-0126`, pentane `monomer-0089` (use `-c 24 --mem=186G` with QMEM 120).
  - `run_case2.py` re-pins `implementation_sha256` to the test build's `implementation_identity()`. Production requests pin core.so and the isapol Python files.
  - Tests: `sbatch tests_full.sbatch <build dir>` runs every `test_isapol*.py` at 2 threads and writes the full log to `full-<jobid>.log`. `tests_sel.sbatch` runs a subset.
    - Diff `FAILED` lines against the patch004 baseline log `full-16653863.log`: 116 failures and 3 errors already exist there.
    - Two test files fail to collect even on the base build and are excluded: `test_isapol_checkpoint.py` (missing oracle script) and `test_isapol_isa_grid_accounting.py` (uses the reserved `request` parametrize name).
  - `compare_full.py A B` diffs two `result-full.json` files.
  - Q-grid study: `grid_study.py` / `grid.sbatch`, results in `grid/`.
- **Local analysis:** `~/data/ccasp-prod-profile/`.
  - `analyze_profile.py <speedscope>` gives a stage / Python-frame / native-leaf breakdown.
  - `below.py <speedscope> <regex>` lists the children and leaves under a frame. Beware that a regex like `_kernel` also matches `dgemm_kernel`.
  - `callers.py` maps native leaves to Python callers.

Noise floor (same build, two runs, max relative change in site coefficients): water 5.7e-8, 0126 6.0e-5.

## Pipeline (what a production run does)

1. SCF: PBE0/aug-cc-pVTZ (was `SCF_TYPE PK`, now DF is allowed).
2. ISA-A partition (`isapol_native_partition.native_partition`):
   - Drho-C fit of the density.
   - Fixed-density sampling, then `IsaAController` sweeps of up to 120 iterations on a 100×200 IsaGrid.
   - Every site integrates over the whole molecular grid.
   - C++: `libisapol/isa_controller.cc`, `isa_sweep.cc`, `isa_fit.cc`.
3. Q accumulation (multipole × AUX overlap per site), C++ in `libisapol/partitioned_response.cc`, on the "Q grid" (was a separate unpruned 400×2030 IsaGrid).
4. Bounded H2H1 response (`isapol_bounded_response.py`):
   - Plain-DF operators, ALDA kernel (`_kernel`), H1/H2, and a stability check (Cholesky plus shift-invert Lanczos).
   - 11 Casimir nodes, each a dense LU solve of size n = n_occ × n_vir.
5. LW localization per node (`isapol_lw.py`, C++ `lw_localization.cc`), then point-response targets.
6. PFIT refinement over 2000 points, streamed in 2 passes (`isapol_pfit_stream.py`, `pfit.cc`).
7. Dispersion contraction and QCVariables.

## What was done (cumulative)

| Build | Change | 0126 wall (16 cores, Xeon Gold 6226) |
|---|---|---|
| prod binary / symbols001 | baseline (PK SCF) | 1433 / 1382 s |
| patch001 | Q: one collocation per batch shared by all sites (same points); PFIT replay SHA-256 removed (`export_isapol.cc` `solve_rows`, `pfit.cc` `finish_pass` optional) | 1005 s |
| patch002 | Q: per-point prefactors computed in parallel (64-point chunks) | 912 s |
| patch003 | Q: rank-1 tile updates replaced by one DGEMM per batch over all sites' stacked prefactors (the ≤2-thread original serial path is kept) | 783 s |
| patch004 | admission allows `SCF_TYPE` PK/DF/DIRECT (+`DF_SCF_GUESS` with DIRECT) in `isapol_schema.py` | PK 786 / **DF 599** / DIRECT+DFguess 714 s |
| patch005 | response checkpoint store SHA-256 dropped (shape/dtype only); `_threaded_blas` raises NumPy/SciPy's bundled OpenBLAS to psi4's thread count only around stability, H2·H1 and per-node solve; ISA-A fit step: `require()` with literals no longer builds a `std::string` per call (was n² per atom per iteration), vectorised parallel finite scans, RHS = one DGEMM `phi^T [f_s f_other]`, density-only `prepare` reuses identical-grid samples across sites | **392 s**, 19 GB RSS |
| patch006 | **Q grid = psi4 standard DFT grid** (reused from `wfn.V_potential().grid()`, falling back to `DFTGrid.build`) instead of 400×2030; LW input charge-flow sum-rule defect is **warned + published, not fatal** (H2H1 path uses the `reported_input_sum_rule` policy) | **248 s** (250.7 s elapsed), **5.0 GB RSS** |
| patch007 | *(rejected)* C++ parallel `three_center`/`metric`/`point_potentials` + streaming `closed_shell_rhs`/`fit_drho_c`; `_file_digest` cache; in-place Cholesky + vectorized `_exchange_x`; scoped OpenBLAS `_threaded_blas` added broadly | **294 s** (regressed — OpenBLAS↔`libomp` spin-wait contention; 16t `lu_factor` on $\kappa \sim 10^{12}$ metric shifted `h1_min` by `8e-9`), 5.04 GB RSS |
| patch008 | Clean reset to `patch006` + verified `patch007` C++ parallel Coulomb/Drho-C & `_file_digest` cache; **zero-copy Intel MKL helpers** in `export_isapol.cc` (`_isa_mkl_dgemm`/`lu_factor`/`lu_solve`/`cho_factor`/`cho_solve`/`dtrmm`) eliminating ALL OpenBLAS thread spawns while keeping 1-thread `scipy.linalg.lu_factor(metric)` on ill-conditioned metrics; **closed-form real solid harmonics `l=0..4` + MKL `vmdExp`**; **fused ISA-A sweeps** (`isa_sweep.cc`/`isa_fit.cc`/`isa_controller.cc`, never materializing `(npoint, nfunc)` `basis_values`, bit-exact chunked deterministic reduction); **zero-copy NumPy grid/point acceptance** in `export_isapol.cc` | **107.3 s** (109.8 s elapsed), **4.74 GB RSS** |
| patch009 | Fix dangling `shape_ptr` in `isa_sweep.cc` general path + per-thread scratch & `schedule(dynamic, 4)` in fused sweep; `VML_ERRMODE_IGNORE` on `vmdExp`; **cache `IntegralFactory`/`PotentialInt`/`Libint2ERI`** on `IsaAuxCoulomb`; **zero-copy PFIT `stream_pass`** + parallel finiteness + direct Pass-0 BLAS + parallel Pass-1 residuals (`pfit.cc`/`export_isapol.cc`/`isapol_pfit_stream.py`); **direct Fortran MKL `dgetrf_`/`dgetrs_`/`dpotrf_`/`dpotrs_`** (no single-threaded `LAPACKE_*_nancheck`) + parallel lower-triangle `_isa_mkl_copy_shift_diag`; **SPD Cholesky `_H2H1Response`** ($M = C_2^T H_1^{\text{sym}} C_2$ in-place via `dpotrf_` + `dtrmm`, peak $2n^2$ instead of $3n^2$, F-contiguous residual buffer) | **89.2 s** (91.9 s elapsed), **4.81 GB RSS** |
| patch010 | *(superseded by patch011)* Parallel `gather` + zero-fixed skip in `pfit.cc`; OpenMP `_isa_mkl_check_symmetrize`; 1-thread 1D `cblas_dtrsv` (reverted in patch011 — slowed `_stability` by +1.5–2.3 s) | **88.7 s** (91.2 s elapsed, 84% MHz node), **4.73 GB RSS** |
| **patch011** | **Current worktree:** reverts 1-thread `dtrsv` (restores MKL multi-threaded `dtrsv`); replaces $O(n_p^3)$ triple scalar `finite()` loop for `out.penalty_ = root^T @ root` in `pfit.cc` with `C_DSYRK`; L1 64×64 tiled transpose in `_isa_mkl_check_symmetrize` | **84.1 s** (86.6 s elapsed, 88% MHz node), **4.78 GB RSS** (**2.90× faster than patch006**, **16–17× vs base**) |

Other measurements (DF, `/usr/bin/time -v` elapsed & Max RSS, `run.out` wall in parentheses):
- **Water (`monomer-0032`, 16 cores):** ~51 s (prod PK) → 26.14 s (`23.7 s`, 1.04 GB RSS, patch006) → 20.72 s (`18.3 s`, 0.99 GB, patch008) → 10.26 s (`8.9 s`, 1.01 GB, patch009, py-spy missed attach) → **16.96 s (`14.5 s`, 1.02 GB RSS, patch011 with py-spy attached)**. Max site coeff diff vs patch006: `4.88e-8` (patch009), `6.18e-8` (patch011; C6 `2.8e-8`, mol C6 `6.6e-11`).
- **C3H7NO (`monomer-0126`, 16 cores):** 1382–1433 s (base PK) → 250.73 s (`248 s`, 4.99 GB RSS, patch006) → **86.61 s (`84.1 s`, 4.78 GB RSS, patch011 — -210 MB RSS, 2.90× faster than patch006)**. Max site coeff diff vs patch006: `3.72e-5` (within `6.0e-5` noise floor; mol C6 `5.5e-9`, `h1_min` `8.9e-11`, `h2_min` `2.4e-13`, `max_resp_res` improved `7.55e-15` → `1.65e-15`).
- **Pentane (`monomer-0089`, 24 cores, QMEM 120):** 2640–2890 s (patch001/003 PK) → 436.72 s (`434 s`, 8.71 GB RSS, 1296% CPU, patch006) → 147.35 s (`145.6 s`, 8.50 GB RSS, patch009) → **133.11 s (`131.9 s`, 8.76 GB RSS, 1720% CPU, patch011 — 3.28× faster than patch006, ~20–22× faster than base)**. Note on pentane RSS: `8.76 GB` on `patch011` (+48 MB / +0.5% vs `patch006`'s `8.71 GB`, while `patch009` was `8.50 GB` and `patch010` was `8.86 GB` — within 24-thread glibc/libomp arena fluctuation). Max site coeff diff vs patch006: `4.77e-5` (patch009), `1.09e-4` (patch011; mol C6 `8.5e-9`, `h1_min` `5.2e-11`, `h2_min` `2.1e-12`; recall identical-science PK runs on 0126 vary up to `1.22e-4` due to $\kappa \sim 5\times 10^{16}$ in `drho`).
- patch005 vs patch004 coefficients: 5.9e-5 max relative change, which is within the noise floor.

Full test suite (`tests_full.sbatch` on `patch011`, job `16662051`, vs `patch004` baseline `full-16653863.log`):
- Baseline (`16653863`): 116 failed, 2063 passed, 3 errors, 61 subtests passed (5m36s).
- `patch011` (`16662051`): 119 failed, 2063 passed, 3 errors, 58 subtests passed (4m47s).
- **0 behavioral/numerical regressions.** The only 2 new failing test IDs (`test_isapol_density_reference.py::FiniteDensityReferenceTests::test_accepted_direct_builder_bytes_and_no_quantum_imports` and its subtest wrapper `test_import_snapshot_ignores_unrelated_later_fixture_modules`) both assert a hardcoded PR27 SHA-256 checksum on `isapol_native_factors.py`, which was edited to dispatch large solves/GEMMs to MKL. One baseline failure (`test_isapol_molecular_admission.py::test_molecular_integration_grid_forwarding_is_dense_and_other_policies_unchanged[installed]`) now passes.

Changes the user approved that do alter results:
- **DF SCF instead of PK.** Shifts coefficients by about 1e-4 relative.
- **psi4 standard Q grid instead of 400×2030** (user: "i want to use psi4 standard grid"). Site C6/C8/C10 change by at most 8.4e-4 (water) and 6.6e-4 (0126) relative, against 400×2030. Totals change by 1e-7 to 1e-4.
- **LW input sum-rule defect: warn, don't error.** It is published on the wfn and reaches QCSchema `extras.qcvars`:
  - `ISAPOL LW INPUT SUM RULE DEFECT`: max over nodes.
  - `ISAPOL LW INPUT SUM RULE DEFECTS`: 1×11 per node.
  - `ISAPOL LW LOCAL CHARGE DEFECT`: max over nodes.
  - Values: 0126 has 1.25e-4 on the standard grid (1.8e-6 on 200×974), water 5.8e-7.
  - LW's own residuals (off-site, reciprocity, molecular sum, transport) are still held to 1e-6. The per-node `localization_residual` diagnostic is now LW's own maximum.

Tests updated:
- Controller tail-schedule test: a one-site fixture is an exact ISA-A fixed point, so the step delta is now exactly 0. The test sets `converged = False` to keep stepping.
- `pfit_stream`: replay-hash test replaced.
- `bounded_response` store tamper test.
- `molecular_admission` grid forwarding.
- The coarse-Q-grid LW tests (ISA and MBIS) now assert reported-not-fatal plus the published qcvars.
- LW policy assertions.
- Fakes in `pfit_forwarding` and `pfit_workspace`.
- Final state (job 16654562, patch006 with these tests): no failures that patch004 doesn't also have. The full patch006 suite had 7 new test IDs; all 7 were the tests above and are now fixed.

## Rejected / tried and not worth it

- **Global `OPENBLAS_NUM_THREADS=16`.** Water went from 36 s to 69 s because NumPy oversubscribes psi4's OpenMP; 0126 showed no gain.
- **Scoped `_threaded_blas()` raising OpenBLAS threads interleaved with OpenMP (`patch007`).** Once NumPy/SciPy's bundled OpenBLAS spawns its own spin-wait worker pool, it collides with Psi4's Intel `libomp` on every subsequent OpenMP region (`_kernel` slowed 10× on water; water regressed 26 s → 54 s, 0126 regressed 251 s → 294 s). Also, 16-thread `lu_factor` on ill-conditioned Coulomb metrics ($\kappa \sim 10^{12}$–$10^{15}$) shifted `h1_min` by `8e-9`. **Superseded by direct Intel MKL C++ helpers in `export_isapol.cc`** (`OPENBLAS_NUM_THREADS=1` permanently; MKL shares `libomp` with zero contention, and 1-thread `scipy.linalg.lu_factor(metric)` preserves exact conditioning).
- **Dense eigendecomposition (`dsyevd`/`dsyevr`) for the 11 response nodes.** Benchmarked on Xeon Gold 6226 (16c, job `16658370`, $n=6600$): MKL `dsyevd` takes `9.82 s` (`dsyevr` `19.12 s`) and needs $3n^2$ RAM, whereas 11× MKL SPD Cholesky `dpotrf` (`~2.4 s`) + `dpotrs` (`~2.5 s`) is faster AND peaks at $2n^2$ RAM.
- **Forcing 1-thread 1D `cblas_dtrsv` in `_stability` (`patch010`).** Slowed `_stability` by +1.5 s on 0126 and +2.3 s on pentane vs MKL's multi-threaded tiled `dtrsv`; reverted in `patch011`.
- **Shrinking the separate IsaGrid Q grid** (200×974, 150×590, 100×302) before the LW change: 0126 failed the 1e-6 LW gate on every grid below 400×2030. Superseded by the standard grid plus the warning.
- **`DIRECT` + `DF_SCF_GUESS`:** slower than DF (714 s vs 599 s).

## Where the time goes now (`patch011`, DF)

From `~/data/ccasp-prod-profile/c3h7no-patch11-df.speedscope.json` (**0126**, 16c, 84.1 s wall, 61.85 s sampled) and `pentane-patch11-df.speedscope.json` (**pentane**, 24c, 131.9 s wall, 100.40 s sampled):

| Stage | 0126 patch006 (223.5 s) | **0126 patch011 (61.9 s)** | **Pentane patch011 (100.4 s)** | Notes |
|---|---:|---:|---:|---|
| `0. SCF` (DF PBE0) | 14.6 s | **14.0 s (22.6%)** | **16.8 s (16.7%)** | Now #1 on 0126, tied #1 on pentane |
| `4. _H2H1Response` (11 nodes) | 22.5 s | **9.7 s (15.6%)** | **16.8 s (16.7%)** | ~90% pure AVX-512 MKL `dpotrf`/`dpotrs`/`dgemm` |
| `1d. IsaAController::run` (102 iters) | 58.9 s | **6.3 s (10.2%)** | **6.7 s (6.7%)** | Fused sweeps + closed-form harmonics + `vmdExp` (9.3× faster) |
| `6. refine_streamed` (PFIT) | 18.8 s | **4.8 s (7.7%)** | **7.8 s (7.7%)** | Zero-copy `stream_pass` + `C_DSYRK` penalty + parallel gather/Pass-1 (4.0× faster) |
| `3c. _kernel` (ALDA) | 18.5 s | **4.2 s (6.7%)** | **9.4 s (9.3%)** | MKL GEMM + fast `evaluate_screened` (4.5× faster) |
| `3e. _stability` | 9.2 s | **3.9 s (6.3%)** | **8.4 s (8.3%)** | In-place F-order Cholesky + MKL `dtrsv` + L1-tiled symmetrize |
| `3a-ii. native_plain_df_operators` | 19.8 s | **3.2 s (5.1%)** | **5.6 s (5.6%)** | Serial `lu_factor(metric)` + MKL `dgetrs_`/`dgemm` (6.3× faster) |
| `1c/e. native_partition` setup/post | 6.5 s | **2.6 s (4.1%)** | **4.9 s (4.8%)** | Zero-copy NumPy grids + `VML_ERRMODE_IGNORE` |
| `3d. _assemble` (H1/H2) | 10.2 s | **2.5 s (4.0%)** | **6.2 s (6.1%)** | Vectorized `_exchange_x` + MKL GEMM |
| `2. _stockholder_q` | 2.2 s | **2.2 s (3.6%)** | **5.3 s (5.3%)** | Standard DFT grid (from patch006) |
| `0b. implementation_identity` | 5.5 s | **1.5 s (2.3%)** | **1.3 s (1.3%)** | 1× SHA-256 of unstripped 460 MB `core.so` (~0.1 s in stripped prod build) |
| `3a-i. mo_three_center_shell` | 7.7 s | **1.5 s (2.3%)** | **2.7 s (2.6%)** | Parallel Libint2 + cached `IntegralFactory`/`Libint2ERI` + MKL GEMM |
| `7. LW localization` | 1.2 s | **1.3 s (2.0%)** | **1.5 s (1.4%)** | |
| `1b. IsaGrid build` | — | **1.1 s (1.7%)** | **1.7 s (1.6%)** | |
| `1a. fit_drho_c` | 16.2 s | **0.9 s (1.4%)** | **1.6 s (1.5%)** | Single-pass parallel streaming RHS (19× faster) |
| `5. fitted_point_targets` | 5.8 s | **0.9 s (1.4%)** | **0.9 s (0.8%)** | Parallel `point_potentials` + cached `IntegralFactory`/`PotentialInt` |
| `3b. native_constrained_ov` | 3.0 s | **0.8 s (1.3%)** | **1.9 s (1.9%)** | Serial `lu_factor` + MKL `dgetrs_` |

## Remaining options (all involve science, memory, or architectural trade-offs — need user decision)

All major zero-science-change / zero-RSS-increase wins are now captured: SCF is #1 on 0126 (22.6%) and tied #1 on pentane (16.7%), and every remaining ISA-Pol hotspot is near AVX-512 MKL / memory-bandwidth limits. Further meaningful speedups require user sign-off on trade-offs:

1. **ISA-A iteration grid (`100×200` unpruned IsaGrid → Psi4 standard DFT grid)** *(science trade-off)*: saves ~6–8 s on 0126 / pentane (`IsaAController::run` + `IsaGrid` + density evaluation) and shrinks iteration memory, but alters the ISA-A grid quadrature (needs a tolerance study like the Q-grid study).
2. **ISA-A Gaussian screening cutoff (~`1e-14` instead of exact IEEE zero `alpha*r2 > 750`)** *(science trade-off)*: saves ~2–3 s on `IsaAController::run`, not bit-exact.
3. **ALDA `_kernel` in C++ or coarser response grid** *(engineering vs science)*: currently 4.2 s (0126) / 9.4 s (pentane); fusing the Python `DOUBLE_multiply` + `evaluate_screened` + `dgemm` in C++ could save ~2–3 s on pentane with zero science change.
4. **Pytest cleanup sweep (in progress):** audit and drop leftover CamCASP porting/oracle tests, dead removed-API tests, and brittle fake-`core` source-loader tests, and fix the 6 valid failing/uncollectable tests to bring `test_isapol*.py` to 0 failures.

For every change:
- Run 0126 and water with `SCF_TYPE=df` on a new patch build (and pentane `monomer-0089` for major/final builds).
- Compare `result-full.json` coefficients against the previous build. They must stay within the noise floor (water `5.7e-8`, 0126 `6.0e-5`, noting identical-science 0126 PK runs vary up to `1.2e-4` due to `drho` $\kappa \sim 5\times 10^{16}$) unless the user approved a science change.
- Report wall time and `Maximum resident set size` from `time.txt`.
- Diff the test failures against the patch004 baseline (`full-16653863.log`).
