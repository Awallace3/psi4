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

- **Worktree:** `$A/gits/psi4.ccasp-prod-perf`, branch `ccasp-prod-perf` (pushed to `origin` = Awallace3/psi4), based on the production commit `9ec6bd6f9a84748b8dbf2c57d14d9414bcc55941`. Six logical commits follow it (`git log 9ec6bd6f..`). patch006 = the source of the commit "Integrate Q on the SCF DFT grid". A build of the branch head includes the updated tests; the code is unchanged. Do not reuse these build dirs for new work: make `patch007` and later.
- **Builds:** `$A/runs/ccasp-prod-perf-<name>/`, each with `build.sbatch` and `logs/`; patch builds also record `source.diff`. All builds use the production configure with `RelWithDebInfo -O3 -DNDEBUG -g` (debug symbols, no pybind strip). A build takes about 7 minutes. To make a new one, copy a previous `build.sbatch` and sed the directory name.
  - `symbols001`: unmodified base.
  - `patch001`…`patch006`: cumulative patches (see the table below).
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
| patch006 | **Q grid = psi4 standard DFT grid** (reused from `wfn.V_potential().grid()`, falling back to `DFTGrid.build`) instead of 400×2030; LW input charge-flow sum-rule defect is **warned + published, not fatal** (H2H1 path uses the `reported_input_sum_rule` policy) | **248 s, 5.0 GB RSS** |

Other measurements:
- Water: about 51 s (production) → 24 s (patch006).
- Pentane 0089: about 2640–2890 s on the patch001/patch003 builds → 434 s on patch006, with 8.7 GB RSS.
- patch005 vs patch004 coefficients: 5.9e-5 max relative change, which is within the noise floor.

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

- **Global `OPENBLAS_NUM_THREADS=16`.** Water went from 36 s to 69 s because NumPy oversubscribes psi4's OpenMP; 0126 showed no gain. Use the scoped `_threaded_blas` instead.
- **Shrinking the separate IsaGrid Q grid** (200×974, 150×590, 100×302) before the LW change: 0126 failed the 1e-6 LW gate on every grid below 400×2030. This is superseded by the standard grid plus the warning.
- **`DIRECT` + `DF_SCF_GUESS`:** slower than DF (714 s vs 599 s).

## Where the time goes now (0126, patch006, 224 s sampled)

From `~/data/ccasp-prod-profile/c3h7no-patch6-df.speedscope.json`:

- **ISA-A sweeps (`run_prepared`, ~59 s)**
  - `assemble_impl` takes about 34 s. Its main cost is re-collocating every site's AtomAux basis over the whole molecular grid on every iteration (`IsaExplicitBasis::evaluate`, `explicit_basis.cc:154`).
  - The prepared cache (`isa_sweep.cc` `prepare`, `cache_max_bytes` = 192 MiB in `isa_controller.h:22`) would need about 1 GB for 0126 and about 2.3 GB for pentane, so it falls back to density-only.
  - `isa_a_fit_step` is down to 10 s (it was 72 s). Copying `IsaAFitResult` and vectors accounts for about 10 s.
- **Drho-C fit / fixed density** (`native_partition` lines 346–355): `IsaAuxCoulomb::closed_shell_rhs` and `fit_drho_c` in `orbital_coulomb.cc`, about 16 s plus part of the 62 s at line 355.
- **Response nodes:** `lu_solve` 18 s, `lu_factor` 10 s, `cho_solve` 7 s. The NumPy OpenBLAS GEMMs total about 52 s across stages.
- **ALDA kernel** (`_kernel`, `isapol_bounded_response.py:474`): about 16 s.
- **PFIT** (`refine_streamed` / `_iterate`): about 18 s.
- **SCF:** about 10 s.
- **`implementation_identity` `_file_digest`** (SHA-256 of core.so, run 3 times): about 5 s. In production it is about 0.3 s, because the production core.so is stripped and 20× smaller. It could still be computed once and cached.
- **memmove/memset:** about 20 s in total. Look for large array copies, e.g. `auto data = prepared[a]` copies and Python `.tolist()` round trips (`native_partition` passes points as Python lists into `IsaNoTailGrid` and `IsaFixedDensity.evaluate`).

## Ideas not yet tried (ranked by expected value)

1. **ISA-A collocation.** Options, from cheapest in memory to most expensive:
   - Fuse collocation and RHS so the per-site basis matrix is never stored.
   - Screen points where all of a site's primitives are below ~1e-14. Tight Gaussians vanish far from their centre, and each site currently spans the whole molecule. This is not bit-exact, so it needs a tolerance study against the noise floor.
   - Raise the cache budget. This is a memory trade-off, so ask the user first.
   - Also: the ISA iteration grid is still a separate 100×200 IsaGrid. Whether to move it to the standard grid is a scientific choice for the user.
2. **Response solves:**
   - The 11 nodes are independent LU solves of the same structure. Look for a shared factorization or eigen-decomposition: one symmetric eigensolve of the H2H1 operator lets every ω be solved by diagonal scaling.
   - Or try iterative solves warm-started from the previous node.
3. **Drho-C RHS** (`orbital_coulomb.cc:363`, `:400`): check threading and the BLAS shape.
4. **ALDA kernel** (`_kernel`): vectorise or move to C++, and check the grid-size dependence.
5. **Python list conversions:** pass NumPy arrays (pybind `py::array_t`) instead of `.tolist()` for grids and points.
6. **Cache `implementation_identity()`** per process.

For every change:
- Run 0126 and water with `SCF_TYPE=df` on a new patch build.
- Compare `result-full.json` coefficients against the previous build. They must stay within the noise floor (6e-5 for 0126) unless the user approved a science change.
- Report wall time and `Maximum resident set size` from `time.txt`.
- Diff the test failures against the patch004 baseline.
