# Native CPKS + existing GPU F-SAPT integration

## Latest status

- Native CPU CPKS: HF/SVWN/PBE sum closure and HF legacy matrix parity pass.
- Small actual-GPU HF fragment gate: pass.
- Practical peptide, spherical jun-cc-pVDZ: **pass**, including independent
  same-gauge oracle and strict repeat, with matched **E10/D12** SCF inputs.
- Sanitizers: **blocked before CUDA by loader-policy incompatibility**, not
  passed. The user subsequently requested Phoenix embers timings; this is an
  explicitly labelled numerical timing experiment, not full memory certification.
- Separate Phoenix sm_90 build submitted as **15471744**, science checkout
  `08984a56e6` (production sources identical to `b025694939`).
- Phoenix build and peptide timing **15472290 passed numerical gates**:
  **7.30×** baseline whole-workflow speedup (240.61 → 32.95 s).
  [Full timing table and limitations](H200_PEPTIDE_TIMINGS.md).
- [Algorithm diagnosis and selected protein83 follow-up](GPU_ALGORITHM_DIAGNOSIS.md):
  two clean samples per arm, CPU-only 48-thread references, H200 GPU samples.
- **2026-11-24 cuEST `0.3.0.1` + factorized `disp0`/`fdisp0` + `cuESTJK` `omega=0` fix (`85d7429837`):**
  - Cachy RTX 3090 `compute-sanitizer` (`memcheck --leak-check full`, `initcheck`, `racecheck`, `synccheck`): **4/4 clean (0 errors, 0 leaks, 0 hazards)**; `61/61` zero-skip GPU pytests pass; `PASS_PSI4_PHYSICAL_GPU_GATE` & `PASS_CACHY_PARITY`.
  - Phoenix build **`16056429`** (`85d7429837`, cuEST `0.3.0.1`, 426 CPU guards, `cpu-sealed-admission`) **PASS** (`COMPLETED 0:0` in `10:30`).
  - Phoenix RTX PRO 6000 Blackwell suite **`16084802`** **PASS (`PASS_SUITE`, `0:0` in `3h39m`)**: `fsapt1` **9.50×** whole / **13.9×** `fdisp0` (`172/172` `fsapt.py` cells `<= 8.22e-9 Eh`), `peptide` F-SAPT **6.75×** whole (`22.90 s` vs old H200 `32.95 s`) / **17.33×** `fdisp0`, `nanotube` F-SAPT **18.14×** whole (`3,393.7 s → 187.1 s`, same-gauge oracle `1.45e-8 Eh`), `protein83` fixed-HF `fdisp0` **`1.74e-14 Eh`** vs CPU48 and `protein83` `SAPT0+δHF` **PASS** (`7.67e-9 Eh`).
  - **Merged `origin/saptdft_cuest` (`2cd959b9ae`) into `saptdft_cuest_disp0` (`8ee9cbe8d2` / `a6ce45a6bc` / `939bf919f6`):**
    - Cachy RTX 3090 merged gates: `compute-sanitizer` **4/4 clean**, `65/65` zero-skip core GPU pytests, `21/21` `test_fsaptdft.py` (all 12 GPU/CPU `sapt(dft)-d4(i)` modes + `FISAPT.reuse_sapt_jk`), `5/5` `sapt_hf`, `21/21` probe tests, `PASS_PSI4_PHYSICAL_GPU_GATE`.
    - Phoenix RTX PRO 6000 Blackwell merged **`F-SAPT(HF/PBE0)-D4(I)` suite `16098082`** (`COMPLETED 0:0` in `49:24`, **20/20 PASS**, `0` fragment DF plan creations, closure `<= 4.79e-10 Eh`): `protein83` HF **9.49×** vs CPU8 (`36.62 s`), `cdk2_c2` HF **9.10×** / PBE0 **7.52×** vs CPU16 (`74.48 s` / `217.83 s`, residue parity `1.58e-5` / `2.91e-3 kcal/mol`), `protein157` (1,478 AO) fits at `44.4–45.7 GiB` peak.
    - Phoenix RTX PRO 6000 Blackwell merged **ab initio `disp0`/`fdisp0` suite `16099563`** (`PASS_SUITE`, `0:0` in `2h47m`, `stage6` skipped): `fsapt1` **9.98×** (`39.82 s`), `peptide` F-SAPT **7.32×** (`22.34 s`), `nanotube` F-SAPT **17.59×** (`187.53 s`), `protein83` `SAPT0+δHF` **3.09×** (`263.89 s`), `protein83` fixed-HF `fdisp0` **1.17×** vs CPU48 (`59.49 s`); `stage5c` `protein83` full coupled F-SAPT confirmed H200-limited (`89.54 GiB` needed in `coupled_find_device` while JKFIT & RIFIT plans stay live concurrently).
    - Diagnosed Lustre `/storage/scratch1` `Post-SCF` checkpoint stalls (`36.84 s` on H200 `15825734`, `94.63 s` on `16098082`) and enforced node-local NVMe scratch across Phoenix runners (`939bf919f6`, `4a0c59842f`).
  - **2026-11-27–28 Unbounded physical VRAM, ~56 GiB VRAM reclaim, unified `CPU16` & H200 SXM NVMe benchmarks (`c47ecd4f1f` / `436ed46555`):**
    - Removed artificial upfront VRAM caps (`memory_limit_bytes=None`), released cuEST creation-temporary workspaces immediately after `cuest*Create`, and deferred `RIFIT` `sibling_provider` creation until after `coupled_find_device` releases `HFResponseOperator` — cutting `protein83` full coupled F-SAPT0 peak VRAM from `~109 GiB` → **`53.59 GiB`**.
    - Phoenix free-`embers` build **`16270782`** (`436ed46555`, `COMPLETED 0:0` in `10:03`, `441` CPU guards, `cpu-sealed-admission` `PASS`).
    - Phoenix unified `CPU16` NVMe baselines (`COMPLETED 0:0`): **`16260393`** (ab initio `01:22:23`) & **`16112589`** (`D4(I)` `09:10`).
    - Phoenix H200 SXM NVMe **`F-SAPT(HF/PBE0)-D4(I)` suite `16112597`** (`COMPLETED 0:0` in `14:57`, **`20/20 PASS`**): `protein83` HF **12.26×** / PBE0 **13.40×** vs `CPU16` (`16.02 s` / `44.99 s`), `cdk2_c2` HF **23.96×** / PBE0 **22.58×** vs `CPU16` (`28.27 s` / `72.55 s`, residue parity `1.67e-5` / `2.89e-3 kcal/mol`), `protein157` (1,478 AO) `63.42 s` HF / `184.77 s` PBE0.
    - **2026-12-02–03 Large-scale `F-SAPT(HF/PBE0)-D4(I)/cc-pVDZ` (`1,478–2,044` AOs) & CPU `DFHelper` `STORE`-by-default (`c8456cb62d`, isolated in `Awallace3/psi4#76`):**
      - `protein157` (`1,478` AOs): `CPU16` (`16490803` HF `1,708.10 s` / `16534871` PBE0 `4,673.47 s`) vs. H200 (`16112597` `63.42 s` / `184.77 s`) = **`26.93×` HF** (`|ΔE| = 1.01e-8 Eh`) / **`25.29×` PBE0** (`|ΔE| = 1.78e-6 Eh`).
      - `cdk2_s2275_0010` (`1,735` AOs, +8,923 MM charges): `CPU16` (`16506705` HF `3,308.96 s` / `16534872` PBE0 `8,327.79 s`) vs. H200 (`16534870` `108.13 s`, `59.20 GiB` VRAM / `299.38 s`, `60.75 GiB` VRAM) = **`30.60×` HF** (`|ΔE| = 9.59e-10 Eh`) / **`27.82×` PBE0** (`|ΔE| = 1.03e-6 Eh`).
      - `cdk2_s23_0000` (`2,044` AOs, +8,884 MM charges, H200 `16534870`): **`162.25 s` HF** (`82.67 GiB` VRAM, closure `1.08e-9 Eh`) and **`493.07 s` PBE0** (`84.51 GiB` VRAM, closure `1.18e-9 Eh`).
      - Defaulted CPU `FISAPT` (`fisapt.cc`) and Einsums F-SAPT (`sapt_jk_terms_ein.py`) `DFHelper` transforms to Schwarz-screened sparse `STORE` with explicit `"pqQ"` ordering (`1.04×–1.98×` faster and up to `2.91×` smaller AO buffer / `1.90×` lower peak RSS across `250–1,735` AOs on Phoenix `16510313`; `13/13` CPU FISAPT pytests pass).
    - Phoenix H200 SXM NVMe **ab initio `disp0`/`fdisp0` + coupled F-SAPT0 suite `16272610`** (`PASS_SUITE`, `exit_code=0`, `stage1`–`stage5c` `PASS`): vs in-core `MemDFJK` `CPU16` (`16260393` `SAPT0+δHF` / `16449030` `4fdd38db92` coupled `F-SAPT0`, `PASS_CPU16_SUITE`) — `peptide` F-SAPT0 **7.30×** (`15.48 s` vs `113.11 s`, `fdisp0` `0.044 s` = **54.4×**), `fsapt1` **12.50×** (`21.25 s` vs `265.70 s`, `fdisp0` `0.039 s` = **110.5×**), `nanotube` F-SAPT0 **37.41×** (`37.09 s` vs `1,387.53 s`, `fdisp0` `0.150 s` = **139.0×**), `protein83` `SAPT0+δHF` **25.10×** (`28.85 s` vs `724.14 s`, `disp` `5.45 s` = **58.95×**), and **`protein83` full coupled F-SAPT0 73.34×** (`277.99 s` vs `20,387.37 s`, **`53.59 GiB` peak**, `|ΔE| 1.77e-8 Eh`, `fdisp0` `69.8×` blocked); vs `CPU48` (`15474909`/`15474910`) — `protein83` fixed-HF `fdisp0` **27.21×** (`2.55 s`, `31.61 GiB` peak, `1.53e-14 Eh`), full coupled F-SAPT0 **41.21×** (`|ΔE| 5.01e-9 Eh`).
    - [Full RTX PRO 6000 Blackwell & H200 SXM NVMe timings and unified `CPU16`/`CPU48` tables](RTX6000_BLACKWELL_TIMINGS.md).
- GPU KS/XC fragment response and larger-system memory/scaling: not qualified.

Production source is pinned at `b025694939`; subsequent commits change only
diagnostic helpers/tests/docs. Production SCF defaults remain unchanged.

## Matched Phoenix step/term timing experiment

`submit_phoenix_timing.py` submits one H200 job on **embers**, behind the CPU
build with `afterany` and a finalized build/runtime-artifact gate. It neither
updates nor cancels the existing dispersion/SAPT0 campaign.

- Peptide from the frozen timing-suite manifest, spherical jun-cc-pVDZ,
  E10/D12, HF F-SAPT including delta-HF, cache budget zero, block size 24.
- Eight CPU threads for **both** arms on the same H200 host/allocation.
  Three fresh-process pairs per mode, alternating arm order.
- Both arms use the same persistent shared scratch, with mount and free-space
  telemetry. These are practical workflow wall times including I/O/contention,
  **not storage-independent compute speedups**. This avoids Phoenix's known
  disappearing private `/tmp` mount; no claim of local-NVMe performance.
- Untraced baseline pairs measure the complete public energy call, including
  normal runtime audits/JIT/provider construction/cleanup inside that call.
- Separate instrumented pairs retain full-precision Psi4 timer snapshots and
  synchronized GPU source-block windows. No replacement scientific functions.
  Step ratios are explicitly instrumented host-wall comparisons, not kernel
  timings or a reconstruction of the untraced baseline.
- SCF A/B/dimer, canonical JK/elst/exch/ind, delta-HF assembly, fragment
  localization/elst/exch/ind/disp. Induction excludes its nested delta-HF assembly;
  dimer SCF is charged once. Fragment dispersion supplies canonical dispersion.
- GPU term windows exclude later scaling/downloads: these remain measured
  GPU fragment overhead. CPU/GPU localization uses corresponding workflow
  stages, not identical algorithms. Residuals are retained, not assigned
  misleading algorithmic speedups.
- Small ten-process H200 gate first; signed CPU/GPU terms and energy checks,
  strict within-arm repeats across all workers, independent same-gauge oracle,
  and owned scratch cleanup gate every accepted ratio. No missing samples
  silently dropped. No automatic retries.
- `timing-result.json` retains all samples, medians/ranges, CPU/GPU speedups,
  resource/provenance records and the outstanding sanitizer limitation.

Host checks:
`python -B -m unittest discover -s devtools/fsapt_integration -p 'test_*.py'`.
These checks are not GPU execution evidence.

## Source boundaries

- Target baseline: `bb00386a9ae68f211a1a73d21d29fc49f90cbfdd`
  on `saptdft_cuest`.
- CPU donor: `fsapt-cpks-native-cpu`, pinned at
  `57bff3baa8`. Port the **net eight-file change** from `d7b5a01d4c`;
  do not merge its unrelated upstream history or revive the removed Python
  response framework.
- GPU donor `saptdft_cuest_disp0` at `4f0b9ee8e1` is already an ancestor
  through merge `8bbbf411cb`. Its fragment electrostatics, exchange,
  induction/response, dispersion, IAO/IBO, scaling and workflow sources are
  present. No second GPU merge is needed.
- Never update the running/queued Phoenix benchmark's checkout, installation,
  manifests or run directories. New qualification gets a separate root.

The CPU port reuses native FISAPT PCG with monomer `cphf_Hx`, fixes the
`WAbs -> wA` source loading bug, clears unmatched source columns and handles
zero sources. This also changes legacy coupled HF source loading, so test
both XC-on and legacy routes.

Branch-specific integration guards reject `USE_CUEST` for the new CPU option
at both Python driver entrypoints; reject unsupported functionals/options
before SCF/cache work; accept the driver's normalized all-None external-field
mapping. Numerical CPU tests explicitly disable cuEST and Einsums.

**GPU fragment response remains HF-only.** Native CPU HF/SVWN/PBE CPKS
admission is not evidence for GPU KS fragment response. No default changes.

## Gates, in order

1. Host-only CUDA/driver contracts and source syntax checks. These are not
   GPU evidence.
2. Private coherent cachy sm_86 build and four native numerical cases:
   HF/SVWN/PBE directional fragment sums versus canonical CPKS, plus
   HF XC-on versus legacy cell-by-cell matrices. Run `cachy_build.sh ROOT PIN`.
3. Fresh real-GPU small HF fragment gate: signed individual terms, both
   directional induction matrices, full fragment matrices, sum closure,
   scaled/unscaled routes, repeated/changed inputs, frozen/unequal spaces,
   cleanup and no host-factor/solver fallback. Reuse the existing
   `devtools/disp0/phoenix_validation/fragment_gate.py` and same-gauge CPU
   oracle, with a **new audited runtime configuration** for this installation.
   Its existing 24/8 thread policy is a Phoenix policy, not a cachy default.
   Unsupported UKS/Cartesian/link/external cases remain rejection tests.
4. On tiny admitted systems run compute-sanitizer memcheck and initcheck
   (racecheck when shared-memory kernels change). Require zero GPU skips,
   exact source/import/library provenance, and recorded peak memory.
5. Practical peptide case from the user's `~/data/timing_test_suite/`.
   Use identical frozen inputs and same-wavefunction/fixed-localization-gauge
   CPU/GPU comparisons; independent SCF/IBO gauges are not cellwise oracles.
6. Only after cachy passes: a separate Phoenix sm_90 build, architecture
   parity gate, then matched timing/scaling on embers. Inferno needs approval.

## Practical inputs and improvement priorities

Use the literal geometries in
`~/data/timing_test_suite/geometries/systems.py`; record source and geometry
SHA256 values with each run. Do not edit that suite or use historical
RHF/Cartesian timings as F-SAPT baselines.

Continue the existing campaign's **spherical jun-cc-pVDZ** primary and explicit
aug-cc-pVDZ-JKFIT / aug-cc-pVDZ-RI fitting sets, with frozen core. JK-based
fragment terms must use JKFIT, not substitute RIFIT. This is a new fragment
campaign, not an extension of canonical SAPT0 timing receipts.

| Case | Where first | Purpose |
|---|---|---|
| Tiny unequal dimer / water | cachy | CPU CPKS and signed HF GPU correctness, sanitizers |
| peptide (24 atoms) | cachy | Practical bounded integration/memory check |
| nanotube (42 atoms) | Phoenix | Asymmetric spaces, localization repeatability |
| protein83 | Phoenix | Measured native-plan and response memory admission |
| protein157 | Phoenix H200, conditional | Scale only after full peak-memory admission |

PLA15/3PE2 is excluded; it requires a separate explicit request.
No promise that protein157 fits: the existing canonical campaign estimates
109 GiB for one unscreened triangular JK tensor before fragment response
factors/workspaces. Measure rather than reduce science silently.

Before optimizing, retain the current GPU result as the baseline and instrument
native factor construction, localization, each signed term, response setup /
Hx / solve, transfers, allocations and cleanup. Investigate existing nanotube
localized-gauge repeat failures and protein83 native-plan peaks before a
performance claim. Evaluate response workspace reuse and bounded packed-factor
cache within explicit memory limits; do not choose FP64 algorithms based on
RTX3090 speed. Report cachy timings as debug-only.

GPU KS response is a separate increment: connect the existing monomer XC
Hessian machinery to fragment source solves, preserving exact-exchange
fractions, signs, per-source true residuals and source-sum closure. Start
with CPU-qualified HF/SVWN/PBE; do not enable hybrids/GRAC by implication.

## Initial state

User authorized small cachy tests. Read-only preflight found RTX3090, 24 GiB,
about 1.3 GiB device memory in use, 23 GiB available host RAM and 36 GiB free
disk. Existing source/build/install sizes suggest a separate roughly 3 GiB
root is practical; never remove another agent's files to make space.
The persistent cuEST 0.2.50 runtime exists under
`~/gits/psi4-xdm-cuest-cachy/runtime/`. Shared environments and other roots
remain read-only. Build, numerical and GPU results are pending.

Local validation: `python3 -m unittest discover -s devtools/disp0
-p 'test_cuda*.py' -v` passed **254 tests**, including the new CPU/GPU
admission boundaries. Python compilation, `bash -n cachy_build.sh` and
`git diff --check` passed. These are host-only checks.

The additional independent CPU fragment-response contracts passed (3 tests,
257 host checks total). The isolated cachy build at `a4d0339029` compiled and
installed successfully (`BUILD_OK`), but its launcher stopped before Python
tests: `--psiapi` expanded unset `PYTHONPATH` under `set -u`. Define an empty
path before activation and use fresh attempt directories on retries.
No native numerical or GPU pass is claimed from that attempt.

Retry at **`924dd8da21c132a2a3efe57a0931fdbf68dbaf3d` passed**:
`BUILD_OK`, exact installed Python/core import assertions, and all four
native CPU CPKS numerical tests (19.62 s, zero skips).
Receipt: cachy
`~/gits/psi4-fsapt-cpks-integration-cachy/runs/cpu-cpks-924dd8da21c132a2a3efe57a0931fdbf68dbaf3d-RJJl0n/junit.xml`.
The installed science stays pinned there while a separate helper checkout
prepares sealed-runtime qualification. Reuse the existing
`qualify_construction_root.py` provenance checks, now explicitly admitting
this dedicated integration root; do not relax byte/import/runtime checks.

Sealed runtime qualification at the same science pin also passed:
`runs/sealed-cpu-01/whole-build-proof.json`, native CPU RHF smoke
`-1.1167593073781577 Eh`. Runtime config SHA256:
`59fa03f193b2d8b5b1637c98b3653cc61969fbc8d585caf21b3373f6e1b54ccc`.
The independent small HF GPU gate in `runs/hf-fragment-gate-01` **failed**
before the GPU energy calculation; its CPU arm completed. The public
`energy()` keyword normalizer converted an explicitly supplied integer
zero-byte cache budget to `False`, rejected by the strict CUDA admission.
A focused regression also reproduced the analogous block-size-one bug.
Preserve both integer controls in `kwargs_lower`; keep rejecting actual
booleans, strings and floats rather than relaxing CUDA admission.
This runtime receipt alone is not a GPU pass.

The existing fragment input freezer now includes explicit `jun-cc-pvdz`
for peptide/nanotube/protein83, preserving JKFIT/RIFIT separation and
checked spherical function counts. Protein157 remains a frozen geometry
only, not admitted by that three-case fragment harness.

For subsequent science changes, `cachy_build.sh ROOT PIN PREFIX` supports
a fresh `ROOT/install-owned-*` prefix so the passing CPU baseline install
and failed GPU artifacts are preserved. Rebuild/reinstall normally; no Python
overlay. Freeze a new runtime proof for the new exact science pin.

## Current qualified increment

**`b02569493979602e418c05911430eaf1f406e47a`** passed a fresh coherent build,
all four native CPU CPKS cases again (19.78 s, zero skips), and the independent
sealed-runtime CPU smoke. Installation:
`~/gits/psi4-fsapt-cpks-integration-cachy/install-owned-b025694939`.
The previous `install/` is preserved.

The real RTX3090 small HF fragment gate now **passes**:
`runs/hf-fragment-gate-02/gate-result.json`,
SHA256 `98273240702912c81ba75c22a61279f4972cceb86700d50ec348b9d944dcbc95`.
All ten fresh CPU/GPU/same-gauge-oracle/repeat cases completed, covering
unscaled, scaled and displaced water dimers. Maximum signed aggregate CPU/GPU
difference is `1.3376e-11 Eh`; largest scaled same-gauge induction-cell
difference is `1.2113e-11 Eh`. Strict repeat and ownership/cleanup gates pass.
This is **small HF correctness**, not GPU KS response, peptide admission,
sanitizer qualification, or a speedup.

Runtime config: `runs/sealed-cpu-02/runtime-config.json`,
SHA256 `00c471d835ab97bdc820268178abe584f8bef7fde0962116b660c9745eee790d`.
Frozen practical jun-cc-pVDZ manifest: `runs/fsapt-jun-inputs-01/inputs.json`,
SHA256 `988d3b5c6b80b611c6fecc5b6292d5fde51d8f1be89b0a1bb7a017561f4e337a`.

`cachy_followup.py` reuses this exact gated installation for (a) water
memcheck/initcheck with fresh-repeat parity or (b) peptide CPU/GPU/same-gauge
oracle/repeat parity. It requires the matching small release receipt, a
nonblocking common GPU lease and <=4 CPU / 12 GiB host / no-swap scope.
Workers are capped at 20 minutes, the whole follow-up at 50 minutes.
The peptide budget follows the existing 20 GiB device / 12 GiB declared-native
admission policy and checks free VRAM plus a desktop margin before launch;
those limits are not measurements of peak consumption. No nanotube/protein
run or H200 speedup is admitted by this launcher.

### Sanitizer compatibility blocker

`runs/sanitizers-b025694939-01` stopped before the first instrumented CUDA API
call. Compute-sanitizer prepends `/opt/cuda/compute-sanitizer` to
`LD_LIBRARY_PATH`; the authenticated bootstrap correctly rejects that extra
loader directory. A no-CUDA Python environment probe reproduced this exact
mutation; `LD_PRELOAD` remained unset. This is **not** a reported device-memory
error and **not** a sanitizer pass.

Do not remove the loader check or silently strip the injected path to make a
test green. Whole-workflow sanitizer support needs a separately audited,
explicitly hash-pinned diagnostic loader policy (or a clearly scoped standalone
kernel gate), with the production policy unchanged.
The automatic sanitizer→peptide chain stopped on this failure. A separate
peptide correctness run was then launched in `runs/peptide-b025694939-01`;
its result is independent of sanitizer qualification. Phoenix release remains
blocked on the outstanding correctness/memory gates.

### Practical peptide result and next discriminating test

`runs/peptide-b025694939-01` completed all four workers. Matched CPU/GPU total
energy difference was `5.0449e-10 Eh`; maximum signed aggregate difference
was `4.9029e-10 Eh`, and the independent same-gauge oracle passed.
Nevertheless the overall result is **FAILED**: the strict fresh GPU repeat
requires localized orbitals to match modulo signs/permutations at `1e-9`.
Monomer A instead shows continuous rotations up to `3.1422e-8`.
No continuous energy-matrix rotation or tolerance relaxation was applied.

Saved-input analysis found monomer A's AO density changed by `3.9407e-9`,
occupied energies by `4.3171e-9`, and metric-weighted occupied-subspace
residual by `7.4228e-9`. Monomer B's density changed only `7.6512e-12` and
IBO rotations by `3.2545e-12`. Whole-energy repeat difference was
`-8.5234e-11 Eh`. This supports upstream SCF input drift as the first
hypothesis, not proof of a localization-kernel defect.

The next controlled experiment uses **matched E/D SCF convergence 12 instead
of 10**, with the same installed science, basis/geometry, IBO policy and
unchanged `1e-9` repeat comparison. `fragment_gate.py --scf-convergence 12`
records those explicit scientific options. It is an accuracy diagnostic,
not a production default change or a passed result.

The `E12/D12` diagnostic (`runs/peptide-scf12-01`) did **not** establish
repeatability: CPU completed, but GPU monomer A SCF exhausted 100 iterations
before fragment work. Late SCF residuals are about `2e-14`, while energy
changes fluctuate around `1e-11`–`1e-10 Eh`. Raising MAXITER or pretending
that SCF converged is not the remedy. This does not refute the original
density-drift hypothesis: the next isolated test retains `E10` and tightens
only `D12`, identically in CPU and GPU arms. Comparison tolerances and
localization policy stay fixed. The helper supports this explicit diagnostic
through `--scf-density-convergence 12`; production defaults are unchanged.

### E10/D12 peptide qualification passed

`runs/peptide-e10-d12-01/result.json` reports **PASS_PEPTIDE_CACHY_ONLY**.
SHA256: `014c937a2f403918fc50998458115efa8e0c36a20a67930c4734e7796c1336bd`.
Installed science remains `b02569493979602e418c05911430eaf1f406e47a`;
outer helper is `d4fff5a8ad`. The newly authenticated helper's small water gate
also passed (`runs/hf-fragment-gate-04`).

All four practical workers completed: CPU, GPU, independent CPU same-gauge
oracle, fresh GPU repeat. Exact suite geometry and spherical jun-cc-pVDZ
gave 250 AO functions, with the original JKFIT/RIFIT separation.

| Check | Observed |
|---|---:|
| GPU minus CPU total interaction energy | `1.9294e-10 Eh` |
| Maximum signed aggregate CPU/GPU difference | `4.5851e-10 Eh` |
| Maximum same-gauge energy-matrix difference | `1.1268e-9 Eh` |
| Maximum strict repeat-field difference | `3.5949e-10` |
| Repeat localized AO coefficients, A / B | `1.7465e-11` / `2.6954e-11` |

The existing oracle tolerances and `1e-9` repeat comparison were unchanged.
Only matched SCF density convergence tightened from D10 to D12; E10 was
retained to avoid the observed energy-noise floor. This supports upstream
density convergence as the practical cause of this case's repeat failure;
it does not establish a universal remedy for nanotube or other geometries.

Both GPU runs reported `2,780,604,928` bytes of **tracked session peak**
allocation, excluding untracked native/runtime/desktop memory. Process
maximum RSS was 1,308,828 and 1,325,568 KiB. These are not complete peak-VRAM
measurements or larger-system memory admission.

The sanitizer loader blocker remains. Before Phoenix: complete an audited
sanitizer gate and memory accounting, then use a separate sm_90 build and
architecture parity gate. Carry E10/D12 explicitly and identically in both
arms of any later matched peptide comparison; do not relabel old E10/D10
measurements or quote RTX3090 speedups.
