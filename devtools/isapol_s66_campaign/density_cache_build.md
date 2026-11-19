# Isolated density-cache build

User-approved focused performance experiment; no production migration.

- Base scientific source: fb11b78d1f44658d3a9d62365b77f3d217f53129.
- Change: when the original full ISA cache cannot fit, reuse only immutable
  per-site density samples, within the unchanged 192 MiB policy ceiling.
- Grids, physical inputs, arithmetic order, convergence, resource profiles,
  and original production runtime/records remain unchanged.
- Account/route: gts-cs207-chemx / cpu-small / embers.
- Allocation: one node, 16 CPUs, 96 GiB, 4 hours, no requeue.
- Build parallelism: 12 compiler processes.
- Inputs: this pinned Git commit and existing production Python dependencies;
  native dependencies from p4cuest_sapt. No shared dependency installation.
- Output: /storage/project/r-cs207-0/awallace43/runs/ccasp-native-s66-isa-density-cache001.
- Success: native build plus exact trajectory/cache admission/thread parity
  tests pass, with a TERM-safe completion marker and successful SLURM steps.
- Submission exports CACHE_SOURCE_COMMIT and captures job ID beside outputs.
- A later, separate Embers allocation will time the unchanged monomer-0027
  scientific input under the new implementation identity and compare results.
  This build does not submit or reset QCArchive records.
- The resulting core binary necessarily has a new implementation hash.
  Any eventual production cutover must preserve that truthful identity.
