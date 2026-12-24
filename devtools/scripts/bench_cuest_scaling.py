"""Strong scaling for Psi4 SCF. Run from a new directory after setting up --psiapi.

python bench_cuest_scaling.py --check-gpus 2                   # allocation preflight
python bench_cuest_scaling.py --gpus 0 --waters 8                 # CPU only
python bench_cuest_scaling.py --gpus 1 2 --waters 8 24         # within one allocation
python bench_cuest_scaling.py --c60 --gpus 1 2 --cpus 8 --calls 62 # 64 calls with warmups
python bench_cuest_scaling.py --report                          # regenerate from samples

Use a fresh Python process and fixed physical cores per configuration. The GPU
runs require distinct CUDA PCI addresses. Never count simulated slots as GPUs.
"""
import argparse
import csv
import ctypes
import itertools
import json
import math
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time


def physical_cores():
    cores = {}
    for cpu in sorted(os.sched_getaffinity(0)):
        topology = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
        key = (topology / "thread_siblings_list").read_text().strip()
        cores.setdefault(key, cpu)
    return list(cores.values())


def water_box(count):
    # 2 x 2 x L array, identical geometry and AO ordering in every process.
    lines = ["0 1", "symmetry c1", "no_com", "no_reorient", "units angstrom"]
    for i in range(count):
        x, y, z = 3.2 * (i % 2), 3.2 * ((i // 2) % 2), 3.2 * (i // 4)
        lines.extend([f"O {x} {y} {z}", f"H {x} {y + .78} {z + .6}", f"H {x} {y - .78} {z + .6}"])
    return "\n".join(lines)


def fullerene():
    """Truncate the twelve vertices of an icosahedron, using two C-C bond lengths in angstrom."""
    phi = (1.0 + math.sqrt(5.0)) / 2.0
    vertices = []
    for sign in (-1, 1):
        for other in (-1, 1):
            v = (0.0, sign, other * phi)
            vertices.extend(v[i:] + v[:i] for i in range(3))
    # Each directed edge contributes a carbon. The cut forms pentagons
    # with 1.45 A edges and leaves 1.40 A between adjacent hexagons.
    lines = ["0 1", "symmetry c1", "no_com", "no_reorient", "units angstrom"]
    for v in vertices:
        for w in vertices:
            if math.isclose(math.dist(v, w), 2.0):
                xyz = [(2.85 * a + 1.45 * b) / 2 for a, b in zip(v, w)]
                lines.append("C " + " ".join(f"{x:.14f}" for x in xyz))
    return "\n".join(lines)


def devices(count):
    if not count:
        return []
    runtime = ctypes.CDLL("libcudart.so.13")
    addresses = []
    for i in range(count):
        address = ctypes.create_string_buffer(32)
        if runtime.cudaDeviceGetPCIBusId(address, len(address), i):
            raise RuntimeError(f"CUDA device {i} is unavailable")
        addresses.append(address.value.decode())
    if len(set(addresses)) != count:
        raise RuntimeError(f"Expected {count} distinct PCI addresses, got {addresses}")
    return addresses


def check_gpus(expected):
    """Compare the CUDA runtime with cuEST before running parity or timing."""
    env = ("SLURM_JOB_GPUS", "SLURM_STEP_GPUS", "CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER")
    print(json.dumps(dict(host=platform.node(), cores=physical_cores(),
                          **{k: os.getenv(k) for k in env})), flush=True)
    runtime = ctypes.CDLL("libcudart.so.13")
    count = ctypes.c_int()
    status = runtime.cudaGetDeviceCount(ctypes.byref(count))
    if status:
        runtime.cudaGetErrorString.restype = ctypes.c_char_p
        raise RuntimeError(f"cudaGetDeviceCount failed ({status}): {runtime.cudaGetErrorString(status).decode()}")
    print(f"CUDA visible GPUs = {count.value}, expected = {expected}", flush=True)
    print(f"CUDA PCI addresses = {devices(count.value)}", flush=True)
    if count.value != expected:
        raise RuntimeError(f"CUDA enumerated {count.value} GPUs for a {expected}-GPU allocation")

    import psi4

    print(f"Psi4 core = {psi4.core.__file__}", flush=True)
    if not psi4.addons("cuest"):
        raise RuntimeError("Psi4 lacks cuEST support")
    print(f"Initial CUEST_NUM_GPUS = {psi4.core.get_global_option('CUEST_NUM_GPUS')}", flush=True)
    psi4.set_options(dict(use_cuest=True, cuest_num_gpus=0))
    active = psi4.core.cuest_device_count()
    print(f"cuEST active GPUs with automatic selection = {active}", flush=True)
    if active != expected:
        raise RuntimeError(f"CUDA enumerated {count.value} GPUs but cuEST activated {active}")


def measure(args):
    waters, gpus, cpus = args.worker
    mask = physical_cores()[:cpus]
    if len(mask) < cpus:
        raise RuntimeError(f"Only {len(mask)} physical cores available")
    os.sched_setaffinity(0, mask)
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = str(cpus)
    os.environ.update(OMP_DYNAMIC="FALSE", MKL_DYNAMIC="FALSE")
    import numpy as np
    import psi4

    core = psi4.core
    system = "C60" if args.c60 else f"w{waters}"
    if args.basis != "cc-pvdz":
        system += "-" + args.basis
    tag = f"{system}-g{gpus}-c{cpus}"
    core.set_output_file(tag + ".out", False)
    psi4.set_memory("6 GB")
    psi4.set_num_threads(cpus)
    if core.get_num_threads() != cpus:
        raise RuntimeError("Unexpected Psi4 thread count")
    mol = psi4.geometry(fullerene() if args.c60 else water_box(waters))
    # Energies on one device are reproducible to only about 1e-8 Eh for C60. A tighter
    # energy threshold makes the iteration count depend on noise after the density converged.
    psi4.set_options(dict(basis=args.basis, df_basis_scf=args.basis + "-jkfit", scf_type="df",
                          use_cuest=bool(gpus), cuest_num_gpus=gpus, cuest_mixed_precision=False,
                          e_convergence=1.e-8, d_convergence=1.e-9, save_jk=True, guess="sad", bench=1,
                          dft_radial_points=50, dft_spherical_points=194))
    if gpus:
        psi4.set_options({"cuest_df_partition": args.partition, "cuest_diis": args.gpu_diis})
    if gpus and (not psi4.addons("cuest") or core.cuest_device_count() != gpus):
        raise RuntimeError("The requested device count was not activated")
    meta = dict(system=system, basis=args.basis, waters=None if args.c60 else waters, gpus=gpus, cpus=cpus, affinity=mask, pci=devices(gpus),
                host=platform.node(), job=os.getenv("SLURM_JOB_ID"), core=core.__file__,
                psi4=psi4.__version__, pin=os.getenv("MG_PIN"))
    print(json.dumps(meta), flush=True)

    def dispatch(expected):
        if gpus:
            used = core._cuest_take_parallel_slots()
            if used != (expected if expected > 1 else 0):
                raise RuntimeError(f"Expected {expected} devices, parallel dispatch recorded {used}")

    partitions = {}

    def df_blocks(jk, naux):
        counts = core._cuest_df_block_sizes(jk) if gpus else []
        partition = core._cuest_df_partition(jk) if gpus else ""
        if (partition != "") != (gpus > 1):
            raise RuntimeError(f"Unexpected DF partition '{partition}' on {gpus} GPUs")
        partitions[jk.name()] = partition
        if partition == "AUXILIARY" and (len(counts) != gpus or sum(counts) != naux or max(counts) - min(counts) > 1):
            raise RuntimeError(f"Missing or imbalanced DF blocks for {naux} rows on {gpus} GPUs: {counts}")
        return counts

    def save(label, samples, **extra):
        row = dict(meta, operation=label, seconds=samples, **extra)
        if "df_rows" in extra:
            row["df_partition"] = partitions.get("cuESTJK", "")
        with open("samples.jsonl", "a") as out:
            print(json.dumps(row, allow_nan=False), file=out)
        print(label, statistics.median(samples), flush=True)

    def stage(label, compute, output, expected, **extra):
        samples = []
        for i in range(args.calls + 2):
            start = time.perf_counter()
            compute()
            elapsed = time.perf_counter() - start
            dispatch(expected)
            if i == 0:
                extra["first_s"] = elapsed
            elif i == 1:
                extra["second_s"] = elapsed
            if i >= 2:
                samples.append(elapsed)
        path = Path(f"reference-{system}-{label}.npy")
        value = np.asarray(output())
        if not np.isfinite(value).all() or np.max(abs(value)) == 0:
            raise ValueError(f"Bad output for {label}")
        if not path.exists():
            np.save(path, value)
        error = float(np.max(np.abs(value - np.load(path))))
        if error > 1.e-10:
            raise ValueError(f"{label} max absolute error {error}")
        save(label, samples, max_abs=error, workers=expected, nbf=nbf, nocc=coeff.shape[1], **extra)

    for method in ("hf", "b3lyp"):
        samples, iterations, energies = [], [], []
        for i in range(args.repeats + 1):
            core.clean()
            core.clean_variables()
            start = time.perf_counter()
            energy, wfn = psi4.energy(method, molecule=mol, return_wfn=True)
            elapsed = time.perf_counter() - start
            dispatch(gpus)
            if (wfn.jk().name() == "cuESTJK") != bool(gpus):
                raise RuntimeError(f"Incorrect backend {wfn.jk().name()}")
            if i:
                samples.append(elapsed)
                iterations.append(int(wfn.variable("SCF ITERATIONS")))
                energies.append(energy)
            if i == args.repeats and method == "b3lyp":
                basis = wfn.basisset()
                coeff_path = Path(f"occupied-{system}.npy")
                if not coeff_path.exists():
                    np.save(coeff_path, wfn.Ca_subset("AO", "OCC").np)
                coeff = np.load(coeff_path)
            if gpus and bool(wfn.cuest_diis_stats().get("extrapolations")) != args.gpu_diis:
                raise RuntimeError("DIIS ran on the wrong device")
            nbf = wfn.basisset().nbf()
            backend = wfn.jk().name()
            sizes = df_blocks(wfn.jk(), wfn.get_basisset("DF_BASIS_SCF").nbf()) if gpus else []
            del wfn
        save(method, samples, energies=energies, iterations=iterations, nbf=nbf, backend=backend, df_rows=sizes,
             gpu_diis=bool(gpus and args.gpu_diis))

    # Timed calls start with the same occupied orbitals from the baseline.
    # Each returns host matrices, so its elapsed time includes the device work.
    core.clean()
    occ = core.Matrix.from_array(coeff)
    density = core.Matrix.from_array(coeff @ coeff.T)
    func, _ = psi4.driver.dft.build_superfunctional("b3lyp", True)
    v = core.VBase.build(basis, func, "RV")
    start = time.perf_counter()
    v.initialize()
    xc_setup = time.perf_counter() - start
    out = [core.Matrix(nbf, nbf)]

    def xc():
        v.set_D([density])
        if gpus:
            v.set_Cocc([occ])
        v.compute_V(out)

    try:
        stage("XC", xc, lambda: out[0].np, gpus, setup_s=xc_setup)
    finally:
        v.finalize()
    aux = core.BasisSet.build(mol, "DF_BASIS_SCF", "", "JKFIT", args.basis)
    routes = [("DF-JK", "DF", "DF")]
    if gpus and args.grid:
        routes.extend([("DirectJ-rawK", "DIRECTJ+GRIDK", "GRID_RAW"),
                       ("DirectJ-fitK", "DIRECTJ+GRIDK", "GRID_FIT")])
    for label, route, mode in routes:
        psi4.set_options({"scf_type": route, "cuest_k_build": mode})
        start = time.perf_counter()
        jk = core.JK.build_JK(basis, aux, False, core.get_memory() // 8)
        jk.set_memory(core.get_memory() // 8)
        if gpus and jk.name() != ("cuESTJK" if route == "DF" else route):
            raise RuntimeError(jk.name())
        jk.set_do_J(True)
        jk.set_do_K(True)
        jk.initialize()
        setup = time.perf_counter() - start
        try:
            jk.C_left_add(occ)
            expected = min(2, gpus) if mode == "GRID_FIT" else gpus
            sizes = df_blocks(jk, aux.nbf()) if route == "DF" else []
            stage(label, jk.compute, lambda: [jk.J()[0].np, jk.K()[0].np], expected, df_rows=sizes, setup_s=setup)
        finally:
            jk.finalize()
    core.clean()


def cumulative(row):
    calls = [row["first_s"], row["second_s"], *row["seconds"]]
    return list(itertools.accumulate(calls, initial=row["setup_s"]))[1:]


def report():
    rows = {}
    for line in Path("samples.jsonl").read_text().splitlines():
        r = json.loads(line)
        key = (r.get("system", f"w{r['waters']}"), r["operation"], r["gpus"], r["cpus"])
        if key in rows:
            raise ValueError(f"Duplicate configuration {key}")
        rows[key] = r
    if len({(r["host"], r["job"], r["core"], r["pin"]) for r in rows.values()}) != 1:
        raise ValueError("Cannot combine different nodes, allocations or builds")

    # GPU and CPU masks must be nested so the reference uses the same hardware.
    pci = max((r["pci"] for r in rows.values()), key=len)
    cores = max((r["affinity"] for r in rows.values()), key=len)
    for key, r in rows.items():
        if len(set(r["pci"])) != r["gpus"] or r["pci"] != pci[:r["gpus"]]:
            raise ValueError(f"Inconsistent GPU selection for {key}")
        if len(set(r["affinity"])) != r["cpus"] or r["affinity"] != cores[:r["cpus"]]:
            raise ValueError(f"Inconsistent CPU affinity for {key}")

    def median(r):
        return statistics.median(r["seconds"])

    def speedup(reference, r):
        # SCF times are comparable only for equal numbers of iterations.
        counts = set(reference.get("iterations", []) + r.get("iterations", []))
        return median(reference) / median(r) if len(counts) < 2 else ""

    def percent(value, factor):
        return 100 * value * factor if value != "" else ""

    data = []
    for (system, op, g, c), row in sorted(rows.items()):
        elapsed = median(row)
        prefix = (system, op)
        # A core per worker is required. Use the smallest tested CPU allocation
        # for this GPU count as the CPU scaling reference.
        base_c = min(k[3] for k in rows if k[:3] == (*prefix, g))
        base_g = int(g > 0)
        base = rows[(*prefix, base_g, c)]
        ref = rows[(*prefix, base_g, min(k[3] for k in rows if k[:2] == prefix))]
        energy_error = ""
        if "energies" in row:
            e0 = statistics.median(ref["energies"])
            energy_error = max(abs(e - e0) for e in row["energies"])
            if energy_error > 1.e-8:
                raise ValueError(f"SCF energy disagreement for {prefix}: {energy_error} Eh")
        cpu_speedup = speedup(rows[(*prefix, g, base_c)], row)
        gpu_speedup = speedup(base, row) if g else ""
        paired = rows.get((*prefix, 1, c // g)) if g and c % g == 0 else None
        paired_speedup = speedup(paired, row) if paired else ""
        inclusive = {}
        if "second_s" in row:
            # Compare equal amounts of work, including both warmups. Record
            # the first call after which the lead held through the end.
            one, many = cumulative(base), cumulative(row)
            if len(one) != len(many):
                raise ValueError("Different build counts")
            last_loss = max((i for i, (a, b) in enumerate(zip(one, many), 1) if b >= a), default=0)
            lead = last_loss + 1 if last_loss < len(one) else None
            inclusive = dict(setup_s=row["setup_s"], first_s=row["first_s"], calls=len(many),
                             inclusive_s=many[-1], inclusive_speedup=one[-1] / many[-1],
                             inclusive_eff_pct=100 * one[-1] / many[-1] / g if g else "",
                             sustained_lead_from=lead if g > 1 and lead else "")
        label = "C60" if row["waters"] is None else f"{row['waters']} water" + ("s" if row["waters"] != 1 else "")
        if row.get("basis", "cc-pvdz") != "cc-pvdz":
            label += " " + row["basis"]
        data.append(dict(system=label, waters=row["waters"], operation=op, gpus=g, cores=c, workers=row.get("workers", ""),
                         samples=len(row["seconds"]), median_s=elapsed,
                         mad_s=statistics.median(abs(t - elapsed) for t in row["seconds"]),
                         iterations="/".join(map(str, row.get("iterations", []))),
                         energy_error_eh=energy_error, matrix_error=row.get("max_abs", ""),
                         gpu_speedup=gpu_speedup, gpu_eff_pct=percent(gpu_speedup, 1 / max(g, 1)),
                         cpu_baseline=base_c, cpu_speedup=cpu_speedup, cpu_eff_pct=percent(cpu_speedup, base_c / c),
                         paired_speedup=paired_speedup,
                         paired_eff_pct=percent(paired_speedup, 1 / max(g, 1)), **inclusive))
    with open("scaling.csv", "w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(dict.fromkeys(k for d in data for k in d)))
        writer.writeheader()
        writer.writerows(data)

    def fmt(value):
        return "—" if value == "" else f"{value:.2f}"

    with open("scaling.md", "w") as out:
        print("# Strong scaling of SCF and fixed-density calls\n", file=out)
        print(f"Host {ref['host']}, job {ref['job'] or 'local'}, build {ref['pin'] or ref['psi4']}.\n", file=out)
        print("All times are medians in seconds. GPU scaling holds CPU cores fixed. CPU scaling holds GPUs fixed. "
              "Paired scaling increases GPUs and cores in the same proportion from one GPU. "
              "Efficiencies use the allocated resource ratio, including idle devices. "
              "SCF speedups are left blank when iteration counts differ. "
              "The CSV includes median absolute deviations and parity checks.\n", file=out)
        print("| System | Operation | GPUs | Cores | Time | Iterations | GPU × | GPU % | CPU base | CPU × | CPU % | Paired × | Paired % |",
              file=out)
        print("|---:|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|", file=out)
        for d in data:
            print(f"| {d['system']} | {d['operation']} | {d['gpus']} | {d['cores']} | {d['median_s']:.5f} | "
                  f"{d['iterations']} | {fmt(d['gpu_speedup'])} | {fmt(d['gpu_eff_pct'])} | "
                  f"{d['cpu_baseline']} | {fmt(d['cpu_speedup'])} | {fmt(d['cpu_eff_pct'])} | "
                  f"{fmt(d['paired_speedup'])} | {fmt(d['paired_eff_pct'])} |", file=out)

        if any("inclusive_s" in d for d in data):
            print("\n## Fixed-density throughput including setup and both warmups\n", file=out)
            print("The lead column gives the first call from which cumulative time stayed below the one-GPU "
                  "time through the final call. The SCF times above include independent setup and convergence.\n",
                  file=out)
            print("| System | Operation | GPUs | Cores | Setup (s) | Calls | Total (s) | Speedup | Efficiency | Lead from |",
                  file=out)
            print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|", file=out)
            for d in data:
                if "inclusive_s" not in d:
                    continue
                print(f"| {d['system']} | {d['operation']} | {d['gpus']} | {d['cores']} | {d['setup_s']:.4f} | "
                      f"{d['calls']} | {d['inclusive_s']:.4f} | {d['inclusive_speedup']:.3f} | "
                      f"{fmt(d['inclusive_eff_pct'])} | {d['sustained_lead_from'] or '—'} |", file=out)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    system = parser.add_mutually_exclusive_group()
    system.add_argument("--waters", nargs="+", type=int, default=[8])
    system.add_argument("--c60", action="store_true", help="Compact C60 cage in place of the water array")
    parser.add_argument("--basis", default="cc-pvdz", help="Orbital basis with a matching -jkfit set")
    parser.add_argument("--gpu-diis", action="store_true", help="Keep the SCF DIIS history on the first GPU")
    parser.add_argument("--partition", default="auto", choices=["auto", "auxiliary", "occupied"],
                        help="CUEST_DF_PARTITION for runs on several GPUs")
    parser.add_argument("--gpus", nargs="+", type=int, default=[1, 2])
    parser.add_argument("--cpus", nargs="+", type=int, default=[1, 2, 4, 8])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--calls", type=int, default=7)
    parser.add_argument("--grid", action="store_true", help="Include raw and fitted Direct-J/Grid-K")
    parser.add_argument("--worker", nargs=3, type=int, help=argparse.SUPPRESS)
    parser.add_argument("--check-gpus", type=int, metavar="N", help="Require exactly N visible CUDA and cuEST devices, then exit")
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()
    if args.report:
        report()
        return
    if "PSI4_CUEST_SIMULATE_GPUS" in os.environ:
        parser.error("Unset PSI4_CUEST_SIMULATE_GPUS for physical scaling")
    if args.check_gpus is not None:
        if args.check_gpus < 1:
            parser.error("Expected GPU count must be positive")
        check_gpus(args.check_gpus)
        return
    if args.worker:
        measure(args)
        return
    if min(args.waters + args.cpus + [args.repeats, args.calls]) < 1:
        parser.error("Counts must be positive")
    if args.gpus != [0] and (min(args.gpus) != 1 or min(args.waters) * 3 < max(args.gpus)):
        parser.error("Use 0 for CPU only or include a one-GPU baseline and at least one atom per GPU")
    if max(args.gpus) > max(args.cpus):
        parser.error("Include enough physical cores for the largest requested GPU count")
    if any(list(Path(".").glob(p)) for p in ("samples.jsonl", "occupied-*.npy", "reference-*.npy")):
        parser.error("Run in a fresh directory")
    for waters in sorted(set(args.waters)):
        for gpus in sorted(set(args.gpus)):
            for cpus in sorted(set(args.cpus)):
                if cpus < gpus:
                    continue
                subprocess.run([sys.executable, __file__, *sys.argv[1:], "--worker", str(waters),
                                str(gpus), str(cpus)], check=True)
                report()


if __name__ == "__main__":
    main()
