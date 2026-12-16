"""One frozen dimer per process. Inputs are private, outside this tree."""
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time

import numpy as np
import psi4
import qcengine
import qcelemental
import dftd4
from qcengine.programs.empirical_dispersion_resources import dashcoeff

WATER = """0 1
O -0.702196054 -0.056060256 0.009942262
H -1.022193224 0.846775782 -0.011488714
H 0.257521062 0.042121496 -0.005218999
--
0 1
O 2.268880784 0.026340101 -0.000508029
H 2.645502399 -0.412039965 0.766632411
H 2.641145101 -0.449872874 -0.744894473
units angstrom
symmetry c1
no_reorient
no_com
"""


def prepare(src, scheme):
    if scheme == "water":
        text = WATER
        groups = {"A": {"w1": [1, 2, 3]}, "B": {"w2": [4, 5, 6]}}
    else:
        text = (src / "dimer.geometry").read_text()
        groups = json.loads((src / "groups.json").read_text())
    targets = {i for name, ids in groups["B"].items()
               if name.split()[1:2] in (["ASP"], ["GLU"]) for i in ids}
    if scheme == "mixed":
        spec = json.loads((src / "basis.json").read_text())
        ligand = set(spec["ligand_aug"])
        assert ligand <= {i for ids in groups["A"].values() for i in ids}
        assert len(ligand) == max(0, -int(text.split()[0])) * 3
        targets |= ligand
        if groups["B"] == {"water-B": [4, 5, 6]}:
            targets.update([4, 5, 6])
        assert sorted(targets) == spec["all_aug"]
    elements = set()
    lines = text.splitlines()
    coords = []
    for i, line in enumerate(lines):
        fields = line.split()
        if len(fields) == 4:
            coords.append(list(map(float, fields[1:])))
            if scheme == "mixed" and len(coords) in targets:
                elements.add(fields[0])
                lines[i] = line.replace(fields[0], fields[0] + "_AN", 1)
    if scheme == "mixed":
        assert elements and max(targets) <= len(coords)
    bases = {}
    for key, suffix in (("BASIS", ""), ("DF_BASIS_SCF", "-jkfit"),
                        ("DF_BASIS_MP2", "-ri"), ("DF_BASIS_SAPT", "-ri")):
        if elements:
            block = ["assign cc-pvdz" + suffix]
            block += [f"assign {el}_AN aug-cc-pvdz{suffix}" for el in sorted(elements)]
            psi4.basis_helper("\n".join(block), name="anion-aug" + suffix, key=key)
            bases[key.lower()] = psi4.core.get_global_option(key)
        else:
            bases[key.lower()] = ("cc-pvdz" if scheme == "plain" else "aug-cc-pvdz") + suffix
    mol = psi4.geometry("\n".join(lines) + "\n")
    mol.update_geometry()
    np.testing.assert_allclose(mol.geometry().np * psi4.constants.bohr2angstroms, coords, rtol=0, atol=1e-7)
    nbf = psi4.core.BasisSet.build(mol, "ORBITAL", bases["basis"]).nbf()
    print(scheme, nbf, bases, flush=True)
    if scheme == "mixed":
        assert nbf == spec["nbf"], (nbf, spec)
    return mol, bases, groups, nbf


def check_cached():
    key = "CUEST_DF_INTEGRAL_DIRECT"
    # An unchanged default false is not sufficient: it permits automatic direct selection.
    assert psi4.core.has_global_option_changed(key) and not psi4.core.get_global_option(key)
    assert psi4.core.has_option_changed("SCF", key) and not psi4.core.get_option("SCF", key)
    for key in ("CUEST_J_BUILD", "CUEST_K_BUILD"):
        assert psi4.core.get_option("SCF", key) == "DF"
    assert psi4.core.get_option("FISAPT", "FISAPT_FSAPT_INTEGRAL_ALGORITHM") == "CUEST_DFMO"


def main():
    if not __debug__:
        raise RuntimeError("validation requires assertions enabled")
    base, dest, case, method = sys.argv[1:]
    src = Path(base)
    frame, env, backend = src.name, "mm", "gpu"
    out = Path(dest)
    out.mkdir()
    assert Path(psi4.core.__file__).resolve().is_relative_to(Path(os.environ["STAGE"]).resolve())
    assert psi4.core.built_with_cuda()
    print(psi4.core.__file__, sys.argv[3:], flush=True)
    psi4.core.set_output_file(str(out / "psi4.out"), False)
    psi4.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))
    assert method in ("hf", "pbe0")
    fit_name = "sapt0-d4(i)" if method == "hf" else "sapt(pbe0)(i)"
    fit = dashcoeff["d4bjeeqtwo"]["definitions"][fit_name]["params"]
    expected = [1.,.5606,.6553,1.0645,0.] if method == "hf" else [1.,.9029,.8067,0.,0.]
    assert [fit[k] for k in ("s6","s8","a1","a2","s9")] == expected, fit
    psi4.set_memory("8 GiB" if case == "water" else "55 GB")
    assert case in ("water", "mixed", "screen")
    mol, bases, groups, nbf = prepare(src, "water" if case == "water" else "mixed")
    opts = dict(**bases, scf_type="df", freeze_core=True, guess="sad", maxiter=500,
                orbital_optimizer_package="internal", use_cuest=True,
                cuest_mixed_precision=True, cuest_df_integral_direct=False,
                cuest_j_build="DF", cuest_k_build="DF", fisapt_link_assignment="C",
                fisapt_fsapt_integral_algorithm="CUEST_DFMO",
                fisapt_fsapt_filepath="none", fisapt_fsapt_ind_response=False, fisapt_fsapt_ind_scale=True)
    driver = "sapt(dft)-d4(i)"
    opts.update(sapt_dft_functional=method.upper(), sapt_dft_do_dhf=True,
                sapt_dft_grac_compute="NONE" if method == "hf" else "ITERATIVE",
                sapt_dft_induction_type="CPKS", sapt_dft_do_fsapt="FISAPT", sapt_dft_use_einsums=False)
    psi4.set_options(opts)
    psi4.core.set_local_option("SCF", "CUEST_DF_INTEGRAL_DIRECT", False)
    check_cached()
    orbital = psi4.core.BasisSet.build(mol, "ORBITAL", bases["basis"])
    aux = psi4.core.BasisSet.build(mol, "DF_BASIS_SCF", bases["df_basis_scf"], "JKFIT", bases["basis"])
    plan = psi4.core.cuest_estimate_df_plan_memory(orbital, aux, False)
    required = plan["persistent_device_bytes"] + plan["temporary_device_bytes"]
    print("Cached DF plan:", plan, flush=True)
    kwargs = {}
    if env == "mm":
        field = ({"B": [[0.12, 9., 2., 1.], [-0.12, 10., -2., 1.]]} if case == "water"
                 else json.loads((src / "field.json").read_text()))
        assert list(field) == ["B"] and field["B"]
        kwargs["external_potentials"] = field
    else:
        assert env == "iso"
    meta = dict(case=case, frame=frame, method=method, environment=env, backend=backend,
                binary_pin=os.environ["BINARY_PIN"], driver_pin=os.environ["DRIVER_PIN"],
                versions={m.__name__:str(m.__version__) for m in (psi4,qcengine,qcelemental,dftd4)},
                fit=fit, df_plan=plan, naux=aux.nbf(),
                job=os.environ["SLURM_JOB_ID"], nbf=nbf, driver=driver, options=opts,
                inputs={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in src.glob("*")})

    def save(name, payload):
        (out / (name + ".json")).write_text(json.dumps(payload, allow_nan=False, indent=2) + "\n")

    save("settings", meta)
    if case == "screen":
        results = {"default": plan}
        for key in ("INTS_TOLERANCE", "SCREENING", "CUEST_MIXED_PRECISION"):
            print("Option", key, psi4.core.get_global_option(key), psi4.core.get_option("SCF", key))
        for threshold in (0., 1.e-14, 1.e-12):
            results[str(threshold)] = psi4.core.cuest_estimate_df_plan_memory(orbital, aux, False, threshold)
        psi4.core.set_global_option("INTS_TOLERANCE", 1.e-12)
        psi4.core.set_local_option("SCF", "INTS_TOLERANCE", 1.e-12)
        results["pinned"] = psi4.core.cuest_estimate_df_plan_memory(orbital, aux, False)
        for key, val in results.items():
            print("Workspace", key, *(round(val[k+"_device_bytes"]/2**30, 3) for k in ("persistent","temporary")))
        save("queries", results)
        return
    raise RuntimeError("Workspace diagnostic must not run energies")
    if plan["free_device_bytes"] <= required + 5 * 2**30:
        raise MemoryError("Insufficient cached DF workspace plus 5 GiB reserve; no fallback")
    check_cached()
    start = time.monotonic()
    energy, wfn = psi4.energy(driver, molecule=mol, return_wfn=True, **kwargs)
    psi4.core.flush_outfile()
    terms = {key: float(wfn.variable(f"SAPT {key} ENERGY")) for key in ("ELST", "EXCH", "IND", "DISP")}
    meta.update(seconds=time.monotonic() - start, hartree=float(energy), components=terms)
    save("scalar", meta)
    log = (out/"psi4.out").read_text()
    check_cached()
    assert not re.search(r"integral[-_ ]direct|grid-k|direct-j", log, re.I)
    for token in ("cuESTJK: GPU-Accelerated J/K", "F-SAPT exchange: tiled cuEST DFMO",
                  fit_name.upper(), "F-SAPT reusing scalar cuEST DF integrals"):
        assert token in log, token
    if method == "pbe0":
        shifts = dict(re.findall(r"GRAC shift Monomer ([AB]):\s+([-+.\dEe]+)", log))
        assert set(shifts) == {"A", "B"}
        meta["grac"] = {k: float(v) for k, v in shifts.items()}
    if env == "mm":
        np.testing.assert_allclose(wfn.variable("FSAPT_EXTERN_POTENTIAL_B").np,
                                   np.asarray(field["B"])[:,1:], atol=1e-8, rtol=0)
        if case=="water" and method == "hf":
            # Independent native-FP64 CPU reference at this geometry and B field.
            reference = [-0.01154839008978, 0.00875036248836, -0.00284430307458, -0.00252263506775]
            np.testing.assert_allclose(list(terms.values()), reference, atol=1e-6, rtol=0)
    assert np.max(np.abs(wfn.variable("FSAPT_DISP_AB").np)) == 0
    disp = "EMPIRICAL_DISP"
    matrices = {k: np.asarray(wfn.variable("FSAPT_" + k))
                for k in ("ELST_AB", "EXCH_AB", "INDAB_AB", "INDBA_AB", disp, "QA", "QB")}
    np.savez(out / "fragments.npz", **matrices)
    kcal = psi4.constants.hartree2kcalmol
    sums = [matrices[k].sum() for k in ("ELST_AB", "EXCH_AB", "INDAB_AB", "INDBA_AB", disp)]
    errors = np.abs(np.array([sums[0], sums[1], sums[2]+sums[3], sums[4]]) - list(terms.values())) * kcal
    meta["closure_kcal"] = errors.tolist()
    partitions = {"groups": groups}
    for name, split in partitions.items():
        table = psi4.fsapt_analysis(source=wfn, fragments_a=split["A"], fragments_b=split["B"], print_output=False)
        save(name, table)
        assert ("Extern-B" in table["Frag2"]) == (env == "mm"), set(table["Frag2"])
        assert (table["Frag1"][-1], table["Frag2"][-1]) == ("All", "All")
        assert abs(table["Total"][-1] - sum(terms.values()) * kcal) < .01, table["Total"][-1]
    assert np.max(errors) < .01 and abs(sums[4]) > 1e-10, errors
    assert abs(sum(terms.values()) - energy) * kcal < .01
    print("validated", terms, errors, flush=True)
    save("result", meta)


if __name__ == "__main__":
    main()
