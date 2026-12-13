"""One frozen dimer per process. Inputs are private, outside this tree."""
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import psi4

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
        assert elements
    if scheme == "plain":
        assert not targets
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
    if scheme != "water":
        assert nbf == {"mixed": 2384, "aug": 2367, "plain": 1406}[scheme]
    return mol, bases, groups, nbf


def main():
    base, dest, case, frame, method, env, backend = sys.argv[1:]
    out = Path(dest)
    out.mkdir()
    assert Path(psi4.core.__file__).resolve().is_relative_to(Path(os.environ["STAGE"]).resolve())
    assert psi4.core.built_with_cuda()
    print(psi4.core.__file__, sys.argv[3:], flush=True)
    psi4.core.set_output_file(str(out / "psi4.out"), False)
    psi4.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))
    psi4.set_memory("8 GiB" if case == "water" else ("280 GiB" if method == "hf" else "55 GB"))
    paths = {"mixed": "3.46", "aug": "2.31", "plain": "2.31"}
    if case == "water" and backend == "cpu" and env == "iso":
        for scheme, radius in paths.items():
            prepare(Path(base) / radius / frame, scheme)
    src = Path(base) / paths.get(case, "") / frame
    mol, bases, groups, nbf = prepare(src, case)
    opts = dict(**bases, reference="rhf", scf_type="df", freeze_core=True, guess="sad", maxiter=500,
                orbital_optimizer_package="internal", use_cuest=backend == "gpu",
                cuest_mixed_precision=method == "pbe0", fisapt_fsapt_integral_algorithm="AUTO",
                fisapt_fsapt_filepath="none", fisapt_fsapt_ind_response=False)
    if method == "hf":
        driver = "fisapt0"
        opts.update(fisapt_do_fsapt=True, fisapt_do_fsapt_disp=True, fisapt_fdisp_algorithm="BLOCKED",
                    fisapt_fsapt_exch_scale=True, fisapt_fsapt_ind_scale=True, ssapt0_scale=False,
                    fisapt_link_assignment="C")
    else:
        assert method == "pbe0"
        driver = "sapt(dft)-d4(i)"
        opts.update(sapt_dft_functional="PBE0", sapt_dft_do_dhf=True, sapt_dft_grac_compute="ITERATIVE",
                    sapt_dft_induction_type="CPKS", sapt_dft_do_fsapt="FISAPT", sapt_dft_use_einsums=False)
    psi4.set_options(opts)
    kwargs = {}
    if env == "mm":
        field = ({"B": [[0.12, [9., 2., 1.]], [-0.12, [10., -2., 1.]]]} if case == "water"
                 else json.loads((src / "field.json").read_text()))
        assert list(field) == ["B"] and field["B"]
        kwargs["external_potentials"] = field
    else:
        assert env == "iso"
    meta = dict(case=case, frame=frame, method=method, environment=env, backend=backend,
                job=os.environ["SLURM_JOB_ID"], nbf=nbf, driver=driver, options=opts,
                inputs={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in src.glob("*")})

    def save(name, payload):
        (out / (name + ".json")).write_text(json.dumps(payload, allow_nan=False, indent=2) + "\n")

    save("settings", meta)
    start = time.monotonic()
    energy, wfn = psi4.energy(driver, molecule=mol, return_wfn=True, **kwargs)
    psi4.core.flush_outfile()
    terms = {key: float(wfn.variable(f"SAPT {key} ENERGY")) for key in ("ELST", "EXCH", "IND", "DISP")}
    meta.update(seconds=time.monotonic() - start, hartree=float(energy), components=terms)
    save("scalar", meta)
    disp = "DISP_AB" if method == "hf" else "EMPIRICAL_DISP"
    matrices = {k: np.asarray(wfn.variable("FSAPT_" + k))
                for k in ("ELST_AB", "EXCH_AB", "INDAB_AB", "INDBA_AB", disp, "QA", "QB")}
    np.savez(out / "fragments.npz", **matrices)
    kcal = psi4.constants.hartree2kcalmol
    sums = [matrices[k].sum() for k in ("ELST_AB", "EXCH_AB", "INDAB_AB", "INDBA_AB", disp)]
    errors = np.abs(np.array([sums[0], sums[1], sums[2]+sums[3], sums[4]]) - list(terms.values())) * kcal
    meta["closure_kcal"] = errors.tolist()
    partitions = {"groups": groups}
    if case != "water":
        partitions["subgroups"] = json.loads((src / "subgroups.json").read_text())
    for name, split in partitions.items():
        table = psi4.fsapt_analysis(source=wfn, fragments_a=split["A"], fragments_b=split["B"], print_output=False)
        save(name, table)
        assert ("Extern-B" in table["Frag2"]) == (env == "mm"), set(table["Frag2"])
        assert (table["Frag1"][-1], table["Frag2"][-1]) == ("All", "All")
        assert abs(table["Total"][-1] - sum(terms.values()) * kcal) < .01, table["Total"][-1]
    assert np.max(errors) < .01 and abs(sums[4]) > 1e-10, errors
    assert abs(sum(terms.values()) - energy) * kcal < .01
    if case == "water" and method == "hf" and backend == "gpu":
        ref = json.loads((out.parent / ("hf-" + env + "-cpu") / "result.json").read_text())
        np.testing.assert_allclose(list(terms.values()), list(ref["components"].values()), rtol=0, atol=1e-6)
    print("validated", terms, errors, flush=True)
    save("result", meta)


if __name__ == "__main__":
    main()
