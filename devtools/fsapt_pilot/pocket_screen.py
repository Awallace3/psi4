"""Find the largest common T1 pocket passing the cached cuEST plan query. No SCF."""
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
import psi4
from hadz_screen import counts

source, dest, mode = sys.argv[1:]
assert __debug__ and mode in ("basis", "gpu")
assert Path(psi4.core.__file__).resolve().is_relative_to(Path(os.environ["STAGE"]).resolve())
data = json.loads(Path(source).read_text())
assert {t:len(v["ligands"]) for t,v in data.items()} == dict(thrombin=10, tyk2=16, cdk2=16, ptp1b=23)
c = psi4.core
c.be_quiet()
psi4.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))
if mode == "gpu":
    assert c.built_with_cuda()
    psi4.set_options(dict(scf_type="df", use_cuest=True, cuest_mixed_precision=True,
                          cuest_df_integral_direct=False, cuest_j_build="DF", cuest_k_build="DF",
                          fisapt_fsapt_integral_algorithm="CUEST_DFMO"))
    c.set_local_option("SCF", "CUEST_DF_INTEGRAL_DIRECT", False)
    assert c.has_global_option_changed("CUEST_DF_INTEGRAL_DIRECT")
    assert not c.get_global_option("CUEST_DF_INTEGRAL_DIRECT")
    assert c.has_option_changed("SCF", "CUEST_DF_INTEGRAL_DIRECT")
    assert not c.get_option("SCF", "CUEST_DF_INTEGRAL_DIRECT")
    assert c.get_option("SCF", "CUEST_J_BUILD") == c.get_option("SCF", "CUEST_K_BUILD") == "DF"
    assert c.get_option("SCF", "SCREENING") == "CSAM"
    threshold = c.get_option("SCF", "INTS_TOLERANCE")
    assert threshold == 1.e-12

def symbols(text):
    return [l.split()[0] for l in text.splitlines() if len(l.split()) == 4]

def measure(text, basis, expected):
    mol = psi4.geometry(text + "\n")
    mol.update_geometry()
    xyz = np.array([l.split()[1:] for l in text.splitlines() if len(l.split()) == 4], float)
    np.testing.assert_allclose(mol.geometry().np * psi4.constants.bohr2angstroms, xyz, atol=1e-7, rtol=0)
    orbital, aux, ri = counts(mol, basis)
    assert [b.nbf() for b in (orbital, aux, ri)] == expected
    if mode == "gpu":
        return c.cuest_estimate_df_plan_memory(orbital, aux, False, threshold)

results = []
for basis in ("jun-cc-pvdz", "heavy-aug-cc-pvdz"):
    table = {}
    for el in sorted({s for v in data.values() for txt in list(v["ligands"].values()) +
                      [p["protein"] for p in v["pockets"]] for s in symbols(txt)}):
        mol = psi4.geometry(f"0 1\n{el} 0 0 0\n{el} 0 0 5\nsymmetry c1\n")
        mol.update_geometry()
        table[el] = [b.nbf() // 2 for b in counts(mol, basis)]
    print(basis, table, flush=True)
    def sizes(txt):
        return np.sum([table[s] for s in symbols(txt)], axis=0).tolist()
    for t, v in data.items():
        order = sorted(v["ligands"], key=lambda n:sizes(v["ligands"][n]), reverse=True)
        for index, p in enumerate(v["pockets"]):
            rows = []
            for name in order:
                text = v["ligands"][name] + "--\n" + p["protein"]
                row = dict(basis=basis, name=name, radius=p["radius"], sizes=sizes(text),
                           sha256=hashlib.sha256(text.encode()).hexdigest())
                if mode == "gpu" or not rows:
                    plan = measure(text, basis, row["sizes"])
                    c.clean()
                if mode == "gpu":
                    peak = plan["persistent_device_bytes"] + plan["temporary_device_bytes"]
                    row.update(plan=plan, peak=peak, fits=peak + 5*2**30 < plan["free_device_bytes"])
                rows.append(row)
                if mode == "gpu" and not row["fits"] and (index != 0 or basis != "jun-cc-pvdz"):
                    break  # a single failed ligand rules out this common pocket
            results.extend(rows)
            print(basis, t, p["radius"], len(p["core"]), len(p["carbonyl"]), rows[0]["sizes"],
                  len(rows), round(max(r.get("peak",0) for r in rows)/2**30, 2), flush=True)
            if mode == "gpu" and all(r["fits"] for r in rows):
                assert len(rows) == len(order)
                break
with open(dest, "x") as f:
    json.dump(results, f, indent=1)
