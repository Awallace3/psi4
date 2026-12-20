"""Heavy-aug-cc-pVDZ sizing. Queries only: no energy, SCF or integral-direct calls."""
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
import psi4


def counts(mol, basis):
    return [psi4.core.BasisSet.build(mol, key, basis + suffix, quiet=True)
            for key, suffix in (("ORBITAL", ""), ("DF_BASIS_SCF", "-jkfit"), ("DF_BASIS_SAPT", "-ri"))]


def validate_elements(elements):
    table = {}
    for symbol in sorted(elements):
        # A neutral homonuclear dimer has even electron count for all elements.
        mol = psi4.geometry(f"0 1\n{symbol} 0 0 0\n{symbol} 0 0 5\nsymmetry c1\n")
        mol.update_geometry()
        def sizes(name):
            return [b.nbf() // 2 for b in counts(mol, name)]
        cc, aug, heavy = [sizes(p + "cc-pvdz") for p in ("", "aug-", "heavy-aug-")]
        assert heavy == (cc if symbol.upper() == "H" else aug), (symbol, cc, aug, heavy)
        table[symbol] = [cc, aug, heavy]
    return table


def main():
    assert __debug__
    stage = Path(os.environ["STAGE"]).resolve()
    assert Path(psi4.core.__file__).resolve().is_relative_to(stage)
    source, dest, mode = sys.argv[1:]
    assert mode in ("basis", "gpu")
    data = json.loads(Path(source).read_text())
    assert len(data) == len({r["name"] for r in data}) == 65
    psi4.core.be_quiet()
    coords = {}
    for r in data:
        text = r["geometry"]
        assert hashlib.sha256(text.encode()).hexdigest() == r["sha256"]
        coords[r["name"]] = [l.split() for l in text.splitlines() if len(l.split()) == 4]
    elem = validate_elements({a[0] for m in coords.values() for a in m})
    print("orbital, JKFIT, RI: cc / aug / heavy-aug", elem, flush=True)
    results = []
    for r in data:
        atoms = coords[r["name"]]
        base = np.sum([elem[a[0]][int(i in r["augmentation"])] for i, a in enumerate(atoms, 1)], axis=0)
        assert list(base[:2]) == [r["base_nbf"], r["base_naux"]], (r["name"], base)
        sizes = np.sum([elem[a[0]][2] for a in atoms], axis=0).tolist()
        results.append(dict(name=r["name"], sizes=sizes, old=base.tolist(), sha256=r["sha256"]))
    if mode == "gpu":
        assert psi4.core.built_with_cuda()
        psi4.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))
        psi4.set_options(dict(scf_type="df", use_cuest=True, cuest_mixed_precision=True,
                              cuest_df_integral_direct=False, cuest_j_build="DF", cuest_k_build="DF",
                              fisapt_fsapt_integral_algorithm="CUEST_DFMO"))
        c = psi4.core
        c.set_local_option("SCF", "CUEST_DF_INTEGRAL_DIRECT", False)
        assert c.has_global_option_changed("CUEST_DF_INTEGRAL_DIRECT")
        assert not c.get_global_option("CUEST_DF_INTEGRAL_DIRECT")
        assert c.has_option_changed("SCF", "CUEST_DF_INTEGRAL_DIRECT")
        assert not c.get_option("SCF", "CUEST_DF_INTEGRAL_DIRECT")
        assert c.get_option("SCF", "CUEST_J_BUILD") == c.get_option("SCF", "CUEST_K_BUILD") == "DF"
        assert c.get_option("SCF", "SCREENING") != "NONE"
        threshold = c.get_option("SCF", "INTS_TOLERANCE")
        assert threshold == 1.e-12
        for r, row in zip(data, results):
            mol = psi4.geometry(r["geometry"] + "\n")
            mol.update_geometry()
            xyz = np.array([a[1:] for a in coords[r["name"]]], float)
            np.testing.assert_allclose(mol.geometry().np * psi4.constants.bohr2angstroms, xyz, atol=1e-7, rtol=0)
            orbital, aux, ri = counts(mol, "heavy-aug-cc-pvdz")
            assert [b.nbf() for b in (orbital, aux, ri)] == row["sizes"]
            plan = c.cuest_estimate_df_plan_memory(orbital, aux, False, threshold)
            peak = plan["persistent_device_bytes"] + plan["temporary_device_bytes"]
            row.update(plan=plan, peak=peak, fits=peak + 5*2**30 < plan["free_device_bytes"])
            print(row["name"], row["sizes"], round(peak / 2**30, 2), "GiB", row["fits"], flush=True)
            del orbital, aux, ri, mol
            c.clean()
    for target in ("thrombin", "tyk2", "cdk2", "ptp1b"):
        group = [r for r in results if r["name"].startswith(target + "_")]
        print(target, len(group), "old/new AO, JKFIT, RI bounds",
              [(min(r[k][j] for r in group), max(r[k][j] for r in group)) for k in ("old","sizes") for j in range(3)])
    with open(dest, "x") as fp:
        json.dump(results, fp, indent=1)


if __name__ == "__main__":
    main()
