"""Tiny embedded dimers: same geometry and mixed basis, reversed B-owned field."""
import os
import json
import sys
from pathlib import Path

PROGRAM = "psi4-fsapt-cached"
METHOD = "sapt(dft)-d4(i)"
BASIS = "anion-aug"
GEOM = """0 1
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
FIELDS = {name: {"B": [[q, 9., 2., 1.], [-q, 10., -2., 1.]]}
          for name,q in [("forward",.12),("reverse",-.12)]}
GROUPS = {"A":{"water-A":[1,2,3]},"B":{"water-B":[4,5,6]}}
ASSIGNMENT = {"all_aug":[4,5,6],"ligand_aug":[],"nbf":65}


def settings(fn):
    return dict(scf_type="df", use_cuest=True, cuest_j_build="df", cuest_k_build="df",
                cuest_mixed_precision=True, cuest_df_integral_direct=False,
                fisapt_fsapt_integral_algorithm="cuest_dfmo", fisapt_fsapt_ind_response=False,
                fisapt_fsapt_ind_scale=True, sapt_dft_functional=fn, sapt_dft_do_dhf=True,
                sapt_dft_grac_compute="iterative" if fn=="pbe0" else "none", sapt_dft_induction_type="cpks",
                sapt_dft_do_fsapt="fisapt", sapt_dft_use_einsums=False, driver_pin=os.environ["DRIVER_PIN"],
                binary_pin=os.environ["BINARY_PIN"], protocol_id="jacs8-sparcle-brc-d2b-v1")


def per_entry(name):
    return dict(function_kwargs={"external_potentials":FIELDS[name]},groups=GROUPS,basis_assignment=ASSIGNMENT)


if __name__ == "__main__":
    for name,field in FIELDS.items():
        path = Path(sys.argv[1])/name
        path.mkdir(parents=True)
        (path/"dimer.geometry").write_text(GEOM)
        for key,data in [("groups",GROUPS),("basis",ASSIGNMENT),("field",field)]:
            (path/f"{key}.json").write_text(json.dumps(data))
