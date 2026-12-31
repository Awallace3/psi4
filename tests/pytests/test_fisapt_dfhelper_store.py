import re

import pytest
import psi4

pytestmark = [pytest.mark.psi, pytest.mark.api, pytest.mark.quick]

METHANE_DIMER = """
0 1
C  0.00000000  0.00000000  0.00000000
H  1.09000000  0.00000000  0.00000000
H -0.36333333  0.83908239  0.59332085
H -0.36333333  0.09428973 -1.02332709
H -0.36333333 -0.93337212  0.43000624
--
0 1
C  4.20000000 -0.26509169  0.00000000
H  5.29000000 -0.26509169  0.00000000
H  3.83666667  0.57399070  0.59332085
H  3.83666667 -0.17080196 -1.02332709
H  3.83666667 -1.19846381  0.43000624
symmetry c1
no_reorient
no_com
"""


def _run_fisapt0(tmp_path, tag, extra_options=None):
    psi4.core.clean()
    psi4.core.clean_options()
    out_file = tmp_path / f"{tag}.out"
    psi4.core.set_output_file(str(out_file), False)
    mol = psi4.geometry(METHANE_DIMER)
    opts = {
        "basis": "cc-pvdz",
        "scf_type": "df",
        "guess": "sad",
        "freeze_core": True,
        "fisapt_fsapt_filepath": "none",
    }
    if extra_options:
        opts.update(extra_options)
    psi4.set_options(opts)
    energy, wfn = psi4.energy("fisapt0", molecule=mol, return_wfn=True)
    text = out_file.read_text()
    algos = [a for a in re.findall(r"Algorithm:\s+(\S+)", text) if a in ("STORE", "DIRECT_iaQ", "DIRECT")]
    ao_cores = re.findall(r"AO Core:\s+(\S+)", text)
    components = {
        "total": float(energy),
        "elst": float(psi4.variable("SAPT ELST ENERGY")),
        "exch": float(psi4.variable("SAPT EXCH ENERGY")),
        "ind": float(psi4.variable("SAPT IND ENERGY")),
        "disp": float(psi4.variable("SAPT DISP ENERGY")),
        "ind20": float(psi4.variable("SAPT IND20,R ENERGY")),
        "disp20": float(psi4.variable("SAPT DISP20 ENERGY")),
    }
    fsapt = psi4.fsapt_analysis(
        source=wfn,
        fragments_a={"MethylA": [1, 2, 3, 4, 5]},
        fragments_b={"MethylB": [6, 7, 8, 9, 10]},
    )
    return algos, ao_cores, components, fsapt


@pytest.mark.fsapt
def test_fisapt_defaults_to_store_and_matches_direct_iaq(tmp_path):
    """FISAPT should select sparse in-core STORE by default and preserve
    streaming DIRECT_iaQ when SCF_SUBTYPE=OUT_OF_CORE is explicitly requested,
    agreeing to FP64 contraction-order precision."""
    algos_store, cores_store, comp_store, fsapt_store = _run_fisapt0(tmp_path, "store_default")
    assert algos_store == ["STORE", "STORE"]
    assert cores_store == ["True", "True"]

    algos_ooc, cores_ooc, comp_ooc, fsapt_ooc = _run_fisapt0(
        tmp_path, "direct_ooc", extra_options={"scf_subtype": "out_of_core"}
    )
    assert algos_ooc == ["DIRECT_iaQ", "DIRECT_iaQ"]
    assert cores_ooc == ["False", "False"]

    for key in comp_store:
        assert abs(comp_store[key] - comp_ooc[key]) < 1e-11, (
            f"{key}: STORE={comp_store[key]} vs DIRECT_iaQ={comp_ooc[key]}"
        )

    for term in ("Elst", "Exch", "IndAB", "IndBA", "Disp", "Total"):
        v_s = fsapt_store[term][0]
        v_d = fsapt_ooc[term][0]
        assert abs(v_s - v_d) < 1e-9, f"F-SAPT {term}: STORE={v_s} vs DIRECT_iaQ={v_d}"


@pytest.mark.fsapt
def test_fisapt_disp_only_uses_store_and_matches_direct_iaq(tmp_path):
    """FISAPT::disp() (fisapt_do_fsapt=False) should also default to STORE and
    preserve DIRECT_iaQ when SCF_SUBTYPE=OUT_OF_CORE is explicitly requested."""
    psi4.core.clean()
    psi4.core.clean_options()
    out_store = tmp_path / "disp_store.out"
    psi4.core.set_output_file(str(out_store), False)
    mol = psi4.geometry(METHANE_DIMER)
    psi4.set_options({
        "basis": "cc-pvdz",
        "scf_type": "df",
        "guess": "sad",
        "freeze_core": True,
        "fisapt_do_fsapt": False,
        "fisapt_fsapt_filepath": "none",
    })
    e_store = float(psi4.energy("fisapt0", molecule=mol))
    disp_store = float(psi4.variable("SAPT DISP ENERGY"))
    text_store = out_store.read_text()
    algos_store = [a for a in re.findall(r"Algorithm:\s+(\S+)", text_store) if a in ("STORE", "DIRECT_iaQ", "DIRECT")]
    cores_store = re.findall(r"AO Core:\s+(\S+)", text_store)
    assert algos_store == ["STORE"]
    assert cores_store == ["True"]

    psi4.core.clean()
    psi4.core.clean_options()
    out_ooc = tmp_path / "disp_ooc.out"
    psi4.core.set_output_file(str(out_ooc), False)
    mol = psi4.geometry(METHANE_DIMER)
    psi4.set_options({
        "basis": "cc-pvdz",
        "scf_type": "df",
        "scf_subtype": "out_of_core",
        "guess": "sad",
        "freeze_core": True,
        "fisapt_do_fsapt": False,
        "fisapt_fsapt_filepath": "none",
    })
    e_ooc = float(psi4.energy("fisapt0", molecule=mol))
    disp_ooc = float(psi4.variable("SAPT DISP ENERGY"))
    text_ooc = out_ooc.read_text()
    algos_ooc = [a for a in re.findall(r"Algorithm:\s+(\S+)", text_ooc) if a in ("STORE", "DIRECT_iaQ", "DIRECT")]
    cores_ooc = re.findall(r"AO Core:\s+(\S+)", text_ooc)
    assert algos_ooc == ["DIRECT_iaQ"]
    assert cores_ooc == ["False"]

    assert abs(e_store - e_ooc) < 1e-11, f"Total: STORE={e_store} vs DIRECT_iaQ={e_ooc}"
    assert abs(disp_store - disp_ooc) < 1e-12, f"Disp: STORE={disp_store} vs DIRECT_iaQ={disp_ooc}"
