import pytest
import psi4
from qcelemental import constants
from psi4 import compare_values
from psi4 import core
import numpy as np
from pprint import pprint as pp
from addons import using, uusing
import os

hartree_to_kcalmol = constants.conversion_factor("hartree", "kcal/mol")
pytestmark = [pytest.mark.psi, pytest.mark.api]


@pytest.mark.saptdft
@pytest.mark.fsapt
@uusing("dftd4")
@pytest.mark.parametrize("functional", ["HF", "PBE0"])
@pytest.mark.parametrize("integrals", ["DF", pytest.param("AUTO", marks=using("cuest")),
                                      pytest.param("CUEST_JK", marks=using("cuest")),
                                      pytest.param("CUEST_DFMO", marks=using("cuest")),
                                      pytest.param("CUEST_DFMO_DIRECT", marks=using("cuest")),
                                      pytest.param("CUEST_DFMO_UNSCREENED", marks=using("cuest"))])
def test_fsapt_d4i_external_fragment(functional, integrals, monkeypatch):
    explicit_unscreened = integrals == "CUEST_DFMO_UNSCREENED"
    if explicit_unscreened:
        integrals = "CUEST_DFMO"
        core.set_local_option("FISAPT", "INTS_TOLERANCE", 0.0)
    use_gpu = integrals != "DF"
    mol = psi4.geometry("""
        0 1
        O -0.702196054 -0.056060256  0.009942262
        H -1.022193224  0.846775782 -0.011488714
        H  0.257521062  0.042121496 -0.005218999
        --
        0 1
        O  2.268880784  0.026340101 -0.000508029
        H  2.645502399 -0.412039965  0.766632411
        H  2.641145101 -0.449872874 -0.744894473
        symmetry c1
        units angstrom
        no_reorient
        no_com
    """)
    psi4.set_options({
        "basis": "cc-pvdz", "scf_type": "df", "freeze_core": True, "use_cuest": use_gpu,
        "fisapt_fsapt_integral_algorithm": integrals,
        "sapt_dft_functional": functional, "sapt_dft_do_dhf": True,
        "sapt_dft_grac_compute": "ITERATIVE" if functional == "PBE0" else "NONE",
        "sapt_dft_do_fsapt": "FISAPT", "sapt_dft_use_einsums": False,
        "fisapt_fsapt_filepath": "none", "orbital_optimizer_package": "internal",
    })
    charges = {"B": [[0.1, 8, 1, 1], [-0.1, 8, -1, 0]]}
    accepted = []
    reuse = core.FISAPT.reuse_sapt_jk

    def record_reuse(fisapt, jk):
        accepted.append(reuse(fisapt, jk))
        return accepted[-1]

    monkeypatch.setattr(core.FISAPT, "reuse_sapt_jk", record_reuse)
    monkeypatch.setenv("PSI4_CUEST_SCF_TIMERS", "1")
    core.clean_timers()
    try:
        _, wfn = psi4.energy("sapt(dft)-d4(i)", molecule=mol, external_potentials=charges, return_wfn=True)
    except RuntimeError as err:
        if integrals == "CUEST_DFMO_DIRECT" and "requires cuEST 0.3 or later" in str(err):
            pytest.skip(str(err))
        raise
    if use_gpu:
        cached = integrals != "CUEST_DFMO_DIRECT" and not explicit_unscreened
        assert accepted == [cached]
        creations = [r for r in core.get_timer_records().values() if r["timer_name"] == "cuEST JK DF plan create"]
        assert creations
        fragment_creations = sum(r["n_calls"] for r in creations
                                 if any("F-SAPT " in part for part in r["timer_path"]))
        assert fragment_creations == (0 if cached else 3)
    elst = np.asarray(wfn.variable("FSAPT_ELST_AB"))
    ind_ab = np.asarray(wfn.variable("FSAPT_INDAB_AB"))
    ind_ba = np.asarray(wfn.variable("FSAPT_INDBA_AB"))
    np.testing.assert_allclose(wfn.variable("FSAPT_EXTERN_POTENTIAL_B").np, np.asarray(charges["B"])[:, 1:])
    assert np.max(np.abs(elst[:, -1])) > 1.e-5
    assert np.max(np.abs(ind_ab[:, -1])) > 1.e-8
    for term, total in {
        "ELST": elst.sum(), "EXCH": wfn.variable("FSAPT_EXCH_AB").np.sum(),
        "IND": ind_ab.sum() + ind_ba.sum(), "DISP": wfn.variable("FSAPT_EMPIRICAL_DISP").np.sum(),
    }.items():
        assert total == pytest.approx(wfn.variable(f"SAPT {term} ENERGY"), abs=1.e-8, rel=0)

    if use_gpu:
        psi4.set_options({"fisapt_fsapt_integral_algorithm": "DF"})
        _, reference = psi4.energy("sapt(dft)-d4(i)", molecule=mol, external_potentials=charges, return_wfn=True)
        for term in ("ELST_AB", "EXCH_AB", "INDAB_AB", "INDBA_AB"):
            key = "FSAPT_" + term
            np.testing.assert_allclose(wfn.variable(key).np, reference.variable(key).np, atol=2.e-7, rtol=0)


@pytest.mark.saptdft
@pytest.mark.fsapt
@uusing("dftd4")
def test_fsapt_d4i_external_groups_from_wfn_and_flat_qcvars():
    from qcelemental.models import v1

    mol = psi4.geometry("""
        0 1
        O 0 0 0
        H 0 0 0.96
        H 0.93 0 -0.24
        --
        0 1
        H 3.1 0 0
        H 3.84 0 0
        symmetry c1
        no_reorient
        no_com
    """)
    psi4.set_options({"basis": "cc-pvdz", "scf_type": "df", "use_cuest": False,
                      "sapt_dft_functional": "HF", "sapt_dft_do_fsapt": "FISAPT",
                      "fisapt_fsapt_filepath": "none", "sapt_dft_use_einsums": False})
    energy, wfn = psi4.energy("sapt(dft)-d4(i)", molecule=mol, return_wfn=True,
                              external_potentials={"B": [[0.1, 8, 1, 0], [-0.1, 9, 2, 0]]})
    elst = wfn.variable("FSAPT_ELST_AB").np
    assert elst.shape[0] != elst.shape[1]
    groups = dict(fragments_a={"Water": [1, 2, 3]}, fragments_b={"Hydrogen": [4, 5]},
                  print_output=False)
    grouped = psi4.fsapt_analysis(source=wfn, **groups)
    fields = {key.lower(): value.np.ravel().tolist() for key, value in wfn.array_variables().items()
              if key.startswith("FSAPT_")}
    record = v1.AtomicResult(molecule=mol.to_schema(dtype=2), driver="energy",
                             model={"method": "sapt(dft)-d4(i)", "basis": "cc-pvdz"}, properties={},
                             provenance={"creator": "Psi4", "version": psi4.__version__, "routine": "energy"},
                             return_result=energy, success=True, extras={"extra_properties": fields})
    stored = psi4.fsapt_analysis(source=record, **groups)
    pairs = list(zip(grouped["Frag1"], grouped["Frag2"]))
    external = pairs.index(("Water", "Extern-B"))
    total = pairs.index(("All", "All"))
    assert grouped["EDisp"][external] == 0.0
    assert grouped["Elst"][external] == pytest.approx(elst[:, -1].sum() * constants.hartree2kcalmol, abs=1e-6)
    assert grouped["Total"][total] == pytest.approx(energy * constants.hartree2kcalmol, abs=1e-5)
    assert list(zip(stored["Frag1"], stored["Frag2"])) == pairs
    for key in ("Elst", "Exch", "IndAB", "IndBA", "EDisp", "Total"):
        np.testing.assert_allclose(stored[key], grouped[key], atol=1e-9, rtol=0)


@pytest.mark.saptdft
def test_fsaptdft_timer():
    """Ensure the SAPT(DFT) F-SAPT run records its top-level timer."""

    mol = psi4.geometry(
        """
0 1
8   -0.702196054   -0.056060256   0.009942262
1   -1.022193224   0.846775782   -0.011488714
1   0.257521062   0.042121496   0.005218999
--
0 1
8   2.268880784   0.026340101   0.000508029
1   2.645502399   -0.412039965   0.766632411
1   2.641145101   -0.449872874   -0.744894473
units angstrom
            """
    )
    np.set_printoptions(precision=10, suppress=True)
    psi4.set_options(
        {
            "basis": "sto-3g",
            "scf_type": "df",
            "SAPT_DFT_FUNCTIONAL": "HF",
            "SAPT_DFT_DO_DHF": True,
            "SAPT_DFT_DO_HYBRID": False,
            "FISAPT_FSAPT_FILEPATH": "none",
            "SAPT_DFT_MP2_DISP_ALG": "FISAPT",
            "SAPT_DFT_DO_FSAPT": "FISAPT",
            "ORBITAL_OPTIMIZER_PACKAGE": "INTERNAL",
        }
    )
    psi4.core.clean_timers()
    _ = psi4.energy("sapt(dft)", molecule=mol)
    compute_time_saptdft_fi = next(
        record
        for record in psi4.core.get_timer_records().values()
        if record["timer_name"] == "SAPT(DFT) Energy"
    )
    print(f"compute_time_fi: {compute_time_saptdft_fi['wall_time']:.2f}s\n")
    assert compute_time_saptdft_fi["n_calls"] >= 1
    assert compute_time_saptdft_fi["wall_time"] >= 0.0


@pytest.mark.saptdft
@pytest.mark.fsapt
@pytest.mark.dftd4
@uusing("dftd4")
@pytest.mark.parametrize("do_delta_hf", [False, True])
def test_fsaptdft_d4i_cphf_uses_sapt0_induction_partition(do_delta_hf):
    molecule = psi4.geometry(
        """
0 1
O  -0.702196054  -0.056060256   0.009942262
H  -1.022193224   0.846775782  -0.011488714
H   0.257521062   0.042121496   0.005218999
--
0 1
O   2.268880784   0.026340101   0.000508029
H   2.645502399  -0.412039965   0.766632411
H   2.641145101  -0.449872874  -0.744894473
units angstrom
symmetry c1
no_reorient
no_com
"""
    )
    common_options = {
        "basis": "cc-pvdz",
        "scf_type": "df",
        "sapt_dft_grac_shift_a": 0.1307,
        "sapt_dft_grac_shift_b": 0.1307,
        "sapt_dft_do_dhf": do_delta_hf,
        "sapt_dft_induction_type": "CPHF",
        "sapt_dft_do_fsapt": "FISAPT",
        "fisapt_fsapt_filepath": "none",
        "orbital_optimizer_package": "internal",
    }

    induction_partitions = {}
    fragment_induction = {}
    atoms_a = {f"a{i}": [i] for i in (1, 2, 3)}
    atoms_b = {f"b{i}": [i] for i in (4, 5, 6)}
    for functional in ("hf", "pbe0"):
        psi4.core.clean()
        psi4.core.clean_variables()
        psi4.set_options({**common_options, "sapt_dft_functional": functional})
        _, wfn = psi4.energy("sapt(dft)-d4(i)", molecule=molecule, return_wfn=True)
        induction_partitions[functional] = {
            direction: np.asarray(wfn.variable(variable)).copy()
            for direction, variable in {
                "A<-B": "FSAPT_INDAB_AB",
                "A->B": "FSAPT_INDBA_AB",
                "ELST": "FSAPT_ELST_AB",
                "EXCH": "FSAPT_EXCH_AB",
            }.items()
        }
        for label in ("FSAPT_QA", "FSAPT_QB", "FSAPT_IND_QA", "FSAPT_IND_QB"):
            if wfn.has_variable(label):
                induction_partitions[functional][label] = np.asarray(wfn.variable(label)).copy()
        cells = psi4.fsapt_analysis(wfn, dict(atoms_a), dict(atoms_b), print_output=False)
        fragment_induction[functional] = {
            (fa, fb): ab + ba for fa, fb, ab, ba in zip(cells["Frag1"], cells["Frag2"], cells["IndAB"], cells["IndBA"])
        }

    for direction in ("A<-B", "A->B"):
        hf_partition = induction_partitions["hf"][direction]
        pbe0_partition = induction_partitions["pbe0"][direction]
        assert np.any(hf_partition)
        np.testing.assert_allclose(
            pbe0_partition,
            hf_partition,
            rtol=0.0,
            atol=1.0e-10,
            err_msg=f"CPHF F-SAPT induction partition ({direction})",
        )

    # The CPHF rows/columns follow the HF localized orbitals, so their populations
    # travel with them; FSAPT_QA/QB stay the KS ones used for Elst and Exch.
    assert "FSAPT_IND_QA" not in induction_partitions["hf"]
    for mono in "AB":
        np.testing.assert_allclose(induction_partitions["pbe0"][f"FSAPT_IND_Q{mono}"],
                                   induction_partitions["hf"][f"FSAPT_Q{mono}"], rtol=0.0, atol=1.0e-10)
    # Fragment (here: atom) cells equal the HF ones, whatever the KS orbital order.
    assert fragment_induction["pbe0"].keys() == fragment_induction["hf"].keys()
    for key, value in fragment_induction["hf"].items():
        assert fragment_induction["pbe0"][key] == pytest.approx(value, abs=1.0e-7), key

    assert not np.allclose(
        induction_partitions["pbe0"]["ELST"],
        induction_partitions["hf"]["ELST"],
        rtol=0.0,
        atol=1.0e-10,
    )
    assert not np.allclose(
        induction_partitions["pbe0"]["EXCH"],
        induction_partitions["hf"]["EXCH"],
        rtol=0.0,
        atol=1.0e-10,
    )


@pytest.mark.saptdft
@pytest.mark.fsapt
@uusing("pandas")
@pytest.mark.parametrize("to_file", [False, True])
def test_fsaptdft_without_dispersion(to_file, tmp_path):
    """SAPT_DFT_DO_DISP false: F-SAPT gets a zero dispersion matrix whether it is dropped
    to files or kept in FSAPT_* variables, and the fragments sum to SAPT TOTAL."""
    molecule = psi4.geometry(
        """
0 1
O  -0.702196054  -0.056060256   0.009942262
H  -1.022193224   0.846775782  -0.011488714
H   0.257521062   0.042121496   0.005218999
--
0 1
O   2.268880784   0.026340101   0.000508029
H   2.645502399  -0.412039965   0.766632411
H   2.641145101  -0.449872874  -0.744894473
units angstrom
symmetry c1
no_reorient
no_com
"""
    )
    psi4.set_options({
        "basis": "cc-pvdz",
        "scf_type": "df",
        "sapt_dft_grac_shift_a": 0.1307,
        "sapt_dft_grac_shift_b": 0.1307,
        "sapt_dft_functional": "pbe0",
        "sapt_dft_do_disp": False,
        "sapt_dft_do_fsapt": "FISAPT",
        "fisapt_fsapt_filepath": str(tmp_path / "fsapt") if to_file else "none",
    })
    _, wfn = psi4.energy("sapt(dft)", molecule=molecule, return_wfn=True)

    assert not np.any(np.asarray(wfn.variable("FSAPT_DISP_AB")))
    cells = psi4.fsapt_analysis(wfn, {"a": [1, 2, 3]}, {"b": [4, 5, 6]}, print_output=False)
    assert cells["Disp"][0] == 0.0
    assert cells["Total"][0] == pytest.approx(psi4.variable("SAPT TOTAL ENERGY") * hartree_to_kcalmol, abs=1.0e-7)


@pytest.mark.fsapt
@uusing("pandas")
def test_fsapt_analysis_induction_q_follows_induction_orbitals(tmp_path):
    """IndAB/IndBA are partitioned with QA_ind/QB_ind when their orbitals differ from QA/QB's.

    SAPT_DFT_INDUCTION_TYPE=CPHF hands over HF-orbital induction matrices next
    to KS-orbital Elst/Exch. Mimic that from a fisapt0 run: shuffle the orbital
    order of QA/QB (the "KS" populations) and keep the original as QA_ind/QB_ind.
    Every cell must equal the unshuffled analysis.
    """
    import shutil
    import pandas as pd

    molecule = psi4.geometry(
        """
0 1
O  -0.702196054  -0.056060256   0.009942262
H  -1.022193224   0.846775782  -0.011488714
H   0.257521062   0.042121496   0.005218999
--
0 1
O   2.268880784   0.026340101   0.000508029
H   2.645502399  -0.412039965   0.766632411
H   2.641145101  -0.449872874  -0.744894473
units angstrom
symmetry c1
no_reorient
no_com
"""
    )
    ref = tmp_path / "ref"
    psi4.set_options({"basis": "cc-pvdz", "scf_type": "df", "fisapt_fsapt_filepath": str(ref),
                      "fisapt_do_fsapt_disp": False})
    psi4.energy("fisapt0", molecule=molecule)

    shuffled = tmp_path / "shuffled"
    shutil.copytree(ref, shuffled)
    for mono in "AB":
        q = np.loadtxt(ref / f"Q{mono}.dat")
        np.savetxt(shuffled / f"Q{mono}.dat", q[:, ::-1], fmt="%24.16E")
        shutil.copy(ref / f"Q{mono}.dat", shuffled / f"Q{mono}_ind.dat")

    frags_a = {"O1": [1], "H2": [2], "H3": [3]}
    frags_b = {"O4": [4], "H5": [5], "H6": [6]}
    expected = pd.DataFrame(psi4.fsapt_analysis(str(ref), dict(frags_a), dict(frags_b), print_output=False))
    got = pd.DataFrame(psi4.fsapt_analysis(str(shuffled), dict(frags_a), dict(frags_b), print_output=False))
    for col in ("IndAB", "IndBA"):
        np.testing.assert_allclose(got[col], expected[col], rtol=0.0, atol=1.0e-10, err_msg=col)
    np.testing.assert_allclose(got.Total, got.Elst + got.Exch + got.IndAB + got.IndBA + got.Disp, rtol=0.0, atol=1.0e-10)
    assert (got.IndAB + got.IndBA).abs().max() > 1.0e-3

    os.remove(shuffled / "QA_ind.dat")
    os.remove(shuffled / "QB_ind.dat")
    wrong = pd.DataFrame(psi4.fsapt_analysis(str(shuffled), dict(frags_a), dict(frags_b), print_output=False))
    assert not np.allclose(wrong.IndAB + wrong.IndBA, expected.IndAB + expected.IndBA, rtol=0.0, atol=1.0e-4)


@pytest.mark.saptdft
@pytest.mark.fsapt
@pytest.mark.saptdft
def test_fsapthf_disp0_fisapt0_psivars():
    """
    Validate HF SAPT(DFT)+FISAPT energies and fragment terms vs references.

    NOTE: test use this larger molecular system for differently sized monA and
    monB fragments to ensure code operates correctly.
    """

    mol = psi4.geometry(
        """
0 1
C   11.54100       27.68600       13.69600
H   12.45900       27.15000       13.44600
C   10.79000       27.96500       12.40600
H   10.55700       27.01400       11.92400
H   9.879000       28.51400       12.64300
H   11.44300       28.56800       11.76200
H   10.90337       27.06487       14.34224
H   11.78789       28.62476       14.21347
--
0 1
C   10.60200       24.81800       6.466000
O   10.95600       23.84000       7.103000
N   10.17800       25.94300       7.070000
C   10.09100       26.25600       8.476000
C   9.372000       27.59000       8.640000
C   11.44600       26.35600       9.091000
C   9.333000       25.25000       9.282000
H   9.874000       26.68900       6.497000
H   9.908000       28.37100       8.093000
H   8.364000       27.46400       8.233000
H   9.317000       27.84600       9.706000
H   9.807000       24.28200       9.160000
H   9.371000       25.57400       10.32900
H   8.328000       25.26700       8.900000
H   11.28800       26.57600       10.14400
H   11.97000       27.14900       8.585000
H   11.93200       25.39300       8.957000
H   10.61998       24.85900       5.366911
units angstrom

symmetry c1
no_reorient
no_com
"""
    )
    # Reference energies from FISAPT0/sto-3g
    data = {
        "Disp": [
            -0.003994502630897984,
            -0.0674134405493367,
            -0.013547073146612729,
            -0.41154085645677463,
            -0.07140794318023469,
            -0.42508792960338737,
            -0.017541575777510712,
            -0.47895429700611136,
            -0.49649587278362206,
        ],
        "EDisp": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        "Elst": [
            0.7173658716748221,
            -0.2055651208882452,
            -0.8178788521844282,
            -0.9342087776241712,
            0.5118007507865769,
            -1.7520876298085994,
            -0.10051298050960611,
            -1.1397738985124164,
            -1.2402868790220225,
        ],
        "Exch": [
            0.000135454393737376,
            0.04719682210839049,
            0.03161592765410519,
            3.8965970121551616,
            0.04733227650212787,
            3.9282129398092667,
            0.031751382047842565,
            3.943793834263552,
            3.9755452163113945,
        ],
        "Frag1": [
            "Methyl1_A",
            "Methyl1_A",
            "Methyl2_A",
            "Methyl2_A",
            "Methyl1_A",
            "Methyl2_A",
            "All",
            "All",
            "All",
        ],
        "Frag2": [
            "Peptide_B",
            "T-Butyl_B",
            "Peptide_B",
            "T-Butyl_B",
            "All",
            "All",
            "Peptide_B",
            "T-Butyl_B",
            "All",
        ],
        "IndAB": [
            -0.007097098257764316,
            -0.015628832176699036,
            -0.02607145661295123,
            -0.17470490188100032,
            -0.022725930434463353,
            -0.20077635849395156,
            -0.033168554870715544,
            -0.19033373405769935,
            -0.22350228892841492,
        ],
        "IndBA": [
            0.0003539943187897063,
            0.014741295723273411,
            -0.0017520923518852605,
            -0.0807135744181731,
            0.015095290042063118,
            -0.08246566677005836,
            -0.0013980980330955543,
            -0.06597227869489969,
            -0.06737037672799524,
        ],
        "Total": [
            0.706763719498241,
            -0.22666927578227103,
            -0.8276335466433693,
            2.2954289017738034,
            0.48009444371597,
            1.4677953551304341,
            -0.12086982714512828,
            2.0687596259915324,
            1.9478897988464041,
        ],
    }

    ref_data = data
    keys = ["Enuc", "Eelst", "Eexch", "Eind", "Edisp", "Etot"]
    Eref = {
        "Edisp": -0.0007912165332931369,
        "Eelst": -0.0019765265492708295,
        "Eexch": 0.006335438658802855,
        "Eind": -0.0004635353239533062,
        "Enuc": 474.74808217020274,
        "Etot": 0.003104160252285582,
    }
    print("SAPT_DFT_DO_FSAPT = FISAPT0 now testing")
    psi4.set_options(
        {
            "basis": "sto-3g",
            "scf_type": "df",
            "guess": "sad",
            "FISAPT_FSAPT_FILEPATH": "none",
            "SAPT_DFT_FUNCTIONAL": "HF",
            "SAPT_DFT_DO_DHF": True,
            "SAPT_DFT_DO_HYBRID": False,
            "SAPT_DFT_DO_FSAPT": "FISAPT",
            "SAPT_DFT_D4_IE": False,
            "SAPT_DFT_DO_DISP": True,
            "SAPT_DFT_MP2_DISP_ALG": "FISAPT",
            # Normally on
            "ORBITAL_OPTIMIZER_PACKAGE": "INTERNAL",
        }
    )
    _, wfn = psi4.energy("sapt(dft)", molecule=mol, return_wfn=True)
    Epsi = {
        "Enuc": mol.nuclear_repulsion_energy(),
        "Eelst": core.variable("SAPT ELST ENERGY"),
        "Eexch": core.variable("SAPT EXCH ENERGY"),
        "Eind": core.variable("SAPT IND ENERGY"),
        "Edisp": core.variable("SAPT DISP ENERGY"),
        "Etot": core.variable("SAPT TOTAL ENERGY"),
    }
    pp(Epsi)
    for key in keys:
        compare_values(Eref[key], Epsi[key], 5, key)
    fsapt_data = psi4.fsapt_analysis(
        source=wfn,
        fragments_a={
            "Methyl1_A": [1, 2, 7, 8],
            "Methyl2_A": [3, 4, 5, 6],
        },
        fragments_b={
            "Peptide_B": [9, 10, 11, 16, 26],
            "T-Butyl_B": [12, 13, 14, 15, 17, 18, 19, 20, 21, 22, 23, 24, 25],
        },
        links5050=True,
        print_output=False,
    )
    for label_key in ["Frag1", "Frag2"]:
        assert list(fsapt_data[label_key]) == ref_data[label_key]
    for col in ["Elst", "Exch", "IndAB", "IndBA", "Disp", "EDisp", "Total"]:
        for i in range(len(ref_data[col])):
            compare_values(
                ref_data[col][i],
                fsapt_data[col][i],
                4,
                f"{ref_data['Frag1'][i]} {ref_data['Frag2'][i]} {col}",
            )


@pytest.mark.saptdft
@pytest.mark.fsapt
@pytest.mark.dftd4
@uusing("pandas")
@uusing("dftd4")
def test_fsaptdftd4_psivars():
    """Validate SAPT(DFT)-D4(s) scalar variables and qualitative FSAPT terms."""
    import pandas as pd
    from qcengine.programs.empirical_dispersion_resources import dashcoeff

    if "sapt0-d4(s)" not in dashcoeff["d4bjeeqtwo"]["definitions"]:
        pytest.skip("QCEngine lacks the SAPT0-D4(S) two-body fit")

    mol = psi4.geometry(
        """
0 1
C   11.54100       27.68600       13.69600
H   12.45900       27.15000       13.44600
C   10.79000       27.96500       12.40600
H   10.55700       27.01400       11.92400
H   9.879000       28.51400       12.64300
H   11.44300       28.56800       11.76200
H   10.90337       27.06487       14.34224
H   11.78789       28.62476       14.21347
--
0 1
C   10.60200       24.81800       6.466000
O   10.95600       23.84000       7.103000
N   10.17800       25.94300       7.070000
C   10.09100       26.25600       8.476000
C   9.372000       27.59000       8.640000
C   11.44600       26.35600       9.091000
C   9.333000       25.25000       9.282000
H   9.874000       26.68900       6.497000
H   9.908000       28.37100       8.093000
H   8.364000       27.46400       8.233000
H   9.317000       27.84600       9.706000
H   9.807000       24.28200       9.160000
H   9.371000       25.57400       10.32900
H   8.328000       25.26700       8.900000
H   11.28800       26.57600       10.14400
H   11.97000       27.14900       8.585000
H   11.93200       25.39300       8.957000
H   10.61998       24.85900       5.366911
units angstrom

symmetry c1
no_reorient
no_com
"""
    )
    psi4.set_options(
        {
            "basis": "sto-3g",
            "scf_type": "df",
            "guess": "sad",
            "FISAPT_FSAPT_FILEPATH": "none",
            "SAPT_DFT_FUNCTIONAL": "HF",
            "SAPT_DFT_DO_DHF": True,
            "SAPT_DFT_DO_HYBRID": False,
            "SAPT_DFT_DO_FSAPT": "FISAPT",
            "ORBITAL_OPTIMIZER_PACKAGE": "INTERNAL",
        }
    )
    _, wfn = psi4.energy("sapt(dft)-d4(s)", return_wfn=True)

    keys = ["Enuc", "Eelst", "Eexch", "Eind", "Edisp", "Etot"]
    Eref = {
        "Edisp": -0.004905647719618406,
        "Eelst": -0.0019765266134612602,
        "Eexch": 0.006335438658900877,
        "Eind": -0.0004635353246623952,
        "Enuc": 474.74808217020274,
        "Etot": -0.001010271124294637,
    }
    Epsi = {
        "Enuc": mol.nuclear_repulsion_energy(),
        "Eelst": core.variable("SAPT ELST ENERGY"),
        "Eexch": core.variable("SAPT EXCH ENERGY"),
        "Eind": core.variable("SAPT IND ENERGY"),
        "Edisp": core.variable("SAPT DISP ENERGY"),
        "Etot": core.variable("SAPT TOTAL ENERGY"),
    }
    pp(Epsi)
    for key in keys:
        compare_values(Eref[key], Epsi[key], 5, key)
    data = psi4.fsapt_analysis(
        source=wfn,
        fragments_a={
            "Methyl1_A": [1, 2, 7, 8],
            "Methyl2_A": [3, 4, 5, 6],
        },
        fragments_b={
            "Peptide_B": [9, 10, 11, 16, 26],
            "T-Butyl_B": [12, 13, 14, 15, 17, 18, 19, 20, 21, 22, 23, 24, 25],
        },
        links5050=True,
        print_output=False,
    )
    df = pd.DataFrame(data)
    print("COMPUTED DF")
    print(df)
    pp({k: v.tolist() for k, v in dict(df).items()})
    ref_data = {
        "Disp": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        "EDisp": [
            -0.013132552145275414,
            -0.27543742070768074,
            -0.04928191295733523,
            -2.6679477996292977,
            -0.28856997285295616,
            -2.7172297125866334,
            -0.062414465102610645,
            -2.943385220336979,
            -3.0057996854395896,
        ],
        "Elst": [
            0.7173658713369733,
            -0.20556512078896816,
            -0.8178788520169107,
            -0.9342087766410643,
            0.5118007505480051,
            -1.752087628657975,
            -0.10051298067993741,
            -1.1397738974300324,
            -1.2402868781099698,
        ],
        "Exch": [
            0.00013545439373716334,
            0.047196822108368085,
            0.031615927654092296,
            3.8965970121551456,
            0.047332276502105246,
            3.928212939809238,
            0.03175138204782946,
            3.9437938342635137,
            3.975545216311343,
        ],
        "Frag1": [
            "Methyl1_A",
            "Methyl1_A",
            "Methyl2_A",
            "Methyl2_A",
            "Methyl1_A",
            "Methyl2_A",
            "All",
            "All",
            "All",
        ],
        "Frag1_indices": [
            [1, 2, 7, 8],
            [1, 2, 7, 8],
            [3, 4, 5, 6],
            [3, 4, 5, 6],
            [1, 2, 7, 8],
            [3, 4, 5, 6],
            [1, 2, 7, 8, 3, 4, 5, 6],
            [1, 2, 7, 8, 3, 4, 5, 6],
            [1, 2, 7, 8, 3, 4, 5, 6],
        ],
        "Frag2": [
            "Peptide_B",
            "T-Butyl_B",
            "Peptide_B",
            "T-Butyl_B",
            "All",
            "All",
            "Peptide_B",
            "T-Butyl_B",
            "All",
        ],
        "Frag2_indices": [
            [9, 10, 11, 16, 26],
            [12, 13, 14, 15, 17, 18, 19, 20, 21, 22, 23, 24, 25],
            [9, 10, 11, 16, 26],
            [12, 13, 14, 15, 17, 18, 19, 20, 21, 22, 23, 24, 25],
            [9, 10, 11, 16, 26, 12, 13, 14, 15, 17, 18, 19, 20, 21, 22, 23, 24, 25],
            [9, 10, 11, 16, 26, 12, 13, 14, 15, 17, 18, 19, 20, 21, 22, 23, 24, 25],
            [9, 10, 11, 16, 26],
            [12, 13, 14, 15, 17, 18, 19, 20, 21, 22, 23, 24, 25],
            [9, 10, 11, 16, 26, 12, 13, 14, 15, 17, 18, 19, 20, 21, 22, 23, 24, 25],
        ],
        "IndAB": [
            -0.007097098275574362,
            -0.01562883221584556,
            -0.026071456678509793,
            -0.17470490231988067,
            -0.02272593049141992,
            -0.20077635899839047,
            -0.033168554954084155,
            -0.19033373453572622,
            -0.22350228948981038,
        ],
        "IndBA": [
            0.0003539943196737901,
            0.014741295760311841,
            -0.001752092356286135,
            -0.08071357462105197,
            0.015095290079985632,
            -0.0824656669773381,
            -0.0013980980366123448,
            -0.06597227886074013,
            -0.06737037689735248,
        ],
        "Total": [
            0.6976256246000614,
            -0.43469322741070326,
            -0.8633684411949805,
            0.039022068576072044,
            0.2629323971893581,
            -0.8243463726189089,
            -0.16574281659491902,
            -0.3956711588346318,
            -0.5614139754295508,
        ],
    }

    ref_df = pd.DataFrame(ref_data)
    print("REF")
    print(ref_df)

    for col in ["Elst", "Exch", "IndAB", "IndBA", "Disp", "EDisp", "Total"]:
        for i in range(len(ref_df)):
            compare_values(
                ref_df[col].iloc[i],
                df[col].iloc[i],
                4,
                f"{ref_df['Frag1'].iloc[i]} {ref_df['Frag2'].iloc[i]} {col}",
            )


@pytest.mark.fsapt
@pytest.mark.saptdft
@pytest.mark.dftd4
@uusing("dftd4")
def test_fsaptdftd4_psivars_pbe0_frozen_core():
    """Check PBE0 SAPT(DFT)-D4(i) fragment indices and per-fragment energies."""

    mol = psi4.geometry(
        """
0 1
C   11.54100       27.68600       13.69600
H   12.45900       27.15000       13.44600
C   10.79000       27.96500       12.40600
H   10.55700       27.01400       11.92400
H   9.879000       28.51400       12.64300
H   11.44300       28.56800       11.76200
H   10.90337       27.06487       14.34224
H   11.78789       28.62476       14.21347
--
0 1
C   10.60200       24.81800       6.466000
O   10.95600       23.84000       7.103000
N   10.17800       25.94300       7.070000
C   10.09100       26.25600       8.476000
C   9.372000       27.59000       8.640000
C   11.44600       26.35600       9.091000
C   9.333000       25.25000       9.282000
H   9.874000       26.68900       6.497000
H   9.908000       28.37100       8.093000
H   8.364000       27.46400       8.233000
H   9.317000       27.84600       9.706000
H   9.807000       24.28200       9.160000
H   9.371000       25.57400       10.32900
H   8.328000       25.26700       8.900000
H   11.28800       26.57600       10.14400
H   11.97000       27.14900       8.585000
H   11.93200       25.39300       8.957000
H   10.61998       24.85900       5.366911
units angstrom

symmetry c1
no_reorient
no_com
"""
    )
    print("FSAPT(PBE0)-D4(I)")
    psi4.set_options(
        {
            "basis": "sto-3g",
            "scf_type": "df",
            "guess": "sad",
            "FISAPT_FSAPT_FILEPATH": "none",
            "SAPT_DFT_FUNCTIONAL": "PBE0",
            "SAPT_DFT_DO_DHF": True,
            "SAPT_DFT_DO_HYBRID": False,
            "SAPT_DFT_DO_FSAPT": "FISAPT",
            "SAPT_DFT_GRAC_SHIFT_A": 0.11652342,
            "SAPT_DFT_GRAC_SHIFT_B": 0.12724880,
            "ORBITAL_OPTIMIZER_PACKAGE": "INTERNAL",
            "e_convergence": 1e-10,
            "d_convergence": 1e-10,
        }
    )
    _, wfn = psi4.energy("sapt(dft)-d4(i)", molecule=mol, return_wfn=True)
    fsapt_data = psi4.fsapt_analysis(
        # NOTE: 1-indexed for fragments_a and fragments_b
        source=wfn,
        fragments_a={
            "Methyl1_A": [1, 2, 7, 8],
            "Methyl2_A": range(3, 7),
        },
        fragments_b={
            "Peptide_B": [9, 10, 11, 16, 26],
            "T-Butyl_B": [12, 13, 14, 15, 17, 18, 19, 20, 21, 22, 23, 24, 25],
        },
        links5050=True,
        print_output=False,
    )
    mol_qcel_dict = mol.to_schema(dtype=2)
    frag1_indices = fsapt_data["Frag1_indices"]
    frag2_indices = fsapt_data["Frag2_indices"]
    # Using molecule object for all test to ensure right counts from each
    # fragment are achieved. Note +1 for 1-indexing in fsapt_analysis
    all_A = [i + 1 for i in mol_qcel_dict["fragments"][0]]
    expected_frag1_indices = [
        [1, 2, 7, 8],
        [1, 2, 7, 8],
        [3, 4, 5, 6],
        [3, 4, 5, 6],
        [1, 2, 7, 8],
        [3, 4, 5, 6],
        all_A,
        all_A,
        all_A,
    ]
    all_B = [j + 1 for j in mol_qcel_dict["fragments"][1]]
    expected_frag2_indices = [
        [9, 10, 11, 16, 26],
        [12, 13, 14, 15, 17, 18, 19, 20, 21, 22, 23, 24, 25],
        [9, 10, 11, 16, 26],
        [12, 13, 14, 15, 17, 18, 19, 20, 21, 22, 23, 24, 25],
        all_B,
        all_B,
        [9, 10, 11, 16, 26],
        [12, 13, 14, 15, 17, 18, 19, 20, 21, 22, 23, 24, 25],
        all_B,
    ]
    print(f"{all_A=}")
    print(f"{all_B=}")
    for i, indices in enumerate(frag1_indices):
        # Assert lists are identical
        e = expected_frag1_indices[i]
        sorted_frag = sorted(indices)
        assert sorted_frag == e, f"Frag1 indices do not match for fragment {i}: expected {e}, got {sorted_frag}"

    for i, indices in enumerate(frag2_indices):
        e = expected_frag2_indices[i]
        sorted_frag = sorted(indices)
        assert sorted_frag == e, f"Frag2 indices do not match for fragment {i}: expected {e}, got {sorted_frag}"
    ref_data = {
        "Disp": [
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
        ],
        "EDisp": [
            -0.013237448828860325,
            -0.2823607191933717,
            -0.04991058305999568,
            -3.1467725043345403,
            -0.295598168022232,
            -3.1966830873945358,
            -0.06314803188885601,
            -3.429133223527912,
            -3.492281255416768,
        ],
        "Elst": [
            0.6885821033339496,
            -0.13402813039414951,
            -0.7952455429916299,
            -1.0514371642138727,
            0.5545539729398001,
            -1.8466827072055025,
            -0.10666343965768021,
            -1.1854652946080222,
            -1.2921287342657024,
        ],
        "Exch": [
            0.00015884227824908658,
            0.04729543660136764,
            0.039013303481442406,
            4.045753530568525,
            0.04745427887961673,
            4.084766834049967,
            0.039172145759691496,
            4.093048967169892,
            4.132221112929583,
        ],
        "Frag1": [
            "Methyl1_A",
            "Methyl1_A",
            "Methyl2_A",
            "Methyl2_A",
            "Methyl1_A",
            "Methyl2_A",
            "All",
            "All",
            "All",
        ],
        "Frag2": [
            "Peptide_B",
            "T-Butyl_B",
            "Peptide_B",
            "T-Butyl_B",
            "All",
            "All",
            "Peptide_B",
            "T-Butyl_B",
            "All",
        ],
        "IndAB": [
            -0.008959883619643375,
            -0.014829486318378118,
            -0.02921897289731889,
            -0.17897050531529546,
            -0.02378936993802149,
            -0.20818947821261435,
            -0.03817885651696226,
            -0.19379999163367356,
            -0.23197884815063585,
        ],
        "IndBA": [
            0.0006366757929361327,
            0.019609284394791815,
            -0.002498480171516983,
            -0.095777249060534,
            0.020245960187727948,
            -0.09827572923205098,
            -0.0018618043785808502,
            -0.07616796466574219,
            -0.07802976904432303,
        ],
        "Total": [
            0.6671802953775555,
            -0.3643136023345064,
            -0.8378602728703071,
            -0.42720388737761317,
            0.30286669304304914,
            -1.2650641602479202,
            -0.17067997749275154,
            -0.7915174897121195,
            -0.9621974672048711,
        ],
    }

    cols = [
        "Frag1",
        "Frag2",
        "Elst",
        "Exch",
        "IndAB",
        "IndBA",
        "Disp",
        "EDisp",
        "Total",
    ]
    print("REF:")
    pp(ref_data)
    print("FSAPT DATA:")
    pp(fsapt_data)

    assert list(fsapt_data["Frag1"]) == ref_data["Frag1"]
    assert list(fsapt_data["Frag2"]) == ref_data["Frag2"]

    for col in cols[2:]:
        for i in range(len(ref_data[col])):
            compare_values(
                ref_data[col][i],
                fsapt_data[col][i],
                4,
                f"{ref_data['Frag1'][i]} {ref_data['Frag2'][i]} {col}",
            )


@pytest.mark.saptdft
@pytest.mark.fsapt
def test_fsaptdft_fisapt0():
    """Confirm fisapt0 and HF SAPT(DFT) produce matching SAPT energy components."""
    mol = psi4.geometry(
        """
0 1
C   11.54100       27.68600       13.69600
H   12.45900       27.15000       13.44600
C   10.79000       27.96500       12.40600
H   10.55700       27.01400       11.92400
H   9.879000       28.51400       12.64300
H   11.44300       28.56800       11.76200
H   10.90337       27.06487       14.34224
H   11.78789       28.62476       14.21347
--
0 1
C   10.60200       24.81800       6.466000
O   10.95600       23.84000       7.103000
N   10.17800       25.94300       7.070000
C   10.09100       26.25600       8.476000
C   9.372000       27.59000       8.640000
C   11.44600       26.35600       9.091000
C   9.333000       25.25000       9.282000
H   9.874000       26.68900       6.497000
H   9.908000       28.37100       8.093000
H   8.364000       27.46400       8.233000
H   9.317000       27.84600       9.706000
H   9.807000       24.28200       9.160000
H   9.371000       25.57400       10.32900
H   8.328000       25.26700       8.900000
H   11.28800       26.57600       10.14400
H   11.97000       27.14900       8.585000
H   11.93200       25.39300       8.957000
H   10.61998       24.85900       5.366911
units angstrom

symmetry c1
no_reorient
no_com
"""
    )

    # Run standard FISAPT0
    psi4.set_options(
        {
            "basis": "sto-3g",
            "scf_type": "df",
            "guess": "sad",
            "freeze_core": "true",
            "FISAPT_FSAPT_FILEPATH": "none",
            "ORBITAL_OPTIMIZER_PACKAGE": "INTERNAL",
        }
    )
    psi4.energy("fisapt0", molecule=mol)

    # Collect FISAPT0 energies
    fisapt0_energies = {
        "Enuc": mol.nuclear_repulsion_energy(),
        "Eelst": core.variable("SAPT ELST ENERGY"),
        "Eexch": core.variable("SAPT EXCH ENERGY"),
        "Eind": core.variable("SAPT IND ENERGY"),
        "Edisp": core.variable("SAPT DISP ENERGY"),
        "Etot": core.variable("SAPT TOTAL ENERGY"),
    }
    print("FISAPT0 energies:")
    pp(fisapt0_energies)

    # Clear variables for next calculation
    psi4.core.clean()
    psi4.core.clean_variables()

    # Run SAPT(DFT) with FISAPT option (HF functional to match SAPT0)
    psi4.set_options(
        {
            "basis": "sto-3g",
            "scf_type": "df",
            "guess": "sad",
            "freeze_core": "true",
            "FISAPT_FSAPT_FILEPATH": "none",
            "SAPT_DFT_FUNCTIONAL": "HF",
            "SAPT_DFT_DO_DHF": True,
            "SAPT_DFT_DO_HYBRID": False,
            "SAPT_DFT_DO_FSAPT": "FISAPT",
            "SAPT_DFT_D4_IE": False,
            "SAPT_DFT_DO_DISP": True,
            "SAPT_DFT_MP2_DISP_ALG": "FISAPT",
            "ORBITAL_OPTIMIZER_PACKAGE": "INTERNAL",
        }
    )
    _, wfn = psi4.energy("sapt(dft)", molecule=mol, return_wfn=True)

    # Collect SAPT(DFT) energies
    saptdft_energies = {
        "Enuc": mol.nuclear_repulsion_energy(),
        "Eelst": core.variable("SAPT ELST ENERGY"),
        "Eexch": core.variable("SAPT EXCH ENERGY"),
        "Eind": core.variable("SAPT IND ENERGY"),
        "Edisp": core.variable("SAPT DISP ENERGY"),
        "Etot": core.variable("SAPT TOTAL ENERGY"),
    }
    print("SAPT(DFT) with FISAPT energies:")
    pp(saptdft_energies)

    # Compare total energies (5 decimal places = ~0.01 kcal/mol precision)
    keys = ["Enuc", "Eelst", "Eexch", "Eind", "Edisp", "Etot"]
    for key in keys:
        compare_values(
            fisapt0_energies[key],
            saptdft_energies[key],
            5,
            f"Total {key}",
        )


@pytest.mark.saptdft
@pytest.mark.fsapt
@pytest.mark.dftd4
@uusing("dftd4")
def test_fsaptdft_fisapt0_d4():
    """Compare fisapt0-d4 and SAPT(DFT)-D4(i)/FISAPT fragment decompositions."""

    mol = psi4.geometry(
        """
0 1
C   11.54100       27.68600       13.69600
H   12.45900       27.15000       13.44600
C   10.79000       27.96500       12.40600
H   10.55700       27.01400       11.92400
H   9.879000       28.51400       12.64300
H   11.44300       28.56800       11.76200
H   10.90337       27.06487       14.34224
H   11.78789       28.62476       14.21347
--
0 1
C   10.60200       24.81800       6.466000
O   10.95600       23.84000       7.103000
N   10.17800       25.94300       7.070000
C   10.09100       26.25600       8.476000
C   9.372000       27.59000       8.640000
C   11.44600       26.35600       9.091000
C   9.333000       25.25000       9.282000
H   9.874000       26.68900       6.497000
H   9.908000       28.37100       8.093000
H   8.364000       27.46400       8.233000
H   9.317000       27.84600       9.706000
H   9.807000       24.28200       9.160000
H   9.371000       25.57400       10.32900
H   8.328000       25.26700       8.900000
H   11.28800       26.57600       10.14400
H   11.97000       27.14900       8.585000
H   11.93200       25.39300       8.957000
H   10.61998       24.85900       5.366911
units angstrom

symmetry c1
no_reorient
no_com
"""
    )

    # Run standard FISAPT0
    psi4.set_options(
        {
            "basis": "sto-3g",
            "scf_type": "df",
            "guess": "sad",
            "freeze_core": "true",
            "FISAPT_FSAPT_FILEPATH": "tmp_fisapt",
            "ORBITAL_OPTIMIZER_PACKAGE": "INTERNAL",
        }
    )
    _, wfn = psi4.energy("fisapt0-d4", molecule=mol, return_wfn=True)
    with open("tmp_fisapt/fA.dat", "w") as fA:  # TEST
        fA.write("Methyl1_A 1 2 7 8\n")  # TEST
    with open("tmp_fisapt/fB.dat", "w") as fB:  # TEST
        fB.write("Peptide_B  9 10 11 16 26\n")  # TEST
        fB.write("T-Butyl_B  12 13 14 15 17 18 19 20 21 22 23 24 25")  # TEST
    psi4.fsapt_analysis(
        source=wfn,
        fragments_a={
            "Methyl1_A": [1, 2, 7, 8],
            "Methyl2_A": [3, 4, 5, 6],
        },
        fragments_b={
            "Peptide_B": [9, 10, 11, 16, 26],
            "T-Butyl_B": [12, 13, 14, 15, 17, 18, 19, 20, 21, 22, 23, 24, 25],
        },
        links5050=True,
        print_output=False,
        pdb_dir="tmp_fisapt",
    )
    # remove_fisapt files
    import shutil

    shutil.rmtree("tmp_fisapt")
    # rm pdb
    pdb_files = [
        "Disp.pdb",
        "EDisp.pdb",
        "Elst.pdb",
        "Exch.pdb",
        "IndAB.pdb",
        "IndBA.pdb",
        "Total.pdb",
    ]
    for pdb_file in pdb_files:
        if os.path.exists(pdb_file):
            os.remove(pdb_file)
    # Collect FISAPT0 energies
    fisapt0_energies = {
        "Enuc": mol.nuclear_repulsion_energy(),
        "Eelst": core.variable("SAPT ELST ENERGY"),
        "Eexch": core.variable("SAPT EXCH ENERGY"),
        "Eind": core.variable("SAPT IND ENERGY"),
        "Edisp": core.variable("SAPT DISP ENERGY"),
        "Etot": core.variable("SAPT TOTAL ENERGY"),
    }
    print("FISAPT0 energies:")
    pp(fisapt0_energies)

    # Clear variables for next calculation
    psi4.core.clean()
    psi4.core.clean_variables()

    # Run SAPT(DFT) with FISAPT option (HF functional to match SAPT0)
    psi4.set_options(
        {
            "basis": "sto-3g",
            "scf_type": "df",
            "guess": "sad",
            "freeze_core": "true",
            "SAPT_DFT_FUNCTIONAL": "HF",
            "SAPT_DFT_DO_DHF": True,
            "SAPT_DFT_DO_HYBRID": False,
            "SAPT_DFT_DO_FSAPT": "FISAPT",
            "FISAPT_FSAPT_FILEPATH": "tmp",
            "ORBITAL_OPTIMIZER_PACKAGE": "INTERNAL",
        }
    )
    _, wfn = psi4.energy("sapt(dft)-d4(i)", molecule=mol, return_wfn=True)
    assert wfn.has_variable("FSAPT_EMPIRICAL_DISP")

    # Collect SAPT(DFT) energies
    saptdft_energies = {
        "Enuc": mol.nuclear_repulsion_energy(),
        "Eelst": core.variable("SAPT ELST ENERGY"),
        "Eexch": core.variable("SAPT EXCH ENERGY"),
        "Eind": core.variable("SAPT IND ENERGY"),
        "Edisp": core.variable("SAPT DISP ENERGY"),
        "Etot": core.variable("SAPT TOTAL ENERGY"),
    }
    print("SAPT(DFT) with FISAPT energies:")
    pp(saptdft_energies)
    saptdft_fsapt_data = psi4.fsapt_analysis(
        source=wfn,
        fragments_a={
            "Methyl1_A": [1, 2, 7, 8],
        },
        fragments_b={
            "Peptide_B": [9, 10, 11, 16, 26],
            "T-Butyl_B": [12, 13, 14, 15, 17, 18, 19, 20, 21, 22, 23, 24, 25],
        },
        links5050=True,
        print_output=False,
        pdb_dir="tmp",
    )
    # remove_fisapt files
    shutil.rmtree("tmp")
    for pdb_file in pdb_files:
        if os.path.exists(pdb_file):
            os.remove(pdb_file)
    ref_data = {
        "Disp": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        "EDisp": [
            -0.012775645190894854,
            -0.26083647573012425,
            -0.04739594440982915,
            -2.53281098923947,
            -0.2736121209210191,
            -2.580206933649299,
            -0.06017158960072401,
            -2.7936474649695944,
            -2.853819054570318,
        ],
        "Elst": [
            0.7150991989031183,
            -0.20424514540867733,
            -0.8155054641111548,
            -0.9356354507588378,
            0.510854053494441,
            -1.7511409148699926,
            -0.10040626520803642,
            -1.1398805961675151,
            -1.2402868613755516,
        ],
        "Exch": [
            0.00013680473229194022,
            0.053104025194981225,
            0.030944134785956742,
            3.8913602515981354,
            0.053240829927273164,
            3.9223043863840923,
            0.031080939518248682,
            3.9444642767931164,
            3.9755452163113656,
        ],
        "IndAB": [
            -0.007088768001216014,
            -0.015599384317671102,
            -0.02601507069216381,
            -0.1747990661073405,
            -0.022688152318887114,
            -0.2008141367995043,
            -0.03310383869337982,
            -0.1903984504250116,
            -0.22350228911839143,
        ],
        "IndBA": [
            0.0003529338034038042,
            0.01470702778121176,
            -0.0017519903139542258,
            -0.0806783480564871,
            0.015059961584615564,
            -0.08243033837044134,
            -0.0013990565105504217,
            -0.06597132027527534,
            -0.06737037678582578,
        ],
        "Total": [
            0.6957244867102591,
            -0.4128699082634324,
            -0.8597243881476481,
            0.16743650653815445,
            0.2828545784468267,
            -0.6922878816094936,
            -0.16399990143738896,
            -0.24543340172527794,
            -0.4094333031626669,
        ],
    }
    keys = ["Elst", "Exch", "IndAB", "IndBA", "Disp", "EDisp", "Total"]
    for key in keys:
        for i in range(len(ref_data[key])):
            compare_values(
                ref_data[key][i],
                saptdft_fsapt_data[key][i],
                6,
                f"{saptdft_fsapt_data['Frag1'][i]} {saptdft_fsapt_data['Frag2'][i]} {key}",
            )


@pytest.mark.saptdft
@pytest.mark.fsapt
@pytest.mark.parametrize(
    "method, extra_opts",
    [
        ("sapt(dft)", {"sapt_dft_functional": "HF", "sapt_dft_do_dhf": True, "fisapt_fsapt_ind_response": False}),
        ("sapt(dft)", {"sapt_dft_functional": "HF", "sapt_dft_do_dhf": False, "fisapt_fsapt_ind_response": True}),
        (
            "sapt(dft)-d4(i)",
            {
                "sapt_dft_functional": "PBE0",
                "sapt_dft_grac_shift_a": 0.1307,
                "sapt_dft_grac_shift_b": 0.1307,
                "sapt_dft_do_dhf": False,
                "fisapt_fsapt_ind_response": False,
            },
        ),
    ],
    ids=["hf-disp0", "hf-coupled-ind", "pbe0-d4i"],
)
def test_fsapt_einsums_matches_fisapt(method, extra_opts):
    """Einsums v2 SAPTDFT F-SAPT route matches C++ FISAPT atom-pair matrices."""
    ein = pytest.importorskip("einsums")
    if not hasattr(ein, "RuntimeTensorD"):
        pytest.skip("Requires Einsums v2")
    if "-d4" in method:
        pytest.importorskip("dftd4")

    mol = psi4.geometry("""
        0 1
        O -0.702196054 -0.056060256  0.009942262
        H -1.022193224  0.846775782 -0.011488714
        H  0.257521062  0.042121496 -0.005218999
        --
        0 1
        O  2.268880784  0.026340101 -0.000508029
        H  2.645502399 -0.412039965  0.766632411
        H  2.641145101 -0.449872874 -0.744894473
        symmetry c1
        units angstrom
        no_reorient
        no_com
    """)
    base = {
        "basis": "cc-pvdz",
        "scf_type": "df",
        "freeze_core": True,
        "fisapt_fsapt_filepath": "none",
        "sapt_dft_use_einsums": True,
        "orbital_optimizer_package": "internal",
        **extra_opts,
    }
    results = {}
    for route in ("FISAPT", "SAPTDFT"):
        psi4.core.clean()
        psi4.core.clean_variables()
        psi4.set_options({**base, "sapt_dft_do_fsapt": route})
        energy, wfn = psi4.energy(method, molecule=mol, return_wfn=True)
        grouped = psi4.fsapt_analysis(
            source=wfn,
            fragments_a={"WaterA": [1, 2, 3]},
            fragments_b={"WaterB": [4, 5, 6]},
            print_output=False,
        )
        results[route] = (energy, wfn, grouped)

    ref_e, ref_wfn, ref_g = results["FISAPT"]
    ein_e, ein_wfn, ein_g = results["SAPTDFT"]
    assert compare_values(ref_e, ein_e, 7, f"{method} total energy")
    for key in ("FSAPT_ELST_AB", "FSAPT_EXCH_AB", "FSAPT_INDAB_AB", "FSAPT_INDBA_AB", "FSAPT_DISP_AB"):
        np.testing.assert_allclose(ein_wfn.variable(key).np, ref_wfn.variable(key).np, atol=2e-6, rtol=1e-6, err_msg=key)
    for col in ("Elst", "Exch", "IndAB", "IndBA", "Disp", "EDisp", "Total"):
        np.testing.assert_allclose(ein_g[col], ref_g[col], atol=2e-4, rtol=1e-5, err_msg=col)


if __name__ == "__main__":
    psi4.set_memory("220 GB")
    # psi4.set_num_threads(24)
    psi4.set_num_threads(12)
    # test_fsaptdft_timer()
    # test_fsaptdftd4_psivars_pbe0_frozen_core()
    # test_fsapthf_disp0_fisapt0_psivars()
    pytest.main([
        __file__,
        "-v",
        "-s",
        "-k=test_saptdft_auto_grac",
        "--disable-warnings",
        # "--maxfail=1",
    ])
