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


_WATER_DIMER = """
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
"""


@pytest.mark.saptdft
@pytest.mark.fsapt
@uusing("dftd4")
@uusing("cuest")
@pytest.mark.parametrize("functional", ["HF", "PBE0"])
@pytest.mark.parametrize("j_build,k_build", [("DF", "GRID"), ("DIRECT", "GRID"), ("DIRECT", "DF")])
def test_fsapt_d4i_non_df_jk(functional, j_build, k_build, monkeypatch):
    """Direct-J / Grid-K F-SAPT: fragment terms come from per-orbital cuEST J/K builds,
    sum to the scalar SAPT terms, and track the DF-JK partition within the grid error."""
    mol = psi4.geometry(_WATER_DIMER)
    options = {
        "basis": "cc-pvdz", "scf_type": "df", "freeze_core": True, "use_cuest": True,
        "fisapt_fsapt_integral_algorithm": "AUTO",
        "sapt_dft_functional": functional, "sapt_dft_do_dhf": True,
        "sapt_dft_grac_compute": "ITERATIVE" if functional == "PBE0" else "NONE",
        "sapt_dft_do_fsapt": "FISAPT", "sapt_dft_use_einsums": False,
        "fisapt_fsapt_filepath": "none", "orbital_optimizer_package": "internal",
        "dft_radial_points": 99, "dft_spherical_points": 590,
    }
    psi4.set_options(dict(options, cuest_j_build=j_build, cuest_k_build=k_build))
    charges = {"B": [[0.1, 8, 1, 1], [-0.1, 8, -1, 0]]}
    accepted = []
    reuse = core.FISAPT.reuse_sapt_jk

    def record_reuse(fisapt, jk):
        accepted.append(reuse(fisapt, jk))
        return accepted[-1]

    monkeypatch.setattr(core.FISAPT, "reuse_sapt_jk", record_reuse)
    _, wfn = psi4.energy("sapt(dft)-d4(i)", molecule=mol, external_potentials=charges, return_wfn=True)
    assert accepted == [False]
    sums = {
        "ELST": wfn.variable("FSAPT_ELST_AB").np.sum(), "EXCH": wfn.variable("FSAPT_EXCH_AB").np.sum(),
        "IND": wfn.variable("FSAPT_INDAB_AB").np.sum() + wfn.variable("FSAPT_INDBA_AB").np.sum(),
    }
    for term, total in sums.items():
        assert total == pytest.approx(wfn.variable(f"SAPT {term} ENERGY"), abs=1.e-8, rel=0)

    psi4.set_options({"cuest_j_build": "DF", "cuest_k_build": "DF"})
    _, reference = psi4.energy("sapt(dft)-d4(i)", molecule=mol, external_potentials=charges, return_wfn=True)
    for term in ("ELST_AB", "EXCH_AB", "INDAB_AB", "INDBA_AB"):
        key = "FSAPT_" + term
        np.testing.assert_allclose(wfn.variable(key).np, reference.variable(key).np, atol=2.e-5, rtol=0)


@pytest.mark.saptdft
@pytest.mark.fsapt
@uusing("dftd4")
@uusing("cuest")
def test_fsapt_non_df_jk_inherits_screening():
    """Per-orbital Direct-J / Grid-K builds screen with the SCF INTS_TOLERANCE (1e-12)
    (FISAPT INTS_TOLERANCE defaults to 0, which left them unscreened and >1000x slower
    on CDK2); an explicit FISAPT INTS_TOLERANCE 0 (unscreened) gives the same fragment terms."""
    mol = psi4.geometry(_WATER_DIMER)
    psi4.set_options({
        "basis": "cc-pvdz", "scf_type": "df", "freeze_core": True, "use_cuest": True,
        "cuest_j_build": "DIRECT", "cuest_k_build": "GRID", "fisapt_fsapt_integral_algorithm": "AUTO",
        "sapt_dft_functional": "HF", "sapt_dft_do_dhf": True, "sapt_dft_grac_compute": "NONE",
        "sapt_dft_do_fsapt": "FISAPT", "sapt_dft_use_einsums": False, "fisapt_fsapt_filepath": "none",
        "dft_radial_points": 99, "dft_spherical_points": 590,
    })
    terms = ("ELST_AB", "EXCH_AB", "INDAB_AB", "INDBA_AB")
    _, screened = psi4.energy("sapt(dft)-d4(i)", molecule=mol, return_wfn=True)
    screened = {t: screened.variable("FSAPT_" + t).np.copy() for t in terms}
    psi4.set_options({"fisapt__ints_tolerance": 0.0})
    _, unscreened = psi4.energy("sapt(dft)-d4(i)", molecule=mol, return_wfn=True)
    for term in terms:
        np.testing.assert_allclose(screened[term], unscreened.variable("FSAPT_" + term).np, atol=1.e-8, rtol=0)


@pytest.mark.saptdft
@pytest.mark.fsapt
@uusing("dftd4")
@uusing("cuest")
def test_fsapt_exch_df_matches_per_orbital_exchange():
    """FISAPT_FSAPT_EXCH_DF takes E_exch3 from DF pair dots instead of per-orbital Grid-K
    builds: the fragment exchange still sums to the scalar, and the partition moves only by
    the DF error. The scalar SAPT terms are untouched."""
    mol = psi4.geometry(_WATER_DIMER)
    psi4.set_options({
        "basis": "cc-pvdz", "scf_type": "df", "freeze_core": True, "use_cuest": True,
        "cuest_j_build": "DIRECT", "cuest_k_build": "GRID", "fisapt_fsapt_integral_algorithm": "AUTO",
        "sapt_dft_functional": "HF", "sapt_dft_do_dhf": True, "sapt_dft_grac_compute": "NONE",
        "sapt_dft_do_fsapt": "FISAPT", "sapt_dft_use_einsums": False, "fisapt_fsapt_filepath": "none",
        "dft_radial_points": 99, "dft_spherical_points": 590,
    })
    _, grid = psi4.energy("sapt(dft)-d4(i)", molecule=mol, return_wfn=True)
    # cuEST DFMO scratch alone is ~6 MB here, so 16 MB is a small but valid cap.
    psi4.set_options({"fisapt_fsapt_exch_df": True, "cuest_df_pair_dots_mb": 16})
    _, fitted = psi4.energy("sapt(dft)-d4(i)", molecule=mol, return_wfn=True)
    exch = fitted.variable("FSAPT_EXCH_AB").np
    assert exch.sum() == pytest.approx(fitted.variable("SAPT EXCH ENERGY"), abs=1.e-10, rel=0)
    assert fitted.variable("SAPT EXCH ENERGY") == pytest.approx(grid.variable("SAPT EXCH ENERGY"), abs=1.e-10)
    np.testing.assert_allclose(exch, grid.variable("FSAPT_EXCH_AB").np, atol=2.e-5, rtol=0)
    for term in ("ELST_AB", "INDAB_AB", "INDBA_AB"):
        np.testing.assert_allclose(fitted.variable("FSAPT_" + term).np, grid.variable("FSAPT_" + term).np,
                                   atol=1.e-10, rtol=0)


@uusing("cuest")
@uusing("dftd4")
def test_fsapt_exch_df_rejects_cartesian_basis():
    """cuEST DF rejects the Cartesian auxiliary basis a Cartesian orbital basis implies;
    the driver refuses before any SCF instead of failing in F-SAPT exchange."""
    mol = psi4.geometry(_WATER_DIMER)
    psi4.set_options({
        "basis": "6-31g*", "scf_type": "df", "use_cuest": True, "cuest_j_build": "DIRECT",
        "cuest_k_build": "GRID", "fisapt_fsapt_exch_df": True, "sapt_dft_functional": "HF",
        "sapt_dft_do_dhf": True, "sapt_dft_grac_compute": "NONE", "sapt_dft_do_fsapt": "FISAPT",
        "fisapt_fsapt_filepath": "none",
    })
    with pytest.raises(psi4.ValidationError, match="spherical-harmonic"):
        psi4.energy("sapt(dft)-d4(i)", molecule=mol)


@uusing("cuest")
@uusing("dftd4")
def test_fsapt_non_df_jk_rejects_dfmo():
    mol = psi4.geometry(_WATER_DIMER)
    psi4.set_options({
        "basis": "cc-pvdz", "scf_type": "df", "use_cuest": True, "cuest_k_build": "GRID",
        "fisapt_fsapt_integral_algorithm": "CUEST_DFMO", "sapt_dft_functional": "HF",
        "sapt_dft_do_dhf": True, "sapt_dft_grac_compute": "NONE", "sapt_dft_do_fsapt": "FISAPT",
        "fisapt_fsapt_filepath": "none",
    })
    with pytest.raises(RuntimeError, match="needs DF J and K"):
        psi4.energy("sapt(dft)-d4(i)", molecule=mol)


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
@uusing("pandas")
def test_fsaptdft_timer():
    """Ensure SAPT(DFT) timer CSV output contains expected timing columns."""
    import pandas as pd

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
            "SAPT_DFT_USE_EINSUMS": True,
            "ORBITAL_OPTIMIZER_PACKAGE": "INTERNAL",
        }
    )
    psi4.core.clean_timers()
    _ = psi4.energy("sapt(dft)", molecule=mol)
    compute_time_saptdft_fi_ein = next(
        record
        for record in psi4.core.get_timer_records().values()
        if record["timer_name"] == "SAPT(DFT) Energy"
    )
    csv_text = psi4.driver.p4util.write_timer_csv("saptdft_fi_useEin_timers.csv")
    df = pd.read_csv("saptdft_fi_useEin_timers.csv")
    os.remove("saptdft_fi_useEin_timers.csv")
    print(f"compute_time_fi_ein: {compute_time_saptdft_fi_ein['wall_time']:.2f}s\n")
    print(df)
    timer_cols = ["timer_name", "wall_time", "user_time", "system_time", "n_calls"]
    assert list(df.columns) == timer_cols
    timer_row = df.loc[df["timer_name"] == "SAPT(DFT) Energy"]
    assert len(timer_row) == 1
    assert compute_time_saptdft_fi_ein["n_calls"] >= 1
    assert compute_time_saptdft_fi_ein["wall_time"] >= 0.0
    assert timer_row.iloc[0]["n_calls"] == compute_time_saptdft_fi_ein["n_calls"]
    assert timer_row.iloc[0]["wall_time"] == pytest.approx(
        compute_time_saptdft_fi_ein["wall_time"]
    )
    assert csv_text.startswith("timer_name,wall_time,user_time,system_time,n_calls\n")
    assert "SAPT(DFT) Energy" in csv_text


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
            "SAPT_DFT_USE_EINSUMS": True,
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
            "SAPT_DFT_DO_FSAPT": "SAPTDFT",
            "ORBITAL_OPTIMIZER_PACKAGE": "INTERNAL",
        }
    )
    _, wfn = psi4.energy("sapt(dft)-d4(s)", return_wfn=True)

    keys = ["Enuc", "Eelst", "Eexch", "Eind", "Edisp", "Etot"]
    Eref = {
        "Edisp": -0.004568534767691285,
        "Eelst": -0.0019765266134612602,
        "Eexch": 0.006335438658900877,
        "Eind": -0.0004635353246623952,
        "Enuc": 474.74808217020274,
        "Etot": -0.0006731581723675157,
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
            -0.01301450872859415,
            -0.27084948543172516,
            -0.04866416123143305,
            -2.4459445415531187,
            -0.2838639941603193,
            -2.494608702784552,
            -0.0616786699600272,
            -2.716794026984844,
            -2.778472696944871,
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
            0.6977436680167427,
            -0.4301052921347477,
            -0.8627506894690783,
            0.2610253266522511,
            0.267638375881995,
            -0.6017253628168272,
            -0.1650070214523356,
            -0.1690799654824966,
            -0.3340869869348322,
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
            # "SAPT_DFT_DO_FSAPT": "SAPTDFT",
            "SAPT_DFT_DO_FSAPT": "FISAPT",
            "SAPT_DFT_GRAC_SHIFT_A": 0.11652342,
            "SAPT_DFT_GRAC_SHIFT_B": 0.12724880,
            "ORBITAL_OPTIMIZER_PACKAGE": "INTERNAL",
            # "SAPT_DFT_USE_EINSUMS": False,
            "SAPT_DFT_USE_EINSUMS": True,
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
            # "SAPT_DFT_DO_FSAPT": "FISAPT",
            "SAPT_DFT_DO_FSAPT": "SAPTDFT",
            "SAPT_DFT_D4_IE": False,
            "SAPT_DFT_DO_DISP": True,
            "SAPT_DFT_MP2_DISP_ALG": "FISAPT",
            "SAPT_DFT_USE_EINSUMS": False,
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
            "SAPT_DFT_USE_EINSUMS": True,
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
            -0.01301450872859415,
            -0.27084948543172516,
            -0.04866416123143305,
            -2.4459445415531187,
            -0.2838639941603193,
            -2.494608702784552,
            -0.0616786699600272,
            -2.716794026984844,
            -2.778472696944871,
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
            0.6954856149378384,
            -0.4228829336993627,
            -0.8609926109811682,
            0.25430294407805487,
            0.27260268123847575,
            -0.6066896669031133,
            -0.16550699604332975,
            -0.16857998962130782,
            -0.33408698566463757,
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
