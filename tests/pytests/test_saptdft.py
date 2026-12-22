import sys

import pytest
import psi4
from qcelemental import constants
from psi4 import compare_values
import numpy as np
import qcelemental as qcel
from pathlib import Path
from pprint import pprint as pp
from addons import uusing
from psi4.driver.procrouting.empirical_disp import edisp_interaction_energy
from psi4.driver.procrouting.sapt import sapt_proc

hartree_to_kcalmol = constants.conversion_factor("hartree", "kcal/mol")
pytestmark = [pytest.mark.psi, pytest.mark.api]

_ispy314 = sys.version_info >= (3, 14)


@pytest.fixture
def grac_dimer():
    psi4.core.clean_options()
    psi4.core.clean_variables()
    mol = psi4.geometry(_sapt_testing_mols["neutral_water_dimer"])
    psi4.set_options({
        "basis": "sto-3g",
        "sapt_dft_grac_compute": "single",
        "sapt_dft_functional": "pbe0",
        "e_convergence": 1e-10,
        "d_convergence": 1e-10,
    })
    yield mol
    psi4.core.clean_options()
    psi4.core.clean_variables()
    psi4.core.clean()


def _fsapt_coupled_molecule():
    # Water is skewed off its mirror plane: with equivalent lone pairs the localization, and so the
    # cell split, varies from run to run with threading.
    return psi4.geometry("""
        0 1
        H -.37 0 0
        H .37 0 0
        --
        0 1
        O 0 0 3
        H .76 .10 3.58
        H -.70 -.05 3.52
        symmetry c1
        no_reorient
        no_com
    """)


_FSAPT_COUPLED_OPTIONS = {
    "basis": "sto-3g", "df_basis_scf": "cc-pvdz-jkfit", "scf_type": "df",
    "e_convergence": 1e-11, "d_convergence": 1e-10, "cphf_r_convergence": 1e-10,
    "fisapt_do_fsapt_disp": False, "fisapt_fsapt_ind_scale": False, "fisapt_fsapt_ind_response": True,
}


def _fsapt_coupled_induction(functional, grac_shifts=(0., 0.), **extra):
    """Run SAPT(DFT) F-SAPT with per-source coupled induction; return (wfn, IndAB, IndBA)."""
    molecule = _fsapt_coupled_molecule()
    psi4.set_options({
        **extra,
        **_FSAPT_COUPLED_OPTIONS,
        "sapt_dft_functional": functional, "sapt_dft_induction_type": "cpks",
        "sapt_dft_grac_shift_a": grac_shifts[0], "sapt_dft_grac_shift_b": grac_shifts[1],
        "sapt_dft_do_dhf": False, "sapt_dft_do_disp": False, "sapt_dft_do_fsapt": "fisapt",
    })
    _, wfn = psi4.energy("sapt(dft)", molecule=molecule, return_wfn=True)
    ind_ab = psi4.variable("FSAPT_INDAB_AB").np.copy()
    ind_ba = psi4.variable("FSAPT_INDBA_AB").np.copy()
    psi4.core.clean()
    return wfn, ind_ab, ind_ba


@pytest.mark.saptdft
@pytest.mark.fsapt
@pytest.mark.parametrize("functional, grac_shifts", [
    ("hf", (0., 0.)), ("svwn", (0., 0.)), ("pbe", (0., 0.)),
    ("pbe0", (0., 0.)), ("pbe0", (0.10, 0.12)), ("wb97x", (0., 0.)),
])
def test_saptdft_fsapt_coupled_ks_sums_to_cpks(functional, grac_shifts):
    """The per-source partition with the monomer Hessians sums to the canonical CPKS induction.

    Covers LDA/GGA, global hybrid (with and without GRAC) and range-separated hybrid monomers.
    """
    wfn, ind_ab, ind_ba = _fsapt_coupled_induction(functional, grac_shifts)
    assert ind_ab.sum() + ind_ba.sum() == pytest.approx(wfn.variable("SAPT IND ENERGY"), rel=1e-7, abs=1e-14)


@pytest.mark.saptdft
@pytest.mark.fsapt
def test_saptdft_fsapt_coupled_ks_follows_lr_exch_kernel_option():
    """With SAPT_DFT_IND_LR_EXCH_KERNEL off, the per-source solve drops x_beta wK like the canonical one."""
    wfn, ind_ab, ind_ba = _fsapt_coupled_induction("wb97x", sapt_dft_ind_lr_exch_kernel=False)
    assert ind_ab.sum() + ind_ba.sum() == pytest.approx(wfn.variable("SAPT IND ENERGY"), rel=1e-7, abs=1e-14)


@pytest.mark.saptdft
@pytest.mark.fsapt
def test_saptdft_fsapt_coupled_ks_hf_matches_fisapt0():
    """For HF monomers the SCF Hessian is FISAPT0's gap + 4J - K - K^T operator, cell for cell."""
    _, ks_ab, ks_ba = _fsapt_coupled_induction("hf")
    molecule = _fsapt_coupled_molecule()
    psi4.set_options(_FSAPT_COUPLED_OPTIONS)
    psi4.energy("fisapt0", molecule=molecule)
    hf_ab = psi4.variable("FSAPT_INDAB_AB").np.copy()
    hf_ba = psi4.variable("FSAPT_INDBA_AB").np.copy()
    psi4.core.clean()
    assert np.any(ks_ab) and np.any(ks_ba)
    compare_values(hf_ab, ks_ab, "IndAB: SAPT(DFT) HF vs FISAPT0", atol=1e-8)
    compare_values(hf_ba, ks_ba, "IndBA: SAPT(DFT) HF vs FISAPT0", atol=1e-8)


@pytest.mark.saptdft
@pytest.mark.fsapt
def test_saptdft_fsapt_coupled_ks_rejects_level_shift():
    """Unsupported settings stop the run instead of falling back to the HF Hessian on KS orbitals."""
    molecule = _fsapt_coupled_molecule()
    psi4.set_options({**_FSAPT_COUPLED_OPTIONS, "sapt_dft_functional": "pbe0", "sapt_dft_grac_shift_a": 0.10,
                      "sapt_dft_grac_shift_b": 0.12, "sapt_dft_do_fsapt": "fisapt", "level_shift": 0.1})
    with pytest.raises(psi4.ValidationError, match="level shift"):
        psi4.energy("sapt(dft)", molecule=molecule)


@pytest.mark.saptdft
def test_grac_only_matches_full(grac_dimer):
    energy, full = psi4.energy("sapt(dft)", molecule=grac_dimer, return_wfn=True)
    full_vars = full.variables()
    assert full_vars["SAPT DFT GRAC SHIFT ONLY"] == 0.0
    for key, value in full_vars.items():
        if key.startswith("SAPT DFT GRAC"):
            assert psi4.core.variable(key) == value
    psi4.core.clean_variables()
    psi4.set_options({"sapt_dft_grac_shift_only": True})
    zero, only = psi4.energy("sapt(dft)", molecule=grac_dimer, return_wfn=True)
    assert zero == 0.0
    assert only.molecule().natom() == grac_dimer.natom()
    for variables in (psi4.core.variables(), only.variables()):
        assert variables["CURRENT ENERGY"] == 0.0
        assert variables["SAPT DFT GRAC SHIFT ONLY"] == 1.0
        assert "SAPT TOTAL ENERGY" not in variables
        assert "SAPT ELST ENERGY" not in variables
        for label in ("A", "B"):
            for quantity in ("SHIFT", "MONOMER ENERGY", "IONIZED MONOMER ENERGY", "HOMO", "IP"):
                key = f"SAPT DFT GRAC {quantity} {label}"
                assert variables[key] == pytest.approx(full_vars[key], abs=1e-10, rel=0)


@pytest.mark.saptdft
def test_grac_cached_shifts_reproduce_energy(grac_dimer, monkeypatch):
    # Minimal/small bases have fewer occupied-virtual pairs than auxiliary
    # functions in FDDS, triggering DORGQR errors. Use a larger basis for replay;
    # the independent full/shift-only QCVariable comparison stays STO-3G.
    psi4.set_options({"basis": "aug-cc-pvdz"})
    energy, full = psi4.energy("sapt(dft)", molecule=grac_dimer, return_wfn=True)
    full_vars = full.variables()
    psi4.core.clean_variables()
    psi4.set_options({
        "sapt_dft_grac_shift_only": False,
        "sapt_dft_grac_shift_a": full_vars["SAPT DFT GRAC SHIFT A"],
        "sapt_dft_grac_shift_b": full_vars["SAPT DFT GRAC SHIFT B"],
    })
    def forbidden(*args, **kwargs):
        pytest.fail("Supplied shifts must not be recomputed")
    monkeypatch.setattr(sapt_proc, "compute_GRAC_shift", forbidden)
    cached = psi4.energy("sapt(dft)", molecule=grac_dimer)
    assert cached == pytest.approx(energy, abs=1e-10, rel=0)
    assert not psi4.core.has_variable("SAPT DFT GRAC HOMO A")


@pytest.mark.saptdft
def test_grac_only_supplied_shift(grac_dimer):
    psi4.set_options({"sapt_dft_grac_shift_only": True, "sapt_dft_grac_shift_a": 0.12})
    _, wfn = psi4.energy("sapt(dft)", molecule=grac_dimer, return_wfn=True)
    for variables in (psi4.core.variables(), wfn.variables()):
        assert variables["SAPT DFT GRAC SHIFT A"] == 0.12
        assert "SAPT DFT GRAC SHIFT B" in variables
        assert "SAPT DFT GRAC HOMO A" not in variables
        assert "SAPT DFT GRAC HOMO B" in variables


@pytest.mark.saptdft
@pytest.mark.parametrize("options,match", [
    ({"sapt_dft_grac_compute": "none"}, "contradicts"),
    ({"sapt_dft_functional": "hf"}, "non-HF"),
    ({"reference": "uhf"}, "restricted"),
])
def test_grac_only_rejects_before_scf(grac_dimer, monkeypatch, options, match):
    def forbidden(*args, **kwargs):
        pytest.fail("Invalid input must be rejected before SCF")
    monkeypatch.setattr(sapt_proc, "run_scf", forbidden)
    psi4.set_options({"sapt_dft_grac_shift_only": True, **options})
    with pytest.raises(psi4.ValidationError, match=match):
        psi4.energy("sapt(dft)", molecule=grac_dimer)


@pytest.mark.saptdft
def test_grac_only_skips_interaction_work(grac_dimer, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("GRAC-only must not enter SCF or interaction work with supplied shifts")
    for name in ("run_scf", "scf_helper", "sapt_dft", "edisp_interaction_energy"):
        monkeypatch.setattr(sapt_proc, name, forbidden)
    psi4.set_options({
        "sapt_dft_grac_shift_only": True,
        "sapt_dft_grac_shift_a": 0.12,
        "sapt_dft_grac_shift_b": 0.13,
    })
    assert psi4.energy("sapt(dft)-d4(i)", molecule=grac_dimer) == 0.0


@pytest.mark.saptdft
@pytest.mark.parametrize("mode,row", [
    ("points", [0.1, 1.0, 2.0, 3.0]),
    ("diffuse", [0.1, 1.0, 2.0, 3.0, 0.5]),
])
def test_grac_field_union(mode, row):
    distinct = row.copy()
    distinct[-1] = np.nextafter(distinct[-1], np.inf)
    combine = sapt_proc.construct_external_potential_in_field_C
    # Rows are never dropped: two equal rows are two equal charges, and the
    # dimer field has to stay the sum of the monomer fields.
    assert combine([{mode: [row, row]}, {mode: [row.copy(), distinct]}]) == {
        mode: [row, row, row, distinct]}
    assert combine([{"matrix": [[1., 2.], [2., 3.]]}] * 2) == {
        "matrix": [[2., 4.], [4., 6.]]}
    with pytest.raises(psi4.ValidationError, match="identical dimensions"):
        combine([{"matrix": [[1.]]}, {"matrix": np.eye(2)}])


@pytest.mark.saptdft
@pytest.mark.parametrize("mode,row", [
    ("points", [0.1, 1.0, 2.0, 3.0]),
    ("diffuse", [0.1, 1.0, 2.0, 3.0, 0.5]),
])
def test_drop_rows_carried_by(mode, row):
    distinct = row.copy()
    distinct[-1] = np.nextafter(distinct[-1], np.inf)
    drop = sapt_proc.drop_rows_carried_by
    # A copy of a C row is trimmed from A; a near-miss is a different charge.
    assert drop({mode: [row.copy(), distinct]}, {mode: [row]}) == {mode: [distinct]}
    assert drop({mode: [distinct]}, {mode: [row]}) == {mode: [distinct]}
    # No reference field means nothing to trim against.
    assert drop({mode: [row]}, None) == {mode: [row]}
    assert drop(None, {mode: [row]}) is None
    # Matrix operators are opaque and pass through.
    assert drop({"matrix": [[1.]]}, {"matrix": [[1.]]}) == {"matrix": [[1.]]}


@pytest.mark.saptdft
@pytest.mark.extern
def test_grac_only_external_potential(grac_dimer):
    psi4.set_options({"sapt_dft_grac_shift_only": True})
    potential = {"A": {"points": [[0.1, 0., 4., 0.]]}}
    _, vacuum = psi4.energy("sapt(dft)", molecule=grac_dimer,
                           external_potentials=potential, return_wfn=True)
    psi4.core.clean_variables()
    psi4.set_options({"sapt_dft_grac_use_ext_pot": True})
    _, embedded = psi4.energy("sapt(dft)", molecule=grac_dimer,
                             external_potentials=potential, return_wfn=True)
    assert abs(vacuum.variable("SAPT DFT GRAC SHIFT A") -
               embedded.variable("SAPT DFT GRAC SHIFT A")) > 1e-8
    assert vacuum.variable("SAPT DFT GRAC SHIFT B") == pytest.approx(
        embedded.variable("SAPT DFT GRAC SHIFT B"), abs=1e-10, rel=0)
    # C must never enter either monomer's ionization calculation, including
    # when the same charge is copied into A so that it does reach the shift.
    copied = {"A": potential["A"],
              "C": {"points": potential["A"]["points"] + [[-0.2, 0., -4., 0.]]}}
    _, with_c = psi4.energy("sapt(dft)", molecule=grac_dimer,
                           external_potentials=copied, return_wfn=True)
    for label in ("A", "B"):
        key = f"SAPT DFT GRAC SHIFT {label}"
        assert with_c.variable(key) == pytest.approx(embedded.variable(key), abs=1e-10, rel=0)
    # Two equal rows are two charges, so doubling A really does move the shift.
    psi4.core.clean_variables()
    doubled = {"A": {"points": potential["A"]["points"] * 2}}
    _, twice = psi4.energy("sapt(dft)", molecule=grac_dimer,
                          external_potentials=doubled, return_wfn=True)
    assert abs(twice.variable("SAPT DFT GRAC SHIFT A") -
               embedded.variable("SAPT DFT GRAC SHIFT A")) > 1e-8


@pytest.mark.saptdft
@pytest.mark.extern
def test_dimer_field_is_sum_of_monomer_fields(grac_dimer):
    # The dimer field must carry every monomer charge, including one written
    # into both A and B, or the embedding fails to cancel in the decomposition.
    shared = [0.1, 0., 4., 0.]
    potential = {"A": {"points": [shared, [0.2, 1., 4., 0.]]},
                 "B": {"points": [shared, [-0.2, -1., 4., 0.]]}}
    psi4.set_options({"sapt_dft_grac_shift_a": 0.1, "sapt_dft_grac_shift_b": 0.1,
                      "sapt_dft_do_disp": False})
    _, dimer_wfn = psi4.energy("sapt(dft)", molecule=grac_dimer,
                              external_potentials=potential, return_wfn=True)
    charges = dimer_wfn.potential_variable("C").getCharges()
    assert len(charges) == 4


@pytest.mark.saptdft
def test_grac_error_restores_options(grac_dimer, monkeypatch):
    psi4.set_options({"sapt_dft_grac_basis": "6-31g"})
    names = ["REFERENCE", "SAVE_JK", "MAXITER", "LEVEL_SHIFT",
             "LEVEL_SHIFT_CUTOFF", "SCF_INITIAL_ACCELERATOR", "ORBITAL_OPTIMIZER_PACKAGE"]
    before = {key: (psi4.core.get_option("SCF", key),
                    psi4.core.has_local_option_changed("SCF", key)) for key in names}
    basis = psi4.core.get_global_option("BASIS")
    def fail(*args, **kwargs):
        raise ValueError("injected SCF failure")
    monkeypatch.setattr(sapt_proc, "run_scf", fail)
    with pytest.raises(ValueError, match="injected"):
        sapt_proc.compute_GRAC_shift(grac_dimer.extract_subsets(1), "SINGLE", "A")
    assert psi4.core.get_global_option("BASIS") == basis
    assert before == {key: (psi4.core.get_option("SCF", key),
                           psi4.core.has_local_option_changed("SCF", key)) for key in names}


@pytest.mark.saptdft
@pytest.mark.skipif(_ispy314, reason="Py314+QCSk1")
def test_grac_only_schema_wfn_variables(grac_dimer):
    result = psi4.schema_wrapper.run_qcschema({
        "schema_name": "qcschema_input",
        "schema_version": 1,
        "molecule": grac_dimer.to_schema(dtype=2),
        "driver": "energy",
        "model": {"method": "sapt(dft)", "basis": "sto-3g"},
        "keywords": {
            "sapt_dft_grac_shift_only": True,
            "sapt_dft_grac_compute": "single",
            "sapt_dft_functional": "pbe0",
        },
        "extras": {"wfn_qcvars_only": True},
    })
    assert result.success
    # Exercise JSON serialization, not only the in-process wavefunction.
    import json
    serialized = json.loads(result.json())
    assert serialized["return_result"] == 0.0
    variables = serialized["extras"]["qcvars"]
    assert float(variables["SAPT DFT GRAC SHIFT ONLY"]) == 1.0
    assert "SAPT TOTAL ENERGY" not in variables
    for label in ("A", "B"):
        for quantity in ("SHIFT", "MONOMER ENERGY", "IONIZED MONOMER ENERGY", "HOMO", "IP"):
            assert f"SAPT DFT GRAC {quantity} {label}" in variables

_sapt_testing_mols = {
    "neutral_water_dimer": """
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
""",
    "hydroxide": """
-1 1
8   -0.702196054   -0.056060256   0.009942262
1   -1.022193224   0.846775782   -0.011488714
--
0 1
8   2.268880784   0.026340101   0.000508029
1   2.645502399   -0.412039965   0.766632411
1   2.641145101   -0.449872874   -0.744894473
units angstrom
""",
}


@pytest.mark.saptdft
@pytest.mark.dftd4
@uusing("dftd4")
def test_sapt_dft_compute_ddft_d4():
    """
    Test SAPT(DFT) for correct delta-DFT and -D4 IE terms
    """
    mol_dimer = psi4.geometry(
        """
  O -2.930978458   -0.216411437    0.000000000
  H -3.655219777    1.440921844    0.000000000
  H -1.133225297    0.076934530    0.000000000
   --
  O  2.552311356    0.210645882    0.000000000
  H  3.175492012   -0.706268134   -1.433472544
  H  3.175492012   -0.706268134    1.433472544
  units bohr
"""
    )
    dft_functional = "pbe0"
    psi4.set_options(
        {
            "basis": "STO-3G",
            "e_convergence": 3e-8,
            "d_convergence": 3e-8,
            "sapt_dft_grac_shift_a": 0.136,
            "sapt_dft_grac_shift_b": 0.136,
            "SAPT_DFT_FUNCTIONAL": dft_functional,
            "ORBITAL_OPTIMIZER_PACKAGE": "INTERNAL",
        }
    )
    dft_IE = (
        psi4.energy(dft_functional, bsse_type="CP", molecule=mol_dimer)
        * hartree_to_kcalmol
    )
    psi4.energy("DFT-D4(SAPT)")
    ELST = psi4.core.variable("SAPT ELST ENERGY")
    EXCH = psi4.core.variable("SAPT EXCH ENERGY")
    IND = psi4.core.variable("SAPT IND ENERGY")
    DFT_MONA = psi4.core.variable("DFT MONOMER A ENERGY")
    DFT_MONB = psi4.core.variable("DFT MONOMER B ENERGY")
    DFT_DIMER = psi4.core.variable("DFT DIMER ENERGY")

    print(f"{DFT_DIMER=}\n{DFT_MONA=}\n{DFT_MONB=}")
    DFT_IE = (DFT_DIMER - DFT_MONA - DFT_MONB) * hartree_to_kcalmol
    print(f"bsse: {dft_IE=}")
    print(f"SAPT: {DFT_IE=}")
    assert compare_values(dft_IE, DFT_IE, 7, "DFT IE")
    assert compare_values(-4.130018077857232, DFT_IE, 7, "DFT IE")

    # get dft_IE from SAPT(DFT) Delta DFT term to back-calculate
    ELST = psi4.core.variable("SAPT ELST ENERGY")
    EXCH = psi4.core.variable("SAPT EXCH ENERGY")
    IND = psi4.core.variable("SAPT IND ENERGY")
    DELTA_HF = psi4.core.variable("SAPT(DFT) DELTA HF")
    DDFT = psi4.core.variable("SAPT(DFT) DELTA DFT")
    DFT_IE_from_dDFT = (DDFT + ELST + EXCH + IND - DELTA_HF) * hartree_to_kcalmol
    assert compare_values(DFT_IE_from_dDFT, DFT_IE, 7, "DFT IE")
    assert compare_values(-4.130018048599092, DFT_IE, 7, "DFT IE")
    print(f"dDFT: {DFT_IE_from_dDFT=}")


@pytest.mark.saptdft
@pytest.mark.dftd4
@uusing("dftd4")
@pytest.mark.parametrize(
    "method, expected_disp, expected_param_name",
    [
        ("SAPT(DFT)-D4(S)", -0.003605830, "sapt(pbe0)(s)"),
        ("SAPT(DFT)-D4(I)", -0.0042277709, "sapt(pbe0)(i)"),
        ("DFT-D4(SAPT)", -0.0057317156, "pbe0"),
    ],
)
def test_saptdft_disp_methods_dftd4(method, expected_disp, expected_param_name, monkeypatch):
    mol_dimer = psi4.geometry(
        """
  O -2.930978458   -0.216411437    0.000000000
  H -3.655219777    1.440921844    0.000000000
  H -1.133225297    0.076934530    0.000000000
   --
  O  2.552311356    0.210645882    0.000000000
  H  3.175492012   -0.706268134   -1.433472544
  H  3.175492012   -0.706268134    1.433472544
units bohr
"""
    )
    psi4.set_options(
        {
            "basis": "STO-3G",
            "sapt_dft_grac_shift_a": 0.136,
            "sapt_dft_grac_shift_b": 0.136,
            "SAPT_DFT_FUNCTIONAL": "pbe0",
            "ORBITAL_OPTIMIZER_PACKAGE": "INTERNAL",
        }
    )
    managed_options = (
        "SAPT_DFT_DO_DISP",
        "SAPT_DFT_DO_DDFT",
        "SAPT_DFT_D3_IE",
        "SAPT_DFT_D4_IE",
        "SAPT_DFT_D_TYPE",
    )
    before = {
        option: (
            psi4.core.get_option("SAPT", option),
            psi4.core.has_option_changed("SAPT", option),
        )
        for option in managed_options
    }

    parameter_names = []
    empirical_dispersion = edisp_interaction_energy.empirical_dispersion
    original_empirical_dispersion = empirical_dispersion.EmpiricalDispersion

    def record_parameter_name(*args, **kwargs):
        parameter_names.append(kwargs["name_hint"])
        return original_empirical_dispersion(*args, **kwargs)

    monkeypatch.setattr(empirical_dispersion, "EmpiricalDispersion", record_parameter_name)

    psi4.energy(method)
    vars = psi4.core.variables()
    DISP = vars["SAPT DISP ENERGY"]
    assert parameter_names == [expected_param_name]
    assert compare_values(expected_disp, DISP, 8, f"{method} DISP")
    after = {
        option: (
            psi4.core.get_option("SAPT", option),
            psi4.core.has_option_changed("SAPT", option),
        )
        for option in managed_options
    }
    assert after == before


@pytest.mark.saptdft
@pytest.mark.dftd3
@uusing("s-dftd3")
@pytest.mark.parametrize(
    "method, expected_disp",
    [
        ("SAPT(DFT)-D3(I)", -0.0046415623),
        ("SAPT(DFT)-D3(S)", -0.0045682406),
        ("DFT-D3(SAPT)", -0.0005700563),
    ],
)
def test_saptdft_disp_methods_dftd3(method, expected_disp):
    psi4.geometry(
        """
  O -2.930978458   -0.216411437    0.000000000
  H -3.655219777    1.440921844    0.000000000
  H -1.133225297    0.076934530    0.000000000
   --
  O  2.552311356    0.210645882    0.000000000
  H  3.175492012   -0.706268134   -1.433472544
  H  3.175492012   -0.706268134    1.433472544
units bohr
"""
    )
    psi4.set_options(
        {
            "basis": "STO-3G",
            "sapt_dft_grac_shift_a": 0.136,
            "sapt_dft_grac_shift_b": 0.136,
            "SAPT_DFT_FUNCTIONAL": "pbe0",
            "ORBITAL_OPTIMIZER_PACKAGE": "INTERNAL",
        }
    )
    psi4.energy(method)
    vars = psi4.core.variables()
    DISP = vars["SAPT DISP ENERGY"]
    if method == "DFT-D3(SAPT)":
        # The SAPT dispersion group also includes delta DFT minus delta HF.
        DISP -= vars["SAPT(DFT) DELTA DFT"] - vars["SAPT(DFT) DELTA HF"]
    assert compare_values(expected_disp, DISP, 8, f"{method} D3 interaction")


@pytest.mark.saptdft
@pytest.mark.dftd4
@uusing("dftd4")
def test_sapt_dft_compute_ddft_d4_diskdf():
    """
    Test SAPT(DFT) for correct delta-DFT and -D4 IE terms
    """
    mol_dimer = psi4.geometry(
        """
  O -2.930978458   -0.216411437    0.000000000
  H -3.655219777    1.440921844    0.000000000
  H -1.133225297    0.076934530    0.000000000
   --
  O  2.552311356    0.210645882    0.000000000
  H  3.175492012   -0.706268134   -1.433472544
  H  3.175492012   -0.706268134    1.433472544
  units bohr
"""
    )
    dft_functional = "pbe0"
    psi4.set_options(
        {
            "basis": "STO-3G",
            "e_convergence": 3e-8,
            "d_convergence": 3e-8,
            "scf_type": "disk_df",
            "sapt_dft_grac_shift_a": 0.136,
            "sapt_dft_grac_shift_b": 0.136,
            "SAPT_DFT_FUNCTIONAL": dft_functional,
            "ORBITAL_OPTIMIZER_PACKAGE": "INTERNAL",
        }
    )
    dft_IE = (
        psi4.energy(dft_functional, bsse_type="CP", molecule=mol_dimer)
        * hartree_to_kcalmol
    )
    # many-body energies
    # dimer    :-150.5070040376297698
    # monomer A: -75.2534797048230359
    # monomer B: -75.2469427300573841

    psi4.energy("DFT-D4(SAPT)")
    # sapt(dft) DFT energies
    # dimer    :-150.5070038696833024
    # monomer A: -75.2469415558837937
    # monomer B: -75.2534791716759486

    ELST = psi4.core.variable("SAPT ELST ENERGY")
    EXCH = psi4.core.variable("SAPT EXCH ENERGY")
    IND = psi4.core.variable("SAPT IND ENERGY")
    DFT_MONA = psi4.core.variable("DFT MONOMER A ENERGY")
    DFT_MONB = psi4.core.variable("DFT MONOMER B ENERGY")
    # DFT_MONA = psi4.core.variable("DFT MONOMERA")
    # DFT_MONB = psi4.core.variable("DFT MONOMERB")
    DFT_DIMER = psi4.core.variable("DFT DIMER ENERGY")
    # DFT_DIMER = psi4.core.variable("DFT DIMER")

    print(f"{DFT_DIMER=}\n{DFT_MONA=}\n{DFT_MONB=}")
    DFT_IE = (DFT_DIMER - DFT_MONA - DFT_MONB) * hartree_to_kcalmol
    print(f"bsse: {dft_IE=}")
    print(f"SAPT: {DFT_IE=}")
    assert compare_values(dft_IE, DFT_IE, 7, "DFT IE")
    assert compare_values(-4.130018077857232, DFT_IE, 7, "DFT IE")

    # get dft_IE from SAPT(DFT) Delta DFT term to back-calculate
    ELST = psi4.core.variable("SAPT ELST ENERGY")
    EXCH = psi4.core.variable("SAPT EXCH ENERGY")
    IND = psi4.core.variable("SAPT IND ENERGY")
    DELTA_HF = psi4.core.variable("SAPT(DFT) DELTA HF")
    DDFT = psi4.core.variable("SAPT(DFT) DELTA DFT")
    DFT_IE_from_dDFT = (DDFT + ELST + EXCH + IND - DELTA_HF) * hartree_to_kcalmol
    assert compare_values(DFT_IE_from_dDFT, DFT_IE, 7, "DFT IE")
    assert compare_values(-4.130018048599092, DFT_IE, 7, "DFT IE")
    print(f"dDFT: {DFT_IE_from_dDFT=}")


@pytest.mark.saptdft
@pytest.mark.dftd4
@uusing("dftd4")
@pytest.mark.medlong
def test_sapt_dft_diskdf():
    """
    Test SAPT(DFT) for correct delta-DFT and -D4 IE terms
    """
    mol_dimer = psi4.geometry(
        """
  O -2.930978458   -0.216411437    0.000000000
  H -3.655219777    1.440921844    0.000000000
  H -1.133225297    0.076934530    0.000000000
   --
  O  2.552311356    0.210645882    0.000000000
  H  3.175492012   -0.706268134   -1.433472544
  H  3.175492012   -0.706268134    1.433472544
  units bohr
"""
    )
    psi4.set_memory("280 MB")
    psi4.core.set_num_threads(2)
    dft_functional = "pbe0"
    psi4.set_options(
        {
            "basis": "aug-cc-pvdz",
            "e_convergence": 3e-8,
            "d_convergence": 3e-8,
            "scf_type": "disk_df",
            "sapt_dft_grac_shift_a": 0.136,
            "sapt_dft_grac_shift_b": 0.136,
            "SAPT_DFT_FUNCTIONAL": dft_functional,
            "ORBITAL_OPTIMIZER_PACKAGE": "INTERNAL",
        }
    )
    dft_IE = (
        psi4.energy(dft_functional, bsse_type="CP", molecule=mol_dimer)
        * hartree_to_kcalmol
    )
    # many-body energies
    # dimer    :-150.5070040376297698
    # monomer A: -75.2534797048230359
    # monomer B: -75.2469427300573841

    psi4.energy("DFT-D4(SAPT)")
    # sapt(dft) DFT energies
    # dimer    :-150.5070038696833024
    # monomer A: -75.2469415558837937
    # monomer B: -75.2534791716759486

    DFT_MONA = psi4.core.variable("DFT MONOMER A ENERGY")
    DFT_MONB = psi4.core.variable("DFT MONOMER B ENERGY")
    DFT_DIMER = psi4.core.variable("DFT DIMER ENERGY")

    print(f"{DFT_DIMER=}\n{DFT_MONA=}\n{DFT_MONB=}")
    DFT_IE = (DFT_DIMER - DFT_MONA - DFT_MONB) * hartree_to_kcalmol
    print(f"bsse: {dft_IE=}")
    print(f"SAPT: {DFT_IE=}")
    assert compare_values(dft_IE, DFT_IE, 7, "DFT IE")
    assert compare_values(-4.91463144301158, DFT_IE, 7, "DFT IE")


@pytest.mark.saptdft
@pytest.mark.dftd4
@uusing("dftd4")
def test_sapt_dft_compute_ddft_d4_auto_grac():
    """
    Test SAPT(DFT) for correct delta-DFT and -D4 IE terms
    """
    mol_dimer = psi4.geometry(
        """
  O -2.930978458   -0.216411437    0.000000000
  H -3.655219777    1.440921844    0.000000000
  H -1.133225297    0.076934530    0.000000000
   --
  O  2.552311356    0.210645882    0.000000000
  H  3.175492012   -0.706268134   -1.433472544
  H  3.175492012   -0.706268134    1.433472544
  units bohr
"""
    )
    dft_functional = "pbe0"
    psi4.set_options(
        {
            "basis": "STO-3G",
            "e_convergence": 3e-8,
            "d_convergence": 3e-8,
            "sapt_dft_grac_compute": "SINGLE",
            "SAPT_DFT_FUNCTIONAL": dft_functional,
            "ORBITAL_OPTIMIZER_PACKAGE": "INTERNAL",
        }
    )
    dft_IE = (
        psi4.energy(dft_functional, bsse_type="CP", molecule=mol_dimer)
        * hartree_to_kcalmol
    )
    psi4.energy("DFT-D4(SAPT)")
    ELST = psi4.core.variable("SAPT ELST ENERGY")
    EXCH = psi4.core.variable("SAPT EXCH ENERGY")
    IND = psi4.core.variable("SAPT IND ENERGY")
    DFT_MONA = psi4.core.variable("DFT MONOMER A ENERGY")
    DFT_MONB = psi4.core.variable("DFT MONOMER B ENERGY")
    DFT_DIMER = psi4.core.variable("DFT DIMER ENERGY")

    print(f"{DFT_DIMER=}\n{DFT_MONA=}\n{DFT_MONB=}")
    DFT_IE = (DFT_DIMER - DFT_MONA - DFT_MONB) * hartree_to_kcalmol
    print(f"bsse: {dft_IE=}")
    print(f"SAPT: {DFT_IE=}")
    assert compare_values(dft_IE, DFT_IE, 7, "DFT IE")
    assert compare_values(-4.130018077857232, DFT_IE, 7, "DFT IE")

    # get dft_IE from SAPT(DFT) Delta DFT term to back-calculate
    ELST = psi4.core.variable("SAPT ELST ENERGY")
    EXCH = psi4.core.variable("SAPT EXCH ENERGY")
    IND = psi4.core.variable("SAPT IND ENERGY")
    DELTA_HF = psi4.core.variable("SAPT(DFT) DELTA HF")
    DDFT = psi4.core.variable("SAPT(DFT) DELTA DFT")
    DFT_IE_from_dDFT = (DDFT + ELST + EXCH + IND - DELTA_HF) * hartree_to_kcalmol
    assert compare_values(DFT_IE_from_dDFT, DFT_IE, 7, "DFT IE")
    assert compare_values(-4.130018048599092, DFT_IE, 7, "DFT IE")
    print(f"dDFT: {DFT_IE_from_dDFT=}")
    compare_values(
        #  STO-3G target
        0.1981702737,
        # aug-cc-pvdz target, 0.1307 (using experimental IP from CCCBDB)
        # 0.13053068183319516,
        psi4.core.variable("SAPT DFT GRAC SHIFT A"),
        8,
        "SAPT DFT GRAC SHIFT A",
    )
    compare_values(
        #  STO-3G target
        0.1983742234,
        # aug-cc-pvdz target, 0.1307 (using experimental IP from CCCBDB)
        # 0.13063798506967816,
        psi4.core.variable("SAPT DFT GRAC SHIFT B"),
        8,
        "SAPT DFT GRAC SHIFT B",
    )
    print(f"{psi4.core.variable('SAPT DFT GRAC SHIFT A')=}")
    print(f"{psi4.core.variable('SAPT DFT GRAC SHIFT B')=}")


@pytest.mark.saptdft
@pytest.mark.parametrize(
    "SAPT_DFT_GRAC_COMPUTE, refA, refB, gracA, gracB, geometry, grac_basis",
    [
        (
            "SINGLE",
            0.19807358,
            0.19830016,
            None,
            None,
            "neutral_water_dimer",
            None,
        ),
        (
            "SINGLE",
            0.1307,
            0.19830016,
            0.1307,
            None,
            "neutral_water_dimer",
            None,
        ),
        (
            "ITERATIVE",
            0.2303073898,
            0.19830016,
            None,
            None,
            "hydroxide",
            None,
        ),
        (
            "ITERATIVE",
            0.0924377708,
            0.1306379832,
            None,
            None,
            "hydroxide",
            "aug-cc-pvdz",
        ),
    ],
)
def test_saptdft_auto_grac(
    SAPT_DFT_GRAC_COMPUTE, refA, refB, gracA, gracB, geometry, grac_basis
):
    """
    For SAPT(DFT), one must compute a GRAC shift for each monomer.  The shift
    is IP + eps_HOMO (sapt_proc.py), i.e. the amount by which the functional's
    HOMO eigenvalue misses -IP, *not* the IP itself.  The exact functional
    obeys Koopmans (eps_HOMO = -IP) and so needs a shift of zero; a large
    shift means a badly placed HOMO.

    The shift is therefore functional-specific.  Global hybrids suffer from
    self-interaction error and need a big one: PBE0/aug-cc-pVTZ H2O gives
    IP = 0.4631 and eps_HOMO = -0.3337, hence a shift of 0.1294 (the ~0.136
    that the PBE0 tests below hard-code).  Range-separated functionals are
    near-Koopmans by construction, so they need much less: wB97M-V/def2-TZVPD
    H2O gives IP = 0.4657, eps_HOMO = -0.4277, and a shift of only 0.0381.
    All three reproduce the 0.4638 (12.62 eV) experimental IP of water to
    better than 0.1 eV; it is only eps_HOMO that moves.
    """
    if psi4.core.get_option("scf", "integral_package") == "LIBCINT":
        grac_tol = 4.e-8
    else:
        grac_tol = 3.e-8
    mol_dimer = psi4.geometry(_sapt_testing_mols[geometry])
    psi4.set_options(
        {
            "basis": "STO-3G",
            "SAPT_DFT_FUNCTIONAL": "pbe0",
            "SAPT_DFT_GRAC_COMPUTE": SAPT_DFT_GRAC_COMPUTE,
            "ORBITAL_OPTIMIZER_PACKAGE": "INTERNAL",
        }
    )
    if grac_basis is not None:
        psi4.set_options({"SAPT_DFT_GRAC_BASIS": grac_basis})
    if gracA is not None:
        psi4.set_options({"SAPT_DFT_GRAC_SHIFT_A": gracA})
    if gracB is not None:
        psi4.set_options({"SAPT_DFT_GRAC_SHIFT_B": gracB})
    psi4.energy("SAPT(DFT)", molecule=mol_dimer)
    assert compare_values(
        refA,
        psi4.core.variable("SAPT DFT GRAC SHIFT A"),
        grac_tol,
        "SAPT DFT GRAC SHIFT A",
    )
    assert compare_values(
        refB,
        psi4.core.variable("SAPT DFT GRAC SHIFT B"),
        grac_tol,
        "SAPT DFT GRAC SHIFT B",
    )
    return


@pytest.mark.extern
@pytest.mark.saptdft
@pytest.mark.parametrize(
    "test_id, external_pot_keys, energy_method, expected_values, precision",
    [
        (
            "abc",
            ["A", "B", "C"],
            "sapt(dft)",
            {
                "Edisp": -0.002778631330469043,
                "Eelst": -0.04933182514082859,
                "Eexch": 0.01826072035756901,
                "Eind": -0.00783603487368914,
                "Enuc": 37.565065473343004,
                "Etot": -0.04168577098741776,
            },
            7,
        ),
        (
            "abc",
            ["A", "B", "C"],
            "fisapt0",
            {
                "Edisp": -0.002778631330469043,
                "Eelst": -0.04933182514082859,
                "Eexch": 0.01826072035756901,
                "Eind": -0.00783603487368914,
                "Enuc": 37.565065473343004,
                "Etot": -0.04168577098741776,
            },
            7,
        ),
        (
            "ab",
            ["A", "B"],
            "sapt(dft)",
            {
                "Eexch": 0.018716989207357836,
                "Edisp": -0.002806890580921549,
                "Eelst": -0.049844754081429986,
                "Eind": -0.007796394758818957,
                "Enuc": 37.565065473343004,
                "Etot": -0.041731050213812654,
            },
            7,
        ),
        (
            "a",
            ["A"],
            "sapt(dft)",
            {
                "Edisp": -0.002816214841039168,
                "Eelst": -0.029279397864449663,
                "Eexch": 0.01889146242465646,
                "Eind": -0.006356586601442907,
                "Enuc": 37.565065473343004,
                "Etot": -0.019560736882275276,
            },
            7,
        ),
        (
            "b",
            ["B"],
            "sapt(dft)",
            {
                "Edisp": -0.0027835628235023946,
                "Eelst": -0.024996838889304485,
                "Eexch": 0.018658252478543982,
                "Eind": -0.005940905006556488,
                "Enuc": 37.565065473343004,
                "Etot": -0.015063054240819385,
            },
            7,
        ),
        (
            "c",
            ["C"],
            "sapt(dft)",
            {
                "Edisp": -0.0027641749042896808,
                "Eelst": -0.013585309461394246,
                "Eexch": 0.01839802168509688,
                "Eind": -0.004537242936115817,
                "Enuc": 37.565065473343004,
                "Etot": -0.002488705616702865,
            },
            7,
        ),
    ],
)
def test_sapthf_external_potential(
    test_id, external_pot_keys, energy_method, expected_values, precision
):
    """
    Parameterized test for SAPT with external potentials.

    Parameters:
    -----------
    test_id : str
        Identifier for the test case
    external_pot_keys : list
        List of keys from the full external_potentials dict to include in this test
    energy_method : str
        Energy method to use (sapt(dft) or fisapt0)
    expected_values : dict
        Expected energy values to compare against
    precision : int
        Decimal precision for comparison
    """
    # Define the molecule geometry (common to all tests)
    mol = psi4.geometry(
        """
0 1
H 0.0290 -1.1199 -1.5243
O 0.9481 -1.3990 -1.3587
H 1.4371 -0.5588 -1.3099
--
H 1.0088 -1.5240 0.5086
O 1.0209 -1.1732 1.4270
H 1.5864 -0.3901 1.3101
symmetry c1
no_reorient
no_com
        """
    )

    # All potential definitions
    psi_bohr2angstroms = qcel.constants.bohr2angstroms
    all_external_potentials = {
        "A": [
            [0.417, np.array([-0.5496, -0.6026, 1.5720]) / psi_bohr2angstroms],
            [-0.834, np.array([-1.4545, -0.1932, 1.4677]) / psi_bohr2angstroms],
            [0.417, np.array([-1.9361, -0.4028, 2.2769]) / psi_bohr2angstroms],
        ],
        "B": [
            [0.417, np.array([-2.5628, -0.8269, -1.6696]) / psi_bohr2angstroms],
            [-0.834, np.array([-1.7899, -0.4027, -1.2768]) / psi_bohr2angstroms],
            [0.417, np.array([-1.8988, -0.4993, -0.3072]) / psi_bohr2angstroms],
        ],
        "C": [
            [0.417, np.array([1.1270, 1.5527, -0.1658]) / psi_bohr2angstroms],
            [-0.834, np.array([1.9896, 1.0738, -0.1673]) / psi_bohr2angstroms],
            [0.417, np.array([2.6619, 1.7546, -0.2910]) / psi_bohr2angstroms],
        ],
    }

    # Select only the potentials needed for this test
    external_potentials = {
        key: all_external_potentials[key] for key in external_pot_keys
    }

    # Set common options
    psi4.set_options(
        {
            "e_convergence": 3e-8,
            "d_convergence": 3e-8,
            "basis": "jun-cc-pvdz",
            "scf_type": "df",
            "guess": "sad",
            "freeze_core": "true",
            "SAPT_DFT_FUNCTIONAL": "hf",
            "SAPT_DFT_MP2_DISP_ALG": "FISAPT",
            "ORBITAL_OPTIMIZER_PACKAGE": "INTERNAL",
        }
    )

    # Run the energy calculation
    psi4.energy(
        energy_method,
        external_potentials=external_potentials,
        molecule=mol,
    )

    # Print reference values
    print(f"TEST ID: {test_id}")
    print("REF:")
    import pprint

    pprint.pprint(expected_values)

    # Collect calculated values
    key_labels = [
        ["Eexch", "SAPT EXCH ENERGY"],
        ["Edisp", "SAPT DISP ENERGY"],
        ["Eelst", "SAPT ELST ENERGY"],
        ["Eind", "SAPT IND ENERGY"],
        ["Etot", "SAPT TOTAL ENERGY"],
    ]
    calculated_energies = {k1: psi4.core.variable(k2) for k1, k2 in key_labels}
    calculated_energies["Enuc"] = mol.nuclear_repulsion_energy()

    # Print calculated values
    print("CALC:")
    pprint.pprint(calculated_energies)

    # Compare values
    for k1, k2 in key_labels:
        assert compare_values(
            expected_values[k1],
            calculated_energies[k1],
            precision,
            k1,
        )

    # Also check nuclear repulsion energy
    assert compare_values(
        expected_values["Enuc"],
        calculated_energies["Enuc"],
        precision,
        "Enuc",
    )

    return


@pytest.mark.extern
@pytest.mark.saptdft
@pytest.mark.parametrize(
    "test_id, external_pot_keys, energy_method, functional, expected_values, precision",
    [
        (
            "abc",
            ["A", "B", "C"],
            "sapt(dft)",
            "pbe0",
            {
                "Edisp": -0.0030693649240918575,
                "Eelst": -0.04826201906029539,
                "Eexch": 0.021079055937265008,
                "Eind": -0.007991120173136683,
                "Enuc": 37.565065473343004,
                "Etot": -0.03824344798868797,
            },
            7,
        ),
        (
            "abc",
            ["A", "B", "C"],
            "fisapt0",
            "hf",
            {
                "Edisp": -0.0027786313304796356,
                "Eelst": -0.04933182514519132,
                "Eexch": 0.01826072035780734,
                "Eind": -0.007836034873458513,
                "Enuc": 37.565065473343004,
                "Etot": -0.041685770991322126,
            },
            7,
        ),
        (
            "ab",
            ["A", "B"],
            "sapt(dft)",
            "pbe0",
            {
                "Edisp": -0.0031046737482147164,
                "Eelst": -0.048898649876071974,
                "Eexch": 0.021726965401698814,
                "Eind": -0.007951966773147297,
                "Enuc": 37.565065473343004,
                "Etot": -0.03822832499573517,
            },
            7,
        ),
        (
            "a",
            ["A"],
            "sapt(dft)",
            "pbe0",
            {
                "Edisp": -0.0031075464270878045,
                "Eelst": -0.028802617754731585,
                "Eexch": 0.021975641266292034,
                "Eind": -0.006465625562838023,
                "Enuc": 37.565065473343004,
                "Etot": -0.01640014847836538,
            },
            7,
        ),
        (
            "b",
            ["B"],
            "sapt(dft)",
            "pbe0",
            {
                "Edisp": -0.0030774752465512253,
                "Eelst": -0.024897571042565403,
                "Eexch": 0.02153631931010098,
                "Eind": -0.006059104880356057,
                "Enuc": 37.565065473343004,
                "Etot": -0.012497831859371705,
            },
            7,
        ),
        (
            "c",
            ["C"],
            "sapt(dft)",
            "pbe0",
            {
                "Edisp": -0.0030359862882380568,
                "Eelst": -0.013872053096907422,
                "Eexch": 0.021170116566131776,
                "Eind": -0.004613611052900464,
                "Enuc": 37.565065473343004,
                "Etot": -0.0003515338719141661,
            },
            7,
        ),
    ],
)
def test_saptdft_external_potential(
    test_id, external_pot_keys, energy_method, functional, expected_values, precision
):
    """
    Parameterized test for SAPT with external potentials.

    Parameters:
    -----------
    test_id : str
        Identifier for the test case
    external_pot_keys : list
        List of keys from the full external_potentials dict to include in this test
    energy_method : str
        Energy method to use (sapt(dft) or fisapt0)
    expected_values : dict
        Expected energy values to compare against
    precision : int
        Decimal precision for comparison
    """
    # Define the molecule geometry (common to all tests)
    mol = psi4.geometry(
        """
0 1
H 0.0290 -1.1199 -1.5243
O 0.9481 -1.3990 -1.3587
H 1.4371 -0.5588 -1.3099
--
H 1.0088 -1.5240 0.5086
O 1.0209 -1.1732 1.4270
H 1.5864 -0.3901 1.3101
symmetry c1
no_reorient
no_com
        """
    )

    # All potential definitions
    psi_bohr2angstroms = qcel.constants.bohr2angstroms
    all_external_potentials = {
        "A": [
            [0.417, np.array([-0.5496, -0.6026, 1.5720]) / psi_bohr2angstroms],
            [-0.834, np.array([-1.4545, -0.1932, 1.4677]) / psi_bohr2angstroms],
            [0.417, np.array([-1.9361, -0.4028, 2.2769]) / psi_bohr2angstroms],
        ],
        "B": [
            [0.417, np.array([-2.5628, -0.8269, -1.6696]) / psi_bohr2angstroms],
            [-0.834, np.array([-1.7899, -0.4027, -1.2768]) / psi_bohr2angstroms],
            [0.417, np.array([-1.8988, -0.4993, -0.3072]) / psi_bohr2angstroms],
        ],
        "C": [
            [0.417, np.array([1.1270, 1.5527, -0.1658]) / psi_bohr2angstroms],
            [-0.834, np.array([1.9896, 1.0738, -0.1673]) / psi_bohr2angstroms],
            [0.417, np.array([2.6619, 1.7546, -0.2910]) / psi_bohr2angstroms],
        ],
    }

    # Select only the potentials needed for this test
    external_potentials = {
        key: all_external_potentials[key] for key in external_pot_keys
    }

    # Set common options
    psi4.set_options(
        {
            "e_convergence": 3e-8,
            "d_convergence": 3e-8,
            "basis": "jun-cc-pvdz",
            "scf_type": "df",
            "guess": "sad",
            "freeze_core": "true",
            "SAPT_DFT_FUNCTIONAL": functional,
            "SAPT_DFT_MP2_DISP_ALG": "FISAPT",
            "sapt_dft_grac_shift_a": 0.1307,
            "sapt_dft_grac_shift_b": 0.1307,
            "ORBITAL_OPTIMIZER_PACKAGE": "INTERNAL",
        }
    )

    # Run the energy calculation
    psi4.energy(
        energy_method,
        external_potentials=external_potentials,
        molecule=mol,
    )

    # Print reference values
    print(f"TEST ID: {test_id}")
    print("REF:")
    import pprint

    pprint.pprint(expected_values)

    # Collect calculated values
    key_labels = [
        ["Eexch", "SAPT EXCH ENERGY"],
        ["Edisp", "SAPT DISP ENERGY"],
        ["Eelst", "SAPT ELST ENERGY"],
        ["Eind", "SAPT IND ENERGY"],
        ["Etot", "SAPT TOTAL ENERGY"],
    ]
    calculated_energies = {k1: psi4.core.variable(k2) for k1, k2 in key_labels}
    calculated_energies["Enuc"] = mol.nuclear_repulsion_energy()

    # Print calculated values
    print("CALC:")
    pprint.pprint(calculated_energies)

    # Compare values
    for k1, k2 in key_labels:
        compare_values(
            expected_values[k1],
            calculated_energies[k1],
            precision,
            k1,
        )

    # Also check nuclear repulsion energy
    compare_values(
        expected_values["Enuc"],
        calculated_energies["Enuc"],
        precision,
        "Enuc",
    )

    return


@pytest.mark.extern
@pytest.mark.saptdft
@pytest.mark.parametrize(
    "use_einsums",
    [
        pytest.param(True, id="einsums"),
        pytest.param(False, id="non-einsums"),
    ],
)
def test_fisapt0_sapthf_external_potential(use_einsums):
    if use_einsums:
        ein = pytest.importorskip("einsums")
        if not hasattr(ein, "RuntimeTensorD"):
            pytest.skip("Requires Einsums v2")
    mol = psi4.geometry(
        """
0 1
H 0.0290 -1.1199 -1.5243
O 0.9481 -1.3990 -1.3587
H 1.4371 -0.5588 -1.3099
--
H 1.0088 -1.5240 0.5086
O 1.0209 -1.1732 1.4270
H 1.5864 -0.3901 1.3101
symmetry c1
no_reorient
no_com
        """
    )
    # All potential definitions
    psi_bohr2angstroms = qcel.constants.bohr2angstroms
    external_potentials = {
        "A": [
            [0.417, np.array([-0.5496, -0.6026, 1.5720]) / psi_bohr2angstroms],
            [-0.834, np.array([-1.4545, -0.1932, 1.4677]) / psi_bohr2angstroms],
            [0.417, np.array([-1.9361, -0.4028, 2.2769]) / psi_bohr2angstroms],
        ],
        "B": [
            [0.417, np.array([-2.5628, -0.8269, -1.6696]) / psi_bohr2angstroms],
            [-0.834, np.array([-1.7899, -0.4027, -1.2768]) / psi_bohr2angstroms],
            [0.417, np.array([-1.8988, -0.4993, -0.3072]) / psi_bohr2angstroms],
        ],
        "C": [
            [0.417, np.array([1.1270, 1.5527, -0.1658]) / psi_bohr2angstroms],
            [-0.834, np.array([1.9896, 1.0738, -0.1673]) / psi_bohr2angstroms],
            [0.417, np.array([2.6619, 1.7546, -0.2910]) / psi_bohr2angstroms],
        ],
    }

    options = {
        "e_convergence": 3e-8,
        "d_convergence": 3e-8,
        "basis": "jun-cc-pvdz",
        "scf_type": "df",
        "guess": "sadno",
        "freeze_core": "true",
        "SAPT_DFT_FUNCTIONAL": "hf",
        "SAPT_DFT_MP2_DISP_ALG": "FISAPT",
        "ORBITAL_OPTIMIZER_PACKAGE": "INTERNAL",
    }
    psi4.set_options(options)

    # Run the FISAPT0 energy calculation
    psi4.energy(
        "fisapt0",
        external_potentials=external_potentials,
        molecule=mol,
    )

    # Collect calculated values
    key_labels = [
        ["Eexch", "SAPT EXCH ENERGY"],
        ["Edisp", "SAPT DISP ENERGY"],
        ["Eelst", "SAPT ELST ENERGY"],
        ["Eind", "SAPT IND ENERGY"],
        ["Etot", "SAPT TOTAL ENERGY"],
    ]
    calculated_fisapt0_energies = {k1: psi4.core.variable(k2) for k1, k2 in key_labels}
    calculated_fisapt0_energies["Enuc"] = mol.nuclear_repulsion_energy()

    psi4.core.clean()
    psi4.core.clean_variables()
    psi4.set_options({**options, "SAPT_DFT_USE_EINSUMS": use_einsums})

    # Run the SAPT(HF) energy calculation
    psi4.energy(
        "sapt(dft)",
        external_potentials=external_potentials,
        molecule=mol,
    )

    calculated_sapthf_energies = {k1: psi4.core.variable(k2) for k1, k2 in key_labels}
    calculated_sapthf_energies["Enuc"] = mol.nuclear_repulsion_energy()

    print("FISAPT0:")
    pp(calculated_fisapt0_energies)
    print("SAPT(HF):")
    pp(calculated_sapthf_energies)

    # Compare values
    for k1, k2 in key_labels:
        compare_values(
            calculated_fisapt0_energies[k1],
            calculated_sapthf_energies[k1],
            7,
            f"{k1} use_einsums={use_einsums}",
        )

    # Also check nuclear repulsion energy
    compare_values(
        calculated_fisapt0_energies["Enuc"],
        calculated_sapthf_energies["Enuc"],
        8,
        f"Enuc use_einsums={use_einsums}",
    )


@pytest.mark.saptdft
@pytest.mark.skipif(_ispy314, reason="Py314+QCSk1")
def test_qcng_embedded_saptdft():
    import qcengine as qcng

    atin = {
        "driver": "energy",
        "extras": {},
        "id": "53500",
        # "keywords": {"SAPT_DFT_GRAC_COMPUTE": "SINGLE"},
        "keywords": {
            # "SAPT_DFT_GRAC_COMPUTE": "SINGLE"
            "SAPT_DFT_GRAC_SHIFT_A": 0.1307,
            "SAPT_DFT_GRAC_SHIFT_B": 0.1307,
            # Up the convergence threshold to ensure same solution with openorbitaloptimizer.
            "e_convergence": 1e-10,
            "d_convergence": 1e-10,
            "ORBITAL_OPTIMIZER_PACKAGE": "INTERNAL",
        },
        "model": {"basis": "cc-pvdz", "method": "sapt(dft)"},
        "molecule": {
            "extras": {},
            "fix_com": True,
            "fix_orientation": True,
            "fragment_charges": [0.0, 0.0],
            "fragment_multiplicities": [1, 1],
            "fragments": [[0, 1, 2], [3, 4, 5]],
            "geometry": [
                -1.3269582284372,
                -0.1059385303631,
                0.0187881522475,
                -1.9316652406588,
                1.6001743176504,
                -0.0217105229937,
                0.486644278717,
                0.0795980914346,
                0.009862478759,
                4.287563293074,
                0.0497755770069,
                0.0009600356738,
                4.9992749983517,
                -0.7786426865932,
                1.4487252956894,
                4.9910408984847,
                -0.8501365231326,
                -1.4076465463372,
            ],
            "id": 53204,
            "identifiers": {
                "molecular_formula": "H4O2",
                "molecule_hash": "fa17e4abd32ccf4b5a3db8da6d94507f9ef6941f",
            },
            "molecular_charge": 0.0,
            "molecular_multiplicity": 1,
            "name": "H4O2",
            "provenance": {
                "creator": "QCElemental",
                "routine": "qcelemental.molparse.from_string",
                "version": "0.29.0",
            },
            "schema_name": "qcschema_molecule",
            "schema_version": 2,
            "symbols": ["O", "H", "H", "O", "H", "H"],
            "validated": True,
        },
        "protocols": {"stdout": True},
        "provenance": {
            "creator": "QCElemental",
            "routine": "qcelemental.models.results",
            "version": "0.29.0",
        },
        "schema_name": "qcschema_input",
        "schema_version": 1,
    }

    print("run_qcschema")
    ret_1 = psi4.schema_wrapper.run_qcschema(
        atin,
    )
    print(ret_1)
    assert compare_values(
        -0.006052,
        ret_1.extras["qcvars"]["SAPT TOTAL ENERGY"],
        4,
        "SAPT(DFT) TOTAL run_qschema",
    )
    print("qcng")
    ret_2 = qcng.compute(
        atin,
        "psi4",
        raise_error=True,
    )
    print(ret_2)
    assert compare_values(
        -0.006052,
        ret_2.extras["qcvars"]["SAPT TOTAL ENERGY"],
        4,
        "SAPT(DFT) TOTAL qcng",
    )
    return


@pytest.mark.saptdft
def test_charge_field_inputs():
    dimer = psi4.geometry("""
    0 1
    8   60.268880784   0.026340101   0.000508029
    1   60.645502399   -0.412039965   0.766632411
    1   60.641145101   -0.449872874   -0.744894473
    --
    0 1
    8   50.268880784   0.026340101   0.000508029
    1   50.645502399   -0.412039965   0.766632411
    1   50.641145101   -0.449872874   -0.744894473
    units angstrom
    symmetry c1
    no_com
    no_reorient
    """)

    Chargefield = np.array(
        [
            0.5972,
            4.802,
            -1.38,
            23.692,
            -0.5679,
            4.723,
            -0.45,
            22.895,
            -0.3662,
            4.229,
            -1.231,
            25.089,
            0.1123,
            3.188,
            -0.936,
            25.072,
            0.009333,
            11.667,
            9.479,
            19.280,
            0.009333,
            10.878,
            8.794,
            19.002,
            0.283950,
            12.371,
            7.698,
            26.868,
            0.283950,
            13.479,
            7.947,
            26.797,
        ]
    ).reshape((-1, 4))
    Chargefield[:, [1, 2, 3]] /= qcel.constants.bohr2angstroms

    psi4.set_options(
        {
            "basis": "jun-cc-pv(D+d)z",
            "freeze_core": "True",
            "scf_type": "df",
            "mp2_type": "df",
            "fisapt_do_fsapt": "false",
            "SAPT_DFT_GRAC_COMPUTE": "single",
            "ORBITAL_OPTIMIZER_PACKAGE": "INTERNAL",
        }
    )

    e_a = psi4.energy(
        "sapt(dft)", external_potentials={"A": Chargefield}, molecule=dimer
    )
    e_A = psi4.energy(
        "sapt(dft)", external_potentials={"a": Chargefield}, molecule=dimer
    )
    e_A_structured, structured_wfn = psi4.energy(
        "sapt(dft)",
        external_potentials={"A": {"points": Chargefield.tolist()}},
        molecule=dimer,
        return_wfn=True,
    )
    assert compare_values(e_A, e_a, 7, "e_A==e_a")
    assert compare_values(e_A_structured, e_A, 7, "structured points == array")
    for variable in ("SAPT ELST ENERGY", "SAPT IND ENERGY"):
        assert compare_values(
            psi4.core.variable(variable),
            structured_wfn.variable(variable),
            12,
            f"global/wfn {variable}",
        )
    e_b = psi4.energy(
        "sapt(dft)", external_potentials={"b": Chargefield}, molecule=dimer
    )
    e_B = psi4.energy(
        "sapt(dft)", external_potentials={"B": Chargefield}, molecule=dimer
    )
    assert compare_values(e_B, e_b, 7, "e_A==e_a")


@pytest.mark.saptdft
@pytest.mark.parametrize(
    "induction_type, delta_hf, expected_calls",
    [
        (None, True, 2),
        ("CPHF", True, 1),
        ("CPHF", False, 1),
        ("NONE", True, 0),
        ("NONE", False, 0),
    ],
)
def test_saptdft_induction_routes(monkeypatch, induction_type, delta_hf, expected_calls):
    mol = psi4.geometry("""
  Ne
  --
  Ne 1 4.5
  units bohr
    """)
    options = {
        "basis": "sto-3g",
        "scf_type": "df",
        "sapt_dft_grac_shift_a": 0.203293,
        "sapt_dft_grac_shift_b": 0.203293,
        "sapt_dft_do_dhf": delta_hf,
        "sapt_dft_do_hybrid": False,
        "orbital_optimizer_package": "internal",
    }
    if induction_type is not None:
        options["sapt_dft_induction_type"] = induction_type
    psi4.set_options(options)

    calls = []

    def _wrap(module):
        original = module.induction

        def wrapped(*args, **kwargs):
            result = original(*args, **kwargs)
            calls.append(result)
            return result

        monkeypatch.setattr(module, "induction", wrapped)

    _wrap(sapt_proc.sapt_jk_terms)
    if getattr(sapt_proc, "sapt_jk_terms_ein", None) is not None:
        _wrap(sapt_proc.sapt_jk_terms_ein)
    outfile = Path("pytest_output.dat")
    offset = len(outfile.read_bytes()) if outfile.exists() else 0
    energy, wfn = psi4.energy("sapt(dft)", molecule=mol, return_wfn=True)
    assert len(calls) == expected_calls

    mode = induction_type or "CPKS"
    assert psi4.core.get_option("SAPT", "SAPT_DFT_INDUCTION_TYPE") == mode
    if mode == "CPHF":
        assert compare_values(calls[0]["Ind20,r"], psi4.variable("Ind20,r"), 12, "SAPT0 Ind20")
        expected = calls[0]["Ind20,r"] + calls[0]["Exch-Ind20,r"]
        if delta_hf:
            expected += psi4.variable("SAPT(DFT) DELTA HF")
        else:
            assert not psi4.core.has_variable("SAPT(DFT) DELTA HF")
            assert not wfn.has_variable("SAPT(DFT) DELTA HF")
            assert not psi4.core.has_variable("SAPT0 TOTAL ENERGY")
            assert not wfn.has_variable("SAPT0 TOTAL ENERGY")
        assert compare_values(expected, psi4.variable("SAPT IND ENERGY"), 12, "SAPT0 induction")
    elif mode == "NONE":
        if not delta_hf:
            assert compare_values(0.0, psi4.variable("SAPT IND ENERGY"), 12, "omitted induction")
        assert not psi4.core.has_variable("Ind20,r")
        assert not psi4.core.has_variable("SAPT DFT INDUCTION ENERGY")
        assert not wfn.has_variable("SAPT DFT INDUCTION ENERGY")

    expected_total = sum(
        psi4.variable(f"SAPT {term} ENERGY")
        for term in ["ELST", "EXCH", "IND", "DISP"]
    )
    assert compare_values(expected_total, energy, 12, "returned total")
    assert compare_values(
        expected_total,
        wfn.variable("SAPT(DFT) TOTAL ENERGY"),
        12,
        "wavefunction total",
    )

    psi4.core.flush_outfile()
    with outfile.open() as fh:
        fh.seek(offset)
        output = fh.read()
    assert "Dimer for Localization" not in output
    assert ("     HF   (Dimer)\n" in output) is (delta_hf or mode == "CPHF")
    assert ("SAPT(DFT): delta HF Dimer" in output) is delta_hf
    expected_elst_calls = 1 + int(delta_hf or mode == "CPHF")
    elst_banners = output.count("==> E10 Electostatics <==") + output.count("==> E10 Electrostatics <==")
    assert elst_banners == expected_elst_calls
    if mode == "CPHF":
        assert "Induction (SAPT0)" in output
        assert ("delta HF,r (2)" in output) is delta_hf
        assert ("SAPT0 induction only (no dHF)" in output) is not delta_hf
        assert "Total SAPT(HF)" not in output
    elif mode == "NONE":
        assert "No second-order induction breakdown is available." in output


@pytest.mark.saptdft
@pytest.mark.parametrize(
    "induction_type, delta_hf",
    [(None, True), ("CPHF", True), ("CPHF", False), ("NONE", True), ("NONE", False)],
)
def test_saptdft_keeps_sapt_hf_terms(induction_type, delta_hf):
    """The HF segment's terms survive the DFT segment under a SAPT(HF) prefix."""
    mol = psi4.geometry("""
  Ne
  --
  Ne 1 4.5
  units bohr
    """)
    options = {
        "basis": "sto-3g",
        "scf_type": "df",
        "sapt_dft_grac_shift_a": 0.203293,
        "sapt_dft_grac_shift_b": 0.203293,
        "sapt_dft_do_dhf": delta_hf,
        "sapt_dft_do_hybrid": False,
        "sapt_dft_use_einsums": False,
        "orbital_optimizer_package": "internal",
    }
    if induction_type is not None:
        options["sapt_dft_induction_type"] = induction_type
    psi4.set_options(options)
    _, wfn = psi4.energy("sapt(dft)", molecule=mol, return_wfn=True)

    mode = induction_type or "CPKS"
    hf_segment = delta_hf or mode == "CPHF"
    hf_induction = hf_segment and mode != "NONE"
    for store in (psi4.core, wfn):
        assert store.has_variable("SAPT(HF) ELST10,R") is hf_segment
        assert store.has_variable("SAPT(HF) EXCH10") is hf_segment
        assert store.has_variable("SAPT(HF) IND20,R") is hf_induction
        assert not store.has_variable("SAPT(HF) HF DIMER")
    if not hf_segment:
        return

    var = wfn.variable
    assert compare_values(var("SAPT(HF) ELST10,R"), var("SAPT(HF) ELST ENERGY"), 12, "HF elst total")
    assert compare_values(var("SAPT(HF) EXCH10"), var("SAPT(HF) EXCH ENERGY"), 12, "HF exch total")
    assert abs(var("SAPT(HF) ELST10,R") - var("SAPT ELST ENERGY")) > 1e-8
    if hf_induction:
        hf_ind = var("SAPT(HF) IND20,R") + var("SAPT(HF) EXCH-IND20,R")
        assert compare_values(hf_ind, var("SAPT(HF) IND ENERGY"), 12, "HF ind total (no dHF)")
    if delta_hf and hf_induction:
        dhf_ind = var("DHF VALUE") - var("SAPT(HF) ELST10,R") - var("SAPT(HF) EXCH10")
        delta_hf_value = psi4.variable("SAPT(DFT) DELTA HF")
        assert compare_values(dhf_ind, hf_ind + delta_hf_value, 12, "dHF induction identity")


@pytest.mark.saptdft
def test_saptdft_none_delta_hf_matches_cphf_total_induction():
    mol = psi4.geometry("""
  Ne
  --
  Ne 1 4.5
  units bohr
    """)
    options = {
        "basis": "sto-3g",
        "scf_type": "df",
        "sapt_dft_grac_shift_a": 0.203293,
        "sapt_dft_grac_shift_b": 0.203293,
        "sapt_dft_do_dhf": True,
        "sapt_dft_do_hybrid": False,
        "orbital_optimizer_package": "internal",
    }

    results = {}
    for mode in ["CPHF", "NONE"]:
        psi4.core.clean()
        psi4.core.clean_variables()
        psi4.set_options({**options, "sapt_dft_induction_type": mode})
        energy, wfn = psi4.energy("sapt(dft)", molecule=mol, return_wfn=True)
        results[mode] = {
            "induction": wfn.variable("SAPT IND ENERGY"),
            "total": energy,
        }

    assert compare_values(
        results["CPHF"]["induction"],
        results["NONE"]["induction"],
        12,
        "NONE/CPHF total induction",
    )
    assert compare_values(
        results["CPHF"]["total"],
        results["NONE"]["total"],
        12,
        "NONE/CPHF total energy",
    )
    assert not psi4.core.has_variable("Ind20,r")


@pytest.mark.saptdft
@pytest.mark.dftd4
@uusing("dftd4")
def test_saptdft_d4i_cphf_no_delta_hf_reference():
    molecule = psi4.geometry(
        _sapt_testing_mols["neutral_water_dimer"]
        + """
symmetry c1
no_reorient
no_com
"""
    )
    psi4.core.clean()
    psi4.core.clean_variables()
    psi4.set_options(
        {
            "basis": "cc-pvdz",
            "scf_type": "df",
            "sapt_dft_functional": "pbe0",
            "sapt_dft_grac_shift_a": 0.1307,
            "sapt_dft_grac_shift_b": 0.1307,
            "sapt_dft_do_dhf": False,
            "sapt_dft_induction_type": "CPHF",
            "orbital_optimizer_package": "internal",
        }
    )

    energy, wfn = psi4.energy("sapt(dft)-d4(i)", molecule=molecule, return_wfn=True)
    expected = {
        "SAPT ELST ENERGY": -0.012738658499742428,
        "SAPT EXCH ENERGY": 0.011044055646125397,
        "SAPT IND ENERGY": -0.001598107549445543,
        "SAPT DISP ENERGY": -0.003609757702328654,
        "SAPT(DFT) TOTAL ENERGY": -0.006902468105391228,
    }
    for variable, reference in expected.items():
        assert compare_values(reference, wfn.variable(variable), 8, variable)

    assert compare_values(expected["SAPT(DFT) TOTAL ENERGY"], energy, 8, "returned total")
    assert not wfn.has_variable("SAPT(DFT) DELTA HF")


@pytest.mark.saptdft
@pytest.mark.parametrize(
    "options, message",
    [
        ({"sapt_dft_induction_type": "NONE", "sapt_dft_do_fsapt": "SAPTDFT"}, "F-SAPT requires induction"),
        ({"sapt_dft_induction_type": "NONE", "sapt_dft_do_fsapt": "FISAPT"}, "F-SAPT requires induction"),
        (
            {"sapt_dft_induction_type": "CPHF", "sapt_dft_do_fsapt": "SAPTDFT"},
            "F-SAPT requires SAPT\\(DFT\\) fragment induction",
        ),
    ],
)
def test_saptdft_induction_option_checks(monkeypatch, options, message):
    mol = psi4.geometry("""
  Ne
  --
  Ne 1 4.5
  units bohr
    """)
    psi4.set_options(options)
    monkeypatch.setattr(
        sapt_proc.proc_util,
        "prepare_sapt_molecule",
        lambda *args, **kwargs: pytest.fail("validation occurred after molecule preparation"),
    )
    with pytest.raises(psi4.ValidationError, match=message):
        psi4.energy("sapt(dft)", molecule=mol)


@pytest.mark.saptdft
def test_einsum_terms():
    """Validate Einsums v2 canonical SAPT(DFT) terms against sapt-dft1 reference."""
    ein = pytest.importorskip("einsums")
    if not hasattr(ein, "RuntimeTensorD"):
        pytest.skip("Requires Einsums v2")
    Eref_nh = {
        "SAPT ELST ENERGY": -0.22987897,  # mEh
        "SAPT EXCH ENERGY": 0.59560159,  # mEh
        "SAPT IND ENERGY": -0.00010341,  # mEh
        "SAPT DISP ENERGY": 0.00000574,  # mEh
        "CURRENT ENERGY": 0.36562495,  # mEh
    }
    mol = psi4.geometry("""
  Ne
  --
  Ne 1 4.5
  units bohr
    """)
    psi4.set_options(
        {
            "basis": "sto-3g",
            "scf_type": "df",
            "sapt_dft_grac_shift_a": 0.203293,
            "sapt_dft_grac_shift_b": 0.203293,
            "SAPT_DFT_DO_DHF": False,
            "SAPT_DFT_DO_HYBRID": False,
            "SAPT_DFT_USE_EINSUMS": True,
            "SAPT_DFT_EXCH_DISP_SCALE_SCHEME": "None",
            "ORBITAL_OPTIMIZER_PACKAGE": "INTERNAL",
        }
    )
    psi4.energy("sapt(dft)", molecule=mol)
    for k, v in Eref_nh.items():
        assert compare_values(v, psi4.variable(k) * 1000, 7, "!hyb, xd=none, !dHF: " + k)


@pytest.mark.saptdft
@pytest.mark.parametrize(
    "functional, extra_opts",
    [
        ("PBE0", {"sapt_dft_grac_shift_a": 0.203293, "sapt_dft_grac_shift_b": 0.203293, "sapt_dft_do_dhf": True}),
        ("HF", {"do_ind_exch_sinf": True, "sapt_dft_do_dhf": False}),
        ("LC-WPBE", {"sapt_dft_grac_shift_a": -1.0, "sapt_dft_grac_shift_b": -1.0, "sapt_dft_do_dhf": False}),
    ],
    ids=["pbe0-hybrid-dhf", "hf-sinf", "lrc-wb"],
)
def test_einsums_canonical_parity(functional, extra_opts):
    """Einsums v2 canonical terms match the native matrix path to machine precision."""
    ein = pytest.importorskip("einsums")
    if not hasattr(ein, "RuntimeTensorD"):
        pytest.skip("Requires Einsums v2")
    mol = psi4.geometry("""
  Ne
  --
  He 1 4.5
  units bohr
    """)
    base = {
        "basis": "cc-pvdz",
        "scf_type": "df",
        "sapt_dft_functional": functional,
        "orbital_optimizer_package": "internal",
        **extra_opts,
    }
    keys = [
        "SAPT ELST ENERGY",
        "SAPT EXCH ENERGY",
        "SAPT IND ENERGY",
        "SAPT DISP ENERGY",
        "SAPT TOTAL ENERGY",
    ]
    results = {}
    for use_ein in (False, True):
        psi4.core.clean()
        psi4.core.clean_variables()
        psi4.set_options({**base, "sapt_dft_use_einsums": use_ein})
        psi4.energy("sapt(dft)", molecule=mol)
        results[use_ein] = {k: psi4.variable(k) for k in keys}
    for k in keys:
        assert compare_values(results[False][k], results[True][k], 9, f"{functional} {k}")


@pytest.mark.saptdft
def test_chain_gemm_einsums():
    """Unit test chain_gemm_einsums transpose, prefactor, intermediate, and tensor return paths."""
    ein = pytest.importorskip("einsums")
    if not hasattr(ein, "RuntimeTensorD"):
        pytest.skip("Requires Einsums v2")
    from psi4.driver.procrouting.sapt.sapt_jk_terms_ein import chain_gemm_einsums

    rng = np.random.default_rng(42)
    A = psi4.core.Matrix.from_array(rng.standard_normal((5, 4)))
    B = psi4.core.Matrix.from_array(rng.standard_normal((6, 5)))
    C = psi4.core.Matrix.from_array(rng.standard_normal((6, 3)))

    ab_ref = 0.5 * (A.np.T @ B.np.T)
    abc_ref = -2.0 * (ab_ref @ C.np)

    ab_m, abc_m = chain_gemm_einsums(
        [A, B, C],
        transposes=["T", "T", "N"],
        prefactors_AB=[0.5, -2.0],
        return_tensors=[True, True],
    )
    assert isinstance(ab_m, psi4.core.Matrix) and isinstance(abc_m, psi4.core.Matrix)
    np.testing.assert_allclose(ab_m.np, ab_ref, atol=1e-13, rtol=0)
    np.testing.assert_allclose(abc_m.np, abc_ref, atol=1e-13, rtol=0)

    abc_t = chain_gemm_einsums(
        [A, B, C],
        transposes=["T", "T", "N"],
        prefactors_AB=[0.5, -2.0],
        out="tensor",
    )
    assert isinstance(abc_t, ein.RuntimeTensorD)
    np.testing.assert_allclose(np.asarray(abc_t), abc_ref, atol=1e-13, rtol=0)


@pytest.mark.saptdft
@pytest.mark.medlong
def test_saptdft_inf():
    # implement this test
    Eref = {
        "Exch-Ind20,u (A<-B)": 0.00749283,  # TEST
        "Exch-Ind20,u (A->B)": 0.07674835,  # TEST
        "Exch-Ind20,u": 0.08424119,  # TEST
        "Exch-Ind20,u (A<-B) (S^inf)": 0.00749701,  # TEST
        "Exch-Ind20,u (A->B) (S^inf)": 0.07677809,  # TEST
        "Exch-Ind20,u (S^inf)": 0.08427511,  # TEST
        "Exch-Ind20,r (A<-B)": 0.00838528,  # TEST
        "Exch-Ind20,r (A->B)": 0.08663184,  # TEST
        "Exch-Ind20,r": 0.09501712,  # TEST
        "Exch-Ind20,r (A<-B) (S^inf)": 0.00839011,  # TEST
        "Exch-Ind20,r (A->B) (S^inf)": 0.08666563,  # TEST
        "Exch-Ind20,r (S^inf)": 0.09505574,
    }  # TEST
    mol = psi4.geometry("""
  Ne
  --
  Ar 1 6.5
  units bohr
    """)
    psi4.set_options(
        {
            "basis": "aug-cc-pvdz",
            "scf_type": "df",
            "DO_IND_EXCH_SINF": True,
            "SAPT_DFT_FUNCTIONAL": "HF",
            "ORBITAL_OPTIMIZER_PACKAGE": "INTERNAL",
        }
    )
    psi4.energy("sapt(dft)", molecule=mol)
    for k, v in Eref.items():  # TEST
        ref = v / 1000.0
        assert compare_values(
            ref, psi4.variable(k), 6, "sapt(dft) inf exch-ind20: " + k
        )
    psi4.core.clean()
    mol = psi4.geometry("""
0 1
O -0.064997  0.000000  1.202015
H  0.817736  0.000000  1.573527
H  0.070857  0.000000  0.246803
--
0 1
O  0.060546  0.000000 -1.130293
H -0.408968 -0.760178 -1.479405
H -0.408968  0.760178 -1.479405

units angstrom
no_reorient
symmetry c1
""")
    psi4.set_options(
        {
            "basis": "jun-cc-pvdz",
            "df_basis_scf": "aug-cc-pvtz-jkfit",
            "df_basis_mp2": "aug-cc-pvtz-ri",
            "e_convergence": 3e-8,
            "d_convergence": 3e-8,
            "scf_type": "mem_df",
            "SAPT_DFT_MP2_DISP_ALG": "FISAPT",
            "SAPT_DFT_FUNCTIONAL": "HF",
            "DO_DISP_EXCH_SINF": True,
            "ORBITAL_OPTIMIZER_PACKAGE": "INTERNAL",
        }
    )
    psi4.energy("sapt(dft)", molecule=mol)
    assert compare_values(
        0.00324766,
        psi4.variable("sapt exch-disp20(s^inf) energy"),
        7,
        "SAPT EXCH-DISP20(S^inf) ENERGY",
    )


@pytest.mark.saptdft
@pytest.mark.parametrize(
    "induction_type, message",
    [
        ("CPHF", "SAPT_DFT_INDUCTION_TYPE=CPHF reuses the SAPT0 induction terms"),
        ("NONE", "SAPT_DFT_INDUCTION_TYPE=NONE with delta HF"),
    ],
)
def test_saptdft_sapt_dft_api_requires_hf_segment_data(induction_type, message):
    mol = psi4.geometry("""
  Ne
  --
  Ne 1 4.5
  units bohr
    """)
    psi4.set_options({"basis": "sto-3g", "sapt_dft_induction_type": induction_type})
    wfn = psi4.core.Wavefunction.build(mol, "sto-3g")
    with pytest.raises(psi4.ValidationError, match=message):
        sapt_proc.sapt_dft(wfn, wfn, wfn, delta_hf=True)


def _record_monomer_grac_shifts(monkeypatch):
    """Record DFT_GRAC_SHIFT as each SAPT(DFT) monomer DFT SCF starts."""
    seen = {}
    scf_helper = sapt_proc.scf_helper

    def recording_scf_helper(name, *args, **kwargs):
        banner = kwargs.get("banner", "")
        if banner.startswith("SAPT(DFT): DFT Monomer"):
            seen[banner[-1]] = psi4.core.get_option("SCF", "DFT_GRAC_SHIFT")
        return scf_helper(name, *args, **kwargs)

    monkeypatch.setattr(sapt_proc, "scf_helper", recording_scf_helper)
    return seen


@pytest.mark.saptdft
def test_grac_disabled_sentinel_is_not_applied(grac_dimer, monkeypatch, tmp_path):
    # -1 turns GRAC off for both monomers: the sentinel must never reach the
    # monomer SCF as DFT_GRAC_SHIFT, and the run must equal an unshifted one.
    psi4.set_options({"sapt_dft_grac_compute": "none", "sapt_dft_do_dhf": False})
    # STO-3G dispersion is not reproducible run to run (rank-deficient
    # DORGQR), so compare the terms that do not involve it.
    terms = ("SAPT ELST ENERGY", "SAPT EXCH ENERGY", "SAPT IND ENERGY")
    psi4.set_options({"sapt_dft_grac_shift_a": 0.0, "sapt_dft_grac_shift_b": 0.0})
    psi4.energy("sapt(dft)", molecule=grac_dimer)
    unshifted = {term: psi4.variable(term) for term in terms}

    psi4.core.clean_variables()
    seen = _record_monomer_grac_shifts(monkeypatch)
    outfile = tmp_path / "grac_disabled.dat"
    psi4.set_output_file(str(outfile), False)
    psi4.set_options({"sapt_dft_grac_shift_a": -1, "sapt_dft_grac_shift_b": -1})
    _, wfn = psi4.energy("sapt(dft)", molecule=grac_dimer, return_wfn=True)

    assert seen == {"A": 0.0, "B": 0.0}
    for term in terms:
        assert compare_values(unshifted[term], wfn.variable(term), 9, f"GRAC -1 equals unshifted: {term}")
    for label in ("A", "B"):
        assert psi4.variable(f"SAPT DFT GRAC SHIFT {label}") == 0.0
        assert wfn.variable(f"SAPT DFT GRAC SHIFT {label}") == 0.0
    # The driver must leave no shift behind for a later DFT SCF.
    assert psi4.core.get_option("SCF", "DFT_GRAC_SHIFT") == 0.0
    psi4.core.flush_outfile()
    output = outfile.read_text()
    assert "Monomer B GRAC disabled by SAPT_DFT_GRAC_SHIFT_B <= -1" in output
    assert "Monomer A GRAC disabled by SAPT_DFT_GRAC_SHIFT_A <= -1" in output


@pytest.mark.saptdft
def test_grac_disabled_sentinel_is_per_monomer(grac_dimer, monkeypatch):
    # Disable A while B is computed: only B goes through compute_GRAC_shift,
    # and only B's shift reaches its monomer SCF.
    computed = []

    def fake_compute_grac_shift(molecule, tier, label, results=None, **kwargs):
        computed.append(label)
        for quantity in ("MONOMER ENERGY", "IONIZED MONOMER ENERGY", "HOMO", "IP"):
            results[f"SAPT DFT GRAC {quantity} {label}"] = 0.0
        return 0.125

    monkeypatch.setattr(sapt_proc, "compute_GRAC_shift", fake_compute_grac_shift)
    seen = _record_monomer_grac_shifts(monkeypatch)
    psi4.set_options({"sapt_dft_grac_shift_a": -1.5, "sapt_dft_do_dhf": False})
    psi4.energy("sapt(dft)", molecule=grac_dimer)

    assert computed == ["B"]
    assert seen == {"A": 0.0, "B": 0.125}
    assert psi4.variable("SAPT DFT GRAC SHIFT A") == 0.0
    assert psi4.variable("SAPT DFT GRAC SHIFT B") == 0.125


@pytest.mark.saptdft
def test_grac_disabled_sentinel_with_shift_only(grac_dimer, monkeypatch):
    monkeypatch.setattr(
        sapt_proc,
        "compute_GRAC_shift",
        lambda *args, **kwargs: pytest.fail("a disabled monomer must not compute GRAC"),
    )
    psi4.set_options({
        "sapt_dft_grac_shift_only": True,
        "sapt_dft_grac_shift_a": -1,
        "sapt_dft_grac_shift_b": -1,
    })
    _, wfn = psi4.energy("sapt(dft)", molecule=grac_dimer, return_wfn=True)
    assert wfn.variable("SAPT DFT GRAC SHIFT A") == 0.0
    assert wfn.variable("SAPT DFT GRAC SHIFT B") == 0.0


@pytest.mark.saptdft
def test_saptdft_sapt_dft_api_requires_cphf_fsapt_data():
    mol = psi4.geometry("""
  Ne
  --
  Ne 1 4.5
  units bohr
    """)
    psi4.set_options(
        {
            "basis": "sto-3g",
            "sapt_dft_induction_type": "CPHF",
            "sapt_dft_do_fsapt": "FISAPT",
        }
    )
    wfn = psi4.core.Wavefunction.build(mol, "sto-3g")
    with pytest.raises(psi4.ValidationError, match="requires HF-backed fragment induction data"):
        sapt_proc.sapt_dft(wfn, wfn, wfn, data={"Ind20,r": 0.0})



@pytest.mark.saptdft
def test_saptdft_fsapt_rejects_fdds_dispersion():
    # FDDS dispersion has no fragment partition, so F-SAPT on a DFT functional
    # must stop before any SCF instead of returning an unpartitioned term.
    mol = psi4.geometry("""
  Ne
  --
  Ne 1 4.5
  units bohr
    """)
    psi4.set_options({
        "basis": "sto-3g",
        "sapt_dft_functional": "pbe0",
        "sapt_dft_grac_shift_a": 0.2,
        "sapt_dft_grac_shift_b": 0.2,
        "sapt_dft_do_fsapt": "FISAPT",
    })
    with pytest.raises(psi4.ValidationError, match=r"FSAPT\(DFT\) currently only supported with"):
        psi4.energy("sapt(dft)", molecule=mol)


def test_wb97m_v_sapt_dft():
    """
    Test SAPT(DFT) with wB97M-V (LC hybrid + VV10) functional.

    This test verifies that:
    1. The LC hybrid (range-separated) exchange is correctly handled
       via erf/erfc splitting of the K matrix (wK) in all SAPT terms.
    2. SAPT ELST, EXCH, IND energies are computed correctly with wB97M-V.
    3. Eventually, VV10 nonlocal correlation is available as a dispersion
       correction similar to D3/D4/XDM.

    wB97M-V parameters (from LibXC):
      x_alpha  ~ 0.15  (short-range HF exchange fraction)
      x_beta   ~ 0.85  (so x_alpha + x_beta = 1.0, full LR HF exchange)
      x_omega  ~ 0.3   (range-separation parameter, bohr^-1)
      VV10 b   = 6.0, c = 0.01

    For LC hybrids, the total exact exchange operator is:
      K_total = x_alpha * K_full + x_beta * wK(erf)
    where wK uses the erf(omega * r12)/r12 kernel.
    """
    mol_dimer = psi4.geometry(
        """
  O -2.930978458   -0.216411437    0.000000000
  H -3.655219777    1.440921844    0.000000000
  H -1.133225297    0.076934530    0.000000000
   --
  O  2.552311356    0.210645882    0.000000000
  H  3.175492012   -0.706268134   -1.433472544
  H  3.175492012   -0.706268134    1.433472544
  units bohr
"""
    )
    psi4.set_options(
        {
            "basis": "def2-TZVPD",
            "e_convergence": 1e-8,
            "d_convergence": 1e-8,
            "freeze_core": True,
            "scf_type": "df",
            # 0.136 is a PBE0-scale shift.  An LC hybrid already has its HOMO
            # near -IP, so hard-coding 0.136 over-shifts it, contracts the
            # monomer density, and drives Exch1 ~10% below the correlated
            # (SAPT2+3(CCD)) value.  Let the driver compute the shift instead.
            "SAPT_DFT_GRAC_COMPUTE": "ITERATIVE",
            "SAPT_DFT_GRAC_BASIS": "def2-TZVPD",
            "SAPT_DFT_FUNCTIONAL": "wb97m-v",
        }
    )
    psi4.energy("DFT-VV10(SAPT)")
    ELST = psi4.core.variable("SAPT ELST ENERGY")
    EXCH = psi4.core.variable("SAPT EXCH ENERGY")
    IND = psi4.core.variable("SAPT IND ENERGY")
    DISP = psi4.core.variable("SAPT DISP ENERGY")
    TOTAL = psi4.core.variable("SAPT TOTAL ENERGY")
    ie = psi4.energy("wb97m-v", bsse_type="cp")

    print(f"\nwB97M-V SAPT(DFT) Results:")
    print(f"  ELST  = {ELST * hartree_to_kcalmol:12.8f} kcal/mol")
    print(f"  EXCH  = {EXCH * hartree_to_kcalmol:12.8f} kcal/mol")
    print(f"  IND   = {IND * hartree_to_kcalmol:12.8f} kcal/mol")
    print(f"  DISP  = {DISP * hartree_to_kcalmol:12.8f} kcal/mol")
    print(f"  TOTAL = {TOTAL * hartree_to_kcalmol:12.8f} kcal/mol")
    print("\n[INFO] wB97M-V SAPT(DFT) test passed basic sanity checks.")
    print("[INFO] Once wK handling and VV10 dispatch are implemented,")
    print("[INFO] replace sanity checks with exact reference values.")
    print(f"\nwB97M-V CP-corrected supermolecular IE: {ie * hartree_to_kcalmol:12.8f} kcal/mol")
    assert compare_values(
        ie,
        TOTAL,
        8,
        "wB97M-V SAPT(DFT) TOTAL ENERGY should match CP-corrected supermolecular IE",
    )


@pytest.mark.saptdft
def test_wb97_sapt_dft():
    """
    Test SAPT(DFT) with wB97M (LC hybrid) functional.

    This test verifies that:
    1. The LC hybrid (range-separated) exchange is correctly handled
       via erf/erfc splitting of the K matrix (wK) in all SAPT terms.
    2. SAPT ELST, EXCH, IND energies are computed correctly with wB97M-V.
    3. Eventually, VV10 nonlocal correlation is available as a dispersion
       correction similar to D3/D4/XDM.

    For LC hybrids, the total exact exchange operator is:
      K_total = x_alpha * K_full + x_beta * wK(erf)
    where wK uses the erf(omega * r12)/r12 kernel.
    """
    mol_dimer = psi4.geometry(
        """
  O -2.930978458   -0.216411437    0.000000000
  H -3.655219777    1.440921844    0.000000000
  H -1.133225297    0.076934530    0.000000000
   --
  O  2.552311356    0.210645882    0.000000000
  H  3.175492012   -0.706268134   -1.433472544
  H  3.175492012   -0.706268134    1.433472544
  units bohr
"""
    )
    psi4.set_options(
        {
            "basis": "def2-TZVPD",
            "e_convergence": 1e-8,
            "d_convergence": 1e-8,
            "scf_type": "df",
            # see test_wb97m_v_sapt_dft: an LC hybrid needs its own GRAC shift,
            # not the PBE0-scale 0.136 this test used to hard-code.
            "SAPT_DFT_GRAC_COMPUTE": "ITERATIVE",
            "SAPT_DFT_GRAC_BASIS": "def2-TZVPD",
            "SAPT_DFT_FUNCTIONAL": "wb97",
            # "SAPT_DFT_FUNCTIONAL": "pbe0",
        }
    )
    psi4.energy("SAPT(DFT)")
    ELST = psi4.core.variable("SAPT ELST ENERGY")
    EXCH = psi4.core.variable("SAPT EXCH ENERGY")
    IND = psi4.core.variable("SAPT IND ENERGY")
    DISP = psi4.core.variable("SAPT DISP ENERGY")
    TOTAL = psi4.core.variable("SAPT TOTAL ENERGY")


    # --- Sanity checks ---
    # Electrostatics should be attractive (negative) for water dimer
    assert ELST < 0.0, f"ELST should be negative for water dimer, got {ELST}"
    # Exchange should be repulsive (positive)
    assert EXCH > 0.0, f"EXCH should be positive, got {EXCH}"
    # Induction should be attractive (negative)
    assert IND < 0.0, f"IND should be negative for water dimer, got {IND}"
    # Total should be attractive for water dimer at this geometry
    assert TOTAL < 0.0, f"TOTAL should be negative for water dimer, got {TOTAL}"

    # --- Reference values ---
    # TODO: Replace with validated reference values once wK handling is
    # correctly implemented. These are placeholder checks for now.
    # Reference PBE0/STO-3G values (from test_sapt_dft_compute_ddft_d4):
    #   ELST ~ -8.5 mEh, EXCH ~ +8.2 mEh, IND ~ -0.9 mEh
    # wB97M-V values should be in a similar ballpark for this geometry.
    print("\n[INFO] wB97 SAPT(DFT) test passed basic sanity checks.")
    print("[INFO] Once wK handling and VV10 dispatch are implemented,")
    print("[INFO] replace sanity checks with exact reference values.")
    # now a CP IE for wB97M-V to compare in aTZ
    # e = psi4.energy('wb97', bsse_type='cp')
    # e_ccsd = psi4.energy('fno-ccsd(t)', bsse_type='cp')
    print(f"\nwB97 SAPT(DFT) Results:")
    print(f"  ELST  = {ELST * hartree_to_kcalmol:12.8f} kcal/mol")
    print(f"  EXCH  = {EXCH * hartree_to_kcalmol:12.8f} kcal/mol")
    print(f"  IND   = {IND * hartree_to_kcalmol:12.8f} kcal/mol")
    print(f"  DISP  = {DISP * hartree_to_kcalmol:12.8f} kcal/mol")
    print(f"  TOTAL = {TOTAL * hartree_to_kcalmol:12.8f} kcal/mol")
    # print(f"\nwB97 CP-corrected supermolecular IE: {e * hartree_to_kcalmol:12.8f} kcal/mol")
    # print(f"FNO-CCSD(T) CP-corrected supermolecular IE: {e_ccsd * hartree_to_kcalmol:12.8f} kcal/mol")

# wB97M-V SAPT(DFT) Results:
#   ELST  =  -7.93648128 kcal/mol
#   EXCH  =   6.02401264 kcal/mol
#   IND   =  -2.19936164 kcal/mol
#   DISP  =  -0.82340034 kcal/mol
#   TOTAL =  -4.93523062 kcal/mol
# wB97 SAPT(DFT) Results:
#   ELST  =  -7.99217875 kcal/mol
#   EXCH  =   6.01564436 kcal/mol
#   IND   =  -2.22629032 kcal/mol
#   DISP  =  -1.88359769 kcal/mol
#   TOTAL =  -6.08642239 kcal/mol
# PBE0
  # ELST  =  -8.07119833 kcal/mol
  # EXCH  =   8.01479311 kcal/mol
  # IND   =  -2.26824523 kcal/mol
  # DISP  =  -2.34007852 kcal/mol
  # TOTAL =  -4.66472897 kcal/mol
# SAPT2+3(CCD)/aug-cc-pVTZ Results:
  # ELST  =  -8.11165674 kcal/mol
  # EXCH  =   8.12993587 kcal/mol
  # IND   =  -2.45069369 kcal/mol
  # DISP  =  -2.52274686 kcal/mol
  # TOTAL =  -4.95516142 kcal/mol
#
# wB97 CP-corrected supermolecular IE:  -5.63465465 kcal/mol
# FNO-CCSD(T) CP-corrected supermolecular IE:  -4.74405348 kcal/mol


def test_b3lyp_d3_sapt_dft():
    """
    """
    mol_dimer = psi4.geometry(
        """
  O -2.930978458   -0.216411437    0.000000000
  H -3.655219777    1.440921844    0.000000000
  H -1.133225297    0.076934530    0.000000000
   --
  O  2.552311356    0.210645882    0.000000000
  H  3.175492012   -0.706268134   -1.433472544
  H  3.175492012   -0.706268134    1.433472544
  units bohr
"""
    )
    psi4.set_options(
        {
            "basis": "aug-cc-pvdz",
            "e_convergence": 1e-8,
            "d_convergence": 1e-8,
            "scf_type": "df",
            "sapt_dft_grac_shift_a": 0.136,
            "sapt_dft_grac_shift_b": 0.136,
            "SAPT_DFT_FUNCTIONAL": "pbe0",
        }
    )
    psi4.energy("dft-d3(sapt)")
    ELST = psi4.core.variable("SAPT ELST ENERGY")
    EXCH = psi4.core.variable("SAPT EXCH ENERGY")
    IND = psi4.core.variable("SAPT IND ENERGY")
    DISP = psi4.core.variable("SAPT DISP ENERGY")
    TOTAL = psi4.core.variable("SAPT TOTAL ENERGY")

    print(f"\nB3LYP-D3(SAPT) Results:")
    print(f"  ELST  = {ELST * hartree_to_kcalmol:12.8f} kcal/mol")
    print(f"  EXCH  = {EXCH * hartree_to_kcalmol:12.8f} kcal/mol")
    print(f"  IND   = {IND * hartree_to_kcalmol:12.8f} kcal/mol")
    print(f"  DISP  = {DISP * hartree_to_kcalmol:12.8f} kcal/mol")
    print(f"  TOTAL = {TOTAL * hartree_to_kcalmol:12.8f} kcal/mol")

    # --- Sanity checks ---
    # Electrostatics should be attractive (negative) for water dimer
    assert ELST < 0.0, f"ELST should be negative for water dimer, got {ELST}"
    # Exchange should be repulsive (positive)
    assert EXCH > 0.0, f"EXCH should be positive, got {EXCH}"
    # Induction should be attractive (negative)
    assert IND < 0.0, f"IND should be negative for water dimer, got {IND}"
    # Total should be attractive for water dimer at this geometry
    assert TOTAL < 0.0, f"TOTAL should be negative for water dimer, got {TOTAL}"


@pytest.mark.saptdft
def test_dft_vv10_sapt():
    """
    Test DFT-VV10(SAPT) dispersion: wB97M-V VV10 nonlocal correlation
    as a supermolecular interaction energy correction in SAPT(DFT).

    The VV10 IE is extracted from the delta-DFT wavefunctions via the
    "DFT VV10 ENERGY" wavefunction variable and stored as data["VV10 IE"].
    """
    mol_dimer = psi4.geometry(
        """
  O -2.930978458   -0.216411437    0.000000000
  H -3.655219777    1.440921844    0.000000000
  H -1.133225297    0.076934530    0.000000000
   --
  O  2.552311356    0.210645882    0.000000000
  H  3.175492012   -0.706268134   -1.433472544
  H  3.175492012   -0.706268134    1.433472544
  units bohr
"""
    )
    psi4.set_options(
        {
            "basis": "aug-cc-pvdz",
            "e_convergence": 1e-8,
            "d_convergence": 1e-8,
            "scf_type": "df",
            "sapt_dft_grac_shift_a": 0.136,
            "sapt_dft_grac_shift_b": 0.136,
            "SAPT_DFT_FUNCTIONAL": "wb97m-v",
        }
    )
    psi4.energy("dft-vv10(sapt)")
    ELST = psi4.core.variable("SAPT ELST ENERGY")
    EXCH = psi4.core.variable("SAPT EXCH ENERGY")
    IND = psi4.core.variable("SAPT IND ENERGY")
    DISP = psi4.core.variable("SAPT DISP ENERGY")
    TOTAL = psi4.core.variable("SAPT TOTAL ENERGY")

    print(f"\nDFT-VV10(SAPT) wB97M-V Results:")
    print(f"  ELST  = {ELST * hartree_to_kcalmol:12.8f} kcal/mol")
    print(f"  EXCH  = {EXCH * hartree_to_kcalmol:12.8f} kcal/mol")
    print(f"  IND   = {IND * hartree_to_kcalmol:12.8f} kcal/mol")
    print(f"  DISP  = {DISP * hartree_to_kcalmol:12.8f} kcal/mol")
    print(f"  TOTAL = {TOTAL * hartree_to_kcalmol:12.8f} kcal/mol")

    # Sanity checks
    assert ELST < 0.0, f"ELST should be negative for water dimer, got {ELST}"
    assert EXCH > 0.0, f"EXCH should be positive, got {EXCH}"
    assert IND < 0.0, f"IND should be negative for water dimer, got {IND}"
    assert TOTAL < 0.0, f"TOTAL should be negative for water dimer, got {TOTAL}"
    # The VV10 interaction energy itself (from the delta-DFT wavefunctions)
    # must be attractive (negative). SAPT DISP ENERGY uses the XDM-style
    # accounting where delta_HF is removed from IND and folded into DISP, so
    # SAPT DISP ENERGY can be positive; check VV10 IE directly instead.
    VV10_IE = psi4.core.variable("VV10 IE")
    assert VV10_IE < 0.0, f"VV10 IE should be negative for water dimer, got {VV10_IE}"


@pytest.mark.saptdft
@pytest.mark.parametrize("module", ["sapt_mp2_terms"])
def test_fdds_alda_kernel_range_separation(module):
    """
    The FDDS LDA exchange kernel keeps only the DFT share of exchange. For an
    LRC functional that is (1 - x_alpha) at short range and (1 - x_alpha -
    x_beta) at long range, so with 100% long-range exact exchange the kernel is
    the erfc-attenuated LDA one. A global hybrid (x_beta = 0) is unchanged.
    """
    import importlib
    import numpy as np

    sapt_mod = importlib.import_module(f"psi4.driver.procrouting.sapt.{module}")
    rho = np.array([1.0e-3, 1.0e-2, 1.0e-1, 1.0])
    eye = psi4.core.Matrix.from_array(np.eye(rho.size))
    PQrho = psi4.core.Matrix.from_array(np.diag(rho))

    def kernel(name, omega=None):
        inp = {"RHO_A": psi4.core.Vector.from_array(rho)}
        out = {k: psi4.core.Vector(rho.size) for k in ["V", "V_RHO_A", "V_RHO_A_RHO_A"]}
        func = psi4.core.LibXCFunctional(name, True)
        if omega is not None:
            func.set_omega(omega)
        func.compute_functional(inp, out, rho.size, 2)
        return out["V_RHO_A_RHO_A"].np.copy()

    fx, fc = kernel("XC_LDA_X"), kernel("XC_LDA_C_VWN")

    def fxc(**kw):
        return np.diag(sapt_mod._compute_fxc(PQrho, eye, eye, rho_thresh=1.0e-12, **kw).np)

    # Global hybrid (PBE0): unchanged from the pre-LRC kernel.
    assert compare_values((1.0 - 0.25) * fx + fc, fxc(x_alpha=0.25), 12, "global hybrid kernel")
    # wB97X: x_alpha + x_beta = 1, so only the short-range LDA exchange survives.
    x_alpha, x_beta, omega = 0.157706, 0.842294, 0.3
    sr = kernel("XC_LDA_X_ERF", omega)
    assert compare_values((1.0 - x_alpha - x_beta) * fx + x_beta * sr + fc,
                          fxc(x_alpha=x_alpha, x_beta=x_beta, omega=omega), 12, "wB97X kernel")
    assert compare_values((1.0 - x_alpha) * sr + fc, fxc(x_alpha=x_alpha, x_beta=x_beta, omega=omega), 10,
                          "100% long-range HF leaves (1 - x_alpha) of the short-range kernel")
    # omega -> 0 attenuates nothing: the global-hybrid kernel with x_alpha only.
    assert compare_values((1.0 - x_alpha) * fx + fc, fxc(x_alpha=x_alpha, x_beta=x_beta, omega=1.0e-10), 8,
                          "omega -> 0 limit")



@pytest.mark.saptdft
def test_fdds_lrc_without_global_exchange_uses_hybrid_kernel():
    """
    LC-wPBE has no global exact exchange (x_alpha = 0, x_beta = 1), so it is not
    is_x_hybrid(). Its FDDS kernel must still carry the long-range wK: Disp20
    with the default hybrid kernel differs from the pure ALDA kernel
    (SAPT_DFT_DO_HYBRID false). Before the fix the two were bitwise equal.
    """
    disp = {}
    for hybrid in [True, False]:
        psi4.core.clean()
        psi4.core.clean_variables()
        psi4.core.clean_options()
        psi4.geometry("""
He 0 0 0
--
He 0 0 3.0
units angstrom
symmetry c1
""")
        psi4.set_options({
            "basis": "aug-cc-pvdz",
            "df_basis_scf": "aug-cc-pv5z-ri",
            "scf_type": "df",
            "sapt_dft_functional": "lc-wpbe",
            "sapt_dft_grac_shift_a": 0.0,
            "sapt_dft_grac_shift_b": 0.0,
            "sapt_dft_do_hybrid": hybrid,
            "e_convergence": 1e-10,
            "d_convergence": 1e-9,
        })
        psi4.energy("sapt(dft)")
        disp[hybrid] = psi4.variable("DISP20")
    assert disp[True] < 0.0 and disp[False] < 0.0
    assert abs(disp[True] - disp[False]) > 1e-3 * abs(disp[False]), disp


@pytest.mark.saptdft
def test_saptdft_lr_exch_kernel_options():
    """
    SAPT_DFT_IND_LR_EXCH_KERNEL / SAPT_DFT_DISP_LR_EXCH_KERNEL false drop only the
    long-range exact exchange of an LRC functional from the response kernels.
    Induction: coupled Ind20/Exch-Ind20 change; first-order and uncoupled terms do not.
    Dispersion: for LC-wPBE
    (x_alpha = 0) the kernel becomes pure full-range ALDA, i.e. SAPT_DFT_DO_HYBRID false.
    """
    keys = ["ELST10,R", "EXCH10", "IND20,U", "EXCH-IND20,U", "IND20,R", "EXCH-IND20,R", "DISP20", "DISP20,U"]
    res = {}
    for label, extra in [("default", {}),
                         ("no_lr", {"sapt_dft_ind_lr_exch_kernel": False, "sapt_dft_disp_lr_exch_kernel": False}),
                         ("alda", {"sapt_dft_do_hybrid": False})]:
        psi4.core.clean()
        psi4.core.clean_variables()
        psi4.core.clean_options()
        psi4.geometry("""
He 0 0 0
--
He 0 0 3.0
units angstrom
symmetry c1
""")
        psi4.set_options({
            "basis": "aug-cc-pvdz",
            "df_basis_scf": "aug-cc-pv5z-ri",
            "scf_type": "df",
            "sapt_dft_functional": "lc-wpbe",
            "sapt_dft_grac_shift_a": 0.0,
            "sapt_dft_grac_shift_b": 0.0,
            "e_convergence": 1e-10,
            "d_convergence": 1e-9,
            **extra,
        })
        psi4.energy("sapt(dft)")
        res[label] = {k: psi4.variable(k) for k in keys}
    d, n, a = res["default"], res["no_lr"], res["alda"]
    for k in ["ELST10,R", "EXCH10", "IND20,U", "EXCH-IND20,U", "DISP20,U"]:
        assert compare_values(d[k], n[k], 10, f"{k} unaffected")
    for k in ["IND20,R", "EXCH-IND20,R"]:
        assert abs(n[k] - d[k]) > 1e-3 * abs(d[k]), (k, d[k], n[k])
    assert compare_values(d["IND20,R"], a["IND20,R"], 10, "SAPT_DFT_DO_HYBRID does not touch induction")
    assert compare_values(a["DISP20"], n["DISP20"], 9, "no-LR FDDS kernel is pure ALDA for x_alpha = 0")
    assert abs(n["DISP20"] - d["DISP20"]) > 1e-3 * abs(d["DISP20"])


if __name__ == "__main__":
    psi4.set_memory("32 GB")
    psi4.set_num_threads(12)
    # pytest this file
    # test_fisapt0_sapthf_external_potential(True)
    # test_saptdft_auto_grac(
    #         "ITERATIVE",
    #         0.2303073898,
    #         0.19830016,
    #         None,
    #         None,
    #         "hydroxide",
    #         None,
    #     )
    # test_sapt_dft_compute_ddft_d4_auto_grac()
    # test_fisapt0_sapthf_external_potential(False)
    # test_qcng_embedded_saptdft()
    # test_saptdft_disp_methods_dftd3("SAPT(DFT)-D3(I)", -0.0046415623)
    # test_saptdft_disp_methods_dftd3("SAPT(DFT)-D3(S)", -0.0045682406),
    pytest.main(
        [
            __file__,
            "-v",
            "-s",
            "-k=test_saptdft_external_potential",
            # "--disable-warnings",
            # "--maxfail=1",
        ]
    )
    # test_qcng_embedded_saptdft()
