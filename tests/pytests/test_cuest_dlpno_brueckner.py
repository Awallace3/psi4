"""Correctness, non-canonical bare-Fock, and streaming tests for cuEST-accelerated DLPNO-BCCD / BCCD(T)."""

import psi4
import pytest

from addons import uusing
from utils import compare_values

pytestmark = [pytest.mark.psi, pytest.mark.api]

_WATER = """
0 1
O  0.000000  0.000000  0.000000
H  0.000000 -0.757000  0.587000
H  0.000000  0.757000  0.587000
units angstrom
symmetry c1
no_reorient
no_com
"""

_O3 = """
0 1
O  0.000000  0.000000  0.000000
O  1.272000  0.000000  0.000000
O -0.576200  1.134000  0.000000
units angstrom
symmetry c1
no_reorient
no_com
"""

_PENTANE = """
0 1
C  -2.549   0.379   0.000
C  -1.275  -0.462   0.000
C   0.000   0.379   0.000
C   1.275  -0.462   0.000
C   2.549   0.379   0.000
H  -3.438  -0.259   0.000
H  -2.599   1.026   0.883
H  -2.599   1.026  -0.883
H  -1.275  -1.124   0.876
H  -1.275  -1.124  -0.876
H   0.000   1.042   0.876
H   0.000   1.042  -0.876
H   1.275  -1.124   0.876
H   1.275  -1.124  -0.876
H   3.438  -0.259   0.000
H   2.599   1.026   0.883
H   2.599   1.026  -0.883
units angstrom
symmetry c1
no_reorient
no_com
"""


def _reset():
    psi4.core.clean()
    psi4.core.clean_options()
    psi4.core.clean_variables()
    psi4.core.set_num_threads(4)


def _run_scf(geom, basis, use_cuest=False, freeze_core=True):
    _reset()
    mol = psi4.geometry(geom)
    psi4.set_options({
        "basis": basis,
        "reference": "rhf",
        "scf_type": "df",
        "freeze_core": freeze_core,
        "e_convergence": 1e-11,
        "d_convergence": 1e-10,
        "ints_tolerance": 1e-12,
        "save_jk": False,
        "use_cuest": use_cuest,
        "cuest_mixed_precision": False,
    })
    return psi4.energy("scf", molecule=mol, return_wfn=True)


def _run_dlpno_bcc(scf_wfn, method, basis, use_cuest, pno_conv="NORMAL", gpu_mem_mb=0, extra_opts=None):
    psi4.core.clean_options()
    psi4.core.clean_variables()
    opts = {
        "basis": basis,
        "scf_type": "df",
        "freeze_core": True,
        "pno_convergence": pno_conv,
        "dlpno_brueckner_orbs": True,
        "brueckner_maxiter": 25,
        "brueckner_orbs_r_convergence": 1e-5,
        "use_cuest": use_cuest,
        "cuest_mixed_precision": False,
        "dlpno_gpu_memory_mb": gpu_mem_mb,
    }
    if extra_opts:
        opts.update(extra_opts)
    psi4.set_options(opts)
    e_tot = psi4.energy(method, ref_wfn=scf_wfn)
    out = {
        "total": e_tot,
        "ccsd": psi4.variable("CCSD TOTAL ENERGY"),
        "scf": psi4.variable("SCF TOTAL ENERGY"),
    }
    if "(t" in method.lower():
        out["t0"] = psi4.variable("DLPNO SEMICANONICAL (T0) ENERGY")
        out["t_corr"] = psi4.variable("(T) CORRECTION ENERGY")
    return out


@uusing("cuest")
def test_cuest_dlpno_bccdt_water_parity():
    _, scf_wfn = _run_scf(_WATER, "cc-pvdz", use_cuest=False)
    ref = _run_dlpno_bcc(scf_wfn, "dlpno-ccsd(t)", "cc-pvdz", use_cuest=False, pno_conv="TIGHT")
    gpu = _run_dlpno_bcc(scf_wfn, "dlpno-ccsd(t)", "cc-pvdz", use_cuest=True, pno_conv="TIGHT", gpu_mem_mb=0)
    cap = _run_dlpno_bcc(scf_wfn, "dlpno-ccsd(t)", "cc-pvdz", use_cuest=True, pno_conv="TIGHT", gpu_mem_mb=64)

    for label, res in [("gpu", gpu), ("cap64", cap)]:
        compare_values(ref["scf"], res["scf"], 10, f"water BCCD(T) {label} rotated SCF energy")
        compare_values(ref["ccsd"], res["ccsd"], 10, f"water BCCD(T) {label} BCCD total")
        compare_values(ref["t0"], res["t0"], 10, f"water BCCD(T) {label} (T0) energy")
        compare_values(ref["total"], res["total"], 7, f"water BCCD(T) {label} BCCD(T) total")

    tight_opts = {"e_convergence": 1e-10, "r_convergence": 1e-10, "t_cut_iter": 0.0}
    ref_tight = _run_dlpno_bcc(scf_wfn, "dlpno-ccsd(t)", "cc-pvdz", use_cuest=False, pno_conv="TIGHT", extra_opts=tight_opts)
    gpu_tight = _run_dlpno_bcc(scf_wfn, "dlpno-ccsd(t)", "cc-pvdz", use_cuest=True, pno_conv="TIGHT", extra_opts=tight_opts)
    compare_values(ref_tight["total"], gpu_tight["total"], 10, "water BCCD(T) tight fixed-point total")


@uusing("cuest")
def test_cuest_dlpno_bccd_o3_multireference_parity():
    """Ozone has large initial T1 (Max R1 ~ 0.04) and strong non-canonical f_ia coupling."""
    _, scf_wfn = _run_scf(_O3, "cc-pvdz", use_cuest=False)
    ref = _run_dlpno_bcc(scf_wfn, "dlpno-ccsd", "cc-pvdz", use_cuest=False, pno_conv="NORMAL")
    gpu = _run_dlpno_bcc(scf_wfn, "dlpno-ccsd", "cc-pvdz", use_cuest=True, pno_conv="NORMAL")

    compare_values(ref["scf"], gpu["scf"], 9, "O3 BCCD rotated SCF energy")
    compare_values(ref["ccsd"], gpu["ccsd"], 9, "O3 BCCD total energy")


@uusing("cuest")
def test_cuest_dlpno_bccd_pentane_resident_and_streamed():
    """Verify both GPU-resident (Tier 1) and disk-Q-streamed + low_memory_overlap (Tier 2/3) BCCD."""
    _, scf_wfn = _run_scf(_PENTANE, "def2-svp", use_cuest=False)
    ref = _run_dlpno_bcc(scf_wfn, "dlpno-ccsd", "def2-svp", use_cuest=False, pno_conv="NORMAL")
    gpu = _run_dlpno_bcc(scf_wfn, "dlpno-ccsd", "def2-svp", use_cuest=True, pno_conv="NORMAL")
    stream = _run_dlpno_bcc(
        scf_wfn, "dlpno-ccsd", "def2-svp", use_cuest=True, pno_conv="NORMAL",
        extra_opts={"write_qia_pno": True, "write_qab_pno": True, "low_memory_overlap": True},
    )

    compare_values(ref["ccsd"], gpu["ccsd"], 9, "pentane BCCD GPU-resident total")
    compare_values(ref["ccsd"], stream["ccsd"], 9, "pentane BCCD streamed+low_mem total")


@uusing("cuest")
def test_cuest_dlpno_bccdt_qmmm_mixed_basis_ghost_cp():
    """Verify QM/MM external_potentials (including enuc2 across Brueckner rotations),
    mixed anion-aug basis (cc-pVDZ + aug-cc-pVDZ), and ghost-atom CP parity at PNO=TIGHT."""
    bohr = 1.8897261246257702
    mm_charges = [
        [-0.75, -3.50 * bohr,  1.20 * bohr,  0.80 * bohr],
        [+0.45, -4.10 * bohr, -1.50 * bohr, -0.60 * bohr],
        [+0.30, -2.60 * bohr, -2.40 * bohr,  1.10 * bohr],
        [+0.80,  3.40 * bohr,  1.60 * bohr, -0.50 * bohr],
        [-0.50,  4.20 * bohr, -1.10 * bohr,  1.20 * bohr],
        [-0.30,  2.80 * bohr,  2.50 * bohr,  1.40 * bohr],
    ]
    psi4.basis_helper(
        "assign cc-pvdz\nassign O_AN aug-cc-pvdz\nassign H_AN aug-cc-pvdz\n",
        name="TEST_ANION_AUG", key="BASIS", set_option=False,
    )
    psi4.basis_helper(
        "assign cc-pvdz-jkfit\nassign O_AN aug-cc-pvdz-jkfit\nassign H_AN aug-cc-pvdz-jkfit\n",
        name="TEST_ANION_AUG_JKFIT", key="DF_BASIS_SCF", set_option=False,
    )
    psi4.basis_helper(
        "assign cc-pvdz-ri\nassign O_AN aug-cc-pvdz-ri\nassign H_AN aug-cc-pvdz-ri\n",
        name="TEST_ANION_AUG_RI", key="DF_BASIS_MP2", set_option=False,
    )
    psi4.basis_helper(
        "assign cc-pvdz-ri\nassign O_AN aug-cc-pvdz-ri\nassign H_AN aug-cc-pvdz-ri\n",
        name="TEST_ANION_AUG_RI", key="DF_BASIS_CC", set_option=False,
    )
    geoms = {
        "AB": """
        0 1
        O     -1.551007 -0.114520  0.000000
        H     -1.934259  0.762503  0.000000
        H     -0.599677  0.040712  0.000000
        O_AN   1.350625  0.111469  0.000000
        H_AN   1.680398 -0.373741 -0.758561
        H_AN   1.680398 -0.373741  0.758561
        units angstrom
        symmetry c1
        no_reorient
        no_com
        """,
        "A_CP": """
        0 1
        O      -1.551007 -0.114520  0.000000
        H      -1.934259  0.762503  0.000000
        H      -0.599677  0.040712  0.000000
        @O_AN   1.350625  0.111469  0.000000
        @H_AN   1.680398 -0.373741 -0.758561
        @H_AN   1.680398 -0.373741  0.758561
        units angstrom
        symmetry c1
        no_reorient
        no_com
        """,
    }
    for label, g in geoms.items():
        _reset()
        mol = psi4.geometry(g)
        base_opts = {
            "basis": "TEST_ANION_AUG",
            "df_basis_scf": "TEST_ANION_AUG_JKFIT",
            "df_basis_mp2": "TEST_ANION_AUG_RI",
            "df_basis_cc": "TEST_ANION_AUG_RI",
            "scf_type": "df",
            "freeze_core": True,
            "pno_convergence": "TIGHT",
            "e_convergence": 1e-10,
            "d_convergence": 1e-10,
            "r_convergence": 1e-8,
            "ints_tolerance": 1e-12,
            "brueckner_maxiter": 25,
            "brueckner_orbs_r_convergence": 1e-6,
            "cuest_mixed_precision": False,
        }
        psi4.set_options({**base_opts, "use_cuest": False, "dlpno_brueckner_orbs": False})
        e_ccsd_ref = psi4.energy("dlpno-ccsd(t)", molecule=mol, external_potentials=mm_charges)
        e_scf_ref = psi4.variable("SCF TOTAL ENERGY")

        psi4.set_options({**base_opts, "use_cuest": False, "dlpno_brueckner_orbs": True})
        e_bccd_cpu = psi4.energy("dlpno-ccsd(t)", molecule=mol, external_potentials=mm_charges)
        e_scf_cpu = psi4.variable("SCF TOTAL ENERGY")

        psi4.set_options({**base_opts, "use_cuest": True, "dlpno_brueckner_orbs": True})
        e_bccd_gpu = psi4.energy("dlpno-ccsd(t)", molecule=mol, external_potentials=mm_charges)
        e_scf_gpu = psi4.variable("SCF TOTAL ENERGY")

        # Brueckner rotation must preserve external MM nuclear repulsion energy (variational dSCF > 0 and small!)
        assert 0.0 < (e_scf_cpu - e_scf_ref) < 0.02, f"{label} unphysical dSCF={e_scf_cpu - e_scf_ref}"
        assert abs(e_bccd_cpu - e_ccsd_ref) < 5e-3, f"{label} unphysical BCCD-CCSD={e_bccd_cpu - e_ccsd_ref}"
        compare_values(e_scf_cpu, e_scf_gpu, 8, f"{label} QM/MM BCCD(T) rotated SCF parity")
        compare_values(e_bccd_cpu, e_bccd_gpu, 7, f"{label} QM/MM BCCD(T) total parity")


@pytest.mark.cuest
def test_cuest_dlpno_bccdt_triples_fia_canonical_and_toggle():
    """Verify Brueckner non-canonical F_ia triples term (Eq. 23, arXiv:2611.06600) on stretched N2:
    - dlpno_brueckner_triples_fia=True (default) matches canonical Psi4 bccd(t)
    - GPU batched and per-triplet (write_triples_intermediates=True) kernels match CPU
    - dlpno_brueckner_triples_fia=False toggles cleanly back to BCCD[T] on CPU and GPU."""
    _reset()
    mol = psi4.geometry(
        """
        0 1
        N 0.0 0.0 0.0
        N 0.0 0.0 1.5
        symmetry c1
        noreorient
        nocom
        """
    )

    psi4.set_options(
        {
            "basis": "cc-pvdz",
            "freeze_core": True,
            "scf_type": "pk",
            "cc_type": "conv",
            "e_convergence": 1e-10,
            "d_convergence": 1e-10,
            "r_convergence": 1e-9,
            "brueckner_orbs_r_convergence": 1e-7,
            "bccd_maxiter": 60,
        }
    )
    e_canon = psi4.energy("bccd(t)", molecule=mol)

    base_dlpno = {
        "basis": "cc-pvdz",
        "df_basis_scf": "aug-cc-pvtz-jkfit",
        "df_basis_mp2": "aug-cc-pvtz-ri",
        "df_basis_cc": "aug-cc-pvtz-ri",
        "scf_type": "df",
        "freeze_core": True,
        "pno_convergence": "TIGHT",
        "t0_approximation": False,
        "e_convergence": 1e-10,
        "d_convergence": 1e-10,
        "r_convergence": 1e-9,
        "dlpno_brueckner_orbs": True,
        "brueckner_orbs_r_convergence": 1e-7,
        "brueckner_maxiter": 60,
        "cuest_mixed_precision": False,
    }

    _reset()
    psi4.set_options({**base_dlpno, "use_cuest": False, "dlpno_brueckner_triples_fia": True})
    e_fia_cpu = psi4.energy("dlpno-ccsd(t)", molecule=mol)

    _reset()
    psi4.set_options({**base_dlpno, "use_cuest": True, "dlpno_brueckner_triples_fia": True})
    e_fia_gpu = psi4.energy("dlpno-ccsd(t)", molecule=mol)

    # Force per-triplet GPU triples_form_wvt_kernel path via write_triples_intermediates=True
    _reset()
    psi4.set_options(
        {
            **base_dlpno,
            "use_cuest": True,
            "dlpno_brueckner_triples_fia": True,
            "write_triples_intermediates": True,
        }
    )
    e_fia_gpu_pertrip = psi4.energy("dlpno-ccsd(t)", molecule=mol)

    _reset()
    psi4.set_options({**base_dlpno, "use_cuest": False, "dlpno_brueckner_triples_fia": False})
    e_nofia_cpu = psi4.energy("dlpno-ccsd(t)", molecule=mol)

    _reset()
    psi4.set_options({**base_dlpno, "use_cuest": True, "dlpno_brueckner_triples_fia": False})
    e_nofia_gpu = psi4.energy("dlpno-ccsd(t)", molecule=mol)

    compare_values(e_fia_cpu, e_fia_gpu, 8, "N2(1.5A) BCCD(T) f_ia=True GPU batched vs CPU")
    compare_values(e_fia_cpu, e_fia_gpu_pertrip, 8, "N2(1.5A) BCCD(T) f_ia=True GPU per-triplet vs CPU")
    compare_values(e_nofia_cpu, e_nofia_gpu, 8, "N2(1.5A) BCCD(T) f_ia=False GPU vs CPU")

    # With f_ia=True, TIGHT DLPNO-BCCD(T) must closely match canonical BCCD(T); without it, error is ~2.4 mEh.
    assert abs(e_fia_gpu - e_canon) < 2.0e-4, f"f_ia=True error vs canon BCCD(T) too large: {e_fia_gpu - e_canon}"
    assert (e_nofia_gpu - e_fia_gpu) > 2.0e-3, f"Expected ~2.4 mEh f_ia shift on N2(1.5A), got {e_nofia_gpu - e_fia_gpu}"


def test_dlpno_bccdt_triples_fia_cpu_canonical():
    """CPU-only verification (runs without cuEST) that DLPNO_BRUECKNER_TRIPLES_FIA=True matches
    canonical Psi4 bccd(t) and toggles cleanly against FIA=False on stretched N2 (1.5 A)."""
    _reset()
    mol = psi4.geometry(
        """
        0 1
        N 0.0 0.0 0.0
        N 0.0 0.0 1.5
        symmetry c1
        noreorient
        nocom
        """
    )

    psi4.set_options(
        {
            "basis": "cc-pvdz",
            "freeze_core": True,
            "scf_type": "pk",
            "cc_type": "conv",
            "e_convergence": 1e-10,
            "d_convergence": 1e-10,
            "r_convergence": 1e-9,
            "brueckner_orbs_r_convergence": 1e-7,
            "bccd_maxiter": 60,
        }
    )
    e_canon = psi4.energy("bccd(t)", molecule=mol)

    base_cpu = {
        "basis": "cc-pvdz",
        "df_basis_scf": "aug-cc-pvtz-jkfit",
        "df_basis_mp2": "aug-cc-pvtz-ri",
        "df_basis_cc": "aug-cc-pvtz-ri",
        "scf_type": "df",
        "freeze_core": True,
        "pno_convergence": "TIGHT",
        "t0_approximation": False,
        "e_convergence": 1e-10,
        "d_convergence": 1e-10,
        "r_convergence": 1e-9,
        "use_cuest": False,
        "dlpno_brueckner_orbs": True,
        "brueckner_orbs_r_convergence": 1e-7,
        "brueckner_maxiter": 60,
    }

    _reset()
    psi4.set_options({**base_cpu, "dlpno_brueckner_triples_fia": True})
    e_on = psi4.energy("dlpno-ccsd(t)", molecule=mol)

    _reset()
    psi4.set_options({**base_cpu, "dlpno_brueckner_triples_fia": False})
    e_off = psi4.energy("dlpno-ccsd(t)", molecule=mol)

    assert abs(e_on - e_canon) < 2.0e-4, f"CPU FIA=True error vs canon BCCD(T) too large: {e_on - e_canon}"
    assert (e_off - e_on) > 2.0e-3, f"Expected ~2.4 mEh CPU FIA shift on N2(1.5A), got {e_off - e_on}"


@uusing("cuest")
def test_cuest_dlpno_bccd_non_brillouin_mp2_singles_and_ccsd_fia():
    """Verify ported PR #3539 non-Brillouin MP2 singles (Eq. 19/20) and CCSD 2*F_ia*T_ia (Eq. 22):
    - Standard RHF DLPNO-CCSD reports MP2 SINGLES ENERGY == 0.0
    - Brueckner O3 reports nonzero MP2 SINGLES ENERGY with MP2 CORR == SINGLES + DOUBLES
    - brueckner_maxiter=1 (nonzero F_ia AND nonzero T_1) verifies GPU vs CPU parity on 2*F_ia*T_ia
      as well as non-Brillouin MP2 singles and singles PNO truncation error."""
    _, scf_wfn = _run_scf(_O3, "cc-pvdz", use_cuest=False)

    # 1. Standard RHF: MP2 singles must be identically zero.
    rhf_opts = {"dlpno_brueckner_orbs": False, "e_convergence": 1e-10, "r_convergence": 1e-9}
    _run_dlpno_bcc(scf_wfn, "dlpno-ccsd", "cc-pvdz", use_cuest=True, pno_conv="TIGHT", extra_opts=rhf_opts)
    compare_values(0.0, psi4.variable("MP2 SINGLES ENERGY"), 12, "RHF MP2 singles energy is zero")
    compare_values(
        psi4.variable("MP2 CORRELATION ENERGY"),
        psi4.variable("MP2 DOUBLES ENERGY"),
        12,
        "RHF MP2 corr == doubles",
    )

    # 2. Unconverged Brueckner iter 1 (brueckner_maxiter=1): both F_ia and T_1 are large,
    #    directly exercising 2*F_ia*T_ia in GPU/CPU LCCSD and MP2 singles in GPU/CPU PNO/LMP2.
    iter1_opts = {
        "brueckner_maxiter": 1,
        "e_convergence": 1e-10,
        "r_convergence": 1e-9,
    }
    cpu_1 = _run_dlpno_bcc(scf_wfn, "dlpno-ccsd", "cc-pvdz", use_cuest=False, pno_conv="TIGHT", extra_opts=iter1_opts)
    cpu_1_vars = {
        k: psi4.variable(k)
        for k in (
            "MP2 CORRELATION ENERGY",
            "MP2 SINGLES ENERGY",
            "MP2 DOUBLES ENERGY",
            "MP2 TOTAL ENERGY",
            "DLPNO PNO TRUNCATION ERROR",
        )
    }
    gpu_1 = _run_dlpno_bcc(scf_wfn, "dlpno-ccsd", "cc-pvdz", use_cuest=True, pno_conv="TIGHT", extra_opts=iter1_opts)
    gpu_1_vars = {
        k: psi4.variable(k)
        for k in (
            "MP2 CORRELATION ENERGY",
            "MP2 SINGLES ENERGY",
            "MP2 DOUBLES ENERGY",
            "MP2 TOTAL ENERGY",
            "DLPNO PNO TRUNCATION ERROR",
        )
    }

    assert abs(cpu_1_vars["MP2 SINGLES ENERGY"]) > 1.0e-4, (
        f"Expected sizable non-Brillouin MP2 singles on O3 iter 1, got {cpu_1_vars['MP2 SINGLES ENERGY']}"
    )
    compare_values(
        cpu_1_vars["MP2 CORRELATION ENERGY"],
        cpu_1_vars["MP2 SINGLES ENERGY"] + cpu_1_vars["MP2 DOUBLES ENERGY"],
        10,
        "CPU O3 iter1 MP2 corr == singles + doubles",
    )
    compare_values(
        gpu_1_vars["MP2 CORRELATION ENERGY"],
        gpu_1_vars["MP2 SINGLES ENERGY"] + gpu_1_vars["MP2 DOUBLES ENERGY"],
        10,
        "GPU O3 iter1 MP2 corr == singles + doubles",
    )
    for k in cpu_1_vars:
        compare_values(cpu_1_vars[k], gpu_1_vars[k], 9, f"O3 iter1 GPU vs CPU {k}")
    compare_values(cpu_1["ccsd"], gpu_1["ccsd"], 9, "O3 iter1 GPU vs CPU CCSD total (with 2*F_ia*T_ia)")

    # 3. Converged Brueckner O3: MP2 singles/doubles decomposition and GPU vs CPU parity.
    conv_opts = {"e_convergence": 1e-10, "r_convergence": 1e-9, "brueckner_orbs_r_convergence": 1e-6}
    cpu_c = _run_dlpno_bcc(scf_wfn, "dlpno-ccsd", "cc-pvdz", use_cuest=False, pno_conv="TIGHT", extra_opts=conv_opts)
    cpu_c_mp2s = psi4.variable("MP2 SINGLES ENERGY")
    cpu_c_mp2d = psi4.variable("MP2 DOUBLES ENERGY")
    cpu_c_mp2c = psi4.variable("MP2 CORRELATION ENERGY")
    cpu_c_dpno = psi4.variable("DLPNO PNO TRUNCATION ERROR")

    gpu_c = _run_dlpno_bcc(scf_wfn, "dlpno-ccsd", "cc-pvdz", use_cuest=True, pno_conv="TIGHT", extra_opts=conv_opts)
    gpu_c_mp2s = psi4.variable("MP2 SINGLES ENERGY")
    gpu_c_mp2d = psi4.variable("MP2 DOUBLES ENERGY")
    gpu_c_mp2c = psi4.variable("MP2 CORRELATION ENERGY")
    gpu_c_dpno = psi4.variable("DLPNO PNO TRUNCATION ERROR")

    assert abs(cpu_c_mp2s) > 1.0e-4, f"Expected nonzero converged O3 MP2 singles, got {cpu_c_mp2s}"
    compare_values(cpu_c_mp2c, cpu_c_mp2s + cpu_c_mp2d, 10, "CPU converged O3 MP2 decomposition")
    compare_values(gpu_c_mp2c, gpu_c_mp2s + gpu_c_mp2d, 10, "GPU converged O3 MP2 decomposition")
    compare_values(cpu_c_mp2s, gpu_c_mp2s, 9, "Converged O3 GPU vs CPU MP2 singles")
    compare_values(cpu_c_mp2d, gpu_c_mp2d, 9, "Converged O3 GPU vs CPU MP2 doubles")
    compare_values(cpu_c_dpno, gpu_c_dpno, 9, "Converged O3 GPU vs CPU PNO truncation error")
    compare_values(cpu_c["ccsd"], gpu_c["ccsd"], 9, "Converged O3 GPU vs CPU BCCD total")

