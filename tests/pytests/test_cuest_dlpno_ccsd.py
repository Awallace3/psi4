"""Correctness, tiling, and stage-isolation tests for cuEST-accelerated DLPNO-CCSD / CCSD(T)."""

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

# Extended all-trans n-pentane (C5H12): triggers strong/weak/eliminated pairs,
# unequal PNO ranks, and strict local subdomains while keeping pytest runtime fast.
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


def _run_scf(geom, basis, use_cuest=False, freeze_core=True, extra_opts=None):
    _reset()
    mol = psi4.geometry(geom)
    opts = {
        "basis": basis,
        "reference": "rhf",
        "scf_type": "df",
        "freeze_core": freeze_core,
        "e_convergence": 1e-10,
        "d_convergence": 1e-10,
        "ints_tolerance": 1e-12,
        "save_jk": False,
        "use_cuest": use_cuest,
        "cuest_mixed_precision": False,
    }
    if extra_opts:
        opts.update(extra_opts)
    psi4.set_options(opts)
    e_scf, scf_wfn = psi4.energy("scf", molecule=mol, return_wfn=True)
    return e_scf, scf_wfn


def _run_dlpno_cc(scf_wfn, method, basis, use_cuest,
                  df_ints=True, pno=True, lmp2=True, ccsd=True, triples=True,
                  gpu_mem_mb=0, freeze_core=True, extra_opts=None):
    psi4.core.clean_options()
    psi4.core.clean_variables()
    opts = {
        "basis": basis,
        "scf_type": "df",
        "freeze_core": freeze_core,
        "use_cuest": use_cuest,
        "cuest_mixed_precision": False,
        "dlpno_cuest_df_ints": df_ints,
        "dlpno_cuest_pno_transform": pno,
        "dlpno_cuest_lmp2": lmp2,
        "dlpno_cuest_ccsd": ccsd,
        "dlpno_cuest_triples": triples,
        "dlpno_gpu_memory_mb": gpu_mem_mb,
    }
    if extra_opts:
        opts.update(extra_opts)
    psi4.set_options(opts)
    e_tot = psi4.energy(method, ref_wfn=scf_wfn)
    out = {
        "total": e_tot,
        "mp2": psi4.variable("MP2 TOTAL ENERGY"),
        "ccsd": psi4.variable("CCSD TOTAL ENERGY"),
        "weak": psi4.variable("DLPNO LMP2 WEAK PAIR ENERGY"),
        "sc": psi4.variable("DLPNO SC-LMP2 PAIR ENERGY"),
        "pno": psi4.variable("DLPNO PNO TRUNCATION ERROR"),
    }
    if "(t" in method.lower():
        out["t0"] = psi4.variable("DLPNO SEMICANONICAL (T0) ENERGY")
        out["t_corr"] = psi4.variable("(T) CORRECTION ENERGY")
    return out


@uusing("cuest")
def test_cuest_dlpno_ccsd_water_parity():
    _, scf_wfn = _run_scf(_WATER, "cc-pvdz", use_cuest=False)
    ref = _run_dlpno_cc(scf_wfn, "dlpno-ccsd", "cc-pvdz", use_cuest=False)
    gpu = _run_dlpno_cc(scf_wfn, "dlpno-ccsd", "cc-pvdz", use_cuest=True, gpu_mem_mb=0)
    cap = _run_dlpno_cc(scf_wfn, "dlpno-ccsd", "cc-pvdz", use_cuest=True, gpu_mem_mb=64)

    for label, res in [("gpu", gpu), ("cap64", cap)]:
        compare_values(ref["mp2"], res["mp2"], 8, f"water {label} MP2 total")
        compare_values(ref["ccsd"], res["ccsd"], 8, f"water {label} CCSD total")
        compare_values(ref["pno"], res["pno"], 8, f"water {label} PNO trunc")


@uusing("cuest")
def test_cuest_dlpno_ccsdt_water_parity():
    _, scf_wfn = _run_scf(_WATER, "cc-pvdz", use_cuest=False)
    ref = _run_dlpno_cc(scf_wfn, "dlpno-ccsd(t)", "cc-pvdz", use_cuest=False)
    gpu = _run_dlpno_cc(scf_wfn, "dlpno-ccsd(t)", "cc-pvdz", use_cuest=True, gpu_mem_mb=0)
    cap = _run_dlpno_cc(scf_wfn, "dlpno-ccsd(t)", "cc-pvdz", use_cuest=True, gpu_mem_mb=64)

    for label, res in [("gpu", gpu), ("cap64", cap)]:
        compare_values(ref["ccsd"], res["ccsd"], 8, f"water (T) {label} CCSD total")
        compare_values(ref["t0"], res["t0"], 10, f"water (T) {label} (T0) energy")
        # Default E_CONVERGENCE=1e-6 stops CPU async Gauss-Seidel vs GPU deterministic block-Jacobi
        # within ~4e-8 Eh of each other; tight-convergence fixed-point parity is checked below.
        compare_values(ref["total"], res["total"], 7, f"water (T) {label} CCSD(T) total")

    tight_opts = {"e_convergence": 1e-10, "r_convergence": 1e-10, "t_cut_iter": 0.0}
    ref_tight = _run_dlpno_cc(scf_wfn, "dlpno-ccsd(t)", "cc-pvdz", use_cuest=False, extra_opts=tight_opts)
    gpu_tight = _run_dlpno_cc(scf_wfn, "dlpno-ccsd(t)", "cc-pvdz", use_cuest=True, extra_opts=tight_opts)
    compare_values(ref_tight["total"], gpu_tight["total"], 10, "water (T) tight fixed-point CCSD(T) total")


@uusing("cuest")
def test_cuest_dlpno_ccsd_pentane_sparse_and_tiling():
    _, scf_wfn = _run_scf(_PENTANE, "def2-svp", use_cuest=False)
    ref = _run_dlpno_cc(scf_wfn, "dlpno-ccsd", "def2-svp", use_cuest=False)
    gpu = _run_dlpno_cc(scf_wfn, "dlpno-ccsd", "def2-svp", use_cuest=True, gpu_mem_mb=0)
    cap = _run_dlpno_cc(scf_wfn, "dlpno-ccsd", "def2-svp", use_cuest=True, gpu_mem_mb=96)

    for label, res in [("gpu", gpu), ("cap96", cap)]:
        compare_values(ref["mp2"], res["mp2"], 7, f"pentane {label} MP2 total")
        compare_values(ref["ccsd"], res["ccsd"], 7, f"pentane {label} CCSD total")
        compare_values(ref["weak"], res["weak"], 7, f"pentane {label} weak pair")
        compare_values(ref["sc"], res["sc"], 8, f"pentane {label} SC pair")
        compare_values(ref["pno"], res["pno"], 7, f"pentane {label} PNO trunc")


@uusing("cuest")
def test_cuest_dlpno_ccsd_stage_toggles():
    _, scf_wfn = _run_scf(_WATER, "cc-pvdz", use_cuest=False)
    ref = _run_dlpno_cc(scf_wfn, "dlpno-ccsd", "cc-pvdz", use_cuest=False)

    combos = [
        ("df_only", True, False, False, False),
        ("pno_only", False, True, False, False),
        ("df_pno_no_lmp2", True, True, False, False),
        ("ccsd_only", False, False, False, True),
    ]
    for label, df_ints, pno, lmp2, ccsd in combos:
        res = _run_dlpno_cc(
            scf_wfn, "dlpno-ccsd", "cc-pvdz", use_cuest=True,
            df_ints=df_ints, pno=pno, lmp2=lmp2, ccsd=ccsd,
        )
        compare_values(ref["ccsd"], res["ccsd"], 8, f"water toggle {label} CCSD total")


@uusing("cuest")
def test_cuest_dlpno_ccsd_pentane_disk_q_streaming(tmp_path):
    _, scf_wfn = _run_scf(_PENTANE, "def2-svp", use_cuest=False)
    ref = _run_dlpno_cc(scf_wfn, "dlpno-ccsd", "def2-svp", use_cuest=False)

    out_disk = tmp_path / "pentane_disk_q.out"
    psi4.core.set_output_file(str(out_disk), False)
    disk_gpu = _run_dlpno_cc(
        scf_wfn, "dlpno-ccsd", "def2-svp", use_cuest=True, gpu_mem_mb=0,
        extra_opts={"write_qia_pno": True, "write_qab_pno": True},
    )
    compare_values(ref["ccsd"], disk_gpu["ccsd"], 7, "pentane disk Q-streaming CCSD total")
    txt_disk = out_disk.read_text(errors="replace")
    assert "cuEST GPU-Resident LCCSD summary" in txt_disk and "Q=host/disk-streamed" in txt_disk

    out_both = tmp_path / "pentane_disk_q_low_ovl.out"
    psi4.core.set_output_file(str(out_both), False)
    both_gpu = _run_dlpno_cc(
        scf_wfn, "dlpno-ccsd", "def2-svp", use_cuest=True, gpu_mem_mb=0,
        extra_opts={"write_qia_pno": True, "write_qab_pno": True, "low_memory_overlap": True},
    )
    compare_values(ref["ccsd"], both_gpu["ccsd"], 7, "pentane disk Q + low_memory_overlap GPU CCSD total")
    txt_both = out_both.read_text(errors="replace")
    assert "cuEST GPU-Resident LCCSD summary" in txt_both
    assert "Q=host/disk-streamed" in txt_both and "semi-direct BF" in txt_both


@uusing("cuest")
def test_cuest_dlpno_ccsdt_pentane_and_low_mem_ovl(tmp_path):
    _, scf_wfn = _run_scf(_PENTANE, "def2-svp", use_cuest=False)
    ref_t = _run_dlpno_cc(scf_wfn, "dlpno-ccsd(t)", "def2-svp", use_cuest=False)
    gpu_t = _run_dlpno_cc(scf_wfn, "dlpno-ccsd(t)", "def2-svp", use_cuest=True, gpu_mem_mb=0)
    cap_t = _run_dlpno_cc(scf_wfn, "dlpno-ccsd(t)", "def2-svp", use_cuest=True, gpu_mem_mb=96)
    disk_t = _run_dlpno_cc(
        scf_wfn, "dlpno-ccsd(t)", "def2-svp", use_cuest=True, gpu_mem_mb=0,
        extra_opts={"write_triples_intermediates": True, "write_triples_amplitudes": True},
    )
    for label, res in [("gpu", gpu_t), ("cap96", cap_t), ("disk", disk_t)]:
        compare_values(ref_t["ccsd"], res["ccsd"], 7, f"pentane (T) {label} CCSD total")
        compare_values(ref_t["t0"], res["t0"], 8, f"pentane (T) {label} (T0) energy")
        compare_values(ref_t["total"], res["total"], 7, f"pentane (T) {label} CCSD(T) total")

    out_low = tmp_path / "pentane_low_ovl.out"
    psi4.core.set_output_file(str(out_low), False)
    low_ovl = _run_dlpno_cc(
        scf_wfn, "dlpno-ccsd", "def2-svp", use_cuest=True, gpu_mem_mb=0,
        extra_opts={"low_memory_overlap": True},
    )
    compare_values(ref_t["ccsd"], low_ovl["ccsd"], 7, "pentane low_memory_overlap CCSD total")
    txt_low = out_low.read_text(errors="replace")
    assert "cuEST GPU-Resident LCCSD summary" in txt_low and "semi-direct BF" in txt_low


@uusing("cuest")
def test_cuest_dlpno_ccsdt_t0_and_stage_toggle():
    _, scf_w = _run_scf(_WATER, "cc-pvdz", use_cuest=False)
    ref_w = _run_dlpno_cc(scf_w, "dlpno-ccsd(t)", "cc-pvdz", use_cuest=False)
    ccsd_only_t = _run_dlpno_cc(scf_w, "dlpno-ccsd(t)", "cc-pvdz", use_cuest=True, triples=False)
    triples_only = _run_dlpno_cc(
        scf_w, "dlpno-ccsd(t)", "cc-pvdz", use_cuest=True,
        df_ints=False, pno=False, lmp2=False, ccsd=False, triples=True,
    )
    compare_values(ref_w["total"], ccsd_only_t["total"], 8, "water (T) triples=False CCSD(T) total")
    compare_values(ref_w["t0"], triples_only["t0"], 10, "water (T) triples_only (T0) energy")
    compare_values(ref_w["total"], triples_only["total"], 7, "water (T) triples_only CCSD(T) total")

    _, scf_p = _run_scf(_PENTANE, "def2-svp", use_cuest=False)
    ref_t0 = _run_dlpno_cc(scf_p, "dlpno-ccsd(t0)", "def2-svp", use_cuest=False)
    gpu_t0 = _run_dlpno_cc(scf_p, "dlpno-ccsd(t0)", "def2-svp", use_cuest=True, gpu_mem_mb=0)
    cap_t0 = _run_dlpno_cc(scf_p, "dlpno-ccsd(t0)", "def2-svp", use_cuest=True, gpu_mem_mb=96)
    for label, res in [("gpu", gpu_t0), ("cap96", cap_t0)]:
        compare_values(ref_t0["t0"], res["t0"], 8, f"pentane (T0) {label} (T0) energy")
        compare_values(ref_t0["total"], res["total"], 7, f"pentane (T0) {label} total")


@uusing("cuest")
def test_cuest_dlpno_ccsd_hybrid_and_host_packed_streaming(tmp_path):
    """Verify packed Q_ab (Tier-1), hybrid GPU+host-packed (Tier-1.5), and pure host-packed-streamed (Tier-2) inside GPU LCCSD."""
    propane = """
    0 1
    C  -1.275  -0.256   0.000
    C   0.000   0.585   0.000
    C   1.275  -0.256   0.000
    H  -2.164   0.382   0.000
    H  -1.325  -0.903   0.883
    H  -1.325  -0.903  -0.883
    H   0.000   1.248   0.876
    H   0.000   1.248  -0.876
    H   2.164   0.382   0.000
    H   1.325  -0.903   0.883
    H   1.325  -0.903  -0.883
    units angstrom
    symmetry c1
    no_reorient
    no_com
    """
    _, scf_wfn = _run_scf(propane, "aug-cc-pvdz", use_cuest=False)
    ref = _run_dlpno_cc(scf_wfn, "dlpno-ccsd", "aug-cc-pvdz", use_cuest=False)

    cases = [
        ("tier1_packed", 0, "Q=GPU-resident (packed Qab)"),
        ("tier15_hybrid", 440, "Q=hybrid ("),
        ("tier2_host_packed", 320, "Q=host-packed-streamed"),
    ]
    for label, cap_mb, expected_tag in cases:
        out_f = tmp_path / f"propane_{label}.out"
        psi4.core.set_output_file(str(out_f), False)
        res = _run_dlpno_cc(
            scf_wfn, "dlpno-ccsd", "aug-cc-pvdz", use_cuest=True, gpu_mem_mb=cap_mb,
        )
        compare_values(ref["ccsd"], res["ccsd"], 7, f"propane {label} CCSD total")
        txt = out_f.read_text(errors="replace")
        assert "cuEST GPU-Resident LCCSD summary" in txt, f"{label} fell back from GPU LCCSD"
        assert expected_tag in txt, f"{label} missing expected tag {expected_tag!r}"


@uusing("cuest")
def test_cuest_dlpno_ccsd_cartesian_aux_rejected():
    _, scf_wfn = _run_scf(_WATER, "cc-pvdz", use_cuest=False)
    with pytest.raises(RuntimeError, match="Cartesian"):
        _run_dlpno_cc(
            scf_wfn, "dlpno-ccsd", "cc-pvdz", use_cuest=True,
            extra_opts={"df_basis_cc": "6-31+g*", "puream": False},
        )
