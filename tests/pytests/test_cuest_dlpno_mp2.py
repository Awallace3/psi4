"""Correctness and memory-budget tests for cuEST-accelerated standalone DLPNO-MP2.

Covers:
  - Tier 1 same-wavefunction parity (frozen CPU SCF -> CPU vs cuEST DLPNO-MP2 DF Ints)
    on full-domain water (cc-pVDZ) and sparse decane (def2-SVP, nonzero dipole screening,
    strict auxiliary pair domains, unequal PNO ranks), in both stored and integral-direct
    modes.
  - Multi-tile invariance under tight DLPNO_GPU_MEMORY_MB caps and clean PSIEXCEPTION
    admission failure on an impossibly small cap (no process abort).
  - Tier 2 end-to-end parity (cuEST DF-RHF SCF + cuEST DLPNO-MP2 DF Ints vs CPU) and
    Arm B (cuEST SCF only) vs Arm C (cuEST SCF + DF Ints).
  - Explicit rejection of Cartesian DF_BASIS_MP2 (6-31+G*, puream=False) and parity on
    Cartesian primary + spherical auxiliary basis.
"""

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

# Extended all-trans n-decane (C10H22, 32 atoms): triggers dipole pair screening,
# strict auxiliary subdomains, and unequal PNO ranks (5-55) in ~5s on CPU.
_DECANE = """
0 1
C   -5.7365   0.3788   0.0000
C   -4.4622  -0.4616   0.0000
C   -3.1879   0.3788   0.0000
C   -1.9136  -0.4616   0.0000
C   -0.6393   0.3788   0.0000
C    0.6350  -0.4616   0.0000
C    1.9093   0.3788   0.0000
C    3.1836  -0.4616   0.0000
C    4.4579   0.3788   0.0000
C    5.7322  -0.4616   0.0000
H   -6.6258  -0.2591   0.0000
H   -5.7866   1.0258   0.8832
H   -5.7866   1.0258  -0.8832
H   -4.4622  -1.1243   0.8759
H   -4.4622  -1.1243  -0.8759
H   -3.1879   1.0415   0.8759
H   -3.1879   1.0415  -0.8759
H   -1.9136  -1.1243   0.8759
H   -1.9136  -1.1243  -0.8759
H   -0.6393   1.0415   0.8759
H   -0.6393   1.0415  -0.8759
H    0.6350  -1.1243   0.8759
H    0.6350  -1.1243  -0.8759
H    1.9093   1.0415   0.8759
H    1.9093   1.0415  -0.8759
H    3.1836  -1.1243   0.8759
H    3.1836  -1.1243  -0.8759
H    4.4579   1.0415   0.8759
H    4.4579   1.0415  -0.8759
H    6.6215   0.1763   0.0000
H    5.7823  -1.1086   0.8832
H    5.7823  -1.1086  -0.8832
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


def _extract_mp2_vars(total):
    return {
        "scf": psi4.variable("SCF TOTAL ENERGY"),
        "corr": psi4.variable("MP2 CORRELATION ENERGY"),
        "os": psi4.variable("MP2 OPPOSITE-SPIN CORRELATION ENERGY"),
        "ss": psi4.variable("MP2 SAME-SPIN CORRELATION ENERGY"),
        "total": total,
    }


def _run_scf(geom, basis, use_cuest, freeze_core=True, extra_opts=None):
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


def _run_dlpno_on_ref(scf_wfn, basis, use_cuest, df_ints_gpu=True, pno_gpu=False, lmp2_gpu=False,
                      ints_direct=False, gpu_mem_mb=0, freeze_core=True, extra_opts=None):
    psi4.core.clean_options()
    psi4.core.clean_variables()
    psi4.core.set_num_threads(4)
    opts = {
        "basis": basis,
        "reference": "rhf",
        "scf_type": "df",
        "mp2_type": "df",
        "freeze_core": freeze_core,
        "pno_convergence": "normal",
        "e_convergence": 1e-9,
        "d_convergence": 1e-9,
        "r_convergence": 1e-9,
        "ints_tolerance": 1e-12,
        "use_cuest": use_cuest,
        "cuest_mixed_precision": False,
        "cuest_ints_direct": ints_direct,
        "dlpno_cuest_df_ints": df_ints_gpu,
        "dlpno_cuest_pno_transform": pno_gpu,
        "dlpno_cuest_lmp2": lmp2_gpu,
        "dlpno_gpu_memory_mb": gpu_mem_mb,
    }
    if extra_opts:
        opts.update(extra_opts)
    psi4.set_options(opts)
    total = psi4.energy("dlpno-mp2", ref_wfn=scf_wfn)
    return _extract_mp2_vars(total)


def _run_end_to_end(geom, basis, use_cuest, df_ints_gpu=True, pno_gpu=False, lmp2_gpu=False, ints_direct=False,
                    freeze_core=True, extra_opts=None):
    _reset()
    mol = psi4.geometry(geom)
    opts = {
        "basis": basis,
        "reference": "rhf",
        "scf_type": "df",
        "mp2_type": "df",
        "freeze_core": freeze_core,
        "pno_convergence": "normal",
        "e_convergence": 1e-9,
        "d_convergence": 1e-9,
        "r_convergence": 1e-9,
        "ints_tolerance": 1e-12,
        "save_jk": False,
        "use_cuest": use_cuest,
        "cuest_mixed_precision": False,
        "cuest_ints_direct": ints_direct,
        "dlpno_cuest_df_ints": df_ints_gpu,
        "dlpno_cuest_pno_transform": pno_gpu,
        "dlpno_cuest_lmp2": lmp2_gpu,
    }
    if extra_opts:
        opts.update(extra_opts)
    psi4.set_options(opts)
    total = psi4.energy("dlpno-mp2", molecule=mol)
    return _extract_mp2_vars(total)


@uusing("cuest")
@uusing("cuda_cc8")
@pytest.mark.quick
@pytest.mark.parametrize("freeze_core", [True, False], ids=["frozen_core", "all_electron"])
@pytest.mark.parametrize("ints_direct", [False, True], ids=["stored", "direct"])
def test_cuest_dlpno_mp2_water_frozen_ref_parity(freeze_core, ints_direct):
    _, scf_wfn = _run_scf(_WATER, "cc-pvdz", use_cuest=False, freeze_core=freeze_core)
    cpu = _run_dlpno_on_ref(scf_wfn, "cc-pvdz", use_cuest=False, freeze_core=freeze_core)
    gpu = _run_dlpno_on_ref(scf_wfn, "cc-pvdz", use_cuest=True, df_ints_gpu=True,
                            ints_direct=ints_direct, freeze_core=freeze_core)

    assert cpu["corr"] < -0.15
    for key in ("total", "corr", "os", "ss"):
        assert compare_values(cpu[key], gpu[key], 1e-9, f"water frozen-ref {key}")


@uusing("cuest")
@uusing("cuda_cc8")
@pytest.mark.quick
def test_cuest_dlpno_mp2_water_end_to_end():
    cpu = _run_end_to_end(_WATER, "cc-pvdz", use_cuest=False)
    arm_b = _run_end_to_end(_WATER, "cc-pvdz", use_cuest=True, df_ints_gpu=False)
    arm_c = _run_end_to_end(_WATER, "cc-pvdz", use_cuest=True, df_ints_gpu=True)

    for label, res in (("arm_b", arm_b), ("arm_c", arm_c)):
        assert compare_values(cpu["scf"], res["scf"], 1e-8, f"water {label} scf")
        assert compare_values(cpu["total"], res["total"], 1e-8, f"water {label} total")
        assert compare_values(cpu["os"], res["os"], 1e-8, f"water {label} os")
        assert compare_values(cpu["ss"], res["ss"], 1e-8, f"water {label} ss")


@uusing("cuest")
@uusing("cuda_cc8")
@pytest.mark.parametrize("ints_direct", [False, True], ids=["stored", "direct"])
def test_cuest_dlpno_mp2_decane_sparse_parity(ints_direct):
    # Tier 1: identical converged orbitals -> <= 1e-9 Eh parity on sparse decane.
    _, scf_wfn = _run_scf(_DECANE, "def2-svp", use_cuest=False)
    cpu = _run_dlpno_on_ref(scf_wfn, "def2-svp", use_cuest=False)
    gpu = _run_dlpno_on_ref(scf_wfn, "def2-svp", use_cuest=True, df_ints_gpu=True, ints_direct=ints_direct)

    assert cpu["corr"] < -1.0
    for key in ("total", "corr", "os", "ss"):
        assert compare_values(cpu[key], gpu[key], 1e-9, f"decane frozen-ref ({ints_direct}) {key}")


@uusing("cuest")
@uusing("cuda_cc8")
def test_cuest_dlpno_mp2_decane_end_to_end_and_tiling():
    # Tier 2 end-to-end: cuEST SCF + cuEST DF Ints vs CPU, plus multi-tile cap invariance.
    # Independent cuEST SCF runs have ~1e-11 Eh atomic-reduction jitter, which shifts
    # discrete PNO truncation boundaries on symmetric decane by ~1.7e-7 Eh even in CPU DLPNO.
    cpu = _run_end_to_end(_DECANE, "def2-svp", use_cuest=False)
    arm_b = _run_end_to_end(_DECANE, "def2-svp", use_cuest=True, df_ints_gpu=False)
    arm_c = _run_end_to_end(_DECANE, "def2-svp", use_cuest=True, df_ints_gpu=True)

    assert compare_values(cpu["scf"], arm_b["scf"], 1e-8, "decane arm_b scf")
    assert compare_values(cpu["total"], arm_b["total"], 1e-6, "decane arm_b total")
    assert compare_values(cpu["scf"], arm_c["scf"], 1e-8, "decane arm_c scf")
    assert compare_values(cpu["total"], arm_c["total"], 1e-6, "decane arm_c total")

    # Tier 1 on the same cuEST SCF wavefunction: Arm B vs Arm C (<= 1e-9 Eh),
    # multi-tile cap (256 MiB, multiple LMO tiles) vs single-tile cap (512 MiB, <= 1e-11 Eh),
    # and clean budget-admission PSIEXCEPTION when DFMO scratch exceeds a 64 MiB cap.
    _, gpu_scf_wfn = _run_scf(_DECANE, "def2-svp", use_cuest=True, freeze_core=True)
    ref_b = _run_dlpno_on_ref(gpu_scf_wfn, "def2-svp", use_cuest=True, df_ints_gpu=False)
    cap_small = _run_dlpno_on_ref(gpu_scf_wfn, "def2-svp", use_cuest=True, df_ints_gpu=True,
                                  ints_direct=True, gpu_mem_mb=256)
    cap_large = _run_dlpno_on_ref(gpu_scf_wfn, "def2-svp", use_cuest=True, df_ints_gpu=True,
                                  ints_direct=True, gpu_mem_mb=512)

    for key in ("total", "corr", "os", "ss"):
        assert compare_values(ref_b[key], cap_small[key], 1e-9, f"decane cap 256 MiB {key}")
        assert compare_values(cap_small[key], cap_large[key], 1e-11, f"decane 256 vs 512 MiB {key}")

    # With Q-chunking disabled (-1), a 64 MiB cap cleanly rejects the unchunked direct DFMO tile;
    # with default auto Q-chunking (0), decane now succeeds under 64 MiB and matches CPU parity.
    with pytest.raises(RuntimeError, match="does not fit inside GPU budget"):
        _run_dlpno_on_ref(gpu_scf_wfn, "def2-svp", use_cuest=True, df_ints_gpu=True,
                          ints_direct=True, gpu_mem_mb=64,
                          extra_opts={"dlpno_cuest_df_q_chunk_atoms": -1})

    cap_qchunk = _run_dlpno_on_ref(gpu_scf_wfn, "def2-svp", use_cuest=True, df_ints_gpu=True,
                                   ints_direct=True, gpu_mem_mb=64)
    for key in ("total", "corr", "os", "ss"):
        assert compare_values(ref_b[key], cap_qchunk[key], 1e-9, f"decane auto q-chunk 64 MiB {key}")


@uusing("cuest")
@uusing("cuda_cc8")
@pytest.mark.quick
def test_cuest_dlpno_mp2_memory_admission_fails_cleanly():
    _, scf_wfn = _run_scf(_WATER, "cc-pvdz", use_cuest=False)
    with pytest.raises(RuntimeError, match="exceeds"):
        _run_dlpno_on_ref(scf_wfn, "cc-pvdz", use_cuest=True, df_ints_gpu=True, gpu_mem_mb=1)


@uusing("cuest")
@uusing("cuda_cc8")
@pytest.mark.quick
def test_cuest_dlpno_mp2_cartesian_aux_rejected_and_mixed_puream_passes():
    # dlpnomp2-3 pattern: global puream=False makes DF_BASIS_MP2 Cartesian -> must reject cleanly.
    _, cart_scf_wfn = _run_scf(_WATER, "6-31+g*", use_cuest=False, extra_opts={"puream": False})
    with pytest.raises(RuntimeError, match="Cartesian|spherical-harmonic"):
        _run_dlpno_on_ref(cart_scf_wfn, "6-31+g*", use_cuest=True, df_ints_gpu=True,
                          extra_opts={"puream": False})

    # Cartesian primary (6-31+g*, puream=False) with an explicitly spherical DF_BASIS_MP2 must pass.
    # Build spherical DF_BASIS_MP2 explicitly and run on frozen ref_wfn.
    mol = cart_scf_wfn.molecule()
    psi4.core.clean_options()
    psi4.set_options({"puream": True})
    sph_aux = psi4.core.BasisSet.build(mol, "DF_BASIS_MP2", "def2-svp-ri", "RIFIT", "6-31+g*", puream=True)
    assert sph_aux.has_puream()
    assert not cart_scf_wfn.basisset().has_puream()
    cart_scf_wfn.set_basisset("DF_BASIS_MP2", sph_aux)

    # Compare CPU vs cuEST directly when DF_BASIS_MP2 is spherical and primary is Cartesian.
    cpu = _run_dlpno_on_ref(cart_scf_wfn, "6-31+g*", use_cuest=False,
                            extra_opts={"puream": True, "df_basis_mp2": "def2-svp-ri"})
    gpu = _run_dlpno_on_ref(cart_scf_wfn, "6-31+g*", use_cuest=True, df_ints_gpu=True,
                            extra_opts={"puream": True, "df_basis_mp2": "def2-svp-ri"})
    for key in ("total", "corr", "os", "ss"):
        assert compare_values(cpu[key], gpu[key], 1e-9, f"cartesian-primary spherical-aux {key}")


@uusing("cuest")
@uusing("cuda_cc8")
@pytest.mark.quick
def test_cuest_dlpno_mp2_gpu_lmp2_water_and_h2_parity():
    # Single-LMO H2 (zero coupling edges) + multi-LMO water (resident GPU overlaps + LMP2).
    h2 = """
    0 1
    H 0.0 0.0 0.0
    H 0.0 0.0 0.74
    units angstrom
    symmetry c1
    no_reorient
    no_com
    """
    _, h2_wfn = _run_scf(h2, "cc-pvdz", use_cuest=False, freeze_core=False)
    h2_cpu = _run_dlpno_on_ref(h2_wfn, "cc-pvdz", use_cuest=False, freeze_core=False)
    h2_gpu = _run_dlpno_on_ref(h2_wfn, "cc-pvdz", use_cuest=True, df_ints_gpu=True, lmp2_gpu=True, freeze_core=False)
    for key in ("total", "corr", "os", "ss"):
        assert compare_values(h2_cpu[key], h2_gpu[key], 1e-9, f"h2 gpu-lmp2 {key}")

    _, w_wfn = _run_scf(_WATER, "cc-pvdz", use_cuest=False, freeze_core=True)
    w_cpu = _run_dlpno_on_ref(w_wfn, "cc-pvdz", use_cuest=False, freeze_core=True)
    w_gpu = _run_dlpno_on_ref(w_wfn, "cc-pvdz", use_cuest=True, df_ints_gpu=True, lmp2_gpu=True, freeze_core=True)
    for key in ("total", "corr", "os", "ss"):
        assert compare_values(w_cpu[key], w_gpu[key], 1e-9, f"water gpu-lmp2 {key}")


@uusing("cuest")
@uusing("cuda_cc8")
def test_cuest_dlpno_mp2_gpu_lmp2_decane_resident_and_streamed():
    # Sparse decane: test isolated GPU Overlaps+LMP2, combined DF Ints+Overlaps+LMP2,
    # and forced host-streamed S_pno + host DIIS under a tight 32 MiB cap.
    _, scf_wfn = _run_scf(_DECANE, "def2-svp", use_cuest=False, freeze_core=True)
    cpu = _run_dlpno_on_ref(scf_wfn, "def2-svp", use_cuest=False, freeze_core=True)
    lmp2_only = _run_dlpno_on_ref(scf_wfn, "def2-svp", use_cuest=True, df_ints_gpu=False, lmp2_gpu=True,
                                  freeze_core=True)
    combined = _run_dlpno_on_ref(scf_wfn, "def2-svp", use_cuest=True, df_ints_gpu=True, lmp2_gpu=True,
                                 freeze_core=True)
    streamed = _run_dlpno_on_ref(scf_wfn, "def2-svp", use_cuest=True, df_ints_gpu=False, lmp2_gpu=True,
                                 gpu_mem_mb=32, freeze_core=True)

    for key in ("total", "corr", "os", "ss"):
        assert compare_values(cpu[key], lmp2_only[key], 1e-9, f"decane gpu-lmp2-only {key}")
        assert compare_values(cpu[key], combined[key], 1e-9, f"decane gpu-df+lmp2 {key}")
        assert compare_values(lmp2_only[key], streamed[key], 1e-11, f"decane resident vs 32MiB streamed {key}")


@uusing("cuest")
@uusing("cuda_cc8")
@pytest.mark.quick
@pytest.mark.parametrize("basis", ["cc-pvdz", "aug-cc-pvdz"], ids=["cc-pvdz", "aug-cc-pvdz"])
def test_cuest_dlpno_mp2_gpu_pno_transform_water_parity(basis):
    _, scf_wfn = _run_scf(_WATER, basis, use_cuest=False, freeze_core=True)
    cpu = _run_dlpno_on_ref(scf_wfn, basis, use_cuest=False, freeze_core=True)
    pno_only = _run_dlpno_on_ref(scf_wfn, basis, use_cuest=True, df_ints_gpu=False, pno_gpu=True,
                                 lmp2_gpu=False, freeze_core=True)
    full_gpu = _run_dlpno_on_ref(scf_wfn, basis, use_cuest=True, df_ints_gpu=True, pno_gpu=True,
                                 lmp2_gpu=True, freeze_core=True)

    for key in ("total", "corr", "os", "ss"):
        assert compare_values(cpu[key], pno_only[key], 1e-9, f"water {basis} gpu-pno-only {key}")
        assert compare_values(cpu[key], full_gpu[key], 1e-9, f"water {basis} full-gpu {key}")


@uusing("cuest")
@uusing("cuda_cc8")
def test_cuest_dlpno_mp2_full_gpu_pipeline_decane_and_chunking():
    # Full Phase 1 + 2A + 2B pipeline on sparse decane, plus chunked GPU cap invariance.
    _, scf_wfn = _run_scf(_DECANE, "def2-svp", use_cuest=False, freeze_core=True)
    cpu = _run_dlpno_on_ref(scf_wfn, "def2-svp", use_cuest=False, freeze_core=True)
    full_gpu = _run_dlpno_on_ref(scf_wfn, "def2-svp", use_cuest=True, df_ints_gpu=True,
                                 pno_gpu=True, lmp2_gpu=True, freeze_core=True)
    chunked_pno = _run_dlpno_on_ref(scf_wfn, "def2-svp", use_cuest=True, df_ints_gpu=False,
                                    pno_gpu=True, lmp2_gpu=True, gpu_mem_mb=128, freeze_core=True)

    for key in ("total", "corr", "os", "ss"):
        # Symmetric decane can sit on a single near-S_CUT (1e-8) PartialCholesky Schur pivot between
        # blocked CPU DPSTRF and unblocked GPU FMA (~2.5e-7 to ~1.0e-6 Eh across CPU/MKL BLAS
        # microarchitectures); GPU-resident vs host-pinned cap invariance remains exact to <= 1e-11 Eh.
        assert compare_values(cpu[key], full_gpu[key], 2e-6, f"decane full-gpu {key}")
        assert compare_values(full_gpu[key], chunked_pno[key], 1e-11, f"decane full-gpu vs 128MiB chunked {key}")


@uusing("cuest")
@uusing("cuda_cc8")
@pytest.mark.quick
def test_cuest_dlpno_mp2_qchunked_parity_water_and_decane(tmp_path):
    # Explicit multi-chunk RI-atom Q-chunking parity vs CPU (<= 1e-9 Eh) and unchunked GPU (<= 1e-11 Eh).
    _, w_scf = _run_scf(_WATER, "cc-pvdz", use_cuest=False, freeze_core=True)
    w_cpu = _run_dlpno_on_ref(w_scf, "cc-pvdz", use_cuest=False, freeze_core=True)
    w_gpu = _run_dlpno_on_ref(w_scf, "cc-pvdz", use_cuest=True, df_ints_gpu=True,
                              pno_gpu=True, lmp2_gpu=True, freeze_core=True)
    out_w = tmp_path / "water_qchunk.out"
    psi4.core.set_output_file(str(out_w), False)
    w_qc = _run_dlpno_on_ref(w_scf, "cc-pvdz", use_cuest=True, df_ints_gpu=True,
                             pno_gpu=True, lmp2_gpu=True, freeze_core=True,
                             extra_opts={"dlpno_cuest_df_q_chunk_atoms": 1})
    txt_w = out_w.read_text(errors="replace")
    assert "Q-chunked stored" in txt_w and "chunks=3" in txt_w
    for key in ("total", "corr", "os", "ss"):
        assert compare_values(w_cpu[key], w_qc[key], 1e-9, f"water q-chunk vs cpu {key}")
        assert compare_values(w_gpu[key], w_qc[key], 1e-11, f"water q-chunk vs gpu {key}")

    _, d_scf = _run_scf(_DECANE, "def2-svp", use_cuest=False, freeze_core=True)
    d_cpu = _run_dlpno_on_ref(d_scf, "def2-svp", use_cuest=False, freeze_core=True)
    d_gpu = _run_dlpno_on_ref(d_scf, "def2-svp", use_cuest=True, df_ints_gpu=True,
                              pno_gpu=False, lmp2_gpu=False, freeze_core=True)
    out_d = tmp_path / "decane_qchunk.out"
    psi4.core.set_output_file(str(out_d), False)
    d_qc = _run_dlpno_on_ref(d_scf, "def2-svp", use_cuest=True, df_ints_gpu=True,
                             pno_gpu=False, lmp2_gpu=False, freeze_core=True,
                             extra_opts={"dlpno_cuest_df_q_chunk_atoms": 8})
    txt_d = out_d.read_text(errors="replace")
    assert "Q-chunked stored" in txt_d and "chunks=4" in txt_d
    for key in ("total", "corr", "os", "ss"):
        assert compare_values(d_cpu[key], d_qc[key], 1e-9, f"decane q-chunk vs cpu {key}")
        assert compare_values(d_gpu[key], d_qc[key], 1e-11, f"decane q-chunk vs gpu {key}")

    # Regime B auto-speedup: host-sparse integral-direct with >= 2 LMO tiles auto-switches to Q-chunked stored.
    out_rb = tmp_path / "decane_regime_b.out"
    psi4.core.set_output_file(str(out_rb), False)
    d_rb = _run_dlpno_on_ref(d_scf, "def2-svp", use_cuest=True, df_ints_gpu=True,
                             pno_gpu=False, lmp2_gpu=False, ints_direct=True,
                             gpu_mem_mb=256, freeze_core=True)
    txt_rb = out_rb.read_text(errors="replace")
    assert "Q-chunked stored" in txt_rb
    for key in ("total", "corr", "os", "ss"):
        assert compare_values(d_cpu[key], d_rb[key], 1e-9, f"decane regime-b auto q-chunk {key}")
        assert compare_values(d_gpu[key], d_rb[key], 1e-11, f"decane regime-b vs gpu {key}")


@uusing("cuest")
@uusing("cuda_cc8")
def test_cuest_dlpno_mp2_high_am_br_and_jqz_direct_fallback(tmp_path):
    # High-AM RI shells (H on Br/jTZ and O/jQZ, I (L=6) on Br/jQZ) and counterpoise ghost centers:
    # verify both unconstrained auto direct=true and forced multi-chunk Q-chunked stored parity.
    hbr = """
    0 1
    Br  0.000000  0.000000  0.000000
    H   0.000000  0.000000  1.414000
    units angstrom
    symmetry c1
    no_reorient
    no_com
    """
    hbr_cp_ghost = """
    0 1
    Br  0.000000  0.000000  0.000000
    H   0.000000  0.000000  1.414000
    @O  0.000000  0.000000  4.200000
    @H  0.000000 -0.757000  4.787000
    @H  0.000000  0.757000  4.787000
    units angstrom
    symmetry c1
    no_reorient
    no_com
    """

    # 1. HBr / jun-cc-pVTZ (Br has H (L=5) RI shells): auto direct + forced 2 chunks.
    _, hbr_jtz_scf = _run_scf(hbr, "jun-cc-pvtz", use_cuest=False, freeze_core=True)
    hbr_jtz_cpu = _run_dlpno_on_ref(hbr_jtz_scf, "jun-cc-pvtz", use_cuest=False, freeze_core=True)
    hbr_jtz_auto = _run_dlpno_on_ref(hbr_jtz_scf, "jun-cc-pvtz", use_cuest=True, df_ints_gpu=True,
                                     pno_gpu=True, lmp2_gpu=True, ints_direct=True, freeze_core=True)
    out_br_2c = tmp_path / "hbr_jtz_2chunk.out"
    psi4.core.set_output_file(str(out_br_2c), False)
    hbr_jtz_2c = _run_dlpno_on_ref(hbr_jtz_scf, "jun-cc-pvtz", use_cuest=True, df_ints_gpu=True,
                                   pno_gpu=True, lmp2_gpu=True, ints_direct=True, freeze_core=True,
                                   extra_opts={"dlpno_cuest_df_q_chunk_atoms": 1})
    assert "Q-chunked stored" in out_br_2c.read_text(errors="replace")
    for label, res in (("auto", hbr_jtz_auto), ("2chunk", hbr_jtz_2c)):
        for key in ("total", "corr", "os", "ss"):
            assert compare_values(hbr_jtz_cpu[key], res[key], 1e-9, f"HBr jTZ {label} {key}")
    for key in ("total", "corr", "os", "ss"):
        assert compare_values(hbr_jtz_auto[key], hbr_jtz_2c[key], 1e-11, f"HBr jTZ auto vs 2chunk {key}")

    # 2. Counterpoise ghost monomer with Br (HBr + @H2O, jun-cc-pVTZ), forced multi-chunk.
    _, ghost_scf = _run_scf(hbr_cp_ghost, "jun-cc-pvtz", use_cuest=False, freeze_core=True)
    ghost_cpu = _run_dlpno_on_ref(ghost_scf, "jun-cc-pvtz", use_cuest=False, freeze_core=True)
    ghost_auto = _run_dlpno_on_ref(ghost_scf, "jun-cc-pvtz", use_cuest=True, df_ints_gpu=True,
                                   pno_gpu=True, lmp2_gpu=True, ints_direct=True, freeze_core=True)
    out_ghost = tmp_path / "hbr_ghost_jtz_2chunk.out"
    psi4.core.set_output_file(str(out_ghost), False)
    ghost_gpu = _run_dlpno_on_ref(ghost_scf, "jun-cc-pvtz", use_cuest=True, df_ints_gpu=True,
                                  pno_gpu=True, lmp2_gpu=True, ints_direct=True, freeze_core=True,
                                  extra_opts={"dlpno_cuest_df_q_chunk_atoms": 2})
    assert "Q-chunked stored" in out_ghost.read_text(errors="replace")
    for key in ("total", "corr", "os", "ss"):
        assert compare_values(ghost_cpu[key], ghost_gpu[key], 1e-9, f"HBr+@H2O jTZ ghost q-chunk {key}")
        assert compare_values(ghost_auto[key], ghost_gpu[key], 1e-11, f"HBr+@H2O jTZ auto vs q-chunk {key}")

    # 3. H2O / jun-cc-pVQZ (G primary + H RI): auto direct + forced 3 chunks.
    _, w_jqz_scf = _run_scf(_WATER, "jun-cc-pvqz", use_cuest=False, freeze_core=True)
    w_jqz_cpu = _run_dlpno_on_ref(w_jqz_scf, "jun-cc-pvqz", use_cuest=False, freeze_core=True)
    w_jqz_auto = _run_dlpno_on_ref(w_jqz_scf, "jun-cc-pvqz", use_cuest=True, df_ints_gpu=True,
                                   pno_gpu=True, lmp2_gpu=True, ints_direct=True, freeze_core=True)
    out_jqz_3c = tmp_path / "water_jqz_3chunk.out"
    psi4.core.set_output_file(str(out_jqz_3c), False)
    w_jqz_3c = _run_dlpno_on_ref(w_jqz_scf, "jun-cc-pvqz", use_cuest=True, df_ints_gpu=True,
                                 pno_gpu=True, lmp2_gpu=True, ints_direct=True, freeze_core=True,
                                 extra_opts={"dlpno_cuest_df_q_chunk_atoms": 1})
    assert "Q-chunked stored" in out_jqz_3c.read_text(errors="replace")
    for label, res in (("auto", w_jqz_auto), ("3chunk", w_jqz_3c)):
        for key in ("total", "corr", "os", "ss"):
            assert compare_values(w_jqz_cpu[key], res[key], 1e-9, f"water jQZ {label} {key}")
    for key in ("total", "corr", "os", "ss"):
        assert compare_values(w_jqz_auto[key], w_jqz_3c[key], 1e-11, f"water jQZ auto vs 3chunk {key}")

    # 4. HBr / jun-cc-pVQZ (G primary + I (L=6) RI on Br): auto direct + forced 2 chunks.
    _, hbr_jqz_scf = _run_scf(hbr, "jun-cc-pvqz", use_cuest=False, freeze_core=True)
    hbr_jqz_cpu = _run_dlpno_on_ref(hbr_jqz_scf, "jun-cc-pvqz", use_cuest=False, freeze_core=True)
    hbr_jqz_auto = _run_dlpno_on_ref(hbr_jqz_scf, "jun-cc-pvqz", use_cuest=True, df_ints_gpu=True,
                                     pno_gpu=True, lmp2_gpu=True, ints_direct=True, freeze_core=True)
    out_br_jqz = tmp_path / "hbr_jqz_2chunk.out"
    psi4.core.set_output_file(str(out_br_jqz), False)
    hbr_jqz_gpu = _run_dlpno_on_ref(hbr_jqz_scf, "jun-cc-pvqz", use_cuest=True, df_ints_gpu=True,
                                    pno_gpu=True, lmp2_gpu=True, ints_direct=True, freeze_core=True,
                                    extra_opts={"dlpno_cuest_df_q_chunk_atoms": 1})
    assert "Q-chunked stored" in out_br_jqz.read_text(errors="replace")
    for label, res in (("auto", hbr_jqz_auto), ("2chunk", hbr_jqz_gpu)):
        for key in ("total", "corr", "os", "ss"):
            assert compare_values(hbr_jqz_cpu[key], res[key], 1e-9, f"HBr jQZ I-shell {label} {key}")
    for key in ("total", "corr", "os", "ss"):
        assert compare_values(hbr_jqz_auto[key], hbr_jqz_gpu[key], 1e-11, f"HBr jQZ auto vs 2chunk {key}")
