"""
GPU-accelerated SAPT(DFT)-D4(I) through cuEST.

The supported GPU configuration is deliberately narrow:

    SAPT_DFT_INDUCTION_TYPE = NONE   (induction comes from delta HF)
    dispersion              = -D4(I) (empirical, no TDDFT response needed)

With explicit GRAC shifts, these tests run three HF SCFs for the delta-HF
segment (dimer, monomer A, monomer B) and two monomer DFT SCFs. ``USE_CUEST``
selects GPU DF J/K in those SCFs and in the SAPT tensor contractions. XC and
eligible matrix chains have separate GPU switches; not every SAPT stage runs
on the device. Automatic GRAC's additional monomer/cation SCFs are not covered.

These tests pin five things:
  1. ``USE_CUEST`` is *optional*: the cuEST run must reproduce the CPU run.
  2. GPU DF J/K coverage is complete: no CPU DF J/K object is constructed anywhere
     in the SAPT(DFT) driver when it is on.
  3. Nonzero monomer GRAC shifts with cuEST XC reproduce the CPU result,
     and differ from the unshifted result (the correction is not dropped).
  4. ``CUEST_XC false`` also supports GRAC while keeping cuEST DF J/K.
  5. The cuBLAS path through the SAPT electrostatics and exchange tensors, which
     ``CUEST_GEMM_MIN_DIM`` normally keeps switched off for a system this small,
     reproduces the einsums path when it is forced on.

With GPU XC, GRAC uses CUDA LibXC when available, or SuperFunctional host
evaluation on cuEST grid densities otherwise. Both routes pass the corrected
potential to cuEST for AO integration without CPU collocation blocks.
``CUEST_XC false`` instead uses the ordinary CPU grid. Response-based
induction/dispersion remain outside this GPU-XC configuration; these tests use
delta HF and D4(I) instead.
"""

import contextlib

import numpy as np
import pytest

import psi4

from addons import uusing

pytestmark = [pytest.mark.psi, pytest.mark.api]

# Neutral water dimer, near equilibrium.
_water_dimer = """
0 1
O   -0.702196054   -0.056060256   0.009942262
H   -1.022193224    0.846775782   -0.011488714
H    0.257521062    0.042121496    0.005218999
--
0 1
O    2.268880784    0.026340101    0.000508029
H    2.645502399   -0.412039965    0.766632411
H    2.641145101   -0.449872874   -0.744894473
units angstrom
"""

_components = [
    "SAPT ELST ENERGY",
    "SAPT EXCH ENERGY",
    "SAPT IND ENERGY",
    "SAPT DISP ENERGY",
    "SAPT TOTAL ENERGY",
]


def _run_saptdft_d4i(use_cuest, outfile, extra_options=None, grac=0.0):
    """Run SAPT(DFT)-D4(I) with induction from delta HF; return components and output text.

    ``grac`` is applied to both monomers. Zero-shift and GRAC-shifted runs
    exercise separate functional-evaluation paths.
    Setting the two shift options explicitly (even to zero) is what tells the
    driver not to auto-compute them, so ``SAPT_DFT_GRAC_COMPUTE`` stays "NONE".
    """
    psi4.core.clean()
    psi4.core.clean_options()
    psi4.core.set_output_file(str(outfile), False)

    psi4.geometry(_water_dimer)
    options = {
        "basis": "cc-pvdz",
        "scf_type": "df",
        "SAPT_DFT_FUNCTIONAL": "pbe0",
        "SAPT_DFT_GRAC_SHIFT_A": grac,
        "SAPT_DFT_GRAC_SHIFT_B": grac,
        "SAPT_DFT_INDUCTION_TYPE": "NONE",
        "SAPT_DFT_DO_DHF": True,
        "ORBITAL_OPTIMIZER_PACKAGE": "INTERNAL",
        "USE_CUEST": use_cuest,
        # Compare against the CPU in like precision; the mixed-precision
        # cuEST path is exercised separately below.
        "CUEST_MIXED_PRECISION": False,
    }
    if extra_options:
        options.update(extra_options)
    psi4.set_options(options)

    psi4.energy("sapt(dft)-d4(i)")
    values = {key: psi4.variable(key) for key in _components}

    psi4.core.close_outfile()
    text = outfile.read_text()
    psi4.core.clean()
    return values, text


@pytest.mark.saptdft
@pytest.mark.cuest
@pytest.mark.dftd4
@uusing("cuest")
@uusing("cuda_cc8")
@uusing("dftd4")
def test_saptdft_cuest_d4i_matches_cpu(tmp_path):
    """cuEST must be an opt-in accelerator, not a change in answer."""
    ref, ref_text = _run_saptdft_d4i(False, tmp_path / "cpu.out")
    gpu, gpu_text = _run_saptdft_d4i(True, tmp_path / "gpu.out")

    for key in _components:
        assert psi4.compare_values(ref[key], gpu[key], 6, f"cuEST vs CPU: {key}")

    # The reference run must not have touched the GPU builder, and the cuEST
    # run must not have fallen back to a CPU DF J/K anywhere in the driver.
    assert "cuESTJK" not in ref_text
    assert "DiskDFJK: Density-Fitted J/K Matrices" not in gpu_text
    assert "MemDFJK: Density-Fitted J/K Matrices" not in gpu_text


@pytest.mark.saptdft
@pytest.mark.cuest
@pytest.mark.dftd4
@uusing("cuest")
@uusing("cuda_cc8")
@uusing("dftd4")
def test_saptdft_cuest_d4i_covers_all_scf(tmp_path):
    """Both the delta-HF and the DFT segments must build cuESTJK objects."""
    _, text = _run_saptdft_d4i(True, tmp_path / "gpu.out")

    banner = "==> cuESTJK: GPU-Accelerated J/K Matrices <=="
    n_cuest = text.count(banner)

    # The dimer HF SCF builds one J/K that both HF monomers reuse, and the DFT
    # monomer A SCF builds another that DFT monomer B and the SAPT terms reuse.
    assert n_cuest >= 2, f"expected >= 2 cuESTJK builders, found {n_cuest}"

    # All five SCFs in this configuration must have run.
    for banner_text in [
        "SAPT(DFT): delta HF Dimer",
        "SAPT(DFT): delta HF Monomer A",
        "SAPT(DFT): delta HF Monomer B",
    ]:
        assert banner_text in text or banner_text.replace("delta HF", "Delta HF") in text


@pytest.mark.saptdft
@pytest.mark.cuest
@pytest.mark.dftd4
@uusing("cuest")
@uusing("cuda_cc8")
@uusing("dftd4")
def test_saptdft_cuest_d4i_mixed_precision(tmp_path):
    """The default mixed-precision cuEST path stays within chemical noise."""
    ref, _ = _run_saptdft_d4i(False, tmp_path / "cpu.out")
    gpu, _ = _run_saptdft_d4i(True, tmp_path / "gpu_mp.out",
                              extra_options={"CUEST_MIXED_PRECISION": True})

    for key in _components:
        assert psi4.compare_values(ref[key], gpu[key], atol=5.0e-6,
                                   label=f"cuEST (mixed precision) vs CPU: {key}")


@pytest.mark.saptdft
@pytest.mark.cuest
@pytest.mark.dftd4
@uusing("cuest")
@uusing("cuda_cc8")
@uusing("dftd4")
def test_saptdft_cuest_d4i_grac(tmp_path):
    """GPU XC must include GRAC, not merely accept its option."""
    ref, _ = _run_saptdft_d4i(False, tmp_path / "cpu_grac.out", grac=0.136)
    gpu, text = _run_saptdft_d4i(True, tmp_path / "gpu_grac.out", grac=0.136,
                                extra_options={"CUEST_XC": True})
    unshifted, _ = _run_saptdft_d4i(True, tmp_path / "gpu_unshifted.out",
                                      extra_options={"CUEST_XC": True})
    for key in _components:
        assert psi4.compare_values(ref[key], gpu[key], 6, f"cuEST GRAC vs CPU: {key}")
    assert abs(gpu["SAPT ELST ENERGY"] - unshifted["SAPT ELST ENERGY"]) > 1.e-8
    assert "cuESTJK" in text
    assert "DiskDFJK: Density-Fitted J/K Matrices" not in text
    assert "MemDFJK: Density-Fitted J/K Matrices" not in text


@pytest.mark.saptdft
@pytest.mark.cuest
@pytest.mark.dftd4
@uusing("cuest")
@uusing("cuda_cc8")
@uusing("dftd4")
def test_saptdft_cuest_d4i_grac_with_cpu_xc(tmp_path):
    """CUEST_XC false remains an alternative with cuEST J/K.

    In this hybrid configuration for SAPT(DFT)-D4(I), the monomer
    DFT SCFs carry their asymptotic correction, the XC quadrature runs on the
    CPU, and every J/K build -- the dominant cost, and all of the delta-HF
    segment -- still goes to the GPU.  The answer must match the pure-CPU run
    with the same shift.
    """
    ref, ref_text = _run_saptdft_d4i(False, tmp_path / "cpu_grac.out", grac=0.136)
    gpu, gpu_text = _run_saptdft_d4i(True, tmp_path / "gpu_cpuxc_grac.out", grac=0.136,
                                     extra_options={"CUEST_XC": False})

    for key in _components:
        assert psi4.compare_values(ref[key], gpu[key], 6,
                                   f"cuEST (CPU XC) vs CPU: {key}")

    assert "cuESTJK" not in ref_text
    assert "==> cuESTJK: GPU-Accelerated J/K Matrices <==" in gpu_text
    assert "DiskDFJK: Density-Fitted J/K Matrices" not in gpu_text
    assert "MemDFJK: Density-Fitted J/K Matrices" not in gpu_text


@pytest.mark.saptdft
@pytest.mark.cuest
@pytest.mark.dftd4
@uusing("cuest")
@uusing("cuda_cc8")
@uusing("dftd4")
@uusing("einsums")
def test_saptdft_cuest_d4i_gpu_gemms(tmp_path):
    """Forcing the electrostatics/exchange gemms onto cuBLAS changes no answer.

    The SAPT tensor code sends a multiplication chain to cuBLAS only once a link
    is at least ``CUEST_GEMM_MIN_DIM`` cubed, which a cc-pVDZ water dimer never
    reaches -- the transfers would cost more than the GPU saves.  Setting the
    threshold to zero forces every chain across, which is what makes this a test
    of the cuBLAS chain rather than of the heuristic.
    """
    ref, _ = _run_saptdft_d4i(False, tmp_path / "cpu.out",
                              extra_options={"SAPT_DFT_USE_EINSUMS": True})
    gpu, _ = _run_saptdft_d4i(True, tmp_path / "gpu_gemm.out",
                              extra_options={"SAPT_DFT_USE_EINSUMS": True,
                                             "CUEST_GEMM_MIN_DIM": 0})

    for key in _components:
        assert psi4.compare_values(ref[key], gpu[key], 6,
                                   f"cuEST (GPU gemms) vs CPU: {key}")


@pytest.mark.saptdft
@pytest.mark.dftd4
@uusing("dftd4")
def test_saptdft_grac_still_works_on_cpu(tmp_path):
    """The CPU GRAC path remains available without cuEST."""
    values, text = _run_saptdft_d4i(False, tmp_path / "cpu_grac.out", grac=0.136)

    assert "cuESTJK" not in text
    for key in _components:
        assert values[key] is not None


_ext_A = {"points": [[0.35, -3.5, 1.2, 0.4], [-0.35, -4.1, -0.9, -0.5]]}
_ext_B = {"points": [[-0.25, 6.2, 1.1, -0.6], [0.25, 6.8, -1.0, 0.7]]}
_ext_C = {"points": [[0.40, 1.5, 4.5, 0.8], [-0.40, 1.2, -4.2, -0.7]]}
_fsapt_mats = ("FSAPT_ELST_AB", "FSAPT_EXCH_AB", "FSAPT_INDAB_AB", "FSAPT_INDBA_AB", "FSAPT_DISP_AB")


def _run_fsapt_hf_extern(use_cuest, *, external_potentials=None, do_fsapt="FISAPT",
                         fdrop_dir=None, extra_options=None, provider_factory=None,
                         cuda_memory_limit_bytes=None):
    psi4.core.clean()
    psi4.core.clean_options()
    psi4.core.clean_variables()
    mol = psi4.geometry(_water_dimer + "\nsymmetry c1\nno_reorient\nno_com\n")
    opts = {
        "basis": "aug-cc-pvdz",
        "scf_type": "df",
        "freeze_core": True,
        "e_convergence": 1e-10,
        "d_convergence": 1e-10,
        "sapt_dft_functional": "hf",
        "sapt_dft_do_disp": True,
        "sapt_dft_do_dhf": True,
        "sapt_dft_do_fsapt": do_fsapt,
        "sapt_dft_induction_type": "cphf",
        "sapt_dft_mp2_disp_alg": "fisapt",
        "fisapt_fsapt_ind_response": True,
        "fisapt_fsapt_filepath": str(fdrop_dir) if fdrop_dir else "none",
        "use_cuest": use_cuest,
        "cuest_xc": False,
        "cuest_mixed_precision": False,
    }
    if extra_options:
        opts.update(extra_options)
    psi4.set_options(opts)
    kw = {}
    if external_potentials is not None:
        kw["external_potentials"] = external_potentials
    if provider_factory is not None:
        kw["cuda_provider_factory"] = provider_factory
    if cuda_memory_limit_bytes is not None:
        kw["cuda_memory_limit_bytes"] = cuda_memory_limit_bytes
    _, wfn = psi4.energy("sapt(dft)", molecule=mol, return_wfn=True, **kw)
    scalars = {k: psi4.variable(k) for k in _components}
    mats = {k: wfn.variable(k).np.copy() for k in _fsapt_mats} if do_fsapt != "NONE" else {}
    ex = getattr(wfn, "_sapt_cuda_fisapt_execution", None) or getattr(wfn, "_sapt_cuda_dispersion_execution", None)
    psi4.core.clean()
    return scalars, mats, ex


@pytest.mark.saptdft
@pytest.mark.cuest
@uusing("cuest")
@uusing("cuda_cc8")
def test_saptdft_cuest_fsapt_hf_and_disp0_external_potentials(tmp_path):
    """GPU FSAPT(HF) and scalar GPU Disp0 support A/B/C external potentials and match CPU FISAPT."""
    ext = {"A": _ext_A, "B": _ext_B, "C": _ext_C}
    cpu_dir, gpu_dir = tmp_path / "cpu", tmp_path / "gpu"
    s_cpu, m_cpu, _ = _run_fsapt_hf_extern(False, external_potentials=ext, fdrop_dir=cpu_dir)
    s_gpu, m_gpu, ex = _run_fsapt_hf_extern(True, external_potentials=ext, fdrop_dir=gpu_dir)

    for k in _components:
        assert abs(s_gpu[k] - s_cpu[k]) < 1e-8, f"FSAPT(HF) {k} mismatch: {s_gpu[k]} vs {s_cpu[k]}"
    for k in _fsapt_mats:
        np.testing.assert_allclose(m_gpu[k], m_cpu[k], atol=1e-7, rtol=0, err_msg=f"FSAPT(HF) {k} mismatch")
    for side in ("A", "B", "C"):
        assert (gpu_dir / f"Extern_{side}.xyz").read_text() == (cpu_dir / f"Extern_{side}.xyz").read_text()
    assert ex and ex["dispersion"]["backend"] == "CUDA_CUEST_LOCALIZED_DEVICE_EXPERIMENTAL"

    # Scalar GPU Disp0 (no F-SAPT) with A/B/C external potentials matches CPU FISAPT dispersion.
    sd_cpu, _, _ = _run_fsapt_hf_extern(False, external_potentials=ext, do_fsapt="NONE")
    sd_gpu, _, ex_d = _run_fsapt_hf_extern(True, external_potentials=ext, do_fsapt="NONE")
    for k in _components:
        assert abs(sd_gpu[k] - sd_cpu[k]) < 1e-8, f"Scalar Disp0 {k} mismatch"
    assert ex_d and ex_d["backend"] == "CUDA_CUEST_DEVICE_INPUT_EXPERIMENTAL"


@pytest.mark.saptdft
@pytest.mark.cuest
@uusing("cuest")
@uusing("cuda_cc8")
def test_saptdft_cuest_fsapt_hf_integral_direct_and_bounded_vram():
    """Integral-direct DFMO and zero-OO/VV-free GPU fallbacks stay native FP64 and match CPU FISAPT."""
    from psi4.driver.procrouting.sapt.sapt_cuest_integrals import default_cuda_provider_factory
    from psi4.driver.procrouting.sapt.sapt_dispersion_cuda import blocked_device_dispersion, prepare_hf

    ext = {"A": _ext_A, "B": _ext_B, "C": _ext_C}
    s_cpu, m_cpu, _ = _run_fsapt_hf_extern(False, external_potentials=ext)

    # 1. End-to-end CUEST_DF_INTEGRAL_DIRECT=True (zero cached 3-index tensor anywhere).
    s_dir, m_dir, ex_dir = _run_fsapt_hf_extern(
        True, external_potentials=ext, extra_options={"cuest_df_integral_direct": True}
    )
    for k in _components:
        assert abs(s_dir[k] - s_cpu[k]) < 1e-8
    for k in _fsapt_mats:
        np.testing.assert_allclose(m_dir[k], m_cpu[k], atol=1e-7, rtol=0)
    assert ex_dir["dispersion"]["producer"]["three_index_integral_direct"] is True

    # 2. Up-front memory estimate switches to integral-direct BEFORE SCF when no JK plan
    #    exists and cached DF exceeds the available VRAM budget, and restores the option after.
    psi4.core.clean()
    psi4.core.clean_options()
    mol_dz = psi4.geometry(_water_dimer + "\nsymmetry c1\nno_reorient\nno_com\n")
    prim_dz = psi4.core.BasisSet.build(mol_dz, "ORBITAL", "aug-cc-pvdz")
    jkfit_dz = psi4.core.BasisSet.build(mol_dz, "DF_BASIS_SCF", "", "JKFIT", "aug-cc-pvdz", puream=1)
    est = psi4.core.cuest_estimate_df_plan_memory(prim_dz, jkfit_dz, False, 0.0)
    assert est["persistent_device_bytes"] > 0 and est["integral_direct_supported"] is True
    # Set budget below Phase-1 cached peak / 0.80 so up-front estimator selects
    # CUEST_DF_INTEGRAL_DIRECT=True BEFORE SCF (all stages consistently integral-direct).
    tight_budget = int(est["persistent_device_bytes"] * 2 + est["temporary_device_bytes"])
    s_up, m_up, ex_up = _run_fsapt_hf_extern(
        True, external_potentials=ext,
        provider_factory=default_cuda_provider_factory,
        cuda_memory_limit_bytes=tight_budget,
    )
    assert not psi4.core.get_global_option("CUEST_DF_INTEGRAL_DIRECT")
    for k in _components:
        assert abs(s_up[k] - s_cpu[k]) < 1e-8
    for k in _fsapt_mats:
        np.testing.assert_allclose(m_up[k], m_cpu[k], atol=1e-7, rtol=0)
    assert ex_up["dispersion"]["producer"]["three_index_integral_direct"] is True

    # 2b. On-the-fly switch from cached cuEST DF SCF to integral-direct DFMO is forbidden.
    @contextlib.contextmanager
    def mismatched_direct_factory(primary, auxiliary):
        with default_cuda_provider_factory(primary, auxiliary, integral_direct=True) as prov:
            yield prov

    with pytest.raises(psi4.ValidationError, match="Cannot switch DF algorithm on the fly"):
        _run_fsapt_hf_extern(True, external_potentials=ext, provider_factory=mismatched_direct_factory)

    # 2c. DiagnosticPlanOwner never silently switches cached -> integral-direct mid-run.
    psi4.core.clean()
    psi4.core.clean_options()
    mol_tz = psi4.geometry(_water_dimer + "\nsymmetry c1\nno_reorient\nno_com\n")
    prim_tz = psi4.core.BasisSet.build(mol_tz, "ORBITAL", "aug-cc-pvtz")
    rifit_tz = psi4.core.BasisSet.build(mol_tz, "DF_BASIS_MP2", "", "RIFIT", "aug-cc-pvtz", puream=1)
    with pytest.raises(MemoryError, match="do not switch mid-run"):
        with default_cuda_provider_factory(prim_tz, rifit_tz, memory_limit_bytes=48 * 1024**2):
            pass

    # 3. Zero-OO GPU blocked dispersion & VV-free HFResponseOperator match full GPU paths to machine precision.
    from psi4.driver.procrouting.sapt.sapt_fisapt_cuda import HF_FIELDS, HFResponseOperator
    from psi4.driver.procrouting.sapt.sapt_jk_terms import build_sapt_jk_cache

    psi4.core.clean()
    psi4.core.clean_options()
    mol = psi4.geometry(_water_dimer + "\nsymmetry c1\nno_reorient\nno_com\n")
    psi4.set_options({
        "basis": "cc-pvdz", "scf_type": "df", "save_jk": True,
        "use_cuest": True, "cuest_mixed_precision": False,
        "e_convergence": 1e-10, "d_convergence": 1e-10,
    })
    _, wa = psi4.energy("hf", molecule=mol.extract_subsets(1, 2), return_wfn=True)
    _, wb = psi4.energy("hf", molecule=mol.extract_subsets(2, 1), return_wfn=True)
    prim = wa.basisset()
    dimer_wfn = psi4.core.Wavefunction.build(mol, prim)
    cache = build_sapt_jk_cache(dimer_wfn, wa, wb, wb.jk(), False)
    jkfit = psi4.core.BasisSet.build(mol, "DF_BASIS_SCF", "", "JKFIT", "cc-pvdz", puream=1)
    rifit = psi4.core.BasisSet.build(mol, "DF_BASIS_MP2", "", "RIFIT", "cc-pvdz", puream=1)
    mats = {k: np.asarray(cache[k].np, dtype=np.float64) for k in HF_FIELDS}
    eps = {
        "a": np.asarray(cache["eps_occ_A"].np, dtype=np.float64),
        "r": np.asarray(cache["eps_vir_A"].np, dtype=np.float64),
        "b": np.asarray(cache["eps_occ_B"].np, dtype=np.float64),
        "s": np.asarray(cache["eps_vir_B"].np, dtype=np.float64),
    }
    with default_cuda_provider_factory(prim, rifit) as prov:
        prov.prepare_device_compute()
        with prov.session.scope():
            spaces, corrs, dev_eps = prepare_hf(prov.session, mats, eps, frozen_a=1, frozen_b=1)
            r_fac = blocked_device_dispersion(prov, spaces, corrs, dev_eps, block_size=6, algorithm="factorized")
            r_blk = blocked_device_dispersion(prov, spaces, corrs, dev_eps, block_size=6, algorithm="blocked")
    assert r_fac["Disp0 execution"]["factor_cache"]["policy"] == "ALGEBRAIC_OCCUPIED_FIRST_FACTORIZED"
    assert r_blk["Disp0 execution"]["factor_cache"]["policy"] == "PER_CALL_PACKED_S_SLABS_R_MAJOR"
    assert abs(r_fac["Disp20,u"] - r_blk["Disp20,u"]) < 1e-12
    assert abs(r_fac["Exch-Disp20,u"] - r_blk["Exch-Disp20,u"]) < 1e-12

    rng = np.random.default_rng(42)
    rhs = rng.normal(size=(mats["Cocc_A"].shape[1], mats["Cvir_A"].shape[1])) * 0.01
    with default_cuda_provider_factory(prim, jkfit) as prov_full:
        prov_full.prepare_device_compute()
        s = prov_full.session
        with s.scope():
            op_full = HFResponseOperator(
                prov_full, s.upload(mats["Cocc_A"]), s.upload(mats["Cvir_A"]),
                {"o": s.upload(eps["a"]), "v": s.upload(eps["r"])},
            )
            assert not op_full.vv_free
            sol_full = s.download(op_full.solve(s.upload(rhs)).amplitudes)
            op_vv = HFResponseOperator(
                prov_full, s.upload(mats["Cocc_A"]), s.upload(mats["Cvir_A"]),
                {"o": s.upload(eps["a"]), "v": s.upload(eps["r"])},
                vv_free=True,
            )
            assert op_vv.vv_free
            sol_vv = s.download(op_vv.solve(s.upload(rhs)).amplitudes)
    np.testing.assert_allclose(sol_vv, sol_full, atol=1e-11, rtol=0)
    psi4.core.clean()
