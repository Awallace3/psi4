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

These tests pin four things:
  1. ``USE_CUEST`` is *optional*: the cuEST run must reproduce the CPU run.
  2. GPU DF J/K coverage is complete: no CPU DF J/K object is constructed anywhere
     in the SAPT(DFT) driver when it is on.
  3. Nonzero monomer GRAC shifts with cuEST XC reproduce the CPU result,
     and differ from the unshifted result (the correction is not dropped).
  4. ``CUEST_XC false`` also supports GRAC while keeping cuEST DF J/K.

With GPU XC, GRAC uses CUDA LibXC when available, or SuperFunctional host
evaluation on cuEST grid densities otherwise. Both routes pass the corrected
potential to cuEST for AO integration without CPU collocation blocks.
``CUEST_XC false`` instead uses the ordinary CPU grid. Response-based
induction/dispersion remain outside this GPU-XC configuration; these tests use
delta HF and D4(I) instead.
"""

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
@pytest.mark.dftd4
@uusing("dftd4")
def test_saptdft_grac_still_works_on_cpu(tmp_path):
    """The CPU GRAC path remains available without cuEST."""
    values, text = _run_saptdft_d4i(False, tmp_path / "cpu_grac.out", grac=0.136)

    assert "cuESTJK" not in text
    for key in _components:
        assert values[key] is not None


@pytest.mark.saptdft
@pytest.mark.cuest
@pytest.mark.dftd4
@uusing("cuest")
@uusing("cuda_cc8")
@uusing("dftd4")
def test_saptdft_cuest_upfront_df_memory_estimate_and_switch(tmp_path):
    """Up-front DF VRAM estimate switches CUEST_DF_INTEGRAL_DIRECT before SCF when needed."""
    ref, _ = _run_saptdft_d4i(False, tmp_path / "cpu_ref.out")

    psi4.core.clean()
    psi4.core.clean_options()
    out = tmp_path / "gpu_upfront_direct.out"
    psi4.core.set_output_file(str(out), False)
    mol = psi4.geometry(_water_dimer + "\nsymmetry c1\n")
    psi4.set_options({
        "basis": "cc-pvdz",
        "scf_type": "df",
        "SAPT_DFT_FUNCTIONAL": "pbe0",
        "SAPT_DFT_GRAC_SHIFT_A": 0.0,
        "SAPT_DFT_GRAC_SHIFT_B": 0.0,
        "SAPT_DFT_INDUCTION_TYPE": "NONE",
        "SAPT_DFT_DO_DHF": True,
        "ORBITAL_OPTIMIZER_PACKAGE": "INTERNAL",
        "USE_CUEST": True,
        "CUEST_MIXED_PRECISION": False,
    })
    primary = psi4.core.BasisSet.build(mol, "ORBITAL", "cc-pvdz")
    jkfit = psi4.core.BasisSet.build(mol, "DF_BASIS_SCF", "", "JKFIT", "cc-pvdz")
    est_cached = psi4.core.cuest_estimate_df_plan_memory(primary, jkfit, False)
    est_direct = psi4.core.cuest_estimate_df_plan_memory(primary, jkfit, True)
    assert est_cached["free_device_bytes"] > 0
    if est_cached["integral_direct_supported"]:
        assert est_direct["persistent_device_bytes"] < est_cached["persistent_device_bytes"]
        # Force an up-front switch to integral-direct before any SCF via a tight cap.
        psi4.energy("sapt(dft)-d4(i)", molecule=mol, cuda_memory_limit_bytes=1024)
        vals = {key: psi4.variable(key) for key in _components}
        psi4.core.close_outfile()
        text = out.read_text()
        assert not psi4.core.get_global_option("CUEST_DF_INTEGRAL_DIRECT")
        assert "selecting CUEST_DF_INTEGRAL_DIRECT=True up-front before SCF" in text
        assert "Integral-direct DF-J and tiled DFMO exchange" in text
        for key in _components:
            assert psi4.compare_values(ref[key], vals[key], 6, f"upfront direct vs CPU: {key}")
    else:
        psi4.core.close_outfile()
    psi4.core.clean()


@pytest.mark.saptdft
@pytest.mark.cuest
@uusing("cuest")
@uusing("cuda_cc8")
@pytest.mark.parametrize("use_einsums", [False, True])
def test_saptdft_cuest_disp0_matches_cpu_native_and_einsums(use_einsums):
    """GPU scalar Disp0 matches CPU FISAPT dispersion for both native and Einsums2 caches + extern."""
    if use_einsums:
        try:
            import einsums as ein
            if not hasattr(ein, "RuntimeTensorD"):
                pytest.skip("Einsums2 unavailable")
        except ImportError:
            pytest.skip("Einsums2 unavailable")
    ext = {
        "A": {"points": [[0.25, -3.5, 0.4, 0.3]]},
        "B": {"points": [[-0.25, 5.5, -0.3, 0.2]]},
        "C": {"points": [[0.4, 0.0, 4.0, 1.5], [-0.4, 1.0, -4.0, -1.5]]},
    }
    results = {}
    for use_gpu in (False, True):
        psi4.core.clean(); psi4.core.clean_options(); psi4.core.clean_variables()
        mol = psi4.geometry(_water_dimer + "\nsymmetry c1\nno_reorient\nno_com\n")
        psi4.set_options({
            "basis": "cc-pvdz", "scf_type": "df", "freeze_core": True,
            "e_convergence": 1e-10, "d_convergence": 1e-10,
            "sapt_dft_functional": "hf", "sapt_dft_do_disp": True,
            "sapt_dft_do_dhf": True, "sapt_dft_do_fsapt": "NONE",
            "sapt_dft_use_einsums": use_einsums,
            "sapt_dft_mp2_disp_alg": "fisapt",
            "use_cuest": use_gpu, "cuest_xc": False, "cuest_mixed_precision": False,
        })
        _, wfn = psi4.energy("sapt(dft)", molecule=mol, external_potentials=ext, return_wfn=True)
        results[use_gpu] = (
            {k: psi4.variable(k) for k in ("SAPT ELST ENERGY", "SAPT EXCH ENERGY", "SAPT IND ENERGY", "SAPT DISP ENERGY", "SAPT TOTAL ENERGY")},
            getattr(wfn, "_sapt_cuda_disp0_execution", None),
        )
    cpu_sc, cpu_ex = results[False]
    gpu_sc, gpu_ex = results[True]
    assert cpu_ex is None
    assert gpu_ex is not None and "pybind11" in gpu_ex["producer"]["producer"]
    for key in cpu_sc:
        assert abs(gpu_sc[key] - cpu_sc[key]) < 1e-9, f"{key}: cpu={cpu_sc[key]} gpu={gpu_sc[key]}"


@pytest.mark.saptdft
@pytest.mark.cuest
@uusing("cuest")
@uusing("cuda_cc8")
def test_saptdft_cuest_disp0_upfront_direct_and_no_midrun_switch():
    """Scalar GPU Disp0 switches up-front before SCF and refuses silent mid-run DF flips."""
    from psi4.driver.procrouting.sapt.sapt_cuda_runtime import (
        CUDASession, CuESTDFMOProvider, default_cuda_provider_factory,
    )
    from psi4.driver.procrouting.sapt.sapt_dispersion_cuda import dispersion0_cuda
    from psi4.driver.procrouting.sapt import sapt_jk_terms

    def _run_disp0(use_gpu, extra=None, mem_limit=None):
        psi4.core.clean(); psi4.core.clean_options(); psi4.core.clean_variables()
        mol = psi4.geometry(_water_dimer + "\nsymmetry c1\nno_reorient\nno_com\n")
        opts = {
            "basis": "aug-cc-pvdz", "scf_type": "df", "freeze_core": True,
            "e_convergence": 1e-10, "d_convergence": 1e-10,
            "sapt_dft_functional": "hf", "sapt_dft_do_disp": True,
            "sapt_dft_do_dhf": True, "sapt_dft_do_fsapt": "NONE",
            "sapt_dft_use_einsums": False, "sapt_dft_mp2_disp_alg": "fisapt",
            "use_cuest": use_gpu, "cuest_xc": False, "cuest_mixed_precision": False,
        }
        if extra:
            opts.update(extra)
        psi4.set_options(opts)
        kw = {"return_wfn": True}
        if mem_limit is not None:
            kw["cuda_memory_limit_bytes"] = mem_limit
        _, wfn = psi4.energy("sapt(dft)", molecule=mol, **kw)
        return (
            {k: psi4.variable(k) for k in ("SAPT DISP ENERGY", "SAPT TOTAL ENERGY")},
            getattr(wfn, "_sapt_cuda_disp0_execution", None),
        )

    cpu_sc, _ = _run_disp0(False)
    # 1. Explicit integral-direct DF
    dir_sc, dir_ex = _run_disp0(True, extra={"cuest_df_integral_direct": True})
    assert dir_ex["producer"]["three_index_integral_direct"] is True
    for k in cpu_sc:
        assert abs(dir_sc[k] - cpu_sc[k]) < 1e-9

    # 2. Up-front memory pre-check switches CUEST_DF_INTEGRAL_DIRECT=True before SCF & restores
    cap_sc, cap_ex = _run_disp0(True, mem_limit=18 * 1024**2)
    assert not psi4.core.get_global_option("CUEST_DF_INTEGRAL_DIRECT")
    assert cap_ex["producer"]["three_index_integral_direct"] is True
    for k in cpu_sc:
        assert abs(cap_sc[k] - cpu_sc[k]) < 1e-9

    # 3. Mid-run cached SCF -> integral-direct DFMO switch is explicitly forbidden
    psi4.core.clean(); psi4.core.clean_options()
    mol = psi4.geometry(_water_dimer + "\nsymmetry c1\nno_reorient\nno_com\n")
    psi4.set_options({
        "basis": "cc-pvdz", "scf_type": "df", "use_cuest": True, "cuest_xc": False,
        "cuest_mixed_precision": False, "cuest_df_integral_direct": False,
        "sapt_dft_functional": "hf", "sapt_dft_do_disp": True, "sapt_dft_do_fsapt": "NONE",
    })
    sapt_dimer, monA, monB = psi4.proc_util.prepare_sapt_molecule(mol, "dimer")
    _, wA = psi4.energy("hf", molecule=monA, return_wfn=True)
    _, wB = psi4.energy("hf", molecule=monB, return_wfn=True)
    wD = psi4.core.Wavefunction.build(sapt_dimer, "cc-pvdz")
    jk = psi4.core.JK.build(wD.basisset())
    jk.set_do_J(True); jk.set_do_K(True); jk.initialize()
    try:
        cache = sapt_jk_terms.build_sapt_jk_cache(wD, wA, wB, jk)
        with pytest.raises(psi4.ValidationError, match="Cannot switch DF algorithm on the fly"):
            dispersion0_cuda(
                cache, wD,
                provider_factory=lambda p, a: default_cuda_provider_factory(p, a, integral_direct=True),
            )
    finally:
        jk.finalize()

    # 4. CuestDFMOPlan refuses silent cached->direct flip on tiny memory limit (raises MemoryError)
    pri = wD.basisset()
    ri = psi4.core.BasisSet.build(sapt_dimer, "DF_BASIS_MP2", "", "RIFIT", "cc-pvdz")
    with CUDASession(memory_limit_bytes=1024) as s:
        with pytest.raises(MemoryError, match="do not switch mid-run"):
            CuESTDFMOProvider(s, pri, ri, integral_direct=False)
    psi4.core.clean()


@pytest.mark.saptdft
@pytest.mark.cuest
@uusing("cuest")
@uusing("cuda_cc8")
@pytest.mark.parametrize("ext_case,use_einsums", [
    ("none", False),
    ("C", False),
    ("A+B", False),
    ("A+B+C", False),
    ("A+B+C", True),
])
def test_saptdft_cuest_fisapt_hf_matches_cpu_external_and_drop(tmp_path, ext_case, use_einsums):
    """GPU pybind11 F-SAPT(HF) matches CPU FISAPT for all extern splits, drop files, and Einsums flags."""
    ext_map = {
        "none": None,
        "C": {"C": {"points": [[0.4, 0.0, 4.0, 1.5], [-0.4, 0.0, -4.0, 1.5]]}},
        "A+B": {
            "A": {"points": [[0.3, -3.5, 0.2, 0.0]]},
            "B": {"points": [[-0.3, 3.5, -0.2, 3.0]]},
        },
        "A+B+C": {
            "A": {"points": [[0.3, -3.5, 0.2, 0.0]]},
            "B": {"points": [[-0.3, 3.5, -0.2, 3.0]]},
            "C": {"points": [[0.4, 0.0, 4.0, 1.5], [-0.4, 0.0, -4.0, 1.5]]},
        },
    }
    ext = ext_map[ext_case]
    do_drop = (ext_case == "A+B+C")

    def _run(use_gpu):
        psi4.core.clean(); psi4.core.clean_options(); psi4.core.clean_variables()
        mol = psi4.geometry(_water_dimer + "\nsymmetry c1\nno_reorient\nno_com\n")
        drop_dir = tmp_path / f"{ext_case}_{use_einsums}_{'gpu' if use_gpu else 'cpu'}"
        opts = {
            "basis": "cc-pvdz", "scf_type": "df", "freeze_core": True,
            "e_convergence": 1e-10, "d_convergence": 1e-10,
            "sapt_dft_functional": "hf", "sapt_dft_do_disp": True,
            "sapt_dft_do_dhf": True, "sapt_dft_do_fsapt": "FISAPT",
            "sapt_dft_induction_type": "cphf",
            "fisapt_fsapt_ind_response": True,
            "sapt_dft_use_einsums": use_einsums,
            "use_cuest": use_gpu, "cuest_xc": False, "cuest_mixed_precision": False,
            "fisapt_fsapt_filepath": str(drop_dir) if do_drop else "NONE",
        }
        psi4.set_options(opts)
        kw = {"return_wfn": True}
        if ext is not None:
            kw["external_potentials"] = ext
        _, wfn = psi4.energy("sapt(dft)", molecule=mol, **kw)
        scalars = {k: psi4.variable(k) for k in (
            "SAPT ELST ENERGY", "SAPT EXCH ENERGY", "SAPT IND ENERGY",
            "SAPT DISP ENERGY", "SAPT TOTAL ENERGY",
        )}
        mats = {k: np.asarray(wfn.variable(k)) for k in (
            "FSAPT_ELST_AB", "FSAPT_EXCH_AB", "FSAPT_INDAB_AB",
            "FSAPT_INDBA_AB", "FSAPT_DISP_AB",
        )}
        return scalars, mats, getattr(wfn, "_sapt_cuda_fisapt_execution", None), drop_dir

    cpu_sc, cpu_mats, cpu_ex, cpu_dir = _run(False)
    gpu_sc, gpu_mats, gpu_ex, gpu_dir = _run(True)
    assert cpu_ex is None
    assert gpu_ex is not None
    assert "pybind11" in gpu_ex["jkfit_producer"]["producer"]
    assert "pybind11" in gpu_ex["rifit_producer"]["producer"]
    for key in cpu_sc:
        assert abs(gpu_sc[key] - cpu_sc[key]) < 1e-8, f"{ext_case} {key}: cpu={cpu_sc[key]} gpu={gpu_sc[key]}"
    for key in cpu_mats:
        max_diff = float(np.max(np.abs(gpu_mats[key] - cpu_mats[key])))
        assert max_diff < 1e-7, f"{ext_case} {key}: max_diff={max_diff}"
    if do_drop:
        for fname in ("Extern_A.xyz", "Extern_B.xyz", "Extern_C.xyz"):
            assert (gpu_dir / fname).read_text() == (cpu_dir / fname).read_text()
        for fname in ("Elst.dat", "Exch.dat", "IndAB.dat", "IndBA.dat", "Disp.dat"):
            assert (gpu_dir / fname).is_file()
    psi4.core.clean()


@pytest.mark.saptdft
@pytest.mark.cuest
@uusing("cuest")
@uusing("cuda_cc8")
def test_saptdft_cuest_fisapt_hf_direct_upfront_vvfree_and_guards():
    """GPU F-SAPT(HF) supports integral-direct, up-front cap switch, vv_free response, and strict guards."""
    from psi4.driver.procrouting.sapt.sapt_cuda_runtime import default_cuda_provider_factory
    from psi4.driver.procrouting.sapt.sapt_fisapt_cuda import HFResponseOperator, fisapt_cuda
    from psi4.driver.procrouting.sapt import sapt_jk_terms

    ext = {
        "A": {"points": [[0.3, -3.5, 0.2, 0.0]]},
        "B": {"points": [[-0.3, 3.5, -0.2, 3.0]]},
        "C": {"points": [[0.4, 0.0, 4.0, 1.5], [-0.4, 0.0, -4.0, 1.5]]},
    }

    def _run_fsapt(use_gpu, extra=None, mem_limit=None):
        psi4.core.clean(); psi4.core.clean_options(); psi4.core.clean_variables()
        mol = psi4.geometry(_water_dimer + "\nsymmetry c1\nno_reorient\nno_com\n")
        opts = {
            "basis": "aug-cc-pvdz", "scf_type": "df", "freeze_core": True,
            "e_convergence": 1e-10, "d_convergence": 1e-10,
            "sapt_dft_functional": "hf", "sapt_dft_do_disp": True,
            "sapt_dft_do_dhf": True, "sapt_dft_do_fsapt": "FISAPT",
            "sapt_dft_induction_type": "cphf",
            "fisapt_fsapt_ind_response": True, "sapt_dft_use_einsums": False,
            "use_cuest": use_gpu, "cuest_xc": False, "cuest_mixed_precision": False,
        }
        if extra:
            opts.update(extra)
        psi4.set_options(opts)
        kw = {"external_potentials": ext, "return_wfn": True}
        if mem_limit is not None:
            kw["cuda_memory_limit_bytes"] = mem_limit
        _, wfn = psi4.energy("sapt(dft)", molecule=mol, **kw)
        return (
            {k: psi4.variable(k) for k in ("SAPT DISP ENERGY", "SAPT TOTAL ENERGY")},
            {k: np.asarray(wfn.variable(k)) for k in ("FSAPT_ELST_AB", "FSAPT_INDAB_AB", "FSAPT_DISP_AB")},
            getattr(wfn, "_sapt_cuda_fisapt_execution", None),
        )

    cpu_sc, cpu_mats, _ = _run_fsapt(False)
    # 1. Explicit integral-direct DF (exercises cuest_jk_cphf + direct DFMO)
    dir_sc, dir_mats, dir_ex = _run_fsapt(True, extra={"cuest_df_integral_direct": True})
    assert dir_ex["jkfit_producer"]["three_index_integral_direct"] is True
    assert dir_ex["rifit_producer"]["three_index_integral_direct"] is True
    for k in cpu_sc:
        assert abs(dir_sc[k] - cpu_sc[k]) < 1e-8
    for k in cpu_mats:
        assert float(np.max(np.abs(dir_mats[k] - cpu_mats[k]))) < 1e-7

    # 2. Up-front memory pre-check switches CUEST_DF_INTEGRAL_DIRECT=True before SCF & restores
    cap_sc, cap_mats, cap_ex = _run_fsapt(True, mem_limit=32 * 1024**2)
    assert not psi4.core.get_global_option("CUEST_DF_INTEGRAL_DIRECT")
    assert cap_ex["jkfit_producer"]["three_index_integral_direct"] is True
    assert cap_ex["rifit_producer"]["three_index_integral_direct"] is True
    for k in cpu_sc:
        assert abs(cap_sc[k] - cpu_sc[k]) < 1e-8
    for k in cpu_mats:
        assert float(np.max(np.abs(cap_mats[k] - cpu_mats[k]))) < 1e-7

    # 3. Native FP64 guard rejects CUEST_MIXED_PRECISION=True & kwargs_lower preserves ints 0/1
    lowered = psi4.p4util.kwargs_lower({
        "cuda_dispersion_block_size": 1,
        "cuda_dispersion_factor_cache_bytes": 0,
        "cuda_memory_limit_bytes": 1,
    })
    assert type(lowered["cuda_dispersion_block_size"]) is int and lowered["cuda_dispersion_block_size"] == 1
    assert type(lowered["cuda_dispersion_factor_cache_bytes"]) is int and lowered["cuda_dispersion_factor_cache_bytes"] == 0
    assert type(lowered["cuda_memory_limit_bytes"]) is int and lowered["cuda_memory_limit_bytes"] == 1
    with pytest.raises(psi4.ValidationError, match="native FP64"):
        _run_fsapt(True, extra={"cuest_mixed_precision": True})

    # 4. HFResponseOperator vv_free matches cached VV and mid-run DF switch raises ValidationError
    psi4.core.clean(); psi4.core.clean_options()
    mol = psi4.geometry(_water_dimer + "\nsymmetry c1\nno_reorient\nno_com\n")
    psi4.set_options({
        "basis": "cc-pvdz", "scf_type": "df", "use_cuest": True, "cuest_xc": False,
        "cuest_mixed_precision": False, "cuest_df_integral_direct": False,
        "sapt_dft_functional": "hf", "sapt_dft_do_disp": True, "sapt_dft_do_fsapt": "FISAPT",
    })
    sapt_dimer, monA, monB = psi4.proc_util.prepare_sapt_molecule(mol, "dimer")
    _, wA = psi4.energy("hf", molecule=monA, return_wfn=True)
    _, wB = psi4.energy("hf", molecule=monB, return_wfn=True)
    wD = psi4.core.Wavefunction.build(sapt_dimer, "cc-pvdz")
    jk = psi4.core.JK.build(wD.basisset())
    jk.set_do_J(True); jk.set_do_K(True); jk.initialize()
    try:
        cache = sapt_jk_terms.build_sapt_jk_cache(wD, wA, wB, jk)
        pri = wD.basisset()
        jkfit = psi4.core.BasisSet.build(sapt_dimer, "DF_BASIS_SCF", "", "JKFIT", "cc-pvdz", puream=1)
        with default_cuda_provider_factory(pri, jkfit, integral_direct=False) as prov:
            s = prov.session
            with s.scope():
                c_occ = s.upload(np.asarray(cache["Cocc_A"].np))
                c_vir = s.upload(np.asarray(cache["Cvir_A"].np))
                e_map = {
                    "o": s.upload(np.asarray(cache["eps_occ_A"].np)),
                    "v": s.upload(np.asarray(cache["eps_vir_A"].np)),
                }
                rng = np.random.default_rng(13)
                rhs = s.upload(rng.normal(size=(c_occ.shape[1], c_vir.shape[1])))
                op_full = HFResponseOperator(prov, c_occ, c_vir, e_map, vv_free=False)
                op_vvfree = HFResponseOperator(prov, c_occ, c_vir, e_map, vv_free=True)
                y_full = s.download(op_full.apply(rhs))
                y_vvfree = s.download(op_vvfree.apply(rhs))
                np.testing.assert_allclose(y_vvfree, y_full, atol=1e-11, rtol=1e-11)
        with pytest.raises(psi4.ValidationError, match="Cannot switch DF algorithm on the fly"):
            fisapt_cuda(
                cache, wD, wA, wB,
                provider_factory=lambda p, a: default_cuda_provider_factory(p, a, integral_direct=True),
                scalars={"Exch10": 0.01, "Ind20,r": -0.01, "Exch-Ind20,r": 0.005, "Delta HF Correction": -0.001},
            )
    finally:
        jk.finalize()
    psi4.core.clean()
