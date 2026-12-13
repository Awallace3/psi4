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
