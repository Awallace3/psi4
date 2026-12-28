"""Run in separate processes with PSI4_CUEST_SIMULATE_GPUS=2, =3 or unset for native CUDA."""
import os

import numpy as np
import psi4
import pytest

from addons import using

pytestmark = [pytest.mark.psi, pytest.mark.api, *using("cuest"), *using("cuda_cc8")]
core = psi4.core
WATER = """
O 0 0 0
H 0 0.78 0.6
H 0 -0.78 0.6
symmetry c1
no_reorient
no_com
"""
CHAIN = "\n".join(f"O 0 0 {z}\nH 0 0.78 {z + 0.6}\nH 0.1 -0.78 {z + 0.6}" for z in (0, 3, 6, 9))
CHAIN += "\nsymmetry c1\nno_reorient\nno_com"
ROUTES = [("DF", "DF")] + [(j + "+GRIDK", k) for j in ("DFJ", "DIRECTJ") for k in ("GRID_RAW", "GRID_FIT")]
FUNCTIONALS = ["pbe", "b3lyp", "r2scan", "wb97m-v"]


@pytest.fixture
def slots():
    core.clean()
    core.clean_options()
    core.clean_variables()
    psi4.set_num_threads(4)
    psi4.set_options(dict(use_cuest=True, basis="cc-pvdz", df_basis_scf="cc-pvdz-jkfit",
                          scf_type="df", guess="core", save_jk=True, e_convergence=1.e-12,
                          d_convergence=1.e-11, dft_radial_points=50, dft_spherical_points=194))
    assert core.get_global_option("CUEST_NUM_GPUS") == 0
    assert core.get_global_option("CUEST_MIXED_PRECISION")
    count = core.cuest_device_count()
    if "PSI4_CUEST_SIMULATE_GPUS" in os.environ:
        assert count == int(os.environ["PSI4_CUEST_SIMULATE_GPUS"])
    if count < 2:
        pytest.skip("Requires multiple CC8+ devices or PSI4_CUEST_SIMULATE_GPUS")
    psi4.set_options({"cuest_mixed_precision": False})
    yield count
    core.clean()
    core.clean_options()


def select(limit, expected):
    psi4.set_options({"cuest_num_gpus": limit})
    assert core.cuest_device_count() == expected
    core._cuest_take_parallel_slots()


def check(label, got, ref, atol=1.e-10):
    error = np.max(np.abs(np.asarray(got) - np.asarray(ref)))
    print(f" {label}={error:.16e}", flush=True)
    assert error <= atol, label


def bases(mol, cart=False):
    primary = core.BasisSet.build(mol, "ORBITAL", "cc-pvdz", puream=int(not cart))
    aux = core.BasisSet.build(mol, "DF_BASIS_SCF", "", "JKFIT", "cc-pvdz", puream=1)
    assert primary.has_puream() != cart
    return primary, aux


@pytest.mark.parametrize("route,mode", ROUTES)
@pytest.mark.parametrize("cart", [False, True])
def test_fixed_jk(slots, route, mode, cart):
    mol = psi4.geometry(WATER + ("@H 3 0 0\n" if cart else ""))
    primary, aux = bases(mol, cart)
    psi4.set_options({"scf_type": route, "cuest_k_build": mode, "cuest_df_partition": "auxiliary"})
    rng = np.random.default_rng(427)
    coeff = [core.Matrix.from_array(rng.normal(size=(primary.nbf(), n)) / np.sqrt(primary.nbf()))
             for n in (5, 1, 4)]

    def run(limit):
        select(limit, limit or slots)
        jk = core.JK.build_JK(primary, aux)
        assert jk.name() == ("cuESTJK" if route == "DF" else route)
        jk.set_do_J(True)
        jk.set_do_K(True)
        jk.initialize()
        result = []
        try:
            if route == "DF":
                counts = core._cuest_df_block_sizes(jk)
                assert counts == ([] if limit else [aux.nbf() // slots + (i < aux.nbf() % slots)
                                                    for i in range(slots)])
            for batch in (coeff[:1], coeff, coeff[1:2]):
                jk.C_clear()
                for c in batch:
                    jk.C_left_add(c)
                jk.compute()
                used = core._cuest_take_parallel_slots()
                if limit == 1:
                    assert used == 0
                elif route == "DF":
                    assert used == slots
                elif len(batch) == 1 and mode == "GRID_FIT":
                    assert used == 2
                else:
                    assert used == min(slots, mol.natom() if len(batch) == 1 else len(batch))
                result.append([[a.np.copy() for a in matrices] for matrices in (jk.J(), jk.K())])
        finally:
            jk.finalize()
        return result

    ref = run(1)
    for actual, expected in zip(run(0), ref):
        for label, got, want in zip(("J", "K"), actual, expected):
            check(label, got, want)


@pytest.mark.parametrize("build_j,build_k", [(True, False), (False, True), (True, True)])
@pytest.mark.parametrize("spacing,stored", [(3, 0.8), (8, 0.5)])
def test_df_auxiliary_blocks(slots, build_j, build_k, spacing, stored):
    # Small tiles force several rounds of the transformation and K contraction tails.
    waters = "".join(f"O {x} 0 0\nH {x} 0.78 0.6\nH {x} -0.78 0.6\n" for x in (spacing, 2 * spacing))
    mol = psi4.geometry(WATER + waters)
    basis, aux = bases(mol)
    n, q = basis.nbf(), aux.nbf()
    psi4.set_options(dict(cuest_df_block_mb=1, cuest_df_partition="auxiliary"))
    select(1, 1)
    identity = core.Matrix.from_array(np.eye(n))
    b = core.cuest_mo_integrals(basis, aux, identity, identity).np.copy().reshape(q, n, n)
    select(0, slots)
    jk = core.JK.build_JK(basis, aux)
    jk.set_do_J(build_j)
    jk.set_do_K(build_k)
    jk.set_omega_alpha(0.25 if build_k else 0.0)
    jk.initialize()
    try:
        counts = core._cuest_df_block_sizes(jk)
        assert len(counts) == slots and sum(counts) == q and max(counts) - min(counts) <= 1
        # Insignificant pairs of distant molecules take no storage.
        significant = np.count_nonzero(np.tril(np.abs(b).max(axis=0)))
        assert significant <= core._cuest_df_stored_pairs(jk) <= stored * n * n
        rng = np.random.default_rng(58)
        for cols in (1, 53, 3):
            jk.C_clear()
            left, right = rng.normal(size=(2, n, cols)) / np.sqrt(n)
            jk.C_left_add(core.Matrix.from_array(left))
            jk.C_right_add(core.Matrix.from_array(right))
            jk.compute()
            assert core._cuest_take_parallel_slots() == slots
            if build_j:
                flat = b.reshape(q, -1)
                j = flat.T @ (flat @ (left @ right.T).ravel())
                check("blocked_J", jk.J()[0].np, j.reshape(n, n))
            if build_k:
                k = np.einsum("qmi,qni->mn", b @ left, b @ right)
                check("blocked_K", jk.K()[0].np, 0.25 * k)
    finally:
        jk.finalize()
    assert not core._cuest_df_block_sizes(jk)


@pytest.mark.parametrize("fit", ["POWER", "QR"])
@pytest.mark.parametrize("omega", [0.0, 0.3])
def test_df_occupied(slots, omega, fit):
    mol = psi4.geometry(WATER + "O 3 0 0\nH 3 0.78 0.6\nH 3 -0.78 0.6\n")
    basis, aux = bases(mol)
    n, q = basis.nbf(), aux.nbf()
    psi4.set_options({"cuest_df_partition": "occupied"})
    rng = np.random.default_rng(91)
    # A single orbital leaves devices idle. The growth from 1 to 40 exercises buffer reuse.
    coeff = [core.Matrix.from_array(rng.normal(size=(n, c)) / np.sqrt(n)) for c in (10, 1, 40, 9)]

    def build(limit):
        select(limit, limit or slots)
        jk = core.JK.build_JK(basis, aux)
        jk.set_do_J(True)
        jk.set_do_K(True)
        jk.set_omega(omega)
        jk.set_omega_alpha(0.25)
        jk.set_omega_beta(0.75 if omega else 0.0)
        # J and K do not depend on the factorization of the metric, so every fit shares the reference.
        psi4.set_options({"cuest_df_fit": fit if limit != 1 else "POWER"})
        jk.initialize()
        return jk

    def compute(jk, left, right=()):
        jk.C_clear()
        for c in left:
            jk.C_left_add(c)
        for c in right:
            jk.C_right_add(c)
        jk.compute()
        return [[m.np.copy() for m in matrices] for matrices in (jk.J(), jk.K())]

    one = build(1)
    assert core._cuest_df_partition(one) == ""
    ref = [compute(one, batch) for batch in (coeff[:1], coeff, coeff[1:2])]
    # Response densities: different left and right orbitals, with several ranks in one batch.
    left, right = [[core.Matrix.from_array(rng.normal(size=(n, c)) / np.sqrt(n)) for c in (7, 1, 23)]
                   for _ in range(2)]
    ref_response = compute(one, left, right)
    one.finalize()
    core._cuest_take_parallel_slots()
    many = build(0)
    try:
        assert core._cuest_df_partition(many) == "OCCUPIED"
        assert not core._cuest_df_block_sizes(many)
        for batch, expected in zip((coeff[:1], coeff, coeff[1:2]), ref):
            actual = compute(many, batch)
            assert core._cuest_take_parallel_slots() == slots
            for label, got, want in zip(("J", "K"), actual, expected):
                for g, w in zip(got, want):
                    check("occupied_" + label, g, w)
        # Different left and right orbitals need the pooled integrals, built on demand.
        response = compute(many, left, right)
        for label, got, want in zip(("J", "K"), response, ref_response):
            for g, w in zip(got, want):
                check("nonsymmetric_" + label, g, w)
        if not omega:
            identity = core.Matrix.from_array(np.eye(n))
            b = core.cuest_mo_integrals(basis, aux, identity, identity).np.copy().reshape(q, n, n)
            for l, r, one_k, many_k in zip(left, right, ref_response[1], response[1]):
                k = 0.25 * np.einsum("qmi,qni->mn", b @ l.np, b @ r.np)
                assert np.max(np.abs(k - k.T)) > 1.e-3
                check("nonsymmetric_K_one_device", one_k, k)
                check("nonsymmetric_K", many_k, k)
        check("symmetric_K", compute(many, coeff[:1])[1][0], ref[0][1][0])
    finally:
        many.finalize()
    assert core._cuest_df_partition(many) == ""


@pytest.mark.parametrize("partition", ["AUTO", "OCCUPIED", "AUXILIARY"])
@pytest.mark.parametrize("build_k, omega", [(True, 0.0), (True, 0.3), (False, 0.0)])
def test_df_partition_choice(slots, partition, build_k, omega):
    psi4.set_options({"cuest_df_partition": partition})
    jk = core.JK.build_JK(*bases(psi4.geometry(WATER)))
    jk.set_do_J(True)
    jk.set_do_K(build_k)
    jk.set_omega(omega)
    jk.set_omega_beta(1.0)  # as in the HF functional
    jk.initialize()
    # AUTO pools the integrals only if they exceed the memory of one GPU. A single device builds J alone.
    expected = partition if partition == "AUXILIARY" else "OCCUPIED" if build_k else ""
    assert core._cuest_df_partition(jk) == expected
    jk.finalize()


@pytest.mark.parametrize("unrestricted", [False, True])
@pytest.mark.parametrize("method", FUNCTIONALS)
def test_fixed_xc(slots, method, unrestricted):
    mol = psi4.geometry(("1 2\n" if unrestricted else "") + WATER)
    basis, _ = bases(mol)
    rng = np.random.default_rng(113)
    coeff = [rng.normal(size=(basis.nbf(), n)) / np.sqrt(basis.nbf())
             for n in ([5, 4] if unrestricted else [5])]
    func, _ = psi4.driver.dft.build_superfunctional(method, not unrestricted)

    def run(limit):
        select(limit, limit or slots)
        v = core.VBase.build(basis, func, "UV" if unrestricted else "RV")
        v.initialize()
        try:
            # Reuse a plan for several densities, including a change of occupation.
            # A cached grid field must never leak the preceding iteration's values.
            cases = [coeff]
            if not unrestricted and method != "wb97m-v":
                cases += [[coeff[0][:, :3]], [coeff[0] * 0.81]]
            out = [core.Matrix(basis.nbf(), basis.nbf()) for c in coeff]
            results = []
            for current in cases:
                v.set_D([core.Matrix.from_array(c @ c.T) for c in current])
                v.set_Cocc([core.Matrix.from_array(np.ascontiguousarray(c)) for c in current])
                v.compute_V(out)
                assert core._cuest_take_parallel_slots() == (0 if limit else min(slots, mol.natom()))
                results.append((dict(v.quadrature_values()), [m.np.copy() for m in out]))
            return results
        finally:
            v.finalize()

    for (ref, vref), (quad, potentials) in zip(run(1), run(0)):
        assert abs(ref["FUNCTIONAL"]) > 0.1
        if method == "wb97m-v":
            assert abs(ref["VV10"]) > 1.e-6
        for key in ("FUNCTIONAL", "RHO_A", "RHO_B", "VV10"):
            check(key, quad[key], ref[key], 1.e-11)
        for label, got, want in zip(("Va", "Vb"), potentials, vref):
            check(label, got, want, 1.e-11)


@pytest.mark.parametrize("method", ["svwn", "pbe", "b3lyp", "r2scan"])
def test_restricted_xc_matches_unrestricted(slots, method):
    """The restricted potential has its own code on one device too. The unrestricted code is independent of it."""
    basis, _ = bases(psi4.geometry(WATER))
    c = np.random.default_rng(29).normal(size=(basis.nbf(), 5)) / np.sqrt(basis.nbf())
    select(1, 1)
    out = {}
    for kind, spins in (("RV", 1), ("UV", 2)):
        func, _ = psi4.driver.dft.build_superfunctional(method, spins == 1)
        v = core.VBase.build(basis, func, kind)
        v.initialize()
        try:
            potentials = [core.Matrix(basis.nbf(), basis.nbf()) for _ in range(spins)]
            v.set_D([core.Matrix.from_array(c @ c.T)] * spins)
            v.set_Cocc([core.Matrix.from_array(c)] * spins)
            v.compute_V(potentials)
            out[kind] = v.quadrature_values()["FUNCTIONAL"], potentials[0].np.copy()
        finally:
            v.finalize()
    assert abs(out["RV"][0]) > 0.1
    check("FUNCTIONAL", out["RV"][0], out["UV"][0], 1.e-10)
    check("Va", out["RV"][1], out["UV"][1], 1.e-10)


@pytest.mark.parametrize("direct", [False, True])
def test_fixed_mo(slots, direct):
    basis, aux = bases(psi4.geometry(WATER))
    psi4.set_options({"cuest_ints_direct": direct})
    rng = np.random.default_rng(17)
    left, right = [core.Matrix.from_array(rng.normal(size=(basis.nbf(), n))) for n in (5, 7)]

    def run(limit):
        select(limit, limit or slots)
        tensor = core.cuest_mo_integrals(basis, aux, left, right)
        assert core._cuest_take_parallel_slots() == (0 if limit else min(5, slots))
        return tensor.np.copy().reshape(aux.nbf(), 5, 7)

    ref = run(1)
    assert np.linalg.norm(ref) > 1.e-5
    check("Qlr", run(0), ref)


@pytest.mark.parametrize("unrestricted", [False, True])
@pytest.mark.parametrize("method,route,mode", [("hf", *r) for r in ROUTES] + [(m, "DF", "DF") for m in FUNCTIONALS])
def test_scf(slots, method, route, mode, unrestricted):
    mol = psi4.geometry(("1 2\n" if unrestricted else "") + WATER)
    reference = ("u" if unrestricted else "r") + ("hf" if method == "hf" else "ks")
    psi4.set_options({"reference": reference, "scf_type": route, "cuest_k_build": mode})
    compare_energy_and_fock(slots, mol, method, route)


@pytest.mark.parametrize("unrestricted", [False, True])
@pytest.mark.parametrize("method", ["hf", "b3lyp", "wb97m-v"])
def test_scf_occupied(slots, method, unrestricted):
    mol = psi4.geometry(("1 2\n" if unrestricted else "") + WATER)
    reference = ("u" if unrestricted else "r") + ("hf" if method == "hf" else "ks")
    psi4.set_options({"reference": reference, "cuest_df_partition": "occupied"})
    compare_energy_and_fock(slots, mol, method, "DF")


@pytest.mark.parametrize("fit", ["POWER", "QR"])
def test_gradient_occupied(slots, fit):
    mol = psi4.geometry(WATER)
    psi4.set_options({"cuest_df_partition": "occupied"})
    select(1, 1)
    ref = psi4.gradient("hf", molecule=mol).np.copy()
    core.clean()
    select(0, slots)
    psi4.set_options({"cuest_df_fit": fit})
    check("gradient", psi4.gradient("hf", molecule=mol).np, ref)


@pytest.mark.parametrize("partition,block_mb", [("occupied", 0), ("auxiliary", 0), ("auxiliary", 1)])
@pytest.mark.parametrize("unrestricted", [False, True])
@pytest.mark.parametrize("method", ["hf", "svwn", "pbe", "b3lyp", "m06-2x", "wb97m-v"])
def test_gradient_devices(slots, method, unrestricted, partition, block_mb):
    """All devices together give the gradient of one, also from several rounds of pooled plans."""
    # One hole on every water: pbe does not converge for a hole that is shared by the chain.
    mol = psi4.geometry(f"{'4 5' if unrestricted else '0 1'}\n{CHAIN}")
    psi4.set_options({"reference": "uhf" if unrestricted else "rhf", "guess": "sad"})
    select(1, 1)
    ref, wfn = psi4.gradient(method, molecule=mol, return_wfn=True)
    ref = ref.np.copy()
    core.clean()
    select(0, slots)
    psi4.set_options({"cuest_df_partition": partition, "cuest_df_block_mb": block_mb})
    got, wfn = psi4.gradient(method, molecule=mol, return_wfn=True)
    check("gradient", got.np, ref, 1.e-8)
    if partition == "auxiliary":
        assert core._cuest_df_partition(wfn.jk()) == "AUXILIARY"

    # The gradient may free the integrals. A later J/K build restores them.
    jk = wfn.jk()
    fresh = core.JK.build_JK(wfn.basisset(), wfn.get_basisset("DF_BASIS_SCF"))
    fresh.set_do_J(True)
    fresh.set_do_K(True)
    fresh.initialize()
    c = wfn.Ca_subset("AO", "OCC")
    for builder in (jk, fresh):
        builder.C_clear()
        builder.C_left_add(c)
        builder.compute()
    check("J", jk.J()[0].np, fresh.J()[0].np)


@pytest.mark.parametrize("method,basis", [
    ("hf", "cc-pvtz"), ("b3lyp", "cc-pvdz"), ("svwn", "cc-pvdz"), ("wb97m-v", "cc-pvdz")])
def test_gradient_codes(slots, method, basis):
    """Our own integrals give the gradient of cuEST for the same orbitals."""
    mol = psi4.geometry("1 2\nO 0 0 0\nH 0 .76 .59\nH 0 -.76 .59\nF 2.7 .1 .3\nH 3.5 .2 -.1\nsymmetry c1")
    psi4.set_options({"basis": basis, "reference": "uhf", "guess": "sad",
                      "df_basis_scf": basis + "-jkfit"})
    select(1, 1)
    _, wfn = psi4.energy(method, molecule=mol, return_wfn=True)
    gradients = {}
    for code in ("CUEST", "PSI4"):
        psi4.set_options({"cuest_df_gradient": code})
        gradients[code] = psi4.gradient(method, ref_wfn=wfn).np.copy()
    check("gradient", gradients["PSI4"], gradients["CUEST"], 1.e-9)


def compare_energy_and_fock(slots, mol, method, route, energy_tol=1.e-11, fock_tol=1.e-10):
    def run(limit):
        select(limit, limit or slots)
        energy, wfn = psi4.energy(method, molecule=mol, return_wfn=True)
        assert wfn.jk().name() == ("cuESTJK" if route == "DF" else route)
        assert (core._cuest_take_parallel_slots() > 1) == (limit == 0)
        fock = [m.np.copy() for m in (wfn.Fa(), wfn.Fb())]
        del wfn
        core.clean()
        return energy, fock

    ref, fref = run(1)
    energy, fock = run(0)
    check("energy", energy, ref, energy_tol)
    check("Fock", fock, fref, fock_tol)


@pytest.mark.parametrize("method,tensors", [("hf", 1), ("b3lyp", 1), ("wb97m-v", 2)])
def test_df_setup_plan(slots, method, tensors, tmp_path):
    # HF has x_beta=1 but omega=0 and must not take the costlier range-separated setup.
    output = tmp_path / "setup.out"
    psi4.set_options({"bench": 1, "cuest_df_partition": "auxiliary"})
    core.set_output_file(str(output), False)
    try:
        psi4.energy(method, molecule=psi4.geometry(WATER))
    finally:
        core.set_output_file("pytest_output.dat", True)
    text = output.read_text()
    assert text.count("cuEST DF setup slot") == slots
    # Each device builds the integrals of a different part of the molecule.
    assert f" {tensors * slots} integral plans" in text


@pytest.mark.parametrize("method", ["hf", "pbe", "b3lyp"])
def test_mixed(slots, method):
    # The default emulated DF-K loses digits even in the unpartitioned calculation.
    psi4.set_options(dict(cuest_mixed_precision=True, e_convergence=1.e-8, d_convergence=1.e-8))
    compare_energy_and_fock(slots, psi4.geometry(WATER), method, "DF", 5.e-8, 5.e-8)


@pytest.mark.parametrize("direct", [False, True])
def test_dfmp2(slots, direct):
    mol = psi4.geometry(WATER)
    psi4.set_options(dict(mp2_type="df", qc_module="dfmp2", df_basis_mp2="cc-pvdz-ri", cuest_ints_direct=direct))
    select(1, 1)
    ref = psi4.energy("mp2", molecule=mol)
    # CPU DF-MP2 with the same geometry, bases, and convergence thresholds.
    # Device-count parity alone cannot detect a failed kernel on both runs.
    check("mp2_cpu", ref, -76.22987637068852, 1.e-8)
    core.clean()
    select(0, slots)
    energy = psi4.energy("mp2", molecule=mol)
    assert core._cuest_take_parallel_slots() == min(slots, 5)
    check("mp2", energy, ref, 1.e-11)


def test_single_atom_and_caps(slots):
    select(slots + 1, slots)
    select(2, 2)
    psi4.set_options({"cuest_num_gpus": -1})
    with pytest.raises(RuntimeError, match="CUEST_NUM_GPUS"):
        core.cuest_device_count()
    select(0, slots)
    mol = psi4.geometry("Ne 0 0 0\nsymmetry c1")
    # No atom splitting is possible. DF-J can still use the active pool.
    psi4.set_options({"cuest_df_partition": "auxiliary"})
    compare_energy_and_fock(slots, mol, "pbe", "DF")


def test_direct_j_shell_pairs(slots):
    """Check the experimental split via the existing signed density batch interface."""
    mol = psi4.geometry(WATER)
    basis, aux = bases(mol)
    psi4.set_options({"scf_type": "DIRECTJ+GRIDK", "cuest_directj_density_threshold": 1.e-14})
    n = basis.nbf()
    shell = np.array([basis.function_to_shell(i) for i in range(n)])
    owner = np.add.outer(shell, shell) % slots
    coeff = np.random.default_rng(9).normal(size=(n, 5)) / np.sqrt(n)
    density = coeff @ coeff.T
    select(0, slots)
    jk = core.JK.build_JK(basis, aux)
    jk.set_do_J(True)
    jk.set_do_K(False)
    jk.initialize()

    def coulomb(batch):
        jk.C_clear()
        for d in batch:
            jk.C_left_add(core.Matrix.from_array(d))
            jk.C_right_add(core.Matrix.from_array(np.eye(n)))
        jk.compute()
        return sum(j.np for j in jk.J())

    try:
        full = coulomb([density])
        split = coulomb([density * (owner == i) for i in range(slots)])
        assert core._cuest_take_parallel_slots() == slots
        check("split_J", split, full)
        check("split_E", 2 * np.sum(density * (split - full)), 0, 1.e-12)
    finally:
        jk.finalize()
