# Copyright (c) 2007-2026 The Psi4 Developers.
# SPDX-License-Identifier: LGPL-3.0-only
"""State-only native admission; no response operators or large fixtures."""
import numpy as np
import psi4
import pytest


@pytest.fixture
def water_state():
    psi4.core.be_quiet()
    molecule = psi4.geometry("0 1\nO 0 0 0\nH .757 0 .586\nH -.757 0 .586\n"
                             "symmetry c1\nno_com\nno_reorient")
    psi4.set_options(dict(basis="sto-3g", reference="rhf", scf_type="pk",
                          e_convergence=1e-11, d_convergence=1e-11))
    _, wfn = psi4.energy("hf", molecule=molecule, return_wfn=True)
    return wfn


def test_restricted_state_snapshot_matches_native_wavefunction(water_state):
    from psi4.driver.procrouting.isapol_native_response import native_restricted_state_from_wavefunction
    wfn = water_state
    state = native_restricted_state_from_wavefunction(wfn, caller_converged=True)
    assert (state.nbf, state.nmo, state.nocc, state.nvir, state.nov) == (7, 7, 5, 2, 10)
    np.testing.assert_array_equal(state.orbitals(), wfn.Ca())
    np.testing.assert_array_equal(state.energies(), wfn.epsilon_a())
