"""Owned distributed-moment contract; analytic DF-centre producer."""
from dataclasses import replace

import numpy as np
import pytest
from psi4 import core
from psi4.driver.procrouting import isapol_df_multipoles as dfm
from psi4.driver.procrouting import isapol_distribution as dist
from psi4.driver.procrouting.isapol_basis import BasisRecipe, ShellRecipe


@pytest.fixture
def small_q():
    aux = BasisRecipe('s,p', 'unit primitive test', 'Cartesian', ((0., 0., 0.),),
                      (ShellRecipe(0, 0, (1.,), (1.,)), ShellRecipe(0, 1, (1.,), (1.,))))
    site = core.IsaMultipoleSite()
    site.label, site.origin, site.rank = 'X', [0., 0., 0.], 1
    return aux, [site], dist.analytic_df_moments(aux, [site], 1)


def test_df_contract_preserves_analytic_values_and_contraction(small_q):
    aux, sites, q = small_q
    old = dfm.analytic_df_centre_multipoles(aux, sites, 1)
    np.testing.assert_array_equal(q.values, old.values)
    fit = np.arange(12.).reshape(3, 4)
    np.testing.assert_array_equal(q.anchor_legs(fit), fit @ old.values.T)
    # Racah 10,11c,11s are z,x,y, unlike the AUX's x,y,z columns.
    assert np.argmax(abs(q.values[1, 1:])) == 2
    assert np.argmax(abs(q.values[2, 1:])) == 0
    assert np.argmax(abs(q.values[3, 1:])) == 1
    copied = replace(q, values=old.values)
    old.values[:] = 0.
    assert np.any(copied.values)
    q.validate_for(aux, sites, 1, 'arbitrary state: DF is density independent')
