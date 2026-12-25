import numpy as np
import pytest

import psi4

pytestmark = [pytest.mark.psi, pytest.mark.api, pytest.mark.quick]


@pytest.mark.parametrize("original_scope", ["global", "local"])
def test_options_scope_restores_on_error(original_scope):
    core = psi4.core
    key = "SCF_SUBTYPE"
    if original_scope == "global":
        core.set_global_option(key, "INCORE")
    else:
        core.set_local_option("SCF", key, "OUT_OF_CORE")

    def state():
        return (core.get_global_option(key), core.has_global_option_changed(key),
                core.get_local_option("SCF", key), core.has_local_option_changed("SCF", key),
                core.get_option("SCF", key))

    before = state()
    error = RuntimeError("intentional guess failure")
    with pytest.raises(RuntimeError) as caught:
        with psi4.driver.p4util.OptionsStateCM(["SCF", key]):
            core.set_global_option(key, "YOSHIMINE_OUT_OF_CORE")
            core.set_local_option("SCF", key, "AUTO")
            raise error
    assert caught.value is error
    assert state() == before


@pytest.mark.smoke
def test_spacious_option():
    """tu1-h2o-energy"""
    #! Sample HF/cc-pVDZ H2O computation

    h2o = psi4.geometry("""
      O
      H 1 0.96
      H 1 0.96 2 104.5
    """)

    psi4.set_options({' basis ': "cc-pVDZ"})
    psi4.energy('scf')

    assert psi4.compare_values(-76.0266327341067125, psi4.variable('SCF TOTAL ENERGY'), 6, 'SCF energy')
