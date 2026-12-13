"""CPU-only validation of unsupported cuEST/SCF option combinations."""

import importlib
from types import SimpleNamespace

import pytest
import psi4

scf_iterator = importlib.import_module("psi4.driver.procrouting.scf_proc.scf_iterator")

pytestmark = [pytest.mark.psi, pytest.mark.api, pytest.mark.quick]


def test_cuest_diis_defaults():
    """Register the options even in CPU-only builds."""
    psi4.core.clean_options()
    assert not psi4.core.get_global_option("CUEST_DIIS")
    assert psi4.core.get_global_option("CUEST_DIIS_MAX_MEMORY_MB") == 32000
    try:
        psi4.set_options({"cuest_diis": True})
        assert psi4.core.get_global_option("CUEST_DIIS")
    finally:
        psi4.core.clean_options()


@pytest.mark.parametrize("change,match", [
    ({"USE_CUEST": False}, "USE_CUEST true"),
    ({"REFERENCE": "ROHF"}, "C1 RHF/RKS"),
    ({"nirrep": 2}, "C1 RHF/RKS"),
    ({"ORBITAL_OPTIMIZER_PACKAGE": "OOO"}, "INTERNAL"),
    ({"DIIS_MAX_VECS": 0}, "between 1 and 128"),
    ({"DIIS_MAX_VECS": 129}, "between 1 and 128"),
    ({"CUEST_DIIS_MAX_MEMORY_MB": 0}, "must be positive"),
    ({"DIIS": False, "SCF_INITIAL_ACCELERATOR": "NONE"}, "requires DIIS or"),
])
def test_cuest_diis_option_guards(change, match, monkeypatch):
    from psi4.driver.procrouting.cuest_diis import validate_cuest_diis
    options = {"CUEST_DIIS": True, "USE_CUEST": True, "REFERENCE": "RHF", "nirrep": 1,
               "ORBITAL_OPTIMIZER_PACKAGE": "INTERNAL", "DIIS_MAX_VECS": 8,
               "CUEST_DIIS_MAX_MEMORY_MB": 32, "DIIS": True, "SCF_INITIAL_ACCELERATOR": "NONE"}
    options.update(change)
    monkeypatch.setattr(psi4.core, "CuestDIIS", object, raising=False)
    monkeypatch.setattr(psi4.core, "get_global_option", lambda name: options[name])
    monkeypatch.setattr(psi4.core, "get_option", lambda module, name: options[name])
    with pytest.raises(psi4.ValidationError, match=match):
        validate_cuest_diis(SimpleNamespace(nirrep=lambda: options["nirrep"]))


def test_cuest_diis_failure_cleanup():
    calls = []
    manager = SimpleNamespace(is_cuest_diis=True, delete_diis_file=lambda: calls.append("deleted"))
    wfn = SimpleNamespace(initialized_diis_manager_=True, diis_manager_=manager)
    scf_iterator._release_cuest_diis(wfn)
    scf_iterator._release_cuest_diis(wfn)
    assert calls == ["deleted"] and not wfn.initialized_diis_manager_ and wfn.diis_manager_ is None
