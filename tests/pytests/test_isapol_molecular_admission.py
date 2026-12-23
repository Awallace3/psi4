"""Admission/planner regressions only; no molecular quantum calculation."""


def test_campaign_chno_recipe_is_explicit_uniform_and_does_not_leak_puream():
    import psi4
    from psi4 import core
    from psi4.driver.procrouting.isapol_recipes import native_monomer_recipe
    core.clean_options()
    molecule = psi4.geometry(
        '0 1\nC 0 0 0\nN 2.7 0 0\nH -1 1 0\nH -1 -1 0\nH 0 0 -1\n'
        'H 3.5 1 0\nH 3.5 -1 0\nsymmetry c1\nno_com\nno_reorient\nunits bohr')
    core.set_global_option('PUREAM', True)
    try:
        recipe = native_monomer_recipe(molecule, profile='s66-chno-isa-a-v1')
        assert core.get_global_option('PUREAM') == 1
        assert core.has_global_option_changed('PUREAM')
        assert recipe.auxiliary.representation == 'Cartesian'
        assert [s.label for s in recipe.sites] == ['C1', 'N1', 'H1', 'H2', 'H3', 'H4', 'H5']
        assert recipe.sites[0].tail_cutoff == 1.5*.70/.529177249
        assert recipe.sites[1].tail_cutoff == 1.5*.65/.529177249
        assert recipe.sites[2].tail_cutoff == 1.5*.50/.529177249
        assert [s.exponents for s in recipe.sites[1].shape.shells] == [
            (256.,), (128.,), (64.,), (32.,), (16.,), (8.,),
            (4.,), (2.,), (1.,), (.5,), (.25,), (.125,)]
        assert recipe.atomic_initialization == 'zero_atomic_D0'
    finally:
        core.clean_options()
