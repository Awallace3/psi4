# Psi4 Developers; SPDX-License-Identifier: LGPL-3.0-only
"""Explicit native-basis recipes, not inferred general ISA defaults.

The water recipe is the declared molecular regression model: its s-only
even-tempered shape basis and absolute 1.5-bohr tail cutoff are scientific
inputs. They must not be described as a Bragg-Slater multiplier or as a
CamCASP-matched production model. No external basis/product files are read.
"""
import numpy as np
from psi4 import core

from . import isapol_native_partition as isa
from .isapol_basis import BasisRecipe, ShellRecipe

#: Exponents of the ISA s shapes. H, C, N, O, F: CamCASP's ISA set2 (for H without its 0.125).
#: S, Cl, Br: set2 stops at 256, too soft for their cores, so it is continued to 2**14; beyond
#: 2**12 site charges move by at most 0.02 e.
_HEAVY_SHAPE = tuple(2.**p for p in range(8, -4, -1))
_CORE_SHAPE = tuple(2.**p for p in range(14, -4, -1))
MONOMER_SHAPES = dict(H=tuple(2.**p for p in range(5, -3, -1)),
                      C=_HEAVY_SHAPE, N=_HEAVY_SHAPE, O=_HEAVY_SHAPE,
                      F=(512.,)+_HEAVY_SHAPE, S=_CORE_SHAPE, Cl=_CORE_SHAPE, Br=_CORE_SHAPE,
                      Li=_HEAVY_SHAPE, Na=(1024., 512.)+_HEAVY_SHAPE)
#: Fitting sets that replace aug-cc-pVTZ-RI, which has no functions for the cores of S, Cl and Br
#: (HBr's C6 is 198 with it, 217 from experiment) and does not exist for Li and Na. Molecules with
#: one of these are fitted in spherical functions: Cartesian contaminants make the core fit singular
#: (condition number 1e14 with S, 1e17 with Br). H, C, N, O and F keep the RI set; with JKFIT sets on
#: them ISA-A of propanethiol does not converge.
CORE_FIT_BASIS = dict(S='aug-cc-pVTZ-JKFIT', Cl='aug-cc-pVTZ-JKFIT', Br='aug-cc-pVTZ-JKFIT',
                      Li='cc-pwCVTZ-RI', Na='cc-pwCVTZ-RI')
#: Plain sweeps before Anderson acceleration when CORE_FIT_BASIS is used. ISA-A of ClO4- and CH3SO3-
#: has a second solution (Cl +2.5 e, not +0.7) that an earlier start can reach; from 30 none did.
CORE_ANDERSON_START = 30
MONOMER_ATOMS = (1, 24)


def supported_monomer(symbols):
    """Whether the native monomer profiles cover these elements and this many atoms."""
    return (MONOMER_ATOMS[0] <= len(symbols) <= MONOMER_ATOMS[1]
            and all(s in MONOMER_SHAPES for s in symbols))


def element_symbol(molecule, index):
    """Element of one atom in standard case (``Molecule.symbol`` returns CL for Cl)."""
    return molecule.symbol(index).capitalize()


def _monomer_auxiliary(molecule, symbols, origin):
    """Fitting basis of the density and of the response, up to g functions."""
    from psi4.driver.p4util import OptionsState
    basis = 'aug-cc-pVTZ-RI'
    core_fit = {s: CORE_FIT_BASIS[s] for s in symbols if s in CORE_FIT_BASIS}

    def assign(mol, role):
        mol.set_basis_all_atoms(basis, role=role)
        for symbol, name in core_fit.items():
            mol.set_basis_by_symbol(symbol.upper(), name, role=role)
        return {}

    stash = OptionsState(['PUREAM'])
    try:
        core.set_global_option('PUREAM', False)
        native = core.BasisSet.build(molecule, 'DF_BASIS_SCF', assign if core_fit else basis, puream=0)
    finally:
        stash.restore()
    if native.has_puream() or native.nbf() != native.nao():
        raise ValueError('campaign AUX must be actual Cartesian native basis data')
    shells = tuple(ShellRecipe(
        int(native.shell_to_center(i)), int(native.shell(i).am),
        tuple(native.shell(i).exp(k) for k in range(native.shell(i).nprimitive)),
        tuple(native.shell(i).coef(k) for k in range(native.shell(i).nprimitive)))
        for i in range(native.nshell()) if native.shell(i).am <= 4)
    return BasisRecipe('/'.join([basis, *sorted(set(core_fit.values()))]), origin,
                       'Spherical' if core_fit else 'Cartesian',
                       tuple(map(tuple, molecule.geometry().np)), shells)


def _primitives(shells):
    """Normalized primitives of contracted shells, each (l, exponent) once."""
    found = {(s.l, e): None for s in shells for e in s.exponents}
    return tuple(ShellRecipe(0, l, (e,), ((2*e/np.pi)**.75*(4*e)**(l/2)
                                         / np.prod(np.arange(1., 2*l, 2.))**.5,)) for l, e in found)


def native_water_recipe(molecule, *, tail_fit_policy='always'):
    """Declare the shipped O,H,H regression recipe using only Psi4 basis data.

    AtomAux replaces the native s block by normalized primitive Gaussians:
    O 2**[8,...,-3], H 2**[5,...,-2]. Shape is exactly that s block.
    The caller still supplies the response/Q grids and resource limits.
    """
    if [molecule.symbol(i) for i in range(molecule.natom())] != ['O', 'H', 'H']:
        raise ValueError('declared water recipe requires O,H,H order')
    centres = tuple(map(tuple, molecule.geometry().np))
    native = core.BasisSet.build(molecule, 'DF_BASIS_SCF', 'aug-cc-pVTZ-RI', puream=0)
    shells = []
    for i in range(native.nshell()):
        shell = native.shell(i)
        shells.append(ShellRecipe(int(native.shell_to_center(i)), int(shell.am),
            tuple(shell.exp(k) for k in range(shell.nprimitive)),
            tuple(shell.coef(k) for k in range(shell.nprimitive))))
    origin = 'Psi4 aug-cc-pVTZ-RI; explicit O/H even-tempered s replacement'
    auxiliary = BasisRecipe('aug-cc-pVTZ-RI', origin, 'Cartesian', centres, tuple(shells))
    sites = []
    for index, (label, centre, powers) in enumerate(zip(
            ('O', 'H1', 'H2'), centres,
            (range(8, -4, -1), range(5, -3, -1), range(5, -3, -1)))):
        shape_shells = tuple(ShellRecipe(0, 0, (2.**power,),
                            ((2. * 2.**power / np.pi)**.75,)) for power in powers)
        angular = tuple(ShellRecipe(0, shell.l, shell.exponents, shell.coefficients)
                        for shell in shells if shell.centre == index and shell.l > 0)
        shape = BasisRecipe(label+' shape', origin, 'Spherical', (centre,), shape_shells)
        atomic = BasisRecipe(label+' atomic', origin, 'Spherical', (centre,), shape_shells+angular)
        sites.append(isa.SiteRecipe(label, centre, atomic, shape,
                                   tuple(range(len(shape_shells))), 4, 1.5, True))
    return isa.PartitionRecipe('Explicit water ISA-A with native basis data', origin,
        'explicit_cartesian_drho_c_isa_a', auxiliary, tuple(sites),
        isa.GridRecipe(100, 200, 3, 1., 'native_tabulated_bragg_slater',
                       'all_sites_unscreened_full_molecular_grid'),
        isa.ControllerRecipe(1e-9, 120, .17, .001, .2, True, 0., True, 1e-36,
                             1e-5, 1e-5, 1e-5, 0., 20, 20, True,
                             tail_fit_policy=tail_fit_policy),
        'Drho1e-2', atomic_initialization='zero_atomic_D0')


def native_monomer_recipe(molecule, *, profile, tail_fit_policy='always'):
    """Declare the experimental closed-shell monomer ISA-A models, v1 or v2.

    This is a new scientific profile, not a claim of a general validated ISA
    default. Singlets of 1 to 24 MONOMER_SHAPES atoms, of any charge, use native Cartesian
    aug-cc-pVTZ-RI angular shells (spherical, with CORE_FIT_BASIS, if one of its elements is present),
    normalized primitive s sequences of MONOMER_SHAPES, and1.5xBragg-Slater tails for EVERY atom.
    In particular nitrogen's sequence and campaign water's tails are explicit
    new declarations. Local frames, bonds and independent per-site fit
    parameters are separate caller inputs; this function invents no COPY.
    Legacy water/benzene recipes are unchanged.

    ``s66-chno-isa-a-v2`` is the same model solved to its fixed point: no primitive's
    charge changes by 1e-6 e per sweep. For a given fitted density that puts site charges
    within about 1e-5 e of the fixed point, where v1's overlap-angle stop can leave them
    1e-2 e away and may not be reached (uracil). The density fit itself is ill-conditioned:
    rounding-level changes in it move methanol's site charges by up to 5e-4 e. v2 always
    uses the ``when_enabled`` tail schedule for its opening sweeps.
    """
    if profile not in ('s66-chno-isa-a-v1', 's66-chno-isa-a-v2'):
        raise ValueError('explicit supported monomer profile required: s66-chno-isa-a-v1 or -v2')
    fixed_point = profile == 's66-chno-isa-a-v2'
    symbols = tuple(element_symbol(molecule, i) for i in range(molecule.natom()))
    if (not supported_monomer(symbols) or any(molecule.Z(i) <= 0 for i in range(len(symbols)))
            or molecule.multiplicity() != 1):
        raise ValueError('monomer profile requires a singlet of 1 to 24 real '
                         + '/'.join(MONOMER_SHAPES) + ' atoms')
    centres = tuple(map(tuple, molecule.geometry().np))
    origin = (f'{profile}; current Psi4 library fitting basis; explicit normalized '
              's shapes MONOMER_SHAPES; all tails1.5xBragg-Slater; '
              'experimental new campaign recipe, no convergence/parity claim')
    auxiliary = _monomer_auxiliary(molecule, symbols, origin)
    shells = auxiliary.shells
    counts, sites = {}, []
    for index, (symbol, centre) in enumerate(zip(symbols, centres)):
        counts[symbol] = counts.get(symbol, 0)+1
        label = f'{symbol}{counts[symbol]}'
        ss = tuple(ShellRecipe(0, 0, (e,), ((2.*e/np.pi)**.75,)) for e in MONOMER_SHAPES[symbol])
        angular = tuple(s for s in shells if s.centre == index and s.l > 0)
        angular = (_primitives(angular) if symbol in CORE_FIT_BASIS else
                   tuple(ShellRecipe(0, s.l, s.exponents, s.coefficients) for s in angular))
        shape = BasisRecipe(label+' shape', origin, 'Spherical', (centre,), ss)
        atomic = BasisRecipe(label+' atomic', origin, 'Spherical', (centre,), ss+angular)
        sites.append(isa.SiteRecipe(
            label, centre, atomic, shape, tuple(range(len(ss))), 4,
            isa.bragg_slater_tail_cutoff(int(molecule.Z(index)), 1.5), True))
    return isa.PartitionRecipe(
        f'Explicit native monomer ISA-A-v{2 if fixed_point else 1}', origin,
        f'explicit_{auxiliary.representation.lower()}_drho_c_isa_a', auxiliary, tuple(sites),
        isa.GridRecipe(100, 200, 3, 1., 'native_tabulated_bragg_slater',
                       'all_sites_unscreened_full_molecular_grid'),
        isa.ControllerRecipe(1e-9, 120, .17, .001, .2, True, 0., True, 1e-36,
                             1e-5, 1e-5, 1e-6, 0., 20, 20, True,
                             tail_fit_policy='when_enabled' if fixed_point else tail_fit_policy,
                             anderson_depth=10 if fixed_point else 0,
                             anderson_start=CORE_ANDERSON_START if auxiliary.representation == 'Spherical' else 12),
        'Drho1e-2', atomic_initialization='zero_atomic_D0')
