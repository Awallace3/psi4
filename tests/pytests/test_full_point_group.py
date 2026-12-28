import math

import pytest

from psi4.driver import qcdb
from psi4.driver.qcdb import libmintsmolecule

pytestmark = [pytest.mark.psi, pytest.mark.api, pytest.mark.quick]


def ring(symbol, n, radius, z, turn=0.0):
    angles = [2 * math.pi * k / n + turn for k in range(n)]
    return [f"{symbol} {radius * math.cos(a):.12f} {radius * math.sin(a):.12f} {z}" for a in angles]


@pytest.mark.parametrize("n", [3, 4, 7, 12])
@pytest.mark.parametrize("group", ["C{n}v", "C{n}h", "C{n}", "D{n}h", "D{n}d", "D{n}", "S{2n}"])
def test_symmetric_top(group, n):
    r, half = 0.6 * n, math.pi / n
    atoms = {
        "C{n}v": ring("C", n, r, 0) + ["O 0 0 1.7"],
        "C{n}h": ring("C", n, r, 0) + ring("H", n, r + 1, 0, 0.3 / n),
        "C{n}": ring("C", n, r, 0) + ring("H", n, r + 1, 1.1, 0.3 / n),
        "D{n}h": ring("C", n, r, 0),
        "D{n}d": ring("C", n, r, 1.3) + ring("C", n, r, -1.3, half),
        "D{n}": ring("C", n, r, 1.3) + ring("C", n, r, -1.3, 0.5 / n),
        "S{2n}": ring("C", n, r, 1.3) + ring("C", n, r, -1.3, half) + ring("H", n, r + 1, 1.3, 0.3 / n) +
                 ring("H", n, r + 1, -1.3, 0.3 / n + half),
    }[group]
    mol = qcdb.Molecule("units angstrom\n" + "\n".join(atoms))
    assert mol.get_full_point_group() == group.replace("{n}", str(n)).replace("{2n}", str(2 * n))


def test_perpendicular_c2_with_axial_atoms_last():
    """The atoms that show the perpendicular C2 axes need not be the last element listed."""
    mol = qcdb.Molecule("units angstrom\n" + "\n".join(["P 0 0 0"] + ring("F", 3, 1.6, 0) + ["Cl 0 0 2.1", "Cl 0 0 -2.1"]))
    assert mol.get_full_point_group() == "D3h"


def test_long_column_tries_few_rotations(monkeypatch):
    """A long column of waters counts as a symmetric top, but few atoms share a height."""
    calls = []
    rotate = libmintsmolecule.matrix_3d_rotation
    monkeypatch.setattr(libmintsmolecule, "matrix_3d_rotation", lambda *args: calls.append(1) or rotate(*args))
    atoms = []
    for i in range(625):
        x, y, z = 3.2 * (i % 2), 3.2 * ((i // 2) % 2), 3.2 * (i // 4)
        atoms += [f"O {x} {y} {z}", f"H {x} {y + .78} {z + .6}", f"H {x} {y - .78} {z + .6}"]
    mol = qcdb.Molecule("units angstrom\n" + "\n".join(atoms))
    assert "SYMMETRIC_TOP" in mol.rotor_type()
    assert mol.get_full_point_group() == "C1"
    assert len(calls) < 50
