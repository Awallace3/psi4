# Copyright (c) 2007-2026 The Psi4 Developers.
# SPDX-License-Identifier: LGPL-3.0-only
# Graph tests ported from our atomic_polarizability math tests (LGPL v3).
import pytest
import psi4


def _matrix_values(matrix):
    rows, columns = matrix.shape
    return [[matrix.get(row, column) for column in range(columns)] for row in range(rows)]


def _matmul(first, second):
    return [
        [sum(first[row][k] * second[k][column] for k in range(len(second)))
         for column in range(len(second[0]))]
        for row in range(len(first))
    ]


def _transpose(matrix):
    return [list(column) for column in zip(*matrix)]


def _assert_matrix_close(actual, expected, tolerance):
    assert len(actual) == len(expected)
    assert all(actual[row] == pytest.approx(expected[row], abs=tolerance)
               for row in range(len(expected)))


def test_lw_graph_operator_is_symmetric_with_one_null_mode_for_connected_chain():
    operator, pseudoinverse, eigenvalues = psi4.core.isa_lw_graph_math(
        3, [(0, 1), (1, 2)]
    )
    assert [operator.get(i, j) for i in range(3) for j in range(3)] == [
        -1.0, 1.0, 0.0, 1.0, -2.0, 1.0, 0.0, 1.0, -1.0
    ]
    assert all(operator.get(i, j) == operator.get(j, i) for i in range(3) for j in range(3))
    assert all(sum(operator.get(i, j) for j in range(3)) == 0.0 for i in range(3))
    assert sum(abs(value) < 1.0e-12 for value in eigenvalues) == 1
    assert [
        sum(operator.get(i, k) * pseudoinverse.get(k, j) for k in range(3))
        for i in range(3) for j in range(3)
    ] == pytest.approx([
        2 / 3, -1 / 3, -1 / 3, -1 / 3, 2 / 3, -1 / 3, -1 / 3, -1 / 3, 2 / 3
    ], abs=1.0e-12)


def test_lw_lapack_pseudoinverse_identities_on_realistic_chain():
    count = 24
    bonds = [(site, site + 1) for site in range(count - 1)]
    operator, pseudoinverse, eigenvalues = psi4.core.isa_lw_graph_math(count, bonds)
    b = _matrix_values(operator)
    inverse = _matrix_values(pseudoinverse)
    projector = _matmul(b, inverse)
    assert sum(abs(value) < 1.0e-10 for value in eigenvalues) == 1
    assert max(abs(inverse[i][j] - inverse[j][i]) for i in range(count) for j in range(count)) < 1.0e-11
    _assert_matrix_close(_matmul(_matmul(b, inverse), b), b, 2.0e-10)
    _assert_matrix_close(_matmul(_matmul(inverse, b), inverse), inverse, 2.0e-10)
    _assert_matrix_close(projector, _transpose(projector), 2.0e-10)
    _assert_matrix_close(_matmul(projector, projector), projector, 2.0e-10)


def test_lw_disconnected_components_and_isolated_site_literal_oracle():
    operator, inverse, eigenvalues = psi4.core.isa_lw_graph_math(5, [(0, 2), (3, 1)])
    expected = [
        [-1, 0, 1, 0, 0],
        [0, -1, 0, 1, 0],
        [1, 0, -1, 0, 0],
        [0, 1, 0, -1, 0],
        [0, 0, 0, 0, 0],
    ]
    expected_inverse = [
        [-0.25, 0, 0.25, 0, 0],
        [0, -0.25, 0, 0.25, 0],
        [0.25, 0, -0.25, 0, 0],
        [0, 0.25, 0, -0.25, 0],
        [0, 0, 0, 0, 0],
    ]
    assert _matrix_values(operator) == expected
    _assert_matrix_close(_matrix_values(inverse), expected_inverse, 1e-12)
    # Component order, NOT a global eigenvalue sort.
    assert eigenvalues == pytest.approx([-2, 0, -2, 0, 0], abs=1e-12)
    a, p = _matrix_values(operator), _matrix_values(inverse)
    ap, pa = _matmul(a, p), _matmul(p, a)
    _assert_matrix_close(_matmul(ap, a), a, 1e-12)
    _assert_matrix_close(_matmul(pa, p), p, 1e-12)
    _assert_matrix_close(ap, _transpose(ap), 1e-12)
    _assert_matrix_close(pa, _transpose(pa), 1e-12)
