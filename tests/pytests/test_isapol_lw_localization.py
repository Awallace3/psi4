# Psi4 Developers; SPDX-License-Identifier: LGPL-3.0-only
# LW math tests ported from our LGPL atomic_polarizability_math tests.
# No runtime reference-tree reads; graph/translation guard tests remain separate.
import math

import numpy as np
import pytest
import psi4

pytestmark = [pytest.mark.psi, pytest.mark.api]


def _residual_values(residuals):
    return tuple(getattr(residuals, name) for name in
                 ("off_site", "charge_sum", "reciprocity", "molecular_sum", "local_charge"))


def _transfer_values(transfers):
    return [(t.first, t.second, t.first_component, t.second_component, t.fixed_site, t.amount)
            for t in transfers]


def _matrix(values):
    matrix = psi4.core.Matrix(len(values), len(values[0]))
    for row, entries in enumerate(values):
        for column, value in enumerate(entries):
            matrix.set(row, column, value)
    return matrix


def _working_l3_matrix():
    return [[0.0] * 16 for _ in range(16)]


def _lw_localize(positions, values, bonds, tolerance=1.0e-9, frequency=0.0):
    # Legacy synthetic helper tolerances are deliberately retained, not API defaults.
    return psi4.core.isa_localize_lw(
        _matrix(positions), [_matrix(block) for block in values], frequency, bonds, tolerance
    )


def test_lw_three_site_preserves_sum_reciprocity_and_transfers_only_on_bonds():
    positions = [[0.0, 0.0, 0.0], [0.7, -0.2, 0.1], [1.1, 0.4, -0.3]]
    graph_operator = [[-1.0, 1.0, 0.0], [1.0, -2.0, 1.0], [0.0, 1.0, -1.0]]
    values = [_working_l3_matrix() for _ in range(9)]
    for a in range(3):
        for b in range(3):
            values[3 * a + b][0][0] = 1.7 * graph_operator[a][b]
    result = _lw_localize(positions, values, [(0, 1), (1, 2)], 2.0e-9)
    assert max(_residual_values(result.residuals)) < 2.0e-9
    assert all(
        (first, second) in {(0, 1), (1, 2)}
        for first, second, _mu, _nu, _site, _amount in _transfer_values(result.transfers)
    )
    for matrix in result.local:
        assert all(
            matrix.get(row, column) == pytest.approx(matrix.get(column, row), abs=2.0e-9)
            for row in range(15) for column in range(15)
        )


def _matrix_values(matrix):
    rows, columns = matrix.shape
    return [[matrix.get(row, column) for column in range(columns)] for row in range(rows)]


def _local_rank3_values(matrix):
    """Leading 15x15 of a 24-wide local block, after asserting the rest is zero.

    A rank-3 declaration has no rank-4 components; in the rank-4-wide storage they
    are identically zero rather than absent, and these rank-3 oracles compare
    against exactly what the 15-wide storage produced, bitwise.
    """
    values = _matrix_values(matrix)
    assert len(values) == len(values[0]) == 24
    assert all(values[row][column] == 0.0 for row in range(24) for column in range(24)
               if row >= 15 or column >= 15)
    return [row[:15] for row in values[:15]]


def _assert_matrix_close(actual, expected, tolerance):
    assert len(actual) == len(expected)
    assert all(actual[row] == pytest.approx(expected[row], abs=tolerance)
               for row in range(len(expected)))


def _regular_harmonics(displacement):
    x, y, z = displacement
    rho2 = x * x + y * y + z * z
    return [
        1.0, z, x, y,
        (3 * z * z - rho2) / 2, math.sqrt(3) * x * z, math.sqrt(3) * y * z,
        math.sqrt(3) * (x * x - y * y) / 2, math.sqrt(3) * x * y,
        (5 * z**3 - 3 * z * rho2) / 2,
        math.sqrt(3 / 8) * x * (5 * z * z - rho2),
        math.sqrt(3 / 8) * y * (5 * z * z - rho2),
        math.sqrt(15) * z * (x * x - y * y) / 2, math.sqrt(15) * x * y * z,
        math.sqrt(10) * x * (x * x - 3 * y * y) / 4,
        math.sqrt(10) * y * (3 * x * x - y * y) / 4,
    ]


def _translation_matrix(displacement):
    return _matrix_values(psi4.core.isa_multipole_translation(3, displacement))


def _common_origin_response(positions, blocks, origin):
    translations = [
        _translation_matrix([coordinate - shift for coordinate, shift in zip(position, origin)])
        for position in positions
    ]
    count = len(positions)
    pairs = np.reshape(blocks, (count, count, 16, 16))
    return np.einsum("aij,abjk,blk->il", translations, pairs, translations)


def _assert_refined_invariants(result, positions, original, tolerance):
    # The workspace is rank-4 wide (25) while these are rank-3 declarations, so
    # every component above rank 3 must be identically zero -- not small -- and the
    # leading 16 must be exactly what the rank-3-wide storage produced. The oracle
    # below is a rank-3 oracle and reads only that leading block.
    stored = [_matrix_values(block) for block in result.refined_pairs]
    assert all(len(block) == len(block[0]) == 25 for block in stored)
    assert all(block[row][column] == 0.0 for block in stored
               for row in range(25) for column in range(25) if row >= 16 or column >= 16)
    refined = [[row[:16] for row in block[:16]] for block in stored]
    count = len(positions)
    assert max(abs(refined[a * count + b][row][column])
               for a in range(count) for b in range(count) if a != b
               for row in range(16) for column in range(16)) <= tolerance
    assert max(abs(refined[a * count + b][row][column] -
                   refined[b * count + a][column][row])
               for a in range(count) for b in range(count)
               for row in range(16) for column in range(16)) <= tolerance
    assert max(abs(sum(refined[a * count + b][component][0] for b in range(count)))
               for a in range(count) for component in range(16)) <= tolerance
    assert max(abs(sum(refined[b * count + a][0][component] for b in range(count)))
               for a in range(count) for component in range(16)) <= tolerance
    for origin in ([0.3, -0.2, 0.5], [-0.4, 0.6, -0.1]):
        before = _common_origin_response(positions, original, origin)
        after = _common_origin_response(positions, refined, origin)
        assert max(abs(before[row][column] - after[row][column])
                   for row in range(16) for column in range(16)) <= tolerance


def test_lw_two_site_charge_flow_matches_fixture_oracle_and_reversed_edge():
    positions = [[0.0, 0.0, 0.0], [0.2, -0.3, 0.4]]
    values = [_working_l3_matrix() for _ in range(4)]
    values[0][0][0], values[1][0][0] = -2.0, 2.0
    values[2][0][0], values[3][0][0] = 2.0, -2.0
    tail = _regular_harmonics(positions[1])[1:]
    negative_tail = [(-1 if rank in (1, 3) else 1) * value
                     for rank, value in zip([1] * 3 + [2] * 5 + [3] * 7, tail)]
    expected = [
        [[-left * right for right in tail] for left in tail],
        [[-left * right for right in negative_tail] for left in negative_tail],
    ]
    results = [_lw_localize(positions, values, bonds) for bonds in ([(0, 1)], [(1, 0)])]
    for result in results:
        for site in range(2):
            _assert_matrix_close(_local_rank3_values(result.local[site]), expected[site], 2.0e-11)
        _assert_refined_invariants(result, positions, values, 2.0e-10)

    # Literal rank-3 fixture values of the same localization.
    local = results[0].local
    assert len(local) == 2
    # The core storage is rank-4 wide; a rank-3 declaration leaves every component
    # above rank 3 identically zero rather than absent, and the leading 15x15 is
    # bitwise what the rank-3-wide storage produced.
    assert local[0].shape == (24, 24)
    assert all(local[s].get(r, c) == 0.0 for s in (0, 1)
               for r in range(24) for c in range(24) if r >= 15 or c >= 15)
    assert local[0].get(0, 0) == pytest.approx(-0.16, abs=1.0e-11)
    assert local[0].get(0, 1) == pytest.approx(-0.08, abs=1.0e-11)
    assert local[0].get(0, 2) == pytest.approx(0.12, abs=1.0e-11)
    assert local[0].get(0, 3) == pytest.approx(-0.038, abs=1.0e-11)
    assert local[1].get(0, 3) == pytest.approx(0.038, abs=1.0e-11)
    assert local[0].get(14, 14) == pytest.approx(-0.000050625, abs=1.0e-12)
    assert local[1].get(14, 14) == pytest.approx(-0.000050625, abs=1.0e-12)
    assert max(_residual_values(results[0].residuals)) < 1.0e-10

    # Reversing the bond keeps the canonical transfer amounts and refined pairs.
    first, reversed_edge = results
    a, b = _transfer_values(first.transfers), _transfer_values(reversed_edge.transfers)
    assert len(a) == len(b)
    for left, right in zip(a, b):
        assert left[:5] == right[:5]
        assert left[5] == pytest.approx(right[5], abs=1.0e-12)
    for left, right in zip(first.refined_pairs, reversed_edge.refined_pairs):
        _assert_matrix_close(_matrix_values(left), _matrix_values(right), 2.0e-11)


def test_lw_noncharge_seed_has_independent_reciprocity_sum_and_origin_oracles():
    positions = [[0.1, -0.2, 0.3], [0.8, 0.1, -0.4]]
    values = [_working_l3_matrix() for _ in range(4)]
    values[1][1][2] = 0.35
    values[2][2][1] = 0.35
    result = _lw_localize(positions, values, [(1, 0)], 1.0e-8)
    _assert_refined_invariants(result, positions, values, 2.0e-9)


def test_lw_disconnected_components_accept_zero_flow():
    positions = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [3.0, 0.0, 0.0]]
    zero = [_working_l3_matrix() for _ in range(9)]
    result = _lw_localize(positions, zero, [(0, 1)])
    assert len(result.local) == 3
    assert sum(abs(value) < 1.0e-12 for value in
               psi4.core.isa_lw_graph_math(3, [(0, 1)])[2]) == 2

    component_positions = [[0.0, 0.0, 0.0], [0.4, 0.1, -0.2],
                           [2.0, -0.3, 0.2], [2.2, 0.5, 0.4]]
    component_values = [_working_l3_matrix() for _ in range(16)]
    for first, second, scale in ((0, 1, 1.2), (2, 3, 0.8)):
        component_values[4 * first + first][0][0] = -scale
        component_values[4 * first + second][0][0] = scale
        component_values[4 * second + first][0][0] = scale
        component_values[4 * second + second][0][0] = -scale
    component_result = _lw_localize(
        component_positions, component_values, [(0, 1), (2, 3)], 3.0e-7
    )
    _assert_refined_invariants(
        component_result, component_positions, component_values, 3.0e-7
    )


def test_lw_relative_transfer_cut_is_invariant_under_a_uniform_input_scale():
    """The per-transfer cut is ``min(threshold, threshold * largest_candidate)``.

    Written absolutely, the cut decided which transfers to drop by comparing
    them against a fixed constant, so shrinking the whole input eventually put
    *every* transfer below it and the per-bond identity
    ``sum_over_fixed_sites amount = 0`` -- the invariant behind
    ``charge_sum_transport`` -- broke.  Taken relative to the pair's own largest
    off-site candidate, the decision depends on the input's shape and not its
    magnitude: the same transfers are dropped at every scale, and the retained
    ones keep the postcondition even when they are individually smaller than
    the absolute constant.  A bond is kept or dropped for all fixed sites at
    once, so the identity holds however many sites there are.

    The chain below supplies that shape.  Bond 0-1 carries a charge flow
    ``g``, bond 1-2 carries ``t = 1e-9 * g``, so the 1-2 transfers sit nine
    decades under the pair's scale and are dropped at every magnitude, while
    the 0-1 transfers are kept at every magnitude.
    """
    positions = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.1, 0.3, -0.2]]

    def localize_at_scale(scale, g=1.0, t=1.0e-9):
        flow = [[-g, g, 0.0], [g, -(g + t), t], [0.0, t, -t]]
        values = [_working_l3_matrix() for _ in range(9)]
        for first in range(3):
            for second in range(3):
                values[3 * first + second][0][0] = scale * flow[first][second]
        return _lw_localize(positions, values, [(0, 1), (1, 2)], 1.0e-3)

    def shape(result):
        return sorted(transfer[:5] for transfer in _transfer_values(result.transfers))

    scales = (1.0, 1.0e-2, 1.0e-4, 1.0e-5)
    results = [localize_at_scale(scale) for scale in scales]
    reference = shape(results[0])
    assert results[0].omitted_transfer_count == 42
    assert len(reference) == 42
    for scale, result in zip(scales, results):
        assert shape(result) == reference, scale
        assert result.omitted_transfer_count == results[0].omitted_transfer_count
        assert len(result.omitted_component_pairs) == len(results[0].omitted_component_pairs)
        # the identity the absolute cut broke
        assert result.residuals.charge_sum_transport == pytest.approx(0.0, abs=1.0e-15)
        assert max(_residual_values(result.residuals)) < 1.0e-8
        # amplitudes track the input scale exactly
        # (with fixed site 2, bond 0-1 carries only t)
        amplitudes = [abs(transfer[5]) for transfer in _transfer_values(result.transfers) if transfer[4] != 2]
        assert max(amplitudes) == pytest.approx(0.25 * scale, rel=1.0e-12, abs=0)
        assert min(amplitudes) == pytest.approx(5.859375e-03 * scale, rel=1.0e-12, abs=0)

    # At the smallest scale the retained transfers are themselves below the
    # absolute constant the source still names: an absolute cut would have
    # dropped every one of them, which is exactly how the benzene NL4 series'
    # highest Casimir node lost 18 of its 144 charge-charge transfers.
    smallest = [abs(transfer[5]) for transfer in _transfer_values(results[-1].transfers) if transfer[4] != 2]
    assert min(smallest) < 1.0e-7
    assert min(smallest) == pytest.approx(5.859375e-08, rel=1.0e-12, abs=0)

    # `std::min` keeps the relative cut from ever being looser: at unit scale
    # the two coincide, so nothing the absolute cut retained is now dropped.
    unit = localize_at_scale(1.0)
    assert shape(unit) == reference


@pytest.mark.parametrize('count, shift', [(6, 100.0), (30, 0.0)])
def test_lw_conserves_for_long_and_displaced_molecules(count, shift):
    """A conserving chain passes the 1e-6 gate whatever its length or distance from the origin."""
    positions = np.array([[1.8 * i, 1.2 * (i % 2), 0.0] for i in range(count)])
    positions -= positions.mean(0)
    rng = np.random.default_rng(1)
    factor = rng.normal(size=(count * 16, count * 16))
    values = (-factor @ factor.T / (30 * count)).reshape(count, 16, count, 16)
    values[:, 0] -= values[:, 0].mean(0)  # exact charge-flow sum rule, both slots
    values[:, :, :, 0] -= values[:, :, :, 0].mean(2)[:, :, None]
    blocks = [values[a, :, b] for a in range(count) for b in range(count)]
    bonds = [(i, i + 1) for i in range(count - 1)]
    here = _lw_localize(positions, blocks, bonds, 1.0e-6)
    there = _lw_localize(positions + [shift, 0.0, 0.0], blocks, bonds, 1.0e-6)
    assert max(_residual_values(there.residuals)) < 1.0e-6
    for a, b in zip(here.local, there.local):
        np.testing.assert_allclose(np.asarray(b), np.asarray(a), rtol=0, atol=1.0e-9)


def test_lw_supplemental_0375_block_with_local_rank2_seed():
    # Supplemental synthetic oracle (not present in the old math test file).
    # q=-1 along +z gives +1/2 R_l R_l' on site 0; a pre-localized
    # rank-2 seed contributes -1/8 to 10,20 and -1/4 to 20,20.
    # Thus the complete 10/20 block is [[1/2, 3/8], [3/8, 1/4]].
    values = [_working_l3_matrix() for _ in range(4)]
    values[0][0][0] = values[3][0][0] = 1.0
    values[1][0][0] = values[2][0][0] = -1.0
    values[0][1][4] = values[0][4][1] = -0.125
    values[0][4][4] = -0.25
    result = _lw_localize([[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]], values, [(0, 1)])
    local = result.local[0]
    assert [local.get(i, j) for i in (0, 3) for j in (0, 3)] == pytest.approx(
        [0.5, 0.375, 0.375, 0.25], abs=1.0e-12)
    _assert_refined_invariants(result, [[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]], values, 1.0e-11)


def _random_reciprocal_blocks(count, seed, width=16):
    """Full reciprocal ordered-pair input: blocks[a*n+b][t][u] == blocks[b*n+a][u][t].

    `width` DECLARES the rank of the generated data, 16 for rank 3 and 25 for
    rank 4; it is not a storage choice. The rank-limit tests need input that is
    nonzero in EVERY component, including the ones a declared limit discards, or
    the truncation would be a no-op and the commutation claim would go untested.
    """
    generator = np.random.default_rng(seed)
    raw = generator.normal(size=(count, count, width, width))
    blocks = [[[0.0] * width for _ in range(width)] for _ in range(count * count)]
    for a in range(count):
        for b in range(count):
            for row in range(width):
                for column in range(width):
                    blocks[a * count + b][row][column] = 0.5 * (raw[a, b, row, column] +
                                                                raw[b, a, column, row])
    return blocks


def _limited_localize(positions, values, bonds, rank_limit, tolerance=1.0e-9):
    # The supplied blocks generally break the charge-flow sum rule, which is a
    # property of the caller's data and not of the limit under test, so it is
    # measured and reported (infinity) rather than gated. The algorithm-controlled
    # residuals stay on the same `tolerance` gate at every limit.
    return psi4.core.isa_localize_lw(
        _matrix(positions), [_matrix(block) for block in values], 0.0, bonds, tolerance,
        float("inf"), rank_limit,
    )


@pytest.mark.parametrize("rank_limit", [1, 2])
def test_lw_declared_rank_limit_equals_rank_three_restricted_bitwise(rank_limit):
    """A declared limit L gives the rank-3 result restricted to (L+1)^2, exactly.

    This is a theorem about the algorithm, not a numerical observation. The pair
    loop is ordered first_component <= second_component; a transfer for (t, u)
    writes only into slot u with target weight delta(target, t) + T(+-d)[target][t],
    and translation is rank-raising, so that weight vanishes for rank(target) <
    rank(t). A pair whose t lies above the limit therefore writes only above it,
    and t <= u puts u above it too, while the screening decisions for the pairs
    below read only components below. Hence `abs=0.0`, not a tolerance.

    The consequence is negative and is the point of the test: a declared
    localization rank limit cannot change any rank <= L number, so it cannot
    explain a disagreement in one.
    """
    positions = [[0.0, 0.0, 0.0], [0.2, -0.3, 0.4], [-0.5, 0.1, 0.2], [0.7, 0.4, -0.6]]
    values = _random_reciprocal_blocks(4, 4090 + rank_limit)
    bonds = [(0, 1), (1, 2), (2, 3)]
    full = _limited_localize(positions, values, bonds, 3)
    limited = _limited_localize(positions, values, bonds, rank_limit)
    assert limited.localization_rank_limit == rank_limit
    # local output has the 00 component removed, so rank <= L occupies [0, (L+1)^2 - 1).
    width = (rank_limit + 1) ** 2 - 1
    scale = max(abs(np.asarray(full.local[site])).max() for site in range(4))
    assert scale > 1.0e-3  # the comparison would be vacuous on a null result
    for site in range(4):
        inside_full = np.asarray(full.local[site])[:width, :width]
        inside_limited = np.asarray(limited.local[site])[:width, :width]
        assert (inside_limited == inside_full).all()
        outside = np.asarray(limited.local[site]).copy()
        outside[:width, :width] = 0.0
        # Above the declared limit the components are identically zero, by
        # declaration rather than by truncation of a computed value.
        assert (outside == 0.0).all()
    # Truncating the input to the declared space by hand changes nothing either.
    prepared = [[[value if row < (rank_limit + 1) ** 2 and column < (rank_limit + 1) ** 2 else 0.0
                  for column, value in enumerate(entries)] for row, entries in enumerate(block)]
                for block in values]
    pretruncated = _limited_localize(positions, prepared, bonds, rank_limit)
    for site in range(4):
        assert (np.asarray(pretruncated.local[site]) == np.asarray(limited.local[site])).all()
    assert pretruncated.truncated_input_maxabs == 0.0
    assert limited.truncated_input_maxabs == pytest.approx(
        max(abs(values[block][row][column])
            for block in range(16) for row in range(16) for column in range(16)
            if row >= (rank_limit + 1) ** 2 or column >= (rank_limit + 1) ** 2), abs=0.0)
    # No tolerance was relaxed to achieve any of this: the same gate holds.
    assert max(_residual_values(limited.residuals)[:1] +
               _residual_values(limited.residuals)[2:4]) <= 1.0e-9
