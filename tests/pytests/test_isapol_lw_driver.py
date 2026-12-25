# Psi4 Developers; SPDX-License-Identifier: LGPL-3.0-only
"""LW driver tests on supplied synthetic tensors."""
import hashlib

import numpy as np
import pytest
import psi4
from psi4.driver.procrouting import isapol_lw as lw

pytestmark = [pytest.mark.psi, pytest.mark.api]
PROV = lw.Provenance('synthetic', hashlib.sha256(b'synthetic').hexdigest(), 'analytic test', 'Supplied synthetic, not native.')


def request(n=1, frequencies=(0.,), rank=3, retain=False):
    # `retain` declares that the rank4 rows reach LW rather than being dropped at
    # the boundary. It is the caller's statement about the MODEL, not a storage
    # detail: retained rank4 input and a rank4 localization are the same decision.
    return dict(labels=[f'S{i}' for i in range(n)], origins=np.zeros((n,3)), bonds=[],
                frequencies=list(frequencies), tensors=np.zeros((len(frequencies),n,n,(rank+1)**2,(rank+1)**2)),
                input_rank=rank, provenance=PROV,
                truncation=(lw.RETAIN_RANK4 if retain else lw.TRUNCATE_RANK4) if rank == 4 else None)


def test_static_zero_and_metadata():
    r = lw.supplied_nonlocal_properties(**request(2))
    assert r.raw_local.shape == r.raw_global.shape == (1,2,15,15)
    assert r.atomic_scalars.shape == (1,2,3)
    assert r.global_dipoles.shape == (1,2,3,3)
    assert not np.any(r.raw_local.array)
    assert len(r.frequency_diagnostics) == 1
    assert r.frequency_diagnostics[0].residuals.maximum == 0
    # Four algorithm-controlled residuals, plus the supplied input's sum-rule defect
    # and the two names that reproduce it after localization.
    assert tuple(r.frequency_diagnostics[0].residuals.__dataclass_fields__) == (
        'off_site', 'charge_sum', 'reciprocity', 'molecular_sum', 'local_charge',
        'input_sum_rule', 'charge_sum_transport')
    assert r.frequency_diagnostics[0].residuals.algorithm_maximum == 0
    m = r.metadata
    assert (m.mode,m.tensor_origin,m.wavefunction_status,m.refinement_status) == ('supplied_nonlocal','Psi4_LW','no_native_wavefunction','no_PFIT')
    assert m.production_postcondition_passed and m.residual_tolerance == 1e-6
    assert m.numerical_agreement is None and not m.native_verified
    assert m.discarded_rank4_entry_count == 0


def test_analytic_charge_flow():
    q = request(2)
    q['origins'][1] = [.2,-.3,.4]
    q['bonds'] = [[0,1]]
    q['tensors'][0,:,:,0,0] = [[-2,2],[2,-2]]
    r = lw.supplied_nonlocal_properties(**q)
    a = r.raw_global.array[0]
    np.testing.assert_allclose(a[0,0,:4], [-.16,-.08,.12,-.038], atol=1e-14,rtol=0)
    assert a[1,0,3] == pytest.approx(.038, abs=1e-14)
    np.testing.assert_allclose(a[:,14,14], -.000050625, atol=1e-14,rtol=0)
    assert r.frequency_diagnostics[0].residuals.maximum < 1e-10
    assert any('indefinite' in w for w in r.warnings)
    np.testing.assert_allclose(r.global_dipoles.array[0,0], -np.outer([.2,-.3,.4],[.2,-.3,.4]), atol=1e-14)


def test_frames_scalars_asymmetry_and_ownership():
    q = request()
    q['frames'] = [[[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]]]
    q['tensors'][0,0,0,1:4,1:4] = [[3,1e-8,0],[0,6,0],[0,0,9]]
    q['tensors'] = q['tensors'].tolist()  # deeply nested caller ownership
    before = np.array(q['tensors'])
    r = lw.supplied_nonlocal_properties(**q)
    np.testing.assert_array_equal(r.raw_input.array, before)
    np.testing.assert_array_equal(r.raw_global.array[0,0], before[0,0,0,1:,1:])
    assert r.raw_global.array[0,0,0,1] == 1e-8 and r.raw_global.array[0,0,1,0] == 0
    d = np.asarray(psi4.core.isa_multipole_rotation(3,q['frames'][0]))[1:,1:]
    np.testing.assert_allclose(r.raw_local.array[0,0], d.T@before[0,0,0,1:,1:]@d, atol=1e-14)
    np.testing.assert_array_equal(r.atomic_scalars.array[0,0], [6,0,0])
    np.testing.assert_array_equal(r.global_dipoles.array[0,0], [[6,0,0],[0,9,0],[1e-8,0,3]])
    q['labels'][0] = 'changed'; q['frames'][0][0][0] = 999
    q['origins'][0,0] = 999; q['frequencies'][0] = 9; q['tensors'][0][0][0][1][1] = 999
    for field in ('raw_input','raw_global','raw_local','atomic_scalars','global_dipoles','origins','frames'):
        s = getattr(r,field)
        copy = s.array; copy.fill(100)
        assert not np.all(s.array == 100)
    np.testing.assert_array_equal(r.raw_input.array,before)
    assert r.labels == ('S0',) and r.frequencies == (0.,)
    assert any('asymmetric' in w for w in r.warnings)


#: Rank-4 entries a three-site truncating request drops at the rank-3 boundary:
#: nine ordered site pairs times the 25x25 - 16x16 components outside rank 3.
#: The archived water reference reports exactly this count.
THREE_SITE_DISCARDED_RANK4 = 9 * (25 * 25 - 16 * 16)


def synthetic_rank4(retain=False):
    """A three-site rank-4 request with real weight at every rank, no fixture.

    The rank-limit theorems below are statements about the driver, not about any
    particular molecule: they only need a supplied response that is nonvacuous at
    ranks 2, 3 and 4 so the restriction has something to discard. Building one
    analytically keeps them in the committed tree.
    The geometry is water-shaped and the bond graph connected so LW has a real
    flow problem to solve; the tensor itself is deliberately synthetic and must
    never be quoted as a polarizability.
    """
    n, nc = 3, 25
    i = np.arange(nc)
    base = np.cos(i[:, None] + 2.0 * i[None, :]) * (1.0 + i[None, :] % 3)
    tensors = np.zeros((1, n, n, nc, nc))
    for a in range(n):
        for b in range(n):
            tensors[0, a, b] = base * (1.0 + 0.5 * a + 0.25 * b)
    # Supplied responses are reciprocal: T[a,b] == T[b,a].T.
    tensors[0] = 0.5 * (tensors[0] + tensors[0].transpose(1, 0, 3, 2))
    return dict(labels=['O', 'H1', 'H2'],
                origins=[[0., 0., 0.], [0., 1.43, 1.1], [0., -1.43, 1.1]],
                frames=np.array([np.eye(3)] * n), bonds=[[0, 1], [0, 2]],
                frequencies=[0.], input_rank=4, provenance=PROV, tensors=tensors,
                truncation=lw.RETAIN_RANK4 if retain else lw.TRUNCATE_RANK4)


def test_localization_rank_limit_restricts_the_model_without_moving_it():
    """A declared limit yields the rank-3 model restricted, not a re-fit one.

    Localizing under the restriction and localizing at rank3 then reading only
    the low components are the SAME computation, because multipole translation is
    rank-raising: a component pair above the limit writes only above it. So the
    surviving scalars are bitwise equal, and the ones above the limit are zero by
    declaration. `== 0.0` is deliberate; a tolerance here would hide the point.
    """
    full = lw.supplied_nonlocal_properties(residual_policy='reported_input_sum_rule',
                                           **synthetic_rank4())
    reference = np.asarray(full.atomic_scalars.array)
    for limit in (1, 2):
        m = lw.supplied_nonlocal_properties(residual_policy='reported_input_sum_rule',
                                            localization_rank_limit=limit, **synthetic_rank4())
        scalars = np.asarray(m.atomic_scalars.array)
        assert scalars.shape == reference.shape
        assert (scalars[:, :, :limit] == reference[:, :, :limit]).all()
        assert (scalars[:, :, limit:] == 0.0).all()
    # The restriction is nonvacuous: rank2 and3 carry real weight here.
    assert abs(reference[:, :, 1]).max() > 1.0
    assert abs(reference[:, :, 2]).max() > 1.0


def test_rank4_localization_is_a_different_model_and_exactly_consistent():
    """Limit4 localizes the retained rank4 rows; limit3 is its leading restriction.

    These are two MODELS, not two accuracies of one: the limit4 result carries a
    rank4 local tensor the limit3 model does not have at all, and the two may never
    be quoted as agreeing. What they ARE is exactly consistent, and that is the
    theorem stated in lw_localization.h: multipole translation is rank-raising, so
    no rank4 component can write into a rank<=3 one. `== 0.0` is deliberate; a
    tolerance would hide the point.
    """
    r3 = lw.supplied_nonlocal_properties(residual_policy='reported_input_sum_rule',
                                         **synthetic_rank4())
    r4 = lw.supplied_nonlocal_properties(residual_policy='reported_input_sum_rule',
                                         localization_rank_limit=4,
                                         **synthetic_rank4(retain=True))
    assert r3.raw_local.shape == (1,3,15,15)
    assert r4.raw_local.shape == (1,3,24,24)
    a3, a4 = np.asarray(r3.raw_local.array), np.asarray(r4.raw_local.array)
    assert (a4[...,:15,:15] == a3).all()
    assert (np.asarray(r4.atomic_scalars.array)[...,:3] ==
            np.asarray(r3.atomic_scalars.array)).all()
    # Nonvacuous: the retained rank4 rows carry real weight, and the rank4 local
    # scalar exists only in the limit4 model.
    assert np.abs(a4[...,15:,15:]).max() > 1.0
    assert np.asarray(r4.atomic_scalars.array).shape == (1,3,4)
    assert np.abs(np.asarray(r4.atomic_scalars.array)[:,:,3]).min() > 1.0
    # The record says which model this is, on both the metadata and the warnings.
    assert r4.metadata.localization_rank_limit == 4
    assert r4.metadata.output_ranks == (1,2,3,4)
    assert r4.metadata.local_components[-1] == '44s'
    assert 'rank1..4 local' in r4.metadata.coverage
    assert 'DIFFERENT model' in r4.metadata.coverage
    # Retained rank4 discards nothing at the boundary; the truncating model does.
    assert r4.metadata.discarded_rank4_entry_count == 0
    assert r3.metadata.discarded_rank4_entry_count == THREE_SITE_DISCARDED_RANK4
    assert r4.metadata.truncation == lw.RETAIN_RANK4
    # What r3 discarded is the same rank4 weight asserted nonvacuous above, and
    # its magnitude is reported rather than left at the boundary unmeasured.
    assert r4.metadata.localization_truncated_input_maxabs == 0.0
    assert r3.metadata.localization_truncated_input_maxabs > 1.0
    truncated = [w for w in r3.warnings if 'localization declared at rank 3' in w]
    assert len(truncated) == 1
    assert not any('localization declared at rank 4' in w for w in r4.warnings)
    declared = [w for w in r4.warnings if 'localization declared at rank4' in w]
    assert len(declared) == 1
    assert 'must never be quoted as agreeing' in declared[0]


def test_rank4_truncation_is_exact():
    q = request(rank=4)
    q['tensors'][0,0,0,1:4,1:4] = np.eye(3)*2
    q['tensors'][...,16:,:] = 321
    q['tensors'][...,:,16:] = 654
    r = lw.supplied_nonlocal_properties(**q)
    np.testing.assert_array_equal(r.raw_global.array[0,0],q['tensors'][0,0,0,1:16,1:16])
    assert r.metadata.discarded_rank4_entry_count == 369
