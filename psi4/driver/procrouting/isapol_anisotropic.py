# Psi4: Copyright (c) 2026 The Psi4 Developers.
# SPDX-License-Identifier: LGPL-3.0-only
"""Anisotropic site-site dispersion coefficients from local polarizability tensors.

With tensors ``alpha^A_tt'(iv)`` in the local axes of each site, the dispersion
energy of a site pair (R points from A to B) is

    E = -sum_n R^-n sum_{t,u,J} C_n[t,u,J] S_{tuJ}(Omega_A, Omega_B, R/|R|),

where t = LA kA and u = LB kB label real spherical-tensor components.  The
S functions are Stone's (The Theory of Intermolecular Forces, 2nd ed., secs.
3.3 and 4.3.4): normalized by the (LA LB J;000) 3j symbol for even LA+LB+J and
not for odd.  This is the definition of CamCASP's ``casimir`` program, whose
``.pot`` tables list the same coefficients.  ``C_n[00,00,0]`` is the isotropic
coefficient.  Odd n (C7, C9) exist only for anisotropic sites.

CamCASP evaluates generated closed formulas; here the recoupling factors are
computed from 3j symbols instead.
"""
from dataclasses import dataclass
from functools import lru_cache
from math import comb, factorial, sqrt

import numpy as np


def _components(l):
    return slice(l*l, (l+1)*(l+1))


@lru_cache(maxsize=None)
def _wigner_3j(a, b, c, d, e, f):
    if d+e+f or not abs(a-b) <= c <= a+b or abs(d) > a or abs(e) > b or abs(f) > c:
        return 0.
    k = factorial
    norm = sqrt(k(a+b-c)*k(a-b+c)*k(-a+b+c)/k(a+b+c+1)
                * k(a+d)*k(a-d)*k(b+e)*k(b-e)*k(c+f)*k(c-f))
    total = sum((-1)**t/(k(t)*k(c-b+t+d)*k(c-a+t-e)*k(a+b-c-t)*k(a-t-d)*k(b-t+e))
                for t in range(max(0, b-c-d, a-c+e), min(a+b-c, a-d, b+e)+1))
    return (-1)**(a-b-f)*norm*total


@lru_cache(maxsize=None)
def _to_real(l):
    """Rows: real components 0,1c,1s,...; columns: m = -l..l (Condon-Shortley)."""
    u = np.zeros((2*l+1, 2*l+1), complex)
    u[0, l] = 1.
    for m in range(1, l+1):
        sign = (-1)**m
        u[2*m-1, l+m], u[2*m-1, l-m] = sign*sqrt(.5), sqrt(.5)
        u[2*m, l+m], u[2*m, l-m] = -1j*sign*sqrt(.5), 1j*sqrt(.5)
    return u


@lru_cache(maxsize=None)
def _invariant(l1, l2, j):
    """3j symbols over real components: real for even l1+l2+j, else imaginary."""
    w = np.zeros((2*l1+1, 2*l2+1, 2*j+1))
    for m1 in range(-l1, l1+1):
        for m2 in range(-l2, l2+1):
            if abs(m1+m2) <= j:
                w[l1+m1, l2+m2, j-m1-m2] = _wigner_3j(l1, l2, j, m1, m2, -m1-m2)
    return np.einsum('abc,ia,jb,kc->ijk', w, _to_real(l1), _to_real(l2), _to_real(j))


@lru_cache(maxsize=None)
def _s_tensor(l1, l2, j):
    """V in S(l1 k1, l2 k2, j) = V[k1,k2,k] C_jk(R) for sites in the global axes.

    Stone's definition couples D*(Omega_A) D*(Omega_B) C(R), so real components
    use the conjugate of ``_to_real``.  It matters only for odd l1+l2+j.
    """
    v = 1j**((l1-l2-j) % 4)*_invariant(l1, l2, j).conj()
    if (l1+l2+j) % 2 == 0:
        v = v/_wigner_3j(l1, l2, j, 0, 0, 0)
    assert np.abs(v.imag).max() < 1e-13
    return v.real


@lru_cache(maxsize=None)
def _recoupling(a, ap, b, bp):
    """K[LA,LB,J]: weight of S(LA,LB,J) in the product T(a,b) T(a',b')."""
    k = np.zeros((a+ap+1, b+bp+1, a+ap+b+bp+1))
    l, lp = a+b, ap+bp
    # T(a,b) = binom(a+b,a) S(a,b,a+b) R^-(a+b+1), and C_l C_l' is a sum over C_J.
    pair = comb(l, a)*comb(lp, ap)*np.einsum('abc,ABC->aAbBcC', _s_tensor(a, b, l), _s_tensor(ap, bp, lp))
    for j in range(abs(l-lp), l+lp+1, 2):
        product = np.einsum('aAbBcC,cCj->aAbBj', pair, _invariant(l, lp, j).real)*(2*j+1)*_wigner_3j(l, lp, j, 0, 0, 0)
        for la in range(abs(a-ap), a+ap+1):
            left = np.einsum('aAbBj,aAk->kbBj', product, _coupling(a, ap, la))*(2*la+1)
            for lb in range(max(abs(b-bp), abs(la-j)), min(b+bp, la+j)+1):
                tensor = np.einsum('kbBj,bBq->kqj', left, _coupling(b, bp, lb))*(2*lb+1)
                v = _s_tensor(la, lb, j)
                k[la, lb, j] = np.vdot(v, tensor)/np.vdot(v, v)
    return k


@lru_cache(maxsize=None)
def _coupling(l1, l2, j):
    """Real orthogonal coupling l1 x l2 -> j; its overall sign cancels in K."""
    w = _invariant(l1, l2, j)
    return w.real if (l1+l2+j) % 2 == 0 else w.imag


@dataclass(frozen=True)
class AnisotropicDispersion:
    """``coefficients[n][a,b,t,u,J]`` in Eh bohr^n; t, u are zero-based component indices.

    ``missing[n]`` lists the rank quadruples (lA,lA',lB,lB') of order n that need
    ranks above the sites' limit; the order is complete when it is empty.  Only
    quadruples with lA = lA' and lB = lB' contribute to the isotropic element.
    """
    coefficients: dict
    missing: dict

    @property
    def orders(self):
        return tuple(self.coefficients)

    def energies(self, frames_a, origins_a, frames_b, origins_b):
        """Undamped energy of every site pair for each order: {n: [a,b]} in Eh.

        Frames are local-to-global rotations (columns are the local axes).
        """
        top = max(c.shape[-1] for c in self.coefficients.values())-1
        rank = int(sqrt(next(iter(self.coefficients.values())).shape[2]))-1
        rot_a, rot_b = (np.stack([harmonic_rotation(rank, f) for f in fs]) for fs in (frames_a, frames_b))
        out = {n: np.zeros((len(frames_a), len(frames_b))) for n in self.coefficients}
        for a, ra in enumerate(np.asarray(origins_a, float)):
            for b, rb in enumerate(np.asarray(origins_b, float)):
                r = np.linalg.norm(rb-ra)
                c = harmonics(top, (rb-ra)/r)
                s = np.zeros(((rank+1)**2, (rank+1)**2, top+1))
                for la in range(rank+1):
                    for lb in range(rank+1):
                        for j in range(abs(la-lb), min(la+lb, top)+1):
                            s[_components(la), _components(lb), j] = _s_tensor(la, lb, j) @ c[_components(j)]
                s = np.einsum('gt,hu,ghj->tuj', rot_a[a], rot_b[b], s, optimize=True)
                for n, values in self.coefficients.items():
                    out[n][a, b] = -np.vdot(values[a, b], s[..., :values.shape[-1]])/r**n
        return out


def harmonics(rank, xyz):
    """Real Racah-normalized harmonics C_lk of a vector's direction, l = 0..rank."""
    x, y, z = np.asarray(xyz, float)/np.linalg.norm(xyz)
    rho, phi = np.hypot(x, y), np.arctan2(y, x)
    p = np.zeros((rank+1, rank+1))  # associated Legendre, no Condon-Shortley phase
    p[0, 0] = 1.
    for m in range(1, rank+1):
        p[m, m] = (2*m-1)*rho*p[m-1, m-1]
    for m in range(rank):
        p[m+1, m] = (2*m+1)*z*p[m, m]
        for l in range(m+2, rank+1):
            p[l, m] = ((2*l-1)*z*p[l-1, m]-(l+m-1)*p[l-2, m])/(l-m)
    out = np.empty((rank+1)**2)
    for l in range(rank+1):
        out[l*l] = p[l, 0]
        for m in range(1, l+1):
            scale = sqrt(2*factorial(l-m)/factorial(l+m))*p[l, m]
            out[l*l+2*m-1], out[l*l+2*m] = scale*np.cos(m*phi), scale*np.sin(m*phi)
    return out


def harmonic_rotation(rank, frame):
    """Block-diagonal D with C(frame @ x) = D @ C(x); columns are local components."""
    frame = np.asarray(frame, float)
    if frame.shape != (3, 3) or np.abs(frame.T @ frame-np.eye(3)).max() > 1e-10 or np.linalg.det(frame) < 0:
        raise ValueError('a proper orthogonal local frame is required')
    out = np.zeros(((rank+1)**2,)*2)
    out[0, 0] = 1.
    if rank:
        order = [2, 0, 1]  # components 10, 11c, 11s are z, x, y
        out[1:4, 1:4] = frame[np.ix_(order, order)]
    for l in range(2, rank+1):  # build rank l from (l-1) x 1
        w = _coupling(l-1, 1, l)
        prev, one = out[_components(l-1), _components(l-1)], out[1:4, 1:4]
        out[_components(l), _components(l)] = (2*l+1)*np.einsum('abc,aA,bB,ABC->cC', w, prev, one, w, optimize=True)
    return out


def anisotropic_dispersion(tensors_a, cp_weights, tensors_b=None, *, max_order=10):
    """Coefficients C6..C(max_order) between every site of A and of B (default: A).

    ``tensors``: array [node, site, t, t'] with components 00,10,11c,11s,20,...
    through one common rank, as ``BoundedProperties.refined_tensors``.
    ``cp_weights`` includes the Jacobian and 1/(2 pi), as in ``Quadrature``.
    """
    weights = np.asarray(cp_weights, float).ravel()
    alphas = [np.asarray(t, float) for t in (tensors_a, tensors_a if tensors_b is None else tensors_b)]
    ranks = []
    for t in alphas:
        rank = int(round(sqrt(t.shape[-1])))-1 if t.ndim == 4 else 0
        if rank < 1 or t.shape[2:] != ((rank+1)**2,)*2 or len(t) != len(weights) or not np.isfinite(t).all():
            raise ValueError('tensors must be finite [node, site, t, t] arrays of rank >= 1, one node per weight')
        ranks.append(rank)
    if type(max_order) is not int or not 6 <= max_order <= 12:
        raise ValueError('max_order must be an integer from 6 to 12')
    coupled = []
    for t, rank in zip(alphas, ranks):
        coupled.append({(l, lp): {j: np.einsum('fsab,abk->fsk', t[:, :, _components(l), _components(lp)],
                                               _coupling(l, lp, j), optimize=True)
                                  for j in range(abs(l-lp), l+lp+1)}
                        for l in range(1, rank+1) for lp in range(1, rank+1)})
    shape = (alphas[0].shape[1], alphas[1].shape[1], (2*ranks[0]+1)**2, (2*ranks[1]+1)**2)
    size = max(shape[2:])
    out = {n: np.zeros(shape[:2]+(size, size, n-1)) for n in range(6, max_order+1)}
    missing = {n: [] for n in out}
    for n in out:
        total = n-2
        for a in range(1, total-2):
            for ap in range(1, total-a-1):
                for b in range(1, total-a-ap):
                    bp = total-a-ap-b
                    if max(a, ap) > ranks[0] or max(b, bp) > ranks[1]:
                        missing[n].append((a, ap, b, bp))
                        continue
                    k = _recoupling(a, ap, b, bp)
                    for la, ta in coupled[0][a, ap].items():
                        for lb, tb in coupled[1][b, bp].items():
                            integral = np.einsum('f,fat,fbu->abtu', weights, ta, tb, optimize=True)
                            out[n][:, :, _components(la), _components(lb), :] += \
                                integral[..., None]*k[la, lb]
    return AnisotropicDispersion(out, {n: tuple(v) for n, v in missing.items()})
