# ISA-Pol reference data

Reference values used by `../test_isapol*.py`. They exercise CamCASP 6.0.051 compatibility infrastructure.

| file | contents |
| --- | --- |
| `camcasp_atomprop.dat` | `AtomProp(Z)` for `Z = 0 … 83` — Slater radius, Bondi vdW radius, Grimme vdW radius, Grimme C6, covalent radius. All in atomic units, 17 significant digits. |
| `camcasp_grid_h2o.npz` | The ISA integration grid for water at `n_r = 8`, `n_a = 110`, `k_mu = 3`, `rscale = 1.0` — 3 × 7 × 110 = 2310 points — plus the per-atom offsets and the geometry it was built from. |
| `camcasp_casimir_freq.dat` | The imaginary-frequency Gauss–Legendre quadrature (`omega`, `tm1sq`, `weight`) for every even `n_freq` from 2 to 10, at three values of `omega0`. |
| `camcasp_fit_points.npz` | The PFIT fit-point clouds (CamCASP `RANDOM` lattice, seed 1, `lolim = 2`, `hilim = 4` van der Waals radii): 2000 points each for water and for HCl, and the 500-point water cloud of the `H2O_props` reference case. Each comes with its cube centre, cube half-width and the geometry (`Z`, bohr) it was built from. |
| `camcasp_isa_fit_water.npz` | Frozen ISA-A fits for O/H1/H2 at three active option settings, on identical water grid/density/shape/basis samples: modified metrics, RHS, solved coefficients and integrated populations from source-extracted CamCASP Fortran arithmetic. Read by `../test_isapol_fit.py`. sha256 `83e0aa187e5fea6a5fbdda41e9211057771f38798375884dbdd0fa42fec86a66`. |
| `camcasp_isa_fit_edges.npz` | Source-extracted synthetic fitting checks: signed samples, exact denominator cutoff with nonzero damping, automatic ridge eligibility and nonzero exponent-cap contributions. Not a physical density or basis. sha256 `2a723f13bb0d966312c5715dab3e81865f9a9c6f88dd2e6fc98207deac928f9e`. |
| `camcasp_isa_fit_water.json` | Provenance of the two ISA-fit fixtures: source/generator/data hashes, the actual density/basis definitions and limitations. It is a fit-kernel oracle (matched samples), not converged molecular ISA or Drho-C parity. |

`oracle/griddump` emits the first two, linking directly against CamCASP's
`src/atoms.f90` and `src/gdma/atom_grids.F90`; `oracle/freqdump` the third,
generated from `src/casimir/casimir.f90`; `oracle/latticedump` the fit
points, from `src/random.f90` and `src/lattice.F90`. Regenerating them needs a
CamCASP checkout, which is why the results are committed rather than computed
at test time. The regeneration tooling is not tracked and is not needed by the
retained tests. `camcasp_fit_points.npz` has sha256 `aa450134…86870f1`.

The ISA-fit JSON names the CamCASP (MIT) source files and hashes the fit was
extracted from. Its `regenerate` script is not tracked, so these files cannot be
regenerated from this repository alone.

The grid is deliberately small. The full production grid (`n_r = 80`, `n_a = 590`,
139 830 points) also matches bit for bit in every coordinate, but 4.5 MB of doubles
does not belong in a test fixture. Weights agree to 2 ulp, because the `4π` factor is
associated differently.
