.. #
.. # @BEGIN LICENSE
.. #
.. # Psi4: an open-source quantum chemistry software package
.. #
.. # Copyright (c) 2007-2026 The Psi4 Developers.
.. #
.. # The copyrights for code used from other parties are included in
.. # the corresponding files.
.. #
.. # This file is part of Psi4.
.. #
.. # Psi4 is free software; you can redistribute it and/or modify
.. # it under the terms of the GNU Lesser General Public License as published by
.. # the Free Software Foundation, version 3.
.. #
.. # Psi4 is distributed in the hope that it will be useful,
.. # but WITHOUT ANY WARRANTY; without even the implied warranty of
.. # MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
.. # GNU Lesser General Public License for more details.
.. #
.. # You should have received a copy of the GNU Lesser General Public License along
.. # with Psi4; if not, write to the Free Software Foundation, Inc.,
.. # 51 Franklin Street, Fifth Floor, Boston, MA 02110-1301 USA.
.. #
.. # @END LICENSE
.. #


.. include:: autodoc_abbr_options_c.rst

.. index::
   single: ISA-Pol
   single: polarizability; distributed
   single: dispersion; distributed coefficients
   pair: ISA-Pol; theory

.. _`sec:isapol`:

Distributed Polarizabilities and Dispersion Coefficients |w---w| ISA-Pol
========================================================================

|PSIfour| can form the frequency-dependent distributed polarizability of each
atomic site of an already converged closed-shell PBE0 wavefunction, localize
it with the Lillestolen |w--w| Wheatley (LW) procedure, refine the local site tensors
against the molecular point-to-point response (PFIT), and contract pairs of
refined site polarizabilities over a Casimir |w--w| Polder quadrature into
site |w--w| site dispersion coefficients.  The arrangement follows the ISA-Pol
protocol of CamCASP 6.0, but this is a native implementation: it reads no
reference file, runs no external program, and never runs an SCF, a response
iteration or an asymptotic correction of its own inside a property request.

By default the distributed response uses CamCASP's ``DistPolAlgorithm = DF``
rule: each auxiliary fitting function is charged wholly to its own centre.
No stockholder partition is inferred. An ISA-A partition runs only
when it is requested explicitly with a complete recipe, and an MBIS partition
only when it is requested explicitly with its integration grid (see
`Distribution and response choices`_).

.. warning:: Every setting below **names a model, not a tolerance.**  The
   auxiliary basis, the response grid, the kernel smoothing, the localization
   and refinement ranks, the refinement lattice and its weight coefficient are
   all model declarations: two values are two different models, and numbers
   recorded under any two of them may not be quoted as agreeing with one
   another, averaged together, or treated as a converged and an unconverged
   version of the same quantity.  If a number matters, record the full
   declaration alongside it.


Requesting a computation
^^^^^^^^^^^^^^^^^^^^^^^^

The two refined tasks are passed to :py:func:`~psi4.driver.oeprop` together
with an explicit backend and a molecule preset.  Both run the same full chain;
any other ``ATOMIC_*`` request, or one without ``atomic_backend='BOUNDED_DF'``,
is refused.

.. _`table:isapol_tasks`:

.. table:: Atomic property tasks

   +-----------------------------------+--------------------------------------------------------------------------------+
   | Keyword                           | What it produces                                                               |
   +===================================+================================================================================+
   | ATOMIC_REFINED_POLARIZABILITIES   | PFIT-refined local site polarizabilities at every Casimir |w--w| Polder node.  |
   +-----------------------------------+--------------------------------------------------------------------------------+
   | ATOMIC_REFINED_DISPERSION         | The refined isotropic site-pair :math:`C_n` contracted from them.              |
   +-----------------------------------+--------------------------------------------------------------------------------+

A minimal |PSIfour| input.  The default 500 MiB of memory is not enough::

    memory 1 GB

    molecule water {
    0 1
    O 0.0 0.0 0.0
    H -1.45365196 0.0 -1.12168732
    H  1.45365196 0.0 -1.12168732
    units bohr
    symmetry c1
    no_com
    no_reorient
    }

    set {
      basis            aug-cc-pvtz
      reference        rks
      e_convergence    1e-10
      d_convergence    1e-10
    }

    e, wfn = energy('pbe0', return_wfn=True)
    oeprop(wfn, 'ATOMIC_REFINED_POLARIZABILITIES', 'ATOMIC_REFINED_DISPERSION',
           atomic_backend='BOUNDED_DF', preset='water')   # or 'benzene'

The incoming wavefunction must come from a fresh successful restricted,
closed-shell, :math:`C_1` PBE0 SCF; a symmetrized or open-shell wavefunction,
or one whose successful-SCF seal is absent or stale, is refused rather than
silently accepted.

The presets require O,H,H atom order for water, and cyclic C1..C6 followed by
their H1..H6 partners for benzene.  Coordinates come from the live
wavefunction, and the local axes follow the molecule, so any orientation works.
The lattice and grids do not rotate with it: rotating water changes the total C6
by 0.1% and C8 by 0.2%.  A preset declares only molecule topology: bond frames, bonds and
COPY-equivalent site types.  These constraints are not inferred from arbitrary
distorted geometries; use explicit ``sites`` and ``bonds`` keyword arguments to
change them.


Retrieving the results
^^^^^^^^^^^^^^^^^^^^^^

:py:func:`~psi4.driver.oeprop` itself returns ``None``, as it does for every
other property.  The owned ``BoundedProperties`` record is taken from the
wavefunction afterwards:

.. autofunction:: psi4.atomic_property_result(wfn)
   :noindex:

::

    r = psi4.atomic_property_result(wfn)
    r.frequencies          # Casimir-Polder nodes actually used
    r.local_tensors        # unrefined LW local tensors, per node and site
    r.refined_tensors      # PFIT-refined local tensors, per node and site
    r.dispersion.pairs     # individually labelled refined site-pair C_n
    r.diagnostics          # per-node response/localization/PFIT diagnostics
    r.resources            # the cumulative resource ledger

Anisotropic coefficients come from the same refined tensors, without another
response calculation::

    d = r.anisotropic_dispersion()        # or r.anisotropic_dispersion(other_molecule)
    d.coefficients[7][a, b, t, u, J]      # C7 of sites a, b; t, u = 00,10,11c,11s,20,...
    d.missing[8]                          # rank quadruples absent at this site rank
    d.energies(frames_a, origins_a, frames_b, origins_b)  # undamped, {n: [a, b]}

They multiply Stone's S functions in the local axes of the two sites, the
definition of CamCASP's ``casimir`` program.  With rank-2 sites C6 and C7 are
complete, and the isotropic part of C8 is.  The rest of C8 and all higher orders
lack the terms that need rank 3 or 4.

Refined and unrefined tensors remain distinct under ``refined_tensors`` and
``local_tensors``.  The narrative written to the output file is controlled by
|globals__atomic_property_print| |w---w| 0 silent, 1 each stage with its
parameters and the final tables, 2 iteration tables and per-stage diagnostics,
3 per-frequency detail.  It is reporting only and changes no number.

Requesting ``ATOMIC_REFINED_DISPERSION`` also publishes the refined-dispersion
QCVariables on the wavefunction (:psivar:`ATOMIC REFINED DISPERSION Cn A B`,
:psivar:`ATOMIC REFINED DISPERSION Cn TOTAL`,
:psivar:`ATOM A Cn REFINED DISPERSION COEFFICIENT` and the quadrature and
anchor-shift records of :psivar:`ATOMIC REFINED DISPERSION MAX ORDER`). An order whose rank pairs are not all present at
the declared site ranks carries the suffix ``INCOMPLETE``; for example rank-1
sites give a complete C6 and an ``INCOMPLETE`` C8.  C12 needs rank 4 sites, so it
is always ``INCOMPLETE`` here.  ``ATOMIC_REFINED_POLARIZABILITIES`` alone
publishes none and prints no table: read ``r.refined_tensors``.

Every ``ATOMIC_*`` request first forgets the previous result: the attached
record and every report-owned ``ATOMIC REFINED DISPERSION ...``,
``ATOM <label> C<n> REFINED DISPERSION COEFFICIENT ...`` and ``ISAPOL LW ...``
name are removed
before anything is validated, and again if the request raises an
``Exception`` at any point, including after the coefficients were published
(for example while the final resource totals are reported, or part-way
through publication, which is not transactional). A refused or failed request
therefore leaves neither a stale record nor stale coefficients, and
``psi4.atomic_property_result`` raises. This cleanup is not a rollback: if it
itself fails, its error propagates (chained to the original) and owned names
may remain, and an interrupt (``KeyboardInterrupt``, ``SystemExit``) is not
caught, so names published before it remain. Every other variable, including
the unrefined ``ATOMIC DISPERSION`` names, other ``ATOM`` names and global
variables, is left alone. A stage that fails is closed in the output as
``Stage FAILED: <stage> (<s>): <error>`` and the error is re-raised. A
property request without any ``ATOMIC_*`` name and without ``atomic_backend``
is ordinary :py:func:`~psi4.driver.oeprop` and touches none of this.


Preset settings
^^^^^^^^^^^^^^^

Every numerical setting is shared by both presets and is the CamCASP default:

* Cartesian ``aug-cc-pVTZ-RI`` AUX and rank-4 distributed response.
* A 100/200 radial/spherical response grid, rounded up to a Lebedev order as
  CamCASP does.
* ALDA FD smoothing with rho-epsilon 1e-8, F-max 1000, FD-delta 0.01 and
  FD-alpha 1.0, and a 1e-8 kernel-integral cutoff.
* A constrained transition-density fit with charge penalty 1000; the LW anchor
  legs additionally use off-centre metric damping 0.0005.
* A random 2000-point fit lattice between 2 and 4 vdW radii, with seed 1.
* The ``localize.py`` refinement defaults: weight type 3, coefficient 1e-3,
  cutoff 1e-4 and rank limit 2 for every site, hydrogen included.
* Fit variables derived from that cutoff on the first site of each type at the
  static node and reused at every frequency.  This matches how CamCASP
  ``process`` writes a missing ``.pdef`` on the first call.
* 10-plus-static Gauss |w--w| Legendre Casimir nodes at beta 0.5, and
  ``max_order`` 10.

The SCF correction defaults to ``AUTO``.  As CamCASP attaches GRAC only for a
positive IP+HOMO shift, ``AUTO`` selects ``FIXED_GRAC`` at the shift attached to
the wavefunction's functional, and ``NONE`` otherwise; it never computes a
shift.  The declared 17/16-variable, weight 4/1e-5, L2/H1 models used for
reference parity are not defaults.  Request them with ``weight_type``,
``weight_coefficient``, ``hydrogen_rank_limit`` and ``declared_variables``.

Override precedence is explicit keyword arguments, then explicitly changed Psi4
options, then preset values.  Options left at their defaults never overwrite a
preset.  For example, ``psi4.set_options({'atomic_refinement_points': 600})``
changes the point count, while ``npoints=500`` on the call takes precedence.
The supported option mapping is ``isapol_bounded_oeprop.OPTION_MAP``; the
keywords are listed below.

Additional keyword arguments accept ``auxiliary_recipe``, ``response_grid``,
``quadrature``, ``lattice_options``, ``smoothing``, ``shell_cutoff``,
``sites``, ``bonds``, ``declared_variables``, ``max_refinement_parameters``,
``distribution``,
``distributed_moments``, ``partition_recipe``, ``partition_grid``,
``response``, ``resources``,
``max_order``, ``scratch_directory`` and ``log``.  Object
arguments replace the corresponding generated object; scalar generation options
then have no effect on that object.  Unknown keyword arguments are rejected.


SCF asymptotic correction
^^^^^^^^^^^^^^^^^^^^^^^^^

Distributed response at long range is sensitive to the asymptotic behavior of
the exchange-correlation potential, so the request declares what correction the
incoming orbitals already carry.  |globals__atomic_scf_asymptotic_correction|
is an *acceptance* policy, never a producer: no value of it runs an SCF or adds
a response kernel.

``NONE``
   Admits unmodified canonical orbitals, and refuses any GRAC state.

``FIXED_GRAC``
   Admits orbitals that were converged with |PSIfour|'s own gradient-regulated
   asymptotic correction at the shift declared in
   |globals__atomic_scf_expected_grac_shift| (or, under ``AUTO``, the shift
   attached to the SCF functional).

``AUTO``
   The default, described under `Preset settings`_.


Distribution and response choices
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``distribution='df_centre_analytic'`` (the default) builds the analytic
DF-centre moments of the response AUX. Its site values are not comparable with an
ISA partition's: for water, O--O C6 is about 18 here and 25 with ISA. ``distribution='supplied'`` takes a
caller ``isapol_distribution.DistributedMoments`` as ``distributed_moments``:
site-major real Racah rows ``00,10,11c,11s,...`` (dipoles z,x,y), bohr
origins, global axes, uniform rank 4 and the exact ordered response-AUX recipe
identity. Dimensions, finite values, site/basis identity and any density-state
fingerprint are checked; the common contraction is
``anchor_fit.coefficients @ Q.T``. The PFIT point targets come from the fitted
response coefficients and do not depend on Q.

``distribution='isa'`` runs a fresh native ISA-A partition of the live
wavefunction's density. It requires a complete
``isapol_native_partition.PartitionRecipe`` as ``partition_recipe`` and a full
molecular quadrature as ``partition_grid`` (finite float64 rows
``x,y,z,weight`` in atomic units). There is no preset or default recipe and no
fallback to another distribution. The recipe declares the density-fit AUX,
the per-site AtomAux and shape bases, the Fit-3 exponential tail cutoffs, the
iteration grid and every controller setting. ``partition_grid`` separately
declares the quadrature on which the frozen final shapes integrate Q against
the **response** AUX, which may differ from the recipe's density-fit AUX. A
recipe whose sites, origins or AUX centres do not match the live wavefunction,
or an invalid grid, is refused before any scratch or response work. If the
ISA-A iteration does not converge, the request fails before the response. The
partition provenance and its diagnostics (iterations, final tails, Drho
metric condition, grid charge error, Q charge-row error, recipe and grid
hashes) appear in ``r.provenance['partition']``. The ISA numeric/work plan
is conservative, not an RSS or CPU cap.

``distribution='mbis'`` runs a fresh native MBIS attempt (``MBIS_CHARGES``,
under the |globals__mbis_radial_points|, |globals__mbis_spherical_points|,
|globals__mbis_pruning_scheme|, |globals__mbis_maxiter| and
|globals__mbis_d_convergence| options) on the live wavefunction and needs only
``partition_grid``, with the same meaning as for ISA. It takes no
``partition_recipe`` or ``distributed_moments`` and never runs ISA. It does not
use ``MBIS_VOLUME_RATIOS``, whose free-atom SCFs could fail before the native
attempt. Q is built only from that attempt's complete converged shell model
(:psivar:`MBIS CONVERGED`); every shell enters each proatom
:math:`\rho_A^0(r)=\sum_s N_{As} e^{-r/\sigma_{As}}/(8\pi\sigma_{As}^3)`, and
the stockholder weights :math:`\rho_A^0/\sum_B \rho_B^0` are formed in the log
domain. No point is excluded, nothing is clipped and no neutrality projection
is applied; a weight more than about :math:`10^{-308}` below the dominant
proatom underflows to zero and is counted, and far from the molecule the site
with the most diffuse shell takes the whole weight. Settings that cannot
converge (fewer than two ``MBIS_MAXITER``, a nonpositive or nonfinite
threshold) or that leave the MBIS grid size unbounded (function pruning with a
negative ``DFT_PRUNING_ALPHA``) are refused before any native or response work. Native MBIS refuses ghost
sites and ECPs; spin-polarized wavefunctions fail the canonical PBE0 check. If
native MBIS fails, the request fails before the response. The attempt also
updates the wavefunction's ordinary MBIS variables. The diagnostics in
``r.provenance['partition']`` record the shell model, iterations, residual,
grid electrons, the native MBIS and inherited ``DFT_*`` grid options, the
underflow counts and the Q grid hash. The MBIS numeric/work plan is
conservative, not an RSS or CPU cap.

MBIS and ISA are different density models, so their site properties differ;
neither is a reference for the other. The MBIS result is checked only for
self-consistency with the native model, not against CamCASP or another MBIS
program.

No distribution changes a response or LW gate, and no other distribution is
accepted. The charge-flow sum-rule defect that Q's quadrature leaves in the LW
input is warned about and recorded, not gated: see
:psivar:`ISAPOL LW INPUT SUM RULE DEFECT`. Residuals that LW itself controls are
still held to 1e-6.

``isapol_recipes`` builds two complete ISA recipes from native |PSIfour| basis data:
``native_water_recipe`` (a regression model) and ``native_monomer_recipe`` for
closed-shell singlets of 1 to 24 atoms, neutral or charged, made of H, Li, C, N,
O, F, Na, S, Cl and Br. The latter needs an explicit profile.
``s66-chno-isa-a-v1`` stops where CamCASP does. ``s66-chno-isa-a-v2`` solves the
same equations to their fixed point, so its result does not depend on the
iteration path; use it unless you are reproducing CamCASP's default stop. Quote
the profile with any number.

.. note:: Convergence of the site properties with respect to the Q grid is not
   established: with the Fit-3 tails, water site C6 moves by up to
   :math:`2.5 \times 10^{-4}` relative between the tested Q grids. The partition
   provenance records ``status='experimental'`` and
   ``property_grid_convergence='not_established'``.

``response='reference_h2h1'`` (the default) solves the original
:math:`H_2 H_1 + \omega^2 I` equation at every node.

.. warning:: LW localization is not rotationally covariant. Rotating the whole
   molecule can change the local tensors and the rank 2 and higher scalars that
   feed C8 and C10. No canonical orientation is imposed;
   record the geometry with every number.

Explicit bounded workflow
^^^^^^^^^^^^^^^^^^^^^^^^^

The presets are a shortcut to the Python entry point
``psi4.driver.procrouting.isapol_bounded.bounded_properties``, which connects
native response, LW localization, complete-cloud streamed PFIT and refined
isotropic dispersion.  Its scientific scope is restricted C1 canonical
PBE0 with either ``NONE`` or ``FIXED_GRAC`` correction, plain Coulomb-DF
two-electron operators, and a Slater/PW92 ALDA kernel evaluated on the plain
fitted density.  The kernel and point targets use the eta-zero constrained fit;
localization anchors use the separately declared ``anchor_metric_damping``.
No symmetric-part replacement, charge repair or rank reduction is used to
pass a gate.

The caller supplies a live successful SCF wavefunction, an explicit
``BasisRecipe`` for AUX, ``RefinementSite`` objects (including local frames and
COPY types), bonds, the full response grid, a ``Quadrature``, a
``KernelSmoothing`` declaration, fit-point options and fit parameters.
Geometry and AUX/site centres must agree exactly, in bohr and in atom order.
The driver does not read CamCASP outputs, run an external executable, derive a
GRAC shift, or manufacture convergence evidence.

Stage reporting is enabled by default in the Psi4 output file.  Pass a
``psi4.driver.procrouting.isapol_logging.StageLog`` as ``log`` to customize the
writer or verbosity (``StageLog(0)`` suppresses the stage narrative; resource
admission messages remain in the native output).  Reports include stage
timings, input dimensions, stability checks, per-frequency
response/localization residuals, PFIT status and final resource totals.

For an already converged ``wfn`` and those explicit declarations:

.. code-block:: python

   from psi4 import core
   from psi4.driver.procrouting.isapol_bounded import (
       bounded_properties, BoundedResources,
   )
   from psi4.driver.procrouting.isapol_native import Quadrature
   from psi4.driver.procrouting.isapol_native_propagator import KernelSmoothing

   lattice = core.FitPointsOptions()
   lattice.npoints, lattice.seed = 2000, 1
   lattice.lolim, lattice.hilim = 2.0, 4.0  # multiples of vdW radii
   result = bounded_properties(
       wfn, auxiliary_recipe,
       caller_converged=True, distribution="df_centre_analytic",
       sites=sites, bonds=bonds,
       quadrature=Quadrature.from_casimir(core.CasimirGrid(10, 0.5)),
       response_grid=response_grid,  # float64 (npoint,4): x,y,z,weight
       smoothing=KernelSmoothing(1e-8, 400.0, 0.1, 0.1, "FD"),
       shell_cutoff=1e-8, charge_penalty=1000.0,
       anchor_metric_damping=0.0005,
       lattice_options=lattice, localization_rank_limit=2,
       weight_type=4, weight_coefficient=1e-5, cutoff=1e-4,
       declared_variables=declared_variables,
       resources=BoundedResources(
           max_bytes=int(core.get_memory()),
           max_work=6_000_000_000_000,
           max_io_bytes=64 * 1024**3,
       ),
       scf_correction="FIXED_GRAC", expected_grac_shift=declared_shift,
       max_order=10,
   )
   refined = result.refined_tensors  # node, site; local-axis tensors
   pairs = result.dispersion.pairs  # individually labelled C_n coefficients

``bounded_properties`` writes nothing to the wavefunction unless
``publish_qcvariables=True``, which the oeprop route sets for
``ATOMIC_REFINED_DISPERSION``. Called directly it keeps the
publication semantics: names describe the latest successful publication; a
call refused, or failing, before publication leaves the previous publication
unchanged; publication itself is not transactional, so a failure while
variables are being set can leave a partial set, and a failure after it leaves
that call's publication. When publishing, labels that are ``TOTAL`` or
``INCOMPLETE`` in any case, contain whitespace or collide when upper-cased are
refused during ``Bounded input validation`` (closed as ``Stage FAILED``),
before any response work or variable is written; without publication the
model keeps its labels. Only the oeprop route clears the names on failure.

The numerical settings above are a declaration, not transferable defaults or a
claim of agreement for an arbitrary molecule. In particular, different kernel
smoothing settings define different calculations. If variables are declared
explicitly, use the same complete variable inventory at every node. As in
CamCASP's frequency sweep, the cutoff test on the first (static) node decides
which variables carry anchor penalties, and every later node penalizes exactly
that selection with its own anchor and the same weight formula, even where a
later anchor is within the cutoff. Declared variables the static cutoff did not
select (e.g. extras a ``.pdef`` lists without a ``Penalties`` line) are free
parameters at every node. This holds for both the cutoff-derived and the
declared bounded route. Refined and unrefined tensors remain distinct under
``refined_tensors`` and ``local_tensors``.

A component that first passes the cutoff at a later node is not fitted, also as in
CamCASP.

The bounded route permits at most 2000 fit points, 64 sites and, by default, 64
fit variables, or 72 for the presets (the variable set is fixed at the first node and admitted
there, before any point targets or later frequencies), refinement and
localization ranks 1 to 3 (refinement at most the localization rank), and
``max_order`` 6, 8, 10 or 12, subject to its stricter numerical/work admission
checks. It
includes every packed point pair and both solver passes. Its private
disk-staged operands are created in a fresh temporary directory, checked for
shape and type when read, and removed on success or failure. ``scratch_directory``
selects the parent directory, by default Psi4's scratch; it is never an existing checkpoint to resume.
Only small local/refined results and diagnostics are retained in the result.

The 64-variable limit is the default refinement admission policy. It is not a
solver, model or resource limit. ``bounded_properties`` takes an explicit
``max_parameters`` (the oeprop route passes ``max_refinement_parameters``),
an exact integer from 1 to 72 (1024 with ``refinement_capacity="molecular"``, which
also needs the ``large`` or ``extended`` resource tier). 72 is two rank-2 site types of 36 variables
each, as in benzene. The selected limit replaces 64 in both admission checks:
for an explicit ``declared_variables`` list it is checked during ``Bounded input
validation``, and for the cutoff-derived variable set it is checked at the
first node, before any point targets. The admission log reports the limit in
use. Any other value, including ``bool``, ``float``, strings and NumPy integers,
is refused before any response work. Omitting it keeps 64, the same refusal
messages and the same output, except in the ``water`` and ``benzene`` presets, which use 72.

The allowance changes admission only. The cutoff, labels, anchors, penalties,
fit and the reported coefficients are those the same declarations would give
under any limit that admits them.

It is finite and capped, not unlimited, because the complete-cloud design
has its own fixed replay-work bound, and the planned cost grows with the
variable count. That bound depends on the actual design dimensions: the
number of fit points, and the field channels the variables actually use. It is
not a fixed variable count. For example, 72 variables over 96 used channels
at 2000 points plan about 6.0e10 of the 6.4e10 replay work.

The allowance is independent of ``BoundedResources``. It neither raises nor
relaxes any numeric, work or I/O ceiling. The ``capacity="large"`` tier, below,
changes resource admission only.

``BoundedResources`` is an explicit cumulative opt-in ceiling on planned
numerical storage (caller-sized; the oeprop presets use the Psi4 memory
setting), arithmetic work (at most 6 trillion units in the default tier) and
checkpoint I/O (at most 64 GiB). Array lifetimes, retained output allowances and LW
workspace reservations are charged together; work and I/O are not reset per
frequency or block. These are not process-RSS or elapsed-time guarantees:
caller-owned wavefunction/basis metadata and implementation-specific
BLAS/Libint workspaces are outside the explicit numerical plan. The same Psi4 memory
setting also sizes SCF. Insufficient resources, changed checkpoints,
unstable/nonreciprocal operators, response residuals, localization residuals
above 1e-6 and unsolved fits all raise instead of returning an accepted result.
Each budget is checked before the stage allocates; a budget one byte or one
work unit short of a stage's plan is refused. The refined dispersion arrays
themselves are small and are not charged.

Larger molecules can exceed the default work ceiling. The presets use the large
tier, which benzene needs. ``capacity="large"`` is
an explicit opt-in tier with a finite 100-trillion-unit work ceiling; the
checkpoint I/O ceiling stays 64 GiB, and omitting ``capacity`` keeps the
default ``"standard"`` tier, its ceilings and its printed form unchanged. Under
the large tier ``max_bytes`` may not exceed the Psi4 memory setting, so set the
memory first and pass the matching budget explicitly; a larger value is refused
during ``Bounded input validation``, before any state, ledger, scratch or
native work. For example, at 24 GiB:

.. code-block:: python

   from psi4.driver.procrouting.isapol_bounded import BoundedResources

   psi4.set_memory("24 GiB")
   # ... converged SCF ...
   psi4.oeprop(wfn, "ATOMIC_REFINED_DISPERSION", atomic_backend="BOUNDED_DF",
               preset="explicit", sites=sites, bonds=bonds,
               resources=BoundedResources(
                   max_bytes=int(core.get_memory()),
                   max_work=64_000_000_000_000,
                   max_io_bytes=64 * 1024**3,
                   capacity="large",
               ))

``capacity="extended"`` raises the ceilings to 1000 trillion units and 256 GiB of
I/O, for monomers beyond about 500 orbital functions. The tier
changes only these admission ceilings, not the calculation or its
accuracy. Its budgets remain accounting of planned buffers and nominal work,
not RSS, thread or wall-time caps; bound those externally. Admission is still
per stage: each stage refuses before its own work, but there is no
whole-calculation preflight, so a work budget that admits the early stages but
not the complete chain is refused only when a later stage is reached, after the
earlier stages have run. Size ``max_work`` for the complete chain.

The result records state/AUX/grid/lattice identities, correction and model
declarations, per-node response/localization diagnostics, the resource ledger
and the refined dispersion model. Completion alone does not certify reference
agreement; comparisons must match the full declarations and test each required
atomic/pair quantity independently.


Requests through QCSchema
^^^^^^^^^^^^^^^^^^^^^^^^^

A ``properties`` QCSchema input can ask for the same calculation, so a large set
of monomers can run through QCEngine or QCArchive. Put a ``native_monomer``
request in ``function_kwargs`` ::

   {"driver": "properties",
    "model": {"method": "pbe0", "basis": "aug-cc-pvtz"},
    "keywords": {
      "reference": "rhf", "puream": true, "scf_type": "df", "guess": "sad",
      "e_convergence": 1e-10, "d_convergence": 1e-10,
      "function_kwargs": {"properties": ["dipole"], "native_monomer": {
        "schema": "native-monomer-request/2",
        "point_group": "c1",
        "declaration": {
          "schema": "native-monomer-declaration/1",
          "profile": "s66-chno-isa-a-v2",
          "frames": ["one 3x3 local-to-global rotation per atom"],
          "bonds": [[0, 1], [0, 2]]},
        "resources": {"max_bytes": 24000000000, "max_work": 64000000000000,
                      "max_io_bytes": 68719476736, "capacity": "large"},
        "max_replay_work": 1000000000000,
        "implementation_sha256": {"core": "...", "isapol_python": "..."}}}}}

The molecule must be one that ``native_monomer_recipe`` accepts, with ``fix_com`` and
``fix_orientation`` set. ``isapol_geometry.resolve_local_frames`` builds
frames from axes declared between atoms, and ``isapol_schema.implementation_identity()["sha256"]``
gives the two hashes, which pin the installed code that may answer the request.
Anything malformed is refused before the SCF. The site tensors and
:math:`C_6`, :math:`C_8` and :math:`C_{10}` return in
``extras["psi4:native_monomer"]``. :math:`C_{10}` holds only the (2,2) rank pair
and is therefore incomplete.

The refinement fits only the static polarizability components larger than
|globals__atomic_refinement_cutoff|, which may be given among the ``keywords``
(default 1e-4); the result records the value as ``refinement_cutoff`` and the
number of fitted components as ``independent_parameters``.


Keywords
^^^^^^^^

All of the feature's keywords begin with ``ATOMIC_`` and live in the global
keyword group; their descriptions, types and defaults are in the options
appendix, :ref:`apdx:options_c_module`.  The bounded route reads each one only
when it has been explicitly set.  The groups are:

* **Auxiliary basis and response grid** |w---w|
  |globals__atomic_property_auxiliary_basis|,
  |globals__atomic_response_radial_points|,
  |globals__atomic_response_spherical_points|.

* **Transition-density fit** |w---w| |globals__atomic_ov_charge_penalty|,
  |globals__atomic_ov_metric_damping|.

* **Localization** |w---w| |globals__atomic_localization_rank_limit|.

* **Refinement** |w---w| the ``ATOMIC_REFINEMENT_*`` family: lattice points,
  seed and bounds, weight type and coefficient, cutoff, and the site and
  hydrogen rank limits.

* **SCF asymptotic correction** |w---w|
  |globals__atomic_scf_asymptotic_correction|,
  |globals__atomic_scf_expected_grac_shift|.

* **Reporting** |w---w| |globals__atomic_property_print|.
