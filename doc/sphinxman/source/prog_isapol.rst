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


.. _`sec:prog_isapol`:

ISA-Pol distribution building blocks (libisapol)
================================================

``libisapol`` ports parts of CamCASP 6.0 (A. J. Misquitta and A. J. Stone,
https://gitlab.com/anthonyjstone/camcasp) with permission. Most of it
reproduces CamCASP's arithmetic bit for bit, so the library builds with
``-ffp-contract=off``. That agreement was verified only on x86-64 Linux; it is not
claimed for other platforms. This section covers the
building blocks used for distributed moments. The end-user route through
:py:func:`~psi4.driver.oeprop` (``atomic_backend='BOUNDED_DF'``) and the
public ``isapol_bounded.bounded_properties`` orchestration are described in
:ref:`sec:isapol`.
Units are bohr and atomic units throughout, on global Cartesian axes.

Explicit bases
   ``psi4.driver.procrouting.isapol_basis`` holds the immutable
   ``ShellRecipe``/``BasisRecipe`` descriptors, whose shell coefficients already
   include normalization. ``BasisRecipe.build(role)`` returns an owned
   ``psi4.core.IsaExplicitBasis``, Cartesian GAMINT or spherical DALTON,
   S through G. Its methods are ``evaluate``, ``evaluate_screened`` and the
   co-centred ``overlap``. ``adapt_main(wfn, caller_converged=True)`` converts
   a restricted closed-shell C1 wavefunction's MAIN basis and occupied orbitals
   into that convention and checks the result.
   It fits no density and renormalizes nothing.

Atom tables and integration grid
   ``psi4.core.IsaGrid`` (with ``IsaGridOptions``) is CamCASP's
   atom-centred Becke/Euler--MacLaurin/Lebedev grid. It uses unrotated
   Lebedev spheres, which come from ``lebedev_npoints_at_least`` and
   ``lebedev_sphere`` in ``libfock/cubature.h``. ``IsaGrid`` rounds the derived
   coordinate of each point as CamCASP does; the generators that ``DFTGrid``
   uses are unchanged. The ``isapol_*`` element functions (Slater, Bondi, Grimme
   and covalent radii, Grimme C6, symbol) reproduce CamCASP's ``AtomProp`` table.

Distributed moments (Q)
   Q maps fitted-density coefficients of a declared response auxiliary basis to
   site multipoles. Rows are site-major real Racah components 00, 10, 11c, 11s,
   ..., so dipoles are ordered z, x, y. Q carries no electronic sign and no
   neutrality correction.

   * ``psi4.core.IsaPartitionedMultipoles`` integrates Q on
     caller-supplied quadrature. For each site the caller gives points, weights,
     a ``shape``, a ``shape_sum`` and ``auxiliary_sites`` (via
     ``IsaMultipoleSamples`` and ``IsaMultipoleSite``). ``auxiliary_sites`` lists
     the zero-based AUX centres to collocate and is required: an empty list
     deliberately gives all-zero columns. The stockholder ratio
     ``shape/shape_sum`` is formed natively, and points whose denominator is at
     or below ``denominator_cutoff`` are excluded and counted. This is
     independent of how the shapes were obtained.
   * ``isapol_df_multipoles.analytic_df_centre_multipoles`` produces CamCASP's
     DF-centre rule in closed form: every auxiliary function belongs wholly to
     its own centre. Its provenance string reads "no stockholder fixed point";
     the candidate's "no ISA-A fixed point" was reworded with the same meaning.
   * ``isapol_distribution.DistributedMoments`` is the owned, immutable,
     validated Q contract. ``analytic_df_moments`` wraps the analytic DF-centre
     producer without changing any element. ``validate_for`` checks the site,
     rank and auxiliary identity. ``anchor_legs(C)`` is the only supported
     contraction, ``C @ Q.T``.

ISA-A partition
   ``psi4.driver.procrouting.isapol_native_partition`` declares an ISA-A
   (iterated stockholder, CamCASP ``ISA-A`` with Fit-3 exponential tails)
   partition entirely through frozen recipes: ``SiteRecipe`` (primitive
   co-centred AtomAux and s-only shape bases, zero-based shell map, explicit
   tail cutoff in bohr), ``GridRecipe`` (the native ``IsaGrid`` with tabulated
   Bragg--Slater radii, all sites on the full molecular grid), ``ControllerRecipe``
   (every controller and fit setting; ``tail_fit_policy`` and the ``anderson_*``
   settings default to the published recurrence) and ``PartitionRecipe``
   (track, molecular density-fit AUX, atomic initialization, Drho profile).
   ``native_partition(wfn, recipe, caller_converged=True)`` adapts the MAIN
   basis (``adapt_main``), fits the density with the charge-constrained
   Drho-C fit (``IsaAuxCoulomb.fit_drho_c``, penalty 1000, no rescaling), and
   runs the native controller. Nonconvergence returns an inspectable result
   with no Q. The result holds read-only copies of the grid, weights and
   density samples; native objects own copies of their inputs. This direct
   factory trusts ``caller_converged`` and does not check the SCF convergence
   seal; ``isa_moments`` and the bounded and oeprop routes require the seal.

   The Drho-C system is very ill-conditioned (condition estimate about 6e15
   for the water recipe), so a plain LU solution depends on the LAPACK path:
   on identical water operands, 1 and 8 threads gave coefficients 1.1e-3 apart
   (relative). ``fit_drho_c`` therefore takes ``max_refinement_iterations``
   (default 0: plain DGESV, unchanged), and ``native_partition`` uses up to 32
   (``DRHO_REFINEMENT_ITERATIONS``). Each iteration computes the residual
   b - A x exactly with an integer long accumulator, rounds it once to
   binary64, and solves for the correction on the existing LU factors. A, b,
   the penalty, pivoting and DGESV are unchanged.

   * Refinement stops when the last correction is at most 2u max|x|. That
     bounds the last step only. It is not a forward-error guarantee; no general
     theory covers this conditioning.
   * It fails closed, with no fallback to the plain LU coefficients. Stagnation
     (a step larger than half the previous one), the iteration cap, nonfinite or
     overflowing values, and a calling thread that is not in round-to-nearest
     with gradual underflow all refuse, and the ISA stage then fails. Another
     recipe may therefore refuse where plain LU returned coefficients.
   * ``IsaDrhoCResult`` reports ``refinement_iterations`` and
     ``refinement_displacement`` (how far refinement moved the LU solution; not
     an error estimate).
   * The residual's integer arithmetic does not depend on threads, BLAS,
     rounding mode or FMA. The correction solves do, and the FP-environment
     check covers only the calling thread, not vendor LAPACK worker threads.
   * ``isa_resource_plan`` charges the refinement explicitly: the solver's
     buffers once (four d-vectors and the accumulator, one vector of margin),
     and the work of every iteration up to the cap of 32, counted in
     source-level scalar operations (256 per residual product term, 16384 per
     row). These are operation counts, not a time bound.

   Native classes (``libisapol/isa_fit``, ``isa_shape``, ``isa_sweep``,
   ``isa_controller``), bound in ``psi4.core``:

   * ``IsaFixedDensity``: an owned molecular-AUX density expansion.
     ``IsaShapeMap``: an exact shape-shell to AtomAux-shell map.
     ``IsaAFitProvider``/``IsaAFitSamples``/``isa_a_fit_step``: one frozen
     ISA-A update, with an LU (DGESV) solve. ``isa_overlap_change`` is the
     W/RHO overlap-angle diagnostic.
   * ``IsaGaussianShape``/``IsaExponentialTail``: the effective s-Gaussian
     shape and its Func-1/Fit-3 tail (log-slope matching plus exterior-charge
     conservation, not amplitude continuity). The interior is never clipped
     under an active tail; the no-tail branch uses ``max(w, 0)``.
   * ``IsaASweep``: one synchronous sweep over all sites.
     ``IsaAController``: ordinary A/W convergence or the opt-in fixed-point solve
     below, with no symmetry, and CamCASP's single postconvergence tail refit. Downstream stages sample
     ``final_tails``; ``state.tails`` lags one shape update. An optional
     immutable preparation cache is capped at 192 MiB, and the cacheless path
     gives the same trajectory.
   * Tail fit schedule (``ControllerRecipe.tail_fit_policy``, native
     ``IsaAControllerOptions.tail_fit_policy``). The default, ``'always'``, is
     the published behaviour: the in-loop tails are refitted every step.
     ``'when_enabled'`` is opt-in. It fits a tail only when the tail fix is on
     in the state *entering* the step. Otherwise it keeps the last stored
     tails, which may still be undefined, and the ``tail_fits`` of such a step
     report ``status='skipped_tail_fix_off'``. A tail is used only when it is
     both applied and defined. The postconvergence refit is unchanged. This
     reproduces CamCASP's Tail-Fix-gated schedule, but computes it entirely in
     Psi4; CamCASP is neither called nor read. It has been compared with
     CamCASP only for the water ISA iteration (49 steps, as CamCASP's run,
     against 53 for ``'always'``). Grid convergence and downstream C8/C10
     agreement are not established. The policy is recorded in the partition
     provenance.
   * Fixed-point solve (``ControllerRecipe.anderson_depth``, default 0 = off).
     CamCASP's stop is a cosine test on successive shapes, which can end a
     slowly converging run early: site charges may still be 1e-2 e from the
     fixed point, and uracil never reaches the threshold. With
     ``anderson_depth > 0`` the controller runs ``anderson_start`` ordinary
     sweeps, then Anderson-accelerates the same sweep map and stops when no
     primitive charge changes by more than ``charge_convergence`` (1e-6 e).
     The equations and the fixed point are unchanged. It requires the tail fix
     and excludes mixing and damping.

   ``isapol_distribution.isa_moments`` runs this iteration
   (``build_multipoles=False``), samples the frozen final shapes on the
   caller's integration grid and integrates the stockholder ratio against the
   response AUX with ``IsaPartitionedMultipoles``. It admits
   ``isa_resource_plan`` on the shared ledger before any native work. The plan
   is conservative and not an RSS cap. It records ``status='experimental'``.
   The bounded orchestrator calls it for ``distribution='isa'``.

   ``isapol_recipes`` ships two recipes, both on Cartesian aug-cc-pVTZ-RI with a
   100x200 partition grid:

   * ``native_water_recipe``: the water regression model (absolute 1.5 bohr tails).
   * ``native_monomer_recipe(molecule, profile=...)``: neutral CHNO singlets of 3
     to 17 atoms, tails at 1.5 Bragg--Slater radii. ``s66-chno-isa-a-v1`` keeps
     CamCASP's stop; ``s66-chno-isa-a-v2`` is the same model solved to its fixed
     point. For water, methanol and methylamine, v1 reproduces CamCASP at its
     default stop to 0.4% in site C6, and v2 reproduces CamCASP converged tightly
     to 0.04% (both on CamCASP's molecular ISA grid).

   The Q quadrature leaves a small charge-flow sum-rule defect (2e-4 electrons for
   water at 100x200, 1e-7 at 200x590). The bounded route reports it rather than
   refusing; see :ref:`sec:isapol`.

MBIS partition
   ``psi4.core.OEProp`` (``MBIS_CHARGES``) runs the native MBIS solver
   (``PopulationAnalysisCalc::compute_mbis_multipoles`` in
   ``libmints/oeprop.cc``) and stores the converged model of its latest
   **native** attempt on the wavefunction: :psivar:`MBIS SHELL COUNTS`,
   :psivar:`MBIS SHELL POPULATIONS` and :psivar:`MBIS SHELL WIDTHS` (bohr), with
   :psivar:`MBIS CONVERGED`, :psivar:`MBIS ITERATIONS`,
   :psivar:`MBIS DENSITY RESIDUAL` and :psivar:`MBIS GRID ELECTRONS`. The
   attempt removes the shell arrays and clears the flag at entry, and publishes
   them, flag last, only after all postprocessing succeeds. Ordinary MBIS
   equations, results and the four-multipole return are unchanged. Nonfinite
   or nonpositive shell updates, residuals, densities, postprocessed values and
   free-atom volumes, a nonpositive threshold, ghost sites and ECPs fail the
   attempt; the MBIS timer is released on failure, so a retry in the same
   process works. The valence and volume variables are not cleared, so a
   consumer must check the flag rather than them. A Python
   ``MBIS_VOLUME_RATIOS`` request can fail in its free-atom SCFs before the
   native attempt starts, which then leaves the previous snapshot in place.

   ``isapol_distribution.mbis_moments`` therefore calls the native attempt
   itself (``run_native_mbis``) and accepts only a converged snapshot with
   integer counts 1..7, finite positive active populations and widths, zero
   padding, a residual below the threshold and at least one update. It forms
   ``mbis_log_proatoms`` over all shells, normalizes the weights through
   ``IsaPartitionedMultipoles`` with denominator cutoff 0 and checks that the
   density seal is unchanged. Grid and snapshot are copied on entry.
   ``mbis_resource_plan`` admits two ledger stages before the native attempt.
   The native stage bounds the MBIS grid by ``natom * MBIS_RADIAL_POINTS *
   max(MBIS_SPHERICAL_POINTS, 50)`` (region pruning's fixed inner Lebedev
   orders 7 and 11 can exceed a small requested sphere) and charges every
   per-point vector, density copies and every ``MBIS_MAXITER - 1`` update over
   seven shells. The Q stage charges the log-domain proatoms, CPython list
   conversions, native sample copies and Q. Each stage adds a fixed 256 MiB
   allowance for DFTGrid, point-function, OpenMP, integrator and OEProp
   internals, which are not individually known; neither stage is an RSS, time
   or total-thread bound.

   No point is excluded and nothing is clipped. Site properties are checked for
   self-consistency only, not against another MBIS program.

LW localization, multipole transforms and frequency grid
   These consume supplied tensors only. No response, partition or external
   CamCASP/ORIENT program is involved. LW is the Lillestolen--Wheatley
   localization (Lillestolen and Wheatley, *J. Phys. Chem. A* **111**, 11141
   (2007); CamCASP user's guide section 8.2.1, where LS is the older
   Le Sueur--Stone method). The code was written independently and checked
   against ORIENT's output.

   * ``psi4.core.isa_multipole_translation(rank, d)`` returns T(d) with
     R(x+d) = T(d) R(x), where d is the source-minus-target displacement in
     bohr. ``psi4.core.isa_multipole_rotation(rank, F)`` returns D(F) with
     R(F x) = D(F) R(x), where the columns of F are the local axes in global
     coordinates; F must be proper orthogonal to 1e-12. Both work in real
     Racah order, ranks 0 to 4.
   * ``psi4.core.isa_localize_lw`` localizes one frequency of a supplied
     ordered site-pair response, given as N*N blocks (16x16 for rank 3 or
     25x25 for rank 4), over an explicit zero-based bond graph. The
     frequency must be finite and nonnegative. It returns an owned
     ``IsaLocalizedResponse``, whose local tensors exclude rank 0.
     ``residual_tolerance`` (1e-6) is a postcondition gate on the residuals
     LW controls, not an iteration criterion. ``input_sum_rule_tolerance``
     gates the supplied charge-flow sum-rule defect: negative inherits the
     residual tolerance, positive sets its own threshold, and infinity
     reports the defect without gating it. Nothing is repaired, symmetrized
     or retried. ``isa_lw_graph_math`` exposes the graph Laplacian and its
     pseudoinverse.

     .. warning:: LW localization is not rotationally covariant. Rotating the
        whole molecule (origins and tensors together) can change the local LW
        tensors and the rank 2 and higher isotropic polarizabilities that
        later feed C8 and C10. ORIENT behaves the same way. Rank-1
        isotropic values were unchanged in the cases sampled, but no
        orientation independence of C6 is guaranteed. Passing the
        ``production`` residual gate means the input and residual checks
        passed; it is not a guarantee of physical accuracy or of rotational
        invariance. The multipole translations and rotations themselves are
        exact.
   * ``psi4.driver.procrouting.isapol_lw.supplied_nonlocal_properties`` is the
     typed driver. It requires an explicit ``Provenance``, an explicit
     truncation for rank-4 input, and strictly increasing imaginary-axis frequencies;
     frames are optional. It returns an immutable ``LocalProperties``. The
     residual policies are:

     - ``production`` (the default): one combined 1e-6 gate.
     - ``reported_input_sum_rule``: 1e-6 on what LW controls. The supplied
       sum-rule defect is measured and reported, not gated.

     ``local_frames`` takes one ``isapol_geometry.LocalFrame`` recipe per site
     (Tinker conventions: Z-then-X, bisector, Z-only, Z-bisector, 3-fold, or
     explicit axes) instead of ready-made ``frames``. A ``chiral_reference``
     records handedness; it never reflects a frame.

     ``localization_rank_limit`` (1 to 4, default 3) declares the
     localization rank. Different limits give different models, but the
     results agree exactly on the ranks they share.
   * ``psi4.core.CasimirGrid(n_freq, omega0=0.3)`` is CamCASP's
     Gauss--Legendre imaginary-frequency quadrature. ``n_freq`` is even, from 2
     to 10. Index 0 is the static point (zero frequency, zero weight).
     ``cp_weight`` includes the mapping Jacobian and the 1/(2 pi) of the
     Casimir--Polder integral. The ISA-Pol protocols use ``omega0=0.5``.

Bounded DF response
   ``psi4.driver.procrouting.isapol_bounded_response.BoundedResponse`` computes
   the plain-DF PBE0 response of one sealed, restricted, closed-shell C1
   wavefunction at the declared quadrature nodes, under explicit
   ``BoundedResources`` (bytes, arithmetic work, cumulative I/O). Use it as a
   context manager: enter (seal, state, preflight, private scratch),
   ``prepare(provider)``, ``solve(omega)`` per node, then ``release()``. The
   entry preflight mirrors the byte admissions of the frequency sweep (operator
   formation and every node for the reference; native admission, W and every
   node for FDDS) and the planned total work; ``prepare`` stages are admitted as
   they are reached, so a budget can still be refused during ``prepare``. A
   failed ``prepare`` is final: ``solve`` then refuses. Leaving
   the context removes the private scratch directory, on failure too. Each
   ``FrequencyResponse`` holds owned arrays: ``target_response`` (p x p, in
   response-AUX coefficient space) and ``nonlocal_response`` (site-major real
   Racah, rank 4). ``provider(ledger)`` returns ``DistributedMoments``; the
   default is the analytic DF-centre Q.

   * ``response='reference_h2h1'`` (the default) is the reference model:
     constrained OV fits, the fitted-density Slater/PW92 ALDA kernel, H1/H2 with
     reciprocity/stability gates and the H2H1 residual gate.
   * ``response='native_fdds'`` must be explicit and needs
     ``fdds=NativeFDDSOptions(nthread, disk_bytes, subalgo)``. Each node is solved
     by the native declared-AUX ``FDDS_Monomer`` (:ref:`sec:sapt`) on the Psi4
     AO-order orbitals, with W = J_d + 0.75 K and x_alpha = 0.25. K is the same
     kernel, grid, smoothing and shell mask as the reference. J_d is the native
     instance's own metric; its maximum difference from ``IsaAuxCoulomb.metric()``
     is recorded in ``provenance``. The target is chi and the nonlocal response
     is -Q chi Q^T. Both are symmetrized, but negative or positive
     semidefiniteness is not enforced. ``residual`` is native ``solve_residual``.
     Q, the native memory and W stay reserved for the whole sweep; native
     scratch is capped by ``disk_bytes`` and lives in the private directory. The
     cumulative native I/O and arithmetic charged to the budget are
     source-derived estimates of the modeled tensor payload and dense/streamed
     operations, charged at admission (native has no counters). They are not
     measured, and not proven bounds. Libint integral generation has no
     arithmetic estimate.
   * Before any response, an instance whose ``metric_lu_rcond`` is below
     ``FDDS_METRIC_RCOND_CUTOFF`` (1e-14) is refused, and the value and cutoff are
     reported. This heuristic separated the sampled epsilon-level metrics
     (<= 1.13e-15, 10-100% wrong) from the declared recipes (>= 5.77e-14). It is
     not an accuracy or forward-error bound. The native dual Dyson admission
     (> 2e-13) is unchanged, and its refusals propagate.
   * There is no molecular accuracy proof for the FDDS route. The toy recipes
     (PBE0/sto-3g, Cartesian aug-cc-pVTZ-RI) are admitted at every node. The
     declared molecular water recipe (PBE0/aug-cc-pVTZ) passes the metric guard,
     but every node is refused by the dual Dyson admission on the MKL paths
     tested.
   * For the downstream LW stage the runner exposes ``lw_residual_policy``:
     ``reported_input_sum_rule`` for both responses.
     With FDDS, ``local_charge`` is report-only and the rank-0 remainder does not
     enter local tensors, PFIT or C6. The LW orientation dependence above
     applies to both.
   * ``IsaAuxCoulomb.native_auxiliary()`` returns fresh copies of the raw
     Cartesian twin and the declared map T (J_d = T J_raw T^T). The returned basis
     is a read-only integral input (e.g. ``FDDS_Monomer`` or ``IntegralFactory``),
     not a general ``BasisSet``: ``MintsHelper(basis)`` empties its ghost-centre
     molecule and then fails. Only that caller-owned copy is affected. Each call
     builds a new twin, and the runner uses its own private copy.
   * Every restricted C1 SCF now records a convergence seal (the stopping
     diagnostics and a SHA-256 of the final state, streamed without full-matrix
     copies). The seal changes no SCF arithmetic.

Point-response fitting (PFIT)
   PFIT refines supplied local polarizability anchors against a supplied
   point-to-point response, CamCASP's ``pfit``. Targets follow its sign
   convention, v_pq = -d(phi_induced at R_p)/d(q at R_q) in Eh/e^2 with no
   energy 1/2, packed at ``i*(i+1)//2 + j`` for every ``j <= i``. Every problem
   declares where its targets came from (``IsaPfitTargetOrigin``); the solver
   checks that declaration's form but cannot verify it.

   * ``psi4.core.FitPoints(molecule, FitPointsOptions)`` is CamCASP's
     ``RANDOM`` lattice: candidates drawn uniformly in a cube about the
     unweighted nuclear centroid and kept between ``lolim`` and ``hilim``
     van der Waals radii (defaults 2000 points, 2 and 4, seed 1). It draws
     from ``MaclarenRng``, CamCASP's ``sdprnd``/``dprand``, and reads the
     double-precision ``MODULE radii`` table (``isapol_vdw_radius``), not the
     float32 ``AtomProp`` copy (``isapol_vdw_radius_bondi``). Both the stream
     and the clouds reproduce CamCASP bit for bit on the local build. Unlike
     CamCASP, which draws without limit, a cloud still short after
     ``FitPoints.max_candidates`` (1,000,000) candidate draws is refused, as
     are nonfinite or negative cutoffs and molecules with only ghost atoms;
     completed clouds are unchanged. The point arrays and ``MaclarenRng.take``
     allocate without a ``max_bytes`` plan.
   * ``psi4.core.isa_t_functions(rank, point, site, frame, damping=0)`` is one
     row of pfit's T matrix: the irregular solid harmonics
     (``isa_irregular_solid_harmonics``; rank 0 is 1/r) of the point in the
     site's local axes, in the Racah order above. ``frame`` follows
     ``isa_multipole_rotation``. Tang--Toennies damping
     (``isa_t_function_damping``) is optional and off by default.
   * ``isapol_refine.refinement_model(sites, anchor_tensors, ...)`` builds
     CamCASP's ``.pdef`` variable list and ``Penalties`` block: one set of
     variables per ``site_type`` (the COPY equivalence, read off the first site
     of the type), upper-triangle components whose reference anchor exceeds
     ``cutoff``, and penalty strengths from ``weight_type`` and
     ``weight_coefficient``. ``declared_variables`` replays a supplied variable
     list instead. By default the node's own cutoff decides which declared
     variables are penalized (the others are free); ``penalized_variables``
     names that subset explicitly, so the bounded route passes the static
     node's selection to every later node. ``refine`` solves one target
     densely (``core.isa_pfit_solve``, at most 512 points) and returns
     per-site refined tensors; components
     outside the model are exactly zero.
   * ``isapol_pfit_stream.refine_streamed(models, points, packed, ...)`` fits
     several targets (typically one per frequency) over one complete cloud.
     ``PackedDesignRows`` replays the shared design rows in bounded blocks, and
     ``core.isa_pfit_solve_rows_multi`` traverses them twice in total and
     refuses a second pass whose content differs. Each result is the dense fit
     of its column up to the fit's conditioning: StreamingQR agrees to
     rounding, while the default ``NormalEquationsDSYSV`` differs by about
     cond(H) times rounding (1e-8 relative, up to 9e-7 per parameter, at the
     cond(H) ~ 3e9 seen on test clouds). Supplied ``fields`` are used as given,
     in both ``refine`` and here; ``damping`` applies only to computed fields.
   * ``isapol_pfit_stream.fitted_point_targets(auxiliary, points, C)`` turns
     p x p fitted AUX coefficient responses (for example a bounded response
     node's ``target_response``) into packed targets -P^T C P, where
     ``IsaAuxCoulomb.point_potentials`` gives the exact AUX Coulomb potentials
     P at the points. Such targets are declared ``NativeFittedPointResponse``
     with ``fitted_density_coefficients`` and the AUX identity.
   * Resources: ``PackedDesignRows`` and ``fitted_point_targets`` check their
     planned numerical buffers against ``max_bytes`` before allocating, and
     the native solver checks its own against
     ``IsaPfitOptions.maximum_work_bytes``. These are plans, not measured RSS;
     caller-owned inputs, Libint workspace and interpreter overhead are not
     charged. A fit that is not ``Solved`` withholds its parameters, so
     ``refine`` raises ``RuntimeError`` and ``refine_streamed`` ``ValueError``.
   * The fit is not iterated, and anchors are neither symmetrized nor repaired.
     ``copy_anchor_discrepancy`` reports, rather than repairs, COPY-equivalent
     sites whose local anchors disagree. A refined tensor is a different model
     from the unrefined LW tensor of the same site.

Isotropic Casimir--Polder dispersion
   Supplied or refined local polarizabilities are reduced to per-rank scalars
   alpha_l = tr(alpha_ll)/(2l+1) and contracted into isotropic site-site C_n
   (Eh bohr^n). No localization, isotropization or symmetrization happens here.

   * ``psi4.core.IsaIsotropicModel(frequencies, sites, provenance)`` is an
     owned snapshot of supplied scalars. Each ``IsaIsotropicSite`` has a unique
     label, a finite origin, explicit strictly increasing ``ranks`` in 1 to 4,
     and a one-block ``Matrix`` with one row per frequency and one column per
     rank. Frequencies are finite, nonnegative and strictly increasing; a
     nonempty provenance is required. Signed values are kept.
   * ``psi4.core.isa_isotropic_dispersion(model_a, model_b, cp_weights,
     max_order=12)`` returns, for every ordered A x B site pair and every even
     order n from 6 to ``max_order`` (6, 8, 10 or 12),
     C_n = sum over la + lb = n/2 - 1 of binomial(2la+2lb, 2la)
     sum_f w_f alphaA_la(f) alphaB_lb(f). ``cp_weights`` already include the
     Jacobian and 1/(2 pi), as ``CasimirGrid.cp_weight`` does. The A and B
     grids must match exactly (no interpolation), the static node must carry
     zero weight, at least one weight must be positive, and nonfinite
     products, sums or coefficients are refused. Odd orders are not formed.
   * A rank a site does not carry is never read as zero. Each coefficient lists
     its ``included_rank_pairs`` and ``missing_rank_pairs`` and is
     ``complete`` only when none are missing. C12 needs (1,4), (2,3), (3,2)
     and (4,1); a rank-3 model reports (1,4) and (4,1) missing, as CamCASP's
     own rank-3 and rank-4 CASIMIR runs also omit them (it builds no
     isotropic rank-4 term at ``Dispersion 12``).
   * ``isapol_refine.isotropic_scalars(result)`` gives the per-site ranks
     (1 to ``rank_limit``) and scalars of one PFIT ``RefinementResult``.
     ``isapol_refine.refined_isotropic_dispersion(refinements, cp_weights=...,
     quadrature_provenance=...)`` takes one result per quadrature node, in
     node order, all on the identical site set, variable set, declared
     variable list (``declared_variables``) and penalty scheme, and contracts
     that refined model with itself. The weights are used as declared: nothing
     checks that they belong to the nodes' grid, and ``quadrature_provenance``
     is a declaration. ``site_ranks``
     defaults to every refined rank; a declared rank above a site's
     ``rank_limit`` is refused rather than zero-filled. It returns an
     immutable ``RefinedIsotropicDispersion`` of ``isapol_lw.DispersionPair``
     and ``isapol_lw.Coefficient`` records. A refined C_n is a different model
     from an unrefined LW C_n.
   * Reporting is optional and changes no number. A ``StageLog`` passed as
     ``log`` prints the quadrature, the same-site and pairwise C_n, the rank
     pairs entering and missing from each order, and the sum over all ordered
     site pairs. A wavefunction passed as ``wfn`` receives QCVariables
     ``ATOMIC REFINED DISPERSION C<n> <A> <B>``, ``... C<n> TOTAL`` and
     ``ATOM <label> C<n> REFINED DISPERSION COEFFICIENT``, with the suffix
     ``INCOMPLETE`` on every incomplete order, plus the pair count,
     maximum order, quadrature nodes, frequencies, CP weights and largest
     anchor shift. These report-owned names (``ATOMIC REFINED DISPERSION ...``
     and ``ATOM <label> C<n> REFINED DISPERSION COEFFICIENT ...``) describe
     the latest successful publication only: owned names it does not emit
     (omitted orders, former sites, the opposite complete or ``INCOMPLETE``
     variant) are deleted from that wavefunction. Every other variable,
     including other ``ATOMIC``/``ATOM`` names and global variables, is left
     alone. A call refused, or failing, before publication changes none of
     them; publication itself is not transactional, so a failure while
     variables are being set can leave a partial set. With ``wfn``, labels
     that contain whitespace, collide when upper-cased, or are ``TOTAL`` or
     ``INCOMPLETE`` in any case are refused before anything is logged or
     written. Nothing
     reads the variables back. In the tables, a row's ``complete`` is true
     only if every order in it is complete, and the rank-pair union over site
     pairs can list one pair as both included and missing. A contraction that
     fails is closed in the log as ``Stage FAILED`` and re-raised, with no
     variable written.
   * Limits: the C_n inherit the LW orientation dependence above through the
     rank 2 and higher scalars (C8 and up), and the conditioning of the PFIT
     solver through the refined scalars. Reproducing CamCASP's printed C_n
     from CamCASP's own localized scalars checks this contraction, not a
     native response chain.

   A supplied single-oscillator model needs nothing beyond these blocks; its
   C6 approaches the London value 3 a^2 w0 / 4::

      import numpy as np
      from psi4 import core

      grid = core.CasimirGrid(10, 0.5)
      nodes = [grid.omega(k) for k in range(grid.n_freq() + 1)]
      weights = [grid.cp_weight(k) for k in range(grid.n_freq() + 1)]
      a, w0 = 2.67, 1.0
      site = core.IsaIsotropicSite()
      site.label, site.origin, site.ranks = 'Ne', [0., 0., 0.], [1]
      site.polarizabilities = core.Matrix.from_array(
          np.array([[a * w0**2 / (w0**2 + x**2)] for x in nodes]))
      model = core.IsaIsotropicModel(nodes, [site], 'supplied oscillator')
      result = core.isa_isotropic_dispersion(model, model, weights, 6)
      c6 = result.pairs[0].coefficients[0]  # order 6, complete

Property orchestration
   ``isapol_bounded.bounded_properties`` is the single place that chains these
   blocks: the BoundedResponse runner, LW localization under the runner's
   declared residual policy, ``fitted_point_targets`` per node into one packed
   target array, ``refine_streamed`` over the complete cloud, and
   ``refined_isotropic_dispersion``. Its user contract is in
   :ref:`sec:isapol`. The cutoff-derived variable list of the first (static)
   node is declared at every node, node 1 included, so the contraction
   sees one declared model; the explicit list reproduces node 1's cutoff scan
   exactly, which is checked; the parameter cap is admitted in a
   ``Refinement model admission`` stage at node 1, before any targets, and
   each node's targets have their own stage. A failed stage is closed as
   ``Stage FAILED`` and re-raised, with scratch removed and no result
   returned. Published variables follow the non-transactional, last-success
   semantics above on the direct API; the oeprop route additionally removes
   them when the request raises an ``Exception`` (not on an interrupt).

The ISA and MBIS partitions are density partitions, not orbital rotations;
both feed the same blocks through Q.
