/*
 * @BEGIN LICENSE
 *
 * Psi4: an open-source quantum chemistry software package
 *
 * Copyright (c) 2007-2025 The Psi4 Developers.
 *
 * The copyrights for code used from other parties are included in
 * the corresponding files.
 *
 * This file is part of Psi4.
 *
 * Psi4 is free software; you can redistribute it and/or modify
 * it under the terms of the GNU Lesser General Public License as published by
 * the Free Software Foundation, version 3.
 *
 * Psi4 is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public License along
 * with Psi4; if not, write to the Free Software Foundation, Inc.,
 * 51 Franklin Street, Fifth Floor, Boston, MA 02110-1301 USA.
 *
 * @END LICENSE
 */
// The interface to cuEST was contributed by NVIDIA under the following terms:
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: LGPL-3.0-only

#ifndef CUESTJK_H
#define CUESTJK_H

#include "jk.h"

#ifdef USING_cuEST
#include <cuest.h>
#include <functional>
// PSI_CUEST_HAS_GRIDK / PSI_CUEST_HAS_DIRECTJ come from compiled CMake API
// probes and are exported with core for plugin ABI consistency. Header
// presence is insufficient: the 0.2.50 preview and 0.3 release differ.
#endif

namespace psi {

class BasisSet;
class Options;
class DFTGrid;
class CuestJKDeviceResponse;

#ifdef USING_cuEST

class PSI_API cuESTJK : public JK {
    friend class CuestJKDeviceResponse;
   protected:
    Options& options_;

    std::shared_ptr<BasisSet> auxiliary_;

    double condition_;
    double pq_threshold_;
    uint64_t dfk_slices_;
    uint64_t dfk_moduli_;

    bool initialized_;
    bool force_integral_direct_ = false;
    bool integral_direct() const;
    // One live plan only. The key contains values, never pointer identity.
    std::string plan_key_;
    // cuEST receives Molecule geometry, not independent BasisSet::move_atom
    // displacements. Reject the latter instead of silently retaining stale
    // centers; build a new BasisSet/JK for that lifecycle.
    std::string shell_centers_;
    int primary_natom_;
    int auxiliary_natom_;
    std::string primary_symmetry_;
    std::string auxiliary_symmetry_;
    std::string molecular_frame_;
    uint64_t plan_creations_ = 0;
    bool cleanup_failed_ = false;
    bool cutoff_overridden_ = false;
    // Direct-J density-weighted Schwarz threshold set by the caller; < 0 means unset.
    double directj_density_override_ = -1.0;

    // Object-owned basis descriptors, rebuilt from current shell data. Do not
    // borrow BasisSet::cuest_basis(), whose descriptor is cached for its lifetime.
    cuestAOBasis_t cuest_primary_basis_;
    cuestAOBasis_t cuest_auxiliary_basis_;
    cuestWorkspace_t* cuest_primary_basis_ws_ = nullptr;
    cuestWorkspace_t* cuest_auxiliary_basis_ws_ = nullptr;
    cuestAOPairList_t cuest_pair_list_;
    cuestDFIntPlan_t cuest_df_plan_;

    cuestDFCoulombComputeParameters_t cuest_coulomb_compute_params_;
    cuestDFSymmetricExchangeComputeParameters_t cuest_exchange_compute_params_;
    // K with C_left != C_right (SAPT exchange, CPHF response, ...) needs a
    // different cuEST entry point, and that entry point needs its own
    // parameters object; the symmetric one is not interchangeable.
    cuestDFNonsymmetricExchangeComputeParameters_t cuest_nonsym_exchange_compute_params_;

    bool gridk_ = false;
    bool directj_ = false;
#ifdef PSI_CUEST_HAS_DIRECTJ
    cuestDirectIntPlan_t cuest_directj_plan_ = nullptr;
    cuestDirectCoulombComputeParameters_t cuest_directj_params_ = nullptr;
    cuestWorkspace_t* cuest_directj_plan_ws_ = nullptr;
    size_t directj_plan_device_bytes_ = 0;
    void build_directj_plan();
#endif
#ifdef PSI_CUEST_HAS_GRIDK
    // The grid must outlive the Grid-K plan, including during a rebuild.
    std::unique_ptr<DFTGrid> gridk_grid_;
    cuestGridKIntPlan_t cuest_gridk_plan_ = nullptr;
    cuestGridKSymmetricExchangeComputeParameters_t cuest_gridk_exchange_params_ = nullptr;
    cuestGridKNonsymmetricExchangeComputeParameters_t cuest_gridk_nonsym_exchange_params_ = nullptr;
    cuestWorkspace_t* cuest_gridk_plan_ws_ = nullptr;
    size_t gridk_plan_device_bytes_ = 0;
    cuestOEIntPlan_t cuest_gridk_oeint_plan_ = nullptr;
    cuestWorkspace_t* cuest_gridk_oeint_plan_ws_ = nullptr;
    size_t gridk_oeint_plan_device_bytes_ = 0;
    void build_gridk_plan();
    void compute_gridk_JK();
#endif

    cuestWorkspace_t* cuest_pair_list_ws_ptr_;
    cuestWorkspace_t* cuest_dfint_plan_ws_ptr_;

    // Device bytes cuEST asked for, recorded as the workspace queries answer.
    // Fixed plan sizes are not negotiable. Grid-K compute has a configurable
    // variable scratch component, but queries may also require fixed overhead.
    // Neither that component nor these explicit allocations describe opaque
    // SDK caches or the total process/device peak.
    size_t pair_list_device_bytes_;
    size_t dfint_plan_device_bytes_;
    size_t jk_temp_device_bytes_;
    size_t last_gridk_budget_bytes_ = 0;

    std::string name() override { return "cuESTJK"; }
    size_t memory_estimate() override;
    bool C1() const override { return true; }
    void preiterations() override;
    void compute_JK() override;
    void compute_df_jk(cuESTJK& plan);
    void postiterations() override;

    void build_cuest_basis(const std::shared_ptr<BasisSet>& basis, cuestAOBasis_t& result,
                          cuestWorkspace_t*& workspace);
    bool destroy_cuest_objects() noexcept;
    std::string current_plan_key() const;
    void build_cuest_plan(const std::string& key);
    void compute_integral_direct_k(size_t nocc, const double* left, const double* right, double* exchange);
    bool needs_df_plan() const { return (do_J_ && !directj_) || ((do_K_ || do_wK_) && !gridk_); }
    void query_coulomb_workspace(cuestWorkspaceDescriptor_t* desc, const double* density, double* coulomb);
    void compute_coulomb(cuestWorkspace_t* scratch, const double* density, double* coulomb);
    void scale_directj_screen(const double* densities, size_t count);
    size_t gridk_workspace_bytes() const;
    double directj_density_threshold() const;
    /// Explicit basis/pair/integral-plan workspaces only, not SDK-owned caches
    /// or the molecular grid and external XC/solver buffers.
    size_t explicit_plan_device_bytes() const;
    /// Restore this computation's requested mode on the shared cuEST handle.
    void configure_math_mode();
    /// Tear down and re-create the DF integral plan; a no-op before initialize().
    void rebuild_cuest_plan();

   public:
    cuESTJK(std::shared_ptr<BasisSet> primary, std::shared_ptr<BasisSet> auxiliary, Options& options);
    ~cuESTJK() noexcept override;

    /// Request an integral-direct DF plan on this builder only.
    void enable_integral_direct();
    void set_condition(double condition) { condition_ = condition; }
    // An explicit setter takes precedence over the live INTS_TOLERANCE option.
    void set_cutoff(double cutoff) override;
    /// Direct-J density screen for this builder only; takes precedence over
    /// CUEST_DIRECTJ_DENSITY_THRESHOLD and the pair-list cutoff.
    void set_directj_density_threshold(double threshold);
    void set_do_wK(bool do_wK) override {
        do_wK_ = do_wK;
        do_K_ = do_K_ || do_wK;  // cuEST returns full- and long-range exchange together in K.
    }
    // cuEST folds the exact-exchange fractions into the DF integral plan, so a K
    // it returns is already scaled by x_alpha (which is why RHF::form_G sets
    // alpha to 1.0 under cuEST).  Psi4 lets a JK object outlive the SCF that
    // configured it -- SAPT reuses the monomer DFT builder -- and a consumer
    // that wants the bare exchange operator has to be able to say so after
    // initialize(). Changing a fraction therefore rebuilds the plan. If a
    // rebuild fails, compute() rejects the invalid plan; call initialize()
    // explicitly to reconstruct it before reuse.
    void set_omega_alpha(double alpha) override;
    void set_omega_beta(double beta) override;
    void set_omega(double omega) override;
    bool returns_combined_exchange() const override { return true; }
    bool uses_gridk() const { return gridk_; }
    bool uses_directj() const { return directj_; }
    bool has_initialized_plan() const { return initialized_; }
    void print_header() const override;

    bool matches_fragment_plan(const std::shared_ptr<BasisSet>& primary,
                               const std::shared_ptr<BasisSet>& auxiliary) const;
    void with_fragment_task(bool exchange, const std::function<void(JK&)>& visit);
    /// For each (a,b), dot the two fitted orbital-pair factors over the auxiliary index.
    SharedMatrix df_pair_dots(const SharedMatrix& left1, const SharedMatrix& right1,
                              const SharedMatrix& left2, const SharedMatrix& right2);

    cuestDFIntPlan_t cuest_df_plan() { return cuest_df_plan_; }
};

#endif // USING_cuEST
} // namespace psi
#endif // CUESTJK_H
