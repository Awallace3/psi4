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
#include "cuESTSplit.h"
#include <functional>
#include <memory>
#endif

namespace psi {

class BasisSet;
class Options;
class DFTGrid;
class CuestJKDeviceResponse;

#ifdef USING_cuEST

struct CuestDFPlanMemoryEstimate {
    size_t persistent_device_bytes = 0;
    size_t temporary_device_bytes = 0;
    size_t persistent_host_bytes = 0;
    size_t temporary_host_bytes = 0;
    size_t free_device_bytes = 0;
    size_t total_device_bytes = 0;
    uint32_t major = 0;
    uint32_t minor = 0;
    uint32_t patch = 0;
    bool integral_direct_supported = false;
};

class PSI_API cuESTJK : public JK {
    friend class CuestJKDeviceResponse;
   protected:
    Options& options_;

    std::shared_ptr<BasisSet> auxiliary_;

    double condition_;
    double pq_threshold_;
    uint64_t dfk_slices_;
    uint64_t dfk_moduli_;

    std::shared_ptr<cuest_split::Pairs> pairs_;
    std::shared_ptr<cuest_split::DFPlan> df_;
    std::shared_ptr<cuest_split::Operation> coulomb_, grid_;
    cuestDFSymmetricExchangeComputeParameters_t cuest_exchange_compute_params_ = nullptr;
    // K with C_left != C_right (SAPT exchange, CPHF response, ...) needs a
    // different cuEST entry point and parameters object.
    cuestDFNonsymmetricExchangeComputeParameters_t cuest_nonsym_exchange_compute_params_ = nullptr;
    bool gridk_ = false, directj_ = false;
    bool initialized_ = false;
    bool force_integral_direct_ = false;
    bool cutoff_overridden_ = false;
    std::string plan_key_;
    std::string shell_centers_;
    int primary_natom_ = 0;
    int auxiliary_natom_ = 0;
    std::string primary_symmetry_;
    std::string auxiliary_symmetry_;
    std::string molecular_frame_;
    uint64_t plan_creations_ = 0;
    size_t jk_temp_device_bytes_ = 0;

    std::string name() override { return "cuESTJK"; }
    size_t memory_estimate() override;
    bool C1() const override { return true; }
    void preiterations() override;
    void compute_JK() override;
    void compute_df_jk(cuESTJK& plan);
    void postiterations() override;

    bool integral_direct() const;
    bool needs_df_plan() const { return (do_J_ && !directj_) || ((do_K_ || do_wK_) && !gridk_); }
    std::string current_plan_key() const;
    void build_cuest_plan(const std::string& key);
    void compute_integral_direct_k(size_t nocc, const double* left, const double* right, double* exchange);
    void rebuild_cuest_plan();
    size_t explicit_plan_device_bytes() const;
    void destroy_cuest_objects();

   public:
    cuESTJK(std::shared_ptr<BasisSet> primary, std::shared_ptr<BasisSet> auxiliary, Options& options);
    ~cuESTJK() override;

    /// Request an integral-direct DF plan on this builder only.
    void enable_integral_direct();
    /// Query exact cuEST DF plan workspace requirements without allocating the DF plan.
    /// If pq_threshold < 0, uses options' SCREENING / INTS_TOLERANCE.
    static CuestDFPlanMemoryEstimate estimate_df_plan_memory(const std::shared_ptr<BasisSet>& primary,
                                                             const std::shared_ptr<BasisSet>& auxiliary,
                                                             Options& options, bool integral_direct = false,
                                                             double pq_threshold = -1.0);
    void set_condition(double condition) { condition_ = condition; }
    void set_cutoff(double cutoff) override;
    void set_do_wK(bool do_wK) override {
        do_wK_ = do_wK;
        do_K_ = do_K_ || do_wK;  // cuEST returns full- and long-range exchange together in K.
    }
    // cuEST folds exact-exchange fractions into the DF/Grid-K integral plan,
    // so changing a fraction after initialize() rebuilds the plan.
    void set_omega_alpha(double alpha) override;
    void set_omega_beta(double beta) override;
    void set_omega(double omega) override;
    void print_header() const override;

    /// cuEST receives alpha, beta and omega with the DF integral plan, so the K
    /// it returns already carries the functional's exchange coefficients and
    /// the long-range term.  See JK::exchange_is_prescaled().
    bool exchange_is_prescaled() const override { return true; }

    /// Is K built by numerical-grid exchange (CUEST_K_BUILD GRID) rather than DF?
    bool uses_gridk() const { return gridk_; }
    /// Is J built by integral-direct four-center Coulomb (CUEST_J_BUILD DIRECT) rather than DF?
    bool uses_directj() const { return directj_; }
    bool has_initialized_plan() const { return initialized_; }

    bool matches_fragment_plan(const std::shared_ptr<BasisSet>& primary,
                               const std::shared_ptr<BasisSet>& auxiliary) const;
    void with_fragment_task(bool exchange, const std::function<void(JK&)>& visit);
    /// For each (a,b), dot the two fitted orbital-pair factors over the auxiliary index.
    SharedMatrix df_pair_dots(const SharedMatrix& left1, const SharedMatrix& right1,
                              const SharedMatrix& left2, const SharedMatrix& right2);

    cuestDFIntPlan_t cuest_df_plan() { return df_ ? df_->plan : nullptr; }
};

#endif // USING_cuEST
} // namespace psi
#endif // CUESTJK_H
