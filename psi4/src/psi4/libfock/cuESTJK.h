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
#include <memory>
#endif

namespace psi {

class BasisSet;
class Options;
class DFTGrid;

#ifdef USING_cuEST

class PSI_API cuESTJK : public JK {
   protected:
    Options& options_;

    std::shared_ptr<BasisSet> auxiliary_;

    double condition_;
    double pq_threshold_;
    uint64_t dfk_slices_;
    uint64_t dfk_moduli_;

    std::vector<std::shared_ptr<cuest_split::DFPlan>> df_;
    cuest_split::Operations coulomb_, grid_, raw_shards_;
    struct DFBlocks;
    std::shared_ptr<DFBlocks> blocks_;
    bool initialize_df_blocks(int count);
    void compute_df_blocks();
    /// Free the integrals for a gradient that needs the memory. The next build or plan computes them again.
    void release_integrals();
    void restore_integrals();
    bool released_ = false;
    struct DFOccupied;
    std::shared_ptr<DFOccupied> occupied_;
    /// Whether the devices share one set of fitted integrals instead of holding a full plan each
    bool pools_df_integrals() const;
    /// Whether the devices make the density from the orbitals and the host forms D in the meantime
    bool forms_density_later() const;
    void initialize_df_occupied(int count);
    std::shared_ptr<cuest_split::DFPlan> make_df_plan(std::shared_ptr<cuest_split::Pairs> pairs) const;
    void compute_df_occupied();
    /// J and K from one full DF plan on one device
    void compute_df_one_device();
    cuestDFSymmetricExchangeComputeParameters_t cuest_exchange_compute_params_ = nullptr;
    cuestDFNonsymmetricExchangeComputeParameters_t cuest_nonsymmetric_exchange_compute_params_ = nullptr;
    bool gridk_ = false, directj_ = false;

    std::string name() override { return "cuESTJK"; }
    size_t memory_estimate() override;
    bool C1() const override { return true; }
    /// Leaves D_ to compute_df_occupied when that function builds J and K
    void compute_D() override;
    void preiterations() override;
    void compute_JK() override;
    void postiterations() override;

    void destroy_cuest_objects();

   public:
    cuESTJK(std::shared_ptr<BasisSet> primary, std::shared_ptr<BasisSet> auxiliary, Options& options);
    ~cuESTJK() override;

    void set_condition(double condition) { condition_ = condition; }
    void set_do_wK(bool do_wK) override {
        do_wK_ = do_wK;
        do_K_ = do_K_ || do_wK;  // cuEST returns full- and long-range exchange together in K.
    }
    void print_header() const override;

    /// cuEST receives alpha, beta and omega with the DF integral plan, so the K
    /// it returns already carries the functional's exchange coefficients and
    /// the long-range term.  See JK::exchange_is_prescaled().
    bool exchange_is_prescaled() const override { return true; }

    /// Is K built by numerical-grid exchange (CUEST_K_BUILD GRID) rather than DF?
    bool uses_gridk() const { return gridk_; }
    /// Is J built by integral-direct four-center Coulomb (CUEST_J_BUILD DIRECT) rather than DF?
    bool uses_directj() const { return directj_; }

    cuestDFIntPlan_t cuest_df_plan();
    /// Gradient of tr(D J[D]) / 2 + scale * sum_s sum_ij (i_s j_s|i_s j_s) at fixed orbitals from all devices. The
    /// exchange operator is that of the functional. Returns nothing where cuEST should differentiate cuest_df_plan
    /// instead: on a single device, unless the caller asks for it, and for shells or metrics that this does not support.
    SharedMatrix shared_gradient(const Matrix& density, const std::vector<SharedMatrix>& occupied, double scale,
                                 bool one_device = false);
    /// Fitted auxiliary rows on each device in the auxiliary partition
    std::vector<int> df_block_sizes() const;
    /// Pairs of orbital functions for which the auxiliary partition stores integrals
    size_t df_stored_pairs() const;
    /// AUXILIARY, OCCUPIED, or empty when a single device builds J and K
    std::string df_partition() const;
};

#endif // USING_cuEST
} // namespace psi
#endif // CUESTJK_H
