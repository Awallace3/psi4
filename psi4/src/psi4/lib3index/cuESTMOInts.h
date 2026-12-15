/*
 * @BEGIN LICENSE
 *
 * Psi4: an open-source quantum chemistry software package
 *
 * Copyright (c) 2007-2026 The Psi4 Developers.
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

#ifndef THREE_INDEX_CUESTMOINTS_H
#define THREE_INDEX_CUESTMOINTS_H

#ifdef USING_cuEST

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include <cuest.h>

#include "psi4/libfock/cuESTCommon.h"
#include "psi4/libmints/typedefs.h"

namespace psi {

class BasisSet;
class Options;

/**
 * GPU density-fitted MO integrals via cuEST.
 *
 * Owns the cuEST AO pair list and DF integral plan built from the given
 * (primary, auxiliary) pair. The auxiliary basis decides what the integrals
 * are, so pass the basis for the method (e.g. DF_BASIS_MP2), not the SCF's.
 *
 * The cuestAOBasis_t handles themselves are owned by the BasisSet objects,
 * which this class keeps alive.
 */
class cuESTMOInts {
   protected:
    std::shared_ptr<BasisSet> primary_;
    std::shared_ptr<BasisSet> auxiliary_;

    int slot_;
    const cuest_common::DeviceContext& ctx_;
    double pq_threshold_;
    double condition_;
    int32_t integral_direct_;
    bool mixed_precision_;
    size_t max_device_bytes_;
    size_t persistent_device_bytes_ = 0;

    cuestAOBasis_t cuest_primary_basis_ = nullptr;
    cuestAOBasis_t cuest_auxiliary_basis_ = nullptr;
    cuestAOPairList_t cuest_pair_list_ = nullptr;
    cuestDFIntPlan_t cuest_df_plan_ = nullptr;

    cuest_common::WorkspacePtr cuest_pair_list_ws_;
    cuest_common::WorkspacePtr cuest_dfint_plan_ws_;

    void common_init();
    void destroy_cuest_objects() noexcept;

   public:
    cuESTMOInts(std::shared_ptr<BasisSet> primary, std::shared_ptr<BasisSet> auxiliary, Options& options,
                size_t max_device_bytes = 0, double pq_threshold_override = -1.0, int slot = 0);
    /// Transform host row-major [orbital, AO] coefficients on independent slots.
    /// Write the assembled [Q, left, right] tensor to the caller's slot-zero device buffer.
    static void compute_sharded(std::shared_ptr<BasisSet> primary, std::shared_ptr<BasisSet> auxiliary,
                                Options& options, size_t nleft, size_t nright, const double* left,
                                const double* right, double* d_out);
    ~cuESTMOInts() noexcept;

    cuESTMOInts(const cuESTMOInts&) = delete;
    cuESTMOInts& operator=(const cuESTMOInts&) = delete;

    size_t persistent_device_bytes() const { return persistent_device_bytes_; }
    bool integral_direct() const { return integral_direct_ != 0; }

    /**
     * Query the temporary workspace needed by compute_3c_ints() for the given
     * orbital tile counts and variable internal scratch budget.
     */
    cuestWorkspaceDescriptor_t query_3c_ints_workspace(const std::vector<uint64_t>& nleft,
                                                       const std::vector<uint64_t>& nright,
                                                       size_t variable_device_bytes) const;

    /**
     * Non-throwing workspace probe for tile-budget negotiation. Returns false
     * if cuEST rejects the requested variable buffer size; still throws on
     * handle/plan/unrecoverable cuEST errors.
     */
    bool try_query_3c_ints_workspace(const std::vector<uint64_t>& nleft,
                                     const std::vector<uint64_t>& nright,
                                     size_t variable_device_bytes,
                                     cuestWorkspaceDescriptor_t* out_desc) const;

    /**
     * Fitted 3-index MO integrals B(Q|lr) = sum_mn B(Q|mn) C_ml C_nr for each (left, right) pair.
     *
     * nleft / nright:     number of left / right orbitals of each pair.
     * d_Cleft / d_Cright: DEVICE buffers of the concatenated coefficient matrices, each [nmo, nbf].
     * d_out:              caller-owned DEVICE buffer of naux * sum_i nleft[i] * nright[i] doubles,
     *                     one row-major [Q][l][r] tensor per pair, concatenated.
     */
    void compute_3c_ints(const std::vector<uint64_t>& nleft, const std::vector<uint64_t>& nright, const double* d_Cleft,
                         const double* d_Cright, double* d_out);

    void compute_3c_ints(const std::vector<uint64_t>& nleft, const std::vector<uint64_t>& nright, const double* d_Cleft,
                         const double* d_Cright, double* d_out, size_t variable_device_bytes,
                         size_t max_temp_device_bytes = 0);
};

}  // namespace psi

#endif  // USING_cuEST
#endif  // THREE_INDEX_CUESTMOINTS_H
