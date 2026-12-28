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
#include <functional>
#include <memory>
#include <vector>

#include <cuest.h>

#include "psi4/libfock/cuESTCommon.h"
#include "psi4/libmints/typedefs.h"

namespace psi {

class BasisSet;
class Options;

namespace cuest_moints {

/**
 * Query peak device bytes (including already held_bytes) required by
 * compute_metric_power_gpu() to form J^{power} for an naux x naux metric.
 */
size_t query_metric_power_peak_bytes(size_t naux, size_t held_bytes = 0);

/**
 * Form J^{power} (e.g. power = +0.5 for unfitting, -0.5 for global fitting) on GPU
 * from a host symmetric Coulomb metric matrix into caller-owned device buffer d_out
 * (naux * naux doubles, symmetric).
 *
 * Eigenvalues <= condition * lambda_max (or <= 0) are dropped to match cuEST's
 * MATRIXPOWER relative conditioning. Falls back to host LAPACK diagonalization if
 * cusolverDnDsyevd fails to converge. Returns the number of dropped eigenvalues.
 */
int compute_metric_power_gpu(const SharedMatrix& metric, double power, double condition, size_t held_bytes,
                             size_t budget, size_t free_bytes, double* d_out, bool print_mem_row = true);

/**
 * Build the un-inverted two-center Coulomb metric J_{PQ} = (P|Q) for auxiliary.
 */
SharedMatrix compute_coulomb_metric(std::shared_ptr<BasisSet> auxiliary);

}  // namespace cuest_moints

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
                size_t max_device_bytes = 0, double pq_threshold_override = -1.0);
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
    bool try_query_3c_ints_workspace(const std::vector<uint64_t>& nleft, const std::vector<uint64_t>& nright,
                                     size_t variable_device_bytes, cuestWorkspaceDescriptor_t* out_desc) const;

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

/**
 * RI-atom Q-chunked stored (direct=false) GPU density-fitted MO integrals via cuEST.
 *
 * Avoids the O(N_pq * N_aux) internal scratch and high-AM limitations of cuEST's
 * full-basis integral-direct DFMO path by partitioning auxiliary atoms into disjoint
 * chunks [atom_beg, atom_end), building a stored (direct=false) DF plan per chunk
 * (placing one tightest s-shell on each inactive atom to satisfy cuEST's center layout),
 * and unfitting each chunk with its exact SPD submetric J_chunk^{+1/2}[act, :] on GPU.
 *
 * Consumers can either:
 *   - Stream exact raw 3-center MO slabs R(Q_act | l r) on device via stream_raw_3c_ints()
 *     (used by local/sparse methods such as DLPNO without materializing the global metric inverse), or
 *   - Accumulate globally fitted 3-index MO integrals B_global(P | l r) =
 *     sum_c J_full^{-1/2}[P, Q_act^(c)] R(Q_act^(c) | l r) via compute_global_fitted_3c_ints()
 *     (for canonical DF-MP2 / DF-CCSD / SAPT workflows).
 */
class cuESTQChunkedMOInts {
   public:
    struct Stats {
        size_t n_chunks = 0;
        size_t total_tiles = 0;
        size_t max_chunk_naux = 0;
        int dropped_metric_eigs = 0;
        double plan_s = 0.0;
        double metric_s = 0.0;
        double transform_s = 0.0;
        double unfit_s = 0.0;
        double callback_s = 0.0;
    };

    struct RawSlabView {
        const double* d_raw = nullptr;         ///< Device buffer [n_active_q, n_left_slab, n_right], row-major
        const int* active_global_q = nullptr;  ///< Host array of length n_active_q: global RI function indices
        size_t n_active_q = 0;
        int active_atom_beg = 0;               ///< Active RI atom range [active_atom_beg, active_atom_end)
        int active_atom_end = 0;
        size_t left_start = 0;                 ///< Global left orbital offset of this slab
        size_t n_left_slab = 0;                ///< Number of left orbitals in this slab
        size_t n_right = 0;                    ///< Number of right orbitals
    };

    struct Raw3cRequest {
        size_t n_left = 0;
        size_t n_right = 0;
        const double* d_Cleft = nullptr;   ///< Device buffer [n_left, nbf], row-major
        const double* d_Cright = nullptr;  ///< Device buffer [n_right, nbf], row-major
        /// Optional extra device bytes reserved for callback buffers:
        /// (active_atom_beg, active_atom_end, n_left_tile, n_left_slab) -> bytes.
        std::function<size_t(int, int, size_t, size_t)> extra_device_bytes_fn;
        /// Optional predicate to skip an entire left-orbital tile with no needed entries:
        /// (active_atom_beg, active_atom_end, left_start, n_left_tile) -> true to skip.
        std::function<bool(int, int, size_t, size_t)> skip_left_tile_fn;
        /// Callback invoked on stream_handle for each active-Q raw slab.
        std::function<void(const RawSlabView&)> on_slab;
    };

   protected:
    std::shared_ptr<BasisSet> primary_;
    std::shared_ptr<BasisSet> auxiliary_;
    SharedMatrix full_metric_;

    double pq_threshold_;
    double condition_;
    bool mixed_precision_;
    size_t max_device_bytes_;
    size_t max_chunk_atoms_;
    size_t persistent_device_bytes_ = 0;

    cuestAOBasis_t cuest_primary_basis_ = nullptr;
    cuestAOPairList_t cuest_pair_list_ = nullptr;
    cuest_common::WorkspacePtr cuest_pair_list_ws_;
    std::vector<int> dummy_shell_per_atom_;

    void common_init();
    void destroy_cuest_objects() noexcept;

   public:
    cuESTQChunkedMOInts(std::shared_ptr<BasisSet> primary, std::shared_ptr<BasisSet> auxiliary, Options& options,
                        SharedMatrix full_metric = nullptr, size_t max_device_bytes = 0,
                        double pq_threshold_override = -1.0, size_t max_chunk_atoms = 0);
    ~cuESTQChunkedMOInts() noexcept;

    cuESTQChunkedMOInts(const cuESTQChunkedMOInts&) = delete;
    cuESTQChunkedMOInts& operator=(const cuESTQChunkedMOInts&) = delete;

    size_t persistent_device_bytes() const { return persistent_device_bytes_; }
    const SharedMatrix& full_metric() const { return full_metric_; }

    /**
     * Stream exact unfitted 3-center MO integrals R(Q_act | l r) for one or more (left, right)
     * transforms, reusing each RI-atom chunk's stored DF plan and J_chunk^{+1/2} across all requests.
     */
    void stream_raw_3c_ints(const std::vector<Raw3cRequest>& requests, size_t caller_held_bytes = 0,
                            Stats* stats = nullptr);

    void stream_raw_3c_ints(const Raw3cRequest& request, size_t caller_held_bytes = 0, Stats* stats = nullptr);

    /**
     * Compute globally fitted 3-index MO integrals B_global(P | l r) =
     * sum_Q J_full^{-1/2}[P, Q] R(Q | l r) into caller-owned device buffer d_out
     * of shape [naux, n_left, n_right] (row-major, matching cuESTMOInts::compute_3c_ints).
     *
     * d_Jinv_full: optional caller-owned device [naux, naux] global J_full^{-1/2};
     *              if null, computed on GPU for this call.
     */
    void compute_global_fitted_3c_ints(size_t n_left, size_t n_right, const double* d_Cleft, const double* d_Cright,
                                       double* d_out, size_t caller_held_bytes = 0, const double* d_Jinv_full = nullptr,
                                       Stats* stats = nullptr);
};

}  // namespace psi

#endif  // USING_cuEST
#endif  // THREE_INDEX_CUESTMOINTS_H
