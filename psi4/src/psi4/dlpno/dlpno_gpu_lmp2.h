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

#ifndef PSI4_SRC_PSI4_DLPNO_DLPNO_GPU_LMP2_H_
#define PSI4_SRC_PSI4_DLPNO_DLPNO_GPU_LMP2_H_

#ifdef USING_cuEST

#include "psi4/libmints/typedefs.h"

#include <cstddef>
#include <memory>
#include <utility>
#include <vector>

namespace psi {

class Options;

namespace dlpno {

struct DlpnoGpuLmp2Result {
    double e_lmp2 = 0.0;
    double e_lmp2_os = 0.0;
    double e_lmp2_ss = 0.0;
    int iterations = 0;
};

/**
 * GPU-accelerated PNO overlap builder and iterative LMP2 solver for standalone DLPNO-MP2.
 *
 * Exploits exact i <= j pair symmetry (R_{ji} = R_{ij}^T, T_{ji} = T_{ij}^T),
 * computes PNO overlaps via chunked S_pao * X_pno GEMMs + coalesced gather +
 * cublasDgemmGroupedBatched, and keeps overlaps and pair amplitudes resident on GPU
 * across LMP2 iterations when within the configured DLPNO_GPU_MEMORY_MB budget
 * (automatically falling back to pinned host streaming of overlaps when tight).
 */
class DlpnoGpuLmp2 {
   public:
    DlpnoGpuLmp2();
    ~DlpnoGpuLmp2() noexcept;

    DlpnoGpuLmp2(const DlpnoGpuLmp2&) = delete;
    DlpnoGpuLmp2& operator=(const DlpnoGpuLmp2&) = delete;

    void compute_pno_overlaps(
        int naocc,
        const SharedMatrix& S_pao,
        const SharedMatrix& F_lmo,
        const std::vector<std::pair<int, int>>& ij_to_i_j,
        const std::vector<std::vector<int>>& i_j_to_ij,
        const std::vector<int>& ij_to_ji,
        const std::vector<std::vector<int>>& lmopair_to_paos,
        const std::vector<SharedMatrix>& X_pno,
        const std::vector<int>& n_pno,
        Options& options);

    DlpnoGpuLmp2Result solve_lmp2(
        const SharedMatrix& F_lmo,
        const std::vector<std::pair<int, int>>& ij_to_i_j,
        const std::vector<int>& ij_to_ji,
        const std::vector<SharedMatrix>& K_iajb,
        std::vector<SharedMatrix>& T_iajb,
        std::vector<SharedMatrix>& Tt_iajb,
        const std::vector<SharedVector>& e_pno,
        const std::vector<int>& n_pno,
        Options& options,
        double e_conv_override = -1.0,
        double r_conv_override = -1.0);

    void release() noexcept;

   private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

struct DlpnoGpuDeviceOverlaps {
    size_t already_held_bytes = 0;  // Input: VRAM already held by caller (accounted against DLPNO_GPU_MEMORY_MB)
    double* d_S_pno = nullptr;      // Output: owned cudaMalloc buffer [total_elems] (row-major per unique_u_edge)
    size_t total_elems = 0;
    std::vector<size_t> ovl_off;
    std::vector<int> ovl_nrow;
    std::vector<int> ovl_ncol;
};

/**
 * Compute arbitrary deduplicated PNO overlap matrices S(u, v) = X_pno[u]^T * S_pao * X_pno[v]
 * on GPU using the chunked S_pao * X GEMM + coalesced gather + tiled {16, 24, 32} / cuBLAS engine.
 * unique_u_edges[e] = {u, v} indexes into unique_pairs (canonical i <= j pair indices).
 * If out_device_overlaps != nullptr and the full flat S_pno buffer fits within the GPU budget,
 * packs row-major overlaps directly into out_device_overlaps->d_S_pno with zero D2H and leaves
 * out_overlaps empty; otherwise populates host out_overlaps[e].
 */
void compute_pno_overlaps_batch_gpu(
    const SharedMatrix& S_pao,
    const std::vector<int>& unique_pairs,
    const std::vector<std::vector<int>>& lmopair_to_paos,
    const std::vector<SharedMatrix>& X_pno,
    const std::vector<int>& n_pno,
    const std::vector<std::pair<int, int>>& unique_u_edges,
    Options& options,
    std::vector<SharedMatrix>& out_overlaps,
    DlpnoGpuDeviceOverlaps* out_device_overlaps = nullptr);

struct DoiBlockSpan {
    int npts = 0;        // number of points in this grid block
    int nbf_blk = 0;     // number of active AOs in this grid block
    size_t phi_off = 0;  // offset in h_phi_packed (row-major [npts, nbf_blk])
    int pts_off = 0;     // point offset in [0, chunk_pts)
    int bf_off = 0;      // offset in h_bf_map
};

/**
 * GPU-accelerated Differential Overlap Integral (DOI) quadrature accumulator:
 *   DOI_ij(i, j) = sqrt( sum_p w_p * phi_lmo(p, i)^2 * phi_lmo(p, j)^2 )
 *   DOI_iu(i, u) = sqrt( sum_p w_p * phi_lmo(p, i)^2 * phi_pao(p, u)^2 )
 *   DOI_uv(u, v) = sqrt( sum_p w_p * phi_pao(p, u)^2 * phi_pao(p, v)^2 )  (if need_uv)
 *
 * Host OpenMP threads evaluate AO values per grid block into compact chunks;
 * GPU handles coalesced C_lmo/C_pao row gather, grouped-batched AO->LMO/PAO projections,
 * fused square+weight scaling, and dense cuBLAS accumulation within DLPNO_GPU_MEMORY_MB.
 */
class DlpnoGpuDoi {
   public:
    DlpnoGpuDoi(const SharedMatrix& C_lmo, const SharedMatrix& C_pao, bool need_uv, Options& options);
    ~DlpnoGpuDoi() noexcept;

    DlpnoGpuDoi(const DlpnoGpuDoi&) = delete;
    DlpnoGpuDoi& operator=(const DlpnoGpuDoi&) = delete;

    size_t chunk_budget_bytes() const;

    void accumulate_chunk(
        const std::vector<DoiBlockSpan>& blocks,
        const double* h_phi_packed,
        size_t phi_elems,
        const double* h_w_packed,
        int chunk_pts,
        const int* h_bf_map,
        int total_bf_entries);

    void finalize(SharedMatrix& DOI_ij, SharedMatrix& DOI_iu, SharedMatrix& DOI_uv);

   private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace dlpno
}  // namespace psi

#endif  // USING_cuEST

#endif  // PSI4_SRC_PSI4_DLPNO_DLPNO_GPU_LMP2_H_
