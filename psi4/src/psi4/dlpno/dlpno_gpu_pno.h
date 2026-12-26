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

#ifndef PSI4_SRC_PSI4_DLPNO_DLPNO_GPU_PNO_H_
#define PSI4_SRC_PSI4_DLPNO_DLPNO_GPU_PNO_H_

#ifdef USING_cuEST

#include "psi4/libmints/typedefs.h"

#include <cstddef>
#include <memory>
#include <utility>
#include <vector>

namespace psi {

class BasisSet;
class Options;

namespace dlpno {

struct DlpnoGpuPnoOutput {
    double de_pno_total = 0.0;
    double de_pno_total_os = 0.0;
    double de_pno_total_ss = 0.0;
    std::vector<double> e_ijs_init;  // [n_lmo_pairs] SC-LMP2 pair energies before PNO truncation
};

struct DlpnoGpuPnoCriteria {
    bool sc_only = false;              // Stop after SC-LMP2 pair energies (CCSD crude prescreening)
    bool ccsd_mode = false;            // Scale D_ij by 0.5 for i == j and enforce CCSD truncation criteria
    double t_cut_pno_diag_scale = 1.0; // Multiplier on t_cut_pno for diagonal pairs i == j
    double t_cut_trace = 0.0;          // Trace recovery threshold (CCSD T_CUT_TRACE_MP2)
    double t_cut_energy = 0.0;         // Energy recovery threshold (CCSD T_CUT_ENERGY_MP2)
    int min_pnos_floor = 0;            // Minimum retained PNOs after truncation (1 for CCSD, 0 for MP2)
    std::vector<double>* occ_pno_out = nullptr;
    std::vector<double>* trace_pno_out = nullptr;
    std::vector<double>* e_ratio_pno_out = nullptr;
};

/**
 * RAII device-resident unfitted (Q | i u) tensor stored as row-major [naocc, naux, nbf].
 * Populated directly on GPU by compute_qia_cuest() when GPU-to-GPU handoff fits within the
 * memory budget, avoiding host qia_ allocation, D2H scatter, host gather, and H2D re-upload.
 */
class DlpnoGpuQia {
   public:
    DlpnoGpuQia(size_t naocc, size_t naux, size_t nbf);
    ~DlpnoGpuQia() noexcept;

    DlpnoGpuQia(const DlpnoGpuQia&) = delete;
    DlpnoGpuQia& operator=(const DlpnoGpuQia&) = delete;

    // Transpose-scatter a DFMO tile d_R[naux, n_i, nbf] -> d_qia[i_start..i_start+n_i-1, naux, nbf].
    void scatter_tile_from_device(const double* d_R_tile, size_t i_start, size_t n_i);

    // Scatter GPU-resident dense [naocc, naux, nbf] into host sparse qia[q](i_local, u_local).
    // Returns total sparse doubles populated.
    size_t scatter_to_host_sparse(
        const std::vector<int>& q_to_center,
        const std::vector<std::vector<int>>& riatom_to_lmos_ext,
        const std::vector<std::vector<int>>& riatom_to_lmos_ext_dense,
        const std::vector<std::vector<int>>& riatom_to_paos_ext,
        std::vector<SharedMatrix>& qia_out) const;

    double* data() const noexcept;
    size_t naocc() const noexcept;
    size_t naux() const noexcept;
    size_t nbf() const noexcept;
    size_t bytes() const noexcept;
    void release() noexcept;

   private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

/**
 * Size-bucketed batched GPU implementation of DLPNO::pno_transform() for standalone DLPNO-MP2.
 *
 * Uses P-primary buckets (sorted by naux_u) for high SM occupancy:
 *   1. Gathers i_qa, j_qa (from GPU-resident DlpnoGpuQia when available, else unit-stride pinned host gather),
 *      solves J_ij * Y = i_qa via cusolverDnDpotrfBatched + 2x right-side cublasDtrsmBatched, forms K_pao.
 *   2. Performs GPU batched pivoted Cholesky PAO orthogonalization (matching Psi4 PartialCholesky)
 *      to eliminate S_pao eigensolve and shrink subsequent stages to compact C x C (max_n_can <= P).
 *   3. Canonicalizes F_orth via TRSM + cusolverDnXsyevBatched, forms T_pao/Tt_pao/D_ij, diagonalizes D_ij,
 *      truncates at T_CUT_PNO, canonicalizes Q x Q PNOs (using diagonal F_pao_can = diag(e_pao)), and transforms
 *      K_pno, T_pno, and X_pno (computing Tt_pno energy directly without redundant GEMMs).
 */
DlpnoGpuPnoOutput pno_transform_gpu(
    const std::shared_ptr<BasisSet>& basisset,
    const std::shared_ptr<BasisSet>& ribasis,
    const SharedMatrix& full_metric,
    const SharedMatrix& S_pao,
    const SharedMatrix& F_pao,
    const SharedMatrix& F_lmo,
    const std::vector<SharedMatrix>& qia,
    const DlpnoGpuQia* gpu_qia,
    const std::vector<std::pair<int, int>>& ij_to_i_j,
    const std::vector<int>& ij_to_ji,
    const std::vector<std::vector<int>>& lmopair_to_paos,
    const std::vector<std::vector<int>>& lmopair_to_ribfs,
    const std::vector<std::vector<int>>& riatom_to_lmos_ext_dense,
    const std::vector<std::vector<int>>& riatom_to_paos_ext_dense,
    int ncore,
    double t_cut_pno,
    double t_cut_pno_core_scale,
    Options& options,
    std::vector<SharedMatrix>& K_iajb,
    std::vector<SharedMatrix>& T_iajb,
    std::vector<SharedMatrix>& Tt_iajb,
    std::vector<SharedMatrix>& X_pno,
    std::vector<SharedVector>& e_pno,
    std::vector<int>& n_pno,
    std::vector<double>& de_pno,
    std::vector<double>& de_pno_os,
    std::vector<double>& de_pno_ss,
    const DlpnoGpuPnoCriteria& criteria = DlpnoGpuPnoCriteria{});

// Gather DOI_uv-screened (u, v) pairs from dense DFMO tile d_R_tile[naux, n_u, nbf]
// into compact per-q output d_compact_out on GPU (one block per auxiliary function q).
void gather_qab_tile_from_device(
    int naux,
    int n_u,
    int nbf,
    const double* d_R_tile,
    const int* d_q_to_center,
    const int* d_center_pair_off,
    const int* d_center_pair_cnt,
    const int* d_pair_u_local,
    const int* d_pair_v,
    const size_t* d_q_out_off,
    double* d_compact_out);

// Gather selected rows of row-major [*, ncols] d_src -> row-major [n_rows, ncols] d_dst on stream_handle.
void gather_rows_from_device(
    int n_rows,
    int ncols,
    const int* d_row_indices,
    const double* d_src,
    double* d_dst);

// Gather selected columns of symmetric col-major [naux, naux] d_Jhalf -> col-major [naux, n_q] d_Jhalf_sub on stream_handle.
void gather_jhalf_cols_from_device(
    int n_q,
    int naux,
    const int* d_q_indices,
    const double* d_Jhalf,
    double* d_Jhalf_sub);

}  // namespace dlpno
}  // namespace psi

#endif  // USING_cuEST

#endif  // PSI4_SRC_PSI4_DLPNO_DLPNO_GPU_PNO_H_
