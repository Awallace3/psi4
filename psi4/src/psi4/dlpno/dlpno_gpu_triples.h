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

#ifndef PSI4_SRC_PSI4_DLPNO_DLPNO_GPU_TRIPLES_H_
#define PSI4_SRC_PSI4_DLPNO_DLPNO_GPU_TRIPLES_H_

#ifdef USING_cuEST

#include "psi4/libmints/typedefs.h"

#include <cstdint>
#include <memory>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

namespace psi {

class BasisSet;
class Options;
class PSIO;

namespace dlpno {

class DlpnoDirectQabStreamer;

struct DlpnoGpuTriplesInitArgs {
    const std::shared_ptr<BasisSet>& basisset;
    const std::shared_ptr<BasisSet>& ribasis;
    int natom;
    int naocc;
    Options& options;

    const SharedMatrix& full_metric;
    const SharedMatrix& S_pao;
    const SharedMatrix& F_pao;
    const SharedMatrix& F_lmo;

    const std::vector<SharedMatrix>& qij;
    const std::vector<SharedMatrix>& qia;
    const std::vector<SharedMatrix>& qab;
    const std::vector<std::vector<int>>& riatom_to_lmos_ext;
    const std::vector<std::vector<int>>& riatom_to_paos_ext;
    const std::vector<std::vector<int>>& riatom_to_lmos_ext_dense;
    const std::vector<std::vector<int>>& riatom_to_paos_ext_dense;
    const std::vector<std::vector<int>>& riatom_to_pao_pairs_compact;

    const std::vector<std::pair<int, int>>& ij_to_i_j;
    const std::vector<std::vector<int>>& i_j_to_ij;
    const std::vector<int>& ij_to_ji;
    const std::vector<std::vector<int>>& lmopair_to_paos;
    const std::vector<SharedMatrix>& X_pno;
    const std::vector<int>& n_pno;
    const std::vector<SharedMatrix>& T_ia;
    const std::vector<SharedMatrix>& T_iajb;
    const std::vector<SharedMatrix>& Tt_iajb;
};

struct DlpnoGpuTnoArgs {
    double t_cut_tno;
    int min_tnos;
    double s_cut;
    Options& options;
    size_t extra_held_bytes = 0;

    const std::vector<std::tuple<int, int, int>>& ijk_to_i_j_k;
    const std::vector<std::vector<int>>& lmotriplet_to_paos;
    const std::vector<double>& tno_scale;

    // Outputs
    std::vector<SharedMatrix>& X_tno;
    std::vector<SharedVector>& e_tno;
    std::vector<int>& n_tno;
};

struct DlpnoGpuT0Args {
    bool save_memory;
    bool write_intermediates;
    bool write_amplitudes;
    Options& options;
    const std::shared_ptr<PSIO>& psio;

    const std::vector<std::tuple<int, int, int>>& ijk_to_i_j_k;
    const std::vector<std::vector<int>>& lmotriplet_to_ribfs;
    const std::vector<std::vector<int>>& lmotriplet_to_lmos;
    const std::vector<std::vector<int>>& lmotriplet_to_paos;
    std::vector<SharedMatrix>& X_tno;
    std::vector<SharedVector>& e_tno;
    const std::vector<int>& n_tno;

    // Host fallback DF inputs (used if df_on_gpu == false under tight DLPNO_GPU_MEMORY_MB)
    const std::vector<SharedMatrix>& qij;
    const std::vector<SharedMatrix>& qia;
    const std::vector<SharedMatrix>& qab;
    const std::vector<std::vector<int>>& riatom_to_lmos_ext_dense;
    const std::vector<std::vector<int>>& riatom_to_paos_ext_dense;
    const std::vector<std::vector<int>>& riatom_to_pao_pairs_compact;

    // Outputs
    std::vector<double>& e_ijk;
    std::vector<SharedMatrix>& W_iajbkc;
    std::vector<SharedMatrix>& V_iajbkc;
    std::vector<SharedMatrix>& T_iajbkc;
    std::vector<int>& fallback_triplets;  // triplets where batched Cholesky was non-SPD (normally empty)

    // Optional integral-direct qab_-free streamer (Stage 3; nullptr => stored qab_ path).
    DlpnoDirectQabStreamer* direct_qab_streamer = nullptr;
};

struct DlpnoGpuTriplesIterArgs {
    int naocc;
    Options& options;
    const SharedMatrix& F_lmo;
    const std::vector<std::tuple<int, int, int>>& ijk_to_i_j_k;
    const std::unordered_map<int64_t, int>& i_j_k_to_ijk;
    const std::vector<std::vector<int>>& lmotriplet_to_paos;
    const std::vector<int>& n_tno;

    // In/Out (entry: Pass-3 (T0) energies; exit: converged (T) energies)
    std::vector<double>& e_ijk;
};

/**
 * Persistent GPU state shared across all DLPNO-CCSD(T) stages:
 *   - 3x tno_transform() passes (prescreening, T0, full iterative (T))
 *   - 3x compute_lccsd_t0() passes
 *   - lccsd_t_iterations() (Phase 4B)
 *
 * Caches static full_metric, S_pao, F_pao, X_pno, T1, T2, precomputed pair densities D_pair,
 * precomputed G_pno[u] = X_pno[u]^T * S_pao[paos_u, :], and (when budget permits) sparse DF
 * arrays (qij, qia, qab) once on GPU with RAII cleanup.
 */
class DlpnoGpuTriplesState {
   public:
    DlpnoGpuTriplesState();
    ~DlpnoGpuTriplesState() noexcept;

    DlpnoGpuTriplesState(const DlpnoGpuTriplesState&) = delete;
    DlpnoGpuTriplesState& operator=(const DlpnoGpuTriplesState&) = delete;

    void release() noexcept;

    void tno_transform_gpu(DlpnoGpuTnoArgs& args);
    double compute_lccsd_t0_gpu(DlpnoGpuT0Args& args);

    bool has_gpu_iter_state() const noexcept;
    void upload_fallback_triplet_wvt(int ijk, const SharedMatrix& W, const SharedMatrix& V, const SharedMatrix& T);
    double lccsd_t_iterations_gpu(DlpnoGpuTriplesIterArgs& args);

    struct Impl;
    std::unique_ptr<Impl> impl_;
};

std::unique_ptr<DlpnoGpuTriplesState> init_triples_gpu_state(const DlpnoGpuTriplesInitArgs& args);

}  // namespace dlpno
}  // namespace psi

#endif  // USING_cuEST

#endif  // PSI4_SRC_PSI4_DLPNO_DLPNO_GPU_TRIPLES_H_
