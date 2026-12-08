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

#ifndef PSI4_SRC_PSI4_DLPNO_DLPNO_GPU_CCSD_H_
#define PSI4_SRC_PSI4_DLPNO_DLPNO_GPU_CCSD_H_

#ifdef USING_cuEST

#include "psi4/libmints/typedefs.h"

#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace psi {

class BasisSet;
class Options;
class PSIO;

namespace dlpno {

struct DlpnoGpuCcsdIntArgs {
    // Global static inputs
    const std::shared_ptr<BasisSet>& basisset;
    const std::shared_ptr<BasisSet>& ribasis;
    int natom;
    int naocc;
    const SharedMatrix& full_metric;
    const std::vector<SharedMatrix>& qij;
    const std::vector<SharedMatrix>& qia;
    const std::vector<SharedMatrix>& qab;
    const std::vector<std::vector<int>>& riatom_to_lmos_ext;
    const std::vector<std::vector<int>>& riatom_to_paos_ext;
    const std::vector<std::vector<int>>& riatom_to_lmos_ext_dense;
    const std::vector<std::vector<int>>& riatom_to_paos_ext_dense;
    const std::vector<std::vector<std::vector<int>>>& riatom_to_pao_pairs_dense;

    // Pair maps and PNOs
    const std::vector<std::pair<int, int>>& ij_to_i_j;
    const std::vector<std::vector<int>>& i_j_to_ij;
    const std::vector<int>& ij_to_ji;
    const std::vector<std::vector<int>>& i_j_to_ij_strong;
    const std::vector<std::vector<int>>& lmo_to_paos;
    const std::vector<std::vector<int>>& lmopair_to_lmos;
    const std::vector<std::vector<int>>& lmopair_to_lmos_dense;
    const std::vector<std::vector<int>>& lmopair_to_paos;
    const std::vector<std::vector<int>>& lmopair_to_ribfs;
    const std::vector<SharedMatrix>& X_pno;
    const std::vector<SharedVector>& e_pno;
    const std::vector<int>& n_pno;
    const std::vector<SharedMatrix>& K_iajb;

    // Options and disk IO
    Options& options;
    bool write_qia_pno;
    bool write_qab_pno;
    std::shared_ptr<PSIO> psio;

    // Outputs
    std::vector<SharedMatrix>& K_mibj;
    std::vector<SharedMatrix>& J_ijmb;
    std::vector<SharedMatrix>& L_mibj;
    std::vector<SharedMatrix>& L_iajb;
    std::vector<std::vector<SharedMatrix>>& J_ikac_non_proj;
    std::vector<std::vector<SharedMatrix>>& K_iakc_non_proj;
    std::vector<SharedMatrix>& K_ivvv;
    std::vector<std::vector<SharedMatrix>>& Qma_ij;
    std::vector<std::vector<SharedMatrix>>& Qab_ij;
    std::vector<SharedMatrix>& i_Qk_ij;
    std::vector<SharedMatrix>& i_Qa_ij;
};

struct DlpnoGpuQHostRefs {
    const std::vector<std::vector<SharedMatrix>>* Qma_ij = nullptr;
    const std::vector<std::vector<SharedMatrix>>* Qab_ij = nullptr;
    const std::vector<SharedMatrix>* i_Qk_ij = nullptr;
    const std::vector<SharedMatrix>* i_Qa_ij = nullptr;
    bool write_qia_pno = false;
    bool write_qab_pno = false;
    std::shared_ptr<PSIO> psio;
};

// Returns effective available GPU VRAM budget (in bytes) respecting DLPNO_GPU_MEMORY_MB
// and any VRAM already held by persistent state (0 if GPU memory query fails).
size_t dlpno_gpu_ccsd_avail_budget(Options& options, size_t already_held_bytes = 0);

// Computes VRAM budget (in bytes) available for persistent packed strong-pair Q-tensors
// while reserving explicit headroom for PNO integral build (ints + DF + workers) and
// GPU LCCSD (ints + low-memory overlaps + amplitudes/DIIS + scratch).
size_t dlpno_gpu_ccsd_q_vram_budget(
    size_t total_gpu_budget,
    size_t static_gpu_bytes,
    size_t ints_total_bytes,
    size_t df_resident_bytes,
    size_t lccsd_solver_reserve_bytes,
    bool write_qia_pno,
    bool write_qab_pno);

struct DlpnoGpuStrongPairRef {
    int ij;
    int ji;
    int i;
    int j;
    int nlmo;
    int npno;
    bool off_diag;
    size_t fkc_off;
    size_t fab_off;
    size_t fai_off;
    size_t beta_off;
    size_t ka_off;
};

/**
 * Persistent GPU state for DLPNO-CCSD LCCSD iterations.
 *
 * When strong-pair 3-index tensors (Qma, Qab, i_Qk, i_Qa) fit inside the GPU memory budget
 * and disk IO is not requested, compute_pno_integrals_gpu() populates them directly via D2D
 * copy (skipping host Qma_ij_/Qab_ij_ SharedMatrix allocations and D2H transfers).
 * Otherwise, every LCCSD Q-tensor contraction streams per strong pair through reusable GPU
 * buffers under DLPNO_GPU_MEMORY_MB.
 */
class DlpnoGpuCcsdState {
   public:
    DlpnoGpuCcsdState();
    ~DlpnoGpuCcsdState() noexcept;

    DlpnoGpuCcsdState(const DlpnoGpuCcsdState&) = delete;
    DlpnoGpuCcsdState& operator=(const DlpnoGpuCcsdState&) = delete;

    bool q_resident() const noexcept;
    bool q_any_gpu() const noexcept;
    bool has_packed_host_q() const noexcept;
    size_t n_gpu_q_pairs() const noexcept;
    size_t n_strong_q_pairs() const noexcept;
    size_t q_resident_bytes() const noexcept;
    size_t q_host_slab_bytes() const noexcept;
    size_t q_work_bytes() const noexcept;
    std::string q_mode_string() const;
    // Fallback materializer if GPU LCCSD declines: unpacks GPU-resident and packed host-slab
    // strong-pair Q-tensors into Psi4 SharedMatrix containers and releases GPU/slab Q storage.
    void materialize_q_to_host(
        std::vector<std::vector<SharedMatrix>>& Qma_ij,
        std::vector<std::vector<SharedMatrix>>& Qab_ij,
        std::vector<SharedMatrix>& i_Qk_ij,
        std::vector<SharedMatrix>& i_Qa_ij);
    void release() noexcept;

    // Attach unique PNO overlap blocks computed by compute_pno_overlaps() for full GPU LCCSD.
    void attach_pno_overlaps(
        const std::vector<std::pair<int, int>>& unique_u_edges,
        const std::vector<SharedMatrix>& unique_ovls,
        const std::vector<int>& pair_to_upair);
    // Zero-copy device-resident PNO overlap handoff (takes ownership of cudaMalloc'd d_S_pno).
    void attach_pno_overlaps_device(
        double* d_S_pno,
        size_t total_elems,
        std::vector<std::pair<int, int>> unique_u_edges,
        std::vector<size_t> ovl_off,
        std::vector<int> ovl_nrow,
        std::vector<int> ovl_ncol,
        std::vector<int> pair_to_upair);
    bool has_attached_overlaps() const noexcept;
    bool has_device_overlaps() const noexcept;
    size_t device_overlaps_bytes() const noexcept;
    void get_attached_overlaps(
        const std::vector<std::pair<int, int>>*& edges_out,
        const std::vector<SharedMatrix>*& ovls_out,
        const std::vector<int>*& pair_to_upair_out) const;
    void get_device_overlaps(
        const double*& d_S_pno_out,
        size_t& total_elems_out,
        const std::vector<std::pair<int, int>>*& edges_out,
        const std::vector<size_t>*& ovl_off_out,
        const std::vector<int>*& ovl_nrow_out,
        const std::vector<int>*& ovl_ncol_out,
        const std::vector<int>*& pair_to_upair_out) const;
    // Fallback materializer if GPU LCCSD declines due to VRAM cap: copies d_S_pno to host and frees device memory.
    void materialize_device_overlaps_to_host(
        std::vector<std::pair<int, int>>& out_edges,
        std::vector<SharedMatrix>& out_unique_ovls,
        std::vector<int>& out_pair_to_upair);
    void clear_attached_overlaps() noexcept;

    // Zero-copy device-resident CCSD PNO integrals handoff (Phase 6C):
    // Keeps K_mibj, J_ijmb, M_iklc, K_ivvv, J_ikac_non_proj, and raw K_iakc_non_proj (converted in-place to 2K-J
    // inside solve_lccsd_gpu) on GPU, avoiding D2H + host SharedMatrix scatter + H2D re-upload.
    bool has_device_integrals() const noexcept;
    size_t device_integrals_bytes() const noexcept;
    void get_device_integrals(
        double*& d_K_mibj_out,
        double*& d_J_ijmb_out,
        double*& d_M_iklc_out,
        double*& d_K_ivvv_out,
        double*& d_J_ikac_out,
        double*& d_2K_m_J_out,
        const std::vector<size_t>*& p_ov_off_out,
        const std::vector<size_t>*& p_ivvv_off_out,
        const std::vector<std::vector<size_t>>*& np_edge_off_out);
    // Fallback materializer if GPU LCCSD declines due to VRAM cap: copies device integrals to host and frees them.
    void materialize_device_integrals_to_host(
        const std::vector<std::pair<int, int>>& ij_to_i_j,
        const std::vector<int>& ij_to_ji,
        const std::vector<std::vector<int>>& i_j_to_ij,
        const std::vector<std::vector<int>>& i_j_to_ij_strong,
        const std::vector<std::vector<int>>& lmopair_to_lmos,
        const std::vector<int>& n_pno,
        std::vector<SharedMatrix>& out_K_mibj,
        std::vector<SharedMatrix>& out_J_ijmb,
        std::vector<SharedMatrix>& out_L_mibj,
        std::vector<SharedMatrix>& out_K_ivvv,
        std::vector<std::vector<SharedMatrix>>& out_J_ikac_non_proj,
        std::vector<std::vector<SharedMatrix>>& out_K_iakc_non_proj);
    void clear_device_integrals() noexcept;

    // Zero-D2H device-to-device Q-tensor methods for full GPU LCCSD solver.
    // Supports BOTH q_resident() == true (pure VRAM) and q_resident() == false (host/disk-streamed via host_q).
    // Optional non-canonical bare Fock blocks (Brueckner orbitals) added to Fkc_bar and Fai_bar on GPU.
    void set_bare_fock_terms(
        const std::vector<SharedMatrix>& Fkc_bar_bare,
        const std::vector<SharedMatrix>& Fai_bar_bare);
    void ensure_device_outputs(
        double*& out_d_Fkc_all,
        double*& out_d_Fab_all,
        double*& out_d_Fai_all,
        double*& out_d_beta_all,
        double*& out_d_KA_all);
    void get_strong_pair_layout(
        std::vector<DlpnoGpuStrongPairRef>& out_refs,
        size_t& tot_fkc,
        size_t& tot_fab,
        size_t& tot_fai,
        size_t& tot_beta,
        size_t& tot_ka) const;
    void t1_ints_device(
        const double* d_T_n_all,
        const std::vector<size_t>& pair_tn_off,
        const DlpnoGpuQHostRefs* host_q = nullptr);
    void t1_fock_q_terms_device(
        const double* d_T_n_all,
        const std::vector<size_t>& pair_tn_off,
        double*& out_d_Fkc_all,
        double*& out_d_Fab_all,
        double*& out_d_Fai_all,
        const DlpnoGpuQHostRefs* host_q = nullptr);
    void compute_beta_device(
        const double* d_T2_all,
        const std::vector<size_t>& pair_t2_off,
        double*& out_d_beta_all,
        const DlpnoGpuQHostRefs* host_q = nullptr);
    void compute_K_and_A_device(
        const double* d_T_n_all,
        const std::vector<size_t>& pair_tn_off,
        const double* d_T2_all,
        const std::vector<size_t>& pair_t2_off,
        double*& out_d_KA_all,
        const DlpnoGpuQHostRefs* host_q = nullptr);

    void t1_ints_gpu(
        const std::vector<SharedMatrix>& T_n_ij,
        const std::vector<std::vector<SharedMatrix>>& Qma_ij,
        const std::vector<std::vector<SharedMatrix>>& Qab_ij,
        const std::vector<SharedMatrix>& i_Qk_ij,
        const std::vector<SharedMatrix>& i_Qa_ij,
        bool write_qia_pno,
        bool write_qab_pno,
        const std::shared_ptr<PSIO>& psio,
        std::vector<SharedMatrix>& i_Qk_t1,
        std::vector<SharedMatrix>& i_Qa_t1);

    void t1_fock_q_terms_gpu(
        const std::vector<SharedMatrix>& T_n_ij,
        const std::vector<std::vector<SharedMatrix>>& Qma_ij,
        const std::vector<std::vector<SharedMatrix>>& Qab_ij,
        const std::vector<SharedMatrix>& i_Qk_ij,
        const std::vector<SharedMatrix>& i_Qa_ij,
        bool write_qia_pno,
        bool write_qab_pno,
        const std::shared_ptr<PSIO>& psio,
        std::vector<SharedMatrix>& Fkc_bar,
        std::vector<SharedMatrix>& Fab_bar,
        std::vector<SharedMatrix>& Fai_bar);

    void compute_beta_gpu(
        const std::vector<SharedMatrix>& T_iajb,
        const std::vector<std::vector<SharedMatrix>>& Qma_ij,
        bool write_qia_pno,
        const std::shared_ptr<PSIO>& psio,
        const std::vector<SharedMatrix>& i_Qk_t1,
        std::vector<SharedMatrix>& beta_out);

    void compute_K_and_A_terms_gpu(
        const std::vector<SharedMatrix>& T_n_ij,
        const std::vector<SharedMatrix>& T_iajb,
        const std::vector<std::vector<SharedMatrix>>& Qma_ij,
        const std::vector<std::vector<SharedMatrix>>& Qab_ij,
        bool write_qia_pno,
        bool write_qab_pno,
        const std::shared_ptr<PSIO>& psio,
        const std::vector<SharedMatrix>& i_Qa_t1,
        std::vector<SharedMatrix>& KA_out);

    void print_summary() const;

    struct Impl;
    std::unique_ptr<Impl> impl_;
};

/**
 * GPU-accelerated implementation of DLPNOCCSD::compute_pno_integrals().
 *
 * Replaces per-pair 11x LU + 1x DSYEV metric solves with chunk-batched Cholesky
 * J_ij = L * L^T (cusolverDnDpotrfBatched) + L^{-1} / L^{-T} TRSM (100% invariant
 * across all Q-index contractions in DLPNO-CCSD), eliminates redundant strong-pair
 * PAO->PNO half-transforms (reusing q_vv_partial for both J_ikac and q_vv, and
 * q_ov_ext for both K_iakc and q_ov), and executes all gathers, transforms, and
 * contractions on GPU under DLPNO_GPU_MEMORY_MB (with automatic host-streaming
 * fallback for sparse DF inputs when memory is tight).
 *
 * Populates out_state with GPU-resident strong-pair Q-tensors (when within budget) or
 * host-streaming metadata for Phase 3 LCCSD iterations.
 *
 * Returns list of unique pair indices where batched Cholesky was non-SPD (empty in normal runs)
 * so the caller can evaluate only those pairs via host eigensolve/LU fallback.
 */
std::vector<int> compute_pno_integrals_gpu(
    DlpnoGpuCcsdIntArgs& args,
    std::unique_ptr<DlpnoGpuCcsdState>& out_state);

struct DlpnoGpuLccsdArgs {
    int naocc;
    bool low_memory_overlap;
    Options& options;
    DlpnoGpuCcsdState& state;

    const SharedMatrix& F_lmo;
    const std::vector<std::pair<int, int>>& ij_to_i_j;
    const std::vector<std::vector<int>>& i_j_to_ij;
    const std::vector<int>& ij_to_ji;
    const std::vector<std::vector<int>>& i_j_to_ij_strong;
    const std::vector<std::vector<int>>& lmopair_to_lmos;
    const std::vector<std::vector<int>>& lmopair_to_lmos_dense;
    const std::vector<int>& n_pno;
    const std::vector<SharedVector>& e_pno;

    const std::vector<SharedMatrix>& K_iajb;
    const std::vector<SharedMatrix>& L_iajb;
    const std::vector<SharedMatrix>& K_mibj;
    const std::vector<SharedMatrix>& J_ijmb;
    const std::vector<SharedMatrix>& K_ivvv;
    const std::vector<std::vector<SharedMatrix>>& J_ikac_non_proj;
    const std::vector<std::vector<SharedMatrix>>& K_iakc_non_proj;

    // Semi-direct GPU overlap inputs (used when low_memory_overlap == true)
    const SharedMatrix& S_pao;
    const std::vector<std::vector<int>>& lmopair_to_paos;
    const std::vector<SharedMatrix>& X_pno;
    // Host/disk Q-tensor refs (used when !state.q_resident())
    DlpnoGpuQHostRefs host_q;
    // Optional non-canonical bare f_ia blocks in pair PNO basis (Brueckner orbitals; nullptr for canonical RHF)
    const std::vector<SharedMatrix>* Fkc_bare = nullptr;

    // Input/Output amplitudes and final energies
    std::vector<SharedMatrix>& T_ia;
    std::vector<SharedMatrix>& T_iajb;
    std::vector<SharedMatrix>& Tt_iajb;
    double& e_lccsd;
    double& de_weak;
};

/**
 * Full GPU-resident DLPNO-LCCSD iterative solver (Phase 3B).
 *
 * Keeps all LCCSD integrals, PNO overlaps, amplitudes, intermediates, and Pulay DIIS
 * vectors on GPU across iterations, executing all small-PNO contractions with the
 * custom {16, 24, 32} register-tiled GEMM/Accum engine and Q-tensor contractions via
 * zero-D2H device calls on DlpnoGpuCcsdState.
 *
 * Returns true if solved on GPU (covering Tier 1 full GPU-resident, Tier 2 semi-direct
 * GPU BF overlaps, and Tier 3 host/disk-streamed Q-tensors); returns false cleanly only if
 * the fixed GPU workspace itself exceeds the configured memory cap.
 */
bool solve_lccsd_gpu(DlpnoGpuLccsdArgs& args);

}  // namespace dlpno
}  // namespace psi

#endif  // USING_cuEST

#endif  // PSI4_SRC_PSI4_DLPNO_DLPNO_GPU_CCSD_H_
