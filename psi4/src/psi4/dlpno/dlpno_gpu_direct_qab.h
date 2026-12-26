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

#ifndef PSI4_SRC_PSI4_DLPNO_DLPNO_GPU_DIRECT_QAB_H_
#define PSI4_SRC_PSI4_DLPNO_DLPNO_GPU_DIRECT_QAB_H_

#ifdef USING_cuEST

#include "psi4/lib3index/cuESTMOInts.h"
#include "psi4/libmints/typedefs.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <vector>

namespace psi {

class BasisSet;
class Molecule;
class Options;

namespace dlpno {

// Cached cuESTMOInts plan + global J^{+1/2} on GPU, shared cleanly across
// compute_qia_cuest() -> compute_qij_cuest() -> DlpnoDirectQabStreamer.
struct CuestDfPlanCache {
    std::unique_ptr<cuESTMOInts> mo_ints;
    double* d_Jhalf = nullptr;
    size_t naux = 0;
    double pq_tol = 0.0;
    double condition = 0.0;
    int n_dropped_eigs = 0;
    const BasisSet* primary = nullptr;
    const BasisSet* auxiliary = nullptr;

    void reset() noexcept {
        if (d_Jhalf) {
            cudaFree(d_Jhalf);
            d_Jhalf = nullptr;
        }
        mo_ints.reset();
        naux = 0;
        primary = nullptr;
        auxiliary = nullptr;
    }

    ~CuestDfPlanCache() noexcept { reset(); }
};

// Build global J^{+1/2} [naux, naux] on GPU from host full_metric_ using 64-bit
// cusolverDnXsyevd (immune to 32-bit int lwork overflow for naux >= 32,768) with
// automatic host LAPACK diagonalization fallback.
void dlpno_build_jhalf_on_gpu(
    const SharedMatrix& full_metric,
    size_t naux,
    double condition,
    size_t plan_persistent,
    size_t budget,
    size_t free_bytes,
    double*& out_d_Jhalf,
    int& n_dropped_eigs);

// Compute 3D Morton Z-order codes for all atoms in a molecule.
std::vector<uint32_t> dlpno_atom_morton_codes(const std::shared_ptr<Molecule>& molecule);

// Ordered cuEST DFMO variable scratch probe candidates for a remaining VRAM budget avail_rem.
// Tries 2 GiB (clamped to avail_rem/2) first to preserve behavior on small/medium systems,
// scales UP monotonically (4/8/16/32 GiB, avail_rem/2, 3*avail_rem/4) for large systems on high-VRAM GPUs,
// then falls back downward (1 GiB .. 1 MiB) for tight-VRAM runs.
inline std::vector<size_t> dlpno_build_cuest_var_candidates(size_t avail_rem) {
    std::vector<size_t> out;
    if (avail_rem == 0) return out;

    const size_t first = std::min<size_t>(2ULL << 30, avail_rem / 2);
    if (first > 0) out.push_back(first);

    // Monotonic upward scale-up beyond `first` (clamped to <= avail_rem).
    const size_t up_raw[] = {
        4ULL << 30,
        8ULL << 30,
        16ULL << 30,
        32ULL << 30,
        avail_rem / 2,
        (avail_rem * 3) / 4,
    };
    std::vector<size_t> up;
    up.reserve(sizeof(up_raw) / sizeof(up_raw[0]));
    for (size_t v : up_raw) {
        if (v > first && v <= avail_rem) up.push_back(v);
    }
    std::sort(up.begin(), up.end());
    up.erase(std::unique(up.begin(), up.end()), up.end());
    out.insert(out.end(), up.begin(), up.end());

    // Monotonic downward fallbacks below `first`.
    const size_t down_raw[] = {
        1ULL << 30,
        512ULL << 20,
        256ULL << 20,
        128ULL << 20,
        64ULL << 20,
        16ULL << 20,
        4ULL << 20,
        1ULL << 20,
    };
    for (size_t v : down_raw) {
        if (v > 0 && v < first && v <= avail_rem &&
            std::find(out.begin(), out.end(), v) == out.end()) {
            out.push_back(v);
        }
    }
    if (out.empty()) out.push_back(avail_rem);
    return out;
}

struct DirectQabTile {
    int tile_id = 0;
    std::vector<int> u_paos;         // [n_u] global PAO indices in Morton order (disjoint partition of [0, nbf))
    std::vector<int> v_paos;         // [n_v] = u_paos (first n_u entries = diag) ++ v_strict_upper (tile(v) > tile_id)
    int n_v_diag = 0;                // == static_cast<int>(u_paos.size())
    std::vector<int> active_q_atoms; // global aux atoms A (in Morton order) with >=1 surviving (u,v) in ext_paos[A]
};

struct DirectQabTilePlan {
    int nbf = 0;
    int naux = 0;
    int natom = 0;
    std::vector<DirectQabTile> tiles;
    std::vector<int> tile_of_pao;      // [nbf] -> tile_id
    std::vector<int> q_to_atom;        // [naux] -> global aux atom A
    std::vector<int> atom_q_off;       // [natom + 1] CSR offsets into atom_q_list indexed by global atom A
    std::vector<int> atom_q_list;      // [naux] global aux bf indices grouped by atom
    std::vector<int> morton_atoms;     // [natom] global atom IDs sorted by 3D Morton Z-order
    std::vector<int> atom_morton_rank; // [natom] global atom A -> Morton rank [0, natom)
};

struct DirectQabSlabView {
    int tile_id = 0;
    int q_slab_idx = 0;
    int n_q = 0;
    int n_u = 0;
    int n_v = 0;
    int n_v_diag = 0;
    const int* h_q_indices = nullptr; // [n_q] global aux bf indices in this slab
    const int* h_q_atoms = nullptr;   // [n_q_atoms] unique global aux atoms in this slab
    int n_q_atoms = 0;
    const int* d_q_indices = nullptr; // [n_q] on GPU
    const int* d_u_paos = nullptr;    // [n_u] on GPU
    const int* d_v_paos = nullptr;    // [n_v] on GPU (first n_v_diag == d_u_paos)
    const int* d_pao_to_u = nullptr;  // [nbf] -> local u index [0, n_u) or -1
    const int* d_pao_to_v = nullptr;  // [nbf] -> local v index [0, n_v) or -1
    const double* d_R_slab = nullptr; // [n_q, n_u, n_v] row-major raw (Q | u v), ALREADY masked by |DOI_uv| > T_cut & ext_paos!
};

/**
 * Integral-direct (Q | u v) GPU streaming engine built on cuESTMOInts::compute_3c_ints.
 *
 * Eliminates host qab_ and riatom_to_pao_pairs_dense_ completely by streaming Morton-ordered
 * spatial PAO tiles U_t against upper-triangular DOI_uv-active columns V_upper(t) = U_t || V_strict_upper(t),
 * unfitting only Q_active(t) rows of global J^{+1/2} via 64-bit cusolverDnXsyevd, and applying exact
 * |DOI_uv| > T_cut && riatom_to_paos_ext masking on GPU.
 */
class DlpnoDirectQabStreamer {
   public:
    DlpnoDirectQabStreamer(
        std::shared_ptr<BasisSet> primary,
        std::shared_ptr<BasisSet> auxiliary,
        std::shared_ptr<Molecule> molecule,
        const SharedMatrix& full_metric,
        const SharedMatrix& C_pao,
        const SharedMatrix& DOI_uv,
        const std::vector<std::vector<int>>& riatom_to_paos_ext_dense,
        double t_cut_do_uv,
        Options& options,
        std::unique_ptr<CuestDfPlanCache> existing_cache = nullptr);
    ~DlpnoDirectQabStreamer() noexcept;

    DlpnoDirectQabStreamer(const DlpnoDirectQabStreamer&) = delete;
    DlpnoDirectQabStreamer& operator=(const DlpnoDirectQabStreamer&) = delete;

    // Build Morton-ordered spatial tile plan targeting ~target_tile_u PAOs per tile
    // (0 = auto-sized from streamer_budget_hint / DLPNO_GPU_MEMORY_MB).
    DirectQabTilePlan build_tile_plan(int target_tile_u = 0, size_t streamer_budget_hint = 0) const;

    // Release heavy GPU plan/Jhalf/Cpao buffers (e.g., before LCCSD or iterative (T)), keeping lightweight host metadata.
    void release_device() noexcept;

    // Lazily ensure cuESTMOInts plan + d_Jhalf (64-bit cusolverDnXsyevd) + d_Cpao + d_doi_mask are resident on GPU.
    void ensure_device(size_t budget_bytes);

    // Current persistent GPU VRAM held by this streamer (plan + d_Jhalf + static metadata).
    size_t device_resident_bytes() const noexcept;

    // Stream selected tiles (batched across cuESTMOInts::compute_3c_ints calls up to streamer_vram_budget).
    // For each tile t in active_tile_ids (in exact order):
    //   1. Calls on_tile_begin(t)
    //   2. Calls on_q_slab(slab) for each Q-slab covering plan.tiles[t].active_q_atoms ∩ tile_active_q_atoms[t]
    //   3. Calls on_tile_end(t)
    void stream_tiles(
        const DirectQabTilePlan& plan,
        const std::vector<int>& active_tile_ids,
        const std::vector<std::vector<int>>& tile_active_q_atoms,
        size_t streamer_vram_budget,
        const std::function<void(int tile_id)>& on_tile_begin,
        const std::function<void(const DirectQabSlabView&)>& on_q_slab,
        const std::function<void(int tile_id)>& on_tile_end);

    std::unique_ptr<CuestDfPlanCache> release_plan_cache() noexcept;

    // Telemetry from the most recent stream_tiles() sweep
    size_t last_sweep_cuest_calls() const noexcept;
    size_t last_sweep_q_slabs() const noexcept;
    double last_sweep_cuest_s() const noexcept;
    double last_sweep_unfit_s() const noexcept;
    double last_sweep_mask_s() const noexcept;
    double last_sweep_callback_s() const noexcept;

   private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace dlpno
}  // namespace psi

#endif  // USING_cuEST

#endif  // PSI4_SRC_PSI4_DLPNO_DLPNO_GPU_DIRECT_QAB_H_
