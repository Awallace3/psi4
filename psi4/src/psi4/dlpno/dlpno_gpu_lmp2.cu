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

#ifdef USING_cuEST

#include "dlpno_gpu_lmp2.h"

#include "psi4/libfock/cuESTCommon.h"
#include "psi4/libmints/matrix.h"
#include "psi4/libmints/vector.h"
#include "psi4/liboptions/liboptions.h"
#include "psi4/libpsi4util/PsiOutStream.h"
#include "psi4/libpsi4util/exception.h"
#include "psi4/libqt/qt.h"
#include "psi4/psi4-dec.h"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <numeric>
#include <sstream>
#include <tuple>
#include <unordered_map>
#include <vector>

extern cublasHandle_t cublas_handle;
extern cudaStream_t stream_handle;

namespace psi {
namespace dlpno {

namespace {

template <typename T>
class GpuBuf {
    T* ptr_ = nullptr;
    size_t count_ = 0;

   public:
    GpuBuf() = default;
    explicit GpuBuf(size_t count, const char* label = "DLPNO LMP2 GPU buffer") : count_(count) {
        if (count_ > 0) {
            const size_t bytes = count_ * sizeof(T);
            cudaError_t err = cudaMalloc(reinterpret_cast<void**>(&ptr_), bytes);
            if (err != cudaSuccess) {
                size_t free_b = 0, total_b = 0;
                std::ostringstream msg;
                msg << label << ": cudaMalloc of " << bytes << " B failed: " << cudaGetErrorString(err);
                if (cuest_common::device_memory(&free_b, &total_b)) {
                    msg << " (free=" << free_b << " B, total=" << total_b << " B)";
                }
                throw PSIEXCEPTION(msg.str());
            }
        }
    }
    ~GpuBuf() noexcept { reset(); }
    void reset() noexcept {
        if (ptr_) {
            cudaFree(ptr_);
            ptr_ = nullptr;
            count_ = 0;
        }
    }
    GpuBuf(GpuBuf&& other) noexcept : ptr_(other.ptr_), count_(other.count_) {
        other.ptr_ = nullptr;
        other.count_ = 0;
    }
    GpuBuf& operator=(GpuBuf&& other) noexcept {
        if (this != &other) {
            reset();
            ptr_ = other.ptr_;
            count_ = other.count_;
            other.ptr_ = nullptr;
            other.count_ = 0;
        }
        return *this;
    }
    GpuBuf(const GpuBuf&) = delete;
    GpuBuf& operator=(const GpuBuf&) = delete;

    T* get() const { return ptr_; }
    size_t count() const { return count_; }
    size_t bytes() const { return count_ * sizeof(T); }
};

class CublasStateGuard {
    cublasMath_t prev_math_ = CUBLAS_DEFAULT_MATH;
    cublasPointerMode_t prev_ptr_mode_ = CUBLAS_POINTER_MODE_HOST;
    bool restore_math_ = false;
    bool restore_ptr_mode_ = false;

   public:
    CublasStateGuard() {
        CHECK_CUBLAS(cublasSetStream(cublas_handle, stream_handle));
        CHECK_CUBLAS(cublasGetMathMode(cublas_handle, &prev_math_));
        if (prev_math_ != CUBLAS_DEFAULT_MATH) {
            CHECK_CUBLAS(cublasSetMathMode(cublas_handle, CUBLAS_DEFAULT_MATH));
            restore_math_ = true;
        }
        CHECK_CUBLAS(cublasGetPointerMode(cublas_handle, &prev_ptr_mode_));
        if (prev_ptr_mode_ != CUBLAS_POINTER_MODE_HOST) {
            CHECK_CUBLAS(cublasSetPointerMode(cublas_handle, CUBLAS_POINTER_MODE_HOST));
            restore_ptr_mode_ = true;
        }
    }
    ~CublasStateGuard() noexcept {
        if (restore_ptr_mode_) {
            cublasSetPointerMode(cublas_handle, prev_ptr_mode_);
        }
        if (restore_math_) {
            cublasSetMathMode(cublas_handle, prev_math_);
        }
    }
    CublasStateGuard(const CublasStateGuard&) = delete;
    CublasStateGuard& operator=(const CublasStateGuard&) = delete;
};

struct ScatterPairDesc {
    size_t x_off;
    int pao_off;
    int npao;
    int np;
    int col_off;
};

struct GatherEdgeDesc {
    int pao_off_u;
    int npao_u;
    int col_off_v;
    int n_v;
    size_t w_out_off;
};

struct UniquePairDeviceDesc {
    size_t u_mat_off;
    size_t all_ij_off;
    size_t all_ji_off;
    int e_off;
    int np;
    double f_ii_jj;
    double weight;       // 1.0 for i == j, 2.0 for i < j
    double sqrt_weight;  // 1.0 for i == j, sqrt(2.0) for i < j
};

// Scatter compact X_pno[v] (row-major [npao, np]) into zeroed d_X_chunk (row-major [nbf, chunk_cols]).
__global__ void scatter_pno_to_full_kernel(
    int n_pairs,
    int chunk_cols,
    const ScatterPairDesc* __restrict__ descs,
    const int* __restrict__ pao_idx,
    const double* __restrict__ d_X_pno,
    double* __restrict__ d_X_chunk) {
    const int idx_pair = blockIdx.x;
    if (idx_pair >= n_pairs) return;

    const ScatterPairDesc d = descs[idx_pair];
    const int total = d.npao * d.np;
    for (int t = threadIdx.x; t < total; t += blockDim.x) {
        const int p = t / d.np;
        const int b = t - p * d.np;
        const int global_pao = pao_idx[d.pao_off + p];
        d_X_chunk[static_cast<size_t>(global_pao) * chunk_cols + (d.col_off + b)] = d_X_pno[d.x_off + t];
    }
}

// Gather W_chunk[pao_idx_u[p], col_off_v + b] -> W_gathered[w_out_off + p * n_v + b].
__global__ void gather_w_for_edges_kernel(
    int n_edges,
    int chunk_cols,
    const GatherEdgeDesc* __restrict__ descs,
    const int* __restrict__ pao_idx,
    const double* __restrict__ d_W_chunk,
    double* __restrict__ d_W_gathered) {
    const int e = blockIdx.x;
    if (e >= n_edges) return;

    const GatherEdgeDesc d = descs[e];
    const int total = d.npao_u * d.n_v;
    for (int t = threadIdx.x; t < total; t += blockDim.x) {
        const int p = t / d.n_v;
        const int b = t - p * d.n_v;
        const int global_pao = pao_idx[d.pao_off_u + p];
        d_W_gathered[d.w_out_off + t] =
            d_W_chunk[static_cast<size_t>(global_pao) * chunk_cols + (d.col_off_v + b)];
    }
}

// Initialize R_u[a, b] = K_u[a, b] + (e_u[a] + e_u[b] - f_ii_jj) * T_u[a, b].
__global__ void init_residual_diag_kernel(
    int n_upairs,
    const UniquePairDeviceDesc* __restrict__ pairs,
    const double* __restrict__ d_K_u,
    const double* __restrict__ d_T_u,
    const double* __restrict__ d_e_u,
    double* __restrict__ d_R_u) {
    const int u = blockIdx.x;
    if (u >= n_upairs) return;

    const UniquePairDeviceDesc p = pairs[u];
    const int np = p.np;
    const int n2 = np * np;
    for (int t = threadIdx.x; t < n2; t += blockDim.x) {
        const int a = t / np;
        const int b = t - a * np;
        const double diag = d_e_u[p.e_off + a] + d_e_u[p.e_off + b] - p.f_ii_jj;
        d_R_u[p.u_mat_off + t] = d_K_u[p.u_mat_off + t] + diag * d_T_u[p.u_mat_off + t];
    }
}

// Deterministic per-pair reduction: R_u += sum_{k} weight[k] * P_batch[p_off[k]].
__global__ void accum_edge_products_kernel(
    int n_active_dst,
    const int* __restrict__ dst_u_list,
    const int* __restrict__ dst_csr_start,
    const int* __restrict__ dst_csr_end,
    const size_t* __restrict__ csr_p_off,
    const double* __restrict__ csr_weight,
    const UniquePairDeviceDesc* __restrict__ pairs,
    const double* __restrict__ d_P_batch,
    double* __restrict__ d_R_u) {
    const int slot = blockIdx.x;
    if (slot >= n_active_dst) return;

    const int u = dst_u_list[slot];
    const UniquePairDeviceDesc p = pairs[u];
    const int n2 = p.np * p.np;
    const int k_start = dst_csr_start[slot];
    const int k_end = dst_csr_end[slot];

    for (int t = threadIdx.x; t < n2; t += blockDim.x) {
        double acc = d_R_u[p.u_mat_off + t];
        for (int k = k_start; k < k_end; ++k) {
            acc += csr_weight[k] * d_P_batch[csr_p_off[k] + t];
        }
        d_R_u[p.u_mat_off + t] = acc;
    }
}

// Per-pair energy, residual RMS, and sqrt(w_u)-weighted residual for exact DIIS inner product.
__global__ void pair_energy_rms_and_weighted_r_kernel(
    int n_upairs,
    const UniquePairDeviceDesc* __restrict__ pairs,
    const double* __restrict__ d_K_u,
    const double* __restrict__ d_R_u,
    const double* __restrict__ d_Tt_u,
    double* __restrict__ d_R_weighted,
    double* __restrict__ d_pair_e,
    double* __restrict__ d_pair_rms) {
    const int u = blockIdx.x;
    if (u >= n_upairs) return;

    const UniquePairDeviceDesc p = pairs[u];
    const int n2 = p.np * p.np;
    double local_e = 0.0;
    double local_r2 = 0.0;

    for (int t = threadIdx.x; t < n2; t += blockDim.x) {
        const size_t off = p.u_mat_off + t;
        const double r = d_R_u[off];
        const double k = d_K_u[off];
        const double tt = d_Tt_u[off];
        local_e += (k + r) * tt;
        local_r2 += r * r;
        if (d_R_weighted != nullptr) {
            d_R_weighted[off] = p.sqrt_weight * r;
        }
    }

    __shared__ double s_e[256];
    __shared__ double s_r2[256];
    s_e[threadIdx.x] = local_e;
    s_r2[threadIdx.x] = local_r2;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            s_e[threadIdx.x] += s_e[threadIdx.x + stride];
            s_r2[threadIdx.x] += s_r2[threadIdx.x + stride];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        d_pair_e[u] = p.weight * s_e[0];
        d_pair_rms[u] = (n2 > 0) ? sqrt(s_r2[0] / static_cast<double>(n2)) : 0.0;
    }
}

// Jacobi update: T_u[a, b] += -R_u[a, b] / (e_u[a] + e_u[b] - f_ii_jj).
__global__ void jacobi_update_t_kernel(
    int n_upairs,
    const UniquePairDeviceDesc* __restrict__ pairs,
    const double* __restrict__ d_R_u,
    const double* __restrict__ d_e_u,
    double* __restrict__ d_T_u) {
    const int u = blockIdx.x;
    if (u >= n_upairs) return;

    const UniquePairDeviceDesc p = pairs[u];
    const int np = p.np;
    const int n2 = np * np;
    for (int t = threadIdx.x; t < n2; t += blockDim.x) {
        const int a = t / np;
        const int b = t - a * np;
        const double denom = (d_e_u[p.e_off + a] + d_e_u[p.e_off + b]) - p.f_ii_jj;
        d_T_u[p.u_mat_off + t] += -d_R_u[p.u_mat_off + t] / denom;
    }
}

// Form Tt_u = 2*T_u - T_u^T and mirror T_u into T_all (both ij and ji = transpose).
__global__ void form_tt_and_mirror_t_all_kernel(
    int n_upairs,
    const UniquePairDeviceDesc* __restrict__ pairs,
    const double* __restrict__ d_T_u,
    double* __restrict__ d_Tt_u,
    double* __restrict__ d_T_all) {
    const int u = blockIdx.x;
    if (u >= n_upairs) return;

    const UniquePairDeviceDesc p = pairs[u];
    const int np = p.np;
    const int n2 = np * np;
    const bool has_ji = (p.all_ji_off != p.all_ij_off);

    for (int t = threadIdx.x; t < n2; t += blockDim.x) {
        const int a = t / np;
        const int b = t - a * np;
        const double tab = d_T_u[p.u_mat_off + t];
        const double tba = d_T_u[p.u_mat_off + b * np + a];
        d_Tt_u[p.u_mat_off + t] = 2.0 * tab - tba;
        d_T_all[p.all_ij_off + t] = tab;
        if (has_ji) {
            d_T_all[p.all_ji_off + t] = tba;
        }
    }
}

// Per-pair opposite-spin energy: w_u * <K_u, T_u>.
__global__ void pair_os_energy_kernel(
    int n_upairs,
    const UniquePairDeviceDesc* __restrict__ pairs,
    const double* __restrict__ d_K_u,
    const double* __restrict__ d_T_u,
    double* __restrict__ d_pair_os) {
    const int u = blockIdx.x;
    if (u >= n_upairs) return;

    const UniquePairDeviceDesc p = pairs[u];
    const int n2 = p.np * p.np;
    double local_os = 0.0;
    for (int t = threadIdx.x; t < n2; t += blockDim.x) {
        local_os += d_K_u[p.u_mat_off + t] * d_T_u[p.u_mat_off + t];
    }

    __shared__ double s_os[256];
    s_os[threadIdx.x] = local_os;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            s_os[threadIdx.x] += s_os[threadIdx.x + stride];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        d_pair_os[u] = p.weight * s_os[0];
    }
}

// Tiny dense linear solver with partial pivoting for Pulay DIIS (dim <= ~16).
bool solve_small_linear_system(std::vector<double>& A, std::vector<double>& b, int n) {
    for (int col = 0; col < n; ++col) {
        int piv = col;
        double max_abs = std::fabs(A[col * n + col]);
        for (int row = col + 1; row < n; ++row) {
            double v = std::fabs(A[row * n + col]);
            if (v > max_abs) {
                max_abs = v;
                piv = row;
            }
        }
        if (max_abs < 1e-15 || !std::isfinite(max_abs)) {
            return false;
        }
        if (piv != col) {
            for (int j = col; j < n; ++j) {
                std::swap(A[col * n + j], A[piv * n + j]);
            }
            std::swap(b[col], b[piv]);
        }
        const double diag = A[col * n + col];
        for (int row = col + 1; row < n; ++row) {
            const double factor = A[row * n + col] / diag;
            A[row * n + col] = 0.0;
            for (int j = col + 1; j < n; ++j) {
                A[row * n + j] -= factor * A[col * n + j];
            }
            b[row] -= factor * b[col];
        }
    }
    for (int row = n - 1; row >= 0; --row) {
        double sum = b[row];
        for (int j = row + 1; j < n; ++j) {
            sum -= A[row * n + j] * b[j];
        }
        const double diag = A[row * n + row];
        if (std::fabs(diag) < 1e-15) return false;
        b[row] = sum / diag;
        if (!std::isfinite(b[row])) return false;
    }
    return true;
}

bool solve_pulay_diis(const std::vector<std::vector<double>>& B, int n_vecs, int newest_slot,
                      std::vector<double>& weights_out) {
    weights_out.assign(n_vecs, 0.0);
    if (n_vecs < 2) {
        if (n_vecs == 1) weights_out[0] = 1.0;
        return false;
    }

    // Active indices: if ill-conditioned, iteratively drop the largest-error non-newest vector.
    std::vector<int> active(n_vecs);
    std::iota(active.begin(), active.end(), 0);

    while (active.size() >= 2) {
        const int m = static_cast<int>(active.size());
        double max_diag = 0.0;
        for (int a = 0; a < m; ++a) {
            max_diag = std::max(max_diag, std::fabs(B[active[a]][active[a]]));
        }
        if (max_diag <= 1e-300 || !std::isfinite(max_diag)) {
            return false;
        }
        const int dim = m + 1;
        std::vector<double> A(static_cast<size_t>(dim) * dim, 0.0);
        std::vector<double> rhs(dim, 0.0);
        for (int a = 0; a < m; ++a) {
            for (int b = 0; b < m; ++b) {
                A[a * dim + b] = B[active[a]][active[b]] / max_diag;
            }
            A[a * dim + m] = -1.0;
            A[m * dim + a] = -1.0;
        }
        rhs[m] = -1.0;

        if (solve_small_linear_system(A, rhs, dim)) {
            weights_out.assign(n_vecs, 0.0);
            for (int a = 0; a < m; ++a) {
                weights_out[active[a]] = rhs[a];
            }
            return true;
        }

        // Drop largest-error vector other than newest_slot and retry.
        int drop_pos = -1;
        double worst = -1.0;
        for (int a = 0; a < m; ++a) {
            if (active[a] == newest_slot) continue;
            if (B[active[a]][active[a]] > worst) {
                worst = B[active[a]][active[a]];
                drop_pos = a;
            }
        }
        if (drop_pos < 0) break;
        active.erase(active.begin() + drop_pos);
    }
    return false;
}

size_t compute_gpu_budget(Options& options, size_t* free_out = nullptr) {
    const int cap_mb = options.get_int("DLPNO_GPU_MEMORY_MB");
    if (cap_mb < 0) {
        throw PSIEXCEPTION("DLPNO_GPU_MEMORY_MB must be >= 0.");
    }
    size_t free_bytes = 0, total_bytes = 0;
    if (!cuest_common::device_memory(&free_bytes, &total_bytes)) {
        throw PSIEXCEPTION("DLPNO cuEST LMP2: failed to query GPU memory via cudaMemGetInfo.");
    }
    if (free_out) *free_out = free_bytes;
    const size_t headroom = std::min<size_t>(512ULL << 20, total_bytes / 10);
    const size_t avail_free = (free_bytes > headroom) ? (free_bytes - headroom) : (free_bytes / 2);
    const size_t cap_bytes = (cap_mb > 0) ? (static_cast<size_t>(cap_mb) << 20) : 0;
    return (cap_bytes > 0) ? std::min(cap_bytes, avail_free) : avail_free;
}

}  // namespace

struct DlpnoGpuLmp2::Impl {
    struct OverlapSpec {
        int dst_u;
        int src_u;
        int n_d;
        int n_s;
        size_t s_off;
    };

    struct EdgeSpec {
        int dst_u;
        int src_ij;
        int src_u;
        int ovl_id;
        int n_d;
        int n_s;
        double weight;
    };

    int n_lmo_pairs = 0;
    int n_upairs = 0;
    std::vector<int> unique_pairs;    // u -> ij (i <= j, n_pno > 0)
    std::vector<int> pair_to_upair;   // ij -> u (or -1)

    std::vector<OverlapSpec> overlaps;
    std::vector<EdgeSpec> edges;
    size_t total_ovl_elems = 0;

    bool overlaps_resident = false;
    GpuBuf<double> d_S_pno;           // used when overlaps_resident == true
    std::vector<double> h_S_pno;      // used when overlaps_resident == false

    size_t budget_at_ovl = 0;
    bool initialized = false;

    void reset() noexcept {
        d_S_pno.reset();
        h_S_pno.clear();
        h_S_pno.shrink_to_fit();
        unique_pairs.clear();
        pair_to_upair.clear();
        overlaps.clear();
        edges.clear();
        total_ovl_elems = 0;
        overlaps_resident = false;
        initialized = false;
    }
};

DlpnoGpuLmp2::DlpnoGpuLmp2() : impl_(std::make_unique<Impl>()) {}
DlpnoGpuLmp2::~DlpnoGpuLmp2() noexcept { release(); }

void DlpnoGpuLmp2::release() noexcept {
    if (impl_) impl_->reset();
}

void DlpnoGpuLmp2::compute_pno_overlaps(
    int naocc,
    const SharedMatrix& S_pao,
    const SharedMatrix& F_lmo,
    const std::vector<std::pair<int, int>>& ij_to_i_j,
    const std::vector<std::vector<int>>& i_j_to_ij,
    const std::vector<int>& ij_to_ji,
    const std::vector<std::vector<int>>& lmopair_to_paos,
    const std::vector<SharedMatrix>& X_pno,
    const std::vector<int>& n_pno,
    Options& options) {
    using clock = std::chrono::steady_clock;
    auto secs_since = [](clock::time_point t0) {
        return std::chrono::duration<double>(clock::now() - t0).count();
    };

    impl_->reset();
    cuest_common::ensure_cuest_initialized();
    CublasStateGuard cublas_guard;

    const int nbf = S_pao->nrow();
    const int n_lmo_pairs = static_cast<int>(ij_to_i_j.size());
    const double f_cut = options.get_double("F_CUT");

    impl_->n_lmo_pairs = n_lmo_pairs;
    impl_->pair_to_upair.assign(n_lmo_pairs, -1);

    // 1. Enumerate unique active pairs u = (i <= j) with n_pno > 0.
    for (int ij = 0; ij < n_lmo_pairs; ++ij) {
        if (n_pno[ij] <= 0) continue;
        int i = ij_to_i_j[ij].first;
        int j = ij_to_i_j[ij].second;
        if (i <= j) {
            const int u = static_cast<int>(impl_->unique_pairs.size());
            impl_->unique_pairs.push_back(ij);
            impl_->pair_to_upair[ij] = u;
            impl_->pair_to_upair[ij_to_ji[ij]] = u;
        }
    }
    const int n_upairs = static_cast<int>(impl_->unique_pairs.size());
    impl_->n_upairs = n_upairs;

    if (n_upairs == 0) {
        impl_->initialized = true;
        return;
    }

    // 2. Enumerate coupling edges for unique pairs u (i <= j) and deduplicate unique (dst_u, src_u) overlaps.
    std::unordered_map<uint64_t, int> uv_to_ovl;
    uv_to_ovl.reserve(static_cast<size_t>(n_upairs) * 32);

    auto get_or_add_ovl = [&](int dst_u, int src_u, int n_d, int n_s) -> int {
        const uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(dst_u)) << 32) |
                             static_cast<uint64_t>(static_cast<uint32_t>(src_u));
        auto it = uv_to_ovl.find(key);
        if (it != uv_to_ovl.end()) return it->second;
        const int id = static_cast<int>(impl_->overlaps.size());
        impl_->overlaps.push_back({dst_u, src_u, n_d, n_s, impl_->total_ovl_elems});
        impl_->total_ovl_elems += static_cast<size_t>(n_d) * static_cast<size_t>(n_s);
        uv_to_ovl.emplace(key, id);
        return id;
    };

    for (int u = 0; u < n_upairs; ++u) {
        const int ij = impl_->unique_pairs[u];
        const int i = ij_to_i_j[ij].first;
        const int j = ij_to_i_j[ij].second;
        const int n_d = n_pno[ij];

        for (int k = 0; k < naocc; ++k) {
            const int kj = i_j_to_ij[k][j];
            if (kj != -1 && i != k && std::fabs(F_lmo->get(i, k)) > f_cut && n_pno[kj] > 0) {
                const int src_u = impl_->pair_to_upair[kj];
                const int n_s = n_pno[kj];
                const int ovl_id = get_or_add_ovl(u, src_u, n_d, n_s);
                impl_->edges.push_back({u, kj, src_u, ovl_id, n_d, n_s, -F_lmo->get(i, k)});
            }
            const int ik = i_j_to_ij[i][k];
            if (ik != -1 && j != k && std::fabs(F_lmo->get(k, j)) > f_cut && n_pno[ik] > 0) {
                const int src_u = impl_->pair_to_upair[ik];
                const int n_s = n_pno[ik];
                const int ovl_id = get_or_add_ovl(u, src_u, n_d, n_s);
                impl_->edges.push_back({u, ik, src_u, ovl_id, n_d, n_s, -F_lmo->get(k, j)});
            }
        }
    }

    // 3. Determine GPU memory budget and whether d_S_pno stays resident on GPU or streams from host.
    size_t free_bytes = 0;
    const size_t budget = compute_gpu_budget(options, &free_bytes);
    impl_->budget_at_ovl = budget;

    if (impl_->overlaps.empty()) {
        impl_->initialized = true;
        return;
    }

    size_t u_mat_elems = 0;
    size_t all_mat_elems = 0;
    for (int u = 0; u < n_upairs; ++u) {
        const int ij = impl_->unique_pairs[u];
        const size_t n2 = static_cast<size_t>(n_pno[ij]) * static_cast<size_t>(n_pno[ij]);
        u_mat_elems += n2;
        all_mat_elems += (ij_to_ji[ij] == ij) ? n2 : (2 * n2);
    }

    const size_t s_pno_bytes = impl_->total_ovl_elems * sizeof(double);
    const size_t lmp2_state_bytes = (5 * u_mat_elems + all_mat_elems) * sizeof(double) + (16ULL << 20);
    const size_t min_lmp2_scratch = std::min<size_t>(64ULL << 20, budget / 4);

    // Pack compact X_pno and PAO indices for all unique pairs u.
    std::vector<size_t> u_x_off(n_upairs, 0);
    std::vector<int> u_pao_off(n_upairs, 0);
    std::vector<int> u_npao(n_upairs, 0);
    std::vector<int> u_np(n_upairs, 0);
    size_t total_x_elems = 0;
    size_t total_pao_idx = 0;
    int max_np = 0;
    int max_npao = 0;
    for (int u = 0; u < n_upairs; ++u) {
        const int ij = impl_->unique_pairs[u];
        u_x_off[u] = total_x_elems;
        u_pao_off[u] = static_cast<int>(total_pao_idx);
        u_npao[u] = static_cast<int>(lmopair_to_paos[ij].size());
        u_np[u] = n_pno[ij];
        total_x_elems += static_cast<size_t>(u_npao[u]) * static_cast<size_t>(u_np[u]);
        total_pao_idx += static_cast<size_t>(u_npao[u]);
        max_np = std::max(max_np, u_np[u]);
        max_npao = std::max(max_npao, u_npao[u]);
    }

    const size_t s_pao_bytes = static_cast<size_t>(nbf) * static_cast<size_t>(nbf) * sizeof(double);
    const size_t x_compact_bytes = total_x_elems * sizeof(double) + total_pao_idx * sizeof(int);
    const size_t min_chunk_bytes =
        2 * static_cast<size_t>(nbf) * static_cast<size_t>(max_np) * sizeof(double) +
        static_cast<size_t>(max_npao) * static_cast<size_t>(max_np) * sizeof(double) +
        (8ULL << 20);

    const size_t ovl_fixed_resident = s_pao_bytes + x_compact_bytes + s_pno_bytes;
    const size_t ovl_fixed_stream = s_pao_bytes + x_compact_bytes;

    if (ovl_fixed_stream + min_chunk_bytes > budget) {
        std::ostringstream msg;
        msg << "DLPNO cuEST PNO Overlaps: minimum working set (" << (ovl_fixed_stream + min_chunk_bytes)
            << " B = S_pao " << s_pao_bytes << " B + compact X_pno " << x_compact_bytes
            << " B + 1-pair scratch " << min_chunk_bytes << " B) exceeds GPU budget " << budget
            << " B (free=" << free_bytes << " B).";
        throw PSIEXCEPTION(msg.str());
    }

    impl_->overlaps_resident =
        (ovl_fixed_resident + min_chunk_bytes <= budget) &&
        (lmp2_state_bytes + s_pno_bytes + min_lmp2_scratch <= budget);

    if (impl_->overlaps_resident) {
        impl_->d_S_pno = GpuBuf<double>(impl_->total_ovl_elems, "DLPNO GPU resident S_pno");
    } else {
        impl_->h_S_pno.resize(impl_->total_ovl_elems);
    }

    // 4. Upload S_pao, compact X_pno, and PAO index lists.
    auto t_upload0 = clock::now();
    std::vector<double> h_X_pno(total_x_elems);
    std::vector<int> h_pao_idx(total_pao_idx);
    for (int u = 0; u < n_upairs; ++u) {
        const int ij = impl_->unique_pairs[u];
        const size_t elems = static_cast<size_t>(u_npao[u]) * static_cast<size_t>(u_np[u]);
        if (elems > 0) {
            std::memcpy(h_X_pno.data() + u_x_off[u], X_pno[ij]->pointer()[0], elems * sizeof(double));
        }
        const auto& paos = lmopair_to_paos[ij];
        std::memcpy(h_pao_idx.data() + u_pao_off[u], paos.data(), paos.size() * sizeof(int));
    }

    GpuBuf<double> d_S_pao(static_cast<size_t>(nbf) * static_cast<size_t>(nbf), "DLPNO S_pao");
    GpuBuf<double> d_X_pno(total_x_elems, "DLPNO compact X_pno");
    GpuBuf<int> d_pao_idx(total_pao_idx, "DLPNO PAO indices");

    CHECK_CUDA(cudaMemcpyAsync(d_S_pao.get(), S_pao->pointer()[0], s_pao_bytes,
                               cudaMemcpyHostToDevice, stream_handle));
    CHECK_CUDA(cudaMemcpyAsync(d_X_pno.get(), h_X_pno.data(), total_x_elems * sizeof(double),
                               cudaMemcpyHostToDevice, stream_handle));
    CHECK_CUDA(cudaMemcpyAsync(d_pao_idx.get(), h_pao_idx.data(), total_pao_idx * sizeof(int),
                               cudaMemcpyHostToDevice, stream_handle));

    // Group overlaps by src_u for chunked W_v = S_pao * X_v evaluation.
    std::vector<std::vector<int>> src_to_ovls(n_upairs);
    for (int id = 0; id < static_cast<int>(impl_->overlaps.size()); ++id) {
        src_to_ovls[impl_->overlaps[id].src_u].push_back(id);
    }

    const size_t used_now = s_pao_bytes + x_compact_bytes + (impl_->overlaps_resident ? s_pno_bytes : 0);
    const size_t rem_ovl = (budget > used_now) ? (budget - used_now) : 0;
    const size_t w_chunk_budget = std::min<size_t>(512ULL << 20, rem_ovl / 2);
    const size_t max_chunk_cols =
        std::max<size_t>(static_cast<size_t>(max_np),
                         w_chunk_budget / std::max<size_t>(1, 2 * static_cast<size_t>(nbf) * sizeof(double)));
    const size_t edge_scratch_budget =
        std::max<size_t>(static_cast<size_t>(max_npao) * static_cast<size_t>(max_np) * sizeof(double) +
                             static_cast<size_t>(max_np) * static_cast<size_t>(max_np) * sizeof(double),
                         std::min<size_t>(256ULL << 20, (rem_ovl > w_chunk_budget ? (rem_ovl - w_chunk_budget) : 0) * 3 / 4));

    const double t_upload_s = secs_since(t_upload0);
    double t_sx_s = 0.0;
    double t_xt_w_s = 0.0;
    size_t n_src_chunks = 0;

    // 5. Chunk over source pairs v: scatter X_v -> W = S_pao * X -> gather W[D_u] -> X_u^T * W_gathered.
    int v_start = 0;
    while (v_start < n_upairs) {
        int v_end = v_start;
        size_t chunk_cols = 0;
        std::vector<ScatterPairDesc> scatter_descs;
        std::vector<int> v_col_off(n_upairs, -1);
        std::vector<int> chunk_ovls;

        while (v_end < n_upairs) {
            if (src_to_ovls[v_end].empty()) {
                ++v_end;
                continue;
            }
            const size_t np_v = static_cast<size_t>(u_np[v_end]);
            if (!scatter_descs.empty() && chunk_cols + np_v > max_chunk_cols) {
                break;
            }
            v_col_off[v_end] = static_cast<int>(chunk_cols);
            scatter_descs.push_back({u_x_off[v_end], u_pao_off[v_end], u_npao[v_end], u_np[v_end],
                                     static_cast<int>(chunk_cols)});
            chunk_cols += np_v;
            chunk_ovls.insert(chunk_ovls.end(), src_to_ovls[v_end].begin(), src_to_ovls[v_end].end());
            ++v_end;
        }
        if (scatter_descs.empty()) {
            v_start = v_end;
            continue;
        }
        ++n_src_chunks;

        timer_on("cuEST PNO Overlaps: S*X GEMM");
        auto t0 = clock::now();
        const size_t xw_elems = static_cast<size_t>(nbf) * chunk_cols;
        GpuBuf<double> d_X_chunk(xw_elems, "DLPNO overlap X_chunk");
        GpuBuf<double> d_W_chunk(xw_elems, "DLPNO overlap W_chunk");
        GpuBuf<ScatterPairDesc> d_scatter_descs(scatter_descs.size(), "DLPNO scatter descs");

        CHECK_CUDA(cudaMemsetAsync(d_X_chunk.get(), 0, xw_elems * sizeof(double), stream_handle));
        CHECK_CUDA(cudaMemcpyAsync(d_scatter_descs.get(), scatter_descs.data(),
                                   scatter_descs.size() * sizeof(ScatterPairDesc),
                                   cudaMemcpyHostToDevice, stream_handle));

        scatter_pno_to_full_kernel<<<static_cast<unsigned int>(scatter_descs.size()), 256, 0, stream_handle>>>(
            static_cast<int>(scatter_descs.size()), static_cast<int>(chunk_cols),
            d_scatter_descs.get(), d_pao_idx.get(), d_X_pno.get(), d_X_chunk.get());
        CHECK_CUDA(cudaGetLastError());

        // Row-major W[nbf, chunk_cols] = S_pao[nbf, nbf] * X_chunk[nbf, chunk_cols]
        // <=> Col-major W_col[chunk_cols, nbf] = X_col[chunk_cols, nbf] * S_pao[nbf, nbf].
        const double one = 1.0, zero = 0.0;
        CHECK_CUBLAS(cublasDgemm(
            cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N,
            static_cast<int>(chunk_cols), nbf, nbf,
            &one, d_X_chunk.get(), static_cast<int>(chunk_cols),
            d_S_pao.get(), nbf,
            &zero, d_W_chunk.get(), static_cast<int>(chunk_cols)));
        CHECK_CUDA(cudaStreamSynchronize(stream_handle));
        d_X_chunk.reset();
        t_sx_s += secs_since(t0);
        timer_off("cuEST PNO Overlaps: S*X GEMM");

        // Sub-batch overlaps in this source chunk under edge_scratch_budget.
        timer_on("cuEST PNO Overlaps: Gather + X^T*W");
        auto t1 = clock::now();
        size_t o_pos = 0;
        while (o_pos < chunk_ovls.size()) {
            std::vector<int> batch_ovl_ids;
            size_t batch_w_elems = 0;
            size_t batch_s_elems = 0;
            while (o_pos < chunk_ovls.size()) {
                const int id = chunk_ovls[o_pos];
                const auto& ov = impl_->overlaps[id];
                const size_t w_el = static_cast<size_t>(u_npao[ov.dst_u]) * static_cast<size_t>(ov.n_s);
                const size_t s_el = static_cast<size_t>(ov.n_d) * static_cast<size_t>(ov.n_s);
                const size_t next_bytes =
                    (batch_w_elems + w_el) * sizeof(double) +
                    (impl_->overlaps_resident ? 0 : (batch_s_elems + s_el) * sizeof(double));
                if (!batch_ovl_ids.empty() && next_bytes > edge_scratch_budget) {
                    break;
                }
                batch_ovl_ids.push_back(id);
                batch_w_elems += w_el;
                batch_s_elems += s_el;
                ++o_pos;
            }

            // Sort batch overlaps by (n_s, n_d, npao_u) to maximize cublasDgemmGroupedBatched group size.
            std::sort(batch_ovl_ids.begin(), batch_ovl_ids.end(), [&](int a, int b) {
                const auto& oa = impl_->overlaps[a];
                const auto& ob = impl_->overlaps[b];
                return std::make_tuple(oa.n_s, oa.n_d, u_npao[oa.dst_u]) <
                       std::make_tuple(ob.n_s, ob.n_d, u_npao[ob.dst_u]);
            });

            const int bcount = static_cast<int>(batch_ovl_ids.size());
            GpuBuf<double> d_W_gathered(batch_w_elems, "DLPNO overlap W_gathered");
            GpuBuf<double> d_S_batch(impl_->overlaps_resident ? 0 : batch_s_elems, "DLPNO overlap S_batch");

            std::vector<GatherEdgeDesc> gdescs(bcount);
            std::vector<const double*> h_A(bcount);
            std::vector<const double*> h_B(bcount);
            std::vector<double*> h_C(bcount);
            std::vector<size_t> batch_s_local_off(bcount, 0);

            std::vector<cublasOperation_t> transa_arr, transb_arr;
            std::vector<int> m_arr, n_arr, k_arr, lda_arr, ldb_arr, ldc_arr, gsize_arr;
            std::vector<double> alpha_arr, beta_arr;

            size_t w_cursor = 0;
            size_t s_cursor = 0;
            for (int bi = 0; bi < bcount; ++bi) {
                const auto& ov = impl_->overlaps[batch_ovl_ids[bi]];
                const int npao_u = u_npao[ov.dst_u];
                gdescs[bi] = {u_pao_off[ov.dst_u], npao_u, v_col_off[ov.src_u], ov.n_s, w_cursor};
                h_A[bi] = d_W_gathered.get() + w_cursor;
                h_B[bi] = d_X_pno.get() + u_x_off[ov.dst_u];
                if (impl_->overlaps_resident) {
                    h_C[bi] = impl_->d_S_pno.get() + ov.s_off;
                } else {
                    batch_s_local_off[bi] = s_cursor;
                    h_C[bi] = d_S_batch.get() + s_cursor;
                    s_cursor += static_cast<size_t>(ov.n_d) * static_cast<size_t>(ov.n_s);
                }
                w_cursor += static_cast<size_t>(npao_u) * static_cast<size_t>(ov.n_s);

                if (!m_arr.empty() && m_arr.back() == ov.n_s && n_arr.back() == ov.n_d &&
                    k_arr.back() == npao_u) {
                    gsize_arr.back() += 1;
                } else {
                    transa_arr.push_back(CUBLAS_OP_N);
                    transb_arr.push_back(CUBLAS_OP_T);
                    m_arr.push_back(ov.n_s);
                    n_arr.push_back(ov.n_d);
                    k_arr.push_back(npao_u);
                    alpha_arr.push_back(1.0);
                    beta_arr.push_back(0.0);
                    lda_arr.push_back(ov.n_s);
                    ldb_arr.push_back(ov.n_d);
                    ldc_arr.push_back(ov.n_s);
                    gsize_arr.push_back(1);
                }
            }

            GpuBuf<GatherEdgeDesc> d_gdescs(bcount, "DLPNO gather descs");
            GpuBuf<const double*> d_A(bcount, "DLPNO ovl ptr A");
            GpuBuf<const double*> d_B(bcount, "DLPNO ovl ptr B");
            GpuBuf<double*> d_C(bcount, "DLPNO ovl ptr C");

            CHECK_CUDA(cudaMemcpyAsync(d_gdescs.get(), gdescs.data(), bcount * sizeof(GatherEdgeDesc),
                                       cudaMemcpyHostToDevice, stream_handle));
            CHECK_CUDA(cudaMemcpyAsync(d_A.get(), h_A.data(), bcount * sizeof(const double*),
                                       cudaMemcpyHostToDevice, stream_handle));
            CHECK_CUDA(cudaMemcpyAsync(d_B.get(), h_B.data(), bcount * sizeof(const double*),
                                       cudaMemcpyHostToDevice, stream_handle));
            CHECK_CUDA(cudaMemcpyAsync(d_C.get(), h_C.data(), bcount * sizeof(double*),
                                       cudaMemcpyHostToDevice, stream_handle));

            gather_w_for_edges_kernel<<<static_cast<unsigned int>(bcount), 256, 0, stream_handle>>>(
                bcount, static_cast<int>(chunk_cols),
                d_gdescs.get(), d_pao_idx.get(), d_W_chunk.get(), d_W_gathered.get());
            CHECK_CUDA(cudaGetLastError());

            CHECK_CUBLAS(cublasDgemmGroupedBatched(
                cublas_handle,
                transa_arr.data(), transb_arr.data(),
                m_arr.data(), n_arr.data(), k_arr.data(),
                alpha_arr.data(),
                d_A.get(), lda_arr.data(),
                d_B.get(), ldb_arr.data(),
                beta_arr.data(),
                d_C.get(), ldc_arr.data(),
                static_cast<int>(gsize_arr.size()),
                gsize_arr.data()));

            if (!impl_->overlaps_resident) {
                std::vector<double> h_S_batch(batch_s_elems);
                CHECK_CUDA(cudaMemcpyAsync(h_S_batch.data(), d_S_batch.get(),
                                           batch_s_elems * sizeof(double),
                                           cudaMemcpyDeviceToHost, stream_handle));
                CHECK_CUDA(cudaStreamSynchronize(stream_handle));
                for (int bi = 0; bi < bcount; ++bi) {
                    const auto& ov = impl_->overlaps[batch_ovl_ids[bi]];
                    const size_t el = static_cast<size_t>(ov.n_d) * static_cast<size_t>(ov.n_s);
                    std::memcpy(impl_->h_S_pno.data() + ov.s_off,
                                h_S_batch.data() + batch_s_local_off[bi],
                                el * sizeof(double));
                }
            } else {
                CHECK_CUDA(cudaStreamSynchronize(stream_handle));
            }
        }
        t_xt_w_s += secs_since(t1);
        timer_off("cuEST PNO Overlaps: Gather + X^T*W");

        v_start = v_end;
    }

    impl_->initialized = true;
    outfile->Printf(
        "\n    cuEST PNO Overlaps summary: upload=%.3fs, S*X=%.3fs, gather+X^T*W=%.3fs\n"
        "      unique_pairs=%d, unique_overlaps=%zu, edges=%zu, S_pno=%.3f GiB (%s), src_chunks=%zu\n\n",
        t_upload_s, t_sx_s, t_xt_w_s,
        n_upairs, impl_->overlaps.size(), impl_->edges.size(),
        static_cast<double>(s_pno_bytes) / (1024.0 * 1024.0 * 1024.0),
        impl_->overlaps_resident ? "GPU-resident" : "host-streamed",
        n_src_chunks);
}

DlpnoGpuLmp2Result DlpnoGpuLmp2::solve_lmp2(
    const SharedMatrix& F_lmo,
    const std::vector<std::pair<int, int>>& ij_to_i_j,
    const std::vector<int>& ij_to_ji,
    const std::vector<SharedMatrix>& K_iajb,
    std::vector<SharedMatrix>& T_iajb,
    std::vector<SharedMatrix>& Tt_iajb,
    const std::vector<SharedVector>& e_pno,
    const std::vector<int>& n_pno,
    Options& options) {
    using clock = std::chrono::steady_clock;
    auto secs_since = [](clock::time_point t0) {
        return std::chrono::duration<double>(clock::now() - t0).count();
    };

    if (!impl_->initialized) {
        throw PSIEXCEPTION("DlpnoGpuLmp2::solve_lmp2 called before compute_pno_overlaps.");
    }

    cuest_common::ensure_cuest_initialized();
    CublasStateGuard cublas_guard;

    const double e_conv = options.get_double("E_CONVERGENCE");
    const double r_conv = options.get_double("R_CONVERGENCE");
    const int max_iter = options.get_int("DLPNO_MAXITER");
    const int diis_max_vecs = std::max(1, options.get_int("DIIS_MAX_VECS"));

    outfile->Printf("\n  ==> Local MP2 (cuEST GPU) <==\n\n");
    outfile->Printf("    E_CONVERGENCE = %.2e\n", e_conv);
    outfile->Printf("    R_CONVERGENCE = %.2e\n\n", r_conv);
    outfile->Printf("                     Corr. Energy    Delta E     Max R\n");

    DlpnoGpuLmp2Result result{};
    const int n_upairs = impl_->n_upairs;
    if (n_upairs == 0) {
        return result;
    }

    // 1. Lay out unique pairs u (i <= j) and ordered pairs ij for T_all.
    const int n_lmo_pairs = impl_->n_lmo_pairs;
    std::vector<size_t> all_pair_off(n_lmo_pairs, 0);
    size_t total_all_elems = 0;
    for (int ij = 0; ij < n_lmo_pairs; ++ij) {
        all_pair_off[ij] = total_all_elems;
        if (n_pno[ij] > 0) {
            total_all_elems += static_cast<size_t>(n_pno[ij]) * static_cast<size_t>(n_pno[ij]);
        }
    }

    std::vector<UniquePairDeviceDesc> h_pairs(n_upairs);
    size_t total_u_elems = 0;
    int total_e_elems = 0;
    for (int u = 0; u < n_upairs; ++u) {
        const int ij = impl_->unique_pairs[u];
        const int ji = ij_to_ji[ij];
        const int i = ij_to_i_j[ij].first;
        const int j = ij_to_i_j[ij].second;
        const int np = n_pno[ij];
        const double w = (i == j) ? 1.0 : 2.0;

        h_pairs[u] = {
            total_u_elems,
            all_pair_off[ij],
            all_pair_off[ji],
            total_e_elems,
            np,
            F_lmo->get(i, i) + F_lmo->get(j, j),
            w,
            std::sqrt(w),
        };
        total_u_elems += static_cast<size_t>(np) * static_cast<size_t>(np);
        total_e_elems += np;
    }

    // 2. Check GPU memory budget for state + DIIS + residual GEMM batches.
    size_t free_bytes = 0;
    const size_t current_free_budget = compute_gpu_budget(options, &free_bytes);
    const size_t s_res_bytes = impl_->overlaps_resident ? impl_->d_S_pno.bytes() : 0;
    // Budget was originally computed before allocating d_S_pno; cap remaining against both cap and free.
    const size_t rem_cap = (impl_->budget_at_ovl > s_res_bytes) ? (impl_->budget_at_ovl - s_res_bytes) : 0;
    const size_t budget = std::min(rem_cap, current_free_budget);

    const size_t state_bytes =
        (5 * total_u_elems + total_all_elems + static_cast<size_t>(total_e_elems) +
         2 * static_cast<size_t>(n_upairs)) * sizeof(double) +
        static_cast<size_t>(n_upairs) * sizeof(UniquePairDeviceDesc);

    if (state_bytes > budget) {
        std::ostringstream msg;
        msg << "DLPNO cuEST LMP2: pair amplitude state (" << state_bytes
            << " B) exceeds remaining GPU budget " << budget << " B (S_pno_resident=" << s_res_bytes
            << " B, free=" << free_bytes << " B).";
        throw PSIEXCEPTION(msg.str());
    }

    size_t rem_after_state = budget - state_bytes;

    // Decide GPU vs host DIIS history based on remaining budget (leave >= half for GEMM batches).
    const size_t gpu_diis_bytes = 2ULL * static_cast<size_t>(diis_max_vecs) * total_u_elems * sizeof(double);
    const bool use_gpu_diis = (gpu_diis_bytes <= rem_after_state / 2);
    if (use_gpu_diis) {
        rem_after_state -= gpu_diis_bytes;
    }

    // Pack and upload initial K_u, T_u, Tt_u, T_all, e_u.
    std::vector<double> h_K_u(total_u_elems);
    std::vector<double> h_T_u(total_u_elems);
    std::vector<double> h_e_u(total_e_elems);
    for (int u = 0; u < n_upairs; ++u) {
        const int ij = impl_->unique_pairs[u];
        const size_t n2 = static_cast<size_t>(h_pairs[u].np) * static_cast<size_t>(h_pairs[u].np);
        std::memcpy(h_K_u.data() + h_pairs[u].u_mat_off, K_iajb[ij]->pointer()[0], n2 * sizeof(double));
        std::memcpy(h_T_u.data() + h_pairs[u].u_mat_off, T_iajb[ij]->pointer()[0], n2 * sizeof(double));
        std::memcpy(h_e_u.data() + h_pairs[u].e_off, e_pno[ij]->pointer(),
                    static_cast<size_t>(h_pairs[u].np) * sizeof(double));
    }

    GpuBuf<UniquePairDeviceDesc> d_pairs(n_upairs, "DLPNO pair descs");
    GpuBuf<double> d_K_u(total_u_elems, "DLPNO K_u");
    GpuBuf<double> d_T_u(total_u_elems, "DLPNO T_u");
    GpuBuf<double> d_Tt_u(total_u_elems, "DLPNO Tt_u");
    GpuBuf<double> d_R_u(total_u_elems, "DLPNO R_u");
    GpuBuf<double> d_R_w(total_u_elems, "DLPNO R_weighted");
    GpuBuf<double> d_T_all(total_all_elems, "DLPNO T_all");
    GpuBuf<double> d_e_u(total_e_elems, "DLPNO e_u");
    GpuBuf<double> d_pair_e(n_upairs, "DLPNO pair_e");
    GpuBuf<double> d_pair_rms(n_upairs, "DLPNO pair_rms");

    CHECK_CUDA(cudaMemcpyAsync(d_pairs.get(), h_pairs.data(), n_upairs * sizeof(UniquePairDeviceDesc),
                               cudaMemcpyHostToDevice, stream_handle));
    CHECK_CUDA(cudaMemcpyAsync(d_K_u.get(), h_K_u.data(), total_u_elems * sizeof(double),
                               cudaMemcpyHostToDevice, stream_handle));
    CHECK_CUDA(cudaMemcpyAsync(d_T_u.get(), h_T_u.data(), total_u_elems * sizeof(double),
                               cudaMemcpyHostToDevice, stream_handle));
    CHECK_CUDA(cudaMemcpyAsync(d_e_u.get(), h_e_u.data(), total_e_elems * sizeof(double),
                               cudaMemcpyHostToDevice, stream_handle));

    // Initialize d_Tt_u and d_T_all (both ij and ji) from initial d_T_u.
    form_tt_and_mirror_t_all_kernel<<<static_cast<unsigned int>(n_upairs), 256, 0, stream_handle>>>(
        n_upairs, d_pairs.get(), d_T_u.get(), d_Tt_u.get(), d_T_all.get());
    CHECK_CUDA(cudaGetLastError());

    // 3. Pre-plan residual GEMM batches so every iteration launches with zero host pointer rebuilds.
    struct ResidualBatch {
        std::vector<int> edge_ids;  // sorted by (n_d, n_s) for cublasDgemmGroupedBatched
        size_t m_elems = 0;
        size_t p_elems = 0;
        size_t s_stream_elems = 0;
        std::vector<size_t> s_stream_off;  // local offset in d_S_batch (streaming mode only)

        // cuBLAS grouped-batched host metadata for Step 1 (M = S * T_src) & Step 2 (P = M * S^T)
        std::vector<cublasOperation_t> opN, opT;
        std::vector<int> m1, n1, k1, lda1, ldb1, ldc1, gsize;
        std::vector<int> m2, n2, k2, lda2, ldb2, ldc2;
        std::vector<double> alpha1, beta0;

        // Device pointer arrays (Step 1 & Step 2)
        GpuBuf<const double*> d_A1, d_B1, d_A2, d_B2;
        GpuBuf<double*> d_C1, d_C2;

        // Deterministic per-dst_u reduction CSR
        int n_active_dst = 0;
        GpuBuf<int> d_dst_u_list;
        GpuBuf<int> d_dst_csr_start;
        GpuBuf<int> d_dst_csr_end;
        GpuBuf<size_t> d_csr_p_off;
        GpuBuf<double> d_csr_weight;
    };

    const size_t total_edges = impl_->edges.size();
    const size_t ptr_reserve = total_edges * (6 * sizeof(void*) + sizeof(size_t) + sizeof(double) + 16);
    const size_t scratch_cap =
        (rem_after_state > ptr_reserve)
            ? std::min<size_t>(512ULL << 20, (rem_after_state - ptr_reserve) * 3 / 4)
            : (rem_after_state / 2);

    std::vector<ResidualBatch> batches;
    size_t max_m_elems = 0;
    size_t max_p_elems = 0;
    size_t max_s_stream_elems = 0;

    if (total_edges > 0) {
        // Reserve reusable shared M, P (and optional streaming S) buffers across batches.
        size_t e_pos = 0;
        while (e_pos < total_edges) {
            ResidualBatch b;
            while (e_pos < total_edges) {
                const auto& e = impl_->edges[e_pos];
                const size_t m_el = static_cast<size_t>(e.n_d) * static_cast<size_t>(e.n_s);
                const size_t p_el = static_cast<size_t>(e.n_d) * static_cast<size_t>(e.n_d);
                const size_t s_el = impl_->overlaps_resident ? 0 : m_el;
                const size_t next_bytes =
                    (b.m_elems + m_el + b.p_elems + p_el + b.s_stream_elems + s_el) * sizeof(double);
                if (!b.edge_ids.empty() && next_bytes > scratch_cap) {
                    break;
                }
                if (b.edge_ids.empty() && next_bytes > rem_after_state) {
                    std::ostringstream msg;
                    msg << "DLPNO cuEST LMP2: single coupling edge scratch (" << next_bytes
                        << " B) exceeds remaining GPU budget " << rem_after_state << " B.";
                    throw PSIEXCEPTION(msg.str());
                }
                b.edge_ids.push_back(static_cast<int>(e_pos));
                b.m_elems += m_el;
                b.p_elems += p_el;
                b.s_stream_elems += s_el;
                ++e_pos;
            }
            max_m_elems = std::max(max_m_elems, b.m_elems);
            max_p_elems = std::max(max_p_elems, b.p_elems);
            max_s_stream_elems = std::max(max_s_stream_elems, b.s_stream_elems);
            batches.push_back(std::move(b));
        }
    }

    GpuBuf<double> d_M_scratch(max_m_elems, "DLPNO LMP2 M scratch");
    GpuBuf<double> d_P_scratch(max_p_elems, "DLPNO LMP2 P scratch");
    GpuBuf<double> d_S_stream(impl_->overlaps_resident ? 0 : max_s_stream_elems, "DLPNO LMP2 S stream");

    for (auto& b : batches) {
        std::sort(b.edge_ids.begin(), b.edge_ids.end(), [&](int a, int c) {
            const auto& ea = impl_->edges[a];
            const auto& ec = impl_->edges[c];
            return std::make_tuple(ea.n_d, ea.n_s, ea.dst_u) <
                   std::make_tuple(ec.n_d, ec.n_s, ec.dst_u);
        });

        const int bc = static_cast<int>(b.edge_ids.size());
        std::vector<const double*> h_A1(bc), h_B1(bc), h_A2(bc), h_B2(bc);
        std::vector<double*> h_C1(bc), h_C2(bc);
        if (!impl_->overlaps_resident) b.s_stream_off.resize(bc, 0);

        // Map dst_u -> list of (p_off, weight) in deterministic edge_id order.
        std::map<int, std::vector<std::pair<size_t, double>>> dst_map;

        size_t m_cur = 0;
        size_t p_cur = 0;
        size_t s_cur = 0;
        for (int bi = 0; bi < bc; ++bi) {
            const auto& e = impl_->edges[b.edge_ids[bi]];
            const double* s_ptr = nullptr;
            if (impl_->overlaps_resident) {
                s_ptr = impl_->d_S_pno.get() + impl_->overlaps[e.ovl_id].s_off;
            } else {
                b.s_stream_off[bi] = s_cur;
                s_ptr = d_S_stream.get() + s_cur;
                s_cur += static_cast<size_t>(e.n_d) * static_cast<size_t>(e.n_s);
            }
            const double* t_ptr = d_T_all.get() + all_pair_off[e.src_ij];
            double* m_ptr = d_M_scratch.get() + m_cur;
            double* p_ptr = d_P_scratch.get() + p_cur;

            // Step 1: M_col[n_s, n_d] = T_col[n_s, n_s] * S_col[n_s, n_d]
            h_A1[bi] = t_ptr;
            h_B1[bi] = s_ptr;
            h_C1[bi] = m_ptr;
            // Step 2: P_col[n_d, n_d] = S_col^T[n_d, n_s] * M_col[n_s, n_d]
            h_A2[bi] = s_ptr;
            h_B2[bi] = m_ptr;
            h_C2[bi] = p_ptr;

            dst_map[e.dst_u].emplace_back(p_cur, e.weight);

            m_cur += static_cast<size_t>(e.n_d) * static_cast<size_t>(e.n_s);
            p_cur += static_cast<size_t>(e.n_d) * static_cast<size_t>(e.n_d);

            if (!b.gsize.empty() && b.m1.back() == e.n_s && b.n1.back() == e.n_d) {
                b.gsize.back() += 1;
            } else {
                b.opN.push_back(CUBLAS_OP_N);
                b.opT.push_back(CUBLAS_OP_T);
                b.alpha1.push_back(1.0);
                b.beta0.push_back(0.0);

                b.m1.push_back(e.n_s);
                b.n1.push_back(e.n_d);
                b.k1.push_back(e.n_s);
                b.lda1.push_back(e.n_s);
                b.ldb1.push_back(e.n_s);
                b.ldc1.push_back(e.n_s);

                b.m2.push_back(e.n_d);
                b.n2.push_back(e.n_d);
                b.k2.push_back(e.n_s);
                b.lda2.push_back(e.n_s);
                b.ldb2.push_back(e.n_s);
                b.ldc2.push_back(e.n_d);

                b.gsize.push_back(1);
            }
        }

        b.d_A1 = GpuBuf<const double*>(bc, "DLPNO LMP2 A1");
        b.d_B1 = GpuBuf<const double*>(bc, "DLPNO LMP2 B1");
        b.d_C1 = GpuBuf<double*>(bc, "DLPNO LMP2 C1");
        b.d_A2 = GpuBuf<const double*>(bc, "DLPNO LMP2 A2");
        b.d_B2 = GpuBuf<const double*>(bc, "DLPNO LMP2 B2");
        b.d_C2 = GpuBuf<double*>(bc, "DLPNO LMP2 C2");

        CHECK_CUDA(cudaMemcpyAsync(b.d_A1.get(), h_A1.data(), bc * sizeof(const double*), cudaMemcpyHostToDevice, stream_handle));
        CHECK_CUDA(cudaMemcpyAsync(b.d_B1.get(), h_B1.data(), bc * sizeof(const double*), cudaMemcpyHostToDevice, stream_handle));
        CHECK_CUDA(cudaMemcpyAsync(b.d_C1.get(), h_C1.data(), bc * sizeof(double*), cudaMemcpyHostToDevice, stream_handle));
        CHECK_CUDA(cudaMemcpyAsync(b.d_A2.get(), h_A2.data(), bc * sizeof(const double*), cudaMemcpyHostToDevice, stream_handle));
        CHECK_CUDA(cudaMemcpyAsync(b.d_B2.get(), h_B2.data(), bc * sizeof(const double*), cudaMemcpyHostToDevice, stream_handle));
        CHECK_CUDA(cudaMemcpyAsync(b.d_C2.get(), h_C2.data(), bc * sizeof(double*), cudaMemcpyHostToDevice, stream_handle));

        std::vector<int> h_dst_u, h_csr_start, h_csr_end;
        std::vector<size_t> h_csr_p_off;
        std::vector<double> h_csr_weight;
        h_dst_u.reserve(dst_map.size());
        h_csr_start.reserve(dst_map.size());
        h_csr_end.reserve(dst_map.size());
        h_csr_p_off.reserve(bc);
        h_csr_weight.reserve(bc);

        for (const auto& kv : dst_map) {
            h_dst_u.push_back(kv.first);
            h_csr_start.push_back(static_cast<int>(h_csr_p_off.size()));
            for (const auto& pw : kv.second) {
                h_csr_p_off.push_back(pw.first);
                h_csr_weight.push_back(pw.second);
            }
            h_csr_end.push_back(static_cast<int>(h_csr_p_off.size()));
        }
        b.n_active_dst = static_cast<int>(h_dst_u.size());
        b.d_dst_u_list = GpuBuf<int>(b.n_active_dst, "DLPNO LMP2 dst_u");
        b.d_dst_csr_start = GpuBuf<int>(b.n_active_dst, "DLPNO LMP2 csr_start");
        b.d_dst_csr_end = GpuBuf<int>(b.n_active_dst, "DLPNO LMP2 csr_end");
        b.d_csr_p_off = GpuBuf<size_t>(h_csr_p_off.size(), "DLPNO LMP2 csr_p_off");
        b.d_csr_weight = GpuBuf<double>(h_csr_weight.size(), "DLPNO LMP2 csr_weight");

        CHECK_CUDA(cudaMemcpyAsync(b.d_dst_u_list.get(), h_dst_u.data(), b.n_active_dst * sizeof(int), cudaMemcpyHostToDevice, stream_handle));
        CHECK_CUDA(cudaMemcpyAsync(b.d_dst_csr_start.get(), h_csr_start.data(), b.n_active_dst * sizeof(int), cudaMemcpyHostToDevice, stream_handle));
        CHECK_CUDA(cudaMemcpyAsync(b.d_dst_csr_end.get(), h_csr_end.data(), b.n_active_dst * sizeof(int), cudaMemcpyHostToDevice, stream_handle));
        CHECK_CUDA(cudaMemcpyAsync(b.d_csr_p_off.get(), h_csr_p_off.data(), h_csr_p_off.size() * sizeof(size_t), cudaMemcpyHostToDevice, stream_handle));
        CHECK_CUDA(cudaMemcpyAsync(b.d_csr_weight.get(), h_csr_weight.data(), h_csr_weight.size() * sizeof(double), cudaMemcpyHostToDevice, stream_handle));
        // Ensure all pageable host staging buffers complete DMA before leaving loop scope.
        CHECK_CUDA(cudaStreamSynchronize(stream_handle));
    }

    // 4. Allocate Pulay DIIS history (GPU-resident when budget allows, host fallback otherwise).
    std::vector<GpuBuf<double>> d_diis_e, d_diis_t;
    std::vector<std::vector<double>> h_diis_e, h_diis_t;
    if (use_gpu_diis) {
        d_diis_e.resize(diis_max_vecs);
        d_diis_t.resize(diis_max_vecs);
        for (int k = 0; k < diis_max_vecs; ++k) {
            d_diis_e[k] = GpuBuf<double>(total_u_elems, "DLPNO DIIS E");
            d_diis_t[k] = GpuBuf<double>(total_u_elems, "DLPNO DIIS T");
        }
    } else {
        h_diis_e.resize(diis_max_vecs, std::vector<double>(total_u_elems, 0.0));
        h_diis_t.resize(diis_max_vecs, std::vector<double>(total_u_elems, 0.0));
    }
    std::vector<std::vector<double>> diis_B(diis_max_vecs, std::vector<double>(diis_max_vecs, 0.0));
    int diis_nvecs = 0;

    std::vector<double> h_pair_e(n_upairs, 0.0);
    std::vector<double> h_pair_rms(n_upairs, 0.0);
    std::vector<double> h_S_stream_stage(impl_->overlaps_resident ? 0 : max_s_stream_elems);

    int iteration = 0;
    double e_curr = 0.0, e_prev = 0.0, r_curr = 0.0;
    bool e_converged = false, r_converged = false;
    double t_res_gemm_s = 0.0;
    double t_upd_diis_s = 0.0;

    // 5. LMP2 iteration loop.
    while (!(e_converged && r_converged)) {
        timer_on("cuEST LMP2: Residual GEMMs");
        auto t0 = clock::now();

        init_residual_diag_kernel<<<static_cast<unsigned int>(n_upairs), 256, 0, stream_handle>>>(
            n_upairs, d_pairs.get(), d_K_u.get(), d_T_u.get(), d_e_u.get(), d_R_u.get());
        CHECK_CUDA(cudaGetLastError());

        for (const auto& b : batches) {
            if (!impl_->overlaps_resident) {
                for (size_t bi = 0; bi < b.edge_ids.size(); ++bi) {
                    const auto& e = impl_->edges[b.edge_ids[bi]];
                    const auto& ov = impl_->overlaps[e.ovl_id];
                    const size_t el = static_cast<size_t>(e.n_d) * static_cast<size_t>(e.n_s);
                    std::memcpy(h_S_stream_stage.data() + b.s_stream_off[bi],
                                impl_->h_S_pno.data() + ov.s_off, el * sizeof(double));
                }
                CHECK_CUDA(cudaMemcpyAsync(d_S_stream.get(), h_S_stream_stage.data(),
                                           b.s_stream_elems * sizeof(double),
                                           cudaMemcpyHostToDevice, stream_handle));
            }

            // Step 1: M = S * T_src
            CHECK_CUBLAS(cublasDgemmGroupedBatched(
                cublas_handle,
                b.opN.data(), b.opN.data(),
                b.m1.data(), b.n1.data(), b.k1.data(),
                b.alpha1.data(),
                b.d_A1.get(), b.lda1.data(),
                b.d_B1.get(), b.ldb1.data(),
                b.beta0.data(),
                b.d_C1.get(), b.ldc1.data(),
                static_cast<int>(b.gsize.size()),
                b.gsize.data()));

            // Step 2: P = M * S^T
            CHECK_CUBLAS(cublasDgemmGroupedBatched(
                cublas_handle,
                b.opT.data(), b.opN.data(),
                b.m2.data(), b.n2.data(), b.k2.data(),
                b.alpha1.data(),
                b.d_A2.get(), b.lda2.data(),
                b.d_B2.get(), b.ldb2.data(),
                b.beta0.data(),
                b.d_C2.get(), b.ldc2.data(),
                static_cast<int>(b.gsize.size()),
                b.gsize.data()));

            // Step 3: Deterministic per-dst_u weighted reduction into d_R_u
            accum_edge_products_kernel<<<static_cast<unsigned int>(b.n_active_dst), 256, 0, stream_handle>>>(
                b.n_active_dst,
                b.d_dst_u_list.get(), b.d_dst_csr_start.get(), b.d_dst_csr_end.get(),
                b.d_csr_p_off.get(), b.d_csr_weight.get(),
                d_pairs.get(), d_P_scratch.get(), d_R_u.get());
            CHECK_CUDA(cudaGetLastError());
        }
        CHECK_CUDA(cudaStreamSynchronize(stream_handle));
        t_res_gemm_s += secs_since(t0);
        timer_off("cuEST LMP2: Residual GEMMs");

        timer_on("cuEST LMP2: Reduce + Update + DIIS");
        auto t1 = clock::now();

        pair_energy_rms_and_weighted_r_kernel<<<static_cast<unsigned int>(n_upairs), 256, 0, stream_handle>>>(
            n_upairs, d_pairs.get(), d_K_u.get(), d_R_u.get(), d_Tt_u.get(),
            d_R_w.get(), d_pair_e.get(), d_pair_rms.get());
        CHECK_CUDA(cudaGetLastError());

        CHECK_CUDA(cudaMemcpyAsync(h_pair_e.data(), d_pair_e.get(), n_upairs * sizeof(double),
                                   cudaMemcpyDeviceToHost, stream_handle));
        CHECK_CUDA(cudaMemcpyAsync(h_pair_rms.data(), d_pair_rms.get(), n_upairs * sizeof(double),
                                   cudaMemcpyDeviceToHost, stream_handle));
        CHECK_CUDA(cudaStreamSynchronize(stream_handle));

        e_prev = e_curr;
        e_curr = 0.0;
        r_curr = 0.0;
        for (int u = 0; u < n_upairs; ++u) {
            e_curr += h_pair_e[u];
            r_curr = std::max(r_curr, h_pair_rms[u]);
        }

        r_converged = (std::fabs(r_curr) < r_conv);
        e_converged = (std::fabs(e_curr - e_prev) < e_conv);

        // Jacobi amplitude update
        jacobi_update_t_kernel<<<static_cast<unsigned int>(n_upairs), 256, 0, stream_handle>>>(
            n_upairs, d_pairs.get(), d_R_u.get(), d_e_u.get(), d_T_u.get());
        CHECK_CUDA(cudaGetLastError());

        // Pulay DIIS (LargestError eviction)
        int slot = 0;
        if (diis_nvecs < diis_max_vecs) {
            slot = diis_nvecs++;
        } else {
            double worst = -1.0;
            for (int k = 0; k < diis_nvecs; ++k) {
                if (diis_B[k][k] > worst) {
                    worst = diis_B[k][k];
                    slot = k;
                }
            }
        }

        if (use_gpu_diis) {
            CHECK_CUDA(cudaMemcpyAsync(d_diis_e[slot].get(), d_R_w.get(), total_u_elems * sizeof(double),
                                       cudaMemcpyDeviceToDevice, stream_handle));
            CHECK_CUDA(cudaMemcpyAsync(d_diis_t[slot].get(), d_T_u.get(), total_u_elems * sizeof(double),
                                       cudaMemcpyDeviceToDevice, stream_handle));
            for (int k = 0; k < diis_nvecs; ++k) {
                double dot = 0.0;
                // Chunk if total_u_elems > INT_MAX (safe for any problem size).
                size_t pos = 0;
                while (pos < total_u_elems) {
                    const int n_chunk = static_cast<int>(
                        std::min<size_t>(total_u_elems - pos, static_cast<size_t>(std::numeric_limits<int>::max())));
                    double partial = 0.0;
                    CHECK_CUBLAS(cublasDdot(cublas_handle, n_chunk, d_diis_e[slot].get() + pos, 1,
                                            d_diis_e[k].get() + pos, 1, &partial));
                    dot += partial;
                    pos += static_cast<size_t>(n_chunk);
                }
                diis_B[slot][k] = diis_B[k][slot] = dot;
            }
            std::vector<double> weights;
            if (solve_pulay_diis(diis_B, diis_nvecs, slot, weights)) {
                CHECK_CUDA(cudaMemsetAsync(d_T_u.get(), 0, total_u_elems * sizeof(double), stream_handle));
                for (int k = 0; k < diis_nvecs; ++k) {
                    if (weights[k] == 0.0) continue;
                    size_t pos = 0;
                    while (pos < total_u_elems) {
                        const int n_chunk = static_cast<int>(
                            std::min<size_t>(total_u_elems - pos, static_cast<size_t>(std::numeric_limits<int>::max())));
                        CHECK_CUBLAS(cublasDaxpy(cublas_handle, n_chunk, &weights[k],
                                                 d_diis_t[k].get() + pos, 1, d_T_u.get() + pos, 1));
                        pos += static_cast<size_t>(n_chunk);
                    }
                }
            }
        } else {
            CHECK_CUDA(cudaMemcpyAsync(h_diis_e[slot].data(), d_R_w.get(), total_u_elems * sizeof(double),
                                       cudaMemcpyDeviceToHost, stream_handle));
            CHECK_CUDA(cudaMemcpyAsync(h_diis_t[slot].data(), d_T_u.get(), total_u_elems * sizeof(double),
                                       cudaMemcpyDeviceToHost, stream_handle));
            CHECK_CUDA(cudaStreamSynchronize(stream_handle));
            for (int k = 0; k < diis_nvecs; ++k) {
                double dot = 0.0;
                const double* a = h_diis_e[slot].data();
                const double* b = h_diis_e[k].data();
                for (size_t idx = 0; idx < total_u_elems; ++idx) dot += a[idx] * b[idx];
                diis_B[slot][k] = diis_B[k][slot] = dot;
            }
            std::vector<double> weights;
            if (solve_pulay_diis(diis_B, diis_nvecs, slot, weights)) {
                std::fill(h_T_u.begin(), h_T_u.end(), 0.0);
                for (int k = 0; k < diis_nvecs; ++k) {
                    const double wk = weights[k];
                    if (wk == 0.0) continue;
                    const double* src = h_diis_t[k].data();
                    for (size_t idx = 0; idx < total_u_elems; ++idx) h_T_u[idx] += wk * src[idx];
                }
                CHECK_CUDA(cudaMemcpyAsync(d_T_u.get(), h_T_u.data(), total_u_elems * sizeof(double),
                                           cudaMemcpyHostToDevice, stream_handle));
            }
        }

        // Refresh Tt_u and mirror T_all for next iteration (and final state)
        form_tt_and_mirror_t_all_kernel<<<static_cast<unsigned int>(n_upairs), 256, 0, stream_handle>>>(
            n_upairs, d_pairs.get(), d_T_u.get(), d_Tt_u.get(), d_T_all.get());
        CHECK_CUDA(cudaGetLastError());
        CHECK_CUDA(cudaStreamSynchronize(stream_handle));

        t_upd_diis_s += secs_since(t1);
        timer_off("cuEST LMP2: Reduce + Update + DIIS");

        outfile->Printf("  @LMP2 iter %3d: %16.12f %10.3e %10.3e\n", iteration, e_curr, e_curr - e_prev, r_curr);
        iteration++;

        if (iteration > max_iter) {
            throw PSIEXCEPTION("Maximum DLPNO iterations exceeded.");
        }
    }

    // 6. Compute final OS/SS energies and sync converged T_iajb / Tt_iajb back to host.
    pair_os_energy_kernel<<<static_cast<unsigned int>(n_upairs), 256, 0, stream_handle>>>(
        n_upairs, d_pairs.get(), d_K_u.get(), d_T_u.get(), d_pair_e.get());
    CHECK_CUDA(cudaGetLastError());

    std::vector<double> h_Tt_u(total_u_elems);
    CHECK_CUDA(cudaMemcpyAsync(h_pair_e.data(), d_pair_e.get(), n_upairs * sizeof(double),
                               cudaMemcpyDeviceToHost, stream_handle));
    CHECK_CUDA(cudaMemcpyAsync(h_T_u.data(), d_T_u.get(), total_u_elems * sizeof(double),
                               cudaMemcpyDeviceToHost, stream_handle));
    CHECK_CUDA(cudaMemcpyAsync(h_Tt_u.data(), d_Tt_u.get(), total_u_elems * sizeof(double),
                               cudaMemcpyDeviceToHost, stream_handle));
    CHECK_CUDA(cudaStreamSynchronize(stream_handle));

    double e_os = 0.0;
    for (int u = 0; u < n_upairs; ++u) {
        e_os += h_pair_e[u];
        const int ij = impl_->unique_pairs[u];
        const int ji = ij_to_ji[ij];
        const int np = h_pairs[u].np;
        const size_t n2 = static_cast<size_t>(np) * static_cast<size_t>(np);
        std::memcpy(T_iajb[ij]->pointer()[0], h_T_u.data() + h_pairs[u].u_mat_off, n2 * sizeof(double));
        std::memcpy(Tt_iajb[ij]->pointer()[0], h_Tt_u.data() + h_pairs[u].u_mat_off, n2 * sizeof(double));
        if (ji != ij) {
            double** dst_t = T_iajb[ji]->pointer();
            double** dst_tt = Tt_iajb[ji]->pointer();
            const double* src_t = h_T_u.data() + h_pairs[u].u_mat_off;
            const double* src_tt = h_Tt_u.data() + h_pairs[u].u_mat_off;
            for (int a = 0; a < np; ++a) {
                for (int b = 0; b < np; ++b) {
                    dst_t[b][a] = src_t[a * np + b];
                    dst_tt[b][a] = src_tt[a * np + b];
                }
            }
        }
    }

    result.e_lmp2 = e_curr;
    result.e_lmp2_os = e_os;
    result.e_lmp2_ss = e_curr - e_os;
    result.iterations = iteration;

    outfile->Printf(
        "\n    cuEST LMP2 summary: iters=%d, residual_gemms=%.3fs, reduce+update+diis=%.3fs\n"
        "      batches=%zu, overlaps=%s, diis=%s\n\n",
        iteration, t_res_gemm_s, t_upd_diis_s,
        batches.size(),
        impl_->overlaps_resident ? "GPU-resident" : "host-streamed",
        use_gpu_diis ? "GPU" : "host");

    return result;
}

}  // namespace dlpno
}  // namespace psi

#endif  // USING_cuEST
