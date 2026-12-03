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

#include "dlpno_gpu_ccsd.h"
#include "sparse.h"

#include "psi4/libfock/cuESTCommon.h"
#include "psi4/libmints/basisset.h"
#include "psi4/libmints/matrix.h"
#include "psi4/liboptions/liboptions.h"
#include "psi4/libpsio/psio.h"
#include "psi4/libpsi4util/PsiOutStream.h"
#include "psi4/libpsi4util/exception.h"
#include "psi4/libqt/qt.h"
#include "psi4/psifiles.h"
#include "psi4/psi4-dec.h"

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cusolverDn.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <sstream>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

extern cublasHandle_t cublas_handle;
extern cusolverDnHandle_t cusolver_handle;
extern cudaStream_t stream_handle;

namespace psi {
namespace dlpno {

namespace {

template <typename T>
class CcsdGpuBuf {
    T* ptr_ = nullptr;
    size_t cap_ = 0;

   public:
    CcsdGpuBuf() = default;
    explicit CcsdGpuBuf(size_t count, const char* label = "DLPNO CCSD GPU buffer") {
        ensure(count, label);
    }
    ~CcsdGpuBuf() noexcept { reset(); }

    void reset() noexcept {
        if (ptr_) {
            cudaFree(ptr_);
            ptr_ = nullptr;
            cap_ = 0;
        }
    }

    void ensure(size_t count, const char* label = "DLPNO CCSD GPU buffer") {
        if (count <= cap_) return;
        reset();
        if (count == 0) return;
        const size_t bytes = count * sizeof(T);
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
        cap_ = count;
    }

    CcsdGpuBuf(const CcsdGpuBuf&) = delete;
    CcsdGpuBuf& operator=(const CcsdGpuBuf&) = delete;
    CcsdGpuBuf(CcsdGpuBuf&& other) noexcept : ptr_(other.ptr_), cap_(other.cap_) {
        other.ptr_ = nullptr;
        other.cap_ = 0;
    }
    CcsdGpuBuf& operator=(CcsdGpuBuf&& other) noexcept {
        if (this != &other) {
            reset();
            ptr_ = other.ptr_;
            cap_ = other.cap_;
            other.ptr_ = nullptr;
            other.cap_ = 0;
        }
        return *this;
    }

    T* get() const { return ptr_; }
    size_t capacity() const { return cap_; }
    size_t bytes() const { return cap_ * sizeof(T); }
};

template <typename T>
class CcsdPinnedBuf {
    T* ptr_ = nullptr;
    size_t cap_ = 0;

   public:
    CcsdPinnedBuf() = default;
    ~CcsdPinnedBuf() noexcept { reset(); }

    void reset() noexcept {
        if (ptr_) {
            cudaFreeHost(ptr_);
            ptr_ = nullptr;
            cap_ = 0;
        }
    }

    void ensure(size_t count, const char* label = "DLPNO CCSD pinned buffer") {
        if (count <= cap_) return;
        reset();
        if (count == 0) return;
        const size_t bytes = count * sizeof(T);
        cudaError_t err = cudaHostAlloc(reinterpret_cast<void**>(&ptr_), bytes, cudaHostAllocDefault);
        if (err != cudaSuccess) {
            std::ostringstream msg;
            msg << label << ": cudaHostAlloc of " << bytes << " B failed: " << cudaGetErrorString(err);
            throw PSIEXCEPTION(msg.str());
        }
        cap_ = count;
    }

    CcsdPinnedBuf(const CcsdPinnedBuf&) = delete;
    CcsdPinnedBuf& operator=(const CcsdPinnedBuf&) = delete;

    T* get() const { return ptr_; }
    size_t capacity() const { return cap_; }
};

class CcsdCublasGuard {
    cublasMath_t prev_math_ = CUBLAS_DEFAULT_MATH;
    cublasPointerMode_t prev_ptr_mode_ = CUBLAS_POINTER_MODE_HOST;
    bool restore_math_ = false;
    bool restore_ptr_mode_ = false;

   public:
    CcsdCublasGuard() {
        CHECK_CUBLAS(cublasSetStream(cublas_handle, stream_handle));
        CHECK_CUSOLVER(cusolverDnSetStream(cusolver_handle, stream_handle));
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
    ~CcsdCublasGuard() noexcept {
        if (restore_ptr_mode_) cublasSetPointerMode(cublas_handle, prev_ptr_mode_);
        if (restore_math_) cublasSetMathMode(cublas_handle, prev_math_);
    }
    CcsdCublasGuard(const CcsdCublasGuard&) = delete;
    CcsdCublasGuard& operator=(const CcsdCublasGuard&) = delete;
};

int ccsd_quantize_dim(int d) {
    if (d <= 16) return 16;
    if (d <= 64) return ((d + 15) / 16) * 16;
    if (d <= 512) return ((d + 31) / 32) * 32;
    return ((d + 63) / 64) * 64;
}

size_t ccsd_compute_gpu_budget(Options& options, size_t* free_out = nullptr) {
    const int cap_mb = options.get_int("DLPNO_GPU_MEMORY_MB");
    if (cap_mb < 0) {
        throw PSIEXCEPTION("DLPNO_GPU_MEMORY_MB must be >= 0.");
    }
    size_t free_bytes = 0, total_bytes = 0;
    if (!cuest_common::device_memory(&free_bytes, &total_bytes)) {
        throw PSIEXCEPTION("DLPNO cuEST CCSD Integrals: failed to query GPU memory via cudaMemGetInfo.");
    }
    if (free_out) *free_out = free_bytes;
    const size_t headroom = std::min<size_t>(512ULL << 20, total_bytes / 10);
    const size_t avail_free = (free_bytes > headroom) ? (free_bytes - headroom) : (free_bytes / 2);
    if (cap_mb > 0) {
        return std::min(static_cast<size_t>(cap_mb) << 20, avail_free);
    }
    return avail_free;
}

struct CcsdMetricPairSpan {
    int ribf_off;
    int naux_u;
};

// Gather padded symmetric metric blocks [B, A, A] (col-major, identity on padded diagonal).
__global__ void ccsd_gather_metric_padded_kernel(
    int B,
    int A,
    int naux_global,
    const CcsdMetricPairSpan* __restrict__ spans,
    const int* __restrict__ d_ribf_idx,
    const double* __restrict__ d_full_metric,
    double* __restrict__ d_L_chunk) {
    const int b = blockIdx.x;
    if (b >= B) return;

    const CcsdMetricPairSpan sp = spans[b];
    const size_t base = static_cast<size_t>(b) * static_cast<size_t>(A) * static_cast<size_t>(A);
    const int n2 = A * A;

    for (int t = threadIdx.x; t < n2; t += blockDim.x) {
        const int r = t % A;
        const int c = t / A;
        double val = 0.0;
        if (r < sp.naux_u && c < sp.naux_u) {
            const int gr = d_ribf_idx[sp.ribf_off + r];
            const int gc = d_ribf_idx[sp.ribf_off + c];
            val = d_full_metric[static_cast<size_t>(gr) * static_cast<size_t>(naux_global) + gc];
        } else if (r == c) {
            val = 1.0;
        }
        d_L_chunk[base + t] = val;
    }
}

// Gather q_pair [naux_u], q_io [naux_u, nlmo_u], q_jo [naux_u, nlmo_u] (if off_diag),
// q_iv_pao [naux_u, npao_u], and q_jv_pao [naux_u, npao_u] (if off_diag) directly on GPU.
__global__ void ccsd_gather_small_df_kernel(
    int naux_u,
    int nlmo_u,
    int npao_u,
    int i_lmo,
    int j_lmo,
    int naocc,
    int nbf,
    const int* __restrict__ d_pair_ribfs,
    const int* __restrict__ d_pair_lmos,
    const int* __restrict__ d_pair_paos,
    const int* __restrict__ d_q_to_center,
    const int* __restrict__ d_atom_nlmo,
    const int* __restrict__ d_atom_npao,
    const int* __restrict__ d_atom_lmo_dense,
    const int* __restrict__ d_atom_pao_dense,
    const size_t* __restrict__ d_qij_off,
    const double* __restrict__ d_qij_data,
    const size_t* __restrict__ d_qia_off,
    const double* __restrict__ d_qia_data,
    double* __restrict__ d_q_pair,
    double* __restrict__ d_q_io,
    double* __restrict__ d_q_jo,
    double* __restrict__ d_q_iv_pao,
    double* __restrict__ d_q_jv_pao) {
    const int q_ij = blockIdx.x;
    if (q_ij >= naux_u) return;

    const int q = d_pair_ribfs[q_ij];
    const int centerQ = d_q_to_center[q];
    const int nlmo_q = d_atom_nlmo[centerQ];
    const int npao_q = d_atom_npao[centerQ];
    const int* lmo_dense = d_atom_lmo_dense + static_cast<size_t>(centerQ) * static_cast<size_t>(naocc);
    const int* pao_dense = d_atom_pao_dense + static_cast<size_t>(centerQ) * static_cast<size_t>(nbf);

    const int i_loc = lmo_dense[i_lmo];
    const int j_loc = lmo_dense[j_lmo];
    const double* qij_q = d_qij_data + d_qij_off[q];
    const double* qia_q = d_qia_data + d_qia_off[q];

    if (threadIdx.x == 0) {
        d_q_pair[q_ij] = (i_loc >= 0 && j_loc >= 0) ? qij_q[static_cast<size_t>(i_loc) * nlmo_q + j_loc] : 0.0;
    }

    const size_t io_row = static_cast<size_t>(q_ij) * static_cast<size_t>(nlmo_u);
    for (int m_ij = threadIdx.x; m_ij < nlmo_u; m_ij += blockDim.x) {
        const int m_loc = lmo_dense[d_pair_lmos[m_ij]];
        d_q_io[io_row + m_ij] =
            (i_loc >= 0 && m_loc >= 0) ? qij_q[static_cast<size_t>(i_loc) * nlmo_q + m_loc] : 0.0;
        if (d_q_jo != nullptr) {
            d_q_jo[io_row + m_ij] =
                (j_loc >= 0 && m_loc >= 0) ? qij_q[static_cast<size_t>(j_loc) * nlmo_q + m_loc] : 0.0;
        }
    }

    const size_t iv_row = static_cast<size_t>(q_ij) * static_cast<size_t>(npao_u);
    for (int a_ij = threadIdx.x; a_ij < npao_u; a_ij += blockDim.x) {
        const int a_loc = pao_dense[d_pair_paos[a_ij]];
        d_q_iv_pao[iv_row + a_ij] =
            (i_loc >= 0 && a_loc >= 0) ? qia_q[static_cast<size_t>(i_loc) * npao_q + a_loc] : 0.0;
        if (d_q_jv_pao != nullptr) {
            d_q_jv_pao[iv_row + a_ij] =
                (j_loc >= 0 && a_loc >= 0) ? qia_q[static_cast<size_t>(j_loc) * npao_q + a_loc] : 0.0;
        }
    }
}

// Gather row-major [qn, nlmo_u, npao_cols] from GPU-resident sparse qia_data.
// Grid: (qn, nlmo_u), Block: 128.
__global__ void ccsd_gather_qov_slice_kernel(
    int q0,
    int qn,
    int nlmo_u,
    int npao_cols,
    int naocc,
    int nbf,
    const int* __restrict__ d_pair_ribfs,
    const int* __restrict__ d_pair_lmos,
    const int* __restrict__ d_pao_cols,
    const int* __restrict__ d_q_to_center,
    const int* __restrict__ d_atom_npao,
    const int* __restrict__ d_atom_lmo_dense,
    const int* __restrict__ d_atom_pao_dense,
    const size_t* __restrict__ d_qia_off,
    const double* __restrict__ d_qia_data,
    double* __restrict__ d_out) {
    const int q_loc = blockIdx.x;
    const int m_ij = blockIdx.y;
    if (q_loc >= qn || m_ij >= nlmo_u) return;

    const int q = d_pair_ribfs[q0 + q_loc];
    const int centerQ = d_q_to_center[q];
    const int npao_q = d_atom_npao[centerQ];
    const int m_loc = d_atom_lmo_dense[static_cast<size_t>(centerQ) * static_cast<size_t>(naocc) + d_pair_lmos[m_ij]];
    const int* pao_dense = d_atom_pao_dense + static_cast<size_t>(centerQ) * static_cast<size_t>(nbf);
    const double* qia_row = (m_loc >= 0) ? (d_qia_data + d_qia_off[q] + static_cast<size_t>(m_loc) * npao_q) : nullptr;
    double* dst = d_out + (static_cast<size_t>(q_loc) * nlmo_u + m_ij) * static_cast<size_t>(npao_cols);

    for (int a_ij = threadIdx.x; a_ij < npao_cols; a_ij += blockDim.x) {
        double val = 0.0;
        if (qia_row != nullptr) {
            const int a_loc = pao_dense[d_pao_cols[a_ij]];
            if (a_loc >= 0) val = qia_row[a_loc];
        }
        dst[a_ij] = val;
    }
}

// Gather row-major [qn, npao_rows, npao_cols] from GPU-resident sparse qab_data + compact uv_map.
// Grid: (qn, npao_rows), Block: 128.
__global__ void ccsd_gather_qab_slice_kernel(
    int q0,
    int qn,
    int npao_rows,
    int npao_cols,
    int nbf,
    const int* __restrict__ d_pair_ribfs,
    const int* __restrict__ d_pao_rows,
    const int* __restrict__ d_pao_cols,
    const int* __restrict__ d_q_to_center,
    const int* __restrict__ d_atom_npao,
    const int* __restrict__ d_atom_pao_dense,
    const size_t* __restrict__ d_atom_uv_off,
    const int* __restrict__ d_atom_uv_map,
    const size_t* __restrict__ d_qab_off,
    const double* __restrict__ d_qab_data,
    double* __restrict__ d_out) {
    const int q_loc = blockIdx.x;
    const int u_ij = blockIdx.y;
    if (q_loc >= qn || u_ij >= npao_rows) return;

    const int q = d_pair_ribfs[q0 + q_loc];
    const int centerQ = d_q_to_center[q];
    const int npao_q = d_atom_npao[centerQ];
    const int* pao_dense = d_atom_pao_dense + static_cast<size_t>(centerQ) * static_cast<size_t>(nbf);
    const int u_loc = pao_dense[d_pao_rows[u_ij]];
    const int* uv_row = (u_loc >= 0) ? (d_atom_uv_map + d_atom_uv_off[centerQ] + static_cast<size_t>(u_loc) * npao_q) : nullptr;
    const double* qab_q = d_qab_data + d_qab_off[q];
    double* dst = d_out + (static_cast<size_t>(q_loc) * npao_rows + u_ij) * static_cast<size_t>(npao_cols);

    for (int v_ij = threadIdx.x; v_ij < npao_cols; v_ij += blockDim.x) {
        double val = 0.0;
        if (uv_row != nullptr) {
            const int v_loc = pao_dense[d_pao_cols[v_ij]];
            if (v_loc >= 0) {
                const int uv_idx = uv_row[v_loc];
                if (uv_idx >= 0) val = qab_q[uv_idx];
            }
        }
        dst[v_ij] = val;
    }
}

// Extract selected columns d_col_map[0..ncols_out-1] from row-major [nrows_total, ncols_in] -> [nrows_total, ncols_out].
__global__ void ccsd_extract_cols_kernel(
    int nrows_total,
    int ncols_in,
    int ncols_out,
    const int* __restrict__ d_col_map,
    const double* __restrict__ d_src,
    double* __restrict__ d_dst) {
    const int row = blockIdx.x;
    if (row >= nrows_total) return;

    const double* src = d_src + static_cast<size_t>(row) * static_cast<size_t>(ncols_in);
    double* dst = d_dst + static_cast<size_t>(row) * static_cast<size_t>(ncols_out);
    for (int c = threadIdx.x; c < ncols_out; c += blockDim.x) {
        dst[c] = src[d_col_map[c]];
    }
}

// Descriptor for gathering non-projected J_ikac / K_iakc slices into packed row-major [npno_ij, npao_k].
// mode == 0 (J_ikac): src is row-major [npno_ij, npao_ext]; dst(a, p) = src(a, idx[p])
// mode == 1 (K_iakc): src is row-major [npao_ext, npno_ij]; dst(a, p) = src(idx[p], a)
struct NonProjGatherDesc {
    const double* src;
    double* dst;
    int idx_off;
    int npno_ij;
    int npao_k;
    int npao_ext;
    int mode;
};

__global__ void ccsd_gather_nonproj_slices_kernel(
    int n_tasks,
    const NonProjGatherDesc* __restrict__ descs,
    const int* __restrict__ d_idx_flat) {
    const int task = blockIdx.x;
    if (task >= n_tasks) return;

    const NonProjGatherDesc d = descs[task];
    const int total = d.npno_ij * d.npao_k;
    const int* idx = d_idx_flat + d.idx_off;

    if (d.mode == 0) {
        for (int t = threadIdx.x; t < total; t += blockDim.x) {
            const int a = t / d.npao_k;
            const int p = t - a * d.npao_k;
            d.dst[t] = d.src[static_cast<size_t>(a) * static_cast<size_t>(d.npao_ext) + idx[p]];
        }
    } else {
        for (int t = threadIdx.x; t < total; t += blockDim.x) {
            const int a = t / d.npao_k;
            const int p = t - a * d.npao_k;
            d.dst[t] = d.src[static_cast<size_t>(idx[p]) * static_cast<size_t>(d.npno_ij) + a];
        }
    }
}

}  // namespace

std::vector<int> compute_pno_integrals_gpu_impl(DlpnoGpuCcsdIntArgs& args) {
    using clock = std::chrono::steady_clock;
    auto secs_since = [](clock::time_point t0) {
        return std::chrono::duration<double>(clock::now() - t0).count();
    };

    const int nbf = args.basisset->nbf();
    const int naux = args.ribasis->nbf();
    const int natom = args.natom;
    const int naocc = args.naocc;
    const int n_lmo_pairs = static_cast<int>(args.ij_to_i_j.size());

    std::vector<int> fallback_pairs;
    if (n_lmo_pairs == 0) return fallback_pairs;

    cuest_common::ensure_cuest_initialized();
    CcsdCublasGuard cublas_guard;

    size_t free_bytes = 0;
    const size_t budget = ccsd_compute_gpu_budget(args.options, &free_bytes);

    auto t_upload0 = clock::now();

    // 1. Enumerate unique pairs (i <= j) and map every pair -> unique index u.
    std::vector<int> unique_pairs;
    std::vector<int> pair_to_upair(n_lmo_pairs, -1);
    unique_pairs.reserve(n_lmo_pairs);
    for (int ij = 0; ij < n_lmo_pairs; ++ij) {
        if (args.ij_to_i_j[ij].first <= args.ij_to_i_j[ij].second) {
            const int u = static_cast<int>(unique_pairs.size());
            unique_pairs.push_back(ij);
            pair_to_upair[ij] = u;
            pair_to_upair[args.ij_to_ji[ij]] = u;
        }
    }
    const int n_upairs = static_cast<int>(unique_pairs.size());

    // Pack all unique X_pno[u] flat onto GPU.
    std::vector<size_t> u_x_off(n_upairs, 0);
    size_t total_x_elems = 0;
    for (int u = 0; u < n_upairs; ++u) {
        const int ij = unique_pairs[u];
        u_x_off[u] = total_x_elems;
        total_x_elems += static_cast<size_t>(args.lmopair_to_paos[ij].size()) * static_cast<size_t>(args.n_pno[ij]);
    }
    std::vector<double> h_X_pno(total_x_elems);
    for (int u = 0; u < n_upairs; ++u) {
        const int ij = unique_pairs[u];
        const size_t el = static_cast<size_t>(args.lmopair_to_paos[ij].size()) * static_cast<size_t>(args.n_pno[ij]);
        if (el > 0) {
            std::memcpy(h_X_pno.data() + u_x_off[u], args.X_pno[ij]->pointer()[0], el * sizeof(double));
        }
    }

    const size_t metric_bytes = static_cast<size_t>(naux) * static_cast<size_t>(naux) * sizeof(double);
    const size_t x_bytes = total_x_elems * sizeof(double);
    if (metric_bytes + x_bytes + (16ULL << 20) > budget) {
        std::ostringstream msg;
        msg << "DLPNO cuEST CCSD Integrals: static matrices (metric=" << metric_bytes << " B + X_pno=" << x_bytes
            << " B) exceed GPU budget " << budget << " B (free=" << free_bytes << " B).";
        throw PSIEXCEPTION(msg.str());
    }

    CcsdGpuBuf<double> d_full_metric(static_cast<size_t>(naux) * static_cast<size_t>(naux), "CCSD full_metric");
    CcsdGpuBuf<double> d_X_pno(total_x_elems, "CCSD compact X_pno");
    CHECK_CUDA(cudaMemcpyAsync(d_full_metric.get(), args.full_metric->pointer()[0], metric_bytes,
                               cudaMemcpyHostToDevice, stream_handle));
    if (total_x_elems > 0) {
        CHECK_CUDA(cudaMemcpyAsync(d_X_pno.get(), h_X_pno.data(), x_bytes, cudaMemcpyHostToDevice, stream_handle));
    }

    std::vector<int> q_to_center(naux);
    for (int q = 0; q < naux; ++q) {
        q_to_center[q] = args.ribasis->function_to_center(q);
    }

    // 2. Decide whether sparse qij/qia/qab + compact uv_map stay GPU-resident or stream from host.
    size_t qij_elems = 0, qia_elems = 0, qab_elems = 0, uv_map_elems = 0;
    std::vector<size_t> h_qij_off(naux, 0), h_qia_off(naux, 0), h_qab_off(naux, 0);
    for (int q = 0; q < naux; ++q) {
        h_qij_off[q] = qij_elems;
        h_qia_off[q] = qia_elems;
        h_qab_off[q] = qab_elems;
        qij_elems += static_cast<size_t>(args.qij[q]->nrow()) * static_cast<size_t>(args.qij[q]->ncol());
        qia_elems += static_cast<size_t>(args.qia[q]->nrow()) * static_cast<size_t>(args.qia[q]->ncol());
        qab_elems += static_cast<size_t>(args.qab[q]->nrow());
    }
    std::vector<int> h_atom_nlmo(natom, 0), h_atom_npao(natom, 0);
    std::vector<size_t> h_atom_uv_off(natom, 0);
    for (int a = 0; a < natom; ++a) {
        h_atom_nlmo[a] = static_cast<int>(args.riatom_to_lmos_ext[a].size());
        h_atom_npao[a] = static_cast<int>(args.riatom_to_paos_ext[a].size());
        h_atom_uv_off[a] = uv_map_elems;
        uv_map_elems += static_cast<size_t>(h_atom_npao[a]) * static_cast<size_t>(h_atom_npao[a]);
    }

    const size_t df_resident_bytes =
        (qij_elems + qia_elems + qab_elems) * sizeof(double) +
        (static_cast<size_t>(natom) * naocc + static_cast<size_t>(natom) * nbf + uv_map_elems + 2 * natom + naux) *
            sizeof(int) +
        (3 * static_cast<size_t>(naux) + static_cast<size_t>(natom)) * sizeof(size_t);

    const size_t rem_after_static = budget - metric_bytes - x_bytes;
    const bool df_on_gpu = (df_resident_bytes <= rem_after_static / 2) &&
                           (rem_after_static - df_resident_bytes >= std::min<size_t>(64ULL << 20, rem_after_static / 2));

    CcsdGpuBuf<int> d_q_to_center, d_atom_nlmo, d_atom_npao, d_atom_lmo_dense, d_atom_pao_dense, d_atom_uv_map;
    CcsdGpuBuf<size_t> d_atom_uv_off, d_qij_off, d_qia_off, d_qab_off;
    CcsdGpuBuf<double> d_qij_data, d_qia_data, d_qab_data;

    if (df_on_gpu) {
        std::vector<int> h_atom_lmo_dense(static_cast<size_t>(natom) * naocc, -1);
        std::vector<int> h_atom_pao_dense(static_cast<size_t>(natom) * nbf, -1);
        std::vector<int> h_atom_uv_map(uv_map_elems, -1);
        for (int a = 0; a < natom; ++a) {
            std::memcpy(h_atom_lmo_dense.data() + static_cast<size_t>(a) * naocc,
                        args.riatom_to_lmos_ext_dense[a].data(), static_cast<size_t>(naocc) * sizeof(int));
            std::memcpy(h_atom_pao_dense.data() + static_cast<size_t>(a) * nbf,
                        args.riatom_to_paos_ext_dense[a].data(), static_cast<size_t>(nbf) * sizeof(int));
            const auto& paos_a = args.riatom_to_paos_ext[a];
            const int m = static_cast<int>(paos_a.size());
            int* dst_uv = h_atom_uv_map.data() + h_atom_uv_off[a];
            for (int ul = 0; ul < m; ++ul) {
                const int u = paos_a[ul];
                const auto& row_dense = args.riatom_to_pao_pairs_dense[a][u];
                for (int vl = 0; vl < m; ++vl) {
                    dst_uv[static_cast<size_t>(ul) * m + vl] = row_dense[paos_a[vl]];
                }
            }
        }

        std::vector<double> h_qij_data(qij_elems), h_qia_data(qia_elems), h_qab_data(qab_elems);
#pragma omp parallel for schedule(static)
        for (int q = 0; q < naux; ++q) {
            const size_t nij = static_cast<size_t>(args.qij[q]->nrow()) * static_cast<size_t>(args.qij[q]->ncol());
            if (nij > 0) std::memcpy(h_qij_data.data() + h_qij_off[q], args.qij[q]->pointer()[0], nij * sizeof(double));
            const size_t nia = static_cast<size_t>(args.qia[q]->nrow()) * static_cast<size_t>(args.qia[q]->ncol());
            if (nia > 0) std::memcpy(h_qia_data.data() + h_qia_off[q], args.qia[q]->pointer()[0], nia * sizeof(double));
            const size_t nab = static_cast<size_t>(args.qab[q]->nrow());
            if (nab > 0) std::memcpy(h_qab_data.data() + h_qab_off[q], args.qab[q]->pointer()[0], nab * sizeof(double));
        }

        d_q_to_center.ensure(naux, "CCSD q_to_center");
        d_atom_nlmo.ensure(natom, "CCSD atom_nlmo");
        d_atom_npao.ensure(natom, "CCSD atom_npao");
        d_atom_lmo_dense.ensure(h_atom_lmo_dense.size(), "CCSD atom_lmo_dense");
        d_atom_pao_dense.ensure(h_atom_pao_dense.size(), "CCSD atom_pao_dense");
        d_atom_uv_off.ensure(natom, "CCSD atom_uv_off");
        d_atom_uv_map.ensure(uv_map_elems, "CCSD atom_uv_map");
        d_qij_off.ensure(naux, "CCSD qij_off");
        d_qia_off.ensure(naux, "CCSD qia_off");
        d_qab_off.ensure(naux, "CCSD qab_off");
        d_qij_data.ensure(qij_elems, "CCSD qij_data");
        d_qia_data.ensure(qia_elems, "CCSD qia_data");
        d_qab_data.ensure(qab_elems, "CCSD qab_data");

        CHECK_CUDA(cudaMemcpyAsync(d_q_to_center.get(), q_to_center.data(), naux * sizeof(int), cudaMemcpyHostToDevice, stream_handle));
        CHECK_CUDA(cudaMemcpyAsync(d_atom_nlmo.get(), h_atom_nlmo.data(), natom * sizeof(int), cudaMemcpyHostToDevice, stream_handle));
        CHECK_CUDA(cudaMemcpyAsync(d_atom_npao.get(), h_atom_npao.data(), natom * sizeof(int), cudaMemcpyHostToDevice, stream_handle));
        CHECK_CUDA(cudaMemcpyAsync(d_atom_lmo_dense.get(), h_atom_lmo_dense.data(), h_atom_lmo_dense.size() * sizeof(int), cudaMemcpyHostToDevice, stream_handle));
        CHECK_CUDA(cudaMemcpyAsync(d_atom_pao_dense.get(), h_atom_pao_dense.data(), h_atom_pao_dense.size() * sizeof(int), cudaMemcpyHostToDevice, stream_handle));
        CHECK_CUDA(cudaMemcpyAsync(d_atom_uv_off.get(), h_atom_uv_off.data(), natom * sizeof(size_t), cudaMemcpyHostToDevice, stream_handle));
        if (uv_map_elems > 0) CHECK_CUDA(cudaMemcpyAsync(d_atom_uv_map.get(), h_atom_uv_map.data(), uv_map_elems * sizeof(int), cudaMemcpyHostToDevice, stream_handle));
        CHECK_CUDA(cudaMemcpyAsync(d_qij_off.get(), h_qij_off.data(), naux * sizeof(size_t), cudaMemcpyHostToDevice, stream_handle));
        CHECK_CUDA(cudaMemcpyAsync(d_qia_off.get(), h_qia_off.data(), naux * sizeof(size_t), cudaMemcpyHostToDevice, stream_handle));
        CHECK_CUDA(cudaMemcpyAsync(d_qab_off.get(), h_qab_off.data(), naux * sizeof(size_t), cudaMemcpyHostToDevice, stream_handle));
        if (qij_elems > 0) CHECK_CUDA(cudaMemcpyAsync(d_qij_data.get(), h_qij_data.data(), qij_elems * sizeof(double), cudaMemcpyHostToDevice, stream_handle));
        if (qia_elems > 0) CHECK_CUDA(cudaMemcpyAsync(d_qia_data.get(), h_qia_data.data(), qia_elems * sizeof(double), cudaMemcpyHostToDevice, stream_handle));
        if (qab_elems > 0) CHECK_CUDA(cudaMemcpyAsync(d_qab_data.get(), h_qab_data.data(), qab_elems * sizeof(double), cudaMemcpyHostToDevice, stream_handle));
        CHECK_CUDA(cudaStreamSynchronize(stream_handle));
    }
    const double t_upload_s = secs_since(t_upload0);

    const size_t work_budget = rem_after_static - (df_on_gpu ? df_resident_bytes : 0);
    const size_t max_L_chunk_bytes = std::min<size_t>(128ULL << 20, work_budget / 4);
    const size_t tile_scratch_budget =
        std::max<size_t>(16ULL << 20, std::min<size_t>(512ULL << 20, (work_budget * 2) / 5));

    // 3. Sort unique pairs by naux_ij ascending for tight batched Cholesky chunks.
    std::vector<int> sorted_upairs = unique_pairs;
    std::sort(sorted_upairs.begin(), sorted_upairs.end(), [&](int a, int b) {
        return args.lmopair_to_ribfs[a].size() < args.lmopair_to_ribfs[b].size();
    });

    // Reusable per-pair GPU & pinned host buffers (zero per-pair cudaMalloc/cudaFree!).
    CcsdGpuBuf<int> d_pair_ribfs, d_pair_lmos, d_pair_paos, d_ext_paos, d_ij_in_ext, d_nonproj_idx;
    CcsdGpuBuf<double> d_B_pair, d_B_io, d_B_jo, d_B_iv, d_B_jv;
    CcsdGpuBuf<double> d_C_io, d_C_jo, d_C_iv, d_C_jv;
    CcsdGpuBuf<double> d_q_iv_pao, d_q_jv_pao;
    CcsdGpuBuf<double> d_B_ov, d_B_vv;
    CcsdGpuBuf<double> d_ov_tile1, d_ov_tile2;
    CcsdGpuBuf<double> d_vv_tile1, d_vv_tile2, d_vv_tile3;
    CcsdGpuBuf<double> d_K_oviv, d_K_ovjv, d_K_iovv, d_K_jovv;
    CcsdGpuBuf<double> d_nonproj_in, d_nonproj_out;
    CcsdGpuBuf<NonProjGatherDesc> d_np_descs;
    CcsdGpuBuf<const double*> d_np_A, d_np_B;
    CcsdGpuBuf<double*> d_np_C;
    CcsdGpuBuf<double> d_K_mibj_ij, d_K_mibj_ji, d_J_ijmb, d_K_ivvv_ij, d_K_ivvv_ji;

    CcsdPinnedBuf<double> h_stage_in1, h_stage_in2;
    CcsdPinnedBuf<double> h_B_ov_out, h_B_vv_out, h_nonproj_out;
    CcsdPinnedBuf<double> h_K_mibj_ij, h_K_mibj_ji, h_J_ijmb, h_K_ivvv_ij, h_K_ivvv_ji;
    CcsdPinnedBuf<double> h_i_Qk_ij, h_i_Qk_ji, h_i_Qa_ij, h_i_Qa_ji;

    // Reusable host vectors kept alive across async H2D transfers until per-pair stream sync.
    std::vector<int> h_np_idx;
    std::vector<NonProjGatherDesc> h_np_descs;
    std::vector<const double*> h_np_A, h_np_B;
    std::vector<double*> h_np_C;

    double t_chol_s = 0.0;
    double t_ov_s = 0.0;
    double t_vv_s = 0.0;
    double t_nonproj_s = 0.0;
    double t_contract_d2h_s = 0.0;
    size_t n_chunks = 0;

    const double one = 1.0, zero = 0.0;

    int pos = 0;
    while (pos < n_upairs) {
        const int naux_first = static_cast<int>(args.lmopair_to_ribfs[sorted_upairs[pos]].size());
        const int A_first = ccsd_quantize_dim(std::max(1, naux_first));
        int end_pos = pos + 1;
        int A = A_first;

        while (end_pos < n_upairs) {
            const int B_try = end_pos - pos + 1;
            const int A_try = ccsd_quantize_dim(std::max(1, static_cast<int>(args.lmopair_to_ribfs[sorted_upairs[end_pos]].size())));
            if (B_try > 64) break;
            if (B_try > 8 && A_try > (A_first * 9) / 8) break;
            if (static_cast<size_t>(B_try) * static_cast<size_t>(A_try) * static_cast<size_t>(A_try) * sizeof(double) >
                max_L_chunk_bytes) {
                break;
            }
            A = A_try;
            ++end_pos;
        }
        const int B = end_pos - pos;
        ++n_chunks;

        // ---- Chunk Batched Cholesky J_ij = L_ij * L_ij^T ----
        auto tc0 = clock::now();
        std::vector<CcsdMetricPairSpan> h_spans(B);
        std::vector<int> h_chunk_ribfs;
        h_chunk_ribfs.reserve(static_cast<size_t>(B) * static_cast<size_t>(A));
        for (int b = 0; b < B; ++b) {
            const int ij = sorted_upairs[pos + b];
            const auto& ribfs = args.lmopair_to_ribfs[ij];
            h_spans[b] = {static_cast<int>(h_chunk_ribfs.size()), static_cast<int>(ribfs.size())};
            h_chunk_ribfs.insert(h_chunk_ribfs.end(), ribfs.begin(), ribfs.end());
        }

        const size_t aa_stride = static_cast<size_t>(A) * static_cast<size_t>(A);
        CcsdGpuBuf<CcsdMetricPairSpan> d_spans(B, "CCSD metric spans");
        CcsdGpuBuf<int> d_chunk_ribfs(std::max<size_t>(1, h_chunk_ribfs.size()), "CCSD chunk ribfs");
        CcsdGpuBuf<double> d_L_chunk(static_cast<size_t>(B) * aa_stride, "CCSD L_chunk");
        CcsdGpuBuf<double*> d_L_ptrs(B, "CCSD L_ptrs");
        CcsdGpuBuf<int> d_potrf_info(B, "CCSD potrf_info");

        CHECK_CUDA(cudaMemcpyAsync(d_spans.get(), h_spans.data(), B * sizeof(CcsdMetricPairSpan),
                                   cudaMemcpyHostToDevice, stream_handle));
        if (!h_chunk_ribfs.empty()) {
            CHECK_CUDA(cudaMemcpyAsync(d_chunk_ribfs.get(), h_chunk_ribfs.data(), h_chunk_ribfs.size() * sizeof(int),
                                       cudaMemcpyHostToDevice, stream_handle));
        }

        ccsd_gather_metric_padded_kernel<<<static_cast<unsigned int>(B), 256, 0, stream_handle>>>(
            B, A, naux, d_spans.get(), d_chunk_ribfs.get(), d_full_metric.get(), d_L_chunk.get());
        CHECK_CUDA(cudaGetLastError());

        std::vector<double*> h_L_ptrs(B);
        for (int b = 0; b < B; ++b) {
            h_L_ptrs[b] = d_L_chunk.get() + static_cast<size_t>(b) * aa_stride;
        }
        CHECK_CUDA(cudaMemcpyAsync(d_L_ptrs.get(), h_L_ptrs.data(), B * sizeof(double*),
                                   cudaMemcpyHostToDevice, stream_handle));
        CHECK_CUSOLVER(cusolverDnDpotrfBatched(
            cusolver_handle, CUBLAS_FILL_MODE_LOWER, A, d_L_ptrs.get(), A, d_potrf_info.get(), B));

        std::vector<int> h_potrf_info(B, 0);
        CHECK_CUDA(cudaMemcpyAsync(h_potrf_info.data(), d_potrf_info.get(), B * sizeof(int),
                                   cudaMemcpyDeviceToHost, stream_handle));
        CHECK_CUDA(cudaStreamSynchronize(stream_handle));
        t_chol_s += secs_since(tc0);

        // ---- Process each pair b in this chunk using its GPU-resident Cholesky factor d_L_ij ----
        for (int b = 0; b < B; ++b) {
            const int ij = sorted_upairs[pos + b];
            if (h_potrf_info[b] != 0) {
                fallback_pairs.push_back(ij);
                continue;
            }

            const int i = args.ij_to_i_j[ij].first;
            const int j = args.ij_to_i_j[ij].second;
            const int ji = args.ij_to_ji[ij];
            const bool off_diag = (i != j);
            const bool is_strong = (args.i_j_to_ij_strong[i][j] != -1);

            const auto& pair_ribfs = args.lmopair_to_ribfs[ij];
            const auto& pair_lmos = args.lmopair_to_lmos[ij];
            const auto& pair_paos = args.lmopair_to_paos[ij];
            const int naux_u = static_cast<int>(pair_ribfs.size());
            const int nlmo_u = static_cast<int>(pair_lmos.size());
            const int npao_u = static_cast<int>(pair_paos.size());
            const int npno_u = args.n_pno[ij];

            args.J_ikac_non_proj[ij].resize(nlmo_u);
            args.K_iakc_non_proj[ij].resize(nlmo_u);
            if (off_diag) {
                args.J_ikac_non_proj[ji].resize(nlmo_u);
                args.K_iakc_non_proj[ji].resize(nlmo_u);
            }

            if (naux_u == 0 || nlmo_u == 0 || npao_u == 0 || npno_u == 0) {
                args.K_mibj[ij] = std::make_shared<Matrix>(nlmo_u, npno_u);
                args.J_ijmb[ij] = std::make_shared<Matrix>(nlmo_u, npno_u);
                args.L_mibj[ij] = std::make_shared<Matrix>(nlmo_u, npno_u);
                args.K_ivvv[ij] = std::make_shared<Matrix>(npno_u, npno_u * npno_u);
                if (off_diag) {
                    args.K_mibj[ji] = std::make_shared<Matrix>(nlmo_u, npno_u);
                    args.J_ijmb[ji] = args.J_ijmb[ij];
                    args.L_mibj[ji] = std::make_shared<Matrix>(nlmo_u, npno_u);
                    args.K_ivvv[ji] = std::make_shared<Matrix>(npno_u, npno_u * npno_u);
                }
                continue;
            }

            const double* d_L_ij = d_L_chunk.get() + static_cast<size_t>(b) * aa_stride;
            const double* d_X_ij = d_X_pno.get() + u_x_off[pair_to_upair[ij]];

            std::vector<int> ext_paos;
            std::vector<int> ij_in_ext;
            int npao_ext = npao_u;
            if (is_strong) {
                ext_paos = pair_paos;
                for (int k_ij = 0; k_ij < nlmo_u; ++k_ij) {
                    ext_paos = merge_lists(ext_paos, args.lmo_to_paos[pair_lmos[k_ij]]);
                }
                npao_ext = static_cast<int>(ext_paos.size());
                ij_in_ext = index_list(ext_paos, pair_paos);
            }

            // Upload pair index arrays needed by GPU kernels.
            if (df_on_gpu) {
                d_pair_ribfs.ensure(naux_u, "CCSD pair_ribfs");
                d_pair_lmos.ensure(nlmo_u, "CCSD pair_lmos");
                d_pair_paos.ensure(npao_u, "CCSD pair_paos");
                CHECK_CUDA(cudaMemcpyAsync(d_pair_ribfs.get(), pair_ribfs.data(), naux_u * sizeof(int),
                                           cudaMemcpyHostToDevice, stream_handle));
                CHECK_CUDA(cudaMemcpyAsync(d_pair_lmos.get(), pair_lmos.data(), nlmo_u * sizeof(int),
                                           cudaMemcpyHostToDevice, stream_handle));
                CHECK_CUDA(cudaMemcpyAsync(d_pair_paos.get(), pair_paos.data(), npao_u * sizeof(int),
                                           cudaMemcpyHostToDevice, stream_handle));
                if (is_strong) {
                    d_ext_paos.ensure(npao_ext, "CCSD ext_paos");
                    CHECK_CUDA(cudaMemcpyAsync(d_ext_paos.get(), ext_paos.data(), npao_ext * sizeof(int),
                                               cudaMemcpyHostToDevice, stream_handle));
                }
            }
            if (is_strong) {
                d_ij_in_ext.ensure(npao_u, "CCSD ij_in_ext");
                CHECK_CUDA(cudaMemcpyAsync(d_ij_in_ext.get(), ij_in_ext.data(), npao_u * sizeof(int),
                                           cudaMemcpyHostToDevice, stream_handle));
            }

            // ---- Step 3.1: Small DF slices (q_pair, q_io, q_jo, q_iv, q_jv) + TRSMs ----
            auto ts0 = clock::now();
            const size_t n_io = static_cast<size_t>(naux_u) * static_cast<size_t>(nlmo_u);
            const size_t n_iv_pao = static_cast<size_t>(naux_u) * static_cast<size_t>(npao_u);
            const size_t n_iv = static_cast<size_t>(naux_u) * static_cast<size_t>(npno_u);

            d_B_pair.ensure(naux_u, "CCSD B_pair");
            d_B_io.ensure(n_io, "CCSD B_io");
            if (off_diag) d_B_jo.ensure(n_io, "CCSD B_jo");
            d_q_iv_pao.ensure(n_iv_pao, "CCSD q_iv_pao");
            if (off_diag) d_q_jv_pao.ensure(n_iv_pao, "CCSD q_jv_pao");
            d_B_iv.ensure(n_iv, "CCSD B_iv");
            if (off_diag) d_B_jv.ensure(n_iv, "CCSD B_jv");

            if (df_on_gpu) {
                ccsd_gather_small_df_kernel<<<static_cast<unsigned int>(naux_u), 128, 0, stream_handle>>>(
                    naux_u, nlmo_u, npao_u, i, j, naocc, nbf,
                    d_pair_ribfs.get(), d_pair_lmos.get(), d_pair_paos.get(),
                    d_q_to_center.get(), d_atom_nlmo.get(), d_atom_npao.get(),
                    d_atom_lmo_dense.get(), d_atom_pao_dense.get(),
                    d_qij_off.get(), d_qij_data.get(), d_qia_off.get(), d_qia_data.get(),
                    d_B_pair.get(), d_B_io.get(), off_diag ? d_B_jo.get() : nullptr,
                    d_q_iv_pao.get(), off_diag ? d_q_jv_pao.get() : nullptr);
                CHECK_CUDA(cudaGetLastError());
            } else {
                // Host-streaming gather fallback for tight DLPNO_GPU_MEMORY_MB caps.
                std::vector<double> h_qpair(naux_u, 0.0);
                std::vector<double> h_qio(n_io, 0.0), h_qjo(off_diag ? n_io : 0, 0.0);
                std::vector<double> h_qivp(n_iv_pao, 0.0), h_qjvp(off_diag ? n_iv_pao : 0, 0.0);
#pragma omp parallel for schedule(static)
                for (int q_ij = 0; q_ij < naux_u; ++q_ij) {
                    const int q = pair_ribfs[q_ij];
                    const int cQ = q_to_center[q];
                    const auto& lmo_d = args.riatom_to_lmos_ext_dense[cQ];
                    const auto& pao_d = args.riatom_to_paos_ext_dense[cQ];
                    const int il = lmo_d[i], jl = lmo_d[j];
                    double** qij_p = args.qij[q]->pointer();
                    double** qia_p = args.qia[q]->pointer();
                    h_qpair[q_ij] = qij_p[il][jl];
                    for (int m = 0; m < nlmo_u; ++m) {
                        const int ml = lmo_d[pair_lmos[m]];
                        h_qio[static_cast<size_t>(q_ij) * nlmo_u + m] = qij_p[il][ml];
                        if (off_diag) h_qjo[static_cast<size_t>(q_ij) * nlmo_u + m] = qij_p[jl][ml];
                    }
                    for (int a = 0; a < npao_u; ++a) {
                        const int al = pao_d[pair_paos[a]];
                        h_qivp[static_cast<size_t>(q_ij) * npao_u + a] = qia_p[il][al];
                        if (off_diag) h_qjvp[static_cast<size_t>(q_ij) * npao_u + a] = qia_p[jl][al];
                    }
                }
                CHECK_CUDA(cudaMemcpyAsync(d_B_pair.get(), h_qpair.data(), naux_u * sizeof(double), cudaMemcpyHostToDevice, stream_handle));
                CHECK_CUDA(cudaMemcpyAsync(d_B_io.get(), h_qio.data(), n_io * sizeof(double), cudaMemcpyHostToDevice, stream_handle));
                if (off_diag) CHECK_CUDA(cudaMemcpyAsync(d_B_jo.get(), h_qjo.data(), n_io * sizeof(double), cudaMemcpyHostToDevice, stream_handle));
                CHECK_CUDA(cudaMemcpyAsync(d_q_iv_pao.get(), h_qivp.data(), n_iv_pao * sizeof(double), cudaMemcpyHostToDevice, stream_handle));
                if (off_diag) CHECK_CUDA(cudaMemcpyAsync(d_q_jv_pao.get(), h_qjvp.data(), n_iv_pao * sizeof(double), cudaMemcpyHostToDevice, stream_handle));
                CHECK_CUDA(cudaStreamSynchronize(stream_handle));
            }

            // q_iv_raw [naux_u, npno_u] = q_iv_pao [naux_u, npao_u] * X_pno_ij [npao_u, npno_u]
            CHECK_CUBLAS(cublasDgemm(
                cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N,
                npno_u, naux_u, npao_u, &one, d_X_ij, npno_u, d_q_iv_pao.get(), npao_u, &zero, d_B_iv.get(), npno_u));
            if (off_diag) {
                CHECK_CUBLAS(cublasDgemm(
                    cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N,
                    npno_u, naux_u, npao_u, &one, d_X_ij, npno_u, d_q_jv_pao.get(), npao_u, &zero, d_B_jv.get(), npno_u));
            }

            // L_ij * B = q_raw (right-side lower-transpose TRSM on col-major [ncol, naux_u])
            CHECK_CUBLAS(cublasDtrsm(
                cublas_handle, CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_T, CUBLAS_DIAG_NON_UNIT,
                1, naux_u, &one, d_L_ij, A, d_B_pair.get(), 1));
            CHECK_CUBLAS(cublasDtrsm(
                cublas_handle, CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_T, CUBLAS_DIAG_NON_UNIT,
                nlmo_u, naux_u, &one, d_L_ij, A, d_B_io.get(), nlmo_u));
            CHECK_CUBLAS(cublasDtrsm(
                cublas_handle, CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_T, CUBLAS_DIAG_NON_UNIT,
                npno_u, naux_u, &one, d_L_ij, A, d_B_iv.get(), npno_u));
            if (off_diag) {
                CHECK_CUBLAS(cublasDtrsm(
                    cublas_handle, CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_T, CUBLAS_DIAG_NON_UNIT,
                    nlmo_u, naux_u, &one, d_L_ij, A, d_B_jo.get(), nlmo_u));
                CHECK_CUBLAS(cublasDtrsm(
                    cublas_handle, CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_T, CUBLAS_DIAG_NON_UNIT,
                    npno_u, naux_u, &one, d_L_ij, A, d_B_jv.get(), npno_u));
            }

            // For strong pairs: C_clone = L_ij^{-T} * B = J_ij^{-1} * q_raw (1 TRSM each!)
            if (is_strong) {
                d_C_io.ensure(n_io, "CCSD C_io");
                d_C_iv.ensure(n_iv, "CCSD C_iv");
                CHECK_CUDA(cudaMemcpyAsync(d_C_io.get(), d_B_io.get(), n_io * sizeof(double), cudaMemcpyDeviceToDevice, stream_handle));
                CHECK_CUDA(cudaMemcpyAsync(d_C_iv.get(), d_B_iv.get(), n_iv * sizeof(double), cudaMemcpyDeviceToDevice, stream_handle));
                CHECK_CUBLAS(cublasDtrsm(
                    cublas_handle, CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT,
                    nlmo_u, naux_u, &one, d_L_ij, A, d_C_io.get(), nlmo_u));
                CHECK_CUBLAS(cublasDtrsm(
                    cublas_handle, CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT,
                    npno_u, naux_u, &one, d_L_ij, A, d_C_iv.get(), npno_u));
                if (off_diag) {
                    d_C_jo.ensure(n_io, "CCSD C_jo");
                    d_C_jv.ensure(n_iv, "CCSD C_jv");
                    CHECK_CUDA(cudaMemcpyAsync(d_C_jo.get(), d_B_jo.get(), n_io * sizeof(double), cudaMemcpyDeviceToDevice, stream_handle));
                    CHECK_CUDA(cudaMemcpyAsync(d_C_jv.get(), d_B_jv.get(), n_iv * sizeof(double), cudaMemcpyDeviceToDevice, stream_handle));
                    CHECK_CUBLAS(cublasDtrsm(
                        cublas_handle, CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT,
                        nlmo_u, naux_u, &one, d_L_ij, A, d_C_jo.get(), nlmo_u));
                    CHECK_CUBLAS(cublasDtrsm(
                        cublas_handle, CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT,
                        npno_u, naux_u, &one, d_L_ij, A, d_C_jv.get(), npno_u));
                }
            }
            t_chol_s += secs_since(ts0);

            // ---- Step 3.2: B_ov [naux_u, nlmo_u * npno_u] (+ K_oviv/K_ovjv for strong pairs in ONE qia pass!) ----
            auto tov0 = clock::now();
            const size_t ov_row_elems = static_cast<size_t>(nlmo_u) * static_cast<size_t>(npno_u);
            d_B_ov.ensure(static_cast<size_t>(naux_u) * ov_row_elems, "CCSD B_ov");

            if (!is_strong) {
                const size_t per_q_ov = static_cast<size_t>(nlmo_u) * static_cast<size_t>(npao_u) * sizeof(double);
                const int q_blk = static_cast<int>(std::max<size_t>(
                    1, std::min<size_t>(naux_u, tile_scratch_budget / std::max<size_t>(1, per_q_ov))));
                d_ov_tile1.ensure(static_cast<size_t>(q_blk) * nlmo_u * npao_u, "CCSD q_ov_pao tile");

                for (int q0 = 0; q0 < naux_u; q0 += q_blk) {
                    const int qn = std::min(q_blk, naux_u - q0);
                    if (df_on_gpu) {
                        dim3 grid(static_cast<unsigned int>(qn), static_cast<unsigned int>(nlmo_u), 1);
                        ccsd_gather_qov_slice_kernel<<<grid, 128, 0, stream_handle>>>(
                            q0, qn, nlmo_u, npao_u, naocc, nbf,
                            d_pair_ribfs.get(), d_pair_lmos.get(), d_pair_paos.get(),
                            d_q_to_center.get(), d_atom_npao.get(), d_atom_lmo_dense.get(), d_atom_pao_dense.get(),
                            d_qia_off.get(), d_qia_data.get(), d_ov_tile1.get());
                        CHECK_CUDA(cudaGetLastError());
                    } else {
                        const size_t el = static_cast<size_t>(qn) * nlmo_u * npao_u;
                        h_stage_in1.ensure(el, "CCSD host q_ov_pao");
                        double* hp = h_stage_in1.get();
#pragma omp parallel for schedule(static)
                        for (int ql = 0; ql < qn; ++ql) {
                            const int q = pair_ribfs[q0 + ql];
                            const int cQ = q_to_center[q];
                            const auto& lmo_d = args.riatom_to_lmos_ext_dense[cQ];
                            const auto& pao_d = args.riatom_to_paos_ext_dense[cQ];
                            double** qia_p = args.qia[q]->pointer();
                            for (int m = 0; m < nlmo_u; ++m) {
                                const double* src = qia_p[lmo_d[pair_lmos[m]]];
                                double* dst = hp + (static_cast<size_t>(ql) * nlmo_u + m) * npao_u;
                                for (int a = 0; a < npao_u; ++a) dst[a] = src[pao_d[pair_paos[a]]];
                            }
                        }
                        CHECK_CUDA(cudaMemcpyAsync(d_ov_tile1.get(), hp, el * sizeof(double),
                                                   cudaMemcpyHostToDevice, stream_handle));
                    }
                    CHECK_CUBLAS(cublasDgemm(
                        cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N,
                        npno_u, qn * nlmo_u, npao_u,
                        &one, d_X_ij, npno_u, d_ov_tile1.get(), npao_u,
                        &zero, d_B_ov.get() + static_cast<size_t>(q0) * ov_row_elems, npno_u));
                    if (!df_on_gpu && q0 + q_blk < naux_u) CHECK_CUDA(cudaStreamSynchronize(stream_handle));
                }
            } else {
                const size_t m_ext = static_cast<size_t>(nlmo_u) * static_cast<size_t>(npao_ext);
                const size_t k_ov_elems = m_ext * static_cast<size_t>(npno_u);
                d_K_oviv.ensure(k_ov_elems, "CCSD K_oviv");
                CHECK_CUDA(cudaMemsetAsync(d_K_oviv.get(), 0, k_ov_elems * sizeof(double), stream_handle));
                if (off_diag) {
                    d_K_ovjv.ensure(k_ov_elems, "CCSD K_ovjv");
                    CHECK_CUDA(cudaMemsetAsync(d_K_ovjv.get(), 0, k_ov_elems * sizeof(double), stream_handle));
                }

                const size_t per_q_ov = static_cast<size_t>(nlmo_u) * (static_cast<size_t>(npao_ext) + npao_u) * sizeof(double);
                const int q_blk = static_cast<int>(std::max<size_t>(
                    1, std::min<size_t>(naux_u, tile_scratch_budget / std::max<size_t>(1, per_q_ov))));
                d_ov_tile1.ensure(static_cast<size_t>(q_blk) * m_ext, "CCSD q_ov_ext tile");
                d_ov_tile2.ensure(static_cast<size_t>(q_blk) * nlmo_u * npao_u, "CCSD q_ov_pao tile");

                for (int q0 = 0; q0 < naux_u; q0 += q_blk) {
                    const int qn = std::min(q_blk, naux_u - q0);
                    if (df_on_gpu) {
                        dim3 grid(static_cast<unsigned int>(qn), static_cast<unsigned int>(nlmo_u), 1);
                        ccsd_gather_qov_slice_kernel<<<grid, 128, 0, stream_handle>>>(
                            q0, qn, nlmo_u, npao_ext, naocc, nbf,
                            d_pair_ribfs.get(), d_pair_lmos.get(), d_ext_paos.get(),
                            d_q_to_center.get(), d_atom_npao.get(), d_atom_lmo_dense.get(), d_atom_pao_dense.get(),
                            d_qia_off.get(), d_qia_data.get(), d_ov_tile1.get());
                        CHECK_CUDA(cudaGetLastError());
                    } else {
                        const size_t el = static_cast<size_t>(qn) * m_ext;
                        h_stage_in1.ensure(el, "CCSD host q_ov_ext");
                        double* hp = h_stage_in1.get();
#pragma omp parallel for schedule(static)
                        for (int ql = 0; ql < qn; ++ql) {
                            const int q = pair_ribfs[q0 + ql];
                            const int cQ = q_to_center[q];
                            const auto& lmo_d = args.riatom_to_lmos_ext_dense[cQ];
                            const auto& pao_d = args.riatom_to_paos_ext_dense[cQ];
                            double** qia_p = args.qia[q]->pointer();
                            for (int m = 0; m < nlmo_u; ++m) {
                                const double* src = qia_p[lmo_d[pair_lmos[m]]];
                                double* dst = hp + (static_cast<size_t>(ql) * nlmo_u + m) * npao_ext;
                                for (int a = 0; a < npao_ext; ++a) dst[a] = src[pao_d[ext_paos[a]]];
                            }
                        }
                        CHECK_CUDA(cudaMemcpyAsync(d_ov_tile1.get(), hp, el * sizeof(double),
                                                   cudaMemcpyHostToDevice, stream_handle));
                    }

                    // Extract ij columns from q_ov_ext -> q_ov_pao, then transform to PNO basis -> B_ov_raw
                    ccsd_extract_cols_kernel<<<static_cast<unsigned int>(qn * nlmo_u), 128, 0, stream_handle>>>(
                        qn * nlmo_u, npao_ext, npao_u, d_ij_in_ext.get(), d_ov_tile1.get(), d_ov_tile2.get());
                    CHECK_CUDA(cudaGetLastError());

                    CHECK_CUBLAS(cublasDgemm(
                        cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N,
                        npno_u, qn * nlmo_u, npao_u,
                        &one, d_X_ij, npno_u, d_ov_tile2.get(), npao_u,
                        &zero, d_B_ov.get() + static_cast<size_t>(q0) * ov_row_elems, npno_u));

                    // K_oviv [m_ext, npno_u] += q_ov_ext [qn, m_ext]^T * C_iv [qn, npno_u]
                    CHECK_CUBLAS(cublasDgemm(
                        cublas_handle, CUBLAS_OP_N, CUBLAS_OP_T,
                        npno_u, static_cast<int>(m_ext), qn,
                        &one, d_C_iv.get() + static_cast<size_t>(q0) * npno_u, npno_u,
                        d_ov_tile1.get(), static_cast<int>(m_ext),
                        &one, d_K_oviv.get(), npno_u));
                    if (off_diag) {
                        CHECK_CUBLAS(cublasDgemm(
                            cublas_handle, CUBLAS_OP_N, CUBLAS_OP_T,
                            npno_u, static_cast<int>(m_ext), qn,
                            &one, d_C_jv.get() + static_cast<size_t>(q0) * npno_u, npno_u,
                            d_ov_tile1.get(), static_cast<int>(m_ext),
                            &one, d_K_ovjv.get(), npno_u));
                    }
                    if (!df_on_gpu && q0 + q_blk < naux_u) CHECK_CUDA(cudaStreamSynchronize(stream_handle));
                }
            }

            // L_ij * B_ov = q_ov_raw
            CHECK_CUBLAS(cublasDtrsm(
                cublas_handle, CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_T, CUBLAS_DIAG_NON_UNIT,
                static_cast<int>(ov_row_elems), naux_u, &one, d_L_ij, A, d_B_ov.get(), static_cast<int>(ov_row_elems)));
            t_ov_s += secs_since(tov0);

            // ---- Step 3.3: B_vv [naux_u, npno_u^2] (+ K_iovv/K_jovv for strong pairs, reusing q_vv_partial!) ----
            auto tvv0 = clock::now();
            const size_t vv_row_elems = static_cast<size_t>(npno_u) * static_cast<size_t>(npno_u);
            d_B_vv.ensure(static_cast<size_t>(naux_u) * vv_row_elems, "CCSD B_vv");

            if (!is_strong) {
                const size_t per_q_vv =
                    (static_cast<size_t>(npao_u) * npao_u + static_cast<size_t>(npao_u) * npno_u) * sizeof(double);
                const int q_blk = static_cast<int>(std::max<size_t>(
                    1, std::min<size_t>(naux_u, tile_scratch_budget / std::max<size_t>(1, per_q_vv))));
                d_vv_tile1.ensure(static_cast<size_t>(q_blk) * npao_u * npao_u, "CCSD q_vv_pao tile");
                d_vv_tile2.ensure(static_cast<size_t>(q_blk) * npao_u * npno_u, "CCSD q_vv_tmp tile");

                for (int q0 = 0; q0 < naux_u; q0 += q_blk) {
                    const int qn = std::min(q_blk, naux_u - q0);
                    if (df_on_gpu) {
                        dim3 grid(static_cast<unsigned int>(qn), static_cast<unsigned int>(npao_u), 1);
                        ccsd_gather_qab_slice_kernel<<<grid, 128, 0, stream_handle>>>(
                            q0, qn, npao_u, npao_u, nbf,
                            d_pair_ribfs.get(), d_pair_paos.get(), d_pair_paos.get(),
                            d_q_to_center.get(), d_atom_npao.get(), d_atom_pao_dense.get(),
                            d_atom_uv_off.get(), d_atom_uv_map.get(),
                            d_qab_off.get(), d_qab_data.get(), d_vv_tile1.get());
                        CHECK_CUDA(cudaGetLastError());
                    } else {
                        const size_t el = static_cast<size_t>(qn) * npao_u * npao_u;
                        h_stage_in2.ensure(el, "CCSD host q_vv_pao");
                        double* hp = h_stage_in2.get();
#pragma omp parallel for schedule(static)
                        for (int ql = 0; ql < qn; ++ql) {
                            const int q = pair_ribfs[q0 + ql];
                            const int cQ = q_to_center[q];
                            const double* qab_p = args.qab[q]->pointer()[0];
                            const auto& uv_dense = args.riatom_to_pao_pairs_dense[cQ];
                            for (int u_i = 0; u_i < npao_u; ++u_i) {
                                const auto& u_row = uv_dense[pair_paos[u_i]];
                                double* dst = hp + (static_cast<size_t>(ql) * npao_u + u_i) * npao_u;
                                for (int v_i = 0; v_i < npao_u; ++v_i) {
                                    const int uv = u_row[pair_paos[v_i]];
                                    dst[v_i] = (uv >= 0) ? qab_p[uv] : 0.0;
                                }
                            }
                        }
                        CHECK_CUDA(cudaMemcpyAsync(d_vv_tile1.get(), hp, el * sizeof(double),
                                                   cudaMemcpyHostToDevice, stream_handle));
                    }

                    // vv_tmp [qn * npao_u, npno_u] = q_vv_pao [qn * npao_u, npao_u] * X_pno [npao_u, npno_u]
                    CHECK_CUBLAS(cublasDgemm(
                        cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N,
                        npno_u, qn * npao_u, npao_u,
                        &one, d_X_ij, npno_u, d_vv_tile1.get(), npao_u,
                        &zero, d_vv_tile2.get(), npno_u));

                    // B_vv_raw[q] [npno_u, npno_u] = X_pno^T * vv_tmp[q]
                    CHECK_CUBLAS(cublasDgemmStridedBatched(
                        cublas_handle, CUBLAS_OP_N, CUBLAS_OP_T,
                        npno_u, npno_u, npao_u,
                        &one, d_vv_tile2.get(), npno_u, static_cast<long long>(npao_u) * npno_u,
                        d_X_ij, npno_u, 0LL,
                        &zero, d_B_vv.get() + static_cast<size_t>(q0) * vv_row_elems, npno_u,
                        static_cast<long long>(vv_row_elems), qn));
                    if (!df_on_gpu && q0 + q_blk < naux_u) CHECK_CUDA(cudaStreamSynchronize(stream_handle));
                }
            } else {
                const size_t n_ext = static_cast<size_t>(npno_u) * static_cast<size_t>(npao_ext);
                const size_t k_io_elems = static_cast<size_t>(nlmo_u) * n_ext;
                d_K_iovv.ensure(k_io_elems, "CCSD K_iovv");
                CHECK_CUDA(cudaMemsetAsync(d_K_iovv.get(), 0, k_io_elems * sizeof(double), stream_handle));
                if (off_diag) {
                    d_K_jovv.ensure(k_io_elems, "CCSD K_jovv");
                    CHECK_CUDA(cudaMemsetAsync(d_K_jovv.get(), 0, k_io_elems * sizeof(double), stream_handle));
                }

                const size_t per_q_vv =
                    (static_cast<size_t>(npao_u) * npao_ext + n_ext + static_cast<size_t>(npno_u) * npao_u) * sizeof(double);
                const int q_blk = static_cast<int>(std::max<size_t>(
                    1, std::min<size_t>(naux_u, tile_scratch_budget / std::max<size_t>(1, per_q_vv))));
                d_vv_tile1.ensure(static_cast<size_t>(q_blk) * npao_u * npao_ext, "CCSD q_ab_ext tile");
                d_vv_tile2.ensure(static_cast<size_t>(q_blk) * n_ext, "CCSD q_vv_partial tile");
                d_vv_tile3.ensure(static_cast<size_t>(q_blk) * npno_u * npao_u, "CCSD q_vv_half tile");

                for (int q0 = 0; q0 < naux_u; q0 += q_blk) {
                    const int qn = std::min(q_blk, naux_u - q0);
                    if (df_on_gpu) {
                        dim3 grid(static_cast<unsigned int>(qn), static_cast<unsigned int>(npao_u), 1);
                        ccsd_gather_qab_slice_kernel<<<grid, 128, 0, stream_handle>>>(
                            q0, qn, npao_u, npao_ext, nbf,
                            d_pair_ribfs.get(), d_pair_paos.get(), d_ext_paos.get(),
                            d_q_to_center.get(), d_atom_npao.get(), d_atom_pao_dense.get(),
                            d_atom_uv_off.get(), d_atom_uv_map.get(),
                            d_qab_off.get(), d_qab_data.get(), d_vv_tile1.get());
                        CHECK_CUDA(cudaGetLastError());
                    } else {
                        const size_t el = static_cast<size_t>(qn) * npao_u * npao_ext;
                        h_stage_in2.ensure(el, "CCSD host q_ab_ext");
                        double* hp = h_stage_in2.get();
#pragma omp parallel for schedule(static)
                        for (int ql = 0; ql < qn; ++ql) {
                            const int q = pair_ribfs[q0 + ql];
                            const int cQ = q_to_center[q];
                            const double* qab_p = args.qab[q]->pointer()[0];
                            const auto& uv_dense = args.riatom_to_pao_pairs_dense[cQ];
                            for (int u_i = 0; u_i < npao_u; ++u_i) {
                                const auto& u_row = uv_dense[pair_paos[u_i]];
                                double* dst = hp + (static_cast<size_t>(ql) * npao_u + u_i) * npao_ext;
                                for (int v_i = 0; v_i < npao_ext; ++v_i) {
                                    const int uv = u_row[ext_paos[v_i]];
                                    dst[v_i] = (uv >= 0) ? qab_p[uv] : 0.0;
                                }
                            }
                        }
                        CHECK_CUDA(cudaMemcpyAsync(d_vv_tile1.get(), hp, el * sizeof(double),
                                                   cudaMemcpyHostToDevice, stream_handle));
                    }

                    // q_vv_partial[q] [npno_u, npao_ext] = X_pno^T * q_ab_ext[q] [npao_u, npao_ext]
                    CHECK_CUBLAS(cublasDgemmStridedBatched(
                        cublas_handle, CUBLAS_OP_N, CUBLAS_OP_T,
                        npao_ext, npno_u, npao_u,
                        &one, d_vv_tile1.get(), npao_ext, static_cast<long long>(npao_u) * npao_ext,
                        d_X_ij, npno_u, 0LL,
                        &zero, d_vv_tile2.get(), npao_ext, static_cast<long long>(n_ext), qn));

                    // Reuse q_vv_partial to build B_vv_raw (eliminates redundant O(naux * npao^2 * npno) transform!)
                    ccsd_extract_cols_kernel<<<static_cast<unsigned int>(qn * npno_u), 128, 0, stream_handle>>>(
                        qn * npno_u, npao_ext, npao_u, d_ij_in_ext.get(), d_vv_tile2.get(), d_vv_tile3.get());
                    CHECK_CUDA(cudaGetLastError());

                    CHECK_CUBLAS(cublasDgemm(
                        cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N,
                        npno_u, qn * npno_u, npao_u,
                        &one, d_X_ij, npno_u, d_vv_tile3.get(), npao_u,
                        &zero, d_B_vv.get() + static_cast<size_t>(q0) * vv_row_elems, npno_u));

                    // K_iovv [nlmo_u, n_ext] += C_io [qn, nlmo_u]^T * q_vv_partial [qn, n_ext]
                    CHECK_CUBLAS(cublasDgemm(
                        cublas_handle, CUBLAS_OP_N, CUBLAS_OP_T,
                        static_cast<int>(n_ext), nlmo_u, qn,
                        &one, d_vv_tile2.get(), static_cast<int>(n_ext),
                        d_C_io.get() + static_cast<size_t>(q0) * nlmo_u, nlmo_u,
                        &one, d_K_iovv.get(), static_cast<int>(n_ext)));
                    if (off_diag) {
                        CHECK_CUBLAS(cublasDgemm(
                            cublas_handle, CUBLAS_OP_N, CUBLAS_OP_T,
                            static_cast<int>(n_ext), nlmo_u, qn,
                            &one, d_vv_tile2.get(), static_cast<int>(n_ext),
                            d_C_jo.get() + static_cast<size_t>(q0) * nlmo_u, nlmo_u,
                            &one, d_K_jovv.get(), static_cast<int>(n_ext)));
                    }
                    if (!df_on_gpu && q0 + q_blk < naux_u) CHECK_CUDA(cudaStreamSynchronize(stream_handle));
                }
            }

            // L_ij * B_vv = q_vv_raw
            CHECK_CUBLAS(cublasDtrsm(
                cublas_handle, CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_T, CUBLAS_DIAG_NON_UNIT,
                static_cast<int>(vv_row_elems), naux_u, &one, d_L_ij, A, d_B_vv.get(), static_cast<int>(vv_row_elems)));
            t_vv_s += secs_since(tvv0);

            // ---- Step 3.4: Strong-pair final non-projected J_ikac & K_iakc projections via grouped-batched GEMM ----
            struct NonProjUnpack {
                int target_pair;  // ij or ji
                int k_ij;
                int is_K;         // 0 = J_ikac, 1 = K_iakc
                int npno_k;
                size_t out_off;
            };
            std::vector<NonProjUnpack> np_unpack;
            size_t np_out_total = 0;
            if (is_strong) {
                auto tnp0 = clock::now();
                h_np_idx.clear();
                h_np_descs.clear();
                struct GemmTask {
                    int npno_k;
                    int npao_k;
                    const double* x_ptr;
                    double* in_ptr;
                    double* out_ptr;
                };
                std::vector<GemmTask> gtasks;

                const size_t n_ext_j = static_cast<size_t>(npno_u) * static_cast<size_t>(npao_ext);
                const size_t n_ext_k = static_cast<size_t>(npao_ext) * static_cast<size_t>(npno_u);

                // First compute total scratch sizes.
                size_t np_in_total = 0;
                std::vector<std::vector<int>> kj_in_ext_list(nlmo_u);
                std::vector<std::vector<int>> ik_in_ext_list(off_diag ? nlmo_u : 0);
                for (int k_ij = 0; k_ij < nlmo_u; ++k_ij) {
                    const int k = pair_lmos[k_ij];
                    const int kj = args.i_j_to_ij[k][j];
                    kj_in_ext_list[k_ij] = index_list(ext_paos, args.lmopair_to_paos[kj]);
                    const int npao_kj = static_cast<int>(args.lmopair_to_paos[kj].size());
                    const int npno_kj = args.n_pno[kj];
                    np_in_total += 2 * static_cast<size_t>(npno_u) * npao_kj;
                    np_out_total += 2 * static_cast<size_t>(npno_u) * npno_kj;
                    if (off_diag) {
                        const int ik = args.i_j_to_ij[i][k];
                        ik_in_ext_list[k_ij] = index_list(ext_paos, args.lmopair_to_paos[ik]);
                        const int npao_ik = static_cast<int>(args.lmopair_to_paos[ik].size());
                        const int npno_ik = args.n_pno[ik];
                        np_in_total += 2 * static_cast<size_t>(npno_u) * npao_ik;
                        np_out_total += 2 * static_cast<size_t>(npno_u) * npno_ik;
                    }
                }

                d_nonproj_in.ensure(std::max<size_t>(1, np_in_total), "CCSD nonproj_in");
                d_nonproj_out.ensure(std::max<size_t>(1, np_out_total), "CCSD nonproj_out");

                size_t in_cur = 0, out_cur = 0;
                auto add_pair_tasks = [&](int target_pair, int k_ij, int other_pair,
                                          const std::vector<int>& idx_vec,
                                          const double* d_j_base, const double* d_k_base) {
                    const int npao_k = static_cast<int>(idx_vec.size());
                    const int npno_k = args.n_pno[other_pair];
                    const double* x_ptr = d_X_pno.get() + u_x_off[pair_to_upair[other_pair]];
                    const int idx_off = static_cast<int>(h_np_idx.size());
                    h_np_idx.insert(h_np_idx.end(), idx_vec.begin(), idx_vec.end());

                    // J_ikac
                    h_np_descs.push_back({d_j_base + static_cast<size_t>(k_ij) * n_ext_j,
                                          d_nonproj_in.get() + in_cur, idx_off, npno_u, npao_k, npao_ext, 0});
                    gtasks.push_back({npno_k, npao_k, x_ptr, d_nonproj_in.get() + in_cur, d_nonproj_out.get() + out_cur});
                    np_unpack.push_back({target_pair, k_ij, 0, npno_k, out_cur});
                    in_cur += static_cast<size_t>(npno_u) * npao_k;
                    out_cur += static_cast<size_t>(npno_u) * npno_k;

                    // K_iakc
                    h_np_descs.push_back({d_k_base + static_cast<size_t>(k_ij) * n_ext_k,
                                          d_nonproj_in.get() + in_cur, idx_off, npno_u, npao_k, npao_ext, 1});
                    gtasks.push_back({npno_k, npao_k, x_ptr, d_nonproj_in.get() + in_cur, d_nonproj_out.get() + out_cur});
                    np_unpack.push_back({target_pair, k_ij, 1, npno_k, out_cur});
                    in_cur += static_cast<size_t>(npno_u) * npao_k;
                    out_cur += static_cast<size_t>(npno_u) * npno_k;
                };

                for (int k_ij = 0; k_ij < nlmo_u; ++k_ij) {
                    const int k = pair_lmos[k_ij];
                    add_pair_tasks(ij, k_ij, args.i_j_to_ij[k][j], kj_in_ext_list[k_ij], d_K_iovv.get(), d_K_oviv.get());
                    if (off_diag) {
                        add_pair_tasks(ji, k_ij, args.i_j_to_ij[i][k], ik_in_ext_list[k_ij], d_K_jovv.get(), d_K_ovjv.get());
                    }
                }

                const int n_tasks = static_cast<int>(h_np_descs.size());
                if (n_tasks > 0) {
                    d_nonproj_idx.ensure(std::max<size_t>(1, h_np_idx.size()), "CCSD nonproj_idx");
                    d_np_descs.ensure(n_tasks, "CCSD nonproj_descs");
                    CHECK_CUDA(cudaMemcpyAsync(d_nonproj_idx.get(), h_np_idx.data(), h_np_idx.size() * sizeof(int),
                                               cudaMemcpyHostToDevice, stream_handle));
                    CHECK_CUDA(cudaMemcpyAsync(d_np_descs.get(), h_np_descs.data(), n_tasks * sizeof(NonProjGatherDesc),
                                               cudaMemcpyHostToDevice, stream_handle));

                    ccsd_gather_nonproj_slices_kernel<<<static_cast<unsigned int>(n_tasks), 128, 0, stream_handle>>>(
                        n_tasks, d_np_descs.get(), d_nonproj_idx.get());
                    CHECK_CUDA(cudaGetLastError());

                    std::sort(gtasks.begin(), gtasks.end(), [](const GemmTask& a, const GemmTask& c) {
                        return std::make_pair(a.npno_k, a.npao_k) < std::make_pair(c.npno_k, c.npao_k);
                    });

                    h_np_A.resize(n_tasks);
                    h_np_B.resize(n_tasks);
                    h_np_C.resize(n_tasks);
                    std::vector<cublasOperation_t> opN;
                    std::vector<int> m_a, n_a, k_a, lda_a, ldb_a, ldc_a, gs_a;
                    std::vector<double> al_a, be_a;

                    for (int ti = 0; ti < n_tasks; ++ti) {
                        const auto& gt = gtasks[ti];
                        h_np_A[ti] = gt.x_ptr;
                        h_np_B[ti] = gt.in_ptr;
                        h_np_C[ti] = gt.out_ptr;
                        if (!gs_a.empty() && m_a.back() == gt.npno_k && k_a.back() == gt.npao_k) {
                            gs_a.back() += 1;
                        } else {
                            opN.push_back(CUBLAS_OP_N);
                            m_a.push_back(gt.npno_k);
                            n_a.push_back(npno_u);
                            k_a.push_back(gt.npao_k);
                            lda_a.push_back(gt.npno_k);
                            ldb_a.push_back(gt.npao_k);
                            ldc_a.push_back(gt.npno_k);
                            al_a.push_back(1.0);
                            be_a.push_back(0.0);
                            gs_a.push_back(1);
                        }
                    }

                    d_np_A.ensure(n_tasks, "CCSD np A ptrs");
                    d_np_B.ensure(n_tasks, "CCSD np B ptrs");
                    d_np_C.ensure(n_tasks, "CCSD np C ptrs");
                    CHECK_CUDA(cudaMemcpyAsync(d_np_A.get(), h_np_A.data(), n_tasks * sizeof(const double*), cudaMemcpyHostToDevice, stream_handle));
                    CHECK_CUDA(cudaMemcpyAsync(d_np_B.get(), h_np_B.data(), n_tasks * sizeof(const double*), cudaMemcpyHostToDevice, stream_handle));
                    CHECK_CUDA(cudaMemcpyAsync(d_np_C.get(), h_np_C.data(), n_tasks * sizeof(double*), cudaMemcpyHostToDevice, stream_handle));

                    CHECK_CUBLAS(cublasDgemmGroupedBatched(
                        cublas_handle, opN.data(), opN.data(),
                        m_a.data(), n_a.data(), k_a.data(),
                        al_a.data(),
                        d_np_A.get(), lda_a.data(),
                        d_np_B.get(), ldb_a.data(),
                        be_a.data(),
                        d_np_C.get(), ldc_a.data(),
                        static_cast<int>(gs_a.size()), gs_a.data()));
                }
                t_nonproj_s += secs_since(tnp0);
            }

            // ---- Step 3.5: Final contractions (K_mibj, J_ijmb, K_ivvv) + D2H + Host scatter ----
            auto tcd0 = clock::now();
            const size_t ov_el = static_cast<size_t>(nlmo_u) * static_cast<size_t>(npno_u);
            const size_t vvv_el = static_cast<size_t>(npno_u) * static_cast<size_t>(npno_u) * static_cast<size_t>(npno_u);
            d_K_mibj_ij.ensure(ov_el, "CCSD K_mibj_ij");
            d_J_ijmb.ensure(ov_el, "CCSD J_ijmb");
            d_K_ivvv_ij.ensure(vvv_el, "CCSD K_ivvv_ij");
            if (off_diag) {
                d_K_mibj_ji.ensure(ov_el, "CCSD K_mibj_ji");
                d_K_ivvv_ji.ensure(vvv_el, "CCSD K_ivvv_ji");
            }

            const double* d_B_jv_eff = off_diag ? d_B_jv.get() : d_B_iv.get();

            // K_mibj[ij] [nlmo_u, npno_u] = B_io^T * B_jv_eff
            CHECK_CUBLAS(cublasDgemm(
                cublas_handle, CUBLAS_OP_N, CUBLAS_OP_T,
                npno_u, nlmo_u, naux_u, &one, d_B_jv_eff, npno_u, d_B_io.get(), nlmo_u, &zero, d_K_mibj_ij.get(), npno_u));
            // J_ijmb[ij] [1, ov_el] = B_pair^T * B_ov
            CHECK_CUBLAS(cublasDgemm(
                cublas_handle, CUBLAS_OP_N, CUBLAS_OP_T,
                static_cast<int>(ov_el), 1, naux_u, &one, d_B_ov.get(), static_cast<int>(ov_el),
                d_B_pair.get(), 1, &zero, d_J_ijmb.get(), static_cast<int>(ov_el)));
            // K_ivvv[ij] [npno_u, npno_u^2] = B_iv^T * B_vv
            CHECK_CUBLAS(cublasDgemm(
                cublas_handle, CUBLAS_OP_N, CUBLAS_OP_T,
                static_cast<int>(vv_row_elems), npno_u, naux_u, &one, d_B_vv.get(), static_cast<int>(vv_row_elems),
                d_B_iv.get(), npno_u, &zero, d_K_ivvv_ij.get(), static_cast<int>(vv_row_elems)));
            if (off_diag) {
                // K_mibj[ji] [nlmo_u, npno_u] = B_jo^T * B_iv
                CHECK_CUBLAS(cublasDgemm(
                    cublas_handle, CUBLAS_OP_N, CUBLAS_OP_T,
                    npno_u, nlmo_u, naux_u, &one, d_B_iv.get(), npno_u, d_B_jo.get(), nlmo_u, &zero, d_K_mibj_ji.get(), npno_u));
                // K_ivvv[ji] [npno_u, npno_u^2] = B_jv^T * B_vv
                CHECK_CUBLAS(cublasDgemm(
                    cublas_handle, CUBLAS_OP_N, CUBLAS_OP_T,
                    static_cast<int>(vv_row_elems), npno_u, naux_u, &one, d_B_vv.get(), static_cast<int>(vv_row_elems),
                    d_B_jv.get(), npno_u, &zero, d_K_ivvv_ji.get(), static_cast<int>(vv_row_elems)));
            }

            // Queue all D2H copies into reusable pinned buffers, then ONE sync per pair.
            h_K_mibj_ij.ensure(ov_el, "CCSD h_K_mibj_ij");
            h_J_ijmb.ensure(ov_el, "CCSD h_J_ijmb");
            h_K_ivvv_ij.ensure(vvv_el, "CCSD h_K_ivvv_ij");
            CHECK_CUDA(cudaMemcpyAsync(h_K_mibj_ij.get(), d_K_mibj_ij.get(), ov_el * sizeof(double), cudaMemcpyDeviceToHost, stream_handle));
            CHECK_CUDA(cudaMemcpyAsync(h_J_ijmb.get(), d_J_ijmb.get(), ov_el * sizeof(double), cudaMemcpyDeviceToHost, stream_handle));
            CHECK_CUDA(cudaMemcpyAsync(h_K_ivvv_ij.get(), d_K_ivvv_ij.get(), vvv_el * sizeof(double), cudaMemcpyDeviceToHost, stream_handle));
            if (off_diag) {
                h_K_mibj_ji.ensure(ov_el, "CCSD h_K_mibj_ji");
                h_K_ivvv_ji.ensure(vvv_el, "CCSD h_K_ivvv_ji");
                CHECK_CUDA(cudaMemcpyAsync(h_K_mibj_ji.get(), d_K_mibj_ji.get(), ov_el * sizeof(double), cudaMemcpyDeviceToHost, stream_handle));
                CHECK_CUDA(cudaMemcpyAsync(h_K_ivvv_ji.get(), d_K_ivvv_ji.get(), vvv_el * sizeof(double), cudaMemcpyDeviceToHost, stream_handle));
            }

            const size_t total_ov_q = static_cast<size_t>(naux_u) * ov_row_elems;
            const size_t total_vv_q = static_cast<size_t>(naux_u) * vv_row_elems;
            if (is_strong) {
                h_i_Qk_ij.ensure(n_io, "CCSD h_i_Qk_ij");
                h_i_Qa_ij.ensure(n_iv, "CCSD h_i_Qa_ij");
                h_B_ov_out.ensure(total_ov_q, "CCSD h_B_ov_out");
                h_B_vv_out.ensure(total_vv_q, "CCSD h_B_vv_out");
                CHECK_CUDA(cudaMemcpyAsync(h_i_Qk_ij.get(), d_B_io.get(), n_io * sizeof(double), cudaMemcpyDeviceToHost, stream_handle));
                CHECK_CUDA(cudaMemcpyAsync(h_i_Qa_ij.get(), d_B_iv.get(), n_iv * sizeof(double), cudaMemcpyDeviceToHost, stream_handle));
                CHECK_CUDA(cudaMemcpyAsync(h_B_ov_out.get(), d_B_ov.get(), total_ov_q * sizeof(double), cudaMemcpyDeviceToHost, stream_handle));
                CHECK_CUDA(cudaMemcpyAsync(h_B_vv_out.get(), d_B_vv.get(), total_vv_q * sizeof(double), cudaMemcpyDeviceToHost, stream_handle));
                if (off_diag) {
                    h_i_Qk_ji.ensure(n_io, "CCSD h_i_Qk_ji");
                    h_i_Qa_ji.ensure(n_iv, "CCSD h_i_Qa_ji");
                    CHECK_CUDA(cudaMemcpyAsync(h_i_Qk_ji.get(), d_B_jo.get(), n_io * sizeof(double), cudaMemcpyDeviceToHost, stream_handle));
                    CHECK_CUDA(cudaMemcpyAsync(h_i_Qa_ji.get(), d_B_jv.get(), n_iv * sizeof(double), cudaMemcpyDeviceToHost, stream_handle));
                }
                if (np_out_total > 0) {
                    h_nonproj_out.ensure(np_out_total, "CCSD h_nonproj_out");
                    CHECK_CUDA(cudaMemcpyAsync(h_nonproj_out.get(), d_nonproj_out.get(), np_out_total * sizeof(double),
                                               cudaMemcpyDeviceToHost, stream_handle));
                }
            }
            CHECK_CUDA(cudaStreamSynchronize(stream_handle));

            // Populate Psi4 host matrices.
            args.K_mibj[ij] = std::make_shared<Matrix>(nlmo_u, npno_u);
            args.J_ijmb[ij] = std::make_shared<Matrix>(nlmo_u, npno_u);
            args.K_ivvv[ij] = std::make_shared<Matrix>(npno_u, npno_u * npno_u);
            std::memcpy(args.K_mibj[ij]->pointer()[0], h_K_mibj_ij.get(), ov_el * sizeof(double));
            std::memcpy(args.J_ijmb[ij]->pointer()[0], h_J_ijmb.get(), ov_el * sizeof(double));
            std::memcpy(args.K_ivvv[ij]->pointer()[0], h_K_ivvv_ij.get(), vvv_el * sizeof(double));

            args.L_mibj[ij] = args.K_mibj[ij]->clone();
            if (off_diag) {
                args.K_mibj[ji] = std::make_shared<Matrix>(nlmo_u, npno_u);
                args.J_ijmb[ji] = args.J_ijmb[ij];
                args.K_ivvv[ji] = std::make_shared<Matrix>(npno_u, npno_u * npno_u);
                std::memcpy(args.K_mibj[ji]->pointer()[0], h_K_mibj_ji.get(), ov_el * sizeof(double));
                std::memcpy(args.K_ivvv[ji]->pointer()[0], h_K_ivvv_ji.get(), vvv_el * sizeof(double));

                args.L_mibj[ij]->scale(2.0);
                args.L_mibj[ij]->subtract(args.K_mibj[ji]);
                args.L_mibj[ji] = args.K_mibj[ji]->clone();
                args.L_mibj[ji]->scale(2.0);
                // Match upstream ccsd.cc:2061 parity (subtract L_mibj_[ij]).
                args.L_mibj[ji]->subtract(args.L_mibj[ij]);
            }

            if (is_strong) {
                args.i_Qk_ij[ij] = std::make_shared<Matrix>(naux_u, nlmo_u);
                args.i_Qa_ij[ij] = std::make_shared<Matrix>(naux_u, npno_u);
                std::memcpy(args.i_Qk_ij[ij]->pointer()[0], h_i_Qk_ij.get(), n_io * sizeof(double));
                std::memcpy(args.i_Qa_ij[ij]->pointer()[0], h_i_Qa_ij.get(), n_iv * sizeof(double));
                if (off_diag) {
                    args.i_Qk_ij[ji] = std::make_shared<Matrix>(naux_u, nlmo_u);
                    args.i_Qa_ij[ji] = std::make_shared<Matrix>(naux_u, npno_u);
                    std::memcpy(args.i_Qk_ij[ji]->pointer()[0], h_i_Qk_ji.get(), n_io * sizeof(double));
                    std::memcpy(args.i_Qa_ij[ji]->pointer()[0], h_i_Qa_ji.get(), n_iv * sizeof(double));
                }

                // Unpack non-projected J_ikac and K_iakc in parallel.
                const size_t n_upk = np_unpack.size();
#pragma omp parallel for schedule(static)
                for (size_t ui = 0; ui < n_upk; ++ui) {
                    const auto& u = np_unpack[ui];
                    auto mat = std::make_shared<Matrix>(npno_u, u.npno_k);
                    const size_t el = static_cast<size_t>(npno_u) * static_cast<size_t>(u.npno_k);
                    if (el > 0) {
                        std::memcpy(mat->pointer()[0], h_nonproj_out.get() + u.out_off, el * sizeof(double));
                    }
                    if (u.is_K == 0) {
                        args.J_ikac_non_proj[u.target_pair][u.k_ij] = std::move(mat);
                    } else {
                        args.K_iakc_non_proj[u.target_pair][u.k_ij] = std::move(mat);
                    }
                }

                // Populate Qma_ij_ (or save to disk).
                if (!args.write_qia_pno) {
                    args.Qma_ij[ij].resize(naux_u);
#pragma omp parallel for schedule(static)
                    for (int q_ij = 0; q_ij < naux_u; ++q_ij) {
                        auto mat = std::make_shared<Matrix>(nlmo_u, npno_u);
                        std::memcpy(mat->pointer()[0], h_B_ov_out.get() + static_cast<size_t>(q_ij) * ov_row_elems,
                                    ov_row_elems * sizeof(double));
                        args.Qma_ij[ij][q_ij] = std::move(mat);
                    }
                } else {
                    std::stringstream toc_entry;
                    toc_entry << "QIA (PNO) " << ij;
                    auto q_ov_mat = std::make_shared<Matrix>(toc_entry.str(), naux_u, static_cast<int>(ov_row_elems));
                    std::memcpy(q_ov_mat->pointer()[0], h_B_ov_out.get(), total_ov_q * sizeof(double));
                    q_ov_mat->save(args.psio, PSIF_DLPNO_QIA_PNO, psi::Matrix::SubBlocks);
                }

                // Populate Qab_ij_ (or save to disk).
                if (!args.write_qab_pno) {
                    args.Qab_ij[ij].resize(naux_u);
#pragma omp parallel for schedule(static)
                    for (int q_ij = 0; q_ij < naux_u; ++q_ij) {
                        auto mat = std::make_shared<Matrix>(npno_u, npno_u);
                        std::memcpy(mat->pointer()[0], h_B_vv_out.get() + static_cast<size_t>(q_ij) * vv_row_elems,
                                    vv_row_elems * sizeof(double));
                        args.Qab_ij[ij][q_ij] = std::move(mat);
                    }
                } else {
                    std::stringstream toc_entry;
                    toc_entry << "QAB (PNO) " << ij;
                    auto q_vv_mat = std::make_shared<Matrix>(toc_entry.str(), naux_u, static_cast<int>(vv_row_elems));
                    std::memcpy(q_vv_mat->pointer()[0], h_B_vv_out.get(), total_vv_q * sizeof(double));
                    q_vv_mat->save(args.psio, PSIF_DLPNO_QAB_PNO, psi::Matrix::ThreeIndexLowerTriangle);
                }
            }

            t_contract_d2h_s += secs_since(tcd0);
        }

        pos = end_pos;
    }

    // 4. Form L_iajb = 2*K_iajb - K_iajb^T in parallel on host.
#pragma omp parallel for schedule(static)
    for (int u = 0; u < n_upairs; ++u) {
        const int ij = unique_pairs[u];
        const int i = args.ij_to_i_j[ij].first;
        const int j = args.ij_to_i_j[ij].second;
        args.L_iajb[ij] = args.K_iajb[ij]->clone();
        args.L_iajb[ij]->scale(2.0);
        args.L_iajb[ij]->subtract(args.K_iajb[ij]->transpose());
        if (i != j) {
            args.L_iajb[args.ij_to_ji[ij]] = args.L_iajb[ij]->transpose();
        }
    }

    outfile->Printf(
        "\n    cuEST CCSD PNO Integrals summary: upload=%.3fs, chol+small=%.3fs, q_ov+K=%.3fs, q_vv+J=%.3fs, nonproj=%.3fs, contract+d2h=%.3fs\n"
        "      unique_pairs=%d, chol_chunks=%zu, df=%s, potrf_fallbacks=%zu\n\n",
        t_upload_s, t_chol_s, t_ov_s, t_vv_s, t_nonproj_s, t_contract_d2h_s,
        n_upairs, n_chunks, df_on_gpu ? "GPU-resident" : "host-streamed", fallback_pairs.size());

    return fallback_pairs;
}

std::vector<int> compute_pno_integrals_gpu(DlpnoGpuCcsdIntArgs& args) {
    return compute_pno_integrals_gpu_impl(args);
}

}  // namespace dlpno
}  // namespace psi

#endif  // USING_cuEST
