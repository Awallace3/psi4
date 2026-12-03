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
#include "psi4/libmints/vector.h"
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
#include <deque>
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

// Repack row-major [nq, R, C] -> row-major [R, nq, C].
// Grid: dim3(nq, R, 1), Block: 128. Coalesced reads & writes along C.
__global__ void ccsd_pack_q_outer_to_row_outer_kernel(
    int nq,
    int R,
    int C,
    const double* __restrict__ src,
    double* __restrict__ dst) {
    const int q = blockIdx.x;
    const int r = blockIdx.y;
    if (q >= nq || r >= R) return;

    const double* srow = src + (static_cast<size_t>(q) * R + r) * static_cast<size_t>(C);
    double* drow = dst + (static_cast<size_t>(r) * nq + q) * static_cast<size_t>(C);
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        drow[c] = srow[c];
    }
}

struct CcsdPackTask {
    const double* src;
    double* dst;
    int nq;
    int R;
    int C;
};

// Batched repack: for each task t, transforms row-major [nq, R, C] -> row-major [R, nq, C].
// Grid: dim3(n_tasks, max_R, (max_nq + 31) / 32), Block: 128.
__global__ void ccsd_pack_q_outer_to_row_outer_batch_kernel(
    int n_tasks,
    const CcsdPackTask* __restrict__ tasks) {
    const int ti = blockIdx.x;
    const int r = blockIdx.y;
    const int q0 = blockIdx.z * 32;
    if (ti >= n_tasks) return;

    const CcsdPackTask t = tasks[ti];
    if (r >= t.R || q0 >= t.nq) return;

    const int q_end = (q0 + 32 < t.nq) ? (q0 + 32) : t.nq;
    for (int q = q0; q < q_end; ++q) {
        const double* srow = t.src + (static_cast<size_t>(q) * t.R + r) * static_cast<size_t>(t.C);
        double* drow = t.dst + (static_cast<size_t>(r) * t.nq + q) * static_cast<size_t>(t.C);
        for (int c = threadIdx.x; c < t.C; c += blockDim.x) {
            drow[c] = srow[c];
        }
    }
}

struct CcsdGemmTask {
    cublasOperation_t opA;
    cublasOperation_t opB;
    int m;
    int n;
    int k;
    double alpha;
    double beta;
    const double* A;
    int lda;
    const double* B;
    int ldb;
    double* C;
    int ldc;
};

struct CcsdGroupedPtrHost {
    std::vector<const double*> A;
    std::vector<const double*> B;
    std::vector<double*> C;
};

void ccsd_run_grouped_gemm(
    std::vector<CcsdGemmTask>& tasks,
    CcsdGpuBuf<const double*>& d_A,
    CcsdGpuBuf<const double*>& d_B,
    CcsdGpuBuf<double*>& d_C,
    std::deque<CcsdGroupedPtrHost>& keep_alive) {
    const int nt = static_cast<int>(tasks.size());
    if (nt == 0) return;

    std::sort(tasks.begin(), tasks.end(), [](const CcsdGemmTask& a, const CcsdGemmTask& b) {
        if (a.opA != b.opA) return a.opA < b.opA;
        if (a.opB != b.opB) return a.opB < b.opB;
        if (a.m != b.m) return a.m < b.m;
        if (a.n != b.n) return a.n < b.n;
        if (a.k != b.k) return a.k < b.k;
        if (a.lda != b.lda) return a.lda < b.lda;
        if (a.ldb != b.ldb) return a.ldb < b.ldb;
        if (a.ldc != b.ldc) return a.ldc < b.ldc;
        if (a.alpha != b.alpha) return a.alpha < b.alpha;
        return a.beta < b.beta;
    });

    auto& hp = keep_alive.emplace_back();
    hp.A.resize(nt);
    hp.B.resize(nt);
    hp.C.resize(nt);

    std::vector<cublasOperation_t> opA_a, opB_a;
    std::vector<int> m_a, n_a, k_a, lda_a, ldb_a, ldc_a, gs_a;
    std::vector<double> al_a, be_a;

    for (int i = 0; i < nt; ++i) {
        const auto& t = tasks[i];
        hp.A[i] = t.A;
        hp.B[i] = t.B;
        hp.C[i] = t.C;
        if (!gs_a.empty() && opA_a.back() == t.opA && opB_a.back() == t.opB &&
            m_a.back() == t.m && n_a.back() == t.n && k_a.back() == t.k &&
            lda_a.back() == t.lda && ldb_a.back() == t.ldb && ldc_a.back() == t.ldc &&
            al_a.back() == t.alpha && be_a.back() == t.beta) {
            gs_a.back() += 1;
        } else {
            opA_a.push_back(t.opA);
            opB_a.push_back(t.opB);
            m_a.push_back(t.m);
            n_a.push_back(t.n);
            k_a.push_back(t.k);
            lda_a.push_back(t.lda);
            ldb_a.push_back(t.ldb);
            ldc_a.push_back(t.ldc);
            al_a.push_back(t.alpha);
            be_a.push_back(t.beta);
            gs_a.push_back(1);
        }
    }

    d_A.ensure(nt, "CCSD grp A");
    d_B.ensure(nt, "CCSD grp B");
    d_C.ensure(nt, "CCSD grp C");
    CHECK_CUDA(cudaMemcpyAsync(d_A.get(), hp.A.data(), static_cast<size_t>(nt) * sizeof(const double*),
                               cudaMemcpyHostToDevice, stream_handle));
    CHECK_CUDA(cudaMemcpyAsync(d_B.get(), hp.B.data(), static_cast<size_t>(nt) * sizeof(const double*),
                               cudaMemcpyHostToDevice, stream_handle));
    CHECK_CUDA(cudaMemcpyAsync(d_C.get(), hp.C.data(), static_cast<size_t>(nt) * sizeof(double*),
                               cudaMemcpyHostToDevice, stream_handle));

    CHECK_CUBLAS(cublasDgemmGroupedBatched(
        cublas_handle, opA_a.data(), opB_a.data(),
        m_a.data(), n_a.data(), k_a.data(),
        al_a.data(),
        d_A.get(), lda_a.data(),
        d_B.get(), ldb_a.data(),
        be_a.data(),
        d_C.get(), ldc_a.data(),
        static_cast<int>(gs_a.size()), gs_a.data()));
}

void ccsd_run_batched_pack(
    std::vector<CcsdPackTask>& tasks,
    CcsdGpuBuf<CcsdPackTask>& d_tasks,
    std::deque<std::vector<CcsdPackTask>>& keep_alive) {
    if (tasks.empty()) return;
    int max_R = 0, max_nq = 0;
    for (const auto& t : tasks) {
        if (t.R > max_R) max_R = t.R;
        if (t.nq > max_nq) max_nq = t.nq;
    }
    if (max_R == 0 || max_nq == 0) return;

    auto& ht = keep_alive.emplace_back(std::move(tasks));
    const int nt = static_cast<int>(ht.size());
    d_tasks.ensure(nt, "CCSD pack tasks");
    CHECK_CUDA(cudaMemcpyAsync(d_tasks.get(), ht.data(), static_cast<size_t>(nt) * sizeof(CcsdPackTask),
                               cudaMemcpyHostToDevice, stream_handle));
    dim3 grid(static_cast<unsigned int>(nt), static_cast<unsigned int>(max_R),
              static_cast<unsigned int>((max_nq + 31) / 32));
    ccsd_pack_q_outer_to_row_outer_batch_kernel<<<grid, 128, 0, stream_handle>>>(nt, d_tasks.get());
    CHECK_CUDA(cudaGetLastError());
}

struct CcsdFabInitSpan {
    int npno;
    size_t fab_off;
    size_t epno_off;
};

// Initialize batched Fab_bar[s] [npno, npno] = diag(e_pno[s]) in one launch.
// Grid: (n_strong), Block: 128.
__global__ void ccsd_init_fab_diag_batch_kernel(
    int n_strong,
    const CcsdFabInitSpan* __restrict__ spans,
    const double* __restrict__ d_e_pno_strong,
    double* __restrict__ d_Fab_all) {
    const int s = blockIdx.x;
    if (s >= n_strong) return;

    const CcsdFabInitSpan sp = spans[s];
    const int n = sp.npno;
    const int n2 = n * n;
    double* dst = d_Fab_all + sp.fab_off;
    const double* ep = d_e_pno_strong + sp.epno_off;

    for (int t = threadIdx.x; t < n2; t += blockDim.x) {
        const int r = t / n;
        const int c = t - r * n;
        dst[t] = (r == c) ? ep[r] : 0.0;
    }
}

}  // namespace

struct DlpnoGpuCcsdState::Impl {
    struct StrongPairMeta {
        int ij = -1;
        int ji = -1;
        int i = -1;
        int j = -1;
        int i_ij = -1;
        int j_ij = -1;
        int naux = 0;
        int nlmo = 0;
        int npno = 0;
        bool off_diag = false;

        // Flat offsets (in doubles) into GPU-resident strong-pair Q arrays
        size_t qma_off = 0;
        size_t qab_off = 0;
        size_t qk_ij_off = 0;
        size_t qk_ji_off = 0;
        size_t qa_ij_off = 0;
        size_t qa_ji_off = 0;

        // Flat offsets (in doubles) into per-iteration strong-pair arrays
        size_t tn_off = 0;
        size_t t2_off = 0;
        size_t fkc_off = 0;
        size_t fab_off = 0;
        size_t fai_off = 0;
        size_t beta_off = 0;
        size_t ka_off = 0;
        size_t epno_off = 0;
    };

    int naocc = 0;
    int n_lmo_pairs = 0;
    bool q_resident = false;
    size_t lccsd_scratch_budget = 64ULL << 20;

    std::vector<StrongPairMeta> strong_pairs;
    std::vector<int> pair_to_strong_idx;  // size n_lmo_pairs, maps unique strong ij -> index in strong_pairs

    // Total element counts
    size_t tot_qma = 0;
    size_t tot_qab = 0;
    size_t tot_qk = 0;
    size_t tot_qa = 0;
    size_t tot_tn = 0;
    size_t tot_t2 = 0;
    size_t tot_fkc = 0;
    size_t tot_fab = 0;
    size_t tot_fai = 0;
    size_t tot_beta = 0;
    size_t tot_ka = 0;
    size_t tot_epno = 0;

    // Persistent GPU-resident strong-pair Q-tensors (allocated when q_resident == true)
    CcsdGpuBuf<double> d_Qma;
    CcsdGpuBuf<double> d_Qab;
    CcsdGpuBuf<double> d_i_Qk;
    CcsdGpuBuf<double> d_i_Qa;
    CcsdGpuBuf<double> d_i_Qk_t1;
    CcsdGpuBuf<double> d_i_Qa_t1;

    // Static strong-pair orbital energies and Fab diag spans
    CcsdGpuBuf<double> d_e_pno_strong;
    CcsdGpuBuf<CcsdFabInitSpan> d_fab_spans;
    std::vector<double> h_e_pno_strong;
    std::vector<CcsdFabInitSpan> h_fab_spans;
    bool lccsd_static_uploaded = false;

    // Persistent per-iteration strong-pair GPU arrays (lazy allocated on first LCCSD call)
    CcsdGpuBuf<double> d_T_n_all;
    CcsdGpuBuf<double> d_T_ij_all;
    CcsdGpuBuf<double> d_Fkc_all;
    CcsdGpuBuf<double> d_Fab_all;
    CcsdGpuBuf<double> d_Fai_all;
    CcsdGpuBuf<double> d_beta_all;
    CcsdGpuBuf<double> d_KA_all;

    // Reusable pinned host buffers for single-transfer H2D / D2H per stage
    CcsdPinnedBuf<double> h_tn_all;
    CcsdPinnedBuf<double> h_t2_all;
    CcsdPinnedBuf<double> h_fkc_all;
    CcsdPinnedBuf<double> h_fab_all;
    CcsdPinnedBuf<double> h_fai_all;
    CcsdPinnedBuf<double> h_beta_all;
    CcsdPinnedBuf<double> h_ka_all;

    // Reusable LCCSD scratch GPU buffers (tiled under lccsd_scratch_budget)
    CcsdGpuBuf<double> d_Z, d_Zp, d_W, d_Wp, d_Gamma;
    CcsdGpuBuf<double> d_X, d_Y, d_M;
    CcsdGpuBuf<const double*> d_grp_A, d_grp_B;
    CcsdGpuBuf<double*> d_grp_C;
    CcsdGpuBuf<CcsdPackTask> d_pack_tasks;

    // Reusable streaming buffers for q_resident == false
    CcsdGpuBuf<double> d_qma_s, d_qab_s, d_qk_s, d_qk_ji_s, d_qa_s, d_qa_ji_s;
    CcsdGpuBuf<double> d_qk_t1_s, d_qk_t1_ji_s, d_qa_t1_s, d_qa_t1_ji_s;
    CcsdPinnedBuf<double> h_qma_stage, h_qab_stage;
    CcsdPinnedBuf<double> h_qk_stage, h_qk_ji_stage, h_qa_stage, h_qa_ji_stage;

    // Cumulative telemetry across LCCSD iterations
    size_t n_t1_ints_calls = 0;
    size_t n_t1_fock_calls = 0;
    size_t n_beta_calls = 0;
    size_t n_ka_calls = 0;
    double t_t1_ints_s = 0.0;
    double t_t1_fock_s = 0.0;
    double t_beta_s = 0.0;
    double t_ka_s = 0.0;

    void ensure_lccsd_static() {
        if (lccsd_static_uploaded) return;
        if (tot_epno > 0) {
            d_e_pno_strong.ensure(tot_epno, "CCSD state e_pno_strong");
            CHECK_CUDA(cudaMemcpyAsync(d_e_pno_strong.get(), h_e_pno_strong.data(),
                                       tot_epno * sizeof(double), cudaMemcpyHostToDevice, stream_handle));
        }
        if (!h_fab_spans.empty()) {
            d_fab_spans.ensure(h_fab_spans.size(), "CCSD state fab_spans");
            CHECK_CUDA(cudaMemcpyAsync(d_fab_spans.get(), h_fab_spans.data(),
                                       h_fab_spans.size() * sizeof(CcsdFabInitSpan), cudaMemcpyHostToDevice, stream_handle));
        }
        if (q_resident) {
            if (tot_qk > 0) d_i_Qk_t1.ensure(tot_qk, "CCSD state i_Qk_t1");
            if (tot_qa > 0) d_i_Qa_t1.ensure(tot_qa, "CCSD state i_Qa_t1");
            const size_t max_grp = std::max<size_t>(1, 3 * strong_pairs.size());
            d_grp_A.ensure(max_grp, "CCSD state d_grp_A");
            d_grp_B.ensure(max_grp, "CCSD state d_grp_B");
            d_grp_C.ensure(max_grp, "CCSD state d_grp_C");
            d_pack_tasks.ensure(std::max<size_t>(1, 2 * strong_pairs.size()), "CCSD state d_pack_tasks");
        }
        CHECK_CUDA(cudaStreamSynchronize(stream_handle));
        lccsd_static_uploaded = true;
    }

    void upload_tn(const std::vector<SharedMatrix>& T_n_ij) {
        if (tot_tn == 0) return;
        h_tn_all.ensure(tot_tn, "CCSD h_tn_all");
        d_T_n_all.ensure(tot_tn, "CCSD d_T_n_all");
        double* hp = h_tn_all.get();
        const int ns = static_cast<int>(strong_pairs.size());
#pragma omp parallel for schedule(static)
        for (int s = 0; s < ns; ++s) {
            const auto& sp = strong_pairs[s];
            const size_t el = static_cast<size_t>(sp.nlmo) * static_cast<size_t>(sp.npno);
            if (el > 0) {
                std::memcpy(hp + sp.tn_off, T_n_ij[sp.ij]->pointer()[0], el * sizeof(double));
            }
        }
        CHECK_CUDA(cudaMemcpyAsync(d_T_n_all.get(), hp, tot_tn * sizeof(double),
                                   cudaMemcpyHostToDevice, stream_handle));
    }

    void upload_t2(const std::vector<SharedMatrix>& T_iajb) {
        if (tot_t2 == 0) return;
        h_t2_all.ensure(tot_t2, "CCSD h_t2_all");
        d_T_ij_all.ensure(tot_t2, "CCSD d_T_ij_all");
        double* hp = h_t2_all.get();
        const int ns = static_cast<int>(strong_pairs.size());
#pragma omp parallel for schedule(static)
        for (int s = 0; s < ns; ++s) {
            const auto& sp = strong_pairs[s];
            const size_t el = static_cast<size_t>(sp.npno) * static_cast<size_t>(sp.npno);
            if (el > 0) {
                std::memcpy(hp + sp.t2_off, T_iajb[sp.ij]->pointer()[0], el * sizeof(double));
            }
        }
        CHECK_CUDA(cudaMemcpyAsync(d_T_ij_all.get(), hp, tot_t2 * sizeof(double),
                                   cudaMemcpyHostToDevice, stream_handle));
    }

    static SharedMatrix load_qia_disk(int pair_idx, int naux, int nlmo, int npno, const std::shared_ptr<PSIO>& psio) {
        std::stringstream toc_entry;
        toc_entry << "QIA (PNO) " << pair_idx;
        auto q_ov = std::make_shared<Matrix>(toc_entry.str(), naux, nlmo * npno);
        q_ov->load(psio.get(), PSIF_DLPNO_QIA_PNO, psi::Matrix::SubBlocks);
        return q_ov;
    }

    static SharedMatrix load_qab_disk(int pair_idx, int naux, int npno, const std::shared_ptr<PSIO>& psio) {
        std::stringstream toc_entry;
        toc_entry << "QAB (PNO) " << pair_idx;
        auto q_vv = std::make_shared<Matrix>(toc_entry.str(), naux, npno * npno);
        q_vv->load(psio.get(), PSIF_DLPNO_QAB_PNO, psi::Matrix::ThreeIndexLowerTriangle);
        return q_vv;
    }

    void stage_qma_tile(int ij, int q0, int nq, int nlmo, int npno,
                        const std::vector<std::vector<SharedMatrix>>& Qma_ij,
                        const SharedMatrix& qia_disk) {
        const size_t row_el = static_cast<size_t>(nlmo) * static_cast<size_t>(npno);
        const size_t tot_el = static_cast<size_t>(nq) * row_el;
        h_qma_stage.ensure(tot_el, "CCSD h_qma_stage");
        d_qma_s.ensure(tot_el, "CCSD d_qma_s");
        double* hp = h_qma_stage.get();
        if (qia_disk) {
            std::memcpy(hp, qia_disk->pointer()[q0], tot_el * sizeof(double));
        } else {
            const auto& vec = Qma_ij[ij];
#pragma omp parallel for schedule(static) if (nq >= 32)
            for (int ql = 0; ql < nq; ++ql) {
                std::memcpy(hp + static_cast<size_t>(ql) * row_el, vec[q0 + ql]->pointer()[0], row_el * sizeof(double));
            }
        }
        CHECK_CUDA(cudaMemcpyAsync(d_qma_s.get(), hp, tot_el * sizeof(double), cudaMemcpyHostToDevice, stream_handle));
    }

    void stage_qab_tile(int ij, int q0, int nq, int npno,
                        const std::vector<std::vector<SharedMatrix>>& Qab_ij,
                        const SharedMatrix& qab_disk) {
        const size_t row_el = static_cast<size_t>(npno) * static_cast<size_t>(npno);
        const size_t tot_el = static_cast<size_t>(nq) * row_el;
        h_qab_stage.ensure(tot_el, "CCSD h_qab_stage");
        d_qab_s.ensure(tot_el, "CCSD d_qab_s");
        double* hp = h_qab_stage.get();
        if (qab_disk) {
            std::memcpy(hp, qab_disk->pointer()[q0], tot_el * sizeof(double));
        } else {
            const auto& vec = Qab_ij[ij];
#pragma omp parallel for schedule(static) if (nq >= 32)
            for (int ql = 0; ql < nq; ++ql) {
                std::memcpy(hp + static_cast<size_t>(ql) * row_el, vec[q0 + ql]->pointer()[0], row_el * sizeof(double));
            }
        }
        CHECK_CUDA(cudaMemcpyAsync(d_qab_s.get(), hp, tot_el * sizeof(double), cudaMemcpyHostToDevice, stream_handle));
    }

    void release() noexcept {
        d_Qma.reset();
        d_Qab.reset();
        d_i_Qk.reset();
        d_i_Qa.reset();
        d_i_Qk_t1.reset();
        d_i_Qa_t1.reset();
        d_e_pno_strong.reset();
        d_fab_spans.reset();
        d_T_n_all.reset();
        d_T_ij_all.reset();
        d_Fkc_all.reset();
        d_Fab_all.reset();
        d_Fai_all.reset();
        d_beta_all.reset();
        d_KA_all.reset();
        h_tn_all.reset();
        h_t2_all.reset();
        h_fkc_all.reset();
        h_fab_all.reset();
        h_fai_all.reset();
        h_beta_all.reset();
        h_ka_all.reset();
        d_Z.reset();
        d_Zp.reset();
        d_W.reset();
        d_Wp.reset();
        d_Gamma.reset();
        d_X.reset();
        d_Y.reset();
        d_M.reset();
        d_grp_A.reset();
        d_grp_B.reset();
        d_grp_C.reset();
        d_pack_tasks.reset();
        d_qma_s.reset();
        d_qab_s.reset();
        d_qk_s.reset();
        d_qk_ji_s.reset();
        d_qa_s.reset();
        d_qa_ji_s.reset();
        d_qk_t1_s.reset();
        d_qk_t1_ji_s.reset();
        d_qa_t1_s.reset();
        d_qa_t1_ji_s.reset();
        h_qma_stage.reset();
        h_qab_stage.reset();
        h_qk_stage.reset();
        h_qk_ji_stage.reset();
        h_qa_stage.reset();
        h_qa_ji_stage.reset();
        q_resident = false;
        lccsd_static_uploaded = false;
    }
};

DlpnoGpuCcsdState::DlpnoGpuCcsdState() : impl_(std::make_unique<Impl>()) {}
DlpnoGpuCcsdState::~DlpnoGpuCcsdState() noexcept {
    if (impl_) impl_->release();
}

bool DlpnoGpuCcsdState::q_resident() const noexcept { return impl_ && impl_->q_resident; }

void DlpnoGpuCcsdState::release() noexcept {
    if (impl_) impl_->release();
}

void DlpnoGpuCcsdState::t1_ints_gpu(
    const std::vector<SharedMatrix>& T_n_ij,
    const std::vector<std::vector<SharedMatrix>>& Qma_ij,
    const std::vector<std::vector<SharedMatrix>>& Qab_ij,
    const std::vector<SharedMatrix>& i_Qk_ij,
    const std::vector<SharedMatrix>& i_Qa_ij,
    bool write_qia_pno,
    bool write_qab_pno,
    const std::shared_ptr<PSIO>& psio,
    std::vector<SharedMatrix>& i_Qk_t1,
    std::vector<SharedMatrix>& i_Qa_t1) {
    if (!impl_ || impl_->strong_pairs.empty()) return;
    using clock = std::chrono::steady_clock;
    auto t0 = clock::now();

    cuest_common::ensure_cuest_initialized();
    CcsdCublasGuard cublas_guard;
    impl_->ensure_lccsd_static();
    impl_->upload_tn(T_n_ij);

    const double one = 1.0, minus_one = -1.0;

    if (impl_->q_resident) {
        // Pure GPU-resident batched path: zero host allocations, zero D2H, 3 grouped-batched GEMM calls!
        if (impl_->tot_qk > 0) {
            CHECK_CUDA(cudaMemcpyAsync(impl_->d_i_Qk_t1.get(), impl_->d_i_Qk.get(),
                                       impl_->tot_qk * sizeof(double), cudaMemcpyDeviceToDevice, stream_handle));
        }
        if (impl_->tot_qa > 0) {
            CHECK_CUDA(cudaMemcpyAsync(impl_->d_i_Qa_t1.get(), impl_->d_i_Qa.get(),
                                       impl_->tot_qa * sizeof(double), cudaMemcpyDeviceToDevice, stream_handle));
        }

        std::deque<CcsdGroupedPtrHost> keep_alive;
        std::vector<CcsdGemmTask> tasks1, tasks2, tasks3;
        tasks1.reserve(2 * impl_->strong_pairs.size());
        tasks2.reserve(2 * impl_->strong_pairs.size());
        tasks3.reserve(2 * impl_->strong_pairs.size());

        for (const auto& sp : impl_->strong_pairs) {
            if (sp.naux == 0 || sp.nlmo == 0 || sp.npno == 0) continue;
            const double* d_qma = impl_->d_Qma.get() + sp.qma_off;
            const double* d_qab = impl_->d_Qab.get() + sp.qab_off;
            const double* d_tn = impl_->d_T_n_all.get() + sp.tn_off;
            const double* d_ti = d_tn + static_cast<size_t>(sp.i_ij) * sp.npno;
            double* d_qk_ij = impl_->d_i_Qk_t1.get() + sp.qk_ij_off;
            double* d_qa_ij = impl_->d_i_Qa_t1.get() + sp.qa_ij_off;

            // Eq. 91: i_Qk_t1[ij] += Qma * t_i
            tasks1.push_back({CUBLAS_OP_T, CUBLAS_OP_N, sp.naux * sp.nlmo, 1, sp.npno,
                              1.0, 1.0, d_qma, sp.npno, d_ti, sp.npno, d_qk_ij, sp.naux * sp.nlmo});
            // Eq. 92a: i_Qa_t1[ij] -= i_Qk_t1[ij] * T_n
            tasks2.push_back({CUBLAS_OP_N, CUBLAS_OP_N, sp.npno, sp.naux, sp.nlmo,
                              -1.0, 1.0, d_tn, sp.npno, d_qk_ij, sp.nlmo, d_qa_ij, sp.npno});
            // Eq. 92b: i_Qa_t1[ij] += Qab * t_i
            tasks3.push_back({CUBLAS_OP_T, CUBLAS_OP_N, sp.naux * sp.npno, 1, sp.npno,
                              1.0, 1.0, d_qab, sp.npno, d_ti, sp.npno, d_qa_ij, sp.naux * sp.npno});

            if (sp.off_diag) {
                const double* d_tj = d_tn + static_cast<size_t>(sp.j_ij) * sp.npno;
                double* d_qk_ji = impl_->d_i_Qk_t1.get() + sp.qk_ji_off;
                double* d_qa_ji = impl_->d_i_Qa_t1.get() + sp.qa_ji_off;

                tasks1.push_back({CUBLAS_OP_T, CUBLAS_OP_N, sp.naux * sp.nlmo, 1, sp.npno,
                                  1.0, 1.0, d_qma, sp.npno, d_tj, sp.npno, d_qk_ji, sp.naux * sp.nlmo});
                tasks2.push_back({CUBLAS_OP_N, CUBLAS_OP_N, sp.npno, sp.naux, sp.nlmo,
                                  -1.0, 1.0, d_tn, sp.npno, d_qk_ji, sp.nlmo, d_qa_ji, sp.npno});
                tasks3.push_back({CUBLAS_OP_T, CUBLAS_OP_N, sp.naux * sp.npno, 1, sp.npno,
                                  1.0, 1.0, d_qab, sp.npno, d_tj, sp.npno, d_qa_ji, sp.naux * sp.npno});
            }
        }
        ccsd_run_grouped_gemm(tasks1, impl_->d_grp_A, impl_->d_grp_B, impl_->d_grp_C, keep_alive);
        ccsd_run_grouped_gemm(tasks2, impl_->d_grp_A, impl_->d_grp_B, impl_->d_grp_C, keep_alive);
        ccsd_run_grouped_gemm(tasks3, impl_->d_grp_A, impl_->d_grp_B, impl_->d_grp_C, keep_alive);
        CHECK_CUDA(cudaStreamSynchronize(stream_handle));
    } else {
        // Streaming path under tight DLPNO_GPU_MEMORY_MB or disk IO (write_qia_pno / write_qab_pno).
        const size_t scratch_doubles = std::max<size_t>(1ULL << 20, impl_->lccsd_scratch_budget / sizeof(double));
        for (const auto& sp : impl_->strong_pairs) {
            i_Qk_t1[sp.ij] = std::make_shared<Matrix>(sp.naux, sp.nlmo);
            i_Qa_t1[sp.ij] = std::make_shared<Matrix>(sp.naux, sp.npno);
            if (sp.off_diag) {
                i_Qk_t1[sp.ji] = std::make_shared<Matrix>(sp.naux, sp.nlmo);
                i_Qa_t1[sp.ji] = std::make_shared<Matrix>(sp.naux, sp.npno);
            }
            if (sp.naux == 0 || sp.nlmo == 0 || sp.npno == 0) continue;

            SharedMatrix qia_disk = write_qia_pno ? Impl::load_qia_disk(sp.ij, sp.naux, sp.nlmo, sp.npno, psio) : nullptr;
            SharedMatrix qab_disk = write_qab_pno ? Impl::load_qab_disk(sp.ij, sp.naux, sp.npno, psio) : nullptr;

            const size_t n_io_q = static_cast<size_t>(sp.nlmo);
            const size_t n_iv_q = static_cast<size_t>(sp.npno);
            const size_t per_q = static_cast<size_t>(sp.nlmo) * sp.npno + static_cast<size_t>(sp.npno) * sp.npno +
                                 static_cast<size_t>(sp.off_diag ? 2 : 1) * (n_io_q + n_iv_q);
            const int nq_max = static_cast<int>(std::max<size_t>(1, std::min<size_t>(sp.naux, scratch_doubles / std::max<size_t>(1, per_q))));

            const double* d_tn = impl_->d_T_n_all.get() + sp.tn_off;
            const double* d_ti = d_tn + static_cast<size_t>(sp.i_ij) * sp.npno;
            const double* d_tj = sp.off_diag ? (d_tn + static_cast<size_t>(sp.j_ij) * sp.npno) : nullptr;

            for (int q0 = 0; q0 < sp.naux; q0 += nq_max) {
                const int nq = std::min(nq_max, sp.naux - q0);
                const size_t io_el = static_cast<size_t>(nq) * n_io_q;
                const size_t iv_el = static_cast<size_t>(nq) * n_iv_q;

                impl_->stage_qma_tile(sp.ij, q0, nq, sp.nlmo, sp.npno, Qma_ij, qia_disk);
                impl_->stage_qab_tile(sp.ij, q0, nq, sp.npno, Qab_ij, qab_disk);

                impl_->d_qk_t1_s.ensure(io_el, "CCSD stream qk_t1_ij");
                impl_->d_qa_t1_s.ensure(iv_el, "CCSD stream qa_t1_ij");
                impl_->h_qk_stage.ensure(io_el, "CCSD h_qk_stage");
                impl_->h_qa_stage.ensure(iv_el, "CCSD h_qa_stage");
                std::memcpy(impl_->h_qk_stage.get(), i_Qk_ij[sp.ij]->pointer()[q0], io_el * sizeof(double));
                std::memcpy(impl_->h_qa_stage.get(), i_Qa_ij[sp.ij]->pointer()[q0], iv_el * sizeof(double));
                CHECK_CUDA(cudaMemcpyAsync(impl_->d_qk_t1_s.get(), impl_->h_qk_stage.get(), io_el * sizeof(double),
                                           cudaMemcpyHostToDevice, stream_handle));
                CHECK_CUDA(cudaMemcpyAsync(impl_->d_qa_t1_s.get(), impl_->h_qa_stage.get(), iv_el * sizeof(double),
                                           cudaMemcpyHostToDevice, stream_handle));

                CHECK_CUBLAS(cublasDgemv(
                    cublas_handle, CUBLAS_OP_T, sp.npno, nq * sp.nlmo,
                    &one, impl_->d_qma_s.get(), sp.npno, d_ti, 1, &one, impl_->d_qk_t1_s.get(), 1));
                CHECK_CUBLAS(cublasDgemm(
                    cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N,
                    sp.npno, nq, sp.nlmo,
                    &minus_one, d_tn, sp.npno, impl_->d_qk_t1_s.get(), sp.nlmo, &one, impl_->d_qa_t1_s.get(), sp.npno));
                CHECK_CUBLAS(cublasDgemv(
                    cublas_handle, CUBLAS_OP_T, sp.npno, nq * sp.npno,
                    &one, impl_->d_qab_s.get(), sp.npno, d_ti, 1, &one, impl_->d_qa_t1_s.get(), 1));

                CHECK_CUDA(cudaMemcpyAsync(impl_->h_qk_stage.get(), impl_->d_qk_t1_s.get(), io_el * sizeof(double),
                                           cudaMemcpyDeviceToHost, stream_handle));
                CHECK_CUDA(cudaMemcpyAsync(impl_->h_qa_stage.get(), impl_->d_qa_t1_s.get(), iv_el * sizeof(double),
                                           cudaMemcpyDeviceToHost, stream_handle));

                if (sp.off_diag) {
                    impl_->d_qk_t1_ji_s.ensure(io_el, "CCSD stream qk_t1_ji");
                    impl_->d_qa_t1_ji_s.ensure(iv_el, "CCSD stream qa_t1_ji");
                    impl_->h_qk_ji_stage.ensure(io_el, "CCSD h_qk_ji_stage");
                    impl_->h_qa_ji_stage.ensure(iv_el, "CCSD h_qa_ji_stage");
                    std::memcpy(impl_->h_qk_ji_stage.get(), i_Qk_ij[sp.ji]->pointer()[q0], io_el * sizeof(double));
                    std::memcpy(impl_->h_qa_ji_stage.get(), i_Qa_ij[sp.ji]->pointer()[q0], iv_el * sizeof(double));
                    CHECK_CUDA(cudaMemcpyAsync(impl_->d_qk_t1_ji_s.get(), impl_->h_qk_ji_stage.get(), io_el * sizeof(double),
                                               cudaMemcpyHostToDevice, stream_handle));
                    CHECK_CUDA(cudaMemcpyAsync(impl_->d_qa_t1_ji_s.get(), impl_->h_qa_ji_stage.get(), iv_el * sizeof(double),
                                               cudaMemcpyHostToDevice, stream_handle));

                    CHECK_CUBLAS(cublasDgemv(
                        cublas_handle, CUBLAS_OP_T, sp.npno, nq * sp.nlmo,
                        &one, impl_->d_qma_s.get(), sp.npno, d_tj, 1, &one, impl_->d_qk_t1_ji_s.get(), 1));
                    CHECK_CUBLAS(cublasDgemm(
                        cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N,
                        sp.npno, nq, sp.nlmo,
                        &minus_one, d_tn, sp.npno, impl_->d_qk_t1_ji_s.get(), sp.nlmo, &one, impl_->d_qa_t1_ji_s.get(), sp.npno));
                    CHECK_CUBLAS(cublasDgemv(
                        cublas_handle, CUBLAS_OP_T, sp.npno, nq * sp.npno,
                        &one, impl_->d_qab_s.get(), sp.npno, d_tj, 1, &one, impl_->d_qa_t1_ji_s.get(), 1));

                    CHECK_CUDA(cudaMemcpyAsync(impl_->h_qk_ji_stage.get(), impl_->d_qk_t1_ji_s.get(), io_el * sizeof(double),
                                               cudaMemcpyDeviceToHost, stream_handle));
                    CHECK_CUDA(cudaMemcpyAsync(impl_->h_qa_ji_stage.get(), impl_->d_qa_t1_ji_s.get(), iv_el * sizeof(double),
                                               cudaMemcpyDeviceToHost, stream_handle));
                }

                CHECK_CUDA(cudaStreamSynchronize(stream_handle));
                std::memcpy(i_Qk_t1[sp.ij]->pointer()[q0], impl_->h_qk_stage.get(), io_el * sizeof(double));
                std::memcpy(i_Qa_t1[sp.ij]->pointer()[q0], impl_->h_qa_stage.get(), iv_el * sizeof(double));
                if (sp.off_diag) {
                    std::memcpy(i_Qk_t1[sp.ji]->pointer()[q0], impl_->h_qk_ji_stage.get(), io_el * sizeof(double));
                    std::memcpy(i_Qa_t1[sp.ji]->pointer()[q0], impl_->h_qa_ji_stage.get(), iv_el * sizeof(double));
                }
            }
        }
    }

    impl_->n_t1_ints_calls++;
    impl_->t_t1_ints_s += std::chrono::duration<double>(clock::now() - t0).count();
}

void DlpnoGpuCcsdState::t1_fock_q_terms_gpu(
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
    std::vector<SharedMatrix>& Fai_bar) {
    if (!impl_ || impl_->strong_pairs.empty()) return;
    using clock = std::chrono::steady_clock;
    auto t0 = clock::now();

    cuest_common::ensure_cuest_initialized();
    CcsdCublasGuard cublas_guard;
    impl_->ensure_lccsd_static();
    impl_->upload_tn(T_n_ij);

    if (impl_->tot_fkc > 0) {
        impl_->d_Fkc_all.ensure(impl_->tot_fkc, "CCSD d_Fkc_all");
        CHECK_CUDA(cudaMemsetAsync(impl_->d_Fkc_all.get(), 0, impl_->tot_fkc * sizeof(double), stream_handle));
    }
    if (impl_->tot_fab > 0) {
        impl_->d_Fab_all.ensure(impl_->tot_fab, "CCSD d_Fab_all");
        ccsd_init_fab_diag_batch_kernel<<<static_cast<unsigned int>(impl_->strong_pairs.size()), 128, 0, stream_handle>>>(
            static_cast<int>(impl_->strong_pairs.size()), impl_->d_fab_spans.get(),
            impl_->d_e_pno_strong.get(), impl_->d_Fab_all.get());
        CHECK_CUDA(cudaGetLastError());
    }
    if (impl_->tot_fai > 0) {
        impl_->d_Fai_all.ensure(impl_->tot_fai, "CCSD d_Fai_all");
        CHECK_CUDA(cudaMemsetAsync(impl_->d_Fai_all.get(), 0, impl_->tot_fai * sizeof(double), stream_handle));
    }

    const double one = 1.0, two = 2.0, zero = 0.0, minus_one = -1.0;
    const size_t scratch_doubles = std::max<size_t>(1ULL << 20, impl_->lccsd_scratch_budget / sizeof(double));
    const int ns = static_cast<int>(impl_->strong_pairs.size());

    std::deque<CcsdGroupedPtrHost> keep_alive_gemm;
    std::deque<std::vector<CcsdPackTask>> keep_alive_pack;

    if (impl_->q_resident) {
        // Group strong pairs into scratch-bounded batches (4 grouped-batched GEMMs + 1 pack kernel per batch!).
        struct FockBatch {
            std::vector<int> idx;
            std::vector<size_t> gam_off, z_off, w_off;
            size_t tot_gam = 0, tot_z = 0, tot_w = 0;
        };
        std::vector<FockBatch> batches;
        std::vector<int> oversized_pairs;
        size_t max_gam = 0, max_z = 0, max_w = 0;

        FockBatch cur;
        size_t cur_scratch = 0;
        for (int s = 0; s < ns; ++s) {
            const auto& sp = impl_->strong_pairs[s];
            if (sp.naux == 0 || sp.nlmo == 0 || sp.npno == 0) continue;
            const size_t z_el = static_cast<size_t>(sp.naux) * sp.nlmo * sp.nlmo;
            const size_t w_el = static_cast<size_t>(sp.naux) * sp.npno * sp.nlmo;
            const size_t g_el = static_cast<size_t>(sp.naux);
            const size_t need = 2 * z_el + 2 * w_el + g_el;
            if (need > scratch_doubles) {
                oversized_pairs.push_back(s);
                continue;
            }
            if (!cur.idx.empty() && cur_scratch + need > scratch_doubles) {
                max_gam = std::max(max_gam, cur.tot_gam);
                max_z = std::max(max_z, cur.tot_z);
                max_w = std::max(max_w, cur.tot_w);
                batches.push_back(std::move(cur));
                cur = FockBatch{};
                cur_scratch = 0;
            }
            cur.idx.push_back(s);
            cur.gam_off.push_back(cur.tot_gam);
            cur.z_off.push_back(cur.tot_z);
            cur.w_off.push_back(cur.tot_w);
            cur.tot_gam += g_el;
            cur.tot_z += z_el;
            cur.tot_w += w_el;
            cur_scratch += need;
        }
        if (!cur.idx.empty()) {
            max_gam = std::max(max_gam, cur.tot_gam);
            max_z = std::max(max_z, cur.tot_z);
            max_w = std::max(max_w, cur.tot_w);
            batches.push_back(std::move(cur));
        }

        if (max_gam > 0) impl_->d_Gamma.ensure(max_gam, "CCSD d_Gamma");
        if (max_z > 0) {
            impl_->d_Z.ensure(max_z, "CCSD d_Z");
            impl_->d_Zp.ensure(max_z, "CCSD d_Zp");
        }
        if (max_w > 0) {
            impl_->d_W.ensure(max_w, "CCSD d_W");
            impl_->d_Wp.ensure(max_w, "CCSD d_Wp");
        }

        for (const auto& bt : batches) {
            const int nb = static_cast<int>(bt.idx.size());
            std::vector<CcsdGemmTask> t_gam, t_j, t_zw, t_k;
            std::vector<CcsdPackTask> t_pack;
            t_gam.reserve(nb);
            t_j.reserve(3 * nb);
            t_zw.reserve(2 * nb);
            t_k.reserve(3 * nb);
            t_pack.reserve(2 * nb);

            for (int bi = 0; bi < nb; ++bi) {
                const auto& sp = impl_->strong_pairs[bt.idx[bi]];
                const int ov_row = sp.nlmo * sp.npno;
                const int vv_row = sp.npno * sp.npno;
                const int ldp = sp.naux * sp.nlmo;
                const double* d_Ms = impl_->d_Qma.get() + sp.qma_off;
                const double* d_Bs = impl_->d_Qab.get() + sp.qab_off;
                const double* d_t = impl_->d_T_n_all.get() + sp.tn_off;
                double* d_fkc = impl_->d_Fkc_all.get() + sp.fkc_off;
                double* d_fab = impl_->d_Fab_all.get() + sp.fab_off;
                double* d_gam = impl_->d_Gamma.get() + bt.gam_off[bi];
                double* d_Z_s = impl_->d_Z.get() + bt.z_off[bi];
                double* d_Zp_s = impl_->d_Zp.get() + bt.z_off[bi];
                double* d_W_s = impl_->d_W.get() + bt.w_off[bi];
                double* d_Wp_s = impl_->d_Wp.get() + bt.w_off[bi];

                t_gam.push_back({CUBLAS_OP_T, CUBLAS_OP_N, sp.naux, 1, ov_row,
                                 1.0, 0.0, d_Ms, ov_row, d_t, ov_row, d_gam, sp.naux});
                t_j.push_back({CUBLAS_OP_N, CUBLAS_OP_N, ov_row, 1, sp.naux,
                               2.0, 1.0, d_Ms, ov_row, d_gam, sp.naux, d_fkc, ov_row});
                t_j.push_back({CUBLAS_OP_N, CUBLAS_OP_N, vv_row, 1, sp.naux,
                               2.0, 1.0, d_Bs, vv_row, d_gam, sp.naux, d_fab, vv_row});
                t_zw.push_back({CUBLAS_OP_T, CUBLAS_OP_N, sp.nlmo, sp.naux * sp.nlmo, sp.npno,
                                1.0, 0.0, d_t, sp.npno, d_Ms, sp.npno, d_Z_s, sp.nlmo});
                t_zw.push_back({CUBLAS_OP_T, CUBLAS_OP_N, sp.nlmo, sp.naux * sp.npno, sp.npno,
                                1.0, 0.0, d_t, sp.npno, d_Bs, sp.npno, d_W_s, sp.nlmo});
                t_pack.push_back({d_Z_s, d_Zp_s, sp.naux, sp.nlmo, sp.nlmo});
                t_pack.push_back({d_W_s, d_Wp_s, sp.naux, sp.npno, sp.nlmo});
                t_k.push_back({CUBLAS_OP_N, CUBLAS_OP_N, sp.npno, sp.nlmo, ldp,
                               -1.0, 1.0, d_Ms, sp.npno, d_Zp_s, ldp, d_fkc, sp.npno});
                t_k.push_back({CUBLAS_OP_N, CUBLAS_OP_N, sp.npno, sp.npno, ldp,
                               -1.0, 1.0, d_Ms, sp.npno, d_Wp_s, ldp, d_fab, sp.npno});
                if (!sp.off_diag) {
                    const double* d_Qia = impl_->d_i_Qa.get() + sp.qa_ij_off;
                    const double* d_Qik = impl_->d_i_Qk.get() + sp.qk_ij_off;
                    double* d_fai = impl_->d_Fai_all.get() + sp.fai_off;
                    t_j.push_back({CUBLAS_OP_N, CUBLAS_OP_N, sp.npno, 1, sp.naux,
                                   2.0, 1.0, d_Qia, sp.npno, d_gam, sp.naux, d_fai, sp.npno});
                    t_k.push_back({CUBLAS_OP_T, CUBLAS_OP_N, sp.npno, 1, ldp,
                                   -1.0, 1.0, d_Wp_s, ldp, d_Qik, ldp, d_fai, sp.npno});
                }
            }

            ccsd_run_grouped_gemm(t_gam, impl_->d_grp_A, impl_->d_grp_B, impl_->d_grp_C, keep_alive_gemm);
            ccsd_run_grouped_gemm(t_j, impl_->d_grp_A, impl_->d_grp_B, impl_->d_grp_C, keep_alive_gemm);
            ccsd_run_grouped_gemm(t_zw, impl_->d_grp_A, impl_->d_grp_B, impl_->d_grp_C, keep_alive_gemm);
            ccsd_run_batched_pack(t_pack, impl_->d_pack_tasks, keep_alive_pack);
            ccsd_run_grouped_gemm(t_k, impl_->d_grp_A, impl_->d_grp_B, impl_->d_grp_C, keep_alive_gemm);
        }

        // Single-pair q0-tiled fallback if any single huge pair exceeded scratch_doubles.
        for (int s : oversized_pairs) {
            const auto& sp = impl_->strong_pairs[s];
            const size_t ov_row = static_cast<size_t>(sp.nlmo) * static_cast<size_t>(sp.npno);
            const size_t vv_row = static_cast<size_t>(sp.npno) * static_cast<size_t>(sp.npno);
            const size_t oo_row = static_cast<size_t>(sp.nlmo) * static_cast<size_t>(sp.nlmo);
            const size_t per_q = 2 * oo_row + 2 * ov_row + 1;
            const int nq_max = static_cast<int>(std::max<size_t>(1, std::min<size_t>(sp.naux, scratch_doubles / std::max<size_t>(1, per_q))));
            const double* d_t = impl_->d_T_n_all.get() + sp.tn_off;
            double* d_fkc = impl_->d_Fkc_all.get() + sp.fkc_off;
            double* d_fab = impl_->d_Fab_all.get() + sp.fab_off;
            double* d_fai = (!sp.off_diag) ? (impl_->d_Fai_all.get() + sp.fai_off) : nullptr;
            for (int q0 = 0; q0 < sp.naux; q0 += nq_max) {
                const int nq = std::min(nq_max, sp.naux - q0);
                const int ldp = nq * sp.nlmo;
                const double* d_Ms = impl_->d_Qma.get() + sp.qma_off + static_cast<size_t>(q0) * ov_row;
                const double* d_Bs = impl_->d_Qab.get() + sp.qab_off + static_cast<size_t>(q0) * vv_row;
                impl_->d_Gamma.ensure(nq, "CCSD d_Gamma");
                impl_->d_Z.ensure(static_cast<size_t>(nq) * oo_row, "CCSD d_Z");
                impl_->d_Zp.ensure(static_cast<size_t>(nq) * oo_row, "CCSD d_Zp");
                impl_->d_W.ensure(static_cast<size_t>(nq) * ov_row, "CCSD d_W");
                impl_->d_Wp.ensure(static_cast<size_t>(nq) * ov_row, "CCSD d_Wp");
                CHECK_CUBLAS(cublasDgemv(cublas_handle, CUBLAS_OP_T, static_cast<int>(ov_row), nq, &one, d_Ms, static_cast<int>(ov_row), d_t, 1, &zero, impl_->d_Gamma.get(), 1));
                CHECK_CUBLAS(cublasDgemv(cublas_handle, CUBLAS_OP_N, static_cast<int>(ov_row), nq, &two, d_Ms, static_cast<int>(ov_row), impl_->d_Gamma.get(), 1, &one, d_fkc, 1));
                CHECK_CUBLAS(cublasDgemv(cublas_handle, CUBLAS_OP_N, static_cast<int>(vv_row), nq, &two, d_Bs, static_cast<int>(vv_row), impl_->d_Gamma.get(), 1, &one, d_fab, 1));
                CHECK_CUBLAS(cublasDgemm(cublas_handle, CUBLAS_OP_T, CUBLAS_OP_N, sp.nlmo, nq * sp.nlmo, sp.npno, &one, d_t, sp.npno, d_Ms, sp.npno, &zero, impl_->d_Z.get(), sp.nlmo));
                CHECK_CUBLAS(cublasDgemm(cublas_handle, CUBLAS_OP_T, CUBLAS_OP_N, sp.nlmo, nq * sp.npno, sp.npno, &one, d_t, sp.npno, d_Bs, sp.npno, &zero, impl_->d_W.get(), sp.nlmo));
                ccsd_pack_q_outer_to_row_outer_kernel<<<dim3(static_cast<unsigned int>(nq), static_cast<unsigned int>(sp.nlmo), 1), 128, 0, stream_handle>>>(nq, sp.nlmo, sp.nlmo, impl_->d_Z.get(), impl_->d_Zp.get());
                CHECK_CUDA(cudaGetLastError());
                ccsd_pack_q_outer_to_row_outer_kernel<<<dim3(static_cast<unsigned int>(nq), static_cast<unsigned int>(sp.npno), 1), 128, 0, stream_handle>>>(nq, sp.npno, sp.nlmo, impl_->d_W.get(), impl_->d_Wp.get());
                CHECK_CUDA(cudaGetLastError());
                CHECK_CUBLAS(cublasDgemm(cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N, sp.npno, sp.nlmo, ldp, &minus_one, d_Ms, sp.npno, impl_->d_Zp.get(), ldp, &one, d_fkc, sp.npno));
                CHECK_CUBLAS(cublasDgemm(cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N, sp.npno, sp.npno, ldp, &minus_one, d_Ms, sp.npno, impl_->d_Wp.get(), ldp, &one, d_fab, sp.npno));
                if (!sp.off_diag) {
                    const double* d_Qia = impl_->d_i_Qa.get() + sp.qa_ij_off + static_cast<size_t>(q0) * sp.npno;
                    const double* d_Qik = impl_->d_i_Qk.get() + sp.qk_ij_off + static_cast<size_t>(q0) * sp.nlmo;
                    CHECK_CUBLAS(cublasDgemv(cublas_handle, CUBLAS_OP_N, sp.npno, nq, &two, d_Qia, sp.npno, impl_->d_Gamma.get(), 1, &one, d_fai, 1));
                    CHECK_CUBLAS(cublasDgemv(cublas_handle, CUBLAS_OP_T, ldp, sp.npno, &minus_one, impl_->d_Wp.get(), ldp, d_Qik, 1, &one, d_fai, 1));
                }
            }
        }
    } else {
        for (const auto& sp : impl_->strong_pairs) {
            if (sp.naux == 0 || sp.nlmo == 0 || sp.npno == 0) continue;

            const size_t ov_row = static_cast<size_t>(sp.nlmo) * static_cast<size_t>(sp.npno);
            const size_t vv_row = static_cast<size_t>(sp.npno) * static_cast<size_t>(sp.npno);
            const size_t oo_row = static_cast<size_t>(sp.nlmo) * static_cast<size_t>(sp.nlmo);
            const size_t per_q = 2 * oo_row + 3 * ov_row + vv_row + 1 + (!sp.off_diag ? (static_cast<size_t>(sp.nlmo) + sp.npno) : 0);
            const int nq_max = static_cast<int>(std::max<size_t>(1, std::min<size_t>(sp.naux, scratch_doubles / std::max<size_t>(1, per_q))));

            SharedMatrix qia_disk = write_qia_pno ? Impl::load_qia_disk(sp.ij, sp.naux, sp.nlmo, sp.npno, psio) : nullptr;
            SharedMatrix qab_disk = write_qab_pno ? Impl::load_qab_disk(sp.ij, sp.naux, sp.npno, psio) : nullptr;

            const double* d_t = impl_->d_T_n_all.get() + sp.tn_off;
            double* d_fkc = impl_->d_Fkc_all.get() + sp.fkc_off;
            double* d_fab = impl_->d_Fab_all.get() + sp.fab_off;
            double* d_fai = (!sp.off_diag) ? (impl_->d_Fai_all.get() + sp.fai_off) : nullptr;

            for (int q0 = 0; q0 < sp.naux; q0 += nq_max) {
                const int nq = std::min(nq_max, sp.naux - q0);
                const int ldp = nq * sp.nlmo;
                impl_->stage_qma_tile(sp.ij, q0, nq, sp.nlmo, sp.npno, Qma_ij, qia_disk);
                impl_->stage_qab_tile(sp.ij, q0, nq, sp.npno, Qab_ij, qab_disk);
                const double* d_Ms = impl_->d_qma_s.get();
                const double* d_Bs = impl_->d_qab_s.get();
                const double* d_Qia = nullptr;
                const double* d_Qik = nullptr;
                if (!sp.off_diag) {
                    const size_t io_el = static_cast<size_t>(nq) * sp.nlmo;
                    const size_t iv_el = static_cast<size_t>(nq) * sp.npno;
                    impl_->h_qk_stage.ensure(io_el, "CCSD fock h_qk_stage");
                    impl_->h_qa_stage.ensure(iv_el, "CCSD fock h_qa_stage");
                    impl_->d_qk_s.ensure(io_el, "CCSD fock d_qk_s");
                    impl_->d_qa_s.ensure(iv_el, "CCSD fock d_qa_s");
                    std::memcpy(impl_->h_qk_stage.get(), i_Qk_ij[sp.ij]->pointer()[q0], io_el * sizeof(double));
                    std::memcpy(impl_->h_qa_stage.get(), i_Qa_ij[sp.ij]->pointer()[q0], iv_el * sizeof(double));
                    CHECK_CUDA(cudaMemcpyAsync(impl_->d_qk_s.get(), impl_->h_qk_stage.get(), io_el * sizeof(double),
                                               cudaMemcpyHostToDevice, stream_handle));
                    CHECK_CUDA(cudaMemcpyAsync(impl_->d_qa_s.get(), impl_->h_qa_stage.get(), iv_el * sizeof(double),
                                               cudaMemcpyHostToDevice, stream_handle));
                    d_Qik = impl_->d_qk_s.get();
                    d_Qia = impl_->d_qa_s.get();
                }

                impl_->d_Gamma.ensure(nq, "CCSD d_Gamma");
                impl_->d_Z.ensure(static_cast<size_t>(nq) * oo_row, "CCSD d_Z");
                impl_->d_Zp.ensure(static_cast<size_t>(nq) * oo_row, "CCSD d_Zp");
                impl_->d_W.ensure(static_cast<size_t>(nq) * ov_row, "CCSD d_W");
                impl_->d_Wp.ensure(static_cast<size_t>(nq) * ov_row, "CCSD d_Wp");

                CHECK_CUBLAS(cublasDgemv(cublas_handle, CUBLAS_OP_T, static_cast<int>(ov_row), nq, &one, d_Ms, static_cast<int>(ov_row), d_t, 1, &zero, impl_->d_Gamma.get(), 1));
                CHECK_CUBLAS(cublasDgemv(cublas_handle, CUBLAS_OP_N, static_cast<int>(ov_row), nq, &two, d_Ms, static_cast<int>(ov_row), impl_->d_Gamma.get(), 1, &one, d_fkc, 1));
                CHECK_CUBLAS(cublasDgemv(cublas_handle, CUBLAS_OP_N, static_cast<int>(vv_row), nq, &two, d_Bs, static_cast<int>(vv_row), impl_->d_Gamma.get(), 1, &one, d_fab, 1));
                CHECK_CUBLAS(cublasDgemm(cublas_handle, CUBLAS_OP_T, CUBLAS_OP_N, sp.nlmo, nq * sp.nlmo, sp.npno, &one, d_t, sp.npno, d_Ms, sp.npno, &zero, impl_->d_Z.get(), sp.nlmo));
                CHECK_CUBLAS(cublasDgemm(cublas_handle, CUBLAS_OP_T, CUBLAS_OP_N, sp.nlmo, nq * sp.npno, sp.npno, &one, d_t, sp.npno, d_Bs, sp.npno, &zero, impl_->d_W.get(), sp.nlmo));
                ccsd_pack_q_outer_to_row_outer_kernel<<<dim3(static_cast<unsigned int>(nq), static_cast<unsigned int>(sp.nlmo), 1), 128, 0, stream_handle>>>(nq, sp.nlmo, sp.nlmo, impl_->d_Z.get(), impl_->d_Zp.get());
                CHECK_CUDA(cudaGetLastError());
                ccsd_pack_q_outer_to_row_outer_kernel<<<dim3(static_cast<unsigned int>(nq), static_cast<unsigned int>(sp.npno), 1), 128, 0, stream_handle>>>(nq, sp.npno, sp.nlmo, impl_->d_W.get(), impl_->d_Wp.get());
                CHECK_CUDA(cudaGetLastError());
                CHECK_CUBLAS(cublasDgemm(cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N, sp.npno, sp.nlmo, ldp, &minus_one, d_Ms, sp.npno, impl_->d_Zp.get(), ldp, &one, d_fkc, sp.npno));
                CHECK_CUBLAS(cublasDgemm(cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N, sp.npno, sp.npno, ldp, &minus_one, d_Ms, sp.npno, impl_->d_Wp.get(), ldp, &one, d_fab, sp.npno));
                if (!sp.off_diag) {
                    CHECK_CUBLAS(cublasDgemv(cublas_handle, CUBLAS_OP_N, sp.npno, nq, &two, d_Qia, sp.npno, impl_->d_Gamma.get(), 1, &one, d_fai, 1));
                    CHECK_CUBLAS(cublasDgemv(cublas_handle, CUBLAS_OP_T, ldp, sp.npno, &minus_one, impl_->d_Wp.get(), ldp, d_Qik, 1, &one, d_fai, 1));
                }
                CHECK_CUDA(cudaStreamSynchronize(stream_handle));
            }
        }
    }

    if (impl_->tot_fkc > 0) {
        impl_->h_fkc_all.ensure(impl_->tot_fkc, "CCSD h_fkc_all");
        CHECK_CUDA(cudaMemcpyAsync(impl_->h_fkc_all.get(), impl_->d_Fkc_all.get(),
                                   impl_->tot_fkc * sizeof(double), cudaMemcpyDeviceToHost, stream_handle));
    }
    if (impl_->tot_fab > 0) {
        impl_->h_fab_all.ensure(impl_->tot_fab, "CCSD h_fab_all");
        CHECK_CUDA(cudaMemcpyAsync(impl_->h_fab_all.get(), impl_->d_Fab_all.get(),
                                   impl_->tot_fab * sizeof(double), cudaMemcpyDeviceToHost, stream_handle));
    }
    if (impl_->tot_fai > 0) {
        impl_->h_fai_all.ensure(impl_->tot_fai, "CCSD h_fai_all");
        CHECK_CUDA(cudaMemcpyAsync(impl_->h_fai_all.get(), impl_->d_Fai_all.get(),
                                   impl_->tot_fai * sizeof(double), cudaMemcpyDeviceToHost, stream_handle));
    }
    CHECK_CUDA(cudaStreamSynchronize(stream_handle));

#pragma omp parallel for schedule(static)
    for (int s = 0; s < ns; ++s) {
        const auto& sp = impl_->strong_pairs[s];
        Fkc_bar[sp.ij] = std::make_shared<Matrix>(sp.nlmo, sp.npno);
        Fab_bar[sp.ij] = std::make_shared<Matrix>(sp.npno, sp.npno);
        const size_t fkc_el = static_cast<size_t>(sp.nlmo) * static_cast<size_t>(sp.npno);
        const size_t fab_el = static_cast<size_t>(sp.npno) * static_cast<size_t>(sp.npno);
        if (fkc_el > 0) {
            std::memcpy(Fkc_bar[sp.ij]->pointer()[0], impl_->h_fkc_all.get() + sp.fkc_off, fkc_el * sizeof(double));
        }
        if (fab_el > 0) {
            std::memcpy(Fab_bar[sp.ij]->pointer()[0], impl_->h_fab_all.get() + sp.fab_off, fab_el * sizeof(double));
        }
        if (!sp.off_diag) {
            Fai_bar[sp.i] = std::make_shared<Matrix>(sp.npno, 1);
            if (sp.npno > 0) {
                std::memcpy(Fai_bar[sp.i]->pointer()[0], impl_->h_fai_all.get() + sp.fai_off,
                            static_cast<size_t>(sp.npno) * sizeof(double));
            }
        }
    }

    impl_->n_t1_fock_calls++;
    impl_->t_t1_fock_s += std::chrono::duration<double>(clock::now() - t0).count();
}

void DlpnoGpuCcsdState::compute_beta_gpu(
    const std::vector<SharedMatrix>& T_iajb,
    const std::vector<std::vector<SharedMatrix>>& Qma_ij,
    bool write_qia_pno,
    const std::shared_ptr<PSIO>& psio,
    const std::vector<SharedMatrix>& i_Qk_t1,
    std::vector<SharedMatrix>& beta_out) {
    if (!impl_ || impl_->strong_pairs.empty()) return;
    using clock = std::chrono::steady_clock;
    auto t0 = clock::now();

    cuest_common::ensure_cuest_initialized();
    CcsdCublasGuard cublas_guard;
    impl_->ensure_lccsd_static();
    impl_->upload_t2(T_iajb);

    if (impl_->tot_beta > 0) {
        impl_->d_beta_all.ensure(impl_->tot_beta, "CCSD d_beta_all");
        CHECK_CUDA(cudaMemsetAsync(impl_->d_beta_all.get(), 0, impl_->tot_beta * sizeof(double), stream_handle));
    }

    const double one = 1.0, zero = 0.0;
    const size_t scratch_doubles = std::max<size_t>(1ULL << 20, impl_->lccsd_scratch_budget / sizeof(double));
    const int ns = static_cast<int>(impl_->strong_pairs.size());

    std::deque<CcsdGroupedPtrHost> keep_alive_gemm;
    std::deque<std::vector<CcsdPackTask>> keep_alive_pack;

    if (impl_->q_resident) {
        // Jiang Eq. 82a: ALL strong pairs in ONE grouped-batched GEMM!
        std::vector<CcsdGemmTask> t_82a;
        t_82a.reserve(ns);
        for (int s = 0; s < ns; ++s) {
            const auto& sp = impl_->strong_pairs[s];
            if (sp.naux == 0 || sp.nlmo == 0) continue;
            t_82a.push_back({CUBLAS_OP_N, CUBLAS_OP_T, sp.nlmo, sp.nlmo, sp.naux,
                             1.0, 0.0, impl_->d_i_Qk_t1.get() + sp.qk_ji_off, sp.nlmo,
                             impl_->d_i_Qk_t1.get() + sp.qk_ij_off, sp.nlmo,
                             impl_->d_beta_all.get() + sp.beta_off, sp.nlmo});
        }
        ccsd_run_grouped_gemm(t_82a, impl_->d_grp_A, impl_->d_grp_B, impl_->d_grp_C, keep_alive_gemm);

        // Jiang Eq. 82b: batch strong pairs fitting X + Y inside scratch_doubles!
        struct BetaBatch {
            std::vector<int> idx;
            std::vector<size_t> xy_off;
            size_t tot_xy = 0;
        };
        std::vector<BetaBatch> batches;
        std::vector<int> oversized;
        size_t max_xy = 0;
        BetaBatch cur;
        for (int s = 0; s < ns; ++s) {
            const auto& sp = impl_->strong_pairs[s];
            if (sp.naux == 0 || sp.nlmo == 0 || sp.npno == 0) continue;
            const size_t xy_el = static_cast<size_t>(sp.naux) * sp.nlmo * sp.npno;
            if (2 * xy_el > scratch_doubles) {
                oversized.push_back(s);
                continue;
            }
            if (!cur.idx.empty() && 2 * (cur.tot_xy + xy_el) > scratch_doubles) {
                max_xy = std::max(max_xy, cur.tot_xy);
                batches.push_back(std::move(cur));
                cur = BetaBatch{};
            }
            cur.idx.push_back(s);
            cur.xy_off.push_back(cur.tot_xy);
            cur.tot_xy += xy_el;
        }
        if (!cur.idx.empty()) {
            max_xy = std::max(max_xy, cur.tot_xy);
            batches.push_back(std::move(cur));
        }

        if (max_xy > 0) {
            impl_->d_X.ensure(max_xy, "CCSD beta d_X");
            impl_->d_Y.ensure(max_xy, "CCSD beta d_Y");
        }

        for (const auto& bt : batches) {
            const int nb = static_cast<int>(bt.idx.size());
            std::vector<CcsdPackTask> t_pack;
            std::vector<CcsdGemmTask> t_y, t_b;
            t_pack.reserve(nb);
            t_y.reserve(nb);
            t_b.reserve(nb);
            for (int bi = 0; bi < nb; ++bi) {
                const auto& sp = impl_->strong_pairs[bt.idx[bi]];
                const int ld = sp.naux * sp.npno;
                double* d_X_s = impl_->d_X.get() + bt.xy_off[bi];
                double* d_Y_s = impl_->d_Y.get() + bt.xy_off[bi];
                const double* d_tij = impl_->d_T_ij_all.get() + sp.t2_off;
                double* d_beta = impl_->d_beta_all.get() + sp.beta_off;

                t_pack.push_back({impl_->d_Qma.get() + sp.qma_off, d_X_s, sp.naux, sp.nlmo, sp.npno});
                t_y.push_back({CUBLAS_OP_N, CUBLAS_OP_N, sp.npno, sp.nlmo * sp.naux, sp.npno,
                               1.0, 0.0, d_tij, sp.npno, d_X_s, sp.npno, d_Y_s, sp.npno});
                t_b.push_back({CUBLAS_OP_T, CUBLAS_OP_N, sp.nlmo, sp.nlmo, ld,
                               1.0, 1.0, d_X_s, ld, d_Y_s, ld, d_beta, sp.nlmo});
            }
            ccsd_run_batched_pack(t_pack, impl_->d_pack_tasks, keep_alive_pack);
            ccsd_run_grouped_gemm(t_y, impl_->d_grp_A, impl_->d_grp_B, impl_->d_grp_C, keep_alive_gemm);
            ccsd_run_grouped_gemm(t_b, impl_->d_grp_A, impl_->d_grp_B, impl_->d_grp_C, keep_alive_gemm);
        }

        for (int s : oversized) {
            const auto& sp = impl_->strong_pairs[s];
            const double* d_tij = impl_->d_T_ij_all.get() + sp.t2_off;
            double* d_beta = impl_->d_beta_all.get() + sp.beta_off;
            const size_t ov_row = static_cast<size_t>(sp.nlmo) * static_cast<size_t>(sp.npno);
            const int nq_max = static_cast<int>(std::max<size_t>(1, std::min<size_t>(sp.naux, scratch_doubles / std::max<size_t>(1, 2 * ov_row))));
            for (int q0 = 0; q0 < sp.naux; q0 += nq_max) {
                const int nq = std::min(nq_max, sp.naux - q0);
                const int ld = nq * sp.npno;
                const size_t xy_el = static_cast<size_t>(sp.nlmo) * static_cast<size_t>(ld);
                impl_->d_X.ensure(xy_el, "CCSD beta d_X");
                impl_->d_Y.ensure(xy_el, "CCSD beta d_Y");
                const double* d_qma = impl_->d_Qma.get() + sp.qma_off + static_cast<size_t>(q0) * ov_row;
                ccsd_pack_q_outer_to_row_outer_kernel<<<dim3(static_cast<unsigned int>(nq), static_cast<unsigned int>(sp.nlmo), 1), 128, 0, stream_handle>>>(nq, sp.nlmo, sp.npno, d_qma, impl_->d_X.get());
                CHECK_CUDA(cudaGetLastError());
                CHECK_CUBLAS(cublasDgemm(cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N, sp.npno, sp.nlmo * nq, sp.npno, &one, d_tij, sp.npno, impl_->d_X.get(), sp.npno, &zero, impl_->d_Y.get(), sp.npno));
                CHECK_CUBLAS(cublasDgemm(cublas_handle, CUBLAS_OP_T, CUBLAS_OP_N, sp.nlmo, sp.nlmo, ld, &one, impl_->d_X.get(), ld, impl_->d_Y.get(), ld, &one, d_beta, sp.nlmo));
            }
        }
    } else {
        for (const auto& sp : impl_->strong_pairs) {
            if (sp.naux == 0 || sp.nlmo == 0) continue;
            double* d_beta = impl_->d_beta_all.get() + sp.beta_off;
            SharedMatrix qia_disk = (sp.npno > 0 && write_qia_pno)
                                        ? Impl::load_qia_disk(sp.ij, sp.naux, sp.nlmo, sp.npno, psio)
                                        : nullptr;
            const size_t ov_row = static_cast<size_t>(sp.nlmo) * static_cast<size_t>(sp.npno);
            const size_t per_q = 3 * ov_row + static_cast<size_t>(sp.off_diag ? 2 : 1) * sp.nlmo;
            const int nq_max = static_cast<int>(std::max<size_t>(1, std::min<size_t>(sp.naux, scratch_doubles / std::max<size_t>(1, per_q))));
            const double* d_tij = (sp.npno > 0) ? (impl_->d_T_ij_all.get() + sp.t2_off) : nullptr;

            for (int q0 = 0; q0 < sp.naux; q0 += nq_max) {
                const int nq = std::min(nq_max, sp.naux - q0);
                const size_t io_el = static_cast<size_t>(nq) * sp.nlmo;
                impl_->h_qk_stage.ensure(io_el, "CCSD beta h_qk_stage");
                impl_->d_qk_s.ensure(io_el, "CCSD beta d_qk_s");
                std::memcpy(impl_->h_qk_stage.get(), i_Qk_t1[sp.ij]->pointer()[q0], io_el * sizeof(double));
                CHECK_CUDA(cudaMemcpyAsync(impl_->d_qk_s.get(), impl_->h_qk_stage.get(), io_el * sizeof(double),
                                           cudaMemcpyHostToDevice, stream_handle));
                const double* d_qk_ji = impl_->d_qk_s.get();
                if (sp.off_diag) {
                    impl_->h_qk_ji_stage.ensure(io_el, "CCSD beta h_qk_ji_stage");
                    impl_->d_qk_ji_s.ensure(io_el, "CCSD beta d_qk_ji_s");
                    std::memcpy(impl_->h_qk_ji_stage.get(), i_Qk_t1[sp.ji]->pointer()[q0], io_el * sizeof(double));
                    CHECK_CUDA(cudaMemcpyAsync(impl_->d_qk_ji_s.get(), impl_->h_qk_ji_stage.get(), io_el * sizeof(double),
                                               cudaMemcpyHostToDevice, stream_handle));
                    d_qk_ji = impl_->d_qk_ji_s.get();
                }

                CHECK_CUBLAS(cublasDgemm(
                    cublas_handle, CUBLAS_OP_N, CUBLAS_OP_T,
                    sp.nlmo, sp.nlmo, nq,
                    &one, d_qk_ji, sp.nlmo, impl_->d_qk_s.get(), sp.nlmo, &one, d_beta, sp.nlmo));

                if (sp.npno > 0) {
                    const int ld = nq * sp.npno;
                    const size_t xy_el = static_cast<size_t>(sp.nlmo) * static_cast<size_t>(ld);
                    impl_->stage_qma_tile(sp.ij, q0, nq, sp.nlmo, sp.npno, Qma_ij, qia_disk);
                    impl_->d_X.ensure(xy_el, "CCSD beta d_X");
                    impl_->d_Y.ensure(xy_el, "CCSD beta d_Y");

                    ccsd_pack_q_outer_to_row_outer_kernel<<<dim3(static_cast<unsigned int>(nq), static_cast<unsigned int>(sp.nlmo), 1),
                                                            128, 0, stream_handle>>>(
                        nq, sp.nlmo, sp.npno, impl_->d_qma_s.get(), impl_->d_X.get());
                    CHECK_CUDA(cudaGetLastError());

                    CHECK_CUBLAS(cublasDgemm(
                        cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N,
                        sp.npno, sp.nlmo * nq, sp.npno,
                        &one, d_tij, sp.npno, impl_->d_X.get(), sp.npno, &zero, impl_->d_Y.get(), sp.npno));
                    CHECK_CUBLAS(cublasDgemm(
                        cublas_handle, CUBLAS_OP_T, CUBLAS_OP_N,
                        sp.nlmo, sp.nlmo, ld,
                        &one, impl_->d_X.get(), ld, impl_->d_Y.get(), ld, &one, d_beta, sp.nlmo));
                }
                CHECK_CUDA(cudaStreamSynchronize(stream_handle));
            }
        }
    }

    if (impl_->tot_beta > 0) {
        impl_->h_beta_all.ensure(impl_->tot_beta, "CCSD h_beta_all");
        CHECK_CUDA(cudaMemcpyAsync(impl_->h_beta_all.get(), impl_->d_beta_all.get(),
                                   impl_->tot_beta * sizeof(double), cudaMemcpyDeviceToHost, stream_handle));
    }
    CHECK_CUDA(cudaStreamSynchronize(stream_handle));

#pragma omp parallel for schedule(static)
    for (int s = 0; s < ns; ++s) {
        const auto& sp = impl_->strong_pairs[s];
        beta_out[sp.ij] = std::make_shared<Matrix>(sp.nlmo, sp.nlmo);
        const size_t el = static_cast<size_t>(sp.nlmo) * static_cast<size_t>(sp.nlmo);
        if (el > 0) {
            std::memcpy(beta_out[sp.ij]->pointer()[0], impl_->h_beta_all.get() + sp.beta_off, el * sizeof(double));
        }
    }

    impl_->n_beta_calls++;
    impl_->t_beta_s += std::chrono::duration<double>(clock::now() - t0).count();
}

void DlpnoGpuCcsdState::compute_K_and_A_terms_gpu(
    const std::vector<SharedMatrix>& T_n_ij,
    const std::vector<SharedMatrix>& T_iajb,
    const std::vector<std::vector<SharedMatrix>>& Qma_ij,
    const std::vector<std::vector<SharedMatrix>>& Qab_ij,
    bool write_qia_pno,
    bool write_qab_pno,
    const std::shared_ptr<PSIO>& psio,
    const std::vector<SharedMatrix>& i_Qa_t1,
    std::vector<SharedMatrix>& KA_out) {
    if (!impl_ || impl_->strong_pairs.empty()) return;
    using clock = std::chrono::steady_clock;
    auto t0 = clock::now();

    cuest_common::ensure_cuest_initialized();
    CcsdCublasGuard cublas_guard;
    impl_->ensure_lccsd_static();
    impl_->upload_tn(T_n_ij);
    impl_->upload_t2(T_iajb);

    if (impl_->tot_ka > 0) {
        impl_->d_KA_all.ensure(impl_->tot_ka, "CCSD d_KA_all");
        CHECK_CUDA(cudaMemsetAsync(impl_->d_KA_all.get(), 0, impl_->tot_ka * sizeof(double), stream_handle));
    }

    const double one = 1.0, zero = 0.0, minus_one = -1.0;
    const size_t scratch_doubles = std::max<size_t>(1ULL << 20, impl_->lccsd_scratch_budget / sizeof(double));
    const int ns = static_cast<int>(impl_->strong_pairs.size());

    std::deque<CcsdGroupedPtrHost> keep_alive_gemm;
    std::deque<std::vector<CcsdPackTask>> keep_alive_pack;

    if (impl_->q_resident) {
        // Jiang Eq. 75: K_ij = i_Qa_t1[ij]^T * i_Qa_t1[ji] for ALL strong pairs in ONE grouped-batched GEMM!
        std::vector<CcsdGemmTask> t_kij;
        t_kij.reserve(ns);
        for (int s = 0; s < ns; ++s) {
            const auto& sp = impl_->strong_pairs[s];
            if (sp.naux == 0 || sp.npno == 0) continue;
            t_kij.push_back({CUBLAS_OP_N, CUBLAS_OP_T, sp.npno, sp.npno, sp.naux,
                             1.0, 0.0, impl_->d_i_Qa_t1.get() + sp.qa_ji_off, sp.npno,
                             impl_->d_i_Qa_t1.get() + sp.qa_ij_off, sp.npno,
                             impl_->d_KA_all.get() + sp.ka_off, sp.npno});
        }
        ccsd_run_grouped_gemm(t_kij, impl_->d_grp_A, impl_->d_grp_B, impl_->d_grp_C, keep_alive_gemm);

        // Jiang Eq. 76 + 93: batch strong pairs fitting X + Y + M inside scratch_doubles!
        struct KABatch {
            std::vector<int> idx;
            std::vector<size_t> xy_off, m_off;
            size_t tot_xy = 0, tot_m = 0;
        };
        std::vector<KABatch> batches;
        std::vector<int> oversized;
        size_t max_xy = 0, max_m = 0;
        KABatch cur;
        for (int s = 0; s < ns; ++s) {
            const auto& sp = impl_->strong_pairs[s];
            if (sp.naux == 0 || sp.npno == 0) continue;
            const size_t xy_el = static_cast<size_t>(sp.naux) * sp.npno * sp.npno;
            const size_t m_el = static_cast<size_t>(sp.naux) * sp.nlmo * sp.npno;
            const size_t need = 2 * xy_el + m_el;
            if (need > scratch_doubles) {
                oversized.push_back(s);
                continue;
            }
            if (!cur.idx.empty() && 2 * (cur.tot_xy + xy_el) + (cur.tot_m + m_el) > scratch_doubles) {
                max_xy = std::max(max_xy, cur.tot_xy);
                max_m = std::max(max_m, cur.tot_m);
                batches.push_back(std::move(cur));
                cur = KABatch{};
            }
            cur.idx.push_back(s);
            cur.xy_off.push_back(cur.tot_xy);
            cur.m_off.push_back(cur.tot_m);
            cur.tot_xy += xy_el;
            cur.tot_m += m_el;
        }
        if (!cur.idx.empty()) {
            max_xy = std::max(max_xy, cur.tot_xy);
            max_m = std::max(max_m, cur.tot_m);
            batches.push_back(std::move(cur));
        }

        if (max_xy > 0) {
            impl_->d_X.ensure(max_xy, "CCSD KA d_X");
            impl_->d_Y.ensure(max_xy, "CCSD KA d_Y");
        }
        if (max_m > 0) {
            impl_->d_M.ensure(max_m, "CCSD KA d_M");
        }

        for (const auto& bt : batches) {
            const int nb = static_cast<int>(bt.idx.size());
            std::vector<CcsdPackTask> t_pack;
            std::vector<CcsdGemmTask> t_dress, t_y, t_a;
            t_pack.reserve(2 * nb);
            t_dress.reserve(nb);
            t_y.reserve(nb);
            t_a.reserve(nb);

            for (int bi = 0; bi < nb; ++bi) {
                const auto& sp = impl_->strong_pairs[bt.idx[bi]];
                const int ld = sp.naux * sp.npno;
                double* d_X_s = impl_->d_X.get() + bt.xy_off[bi];
                double* d_Y_s = impl_->d_Y.get() + bt.xy_off[bi];
                double* d_M_s = impl_->d_M.get() + bt.m_off[bi];
                const double* d_tn = impl_->d_T_n_all.get() + sp.tn_off;
                const double* d_tij = impl_->d_T_ij_all.get() + sp.t2_off;
                double* d_ka = impl_->d_KA_all.get() + sp.ka_off;

                t_pack.push_back({impl_->d_Qab.get() + sp.qab_off, d_X_s, sp.naux, sp.npno, sp.npno});
                if (sp.nlmo > 0) {
                    t_pack.push_back({impl_->d_Qma.get() + sp.qma_off, d_M_s, sp.naux, sp.nlmo, sp.npno});
                    t_dress.push_back({CUBLAS_OP_N, CUBLAS_OP_T, ld, sp.npno, sp.nlmo,
                                       -1.0, 1.0, d_M_s, ld, d_tn, sp.npno, d_X_s, ld});
                }
                t_y.push_back({CUBLAS_OP_N, CUBLAS_OP_N, sp.npno, sp.npno * sp.naux, sp.npno,
                               1.0, 0.0, d_tij, sp.npno, d_X_s, sp.npno, d_Y_s, sp.npno});
                t_a.push_back({CUBLAS_OP_T, CUBLAS_OP_N, sp.npno, sp.npno, ld,
                               1.0, 1.0, d_X_s, ld, d_Y_s, ld, d_ka, sp.npno});
            }
            ccsd_run_batched_pack(t_pack, impl_->d_pack_tasks, keep_alive_pack);
            ccsd_run_grouped_gemm(t_dress, impl_->d_grp_A, impl_->d_grp_B, impl_->d_grp_C, keep_alive_gemm);
            ccsd_run_grouped_gemm(t_y, impl_->d_grp_A, impl_->d_grp_B, impl_->d_grp_C, keep_alive_gemm);
            ccsd_run_grouped_gemm(t_a, impl_->d_grp_A, impl_->d_grp_B, impl_->d_grp_C, keep_alive_gemm);
        }

        for (int s : oversized) {
            const auto& sp = impl_->strong_pairs[s];
            double* d_ka = impl_->d_KA_all.get() + sp.ka_off;
            const double* d_tn = impl_->d_T_n_all.get() + sp.tn_off;
            const double* d_tij = impl_->d_T_ij_all.get() + sp.t2_off;
            const size_t ov_row = static_cast<size_t>(sp.nlmo) * static_cast<size_t>(sp.npno);
            const size_t vv_row = static_cast<size_t>(sp.npno) * static_cast<size_t>(sp.npno);
            const size_t per_q = 2 * vv_row + ov_row;
            const int nq_max = static_cast<int>(std::max<size_t>(1, std::min<size_t>(sp.naux, scratch_doubles / std::max<size_t>(1, per_q))));
            for (int q0 = 0; q0 < sp.naux; q0 += nq_max) {
                const int nq = std::min(nq_max, sp.naux - q0);
                const int ld = nq * sp.npno;
                const size_t xy_el = static_cast<size_t>(sp.npno) * static_cast<size_t>(ld);
                const size_t m_el = static_cast<size_t>(sp.nlmo) * static_cast<size_t>(ld);
                impl_->d_X.ensure(xy_el, "CCSD KA d_X");
                impl_->d_Y.ensure(xy_el, "CCSD KA d_Y");
                const double* d_qab = impl_->d_Qab.get() + sp.qab_off + static_cast<size_t>(q0) * vv_row;
                ccsd_pack_q_outer_to_row_outer_kernel<<<dim3(static_cast<unsigned int>(nq), static_cast<unsigned int>(sp.npno), 1), 128, 0, stream_handle>>>(nq, sp.npno, sp.npno, d_qab, impl_->d_X.get());
                CHECK_CUDA(cudaGetLastError());
                if (sp.nlmo > 0) {
                    impl_->d_M.ensure(m_el, "CCSD KA d_M");
                    const double* d_qma = impl_->d_Qma.get() + sp.qma_off + static_cast<size_t>(q0) * ov_row;
                    ccsd_pack_q_outer_to_row_outer_kernel<<<dim3(static_cast<unsigned int>(nq), static_cast<unsigned int>(sp.nlmo), 1), 128, 0, stream_handle>>>(nq, sp.nlmo, sp.npno, d_qma, impl_->d_M.get());
                    CHECK_CUDA(cudaGetLastError());
                    CHECK_CUBLAS(cublasDgemm(cublas_handle, CUBLAS_OP_N, CUBLAS_OP_T, ld, sp.npno, sp.nlmo, &minus_one, impl_->d_M.get(), ld, d_tn, sp.npno, &one, impl_->d_X.get(), ld));
                }
                CHECK_CUBLAS(cublasDgemm(cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N, sp.npno, sp.npno * nq, sp.npno, &one, d_tij, sp.npno, impl_->d_X.get(), sp.npno, &zero, impl_->d_Y.get(), sp.npno));
                CHECK_CUBLAS(cublasDgemm(cublas_handle, CUBLAS_OP_T, CUBLAS_OP_N, sp.npno, sp.npno, ld, &one, impl_->d_X.get(), ld, impl_->d_Y.get(), ld, &one, d_ka, sp.npno));
            }
        }
    } else {
        for (const auto& sp : impl_->strong_pairs) {
            if (sp.naux == 0 || sp.npno == 0) continue;

            double* d_ka = impl_->d_KA_all.get() + sp.ka_off;
            const double* d_tn = impl_->d_T_n_all.get() + sp.tn_off;
            const double* d_tij = impl_->d_T_ij_all.get() + sp.t2_off;
            const size_t ov_row = static_cast<size_t>(sp.nlmo) * static_cast<size_t>(sp.npno);
            const size_t vv_row = static_cast<size_t>(sp.npno) * static_cast<size_t>(sp.npno);
            SharedMatrix qia_disk = (sp.nlmo > 0 && write_qia_pno)
                                        ? Impl::load_qia_disk(sp.ij, sp.naux, sp.nlmo, sp.npno, psio)
                                        : nullptr;
            SharedMatrix qab_disk = write_qab_pno ? Impl::load_qab_disk(sp.ij, sp.naux, sp.npno, psio) : nullptr;
            const size_t per_q = 3 * vv_row + 2 * ov_row + static_cast<size_t>(sp.off_diag ? 2 : 1) * sp.npno;
            const int nq_max = static_cast<int>(std::max<size_t>(1, std::min<size_t>(sp.naux, scratch_doubles / std::max<size_t>(1, per_q))));

            for (int q0 = 0; q0 < sp.naux; q0 += nq_max) {
                const int nq = std::min(nq_max, sp.naux - q0);
                const int ld = nq * sp.npno;
                const size_t iv_el = static_cast<size_t>(nq) * sp.npno;
                const size_t xy_el = static_cast<size_t>(sp.npno) * static_cast<size_t>(ld);
                const size_t m_el = static_cast<size_t>(sp.nlmo) * static_cast<size_t>(ld);

                impl_->h_qa_stage.ensure(iv_el, "CCSD KA h_qa_stage");
                impl_->d_qa_s.ensure(iv_el, "CCSD KA d_qa_s");
                std::memcpy(impl_->h_qa_stage.get(), i_Qa_t1[sp.ij]->pointer()[q0], iv_el * sizeof(double));
                CHECK_CUDA(cudaMemcpyAsync(impl_->d_qa_s.get(), impl_->h_qa_stage.get(), iv_el * sizeof(double),
                                           cudaMemcpyHostToDevice, stream_handle));
                const double* d_qa_ji = impl_->d_qa_s.get();
                if (sp.off_diag) {
                    impl_->h_qa_ji_stage.ensure(iv_el, "CCSD KA h_qa_ji_stage");
                    impl_->d_qa_ji_s.ensure(iv_el, "CCSD KA d_qa_ji_s");
                    std::memcpy(impl_->h_qa_ji_stage.get(), i_Qa_t1[sp.ji]->pointer()[q0], iv_el * sizeof(double));
                    CHECK_CUDA(cudaMemcpyAsync(impl_->d_qa_ji_s.get(), impl_->h_qa_ji_stage.get(), iv_el * sizeof(double),
                                               cudaMemcpyHostToDevice, stream_handle));
                    d_qa_ji = impl_->d_qa_ji_s.get();
                }

                CHECK_CUBLAS(cublasDgemm(
                    cublas_handle, CUBLAS_OP_N, CUBLAS_OP_T,
                    sp.npno, sp.npno, nq,
                    &one, d_qa_ji, sp.npno, impl_->d_qa_s.get(), sp.npno, &one, d_ka, sp.npno));

                impl_->stage_qab_tile(sp.ij, q0, nq, sp.npno, Qab_ij, qab_disk);
                impl_->d_X.ensure(xy_el, "CCSD KA d_X");
                impl_->d_Y.ensure(xy_el, "CCSD KA d_Y");

                ccsd_pack_q_outer_to_row_outer_kernel<<<dim3(static_cast<unsigned int>(nq), static_cast<unsigned int>(sp.npno), 1),
                                                        128, 0, stream_handle>>>(
                    nq, sp.npno, sp.npno, impl_->d_qab_s.get(), impl_->d_X.get());
                CHECK_CUDA(cudaGetLastError());

                if (sp.nlmo > 0) {
                    impl_->stage_qma_tile(sp.ij, q0, nq, sp.nlmo, sp.npno, Qma_ij, qia_disk);
                    impl_->d_M.ensure(m_el, "CCSD KA d_M");
                    ccsd_pack_q_outer_to_row_outer_kernel<<<dim3(static_cast<unsigned int>(nq), static_cast<unsigned int>(sp.nlmo), 1),
                                                            128, 0, stream_handle>>>(
                        nq, sp.nlmo, sp.npno, impl_->d_qma_s.get(), impl_->d_M.get());
                    CHECK_CUDA(cudaGetLastError());

                    CHECK_CUBLAS(cublasDgemm(
                        cublas_handle, CUBLAS_OP_N, CUBLAS_OP_T,
                        ld, sp.npno, sp.nlmo,
                        &minus_one, impl_->d_M.get(), ld, d_tn, sp.npno, &one, impl_->d_X.get(), ld));
                }

                CHECK_CUBLAS(cublasDgemm(
                    cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N,
                    sp.npno, sp.npno * nq, sp.npno,
                    &one, d_tij, sp.npno, impl_->d_X.get(), sp.npno, &zero, impl_->d_Y.get(), sp.npno));
                CHECK_CUBLAS(cublasDgemm(
                    cublas_handle, CUBLAS_OP_T, CUBLAS_OP_N,
                    sp.npno, sp.npno, ld,
                    &one, impl_->d_X.get(), ld, impl_->d_Y.get(), ld, &one, d_ka, sp.npno));

                CHECK_CUDA(cudaStreamSynchronize(stream_handle));
            }
        }
    }

    if (impl_->tot_ka > 0) {
        impl_->h_ka_all.ensure(impl_->tot_ka, "CCSD h_ka_all");
        CHECK_CUDA(cudaMemcpyAsync(impl_->h_ka_all.get(), impl_->d_KA_all.get(),
                                   impl_->tot_ka * sizeof(double), cudaMemcpyDeviceToHost, stream_handle));
    }
    CHECK_CUDA(cudaStreamSynchronize(stream_handle));

#pragma omp parallel for schedule(static)
    for (int s = 0; s < ns; ++s) {
        const auto& sp = impl_->strong_pairs[s];
        KA_out[sp.ij] = std::make_shared<Matrix>(sp.npno, sp.npno);
        const size_t el = static_cast<size_t>(sp.npno) * static_cast<size_t>(sp.npno);
        if (el > 0) {
            std::memcpy(KA_out[sp.ij]->pointer()[0], impl_->h_ka_all.get() + sp.ka_off, el * sizeof(double));
        }
    }

    impl_->n_ka_calls++;
    impl_->t_ka_s += std::chrono::duration<double>(clock::now() - t0).count();
}

void DlpnoGpuCcsdState::print_summary() const {
    if (!impl_) return;
    outfile->Printf(
        "\n    cuEST LCCSD Q-tensor summary (%s, strong_upairs=%zu):\n"
        "      t1_ints=%.3fs (%zu), t1_fock_Q=%.3fs (%zu), beta=%.3fs (%zu), K+A=%.3fs (%zu)\n\n",
        impl_->q_resident ? "Q=GPU-resident" : "Q=host/disk-streamed",
        impl_->strong_pairs.size(),
        impl_->t_t1_ints_s, impl_->n_t1_ints_calls,
        impl_->t_t1_fock_s, impl_->n_t1_fock_calls,
        impl_->t_beta_s, impl_->n_beta_calls,
        impl_->t_ka_s, impl_->n_ka_calls);
}

std::vector<int> compute_pno_integrals_gpu_impl(
    DlpnoGpuCcsdIntArgs& args,
    std::unique_ptr<DlpnoGpuCcsdState>& out_state) {
    using clock = std::chrono::steady_clock;
    auto secs_since = [](clock::time_point t0) {
        return std::chrono::duration<double>(clock::now() - t0).count();
    };

    out_state.reset();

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

    // Build persistent LCCSD state metadata for unique strong pairs (i <= j).
    auto state = std::make_unique<DlpnoGpuCcsdState>();
    auto& st = *state->impl_;
    st.naocc = naocc;
    st.n_lmo_pairs = n_lmo_pairs;
    st.pair_to_strong_idx.assign(n_lmo_pairs, -1);
    for (int u = 0; u < n_upairs; ++u) {
        const int ij = unique_pairs[u];
        const int i = args.ij_to_i_j[ij].first;
        const int j = args.ij_to_i_j[ij].second;
        if (args.i_j_to_ij_strong[i][j] == -1) continue;

        const int ji = args.ij_to_ji[ij];
        const bool off_diag = (i != j);
        const int naux_u = static_cast<int>(args.lmopair_to_ribfs[ij].size());
        const int nlmo_u = static_cast<int>(args.lmopair_to_lmos[ij].size());
        const int npno_u = args.n_pno[ij];

        DlpnoGpuCcsdState::Impl::StrongPairMeta sp;
        sp.ij = ij;
        sp.ji = ji;
        sp.i = i;
        sp.j = j;
        sp.i_ij = args.lmopair_to_lmos_dense[ij][i];
        sp.j_ij = args.lmopair_to_lmos_dense[ij][j];
        sp.naux = naux_u;
        sp.nlmo = nlmo_u;
        sp.npno = npno_u;
        sp.off_diag = off_diag;

        const size_t qma_el = static_cast<size_t>(naux_u) * static_cast<size_t>(nlmo_u) * static_cast<size_t>(npno_u);
        const size_t qab_el = static_cast<size_t>(naux_u) * static_cast<size_t>(npno_u) * static_cast<size_t>(npno_u);
        const size_t qk_el = static_cast<size_t>(naux_u) * static_cast<size_t>(nlmo_u);
        const size_t qa_el = static_cast<size_t>(naux_u) * static_cast<size_t>(npno_u);
        const size_t tn_el = static_cast<size_t>(nlmo_u) * static_cast<size_t>(npno_u);
        const size_t t2_el = static_cast<size_t>(npno_u) * static_cast<size_t>(npno_u);
        const size_t oo_el = static_cast<size_t>(nlmo_u) * static_cast<size_t>(nlmo_u);

        sp.qma_off = st.tot_qma;
        st.tot_qma += qma_el;
        sp.qab_off = st.tot_qab;
        st.tot_qab += qab_el;

        sp.qk_ij_off = st.tot_qk;
        st.tot_qk += qk_el;
        sp.qk_ji_off = off_diag ? st.tot_qk : sp.qk_ij_off;
        if (off_diag) st.tot_qk += qk_el;

        sp.qa_ij_off = st.tot_qa;
        st.tot_qa += qa_el;
        sp.qa_ji_off = off_diag ? st.tot_qa : sp.qa_ij_off;
        if (off_diag) st.tot_qa += qa_el;

        sp.tn_off = st.tot_tn;
        st.tot_tn += tn_el;
        sp.t2_off = st.tot_t2;
        st.tot_t2 += t2_el;
        sp.fkc_off = st.tot_fkc;
        st.tot_fkc += tn_el;
        sp.fab_off = st.tot_fab;
        st.tot_fab += t2_el;
        sp.fai_off = (!off_diag) ? st.tot_fai : 0;
        if (!off_diag) st.tot_fai += static_cast<size_t>(npno_u);
        sp.beta_off = st.tot_beta;
        st.tot_beta += oo_el;
        sp.ka_off = st.tot_ka;
        st.tot_ka += t2_el;
        sp.epno_off = st.tot_epno;
        st.tot_epno += static_cast<size_t>(npno_u);

        if (npno_u > 0) {
            const double* ep = args.e_pno[ij]->pointer();
            st.h_e_pno_strong.insert(st.h_e_pno_strong.end(), ep, ep + npno_u);
        }
        st.h_fab_spans.push_back({npno_u, sp.fab_off, sp.epno_off});

        const int sidx = static_cast<int>(st.strong_pairs.size());
        st.strong_pairs.push_back(sp);
        st.pair_to_strong_idx[ij] = sidx;
    }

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

    // 2. Budget partitioning:
    //    (a) Persistent strong-pair Q-tensors for LCCSD (Qma, Qab, i_Qk, i_Qa + i_Qk_t1, i_Qa_t1)
    //    (b) Transient sparse DF inputs (qij, qia, qab + compact uv_map) during integral build
    const size_t q_store_bytes = (st.tot_qma + st.tot_qab + st.tot_qk + st.tot_qa) * sizeof(double);
    const size_t q_lccsd_total_bytes = (st.tot_qma + st.tot_qab + 2 * st.tot_qk + 2 * st.tot_qa) * sizeof(double);
    const size_t small_state_bytes =
        (st.tot_epno + st.tot_tn + st.tot_t2 + st.tot_fkc + st.tot_fab + st.tot_fai + st.tot_beta + st.tot_ka) *
        sizeof(double);

    const size_t rem_after_static = budget - metric_bytes - x_bytes;
    const bool q_resident = !args.write_qia_pno && !args.write_qab_pno &&
                            (q_lccsd_total_bytes + small_state_bytes <= rem_after_static / 2) &&
                            (rem_after_static > q_lccsd_total_bytes + small_state_bytes +
                                                    std::min<size_t>(64ULL << 20, rem_after_static / 4));
    st.q_resident = q_resident;

    if (q_resident) {
        if (st.tot_qma > 0) st.d_Qma.ensure(st.tot_qma, "CCSD state d_Qma");
        if (st.tot_qab > 0) st.d_Qab.ensure(st.tot_qab, "CCSD state d_Qab");
        if (st.tot_qk > 0) {
            st.d_i_Qk.ensure(st.tot_qk, "CCSD state d_i_Qk");
            CHECK_CUDA(cudaMemsetAsync(st.d_i_Qk.get(), 0, st.tot_qk * sizeof(double), stream_handle));
        }
        if (st.tot_qa > 0) {
            st.d_i_Qa.ensure(st.tot_qa, "CCSD state d_i_Qa");
            CHECK_CUDA(cudaMemsetAsync(st.d_i_Qa.get(), 0, st.tot_qa * sizeof(double), stream_handle));
        }
    }

    const size_t lccsd_avail =
        (budget > (q_resident ? q_lccsd_total_bytes : 0) + small_state_bytes)
            ? (budget - (q_resident ? q_lccsd_total_bytes : 0) - small_state_bytes)
            : (16ULL << 20);
    st.lccsd_scratch_budget = std::max<size_t>(8ULL << 20, std::min<size_t>(512ULL << 20, lccsd_avail / 2));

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

    const size_t rem_after_q = rem_after_static - (q_resident ? q_store_bytes : 0);
    const bool df_on_gpu = (df_resident_bytes <= rem_after_q / 2) &&
                           (rem_after_q - df_resident_bytes >= std::min<size_t>(64ULL << 20, rem_after_q / 2));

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

    const size_t work_budget = rem_after_q - (df_on_gpu ? df_resident_bytes : 0);
    const size_t max_L_chunk_bytes = std::min<size_t>(128ULL << 20, work_budget / 4);
    const size_t tile_scratch_budget =
        std::max<size_t>(16ULL << 20, std::min<size_t>(512ULL << 20, (work_budget * 2) / 5));

    // 3. Sort unique pairs by naux_ij ascending for tight batched Cholesky chunks.
    std::vector<int> sorted_upairs = unique_pairs;
    std::sort(sorted_upairs.begin(), sorted_upairs.end(), [&](int a, int b) {
        return args.lmopair_to_ribfs[a].size() < args.lmopair_to_ribfs[b].size();
    });

    // Pre-compute extended PAO domains and ij_in_ext in parallel for all strong unique pairs.
    std::vector<std::vector<int>> u_ext_paos(n_upairs);
    std::vector<std::vector<int>> u_ij_in_ext(n_upairs);
#pragma omp parallel for schedule(dynamic, 1)
    for (int u = 0; u < n_upairs; ++u) {
        const int ij = unique_pairs[u];
        const int i = args.ij_to_i_j[ij].first;
        const int j = args.ij_to_i_j[ij].second;
        if (args.i_j_to_ij_strong[i][j] == -1) continue;
        const auto& pair_paos = args.lmopair_to_paos[ij];
        const auto& pair_lmos = args.lmopair_to_lmos[ij];
        std::vector<int> ext = pair_paos;
        for (int k : pair_lmos) {
            ext = merge_lists(ext, args.lmo_to_paos[k]);
        }
        u_ij_in_ext[u] = index_list(ext, pair_paos);
        u_ext_paos[u] = std::move(ext);
    }

    // Reusable chunk & per-pair GPU & pinned host buffers (pre-sized once -> zero mid-loop cudaFree stalls!).
    CcsdGpuBuf<CcsdMetricPairSpan> d_spans;
    CcsdGpuBuf<int> d_chunk_ribfs;
    CcsdGpuBuf<double> d_L_chunk;
    CcsdGpuBuf<double*> d_L_ptrs;
    CcsdGpuBuf<int> d_potrf_info;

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

    // Pre-size reusable GPU buffers to global maxima across pairs when within work_budget.
    {
        size_t max_naux = 0, max_nlmo = 0, max_npao = 0, max_npao_ext = 0;
        size_t max_n_io = 0, max_n_iv_pao = 0, max_n_iv = 0, max_ov_q = 0, max_vv_q = 0;
        size_t max_k_ov = 0, max_k_io = 0, max_ov_el = 0, max_vvv_el = 0;
        size_t max_np_in = 0, max_np_out = 0, max_np_tasks = 0, max_np_idx = 0;
        size_t max_ov_t1 = 0, max_ov_t2 = 0, max_vv_t1 = 0, max_vv_t2 = 0, max_vv_t3 = 0;
        bool any_off_diag = false;

        for (int u = 0; u < n_upairs; ++u) {
            const int ij = unique_pairs[u];
            const int i = args.ij_to_i_j[ij].first;
            const int j = args.ij_to_i_j[ij].second;
            const bool od = (i != j);
            if (od) any_off_diag = true;
            const bool is_s = (args.i_j_to_ij_strong[i][j] != -1);
            const size_t na = args.lmopair_to_ribfs[ij].size();
            const size_t nl = args.lmopair_to_lmos[ij].size();
            const size_t npa = args.lmopair_to_paos[ij].size();
            const size_t npn = static_cast<size_t>(args.n_pno[ij]);
            if (na == 0 || nl == 0 || npa == 0 || npn == 0) continue;

            max_naux = std::max(max_naux, na);
            max_nlmo = std::max(max_nlmo, nl);
            max_npao = std::max(max_npao, npa);
            max_n_io = std::max(max_n_io, na * nl);
            max_n_iv_pao = std::max(max_n_iv_pao, na * npa);
            max_n_iv = std::max(max_n_iv, na * npn);
            max_ov_el = std::max(max_ov_el, nl * npn);
            max_vvv_el = std::max(max_vvv_el, npn * npn * npn);
            max_ov_q = std::max(max_ov_q, na * nl * npn);
            max_vv_q = std::max(max_vv_q, na * npn * npn);

            if (!is_s) {
                const size_t qb_ov = std::max<size_t>(1, std::min<size_t>(na, tile_scratch_budget / std::max<size_t>(1, nl * npa * sizeof(double))));
                max_ov_t1 = std::max(max_ov_t1, qb_ov * nl * npa);
                const size_t qb_vv = std::max<size_t>(1, std::min<size_t>(na, tile_scratch_budget / std::max<size_t>(1, (npa * npa + npa * npn) * sizeof(double))));
                max_vv_t1 = std::max(max_vv_t1, qb_vv * npa * npa);
                max_vv_t2 = std::max(max_vv_t2, qb_vv * npa * npn);
            } else {
                const size_t npe = u_ext_paos[u].size();
                max_npao_ext = std::max(max_npao_ext, npe);
                max_k_ov = std::max(max_k_ov, nl * npe * npn);
                max_k_io = std::max(max_k_io, nl * npn * npe);
                const size_t qb_ov = std::max<size_t>(1, std::min<size_t>(na, tile_scratch_budget / std::max<size_t>(1, nl * (npe + npa) * sizeof(double))));
                max_ov_t1 = std::max(max_ov_t1, qb_ov * nl * npe);
                max_ov_t2 = std::max(max_ov_t2, qb_ov * nl * npa);
                const size_t qb_vv = std::max<size_t>(1, std::min<size_t>(na, tile_scratch_budget / std::max<size_t>(1, (npa * npe + npn * npe + npn * npa) * sizeof(double))));
                max_vv_t1 = std::max(max_vv_t1, qb_vv * npa * npe);
                max_vv_t2 = std::max(max_vv_t2, qb_vv * npn * npe);
                max_vv_t3 = std::max(max_vv_t3, qb_vv * npn * npa);

                size_t np_in = 0, np_out = 0, np_idx = 0;
                for (int k : args.lmopair_to_lmos[ij]) {
                    const int kj = args.i_j_to_ij[k][j];
                    const size_t npa_k = args.lmopair_to_paos[kj].size();
                    const size_t npn_k = static_cast<size_t>(args.n_pno[kj]);
                    np_in += 2 * npn * npa_k;
                    np_out += 2 * npn * npn_k;
                    np_idx += npa_k;
                    if (od) {
                        const int ik = args.i_j_to_ij[i][k];
                        const size_t npa_ik = args.lmopair_to_paos[ik].size();
                        const size_t npn_ik = static_cast<size_t>(args.n_pno[ik]);
                        np_in += 2 * npn * npa_ik;
                        np_out += 2 * npn * npn_ik;
                        np_idx += npa_ik;
                    }
                }
                max_np_in = std::max(max_np_in, np_in);
                max_np_out = std::max(max_np_out, np_out);
                max_np_idx = std::max(max_np_idx, np_idx);
                max_np_tasks = std::max(max_np_tasks, (od ? 4 : 2) * nl);
            }
        }

        // Dry-run chunk loop to pre-size d_L_chunk once.
        size_t max_L_el = 0, max_chunk_ribfs = 0;
        int dpos = 0;
        while (dpos < n_upairs) {
            const int nf = static_cast<int>(args.lmopair_to_ribfs[sorted_upairs[dpos]].size());
            const int Af = ccsd_quantize_dim(std::max(1, nf));
            int ep = dpos + 1;
            int Ac = Af;
            while (ep < n_upairs) {
                const int Bt = ep - dpos + 1;
                const int At = ccsd_quantize_dim(std::max(1, static_cast<int>(args.lmopair_to_ribfs[sorted_upairs[ep]].size())));
                if (Bt > 64) break;
                if (Bt > 8 && At > (Af * 9) / 8) break;
                if (static_cast<size_t>(Bt) * At * At * sizeof(double) > max_L_chunk_bytes) break;
                Ac = At;
                ++ep;
            }
            const size_t Bc = static_cast<size_t>(ep - dpos);
            max_L_el = std::max(max_L_el, Bc * static_cast<size_t>(Ac) * static_cast<size_t>(Ac));
            size_t cr = 0;
            for (int p = dpos; p < ep; ++p) cr += args.lmopair_to_ribfs[sorted_upairs[p]].size();
            max_chunk_ribfs = std::max(max_chunk_ribfs, cr);
            dpos = ep;
        }

        const size_t mul_od = any_off_diag ? 2 : 1;
        const size_t est_prealloc_bytes =
            (max_L_el + max_naux + mul_od * (2 * max_n_io + max_n_iv_pao + 2 * max_n_iv) +
             max_ov_q + max_vv_q + max_ov_t1 + max_ov_t2 + max_vv_t1 + max_vv_t2 + max_vv_t3 +
             mul_od * (max_k_ov + max_k_io) + max_np_in + max_np_out + (mul_od + 1) * max_ov_el + mul_od * max_vvv_el) *
            sizeof(double);

        d_spans.ensure(64, "CCSD metric spans");
        d_L_ptrs.ensure(64, "CCSD L_ptrs");
        d_potrf_info.ensure(64, "CCSD potrf_info");
        if (max_chunk_ribfs > 0) d_chunk_ribfs.ensure(max_chunk_ribfs, "CCSD chunk ribfs");
        if (max_L_el > 0) d_L_chunk.ensure(max_L_el, "CCSD L_chunk");

        if (est_prealloc_bytes <= (work_budget * 3) / 4) {
            if (df_on_gpu) {
                d_pair_ribfs.ensure(max_naux, "CCSD pair_ribfs");
                d_pair_lmos.ensure(max_nlmo, "CCSD pair_lmos");
                d_pair_paos.ensure(max_npao, "CCSD pair_paos");
                if (max_npao_ext > 0) d_ext_paos.ensure(max_npao_ext, "CCSD ext_paos");
            }
            if (max_npao > 0) d_ij_in_ext.ensure(max_npao, "CCSD ij_in_ext");
            d_B_pair.ensure(max_naux, "CCSD B_pair");
            d_B_io.ensure(max_n_io, "CCSD B_io");
            d_q_iv_pao.ensure(max_n_iv_pao, "CCSD q_iv_pao");
            d_B_iv.ensure(max_n_iv, "CCSD B_iv");
            d_C_io.ensure(max_n_io, "CCSD C_io");
            d_C_iv.ensure(max_n_iv, "CCSD C_iv");
            if (any_off_diag) {
                d_B_jo.ensure(max_n_io, "CCSD B_jo");
                d_q_jv_pao.ensure(max_n_iv_pao, "CCSD q_jv_pao");
                d_B_jv.ensure(max_n_iv, "CCSD B_jv");
                d_C_jo.ensure(max_n_io, "CCSD C_jo");
                d_C_jv.ensure(max_n_iv, "CCSD C_jv");
            }
            d_B_ov.ensure(max_ov_q, "CCSD B_ov");
            d_B_vv.ensure(max_vv_q, "CCSD B_vv");
            d_ov_tile1.ensure(max_ov_t1, "CCSD ov_tile1");
            d_ov_tile2.ensure(max_ov_t2, "CCSD ov_tile2");
            d_vv_tile1.ensure(max_vv_t1, "CCSD vv_tile1");
            d_vv_tile2.ensure(max_vv_t2, "CCSD vv_tile2");
            d_vv_tile3.ensure(max_vv_t3, "CCSD vv_tile3");
            if (max_k_ov > 0) {
                d_K_oviv.ensure(max_k_ov, "CCSD K_oviv");
                d_K_iovv.ensure(max_k_io, "CCSD K_iovv");
                if (any_off_diag) {
                    d_K_ovjv.ensure(max_k_ov, "CCSD K_ovjv");
                    d_K_jovv.ensure(max_k_io, "CCSD K_jovv");
                }
            }
            if (max_np_in > 0) d_nonproj_in.ensure(max_np_in, "CCSD nonproj_in");
            if (max_np_out > 0) d_nonproj_out.ensure(max_np_out, "CCSD nonproj_out");
            if (max_np_idx > 0) d_nonproj_idx.ensure(max_np_idx, "CCSD nonproj_idx");
            if (max_np_tasks > 0) {
                d_np_descs.ensure(max_np_tasks, "CCSD nonproj_descs");
                d_np_A.ensure(max_np_tasks, "CCSD np A ptrs");
                d_np_B.ensure(max_np_tasks, "CCSD np B ptrs");
                d_np_C.ensure(max_np_tasks, "CCSD np C ptrs");
            }
            d_K_mibj_ij.ensure(max_ov_el, "CCSD K_mibj_ij");
            d_J_ijmb.ensure(max_ov_el, "CCSD J_ijmb");
            d_K_ivvv_ij.ensure(max_vvv_el, "CCSD K_ivvv_ij");
            if (any_off_diag) {
                d_K_mibj_ji.ensure(max_ov_el, "CCSD K_mibj_ji");
                d_K_ivvv_ji.ensure(max_vvv_el, "CCSD K_ivvv_ji");
            }
        }
    }

    CcsdPinnedBuf<double> h_stage_in1, h_stage_in2;
    CcsdPinnedBuf<double> h_B_ov_out, h_B_vv_out, h_nonproj_out;
    CcsdPinnedBuf<double> h_K_mibj_ij, h_K_mibj_ji, h_J_ijmb, h_K_ivvv_ij, h_K_ivvv_ji;
    CcsdPinnedBuf<double> h_i_Qk_ij, h_i_Qk_ji, h_i_Qa_ij, h_i_Qa_ji;

    // Chunk-batched D2H output staging when q_resident && df_on_gpu (~9 syncs instead of 366!).
    const bool batch_chunk_d2h = (q_resident && df_on_gpu);
    constexpr size_t CHUNK_D2H_CAP_DOUBLES = 8ULL << 20;  // 64 MiB pinned chunk buffer
    struct NonProjUnpack {
        int target_pair;  // ij or ji
        int k_ij;
        int is_K;         // 0 = J_ikac, 1 = K_iakc
        int npno_k;
        size_t out_off;
    };
    struct PendingPairOut {
        int ij;
        int ji;
        int nlmo_u;
        int npno_u;
        bool off_diag;
        bool is_strong;
        size_t kmibj_ij_off;
        size_t kmibj_ji_off;
        size_t jijmb_off;
        size_t kivvv_ij_off;
        size_t kivvv_ji_off;
        size_t nonproj_base_off;
        std::vector<NonProjUnpack> np_unpack;
    };
    struct PendingPairH2D {
        std::vector<int> ext_paos;
        std::vector<int> ij_in_ext;
        std::vector<int> np_idx;
        std::vector<NonProjGatherDesc> np_descs;
        std::vector<const double*> np_A, np_B;
        std::vector<double*> np_C;
    };
    CcsdPinnedBuf<double> h_chunk_out;
    std::vector<PendingPairOut> pending_out;
    std::deque<PendingPairH2D> pending_h2d;
    size_t chunk_d2h_cur = 0;

    auto flush_chunk_outputs = [&]() {
        if (pending_out.empty() && pending_h2d.empty()) return;
        CHECK_CUDA(cudaStreamSynchronize(stream_handle));
        const int npend = static_cast<int>(pending_out.size());
        const double* buf = h_chunk_out.get();
#pragma omp parallel for schedule(dynamic, 1)
        for (int pi = 0; pi < npend; ++pi) {
            const auto& po = pending_out[pi];
            const size_t ov_el = static_cast<size_t>(po.nlmo_u) * static_cast<size_t>(po.npno_u);
            const size_t vvv_el = static_cast<size_t>(po.npno_u) * static_cast<size_t>(po.npno_u) * static_cast<size_t>(po.npno_u);

            args.K_mibj[po.ij] = std::make_shared<Matrix>(po.nlmo_u, po.npno_u);
            args.J_ijmb[po.ij] = std::make_shared<Matrix>(po.nlmo_u, po.npno_u);
            args.K_ivvv[po.ij] = std::make_shared<Matrix>(po.npno_u, po.npno_u * po.npno_u);
            std::memcpy(args.K_mibj[po.ij]->pointer()[0], buf + po.kmibj_ij_off, ov_el * sizeof(double));
            std::memcpy(args.J_ijmb[po.ij]->pointer()[0], buf + po.jijmb_off, ov_el * sizeof(double));
            std::memcpy(args.K_ivvv[po.ij]->pointer()[0], buf + po.kivvv_ij_off, vvv_el * sizeof(double));

            args.L_mibj[po.ij] = args.K_mibj[po.ij]->clone();
            if (po.off_diag) {
                args.K_mibj[po.ji] = std::make_shared<Matrix>(po.nlmo_u, po.npno_u);
                args.J_ijmb[po.ji] = args.J_ijmb[po.ij];
                args.K_ivvv[po.ji] = std::make_shared<Matrix>(po.npno_u, po.npno_u * po.npno_u);
                std::memcpy(args.K_mibj[po.ji]->pointer()[0], buf + po.kmibj_ji_off, ov_el * sizeof(double));
                std::memcpy(args.K_ivvv[po.ji]->pointer()[0], buf + po.kivvv_ji_off, vvv_el * sizeof(double));

                args.L_mibj[po.ij]->scale(2.0);
                args.L_mibj[po.ij]->subtract(args.K_mibj[po.ji]);
                args.L_mibj[po.ji] = args.K_mibj[po.ji]->clone();
                args.L_mibj[po.ji]->scale(2.0);
                // Match upstream ccsd.cc:2061 parity (subtract L_mibj_[ij]).
                args.L_mibj[po.ji]->subtract(args.L_mibj[po.ij]);
            }
            if (po.is_strong) {
                for (const auto& u : po.np_unpack) {
                    auto mat = std::make_shared<Matrix>(po.npno_u, u.npno_k);
                    const size_t el = static_cast<size_t>(po.npno_u) * static_cast<size_t>(u.npno_k);
                    if (el > 0) {
                        std::memcpy(mat->pointer()[0], buf + po.nonproj_base_off + u.out_off, el * sizeof(double));
                    }
                    if (u.is_K == 0) {
                        args.J_ikac_non_proj[u.target_pair][u.k_ij] = std::move(mat);
                    } else {
                        args.K_iakc_non_proj[u.target_pair][u.k_ij] = std::move(mat);
                    }
                }
            }
        }
        pending_out.clear();
        pending_h2d.clear();
        chunk_d2h_cur = 0;
    };

    // Reusable host vectors for non-batched mode.
    PendingPairH2D single_h2d;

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
        d_spans.ensure(B, "CCSD metric spans");
        d_chunk_ribfs.ensure(std::max<size_t>(1, h_chunk_ribfs.size()), "CCSD chunk ribfs");
        d_L_chunk.ensure(static_cast<size_t>(B) * aa_stride, "CCSD L_chunk");
        d_L_ptrs.ensure(B, "CCSD L_ptrs");
        d_potrf_info.ensure(B, "CCSD potrf_info");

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

            const int upair_idx = pair_to_upair[ij];
            const double* d_L_ij = d_L_chunk.get() + static_cast<size_t>(b) * aa_stride;
            const double* d_X_ij = d_X_pno.get() + u_x_off[upair_idx];

            PendingPairH2D& h2d = batch_chunk_d2h ? pending_h2d.emplace_back() : single_h2d;
            auto& h_np_idx = h2d.np_idx;
            auto& h_np_descs = h2d.np_descs;
            auto& h_np_A = h2d.np_A;
            auto& h_np_B = h2d.np_B;
            auto& h_np_C = h2d.np_C;

            const auto& ext_paos = u_ext_paos[upair_idx];
            const auto& ij_in_ext = u_ij_in_ext[upair_idx];
            const int npao_ext = is_strong ? static_cast<int>(ext_paos.size()) : npao_u;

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

            const size_t total_ov_q = static_cast<size_t>(naux_u) * ov_row_elems;
            const size_t total_vv_q = static_cast<size_t>(naux_u) * vv_row_elems;

            // When q_resident == true, keep strong-pair Q-tensors directly on GPU via D2D copy
            // (eliminating host Qma_ij_/Qab_ij_ allocations and large D2H copies!).
            if (is_strong && q_resident) {
                const auto& sp = st.strong_pairs[st.pair_to_strong_idx[ij]];
                if (total_ov_q > 0) {
                    CHECK_CUDA(cudaMemcpyAsync(st.d_Qma.get() + sp.qma_off, d_B_ov.get(),
                                               total_ov_q * sizeof(double), cudaMemcpyDeviceToDevice, stream_handle));
                }
                if (total_vv_q > 0) {
                    CHECK_CUDA(cudaMemcpyAsync(st.d_Qab.get() + sp.qab_off, d_B_vv.get(),
                                               total_vv_q * sizeof(double), cudaMemcpyDeviceToDevice, stream_handle));
                }
                if (n_io > 0) {
                    CHECK_CUDA(cudaMemcpyAsync(st.d_i_Qk.get() + sp.qk_ij_off, d_B_io.get(),
                                               n_io * sizeof(double), cudaMemcpyDeviceToDevice, stream_handle));
                    if (off_diag) {
                        CHECK_CUDA(cudaMemcpyAsync(st.d_i_Qk.get() + sp.qk_ji_off, d_B_jo.get(),
                                                   n_io * sizeof(double), cudaMemcpyDeviceToDevice, stream_handle));
                    }
                }
                if (n_iv > 0) {
                    CHECK_CUDA(cudaMemcpyAsync(st.d_i_Qa.get() + sp.qa_ij_off, d_B_iv.get(),
                                               n_iv * sizeof(double), cudaMemcpyDeviceToDevice, stream_handle));
                    if (off_diag) {
                        CHECK_CUDA(cudaMemcpyAsync(st.d_i_Qa.get() + sp.qa_ji_off, d_B_jv.get(),
                                                   n_iv * sizeof(double), cudaMemcpyDeviceToDevice, stream_handle));
                    }
                }
            }

            if (batch_chunk_d2h) {
                const size_t pair_d2h_elems =
                    (off_diag ? 2 : 1) * ov_el + ov_el + (off_diag ? 2 : 1) * vvv_el + (is_strong ? np_out_total : 0);
                if (!pending_out.empty() && chunk_d2h_cur + pair_d2h_elems > CHUNK_D2H_CAP_DOUBLES) {
                    flush_chunk_outputs();
                }
                if (chunk_d2h_cur + pair_d2h_elems > h_chunk_out.capacity()) {
                    h_chunk_out.ensure(std::max(CHUNK_D2H_CAP_DOUBLES, chunk_d2h_cur + pair_d2h_elems),
                                       "CCSD h_chunk_out");
                }
                PendingPairOut po;
                po.ij = ij;
                po.ji = ji;
                po.nlmo_u = nlmo_u;
                po.npno_u = npno_u;
                po.off_diag = off_diag;
                po.is_strong = is_strong;
                po.kmibj_ij_off = chunk_d2h_cur;
                chunk_d2h_cur += ov_el;
                po.jijmb_off = chunk_d2h_cur;
                chunk_d2h_cur += ov_el;
                po.kivvv_ij_off = chunk_d2h_cur;
                chunk_d2h_cur += vvv_el;
                po.kmibj_ji_off = off_diag ? chunk_d2h_cur : 0;
                if (off_diag) chunk_d2h_cur += ov_el;
                po.kivvv_ji_off = off_diag ? chunk_d2h_cur : 0;
                if (off_diag) chunk_d2h_cur += vvv_el;
                po.nonproj_base_off = chunk_d2h_cur;
                if (is_strong) chunk_d2h_cur += np_out_total;
                po.np_unpack = std::move(np_unpack);

                double* hbase = h_chunk_out.get();
                CHECK_CUDA(cudaMemcpyAsync(hbase + po.kmibj_ij_off, d_K_mibj_ij.get(), ov_el * sizeof(double), cudaMemcpyDeviceToHost, stream_handle));
                CHECK_CUDA(cudaMemcpyAsync(hbase + po.jijmb_off, d_J_ijmb.get(), ov_el * sizeof(double), cudaMemcpyDeviceToHost, stream_handle));
                CHECK_CUDA(cudaMemcpyAsync(hbase + po.kivvv_ij_off, d_K_ivvv_ij.get(), vvv_el * sizeof(double), cudaMemcpyDeviceToHost, stream_handle));
                if (off_diag) {
                    CHECK_CUDA(cudaMemcpyAsync(hbase + po.kmibj_ji_off, d_K_mibj_ji.get(), ov_el * sizeof(double), cudaMemcpyDeviceToHost, stream_handle));
                    CHECK_CUDA(cudaMemcpyAsync(hbase + po.kivvv_ji_off, d_K_ivvv_ji.get(), vvv_el * sizeof(double), cudaMemcpyDeviceToHost, stream_handle));
                }
                if (is_strong && np_out_total > 0) {
                    CHECK_CUDA(cudaMemcpyAsync(hbase + po.nonproj_base_off, d_nonproj_out.get(),
                                               np_out_total * sizeof(double), cudaMemcpyDeviceToHost, stream_handle));
                }
                pending_out.push_back(std::move(po));
            } else {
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

                if (is_strong) {
                    if (!q_resident) {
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

                    if (!q_resident) {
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
                }
            }

            t_contract_d2h_s += secs_since(tcd0);
        }

        if (batch_chunk_d2h) {
            auto tf0 = clock::now();
            flush_chunk_outputs();
            t_contract_d2h_s += secs_since(tf0);
        }

        pos = end_pos;
    }

    // Defensive fallback safety: if any pair had a non-SPD metric block and q_resident skipped host Q writes,
    // materialize host Q-tensors for all GPU-completed strong pairs before handing off fallback pairs.
    if (!fallback_pairs.empty()) {
        if (q_resident) {
            std::vector<char> is_fb(n_lmo_pairs, 0);
            for (int fb : fallback_pairs) is_fb[fb] = 1;
            for (const auto& sp : st.strong_pairs) {
                if (is_fb[sp.ij] || sp.naux == 0 || sp.nlmo == 0 || sp.npno == 0) continue;
                const size_t n_io = static_cast<size_t>(sp.naux) * sp.nlmo;
                const size_t n_iv = static_cast<size_t>(sp.naux) * sp.npno;
                const size_t ov_row = static_cast<size_t>(sp.nlmo) * sp.npno;
                const size_t vv_row = static_cast<size_t>(sp.npno) * sp.npno;
                const size_t tot_ov = static_cast<size_t>(sp.naux) * ov_row;
                const size_t tot_vv = static_cast<size_t>(sp.naux) * vv_row;
                args.i_Qk_ij[sp.ij] = std::make_shared<Matrix>(sp.naux, sp.nlmo);
                args.i_Qa_ij[sp.ij] = std::make_shared<Matrix>(sp.naux, sp.npno);
                CHECK_CUDA(cudaMemcpy(args.i_Qk_ij[sp.ij]->pointer()[0], st.d_i_Qk.get() + sp.qk_ij_off,
                                      n_io * sizeof(double), cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(args.i_Qa_ij[sp.ij]->pointer()[0], st.d_i_Qa.get() + sp.qa_ij_off,
                                      n_iv * sizeof(double), cudaMemcpyDeviceToHost));
                if (sp.off_diag) {
                    args.i_Qk_ij[sp.ji] = std::make_shared<Matrix>(sp.naux, sp.nlmo);
                    args.i_Qa_ij[sp.ji] = std::make_shared<Matrix>(sp.naux, sp.npno);
                    CHECK_CUDA(cudaMemcpy(args.i_Qk_ij[sp.ji]->pointer()[0], st.d_i_Qk.get() + sp.qk_ji_off,
                                          n_io * sizeof(double), cudaMemcpyDeviceToHost));
                    CHECK_CUDA(cudaMemcpy(args.i_Qa_ij[sp.ji]->pointer()[0], st.d_i_Qa.get() + sp.qa_ji_off,
                                          n_iv * sizeof(double), cudaMemcpyDeviceToHost));
                }
                std::vector<double> h_ov(tot_ov), h_vv(tot_vv);
                CHECK_CUDA(cudaMemcpy(h_ov.data(), st.d_Qma.get() + sp.qma_off, tot_ov * sizeof(double), cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(h_vv.data(), st.d_Qab.get() + sp.qab_off, tot_vv * sizeof(double), cudaMemcpyDeviceToHost));
                args.Qma_ij[sp.ij].resize(sp.naux);
                args.Qab_ij[sp.ij].resize(sp.naux);
                for (int q = 0; q < sp.naux; ++q) {
                    args.Qma_ij[sp.ij][q] = std::make_shared<Matrix>(sp.nlmo, sp.npno);
                    std::memcpy(args.Qma_ij[sp.ij][q]->pointer()[0], h_ov.data() + static_cast<size_t>(q) * ov_row,
                                ov_row * sizeof(double));
                    args.Qab_ij[sp.ij][q] = std::make_shared<Matrix>(sp.npno, sp.npno);
                    std::memcpy(args.Qab_ij[sp.ij][q]->pointer()[0], h_vv.data() + static_cast<size_t>(q) * vv_row,
                                vv_row * sizeof(double));
                }
            }
        }
        state->release();
        state.reset();
    } else {
        out_state = std::move(state);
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
        "      unique_pairs=%d, chol_chunks=%zu, df=%s, q_state=%s (%.1f MiB), potrf_fallbacks=%zu\n\n",
        t_upload_s, t_chol_s, t_ov_s, t_vv_s, t_nonproj_s, t_contract_d2h_s,
        n_upairs, n_chunks, df_on_gpu ? "GPU-resident" : "host-streamed",
        q_resident ? "GPU-resident" : "host/disk-streamed",
        static_cast<double>(q_lccsd_total_bytes) / (1024.0 * 1024.0), fallback_pairs.size());

    return fallback_pairs;
}

std::vector<int> compute_pno_integrals_gpu(
    DlpnoGpuCcsdIntArgs& args,
    std::unique_ptr<DlpnoGpuCcsdState>& out_state) {
    return compute_pno_integrals_gpu_impl(args, out_state);
}

}  // namespace dlpno
}  // namespace psi

#endif  // USING_cuEST
