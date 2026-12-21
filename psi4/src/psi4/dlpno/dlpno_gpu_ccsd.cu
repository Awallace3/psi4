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
#include "dlpno_gpu_qstate_store.h"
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
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <future>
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

class CcsdCudaEvent {
    cudaEvent_t ev_ = nullptr;

   public:
    CcsdCudaEvent() { CHECK_CUDA(cudaEventCreate(&ev_)); }
    ~CcsdCudaEvent() noexcept {
        if (ev_) cudaEventDestroy(ev_);
    }
    CcsdCudaEvent(const CcsdCudaEvent&) = delete;
    CcsdCudaEvent& operator=(const CcsdCudaEvent&) = delete;
    cudaEvent_t get() const { return ev_; }
    void record(cudaStream_t stream) const { CHECK_CUDA(cudaEventRecord(ev_, stream)); }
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

// Strided small-DF gather writing q_pair, q_io, q_jo directly into row-major [A, W_max] TRSM slab
// (col 0 = q_pair, cols [1..1+nlmo) = q_io, cols [1+L_max..1+L_max+nlmo) = q_jo), plus q_iv_pao/q_jv_pao.
__global__ void ccsd_gather_small_df_strided_kernel(
    int naux_u,
    int nlmo_u,
    int npao_u,
    int L_max,
    int W_max,
    int i_lmo,
    int j_lmo,
    int off_diag,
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
    double* __restrict__ d_B_small,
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
    double* row = d_B_small + static_cast<size_t>(q_ij) * static_cast<size_t>(W_max);

    if (threadIdx.x == 0) {
        row[0] = (i_loc >= 0 && j_loc >= 0) ? qij_q[static_cast<size_t>(i_loc) * nlmo_q + j_loc] : 0.0;
    }
    for (int m_ij = threadIdx.x; m_ij < nlmo_u; m_ij += blockDim.x) {
        const int m_loc = lmo_dense[d_pair_lmos[m_ij]];
        row[1 + m_ij] = (i_loc >= 0 && m_loc >= 0) ? qij_q[static_cast<size_t>(i_loc) * nlmo_q + m_loc] : 0.0;
        if (off_diag) {
            row[1 + L_max + m_ij] = (j_loc >= 0 && m_loc >= 0) ? qij_q[static_cast<size_t>(j_loc) * nlmo_q + m_loc] : 0.0;
        }
    }
    const size_t iv_row = static_cast<size_t>(q_ij) * static_cast<size_t>(npao_u);
    for (int a_ij = threadIdx.x; a_ij < npao_u; a_ij += blockDim.x) {
        const int a_loc = pao_dense[d_pair_paos[a_ij]];
        d_q_iv_pao[iv_row + a_ij] =
            (i_loc >= 0 && a_loc >= 0) ? qia_q[static_cast<size_t>(i_loc) * npao_q + a_loc] : 0.0;
        if (off_diag) {
            d_q_jv_pao[iv_row + a_ij] =
                (j_loc >= 0 && a_loc >= 0) ? qia_q[static_cast<size_t>(j_loc) * npao_q + a_loc] : 0.0;
        }
    }
}

// Unpack pair b's contiguous B_pair/B_io/B_jo/B_iv/B_jv (and C_io/C_jo/C_iv/C_jv if strong) from [A, W_max] slabs.
__global__ void ccsd_unpack_small_strided_kernel(
    int naux_u,
    int nlmo_u,
    int npno_u,
    int L_max,
    int P_max,
    int W_max,
    int off_diag,
    int is_strong,
    const double* __restrict__ d_B_small,
    const double* __restrict__ d_C_small,
    double* __restrict__ d_B_pair,
    double* __restrict__ d_B_io,
    double* __restrict__ d_B_jo,
    double* __restrict__ d_B_iv,
    double* __restrict__ d_B_jv,
    double* __restrict__ d_C_io,
    double* __restrict__ d_C_jo,
    double* __restrict__ d_C_iv,
    double* __restrict__ d_C_jv) {
    const int q = blockIdx.x;
    if (q >= naux_u) return;
    const double* brow = d_B_small + static_cast<size_t>(q) * static_cast<size_t>(W_max);
    const double* crow = is_strong ? (d_C_small + static_cast<size_t>(q) * static_cast<size_t>(W_max)) : nullptr;
    if (threadIdx.x == 0) {
        d_B_pair[q] = brow[0];
    }
    const size_t io_off = static_cast<size_t>(q) * static_cast<size_t>(nlmo_u);
    for (int m = threadIdx.x; m < nlmo_u; m += blockDim.x) {
        d_B_io[io_off + m] = brow[1 + m];
        if (off_diag) d_B_jo[io_off + m] = brow[1 + L_max + m];
        if (is_strong) {
            d_C_io[io_off + m] = crow[1 + m];
            if (off_diag) d_C_jo[io_off + m] = crow[1 + L_max + m];
        }
    }
    const int col_iv = 1 + 2 * L_max;
    const int col_jv = col_iv + P_max;
    const size_t iv_off = static_cast<size_t>(q) * static_cast<size_t>(npno_u);
    for (int a = threadIdx.x; a < npno_u; a += blockDim.x) {
        d_B_iv[iv_off + a] = brow[col_iv + a];
        if (off_diag) d_B_jv[iv_off + a] = brow[col_jv + a];
        if (is_strong) {
            d_C_iv[iv_off + a] = crow[col_iv + a];
            if (off_diag) d_C_jv[iv_off + a] = crow[col_jv + a];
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

inline size_t ccsd_align16(size_t n) noexcept { return (n + 15ULL) & ~15ULL; }

inline bool ccsd_cuda_graph_enabled() noexcept {
    static const bool enabled = []() {
        const char* env = std::getenv("PSI4_DLPNO_NO_CUDA_GRAPH");
        return !(env && env[0] == '1');
    }();
    return enabled;
}

struct CcsdQStreams {
    static constexpr int kMaxN = 8;
    int n_streams = 0;
    cudaStream_t streams[kMaxN] = {};
    cublasHandle_t handles[kMaxN] = {};
    CcsdGpuBuf<uint8_t> ws[kMaxN];
    cudaEvent_t ev_fork = nullptr;
    cudaEvent_t ev_join[kMaxN] = {};

    void init(int n_req, size_t ws_per_stream) {
        reset();
        if (n_req <= 0) return;
        n_streams = std::min(n_req, kMaxN);
        CHECK_CUDA(cudaEventCreateWithFlags(&ev_fork, cudaEventDisableTiming));
        for (int k = 0; k < n_streams; ++k) {
            CHECK_CUDA(cudaStreamCreateWithFlags(&streams[k], cudaStreamNonBlocking));
            CHECK_CUBLAS(cublasCreate(&handles[k]));
            CHECK_CUBLAS(cublasSetStream(handles[k], streams[k]));
            CHECK_CUBLAS(cublasSetMathMode(handles[k], CUBLAS_DEFAULT_MATH));
            CHECK_CUBLAS(cublasSetPointerMode(handles[k], CUBLAS_POINTER_MODE_HOST));
            if (ws_per_stream > 0) {
                ws[k].ensure(ws_per_stream, "CCSD Q-term cublas ws");
                CHECK_CUBLAS(cublasSetWorkspace(handles[k], ws[k].get(), ws_per_stream));
            }
            CHECK_CUDA(cudaEventCreateWithFlags(&ev_join[k], cudaEventDisableTiming));
        }
    }

    void fork_from(cudaStream_t main_stream) const {
        CHECK_CUDA(cudaEventRecord(ev_fork, main_stream));
        for (int k = 0; k < n_streams; ++k) {
            CHECK_CUDA(cudaStreamWaitEvent(streams[k], ev_fork, 0));
        }
    }

    void join_to(cudaStream_t main_stream) const {
        for (int k = 0; k < n_streams; ++k) {
            CHECK_CUDA(cudaEventRecord(ev_join[k], streams[k]));
            CHECK_CUDA(cudaStreamWaitEvent(main_stream, ev_join[k], 0));
        }
    }

    void reset() noexcept {
        for (int k = 0; k < kMaxN; ++k) {
            if (handles[k]) {
                cublasDestroy(handles[k]);
                handles[k] = nullptr;
            }
            if (ev_join[k]) {
                cudaEventDestroy(ev_join[k]);
                ev_join[k] = nullptr;
            }
            if (streams[k]) {
                cudaStreamDestroy(streams[k]);
                streams[k] = nullptr;
            }
            ws[k].reset();
        }
        if (ev_fork) {
            cudaEventDestroy(ev_fork);
            ev_fork = nullptr;
        }
        n_streams = 0;
    }

    ~CcsdQStreams() noexcept { reset(); }
    CcsdQStreams() = default;
    CcsdQStreams(const CcsdQStreams&) = delete;
    CcsdQStreams& operator=(const CcsdQStreams&) = delete;
};

struct CcsdGraphCache {
    cudaGraphExec_t exec = nullptr;
    const double* key_p1 = nullptr;
    const double* key_p2 = nullptr;
    bool warmed = false;
    bool disabled = false;

    void reset() noexcept {
        if (exec) {
            cudaGraphExecDestroy(exec);
            exec = nullptr;
        }
        key_p1 = nullptr;
        key_p2 = nullptr;
        warmed = false;
        disabled = false;
    }

    template <typename Fn>
    void run(cudaStream_t stream, const double* p1, const double* p2, bool allow_graph, Fn&& body) {
        if (!allow_graph || disabled || !ccsd_cuda_graph_enabled()) {
            body();
            return;
        }
        if (!warmed) {
            body();
            warmed = true;
            key_p1 = p1;
            key_p2 = p2;
            return;
        }
        if (exec != nullptr && p1 == key_p1 && p2 == key_p2) {
            CHECK_CUDA(cudaGraphLaunch(exec, stream));
            return;
        }
        if (p1 != key_p1 || p2 != key_p2) {
            body();
            return;
        }
        // One-time capture on call 1 (all cuBLAS handles & workspaces already warmed on call 0).
        CHECK_CUDA(cudaStreamSynchronize(stream));
        cudaError_t cap_err = cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
        if (cap_err != cudaSuccess) {
            (void)cudaGetLastError();
            disabled = true;
            body();
            return;
        }
        bool capture_active = true;
        cudaGraph_t graph = nullptr;
        try {
            body();
            cap_err = cudaStreamEndCapture(stream, &graph);
            capture_active = false;
        } catch (...) {
            if (capture_active) {
                cudaGraph_t tmp = nullptr;
                (void)cudaStreamEndCapture(stream, &tmp);
                if (tmp) cudaGraphDestroy(tmp);
            }
            (void)cudaGetLastError();
            disabled = true;
            body();
            return;
        }
        if (cap_err == cudaSuccess && graph != nullptr) {
#if CUDART_VERSION >= 12000
            cudaError_t inst_err = cudaGraphInstantiate(&exec, graph, 0);
#else
            cudaError_t inst_err = cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
#endif
            cudaGraphDestroy(graph);
            if (inst_err == cudaSuccess && exec != nullptr) {
                CHECK_CUDA(cudaGraphLaunch(exec, stream));
                return;
            }
            if (exec) {
                cudaGraphExecDestroy(exec);
                exec = nullptr;
            }
        } else if (graph != nullptr) {
            cudaGraphDestroy(graph);
        }
        (void)cudaGetLastError();
        disabled = true;
        body();
    }

    ~CcsdGraphCache() noexcept { reset(); }
    CcsdGraphCache() = default;
    CcsdGraphCache(const CcsdGraphCache&) = delete;
    CcsdGraphCache& operator=(const CcsdGraphCache&) = delete;
};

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
    bool q_pack_tri = true;
    size_t lccsd_scratch_budget = 64ULL << 20;

    std::vector<StrongPairMeta> strong_pairs;
    std::vector<int> pair_to_strong_idx;  // size n_lmo_pairs, maps unique strong ij -> index in strong_pairs

    // Total element counts
    size_t tot_qma = 0;
    size_t tot_qab = 0;
    size_t tot_qab_stored = 0;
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

    // 3-tier strong-pair Qma + Qab store (Tier 1 GPU / Tier 2 Host-Hugepage / Tier 3 NVMe Spill)
    DlpnoQStateStore q_store;

    // Persistent GPU-resident strong-pair i_Qk / i_Qa tensors (allocated when q_resident == true)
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

    // Phase 7B: Multi-stream Q-term execution pool + CUDA Graph caches (when q_resident == true)
    CcsdQStreams q_streams;
    std::vector<int> q_pair_order;
    CcsdGpuBuf<double> d_q_pool;
    size_t q_slot_doubles = 0;
    size_t q_stream_scratch_doubles = 0;
    size_t q_off_z = 0, q_off_zp = 0, q_off_w = 0, q_off_wp = 0, q_off_qab_tmp = 0;
    size_t q_off_xy_y = 0, q_off_m = 0;
    CcsdGraphCache g_t1_ints, g_t1_fock, g_beta, g_ka;

    // Reusable streaming buffers for q_resident == false
    CcsdGpuBuf<double> d_qma_s, d_qab_s, d_qk_s, d_qk_ji_s, d_qa_s, d_qa_ji_s;
    CcsdGpuBuf<double> d_qk_t1_s, d_qk_t1_ji_s, d_qa_t1_s, d_qa_t1_ji_s;
    CcsdPinnedBuf<double> h_qma_stage, h_qab_stage;
    CcsdPinnedBuf<double> h_qk_stage, h_qk_ji_stage, h_qa_stage, h_qa_ji_stage;
    std::vector<double> h_qk_t1_dev, h_qa_t1_dev;

    // Phase 8: Double-buffered single-pass fused Tier-3 Q-term streaming (q_resident == false)
    CcsdGpuBuf<double> d_qma_db[2], d_qab_db[2], d_qk_db[2], d_qk_ji_db[2], d_qa_db[2], d_qa_ji_db[2];
    CcsdPinnedBuf<double> h_qma_db[2], h_qab_db[2], h_qk_db[2], h_qk_ji_db[2], h_qa_db[2], h_qa_ji_db[2];
    cudaStream_t q_copy_stream = nullptr;
    cudaEvent_t q_h2d_done[2] = {nullptr, nullptr};
    cudaEvent_t q_comp_done[2] = {nullptr, nullptr};

    static void parallel_memcpy_doubles(double* dst, const double* src, size_t n_el) {
        constexpr size_t kMinParElems = 512ULL * 1024ULL;  // 4 MiB
        if (n_el < kMinParElems) {
            std::memcpy(dst, src, n_el * sizeof(double));
            return;
        }
        constexpr size_t kChunk = 256ULL * 1024ULL;  // 2 MiB chunks
        const size_t n_chunks = (n_el + kChunk - 1) / kChunk;
#pragma omp parallel for schedule(static)
        for (size_t c = 0; c < n_chunks; ++c) {
            const size_t off = c * kChunk;
            const size_t cnt = std::min(kChunk, n_el - off);
            std::memcpy(dst + off, src + off, cnt * sizeof(double));
        }
    }

    // Attached unique PNO overlaps from compute_pno_overlaps() for full GPU LCCSD (Phase 3B / Phase 5B)
    std::vector<std::pair<int, int>> ovl_unique_u_edges;
    std::vector<SharedMatrix> ovl_unique_mats;
    std::vector<int> ovl_pair_to_upair;
    double* d_S_pno_dev = nullptr;  // Owned cudaMalloc buffer when GPU-resident overlaps are attached (Phase 5B)
    size_t ovl_dev_elems = 0;
    std::vector<size_t> ovl_dev_off;
    std::vector<int> ovl_dev_nrow;
    std::vector<int> ovl_dev_ncol;

    // Phase 6C: Zero-copy GPU-resident CCSD PNO integrals (K_mibj, J_ijmb, M_iklc, K_ivvv, J_ikac, K_iakc/2K-J)
    bool ints_resident = false;
    size_t tot_ov_ints = 0;
    size_t tot_ivvv_ints = 0;
    size_t tot_nonproj_ints = 0;
    std::vector<size_t> p_ov_off;
    std::vector<size_t> p_ivvv_off;
    std::vector<std::vector<size_t>> np_edge_off;
    CcsdGpuBuf<double> d_K_mibj;
    CcsdGpuBuf<double> d_J_ijmb;
    CcsdGpuBuf<double> d_M_iklc;
    CcsdGpuBuf<double> d_K_ivvv;
    CcsdGpuBuf<double> d_J_ikac;
    CcsdGpuBuf<double> d_2K_m_J;

    void clear_device_integrals() noexcept {
        d_K_mibj.reset();
        d_J_ijmb.reset();
        d_M_iklc.reset();
        d_K_ivvv.reset();
        d_J_ikac.reset();
        d_2K_m_J.reset();
        p_ov_off.clear();
        p_ivvv_off.clear();
        np_edge_off.clear();
        tot_ov_ints = 0;
        tot_ivvv_ints = 0;
        tot_nonproj_ints = 0;
        ints_resident = false;
    }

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
        }
        // Build LPT ordering for multi-stream Q-term load balancing.
        q_pair_order.resize(strong_pairs.size());
        for (size_t s = 0; s < strong_pairs.size(); ++s) q_pair_order[s] = static_cast<int>(s);
        std::sort(q_pair_order.begin(), q_pair_order.end(), [&](int a, int b) {
            const auto& sa = strong_pairs[a];
            const auto& sb = strong_pairs[b];
            const uint64_t wa = static_cast<uint64_t>(sa.naux) * static_cast<uint64_t>(sa.npno) *
                                static_cast<uint64_t>(sa.npno + sa.nlmo);
            const uint64_t wb = static_cast<uint64_t>(sb.naux) * static_cast<uint64_t>(sb.npno) *
                                static_cast<uint64_t>(sb.npno + sb.nlmo);
            return wa > wb;
        });

        // Pre-size per-stream aliased Q-term pool (Phase 7B) when q_resident && budget permits.
        bool use_q_streams = false;
        if (q_resident && strong_pairs.size() >= 4 && lccsd_scratch_budget >= (64ULL << 20)) {
            int k_cand = (lccsd_scratch_budget >= (256ULL << 20) && strong_pairs.size() >= 8) ? 8 : 4;
            const size_t ws_each = (lccsd_scratch_budget >= (256ULL << 20)) ? (4ULL << 20) : (2ULL << 20);
            while (k_cand >= 4) {
                const size_t ws_tot = static_cast<size_t>(k_cand) * ws_each;
                if (lccsd_scratch_budget > ws_tot + (16ULL << 20)) {
                    const size_t avail_pool = lccsd_scratch_budget - ws_tot;
                    const size_t per_s_doubles = std::max<size_t>(256ULL << 10, (avail_pool / k_cand) / sizeof(double));
                    size_t mg = 0, mz = 0, mw = 0, mqab = 0, mxy = 0, mm = 0;
                    for (const auto& sp : strong_pairs) {
                        if (sp.naux == 0 || sp.npno == 0) continue;
                        const size_t ov_row = static_cast<size_t>(sp.nlmo) * sp.npno;
                        const size_t vv_row = static_cast<size_t>(sp.npno) * sp.npno;
                        const size_t oo_row = static_cast<size_t>(sp.nlmo) * sp.nlmo;
                        if (sp.nlmo > 0) {
                            const size_t pq_f = 2 * oo_row + 2 * ov_row + (q_pack_tri ? vv_row : 0) + 1;
                            const size_t nq_f = std::max<size_t>(1, std::min<size_t>(sp.naux, per_s_doubles / std::max<size_t>(1, pq_f)));
                            mg = std::max(mg, nq_f);
                            mz = std::max(mz, nq_f * oo_row);
                            mw = std::max(mw, nq_f * ov_row);
                            if (q_pack_tri) mqab = std::max(mqab, nq_f * vv_row);
                            const size_t pq_b = 2 * ov_row;
                            const size_t nq_b = std::max<size_t>(1, std::min<size_t>(sp.naux, per_s_doubles / std::max<size_t>(1, pq_b)));
                            mxy = std::max(mxy, nq_b * ov_row);
                        }
                        const size_t pq_k = 2 * vv_row + ov_row;
                        const size_t nq_k = std::max<size_t>(1, std::min<size_t>(sp.naux, per_s_doubles / std::max<size_t>(1, pq_k)));
                        mxy = std::max(mxy, nq_k * vv_row);
                        if (sp.nlmo > 0) mm = std::max(mm, nq_k * ov_row);
                    }
                    const size_t ag = ccsd_align16(std::max<size_t>(1, mg));
                    const size_t az = ccsd_align16(std::max<size_t>(1, mz));
                    const size_t aw = ccsd_align16(std::max<size_t>(1, mw));
                    const size_t aqab = q_pack_tri ? ccsd_align16(std::max<size_t>(1, mqab)) : 0;
                    const size_t axy = ccsd_align16(std::max<size_t>(1, mxy));
                    const size_t am = ccsd_align16(std::max<size_t>(1, mm));
                    const size_t fock_slot = ag + 2 * az + 2 * aw + aqab;
                    const size_t bka_slot = 2 * axy + am;
                    const size_t slot = std::max(fock_slot, bka_slot);
                    if (static_cast<size_t>(k_cand) * slot * sizeof(double) <= avail_pool) {
                        q_slot_doubles = slot;
                        q_stream_scratch_doubles = per_s_doubles;
                        q_off_z = ag;
                        q_off_zp = ag + az;
                        q_off_w = ag + 2 * az;
                        q_off_wp = ag + 2 * az + aw;
                        q_off_qab_tmp = ag + 2 * az + 2 * aw;
                        q_off_xy_y = axy;
                        q_off_m = 2 * axy;
                        d_q_pool.ensure(static_cast<size_t>(k_cand) * q_slot_doubles, "CCSD Q-term stream pool");
                        q_streams.init(k_cand, ws_each);
                        use_q_streams = true;
                        break;
                    }
                }
                k_cand /= 2;
            }
        }
        if (!use_q_streams) {
            // Pre-size single-stream per-pair LCCSD scratch buffers once to avoid mid-iteration cudaFree sync stalls.
            const size_t scratch_doubles = std::max<size_t>(1ULL << 20, lccsd_scratch_budget / sizeof(double));
            size_t max_gam = 0, max_z = 0, max_w = 0, max_xy = 0, max_m = 0, max_qab_unp = 0;
            for (const auto& sp : strong_pairs) {
                if (sp.naux == 0 || sp.npno == 0) continue;
                const size_t ov_row = static_cast<size_t>(sp.nlmo) * sp.npno;
                const size_t vv_row = static_cast<size_t>(sp.npno) * sp.npno;
                const size_t oo_row = static_cast<size_t>(sp.nlmo) * sp.nlmo;
                if (sp.nlmo > 0) {
                    const size_t pq_fock =
                        2 * oo_row + 2 * ov_row + 1 +
                        (q_resident ? (q_pack_tri ? vv_row : 0) : (ov_row + vv_row + sp.nlmo + sp.npno));
                    const size_t nq_f = std::max<size_t>(1, std::min<size_t>(sp.naux, scratch_doubles / std::max<size_t>(1, pq_fock)));
                    max_gam = std::max(max_gam, nq_f);
                    max_z = std::max(max_z, nq_f * oo_row);
                    max_w = std::max(max_w, nq_f * ov_row);
                    if (q_resident && q_pack_tri) {
                        max_qab_unp = std::max(max_qab_unp, nq_f * vv_row);
                    }

                    const size_t pq_beta = (q_resident ? 2 : 3) * ov_row + (q_resident ? 0 : 2 * sp.nlmo);
                    const size_t nq_b = std::max<size_t>(1, std::min<size_t>(sp.naux, scratch_doubles / std::max<size_t>(1, pq_beta)));
                    max_xy = std::max(max_xy, nq_b * ov_row);
                }

                const size_t pq_ka = (q_resident ? (2 * vv_row + ov_row) : (3 * vv_row + 2 * ov_row + 2 * sp.npno));
                const size_t nq_k = std::max<size_t>(1, std::min<size_t>(sp.naux, scratch_doubles / std::max<size_t>(1, pq_ka)));
                max_xy = std::max(max_xy, nq_k * vv_row);
                if (sp.nlmo > 0) {
                    max_m = std::max(max_m, nq_k * ov_row);
                }
            }
            if (max_gam > 0) d_Gamma.ensure(max_gam, "CCSD d_Gamma");
            if (max_z > 0) {
                d_Z.ensure(max_z, "CCSD d_Z");
                d_Zp.ensure(max_z, "CCSD d_Zp");
            }
            if (max_w > 0) {
                d_W.ensure(max_w, "CCSD d_W");
                d_Wp.ensure(max_w, "CCSD d_Wp");
            }
            if (max_xy > 0) {
                d_X.ensure(max_xy, "CCSD d_X");
                d_Y.ensure(max_xy, "CCSD d_Y");
            }
            if (max_m > 0) d_M.ensure(max_m, "CCSD d_M");
            if (max_qab_unp > 0) d_qab_s.ensure(max_qab_unp, "CCSD d_qab_s");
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
        d_qma_s.ensure(tot_el, "CCSD d_qma_s");
        if (!qia_disk && q_store.has_qma() && ij >= 0 && static_cast<size_t>(ij) < pair_to_strong_idx.size() &&
            pair_to_strong_idx[ij] >= 0) {
            q_store.stage_pair_tile_to_device(pair_to_strong_idx[ij], q0, nq, d_qma_s.get(), nullptr,
                                              stream_handle, stream_handle);
            return;
        }
        h_qma_stage.ensure(tot_el, "CCSD h_qma_stage");
        double* hp = h_qma_stage.get();
        if (qia_disk) {
            parallel_memcpy_doubles(hp, qia_disk->pointer()[q0], tot_el);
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
        d_qab_s.ensure(tot_el, "CCSD d_qab_s");
        if (!qab_disk && q_store.has_qab() && ij >= 0 && static_cast<size_t>(ij) < pair_to_strong_idx.size() &&
            pair_to_strong_idx[ij] >= 0) {
            q_store.stage_pair_tile_to_device(pair_to_strong_idx[ij], q0, nq, nullptr, d_qab_s.get(),
                                              stream_handle, stream_handle);
            return;
        }
        h_qab_stage.ensure(tot_el, "CCSD h_qab_stage");
        double* hp = h_qab_stage.get();
        if (qab_disk) {
            parallel_memcpy_doubles(hp, qab_disk->pointer()[q0], tot_el);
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
        q_store.release();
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
        g_t1_ints.reset();
        g_t1_fock.reset();
        g_beta.reset();
        g_ka.reset();
        q_streams.reset();
        d_q_pool.reset();
        q_pair_order.clear();
        q_slot_doubles = 0;
        q_stream_scratch_doubles = 0;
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
        h_qk_t1_dev.clear();
        h_qk_t1_dev.shrink_to_fit();
        h_qa_t1_dev.clear();
        h_qa_t1_dev.shrink_to_fit();
        for (int s = 0; s < 2; ++s) {
            d_qma_db[s].reset();
            d_qab_db[s].reset();
            d_qk_db[s].reset();
            d_qk_ji_db[s].reset();
            d_qa_db[s].reset();
            d_qa_ji_db[s].reset();
            h_qma_db[s].reset();
            h_qab_db[s].reset();
            h_qk_db[s].reset();
            h_qk_ji_db[s].reset();
            h_qa_db[s].reset();
            h_qa_ji_db[s].reset();
            if (q_h2d_done[s]) {
                cudaEventDestroy(q_h2d_done[s]);
                q_h2d_done[s] = nullptr;
            }
            if (q_comp_done[s]) {
                cudaEventDestroy(q_comp_done[s]);
                q_comp_done[s] = nullptr;
            }
        }
        if (q_copy_stream) {
            cudaStreamDestroy(q_copy_stream);
            q_copy_stream = nullptr;
        }
        ovl_unique_u_edges.clear();
        ovl_unique_mats.clear();
        ovl_pair_to_upair.clear();
        if (d_S_pno_dev) {
            cudaFree(d_S_pno_dev);
            d_S_pno_dev = nullptr;
        }
        ovl_dev_elems = 0;
        ovl_dev_off.clear();
        ovl_dev_nrow.clear();
        ovl_dev_ncol.clear();
        clear_device_integrals();
        q_resident = false;
        lccsd_static_uploaded = false;
    }
};

size_t dlpno_gpu_ccsd_avail_budget(Options& options, size_t already_held_bytes) {
    cuest_common::ensure_cuest_initialized();
    const int cap_mb = options.get_int("DLPNO_GPU_MEMORY_MB");
    if (cap_mb < 0) return 0;
    size_t free_bytes = 0, total_bytes = 0;
    if (!cuest_common::device_memory(&free_bytes, &total_bytes)) return 0;
    const size_t headroom = std::min<size_t>(512ULL << 20, total_bytes / 10);
    const size_t avail_free = (free_bytes > headroom) ? (free_bytes - headroom) : (free_bytes / 2);
    if (cap_mb > 0) {
        const size_t cap_bytes = static_cast<size_t>(cap_mb) << 20;
        if (cap_bytes <= already_held_bytes) return 0;
        return std::min(avail_free, cap_bytes - already_held_bytes);
    }
    return avail_free;
}

DlpnoGpuCcsdState::DlpnoGpuCcsdState() : impl_(std::make_unique<Impl>()) {}
DlpnoGpuCcsdState::~DlpnoGpuCcsdState() noexcept {
    if (impl_) impl_->release();
}

bool DlpnoGpuCcsdState::q_resident() const noexcept { return impl_ && impl_->q_resident; }

bool DlpnoGpuCcsdState::q_pack_tri() const noexcept { return impl_ && impl_->q_pack_tri; }

const char* DlpnoGpuCcsdState::q_tier_label() const noexcept {
    if (!impl_) return "uninitialized";
    if (impl_->q_store.is_initialized()) return impl_->q_store.tier_name();
    return impl_->q_resident ? "GPU-resident" : "host/disk-streamed";
}

size_t DlpnoGpuCcsdState::q_resident_bytes() const noexcept {
    if (!impl_ || !impl_->q_resident) return 0;
    return impl_->q_store.gpu_bytes() + (2 * impl_->tot_qk + 2 * impl_->tot_qa) * sizeof(double);
}

size_t DlpnoGpuCcsdState::q_work_bytes() const noexcept {
    if (!impl_) return 0;
    const size_t out_bytes =
        (impl_->tot_epno + impl_->tot_fkc + impl_->tot_fab + impl_->tot_fai + impl_->tot_beta + impl_->tot_ka) *
        sizeof(double);
    if (impl_->strong_pairs.empty()) return out_bytes;
    size_t max_pair_doubles = 0;
    for (const auto& sp : impl_->strong_pairs) {
        if (sp.naux == 0 || sp.npno == 0) continue;
        const size_t ov_row = static_cast<size_t>(sp.nlmo) * sp.npno;
        const size_t vv_row = static_cast<size_t>(sp.npno) * sp.npno;
        const size_t oo_row = static_cast<size_t>(sp.nlmo) * sp.nlmo;
        const size_t fock_el = static_cast<size_t>(sp.naux) * (2 * oo_row + 2 * ov_row + 1);
        const size_t ka_el = static_cast<size_t>(sp.naux) * (2 * vv_row + ov_row);
        const size_t beta_el = static_cast<size_t>(sp.naux) * (2 * ov_row);
        max_pair_doubles = std::max(max_pair_doubles, std::max(fock_el, std::max(ka_el, beta_el)));
    }
    const size_t k_est = (impl_->q_resident && impl_->strong_pairs.size() >= 4 && impl_->lccsd_scratch_budget >= (64ULL << 20))
                             ? ((impl_->lccsd_scratch_budget >= (256ULL << 20) && impl_->strong_pairs.size() >= 8) ? 8 : 4)
                             : 1;
    const size_t ws_est = (k_est > 1) ? (k_est * ((impl_->lccsd_scratch_budget >= (256ULL << 20)) ? (4ULL << 20) : (2ULL << 20))) : 0;
    const size_t est_scratch = std::min<size_t>(impl_->lccsd_scratch_budget, k_est * max_pair_doubles * sizeof(double) + ws_est + (16ULL << 20));
    return out_bytes + est_scratch;
}

void DlpnoGpuCcsdState::release() noexcept {
    if (impl_) impl_->release();
}

void DlpnoGpuCcsdState::attach_pno_overlaps(
    const std::vector<std::pair<int, int>>& unique_u_edges,
    const std::vector<SharedMatrix>& unique_ovls,
    const std::vector<int>& pair_to_upair) {
    if (!impl_) return;
    clear_attached_overlaps();
    impl_->ovl_unique_u_edges = unique_u_edges;
    impl_->ovl_unique_mats = unique_ovls;
    impl_->ovl_pair_to_upair = pair_to_upair;
}

void DlpnoGpuCcsdState::attach_pno_overlaps_device(
    double* d_S_pno,
    size_t total_elems,
    std::vector<std::pair<int, int>> unique_u_edges,
    std::vector<size_t> ovl_off,
    std::vector<int> ovl_nrow,
    std::vector<int> ovl_ncol,
    std::vector<int> pair_to_upair) {
    if (!impl_) {
        if (d_S_pno) cudaFree(d_S_pno);
        return;
    }
    clear_attached_overlaps();
    impl_->d_S_pno_dev = d_S_pno;
    impl_->ovl_dev_elems = total_elems;
    impl_->ovl_unique_u_edges = std::move(unique_u_edges);
    impl_->ovl_dev_off = std::move(ovl_off);
    impl_->ovl_dev_nrow = std::move(ovl_nrow);
    impl_->ovl_dev_ncol = std::move(ovl_ncol);
    impl_->ovl_pair_to_upair = std::move(pair_to_upair);
}

bool DlpnoGpuCcsdState::has_device_overlaps() const noexcept {
    return impl_ && impl_->d_S_pno_dev != nullptr && !impl_->ovl_unique_u_edges.empty() &&
           impl_->ovl_unique_u_edges.size() == impl_->ovl_dev_off.size() &&
           !impl_->ovl_pair_to_upair.empty();
}

size_t DlpnoGpuCcsdState::device_overlaps_bytes() const noexcept {
    return has_device_overlaps() ? (impl_->ovl_dev_elems * sizeof(double)) : 0;
}

bool DlpnoGpuCcsdState::has_attached_overlaps() const noexcept {
    if (has_device_overlaps()) return true;
    return impl_ && !impl_->ovl_unique_u_edges.empty() &&
           impl_->ovl_unique_u_edges.size() == impl_->ovl_unique_mats.size() &&
           !impl_->ovl_pair_to_upair.empty();
}

void DlpnoGpuCcsdState::get_attached_overlaps(
    const std::vector<std::pair<int, int>>*& edges_out,
    const std::vector<SharedMatrix>*& ovls_out,
    const std::vector<int>*& pair_to_upair_out) const {
    edges_out = impl_ ? &impl_->ovl_unique_u_edges : nullptr;
    ovls_out = impl_ ? &impl_->ovl_unique_mats : nullptr;
    pair_to_upair_out = impl_ ? &impl_->ovl_pair_to_upair : nullptr;
}

void DlpnoGpuCcsdState::get_device_overlaps(
    const double*& d_S_pno_out,
    size_t& total_elems_out,
    const std::vector<std::pair<int, int>>*& edges_out,
    const std::vector<size_t>*& ovl_off_out,
    const std::vector<int>*& ovl_nrow_out,
    const std::vector<int>*& ovl_ncol_out,
    const std::vector<int>*& pair_to_upair_out) const {
    if (!has_device_overlaps()) {
        d_S_pno_out = nullptr;
        total_elems_out = 0;
        edges_out = nullptr;
        ovl_off_out = nullptr;
        ovl_nrow_out = nullptr;
        ovl_ncol_out = nullptr;
        pair_to_upair_out = nullptr;
        return;
    }
    d_S_pno_out = impl_->d_S_pno_dev;
    total_elems_out = impl_->ovl_dev_elems;
    edges_out = &impl_->ovl_unique_u_edges;
    ovl_off_out = &impl_->ovl_dev_off;
    ovl_nrow_out = &impl_->ovl_dev_nrow;
    ovl_ncol_out = &impl_->ovl_dev_ncol;
    pair_to_upair_out = &impl_->ovl_pair_to_upair;
}

void DlpnoGpuCcsdState::materialize_device_overlaps_to_host(
    std::vector<std::pair<int, int>>& out_edges,
    std::vector<SharedMatrix>& out_unique_ovls,
    std::vector<int>& out_pair_to_upair) {
    out_edges.clear();
    out_unique_ovls.clear();
    out_pair_to_upair.clear();
    if (!has_device_overlaps()) return;

    const size_t n_req = impl_->ovl_unique_u_edges.size();
    std::vector<double> h_flat(impl_->ovl_dev_elems);
    if (impl_->ovl_dev_elems > 0) {
        CHECK_CUDA(cudaMemcpyAsync(h_flat.data(), impl_->d_S_pno_dev,
                                   impl_->ovl_dev_elems * sizeof(double),
                                   cudaMemcpyDeviceToHost, stream_handle));
        CHECK_CUDA(cudaStreamSynchronize(stream_handle));
    }

    out_unique_ovls.resize(n_req);
#pragma omp parallel for schedule(static)
    for (size_t eid = 0; eid < n_req; ++eid) {
        const int nr = impl_->ovl_dev_nrow[eid];
        const int nc = impl_->ovl_dev_ncol[eid];
        auto mat = std::make_shared<Matrix>(nr, nc);
        const size_t el = static_cast<size_t>(nr) * static_cast<size_t>(nc);
        if (el > 0) {
            std::memcpy(mat->pointer()[0], h_flat.data() + impl_->ovl_dev_off[eid], el * sizeof(double));
        }
        out_unique_ovls[eid] = std::move(mat);
    }
    out_edges = std::move(impl_->ovl_unique_u_edges);
    out_pair_to_upair = std::move(impl_->ovl_pair_to_upair);
    clear_attached_overlaps();
}

void DlpnoGpuCcsdState::clear_attached_overlaps() noexcept {
    if (!impl_) return;
    impl_->ovl_unique_u_edges.clear();
    impl_->ovl_unique_mats.clear();
    impl_->ovl_pair_to_upair.clear();
    if (impl_->d_S_pno_dev) {
        cudaFree(impl_->d_S_pno_dev);
        impl_->d_S_pno_dev = nullptr;
    }
    impl_->ovl_dev_elems = 0;
    impl_->ovl_dev_off.clear();
    impl_->ovl_dev_nrow.clear();
    impl_->ovl_dev_ncol.clear();
}

bool DlpnoGpuCcsdState::has_device_integrals() const noexcept {
    return impl_ && impl_->ints_resident;
}

size_t DlpnoGpuCcsdState::device_integrals_bytes() const noexcept {
    if (!has_device_integrals()) return 0;
    return (3 * impl_->tot_ov_ints + impl_->tot_ivvv_ints + 2 * impl_->tot_nonproj_ints) * sizeof(double);
}

void DlpnoGpuCcsdState::get_device_integrals(
    double*& d_K_mibj_out,
    double*& d_J_ijmb_out,
    double*& d_M_iklc_out,
    double*& d_K_ivvv_out,
    double*& d_J_ikac_out,
    double*& d_2K_m_J_out,
    const std::vector<size_t>*& p_ov_off_out,
    const std::vector<size_t>*& p_ivvv_off_out,
    const std::vector<std::vector<size_t>>*& np_edge_off_out) {
    if (!has_device_integrals()) {
        d_K_mibj_out = d_J_ijmb_out = d_M_iklc_out = d_K_ivvv_out = d_J_ikac_out = d_2K_m_J_out = nullptr;
        p_ov_off_out = p_ivvv_off_out = nullptr;
        np_edge_off_out = nullptr;
        return;
    }
    d_K_mibj_out = impl_->d_K_mibj.get();
    d_J_ijmb_out = impl_->d_J_ijmb.get();
    d_M_iklc_out = impl_->d_M_iklc.get();
    d_K_ivvv_out = impl_->d_K_ivvv.get();
    d_J_ikac_out = impl_->d_J_ikac.get();
    d_2K_m_J_out = impl_->d_2K_m_J.get();
    p_ov_off_out = &impl_->p_ov_off;
    p_ivvv_off_out = &impl_->p_ivvv_off;
    np_edge_off_out = &impl_->np_edge_off;
}

void DlpnoGpuCcsdState::clear_device_integrals() noexcept {
    if (impl_) impl_->clear_device_integrals();
}

void DlpnoGpuCcsdState::materialize_device_integrals_to_host(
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
    std::vector<std::vector<SharedMatrix>>& out_K_iakc_non_proj) {
    if (!has_device_integrals()) return;
    auto& st = *impl_;
    const int n_lmo_pairs = static_cast<int>(ij_to_i_j.size());

    std::vector<double> h_Km(st.tot_ov_ints), h_Jm(st.tot_ov_ints), h_Kv(st.tot_ivvv_ints);
    std::vector<double> h_Jnp(st.tot_nonproj_ints), h_Knp(st.tot_nonproj_ints);
    if (st.tot_ov_ints > 0) {
        CHECK_CUDA(cudaMemcpyAsync(h_Km.data(), st.d_K_mibj.get(), st.tot_ov_ints * sizeof(double), cudaMemcpyDeviceToHost, stream_handle));
        CHECK_CUDA(cudaMemcpyAsync(h_Jm.data(), st.d_J_ijmb.get(), st.tot_ov_ints * sizeof(double), cudaMemcpyDeviceToHost, stream_handle));
    }
    if (st.tot_ivvv_ints > 0) {
        CHECK_CUDA(cudaMemcpyAsync(h_Kv.data(), st.d_K_ivvv.get(), st.tot_ivvv_ints * sizeof(double), cudaMemcpyDeviceToHost, stream_handle));
    }
    if (st.tot_nonproj_ints > 0) {
        CHECK_CUDA(cudaMemcpyAsync(h_Jnp.data(), st.d_J_ikac.get(), st.tot_nonproj_ints * sizeof(double), cudaMemcpyDeviceToHost, stream_handle));
        CHECK_CUDA(cudaMemcpyAsync(h_Knp.data(), st.d_2K_m_J.get(), st.tot_nonproj_ints * sizeof(double), cudaMemcpyDeviceToHost, stream_handle));
    }
    CHECK_CUDA(cudaStreamSynchronize(stream_handle));

    out_K_mibj.resize(n_lmo_pairs);
    out_J_ijmb.resize(n_lmo_pairs);
    out_L_mibj.resize(n_lmo_pairs);
    out_K_ivvv.resize(n_lmo_pairs);
    out_J_ikac_non_proj.resize(n_lmo_pairs);
    out_K_iakc_non_proj.resize(n_lmo_pairs);

    std::vector<int> unique_pairs;
    unique_pairs.reserve(n_lmo_pairs);
    for (int ij = 0; ij < n_lmo_pairs; ++ij) {
        if (ij_to_i_j[ij].first <= ij_to_i_j[ij].second) unique_pairs.push_back(ij);
    }

#pragma omp parallel for schedule(dynamic, 1)
    for (size_t ui = 0; ui < unique_pairs.size(); ++ui) {
        const int ij = unique_pairs[ui];
        const int i = ij_to_i_j[ij].first;
        const int j = ij_to_i_j[ij].second;
        const int ji = ij_to_ji[ij];
        const bool off_diag = (i != j);
        const int nl = static_cast<int>(lmopair_to_lmos[ij].size());
        const int np = n_pno[ij];
        const size_t ov_el = static_cast<size_t>(nl) * static_cast<size_t>(np);
        const size_t vvv_el = static_cast<size_t>(np) * static_cast<size_t>(np) * static_cast<size_t>(np);

        out_K_mibj[ij] = std::make_shared<Matrix>(nl, np);
        out_J_ijmb[ij] = std::make_shared<Matrix>(nl, np);
        out_K_ivvv[ij] = std::make_shared<Matrix>(np, np * np);
        if (ov_el > 0) {
            std::memcpy(out_K_mibj[ij]->pointer()[0], h_Km.data() + st.p_ov_off[ij], ov_el * sizeof(double));
            std::memcpy(out_J_ijmb[ij]->pointer()[0], h_Jm.data() + st.p_ov_off[ij], ov_el * sizeof(double));
        }
        if (vvv_el > 0) {
            std::memcpy(out_K_ivvv[ij]->pointer()[0], h_Kv.data() + st.p_ivvv_off[ij], vvv_el * sizeof(double));
        }
        out_L_mibj[ij] = out_K_mibj[ij]->clone();

        if (off_diag) {
            out_K_mibj[ji] = std::make_shared<Matrix>(nl, np);
            out_J_ijmb[ji] = out_J_ijmb[ij];
            out_K_ivvv[ji] = std::make_shared<Matrix>(np, np * np);
            if (ov_el > 0) {
                std::memcpy(out_K_mibj[ji]->pointer()[0], h_Km.data() + st.p_ov_off[ji], ov_el * sizeof(double));
            }
            if (vvv_el > 0) {
                std::memcpy(out_K_ivvv[ji]->pointer()[0], h_Kv.data() + st.p_ivvv_off[ji], vvv_el * sizeof(double));
            }
            out_L_mibj[ij]->scale(2.0);
            out_L_mibj[ij]->subtract(out_K_mibj[ji]);
            out_L_mibj[ji] = out_K_mibj[ji]->clone();
            out_L_mibj[ji]->scale(2.0);
            out_L_mibj[ji]->subtract(out_L_mibj[ij]);
        }

        if (i_j_to_ij_strong[i][j] != -1) {
            out_J_ikac_non_proj[ij].resize(nl);
            out_K_iakc_non_proj[ij].resize(nl);
            if (off_diag) {
                out_J_ikac_non_proj[ji].resize(nl);
                out_K_iakc_non_proj[ji].resize(nl);
            }
            for (int k_ij = 0; k_ij < nl; ++k_ij) {
                const int k = lmopair_to_lmos[ij][k_ij];
                const int kj = i_j_to_ij[k][j];
                const int np_kj = n_pno[kj];
                auto j_mat = std::make_shared<Matrix>(np, np_kj);
                auto k_mat = std::make_shared<Matrix>(np, np_kj);
                const size_t el = static_cast<size_t>(np) * static_cast<size_t>(np_kj);
                if (el > 0) {
                    const size_t off = st.np_edge_off[ij][k_ij];
                    std::memcpy(j_mat->pointer()[0], h_Jnp.data() + off, el * sizeof(double));
                    std::memcpy(k_mat->pointer()[0], h_Knp.data() + off, el * sizeof(double));
                }
                out_J_ikac_non_proj[ij][k_ij] = std::move(j_mat);
                out_K_iakc_non_proj[ij][k_ij] = std::move(k_mat);

                if (off_diag) {
                    const int ki = i_j_to_ij[k][i];
                    const int np_ki = n_pno[ki];
                    auto j_mat2 = std::make_shared<Matrix>(np, np_ki);
                    auto k_mat2 = std::make_shared<Matrix>(np, np_ki);
                    const size_t el2 = static_cast<size_t>(np) * static_cast<size_t>(np_ki);
                    if (el2 > 0) {
                        const size_t off2 = st.np_edge_off[ji][k_ij];
                        std::memcpy(j_mat2->pointer()[0], h_Jnp.data() + off2, el2 * sizeof(double));
                        std::memcpy(k_mat2->pointer()[0], h_Knp.data() + off2, el2 * sizeof(double));
                    }
                    out_J_ikac_non_proj[ji][k_ij] = std::move(j_mat2);
                    out_K_iakc_non_proj[ji][k_ij] = std::move(k_mat2);
                }
            }
        }
    }

    clear_device_integrals();
}

void DlpnoGpuCcsdState::ensure_device_outputs(
    double*& out_d_Fkc_all,
    double*& out_d_Fab_all,
    double*& out_d_Fai_all,
    double*& out_d_beta_all,
    double*& out_d_KA_all) {
    out_d_Fkc_all = out_d_Fab_all = out_d_Fai_all = out_d_beta_all = out_d_KA_all = nullptr;
    if (!impl_ || impl_->strong_pairs.empty()) return;
    impl_->ensure_lccsd_static();
    if (impl_->tot_fkc > 0) impl_->d_Fkc_all.ensure(impl_->tot_fkc, "CCSD d_Fkc_all");
    if (impl_->tot_fab > 0) impl_->d_Fab_all.ensure(impl_->tot_fab, "CCSD d_Fab_all");
    if (impl_->tot_fai > 0) impl_->d_Fai_all.ensure(impl_->tot_fai, "CCSD d_Fai_all");
    if (impl_->tot_beta > 0) impl_->d_beta_all.ensure(impl_->tot_beta, "CCSD d_beta_all");
    if (impl_->tot_ka > 0) impl_->d_KA_all.ensure(impl_->tot_ka, "CCSD d_KA_all");
    out_d_Fkc_all = impl_->d_Fkc_all.get();
    out_d_Fab_all = impl_->d_Fab_all.get();
    out_d_Fai_all = impl_->d_Fai_all.get();
    out_d_beta_all = impl_->d_beta_all.get();
    out_d_KA_all = impl_->d_KA_all.get();
}

void DlpnoGpuCcsdState::get_strong_pair_layout(
    std::vector<DlpnoGpuStrongPairRef>& out_refs,
    size_t& tot_fkc,
    size_t& tot_fab,
    size_t& tot_fai,
    size_t& tot_beta,
    size_t& tot_ka) const {
    out_refs.clear();
    if (!impl_) {
        tot_fkc = tot_fab = tot_fai = tot_beta = tot_ka = 0;
        return;
    }
    out_refs.reserve(impl_->strong_pairs.size());
    for (const auto& sp : impl_->strong_pairs) {
        out_refs.push_back({sp.ij, sp.ji, sp.i, sp.j, sp.nlmo, sp.npno, sp.off_diag,
                            sp.fkc_off, sp.fab_off, sp.fai_off, sp.beta_off, sp.ka_off});
    }
    tot_fkc = impl_->tot_fkc;
    tot_fab = impl_->tot_fab;
    tot_fai = impl_->tot_fai;
    tot_beta = impl_->tot_beta;
    tot_ka = impl_->tot_ka;
}

void DlpnoGpuCcsdState::t1_ints_device(
    const double* d_T_n_all,
    const std::vector<size_t>& pair_tn_off,
    const DlpnoGpuQHostRefs* host_q) {
    if (!impl_ || impl_->strong_pairs.empty()) return;
    if (!impl_->q_resident && (!host_q || !host_q->Qma_ij || !host_q->Qab_ij || !host_q->i_Qk_ij || !host_q->i_Qa_ij)) {
        throw PSIEXCEPTION("DLPNO cuEST LCCSD: host Q-tensor references missing for streamed t1_ints_device.");
    }
    impl_->ensure_lccsd_static();

    const double one = 1.0, minus_one = -1.0;
    if (impl_->q_resident) {
        const bool use_ms = (impl_->q_streams.n_streams > 0);
        impl_->g_t1_ints.run(stream_handle, d_T_n_all, nullptr, use_ms, [&]() {
            if (impl_->tot_qk > 0) {
                CHECK_CUDA(cudaMemcpyAsync(impl_->d_i_Qk_t1.get(), impl_->d_i_Qk.get(),
                                           impl_->tot_qk * sizeof(double), cudaMemcpyDeviceToDevice, stream_handle));
            }
            if (impl_->tot_qa > 0) {
                CHECK_CUDA(cudaMemcpyAsync(impl_->d_i_Qa_t1.get(), impl_->d_i_Qa.get(),
                                           impl_->tot_qa * sizeof(double), cudaMemcpyDeviceToDevice, stream_handle));
            }
            if (use_ms) impl_->q_streams.fork_from(stream_handle);
            const size_t n_ord = impl_->q_pair_order.size();
            for (size_t oi = 0; oi < n_ord; ++oi) {
                const int sidx = impl_->q_pair_order[oi];
                const auto& sp = impl_->strong_pairs[sidx];
                if (sp.naux == 0 || sp.nlmo == 0 || sp.npno == 0) continue;
                const int sid = use_ms ? static_cast<int>(oi % impl_->q_streams.n_streams) : 0;
                cudaStream_t s = use_ms ? impl_->q_streams.streams[sid] : stream_handle;
                cublasHandle_t h = use_ms ? impl_->q_streams.handles[sid] : cublas_handle;
                const double* d_qma = impl_->q_store.device_qma_ptr(sidx);
                const double* d_tn = d_T_n_all + pair_tn_off[sp.ij];
                const double* d_ti = d_tn + static_cast<size_t>(sp.i_ij) * sp.npno;
                double* d_qk_ij = impl_->d_i_Qk_t1.get() + sp.qk_ij_off;
                double* d_qa_ij = impl_->d_i_Qa_t1.get() + sp.qa_ij_off;
                const double* d_tj = sp.off_diag ? (d_tn + static_cast<size_t>(sp.j_ij) * sp.npno) : nullptr;
                double* d_qk_ji = sp.off_diag ? (impl_->d_i_Qk_t1.get() + sp.qk_ji_off) : nullptr;
                double* d_qa_ji = sp.off_diag ? (impl_->d_i_Qa_t1.get() + sp.qa_ji_off) : nullptr;

                CHECK_CUBLAS(cublasDgemv(
                    h, CUBLAS_OP_T, sp.npno, sp.naux * sp.nlmo,
                    &one, d_qma, sp.npno, d_ti, 1, &one, d_qk_ij, 1));
                CHECK_CUBLAS(cublasDgemm(
                    h, CUBLAS_OP_N, CUBLAS_OP_N,
                    sp.npno, sp.naux, sp.nlmo,
                    &minus_one, d_tn, sp.npno, d_qk_ij, sp.nlmo, &one, d_qa_ij, sp.npno));

                if (sp.off_diag) {
                    CHECK_CUBLAS(cublasDgemv(
                        h, CUBLAS_OP_T, sp.npno, sp.naux * sp.nlmo,
                        &one, d_qma, sp.npno, d_tj, 1, &one, d_qk_ji, 1));
                    CHECK_CUBLAS(cublasDgemm(
                        h, CUBLAS_OP_N, CUBLAS_OP_N,
                        sp.npno, sp.naux, sp.nlmo,
                        &minus_one, d_tn, sp.npno, d_qk_ji, sp.nlmo, &one, d_qa_ji, sp.npno));
                }

                if (!impl_->q_pack_tri) {
                    const double* d_qab = impl_->q_store.device_qab_ptr(sidx);
                    CHECK_CUBLAS(cublasDgemv(
                        h, CUBLAS_OP_T, sp.npno, sp.naux * sp.npno,
                        &one, d_qab, sp.npno, d_ti, 1, &one, d_qa_ij, 1));
                    if (sp.off_diag) {
                        CHECK_CUBLAS(cublasDgemv(
                            h, CUBLAS_OP_T, sp.npno, sp.naux * sp.npno,
                            &one, d_qab, sp.npno, d_tj, 1, &one, d_qa_ji, 1));
                    }
                } else {
                    double* d_qab_unp =
                        use_ms ? (impl_->d_q_pool.get() + static_cast<size_t>(sid) * impl_->q_slot_doubles)
                               : impl_->d_X.get();
                    const size_t unp_cap = use_ms ? impl_->q_slot_doubles : impl_->d_X.capacity();
                    const size_t vv_row = static_cast<size_t>(sp.npno) * static_cast<size_t>(sp.npno);
                    const int nq_max = static_cast<int>(
                        std::max<size_t>(1, std::min<size_t>(sp.naux, unp_cap / std::max<size_t>(1, vv_row))));
                    for (int q0 = 0; q0 < sp.naux; q0 += nq_max) {
                        const int nq = std::min(nq_max, sp.naux - q0);
                        impl_->q_store.unpack_qab_tile_device(sidx, q0, nq, d_qab_unp, s);
                        CHECK_CUBLAS(cublasDgemv(
                            h, CUBLAS_OP_T, sp.npno, nq * sp.npno,
                            &one, d_qab_unp, sp.npno, d_ti, 1, &one,
                            d_qa_ij + static_cast<size_t>(q0) * sp.npno, 1));
                        if (sp.off_diag) {
                            CHECK_CUBLAS(cublasDgemv(
                                h, CUBLAS_OP_T, sp.npno, nq * sp.npno,
                                &one, d_qab_unp, sp.npno, d_tj, 1, &one,
                                d_qa_ji + static_cast<size_t>(q0) * sp.npno, 1));
                        }
                    }
                }
            }
            if (use_ms) impl_->q_streams.join_to(stream_handle);
        });
    } else {
        const auto& Qma_ij = *host_q->Qma_ij;
        const auto& Qab_ij = *host_q->Qab_ij;
        const auto& i_Qk_ij = *host_q->i_Qk_ij;
        const auto& i_Qa_ij = *host_q->i_Qa_ij;
        impl_->h_qk_t1_dev.resize(impl_->tot_qk);
        impl_->h_qa_t1_dev.resize(impl_->tot_qa);
        const size_t scratch_doubles = std::max<size_t>(1ULL << 20, impl_->lccsd_scratch_budget / sizeof(double));

        for (const auto& sp : impl_->strong_pairs) {
            if (sp.naux == 0) continue;
            if (sp.nlmo == 0 || sp.npno == 0) {
                const size_t io_tot = static_cast<size_t>(sp.naux) * sp.nlmo;
                const size_t iv_tot = static_cast<size_t>(sp.naux) * sp.npno;
                if (io_tot > 0) {
                    std::memcpy(impl_->h_qk_t1_dev.data() + sp.qk_ij_off, i_Qk_ij[sp.ij]->pointer()[0], io_tot * sizeof(double));
                    if (sp.off_diag) {
                        std::memcpy(impl_->h_qk_t1_dev.data() + sp.qk_ji_off, i_Qk_ij[sp.ji]->pointer()[0], io_tot * sizeof(double));
                    }
                }
                if (iv_tot > 0) {
                    std::memcpy(impl_->h_qa_t1_dev.data() + sp.qa_ij_off, i_Qa_ij[sp.ij]->pointer()[0], iv_tot * sizeof(double));
                    if (sp.off_diag) {
                        std::memcpy(impl_->h_qa_t1_dev.data() + sp.qa_ji_off, i_Qa_ij[sp.ji]->pointer()[0], iv_tot * sizeof(double));
                    }
                }
                continue;
            }

            SharedMatrix qia_disk = host_q->write_qia_pno ? Impl::load_qia_disk(sp.ij, sp.naux, sp.nlmo, sp.npno, host_q->psio) : nullptr;
            SharedMatrix qab_disk = host_q->write_qab_pno ? Impl::load_qab_disk(sp.ij, sp.naux, sp.npno, host_q->psio) : nullptr;

            const size_t n_io_q = static_cast<size_t>(sp.nlmo);
            const size_t n_iv_q = static_cast<size_t>(sp.npno);
            const size_t per_q = static_cast<size_t>(sp.nlmo) * sp.npno + static_cast<size_t>(sp.npno) * sp.npno +
                                 static_cast<size_t>(sp.off_diag ? 2 : 1) * (n_io_q + n_iv_q);
            const int nq_max = static_cast<int>(std::max<size_t>(1, std::min<size_t>(sp.naux, scratch_doubles / std::max<size_t>(1, per_q))));

            const double* d_tn = d_T_n_all + pair_tn_off[sp.ij];
            const double* d_ti = d_tn + static_cast<size_t>(sp.i_ij) * sp.npno;
            const double* d_tj = sp.off_diag ? (d_tn + static_cast<size_t>(sp.j_ij) * sp.npno) : nullptr;

            for (int q0 = 0; q0 < sp.naux; q0 += nq_max) {
                const int nq = std::min(nq_max, sp.naux - q0);
                const size_t io_el = static_cast<size_t>(nq) * n_io_q;
                const size_t iv_el = static_cast<size_t>(nq) * n_iv_q;

                impl_->stage_qma_tile(sp.ij, q0, nq, sp.nlmo, sp.npno, Qma_ij, qia_disk);
                impl_->stage_qab_tile(sp.ij, q0, nq, sp.npno, Qab_ij, qab_disk);

                impl_->d_qk_t1_s.ensure(io_el, "CCSD dev-stream qk_t1_ij");
                impl_->d_qa_t1_s.ensure(iv_el, "CCSD dev-stream qa_t1_ij");
                impl_->h_qk_stage.ensure(io_el, "CCSD dev-stream h_qk_stage");
                impl_->h_qa_stage.ensure(iv_el, "CCSD dev-stream h_qa_stage");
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
                    impl_->d_qk_t1_ji_s.ensure(io_el, "CCSD dev-stream qk_t1_ji");
                    impl_->d_qa_t1_ji_s.ensure(iv_el, "CCSD dev-stream qa_t1_ji");
                    impl_->h_qk_ji_stage.ensure(io_el, "CCSD dev-stream h_qk_ji_stage");
                    impl_->h_qa_ji_stage.ensure(iv_el, "CCSD dev-stream h_qa_ji_stage");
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
                std::memcpy(impl_->h_qk_t1_dev.data() + sp.qk_ij_off + static_cast<size_t>(q0) * n_io_q,
                            impl_->h_qk_stage.get(), io_el * sizeof(double));
                std::memcpy(impl_->h_qa_t1_dev.data() + sp.qa_ij_off + static_cast<size_t>(q0) * n_iv_q,
                            impl_->h_qa_stage.get(), iv_el * sizeof(double));
                if (sp.off_diag) {
                    std::memcpy(impl_->h_qk_t1_dev.data() + sp.qk_ji_off + static_cast<size_t>(q0) * n_io_q,
                                impl_->h_qk_ji_stage.get(), io_el * sizeof(double));
                    std::memcpy(impl_->h_qa_t1_dev.data() + sp.qa_ji_off + static_cast<size_t>(q0) * n_iv_q,
                                impl_->h_qa_ji_stage.get(), iv_el * sizeof(double));
                }
            }
        }
    }
    impl_->n_t1_ints_calls++;
}

void DlpnoGpuCcsdState::t1_fock_q_terms_device(
    const double* d_T_n_all,
    const std::vector<size_t>& pair_tn_off,
    double*& out_d_Fkc_all,
    double*& out_d_Fab_all,
    double*& out_d_Fai_all,
    const DlpnoGpuQHostRefs* host_q) {
    out_d_Fkc_all = out_d_Fab_all = out_d_Fai_all = nullptr;
    if (!impl_ || impl_->strong_pairs.empty()) return;
    if (!impl_->q_resident && (!host_q || !host_q->Qma_ij || !host_q->Qab_ij || !host_q->i_Qk_ij || !host_q->i_Qa_ij)) {
        throw PSIEXCEPTION("DLPNO cuEST LCCSD: host Q-tensor references missing for streamed t1_fock_q_terms_device.");
    }
    impl_->ensure_lccsd_static();

    if (impl_->tot_fkc > 0) impl_->d_Fkc_all.ensure(impl_->tot_fkc, "CCSD d_Fkc_all");
    if (impl_->tot_fab > 0) impl_->d_Fab_all.ensure(impl_->tot_fab, "CCSD d_Fab_all");
    if (impl_->tot_fai > 0) impl_->d_Fai_all.ensure(impl_->tot_fai, "CCSD d_Fai_all");

    const double one = 1.0, two = 2.0, zero = 0.0, minus_one = -1.0;

    if (impl_->q_resident) {
        const bool use_ms = (impl_->q_streams.n_streams > 0);
        const size_t scratch_doubles = use_ms
                                           ? impl_->q_stream_scratch_doubles
                                           : std::max<size_t>(1ULL << 20, impl_->lccsd_scratch_budget / sizeof(double));
        impl_->g_t1_fock.run(stream_handle, d_T_n_all, nullptr, use_ms, [&]() {
            if (impl_->tot_fkc > 0) {
                CHECK_CUDA(cudaMemsetAsync(impl_->d_Fkc_all.get(), 0, impl_->tot_fkc * sizeof(double), stream_handle));
            }
            if (impl_->tot_fab > 0) {
                ccsd_init_fab_diag_batch_kernel<<<static_cast<unsigned int>(impl_->strong_pairs.size()), 128, 0, stream_handle>>>(
                    static_cast<int>(impl_->strong_pairs.size()), impl_->d_fab_spans.get(),
                    impl_->d_e_pno_strong.get(), impl_->d_Fab_all.get());
                CHECK_CUDA(cudaGetLastError());
            }
            if (impl_->tot_fai > 0) {
                CHECK_CUDA(cudaMemsetAsync(impl_->d_Fai_all.get(), 0, impl_->tot_fai * sizeof(double), stream_handle));
            }

            if (use_ms) impl_->q_streams.fork_from(stream_handle);
            const size_t n_ord = impl_->q_pair_order.size();
            for (size_t oi = 0; oi < n_ord; ++oi) {
                const int sidx = impl_->q_pair_order[oi];
                const auto& sp = impl_->strong_pairs[sidx];
                if (sp.naux == 0 || sp.nlmo == 0 || sp.npno == 0) continue;

                const int sid = use_ms ? static_cast<int>(oi % impl_->q_streams.n_streams) : 0;
                cudaStream_t s = use_ms ? impl_->q_streams.streams[sid] : stream_handle;
                cublasHandle_t h = use_ms ? impl_->q_streams.handles[sid] : cublas_handle;
                double* d_gam = use_ms ? (impl_->d_q_pool.get() + static_cast<size_t>(sid) * impl_->q_slot_doubles) : impl_->d_Gamma.get();
                double* d_z = use_ms ? (d_gam + impl_->q_off_z) : impl_->d_Z.get();
                double* d_zp = use_ms ? (d_gam + impl_->q_off_zp) : impl_->d_Zp.get();
                double* d_w = use_ms ? (d_gam + impl_->q_off_w) : impl_->d_W.get();
                double* d_wp = use_ms ? (d_gam + impl_->q_off_wp) : impl_->d_Wp.get();
                double* d_qab_tmp = use_ms ? (d_gam + impl_->q_off_qab_tmp) : impl_->d_qab_s.get();

                const size_t ov_row = static_cast<size_t>(sp.nlmo) * static_cast<size_t>(sp.npno);
                const size_t vv_row = static_cast<size_t>(sp.npno) * static_cast<size_t>(sp.npno);
                const size_t oo_row = static_cast<size_t>(sp.nlmo) * static_cast<size_t>(sp.nlmo);
                const size_t per_q = 2 * oo_row + 2 * ov_row + (impl_->q_pack_tri ? vv_row : 0) + 1;
                const int nq_max = static_cast<int>(std::max<size_t>(1, std::min<size_t>(sp.naux, scratch_doubles / std::max<size_t>(1, per_q))));

                const double* d_t = d_T_n_all + pair_tn_off[sp.ij];
                double* d_fkc = impl_->d_Fkc_all.get() + sp.fkc_off;
                double* d_fab = impl_->d_Fab_all.get() + sp.fab_off;
                double* d_fai = (!sp.off_diag) ? (impl_->d_Fai_all.get() + sp.fai_off) : nullptr;

                for (int q0 = 0; q0 < sp.naux; q0 += nq_max) {
                    const int nq = std::min(nq_max, sp.naux - q0);
                    const int ldp = nq * sp.nlmo;
                    const double* d_Ms = impl_->q_store.device_qma_ptr(sidx) + static_cast<size_t>(q0) * ov_row;
                    const double* d_Bs = nullptr;
                    if (impl_->q_pack_tri) {
                        impl_->q_store.unpack_qab_tile_device(sidx, q0, nq, d_qab_tmp, s);
                        d_Bs = d_qab_tmp;
                    } else {
                        d_Bs = impl_->q_store.device_qab_ptr(sidx) + static_cast<size_t>(q0) * vv_row;
                    }
                    const double* d_Qia = (!sp.off_diag) ? (impl_->d_i_Qa.get() + sp.qa_ij_off + static_cast<size_t>(q0) * sp.npno) : nullptr;
                    const double* d_Qik = (!sp.off_diag) ? (impl_->d_i_Qk.get() + sp.qk_ij_off + static_cast<size_t>(q0) * sp.nlmo) : nullptr;

                    CHECK_CUBLAS(cublasDgemv(h, CUBLAS_OP_T, static_cast<int>(ov_row), nq, &one, d_Ms, static_cast<int>(ov_row), d_t, 1, &zero, d_gam, 1));
                    CHECK_CUBLAS(cublasDgemv(h, CUBLAS_OP_N, static_cast<int>(ov_row), nq, &two, d_Ms, static_cast<int>(ov_row), d_gam, 1, &one, d_fkc, 1));
                    CHECK_CUBLAS(cublasDgemv(h, CUBLAS_OP_N, static_cast<int>(vv_row), nq, &two, d_Bs, static_cast<int>(vv_row), d_gam, 1, &one, d_fab, 1));

                    CHECK_CUBLAS(cublasDgemm(h, CUBLAS_OP_T, CUBLAS_OP_N, sp.nlmo, nq * sp.nlmo, sp.npno, &one, d_t, sp.npno, d_Ms, sp.npno, &zero, d_z, sp.nlmo));
                    CHECK_CUBLAS(cublasDgemm(h, CUBLAS_OP_T, CUBLAS_OP_N, sp.nlmo, nq * sp.npno, sp.npno, &one, d_t, sp.npno, d_Bs, sp.npno, &zero, d_w, sp.nlmo));

                    ccsd_pack_q_outer_to_row_outer_kernel<<<dim3(static_cast<unsigned int>(nq), static_cast<unsigned int>(sp.nlmo), 1), 128, 0, s>>>(nq, sp.nlmo, sp.nlmo, d_z, d_zp);
                    CHECK_CUDA(cudaGetLastError());
                    ccsd_pack_q_outer_to_row_outer_kernel<<<dim3(static_cast<unsigned int>(nq), static_cast<unsigned int>(sp.npno), 1), 128, 0, s>>>(nq, sp.npno, sp.nlmo, d_w, d_wp);
                    CHECK_CUDA(cudaGetLastError());

                    CHECK_CUBLAS(cublasDgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, sp.npno, sp.nlmo, ldp, &minus_one, d_Ms, sp.npno, d_zp, ldp, &one, d_fkc, sp.npno));
                    CHECK_CUBLAS(cublasDgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, sp.npno, sp.npno, ldp, &minus_one, d_Ms, sp.npno, d_wp, ldp, &one, d_fab, sp.npno));

                    if (!sp.off_diag) {
                        CHECK_CUBLAS(cublasDgemv(h, CUBLAS_OP_N, sp.npno, nq, &two, d_Qia, sp.npno, d_gam, 1, &one, d_fai, 1));
                        CHECK_CUBLAS(cublasDgemv(h, CUBLAS_OP_T, ldp, sp.npno, &minus_one, d_wp, ldp, d_Qik, 1, &one, d_fai, 1));
                    }
                }
            }
            if (use_ms) impl_->q_streams.join_to(stream_handle);
        });
    } else {
        if (impl_->tot_fkc > 0) {
            CHECK_CUDA(cudaMemsetAsync(impl_->d_Fkc_all.get(), 0, impl_->tot_fkc * sizeof(double), stream_handle));
        }
        if (impl_->tot_fab > 0) {
            ccsd_init_fab_diag_batch_kernel<<<static_cast<unsigned int>(impl_->strong_pairs.size()), 128, 0, stream_handle>>>(
                static_cast<int>(impl_->strong_pairs.size()), impl_->d_fab_spans.get(),
                impl_->d_e_pno_strong.get(), impl_->d_Fab_all.get());
            CHECK_CUDA(cudaGetLastError());
        }
        if (impl_->tot_fai > 0) {
            CHECK_CUDA(cudaMemsetAsync(impl_->d_Fai_all.get(), 0, impl_->tot_fai * sizeof(double), stream_handle));
        }

        const size_t scratch_doubles = std::max<size_t>(1ULL << 20, impl_->lccsd_scratch_budget / sizeof(double));
        for (const auto& sp : impl_->strong_pairs) {
            if (sp.naux == 0 || sp.nlmo == 0 || sp.npno == 0) continue;

            const size_t ov_row = static_cast<size_t>(sp.nlmo) * static_cast<size_t>(sp.npno);
            const size_t vv_row = static_cast<size_t>(sp.npno) * static_cast<size_t>(sp.npno);
            const size_t oo_row = static_cast<size_t>(sp.nlmo) * static_cast<size_t>(sp.nlmo);
            const size_t per_q = 2 * oo_row + 3 * ov_row + vv_row + 1 +
                                 (!sp.off_diag ? (static_cast<size_t>(sp.nlmo) + sp.npno) : 0);
            const int nq_max = static_cast<int>(std::max<size_t>(1, std::min<size_t>(sp.naux, scratch_doubles / std::max<size_t>(1, per_q))));

            SharedMatrix qia_disk = host_q->write_qia_pno ? Impl::load_qia_disk(sp.ij, sp.naux, sp.nlmo, sp.npno, host_q->psio) : nullptr;
            SharedMatrix qab_disk = host_q->write_qab_pno ? Impl::load_qab_disk(sp.ij, sp.naux, sp.npno, host_q->psio) : nullptr;

            const double* d_t = d_T_n_all + pair_tn_off[sp.ij];
            double* d_fkc = impl_->d_Fkc_all.get() + sp.fkc_off;
            double* d_fab = impl_->d_Fab_all.get() + sp.fab_off;
            double* d_fai = (!sp.off_diag) ? (impl_->d_Fai_all.get() + sp.fai_off) : nullptr;

            for (int q0 = 0; q0 < sp.naux; q0 += nq_max) {
                const int nq = std::min(nq_max, sp.naux - q0);
                const int ldp = nq * sp.nlmo;
                impl_->stage_qma_tile(sp.ij, q0, nq, sp.nlmo, sp.npno, *host_q->Qma_ij, qia_disk);
                impl_->stage_qab_tile(sp.ij, q0, nq, sp.npno, *host_q->Qab_ij, qab_disk);
                const double* d_Ms = impl_->d_qma_s.get();
                const double* d_Bs = impl_->d_qab_s.get();
                const double* d_Qia = nullptr;
                const double* d_Qik = nullptr;
                if (!sp.off_diag) {
                    const size_t io_el = static_cast<size_t>(nq) * sp.nlmo;
                    const size_t iv_el = static_cast<size_t>(nq) * sp.npno;
                    impl_->h_qk_stage.ensure(io_el, "CCSD dev-fock h_qk_stage");
                    impl_->h_qa_stage.ensure(iv_el, "CCSD dev-fock h_qa_stage");
                    impl_->d_qk_s.ensure(io_el, "CCSD dev-fock d_qk_s");
                    impl_->d_qa_s.ensure(iv_el, "CCSD dev-fock d_qa_s");
                    std::memcpy(impl_->h_qk_stage.get(), (*host_q->i_Qk_ij)[sp.ij]->pointer()[q0], io_el * sizeof(double));
                    std::memcpy(impl_->h_qa_stage.get(), (*host_q->i_Qa_ij)[sp.ij]->pointer()[q0], iv_el * sizeof(double));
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

    out_d_Fkc_all = impl_->d_Fkc_all.get();
    out_d_Fab_all = impl_->d_Fab_all.get();
    out_d_Fai_all = impl_->d_Fai_all.get();
    impl_->n_t1_fock_calls++;
}

void DlpnoGpuCcsdState::compute_beta_device(
    const double* d_T2_all,
    const std::vector<size_t>& pair_t2_off,
    double*& out_d_beta_all,
    const DlpnoGpuQHostRefs* host_q) {
    out_d_beta_all = nullptr;
    if (!impl_ || impl_->strong_pairs.empty()) return;
    if (!impl_->q_resident && (!host_q || !host_q->Qma_ij)) {
        throw PSIEXCEPTION("DLPNO cuEST LCCSD: host Q-tensor references missing for streamed compute_beta_device.");
    }
    impl_->ensure_lccsd_static();

    if (impl_->tot_beta > 0) impl_->d_beta_all.ensure(impl_->tot_beta, "CCSD d_beta_all");

    const double one = 1.0, zero = 0.0;
    if (impl_->q_resident) {
        const bool use_ms = (impl_->q_streams.n_streams > 0);
        const size_t scratch_doubles = use_ms
                                           ? impl_->q_stream_scratch_doubles
                                           : std::max<size_t>(1ULL << 20, impl_->lccsd_scratch_budget / sizeof(double));
        impl_->g_beta.run(stream_handle, d_T2_all, nullptr, use_ms, [&]() {
            if (impl_->tot_beta > 0) {
                CHECK_CUDA(cudaMemsetAsync(impl_->d_beta_all.get(), 0, impl_->tot_beta * sizeof(double), stream_handle));
            }
            if (use_ms) impl_->q_streams.fork_from(stream_handle);
            const size_t n_ord = impl_->q_pair_order.size();
            for (size_t oi = 0; oi < n_ord; ++oi) {
                const int sidx = impl_->q_pair_order[oi];
                const auto& sp = impl_->strong_pairs[sidx];
                if (sp.naux == 0 || sp.nlmo == 0) continue;

                const int sid = use_ms ? static_cast<int>(oi % impl_->q_streams.n_streams) : 0;
                cudaStream_t s = use_ms ? impl_->q_streams.streams[sid] : stream_handle;
                cublasHandle_t h = use_ms ? impl_->q_streams.handles[sid] : cublas_handle;
                double* d_x = use_ms ? (impl_->d_q_pool.get() + static_cast<size_t>(sid) * impl_->q_slot_doubles) : impl_->d_X.get();
                double* d_y = use_ms ? (d_x + impl_->q_off_xy_y) : impl_->d_Y.get();

                double* d_beta = impl_->d_beta_all.get() + sp.beta_off;
                const double* d_qk_ij = impl_->d_i_Qk_t1.get() + sp.qk_ij_off;
                const double* d_qk_ji = impl_->d_i_Qk_t1.get() + sp.qk_ji_off;
                CHECK_CUBLAS(cublasDgemm(h, CUBLAS_OP_N, CUBLAS_OP_T, sp.nlmo, sp.nlmo, sp.naux, &one, d_qk_ji, sp.nlmo, d_qk_ij, sp.nlmo, &zero, d_beta, sp.nlmo));

                if (sp.npno == 0) continue;
                const double* d_tij = d_T2_all + pair_t2_off[sp.ij];
                const size_t ov_row = static_cast<size_t>(sp.nlmo) * static_cast<size_t>(sp.npno);
                const int nq_max = static_cast<int>(std::max<size_t>(1, std::min<size_t>(sp.naux, scratch_doubles / std::max<size_t>(1, 2 * ov_row))));
                for (int q0 = 0; q0 < sp.naux; q0 += nq_max) {
                    const int nq = std::min(nq_max, sp.naux - q0);
                    const int ld = nq * sp.npno;
                    const double* d_qma = impl_->q_store.device_qma_ptr(sidx) + static_cast<size_t>(q0) * ov_row;
                    ccsd_pack_q_outer_to_row_outer_kernel<<<dim3(static_cast<unsigned int>(nq), static_cast<unsigned int>(sp.nlmo), 1), 128, 0, s>>>(nq, sp.nlmo, sp.npno, d_qma, d_x);
                    CHECK_CUDA(cudaGetLastError());
                    CHECK_CUBLAS(cublasDgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, sp.npno, sp.nlmo * nq, sp.npno, &one, d_tij, sp.npno, d_x, sp.npno, &zero, d_y, sp.npno));
                    CHECK_CUBLAS(cublasDgemm(h, CUBLAS_OP_T, CUBLAS_OP_N, sp.nlmo, sp.nlmo, ld, &one, d_x, ld, d_y, ld, &one, d_beta, sp.nlmo));
                }
            }
            if (use_ms) impl_->q_streams.join_to(stream_handle);
        });
    } else {
        if (impl_->tot_beta > 0) {
            CHECK_CUDA(cudaMemsetAsync(impl_->d_beta_all.get(), 0, impl_->tot_beta * sizeof(double), stream_handle));
        }
        const size_t scratch_doubles = std::max<size_t>(1ULL << 20, impl_->lccsd_scratch_budget / sizeof(double));
        for (const auto& sp : impl_->strong_pairs) {
            if (sp.naux == 0 || sp.nlmo == 0) continue;
            double* d_beta = impl_->d_beta_all.get() + sp.beta_off;
            SharedMatrix qia_disk =
                (sp.npno > 0 && host_q->write_qia_pno) ? Impl::load_qia_disk(sp.ij, sp.naux, sp.nlmo, sp.npno, host_q->psio) : nullptr;
            const size_t ov_row = static_cast<size_t>(sp.nlmo) * static_cast<size_t>(sp.npno);
            const size_t per_q = 3 * ov_row + static_cast<size_t>(sp.off_diag ? 2 : 1) * sp.nlmo;
            const int nq_max = static_cast<int>(std::max<size_t>(1, std::min<size_t>(sp.naux, scratch_doubles / std::max<size_t>(1, per_q))));
            const double* d_tij = (sp.npno > 0) ? (d_T2_all + pair_t2_off[sp.ij]) : nullptr;

            for (int q0 = 0; q0 < sp.naux; q0 += nq_max) {
                const int nq = std::min(nq_max, sp.naux - q0);
                const size_t io_el = static_cast<size_t>(nq) * sp.nlmo;
                impl_->h_qk_stage.ensure(io_el, "CCSD dev-beta h_qk_stage");
                impl_->d_qk_s.ensure(io_el, "CCSD dev-beta d_qk_s");
                std::memcpy(impl_->h_qk_stage.get(),
                            impl_->h_qk_t1_dev.data() + sp.qk_ij_off + static_cast<size_t>(q0) * sp.nlmo,
                            io_el * sizeof(double));
                CHECK_CUDA(cudaMemcpyAsync(impl_->d_qk_s.get(), impl_->h_qk_stage.get(), io_el * sizeof(double),
                                           cudaMemcpyHostToDevice, stream_handle));
                const double* d_qk_ji = impl_->d_qk_s.get();
                if (sp.off_diag) {
                    impl_->h_qk_ji_stage.ensure(io_el, "CCSD dev-beta h_qk_ji_stage");
                    impl_->d_qk_ji_s.ensure(io_el, "CCSD dev-beta d_qk_ji_s");
                    std::memcpy(impl_->h_qk_ji_stage.get(),
                                impl_->h_qk_t1_dev.data() + sp.qk_ji_off + static_cast<size_t>(q0) * sp.nlmo,
                                io_el * sizeof(double));
                    CHECK_CUDA(cudaMemcpyAsync(impl_->d_qk_ji_s.get(), impl_->h_qk_ji_stage.get(), io_el * sizeof(double),
                                               cudaMemcpyHostToDevice, stream_handle));
                    d_qk_ji = impl_->d_qk_ji_s.get();
                }

                CHECK_CUBLAS(cublasDgemm(cublas_handle, CUBLAS_OP_N, CUBLAS_OP_T, sp.nlmo, sp.nlmo, nq, &one, d_qk_ji, sp.nlmo, impl_->d_qk_s.get(), sp.nlmo, &one, d_beta, sp.nlmo));

                if (sp.npno > 0) {
                    const int ld = nq * sp.npno;
                    const size_t xy_el = static_cast<size_t>(sp.nlmo) * static_cast<size_t>(ld);
                    impl_->stage_qma_tile(sp.ij, q0, nq, sp.nlmo, sp.npno, *host_q->Qma_ij, qia_disk);
                    impl_->d_X.ensure(xy_el, "CCSD dev-beta d_X");
                    impl_->d_Y.ensure(xy_el, "CCSD dev-beta d_Y");

                    ccsd_pack_q_outer_to_row_outer_kernel<<<dim3(static_cast<unsigned int>(nq), static_cast<unsigned int>(sp.nlmo), 1), 128, 0, stream_handle>>>(nq, sp.nlmo, sp.npno, impl_->d_qma_s.get(), impl_->d_X.get());
                    CHECK_CUDA(cudaGetLastError());

                    CHECK_CUBLAS(cublasDgemm(cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N, sp.npno, sp.nlmo * nq, sp.npno, &one, d_tij, sp.npno, impl_->d_X.get(), sp.npno, &zero, impl_->d_Y.get(), sp.npno));
                    CHECK_CUBLAS(cublasDgemm(cublas_handle, CUBLAS_OP_T, CUBLAS_OP_N, sp.nlmo, sp.nlmo, ld, &one, impl_->d_X.get(), ld, impl_->d_Y.get(), ld, &one, d_beta, sp.nlmo));
                }
                CHECK_CUDA(cudaStreamSynchronize(stream_handle));
            }
        }
    }

    out_d_beta_all = impl_->d_beta_all.get();
    impl_->n_beta_calls++;
}

void DlpnoGpuCcsdState::compute_K_and_A_device(
    const double* d_T_n_all,
    const std::vector<size_t>& pair_tn_off,
    const double* d_T2_all,
    const std::vector<size_t>& pair_t2_off,
    double*& out_d_KA_all,
    const DlpnoGpuQHostRefs* host_q) {
    out_d_KA_all = nullptr;
    if (!impl_ || impl_->strong_pairs.empty()) return;
    if (!impl_->q_resident && (!host_q || !host_q->Qma_ij || !host_q->Qab_ij)) {
        throw PSIEXCEPTION("DLPNO cuEST LCCSD: host Q-tensor references missing for streamed compute_K_and_A_device.");
    }
    impl_->ensure_lccsd_static();

    if (impl_->tot_ka > 0) impl_->d_KA_all.ensure(impl_->tot_ka, "CCSD d_KA_all");

    const double one = 1.0, zero = 0.0, minus_one = -1.0;
    if (impl_->q_resident) {
        const bool use_ms = (impl_->q_streams.n_streams > 0);
        const size_t scratch_doubles = use_ms
                                           ? impl_->q_stream_scratch_doubles
                                           : std::max<size_t>(1ULL << 20, impl_->lccsd_scratch_budget / sizeof(double));
        impl_->g_ka.run(stream_handle, d_T_n_all, d_T2_all, use_ms, [&]() {
            if (impl_->tot_ka > 0) {
                CHECK_CUDA(cudaMemsetAsync(impl_->d_KA_all.get(), 0, impl_->tot_ka * sizeof(double), stream_handle));
            }
            if (use_ms) impl_->q_streams.fork_from(stream_handle);
            const size_t n_ord = impl_->q_pair_order.size();
            for (size_t oi = 0; oi < n_ord; ++oi) {
                const int sidx = impl_->q_pair_order[oi];
                const auto& sp = impl_->strong_pairs[sidx];
                if (sp.naux == 0 || sp.npno == 0) continue;

                const int sid = use_ms ? static_cast<int>(oi % impl_->q_streams.n_streams) : 0;
                cudaStream_t s = use_ms ? impl_->q_streams.streams[sid] : stream_handle;
                cublasHandle_t h = use_ms ? impl_->q_streams.handles[sid] : cublas_handle;
                double* d_x = use_ms ? (impl_->d_q_pool.get() + static_cast<size_t>(sid) * impl_->q_slot_doubles) : impl_->d_X.get();
                double* d_y = use_ms ? (d_x + impl_->q_off_xy_y) : impl_->d_Y.get();
                double* d_m = use_ms ? (d_x + impl_->q_off_m) : impl_->d_M.get();

                double* d_ka = impl_->d_KA_all.get() + sp.ka_off;
                const double* d_tn = d_T_n_all + pair_tn_off[sp.ij];
                const double* d_tij = d_T2_all + pair_t2_off[sp.ij];
                const size_t ov_row = static_cast<size_t>(sp.nlmo) * static_cast<size_t>(sp.npno);
                const size_t vv_row = static_cast<size_t>(sp.npno) * static_cast<size_t>(sp.npno);

                const double* d_qa_ij = impl_->d_i_Qa_t1.get() + sp.qa_ij_off;
                const double* d_qa_ji = impl_->d_i_Qa_t1.get() + sp.qa_ji_off;
                CHECK_CUBLAS(cublasDgemm(h, CUBLAS_OP_N, CUBLAS_OP_T, sp.npno, sp.npno, sp.naux, &one, d_qa_ji, sp.npno, d_qa_ij, sp.npno, &zero, d_ka, sp.npno));

                const size_t per_q = 2 * vv_row + ov_row;
                const int nq_max = static_cast<int>(std::max<size_t>(1, std::min<size_t>(sp.naux, scratch_doubles / std::max<size_t>(1, per_q))));
                for (int q0 = 0; q0 < sp.naux; q0 += nq_max) {
                    const int nq = std::min(nq_max, sp.naux - q0);
                    const int ld = nq * sp.npno;
                    const double* d_qab = nullptr;
                    if (impl_->q_pack_tri) {
                        // Reuse d_y (idle until after pack kernel) to unpack packed Qab with zero extra scratch.
                        impl_->q_store.unpack_qab_tile_device(sidx, q0, nq, d_y, s);
                        d_qab = d_y;
                    } else {
                        d_qab = impl_->q_store.device_qab_ptr(sidx) + static_cast<size_t>(q0) * vv_row;
                    }
                    ccsd_pack_q_outer_to_row_outer_kernel<<<dim3(static_cast<unsigned int>(nq), static_cast<unsigned int>(sp.npno), 1), 128, 0, s>>>(nq, sp.npno, sp.npno, d_qab, d_x);
                    CHECK_CUDA(cudaGetLastError());

                    if (sp.nlmo > 0) {
                        const double* d_qma = impl_->q_store.device_qma_ptr(sidx) + static_cast<size_t>(q0) * ov_row;
                        ccsd_pack_q_outer_to_row_outer_kernel<<<dim3(static_cast<unsigned int>(nq), static_cast<unsigned int>(sp.nlmo), 1), 128, 0, s>>>(nq, sp.nlmo, sp.npno, d_qma, d_m);
                        CHECK_CUDA(cudaGetLastError());
                        CHECK_CUBLAS(cublasDgemm(h, CUBLAS_OP_N, CUBLAS_OP_T, ld, sp.npno, sp.nlmo, &minus_one, d_m, ld, d_tn, sp.npno, &one, d_x, ld));
                    }
                    CHECK_CUBLAS(cublasDgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, sp.npno, sp.npno * nq, sp.npno, &one, d_tij, sp.npno, d_x, sp.npno, &zero, d_y, sp.npno));
                    CHECK_CUBLAS(cublasDgemm(h, CUBLAS_OP_T, CUBLAS_OP_N, sp.npno, sp.npno, ld, &one, d_x, ld, d_y, ld, &one, d_ka, sp.npno));
                }
            }
            if (use_ms) impl_->q_streams.join_to(stream_handle);
        });
    } else {
        if (impl_->tot_ka > 0) {
            CHECK_CUDA(cudaMemsetAsync(impl_->d_KA_all.get(), 0, impl_->tot_ka * sizeof(double), stream_handle));
        }
        const size_t scratch_doubles = std::max<size_t>(1ULL << 20, impl_->lccsd_scratch_budget / sizeof(double));
        for (const auto& sp : impl_->strong_pairs) {
            if (sp.naux == 0 || sp.npno == 0) continue;
            double* d_ka = impl_->d_KA_all.get() + sp.ka_off;
            const double* d_tn = d_T_n_all + pair_tn_off[sp.ij];
            const double* d_tij = d_T2_all + pair_t2_off[sp.ij];
            const size_t ov_row = static_cast<size_t>(sp.nlmo) * static_cast<size_t>(sp.npno);
            const size_t vv_row = static_cast<size_t>(sp.npno) * static_cast<size_t>(sp.npno);
            SharedMatrix qia_disk =
                (sp.nlmo > 0 && host_q->write_qia_pno) ? Impl::load_qia_disk(sp.ij, sp.naux, sp.nlmo, sp.npno, host_q->psio) : nullptr;
            SharedMatrix qab_disk =
                host_q->write_qab_pno ? Impl::load_qab_disk(sp.ij, sp.naux, sp.npno, host_q->psio) : nullptr;
            const size_t per_q = 3 * vv_row + 2 * ov_row + static_cast<size_t>(sp.off_diag ? 2 : 1) * sp.npno;
            const int nq_max = static_cast<int>(std::max<size_t>(1, std::min<size_t>(sp.naux, scratch_doubles / std::max<size_t>(1, per_q))));

            for (int q0 = 0; q0 < sp.naux; q0 += nq_max) {
                const int nq = std::min(nq_max, sp.naux - q0);
                const int ld = nq * sp.npno;
                const size_t iv_el = static_cast<size_t>(nq) * sp.npno;
                const size_t xy_el = static_cast<size_t>(sp.npno) * static_cast<size_t>(ld);
                const size_t m_el = static_cast<size_t>(sp.nlmo) * static_cast<size_t>(ld);

                impl_->h_qa_stage.ensure(iv_el, "CCSD dev-KA h_qa_stage");
                impl_->d_qa_s.ensure(iv_el, "CCSD dev-KA d_qa_s");
                std::memcpy(impl_->h_qa_stage.get(),
                            impl_->h_qa_t1_dev.data() + sp.qa_ij_off + static_cast<size_t>(q0) * sp.npno,
                            iv_el * sizeof(double));
                CHECK_CUDA(cudaMemcpyAsync(impl_->d_qa_s.get(), impl_->h_qa_stage.get(), iv_el * sizeof(double),
                                           cudaMemcpyHostToDevice, stream_handle));
                const double* d_qa_ji = impl_->d_qa_s.get();
                if (sp.off_diag) {
                    impl_->h_qa_ji_stage.ensure(iv_el, "CCSD dev-KA h_qa_ji_stage");
                    impl_->d_qa_ji_s.ensure(iv_el, "CCSD dev-KA d_qa_ji_s");
                    std::memcpy(impl_->h_qa_ji_stage.get(),
                                impl_->h_qa_t1_dev.data() + sp.qa_ji_off + static_cast<size_t>(q0) * sp.npno,
                                iv_el * sizeof(double));
                    CHECK_CUDA(cudaMemcpyAsync(impl_->d_qa_ji_s.get(), impl_->h_qa_ji_stage.get(), iv_el * sizeof(double),
                                               cudaMemcpyHostToDevice, stream_handle));
                    d_qa_ji = impl_->d_qa_ji_s.get();
                }

                CHECK_CUBLAS(cublasDgemm(cublas_handle, CUBLAS_OP_N, CUBLAS_OP_T, sp.npno, sp.npno, nq, &one, d_qa_ji, sp.npno, impl_->d_qa_s.get(), sp.npno, &one, d_ka, sp.npno));

                impl_->stage_qab_tile(sp.ij, q0, nq, sp.npno, *host_q->Qab_ij, qab_disk);
                impl_->d_X.ensure(xy_el, "CCSD dev-KA d_X");
                impl_->d_Y.ensure(xy_el, "CCSD dev-KA d_Y");

                ccsd_pack_q_outer_to_row_outer_kernel<<<dim3(static_cast<unsigned int>(nq), static_cast<unsigned int>(sp.npno), 1), 128, 0, stream_handle>>>(nq, sp.npno, sp.npno, impl_->d_qab_s.get(), impl_->d_X.get());
                CHECK_CUDA(cudaGetLastError());

                if (sp.nlmo > 0) {
                    impl_->stage_qma_tile(sp.ij, q0, nq, sp.nlmo, sp.npno, *host_q->Qma_ij, qia_disk);
                    impl_->d_M.ensure(m_el, "CCSD dev-KA d_M");
                    ccsd_pack_q_outer_to_row_outer_kernel<<<dim3(static_cast<unsigned int>(nq), static_cast<unsigned int>(sp.nlmo), 1), 128, 0, stream_handle>>>(nq, sp.nlmo, sp.npno, impl_->d_qma_s.get(), impl_->d_M.get());
                    CHECK_CUDA(cudaGetLastError());

                    CHECK_CUBLAS(cublasDgemm(cublas_handle, CUBLAS_OP_N, CUBLAS_OP_T, ld, sp.npno, sp.nlmo, &minus_one, impl_->d_M.get(), ld, d_tn, sp.npno, &one, impl_->d_X.get(), ld));
                }

                CHECK_CUBLAS(cublasDgemm(cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N, sp.npno, sp.npno * nq, sp.npno, &one, d_tij, sp.npno, impl_->d_X.get(), sp.npno, &zero, impl_->d_Y.get(), sp.npno));
                CHECK_CUBLAS(cublasDgemm(cublas_handle, CUBLAS_OP_T, CUBLAS_OP_N, sp.npno, sp.npno, ld, &one, impl_->d_X.get(), ld, impl_->d_Y.get(), ld, &one, d_ka, sp.npno));

                CHECK_CUDA(cudaStreamSynchronize(stream_handle));
            }
        }
    }

    out_d_KA_all = impl_->d_KA_all.get();
    impl_->n_ka_calls++;
}

void DlpnoGpuCcsdState::fused_q_terms_streamed_device(
    const double* d_T_n_all,
    const std::vector<size_t>& pair_tn_off,
    const double* d_T2_all,
    const std::vector<size_t>& pair_t2_off,
    double*& out_d_Fkc_all,
    double*& out_d_Fab_all,
    double*& out_d_Fai_all,
    double*& out_d_beta_all,
    double*& out_d_KA_all,
    const DlpnoGpuQHostRefs* host_q) {
    out_d_Fkc_all = out_d_Fab_all = out_d_Fai_all = out_d_beta_all = out_d_KA_all = nullptr;
    if (!impl_ || impl_->strong_pairs.empty()) return;
    if (!host_q || !host_q->Qma_ij || !host_q->Qab_ij || !host_q->i_Qk_ij || !host_q->i_Qa_ij) {
        throw PSIEXCEPTION("DLPNO cuEST LCCSD: host Q-tensor references missing for fused_q_terms_streamed_device.");
    }
    impl_->ensure_lccsd_static();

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
    if (impl_->tot_beta > 0) {
        impl_->d_beta_all.ensure(impl_->tot_beta, "CCSD d_beta_all");
        CHECK_CUDA(cudaMemsetAsync(impl_->d_beta_all.get(), 0, impl_->tot_beta * sizeof(double), stream_handle));
    }
    if (impl_->tot_ka > 0) {
        impl_->d_KA_all.ensure(impl_->tot_ka, "CCSD d_KA_all");
        CHECK_CUDA(cudaMemsetAsync(impl_->d_KA_all.get(), 0, impl_->tot_ka * sizeof(double), stream_handle));
    }

    if (!impl_->q_copy_stream) {
        CHECK_CUDA(cudaStreamCreateWithFlags(&impl_->q_copy_stream, cudaStreamNonBlocking));
    }
    for (int s = 0; s < 2; ++s) {
        if (!impl_->q_h2d_done[s]) {
            CHECK_CUDA(cudaEventCreateWithFlags(&impl_->q_h2d_done[s], cudaEventDisableTiming));
        }
        if (!impl_->q_comp_done[s]) {
            CHECK_CUDA(cudaEventCreateWithFlags(&impl_->q_comp_done[s], cudaEventDisableTiming));
        }
    }

    // Cap double-buffered tile budget to avoid excessive pinned host allocations while keeping full pairs in 1 tile.
    const size_t tile_budget_bytes = std::min<size_t>(impl_->lccsd_scratch_budget, 2ULL << 30);
    const size_t scratch_doubles = std::max<size_t>(1ULL << 20, tile_budget_bytes / sizeof(double));
    const size_t ns = impl_->strong_pairs.size();

    std::vector<int> active_sp;
    std::vector<int> sp_nq_max(ns, 1);
    active_sp.reserve(ns);

    size_t max_qma_el = 0, max_qab_el = 0, max_qk_el = 0, max_qa_el = 0;
    size_t max_gam = 0, max_z = 0, max_w = 0, max_x = 0, max_y = 0, max_m = 0;
    bool any_off_diag_qk = false, any_off_diag_qa = false;

    const bool store_qma = (!host_q->write_qia_pno && impl_->q_store.has_qma());
    const bool store_qab = (!host_q->write_qab_pno && impl_->q_store.has_qab());

    for (size_t si = 0; si < ns; ++si) {
        const auto& sp = impl_->strong_pairs[si];
        if (sp.naux == 0 || (sp.nlmo == 0 && sp.npno == 0)) continue;
        active_sp.push_back(static_cast<int>(si));

        const size_t ov_row = static_cast<size_t>(sp.nlmo) * static_cast<size_t>(sp.npno);
        const size_t vv_row = static_cast<size_t>(sp.npno) * static_cast<size_t>(sp.npno);
        const size_t oo_row = static_cast<size_t>(sp.nlmo) * static_cast<size_t>(sp.nlmo);
        const size_t io_mult = sp.off_diag ? 2ULL : 1ULL;
        const size_t tri_extra = (store_qab && impl_->q_pack_tri) ? (2ULL * qab_tri_row_elems(sp.npno)) : 0ULL;
        const size_t per_q =
            2ULL * (ov_row + vv_row + io_mult * (static_cast<size_t>(sp.nlmo) + static_cast<size_t>(sp.npno))) +
            tri_extra + (2ULL * oo_row + 3ULL * ov_row + 2ULL * vv_row + 1ULL);
        const int nq_max = static_cast<int>(
            std::max<size_t>(1, std::min<size_t>(sp.naux, scratch_doubles / std::max<size_t>(1, per_q))));
        sp_nq_max[si] = nq_max;

        const size_t nq = static_cast<size_t>(nq_max);
        if (sp.nlmo > 0 && sp.npno > 0) {
            max_qma_el = std::max(max_qma_el, nq * ov_row);
            max_gam = std::max(max_gam, nq);
            max_z = std::max(max_z, nq * oo_row);
            max_w = std::max(max_w, nq * ov_row);
            max_m = std::max(max_m, nq * ov_row);
            max_y = std::max(max_y, nq * ov_row);
        }
        if (sp.npno > 0) {
            max_qab_el = std::max(max_qab_el, nq * vv_row);
            max_qa_el = std::max(max_qa_el, nq * static_cast<size_t>(sp.npno));
            max_x = std::max(max_x, nq * vv_row);
            max_y = std::max(max_y, nq * vv_row);
            if (sp.off_diag) any_off_diag_qa = true;
        }
        if (sp.nlmo > 0) {
            max_qk_el = std::max(max_qk_el, nq * static_cast<size_t>(sp.nlmo));
            if (sp.off_diag) any_off_diag_qk = true;
        }
    }

    // Pre-allocate all double-buffered host/device tile buffers and compute scratch ONCE (zero mid-loop reallocs!).
    for (int s = 0; s < 2; ++s) {
        if (max_qma_el > 0) {
            if (!store_qma) impl_->h_qma_db[s].ensure(max_qma_el, "CCSD fused h_qma_db");
            impl_->d_qma_db[s].ensure(max_qma_el, "CCSD fused d_qma_db");
        }
        if (max_qab_el > 0) {
            if (!store_qab) impl_->h_qab_db[s].ensure(max_qab_el, "CCSD fused h_qab_db");
            impl_->d_qab_db[s].ensure(max_qab_el, "CCSD fused d_qab_db");
        }
        if (max_qk_el > 0) {
            impl_->h_qk_db[s].ensure(max_qk_el, "CCSD fused h_qk_db");
            impl_->d_qk_db[s].ensure(max_qk_el, "CCSD fused d_qk_db");
            if (any_off_diag_qk) {
                impl_->h_qk_ji_db[s].ensure(max_qk_el, "CCSD fused h_qk_ji_db");
                impl_->d_qk_ji_db[s].ensure(max_qk_el, "CCSD fused d_qk_ji_db");
            }
        }
        if (max_qa_el > 0) {
            impl_->h_qa_db[s].ensure(max_qa_el, "CCSD fused h_qa_db");
            impl_->d_qa_db[s].ensure(max_qa_el, "CCSD fused d_qa_db");
            if (any_off_diag_qa) {
                impl_->h_qa_ji_db[s].ensure(max_qa_el, "CCSD fused h_qa_ji_db");
                impl_->d_qa_ji_db[s].ensure(max_qa_el, "CCSD fused d_qa_ji_db");
            }
        }
    }
    if (max_gam > 0) impl_->d_Gamma.ensure(max_gam, "CCSD fused d_Gamma");
    if (max_z > 0) {
        impl_->d_Z.ensure(max_z, "CCSD fused d_Z");
        impl_->d_Zp.ensure(max_z, "CCSD fused d_Zp");
    }
    if (max_w > 0) {
        impl_->d_W.ensure(max_w, "CCSD fused d_W");
        impl_->d_Wp.ensure(max_w, "CCSD fused d_Wp");
    }
    if (max_x > 0) impl_->d_X.ensure(max_x, "CCSD fused d_X");
    if (max_y > 0) impl_->d_Y.ensure(max_y, "CCSD fused d_Y");
    if (max_m > 0) impl_->d_M.ensure(max_m, "CCSD fused d_M");

    const auto& Qma_ij = *host_q->Qma_ij;
    const auto& Qab_ij = *host_q->Qab_ij;
    const auto& i_Qk_ij = *host_q->i_Qk_ij;
    const auto& i_Qa_ij = *host_q->i_Qa_ij;
    const bool use_disk = host_q->write_qia_pno || host_q->write_qab_pno;

    struct DiskPairData {
        SharedMatrix qia;
        SharedMatrix qab;
    };
    auto load_pair_disk = [&](int si) -> DiskPairData {
        const auto& sp = impl_->strong_pairs[si];
        DiskPairData out;
        if (host_q->write_qia_pno && sp.nlmo > 0 && sp.npno > 0) {
            out.qia = Impl::load_qia_disk(sp.ij, sp.naux, sp.nlmo, sp.npno, host_q->psio);
        }
        if (host_q->write_qab_pno && sp.npno > 0) {
            out.qab = Impl::load_qab_disk(sp.ij, sp.naux, sp.npno, host_q->psio);
        }
        return out;
    };

    std::future<DiskPairData> next_disk_fut;
    struct FutGuard {
        std::future<DiskPairData>& f;
        ~FutGuard() {
            if (f.valid()) {
                try {
                    f.wait();
                } catch (...) {
                }
            }
        }
    } fut_guard{next_disk_fut};

    if (use_disk && !active_sp.empty()) {
        next_disk_fut = std::async(std::launch::async, load_pair_disk, active_sp[0]);
    }

    const bool use_store_epoch = (store_qma || store_qab) && !active_sp.empty();
    struct ReadEpochGuard {
        DlpnoQStateStore& store;
        bool active;
        ~ReadEpochGuard() {
            if (active) {
                try {
                    store.end_read_epoch();
                } catch (...) {
                }
            }
        }
    };
    if (use_store_epoch) {
        impl_->q_store.begin_read_epoch(active_sp);
    }
    ReadEpochGuard epoch_guard{impl_->q_store, use_store_epoch};

    const double one = 1.0, two = 2.0, zero = 0.0, minus_one = -1.0;
    int slot = 0;
    bool slot_armed[2] = {false, false};
    const size_t n_act = active_sp.size();

    for (size_t ai = 0; ai < n_act; ++ai) {
        const int si = active_sp[ai];
        const auto& sp = impl_->strong_pairs[si];
        DiskPairData cur_disk;
        if (use_disk) {
            cur_disk = next_disk_fut.get();
            if (ai + 1 < n_act) {
                next_disk_fut = std::async(std::launch::async, load_pair_disk, active_sp[ai + 1]);
            }
        }

        const size_t ov_row = static_cast<size_t>(sp.nlmo) * static_cast<size_t>(sp.npno);
        const size_t vv_row = static_cast<size_t>(sp.npno) * static_cast<size_t>(sp.npno);
        const int nq_max = sp_nq_max[si];

        const double* d_tn = (sp.nlmo > 0 && sp.npno > 0) ? (d_T_n_all + pair_tn_off[sp.ij]) : nullptr;
        const double* d_ti = d_tn ? (d_tn + static_cast<size_t>(sp.i_ij) * sp.npno) : nullptr;
        const double* d_tj = (d_tn && sp.off_diag) ? (d_tn + static_cast<size_t>(sp.j_ij) * sp.npno) : nullptr;
        const double* d_tij = (sp.npno > 0) ? (d_T2_all + pair_t2_off[sp.ij]) : nullptr;
        double* d_fkc = (sp.nlmo > 0 && sp.npno > 0) ? (impl_->d_Fkc_all.get() + sp.fkc_off) : nullptr;
        double* d_fab = (sp.npno > 0) ? (impl_->d_Fab_all.get() + sp.fab_off) : nullptr;
        double* d_fai = (!sp.off_diag && sp.npno > 0) ? (impl_->d_Fai_all.get() + sp.fai_off) : nullptr;
        double* d_beta = (sp.nlmo > 0) ? (impl_->d_beta_all.get() + sp.beta_off) : nullptr;
        double* d_ka = (sp.npno > 0) ? (impl_->d_KA_all.get() + sp.ka_off) : nullptr;

        for (int q0 = 0; q0 < sp.naux; q0 += nq_max) {
            const int nq = std::min(nq_max, sp.naux - q0);
            const size_t io_el = static_cast<size_t>(nq) * static_cast<size_t>(sp.nlmo);
            const size_t iv_el = static_cast<size_t>(nq) * static_cast<size_t>(sp.npno);
            const size_t ov_el = static_cast<size_t>(nq) * ov_row;
            const size_t vv_el = static_cast<size_t>(nq) * vv_row;

            // Wait only for this slot's previous GPU compute (2 tiles ago); the other slot runs concurrently!
            if (slot_armed[slot]) {
                CHECK_CUDA(cudaEventSynchronize(impl_->q_comp_done[slot]));
                slot_armed[slot] = false;
            }

            // Stage pinned inputs and enqueue async H2D on dedicated q_copy_stream.
            if (io_el > 0) {
                std::memcpy(impl_->h_qk_db[slot].get(), i_Qk_ij[sp.ij]->pointer()[q0], io_el * sizeof(double));
                CHECK_CUDA(cudaMemcpyAsync(impl_->d_qk_db[slot].get(), impl_->h_qk_db[slot].get(),
                                           io_el * sizeof(double), cudaMemcpyHostToDevice, impl_->q_copy_stream));
                if (sp.off_diag) {
                    std::memcpy(impl_->h_qk_ji_db[slot].get(), i_Qk_ij[sp.ji]->pointer()[q0], io_el * sizeof(double));
                    CHECK_CUDA(cudaMemcpyAsync(impl_->d_qk_ji_db[slot].get(), impl_->h_qk_ji_db[slot].get(),
                                               io_el * sizeof(double), cudaMemcpyHostToDevice, impl_->q_copy_stream));
                }
            }
            if (iv_el > 0) {
                std::memcpy(impl_->h_qa_db[slot].get(), i_Qa_ij[sp.ij]->pointer()[q0], iv_el * sizeof(double));
                CHECK_CUDA(cudaMemcpyAsync(impl_->d_qa_db[slot].get(), impl_->h_qa_db[slot].get(),
                                           iv_el * sizeof(double), cudaMemcpyHostToDevice, impl_->q_copy_stream));
                if (sp.off_diag) {
                    std::memcpy(impl_->h_qa_ji_db[slot].get(), i_Qa_ij[sp.ji]->pointer()[q0], iv_el * sizeof(double));
                    CHECK_CUDA(cudaMemcpyAsync(impl_->d_qa_ji_db[slot].get(), impl_->h_qa_ji_db[slot].get(),
                                               iv_el * sizeof(double), cudaMemcpyHostToDevice, impl_->q_copy_stream));
                }
            }
            if (ov_el > 0 && !store_qma) {
                double* hp = impl_->h_qma_db[slot].get();
                if (cur_disk.qia) {
                    Impl::parallel_memcpy_doubles(hp, cur_disk.qia->pointer()[q0], ov_el);
                } else {
                    const auto& vec = Qma_ij[sp.ij];
#pragma omp parallel for schedule(static) if (nq >= 16)
                    for (int ql = 0; ql < nq; ++ql) {
                        std::memcpy(hp + static_cast<size_t>(ql) * ov_row, vec[q0 + ql]->pointer()[0],
                                    ov_row * sizeof(double));
                    }
                }
                CHECK_CUDA(cudaMemcpyAsync(impl_->d_qma_db[slot].get(), hp, ov_el * sizeof(double),
                                           cudaMemcpyHostToDevice, impl_->q_copy_stream));
            }
            if (vv_el > 0 && !store_qab) {
                double* hp = impl_->h_qab_db[slot].get();
                if (cur_disk.qab) {
                    Impl::parallel_memcpy_doubles(hp, cur_disk.qab->pointer()[q0], vv_el);
                } else {
                    const auto& vec = Qab_ij[sp.ij];
#pragma omp parallel for schedule(static) if (nq >= 16)
                    for (int ql = 0; ql < nq; ++ql) {
                        std::memcpy(hp + static_cast<size_t>(ql) * vv_row, vec[q0 + ql]->pointer()[0],
                                    vv_row * sizeof(double));
                    }
                }
                CHECK_CUDA(cudaMemcpyAsync(impl_->d_qab_db[slot].get(), hp, vv_el * sizeof(double),
                                           cudaMemcpyHostToDevice, impl_->q_copy_stream));
            }
            if ((store_qma && ov_el > 0) || (store_qab && vv_el > 0)) {
                impl_->q_store.stage_pair_tile_to_device(
                    si, q0, nq,
                    (store_qma && ov_el > 0) ? impl_->d_qma_db[slot].get() : nullptr,
                    (store_qab && vv_el > 0) ? impl_->d_qab_db[slot].get() : nullptr,
                    impl_->q_copy_stream, stream_handle);
            }

            CHECK_CUDA(cudaEventRecord(impl_->q_h2d_done[slot], impl_->q_copy_stream));
            CHECK_CUDA(cudaStreamWaitEvent(stream_handle, impl_->q_h2d_done[slot], 0));

            const double* d_Ms = (ov_el > 0) ? impl_->d_qma_db[slot].get() : nullptr;
            const double* d_Bs = (vv_el > 0) ? impl_->d_qab_db[slot].get() : nullptr;
            double* d_qk_ij = (io_el > 0) ? impl_->d_qk_db[slot].get() : nullptr;
            double* d_qk_ji = (io_el > 0) ? (sp.off_diag ? impl_->d_qk_ji_db[slot].get() : d_qk_ij) : nullptr;
            double* d_qa_ij = (iv_el > 0) ? impl_->d_qa_db[slot].get() : nullptr;
            double* d_qa_ji = (iv_el > 0) ? (sp.off_diag ? impl_->d_qa_ji_db[slot].get() : d_qa_ij) : nullptr;

            // (1) t1_fock_q_terms FIRST (reads raw d_qk_ij / d_qa_ij for diagonal pairs before in-place t1_ints!)
            if (sp.nlmo > 0 && sp.npno > 0) {
                const int ldp = nq * sp.nlmo;
                CHECK_CUBLAS(cublasDgemv(cublas_handle, CUBLAS_OP_T, static_cast<int>(ov_row), nq, &one, d_Ms,
                                         static_cast<int>(ov_row), d_tn, 1, &zero, impl_->d_Gamma.get(), 1));
                CHECK_CUBLAS(cublasDgemv(cublas_handle, CUBLAS_OP_N, static_cast<int>(ov_row), nq, &two, d_Ms,
                                         static_cast<int>(ov_row), impl_->d_Gamma.get(), 1, &one, d_fkc, 1));
                CHECK_CUBLAS(cublasDgemv(cublas_handle, CUBLAS_OP_N, static_cast<int>(vv_row), nq, &two, d_Bs,
                                         static_cast<int>(vv_row), impl_->d_Gamma.get(), 1, &one, d_fab, 1));

                CHECK_CUBLAS(cublasDgemm(cublas_handle, CUBLAS_OP_T, CUBLAS_OP_N, sp.nlmo, nq * sp.nlmo, sp.npno, &one,
                                         d_tn, sp.npno, d_Ms, sp.npno, &zero, impl_->d_Z.get(), sp.nlmo));
                CHECK_CUBLAS(cublasDgemm(cublas_handle, CUBLAS_OP_T, CUBLAS_OP_N, sp.nlmo, nq * sp.npno, sp.npno, &one,
                                         d_tn, sp.npno, d_Bs, sp.npno, &zero, impl_->d_W.get(), sp.nlmo));

                ccsd_pack_q_outer_to_row_outer_kernel<<<dim3(static_cast<unsigned int>(nq),
                                                             static_cast<unsigned int>(sp.nlmo), 1),
                                                        128, 0, stream_handle>>>(nq, sp.nlmo, sp.nlmo, impl_->d_Z.get(),
                                                                                 impl_->d_Zp.get());
                CHECK_CUDA(cudaGetLastError());
                ccsd_pack_q_outer_to_row_outer_kernel<<<dim3(static_cast<unsigned int>(nq),
                                                             static_cast<unsigned int>(sp.npno), 1),
                                                        128, 0, stream_handle>>>(nq, sp.npno, sp.nlmo, impl_->d_W.get(),
                                                                                 impl_->d_Wp.get());
                CHECK_CUDA(cudaGetLastError());

                CHECK_CUBLAS(cublasDgemm(cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N, sp.npno, sp.nlmo, ldp, &minus_one,
                                         d_Ms, sp.npno, impl_->d_Zp.get(), ldp, &one, d_fkc, sp.npno));
                CHECK_CUBLAS(cublasDgemm(cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N, sp.npno, sp.npno, ldp, &minus_one,
                                         d_Ms, sp.npno, impl_->d_Wp.get(), ldp, &one, d_fab, sp.npno));

                if (!sp.off_diag) {
                    CHECK_CUBLAS(cublasDgemv(cublas_handle, CUBLAS_OP_N, sp.npno, nq, &two, d_qa_ij, sp.npno,
                                             impl_->d_Gamma.get(), 1, &one, d_fai, 1));
                    CHECK_CUBLAS(cublasDgemv(cublas_handle, CUBLAS_OP_T, ldp, sp.npno, &minus_one, impl_->d_Wp.get(),
                                             ldp, d_qk_ij, 1, &one, d_fai, 1));
                }

                // (2) t1_ints SECOND: dress d_qk_ij/ji and d_qa_ij/ji in-place on GPU (zero D2H/H2D round-trip!)
                CHECK_CUBLAS(cublasDgemv(cublas_handle, CUBLAS_OP_T, sp.npno, nq * sp.nlmo, &one, d_Ms, sp.npno, d_ti,
                                         1, &one, d_qk_ij, 1));
                CHECK_CUBLAS(cublasDgemm(cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N, sp.npno, nq, sp.nlmo, &minus_one,
                                         d_tn, sp.npno, d_qk_ij, sp.nlmo, &one, d_qa_ij, sp.npno));
                CHECK_CUBLAS(cublasDgemv(cublas_handle, CUBLAS_OP_T, sp.npno, nq * sp.npno, &one, d_Bs, sp.npno, d_ti,
                                         1, &one, d_qa_ij, 1));

                if (sp.off_diag) {
                    CHECK_CUBLAS(cublasDgemv(cublas_handle, CUBLAS_OP_T, sp.npno, nq * sp.nlmo, &one, d_Ms, sp.npno,
                                             d_tj, 1, &one, d_qk_ji, 1));
                    CHECK_CUBLAS(cublasDgemm(cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N, sp.npno, nq, sp.nlmo, &minus_one,
                                             d_tn, sp.npno, d_qk_ji, sp.nlmo, &one, d_qa_ji, sp.npno));
                    CHECK_CUBLAS(cublasDgemv(cublas_handle, CUBLAS_OP_T, sp.npno, nq * sp.npno, &one, d_Bs, sp.npno,
                                             d_tj, 1, &one, d_qa_ji, 1));
                }
            }

            // (3) beta THIRD (packs Qma -> d_M ONCE and shares d_M with K+A!)
            if (sp.nlmo > 0) {
                CHECK_CUBLAS(cublasDgemm(cublas_handle, CUBLAS_OP_N, CUBLAS_OP_T, sp.nlmo, sp.nlmo, nq, &one, d_qk_ji,
                                         sp.nlmo, d_qk_ij, sp.nlmo, &one, d_beta, sp.nlmo));
                if (sp.npno > 0) {
                    const int ld = nq * sp.npno;
                    ccsd_pack_q_outer_to_row_outer_kernel<<<dim3(static_cast<unsigned int>(nq),
                                                                 static_cast<unsigned int>(sp.nlmo), 1),
                                                            128, 0, stream_handle>>>(nq, sp.nlmo, sp.npno, d_Ms,
                                                                                     impl_->d_M.get());
                    CHECK_CUDA(cudaGetLastError());
                    CHECK_CUBLAS(cublasDgemm(cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N, sp.npno, sp.nlmo * nq, sp.npno,
                                             &one, d_tij, sp.npno, impl_->d_M.get(), sp.npno, &zero, impl_->d_Y.get(),
                                             sp.npno));
                    CHECK_CUBLAS(cublasDgemm(cublas_handle, CUBLAS_OP_T, CUBLAS_OP_N, sp.nlmo, sp.nlmo, ld, &one,
                                             impl_->d_M.get(), ld, impl_->d_Y.get(), ld, &one, d_beta, sp.nlmo));
                }
            }

            // (4) K+A FOURTH (reuses d_M from beta and in-place d_qa_t1!)
            if (sp.npno > 0) {
                const int ld = nq * sp.npno;
                CHECK_CUBLAS(cublasDgemm(cublas_handle, CUBLAS_OP_N, CUBLAS_OP_T, sp.npno, sp.npno, nq, &one, d_qa_ji,
                                         sp.npno, d_qa_ij, sp.npno, &one, d_ka, sp.npno));
                ccsd_pack_q_outer_to_row_outer_kernel<<<dim3(static_cast<unsigned int>(nq),
                                                             static_cast<unsigned int>(sp.npno), 1),
                                                        128, 0, stream_handle>>>(nq, sp.npno, sp.npno, d_Bs,
                                                                                 impl_->d_X.get());
                CHECK_CUDA(cudaGetLastError());
                if (sp.nlmo > 0) {
                    CHECK_CUBLAS(cublasDgemm(cublas_handle, CUBLAS_OP_N, CUBLAS_OP_T, ld, sp.npno, sp.nlmo, &minus_one,
                                             impl_->d_M.get(), ld, d_tn, sp.npno, &one, impl_->d_X.get(), ld));
                }
                CHECK_CUBLAS(cublasDgemm(cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N, sp.npno, sp.npno * nq, sp.npno, &one,
                                         d_tij, sp.npno, impl_->d_X.get(), sp.npno, &zero, impl_->d_Y.get(), sp.npno));
                CHECK_CUBLAS(cublasDgemm(cublas_handle, CUBLAS_OP_T, CUBLAS_OP_N, sp.npno, sp.npno, ld, &one,
                                         impl_->d_X.get(), ld, impl_->d_Y.get(), ld, &one, d_ka, sp.npno));
            }

            CHECK_CUDA(cudaEventRecord(impl_->q_comp_done[slot], stream_handle));
            slot_armed[slot] = true;
            slot ^= 1;
        }
    }

    for (int s = 0; s < 2; ++s) {
        if (slot_armed[s]) {
            CHECK_CUDA(cudaEventSynchronize(impl_->q_comp_done[s]));
            slot_armed[s] = false;
        }
    }

    out_d_Fkc_all = impl_->d_Fkc_all.get();
    out_d_Fab_all = impl_->d_Fab_all.get();
    out_d_Fai_all = impl_->d_Fai_all.get();
    out_d_beta_all = impl_->d_beta_all.get();
    out_d_KA_all = impl_->d_KA_all.get();
    impl_->n_t1_ints_calls++;
    impl_->n_t1_fock_calls++;
    impl_->n_beta_calls++;
    impl_->n_ka_calls++;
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
        // Pure GPU-resident path: zero host allocations, zero D2H, direct cublasDgemv/cublasDgemm!
        if (impl_->tot_qk > 0) {
            CHECK_CUDA(cudaMemcpyAsync(impl_->d_i_Qk_t1.get(), impl_->d_i_Qk.get(),
                                       impl_->tot_qk * sizeof(double), cudaMemcpyDeviceToDevice, stream_handle));
        }
        if (impl_->tot_qa > 0) {
            CHECK_CUDA(cudaMemcpyAsync(impl_->d_i_Qa_t1.get(), impl_->d_i_Qa.get(),
                                       impl_->tot_qa * sizeof(double), cudaMemcpyDeviceToDevice, stream_handle));
        }

        const size_t scratch_doubles = std::max<size_t>(1ULL << 20, impl_->lccsd_scratch_budget / sizeof(double));
        for (size_t sidx = 0; sidx < impl_->strong_pairs.size(); ++sidx) {
            const auto& sp = impl_->strong_pairs[sidx];
            if (sp.naux == 0 || sp.nlmo == 0 || sp.npno == 0) continue;
            const double* d_qma = impl_->q_store.device_qma_ptr(static_cast<int>(sidx));
            const double* d_tn = impl_->d_T_n_all.get() + sp.tn_off;
            const double* d_ti = d_tn + static_cast<size_t>(sp.i_ij) * sp.npno;
            double* d_qk_ij = impl_->d_i_Qk_t1.get() + sp.qk_ij_off;
            double* d_qa_ij = impl_->d_i_Qa_t1.get() + sp.qa_ij_off;
            const double* d_tj = sp.off_diag ? (d_tn + static_cast<size_t>(sp.j_ij) * sp.npno) : nullptr;
            double* d_qk_ji = sp.off_diag ? (impl_->d_i_Qk_t1.get() + sp.qk_ji_off) : nullptr;
            double* d_qa_ji = sp.off_diag ? (impl_->d_i_Qa_t1.get() + sp.qa_ji_off) : nullptr;

            CHECK_CUBLAS(cublasDgemv(
                cublas_handle, CUBLAS_OP_T, sp.npno, sp.naux * sp.nlmo,
                &one, d_qma, sp.npno, d_ti, 1, &one, d_qk_ij, 1));
            CHECK_CUBLAS(cublasDgemm(
                cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N,
                sp.npno, sp.naux, sp.nlmo,
                &minus_one, d_tn, sp.npno, d_qk_ij, sp.nlmo, &one, d_qa_ij, sp.npno));
            if (sp.off_diag) {
                CHECK_CUBLAS(cublasDgemv(
                    cublas_handle, CUBLAS_OP_T, sp.npno, sp.naux * sp.nlmo,
                    &one, d_qma, sp.npno, d_tj, 1, &one, d_qk_ji, 1));
                CHECK_CUBLAS(cublasDgemm(
                    cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N,
                    sp.npno, sp.naux, sp.nlmo,
                    &minus_one, d_tn, sp.npno, d_qk_ji, sp.nlmo, &one, d_qa_ji, sp.npno));
            }
            if (!impl_->q_pack_tri) {
                const double* d_qab = impl_->q_store.device_qab_ptr(static_cast<int>(sidx));
                CHECK_CUBLAS(cublasDgemv(
                    cublas_handle, CUBLAS_OP_T, sp.npno, sp.naux * sp.npno,
                    &one, d_qab, sp.npno, d_ti, 1, &one, d_qa_ij, 1));
                if (sp.off_diag) {
                    CHECK_CUBLAS(cublasDgemv(
                        cublas_handle, CUBLAS_OP_T, sp.npno, sp.naux * sp.npno,
                        &one, d_qab, sp.npno, d_tj, 1, &one, d_qa_ji, 1));
                }
            } else {
                const size_t vv_row = static_cast<size_t>(sp.npno) * static_cast<size_t>(sp.npno);
                const int nq_max = static_cast<int>(
                    std::max<size_t>(1, std::min<size_t>(sp.naux, scratch_doubles / std::max<size_t>(1, vv_row))));
                impl_->d_qab_s.ensure(static_cast<size_t>(nq_max) * vv_row, "CCSD t1_ints d_qab_s");
                for (int q0 = 0; q0 < sp.naux; q0 += nq_max) {
                    const int nq = std::min(nq_max, sp.naux - q0);
                    impl_->q_store.unpack_qab_tile_device(static_cast<int>(sidx), q0, nq, impl_->d_qab_s.get(), stream_handle);
                    CHECK_CUBLAS(cublasDgemv(
                        cublas_handle, CUBLAS_OP_T, sp.npno, nq * sp.npno,
                        &one, impl_->d_qab_s.get(), sp.npno, d_ti, 1, &one,
                        d_qa_ij + static_cast<size_t>(q0) * sp.npno, 1));
                    if (sp.off_diag) {
                        CHECK_CUBLAS(cublasDgemv(
                            cublas_handle, CUBLAS_OP_T, sp.npno, nq * sp.npno,
                            &one, impl_->d_qab_s.get(), sp.npno, d_tj, 1, &one,
                            d_qa_ji + static_cast<size_t>(q0) * sp.npno, 1));
                    }
                }
            }
        }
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

    for (int sidx = 0; sidx < ns; ++sidx) {
        const auto& sp = impl_->strong_pairs[sidx];
        if (sp.naux == 0 || sp.nlmo == 0 || sp.npno == 0) continue;

        const size_t ov_row = static_cast<size_t>(sp.nlmo) * static_cast<size_t>(sp.npno);
        const size_t vv_row = static_cast<size_t>(sp.npno) * static_cast<size_t>(sp.npno);
        const size_t oo_row = static_cast<size_t>(sp.nlmo) * static_cast<size_t>(sp.nlmo);
        size_t per_q = 2 * oo_row + 2 * ov_row + (impl_->q_resident && impl_->q_pack_tri ? vv_row : 0) + 1;
        if (!impl_->q_resident) {
            per_q += ov_row + vv_row + (!sp.off_diag ? (static_cast<size_t>(sp.nlmo) + sp.npno) : 0);
        }
        const int nq_max = static_cast<int>(std::max<size_t>(1, std::min<size_t>(sp.naux, scratch_doubles / std::max<size_t>(1, per_q))));

        SharedMatrix qia_disk = (!impl_->q_resident && write_qia_pno) ? Impl::load_qia_disk(sp.ij, sp.naux, sp.nlmo, sp.npno, psio) : nullptr;
        SharedMatrix qab_disk = (!impl_->q_resident && write_qab_pno) ? Impl::load_qab_disk(sp.ij, sp.naux, sp.npno, psio) : nullptr;

        const double* d_t = impl_->d_T_n_all.get() + sp.tn_off;
        double* d_fkc = impl_->d_Fkc_all.get() + sp.fkc_off;
        double* d_fab = impl_->d_Fab_all.get() + sp.fab_off;
        double* d_fai = (!sp.off_diag) ? (impl_->d_Fai_all.get() + sp.fai_off) : nullptr;

        for (int q0 = 0; q0 < sp.naux; q0 += nq_max) {
            const int nq = std::min(nq_max, sp.naux - q0);
            const int ldp = nq * sp.nlmo;

            const double* d_Ms = nullptr;
            const double* d_Bs = nullptr;
            const double* d_Qia = nullptr;
            const double* d_Qik = nullptr;

            if (impl_->q_resident) {
                d_Ms = impl_->q_store.device_qma_ptr(sidx) + static_cast<size_t>(q0) * ov_row;
                if (impl_->q_pack_tri) {
                    impl_->d_qab_s.ensure(static_cast<size_t>(nq) * vv_row, "CCSD fock d_qab_s");
                    impl_->q_store.unpack_qab_tile_device(sidx, q0, nq, impl_->d_qab_s.get(), stream_handle);
                    d_Bs = impl_->d_qab_s.get();
                } else {
                    d_Bs = impl_->q_store.device_qab_ptr(sidx) + static_cast<size_t>(q0) * vv_row;
                }
                if (!sp.off_diag) {
                    d_Qia = impl_->d_i_Qa.get() + sp.qa_ij_off + static_cast<size_t>(q0) * sp.npno;
                    d_Qik = impl_->d_i_Qk.get() + sp.qk_ij_off + static_cast<size_t>(q0) * sp.nlmo;
                }
            } else {
                impl_->stage_qma_tile(sp.ij, q0, nq, sp.nlmo, sp.npno, Qma_ij, qia_disk);
                impl_->stage_qab_tile(sp.ij, q0, nq, sp.npno, Qab_ij, qab_disk);
                d_Ms = impl_->d_qma_s.get();
                d_Bs = impl_->d_qab_s.get();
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
            if (!impl_->q_resident) {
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

    for (int sidx = 0; sidx < ns; ++sidx) {
        const auto& sp = impl_->strong_pairs[sidx];
        if (sp.naux == 0 || sp.nlmo == 0) continue;

        double* d_beta = impl_->d_beta_all.get() + sp.beta_off;

        if (impl_->q_resident) {
            const double* d_qk_ij = impl_->d_i_Qk_t1.get() + sp.qk_ij_off;
            const double* d_qk_ji = impl_->d_i_Qk_t1.get() + sp.qk_ji_off;
            CHECK_CUBLAS(cublasDgemm(cublas_handle, CUBLAS_OP_N, CUBLAS_OP_T, sp.nlmo, sp.nlmo, sp.naux, &one, d_qk_ji, sp.nlmo, d_qk_ij, sp.nlmo, &zero, d_beta, sp.nlmo));

            if (sp.npno == 0) continue;

            const double* d_tij = impl_->d_T_ij_all.get() + sp.t2_off;
            const size_t ov_row = static_cast<size_t>(sp.nlmo) * static_cast<size_t>(sp.npno);
            const int nq_max = static_cast<int>(std::max<size_t>(1, std::min<size_t>(sp.naux, scratch_doubles / std::max<size_t>(1, 2 * ov_row))));

            for (int q0 = 0; q0 < sp.naux; q0 += nq_max) {
                const int nq = std::min(nq_max, sp.naux - q0);
                const int ld = nq * sp.npno;
                const size_t xy_el = static_cast<size_t>(sp.nlmo) * static_cast<size_t>(ld);
                impl_->d_X.ensure(xy_el, "CCSD beta d_X");
                impl_->d_Y.ensure(xy_el, "CCSD beta d_Y");

                const double* d_qma = impl_->q_store.device_qma_ptr(sidx) + static_cast<size_t>(q0) * ov_row;
                ccsd_pack_q_outer_to_row_outer_kernel<<<dim3(static_cast<unsigned int>(nq), static_cast<unsigned int>(sp.nlmo), 1), 128, 0, stream_handle>>>(nq, sp.nlmo, sp.npno, d_qma, impl_->d_X.get());
                CHECK_CUDA(cudaGetLastError());

                CHECK_CUBLAS(cublasDgemm(cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N, sp.npno, sp.nlmo * nq, sp.npno, &one, d_tij, sp.npno, impl_->d_X.get(), sp.npno, &zero, impl_->d_Y.get(), sp.npno));
                CHECK_CUBLAS(cublasDgemm(cublas_handle, CUBLAS_OP_T, CUBLAS_OP_N, sp.nlmo, sp.nlmo, ld, &one, impl_->d_X.get(), ld, impl_->d_Y.get(), ld, &one, d_beta, sp.nlmo));
            }
        } else {
            SharedMatrix qia_disk = (sp.npno > 0 && write_qia_pno) ? Impl::load_qia_disk(sp.ij, sp.naux, sp.nlmo, sp.npno, psio) : nullptr;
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
                CHECK_CUDA(cudaMemcpyAsync(impl_->d_qk_s.get(), impl_->h_qk_stage.get(), io_el * sizeof(double), cudaMemcpyHostToDevice, stream_handle));
                const double* d_qk_ji = impl_->d_qk_s.get();
                if (sp.off_diag) {
                    impl_->h_qk_ji_stage.ensure(io_el, "CCSD beta h_qk_ji_stage");
                    impl_->d_qk_ji_s.ensure(io_el, "CCSD beta d_qk_ji_s");
                    std::memcpy(impl_->h_qk_ji_stage.get(), i_Qk_t1[sp.ji]->pointer()[q0], io_el * sizeof(double));
                    CHECK_CUDA(cudaMemcpyAsync(impl_->d_qk_ji_s.get(), impl_->h_qk_ji_stage.get(), io_el * sizeof(double), cudaMemcpyHostToDevice, stream_handle));
                    d_qk_ji = impl_->d_qk_ji_s.get();
                }

                CHECK_CUBLAS(cublasDgemm(cublas_handle, CUBLAS_OP_N, CUBLAS_OP_T, sp.nlmo, sp.nlmo, nq, &one, d_qk_ji, sp.nlmo, impl_->d_qk_s.get(), sp.nlmo, &one, d_beta, sp.nlmo));

                if (sp.npno > 0) {
                    const int ld = nq * sp.npno;
                    const size_t xy_el = static_cast<size_t>(sp.nlmo) * static_cast<size_t>(ld);
                    impl_->stage_qma_tile(sp.ij, q0, nq, sp.nlmo, sp.npno, Qma_ij, qia_disk);
                    impl_->d_X.ensure(xy_el, "CCSD beta d_X");
                    impl_->d_Y.ensure(xy_el, "CCSD beta d_Y");

                    ccsd_pack_q_outer_to_row_outer_kernel<<<dim3(static_cast<unsigned int>(nq), static_cast<unsigned int>(sp.nlmo), 1), 128, 0, stream_handle>>>(nq, sp.nlmo, sp.npno, impl_->d_qma_s.get(), impl_->d_X.get());
                    CHECK_CUDA(cudaGetLastError());

                    CHECK_CUBLAS(cublasDgemm(cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N, sp.npno, sp.nlmo * nq, sp.npno, &one, d_tij, sp.npno, impl_->d_X.get(), sp.npno, &zero, impl_->d_Y.get(), sp.npno));
                    CHECK_CUBLAS(cublasDgemm(cublas_handle, CUBLAS_OP_T, CUBLAS_OP_N, sp.nlmo, sp.nlmo, ld, &one, impl_->d_X.get(), ld, impl_->d_Y.get(), ld, &one, d_beta, sp.nlmo));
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

    for (int sidx = 0; sidx < ns; ++sidx) {
        const auto& sp = impl_->strong_pairs[sidx];
        if (sp.naux == 0 || sp.npno == 0) continue;

        double* d_ka = impl_->d_KA_all.get() + sp.ka_off;
        const double* d_tn = impl_->d_T_n_all.get() + sp.tn_off;
        const double* d_tij = impl_->d_T_ij_all.get() + sp.t2_off;
        const size_t ov_row = static_cast<size_t>(sp.nlmo) * static_cast<size_t>(sp.npno);
        const size_t vv_row = static_cast<size_t>(sp.npno) * static_cast<size_t>(sp.npno);

        if (impl_->q_resident) {
            const double* d_qa_ij = impl_->d_i_Qa_t1.get() + sp.qa_ij_off;
            const double* d_qa_ji = impl_->d_i_Qa_t1.get() + sp.qa_ji_off;
            CHECK_CUBLAS(cublasDgemm(cublas_handle, CUBLAS_OP_N, CUBLAS_OP_T, sp.npno, sp.npno, sp.naux, &one, d_qa_ji, sp.npno, d_qa_ij, sp.npno, &zero, d_ka, sp.npno));

            const size_t per_q = 2 * vv_row + ov_row;
            const int nq_max = static_cast<int>(std::max<size_t>(1, std::min<size_t>(sp.naux, scratch_doubles / std::max<size_t>(1, per_q))));

            for (int q0 = 0; q0 < sp.naux; q0 += nq_max) {
                const int nq = std::min(nq_max, sp.naux - q0);
                const int ld = nq * sp.npno;
                const size_t xy_el = static_cast<size_t>(sp.npno) * static_cast<size_t>(ld);
                const size_t m_el = static_cast<size_t>(sp.nlmo) * static_cast<size_t>(ld);

                impl_->d_X.ensure(xy_el, "CCSD KA d_X");
                impl_->d_Y.ensure(xy_el, "CCSD KA d_Y");

                const double* d_qab = nullptr;
                if (impl_->q_pack_tri) {
                    impl_->q_store.unpack_qab_tile_device(sidx, q0, nq, impl_->d_Y.get(), stream_handle);
                    d_qab = impl_->d_Y.get();
                } else {
                    d_qab = impl_->q_store.device_qab_ptr(sidx) + static_cast<size_t>(q0) * vv_row;
                }
                ccsd_pack_q_outer_to_row_outer_kernel<<<dim3(static_cast<unsigned int>(nq), static_cast<unsigned int>(sp.npno), 1), 128, 0, stream_handle>>>(nq, sp.npno, sp.npno, d_qab, impl_->d_X.get());
                CHECK_CUDA(cudaGetLastError());

                if (sp.nlmo > 0) {
                    impl_->d_M.ensure(m_el, "CCSD KA d_M");
                    const double* d_qma = impl_->q_store.device_qma_ptr(sidx) + static_cast<size_t>(q0) * ov_row;
                    ccsd_pack_q_outer_to_row_outer_kernel<<<dim3(static_cast<unsigned int>(nq), static_cast<unsigned int>(sp.nlmo), 1), 128, 0, stream_handle>>>(nq, sp.nlmo, sp.npno, d_qma, impl_->d_M.get());
                    CHECK_CUDA(cudaGetLastError());

                    CHECK_CUBLAS(cublasDgemm(cublas_handle, CUBLAS_OP_N, CUBLAS_OP_T, ld, sp.npno, sp.nlmo, &minus_one, impl_->d_M.get(), ld, d_tn, sp.npno, &one, impl_->d_X.get(), ld));
                }

                CHECK_CUBLAS(cublasDgemm(cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N, sp.npno, sp.npno * nq, sp.npno, &one, d_tij, sp.npno, impl_->d_X.get(), sp.npno, &zero, impl_->d_Y.get(), sp.npno));
                CHECK_CUBLAS(cublasDgemm(cublas_handle, CUBLAS_OP_T, CUBLAS_OP_N, sp.npno, sp.npno, ld, &one, impl_->d_X.get(), ld, impl_->d_Y.get(), ld, &one, d_ka, sp.npno));
            }
        } else {
            SharedMatrix qia_disk = (sp.nlmo > 0 && write_qia_pno) ? Impl::load_qia_disk(sp.ij, sp.naux, sp.nlmo, sp.npno, psio) : nullptr;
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
                CHECK_CUDA(cudaMemcpyAsync(impl_->d_qa_s.get(), impl_->h_qa_stage.get(), iv_el * sizeof(double), cudaMemcpyHostToDevice, stream_handle));
                const double* d_qa_ji = impl_->d_qa_s.get();
                if (sp.off_diag) {
                    impl_->h_qa_ji_stage.ensure(iv_el, "CCSD KA h_qa_ji_stage");
                    impl_->d_qa_ji_s.ensure(iv_el, "CCSD KA d_qa_ji_s");
                    std::memcpy(impl_->h_qa_ji_stage.get(), i_Qa_t1[sp.ji]->pointer()[q0], iv_el * sizeof(double));
                    CHECK_CUDA(cudaMemcpyAsync(impl_->d_qa_ji_s.get(), impl_->h_qa_ji_stage.get(), iv_el * sizeof(double), cudaMemcpyHostToDevice, stream_handle));
                    d_qa_ji = impl_->d_qa_ji_s.get();
                }

                CHECK_CUBLAS(cublasDgemm(cublas_handle, CUBLAS_OP_N, CUBLAS_OP_T, sp.npno, sp.npno, nq, &one, d_qa_ji, sp.npno, impl_->d_qa_s.get(), sp.npno, &one, d_ka, sp.npno));

                impl_->stage_qab_tile(sp.ij, q0, nq, sp.npno, Qab_ij, qab_disk);
                impl_->d_X.ensure(xy_el, "CCSD KA d_X");
                impl_->d_Y.ensure(xy_el, "CCSD KA d_Y");

                ccsd_pack_q_outer_to_row_outer_kernel<<<dim3(static_cast<unsigned int>(nq), static_cast<unsigned int>(sp.npno), 1), 128, 0, stream_handle>>>(nq, sp.npno, sp.npno, impl_->d_qab_s.get(), impl_->d_X.get());
                CHECK_CUDA(cudaGetLastError());

                if (sp.nlmo > 0) {
                    impl_->stage_qma_tile(sp.ij, q0, nq, sp.nlmo, sp.npno, Qma_ij, qia_disk);
                    impl_->d_M.ensure(m_el, "CCSD KA d_M");
                    ccsd_pack_q_outer_to_row_outer_kernel<<<dim3(static_cast<unsigned int>(nq), static_cast<unsigned int>(sp.nlmo), 1), 128, 0, stream_handle>>>(nq, sp.nlmo, sp.npno, impl_->d_qma_s.get(), impl_->d_M.get());
                    CHECK_CUDA(cudaGetLastError());

                    CHECK_CUBLAS(cublasDgemm(cublas_handle, CUBLAS_OP_N, CUBLAS_OP_T, ld, sp.npno, sp.nlmo, &minus_one, impl_->d_M.get(), ld, d_tn, sp.npno, &one, impl_->d_X.get(), ld));
                }

                CHECK_CUBLAS(cublasDgemm(cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N, sp.npno, sp.npno * nq, sp.npno, &one, d_tij, sp.npno, impl_->d_X.get(), sp.npno, &zero, impl_->d_Y.get(), sp.npno));
                CHECK_CUBLAS(cublasDgemm(cublas_handle, CUBLAS_OP_T, CUBLAS_OP_N, sp.npno, sp.npno, ld, &one, impl_->d_X.get(), ld, impl_->d_Y.get(), ld, &one, d_ka, sp.npno));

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
        "\n    cuEST LCCSD Q-tensor summary (Q=%s, strong_upairs=%zu):\n"
        "      t1_ints=%.3fs (%zu), t1_fock_Q=%.3fs (%zu), beta=%.3fs (%zu), K+A=%.3fs (%zu)\n\n",
        q_tier_label(),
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
    st.q_pack_tri = args.options.get_bool("DLPNO_PACK_QAB_TRI");
    st.pair_to_strong_idx.assign(n_lmo_pairs, -1);
    std::vector<DlpnoQStateStore::PairDesc> qstore_descs;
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
        const size_t qab_stored_el =
            static_cast<size_t>(naux_u) *
            (st.q_pack_tri ? qab_tri_row_elems(npno_u) : (static_cast<size_t>(npno_u) * static_cast<size_t>(npno_u)));
        const size_t qk_el = static_cast<size_t>(naux_u) * static_cast<size_t>(nlmo_u);
        const size_t qa_el = static_cast<size_t>(naux_u) * static_cast<size_t>(npno_u);
        const size_t tn_el = static_cast<size_t>(nlmo_u) * static_cast<size_t>(npno_u);
        const size_t t2_el = static_cast<size_t>(npno_u) * static_cast<size_t>(npno_u);
        const size_t oo_el = static_cast<size_t>(nlmo_u) * static_cast<size_t>(nlmo_u);

        sp.qma_off = st.tot_qma;
        st.tot_qma += qma_el;
        sp.qab_off = st.tot_qab;
        st.tot_qab += qab_el;
        st.tot_qab_stored += qab_stored_el;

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
        qstore_descs.push_back({ij, naux_u, nlmo_u, npno_u});
    }

    // Precompute flat layouts for zero-copy GPU-resident PNO integrals (matching solve_lccsd_gpu).
    st.p_ov_off.assign(n_lmo_pairs, 0);
    st.p_ivvv_off.assign(n_lmo_pairs, 0);
    st.np_edge_off.assign(n_lmo_pairs, {});
    st.tot_ov_ints = 0;
    st.tot_ivvv_ints = 0;
    st.tot_nonproj_ints = 0;
    for (int ij = 0; ij < n_lmo_pairs; ++ij) {
        const size_t np = static_cast<size_t>(args.n_pno[ij]);
        const size_t nl = args.lmopair_to_lmos[ij].size();
        st.p_ov_off[ij] = st.tot_ov_ints;
        st.tot_ov_ints += nl * np;
        st.p_ivvv_off[ij] = st.tot_ivvv_ints;
        st.tot_ivvv_ints += np * np * np;
        const int i = args.ij_to_i_j[ij].first;
        const int j = args.ij_to_i_j[ij].second;
        if (args.i_j_to_ij_strong[i][j] != -1) {
            st.np_edge_off[ij].resize(nl, 0);
            for (size_t k_ij = 0; k_ij < nl; ++k_ij) {
                const int k = args.lmopair_to_lmos[ij][k_ij];
                const int kj = args.i_j_to_ij[k][j];
                st.np_edge_off[ij][k_ij] = st.tot_nonproj_ints;
                st.tot_nonproj_ints += np * static_cast<size_t>(args.n_pno[kj]);
            }
        }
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
    //    (a) Persistent strong-pair Q-tensors for LCCSD (Qma, Qab [packed or full], i_Qk, i_Qa + i_Qk_t1, i_Qa_t1)
    //    (b) Persistent zero-copy PNO integrals (K_mibj, J_ijmb, M_iklc, K_ivvv, J_ikac, K_iakc)
    //    (c) Transient sparse DF inputs (qij, qia, qab + compact uv_map) during integral build
    const size_t q_store_bytes = (st.tot_qma + st.tot_qab_stored + st.tot_qk + st.tot_qa) * sizeof(double);
    const size_t q_lccsd_total_bytes =
        (st.tot_qma + st.tot_qab_stored + 2 * st.tot_qk + 2 * st.tot_qa) * sizeof(double);
    const size_t ints_total_bytes =
        (3 * st.tot_ov_ints + st.tot_ivvv_ints + 2 * st.tot_nonproj_ints) * sizeof(double);
    const size_t small_state_bytes =
        (st.tot_epno + st.tot_tn + st.tot_t2 + st.tot_fkc + st.tot_fab + st.tot_fai + st.tot_beta + st.tot_ka) *
        sizeof(double);

    const size_t rem_after_static = budget - metric_bytes - x_bytes;
    bool q_resident = !args.write_qia_pno && !args.write_qab_pno &&
                      (q_lccsd_total_bytes + small_state_bytes <= rem_after_static / 2) &&
                      (rem_after_static > q_lccsd_total_bytes + small_state_bytes +
                                              std::min<size_t>(64ULL << 20, rem_after_static / 4));
    std::string force_tier_env;
    if (const char* ft = std::getenv("PSI4_DLPNO_FORCE_Q_TIER"); ft && ft[0] != '\0') {
        force_tier_env = ft;
        if (force_tier_env == "host" || force_tier_env == "nvme" || force_tier_env == "offload") {
            q_resident = false;
        } else if (force_tier_env == "gpu" && !args.write_qia_pno && !args.write_qab_pno) {
            q_resident = true;
        }
    }
    st.q_resident = q_resident;

    if (q_resident) {
        if (st.tot_qk > 0) {
            st.d_i_Qk.ensure(st.tot_qk, "CCSD state d_i_Qk");
            CHECK_CUDA(cudaMemsetAsync(st.d_i_Qk.get(), 0, st.tot_qk * sizeof(double), stream_handle));
        }
        if (st.tot_qa > 0) {
            st.d_i_Qa.ensure(st.tot_qa, "CCSD state d_i_Qa");
            CHECK_CUDA(cudaMemsetAsync(st.d_i_Qa.get(), 0, st.tot_qa * sizeof(double), stream_handle));
        }
    }

    const size_t rem_after_q_raw = rem_after_static - (q_resident ? q_store_bytes : 0);
    const bool ints_resident =
        (st.tot_ov_ints + st.tot_ivvv_ints + st.tot_nonproj_ints > 0) &&
        (ints_total_bytes <= rem_after_q_raw / 3) &&
        (rem_after_q_raw > ints_total_bytes + std::min<size_t>(64ULL << 20, rem_after_q_raw / 4));
    st.ints_resident = ints_resident;

    if (ints_resident) {
        st.d_K_mibj.ensure(std::max<size_t>(1, st.tot_ov_ints), "CCSD state d_K_mibj");
        st.d_J_ijmb.ensure(std::max<size_t>(1, st.tot_ov_ints), "CCSD state d_J_ijmb");
        st.d_M_iklc.ensure(std::max<size_t>(1, st.tot_ov_ints), "CCSD state d_M_iklc");
        st.d_K_ivvv.ensure(std::max<size_t>(1, st.tot_ivvv_ints), "CCSD state d_K_ivvv");
        st.d_J_ikac.ensure(std::max<size_t>(1, st.tot_nonproj_ints), "CCSD state d_J_ikac");
        st.d_2K_m_J.ensure(std::max<size_t>(1, st.tot_nonproj_ints), "CCSD state d_2K_m_J");
        if (st.tot_ov_ints > 0) {
            CHECK_CUDA(cudaMemsetAsync(st.d_K_mibj.get(), 0, st.tot_ov_ints * sizeof(double), stream_handle));
            CHECK_CUDA(cudaMemsetAsync(st.d_J_ijmb.get(), 0, st.tot_ov_ints * sizeof(double), stream_handle));
            CHECK_CUDA(cudaMemsetAsync(st.d_M_iklc.get(), 0, st.tot_ov_ints * sizeof(double), stream_handle));
        }
        if (st.tot_ivvv_ints > 0) {
            CHECK_CUDA(cudaMemsetAsync(st.d_K_ivvv.get(), 0, st.tot_ivvv_ints * sizeof(double), stream_handle));
        }
        if (st.tot_nonproj_ints > 0) {
            CHECK_CUDA(cudaMemsetAsync(st.d_J_ikac.get(), 0, st.tot_nonproj_ints * sizeof(double), stream_handle));
            CHECK_CUDA(cudaMemsetAsync(st.d_2K_m_J.get(), 0, st.tot_nonproj_ints * sizeof(double), stream_handle));
        }
    }

    const size_t lccsd_held_est =
        (q_resident ? q_lccsd_total_bytes : 0) + (ints_resident ? ints_total_bytes : 0) + small_state_bytes;
    const size_t lccsd_avail = (budget > lccsd_held_est) ? (budget - lccsd_held_est) : (16ULL << 20);
    const size_t q_scr_cap = (lccsd_avail > (16ULL << 30)) ? (2048ULL << 20) : (512ULL << 20);
    st.lccsd_scratch_budget = std::max<size_t>(8ULL << 20, std::min<size_t>(q_scr_cap, lccsd_avail / 4));

    const bool has_qab = (!args.qab.empty() && static_cast<int>(args.qab.size()) == naux);
    size_t qij_elems = 0, qia_elems = 0, qab_elems = 0, uv_map_elems = 0;
    std::vector<size_t> h_qij_off(naux, 0), h_qia_off(naux, 0), h_qab_off(naux, 0);
    for (int q = 0; q < naux; ++q) {
        h_qij_off[q] = qij_elems;
        h_qia_off[q] = qia_elems;
        h_qab_off[q] = qab_elems;
        qij_elems += static_cast<size_t>(args.qij[q]->nrow()) * static_cast<size_t>(args.qij[q]->ncol());
        qia_elems += static_cast<size_t>(args.qia[q]->nrow()) * static_cast<size_t>(args.qia[q]->ncol());
        if (has_qab && args.qab[q]) {
            qab_elems += static_cast<size_t>(args.qab[q]->nrow());
        }
    }
    std::vector<int> h_atom_nlmo(natom, 0), h_atom_npao(natom, 0);
    std::vector<size_t> h_atom_uv_off(natom, 0);
    for (int a = 0; a < natom; ++a) {
        h_atom_nlmo[a] = static_cast<int>(args.riatom_to_lmos_ext[a].size());
        h_atom_npao[a] = static_cast<int>(args.riatom_to_paos_ext[a].size());
        h_atom_uv_off[a] = uv_map_elems;
        if (has_qab) {
            uv_map_elems += static_cast<size_t>(h_atom_npao[a]) * static_cast<size_t>(h_atom_npao[a]);
        }
    }

    const size_t df_oq_bytes =
        (qij_elems + qia_elems) * sizeof(double) +
        (static_cast<size_t>(natom) * naocc + static_cast<size_t>(natom) * nbf + 2 * static_cast<size_t>(natom) +
         static_cast<size_t>(naux)) *
            sizeof(int) +
        (2 * static_cast<size_t>(naux)) * sizeof(size_t);
    const size_t df_ab_bytes =
        has_qab
            ? (qab_elems * sizeof(double) + uv_map_elems * sizeof(int) +
               (static_cast<size_t>(naux) + static_cast<size_t>(natom)) * sizeof(size_t))
            : 0;

    // Pre-compute extended PAO domains and ij_in_ext in parallel for all strong unique pairs so we
    // can size the exact single-pair minimum working set before deciding DF GPU residency.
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

    size_t single_pair_bytes = 0;
    {
        size_t sp_max_A = 0, sp_max_naux = 0, sp_max_n_io = 0, sp_max_n_iv_pao = 0, sp_max_n_iv = 0;
        size_t sp_max_ov_q = 0, sp_max_vv_q = 0, sp_max_k_ov = 0, sp_max_k_io = 0;
        size_t sp_max_ov_el = 0, sp_max_vvv_el = 0, sp_max_np_in = 0, sp_max_np_out = 0;
        size_t sp_max_1slice_ov = 0, sp_max_1slice_vv = 0;
        bool sp_any_od = false;
        for (int u = 0; u < n_upairs; ++u) {
            const int ij = unique_pairs[u];
            const int i = args.ij_to_i_j[ij].first;
            const int j = args.ij_to_i_j[ij].second;
            const bool od = (i != j);
            if (od) sp_any_od = true;
            const bool is_s = (args.i_j_to_ij_strong[i][j] != -1);
            const size_t na = args.lmopair_to_ribfs[ij].size();
            const size_t nl = args.lmopair_to_lmos[ij].size();
            const size_t npa = args.lmopair_to_paos[ij].size();
            const size_t npn = static_cast<size_t>(args.n_pno[ij]);
            if (na == 0 || nl == 0 || npa == 0 || npn == 0) continue;

            const size_t Aq = static_cast<size_t>(ccsd_quantize_dim(static_cast<int>(na)));
            sp_max_A = std::max(sp_max_A, Aq);
            sp_max_naux = std::max(sp_max_naux, na);
            sp_max_n_io = std::max(sp_max_n_io, na * nl);
            sp_max_n_iv_pao = std::max(sp_max_n_iv_pao, na * npa);
            sp_max_n_iv = std::max(sp_max_n_iv, na * npn);
            sp_max_ov_el = std::max(sp_max_ov_el, nl * npn);
            sp_max_vvv_el = std::max(sp_max_vvv_el, npn * npn * npn);
            sp_max_ov_q = std::max(sp_max_ov_q, na * nl * npn);
            sp_max_vv_q = std::max(sp_max_vv_q, na * npn * npn);
            if (!is_s) {
                sp_max_1slice_ov = std::max(sp_max_1slice_ov, nl * npa);
                sp_max_1slice_vv = std::max(sp_max_1slice_vv, npa * npa + npa * npn);
            } else {
                const size_t npe = u_ext_paos[u].size();
                sp_max_k_ov = std::max(sp_max_k_ov, nl * npe * npn);
                sp_max_k_io = std::max(sp_max_k_io, nl * npn * npe);
                sp_max_1slice_ov = std::max(sp_max_1slice_ov, nl * (npe + npa));
                sp_max_1slice_vv = std::max(sp_max_1slice_vv, npa * npe + npn * npe + npn * npa);
                size_t np_in = 0, np_out = 0;
                for (int k : args.lmopair_to_lmos[ij]) {
                    const int kj = args.i_j_to_ij[k][j];
                    np_in += 2 * npn * args.lmopair_to_paos[kj].size();
                    np_out += 2 * npn * static_cast<size_t>(args.n_pno[kj]);
                    if (od) {
                        const int ik = args.i_j_to_ij[i][k];
                        np_in += 2 * npn * args.lmopair_to_paos[ik].size();
                        np_out += 2 * npn * static_cast<size_t>(args.n_pno[ik]);
                    }
                }
                sp_max_np_in = std::max(sp_max_np_in, np_in);
                sp_max_np_out = std::max(sp_max_np_out, np_out);
            }
        }
        const size_t mul_od = sp_any_od ? 2 : 1;
        const size_t ints_tmp = ints_resident ? 0 : ((mul_od + 1) * sp_max_ov_el + mul_od * sp_max_vvv_el);
        single_pair_bytes =
            (sp_max_A * sp_max_A + sp_max_naux + mul_od * (2 * sp_max_n_io + sp_max_n_iv_pao + 2 * sp_max_n_iv) +
             sp_max_ov_q + sp_max_vv_q + sp_max_1slice_ov + sp_max_1slice_vv + mul_od * (sp_max_k_ov + sp_max_k_io) +
             sp_max_np_in + sp_max_np_out + ints_tmp) *
            sizeof(double);
    }

    const size_t rem_after_q = rem_after_q_raw - (ints_resident ? ints_total_bytes : 0);
    // Decouple qij+qia (df_oq_on_gpu) from qab (df_ab_on_gpu): even when huge qab does not fit on GPU
    // (or in direct mode where qab is absent), keep qij+qia GPU-resident whenever they fit cleanly.
    const size_t min_df_work_bytes =
        single_pair_bytes + (single_pair_bytes / 2) +
        std::max<size_t>(std::min<size_t>(64ULL << 20, rem_after_q / 4),
                         std::min<size_t>(1536ULL << 20, rem_after_q / 8));
    const bool df_oq_on_gpu = (df_oq_bytes + min_df_work_bytes <= rem_after_q);
    const bool df_ab_on_gpu =
        has_qab && df_oq_on_gpu && (df_oq_bytes + df_ab_bytes + min_df_work_bytes <= rem_after_q);
    const size_t df_resident_bytes = (df_oq_on_gpu ? df_oq_bytes : 0) + (df_ab_on_gpu ? df_ab_bytes : 0);

    CcsdGpuBuf<int> d_q_to_center, d_atom_nlmo, d_atom_npao, d_atom_lmo_dense, d_atom_pao_dense, d_atom_uv_map;
    CcsdGpuBuf<size_t> d_atom_uv_off, d_qij_off, d_qia_off, d_qab_off;
    CcsdGpuBuf<double> d_qij_data, d_qia_data, d_qab_data;

    if (df_oq_on_gpu) {
        std::vector<int> h_atom_lmo_dense(static_cast<size_t>(natom) * naocc, -1);
        std::vector<int> h_atom_pao_dense(static_cast<size_t>(natom) * nbf, -1);
        std::unique_ptr<int[]> h_atom_uv_map((df_ab_on_gpu && uv_map_elems > 0) ? new int[uv_map_elems] : nullptr);
#pragma omp parallel for schedule(dynamic, 1)
        for (int a = 0; a < natom; ++a) {
            std::memcpy(h_atom_lmo_dense.data() + static_cast<size_t>(a) * naocc,
                        args.riatom_to_lmos_ext_dense[a].data(), static_cast<size_t>(naocc) * sizeof(int));
            std::memcpy(h_atom_pao_dense.data() + static_cast<size_t>(a) * nbf,
                        args.riatom_to_paos_ext_dense[a].data(), static_cast<size_t>(nbf) * sizeof(int));
            if (df_ab_on_gpu && h_atom_uv_map) {
                const size_t m = static_cast<size_t>(h_atom_npao[a]);
                if (m > 0) {
                    int* dst_uv = h_atom_uv_map.get() + h_atom_uv_off[a];
                    if (static_cast<size_t>(a) < args.riatom_to_pao_pairs_compact.size() &&
                        args.riatom_to_pao_pairs_compact[a].size() == m * m) {
                        std::memcpy(dst_uv, args.riatom_to_pao_pairs_compact[a].data(), m * m * sizeof(int));
                    } else {
                        std::fill_n(dst_uv, m * m, -1);
                    }
                }
            }
        }

        d_q_to_center.ensure(naux, "CCSD q_to_center");
        d_atom_nlmo.ensure(natom, "CCSD atom_nlmo");
        d_atom_npao.ensure(natom, "CCSD atom_npao");
        d_atom_lmo_dense.ensure(h_atom_lmo_dense.size(), "CCSD atom_lmo_dense");
        d_atom_pao_dense.ensure(h_atom_pao_dense.size(), "CCSD atom_pao_dense");
        d_qij_off.ensure(naux, "CCSD qij_off");
        d_qia_off.ensure(naux, "CCSD qia_off");
        d_qij_data.ensure(std::max<size_t>(1, qij_elems), "CCSD qij_data");
        d_qia_data.ensure(std::max<size_t>(1, qia_elems), "CCSD qia_data");

        CHECK_CUDA(cudaMemcpyAsync(d_q_to_center.get(), q_to_center.data(), naux * sizeof(int), cudaMemcpyHostToDevice, stream_handle));
        CHECK_CUDA(cudaMemcpyAsync(d_atom_nlmo.get(), h_atom_nlmo.data(), natom * sizeof(int), cudaMemcpyHostToDevice, stream_handle));
        CHECK_CUDA(cudaMemcpyAsync(d_atom_npao.get(), h_atom_npao.data(), natom * sizeof(int), cudaMemcpyHostToDevice, stream_handle));
        CHECK_CUDA(cudaMemcpyAsync(d_atom_lmo_dense.get(), h_atom_lmo_dense.data(), h_atom_lmo_dense.size() * sizeof(int), cudaMemcpyHostToDevice, stream_handle));
        CHECK_CUDA(cudaMemcpyAsync(d_atom_pao_dense.get(), h_atom_pao_dense.data(), h_atom_pao_dense.size() * sizeof(int), cudaMemcpyHostToDevice, stream_handle));
        CHECK_CUDA(cudaMemcpyAsync(d_qij_off.get(), h_qij_off.data(), naux * sizeof(size_t), cudaMemcpyHostToDevice, stream_handle));
        CHECK_CUDA(cudaMemcpyAsync(d_qia_off.get(), h_qia_off.data(), naux * sizeof(size_t), cudaMemcpyHostToDevice, stream_handle));

        if (df_ab_on_gpu) {
            d_atom_uv_off.ensure(natom, "CCSD atom_uv_off");
            d_atom_uv_map.ensure(std::max<size_t>(1, uv_map_elems), "CCSD atom_uv_map");
            d_qab_off.ensure(naux, "CCSD qab_off");
            d_qab_data.ensure(std::max<size_t>(1, qab_elems), "CCSD qab_data");
            CHECK_CUDA(cudaMemcpyAsync(d_atom_uv_off.get(), h_atom_uv_off.data(), natom * sizeof(size_t), cudaMemcpyHostToDevice, stream_handle));
            if (uv_map_elems > 0) CHECK_CUDA(cudaMemcpyAsync(d_atom_uv_map.get(), h_atom_uv_map.get(), uv_map_elems * sizeof(int), cudaMemcpyHostToDevice, stream_handle));
            CHECK_CUDA(cudaMemcpyAsync(d_qab_off.get(), h_qab_off.data(), naux * sizeof(size_t), cudaMemcpyHostToDevice, stream_handle));
        }

        // Double-buffered pinned streaming upload of sparse DF tensors (avoids GB serial zero-init + pageable H2D).
        constexpr size_t DF_STAGE_ELEMS = 4ULL << 20;  // 32 MiB per staging slot
        CcsdPinnedBuf<double> h_stage[2];
        CcsdCudaEvent ev_stage[2];
        bool ev_armed[2] = {false, false};
        int slot = 0;
        auto stream_upload_df = [&](const std::vector<SharedMatrix>& mats, const std::vector<size_t>& offs,
                                    size_t total_el, double* d_dst, bool is_1d) {
            if (total_el == 0) return;
            int q0 = 0;
            while (q0 < naux) {
                int q1 = q0;
                size_t chunk_el = 0;
                while (q1 < naux) {
                    const size_t el = is_1d
                                          ? static_cast<size_t>(mats[q1]->nrow())
                                          : (static_cast<size_t>(mats[q1]->nrow()) * static_cast<size_t>(mats[q1]->ncol()));
                    if (q1 > q0 && chunk_el + el > DF_STAGE_ELEMS) break;
                    chunk_el += el;
                    ++q1;
                }
                if (chunk_el == 0) {
                    q0 = q1;
                    continue;
                }
                if (ev_armed[slot]) {
                    CHECK_CUDA(cudaEventSynchronize(ev_stage[slot].get()));
                }
                h_stage[slot].ensure(chunk_el, "CCSD DF stage");
                double* hp = h_stage[slot].get();
                const size_t base_off = offs[q0];
#pragma omp parallel for schedule(static) if (q1 - q0 >= 8)
                for (int q = q0; q < q1; ++q) {
                    const size_t el = is_1d
                                          ? static_cast<size_t>(mats[q]->nrow())
                                          : (static_cast<size_t>(mats[q]->nrow()) * static_cast<size_t>(mats[q]->ncol()));
                    if (el > 0) {
                        std::memcpy(hp + (offs[q] - base_off), mats[q]->pointer()[0], el * sizeof(double));
                    }
                }
                CHECK_CUDA(cudaMemcpyAsync(d_dst + base_off, hp, chunk_el * sizeof(double), cudaMemcpyHostToDevice, stream_handle));
                ev_stage[slot].record(stream_handle);
                ev_armed[slot] = true;
                slot ^= 1;
                q0 = q1;
            }
        };
        stream_upload_df(args.qij, h_qij_off, qij_elems, d_qij_data.get(), false);
        stream_upload_df(args.qia, h_qia_off, qia_elems, d_qia_data.get(), false);
        if (df_ab_on_gpu) {
            stream_upload_df(args.qab, h_qab_off, qab_elems, d_qab_data.get(), true);
        }
        CHECK_CUDA(cudaStreamSynchronize(stream_handle));
    }
    const double t_upload_s = secs_since(t_upload0);

    const size_t work_budget = rem_after_q - df_resident_bytes;
    const size_t tile_work_avail = (work_budget > single_pair_bytes) ? (work_budget - single_pair_bytes) : (16ULL << 20);
    const size_t max_L_cap = (tile_work_avail > (16ULL << 30)) ? (2048ULL << 20) : (256ULL << 20);
    const size_t max_L_chunk_bytes = std::max<size_t>(8ULL << 20, std::min<size_t>(max_L_cap, tile_work_avail / 5));
    const size_t tile_scr_cap = (tile_work_avail > (16ULL << 30)) ? (2048ULL << 20) : (512ULL << 20);
    const size_t tile_scratch_budget =
        std::max<size_t>(8ULL << 20, std::min<size_t>(tile_scr_cap, tile_work_avail / 4));

    // Initialize 3-tier DlpnoQStateStore (Tier 1 GPU / Tier 2 Hugepage Host / Tier 3 NVMe Spill).
    QStateTier q_tier = QStateTier::GpuResident;
    if (!q_resident) {
        const size_t host_q_bytes =
            ((!args.write_qia_pno ? st.tot_qma : 0ULL) + (!args.write_qab_pno ? st.tot_qab_stored : 0ULL)) *
            sizeof(double);
        if (force_tier_env == "nvme") {
            q_tier = QStateTier::NvmeSpill;
        } else if (force_tier_env == "host") {
            q_tier = QStateTier::HostFlatPacked;
        } else {
            const double q_host_max_gb = args.options.get_double("DLPNO_Q_HOST_MAX_GB");
            size_t q_host_cap_bytes = 0;
            if (q_host_max_gb > 0.0) {
                q_host_cap_bytes = static_cast<size_t>(q_host_max_gb * 1024.0 * 1024.0 * 1024.0);
            } else {
                size_t host_mem = args.host_memory_bytes;
                if (host_mem == 0) {
                    const long pages = ::sysconf(_SC_PHYS_PAGES);
                    const long page_sz = ::sysconf(_SC_PAGE_SIZE);
                    if (pages > 0 && page_sz > 0) {
                        host_mem = static_cast<size_t>(pages) * static_cast<size_t>(page_sz);
                    } else {
                        host_mem = 64ULL << 30;
                    }
                }
                const size_t df_host_bytes = (qij_elems + qia_elems + qab_elems) * sizeof(double);
                const size_t safety_margin = static_cast<size_t>(0.15 * static_cast<double>(host_mem));
                const size_t free_after_df =
                    (host_mem > df_host_bytes + safety_margin) ? (host_mem - df_host_bytes - safety_margin) : 0;
                q_host_cap_bytes =
                    std::min(static_cast<size_t>(0.45 * static_cast<double>(host_mem)), free_after_df);
            }
            q_tier = (host_q_bytes > 0 && host_q_bytes > q_host_cap_bytes) ? QStateTier::NvmeSpill
                                                                           : QStateTier::HostFlatPacked;
        }
    }
    const std::string spill_dir = args.options.get_str("DLPNO_Q_SPILL_DIR");
    st.q_store.init(qstore_descs, q_tier, st.q_pack_tri, spill_dir, !args.write_qia_pno, !args.write_qab_pno);

    // 3. Sort unique pairs by naux_ij ascending for tight batched Cholesky chunks.
    std::vector<int> sorted_upairs = unique_pairs;
    std::sort(sorted_upairs.begin(), sorted_upairs.end(), [&](int a, int b) {
        return args.lmopair_to_ribfs[a].size() < args.lmopair_to_ribfs[b].size();
    });

    // Reusable chunk & per-pair GPU & pinned host buffers (pre-sized once -> zero mid-loop cudaFree stalls!).
    CcsdGpuBuf<CcsdMetricPairSpan> d_spans;
    CcsdGpuBuf<int> d_chunk_ribfs, d_chunk_lmos, d_chunk_paos, d_chunk_ext_paos, d_chunk_ij_in_ext;
    CcsdGpuBuf<double> d_L_chunk, d_small_B_chunk, d_small_C_chunk;
    CcsdGpuBuf<double*> d_L_ptrs, d_L_val_ptrs, d_B_val_ptrs, d_L_str_ptrs, d_C_str_ptrs;
    CcsdGpuBuf<int> d_potrf_info;

    CcsdGpuBuf<int> d_nonproj_idx;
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

        // Dry-run chunk loop to pre-size chunk buffers once.
        size_t max_L_el = 0, max_chunk_ribfs = 0;
        size_t max_chunk_lmos = 0, max_chunk_paos = 0, max_chunk_ext = 0, max_chunk_ije = 0;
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
            size_t cr = 0, cl = 0, cp = 0, ce = 0, cije = 0;
            for (int p = dpos; p < ep; ++p) {
                const int ij_p = sorted_upairs[p];
                cr += args.lmopair_to_ribfs[ij_p].size();
                cl += args.lmopair_to_lmos[ij_p].size();
                cp += args.lmopair_to_paos[ij_p].size();
                const int ip = args.ij_to_i_j[ij_p].first;
                const int jp = args.ij_to_i_j[ij_p].second;
                if (args.i_j_to_ij_strong[ip][jp] != -1) {
                    const int up = pair_to_upair[ij_p];
                    ce += u_ext_paos[up].size();
                    cije += u_ij_in_ext[up].size();
                }
            }
            max_chunk_ribfs = std::max(max_chunk_ribfs, cr);
            max_chunk_lmos = std::max(max_chunk_lmos, cl);
            max_chunk_paos = std::max(max_chunk_paos, cp);
            max_chunk_ext = std::max(max_chunk_ext, ce);
            max_chunk_ije = std::max(max_chunk_ije, cije);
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
        d_L_val_ptrs.ensure(64, "CCSD L_val_ptrs");
        d_B_val_ptrs.ensure(64, "CCSD B_val_ptrs");
        d_L_str_ptrs.ensure(64, "CCSD L_str_ptrs");
        d_C_str_ptrs.ensure(64, "CCSD C_str_ptrs");
        d_potrf_info.ensure(64, "CCSD potrf_info");
        if (max_chunk_ribfs > 0) d_chunk_ribfs.ensure(max_chunk_ribfs, "CCSD chunk ribfs");
        if (df_oq_on_gpu && max_chunk_lmos > 0) d_chunk_lmos.ensure(max_chunk_lmos, "CCSD chunk lmos");
        if (df_oq_on_gpu && max_chunk_paos > 0) d_chunk_paos.ensure(max_chunk_paos, "CCSD chunk paos");
        if (df_oq_on_gpu && max_chunk_ext > 0) d_chunk_ext_paos.ensure(max_chunk_ext, "CCSD chunk ext_paos");
        if (max_chunk_ije > 0) d_chunk_ij_in_ext.ensure(max_chunk_ije, "CCSD chunk ij_in_ext");
        if (max_L_el > 0) d_L_chunk.ensure(max_L_el, "CCSD L_chunk");

        if (est_prealloc_bytes <= (work_budget * 3) / 4) {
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
            if (!ints_resident) {
                d_K_mibj_ij.ensure(max_ov_el, "CCSD K_mibj_ij");
                d_J_ijmb.ensure(max_ov_el, "CCSD J_ijmb");
                d_K_ivvv_ij.ensure(max_vvv_el, "CCSD K_ivvv_ij");
                if (any_off_diag) {
                    d_K_mibj_ji.ensure(max_ov_el, "CCSD K_mibj_ji");
                    d_K_ivvv_ji.ensure(max_vvv_el, "CCSD K_ivvv_ji");
                }
            }
        }
    }

    CcsdPinnedBuf<double> h_stage_in1, h_stage_in2;
    CcsdPinnedBuf<double> h_B_ov_out, h_B_vv_out, h_nonproj_out;
    CcsdPinnedBuf<double> h_K_mibj_ij, h_K_mibj_ji, h_J_ijmb, h_K_ivvv_ij, h_K_ivvv_ji;
    CcsdPinnedBuf<double> h_i_Qk_ij, h_i_Qk_ji, h_i_Qa_ij, h_i_Qa_ji;

    // Chunk-batched D2H output staging when q_resident && df_oq_on_gpu && df_ab_on_gpu (~9 syncs instead of 366!).
    const bool batch_chunk_d2h = (q_resident && df_oq_on_gpu && df_ab_on_gpu);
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

        // ---- Pack chunk-level pair index arrays once & run chunk-batched Step 3.1 TRSMs (Phase 7A) ----
        auto ts_chk0 = clock::now();
        std::vector<int> h_lmo_off(B, 0), h_pao_off(B, 0), h_ext_off(B, 0), h_ij_in_ext_off(B, 0);
        std::vector<int> h_chunk_lmos, h_chunk_paos, h_chunk_ext_paos, h_chunk_ij_in_ext;
        std::vector<int> valid_small_b;
        int L_max_chk = 0, P_max_chk = 0;
        for (int b = 0; b < B; ++b) {
            const int ij = sorted_upairs[pos + b];
            if (h_potrf_info[b] != 0) continue;
            const int i = args.ij_to_i_j[ij].first;
            const int j = args.ij_to_i_j[ij].second;
            const bool is_strong = (args.i_j_to_ij_strong[i][j] != -1);
            const auto& pl = args.lmopair_to_lmos[ij];
            const auto& pp = args.lmopair_to_paos[ij];
            const int naux_u = static_cast<int>(args.lmopair_to_ribfs[ij].size());
            const int nlmo_u = static_cast<int>(pl.size());
            const int npao_u = static_cast<int>(pp.size());
            const int npno_u = args.n_pno[ij];
            if (naux_u == 0 || nlmo_u == 0 || npao_u == 0 || npno_u == 0) continue;
            const int upair_idx = pair_to_upair[ij];
            if (df_oq_on_gpu) {
                h_lmo_off[b] = static_cast<int>(h_chunk_lmos.size());
                h_pao_off[b] = static_cast<int>(h_chunk_paos.size());
                h_chunk_lmos.insert(h_chunk_lmos.end(), pl.begin(), pl.end());
                h_chunk_paos.insert(h_chunk_paos.end(), pp.begin(), pp.end());
                if (is_strong) {
                    const auto& ep = u_ext_paos[upair_idx];
                    h_ext_off[b] = static_cast<int>(h_chunk_ext_paos.size());
                    h_chunk_ext_paos.insert(h_chunk_ext_paos.end(), ep.begin(), ep.end());
                }
            }
            if (is_strong) {
                const auto& ije = u_ij_in_ext[upair_idx];
                h_ij_in_ext_off[b] = static_cast<int>(h_chunk_ij_in_ext.size());
                h_chunk_ij_in_ext.insert(h_chunk_ij_in_ext.end(), ije.begin(), ije.end());
            }
            L_max_chk = std::max(L_max_chk, nlmo_u);
            P_max_chk = std::max(P_max_chk, npno_u);
            valid_small_b.push_back(b);
        }
        if (df_oq_on_gpu) {
            if (!h_chunk_lmos.empty()) {
                d_chunk_lmos.ensure(h_chunk_lmos.size(), "CCSD chunk_lmos");
                CHECK_CUDA(cudaMemcpyAsync(d_chunk_lmos.get(), h_chunk_lmos.data(), h_chunk_lmos.size() * sizeof(int),
                                           cudaMemcpyHostToDevice, stream_handle));
            }
            if (!h_chunk_paos.empty()) {
                d_chunk_paos.ensure(h_chunk_paos.size(), "CCSD chunk_paos");
                CHECK_CUDA(cudaMemcpyAsync(d_chunk_paos.get(), h_chunk_paos.data(), h_chunk_paos.size() * sizeof(int),
                                           cudaMemcpyHostToDevice, stream_handle));
            }
            if (!h_chunk_ext_paos.empty()) {
                d_chunk_ext_paos.ensure(h_chunk_ext_paos.size(), "CCSD chunk_ext_paos");
                CHECK_CUDA(cudaMemcpyAsync(d_chunk_ext_paos.get(), h_chunk_ext_paos.data(), h_chunk_ext_paos.size() * sizeof(int),
                                           cudaMemcpyHostToDevice, stream_handle));
            }
        }
        if (!h_chunk_ij_in_ext.empty()) {
            d_chunk_ij_in_ext.ensure(h_chunk_ij_in_ext.size(), "CCSD chunk_ij_in_ext");
            CHECK_CUDA(cudaMemcpyAsync(d_chunk_ij_in_ext.get(), h_chunk_ij_in_ext.data(), h_chunk_ij_in_ext.size() * sizeof(int),
                                       cudaMemcpyHostToDevice, stream_handle));
        }

        const int W_max_chk = 1 + 2 * L_max_chk + 2 * P_max_chk;
        const size_t small_stride = static_cast<size_t>(A) * static_cast<size_t>(W_max_chk);
        const size_t small_tot_el = static_cast<size_t>(B) * small_stride;
        const bool chunk_small_batched =
            df_oq_on_gpu && !valid_small_b.empty() && (2 * small_tot_el * sizeof(double) <= tile_scratch_budget);

        if (chunk_small_batched) {
            d_small_B_chunk.ensure(small_tot_el, "CCSD small_B_chunk");
            CHECK_CUDA(cudaMemsetAsync(d_small_B_chunk.get(), 0, small_tot_el * sizeof(double), stream_handle));

            std::vector<double*> h_Lv, h_Bv, h_Ls, h_Cs;
            h_Lv.reserve(valid_small_b.size());
            h_Bv.reserve(valid_small_b.size());
            h_Ls.reserve(valid_small_b.size());
            h_Cs.reserve(valid_small_b.size());
            const int col_iv = 1 + 2 * L_max_chk;
            const int col_jv = col_iv + P_max_chk;

            // Pre-size scratch before loop to avoid mid-loop reallocation while prior kernels are in flight.
            size_t max_iv_pao_chk = 0;
            bool any_od_chk = false;
            for (int b : valid_small_b) {
                const int ij = sorted_upairs[pos + b];
                if (args.ij_to_i_j[ij].first != args.ij_to_i_j[ij].second) any_od_chk = true;
                max_iv_pao_chk = std::max(
                    max_iv_pao_chk,
                    args.lmopair_to_ribfs[ij].size() * args.lmopair_to_paos[ij].size());
            }
            if (max_iv_pao_chk > 0) {
                d_q_iv_pao.ensure(max_iv_pao_chk, "CCSD q_iv_pao");
                if (any_od_chk) d_q_jv_pao.ensure(max_iv_pao_chk, "CCSD q_jv_pao");
            }

            bool any_strong_chk = false;
            for (int b : valid_small_b) {
                const int ij = sorted_upairs[pos + b];
                const int i = args.ij_to_i_j[ij].first;
                const int j = args.ij_to_i_j[ij].second;
                const bool off_diag = (i != j);
                const bool is_strong = (args.i_j_to_ij_strong[i][j] != -1);
                const int naux_u = static_cast<int>(args.lmopair_to_ribfs[ij].size());
                const int nlmo_u = static_cast<int>(args.lmopair_to_lmos[ij].size());
                const int npao_u = static_cast<int>(args.lmopair_to_paos[ij].size());
                const int npno_u = args.n_pno[ij];
                const int upair_idx = pair_to_upair[ij];
                const double* d_X_ij = d_X_pno.get() + u_x_off[upair_idx];
                double* B_small_b = d_small_B_chunk.get() + static_cast<size_t>(b) * small_stride;

                ccsd_gather_small_df_strided_kernel<<<static_cast<unsigned int>(naux_u), 128, 0, stream_handle>>>(
                    naux_u, nlmo_u, npao_u, L_max_chk, W_max_chk, i, j, off_diag ? 1 : 0, naocc, nbf,
                    d_chunk_ribfs.get() + h_spans[b].ribf_off,
                    d_chunk_lmos.get() + h_lmo_off[b],
                    d_chunk_paos.get() + h_pao_off[b],
                    d_q_to_center.get(), d_atom_nlmo.get(), d_atom_npao.get(),
                    d_atom_lmo_dense.get(), d_atom_pao_dense.get(),
                    d_qij_off.get(), d_qij_data.get(), d_qia_off.get(), d_qia_data.get(),
                    B_small_b, d_q_iv_pao.get(), off_diag ? d_q_jv_pao.get() : nullptr);
                CHECK_CUDA(cudaGetLastError());

                CHECK_CUBLAS(cublasDgemm(
                    cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N,
                    npno_u, naux_u, npao_u, &one, d_X_ij, npno_u, d_q_iv_pao.get(), npao_u,
                    &zero, B_small_b + col_iv, W_max_chk));
                if (off_diag) {
                    CHECK_CUBLAS(cublasDgemm(
                        cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N,
                        npno_u, naux_u, npao_u, &one, d_X_ij, npno_u, d_q_jv_pao.get(), npao_u,
                        &zero, B_small_b + col_jv, W_max_chk));
                }

                double* L_b = d_L_chunk.get() + static_cast<size_t>(b) * aa_stride;
                h_Lv.push_back(L_b);
                h_Bv.push_back(B_small_b);
                if (is_strong) {
                    any_strong_chk = true;
                    h_Ls.push_back(L_b);
                }
            }

            const int B_val = static_cast<int>(h_Lv.size());
            d_L_val_ptrs.ensure(B_val, "CCSD L_val_ptrs");
            d_B_val_ptrs.ensure(B_val, "CCSD B_val_ptrs");
            CHECK_CUDA(cudaMemcpyAsync(d_L_val_ptrs.get(), h_Lv.data(), B_val * sizeof(double*), cudaMemcpyHostToDevice, stream_handle));
            CHECK_CUDA(cudaMemcpyAsync(d_B_val_ptrs.get(), h_Bv.data(), B_val * sizeof(double*), cudaMemcpyHostToDevice, stream_handle));
            CHECK_CUBLAS(cublasDtrsmBatched(
                cublas_handle, CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_T, CUBLAS_DIAG_NON_UNIT,
                W_max_chk, A, &one, d_L_val_ptrs.get(), A, d_B_val_ptrs.get(), W_max_chk, B_val));

            if (any_strong_chk) {
                d_small_C_chunk.ensure(small_tot_el, "CCSD small_C_chunk");
                CHECK_CUDA(cudaMemcpyAsync(d_small_C_chunk.get(), d_small_B_chunk.get(),
                                           small_tot_el * sizeof(double), cudaMemcpyDeviceToDevice, stream_handle));
                for (int b : valid_small_b) {
                    const int ij = sorted_upairs[pos + b];
                    const int i = args.ij_to_i_j[ij].first;
                    const int j = args.ij_to_i_j[ij].second;
                    if (args.i_j_to_ij_strong[i][j] != -1) {
                        h_Cs.push_back(d_small_C_chunk.get() + static_cast<size_t>(b) * small_stride);
                    }
                }
                const int B_str = static_cast<int>(h_Ls.size());
                d_L_str_ptrs.ensure(B_str, "CCSD L_str_ptrs");
                d_C_str_ptrs.ensure(B_str, "CCSD C_str_ptrs");
                CHECK_CUDA(cudaMemcpyAsync(d_L_str_ptrs.get(), h_Ls.data(), B_str * sizeof(double*), cudaMemcpyHostToDevice, stream_handle));
                CHECK_CUDA(cudaMemcpyAsync(d_C_str_ptrs.get(), h_Cs.data(), B_str * sizeof(double*), cudaMemcpyHostToDevice, stream_handle));
                CHECK_CUBLAS(cublasDtrsmBatched(
                    cublas_handle, CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT,
                    W_max_chk, A, &one, d_L_str_ptrs.get(), A, d_C_str_ptrs.get(), W_max_chk, B_str));
            }
        }
        t_chol_s += secs_since(ts_chk0);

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
            const int npao_ext = is_strong ? static_cast<int>(ext_paos.size()) : npao_u;

            // Chunk-level device pointers for this pair (uploaded once per chunk!)
            const int* d_ribfs_b = df_oq_on_gpu ? (d_chunk_ribfs.get() + h_spans[b].ribf_off) : nullptr;
            const int* d_lmos_b = df_oq_on_gpu ? (d_chunk_lmos.get() + h_lmo_off[b]) : nullptr;
            const int* d_paos_b = df_oq_on_gpu ? (d_chunk_paos.get() + h_pao_off[b]) : nullptr;
            const int* d_ext_paos_b = (df_oq_on_gpu && is_strong) ? (d_chunk_ext_paos.get() + h_ext_off[b]) : nullptr;
            const int* d_ij_in_ext_b = is_strong ? (d_chunk_ij_in_ext.get() + h_ij_in_ext_off[b]) : nullptr;

            // ---- Step 3.1: Small DF slices (q_pair, q_io, q_jo, q_iv, q_jv) + TRSMs ----
            auto ts0 = clock::now();
            const size_t n_io = static_cast<size_t>(naux_u) * static_cast<size_t>(nlmo_u);
            const size_t n_iv_pao = static_cast<size_t>(naux_u) * static_cast<size_t>(npao_u);
            const size_t n_iv = static_cast<size_t>(naux_u) * static_cast<size_t>(npno_u);

            d_B_pair.ensure(naux_u, "CCSD B_pair");
            d_B_io.ensure(n_io, "CCSD B_io");
            if (off_diag) d_B_jo.ensure(n_io, "CCSD B_jo");
            d_B_iv.ensure(n_iv, "CCSD B_iv");
            if (off_diag) d_B_jv.ensure(n_iv, "CCSD B_jv");
            if (is_strong) {
                d_C_io.ensure(n_io, "CCSD C_io");
                d_C_iv.ensure(n_iv, "CCSD C_iv");
                if (off_diag) {
                    d_C_jo.ensure(n_io, "CCSD C_jo");
                    d_C_jv.ensure(n_iv, "CCSD C_jv");
                }
            }

            if (chunk_small_batched) {
                ccsd_unpack_small_strided_kernel<<<static_cast<unsigned int>(naux_u), 128, 0, stream_handle>>>(
                    naux_u, nlmo_u, npno_u, L_max_chk, P_max_chk, W_max_chk,
                    off_diag ? 1 : 0, is_strong ? 1 : 0,
                    d_small_B_chunk.get() + static_cast<size_t>(b) * small_stride,
                    is_strong ? (d_small_C_chunk.get() + static_cast<size_t>(b) * small_stride) : nullptr,
                    d_B_pair.get(), d_B_io.get(), off_diag ? d_B_jo.get() : nullptr,
                    d_B_iv.get(), off_diag ? d_B_jv.get() : nullptr,
                    is_strong ? d_C_io.get() : nullptr, (is_strong && off_diag) ? d_C_jo.get() : nullptr,
                    is_strong ? d_C_iv.get() : nullptr, (is_strong && off_diag) ? d_C_jv.get() : nullptr);
                CHECK_CUDA(cudaGetLastError());
            } else {
                d_q_iv_pao.ensure(n_iv_pao, "CCSD q_iv_pao");
                if (off_diag) d_q_jv_pao.ensure(n_iv_pao, "CCSD q_jv_pao");

                if (df_oq_on_gpu) {
                    ccsd_gather_small_df_kernel<<<static_cast<unsigned int>(naux_u), 128, 0, stream_handle>>>(
                        naux_u, nlmo_u, npao_u, i, j, naocc, nbf,
                        d_ribfs_b, d_lmos_b, d_paos_b,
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
                    CHECK_CUDA(cudaMemcpyAsync(d_C_io.get(), d_B_io.get(), n_io * sizeof(double), cudaMemcpyDeviceToDevice, stream_handle));
                    CHECK_CUDA(cudaMemcpyAsync(d_C_iv.get(), d_B_iv.get(), n_iv * sizeof(double), cudaMemcpyDeviceToDevice, stream_handle));
                    CHECK_CUBLAS(cublasDtrsm(
                        cublas_handle, CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT,
                        nlmo_u, naux_u, &one, d_L_ij, A, d_C_io.get(), nlmo_u));
                    CHECK_CUBLAS(cublasDtrsm(
                        cublas_handle, CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT,
                        npno_u, naux_u, &one, d_L_ij, A, d_C_iv.get(), npno_u));
                    if (off_diag) {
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
                    if (df_oq_on_gpu) {
                        dim3 grid(static_cast<unsigned int>(qn), static_cast<unsigned int>(nlmo_u), 1);
                        ccsd_gather_qov_slice_kernel<<<grid, 128, 0, stream_handle>>>(
                            q0, qn, nlmo_u, npao_u, naocc, nbf,
                            d_ribfs_b, d_lmos_b, d_paos_b,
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
                    if (!df_oq_on_gpu && q0 + q_blk < naux_u) CHECK_CUDA(cudaStreamSynchronize(stream_handle));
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
                    if (df_oq_on_gpu) {
                        dim3 grid(static_cast<unsigned int>(qn), static_cast<unsigned int>(nlmo_u), 1);
                        ccsd_gather_qov_slice_kernel<<<grid, 128, 0, stream_handle>>>(
                            q0, qn, nlmo_u, npao_ext, naocc, nbf,
                            d_ribfs_b, d_lmos_b, d_ext_paos_b,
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
                        qn * nlmo_u, npao_ext, npao_u, d_ij_in_ext_b, d_ov_tile1.get(), d_ov_tile2.get());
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
                    if (!df_oq_on_gpu && q0 + q_blk < naux_u) CHECK_CUDA(cudaStreamSynchronize(stream_handle));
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
                    if (df_ab_on_gpu) {
                        dim3 grid(static_cast<unsigned int>(qn), static_cast<unsigned int>(npao_u), 1);
                        ccsd_gather_qab_slice_kernel<<<grid, 128, 0, stream_handle>>>(
                            q0, qn, npao_u, npao_u, nbf,
                            d_ribfs_b, d_paos_b, d_paos_b,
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
                            const auto& pao_d = args.riatom_to_paos_ext_dense[cQ];
                            const size_t npao_q = static_cast<size_t>(h_atom_npao[cQ]);
                            const int* uv_compact = args.riatom_to_pao_pairs_compact[cQ].data();
                            for (int u_i = 0; u_i < npao_u; ++u_i) {
                                const int ul = pao_d[pair_paos[u_i]];
                                double* dst = hp + (static_cast<size_t>(ql) * npao_u + u_i) * npao_u;
                                if (ul < 0) {
                                    std::memset(dst, 0, static_cast<size_t>(npao_u) * sizeof(double));
                                    continue;
                                }
                                const int* u_row = uv_compact + static_cast<size_t>(ul) * npao_q;
                                for (int v_i = 0; v_i < npao_u; ++v_i) {
                                    const int vl = pao_d[pair_paos[v_i]];
                                    const int uv = (vl >= 0) ? u_row[vl] : -1;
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
                    if (!df_ab_on_gpu && q0 + q_blk < naux_u) CHECK_CUDA(cudaStreamSynchronize(stream_handle));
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
                    if (df_ab_on_gpu) {
                        dim3 grid(static_cast<unsigned int>(qn), static_cast<unsigned int>(npao_u), 1);
                        ccsd_gather_qab_slice_kernel<<<grid, 128, 0, stream_handle>>>(
                            q0, qn, npao_u, npao_ext, nbf,
                            d_ribfs_b, d_paos_b, d_ext_paos_b,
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
                            const auto& pao_d = args.riatom_to_paos_ext_dense[cQ];
                            const size_t npao_q = static_cast<size_t>(h_atom_npao[cQ]);
                            const int* uv_compact = args.riatom_to_pao_pairs_compact[cQ].data();
                            for (int u_i = 0; u_i < npao_u; ++u_i) {
                                const int ul = pao_d[pair_paos[u_i]];
                                double* dst = hp + (static_cast<size_t>(ql) * npao_u + u_i) * npao_ext;
                                if (ul < 0) {
                                    std::memset(dst, 0, static_cast<size_t>(npao_ext) * sizeof(double));
                                    continue;
                                }
                                const int* u_row = uv_compact + static_cast<size_t>(ul) * npao_q;
                                for (int v_i = 0; v_i < npao_ext; ++v_i) {
                                    const int vl = pao_d[ext_paos[v_i]];
                                    const int uv = (vl >= 0) ? u_row[vl] : -1;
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
                        qn * npno_u, npao_ext, npao_u, d_ij_in_ext_b, d_vv_tile2.get(), d_vv_tile3.get());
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
                    if (!df_ab_on_gpu && q0 + q_blk < naux_u) CHECK_CUDA(cudaStreamSynchronize(stream_handle));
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
                if (!ints_resident) {
                    d_nonproj_out.ensure(std::max<size_t>(1, np_out_total), "CCSD nonproj_out");
                }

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
                    double* j_dst = ints_resident
                                        ? (st.d_J_ikac.get() + st.np_edge_off[target_pair][k_ij])
                                        : (d_nonproj_out.get() + out_cur);
                    h_np_descs.push_back({d_j_base + static_cast<size_t>(k_ij) * n_ext_j,
                                          d_nonproj_in.get() + in_cur, idx_off, npno_u, npao_k, npao_ext, 0});
                    gtasks.push_back({npno_k, npao_k, x_ptr, d_nonproj_in.get() + in_cur, j_dst});
                    if (!ints_resident) np_unpack.push_back({target_pair, k_ij, 0, npno_k, out_cur});
                    in_cur += static_cast<size_t>(npno_u) * npao_k;
                    out_cur += static_cast<size_t>(npno_u) * npno_k;

                    // K_iakc (stored raw in st.d_2K_m_J when ints_resident; converted in-place to 2K-J in solve_lccsd_gpu)
                    double* k_dst = ints_resident
                                        ? (st.d_2K_m_J.get() + st.np_edge_off[target_pair][k_ij])
                                        : (d_nonproj_out.get() + out_cur);
                    h_np_descs.push_back({d_k_base + static_cast<size_t>(k_ij) * n_ext_k,
                                          d_nonproj_in.get() + in_cur, idx_off, npno_u, npao_k, npao_ext, 1});
                    gtasks.push_back({npno_k, npao_k, x_ptr, d_nonproj_in.get() + in_cur, k_dst});
                    if (!ints_resident) np_unpack.push_back({target_pair, k_ij, 1, npno_k, out_cur});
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
            if (!ints_resident) {
                d_K_mibj_ij.ensure(ov_el, "CCSD K_mibj_ij");
                d_J_ijmb.ensure(ov_el, "CCSD J_ijmb");
                d_K_ivvv_ij.ensure(vvv_el, "CCSD K_ivvv_ij");
                if (off_diag) {
                    d_K_mibj_ji.ensure(ov_el, "CCSD K_mibj_ji");
                    d_K_ivvv_ji.ensure(vvv_el, "CCSD K_ivvv_ji");
                }
            }

            double* p_km_ij = ints_resident ? (st.d_K_mibj.get() + st.p_ov_off[ij]) : d_K_mibj_ij.get();
            double* p_jm_ij = ints_resident ? (st.d_J_ijmb.get() + st.p_ov_off[ij]) : d_J_ijmb.get();
            double* p_kv_ij = ints_resident ? (st.d_K_ivvv.get() + st.p_ivvv_off[ij]) : d_K_ivvv_ij.get();
            double* p_km_ji = off_diag ? (ints_resident ? (st.d_K_mibj.get() + st.p_ov_off[ji]) : d_K_mibj_ji.get()) : nullptr;
            double* p_kv_ji = off_diag ? (ints_resident ? (st.d_K_ivvv.get() + st.p_ivvv_off[ji]) : d_K_ivvv_ji.get()) : nullptr;

            const double* d_B_jv_eff = off_diag ? d_B_jv.get() : d_B_iv.get();

            // K_mibj[ij] [nlmo_u, npno_u] = B_io^T * B_jv_eff
            CHECK_CUBLAS(cublasDgemm(
                cublas_handle, CUBLAS_OP_N, CUBLAS_OP_T,
                npno_u, nlmo_u, naux_u, &one, d_B_jv_eff, npno_u, d_B_io.get(), nlmo_u, &zero, p_km_ij, npno_u));
            // J_ijmb[ij] [1, ov_el] = B_pair^T * B_ov
            CHECK_CUBLAS(cublasDgemm(
                cublas_handle, CUBLAS_OP_N, CUBLAS_OP_T,
                static_cast<int>(ov_el), 1, naux_u, &one, d_B_ov.get(), static_cast<int>(ov_el),
                d_B_pair.get(), 1, &zero, p_jm_ij, static_cast<int>(ov_el)));
            // K_ivvv[ij] [npno_u, npno_u^2] = B_iv^T * B_vv
            CHECK_CUBLAS(cublasDgemm(
                cublas_handle, CUBLAS_OP_N, CUBLAS_OP_T,
                static_cast<int>(vv_row_elems), npno_u, naux_u, &one, d_B_vv.get(), static_cast<int>(vv_row_elems),
                d_B_iv.get(), npno_u, &zero, p_kv_ij, static_cast<int>(vv_row_elems)));
            if (off_diag) {
                // K_mibj[ji] [nlmo_u, npno_u] = B_jo^T * B_iv
                CHECK_CUBLAS(cublasDgemm(
                    cublas_handle, CUBLAS_OP_N, CUBLAS_OP_T,
                    npno_u, nlmo_u, naux_u, &one, d_B_iv.get(), npno_u, d_B_jo.get(), nlmo_u, &zero, p_km_ji, npno_u));
                if (ints_resident && ov_el > 0) {
                    CHECK_CUDA(cudaMemcpyAsync(st.d_J_ijmb.get() + st.p_ov_off[ji], p_jm_ij,
                                               ov_el * sizeof(double), cudaMemcpyDeviceToDevice, stream_handle));
                }
                // K_ivvv[ji] [npno_u, npno_u^2] = B_jv^T * B_vv
                CHECK_CUBLAS(cublasDgemm(
                    cublas_handle, CUBLAS_OP_N, CUBLAS_OP_T,
                    static_cast<int>(vv_row_elems), npno_u, naux_u, &one, d_B_vv.get(), static_cast<int>(vv_row_elems),
                    d_B_jv.get(), npno_u, &zero, p_kv_ji, static_cast<int>(vv_row_elems)));
            }

            const size_t total_ov_q = static_cast<size_t>(naux_u) * ov_row_elems;
            const size_t total_vv_q = static_cast<size_t>(naux_u) * vv_row_elems;

            // When q_resident == true, keep strong-pair Q-tensors directly on GPU via DlpnoQStateStore
            // (eliminating host Qma_ij_/Qab_ij_ allocations and large D2H copies!).
            if (is_strong && q_resident) {
                const int sidx = st.pair_to_strong_idx[ij];
                const auto& sp = st.strong_pairs[sidx];
                if (total_ov_q > 0) {
                    st.q_store.put_qma_from_device(sidx, d_B_ov.get(), stream_handle);
                }
                if (total_vv_q > 0) {
                    st.q_store.put_qab_from_device(sidx, d_B_vv.get(), stream_handle);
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

            if (ints_resident) {
                // Zero-copy GPU-resident PNO integrals: skip ALL K_mibj/J_ijmb/K_ivvv/nonproj D2H copies!
                if (!batch_chunk_d2h) {
                    if (is_strong && !q_resident) {
                        const int sidx = st.pair_to_strong_idx[ij];
                        h_i_Qk_ij.ensure(n_io, "CCSD h_i_Qk_ij");
                        h_i_Qa_ij.ensure(n_iv, "CCSD h_i_Qa_ij");
                        CHECK_CUDA(cudaMemcpyAsync(h_i_Qk_ij.get(), d_B_io.get(), n_io * sizeof(double), cudaMemcpyDeviceToHost, stream_handle));
                        CHECK_CUDA(cudaMemcpyAsync(h_i_Qa_ij.get(), d_B_iv.get(), n_iv * sizeof(double), cudaMemcpyDeviceToHost, stream_handle));
                        if (args.write_qia_pno) {
                            h_B_ov_out.ensure(total_ov_q, "CCSD h_B_ov_out");
                            CHECK_CUDA(cudaMemcpyAsync(h_B_ov_out.get(), d_B_ov.get(), total_ov_q * sizeof(double), cudaMemcpyDeviceToHost, stream_handle));
                        } else if (total_ov_q > 0) {
                            st.q_store.put_qma_from_device(sidx, d_B_ov.get(), stream_handle);
                        }
                        if (args.write_qab_pno) {
                            h_B_vv_out.ensure(total_vv_q, "CCSD h_B_vv_out");
                            CHECK_CUDA(cudaMemcpyAsync(h_B_vv_out.get(), d_B_vv.get(), total_vv_q * sizeof(double), cudaMemcpyDeviceToHost, stream_handle));
                        } else if (total_vv_q > 0) {
                            st.q_store.put_qab_from_device(sidx, d_B_vv.get(), stream_handle);
                        }
                        if (off_diag) {
                            h_i_Qk_ji.ensure(n_io, "CCSD h_i_Qk_ji");
                            h_i_Qa_ji.ensure(n_iv, "CCSD h_i_Qa_ji");
                            CHECK_CUDA(cudaMemcpyAsync(h_i_Qk_ji.get(), d_B_jo.get(), n_io * sizeof(double), cudaMemcpyDeviceToHost, stream_handle));
                            CHECK_CUDA(cudaMemcpyAsync(h_i_Qa_ji.get(), d_B_jv.get(), n_iv * sizeof(double), cudaMemcpyDeviceToHost, stream_handle));
                        }
                        CHECK_CUDA(cudaStreamSynchronize(stream_handle));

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
                        if (args.write_qia_pno) {
                            std::stringstream toc_entry;
                            toc_entry << "QIA (PNO) " << ij;
                            auto q_ov_mat = std::make_shared<Matrix>(toc_entry.str(), naux_u, static_cast<int>(ov_row_elems));
                            DlpnoGpuCcsdState::Impl::parallel_memcpy_doubles(q_ov_mat->pointer()[0], h_B_ov_out.get(), total_ov_q);
                            q_ov_mat->save(args.psio, PSIF_DLPNO_QIA_PNO, psi::Matrix::SubBlocks);
                        }
                        if (args.write_qab_pno) {
                            std::stringstream toc_entry;
                            toc_entry << "QAB (PNO) " << ij;
                            auto q_vv_mat = std::make_shared<Matrix>(toc_entry.str(), naux_u, static_cast<int>(vv_row_elems));
                            DlpnoGpuCcsdState::Impl::parallel_memcpy_doubles(q_vv_mat->pointer()[0], h_B_vv_out.get(), total_vv_q);
                            q_vv_mat->save(args.psio, PSIF_DLPNO_QAB_PNO, psi::Matrix::ThreeIndexLowerTriangle);
                        }
                    } else {
                        CHECK_CUDA(cudaStreamSynchronize(stream_handle));
                    }
                }
            } else if (batch_chunk_d2h) {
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
                        const int sidx = st.pair_to_strong_idx[ij];
                        h_i_Qk_ij.ensure(n_io, "CCSD h_i_Qk_ij");
                        h_i_Qa_ij.ensure(n_iv, "CCSD h_i_Qa_ij");
                        CHECK_CUDA(cudaMemcpyAsync(h_i_Qk_ij.get(), d_B_io.get(), n_io * sizeof(double), cudaMemcpyDeviceToHost, stream_handle));
                        CHECK_CUDA(cudaMemcpyAsync(h_i_Qa_ij.get(), d_B_iv.get(), n_iv * sizeof(double), cudaMemcpyDeviceToHost, stream_handle));
                        if (args.write_qia_pno) {
                            h_B_ov_out.ensure(total_ov_q, "CCSD h_B_ov_out");
                            CHECK_CUDA(cudaMemcpyAsync(h_B_ov_out.get(), d_B_ov.get(), total_ov_q * sizeof(double), cudaMemcpyDeviceToHost, stream_handle));
                        } else if (total_ov_q > 0) {
                            st.q_store.put_qma_from_device(sidx, d_B_ov.get(), stream_handle);
                        }
                        if (args.write_qab_pno) {
                            h_B_vv_out.ensure(total_vv_q, "CCSD h_B_vv_out");
                            CHECK_CUDA(cudaMemcpyAsync(h_B_vv_out.get(), d_B_vv.get(), total_vv_q * sizeof(double), cudaMemcpyDeviceToHost, stream_handle));
                        } else if (total_vv_q > 0) {
                            st.q_store.put_qab_from_device(sidx, d_B_vv.get(), stream_handle);
                        }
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

                        if (args.write_qia_pno) {
                            std::stringstream toc_entry;
                            toc_entry << "QIA (PNO) " << ij;
                            auto q_ov_mat = std::make_shared<Matrix>(toc_entry.str(), naux_u, static_cast<int>(ov_row_elems));
                            DlpnoGpuCcsdState::Impl::parallel_memcpy_doubles(q_ov_mat->pointer()[0], h_B_ov_out.get(), total_ov_q);
                            q_ov_mat->save(args.psio, PSIF_DLPNO_QIA_PNO, psi::Matrix::SubBlocks);
                        }
                        if (args.write_qab_pno) {
                            std::stringstream toc_entry;
                            toc_entry << "QAB (PNO) " << ij;
                            auto q_vv_mat = std::make_shared<Matrix>(toc_entry.str(), naux_u, static_cast<int>(vv_row_elems));
                            DlpnoGpuCcsdState::Impl::parallel_memcpy_doubles(q_vv_mat->pointer()[0], h_B_vv_out.get(), total_vv_q);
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

    st.q_store.flush_writes();

    // Defensive fallback safety: if any pair had a non-SPD metric block and q_resident / DlpnoQStateStore /
    // ints_resident skipped host writes, materialize all GPU-completed tensors cleanly before handing off fallback pairs.
    if (!fallback_pairs.empty()) {
        if (ints_resident) {
            state->materialize_device_integrals_to_host(
                args.ij_to_i_j, args.ij_to_ji, args.i_j_to_ij, args.i_j_to_ij_strong,
                args.lmopair_to_lmos, args.n_pno,
                args.K_mibj, args.J_ijmb, args.L_mibj, args.K_ivvv,
                args.J_ikac_non_proj, args.K_iakc_non_proj);
        }
        std::vector<char> is_fb(n_lmo_pairs, 0);
        for (int fb : fallback_pairs) is_fb[fb] = 1;
        for (size_t sidx = 0; sidx < st.strong_pairs.size(); ++sidx) {
            const auto& sp = st.strong_pairs[sidx];
            if (is_fb[sp.ij] || sp.naux == 0 || sp.nlmo == 0 || sp.npno == 0) continue;
            const size_t n_io = static_cast<size_t>(sp.naux) * sp.nlmo;
            const size_t n_iv = static_cast<size_t>(sp.naux) * sp.npno;
            const size_t ov_row = static_cast<size_t>(sp.nlmo) * sp.npno;
            const size_t vv_row = static_cast<size_t>(sp.npno) * sp.npno;
            const size_t tot_ov = static_cast<size_t>(sp.naux) * ov_row;
            const size_t tot_vv = static_cast<size_t>(sp.naux) * vv_row;
            if (q_resident) {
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
            }
            const bool need_qma = (!args.write_qia_pno && st.q_store.has_qma());
            const bool need_qab = (!args.write_qab_pno && st.q_store.has_qab());
            if (need_qma || need_qab) {
                std::vector<double> h_ov(need_qma ? tot_ov : 0);
                std::vector<double> h_vv(need_qab ? tot_vv : 0);
                st.q_store.read_pair_to_host(static_cast<int>(sidx),
                                             need_qma ? h_ov.data() : nullptr,
                                             need_qab ? h_vv.data() : nullptr);
                if (need_qma) {
                    args.Qma_ij[sp.ij].resize(sp.naux);
#pragma omp parallel for schedule(static)
                    for (int q = 0; q < sp.naux; ++q) {
                        args.Qma_ij[sp.ij][q] = std::make_shared<Matrix>(sp.nlmo, sp.npno);
                        std::memcpy(args.Qma_ij[sp.ij][q]->pointer()[0], h_ov.data() + static_cast<size_t>(q) * ov_row,
                                    ov_row * sizeof(double));
                    }
                }
                if (need_qab) {
                    args.Qab_ij[sp.ij].resize(sp.naux);
#pragma omp parallel for schedule(static)
                    for (int q = 0; q < sp.naux; ++q) {
                        args.Qab_ij[sp.ij][q] = std::make_shared<Matrix>(sp.npno, sp.npno);
                        std::memcpy(args.Qab_ij[sp.ij][q]->pointer()[0], h_vv.data() + static_cast<size_t>(q) * vv_row,
                                    vv_row * sizeof(double));
                    }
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

    const char* q_state_label = out_state ? out_state->q_tier_label() : "host-fallback";
    const char* df_label = df_ab_on_gpu ? "GPU-resident"
                         : (df_oq_on_gpu ? "oq=GPU/ab=host" : "host-streamed");
    outfile->Printf(
        "\n    cuEST CCSD PNO Integrals summary: upload=%.3fs, chol+small=%.3fs, q_ov+K=%.3fs, q_vv+J=%.3fs, nonproj=%.3fs, contract+d2h=%.3fs\n"
        "      unique_pairs=%d, chol_chunks=%zu, df=%s, q_state=%s (%.1f MiB), ints=%s (%.1f MiB), fallback_pairs=%zu, potrf_fallbacks=%zu\n",
        t_upload_s, t_chol_s, t_ov_s, t_vv_s, t_nonproj_s, t_contract_d2h_s,
        n_upairs, n_chunks, df_label,
        q_state_label,
        static_cast<double>(q_lccsd_total_bytes) / (1024.0 * 1024.0),
        ints_resident ? "GPU-resident" : "host",
        static_cast<double>(ints_total_bytes) / (1024.0 * 1024.0),
        fallback_pairs.size(), fallback_pairs.size());
    if (out_state && out_state->impl_->q_store.tier() == QStateTier::NvmeSpill &&
        !out_state->impl_->q_store.spill_path().empty()) {
        outfile->Printf("      q_state_nvme_spill: %s (%.2f GiB)\n",
                        out_state->impl_->q_store.spill_path().c_str(),
                        static_cast<double>(out_state->impl_->q_store.spill_bytes()) / (1024.0 * 1024.0 * 1024.0));
    }
    outfile->Printf("\n");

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
