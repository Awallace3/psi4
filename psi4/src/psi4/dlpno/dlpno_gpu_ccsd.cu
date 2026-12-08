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
#include <cstdlib>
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

template <typename T>
class CcsdHostSlab {
    T* ptr_ = nullptr;
    size_t cap_ = 0;

   public:
    CcsdHostSlab() = default;
    ~CcsdHostSlab() noexcept { reset(); }

    void reset() noexcept {
        if (ptr_) {
            delete[] ptr_;
            ptr_ = nullptr;
            cap_ = 0;
        }
    }

    void ensure(size_t count, const char* label = "DLPNO CCSD host slab") {
        if (count <= cap_) return;
        reset();
        if (count == 0) return;
        try {
            ptr_ = new T[count];
        } catch (const std::bad_alloc&) {
            std::ostringstream msg;
            msg << label << ": host allocation of " << (count * sizeof(T)) << " B failed.";
            throw PSIEXCEPTION(msg.str());
        }
        cap_ = count;
    }

    CcsdHostSlab(const CcsdHostSlab&) = delete;
    CcsdHostSlab& operator=(const CcsdHostSlab&) = delete;

    T* get() const { return ptr_; }
    size_t capacity() const { return cap_; }
    size_t bytes() const { return cap_ * sizeof(T); }
};

inline void ccsd_parallel_memcpy(double* dst, const double* src, size_t n_doubles) {
    if (n_doubles == 0) return;
#ifdef _OPENMP
    if (n_doubles >= 262144ULL) {  // >= 2 MiB
        constexpr size_t CHUNK = 65536ULL;  // 512 KiB chunks
        const size_t n_chunks = (n_doubles + CHUNK - 1) / CHUNK;
#pragma omp parallel for schedule(static)
        for (size_t c = 0; c < n_chunks; ++c) {
            const size_t off = c * CHUNK;
            const size_t len = std::min(CHUNK, n_doubles - off);
            std::memcpy(dst + off, src + off, len * sizeof(double));
        }
        return;
    }
#endif
    std::memcpy(dst, src, n_doubles * sizeof(double));
}

__device__ __host__ inline size_t ccsd_tri_size(int n) noexcept {
    return (static_cast<size_t>(n) * static_cast<size_t>(n + 1)) / 2;
}

__device__ __host__ inline size_t ccsd_tri_row_off(int r, int n) noexcept {
    return (static_cast<size_t>(r) * static_cast<size_t>(2 * n - r + 1)) / 2;
}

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

// Initialize B identity matrices [B, A, A] (col-major) for batched triangular inversion L * L_inv = I.
__global__ void ccsd_init_identity_batched_kernel(int B, int A, double* __restrict__ d_out) {
    const int b = blockIdx.x;
    if (b >= B) return;
    const size_t base = static_cast<size_t>(b) * static_cast<size_t>(A) * static_cast<size_t>(A);
    const int n2 = A * A;
    for (int t = threadIdx.x; t < n2; t += blockDim.x) {
        const int r = t % A;
        const int c = t / A;
        d_out[base + t] = (r == c) ? 1.0 : 0.0;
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

// Per-RI-atom compact q_ov gather: row-major [qn, n_m, n_v] for qn auxiliary functions all on one RI atom.
// Reads m_loc and v_loc ONCE and caches qia offsets in shared memory across all qn functions (coalesced along v_i).
// Grid: dim3(n_m, (n_v + 127) / 128, 1), Block: 128.
__global__ void ccsd_gather_qov_atom_kernel(
    int qn,
    int n_m,
    int n_v,
    int npao_q,
    const int* __restrict__ d_ribfs_q,
    const int* __restrict__ d_m_loc,
    const int* __restrict__ d_v_loc,
    const size_t* __restrict__ d_qia_off,
    const double* __restrict__ d_qia_data,
    double* __restrict__ d_out) {
    __shared__ size_t s_qoff[128];
    const int m_i = blockIdx.x;
    const int v_i = blockIdx.y * blockDim.x + threadIdx.x;
    const bool active = (m_i < n_m && v_i < n_v);

    size_t mv_off = 0, dst_off = 0;
    if (active) {
        mv_off = static_cast<size_t>(d_m_loc[m_i]) * static_cast<size_t>(npao_q) + d_v_loc[v_i];
        dst_off = static_cast<size_t>(m_i) * static_cast<size_t>(n_v) + v_i;
    }
    const size_t q_stride = static_cast<size_t>(n_m) * static_cast<size_t>(n_v);

    for (int qb = 0; qb < qn; qb += 128) {
        const int qlen = (qn - qb < 128) ? (qn - qb) : 128;
        if (threadIdx.x < qlen) {
            s_qoff[threadIdx.x] = d_qia_off[d_ribfs_q[qb + threadIdx.x]];
        }
        __syncthreads();
        if (active) {
            for (int qi = 0; qi < qlen; ++qi) {
                d_out[static_cast<size_t>(qb + qi) * q_stride + dst_off] = d_qia_data[s_qoff[qi] + mv_off];
            }
        }
        __syncthreads();
    }
}

// Per-RI-atom compact q_ab gather: row-major [qn, n_v, n_u] for qn auxiliary functions all on one RI atom.
// Looks up uv_idx ONCE and caches qab offsets in shared memory across all qn functions (coalesced along u_i).
// Grid: dim3(n_v, (n_u + 127) / 128, 1), Block: 128.
__global__ void ccsd_gather_qab_atom_kernel(
    int qn,
    int n_v,
    int n_u,
    int npao_q,
    const int* __restrict__ d_ribfs_q,
    const int* __restrict__ d_v_loc,
    const int* __restrict__ d_u_loc,
    const int* __restrict__ d_uv_map_c,
    const size_t* __restrict__ d_qab_off,
    const double* __restrict__ d_qab_data,
    double* __restrict__ d_out) {
    __shared__ size_t s_qoff[128];
    const int v_i = blockIdx.x;
    const int u_i = blockIdx.y * blockDim.x + threadIdx.x;
    const bool active = (v_i < n_v && u_i < n_u);

    int uv_idx = -1;
    size_t vu_off = 0;
    if (active) {
        const int v_loc = d_v_loc[v_i];
        const int u_loc = d_u_loc[u_i];
        uv_idx = d_uv_map_c[static_cast<size_t>(v_loc) * static_cast<size_t>(npao_q) + u_loc];
        vu_off = static_cast<size_t>(v_i) * static_cast<size_t>(n_u) + u_i;
    }
    const size_t q_stride = static_cast<size_t>(n_v) * static_cast<size_t>(n_u);

    for (int qb = 0; qb < qn; qb += 128) {
        const int qlen = (qn - qb < 128) ? (qn - qb) : 128;
        if (threadIdx.x < qlen) {
            s_qoff[threadIdx.x] = d_qab_off[d_ribfs_q[qb + threadIdx.x]];
        }
        __syncthreads();
        if (active) {
            if (uv_idx < 0) {
                for (int qi = 0; qi < qlen; ++qi) {
                    d_out[static_cast<size_t>(qb + qi) * q_stride + vu_off] = 0.0;
                }
            } else {
                for (int qi = 0; qi < qlen; ++qi) {
                    d_out[static_cast<size_t>(qb + qi) * q_stride + vu_off] = d_qab_data[s_qoff[qi] + uv_idx];
                }
            }
        }
        __syncthreads();
    }
}

// Gather selected rows d_row_idx[0..n_rows-1] from row-major [*, ncols] -> [n_rows, ncols].
// Grid: n_rows, Block: 128.
__global__ void ccsd_gather_rows_kernel(
    int n_rows,
    int ncols,
    const int* __restrict__ d_row_idx,
    const double* __restrict__ d_src,
    double* __restrict__ d_dst) {
    const int r = blockIdx.x;
    if (r >= n_rows) return;
    const double* src = d_src + static_cast<size_t>(d_row_idx[r]) * static_cast<size_t>(ncols);
    double* dst = d_dst + static_cast<size_t>(r) * static_cast<size_t>(ncols);
    for (int c = threadIdx.x; c < ncols; c += blockDim.x) {
        dst[c] = src[c];
    }
}

// Pack two [nrows, ncols] row-major matrices side-by-side into [nrows, 2 * ncols].
// Grid: nrows, Block: 128.
__global__ void ccsd_pack_two_cols_kernel(
    int nrows,
    int ncols,
    const double* __restrict__ d_A,
    const double* __restrict__ d_B,
    double* __restrict__ d_AB) {
    const int r = blockIdx.x;
    if (r >= nrows) return;
    const double* a_row = d_A + static_cast<size_t>(r) * static_cast<size_t>(ncols);
    const double* b_row = d_B + static_cast<size_t>(r) * static_cast<size_t>(ncols);
    double* ab_row = d_AB + static_cast<size_t>(r) * static_cast<size_t>(2 * ncols);
    for (int c = threadIdx.x; c < ncols; c += blockDim.x) {
        ab_row[c] = a_row[c];
        ab_row[ncols + c] = b_row[c];
    }
}

// Scatter [qn, n_m, npno_u] into [qn, nlmo_u, npno_u] at m_ij = d_m_lmo_idx[m_i].
// Grid: dim3(qn, n_m, 1), Block: 64.
__global__ void ccsd_scatter_bov_atom_kernel(
    int qn,
    int n_m,
    int nlmo_u,
    int npno_u,
    const int* __restrict__ d_m_lmo_idx,
    const double* __restrict__ d_src,
    double* __restrict__ d_dst) {
    const int qi = blockIdx.x;
    const int m_i = blockIdx.y;
    if (qi >= qn || m_i >= n_m) return;
    const int m_ij = d_m_lmo_idx[m_i];
    const double* src = d_src + (static_cast<size_t>(qi) * n_m + m_i) * static_cast<size_t>(npno_u);
    double* dst = d_dst + (static_cast<size_t>(qi) * nlmo_u + m_ij) * static_cast<size_t>(npno_u);
    for (int a = threadIdx.x; a < npno_u; a += blockDim.x) {
        dst[a] = src[a];
    }
}

// Scatter-add fused [n_m, n_v, (off_diag?2:1)*npno_u] into K_oviv [nlmo_u, npao_ext, npno_u] (and K_ovjv).
// Grid: dim3(n_m, n_v, 1), Block: 64.
__global__ void ccsd_scatter_add_kov_kernel(
    int n_m,
    int n_v,
    int npno_u,
    int npao_ext,
    int off_diag,
    const int* __restrict__ d_m_lmo_idx,
    const int* __restrict__ d_v_ext_idx,
    const double* __restrict__ d_src,
    double* __restrict__ d_K_oviv,
    double* __restrict__ d_K_ovjv) {
    const int m_i = blockIdx.x;
    const int v_i = blockIdx.y;
    if (m_i >= n_m || v_i >= n_v) return;
    const int m_ij = d_m_lmo_idx[m_i];
    const int v_ext = d_v_ext_idx[v_i];
    const size_t dst_row = (static_cast<size_t>(m_ij) * static_cast<size_t>(npao_ext) + v_ext) * static_cast<size_t>(npno_u);
    const size_t stride_src = static_cast<size_t>(off_diag ? 2 : 1) * static_cast<size_t>(npno_u);
    const double* src = d_src + (static_cast<size_t>(m_i) * static_cast<size_t>(n_v) + v_i) * stride_src;
    for (int a = threadIdx.x; a < npno_u; a += blockDim.x) {
        d_K_oviv[dst_row + a] += src[a];
        if (off_diag) {
            d_K_ovjv[dst_row + a] += src[npno_u + a];
        }
    }
}

// Scatter-add fused [(off_diag?2:1)*nlmo_u, n_v, npno_u] into K_iovv/K_jovv [nlmo_u, npao_ext, npno_u].
// Grid: dim3((off_diag?2:1)*nlmo_u, n_v, 1), Block: 64.
__global__ void ccsd_scatter_add_kiovv_kernel(
    int nlmo_u,
    int n_v,
    int npno_u,
    int npao_ext,
    int off_diag,
    const int* __restrict__ d_v_ext_idx,
    const double* __restrict__ d_src,
    double* __restrict__ d_K_iovv,
    double* __restrict__ d_K_jovv) {
    const int m_comb = blockIdx.x;
    const int v_i = blockIdx.y;
    const int m_tot = (off_diag ? 2 : 1) * nlmo_u;
    if (m_comb >= m_tot || v_i >= n_v) return;
    const int v_ext = d_v_ext_idx[v_i];
    const double* src = d_src + (static_cast<size_t>(m_comb) * static_cast<size_t>(n_v) + v_i) * static_cast<size_t>(npno_u);
    const int m = (m_comb < nlmo_u) ? m_comb : (m_comb - nlmo_u);
    double* dst_base = (m_comb < nlmo_u) ? d_K_iovv : d_K_jovv;
    double* dst = dst_base + (static_cast<size_t>(m) * static_cast<size_t>(npao_ext) + v_ext) * static_cast<size_t>(npno_u);
    for (int a = threadIdx.x; a < npno_u; a += blockDim.x) {
        dst[a] += src[a];
    }
}

// Pack upper triangle (a <= b) of symmetric [naux_u, npno_u, npno_u] into [naux_u, npno_u*(npno_u+1)/2].
// Grid: dim3(naux_u, npno_u, 1), Block: 64.
__global__ void ccsd_pack_sym_tri_kernel(
    int naux_u,
    int npno_u,
    const double* __restrict__ d_full,
    double* __restrict__ d_tri) {
    const int q = blockIdx.x;
    const int a = blockIdx.y;
    if (q >= naux_u || a >= npno_u) return;
    const size_t tri_elems = ccsd_tri_size(npno_u);
    const size_t tri_row_off = ccsd_tri_row_off(a, npno_u);
    const double* src_row = d_full + (static_cast<size_t>(q) * npno_u + a) * static_cast<size_t>(npno_u);
    double* dst_row = d_tri + static_cast<size_t>(q) * tri_elems + tri_row_off;
    const int len = npno_u - a;
    for (int d = threadIdx.x; d < len; d += blockDim.x) {
        dst_row[d] = src_row[a + d];
    }
}

// Unpack upper triangle [naux_u, npno_u*(npno_u+1)/2] symmetrically into [naux_u, npno_u, npno_u].
// Grid: dim3(naux_u, npno_u, 1), Block: 64.
__global__ void ccsd_unpack_sym_tri_kernel(
    int naux_u,
    int npno_u,
    const double* __restrict__ d_tri,
    double* __restrict__ d_full) {
    const int q = blockIdx.x;
    const int a = blockIdx.y;
    if (q >= naux_u || a >= npno_u) return;
    const size_t tri_elems = ccsd_tri_size(npno_u);
    const size_t tri_row_off = ccsd_tri_row_off(a, npno_u);
    const double* src_row = d_tri + static_cast<size_t>(q) * tri_elems + tri_row_off;
    double* dst_mat = d_full + static_cast<size_t>(q) * static_cast<size_t>(npno_u) * static_cast<size_t>(npno_u);
    const int len = npno_u - a;
    for (int d = threadIdx.x; d < len; d += blockDim.x) {
        const int b = a + d;
        const double val = src_row[d];
        dst_mat[static_cast<size_t>(a) * npno_u + b] = val;
        if (b != a) {
            dst_mat[static_cast<size_t>(b) * npno_u + a] = val;
        }
    }
}

// Fused symmetric upper-triangle unpack [nq, npno*(npno+1)/2] -> row-outer [npno, nq, npno].
// Eliminates temporary unpacked Q_ab scratch in K+A terms while halving HBM reads!
// Grid: dim3(nq, npno, 1), Block: 64.
__global__ void ccsd_unpack_sym_tri_to_row_outer_kernel(
    int nq,
    int npno,
    const double* __restrict__ d_tri,
    double* __restrict__ d_row_outer) {
    const int q = blockIdx.x;
    const int a = blockIdx.y;
    if (q >= nq || a >= npno) return;
    const size_t tri_elems = ccsd_tri_size(npno);
    const double* src_row = d_tri + static_cast<size_t>(q) * tri_elems + ccsd_tri_row_off(a, npno);
    double* dst_a = d_row_outer + (static_cast<size_t>(a) * static_cast<size_t>(nq) + q) * static_cast<size_t>(npno);
    const int len = npno - a;
    for (int d = threadIdx.x; d < len; d += blockDim.x) {
        const int b = a + d;
        const double val = src_row[d];
        dst_a[b] = val;
        if (b != a) {
            d_row_outer[(static_cast<size_t>(b) * static_cast<size_t>(nq) + q) * static_cast<size_t>(npno) + a] = val;
        }
    }
}

// Coalesced, atomic-free symmetric packed matrix-vector accumulate for t1_ints:
//   d_qa_ij[q, a] += sum_b Qab_sym(q, a, b) * d_ti[b]
//   (and simultaneously d_qa_ji[q, a] += sum_b Qab_sym(q, a, b) * d_tj[b] when off_diag != 0)
// Grid: dim3(nq, (npno + 31) / 32, 1), Block: dim3(32, 4, 1).
__global__ void ccsd_qab_tri_symv_kernel(
    int nq,
    int npno,
    int off_diag,
    const double* __restrict__ d_qab_tri,
    const double* __restrict__ d_ti,
    const double* __restrict__ d_tj,
    double* __restrict__ d_qa_ij,
    double* __restrict__ d_qa_ji) {
    const int q = blockIdx.x;
    const int a0 = blockIdx.y * 32;
    if (q >= nq || a0 >= npno) return;

    const int tx = threadIdx.x;  // 0..31
    const int ty = threadIdx.y;  // 0..3
    const int a_end = (a0 + 32 < npno) ? (a0 + 32) : npno;
    const int a_len = a_end - a0;
    const size_t vv_tri = ccsd_tri_size(npno);
    const double* q_tri = d_qab_tri + static_cast<size_t>(q) * vv_tri;

    __shared__ double s_acc_i[4][32];
    __shared__ double s_acc_j[4][32];

    // Part 1: strictly lower triangle (b < a) — unit-stride coalesced across a = a0 + tx!
    const int a_col = a0 + tx;
    double acc_i = 0.0;
    double acc_j = 0.0;
    for (int b = ty; b < a_end; b += 4) {
        if (tx < a_len && b < a_col) {
            const double val = q_tri[ccsd_tri_row_off(b, npno) + static_cast<size_t>(a_col - b)];
            acc_i = fma(val, d_ti[b], acc_i);
            if (off_diag) {
                acc_j = fma(val, d_tj[b], acc_j);
            }
        }
    }
    s_acc_i[ty][tx] = acc_i;
    if (off_diag) s_acc_j[ty][tx] = acc_j;
    __syncthreads();

    // Part 2: diagonal + upper triangle (b >= a) — unit-stride coalesced across b = a + tx + 32*k!
    for (int a = a0 + ty; a < a_end; a += 4) {
        const double* row_a = q_tri + ccsd_tri_row_off(a, npno);
        double sum_i = 0.0;
        double sum_j = 0.0;
        const int len = npno - a;
        for (int d = tx; d < len; d += 32) {
            const double val = row_a[d];
            const int b = a + d;
            sum_i = fma(val, d_ti[b], sum_i);
            if (off_diag) {
                sum_j = fma(val, d_tj[b], sum_j);
            }
        }
        for (int offset = 16; offset > 0; offset >>= 1) {
            sum_i += __shfl_down_sync(0xffffffffu, sum_i, offset);
            if (off_diag) sum_j += __shfl_down_sync(0xffffffffu, sum_j, offset);
        }
        if (tx == 0) {
            const int a_loc = a - a0;
            const double tot_i =
                s_acc_i[0][a_loc] + s_acc_i[1][a_loc] + s_acc_i[2][a_loc] + s_acc_i[3][a_loc] + sum_i;
            d_qa_ij[static_cast<size_t>(q) * static_cast<size_t>(npno) + a] += tot_i;
            if (off_diag) {
                const double tot_j =
                    s_acc_j[0][a_loc] + s_acc_j[1][a_loc] + s_acc_j[2][a_loc] + s_acc_j[3][a_loc] + sum_j;
                d_qa_ji[static_cast<size_t>(q) * static_cast<size_t>(npno) + a] += tot_j;
            }
        }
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
        bool q_on_gpu = false;

        // Flat offsets (in doubles) into GPU-resident strong-pair Q arrays (valid when q_on_gpu == true)
        // Note: d_Qab stores packed symmetric upper triangles [naux, npno*(npno+1)/2].
        size_t qma_off = 0;
        size_t qab_off = 0;
        size_t qk_ij_off = 0;
        size_t qk_ji_off = 0;
        size_t qa_ij_off = 0;
        size_t qa_ji_off = 0;

        // Flat offsets (in doubles) into host-overflow strong-pair Q slabs (valid when q_on_gpu == false)
        // Note: h_Qab_slab stores packed symmetric upper triangles when host_q_packed == true.
        size_t host_qma_off = 0;
        size_t host_qab_off = 0;
        size_t host_qk_ij_off = 0;
        size_t host_qk_ji_off = 0;
        size_t host_qa_ij_off = 0;
        size_t host_qa_ji_off = 0;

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
    bool q_resident = false;      // true iff ALL strong pairs are GPU-resident (Tier 1)
    bool q_any_gpu = false;       // true iff >= 1 strong pair is GPU-resident (Tier 1 or Hybrid)
    bool host_q_packed = false;   // true iff host-overflow pairs live in h_Qma_slab / h_Qab_slab (packed)
    size_t n_gpu_q_pairs = 0;
    size_t n_host_q_pairs = 0;
    size_t lccsd_scratch_budget = 64ULL << 20;
    size_t gpu_single_scratch_doubles = 1ULL << 20;
    size_t host_stream_scratch_doubles = 1ULL << 20;

    std::vector<StrongPairMeta> strong_pairs;
    std::vector<int> pair_to_strong_idx;  // size n_lmo_pairs, maps unique strong ij -> index in strong_pairs

    // Total element counts (GPU-resident Q; tot_qab is packed upper-triangular doubles)
    size_t tot_qma = 0;
    size_t tot_qab = 0;
    size_t tot_qk = 0;
    size_t tot_qa = 0;

    // Total element counts (host-overflow Q; tot_qab_host is packed upper-triangular when host_q_packed)
    size_t tot_qma_host = 0;
    size_t tot_qab_host = 0;
    size_t tot_qk_host = 0;
    size_t tot_qa_host = 0;

    // Per-iteration strong-pair output/input element counts
    size_t tot_tn = 0;
    size_t tot_t2 = 0;
    size_t tot_fkc = 0;
    size_t tot_fab = 0;
    size_t tot_fai = 0;
    size_t tot_beta = 0;
    size_t tot_ka = 0;
    size_t tot_epno = 0;

    // Persistent GPU-resident strong-pair Q-tensors (allocated when q_any_gpu == true)
    CcsdGpuBuf<double> d_Qma;
    CcsdGpuBuf<double> d_Qab;  // packed symmetric upper triangles [naux, npno*(npno+1)/2]
    CcsdGpuBuf<double> d_i_Qk;
    CcsdGpuBuf<double> d_i_Qa;
    CcsdGpuBuf<double> d_i_Qk_t1;
    CcsdGpuBuf<double> d_i_Qa_t1;

    // Persistent flat packed host slabs for host-overflow pairs (allocated when host_q_packed == true)
    CcsdHostSlab<double> h_Qma_slab;
    CcsdHostSlab<double> h_Qab_slab;  // packed symmetric upper triangles [naux, npno*(npno+1)/2]
    CcsdHostSlab<double> h_i_Qk_slab;
    CcsdHostSlab<double> h_i_Qa_slab;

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

    // Optional non-canonical bare Fock blocks (Brueckner orbitals)
    bool has_bare_fock = false;
    CcsdGpuBuf<double> d_Fkc_bare;
    CcsdGpuBuf<double> d_Fai_bare;

    // Reusable pinned host buffers for single-transfer H2D / D2H per stage
    CcsdPinnedBuf<double> h_tn_all;
    CcsdPinnedBuf<double> h_t2_all;
    CcsdPinnedBuf<double> h_fkc_all;
    CcsdPinnedBuf<double> h_fab_all;
    CcsdPinnedBuf<double> h_fai_all;
    CcsdPinnedBuf<double> h_beta_all;
    CcsdPinnedBuf<double> h_ka_all;

    // Reusable LCCSD scratch GPU buffers (tiled under lccsd_scratch_budget)
    CcsdGpuBuf<double> d_Z, d_Zp, d_W, d_Wp, d_Gamma, d_Qab_u;
    CcsdGpuBuf<double> d_X, d_Y, d_M;

    // Multi-stream Q-term execution pool + CUDA Graph caches (for GPU-resident pairs)
    CcsdQStreams q_streams;
    std::vector<int> q_pair_order;     // GPU-resident strong pairs (LPT sorted)
    std::vector<int> host_pair_order;  // Host-overflow strong pairs (LPT sorted)
    CcsdGpuBuf<double> d_q_pool;
    size_t q_slot_doubles = 0;
    size_t q_stream_scratch_doubles = 0;
    size_t q_off_z = 0, q_off_zp = 0, q_off_w = 0, q_off_wp = 0, q_off_qab = 0;
    size_t q_off_xy_y = 0, q_off_m = 0;
    CcsdGraphCache g_t1_ints, g_t1_fock, g_beta, g_ka;

    // Double-buffered async pinned streaming resources for host-overflow pairs (n_host_q_pairs > 0)
    cudaStream_t stream_h2d = nullptr;
    cudaEvent_t ev_h2d_done[2] = {nullptr, nullptr};
    cudaEvent_t ev_comp_done[2] = {nullptr, nullptr};
    CcsdGpuBuf<double> d_qma_s2[2], d_qab_s2[2], d_qk_s2[2], d_qk_ji_s2[2], d_qa_s2[2], d_qa_ji_s2[2];
    CcsdGpuBuf<double> d_qk_t1_s2[2], d_qk_t1_ji_s2[2], d_qa_t1_s2[2], d_qa_t1_ji_s2[2];
    CcsdPinnedBuf<double> h_qma_s2[2], h_qab_s2[2];
    CcsdPinnedBuf<double> h_qk_s2[2], h_qk_ji_s2[2], h_qa_s2[2], h_qa_ji_s2[2];
    std::vector<double> h_qk_t1_dev, h_qa_t1_dev;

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

    void ensure_h2d_stream() {
        if (!stream_h2d) {
            CHECK_CUDA(cudaStreamCreateWithFlags(&stream_h2d, cudaStreamNonBlocking));
        }
        for (int b = 0; b < 2; ++b) {
            if (!ev_h2d_done[b]) CHECK_CUDA(cudaEventCreateWithFlags(&ev_h2d_done[b], cudaEventDisableTiming));
            if (!ev_comp_done[b]) CHECK_CUDA(cudaEventCreateWithFlags(&ev_comp_done[b], cudaEventDisableTiming));
        }
    }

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
        if (q_any_gpu) {
            if (tot_qk > 0) d_i_Qk_t1.ensure(tot_qk, "CCSD state i_Qk_t1");
            if (tot_qa > 0) d_i_Qa_t1.ensure(tot_qa, "CCSD state i_Qa_t1");
        }

        // Partition strong pairs into LPT-sorted GPU-resident and host-overflow lists.
        q_pair_order.clear();
        host_pair_order.clear();
        q_pair_order.reserve(n_gpu_q_pairs);
        host_pair_order.reserve(n_host_q_pairs);
        for (size_t s = 0; s < strong_pairs.size(); ++s) {
            if (strong_pairs[s].q_on_gpu) {
                q_pair_order.push_back(static_cast<int>(s));
            } else {
                host_pair_order.push_back(static_cast<int>(s));
            }
        }
        auto lpt_cmp = [&](int a, int b) {
            const auto& sa = strong_pairs[a];
            const auto& sb = strong_pairs[b];
            const uint64_t wa = static_cast<uint64_t>(sa.naux) * static_cast<uint64_t>(sa.npno) *
                                static_cast<uint64_t>(sa.npno + sa.nlmo);
            const uint64_t wb = static_cast<uint64_t>(sb.naux) * static_cast<uint64_t>(sb.npno) *
                                static_cast<uint64_t>(sb.npno + sb.nlmo);
            return wa > wb;
        };
        std::sort(q_pair_order.begin(), q_pair_order.end(), lpt_cmp);
        std::sort(host_pair_order.begin(), host_pair_order.end(), lpt_cmp);

        const size_t gpu_pool_budget =
            (q_any_gpu && n_host_q_pairs > 0) ? (lccsd_scratch_budget / 2) : (q_any_gpu ? lccsd_scratch_budget : 0);
        const size_t host_stream_budget =
            (n_host_q_pairs > 0) ? (lccsd_scratch_budget - gpu_pool_budget) : 0;

        // Pre-size per-stream aliased Q-term pool for GPU-resident pairs when budget permits.
        bool use_q_streams = false;
        if (q_any_gpu && q_pair_order.size() >= 4 && gpu_pool_budget >= (64ULL << 20)) {
            int k_cand = (gpu_pool_budget >= (256ULL << 20) && q_pair_order.size() >= 8) ? 8 : 4;
            const size_t ws_each = (gpu_pool_budget >= (256ULL << 20)) ? (4ULL << 20) : (2ULL << 20);
            while (k_cand >= 4) {
                const size_t ws_tot = static_cast<size_t>(k_cand) * ws_each;
                if (gpu_pool_budget > ws_tot + (16ULL << 20)) {
                    const size_t avail_pool = gpu_pool_budget - ws_tot;
                    const size_t per_s_doubles = std::max<size_t>(256ULL << 10, (avail_pool / k_cand) / sizeof(double));
                    size_t mg = 0, mz = 0, mw = 0, mqab = 0, mxy = 0, mm = 0;
                    for (int sidx : q_pair_order) {
                        const auto& sp = strong_pairs[sidx];
                        if (sp.naux == 0 || sp.npno == 0) continue;
                        const size_t ov_row = static_cast<size_t>(sp.nlmo) * sp.npno;
                        const size_t vv_row = static_cast<size_t>(sp.npno) * sp.npno;
                        const size_t oo_row = static_cast<size_t>(sp.nlmo) * sp.nlmo;
                        if (sp.nlmo > 0) {
                            // Includes vv_row tile scratch for on-the-fly symmetric Q_ab unpack in t1_fock!
                            const size_t pq_f = 2 * oo_row + 2 * ov_row + vv_row + 1;
                            const size_t nq_f = std::max<size_t>(1, std::min<size_t>(sp.naux, per_s_doubles / std::max<size_t>(1, pq_f)));
                            mg = std::max(mg, nq_f);
                            mz = std::max(mz, nq_f * oo_row);
                            mw = std::max(mw, nq_f * ov_row);
                            mqab = std::max(mqab, nq_f * vv_row);
                            const size_t pq_b = 2 * ov_row;
                            const size_t nq_b = std::max<size_t>(1, std::min<size_t>(sp.naux, per_s_doubles / std::max<size_t>(1, pq_b)));
                            mxy = std::max(mxy, nq_b * ov_row);
                        }
                        // K+A unpacks packed d_Qab directly into d_X via fused kernel -> zero extra scratch!
                        const size_t pq_k = 2 * vv_row + ov_row;
                        const size_t nq_k = std::max<size_t>(1, std::min<size_t>(sp.naux, per_s_doubles / std::max<size_t>(1, pq_k)));
                        mxy = std::max(mxy, nq_k * vv_row);
                        if (sp.nlmo > 0) mm = std::max(mm, nq_k * ov_row);
                    }
                    const size_t ag = ccsd_align16(std::max<size_t>(1, mg));
                    const size_t az = ccsd_align16(std::max<size_t>(1, mz));
                    const size_t aw = ccsd_align16(std::max<size_t>(1, mw));
                    const size_t aqab = ccsd_align16(std::max<size_t>(1, mqab));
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
                        q_off_qab = ag + 2 * az + 2 * aw;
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

        // Pre-size single-stream compute scratch (used when !use_q_streams for GPU pairs, AND/OR for host-overflow pairs)
        // plus double-buffered async H2D staging slots when n_host_q_pairs > 0.
        gpu_single_scratch_doubles = std::max<size_t>(1ULL << 20, gpu_pool_budget / sizeof(double));
        host_stream_scratch_doubles = std::max<size_t>(1ULL << 20, host_stream_budget / sizeof(double));
        size_t max_gam = 0, max_z = 0, max_w = 0, max_qab_u = 0, max_xy = 0, max_m = 0;
        size_t max_qma_s = 0, max_qab_s = 0, max_qk_s = 0, max_qa_s = 0;
        bool any_host_off_diag = false;

        if (q_any_gpu && !use_q_streams) {
            for (int sidx : q_pair_order) {
                const auto& sp = strong_pairs[sidx];
                if (sp.naux == 0 || sp.npno == 0) continue;
                const size_t ov_row = static_cast<size_t>(sp.nlmo) * sp.npno;
                const size_t vv_row = static_cast<size_t>(sp.npno) * sp.npno;
                const size_t oo_row = static_cast<size_t>(sp.nlmo) * sp.nlmo;
                if (sp.nlmo > 0) {
                    const size_t pq_fock = 2 * oo_row + 2 * ov_row + vv_row + 1;
                    const size_t nq_f = std::max<size_t>(1, std::min<size_t>(sp.naux, gpu_single_scratch_doubles / std::max<size_t>(1, pq_fock)));
                    max_gam = std::max(max_gam, nq_f);
                    max_z = std::max(max_z, nq_f * oo_row);
                    max_w = std::max(max_w, nq_f * ov_row);
                    max_qab_u = std::max(max_qab_u, nq_f * vv_row);

                    const size_t pq_beta = 2 * ov_row;
                    const size_t nq_b = std::max<size_t>(1, std::min<size_t>(sp.naux, gpu_single_scratch_doubles / std::max<size_t>(1, pq_beta)));
                    max_xy = std::max(max_xy, nq_b * ov_row);
                }
                const size_t pq_ka = 2 * vv_row + ov_row;
                const size_t nq_k = std::max<size_t>(1, std::min<size_t>(sp.naux, gpu_single_scratch_doubles / std::max<size_t>(1, pq_ka)));
                max_xy = std::max(max_xy, nq_k * vv_row);
                if (sp.nlmo > 0) max_m = std::max(max_m, nq_k * ov_row);
            }
        }

        if (n_host_q_pairs > 0) {
            ensure_h2d_stream();
            for (int sidx : host_pair_order) {
                const auto& sp = strong_pairs[sidx];
                if (sp.naux == 0) continue;
                if (sp.off_diag) any_host_off_diag = true;
                const size_t ov_row = static_cast<size_t>(sp.nlmo) * sp.npno;
                const size_t vv_row = static_cast<size_t>(sp.npno) * sp.npno;
                const size_t vv_s_row = host_q_packed ? ccsd_tri_size(sp.npno) : vv_row;
                const size_t oo_row = static_cast<size_t>(sp.nlmo) * sp.nlmo;
                const size_t mul_od = sp.off_diag ? 2 : 1;

                if (sp.nlmo > 0 && sp.npno > 0) {
                    const size_t pq_t1 = 2 * (ov_row + vv_s_row + mul_od * (static_cast<size_t>(sp.nlmo) + sp.npno));
                    const size_t nq_t1 = std::max<size_t>(1, std::min<size_t>(sp.naux, host_stream_scratch_doubles / std::max<size_t>(1, pq_t1)));
                    max_qma_s = std::max(max_qma_s, nq_t1 * ov_row);
                    max_qab_s = std::max(max_qab_s, nq_t1 * vv_s_row);
                    max_qk_s = std::max(max_qk_s, nq_t1 * sp.nlmo);
                    max_qa_s = std::max(max_qa_s, nq_t1 * sp.npno);

                    const size_t pq_fock = 2 * oo_row + 2 * ov_row + 1 + (host_q_packed ? vv_row : 0) +
                                           2 * (ov_row + vv_s_row + (!sp.off_diag ? (static_cast<size_t>(sp.nlmo) + sp.npno) : 0));
                    const size_t nq_f = std::max<size_t>(1, std::min<size_t>(sp.naux, host_stream_scratch_doubles / std::max<size_t>(1, pq_fock)));
                    max_gam = std::max(max_gam, nq_f);
                    max_z = std::max(max_z, nq_f * oo_row);
                    max_w = std::max(max_w, nq_f * ov_row);
                    if (host_q_packed) max_qab_u = std::max(max_qab_u, nq_f * vv_row);
                    max_qma_s = std::max(max_qma_s, nq_f * ov_row);
                    max_qab_s = std::max(max_qab_s, nq_f * vv_s_row);
                    if (!sp.off_diag) {
                        max_qk_s = std::max(max_qk_s, nq_f * sp.nlmo);
                        max_qa_s = std::max(max_qa_s, nq_f * sp.npno);
                    }
                }
                if (sp.nlmo > 0) {
                    const size_t pq_beta = 2 * ov_row + 2 * (ov_row + mul_od * sp.nlmo);
                    const size_t nq_b = std::max<size_t>(1, std::min<size_t>(sp.naux, host_stream_scratch_doubles / std::max<size_t>(1, pq_beta)));
                    max_qk_s = std::max(max_qk_s, nq_b * sp.nlmo);
                    if (sp.npno > 0) {
                        max_qma_s = std::max(max_qma_s, nq_b * ov_row);
                        max_xy = std::max(max_xy, nq_b * ov_row);
                    }
                }
                if (sp.npno > 0) {
                    const size_t pq_ka = 2 * vv_row + ov_row + 2 * (vv_s_row + ov_row + mul_od * sp.npno);
                    const size_t nq_k = std::max<size_t>(1, std::min<size_t>(sp.naux, host_stream_scratch_doubles / std::max<size_t>(1, pq_ka)));
                    max_qab_s = std::max(max_qab_s, nq_k * vv_s_row);
                    max_qa_s = std::max(max_qa_s, nq_k * sp.npno);
                    max_xy = std::max(max_xy, nq_k * vv_row);
                    if (sp.nlmo > 0) {
                        max_qma_s = std::max(max_qma_s, nq_k * ov_row);
                        max_m = std::max(max_m, nq_k * ov_row);
                    }
                }
            }
            for (int b = 0; b < 2; ++b) {
                if (max_qma_s > 0) {
                    h_qma_s2[b].ensure(max_qma_s, "CCSD h_qma_s2");
                    d_qma_s2[b].ensure(max_qma_s, "CCSD d_qma_s2");
                }
                if (max_qab_s > 0) {
                    h_qab_s2[b].ensure(max_qab_s, "CCSD h_qab_s2");
                    d_qab_s2[b].ensure(max_qab_s, "CCSD d_qab_s2");
                }
                if (max_qk_s > 0) {
                    h_qk_s2[b].ensure(max_qk_s, "CCSD h_qk_s2");
                    d_qk_s2[b].ensure(max_qk_s, "CCSD d_qk_s2");
                    d_qk_t1_s2[b].ensure(max_qk_s, "CCSD d_qk_t1_s2");
                    if (any_host_off_diag) {
                        h_qk_ji_s2[b].ensure(max_qk_s, "CCSD h_qk_ji_s2");
                        d_qk_ji_s2[b].ensure(max_qk_s, "CCSD d_qk_ji_s2");
                        d_qk_t1_ji_s2[b].ensure(max_qk_s, "CCSD d_qk_t1_ji_s2");
                    }
                }
                if (max_qa_s > 0) {
                    h_qa_s2[b].ensure(max_qa_s, "CCSD h_qa_s2");
                    d_qa_s2[b].ensure(max_qa_s, "CCSD d_qa_s2");
                    d_qa_t1_s2[b].ensure(max_qa_s, "CCSD d_qa_t1_s2");
                    if (any_host_off_diag) {
                        h_qa_ji_s2[b].ensure(max_qa_s, "CCSD h_qa_ji_s2");
                        d_qa_ji_s2[b].ensure(max_qa_s, "CCSD d_qa_ji_s2");
                        d_qa_t1_ji_s2[b].ensure(max_qa_s, "CCSD d_qa_t1_ji_s2");
                    }
                }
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
        if (max_qab_u > 0) d_Qab_u.ensure(max_qab_u, "CCSD d_Qab_u");
        if (max_xy > 0) {
            d_X.ensure(max_xy, "CCSD d_X");
            d_Y.ensure(max_xy, "CCSD d_Y");
        }
        if (max_m > 0) d_M.ensure(max_m, "CCSD d_M");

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

    void stage_qma_tile_slot(int slot, const StrongPairMeta& sp, int q0, int nq,
                             const std::vector<std::vector<SharedMatrix>>* Qma_ij,
                             const SharedMatrix& qia_disk,
                             cudaStream_t copy_s) {
        const size_t row_el = static_cast<size_t>(sp.nlmo) * static_cast<size_t>(sp.npno);
        const size_t tot_el = static_cast<size_t>(nq) * row_el;
        h_qma_s2[slot].ensure(tot_el, "CCSD h_qma_s2");
        d_qma_s2[slot].ensure(tot_el, "CCSD d_qma_s2");
        double* hp = h_qma_s2[slot].get();
        if (host_q_packed) {
            ccsd_parallel_memcpy(hp, h_Qma_slab.get() + sp.host_qma_off + static_cast<size_t>(q0) * row_el, tot_el);
        } else if (qia_disk) {
            ccsd_parallel_memcpy(hp, qia_disk->pointer()[q0], tot_el);
        } else {
            const auto& vec = (*Qma_ij)[sp.ij];
#pragma omp parallel for schedule(static) if (nq >= 32)
            for (int ql = 0; ql < nq; ++ql) {
                std::memcpy(hp + static_cast<size_t>(ql) * row_el, vec[q0 + ql]->pointer()[0], row_el * sizeof(double));
            }
        }
        CHECK_CUDA(cudaMemcpyAsync(d_qma_s2[slot].get(), hp, tot_el * sizeof(double), cudaMemcpyHostToDevice, copy_s));
    }

    void stage_qab_tile_slot(int slot, const StrongPairMeta& sp, int q0, int nq,
                             const std::vector<std::vector<SharedMatrix>>* Qab_ij,
                             const SharedMatrix& qab_disk,
                             cudaStream_t copy_s) {
        if (host_q_packed) {
            const size_t tri_el = ccsd_tri_size(sp.npno);
            const size_t tot_el = static_cast<size_t>(nq) * tri_el;
            h_qab_s2[slot].ensure(tot_el, "CCSD h_qab_s2");
            d_qab_s2[slot].ensure(tot_el, "CCSD d_qab_s2");
            double* hp = h_qab_s2[slot].get();
            ccsd_parallel_memcpy(hp, h_Qab_slab.get() + sp.host_qab_off + static_cast<size_t>(q0) * tri_el, tot_el);
            CHECK_CUDA(cudaMemcpyAsync(d_qab_s2[slot].get(), hp, tot_el * sizeof(double), cudaMemcpyHostToDevice, copy_s));
            return;
        }
        const size_t row_el = static_cast<size_t>(sp.npno) * static_cast<size_t>(sp.npno);
        const size_t tot_el = static_cast<size_t>(nq) * row_el;
        h_qab_s2[slot].ensure(tot_el, "CCSD h_qab_s2");
        d_qab_s2[slot].ensure(tot_el, "CCSD d_qab_s2");
        double* hp = h_qab_s2[slot].get();
        if (qab_disk) {
            ccsd_parallel_memcpy(hp, qab_disk->pointer()[q0], tot_el);
        } else {
            const auto& vec = (*Qab_ij)[sp.ij];
#pragma omp parallel for schedule(static) if (nq >= 32)
            for (int ql = 0; ql < nq; ++ql) {
                std::memcpy(hp + static_cast<size_t>(ql) * row_el, vec[q0 + ql]->pointer()[0], row_el * sizeof(double));
            }
        }
        CHECK_CUDA(cudaMemcpyAsync(d_qab_s2[slot].get(), hp, tot_el * sizeof(double), cudaMemcpyHostToDevice, copy_s));
    }

    static void unpack_tri_to_qab_mats(int naux_u, int npno_u, const double* tri_src,
                                       std::vector<SharedMatrix>& out_mats) {
        out_mats.resize(naux_u);
        const size_t tri_el = ccsd_tri_size(npno_u);
#pragma omp parallel for schedule(static) if (naux_u >= 16)
        for (int q = 0; q < naux_u; ++q) {
            auto mat = std::make_shared<Matrix>(npno_u, npno_u);
            double* dst = mat->pointer()[0];
            const double* src = tri_src + static_cast<size_t>(q) * tri_el;
            for (int a = 0; a < npno_u; ++a) {
                const double* srow = src + ccsd_tri_row_off(a, npno_u);
                for (int b = a; b < npno_u; ++b) {
                    const double val = srow[b - a];
                    dst[static_cast<size_t>(a) * npno_u + b] = val;
                    dst[static_cast<size_t>(b) * npno_u + a] = val;
                }
            }
            out_mats[q] = std::move(mat);
        }
    }

    void materialize_q_to_host_impl(
        std::vector<std::vector<SharedMatrix>>& Qma_ij,
        std::vector<std::vector<SharedMatrix>>& Qab_ij,
        std::vector<SharedMatrix>& i_Qk_ij,
        std::vector<SharedMatrix>& i_Qa_ij,
        const std::vector<char>* skip_pair) {
        if (!q_any_gpu && !host_q_packed) return;
        for (auto& sp : strong_pairs) {
            if (skip_pair && (*skip_pair)[sp.ij]) continue;
            if (sp.naux == 0 || sp.nlmo == 0 || sp.npno == 0) continue;
            const size_t n_io = static_cast<size_t>(sp.naux) * sp.nlmo;
            const size_t n_iv = static_cast<size_t>(sp.naux) * sp.npno;
            const size_t ov_row = static_cast<size_t>(sp.nlmo) * sp.npno;
            const size_t tri_el = ccsd_tri_size(sp.npno);
            const size_t tot_ov = static_cast<size_t>(sp.naux) * ov_row;
            const size_t tot_tri = static_cast<size_t>(sp.naux) * tri_el;

            if (sp.q_on_gpu) {
                i_Qk_ij[sp.ij] = std::make_shared<Matrix>(sp.naux, sp.nlmo);
                i_Qa_ij[sp.ij] = std::make_shared<Matrix>(sp.naux, sp.npno);
                CHECK_CUDA(cudaMemcpy(i_Qk_ij[sp.ij]->pointer()[0], d_i_Qk.get() + sp.qk_ij_off,
                                      n_io * sizeof(double), cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(i_Qa_ij[sp.ij]->pointer()[0], d_i_Qa.get() + sp.qa_ij_off,
                                      n_iv * sizeof(double), cudaMemcpyDeviceToHost));
                if (sp.off_diag) {
                    i_Qk_ij[sp.ji] = std::make_shared<Matrix>(sp.naux, sp.nlmo);
                    i_Qa_ij[sp.ji] = std::make_shared<Matrix>(sp.naux, sp.npno);
                    CHECK_CUDA(cudaMemcpy(i_Qk_ij[sp.ji]->pointer()[0], d_i_Qk.get() + sp.qk_ji_off,
                                          n_io * sizeof(double), cudaMemcpyDeviceToHost));
                    CHECK_CUDA(cudaMemcpy(i_Qa_ij[sp.ji]->pointer()[0], d_i_Qa.get() + sp.qa_ji_off,
                                          n_iv * sizeof(double), cudaMemcpyDeviceToHost));
                }
                std::vector<double> h_ov(tot_ov), h_tri(tot_tri);
                CHECK_CUDA(cudaMemcpy(h_ov.data(), d_Qma.get() + sp.qma_off, tot_ov * sizeof(double), cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(h_tri.data(), d_Qab.get() + sp.qab_off, tot_tri * sizeof(double), cudaMemcpyDeviceToHost));
                Qma_ij[sp.ij].resize(sp.naux);
#pragma omp parallel for schedule(static) if (sp.naux >= 16)
                for (int q = 0; q < sp.naux; ++q) {
                    auto mat = std::make_shared<Matrix>(sp.nlmo, sp.npno);
                    std::memcpy(mat->pointer()[0], h_ov.data() + static_cast<size_t>(q) * ov_row, ov_row * sizeof(double));
                    Qma_ij[sp.ij][q] = std::move(mat);
                }
                unpack_tri_to_qab_mats(sp.naux, sp.npno, h_tri.data(), Qab_ij[sp.ij]);
                sp.q_on_gpu = false;
            } else if (host_q_packed) {
                i_Qk_ij[sp.ij] = std::make_shared<Matrix>(sp.naux, sp.nlmo);
                i_Qa_ij[sp.ij] = std::make_shared<Matrix>(sp.naux, sp.npno);
                std::memcpy(i_Qk_ij[sp.ij]->pointer()[0], h_i_Qk_slab.get() + sp.host_qk_ij_off, n_io * sizeof(double));
                std::memcpy(i_Qa_ij[sp.ij]->pointer()[0], h_i_Qa_slab.get() + sp.host_qa_ij_off, n_iv * sizeof(double));
                if (sp.off_diag) {
                    i_Qk_ij[sp.ji] = std::make_shared<Matrix>(sp.naux, sp.nlmo);
                    i_Qa_ij[sp.ji] = std::make_shared<Matrix>(sp.naux, sp.npno);
                    std::memcpy(i_Qk_ij[sp.ji]->pointer()[0], h_i_Qk_slab.get() + sp.host_qk_ji_off, n_io * sizeof(double));
                    std::memcpy(i_Qa_ij[sp.ji]->pointer()[0], h_i_Qa_slab.get() + sp.host_qa_ji_off, n_iv * sizeof(double));
                }
                Qma_ij[sp.ij].resize(sp.naux);
                const double* ov_src = h_Qma_slab.get() + sp.host_qma_off;
#pragma omp parallel for schedule(static) if (sp.naux >= 16)
                for (int q = 0; q < sp.naux; ++q) {
                    auto mat = std::make_shared<Matrix>(sp.nlmo, sp.npno);
                    std::memcpy(mat->pointer()[0], ov_src + static_cast<size_t>(q) * ov_row, ov_row * sizeof(double));
                    Qma_ij[sp.ij][q] = std::move(mat);
                }
                unpack_tri_to_qab_mats(sp.naux, sp.npno, h_Qab_slab.get() + sp.host_qab_off, Qab_ij[sp.ij]);
            }
        }
        d_Qma.reset();
        d_Qab.reset();
        d_i_Qk.reset();
        d_i_Qa.reset();
        d_i_Qk_t1.reset();
        d_i_Qa_t1.reset();
        h_Qma_slab.reset();
        h_Qab_slab.reset();
        h_i_Qk_slab.reset();
        h_i_Qa_slab.reset();
        g_t1_ints.reset();
        g_t1_fock.reset();
        g_beta.reset();
        g_ka.reset();
        q_streams.reset();
        d_q_pool.reset();
        tot_qma = tot_qab = tot_qk = tot_qa = 0;
        tot_qma_host = tot_qab_host = tot_qk_host = tot_qa_host = 0;
        q_resident = false;
        q_any_gpu = false;
        host_q_packed = false;
        n_gpu_q_pairs = 0;
        n_host_q_pairs = strong_pairs.size();
        lccsd_static_uploaded = false;
    }

    void release() noexcept {
        d_Qma.reset();
        d_Qab.reset();
        d_i_Qk.reset();
        d_i_Qa.reset();
        d_i_Qk_t1.reset();
        d_i_Qa_t1.reset();
        h_Qma_slab.reset();
        h_Qab_slab.reset();
        h_i_Qk_slab.reset();
        h_i_Qa_slab.reset();
        d_e_pno_strong.reset();
        d_fab_spans.reset();
        d_T_n_all.reset();
        d_T_ij_all.reset();
        d_Fkc_all.reset();
        d_Fab_all.reset();
        d_Fai_all.reset();
        d_beta_all.reset();
        d_KA_all.reset();
        has_bare_fock = false;
        d_Fkc_bare.reset();
        d_Fai_bare.reset();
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
        d_Qab_u.reset();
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
        host_pair_order.clear();
        q_slot_doubles = 0;
        q_stream_scratch_doubles = 0;
        q_off_qab = 0;
        for (int b = 0; b < 2; ++b) {
            if (ev_h2d_done[b]) {
                cudaEventDestroy(ev_h2d_done[b]);
                ev_h2d_done[b] = nullptr;
            }
            if (ev_comp_done[b]) {
                cudaEventDestroy(ev_comp_done[b]);
                ev_comp_done[b] = nullptr;
            }
            d_qma_s2[b].reset();
            d_qab_s2[b].reset();
            d_qk_s2[b].reset();
            d_qk_ji_s2[b].reset();
            d_qa_s2[b].reset();
            d_qa_ji_s2[b].reset();
            d_qk_t1_s2[b].reset();
            d_qk_t1_ji_s2[b].reset();
            d_qa_t1_s2[b].reset();
            d_qa_t1_ji_s2[b].reset();
            h_qma_s2[b].reset();
            h_qab_s2[b].reset();
            h_qk_s2[b].reset();
            h_qk_ji_s2[b].reset();
            h_qa_s2[b].reset();
            h_qa_ji_s2[b].reset();
        }
        if (stream_h2d) {
            cudaStreamDestroy(stream_h2d);
            stream_h2d = nullptr;
        }
        h_qk_t1_dev.clear();
        h_qk_t1_dev.shrink_to_fit();
        h_qa_t1_dev.clear();
        h_qa_t1_dev.shrink_to_fit();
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
        q_any_gpu = false;
        host_q_packed = false;
        n_gpu_q_pairs = 0;
        n_host_q_pairs = 0;
        tot_qma = tot_qab = tot_qk = tot_qa = 0;
        tot_qma_host = tot_qab_host = tot_qk_host = tot_qa_host = 0;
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

size_t dlpno_gpu_ccsd_q_vram_budget(
    size_t total_gpu_budget,
    size_t static_gpu_bytes,
    size_t ints_total_bytes,
    size_t df_resident_bytes,
    size_t lccsd_solver_reserve_bytes,
    bool write_qia_pno,
    bool write_qab_pno) {
    if (write_qia_pno || write_qab_pno || total_gpu_budget <= static_gpu_bytes) return 0;
    const size_t rem_after_static = total_gpu_budget - static_gpu_bytes;

    // Stage A (PNO Integrals): keep explicit headroom for ints, DF (if <= 25% of rem), and Cholesky/worker scratch.
    const size_t stage_a_ints_res = (ints_total_bytes <= rem_after_static / 3) ? ints_total_bytes : 0;
    const size_t stage_a_df_res = (df_resident_bytes <= rem_after_static / 4) ? df_resident_bytes : 0;
    const size_t stage_a_work_res = std::max<size_t>(
        std::min<size_t>(64ULL << 20, rem_after_static / 4),
        std::min<size_t>(4ULL << 30, rem_after_static / 8));
    const size_t stage_a_need = stage_a_ints_res + stage_a_df_res + stage_a_work_res;
    const size_t stage_a_cap = (rem_after_static > stage_a_need) ? (rem_after_static - stage_a_need) : 0;

    // Stage B/C (Overlaps + GPU LCCSD): metric, X_pno, DF, and Stage A scratch are freed before LCCSD;
    // ALWAYS preserve full ints_total_bytes (even if ints spilled in Stage A, solve_lccsd_gpu uploads them!)
    // plus solver fixed/DIIS/low-overlap (1.4x for solve_lccsd_gpu's 4/5 check) + LCCSD scratch
    // (>= 224 MiB floor covers min_edge_scratch 64 MiB + bf_ws + Q tile scratch divided by 0.8).
    const size_t lccsd_scratch_res = std::max<size_t>(
        224ULL << 20,
        std::min<size_t>(8ULL << 30, total_gpu_budget / 8));
    const size_t stage_c_need =
        (((ints_total_bytes + lccsd_solver_reserve_bytes) * 14) / 10) + lccsd_scratch_res;
    const size_t stage_c_cap = (total_gpu_budget > stage_c_need) ? (total_gpu_budget - stage_c_need) : 0;

    // Never consume more than 75% of total GPU budget on persistent Q-tensors.
    const size_t hard_cap = (total_gpu_budget * 3) / 4;
    return std::min(std::min(stage_a_cap, stage_c_cap), hard_cap);
}

DlpnoGpuCcsdState::DlpnoGpuCcsdState() : impl_(std::make_unique<Impl>()) {}
DlpnoGpuCcsdState::~DlpnoGpuCcsdState() noexcept {
    if (impl_) impl_->release();
}

bool DlpnoGpuCcsdState::q_resident() const noexcept { return impl_ && impl_->q_resident; }
bool DlpnoGpuCcsdState::q_any_gpu() const noexcept { return impl_ && impl_->q_any_gpu; }
bool DlpnoGpuCcsdState::has_packed_host_q() const noexcept { return impl_ && impl_->host_q_packed; }
size_t DlpnoGpuCcsdState::n_gpu_q_pairs() const noexcept { return impl_ ? impl_->n_gpu_q_pairs : 0; }
size_t DlpnoGpuCcsdState::n_strong_q_pairs() const noexcept { return impl_ ? impl_->strong_pairs.size() : 0; }

size_t DlpnoGpuCcsdState::q_resident_bytes() const noexcept {
    if (!impl_ || !impl_->q_any_gpu) return 0;
    return (impl_->tot_qma + impl_->tot_qab + 2 * impl_->tot_qk + 2 * impl_->tot_qa) * sizeof(double);
}

size_t DlpnoGpuCcsdState::q_host_slab_bytes() const noexcept {
    if (!impl_ || !impl_->host_q_packed) return 0;
    return (impl_->tot_qma_host + impl_->tot_qab_host + impl_->tot_qk_host + impl_->tot_qa_host) * sizeof(double);
}

std::string DlpnoGpuCcsdState::q_mode_string() const {
    if (!impl_) return "none";
    if (impl_->q_resident) return "GPU-resident (packed Qab)";
    if (impl_->q_any_gpu) {
        std::ostringstream oss;
        oss << "hybrid (" << impl_->n_gpu_q_pairs << "/" << impl_->strong_pairs.size()
            << " GPU packed + " << impl_->n_host_q_pairs
            << (impl_->host_q_packed ? " host-packed)" : " host/disk)");
        return oss.str();
    }
    return impl_->host_q_packed ? "host-packed-streamed" : "host/disk-streamed";
}

void DlpnoGpuCcsdState::materialize_q_to_host(
    std::vector<std::vector<SharedMatrix>>& Qma_ij,
    std::vector<std::vector<SharedMatrix>>& Qab_ij,
    std::vector<SharedMatrix>& i_Qk_ij,
    std::vector<SharedMatrix>& i_Qa_ij) {
    if (!impl_) return;
    impl_->materialize_q_to_host_impl(Qma_ij, Qab_ij, i_Qk_ij, i_Qa_ij, nullptr);
}

size_t DlpnoGpuCcsdState::q_work_bytes() const noexcept {
    if (!impl_) return 0;
    const size_t out_bytes =
        (impl_->tot_epno + impl_->tot_fkc + impl_->tot_fab + impl_->tot_fai + impl_->tot_beta + impl_->tot_ka) *
        sizeof(double);
    if (impl_->strong_pairs.empty()) return out_bytes;

    const size_t gpu_pool_budget =
        (impl_->q_any_gpu && impl_->n_host_q_pairs > 0)
            ? (impl_->lccsd_scratch_budget / 2)
            : (impl_->q_any_gpu ? impl_->lccsd_scratch_budget : 0);
    const size_t host_stream_budget =
        (impl_->n_host_q_pairs > 0) ? (impl_->lccsd_scratch_budget - gpu_pool_budget) : 0;

    size_t gpu_scr_bytes = 0;
    if (impl_->q_any_gpu) {
        size_t max_gpu_pair_doubles = 0;
        for (const auto& sp : impl_->strong_pairs) {
            if (!sp.q_on_gpu || sp.naux == 0 || sp.npno == 0) continue;
            const size_t ov_row = static_cast<size_t>(sp.nlmo) * sp.npno;
            const size_t vv_row = static_cast<size_t>(sp.npno) * sp.npno;
            const size_t oo_row = static_cast<size_t>(sp.nlmo) * sp.nlmo;
            const size_t fock_el = static_cast<size_t>(sp.naux) * (2 * oo_row + 2 * ov_row + vv_row + 1);
            const size_t ka_el = static_cast<size_t>(sp.naux) * (2 * vv_row + ov_row);
            const size_t beta_el = static_cast<size_t>(sp.naux) * (2 * ov_row);
            max_gpu_pair_doubles = std::max(max_gpu_pair_doubles, std::max(fock_el, std::max(ka_el, beta_el)));
        }
        const size_t k_est =
            (impl_->n_gpu_q_pairs >= 4 && gpu_pool_budget >= (64ULL << 20))
                ? ((gpu_pool_budget >= (256ULL << 20) && impl_->n_gpu_q_pairs >= 8) ? 8 : 4)
                : 1;
        const size_t ws_est =
            (k_est > 1) ? (k_est * ((gpu_pool_budget >= (256ULL << 20)) ? (4ULL << 20) : (2ULL << 20))) : 0;
        gpu_scr_bytes = std::min<size_t>(
            gpu_pool_budget, k_est * max_gpu_pair_doubles * sizeof(double) + ws_est + (16ULL << 20));
    }

    size_t host_scr_bytes = 0;
    if (impl_->n_host_q_pairs > 0) {
        const size_t hs_doubles = std::max<size_t>(1ULL << 20, host_stream_budget / sizeof(double));
        size_t max_gam = 0, max_z = 0, max_w = 0, max_qab_u = 0, max_xy = 0, max_m = 0;
        size_t max_qma_s = 0, max_qab_s = 0, max_qk_s = 0, max_qa_s = 0;
        bool any_host_od = false;
        for (const auto& sp : impl_->strong_pairs) {
            if (sp.q_on_gpu || sp.naux == 0) continue;
            if (sp.off_diag) any_host_od = true;
            const size_t ov_row = static_cast<size_t>(sp.nlmo) * sp.npno;
            const size_t vv_row = static_cast<size_t>(sp.npno) * sp.npno;
            const size_t vv_s_row = impl_->host_q_packed ? ccsd_tri_size(sp.npno) : vv_row;
            const size_t oo_row = static_cast<size_t>(sp.nlmo) * sp.nlmo;
            const size_t mul_od = sp.off_diag ? 2 : 1;
            if (sp.nlmo > 0 && sp.npno > 0) {
                const size_t pq_t1 = 2 * (ov_row + vv_s_row + mul_od * (static_cast<size_t>(sp.nlmo) + sp.npno));
                const size_t nq_t1 = std::max<size_t>(1, std::min<size_t>(sp.naux, hs_doubles / std::max<size_t>(1, pq_t1)));
                max_qma_s = std::max(max_qma_s, nq_t1 * ov_row);
                max_qab_s = std::max(max_qab_s, nq_t1 * vv_s_row);
                max_qk_s = std::max(max_qk_s, nq_t1 * sp.nlmo);
                max_qa_s = std::max(max_qa_s, nq_t1 * sp.npno);

                const size_t pq_f = 2 * oo_row + 2 * ov_row + 1 + (impl_->host_q_packed ? vv_row : 0) +
                                    2 * (ov_row + vv_s_row + (!sp.off_diag ? (static_cast<size_t>(sp.nlmo) + sp.npno) : 0));
                const size_t nq_f = std::max<size_t>(1, std::min<size_t>(sp.naux, hs_doubles / std::max<size_t>(1, pq_f)));
                max_gam = std::max(max_gam, nq_f);
                max_z = std::max(max_z, nq_f * oo_row);
                max_w = std::max(max_w, nq_f * ov_row);
                if (impl_->host_q_packed) max_qab_u = std::max(max_qab_u, nq_f * vv_row);
                max_qma_s = std::max(max_qma_s, nq_f * ov_row);
                max_qab_s = std::max(max_qab_s, nq_f * vv_s_row);
            }
            if (sp.npno > 0) {
                const size_t pq_k = 2 * vv_row + ov_row + 2 * (vv_s_row + ov_row + mul_od * sp.npno);
                const size_t nq_k = std::max<size_t>(1, std::min<size_t>(sp.naux, hs_doubles / std::max<size_t>(1, pq_k)));
                max_qab_s = std::max(max_qab_s, nq_k * vv_s_row);
                max_qa_s = std::max(max_qa_s, nq_k * sp.npno);
                max_xy = std::max(max_xy, nq_k * vv_row);
                if (sp.nlmo > 0) {
                    max_qma_s = std::max(max_qma_s, nq_k * ov_row);
                    max_m = std::max(max_m, nq_k * ov_row);
                }
            }
        }
        const size_t od_f = any_host_od ? 2 : 1;
        const size_t host_dev_doubles =
            2 * (max_qma_s + max_qab_s + 2 * od_f * (max_qk_s + max_qa_s)) +
            max_gam + 2 * max_z + 2 * max_w + max_qab_u + 2 * max_xy + max_m;
        host_scr_bytes = std::min<size_t>(host_stream_budget + (32ULL << 20), host_dev_doubles * sizeof(double) + (16ULL << 20));
    }

    return out_bytes + gpu_scr_bytes + host_scr_bytes;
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

void DlpnoGpuCcsdState::set_bare_fock_terms(
    const std::vector<SharedMatrix>& Fkc_bar_bare,
    const std::vector<SharedMatrix>& Fai_bar_bare) {
    if (!impl_) return;
    impl_->g_t1_fock.reset();
    if (Fkc_bar_bare.empty() && Fai_bar_bare.empty()) {
        impl_->has_bare_fock = false;
        impl_->d_Fkc_bare.reset();
        impl_->d_Fai_bare.reset();
        return;
    }
    if (impl_->strong_pairs.empty()) {
        impl_->has_bare_fock = false;
        return;
    }

    cuest_common::ensure_cuest_initialized();
    std::vector<double> h_fkc_bare(impl_->tot_fkc, 0.0);
    std::vector<double> h_fai_bare(impl_->tot_fai, 0.0);
    for (const auto& sp : impl_->strong_pairs) {
        const size_t fkc_el = static_cast<size_t>(sp.nlmo) * static_cast<size_t>(sp.npno);
        if (fkc_el > 0 && sp.ij < static_cast<int>(Fkc_bar_bare.size()) && Fkc_bar_bare[sp.ij]) {
            std::memcpy(h_fkc_bare.data() + sp.fkc_off, Fkc_bar_bare[sp.ij]->pointer()[0], fkc_el * sizeof(double));
        }
        if (!sp.off_diag && sp.npno > 0 && sp.i < static_cast<int>(Fai_bar_bare.size()) && Fai_bar_bare[sp.i]) {
            std::memcpy(h_fai_bare.data() + sp.fai_off, Fai_bar_bare[sp.i]->pointer()[0],
                        static_cast<size_t>(sp.npno) * sizeof(double));
        }
    }
    if (impl_->tot_fkc > 0) {
        impl_->d_Fkc_bare.ensure(impl_->tot_fkc, "CCSD d_Fkc_bare");
        CHECK_CUDA(cudaMemcpyAsync(impl_->d_Fkc_bare.get(), h_fkc_bare.data(), impl_->tot_fkc * sizeof(double),
                                   cudaMemcpyHostToDevice, stream_handle));
    }
    if (impl_->tot_fai > 0) {
        impl_->d_Fai_bare.ensure(impl_->tot_fai, "CCSD d_Fai_bare");
        CHECK_CUDA(cudaMemcpyAsync(impl_->d_Fai_bare.get(), h_fai_bare.data(), impl_->tot_fai * sizeof(double),
                                   cudaMemcpyHostToDevice, stream_handle));
    }
    CHECK_CUDA(cudaStreamSynchronize(stream_handle));
    impl_->has_bare_fock = true;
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
    if (impl_->n_host_q_pairs > 0 && !impl_->host_q_packed &&
        (!host_q || !host_q->Qma_ij || !host_q->Qab_ij || !host_q->i_Qk_ij || !host_q->i_Qa_ij)) {
        throw PSIEXCEPTION("DLPNO cuEST LCCSD: host Q-tensor references missing for streamed t1_ints_device.");
    }
    impl_->ensure_lccsd_static();

    const double one = 1.0, minus_one = -1.0;
    if (impl_->q_any_gpu) {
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
                const auto& sp = impl_->strong_pairs[impl_->q_pair_order[oi]];
                if (sp.naux == 0 || sp.nlmo == 0 || sp.npno == 0) continue;
                const int sid = use_ms ? static_cast<int>(oi % impl_->q_streams.n_streams) : 0;
                cudaStream_t s = use_ms ? impl_->q_streams.streams[sid] : stream_handle;
                cublasHandle_t h = use_ms ? impl_->q_streams.handles[sid] : cublas_handle;
                const double* d_qma = impl_->d_Qma.get() + sp.qma_off;
                const double* d_qab_tri = impl_->d_Qab.get() + sp.qab_off;
                const double* d_tn = d_T_n_all + pair_tn_off[sp.ij];
                const double* d_ti = d_tn + static_cast<size_t>(sp.i_ij) * sp.npno;
                const double* d_tj = sp.off_diag ? (d_tn + static_cast<size_t>(sp.j_ij) * sp.npno) : nullptr;
                double* d_qk_ij = impl_->d_i_Qk_t1.get() + sp.qk_ij_off;
                double* d_qa_ij = impl_->d_i_Qa_t1.get() + sp.qa_ij_off;
                double* d_qa_ji = sp.off_diag ? (impl_->d_i_Qa_t1.get() + sp.qa_ji_off) : nullptr;

                CHECK_CUBLAS(cublasDgemv(
                    h, CUBLAS_OP_T, sp.npno, sp.naux * sp.nlmo,
                    &one, d_qma, sp.npno, d_ti, 1, &one, d_qk_ij, 1));
                CHECK_CUBLAS(cublasDgemm(
                    h, CUBLAS_OP_N, CUBLAS_OP_N,
                    sp.npno, sp.naux, sp.nlmo,
                    &minus_one, d_tn, sp.npno, d_qk_ij, sp.nlmo, &one, d_qa_ij, sp.npno));

                if (sp.off_diag) {
                    double* d_qk_ji = impl_->d_i_Qk_t1.get() + sp.qk_ji_off;
                    CHECK_CUBLAS(cublasDgemv(
                        h, CUBLAS_OP_T, sp.npno, sp.naux * sp.nlmo,
                        &one, d_qma, sp.npno, d_tj, 1, &one, d_qk_ji, 1));
                    CHECK_CUBLAS(cublasDgemm(
                        h, CUBLAS_OP_N, CUBLAS_OP_N,
                        sp.npno, sp.naux, sp.nlmo,
                        &minus_one, d_tn, sp.npno, d_qk_ji, sp.nlmo, &one, d_qa_ji, sp.npno));
                }

                // Fused symmetric packed Q_ab * t_i (and Q_ab * t_j) in one coalesced pass!
                dim3 sgrid(static_cast<unsigned int>(sp.naux), static_cast<unsigned int>((sp.npno + 31) / 32), 1);
                dim3 sblk(32, 4, 1);
                ccsd_qab_tri_symv_kernel<<<sgrid, sblk, 0, s>>>(
                    sp.naux, sp.npno, sp.off_diag ? 1 : 0, d_qab_tri, d_ti, d_tj, d_qa_ij, d_qa_ji);
                CHECK_CUDA(cudaGetLastError());
            }
            if (use_ms) impl_->q_streams.join_to(stream_handle);
        });
    }

    if (impl_->n_host_q_pairs > 0) {
        const bool packed_h = impl_->host_q_packed;
        const auto* Qma_ij = packed_h ? nullptr : host_q->Qma_ij;
        const auto* Qab_ij = packed_h ? nullptr : host_q->Qab_ij;
        const auto* i_Qk_ij = packed_h ? nullptr : host_q->i_Qk_ij;
        const auto* i_Qa_ij = packed_h ? nullptr : host_q->i_Qa_ij;
        impl_->h_qk_t1_dev.resize(impl_->tot_qk_host);
        impl_->h_qa_t1_dev.resize(impl_->tot_qa_host);
        const size_t scratch_doubles = impl_->host_stream_scratch_doubles;

        struct PendingT1Slot {
            bool active = false;
            bool off_diag = false;
            size_t io_el = 0;
            size_t iv_el = 0;
            double* qk_ij_dst = nullptr;
            double* qa_ij_dst = nullptr;
            double* qk_ji_dst = nullptr;
            double* qa_ji_dst = nullptr;
        };
        PendingT1Slot pend[2];
        auto flush_slot = [&](int b) {
            if (!pend[b].active) return;
            CHECK_CUDA(cudaEventSynchronize(impl_->ev_comp_done[b]));
            std::memcpy(pend[b].qk_ij_dst, impl_->h_qk_s2[b].get(), pend[b].io_el * sizeof(double));
            std::memcpy(pend[b].qa_ij_dst, impl_->h_qa_s2[b].get(), pend[b].iv_el * sizeof(double));
            if (pend[b].off_diag) {
                std::memcpy(pend[b].qk_ji_dst, impl_->h_qk_ji_s2[b].get(), pend[b].io_el * sizeof(double));
                std::memcpy(pend[b].qa_ji_dst, impl_->h_qa_ji_s2[b].get(), pend[b].iv_el * sizeof(double));
            }
            pend[b].active = false;
        };

        int slot = 0;
        for (int sidx : impl_->host_pair_order) {
            const auto& sp = impl_->strong_pairs[sidx];
            if (sp.naux == 0) continue;
            if (sp.nlmo == 0 || sp.npno == 0) {
                const size_t io_tot = static_cast<size_t>(sp.naux) * sp.nlmo;
                const size_t iv_tot = static_cast<size_t>(sp.naux) * sp.npno;
                if (io_tot > 0) {
                    const double* src_ij = packed_h ? (impl_->h_i_Qk_slab.get() + sp.host_qk_ij_off) : (*i_Qk_ij)[sp.ij]->pointer()[0];
                    std::memcpy(impl_->h_qk_t1_dev.data() + sp.host_qk_ij_off, src_ij, io_tot * sizeof(double));
                    if (sp.off_diag) {
                        const double* src_ji = packed_h ? (impl_->h_i_Qk_slab.get() + sp.host_qk_ji_off) : (*i_Qk_ij)[sp.ji]->pointer()[0];
                        std::memcpy(impl_->h_qk_t1_dev.data() + sp.host_qk_ji_off, src_ji, io_tot * sizeof(double));
                    }
                }
                if (iv_tot > 0) {
                    const double* src_ij = packed_h ? (impl_->h_i_Qa_slab.get() + sp.host_qa_ij_off) : (*i_Qa_ij)[sp.ij]->pointer()[0];
                    std::memcpy(impl_->h_qa_t1_dev.data() + sp.host_qa_ij_off, src_ij, iv_tot * sizeof(double));
                    if (sp.off_diag) {
                        const double* src_ji = packed_h ? (impl_->h_i_Qa_slab.get() + sp.host_qa_ji_off) : (*i_Qa_ij)[sp.ji]->pointer()[0];
                        std::memcpy(impl_->h_qa_t1_dev.data() + sp.host_qa_ji_off, src_ji, iv_tot * sizeof(double));
                    }
                }
                continue;
            }

            SharedMatrix qia_disk =
                (!packed_h && host_q->write_qia_pno) ? Impl::load_qia_disk(sp.ij, sp.naux, sp.nlmo, sp.npno, host_q->psio) : nullptr;
            SharedMatrix qab_disk =
                (!packed_h && host_q->write_qab_pno) ? Impl::load_qab_disk(sp.ij, sp.naux, sp.npno, host_q->psio) : nullptr;

            const size_t n_io_q = static_cast<size_t>(sp.nlmo);
            const size_t n_iv_q = static_cast<size_t>(sp.npno);
            const size_t vv_s_row = packed_h ? ccsd_tri_size(sp.npno) : (static_cast<size_t>(sp.npno) * sp.npno);
            const size_t per_q = 2 * (static_cast<size_t>(sp.nlmo) * sp.npno + vv_s_row +
                                      static_cast<size_t>(sp.off_diag ? 2 : 1) * (n_io_q + n_iv_q));
            const int nq_max = static_cast<int>(std::max<size_t>(1, std::min<size_t>(sp.naux, scratch_doubles / std::max<size_t>(1, per_q))));

            const double* d_tn = d_T_n_all + pair_tn_off[sp.ij];
            const double* d_ti = d_tn + static_cast<size_t>(sp.i_ij) * sp.npno;
            const double* d_tj = sp.off_diag ? (d_tn + static_cast<size_t>(sp.j_ij) * sp.npno) : nullptr;

            for (int q0 = 0; q0 < sp.naux; q0 += nq_max) {
                const int nq = std::min(nq_max, sp.naux - q0);
                const size_t io_el = static_cast<size_t>(nq) * n_io_q;
                const size_t iv_el = static_cast<size_t>(nq) * n_iv_q;

                flush_slot(slot);

                impl_->stage_qma_tile_slot(slot, sp, q0, nq, Qma_ij, qia_disk, impl_->stream_h2d);
                impl_->stage_qab_tile_slot(slot, sp, q0, nq, Qab_ij, qab_disk, impl_->stream_h2d);

                impl_->d_qk_t1_s2[slot].ensure(io_el, "CCSD dev-stream qk_t1_ij");
                impl_->d_qa_t1_s2[slot].ensure(iv_el, "CCSD dev-stream qa_t1_ij");
                impl_->h_qk_s2[slot].ensure(io_el, "CCSD dev-stream h_qk_s2");
                impl_->h_qa_s2[slot].ensure(iv_el, "CCSD dev-stream h_qa_s2");
                const double* src_qk_ij = packed_h ? (impl_->h_i_Qk_slab.get() + sp.host_qk_ij_off + static_cast<size_t>(q0) * n_io_q)
                                                   : (*i_Qk_ij)[sp.ij]->pointer()[q0];
                const double* src_qa_ij = packed_h ? (impl_->h_i_Qa_slab.get() + sp.host_qa_ij_off + static_cast<size_t>(q0) * n_iv_q)
                                                   : (*i_Qa_ij)[sp.ij]->pointer()[q0];
                std::memcpy(impl_->h_qk_s2[slot].get(), src_qk_ij, io_el * sizeof(double));
                std::memcpy(impl_->h_qa_s2[slot].get(), src_qa_ij, iv_el * sizeof(double));
                CHECK_CUDA(cudaMemcpyAsync(impl_->d_qk_t1_s2[slot].get(), impl_->h_qk_s2[slot].get(), io_el * sizeof(double),
                                           cudaMemcpyHostToDevice, impl_->stream_h2d));
                CHECK_CUDA(cudaMemcpyAsync(impl_->d_qa_t1_s2[slot].get(), impl_->h_qa_s2[slot].get(), iv_el * sizeof(double),
                                           cudaMemcpyHostToDevice, impl_->stream_h2d));

                if (sp.off_diag) {
                    impl_->d_qk_t1_ji_s2[slot].ensure(io_el, "CCSD dev-stream qk_t1_ji");
                    impl_->d_qa_t1_ji_s2[slot].ensure(iv_el, "CCSD dev-stream qa_t1_ji");
                    impl_->h_qk_ji_s2[slot].ensure(io_el, "CCSD dev-stream h_qk_ji_s2");
                    impl_->h_qa_ji_s2[slot].ensure(iv_el, "CCSD dev-stream h_qa_ji_s2");
                    const double* src_qk_ji = packed_h ? (impl_->h_i_Qk_slab.get() + sp.host_qk_ji_off + static_cast<size_t>(q0) * n_io_q)
                                                       : (*i_Qk_ij)[sp.ji]->pointer()[q0];
                    const double* src_qa_ji = packed_h ? (impl_->h_i_Qa_slab.get() + sp.host_qa_ji_off + static_cast<size_t>(q0) * n_iv_q)
                                                       : (*i_Qa_ij)[sp.ji]->pointer()[q0];
                    std::memcpy(impl_->h_qk_ji_s2[slot].get(), src_qk_ji, io_el * sizeof(double));
                    std::memcpy(impl_->h_qa_ji_s2[slot].get(), src_qa_ji, iv_el * sizeof(double));
                    CHECK_CUDA(cudaMemcpyAsync(impl_->d_qk_t1_ji_s2[slot].get(), impl_->h_qk_ji_s2[slot].get(), io_el * sizeof(double),
                                               cudaMemcpyHostToDevice, impl_->stream_h2d));
                    CHECK_CUDA(cudaMemcpyAsync(impl_->d_qa_t1_ji_s2[slot].get(), impl_->h_qa_ji_s2[slot].get(), iv_el * sizeof(double),
                                               cudaMemcpyHostToDevice, impl_->stream_h2d));
                }

                CHECK_CUDA(cudaEventRecord(impl_->ev_h2d_done[slot], impl_->stream_h2d));
                CHECK_CUDA(cudaStreamWaitEvent(stream_handle, impl_->ev_h2d_done[slot], 0));

                CHECK_CUBLAS(cublasDgemv(
                    cublas_handle, CUBLAS_OP_T, sp.npno, nq * sp.nlmo,
                    &one, impl_->d_qma_s2[slot].get(), sp.npno, d_ti, 1, &one, impl_->d_qk_t1_s2[slot].get(), 1));
                CHECK_CUBLAS(cublasDgemm(
                    cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N,
                    sp.npno, nq, sp.nlmo,
                    &minus_one, d_tn, sp.npno, impl_->d_qk_t1_s2[slot].get(), sp.nlmo, &one, impl_->d_qa_t1_s2[slot].get(), sp.npno));

                if (sp.off_diag) {
                    CHECK_CUBLAS(cublasDgemv(
                        cublas_handle, CUBLAS_OP_T, sp.npno, nq * sp.nlmo,
                        &one, impl_->d_qma_s2[slot].get(), sp.npno, d_tj, 1, &one, impl_->d_qk_t1_ji_s2[slot].get(), 1));
                    CHECK_CUBLAS(cublasDgemm(
                        cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N,
                        sp.npno, nq, sp.nlmo,
                        &minus_one, d_tn, sp.npno, impl_->d_qk_t1_ji_s2[slot].get(), sp.nlmo, &one, impl_->d_qa_t1_ji_s2[slot].get(), sp.npno));
                }

                if (packed_h) {
                    dim3 sgrid(static_cast<unsigned int>(nq), static_cast<unsigned int>((sp.npno + 31) / 32), 1);
                    dim3 sblk(32, 4, 1);
                    ccsd_qab_tri_symv_kernel<<<sgrid, sblk, 0, stream_handle>>>(
                        nq, sp.npno, sp.off_diag ? 1 : 0, impl_->d_qab_s2[slot].get(), d_ti, d_tj,
                        impl_->d_qa_t1_s2[slot].get(), sp.off_diag ? impl_->d_qa_t1_ji_s2[slot].get() : nullptr);
                    CHECK_CUDA(cudaGetLastError());
                } else {
                    CHECK_CUBLAS(cublasDgemv(
                        cublas_handle, CUBLAS_OP_T, sp.npno, nq * sp.npno,
                        &one, impl_->d_qab_s2[slot].get(), sp.npno, d_ti, 1, &one, impl_->d_qa_t1_s2[slot].get(), 1));
                    if (sp.off_diag) {
                        CHECK_CUBLAS(cublasDgemv(
                            cublas_handle, CUBLAS_OP_T, sp.npno, nq * sp.npno,
                            &one, impl_->d_qab_s2[slot].get(), sp.npno, d_tj, 1, &one, impl_->d_qa_t1_ji_s2[slot].get(), 1));
                    }
                }

                CHECK_CUDA(cudaMemcpyAsync(impl_->h_qk_s2[slot].get(), impl_->d_qk_t1_s2[slot].get(), io_el * sizeof(double),
                                           cudaMemcpyDeviceToHost, stream_handle));
                CHECK_CUDA(cudaMemcpyAsync(impl_->h_qa_s2[slot].get(), impl_->d_qa_t1_s2[slot].get(), iv_el * sizeof(double),
                                           cudaMemcpyDeviceToHost, stream_handle));
                if (sp.off_diag) {
                    CHECK_CUDA(cudaMemcpyAsync(impl_->h_qk_ji_s2[slot].get(), impl_->d_qk_t1_ji_s2[slot].get(), io_el * sizeof(double),
                                               cudaMemcpyDeviceToHost, stream_handle));
                    CHECK_CUDA(cudaMemcpyAsync(impl_->h_qa_ji_s2[slot].get(), impl_->d_qa_t1_ji_s2[slot].get(), iv_el * sizeof(double),
                                               cudaMemcpyDeviceToHost, stream_handle));
                }
                CHECK_CUDA(cudaEventRecord(impl_->ev_comp_done[slot], stream_handle));

                pend[slot].active = true;
                pend[slot].off_diag = sp.off_diag;
                pend[slot].io_el = io_el;
                pend[slot].iv_el = iv_el;
                pend[slot].qk_ij_dst = impl_->h_qk_t1_dev.data() + sp.host_qk_ij_off + static_cast<size_t>(q0) * n_io_q;
                pend[slot].qa_ij_dst = impl_->h_qa_t1_dev.data() + sp.host_qa_ij_off + static_cast<size_t>(q0) * n_iv_q;
                pend[slot].qk_ji_dst = sp.off_diag ? (impl_->h_qk_t1_dev.data() + sp.host_qk_ji_off + static_cast<size_t>(q0) * n_io_q) : nullptr;
                pend[slot].qa_ji_dst = sp.off_diag ? (impl_->h_qa_t1_dev.data() + sp.host_qa_ji_off + static_cast<size_t>(q0) * n_iv_q) : nullptr;
                slot ^= 1;
            }
        }
        flush_slot(0);
        flush_slot(1);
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
    if (impl_->n_host_q_pairs > 0 && !impl_->host_q_packed &&
        (!host_q || !host_q->Qma_ij || !host_q->Qab_ij || !host_q->i_Qk_ij || !host_q->i_Qa_ij)) {
        throw PSIEXCEPTION("DLPNO cuEST LCCSD: host Q-tensor references missing for streamed t1_fock_q_terms_device.");
    }
    impl_->ensure_lccsd_static();

    if (impl_->tot_fkc > 0) impl_->d_Fkc_all.ensure(impl_->tot_fkc, "CCSD d_Fkc_all");
    if (impl_->tot_fab > 0) impl_->d_Fab_all.ensure(impl_->tot_fab, "CCSD d_Fab_all");
    if (impl_->tot_fai > 0) impl_->d_Fai_all.ensure(impl_->tot_fai, "CCSD d_Fai_all");

    const double one = 1.0, two = 2.0, zero = 0.0, minus_one = -1.0;

    auto init_fock_outputs = [&]() {
        if (impl_->tot_fkc > 0) {
            if (impl_->has_bare_fock) {
                CHECK_CUDA(cudaMemcpyAsync(impl_->d_Fkc_all.get(), impl_->d_Fkc_bare.get(),
                                           impl_->tot_fkc * sizeof(double), cudaMemcpyDeviceToDevice, stream_handle));
            } else {
                CHECK_CUDA(cudaMemsetAsync(impl_->d_Fkc_all.get(), 0, impl_->tot_fkc * sizeof(double), stream_handle));
            }
        }
        if (impl_->tot_fab > 0) {
            ccsd_init_fab_diag_batch_kernel<<<static_cast<unsigned int>(impl_->strong_pairs.size()), 128, 0, stream_handle>>>(
                static_cast<int>(impl_->strong_pairs.size()), impl_->d_fab_spans.get(),
                impl_->d_e_pno_strong.get(), impl_->d_Fab_all.get());
            CHECK_CUDA(cudaGetLastError());
        }
        if (impl_->tot_fai > 0) {
            if (impl_->has_bare_fock) {
                CHECK_CUDA(cudaMemcpyAsync(impl_->d_Fai_all.get(), impl_->d_Fai_bare.get(),
                                           impl_->tot_fai * sizeof(double), cudaMemcpyDeviceToDevice, stream_handle));
            } else {
                CHECK_CUDA(cudaMemsetAsync(impl_->d_Fai_all.get(), 0, impl_->tot_fai * sizeof(double), stream_handle));
            }
        }
    };

    if (impl_->q_any_gpu) {
        const bool use_ms = (impl_->q_streams.n_streams > 0);
        const size_t scratch_doubles = use_ms ? impl_->q_stream_scratch_doubles : impl_->gpu_single_scratch_doubles;
        impl_->g_t1_fock.run(stream_handle, d_T_n_all, nullptr, use_ms, [&]() {
            init_fock_outputs();
            if (use_ms) impl_->q_streams.fork_from(stream_handle);
            const size_t n_ord = impl_->q_pair_order.size();
            for (size_t oi = 0; oi < n_ord; ++oi) {
                const auto& sp = impl_->strong_pairs[impl_->q_pair_order[oi]];
                if (sp.naux == 0 || sp.nlmo == 0 || sp.npno == 0) continue;

                const int sid = use_ms ? static_cast<int>(oi % impl_->q_streams.n_streams) : 0;
                cudaStream_t s = use_ms ? impl_->q_streams.streams[sid] : stream_handle;
                cublasHandle_t h = use_ms ? impl_->q_streams.handles[sid] : cublas_handle;
                double* d_gam = use_ms ? (impl_->d_q_pool.get() + static_cast<size_t>(sid) * impl_->q_slot_doubles) : impl_->d_Gamma.get();
                double* d_z = use_ms ? (d_gam + impl_->q_off_z) : impl_->d_Z.get();
                double* d_zp = use_ms ? (d_gam + impl_->q_off_zp) : impl_->d_Zp.get();
                double* d_w = use_ms ? (d_gam + impl_->q_off_w) : impl_->d_W.get();
                double* d_wp = use_ms ? (d_gam + impl_->q_off_wp) : impl_->d_Wp.get();
                double* d_qab_u = use_ms ? (d_gam + impl_->q_off_qab) : impl_->d_Qab_u.get();

                const size_t ov_row = static_cast<size_t>(sp.nlmo) * static_cast<size_t>(sp.npno);
                const size_t vv_row = static_cast<size_t>(sp.npno) * static_cast<size_t>(sp.npno);
                const size_t vv_tri = ccsd_tri_size(sp.npno);
                const size_t oo_row = static_cast<size_t>(sp.nlmo) * static_cast<size_t>(sp.nlmo);
                const size_t per_q = 2 * oo_row + 2 * ov_row + vv_row + 1;
                const int nq_max = static_cast<int>(std::max<size_t>(1, std::min<size_t>(sp.naux, scratch_doubles / std::max<size_t>(1, per_q))));

                const double* d_t = d_T_n_all + pair_tn_off[sp.ij];
                double* d_fkc = impl_->d_Fkc_all.get() + sp.fkc_off;
                double* d_fab = impl_->d_Fab_all.get() + sp.fab_off;
                double* d_fai = (!sp.off_diag) ? (impl_->d_Fai_all.get() + sp.fai_off) : nullptr;

                for (int q0 = 0; q0 < sp.naux; q0 += nq_max) {
                    const int nq = std::min(nq_max, sp.naux - q0);
                    const int ldp = nq * sp.nlmo;
                    const double* d_Ms = impl_->d_Qma.get() + sp.qma_off + static_cast<size_t>(q0) * ov_row;
                    const double* d_Bs_tri = impl_->d_Qab.get() + sp.qab_off + static_cast<size_t>(q0) * vv_tri;
                    const double* d_Qia = (!sp.off_diag) ? (impl_->d_i_Qa.get() + sp.qa_ij_off + static_cast<size_t>(q0) * sp.npno) : nullptr;
                    const double* d_Qik = (!sp.off_diag) ? (impl_->d_i_Qk.get() + sp.qk_ij_off + static_cast<size_t>(q0) * sp.nlmo) : nullptr;

                    // Unpack active q-tile [nq, vv_tri] -> [nq, npno, npno] into per-stream scratch.
                    ccsd_unpack_sym_tri_kernel<<<dim3(static_cast<unsigned int>(nq), static_cast<unsigned int>(sp.npno), 1), 64, 0, s>>>(
                        nq, sp.npno, d_Bs_tri, d_qab_u);
                    CHECK_CUDA(cudaGetLastError());

                    CHECK_CUBLAS(cublasDgemv(h, CUBLAS_OP_T, static_cast<int>(ov_row), nq, &one, d_Ms, static_cast<int>(ov_row), d_t, 1, &zero, d_gam, 1));
                    CHECK_CUBLAS(cublasDgemv(h, CUBLAS_OP_N, static_cast<int>(ov_row), nq, &two, d_Ms, static_cast<int>(ov_row), d_gam, 1, &one, d_fkc, 1));
                    CHECK_CUBLAS(cublasDgemv(h, CUBLAS_OP_N, static_cast<int>(vv_row), nq, &two, d_qab_u, static_cast<int>(vv_row), d_gam, 1, &one, d_fab, 1));

                    CHECK_CUBLAS(cublasDgemm(h, CUBLAS_OP_T, CUBLAS_OP_N, sp.nlmo, nq * sp.nlmo, sp.npno, &one, d_t, sp.npno, d_Ms, sp.npno, &zero, d_z, sp.nlmo));
                    CHECK_CUBLAS(cublasDgemm(h, CUBLAS_OP_T, CUBLAS_OP_N, sp.nlmo, nq * sp.npno, sp.npno, &one, d_t, sp.npno, d_qab_u, sp.npno, &zero, d_w, sp.nlmo));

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
        init_fock_outputs();
    }

    if (impl_->n_host_q_pairs > 0) {
        const bool packed_h = impl_->host_q_packed;
        const auto* Qma_ij = packed_h ? nullptr : host_q->Qma_ij;
        const auto* Qab_ij = packed_h ? nullptr : host_q->Qab_ij;
        const auto* i_Qk_ij = packed_h ? nullptr : host_q->i_Qk_ij;
        const auto* i_Qa_ij = packed_h ? nullptr : host_q->i_Qa_ij;
        const size_t scratch_doubles = impl_->host_stream_scratch_doubles;

        bool armed[2] = {false, false};
        int slot = 0;
        for (int sidx : impl_->host_pair_order) {
            const auto& sp = impl_->strong_pairs[sidx];
            if (sp.naux == 0 || sp.nlmo == 0 || sp.npno == 0) continue;

            const size_t ov_row = static_cast<size_t>(sp.nlmo) * static_cast<size_t>(sp.npno);
            const size_t vv_row = static_cast<size_t>(sp.npno) * static_cast<size_t>(sp.npno);
            const size_t vv_s_row = packed_h ? ccsd_tri_size(sp.npno) : vv_row;
            const size_t oo_row = static_cast<size_t>(sp.nlmo) * static_cast<size_t>(sp.nlmo);
            const size_t per_q = 2 * oo_row + 2 * ov_row + 1 + (packed_h ? vv_row : 0) +
                                 2 * (ov_row + vv_s_row + (!sp.off_diag ? (static_cast<size_t>(sp.nlmo) + sp.npno) : 0));
            const int nq_max = static_cast<int>(std::max<size_t>(1, std::min<size_t>(sp.naux, scratch_doubles / std::max<size_t>(1, per_q))));

            SharedMatrix qia_disk =
                (!packed_h && host_q->write_qia_pno) ? Impl::load_qia_disk(sp.ij, sp.naux, sp.nlmo, sp.npno, host_q->psio) : nullptr;
            SharedMatrix qab_disk =
                (!packed_h && host_q->write_qab_pno) ? Impl::load_qab_disk(sp.ij, sp.naux, sp.npno, host_q->psio) : nullptr;

            const double* d_t = d_T_n_all + pair_tn_off[sp.ij];
            double* d_fkc = impl_->d_Fkc_all.get() + sp.fkc_off;
            double* d_fab = impl_->d_Fab_all.get() + sp.fab_off;
            double* d_fai = (!sp.off_diag) ? (impl_->d_Fai_all.get() + sp.fai_off) : nullptr;

            for (int q0 = 0; q0 < sp.naux; q0 += nq_max) {
                const int nq = std::min(nq_max, sp.naux - q0);
                const int ldp = nq * sp.nlmo;
                if (armed[slot]) {
                    CHECK_CUDA(cudaEventSynchronize(impl_->ev_comp_done[slot]));
                }
                impl_->stage_qma_tile_slot(slot, sp, q0, nq, Qma_ij, qia_disk, impl_->stream_h2d);
                impl_->stage_qab_tile_slot(slot, sp, q0, nq, Qab_ij, qab_disk, impl_->stream_h2d);
                const double* d_Qia = nullptr;
                const double* d_Qik = nullptr;
                if (!sp.off_diag) {
                    const size_t io_el = static_cast<size_t>(nq) * sp.nlmo;
                    const size_t iv_el = static_cast<size_t>(nq) * sp.npno;
                    impl_->h_qk_s2[slot].ensure(io_el, "CCSD dev-fock h_qk_s2");
                    impl_->h_qa_s2[slot].ensure(iv_el, "CCSD dev-fock h_qa_s2");
                    impl_->d_qk_s2[slot].ensure(io_el, "CCSD dev-fock d_qk_s2");
                    impl_->d_qa_s2[slot].ensure(iv_el, "CCSD dev-fock d_qa_s2");
                    const double* src_qk = packed_h ? (impl_->h_i_Qk_slab.get() + sp.host_qk_ij_off + static_cast<size_t>(q0) * sp.nlmo)
                                                    : (*i_Qk_ij)[sp.ij]->pointer()[q0];
                    const double* src_qa = packed_h ? (impl_->h_i_Qa_slab.get() + sp.host_qa_ij_off + static_cast<size_t>(q0) * sp.npno)
                                                    : (*i_Qa_ij)[sp.ij]->pointer()[q0];
                    std::memcpy(impl_->h_qk_s2[slot].get(), src_qk, io_el * sizeof(double));
                    std::memcpy(impl_->h_qa_s2[slot].get(), src_qa, iv_el * sizeof(double));
                    CHECK_CUDA(cudaMemcpyAsync(impl_->d_qk_s2[slot].get(), impl_->h_qk_s2[slot].get(), io_el * sizeof(double),
                                               cudaMemcpyHostToDevice, impl_->stream_h2d));
                    CHECK_CUDA(cudaMemcpyAsync(impl_->d_qa_s2[slot].get(), impl_->h_qa_s2[slot].get(), iv_el * sizeof(double),
                                               cudaMemcpyHostToDevice, impl_->stream_h2d));
                    d_Qik = impl_->d_qk_s2[slot].get();
                    d_Qia = impl_->d_qa_s2[slot].get();
                }

                CHECK_CUDA(cudaEventRecord(impl_->ev_h2d_done[slot], impl_->stream_h2d));
                CHECK_CUDA(cudaStreamWaitEvent(stream_handle, impl_->ev_h2d_done[slot], 0));

                const double* d_Ms = impl_->d_qma_s2[slot].get();
                const double* d_Bs = impl_->d_qab_s2[slot].get();
                if (packed_h) {
                    impl_->d_Qab_u.ensure(static_cast<size_t>(nq) * vv_row, "CCSD d_Qab_u");
                    ccsd_unpack_sym_tri_kernel<<<dim3(static_cast<unsigned int>(nq), static_cast<unsigned int>(sp.npno), 1), 64, 0, stream_handle>>>(
                        nq, sp.npno, impl_->d_qab_s2[slot].get(), impl_->d_Qab_u.get());
                    CHECK_CUDA(cudaGetLastError());
                    d_Bs = impl_->d_Qab_u.get();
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
                CHECK_CUDA(cudaEventRecord(impl_->ev_comp_done[slot], stream_handle));
                armed[slot] = true;
                slot ^= 1;
            }
        }
        for (int b = 0; b < 2; ++b) {
            if (armed[b]) CHECK_CUDA(cudaEventSynchronize(impl_->ev_comp_done[b]));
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
    if (impl_->n_host_q_pairs > 0 && !impl_->host_q_packed && (!host_q || !host_q->Qma_ij)) {
        throw PSIEXCEPTION("DLPNO cuEST LCCSD: host Q-tensor references missing for streamed compute_beta_device.");
    }
    impl_->ensure_lccsd_static();

    if (impl_->tot_beta > 0) impl_->d_beta_all.ensure(impl_->tot_beta, "CCSD d_beta_all");

    const double one = 1.0, zero = 0.0;
    if (impl_->q_any_gpu) {
        const bool use_ms = (impl_->q_streams.n_streams > 0);
        const size_t scratch_doubles = use_ms ? impl_->q_stream_scratch_doubles : impl_->gpu_single_scratch_doubles;
        impl_->g_beta.run(stream_handle, d_T2_all, nullptr, use_ms, [&]() {
            if (impl_->tot_beta > 0) {
                CHECK_CUDA(cudaMemsetAsync(impl_->d_beta_all.get(), 0, impl_->tot_beta * sizeof(double), stream_handle));
            }
            if (use_ms) impl_->q_streams.fork_from(stream_handle);
            const size_t n_ord = impl_->q_pair_order.size();
            for (size_t oi = 0; oi < n_ord; ++oi) {
                const auto& sp = impl_->strong_pairs[impl_->q_pair_order[oi]];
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
                    const double* d_qma = impl_->d_Qma.get() + sp.qma_off + static_cast<size_t>(q0) * ov_row;
                    ccsd_pack_q_outer_to_row_outer_kernel<<<dim3(static_cast<unsigned int>(nq), static_cast<unsigned int>(sp.nlmo), 1), 128, 0, s>>>(nq, sp.nlmo, sp.npno, d_qma, d_x);
                    CHECK_CUDA(cudaGetLastError());
                    CHECK_CUBLAS(cublasDgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, sp.npno, sp.nlmo * nq, sp.npno, &one, d_tij, sp.npno, d_x, sp.npno, &zero, d_y, sp.npno));
                    CHECK_CUBLAS(cublasDgemm(h, CUBLAS_OP_T, CUBLAS_OP_N, sp.nlmo, sp.nlmo, ld, &one, d_x, ld, d_y, ld, &one, d_beta, sp.nlmo));
                }
            }
            if (use_ms) impl_->q_streams.join_to(stream_handle);
        });
    } else if (impl_->tot_beta > 0) {
        CHECK_CUDA(cudaMemsetAsync(impl_->d_beta_all.get(), 0, impl_->tot_beta * sizeof(double), stream_handle));
    }

    if (impl_->n_host_q_pairs > 0) {
        const bool packed_h = impl_->host_q_packed;
        const auto* Qma_ij = packed_h ? nullptr : host_q->Qma_ij;
        const size_t scratch_doubles = impl_->host_stream_scratch_doubles;

        bool armed[2] = {false, false};
        int slot = 0;
        for (int sidx : impl_->host_pair_order) {
            const auto& sp = impl_->strong_pairs[sidx];
            if (sp.naux == 0 || sp.nlmo == 0) continue;
            double* d_beta = impl_->d_beta_all.get() + sp.beta_off;
            SharedMatrix qia_disk =
                (!packed_h && sp.npno > 0 && host_q->write_qia_pno) ? Impl::load_qia_disk(sp.ij, sp.naux, sp.nlmo, sp.npno, host_q->psio) : nullptr;
            const size_t ov_row = static_cast<size_t>(sp.nlmo) * static_cast<size_t>(sp.npno);
            const size_t per_q = 2 * ov_row + 2 * (ov_row + static_cast<size_t>(sp.off_diag ? 2 : 1) * sp.nlmo);
            const int nq_max = static_cast<int>(std::max<size_t>(1, std::min<size_t>(sp.naux, scratch_doubles / std::max<size_t>(1, per_q))));
            const double* d_tij = (sp.npno > 0) ? (d_T2_all + pair_t2_off[sp.ij]) : nullptr;

            for (int q0 = 0; q0 < sp.naux; q0 += nq_max) {
                const int nq = std::min(nq_max, sp.naux - q0);
                const size_t io_el = static_cast<size_t>(nq) * sp.nlmo;
                if (armed[slot]) {
                    CHECK_CUDA(cudaEventSynchronize(impl_->ev_comp_done[slot]));
                }
                impl_->h_qk_s2[slot].ensure(io_el, "CCSD dev-beta h_qk_s2");
                impl_->d_qk_s2[slot].ensure(io_el, "CCSD dev-beta d_qk_s2");
                std::memcpy(impl_->h_qk_s2[slot].get(),
                            impl_->h_qk_t1_dev.data() + sp.host_qk_ij_off + static_cast<size_t>(q0) * sp.nlmo,
                            io_el * sizeof(double));
                CHECK_CUDA(cudaMemcpyAsync(impl_->d_qk_s2[slot].get(), impl_->h_qk_s2[slot].get(), io_el * sizeof(double),
                                           cudaMemcpyHostToDevice, impl_->stream_h2d));
                const double* d_qk_ji = impl_->d_qk_s2[slot].get();
                if (sp.off_diag) {
                    impl_->h_qk_ji_s2[slot].ensure(io_el, "CCSD dev-beta h_qk_ji_s2");
                    impl_->d_qk_ji_s2[slot].ensure(io_el, "CCSD dev-beta d_qk_ji_s2");
                    std::memcpy(impl_->h_qk_ji_s2[slot].get(),
                                impl_->h_qk_t1_dev.data() + sp.host_qk_ji_off + static_cast<size_t>(q0) * sp.nlmo,
                                io_el * sizeof(double));
                    CHECK_CUDA(cudaMemcpyAsync(impl_->d_qk_ji_s2[slot].get(), impl_->h_qk_ji_s2[slot].get(), io_el * sizeof(double),
                                               cudaMemcpyHostToDevice, impl_->stream_h2d));
                    d_qk_ji = impl_->d_qk_ji_s2[slot].get();
                }
                if (sp.npno > 0) {
                    impl_->stage_qma_tile_slot(slot, sp, q0, nq, Qma_ij, qia_disk, impl_->stream_h2d);
                }
                CHECK_CUDA(cudaEventRecord(impl_->ev_h2d_done[slot], impl_->stream_h2d));
                CHECK_CUDA(cudaStreamWaitEvent(stream_handle, impl_->ev_h2d_done[slot], 0));

                CHECK_CUBLAS(cublasDgemm(cublas_handle, CUBLAS_OP_N, CUBLAS_OP_T, sp.nlmo, sp.nlmo, nq, &one, d_qk_ji, sp.nlmo, impl_->d_qk_s2[slot].get(), sp.nlmo, &one, d_beta, sp.nlmo));

                if (sp.npno > 0) {
                    const int ld = nq * sp.npno;
                    const size_t xy_el = static_cast<size_t>(sp.nlmo) * static_cast<size_t>(ld);
                    impl_->d_X.ensure(xy_el, "CCSD dev-beta d_X");
                    impl_->d_Y.ensure(xy_el, "CCSD dev-beta d_Y");

                    ccsd_pack_q_outer_to_row_outer_kernel<<<dim3(static_cast<unsigned int>(nq), static_cast<unsigned int>(sp.nlmo), 1), 128, 0, stream_handle>>>(nq, sp.nlmo, sp.npno, impl_->d_qma_s2[slot].get(), impl_->d_X.get());
                    CHECK_CUDA(cudaGetLastError());

                    CHECK_CUBLAS(cublasDgemm(cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N, sp.npno, sp.nlmo * nq, sp.npno, &one, d_tij, sp.npno, impl_->d_X.get(), sp.npno, &zero, impl_->d_Y.get(), sp.npno));
                    CHECK_CUBLAS(cublasDgemm(cublas_handle, CUBLAS_OP_T, CUBLAS_OP_N, sp.nlmo, sp.nlmo, ld, &one, impl_->d_X.get(), ld, impl_->d_Y.get(), ld, &one, d_beta, sp.nlmo));
                }
                CHECK_CUDA(cudaEventRecord(impl_->ev_comp_done[slot], stream_handle));
                armed[slot] = true;
                slot ^= 1;
            }
        }
        for (int b = 0; b < 2; ++b) {
            if (armed[b]) CHECK_CUDA(cudaEventSynchronize(impl_->ev_comp_done[b]));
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
    if (impl_->n_host_q_pairs > 0 && !impl_->host_q_packed && (!host_q || !host_q->Qma_ij || !host_q->Qab_ij)) {
        throw PSIEXCEPTION("DLPNO cuEST LCCSD: host Q-tensor references missing for streamed compute_K_and_A_device.");
    }
    impl_->ensure_lccsd_static();

    if (impl_->tot_ka > 0) impl_->d_KA_all.ensure(impl_->tot_ka, "CCSD d_KA_all");

    const double one = 1.0, zero = 0.0, minus_one = -1.0;
    if (impl_->q_any_gpu) {
        const bool use_ms = (impl_->q_streams.n_streams > 0);
        const size_t scratch_doubles = use_ms ? impl_->q_stream_scratch_doubles : impl_->gpu_single_scratch_doubles;
        impl_->g_ka.run(stream_handle, d_T_n_all, d_T2_all, use_ms, [&]() {
            if (impl_->tot_ka > 0) {
                CHECK_CUDA(cudaMemsetAsync(impl_->d_KA_all.get(), 0, impl_->tot_ka * sizeof(double), stream_handle));
            }
            if (use_ms) impl_->q_streams.fork_from(stream_handle);
            const size_t n_ord = impl_->q_pair_order.size();
            for (size_t oi = 0; oi < n_ord; ++oi) {
                const auto& sp = impl_->strong_pairs[impl_->q_pair_order[oi]];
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
                const size_t vv_tri = ccsd_tri_size(sp.npno);

                const double* d_qa_ij = impl_->d_i_Qa_t1.get() + sp.qa_ij_off;
                const double* d_qa_ji = impl_->d_i_Qa_t1.get() + sp.qa_ji_off;
                CHECK_CUBLAS(cublasDgemm(h, CUBLAS_OP_N, CUBLAS_OP_T, sp.npno, sp.npno, sp.naux, &one, d_qa_ji, sp.npno, d_qa_ij, sp.npno, &zero, d_ka, sp.npno));

                const size_t per_q = 2 * vv_row + ov_row;
                const int nq_max = static_cast<int>(std::max<size_t>(1, std::min<size_t>(sp.naux, scratch_doubles / std::max<size_t>(1, per_q))));
                for (int q0 = 0; q0 < sp.naux; q0 += nq_max) {
                    const int nq = std::min(nq_max, sp.naux - q0);
                    const int ld = nq * sp.npno;
                    const double* d_qab_tri = impl_->d_Qab.get() + sp.qab_off + static_cast<size_t>(q0) * vv_tri;
                    // Fused packed upper-tri unpack + row-outer transpose directly into d_x!
                    ccsd_unpack_sym_tri_to_row_outer_kernel<<<dim3(static_cast<unsigned int>(nq), static_cast<unsigned int>(sp.npno), 1), 64, 0, s>>>(
                        nq, sp.npno, d_qab_tri, d_x);
                    CHECK_CUDA(cudaGetLastError());

                    if (sp.nlmo > 0) {
                        const double* d_qma = impl_->d_Qma.get() + sp.qma_off + static_cast<size_t>(q0) * ov_row;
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
    } else if (impl_->tot_ka > 0) {
        CHECK_CUDA(cudaMemsetAsync(impl_->d_KA_all.get(), 0, impl_->tot_ka * sizeof(double), stream_handle));
    }

    if (impl_->n_host_q_pairs > 0) {
        const bool packed_h = impl_->host_q_packed;
        const auto* Qma_ij = packed_h ? nullptr : host_q->Qma_ij;
        const auto* Qab_ij = packed_h ? nullptr : host_q->Qab_ij;
        const size_t scratch_doubles = impl_->host_stream_scratch_doubles;

        bool armed[2] = {false, false};
        int slot = 0;
        for (int sidx : impl_->host_pair_order) {
            const auto& sp = impl_->strong_pairs[sidx];
            if (sp.naux == 0 || sp.npno == 0) continue;
            double* d_ka = impl_->d_KA_all.get() + sp.ka_off;
            const double* d_tn = d_T_n_all + pair_tn_off[sp.ij];
            const double* d_tij = d_T2_all + pair_t2_off[sp.ij];
            const size_t ov_row = static_cast<size_t>(sp.nlmo) * static_cast<size_t>(sp.npno);
            const size_t vv_row = static_cast<size_t>(sp.npno) * static_cast<size_t>(sp.npno);
            const size_t vv_s_row = packed_h ? ccsd_tri_size(sp.npno) : vv_row;
            SharedMatrix qia_disk =
                (!packed_h && sp.nlmo > 0 && host_q->write_qia_pno) ? Impl::load_qia_disk(sp.ij, sp.naux, sp.nlmo, sp.npno, host_q->psio) : nullptr;
            SharedMatrix qab_disk =
                (!packed_h && host_q->write_qab_pno) ? Impl::load_qab_disk(sp.ij, sp.naux, sp.npno, host_q->psio) : nullptr;
            const size_t per_q = 2 * vv_row + ov_row + 2 * (vv_s_row + ov_row + static_cast<size_t>(sp.off_diag ? 2 : 1) * sp.npno);
            const int nq_max = static_cast<int>(std::max<size_t>(1, std::min<size_t>(sp.naux, scratch_doubles / std::max<size_t>(1, per_q))));

            for (int q0 = 0; q0 < sp.naux; q0 += nq_max) {
                const int nq = std::min(nq_max, sp.naux - q0);
                const int ld = nq * sp.npno;
                const size_t iv_el = static_cast<size_t>(nq) * sp.npno;
                const size_t xy_el = static_cast<size_t>(sp.npno) * static_cast<size_t>(ld);
                const size_t m_el = static_cast<size_t>(sp.nlmo) * static_cast<size_t>(ld);
                if (armed[slot]) {
                    CHECK_CUDA(cudaEventSynchronize(impl_->ev_comp_done[slot]));
                }

                impl_->h_qa_s2[slot].ensure(iv_el, "CCSD dev-KA h_qa_s2");
                impl_->d_qa_s2[slot].ensure(iv_el, "CCSD dev-KA d_qa_s2");
                std::memcpy(impl_->h_qa_s2[slot].get(),
                            impl_->h_qa_t1_dev.data() + sp.host_qa_ij_off + static_cast<size_t>(q0) * sp.npno,
                            iv_el * sizeof(double));
                CHECK_CUDA(cudaMemcpyAsync(impl_->d_qa_s2[slot].get(), impl_->h_qa_s2[slot].get(), iv_el * sizeof(double),
                                           cudaMemcpyHostToDevice, impl_->stream_h2d));
                const double* d_qa_ji = impl_->d_qa_s2[slot].get();
                if (sp.off_diag) {
                    impl_->h_qa_ji_s2[slot].ensure(iv_el, "CCSD dev-KA h_qa_ji_s2");
                    impl_->d_qa_ji_s2[slot].ensure(iv_el, "CCSD dev-KA d_qa_ji_s2");
                    std::memcpy(impl_->h_qa_ji_s2[slot].get(),
                                impl_->h_qa_t1_dev.data() + sp.host_qa_ji_off + static_cast<size_t>(q0) * sp.npno,
                                iv_el * sizeof(double));
                    CHECK_CUDA(cudaMemcpyAsync(impl_->d_qa_ji_s2[slot].get(), impl_->h_qa_ji_s2[slot].get(), iv_el * sizeof(double),
                                               cudaMemcpyHostToDevice, impl_->stream_h2d));
                    d_qa_ji = impl_->d_qa_ji_s2[slot].get();
                }

                impl_->stage_qab_tile_slot(slot, sp, q0, nq, Qab_ij, qab_disk, impl_->stream_h2d);
                if (sp.nlmo > 0) {
                    impl_->stage_qma_tile_slot(slot, sp, q0, nq, Qma_ij, qia_disk, impl_->stream_h2d);
                }

                CHECK_CUDA(cudaEventRecord(impl_->ev_h2d_done[slot], impl_->stream_h2d));
                CHECK_CUDA(cudaStreamWaitEvent(stream_handle, impl_->ev_h2d_done[slot], 0));

                CHECK_CUBLAS(cublasDgemm(cublas_handle, CUBLAS_OP_N, CUBLAS_OP_T, sp.npno, sp.npno, nq, &one, d_qa_ji, sp.npno, impl_->d_qa_s2[slot].get(), sp.npno, &one, d_ka, sp.npno));

                impl_->d_X.ensure(xy_el, "CCSD dev-KA d_X");
                impl_->d_Y.ensure(xy_el, "CCSD dev-KA d_Y");

                if (packed_h) {
                    ccsd_unpack_sym_tri_to_row_outer_kernel<<<dim3(static_cast<unsigned int>(nq), static_cast<unsigned int>(sp.npno), 1), 64, 0, stream_handle>>>(
                        nq, sp.npno, impl_->d_qab_s2[slot].get(), impl_->d_X.get());
                } else {
                    ccsd_pack_q_outer_to_row_outer_kernel<<<dim3(static_cast<unsigned int>(nq), static_cast<unsigned int>(sp.npno), 1), 128, 0, stream_handle>>>(
                        nq, sp.npno, sp.npno, impl_->d_qab_s2[slot].get(), impl_->d_X.get());
                }
                CHECK_CUDA(cudaGetLastError());

                if (sp.nlmo > 0) {
                    impl_->d_M.ensure(m_el, "CCSD dev-KA d_M");
                    ccsd_pack_q_outer_to_row_outer_kernel<<<dim3(static_cast<unsigned int>(nq), static_cast<unsigned int>(sp.nlmo), 1), 128, 0, stream_handle>>>(nq, sp.nlmo, sp.npno, impl_->d_qma_s2[slot].get(), impl_->d_M.get());
                    CHECK_CUDA(cudaGetLastError());

                    CHECK_CUBLAS(cublasDgemm(cublas_handle, CUBLAS_OP_N, CUBLAS_OP_T, ld, sp.npno, sp.nlmo, &minus_one, impl_->d_M.get(), ld, d_tn, sp.npno, &one, impl_->d_X.get(), ld));
                }

                CHECK_CUBLAS(cublasDgemm(cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N, sp.npno, sp.npno * nq, sp.npno, &one, d_tij, sp.npno, impl_->d_X.get(), sp.npno, &zero, impl_->d_Y.get(), sp.npno));
                CHECK_CUBLAS(cublasDgemm(cublas_handle, CUBLAS_OP_T, CUBLAS_OP_N, sp.npno, sp.npno, ld, &one, impl_->d_X.get(), ld, impl_->d_Y.get(), ld, &one, d_ka, sp.npno));

                CHECK_CUDA(cudaEventRecord(impl_->ev_comp_done[slot], stream_handle));
                armed[slot] = true;
                slot ^= 1;
            }
        }
        for (int b = 0; b < 2; ++b) {
            if (armed[b]) CHECK_CUDA(cudaEventSynchronize(impl_->ev_comp_done[b]));
        }
    }

    out_d_KA_all = impl_->d_KA_all.get();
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

    if (impl_->q_any_gpu) {
        if (impl_->tot_qk > 0) {
            CHECK_CUDA(cudaMemcpyAsync(impl_->d_i_Qk_t1.get(), impl_->d_i_Qk.get(),
                                       impl_->tot_qk * sizeof(double), cudaMemcpyDeviceToDevice, stream_handle));
        }
        if (impl_->tot_qa > 0) {
            CHECK_CUDA(cudaMemcpyAsync(impl_->d_i_Qa_t1.get(), impl_->d_i_Qa.get(),
                                       impl_->tot_qa * sizeof(double), cudaMemcpyDeviceToDevice, stream_handle));
        }

        for (const auto& sp : impl_->strong_pairs) {
            if (!sp.q_on_gpu || sp.naux == 0 || sp.nlmo == 0 || sp.npno == 0) continue;
            const double* d_qma = impl_->d_Qma.get() + sp.qma_off;
            const double* d_qab_tri = impl_->d_Qab.get() + sp.qab_off;
            const double* d_tn = impl_->d_T_n_all.get() + sp.tn_off;
            const double* d_ti = d_tn + static_cast<size_t>(sp.i_ij) * sp.npno;
            const double* d_tj = sp.off_diag ? (d_tn + static_cast<size_t>(sp.j_ij) * sp.npno) : nullptr;
            double* d_qk_ij = impl_->d_i_Qk_t1.get() + sp.qk_ij_off;
            double* d_qa_ij = impl_->d_i_Qa_t1.get() + sp.qa_ij_off;
            double* d_qa_ji = sp.off_diag ? (impl_->d_i_Qa_t1.get() + sp.qa_ji_off) : nullptr;

            CHECK_CUBLAS(cublasDgemv(
                cublas_handle, CUBLAS_OP_T, sp.npno, sp.naux * sp.nlmo,
                &one, d_qma, sp.npno, d_ti, 1, &one, d_qk_ij, 1));
            CHECK_CUBLAS(cublasDgemm(
                cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N,
                sp.npno, sp.naux, sp.nlmo,
                &minus_one, d_tn, sp.npno, d_qk_ij, sp.nlmo, &one, d_qa_ij, sp.npno));

            if (sp.off_diag) {
                double* d_qk_ji = impl_->d_i_Qk_t1.get() + sp.qk_ji_off;
                CHECK_CUBLAS(cublasDgemv(
                    cublas_handle, CUBLAS_OP_T, sp.npno, sp.naux * sp.nlmo,
                    &one, d_qma, sp.npno, d_tj, 1, &one, d_qk_ji, 1));
                CHECK_CUBLAS(cublasDgemm(
                    cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N,
                    sp.npno, sp.naux, sp.nlmo,
                    &minus_one, d_tn, sp.npno, d_qk_ji, sp.nlmo, &one, d_qa_ji, sp.npno));
            }
            dim3 sgrid(static_cast<unsigned int>(sp.naux), static_cast<unsigned int>((sp.npno + 31) / 32), 1);
            dim3 sblk(32, 4, 1);
            ccsd_qab_tri_symv_kernel<<<sgrid, sblk, 0, stream_handle>>>(
                sp.naux, sp.npno, sp.off_diag ? 1 : 0, d_qab_tri, d_ti, d_tj, d_qa_ij, d_qa_ji);
            CHECK_CUDA(cudaGetLastError());
        }
        CHECK_CUDA(cudaStreamSynchronize(stream_handle));
    }

    if (impl_->n_host_q_pairs > 0) {
        const size_t scratch_doubles = std::max<size_t>(1ULL << 20, impl_->lccsd_scratch_budget / sizeof(double));
        const bool packed_h = impl_->host_q_packed;
        for (const auto& sp : impl_->strong_pairs) {
            if (sp.q_on_gpu) continue;
            i_Qk_t1[sp.ij] = std::make_shared<Matrix>(sp.naux, sp.nlmo);
            i_Qa_t1[sp.ij] = std::make_shared<Matrix>(sp.naux, sp.npno);
            if (sp.off_diag) {
                i_Qk_t1[sp.ji] = std::make_shared<Matrix>(sp.naux, sp.nlmo);
                i_Qa_t1[sp.ji] = std::make_shared<Matrix>(sp.naux, sp.npno);
            }
            if (sp.naux == 0 || sp.nlmo == 0 || sp.npno == 0) continue;

            SharedMatrix qia_disk = (!packed_h && write_qia_pno) ? Impl::load_qia_disk(sp.ij, sp.naux, sp.nlmo, sp.npno, psio) : nullptr;
            SharedMatrix qab_disk = (!packed_h && write_qab_pno) ? Impl::load_qab_disk(sp.ij, sp.naux, sp.npno, psio) : nullptr;

            const size_t n_io_q = static_cast<size_t>(sp.nlmo);
            const size_t n_iv_q = static_cast<size_t>(sp.npno);
            const size_t vv_s_row = packed_h ? ccsd_tri_size(sp.npno) : (static_cast<size_t>(sp.npno) * sp.npno);
            const size_t per_q = static_cast<size_t>(sp.nlmo) * sp.npno + vv_s_row +
                                 static_cast<size_t>(sp.off_diag ? 2 : 1) * (n_io_q + n_iv_q);
            const int nq_max = static_cast<int>(std::max<size_t>(1, std::min<size_t>(sp.naux, scratch_doubles / std::max<size_t>(1, per_q))));

            const double* d_tn = impl_->d_T_n_all.get() + sp.tn_off;
            const double* d_ti = d_tn + static_cast<size_t>(sp.i_ij) * sp.npno;
            const double* d_tj = sp.off_diag ? (d_tn + static_cast<size_t>(sp.j_ij) * sp.npno) : nullptr;

            for (int q0 = 0; q0 < sp.naux; q0 += nq_max) {
                const int nq = std::min(nq_max, sp.naux - q0);
                const size_t io_el = static_cast<size_t>(nq) * n_io_q;
                const size_t iv_el = static_cast<size_t>(nq) * n_iv_q;

                impl_->stage_qma_tile_slot(0, sp, q0, nq, &Qma_ij, qia_disk, stream_handle);
                impl_->stage_qab_tile_slot(0, sp, q0, nq, &Qab_ij, qab_disk, stream_handle);

                impl_->d_qk_t1_s2[0].ensure(io_el, "CCSD stream qk_t1_ij");
                impl_->d_qa_t1_s2[0].ensure(iv_el, "CCSD stream qa_t1_ij");
                impl_->h_qk_s2[0].ensure(io_el, "CCSD h_qk_s2");
                impl_->h_qa_s2[0].ensure(iv_el, "CCSD h_qa_s2");
                const double* src_qk_ij = packed_h ? (impl_->h_i_Qk_slab.get() + sp.host_qk_ij_off + static_cast<size_t>(q0) * n_io_q)
                                                   : i_Qk_ij[sp.ij]->pointer()[q0];
                const double* src_qa_ij = packed_h ? (impl_->h_i_Qa_slab.get() + sp.host_qa_ij_off + static_cast<size_t>(q0) * n_iv_q)
                                                   : i_Qa_ij[sp.ij]->pointer()[q0];
                std::memcpy(impl_->h_qk_s2[0].get(), src_qk_ij, io_el * sizeof(double));
                std::memcpy(impl_->h_qa_s2[0].get(), src_qa_ij, iv_el * sizeof(double));
                CHECK_CUDA(cudaMemcpyAsync(impl_->d_qk_t1_s2[0].get(), impl_->h_qk_s2[0].get(), io_el * sizeof(double),
                                           cudaMemcpyHostToDevice, stream_handle));
                CHECK_CUDA(cudaMemcpyAsync(impl_->d_qa_t1_s2[0].get(), impl_->h_qa_s2[0].get(), iv_el * sizeof(double),
                                           cudaMemcpyHostToDevice, stream_handle));

                CHECK_CUBLAS(cublasDgemv(
                    cublas_handle, CUBLAS_OP_T, sp.npno, nq * sp.nlmo,
                    &one, impl_->d_qma_s2[0].get(), sp.npno, d_ti, 1, &one, impl_->d_qk_t1_s2[0].get(), 1));
                CHECK_CUBLAS(cublasDgemm(
                    cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N,
                    sp.npno, nq, sp.nlmo,
                    &minus_one, d_tn, sp.npno, impl_->d_qk_t1_s2[0].get(), sp.nlmo, &one, impl_->d_qa_t1_s2[0].get(), sp.npno));

                if (sp.off_diag) {
                    impl_->d_qk_t1_ji_s2[0].ensure(io_el, "CCSD stream qk_t1_ji");
                    impl_->d_qa_t1_ji_s2[0].ensure(iv_el, "CCSD stream qa_t1_ji");
                    impl_->h_qk_ji_s2[0].ensure(io_el, "CCSD h_qk_ji_s2");
                    impl_->h_qa_ji_s2[0].ensure(iv_el, "CCSD h_qa_ji_s2");
                    const double* src_qk_ji = packed_h ? (impl_->h_i_Qk_slab.get() + sp.host_qk_ji_off + static_cast<size_t>(q0) * n_io_q)
                                                       : i_Qk_ij[sp.ji]->pointer()[q0];
                    const double* src_qa_ji = packed_h ? (impl_->h_i_Qa_slab.get() + sp.host_qa_ji_off + static_cast<size_t>(q0) * n_iv_q)
                                                       : i_Qa_ij[sp.ji]->pointer()[q0];
                    std::memcpy(impl_->h_qk_ji_s2[0].get(), src_qk_ji, io_el * sizeof(double));
                    std::memcpy(impl_->h_qa_ji_s2[0].get(), src_qa_ji, iv_el * sizeof(double));
                    CHECK_CUDA(cudaMemcpyAsync(impl_->d_qk_t1_ji_s2[0].get(), impl_->h_qk_ji_s2[0].get(), io_el * sizeof(double),
                                               cudaMemcpyHostToDevice, stream_handle));
                    CHECK_CUDA(cudaMemcpyAsync(impl_->d_qa_t1_ji_s2[0].get(), impl_->h_qa_ji_s2[0].get(), iv_el * sizeof(double),
                                               cudaMemcpyHostToDevice, stream_handle));

                    CHECK_CUBLAS(cublasDgemv(
                        cublas_handle, CUBLAS_OP_T, sp.npno, nq * sp.nlmo,
                        &one, impl_->d_qma_s2[0].get(), sp.npno, d_tj, 1, &one, impl_->d_qk_t1_ji_s2[0].get(), 1));
                    CHECK_CUBLAS(cublasDgemm(
                        cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N,
                        sp.npno, nq, sp.nlmo,
                        &minus_one, d_tn, sp.npno, impl_->d_qk_t1_ji_s2[0].get(), sp.nlmo, &one, impl_->d_qa_t1_ji_s2[0].get(), sp.npno));
                }

                if (packed_h) {
                    dim3 sgrid(static_cast<unsigned int>(nq), static_cast<unsigned int>((sp.npno + 31) / 32), 1);
                    dim3 sblk(32, 4, 1);
                    ccsd_qab_tri_symv_kernel<<<sgrid, sblk, 0, stream_handle>>>(
                        nq, sp.npno, sp.off_diag ? 1 : 0, impl_->d_qab_s2[0].get(), d_ti, d_tj,
                        impl_->d_qa_t1_s2[0].get(), sp.off_diag ? impl_->d_qa_t1_ji_s2[0].get() : nullptr);
                    CHECK_CUDA(cudaGetLastError());
                } else {
                    CHECK_CUBLAS(cublasDgemv(
                        cublas_handle, CUBLAS_OP_T, sp.npno, nq * sp.npno,
                        &one, impl_->d_qab_s2[0].get(), sp.npno, d_ti, 1, &one, impl_->d_qa_t1_s2[0].get(), 1));
                    if (sp.off_diag) {
                        CHECK_CUBLAS(cublasDgemv(
                            cublas_handle, CUBLAS_OP_T, sp.npno, nq * sp.npno,
                            &one, impl_->d_qab_s2[0].get(), sp.npno, d_tj, 1, &one, impl_->d_qa_t1_ji_s2[0].get(), 1));
                    }
                }

                CHECK_CUDA(cudaMemcpyAsync(impl_->h_qk_s2[0].get(), impl_->d_qk_t1_s2[0].get(), io_el * sizeof(double),
                                           cudaMemcpyDeviceToHost, stream_handle));
                CHECK_CUDA(cudaMemcpyAsync(impl_->h_qa_s2[0].get(), impl_->d_qa_t1_s2[0].get(), iv_el * sizeof(double),
                                           cudaMemcpyDeviceToHost, stream_handle));
                if (sp.off_diag) {
                    CHECK_CUDA(cudaMemcpyAsync(impl_->h_qk_ji_s2[0].get(), impl_->d_qk_t1_ji_s2[0].get(), io_el * sizeof(double),
                                               cudaMemcpyDeviceToHost, stream_handle));
                    CHECK_CUDA(cudaMemcpyAsync(impl_->h_qa_ji_s2[0].get(), impl_->d_qa_t1_ji_s2[0].get(), iv_el * sizeof(double),
                                               cudaMemcpyDeviceToHost, stream_handle));
                }

                CHECK_CUDA(cudaStreamSynchronize(stream_handle));
                std::memcpy(i_Qk_t1[sp.ij]->pointer()[q0], impl_->h_qk_s2[0].get(), io_el * sizeof(double));
                std::memcpy(i_Qa_t1[sp.ij]->pointer()[q0], impl_->h_qa_s2[0].get(), iv_el * sizeof(double));
                if (sp.off_diag) {
                    std::memcpy(i_Qk_t1[sp.ji]->pointer()[q0], impl_->h_qk_ji_s2[0].get(), io_el * sizeof(double));
                    std::memcpy(i_Qa_t1[sp.ji]->pointer()[q0], impl_->h_qa_ji_s2[0].get(), iv_el * sizeof(double));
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
        if (impl_->has_bare_fock) {
            CHECK_CUDA(cudaMemcpyAsync(impl_->d_Fkc_all.get(), impl_->d_Fkc_bare.get(),
                                       impl_->tot_fkc * sizeof(double), cudaMemcpyDeviceToDevice, stream_handle));
        } else {
            CHECK_CUDA(cudaMemsetAsync(impl_->d_Fkc_all.get(), 0, impl_->tot_fkc * sizeof(double), stream_handle));
        }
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
        if (impl_->has_bare_fock) {
            CHECK_CUDA(cudaMemcpyAsync(impl_->d_Fai_all.get(), impl_->d_Fai_bare.get(),
                                       impl_->tot_fai * sizeof(double), cudaMemcpyDeviceToDevice, stream_handle));
        } else {
            CHECK_CUDA(cudaMemsetAsync(impl_->d_Fai_all.get(), 0, impl_->tot_fai * sizeof(double), stream_handle));
        }
    }

    const double one = 1.0, two = 2.0, zero = 0.0, minus_one = -1.0;
    const size_t scratch_doubles = std::max<size_t>(1ULL << 20, impl_->lccsd_scratch_budget / sizeof(double));
    const int ns = static_cast<int>(impl_->strong_pairs.size());
    const bool packed_h = impl_->host_q_packed;

    for (const auto& sp : impl_->strong_pairs) {
        if (sp.naux == 0 || sp.nlmo == 0 || sp.npno == 0) continue;

        const size_t ov_row = static_cast<size_t>(sp.nlmo) * static_cast<size_t>(sp.npno);
        const size_t vv_row = static_cast<size_t>(sp.npno) * static_cast<size_t>(sp.npno);
        const size_t vv_tri = ccsd_tri_size(sp.npno);
        const size_t oo_row = static_cast<size_t>(sp.nlmo) * static_cast<size_t>(sp.nlmo);
        size_t per_q = 2 * oo_row + 2 * ov_row + vv_row + 1;
        if (!sp.q_on_gpu) {
            per_q += ov_row + (packed_h ? vv_tri : vv_row) + (!sp.off_diag ? (static_cast<size_t>(sp.nlmo) + sp.npno) : 0);
        }
        const int nq_max = static_cast<int>(std::max<size_t>(1, std::min<size_t>(sp.naux, scratch_doubles / std::max<size_t>(1, per_q))));

        SharedMatrix qia_disk = (!sp.q_on_gpu && !packed_h && write_qia_pno) ? Impl::load_qia_disk(sp.ij, sp.naux, sp.nlmo, sp.npno, psio) : nullptr;
        SharedMatrix qab_disk = (!sp.q_on_gpu && !packed_h && write_qab_pno) ? Impl::load_qab_disk(sp.ij, sp.naux, sp.npno, psio) : nullptr;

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

            if (sp.q_on_gpu) {
                d_Ms = impl_->d_Qma.get() + sp.qma_off + static_cast<size_t>(q0) * ov_row;
                impl_->d_Qab_u.ensure(static_cast<size_t>(nq) * vv_row, "CCSD fock d_Qab_u");
                ccsd_unpack_sym_tri_kernel<<<dim3(static_cast<unsigned int>(nq), static_cast<unsigned int>(sp.npno), 1), 64, 0, stream_handle>>>(
                    nq, sp.npno, impl_->d_Qab.get() + sp.qab_off + static_cast<size_t>(q0) * vv_tri, impl_->d_Qab_u.get());
                CHECK_CUDA(cudaGetLastError());
                d_Bs = impl_->d_Qab_u.get();
                if (!sp.off_diag) {
                    d_Qia = impl_->d_i_Qa.get() + sp.qa_ij_off + static_cast<size_t>(q0) * sp.npno;
                    d_Qik = impl_->d_i_Qk.get() + sp.qk_ij_off + static_cast<size_t>(q0) * sp.nlmo;
                }
            } else {
                impl_->stage_qma_tile_slot(0, sp, q0, nq, &Qma_ij, qia_disk, stream_handle);
                impl_->stage_qab_tile_slot(0, sp, q0, nq, &Qab_ij, qab_disk, stream_handle);
                d_Ms = impl_->d_qma_s2[0].get();
                if (packed_h) {
                    impl_->d_Qab_u.ensure(static_cast<size_t>(nq) * vv_row, "CCSD fock d_Qab_u");
                    ccsd_unpack_sym_tri_kernel<<<dim3(static_cast<unsigned int>(nq), static_cast<unsigned int>(sp.npno), 1), 64, 0, stream_handle>>>(
                        nq, sp.npno, impl_->d_qab_s2[0].get(), impl_->d_Qab_u.get());
                    CHECK_CUDA(cudaGetLastError());
                    d_Bs = impl_->d_Qab_u.get();
                } else {
                    d_Bs = impl_->d_qab_s2[0].get();
                }
                if (!sp.off_diag) {
                    const size_t io_el = static_cast<size_t>(nq) * sp.nlmo;
                    const size_t iv_el = static_cast<size_t>(nq) * sp.npno;
                    impl_->h_qk_s2[0].ensure(io_el, "CCSD fock h_qk_s2");
                    impl_->h_qa_s2[0].ensure(iv_el, "CCSD fock h_qa_s2");
                    impl_->d_qk_s2[0].ensure(io_el, "CCSD fock d_qk_s2");
                    impl_->d_qa_s2[0].ensure(iv_el, "CCSD fock d_qa_s2");
                    const double* src_qk = packed_h ? (impl_->h_i_Qk_slab.get() + sp.host_qk_ij_off + static_cast<size_t>(q0) * sp.nlmo)
                                                    : i_Qk_ij[sp.ij]->pointer()[q0];
                    const double* src_qa = packed_h ? (impl_->h_i_Qa_slab.get() + sp.host_qa_ij_off + static_cast<size_t>(q0) * sp.npno)
                                                    : i_Qa_ij[sp.ij]->pointer()[q0];
                    std::memcpy(impl_->h_qk_s2[0].get(), src_qk, io_el * sizeof(double));
                    std::memcpy(impl_->h_qa_s2[0].get(), src_qa, iv_el * sizeof(double));
                    CHECK_CUDA(cudaMemcpyAsync(impl_->d_qk_s2[0].get(), impl_->h_qk_s2[0].get(), io_el * sizeof(double),
                                               cudaMemcpyHostToDevice, stream_handle));
                    CHECK_CUDA(cudaMemcpyAsync(impl_->d_qa_s2[0].get(), impl_->h_qa_s2[0].get(), iv_el * sizeof(double),
                                               cudaMemcpyHostToDevice, stream_handle));
                    d_Qik = impl_->d_qk_s2[0].get();
                    d_Qia = impl_->d_qa_s2[0].get();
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
            if (!sp.q_on_gpu) {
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
    const bool packed_h = impl_->host_q_packed;

    for (const auto& sp : impl_->strong_pairs) {
        if (sp.naux == 0 || sp.nlmo == 0) continue;

        double* d_beta = impl_->d_beta_all.get() + sp.beta_off;

        if (sp.q_on_gpu) {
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

                const double* d_qma = impl_->d_Qma.get() + sp.qma_off + static_cast<size_t>(q0) * ov_row;
                ccsd_pack_q_outer_to_row_outer_kernel<<<dim3(static_cast<unsigned int>(nq), static_cast<unsigned int>(sp.nlmo), 1), 128, 0, stream_handle>>>(nq, sp.nlmo, sp.npno, d_qma, impl_->d_X.get());
                CHECK_CUDA(cudaGetLastError());

                CHECK_CUBLAS(cublasDgemm(cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N, sp.npno, sp.nlmo * nq, sp.npno, &one, d_tij, sp.npno, impl_->d_X.get(), sp.npno, &zero, impl_->d_Y.get(), sp.npno));
                CHECK_CUBLAS(cublasDgemm(cublas_handle, CUBLAS_OP_T, CUBLAS_OP_N, sp.nlmo, sp.nlmo, ld, &one, impl_->d_X.get(), ld, impl_->d_Y.get(), ld, &one, d_beta, sp.nlmo));
            }
        } else {
            SharedMatrix qia_disk = (!packed_h && sp.npno > 0 && write_qia_pno) ? Impl::load_qia_disk(sp.ij, sp.naux, sp.nlmo, sp.npno, psio) : nullptr;
            const size_t ov_row = static_cast<size_t>(sp.nlmo) * static_cast<size_t>(sp.npno);
            const size_t per_q = 3 * ov_row + static_cast<size_t>(sp.off_diag ? 2 : 1) * sp.nlmo;
            const int nq_max = static_cast<int>(std::max<size_t>(1, std::min<size_t>(sp.naux, scratch_doubles / std::max<size_t>(1, per_q))));
            const double* d_tij = (sp.npno > 0) ? (impl_->d_T_ij_all.get() + sp.t2_off) : nullptr;

            for (int q0 = 0; q0 < sp.naux; q0 += nq_max) {
                const int nq = std::min(nq_max, sp.naux - q0);
                const size_t io_el = static_cast<size_t>(nq) * sp.nlmo;
                impl_->h_qk_s2[0].ensure(io_el, "CCSD beta h_qk_s2");
                impl_->d_qk_s2[0].ensure(io_el, "CCSD beta d_qk_s2");
                std::memcpy(impl_->h_qk_s2[0].get(), i_Qk_t1[sp.ij]->pointer()[q0], io_el * sizeof(double));
                CHECK_CUDA(cudaMemcpyAsync(impl_->d_qk_s2[0].get(), impl_->h_qk_s2[0].get(), io_el * sizeof(double), cudaMemcpyHostToDevice, stream_handle));
                const double* d_qk_ji = impl_->d_qk_s2[0].get();
                if (sp.off_diag) {
                    impl_->h_qk_ji_s2[0].ensure(io_el, "CCSD beta h_qk_ji_s2");
                    impl_->d_qk_ji_s2[0].ensure(io_el, "CCSD beta d_qk_ji_s2");
                    std::memcpy(impl_->h_qk_ji_s2[0].get(), i_Qk_t1[sp.ji]->pointer()[q0], io_el * sizeof(double));
                    CHECK_CUDA(cudaMemcpyAsync(impl_->d_qk_ji_s2[0].get(), impl_->h_qk_ji_s2[0].get(), io_el * sizeof(double), cudaMemcpyHostToDevice, stream_handle));
                    d_qk_ji = impl_->d_qk_ji_s2[0].get();
                }

                CHECK_CUBLAS(cublasDgemm(cublas_handle, CUBLAS_OP_N, CUBLAS_OP_T, sp.nlmo, sp.nlmo, nq, &one, d_qk_ji, sp.nlmo, impl_->d_qk_s2[0].get(), sp.nlmo, &one, d_beta, sp.nlmo));

                if (sp.npno > 0) {
                    const int ld = nq * sp.npno;
                    const size_t xy_el = static_cast<size_t>(sp.nlmo) * static_cast<size_t>(ld);
                    impl_->stage_qma_tile_slot(0, sp, q0, nq, &Qma_ij, qia_disk, stream_handle);
                    impl_->d_X.ensure(xy_el, "CCSD beta d_X");
                    impl_->d_Y.ensure(xy_el, "CCSD beta d_Y");

                    ccsd_pack_q_outer_to_row_outer_kernel<<<dim3(static_cast<unsigned int>(nq), static_cast<unsigned int>(sp.nlmo), 1), 128, 0, stream_handle>>>(nq, sp.nlmo, sp.npno, impl_->d_qma_s2[0].get(), impl_->d_X.get());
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
    const bool packed_h = impl_->host_q_packed;

    for (const auto& sp : impl_->strong_pairs) {
        if (sp.naux == 0 || sp.npno == 0) continue;

        double* d_ka = impl_->d_KA_all.get() + sp.ka_off;
        const double* d_tn = impl_->d_T_n_all.get() + sp.tn_off;
        const double* d_tij = impl_->d_T_ij_all.get() + sp.t2_off;
        const size_t ov_row = static_cast<size_t>(sp.nlmo) * static_cast<size_t>(sp.npno);
        const size_t vv_row = static_cast<size_t>(sp.npno) * static_cast<size_t>(sp.npno);
        const size_t vv_tri = ccsd_tri_size(sp.npno);

        if (sp.q_on_gpu) {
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

                const double* d_qab_tri = impl_->d_Qab.get() + sp.qab_off + static_cast<size_t>(q0) * vv_tri;
                ccsd_unpack_sym_tri_to_row_outer_kernel<<<dim3(static_cast<unsigned int>(nq), static_cast<unsigned int>(sp.npno), 1), 64, 0, stream_handle>>>(
                    nq, sp.npno, d_qab_tri, impl_->d_X.get());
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
        } else {
            SharedMatrix qia_disk = (!packed_h && sp.nlmo > 0 && write_qia_pno) ? Impl::load_qia_disk(sp.ij, sp.naux, sp.nlmo, sp.npno, psio) : nullptr;
            SharedMatrix qab_disk = (!packed_h && write_qab_pno) ? Impl::load_qab_disk(sp.ij, sp.naux, sp.npno, psio) : nullptr;
            const size_t per_q = 2 * vv_row + (packed_h ? vv_tri : vv_row) + 2 * ov_row + static_cast<size_t>(sp.off_diag ? 2 : 1) * sp.npno;
            const int nq_max = static_cast<int>(std::max<size_t>(1, std::min<size_t>(sp.naux, scratch_doubles / std::max<size_t>(1, per_q))));

            for (int q0 = 0; q0 < sp.naux; q0 += nq_max) {
                const int nq = std::min(nq_max, sp.naux - q0);
                const int ld = nq * sp.npno;
                const size_t iv_el = static_cast<size_t>(nq) * sp.npno;
                const size_t xy_el = static_cast<size_t>(sp.npno) * static_cast<size_t>(ld);
                const size_t m_el = static_cast<size_t>(sp.nlmo) * static_cast<size_t>(ld);

                impl_->h_qa_s2[0].ensure(iv_el, "CCSD KA h_qa_s2");
                impl_->d_qa_s2[0].ensure(iv_el, "CCSD KA d_qa_s2");
                std::memcpy(impl_->h_qa_s2[0].get(), i_Qa_t1[sp.ij]->pointer()[q0], iv_el * sizeof(double));
                CHECK_CUDA(cudaMemcpyAsync(impl_->d_qa_s2[0].get(), impl_->h_qa_s2[0].get(), iv_el * sizeof(double), cudaMemcpyHostToDevice, stream_handle));
                const double* d_qa_ji = impl_->d_qa_s2[0].get();
                if (sp.off_diag) {
                    impl_->h_qa_ji_s2[0].ensure(iv_el, "CCSD KA h_qa_ji_s2");
                    impl_->d_qa_ji_s2[0].ensure(iv_el, "CCSD KA d_qa_ji_s2");
                    std::memcpy(impl_->h_qa_ji_s2[0].get(), i_Qa_t1[sp.ji]->pointer()[q0], iv_el * sizeof(double));
                    CHECK_CUDA(cudaMemcpyAsync(impl_->d_qa_ji_s2[0].get(), impl_->h_qa_ji_s2[0].get(), iv_el * sizeof(double), cudaMemcpyHostToDevice, stream_handle));
                    d_qa_ji = impl_->d_qa_ji_s2[0].get();
                }

                CHECK_CUBLAS(cublasDgemm(cublas_handle, CUBLAS_OP_N, CUBLAS_OP_T, sp.npno, sp.npno, nq, &one, d_qa_ji, sp.npno, impl_->d_qa_s2[0].get(), sp.npno, &one, d_ka, sp.npno));

                impl_->stage_qab_tile_slot(0, sp, q0, nq, &Qab_ij, qab_disk, stream_handle);
                impl_->d_X.ensure(xy_el, "CCSD KA d_X");
                impl_->d_Y.ensure(xy_el, "CCSD KA d_Y");

                if (packed_h) {
                    ccsd_unpack_sym_tri_to_row_outer_kernel<<<dim3(static_cast<unsigned int>(nq), static_cast<unsigned int>(sp.npno), 1), 64, 0, stream_handle>>>(
                        nq, sp.npno, impl_->d_qab_s2[0].get(), impl_->d_X.get());
                } else {
                    ccsd_pack_q_outer_to_row_outer_kernel<<<dim3(static_cast<unsigned int>(nq), static_cast<unsigned int>(sp.npno), 1), 128, 0, stream_handle>>>(
                        nq, sp.npno, sp.npno, impl_->d_qab_s2[0].get(), impl_->d_X.get());
                }
                CHECK_CUDA(cudaGetLastError());

                if (sp.nlmo > 0) {
                    impl_->stage_qma_tile_slot(0, sp, q0, nq, &Qma_ij, qia_disk, stream_handle);
                    impl_->d_M.ensure(m_el, "CCSD KA d_M");
                    ccsd_pack_q_outer_to_row_outer_kernel<<<dim3(static_cast<unsigned int>(nq), static_cast<unsigned int>(sp.nlmo), 1), 128, 0, stream_handle>>>(nq, sp.nlmo, sp.npno, impl_->d_qma_s2[0].get(), impl_->d_M.get());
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
    const std::string q_mode = q_mode_string();
    outfile->Printf(
        "\n    cuEST LCCSD Q-tensor summary (Q=%s, strong_upairs=%zu):\n"
        "      t1_ints=%.3fs (%zu), t1_fock_Q=%.3fs (%zu), beta=%.3fs (%zu), K+A=%.3fs (%zu)\n\n",
        q_mode.c_str(),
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
    // Per-pair Q offsets (GPU vs packed host slab) are assigned after budget partitioning below.
    auto state = std::make_unique<DlpnoGpuCcsdState>();
    auto& st = *state->impl_;
    st.naocc = naocc;
    st.n_lmo_pairs = n_lmo_pairs;
    st.pair_to_strong_idx.assign(n_lmo_pairs, -1);
    size_t tot_qma_all = 0, tot_qab_tri_all = 0, tot_qk_all = 0, tot_qa_all = 0;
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
        const size_t qab_tri_el = static_cast<size_t>(naux_u) * ccsd_tri_size(npno_u);
        const size_t qk_el = static_cast<size_t>(naux_u) * static_cast<size_t>(nlmo_u);
        const size_t qa_el = static_cast<size_t>(naux_u) * static_cast<size_t>(npno_u);
        const size_t tn_el = static_cast<size_t>(nlmo_u) * static_cast<size_t>(npno_u);
        const size_t t2_el = static_cast<size_t>(npno_u) * static_cast<size_t>(npno_u);
        const size_t oo_el = static_cast<size_t>(nlmo_u) * static_cast<size_t>(nlmo_u);

        tot_qma_all += qma_el;
        tot_qab_tri_all += qab_tri_el;
        tot_qk_all += (off_diag ? 2 : 1) * qk_el;
        tot_qa_all += (off_diag ? 2 : 1) * qa_el;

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

    // Precompute flat layouts for zero-copy GPU-resident PNO integrals (matching solve_lccsd_gpu).
    st.p_ov_off.assign(n_lmo_pairs, 0);
    st.p_ivvv_off.assign(n_lmo_pairs, 0);
    st.np_edge_off.assign(n_lmo_pairs, {});
    st.tot_ov_ints = 0;
    st.tot_ivvv_ints = 0;
    st.tot_nonproj_ints = 0;
    size_t tot_vv_all_pairs = 0;
    size_t tot_v1_all_pairs = 0;
    size_t tot_t1_all_pairs = 0;
    size_t low_ovl_est_elems = 0;
    for (int i = 0; i < naocc; ++i) {
        tot_t1_all_pairs += static_cast<size_t>(args.n_pno[args.i_j_to_ij[i][i]]);
    }
    for (int ij = 0; ij < n_lmo_pairs; ++ij) {
        const size_t np = static_cast<size_t>(args.n_pno[ij]);
        const size_t nl = args.lmopair_to_lmos[ij].size();
        tot_vv_all_pairs += np * np;
        tot_v1_all_pairs += np;
        st.p_ov_off[ij] = st.tot_ov_ints;
        st.tot_ov_ints += nl * np;
        st.p_ivvv_off[ij] = st.tot_ivvv_ints;
        st.tot_ivvv_ints += np * np * np;
        const int i = args.ij_to_i_j[ij].first;
        const int j = args.ij_to_i_j[ij].second;
        for (int k = 0; k < naocc; ++k) {
            const int kj = args.i_j_to_ij[k][j];
            if (kj != -1) low_ovl_est_elems += np * static_cast<size_t>(args.n_pno[kj]);
            if (i <= j && args.lmopair_to_lmos_dense[ij][k] != -1) {
                const int kk = args.i_j_to_ij[k][k];
                low_ovl_est_elems += np * static_cast<size_t>(args.n_pno[kk]);
            }
        }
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

    // Count sparse DF input footprint before budget partitioning so Stage A + Stage B/C headroom is exact.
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

    // 2. Budget partitioning:
    //    (a) Persistent packed strong-pair Q-tensors (full Tier-1 or per-pair hybrid GPU + flat packed host slab)
    //    (b) Persistent zero-copy PNO integrals (K_mibj, J_ijmb, M_iklc, K_ivvv, J_ikac, K_iakc)
    //    (c) Transient sparse DF inputs (qij, qia, qab + compact uv_map) during integral build
    const size_t q_packed_all_bytes = (tot_qma_all + tot_qab_tri_all + 2 * tot_qk_all + 2 * tot_qa_all) * sizeof(double);
    const size_t ints_total_bytes =
        (3 * st.tot_ov_ints + st.tot_ivvv_ints + 2 * st.tot_nonproj_ints) * sizeof(double);
    const size_t small_state_bytes =
        (st.tot_epno + st.tot_tn + st.tot_t2 + st.tot_fkc + st.tot_fab + st.tot_fai + st.tot_beta + st.tot_ka) *
        sizeof(double);
    const size_t max_diis = static_cast<size_t>(std::max(0, args.options.get_int("DIIS_MAX_VECS")));
    const size_t semi_ovl_reserve_bytes =
        (static_cast<size_t>(nbf) * static_cast<size_t>(nbf) + total_x_elems + low_ovl_est_elems) * sizeof(double);
    const size_t lccsd_solver_reserve_bytes =
        (12 * tot_vv_all_pairs + 3 * st.tot_ov_ints + 8 * tot_v1_all_pairs +
         2 * (tot_t1_all_pairs + tot_vv_all_pairs) * (1 + max_diis)) * sizeof(double) +
        small_state_bytes + semi_ovl_reserve_bytes;

    const size_t rem_after_static = budget - metric_bytes - x_bytes;
    const size_t q_vram_budget = dlpno_gpu_ccsd_q_vram_budget(
        budget, metric_bytes + x_bytes, ints_total_bytes, df_resident_bytes,
        lccsd_solver_reserve_bytes, args.write_qia_pno, args.write_qab_pno);

    // Assign strong pairs to GPU VRAM (largest first, First-Fit Decreasing) up to q_vram_budget.
    const size_t n_strong = st.strong_pairs.size();
    std::vector<int> pair_by_size(n_strong);
    for (size_t s = 0; s < n_strong; ++s) pair_by_size[s] = static_cast<int>(s);
    auto pair_q_lccsd_bytes = [&](const DlpnoGpuCcsdState::Impl::StrongPairMeta& sp) -> size_t {
        const size_t qma_el = static_cast<size_t>(sp.naux) * static_cast<size_t>(sp.nlmo) * static_cast<size_t>(sp.npno);
        const size_t qab_tri_el = static_cast<size_t>(sp.naux) * ccsd_tri_size(sp.npno);
        const size_t qk_el = static_cast<size_t>(sp.naux) * static_cast<size_t>(sp.nlmo) * (sp.off_diag ? 2 : 1);
        const size_t qa_el = static_cast<size_t>(sp.naux) * static_cast<size_t>(sp.npno) * (sp.off_diag ? 2 : 1);
        return (qma_el + qab_tri_el + 2 * qk_el + 2 * qa_el) * sizeof(double);
    };
    if (q_vram_budget > 0 && q_packed_all_bytes <= q_vram_budget) {
        for (auto& sp : st.strong_pairs) sp.q_on_gpu = true;
    } else if (q_vram_budget > 0 && !args.write_qia_pno && !args.write_qab_pno) {
        std::sort(pair_by_size.begin(), pair_by_size.end(), [&](int a, int b) {
            return pair_q_lccsd_bytes(st.strong_pairs[a]) > pair_q_lccsd_bytes(st.strong_pairs[b]);
        });
        size_t gpu_used_bytes = 0;
        for (int s : pair_by_size) {
            const size_t pb = pair_q_lccsd_bytes(st.strong_pairs[s]);
            if (pb == 0 || gpu_used_bytes + pb <= q_vram_budget) {
                st.strong_pairs[s].q_on_gpu = true;
                gpu_used_bytes += pb;
            }
        }
    }

    st.n_gpu_q_pairs = 0;
    st.n_host_q_pairs = 0;
    st.tot_qma = st.tot_qab = st.tot_qk = st.tot_qa = 0;
    st.tot_qma_host = st.tot_qab_host = st.tot_qk_host = st.tot_qa_host = 0;
    for (auto& sp : st.strong_pairs) {
        const size_t qma_el = static_cast<size_t>(sp.naux) * static_cast<size_t>(sp.nlmo) * static_cast<size_t>(sp.npno);
        const size_t qab_tri_el = static_cast<size_t>(sp.naux) * ccsd_tri_size(sp.npno);
        const size_t qk_el = static_cast<size_t>(sp.naux) * static_cast<size_t>(sp.nlmo);
        const size_t qa_el = static_cast<size_t>(sp.naux) * static_cast<size_t>(sp.npno);
        if (sp.q_on_gpu) {
            ++st.n_gpu_q_pairs;
            sp.qma_off = st.tot_qma;
            st.tot_qma += qma_el;
            sp.qab_off = st.tot_qab;
            st.tot_qab += qab_tri_el;
            sp.qk_ij_off = st.tot_qk;
            st.tot_qk += qk_el;
            sp.qk_ji_off = sp.off_diag ? st.tot_qk : sp.qk_ij_off;
            if (sp.off_diag) st.tot_qk += qk_el;
            sp.qa_ij_off = st.tot_qa;
            st.tot_qa += qa_el;
            sp.qa_ji_off = sp.off_diag ? st.tot_qa : sp.qa_ij_off;
            if (sp.off_diag) st.tot_qa += qa_el;
        } else {
            ++st.n_host_q_pairs;
            sp.host_qma_off = st.tot_qma_host;
            st.tot_qma_host += qma_el;
            sp.host_qab_off = st.tot_qab_host;
            st.tot_qab_host += qab_tri_el;
            sp.host_qk_ij_off = st.tot_qk_host;
            st.tot_qk_host += qk_el;
            sp.host_qk_ji_off = sp.off_diag ? st.tot_qk_host : sp.host_qk_ij_off;
            if (sp.off_diag) st.tot_qk_host += qk_el;
            sp.host_qa_ij_off = st.tot_qa_host;
            st.tot_qa_host += qa_el;
            sp.host_qa_ji_off = sp.off_diag ? st.tot_qa_host : sp.host_qa_ij_off;
            if (sp.off_diag) st.tot_qa_host += qa_el;
        }
    }

    const bool q_resident = (!args.write_qia_pno && !args.write_qab_pno && st.n_host_q_pairs == 0);
    const bool q_any_gpu = (st.n_gpu_q_pairs > 0);
    const bool host_q_packed = (st.n_host_q_pairs > 0 && !args.write_qia_pno && !args.write_qab_pno);
    st.q_resident = q_resident;
    st.q_any_gpu = q_any_gpu;
    st.host_q_packed = host_q_packed;

    const size_t q_store_bytes = (st.tot_qma + st.tot_qab + st.tot_qk + st.tot_qa) * sizeof(double);
    const size_t q_lccsd_gpu_bytes = (st.tot_qma + st.tot_qab + 2 * st.tot_qk + 2 * st.tot_qa) * sizeof(double);
    const size_t q_host_slab_bytes =
        host_q_packed ? ((st.tot_qma_host + st.tot_qab_host + st.tot_qk_host + st.tot_qa_host) * sizeof(double)) : 0;

    if (q_any_gpu) {
        if (st.tot_qma > 0) st.d_Qma.ensure(st.tot_qma, "CCSD state d_Qma");
        if (st.tot_qab > 0) st.d_Qab.ensure(st.tot_qab, "CCSD state d_Qab (packed tri)");
        if (st.tot_qk > 0) {
            st.d_i_Qk.ensure(st.tot_qk, "CCSD state d_i_Qk");
            CHECK_CUDA(cudaMemsetAsync(st.d_i_Qk.get(), 0, st.tot_qk * sizeof(double), stream_handle));
        }
        if (st.tot_qa > 0) {
            st.d_i_Qa.ensure(st.tot_qa, "CCSD state d_i_Qa");
            CHECK_CUDA(cudaMemsetAsync(st.d_i_Qa.get(), 0, st.tot_qa * sizeof(double), stream_handle));
        }
    }
    if (host_q_packed) {
        if (st.tot_qma_host > 0) st.h_Qma_slab.ensure(st.tot_qma_host, "CCSD state h_Qma_slab");
        if (st.tot_qab_host > 0) st.h_Qab_slab.ensure(st.tot_qab_host, "CCSD state h_Qab_slab (packed tri)");
        if (st.tot_qk_host > 0) {
            st.h_i_Qk_slab.ensure(st.tot_qk_host, "CCSD state h_i_Qk_slab");
            std::memset(st.h_i_Qk_slab.get(), 0, st.tot_qk_host * sizeof(double));
        }
        if (st.tot_qa_host > 0) {
            st.h_i_Qa_slab.ensure(st.tot_qa_host, "CCSD state h_i_Qa_slab");
            std::memset(st.h_i_Qa_slab.get(), 0, st.tot_qa_host * sizeof(double));
        }
    }

    const size_t rem_after_q_raw = rem_after_static - (q_any_gpu ? q_store_bytes : 0);
    const bool ints_resident =
        (st.tot_ov_ints + st.tot_ivvv_ints + st.tot_nonproj_ints > 0) &&
        (ints_total_bytes <= (rem_after_q_raw * 2) / 3) &&
        (rem_after_q_raw > ints_total_bytes + std::min<size_t>(64ULL << 20, rem_after_static / 4));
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
        (q_any_gpu ? q_lccsd_gpu_bytes : 0) + (ints_resident ? ints_total_bytes : 0) + small_state_bytes;
    const size_t lccsd_avail = (budget > lccsd_held_est) ? (budget - lccsd_held_est) : (16ULL << 20);
    const size_t q_scr_cap = (lccsd_avail > (16ULL << 30)) ? (2048ULL << 20) : (512ULL << 20);
    st.lccsd_scratch_budget = std::max<size_t>(8ULL << 20, std::min<size_t>(q_scr_cap, lccsd_avail / 4));

    const size_t rem_after_q = rem_after_q_raw - (ints_resident ? ints_total_bytes : 0);
    const bool df_on_gpu = (df_resident_bytes <= (rem_after_q * 2) / 3) &&
                           (rem_after_q > df_resident_bytes + std::min<size_t>(64ULL << 20, rem_after_q / 3));

    CcsdGpuBuf<int> d_q_to_center, d_atom_nlmo, d_atom_npao, d_atom_lmo_dense, d_atom_pao_dense, d_atom_uv_map;
    CcsdGpuBuf<size_t> d_atom_uv_off, d_qij_off, d_qia_off, d_qab_off;
    CcsdGpuBuf<double> d_qij_data, d_qia_data, d_qab_data;

    if (df_on_gpu) {
        std::vector<int> h_atom_lmo_dense(static_cast<size_t>(natom) * naocc, -1);
        std::vector<int> h_atom_pao_dense(static_cast<size_t>(natom) * nbf, -1);
        std::unique_ptr<int[]> h_atom_uv_map(uv_map_elems > 0 ? new int[uv_map_elems] : nullptr);
#pragma omp parallel for schedule(dynamic, 1)
        for (int a = 0; a < natom; ++a) {
            std::memcpy(h_atom_lmo_dense.data() + static_cast<size_t>(a) * naocc,
                        args.riatom_to_lmos_ext_dense[a].data(), static_cast<size_t>(naocc) * sizeof(int));
            std::memcpy(h_atom_pao_dense.data() + static_cast<size_t>(a) * nbf,
                        args.riatom_to_paos_ext_dense[a].data(), static_cast<size_t>(nbf) * sizeof(int));
            const auto& paos_a = args.riatom_to_paos_ext[a];
            const int m = static_cast<int>(paos_a.size());
            if (m == 0) continue;
            int* dst_uv = h_atom_uv_map.get() + h_atom_uv_off[a];
            for (int ul = 0; ul < m; ++ul) {
                const int u = paos_a[ul];
                const auto& row_dense = args.riatom_to_pao_pairs_dense[a][u];
                for (int vl = 0; vl < m; ++vl) {
                    dst_uv[static_cast<size_t>(ul) * m + vl] = row_dense[paos_a[vl]];
                }
            }
        }

        d_q_to_center.ensure(naux, "CCSD q_to_center");
        d_atom_nlmo.ensure(natom, "CCSD atom_nlmo");
        d_atom_npao.ensure(natom, "CCSD atom_npao");
        d_atom_lmo_dense.ensure(h_atom_lmo_dense.size(), "CCSD atom_lmo_dense");
        d_atom_pao_dense.ensure(h_atom_pao_dense.size(), "CCSD atom_pao_dense");
        d_atom_uv_off.ensure(natom, "CCSD atom_uv_off");
        d_atom_uv_map.ensure(std::max<size_t>(1, uv_map_elems), "CCSD atom_uv_map");
        d_qij_off.ensure(naux, "CCSD qij_off");
        d_qia_off.ensure(naux, "CCSD qia_off");
        d_qab_off.ensure(naux, "CCSD qab_off");
        d_qij_data.ensure(std::max<size_t>(1, qij_elems), "CCSD qij_data");
        d_qia_data.ensure(std::max<size_t>(1, qia_elems), "CCSD qia_data");
        d_qab_data.ensure(std::max<size_t>(1, qab_elems), "CCSD qab_data");

        CHECK_CUDA(cudaMemcpyAsync(d_q_to_center.get(), q_to_center.data(), naux * sizeof(int), cudaMemcpyHostToDevice, stream_handle));
        CHECK_CUDA(cudaMemcpyAsync(d_atom_nlmo.get(), h_atom_nlmo.data(), natom * sizeof(int), cudaMemcpyHostToDevice, stream_handle));
        CHECK_CUDA(cudaMemcpyAsync(d_atom_npao.get(), h_atom_npao.data(), natom * sizeof(int), cudaMemcpyHostToDevice, stream_handle));
        CHECK_CUDA(cudaMemcpyAsync(d_atom_lmo_dense.get(), h_atom_lmo_dense.data(), h_atom_lmo_dense.size() * sizeof(int), cudaMemcpyHostToDevice, stream_handle));
        CHECK_CUDA(cudaMemcpyAsync(d_atom_pao_dense.get(), h_atom_pao_dense.data(), h_atom_pao_dense.size() * sizeof(int), cudaMemcpyHostToDevice, stream_handle));
        CHECK_CUDA(cudaMemcpyAsync(d_atom_uv_off.get(), h_atom_uv_off.data(), natom * sizeof(size_t), cudaMemcpyHostToDevice, stream_handle));
        if (uv_map_elems > 0) CHECK_CUDA(cudaMemcpyAsync(d_atom_uv_map.get(), h_atom_uv_map.get(), uv_map_elems * sizeof(int), cudaMemcpyHostToDevice, stream_handle));
        CHECK_CUDA(cudaMemcpyAsync(d_qij_off.get(), h_qij_off.data(), naux * sizeof(size_t), cudaMemcpyHostToDevice, stream_handle));
        CHECK_CUDA(cudaMemcpyAsync(d_qia_off.get(), h_qia_off.data(), naux * sizeof(size_t), cudaMemcpyHostToDevice, stream_handle));
        CHECK_CUDA(cudaMemcpyAsync(d_qab_off.get(), h_qab_off.data(), naux * sizeof(size_t), cudaMemcpyHostToDevice, stream_handle));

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
        stream_upload_df(args.qab, h_qab_off, qab_elems, d_qab_data.get(), true);
        CHECK_CUDA(cudaStreamSynchronize(stream_handle));
    }
    const double t_upload_s = secs_since(t_upload0);

    const size_t work_budget = rem_after_q - (df_on_gpu ? df_resident_bytes : 0);
    const size_t L_chunk_cap = (work_budget > (16ULL << 30)) ? (1024ULL << 20)
                             : (work_budget > (4ULL << 30))  ? (256ULL << 20)
                                                             : (128ULL << 20);
    const size_t max_L_chunk_bytes = std::min<size_t>(L_chunk_cap, work_budget / 6);
    const size_t tile_scr_cap = (work_budget > (16ULL << 30)) ? (2048ULL << 20) : (512ULL << 20);
    const size_t tile_scratch_budget =
        std::max<size_t>(16ULL << 20, std::min<size_t>(tile_scr_cap, (work_budget * 2) / 5));
    constexpr int MAX_CHOL_BATCH = 128;

    // Optional per-stage CUDA event profiler (enabled via PSI4_DLPNO_GPU_PROFILE=1; zero cost when unset).
    const bool prof_ev = (std::getenv("PSI4_DLPNO_GPU_PROFILE") != nullptr);

    // Multi-stream concurrent pair execution for GPU-resident or hybrid/host-packed mode (overlaps TRSMs/GEMMs/gathers across SMs).
    int n_workers = 1;
    if (df_on_gpu && ints_resident && (q_resident || host_q_packed) && !prof_ev) {
        if (const char* env_s = std::getenv("PSI4_DLPNO_GPU_STREAMS")) {
            n_workers = std::max(1, std::min(8, std::atoi(env_s)));
        } else {
            n_workers = (work_budget > (16ULL << 30)) ? 4 : ((work_budget > (2ULL << 30)) ? 2 : 1);
        }
    }

    // 3. Sort unique pairs by naux_ij ascending for tight batched Cholesky chunks.
    std::vector<int> sorted_upairs = unique_pairs;
    std::sort(sorted_upairs.begin(), sorted_upairs.end(), [&](int a, int b) {
        return args.lmopair_to_ribfs[a].size() < args.lmopair_to_ribfs[b].size();
    });

    // Pre-compute extended PAO domains ordered [pair_paos..., ext \ pair_paos...] in parallel.
    // Having pair_paos occupy [0..npao_u-1] directly eliminates extract_cols & scatter on dense RI atoms!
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
        std::vector<int> ext_sorted = pair_paos;
        for (int k : pair_lmos) {
            ext_sorted = merge_lists(ext_sorted, args.lmo_to_paos[k]);
        }
        std::vector<char> in_p(nbf, 0);
        for (int p : pair_paos) in_p[p] = 1;
        std::vector<int> ext_ord;
        ext_ord.reserve(ext_sorted.size());
        ext_ord.insert(ext_ord.end(), pair_paos.begin(), pair_paos.end());
        for (int p : ext_sorted) {
            if (!in_p[p]) ext_ord.push_back(p);
        }
        u_ij_in_ext[u].resize(pair_paos.size());
        for (size_t t = 0; t < pair_paos.size(); ++t) u_ij_in_ext[u][t] = static_cast<int>(t);
        u_ext_paos[u] = std::move(ext_ord);
    }

    // Max auxiliary functions on any single RI atom (bounds single-atom q_ab / q_ov tiles).
    size_t max_atom_nq = 1;
    {
        std::vector<size_t> atom_nq(natom, 0);
        for (int q = 0; q < naux; ++q) {
            atom_nq[q_to_center[q]] += 1;
        }
        for (size_t c : atom_nq) max_atom_nq = std::max(max_atom_nq, c);
    }

    // Per-stream worker context (stream 0 reuses global stream_handle/cublas_handle; streams 1..K-1 are RAII-managed).
    struct CcsdPairWorker {
        cudaStream_t stream = nullptr;
        cublasHandle_t cublas = nullptr;
        bool owns_stream = false;
        CcsdCudaEvent ev_done;
        CcsdCudaEvent ev_h2d[2];
        bool ev_h2d_armed[2] = {false, false};
        int h2d_slot = 0;

        CcsdGpuBuf<double> d_B_pair, d_B_io, d_B_jo, d_B_iv, d_B_jv;
        CcsdGpuBuf<double> d_C_io, d_C_jo, d_C_iv, d_C_jv, d_C_ijo, d_C_ijv;
        CcsdGpuBuf<double> d_q_iv_pao, d_q_jv_pao;
        CcsdGpuBuf<double> d_B_ov, d_B_ov_tmp, d_B_vv, d_B_vv_tri, d_B_vv_tri_out;
        CcsdGpuBuf<double> d_X_c;
        CcsdGpuBuf<double> d_ov_tile1, d_ov_tile2;
        CcsdGpuBuf<double> d_vv_tile1, d_vv_tile2, d_vv_tile3, d_tmp_K;
        CcsdGpuBuf<double> d_K_oviv, d_K_ovjv, d_K_iovv, d_K_jovv;
        CcsdGpuBuf<double> d_nonproj_in, d_nonproj_out;
        CcsdGpuBuf<int> d_atom_idx, d_nonproj_idx;
        CcsdGpuBuf<NonProjGatherDesc> d_np_descs;
        CcsdGpuBuf<const double*> d_np_A, d_np_B;
        CcsdGpuBuf<double*> d_np_C;
        CcsdGpuBuf<double> d_K_mibj_ij, d_K_mibj_ji, d_J_ijmb, d_K_ivvv_ij, d_K_ivvv_ji;

        CcsdPinnedBuf<int> h_atom_idx[2];
        CcsdPinnedBuf<int> h_np_idx[2];
        CcsdPinnedBuf<NonProjGatherDesc> h_np_descs[2];
        CcsdPinnedBuf<const double*> h_np_A[2], h_np_B[2];
        CcsdPinnedBuf<double*> h_np_C[2];
        // Per-worker pinned D2H staging for host-overflow strong pairs (zero cross-worker race!)
        CcsdPinnedBuf<double> h_i_Qk_ij, h_i_Qk_ji, h_i_Qa_ij, h_i_Qa_ji, h_B_ov_out, h_B_vv_out;

        void init_primary(cudaStream_t s, cublasHandle_t h) {
            stream = s;
            cublas = h;
            owns_stream = false;
        }
        void init_aux() {
            CHECK_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
            owns_stream = true;
            CHECK_CUBLAS(cublasCreate(&cublas));
            CHECK_CUBLAS(cublasSetStream(cublas, stream));
            CHECK_CUBLAS(cublasSetMathMode(cublas, CUBLAS_DEFAULT_MATH));
            CHECK_CUBLAS(cublasSetPointerMode(cublas, CUBLAS_POINTER_MODE_HOST));
        }
        ~CcsdPairWorker() noexcept {
            if (stream) cudaStreamSynchronize(stream);
            if (owns_stream) {
                if (cublas) cublasDestroy(cublas);
                if (stream) cudaStreamDestroy(stream);
            }
        }
    };

    // Reusable chunk-level GPU & pinned host staging buffers.
    CcsdGpuBuf<CcsdMetricPairSpan> d_spans;
    CcsdGpuBuf<int> d_chunk_ribfs, d_chunk_lmos, d_chunk_paos, d_chunk_ext_paos, d_chunk_ij_in_ext;
    CcsdGpuBuf<double> d_L_chunk, d_L_inv_chunk, d_small_B_chunk, d_small_C_chunk;
    CcsdGpuBuf<double*> d_L_ptrs, d_L_val_ptrs, d_B_val_ptrs, d_L_str_ptrs, d_C_str_ptrs;
    CcsdGpuBuf<double*> d_Linv_L_ptrs, d_Linv_dst_ptrs;
    CcsdGpuBuf<int> d_potrf_info;

    CcsdPinnedBuf<CcsdMetricPairSpan> h_spans_pin;
    CcsdPinnedBuf<int> h_chunk_ribfs_pin, h_potrf_info_pin;
    CcsdPinnedBuf<int> h_chunk_lmos_pin, h_chunk_paos_pin, h_chunk_ext_pin, h_chunk_ije_pin;
    CcsdPinnedBuf<double*> h_L_ptrs_pin, h_Lv_pin, h_Bv_pin, h_Ls_pin, h_Cs_pin;
    CcsdPinnedBuf<double*> h_Linv_L_pin, h_Linv_dst_pin;

    // Global maxima & dry-run chunk sizing to size workers and pre-allocate buffers cleanly.
    size_t max_naux = 0, max_nlmo = 0, max_npao = 0, max_npao_ext = 0, max_npno = 0;
    size_t max_n_io = 0, max_n_iv_pao = 0, max_n_iv = 0;
    size_t max_ov_q = 0, max_vv_q = 0, max_weak_ov_q = 0, max_vv_tri_q = 0;
    size_t max_k_ov = 0, max_k_io = 0, max_ov_el = 0, max_vvv_el = 0;
    size_t max_np_in = 0, max_np_out = 0, max_np_tasks = 0, max_np_idx = 0;
    size_t max_L_el = 0, max_chunk_ribfs = 0;
    size_t max_chunk_lmos = 0, max_chunk_paos = 0, max_chunk_ext = 0, max_chunk_ije = 0;
    size_t max_small_tot_el = 0;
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
        max_npno = std::max(max_npno, npn);
        max_n_io = std::max(max_n_io, na * nl);
        max_n_iv_pao = std::max(max_n_iv_pao, na * npa);
        max_n_iv = std::max(max_n_iv, na * npn);
        max_ov_el = std::max(max_ov_el, nl * npn);
        max_vvv_el = std::max(max_vvv_el, npn * npn * npn);
        max_ov_q = std::max(max_ov_q, na * nl * npn);
        max_vv_q = std::max(max_vv_q, na * npn * npn);
        max_vv_tri_q = std::max(max_vv_tri_q, na * ((npn * (npn + 1)) / 2));

        if (!is_s) {
            max_weak_ov_q = std::max(max_weak_ov_q, na * nl * npn);
        } else {
            const size_t npe = u_ext_paos[u].size();
            max_npao_ext = std::max(max_npao_ext, npe);
            max_k_ov = std::max(max_k_ov, nl * npe * npn);
            max_k_io = std::max(max_k_io, nl * npn * npe);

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

    {
        int dpos = 0;
        while (dpos < n_upairs) {
            const int nf = static_cast<int>(args.lmopair_to_ribfs[sorted_upairs[dpos]].size());
            const int Af = ccsd_quantize_dim(std::max(1, nf));
            int ep = dpos + 1;
            int Ac = Af;
            while (ep < n_upairs) {
                const int Bt = ep - dpos + 1;
                const int At = ccsd_quantize_dim(std::max(1, static_cast<int>(args.lmopair_to_ribfs[sorted_upairs[ep]].size())));
                if (Bt > MAX_CHOL_BATCH) break;
                if (Bt > 8 && At > (Af * 9) / 8) break;
                if (static_cast<size_t>(Bt) * At * At * sizeof(double) > max_L_chunk_bytes) break;
                Ac = At;
                ++ep;
            }
            const size_t Bc = static_cast<size_t>(ep - dpos);
            max_L_el = std::max(max_L_el, Bc * static_cast<size_t>(Ac) * static_cast<size_t>(Ac));
            size_t cr = 0, cl = 0, cp = 0, ce = 0, cije = 0;
            int lmax_c = 0, pmax_c = 0;
            for (int p = dpos; p < ep; ++p) {
                const int ij_p = sorted_upairs[p];
                cr += args.lmopair_to_ribfs[ij_p].size();
                cl += args.lmopair_to_lmos[ij_p].size();
                cp += args.lmopair_to_paos[ij_p].size();
                lmax_c = std::max(lmax_c, static_cast<int>(args.lmopair_to_lmos[ij_p].size()));
                pmax_c = std::max(pmax_c, args.n_pno[ij_p]);
                const int ip = args.ij_to_i_j[ij_p].first;
                const int jp = args.ij_to_i_j[ij_p].second;
                if (args.i_j_to_ij_strong[ip][jp] != -1) {
                    const int up = pair_to_upair[ij_p];
                    ce += u_ext_paos[up].size();
                    cije += u_ij_in_ext[up].size();
                }
            }
            const size_t sm_el = Bc * static_cast<size_t>(Ac) * static_cast<size_t>(1 + 2 * lmax_c + 2 * pmax_c);
            if (2 * sm_el * sizeof(double) <= tile_scratch_budget) {
                max_small_tot_el = std::max(max_small_tot_el, sm_el);
            }
            max_chunk_ribfs = std::max(max_chunk_ribfs, cr);
            max_chunk_lmos = std::max(max_chunk_lmos, cl);
            max_chunk_paos = std::max(max_chunk_paos, cp);
            max_chunk_ext = std::max(max_chunk_ext, ce);
            max_chunk_ije = std::max(max_chunk_ije, cije);
            dpos = ep;
        }
    }

    const size_t mul_od_global = any_off_diag ? 2 : 1;
    const size_t max_pao_eff = std::max(max_npao, max_npao_ext);
    const size_t est_atom_t1 = std::min<size_t>(
        tile_scratch_budget / 2,
        max_atom_nq * max_npao * max_pao_eff * sizeof(double));
    const size_t est_atom_t2 = std::min<size_t>(
        tile_scratch_budget / 4,
        max_atom_nq * max_pao_eff * max_npno * sizeof(double));
    const size_t est_worker_fixed_bytes =
        (max_naux + mul_od_global * (3 * max_n_io + max_n_iv_pao + 3 * max_n_iv) +
         max_ov_q + (q_resident ? max_weak_ov_q : max_ov_q) + max_vv_q + 2 * max_vv_tri_q +
         max_npao * max_npno + mul_od_global * (max_k_ov + max_k_io) + max_np_in +
         (ints_resident ? 0 : (max_np_out + (mul_od_global + 1) * max_ov_el + mul_od_global * max_vvv_el))) *
        sizeof(double);
    const size_t chunk_shared_bytes = (2 * max_L_el + 2 * max_small_tot_el) * sizeof(double);
    const size_t avail_for_workers =
        (work_budget > chunk_shared_bytes) ? (work_budget - chunk_shared_bytes) : (16ULL << 20);
    while (n_workers > 1) {
        const size_t per_w = est_worker_fixed_bytes + est_atom_t1 + est_atom_t2 + (16ULL << 20);
        if (static_cast<size_t>(n_workers) * per_w <= (avail_for_workers * 3) / 4) break;
        --n_workers;
    }
    const size_t per_stream_tile_budget =
        std::max<size_t>(16ULL << 20, tile_scratch_budget / static_cast<size_t>(n_workers));

    // Pre-size chunk buffers once (zero mid-loop reallocation).
    d_spans.ensure(MAX_CHOL_BATCH, "CCSD metric spans");
    d_L_ptrs.ensure(MAX_CHOL_BATCH, "CCSD L_ptrs");
    d_L_val_ptrs.ensure(MAX_CHOL_BATCH, "CCSD L_val_ptrs");
    d_B_val_ptrs.ensure(MAX_CHOL_BATCH, "CCSD B_val_ptrs");
    d_L_str_ptrs.ensure(MAX_CHOL_BATCH, "CCSD L_str_ptrs");
    d_C_str_ptrs.ensure(MAX_CHOL_BATCH, "CCSD C_str_ptrs");
    d_Linv_L_ptrs.ensure(MAX_CHOL_BATCH, "CCSD Linv_L_ptrs");
    d_Linv_dst_ptrs.ensure(MAX_CHOL_BATCH, "CCSD Linv_dst_ptrs");
    d_potrf_info.ensure(MAX_CHOL_BATCH, "CCSD potrf_info");
    h_spans_pin.ensure(MAX_CHOL_BATCH, "CCSD h_spans_pin");
    h_potrf_info_pin.ensure(MAX_CHOL_BATCH, "CCSD h_potrf_info_pin");
    h_L_ptrs_pin.ensure(MAX_CHOL_BATCH, "CCSD h_L_ptrs_pin");
    h_Lv_pin.ensure(MAX_CHOL_BATCH, "CCSD h_Lv_pin");
    h_Bv_pin.ensure(MAX_CHOL_BATCH, "CCSD h_Bv_pin");
    h_Ls_pin.ensure(MAX_CHOL_BATCH, "CCSD h_Ls_pin");
    h_Cs_pin.ensure(MAX_CHOL_BATCH, "CCSD h_Cs_pin");
    h_Linv_L_pin.ensure(MAX_CHOL_BATCH, "CCSD h_Linv_L_pin");
    h_Linv_dst_pin.ensure(MAX_CHOL_BATCH, "CCSD h_Linv_dst_pin");
    if (max_chunk_ribfs > 0) {
        d_chunk_ribfs.ensure(max_chunk_ribfs, "CCSD chunk ribfs");
        h_chunk_ribfs_pin.ensure(max_chunk_ribfs, "CCSD h_chunk_ribfs_pin");
    }
    if (df_on_gpu && max_chunk_lmos > 0) {
        d_chunk_lmos.ensure(max_chunk_lmos, "CCSD chunk lmos");
        h_chunk_lmos_pin.ensure(max_chunk_lmos, "CCSD h_chunk_lmos_pin");
    }
    if (df_on_gpu && max_chunk_paos > 0) {
        d_chunk_paos.ensure(max_chunk_paos, "CCSD chunk paos");
        h_chunk_paos_pin.ensure(max_chunk_paos, "CCSD h_chunk_paos_pin");
    }
    if (df_on_gpu && max_chunk_ext > 0) {
        d_chunk_ext_paos.ensure(max_chunk_ext, "CCSD chunk ext_paos");
        h_chunk_ext_pin.ensure(max_chunk_ext, "CCSD h_chunk_ext_pin");
    }
    if (max_chunk_ije > 0) {
        d_chunk_ij_in_ext.ensure(max_chunk_ije, "CCSD chunk ij_in_ext");
        h_chunk_ije_pin.ensure(max_chunk_ije, "CCSD h_chunk_ije_pin");
    }
    if (max_L_el > 0) {
        d_L_chunk.ensure(max_L_el, "CCSD L_chunk");
        if (2 * max_L_el * sizeof(double) <= work_budget / 3) {
            d_L_inv_chunk.ensure(max_L_el, "CCSD L_inv_chunk");
        }
    }
    if (max_small_tot_el > 0) {
        d_small_B_chunk.ensure(max_small_tot_el, "CCSD small_B_chunk");
        d_small_C_chunk.ensure(max_small_tot_el, "CCSD small_C_chunk");
    }

    // Initialize K pair workers (worker 0 uses primary stream_handle + cublas_handle).
    std::vector<std::unique_ptr<CcsdPairWorker>> workers(n_workers);
    for (int wi = 0; wi < n_workers; ++wi) {
        workers[wi] = std::make_unique<CcsdPairWorker>();
        if (wi == 0) {
            workers[wi]->init_primary(stream_handle, cublas_handle);
        } else {
            workers[wi]->init_aux();
        }
        if (static_cast<size_t>(n_workers) * est_worker_fixed_bytes <= (avail_for_workers * 3) / 5) {
            auto& w = *workers[wi];
            w.d_B_pair.ensure(std::max<size_t>(1, max_naux), "CCSD B_pair");
            if (!q_resident || max_weak_ov_q > 0) {
                w.d_B_io.ensure(std::max<size_t>(1, max_n_io), "CCSD B_io");
                w.d_B_iv.ensure(std::max<size_t>(1, max_n_iv), "CCSD B_iv");
                if (any_off_diag) {
                    w.d_B_jo.ensure(std::max<size_t>(1, max_n_io), "CCSD B_jo");
                    w.d_B_jv.ensure(std::max<size_t>(1, max_n_iv), "CCSD B_jv");
                }
            }
            if (max_k_ov > 0) {
                w.d_C_io.ensure(std::max<size_t>(1, max_n_io), "CCSD C_io");
                w.d_C_iv.ensure(std::max<size_t>(1, max_n_iv), "CCSD C_iv");
                if (any_off_diag) {
                    w.d_C_jo.ensure(std::max<size_t>(1, max_n_io), "CCSD C_jo");
                    w.d_C_jv.ensure(std::max<size_t>(1, max_n_iv), "CCSD C_jv");
                    w.d_C_ijo.ensure(std::max<size_t>(1, 2 * max_n_io), "CCSD C_ijo");
                    w.d_C_ijv.ensure(std::max<size_t>(1, 2 * max_n_iv), "CCSD C_ijv");
                }
                w.d_K_oviv.ensure(max_k_ov, "CCSD K_oviv");
                w.d_K_iovv.ensure(max_k_io, "CCSD K_iovv");
                if (any_off_diag) {
                    w.d_K_ovjv.ensure(max_k_ov, "CCSD K_ovjv");
                    w.d_K_jovv.ensure(max_k_io, "CCSD K_jovv");
                }
            }
            if (max_ov_q > 0) w.d_B_ov.ensure(max_ov_q, "CCSD B_ov");
            if (max_vv_q > 0) w.d_B_vv.ensure(max_vv_q, "CCSD B_vv");
            if (max_vv_tri_q > 0) {
                w.d_B_vv_tri.ensure(max_vv_tri_q, "CCSD B_vv_tri");
                w.d_B_vv_tri_out.ensure(max_vv_tri_q, "CCSD B_vv_tri_out");
            }
            if (max_npao * max_npno > 0) w.d_X_c.ensure(max_npao * max_npno, "CCSD X_c");
            if (max_np_in > 0) w.d_nonproj_in.ensure(max_np_in, "CCSD nonproj_in");
            if (!ints_resident && max_np_out > 0) w.d_nonproj_out.ensure(max_np_out, "CCSD nonproj_out");
            if (max_np_idx > 0) w.d_nonproj_idx.ensure(max_np_idx, "CCSD nonproj_idx");
            if (max_np_tasks > 0) {
                w.d_np_descs.ensure(max_np_tasks, "CCSD nonproj_descs");
                w.d_np_A.ensure(max_np_tasks, "CCSD np A ptrs");
                w.d_np_B.ensure(max_np_tasks, "CCSD np B ptrs");
                w.d_np_C.ensure(max_np_tasks, "CCSD np C ptrs");
            }
            if (!ints_resident) {
                w.d_K_mibj_ij.ensure(std::max<size_t>(1, max_ov_el), "CCSD K_mibj_ij");
                w.d_J_ijmb.ensure(std::max<size_t>(1, max_ov_el), "CCSD J_ijmb");
                w.d_K_ivvv_ij.ensure(std::max<size_t>(1, max_vvv_el), "CCSD K_ivvv_ij");
                if (any_off_diag) {
                    w.d_K_mibj_ji.ensure(std::max<size_t>(1, max_ov_el), "CCSD K_mibj_ji");
                    w.d_K_ivvv_ji.ensure(std::max<size_t>(1, max_vvv_el), "CCSD K_ivvv_ji");
                }
            }
        }
    }

    CcsdPinnedBuf<double> h_stage_in1, h_stage_in2;
    CcsdPinnedBuf<double> h_B_ov_out, h_B_vv_out, h_nonproj_out;
    CcsdPinnedBuf<double> h_K_mibj_ij, h_K_mibj_ji, h_J_ijmb, h_K_ivvv_ij, h_K_ivvv_ji;
    CcsdPinnedBuf<double> h_i_Qk_ij, h_i_Qk_ji, h_i_Qa_ij, h_i_Qa_ji;

    // Chunk-batched D2H output staging ONLY when host D2H outputs are actually needed (!ints_resident && q_resident && df_on_gpu).
    const bool batch_chunk_d2h = (q_resident && df_on_gpu && !ints_resident);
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
    CcsdPinnedBuf<double> h_chunk_out;
    std::vector<PendingPairOut> pending_out;
    size_t chunk_d2h_cur = 0;

    auto flush_chunk_outputs = [&]() {
        if (pending_out.empty()) return;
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
        chunk_d2h_cur = 0;
    };

    struct PairAtomRunHost {
        int center;
        int q_start;
        int n_q;
        int n_u;
        int n_v;
        int n_m;
        int u_pao_off;
        int u_loc_off;
        int v_ext_off;
        int v_loc_off;
        int m_lmo_off;
        int m_loc_off;
    };
    struct ChunkPairPrep {
        std::vector<PairAtomRunHost> runs;
        std::vector<int> atom_idx;
        std::vector<std::vector<int>> kj_in_ext;
        std::vector<std::vector<int>> ik_in_ext;
        size_t qab_active_ops = 0;
        size_t qab_dense_ops = 0;
    };

    double t_chol_s = 0.0;
    double t_ov_s = 0.0;
    double t_vv_s = 0.0;
    double t_nonproj_s = 0.0;
    double t_contract_d2h_s = 0.0;
    size_t n_chunks = 0;
    size_t tot_qab_active_ops = 0, tot_qab_dense_ops = 0;

    CcsdCudaEvent ev_chunk_ready;
    CcsdCudaEvent ev_a, ev_b, ev_c, ev_d, ev_e, ev_f, ev_g, ev_h;
    double ev_potrf_s = 0.0, ev_small_s = 0.0, ev_qov_gemm_s = 0.0, ev_qov_trsm_s = 0.0;
    double ev_qab_gath_s = 0.0, ev_qvv_tot_s = 0.0, ev_qvv_trsm_s = 0.0;
    double ev_nonproj_g_s = 0.0, ev_nonproj_h_s = 0.0, ev_final_s = 0.0;
    auto ev_ms = [](const CcsdCudaEvent& s, const CcsdCudaEvent& e) -> double {
        float ms = 0.0f;
        CHECK_CUDA(cudaEventElapsedTime(&ms, s.get(), e.get()));
        return static_cast<double>(ms) * 1e-3;
    };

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
            if (B_try > MAX_CHOL_BATCH) break;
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
        size_t chunk_ribfs_len = 0;
        for (int b = 0; b < B; ++b) {
            chunk_ribfs_len += args.lmopair_to_ribfs[sorted_upairs[pos + b]].size();
        }
        h_spans_pin.ensure(B, "CCSD h_spans_pin");
        h_chunk_ribfs_pin.ensure(std::max<size_t>(1, chunk_ribfs_len), "CCSD h_chunk_ribfs_pin");
        h_L_ptrs_pin.ensure(B, "CCSD h_L_ptrs_pin");
        h_potrf_info_pin.ensure(B, "CCSD h_potrf_info_pin");

        size_t ribf_cur = 0;
        for (int b = 0; b < B; ++b) {
            const int ij = sorted_upairs[pos + b];
            const auto& ribfs = args.lmopair_to_ribfs[ij];
            h_spans_pin.get()[b] = {static_cast<int>(ribf_cur), static_cast<int>(ribfs.size())};
            if (!ribfs.empty()) {
                std::memcpy(h_chunk_ribfs_pin.get() + ribf_cur, ribfs.data(), ribfs.size() * sizeof(int));
                ribf_cur += ribfs.size();
            }
        }

        const size_t aa_stride = static_cast<size_t>(A) * static_cast<size_t>(A);
        d_spans.ensure(B, "CCSD metric spans");
        d_chunk_ribfs.ensure(std::max<size_t>(1, chunk_ribfs_len), "CCSD chunk ribfs");
        d_L_chunk.ensure(static_cast<size_t>(B) * aa_stride, "CCSD L_chunk");
        d_L_ptrs.ensure(B, "CCSD L_ptrs");
        d_potrf_info.ensure(B, "CCSD potrf_info");

        CHECK_CUDA(cudaMemcpyAsync(d_spans.get(), h_spans_pin.get(), B * sizeof(CcsdMetricPairSpan),
                                   cudaMemcpyHostToDevice, stream_handle));
        if (chunk_ribfs_len > 0) {
            CHECK_CUDA(cudaMemcpyAsync(d_chunk_ribfs.get(), h_chunk_ribfs_pin.get(), chunk_ribfs_len * sizeof(int),
                                       cudaMemcpyHostToDevice, stream_handle));
        }

        if (prof_ev) ev_a.record(stream_handle);
        ccsd_gather_metric_padded_kernel<<<static_cast<unsigned int>(B), 256, 0, stream_handle>>>(
            B, A, naux, d_spans.get(), d_chunk_ribfs.get(), d_full_metric.get(), d_L_chunk.get());
        CHECK_CUDA(cudaGetLastError());

        for (int b = 0; b < B; ++b) {
            h_L_ptrs_pin.get()[b] = d_L_chunk.get() + static_cast<size_t>(b) * aa_stride;
        }
        CHECK_CUDA(cudaMemcpyAsync(d_L_ptrs.get(), h_L_ptrs_pin.get(), B * sizeof(double*),
                                   cudaMemcpyHostToDevice, stream_handle));
        CHECK_CUSOLVER(cusolverDnDpotrfBatched(
            cusolver_handle, CUBLAS_FILL_MODE_LOWER, A, d_L_ptrs.get(), A, d_potrf_info.get(), B));
        if (prof_ev) ev_b.record(stream_handle);

        CHECK_CUDA(cudaMemcpyAsync(h_potrf_info_pin.get(), d_potrf_info.get(), B * sizeof(int),
                                   cudaMemcpyDeviceToHost, stream_handle));
        CHECK_CUDA(cudaStreamSynchronize(stream_handle));
        if (prof_ev) ev_potrf_s += ev_ms(ev_a, ev_b);
        t_chol_s += secs_since(tc0);

        // ---- Pack chunk-level pair index arrays once & run chunk-batched Step 3.1 TRSMs ----
        auto ts_chk0 = clock::now();
        std::vector<int> h_lmo_off(B, 0), h_pao_off(B, 0), h_ext_off(B, 0), h_ij_in_ext_off(B, 0);
        std::vector<int> valid_small_b;
        valid_small_b.reserve(B);
        int L_max_chk = 0, P_max_chk = 0;
        size_t lmo_len = 0, pao_len = 0, ext_len = 0, ije_len = 0;
        for (int b = 0; b < B; ++b) {
            const int ij = sorted_upairs[pos + b];
            if (h_potrf_info_pin.get()[b] != 0) continue;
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
            if (df_on_gpu) {
                h_lmo_off[b] = static_cast<int>(lmo_len);
                h_pao_off[b] = static_cast<int>(pao_len);
                lmo_len += pl.size();
                pao_len += pp.size();
                if (is_strong) {
                    h_ext_off[b] = static_cast<int>(ext_len);
                    ext_len += u_ext_paos[upair_idx].size();
                }
            }
            if (is_strong) {
                h_ij_in_ext_off[b] = static_cast<int>(ije_len);
                ije_len += u_ij_in_ext[upair_idx].size();
            }
            L_max_chk = std::max(L_max_chk, nlmo_u);
            P_max_chk = std::max(P_max_chk, npno_u);
            valid_small_b.push_back(b);
        }
        if (df_on_gpu) {
            if (lmo_len > 0) {
                h_chunk_lmos_pin.ensure(lmo_len, "CCSD h_chunk_lmos_pin");
                d_chunk_lmos.ensure(lmo_len, "CCSD chunk_lmos");
                for (int b : valid_small_b) {
                    const auto& pl = args.lmopair_to_lmos[sorted_upairs[pos + b]];
                    std::memcpy(h_chunk_lmos_pin.get() + h_lmo_off[b], pl.data(), pl.size() * sizeof(int));
                }
                CHECK_CUDA(cudaMemcpyAsync(d_chunk_lmos.get(), h_chunk_lmos_pin.get(), lmo_len * sizeof(int),
                                           cudaMemcpyHostToDevice, stream_handle));
            }
            if (pao_len > 0) {
                h_chunk_paos_pin.ensure(pao_len, "CCSD h_chunk_paos_pin");
                d_chunk_paos.ensure(pao_len, "CCSD chunk_paos");
                for (int b : valid_small_b) {
                    const auto& pp = args.lmopair_to_paos[sorted_upairs[pos + b]];
                    std::memcpy(h_chunk_paos_pin.get() + h_pao_off[b], pp.data(), pp.size() * sizeof(int));
                }
                CHECK_CUDA(cudaMemcpyAsync(d_chunk_paos.get(), h_chunk_paos_pin.get(), pao_len * sizeof(int),
                                           cudaMemcpyHostToDevice, stream_handle));
            }
            if (ext_len > 0) {
                h_chunk_ext_pin.ensure(ext_len, "CCSD h_chunk_ext_pin");
                d_chunk_ext_paos.ensure(ext_len, "CCSD chunk_ext_paos");
                for (int b : valid_small_b) {
                    const int ij = sorted_upairs[pos + b];
                    const int i = args.ij_to_i_j[ij].first;
                    const int j = args.ij_to_i_j[ij].second;
                    if (args.i_j_to_ij_strong[i][j] == -1) continue;
                    const auto& ep = u_ext_paos[pair_to_upair[ij]];
                    std::memcpy(h_chunk_ext_pin.get() + h_ext_off[b], ep.data(), ep.size() * sizeof(int));
                }
                CHECK_CUDA(cudaMemcpyAsync(d_chunk_ext_paos.get(), h_chunk_ext_pin.get(), ext_len * sizeof(int),
                                           cudaMemcpyHostToDevice, stream_handle));
            }
        }
        if (ije_len > 0) {
            h_chunk_ije_pin.ensure(ije_len, "CCSD h_chunk_ije_pin");
            d_chunk_ij_in_ext.ensure(ije_len, "CCSD chunk_ij_in_ext");
            for (int b : valid_small_b) {
                const int ij = sorted_upairs[pos + b];
                const int i = args.ij_to_i_j[ij].first;
                const int j = args.ij_to_i_j[ij].second;
                if (args.i_j_to_ij_strong[i][j] == -1) continue;
                const auto& ije = u_ij_in_ext[pair_to_upair[ij]];
                std::memcpy(h_chunk_ije_pin.get() + h_ij_in_ext_off[b], ije.data(), ije.size() * sizeof(int));
            }
            CHECK_CUDA(cudaMemcpyAsync(d_chunk_ij_in_ext.get(), h_chunk_ije_pin.get(), ije_len * sizeof(int),
                                       cudaMemcpyHostToDevice, stream_handle));
        }

        const int W_max_chk = 1 + 2 * L_max_chk + 2 * P_max_chk;
        const size_t small_stride = static_cast<size_t>(A) * static_cast<size_t>(W_max_chk);
        const size_t small_tot_el = static_cast<size_t>(B) * small_stride;
        const bool chunk_small_batched =
            df_on_gpu && !valid_small_b.empty() && (2 * small_tot_el * sizeof(double) <= tile_scratch_budget);

        if (chunk_small_batched) {
            if (prof_ev) ev_a.record(stream_handle);
            d_small_B_chunk.ensure(small_tot_el, "CCSD small_B_chunk");
            CHECK_CUDA(cudaMemsetAsync(d_small_B_chunk.get(), 0, small_tot_el * sizeof(double), stream_handle));

            const int col_iv = 1 + 2 * L_max_chk;
            const int col_jv = col_iv + P_max_chk;

            size_t max_iv_pao_chk = 0;
            bool any_od_chk = false;
            for (int b : valid_small_b) {
                const int ij = sorted_upairs[pos + b];
                if (args.ij_to_i_j[ij].first != args.ij_to_i_j[ij].second) any_od_chk = true;
                max_iv_pao_chk = std::max(
                    max_iv_pao_chk,
                    args.lmopair_to_ribfs[ij].size() * args.lmopair_to_paos[ij].size());
            }
            auto& w0 = *workers[0];
            if (max_iv_pao_chk > 0) {
                w0.d_q_iv_pao.ensure(max_iv_pao_chk, "CCSD q_iv_pao");
                if (any_od_chk) w0.d_q_jv_pao.ensure(max_iv_pao_chk, "CCSD q_jv_pao");
            }

            int B_val = 0, B_str = 0;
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
                    d_chunk_ribfs.get() + h_spans_pin.get()[b].ribf_off,
                    d_chunk_lmos.get() + h_lmo_off[b],
                    d_chunk_paos.get() + h_pao_off[b],
                    d_q_to_center.get(), d_atom_nlmo.get(), d_atom_npao.get(),
                    d_atom_lmo_dense.get(), d_atom_pao_dense.get(),
                    d_qij_off.get(), d_qij_data.get(), d_qia_off.get(), d_qia_data.get(),
                    B_small_b, w0.d_q_iv_pao.get(), off_diag ? w0.d_q_jv_pao.get() : nullptr);
                CHECK_CUDA(cudaGetLastError());

                CHECK_CUBLAS(cublasDgemm(
                    cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N,
                    npno_u, naux_u, npao_u, &one, d_X_ij, npno_u, w0.d_q_iv_pao.get(), npao_u,
                    &zero, B_small_b + col_iv, W_max_chk));
                if (off_diag) {
                    CHECK_CUBLAS(cublasDgemm(
                        cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N,
                        npno_u, naux_u, npao_u, &one, d_X_ij, npno_u, w0.d_q_jv_pao.get(), npao_u,
                        &zero, B_small_b + col_jv, W_max_chk));
                }

                double* L_b = d_L_chunk.get() + static_cast<size_t>(b) * aa_stride;
                h_Lv_pin.get()[B_val] = L_b;
                h_Bv_pin.get()[B_val] = B_small_b;
                ++B_val;
                if (is_strong) {
                    h_Ls_pin.get()[B_str] = L_b;
                    ++B_str;
                }
            }

            d_L_val_ptrs.ensure(B_val, "CCSD L_val_ptrs");
            d_B_val_ptrs.ensure(B_val, "CCSD B_val_ptrs");
            CHECK_CUDA(cudaMemcpyAsync(d_L_val_ptrs.get(), h_Lv_pin.get(), B_val * sizeof(double*), cudaMemcpyHostToDevice, stream_handle));
            CHECK_CUDA(cudaMemcpyAsync(d_B_val_ptrs.get(), h_Bv_pin.get(), B_val * sizeof(double*), cudaMemcpyHostToDevice, stream_handle));
            CHECK_CUBLAS(cublasDtrsmBatched(
                cublas_handle, CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_T, CUBLAS_DIAG_NON_UNIT,
                W_max_chk, A, &one, d_L_val_ptrs.get(), A, d_B_val_ptrs.get(), W_max_chk, B_val));

            if (B_str > 0) {
                d_small_C_chunk.ensure(small_tot_el, "CCSD small_C_chunk");
                CHECK_CUDA(cudaMemcpyAsync(d_small_C_chunk.get(), d_small_B_chunk.get(),
                                           small_tot_el * sizeof(double), cudaMemcpyDeviceToDevice, stream_handle));
                int sc = 0;
                for (int b : valid_small_b) {
                    const int ij = sorted_upairs[pos + b];
                    const int i = args.ij_to_i_j[ij].first;
                    const int j = args.ij_to_i_j[ij].second;
                    if (args.i_j_to_ij_strong[i][j] != -1) {
                        h_Cs_pin.get()[sc++] = d_small_C_chunk.get() + static_cast<size_t>(b) * small_stride;
                    }
                }
                d_L_str_ptrs.ensure(B_str, "CCSD L_str_ptrs");
                d_C_str_ptrs.ensure(B_str, "CCSD C_str_ptrs");
                CHECK_CUDA(cudaMemcpyAsync(d_L_str_ptrs.get(), h_Ls_pin.get(), B_str * sizeof(double*), cudaMemcpyHostToDevice, stream_handle));
                CHECK_CUDA(cudaMemcpyAsync(d_C_str_ptrs.get(), h_Cs_pin.get(), B_str * sizeof(double*), cudaMemcpyHostToDevice, stream_handle));
                CHECK_CUBLAS(cublasDtrsmBatched(
                    cublas_handle, CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT,
                    W_max_chk, A, &one, d_L_str_ptrs.get(), A, d_C_str_ptrs.get(), W_max_chk, B_str));
            }
            if (prof_ev) {
                ev_b.record(stream_handle);
                CHECK_CUDA(cudaStreamSynchronize(stream_handle));
                ev_small_s += ev_ms(ev_a, ev_b);
            }
        }

        // Batched triangular inversion L_b * L_inv_b = I across all valid pairs in this chunk,
        // turning per-pair sequential DTRSMs on B_ov & B_vv_tri into fully parallel Tensor-Core DTRMMs!
        const bool use_linv_trmm =
            !valid_small_b.empty() && (2 * static_cast<size_t>(B) * aa_stride * sizeof(double) <= work_budget / 3);
        if (use_linv_trmm) {
            if (prof_ev) ev_a.record(stream_handle);
            d_L_inv_chunk.ensure(static_cast<size_t>(B) * aa_stride, "CCSD L_inv_chunk");
            ccsd_init_identity_batched_kernel<<<static_cast<unsigned int>(B), 256, 0, stream_handle>>>(
                B, A, d_L_inv_chunk.get());
            CHECK_CUDA(cudaGetLastError());
            const int B_inv = static_cast<int>(valid_small_b.size());
            for (int vi = 0; vi < B_inv; ++vi) {
                const int b = valid_small_b[vi];
                h_Linv_L_pin.get()[vi] = d_L_chunk.get() + static_cast<size_t>(b) * aa_stride;
                h_Linv_dst_pin.get()[vi] = d_L_inv_chunk.get() + static_cast<size_t>(b) * aa_stride;
            }
            d_Linv_L_ptrs.ensure(B_inv, "CCSD Linv_L_ptrs");
            d_Linv_dst_ptrs.ensure(B_inv, "CCSD Linv_dst_ptrs");
            CHECK_CUDA(cudaMemcpyAsync(d_Linv_L_ptrs.get(), h_Linv_L_pin.get(), B_inv * sizeof(double*),
                                       cudaMemcpyHostToDevice, stream_handle));
            CHECK_CUDA(cudaMemcpyAsync(d_Linv_dst_ptrs.get(), h_Linv_dst_pin.get(), B_inv * sizeof(double*),
                                       cudaMemcpyHostToDevice, stream_handle));
            CHECK_CUBLAS(cublasDtrsmBatched(
                cublas_handle, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT,
                A, A, &one, d_Linv_L_ptrs.get(), A, d_Linv_dst_ptrs.get(), A, B_inv));
            if (prof_ev) {
                ev_b.record(stream_handle);
                CHECK_CUDA(cudaStreamSynchronize(stream_handle));
                ev_potrf_s += ev_ms(ev_a, ev_b);
            }
        }

        // Notify aux worker streams that chunk Cholesky + L_inv + Step 3.1 small slabs are ready on GPU.
        if (n_workers > 1) {
            ev_chunk_ready.record(stream_handle);
            for (int wi = 1; wi < n_workers; ++wi) {
                CHECK_CUDA(cudaStreamWaitEvent(workers[wi]->stream, ev_chunk_ready.get(), 0));
            }
        }
        t_chol_s += secs_since(ts_chk0);

        // ---- OpenMP parallel host prep for chunk pairs (RI-atom sparse runs + O(1) nonproj index maps) ----
        // Executes on CPU while GPU runs batched Step 3.1 TRSMs!
        std::vector<ChunkPairPrep> chunk_prep(B);
        if (!valid_small_b.empty()) {
            const int n_valid_b = static_cast<int>(valid_small_b.size());
#pragma omp parallel for schedule(dynamic, 1) if (n_valid_b >= 2)
            for (int vi = 0; vi < n_valid_b; ++vi) {
                const int b = valid_small_b[vi];
                const int ij = sorted_upairs[pos + b];
                const int i = args.ij_to_i_j[ij].first;
                const int j = args.ij_to_i_j[ij].second;
                const bool off_diag = (i != j);
                const bool is_strong = (args.i_j_to_ij_strong[i][j] != -1);
                const auto& pair_ribfs = args.lmopair_to_ribfs[ij];
                const auto& pair_lmos = args.lmopair_to_lmos[ij];
                const auto& pair_paos = args.lmopair_to_paos[ij];
                const int naux_u = static_cast<int>(pair_ribfs.size());
                const int nlmo_u = static_cast<int>(pair_lmos.size());
                const int npao_u = static_cast<int>(pair_paos.size());
                const int upair_idx = pair_to_upair[ij];

                auto& prep = chunk_prep[b];

                // 1. Pre-compute nonproj kj_in_ext / ik_in_ext via O(1) lookup table.
                if (is_strong) {
                    const auto& ext_paos = u_ext_paos[upair_idx];
                    const int npao_ext = static_cast<int>(ext_paos.size());
                    std::vector<int> ext_pos(nbf, -1);
                    for (int e = 0; e < npao_ext; ++e) ext_pos[ext_paos[e]] = e;

                    prep.kj_in_ext.resize(nlmo_u);
                    if (off_diag) prep.ik_in_ext.resize(nlmo_u);
                    for (int k_ij = 0; k_ij < nlmo_u; ++k_ij) {
                        const int k = pair_lmos[k_ij];
                        const int kj = args.i_j_to_ij[k][j];
                        const auto& p_kj = args.lmopair_to_paos[kj];
                        auto& out_kj = prep.kj_in_ext[k_ij];
                        out_kj.resize(p_kj.size());
                        for (size_t t = 0; t < p_kj.size(); ++t) out_kj[t] = ext_pos[p_kj[t]];
                        if (off_diag) {
                            const int ik = args.i_j_to_ij[i][k];
                            const auto& p_ik = args.lmopair_to_paos[ik];
                            auto& out_ik = prep.ik_in_ext[k_ij];
                            out_ik.resize(p_ik.size());
                            for (size_t t = 0; t < p_ik.size(); ++t) out_ik[t] = ext_pos[p_ik[t]];
                        }
                    }
                }

                // 2. Build contiguous per-RI-atom sparse active PAO/LMO runs when df_on_gpu.
                if (df_on_gpu) {
                    const auto& ext_paos = is_strong ? u_ext_paos[upair_idx] : pair_paos;
                    const auto& ij_in_ext = u_ij_in_ext[upair_idx];
                    const int npao_ext = static_cast<int>(ext_paos.size());
                    std::vector<char> in_pair_pao;
                    if (is_strong) {
                        in_pair_pao.assign(npao_ext, 0);
                        for (int idx_e : ij_in_ext) in_pair_pao[idx_e] = 1;
                    }

                    prep.qab_dense_ops =
                        static_cast<size_t>(naux_u) * static_cast<size_t>(npao_u) * static_cast<size_t>(npao_ext);
                    int q_cur = 0;
                    while (q_cur < naux_u) {
                        const int center = q_to_center[pair_ribfs[q_cur]];
                        int q_end = q_cur + 1;
                        while (q_end < naux_u && q_to_center[pair_ribfs[q_end]] == center) ++q_end;
                        const int n_q = q_end - q_cur;

                        const auto& pao_d = args.riatom_to_paos_ext_dense[center];
                        const auto& lmo_d = args.riatom_to_lmos_ext_dense[center];

                        PairAtomRunHost run{};
                        run.center = center;
                        run.q_start = q_cur;
                        run.n_q = n_q;

                        run.u_pao_off = static_cast<int>(prep.atom_idx.size());
                        for (int u_ij = 0; u_ij < npao_u; ++u_ij) {
                            if (pao_d[pair_paos[u_ij]] >= 0) prep.atom_idx.push_back(u_ij);
                        }
                        run.n_u = static_cast<int>(prep.atom_idx.size()) - run.u_pao_off;

                        run.u_loc_off = static_cast<int>(prep.atom_idx.size());
                        for (int t = 0; t < run.n_u; ++t) {
                            prep.atom_idx.push_back(pao_d[pair_paos[prep.atom_idx[run.u_pao_off + t]]]);
                        }

                        run.m_lmo_off = static_cast<int>(prep.atom_idx.size());
                        for (int m_ij = 0; m_ij < nlmo_u; ++m_ij) {
                            if (lmo_d[pair_lmos[m_ij]] >= 0) prep.atom_idx.push_back(m_ij);
                        }
                        run.n_m = static_cast<int>(prep.atom_idx.size()) - run.m_lmo_off;

                        run.m_loc_off = static_cast<int>(prep.atom_idx.size());
                        for (int t = 0; t < run.n_m; ++t) {
                            prep.atom_idx.push_back(lmo_d[pair_lmos[prep.atom_idx[run.m_lmo_off + t]]]);
                        }

                        if (!is_strong) {
                            run.v_ext_off = run.u_pao_off;
                            run.v_loc_off = run.u_loc_off;
                            run.n_v = run.n_u;
                        } else {
                            // Order V_c with U_c first (0..n_u-1) and E_c = V_c \ U_c after (n_u..n_v-1)!
                            run.v_ext_off = static_cast<int>(prep.atom_idx.size());
                            for (int t = 0; t < run.n_u; ++t) {
                                prep.atom_idx.push_back(ij_in_ext[prep.atom_idx[run.u_pao_off + t]]);
                            }
                            for (int v_ext = 0; v_ext < npao_ext; ++v_ext) {
                                if (!in_pair_pao[v_ext] && pao_d[ext_paos[v_ext]] >= 0) {
                                    prep.atom_idx.push_back(v_ext);
                                }
                            }
                            run.n_v = static_cast<int>(prep.atom_idx.size()) - run.v_ext_off;

                            run.v_loc_off = static_cast<int>(prep.atom_idx.size());
                            for (int t = 0; t < run.n_u; ++t) {
                                prep.atom_idx.push_back(prep.atom_idx[run.u_loc_off + t]);
                            }
                            for (int t = run.n_u; t < run.n_v; ++t) {
                                prep.atom_idx.push_back(pao_d[ext_paos[prep.atom_idx[run.v_ext_off + t]]]);
                            }
                        }
                        prep.qab_active_ops +=
                            static_cast<size_t>(n_q) * static_cast<size_t>(run.n_u) * static_cast<size_t>(run.n_v);
                        prep.runs.push_back(run);
                        q_cur = q_end;
                    }
                }
            }
            if (df_on_gpu) {
                for (int b : valid_small_b) {
                    tot_qab_active_ops += chunk_prep[b].qab_active_ops;
                    tot_qab_dense_ops += chunk_prep[b].qab_dense_ops;
                }
            }
        }

        // ---- Process each pair b in this chunk across K concurrent worker streams ----
        int rr_worker = 0;
        for (int b = 0; b < B; ++b) {
            const int ij = sorted_upairs[pos + b];
            if (h_potrf_info_pin.get()[b] != 0) {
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
                args.K_ivvv[ij] = std::make_shared<Matrix>(npno_u, npno_u * npno_u);
                args.L_mibj[ij] = std::make_shared<Matrix>(nlmo_u, npno_u);
                if (off_diag) {
                    args.K_mibj[ji] = std::make_shared<Matrix>(nlmo_u, npno_u);
                    args.J_ijmb[ji] = args.J_ijmb[ij];
                    args.L_mibj[ji] = std::make_shared<Matrix>(nlmo_u, npno_u);
                    args.K_ivvv[ji] = std::make_shared<Matrix>(npno_u, npno_u * npno_u);
                }
                continue;
            }

            auto& w = *workers[rr_worker];
            rr_worker = (rr_worker + 1) % n_workers;
            cudaStream_t w_stream = w.stream;
            cublasHandle_t w_cublas = w.cublas;

            const int slot = w.h2d_slot;
            if (w.ev_h2d_armed[slot]) {
                auto tw0 = clock::now();
                CHECK_CUDA(cudaEventSynchronize(w.ev_h2d[slot].get()));
                w.ev_h2d_armed[slot] = false;
                t_contract_d2h_s += secs_since(tw0);
            }

            const int upair_idx = pair_to_upair[ij];
            const double* d_L_ij = d_L_chunk.get() + static_cast<size_t>(b) * aa_stride;
            const double* d_X_ij = d_X_pno.get() + u_x_off[upair_idx];
            const auto& prep = chunk_prep[b];

            const auto& ext_paos = u_ext_paos[upair_idx];
            const int npao_ext = is_strong ? static_cast<int>(ext_paos.size()) : npao_u;
            const int mul_od = off_diag ? 2 : 1;

            const int* d_ribfs_b = df_on_gpu ? (d_chunk_ribfs.get() + h_spans_pin.get()[b].ribf_off) : nullptr;
            const int* d_lmos_b = df_on_gpu ? (d_chunk_lmos.get() + h_lmo_off[b]) : nullptr;
            const int* d_paos_b = df_on_gpu ? (d_chunk_paos.get() + h_pao_off[b]) : nullptr;
            const int* d_ij_in_ext_b = is_strong ? (d_chunk_ij_in_ext.get() + h_ij_in_ext_off[b]) : nullptr;

            // Upload pair's compact per-RI-atom index maps in ONE single pinned H2D copy.
            if (df_on_gpu && !prep.atom_idx.empty()) {
                w.h_atom_idx[slot].ensure(prep.atom_idx.size(), "CCSD h_atom_idx");
                w.d_atom_idx.ensure(prep.atom_idx.size(), "CCSD d_atom_idx");
                std::memcpy(w.h_atom_idx[slot].get(), prep.atom_idx.data(), prep.atom_idx.size() * sizeof(int));
                CHECK_CUDA(cudaMemcpyAsync(w.d_atom_idx.get(), w.h_atom_idx[slot].get(),
                                           prep.atom_idx.size() * sizeof(int), cudaMemcpyHostToDevice, w_stream));
            }

            // Direct-to-state pointers when is_strong && sp_ptr->q_on_gpu (eliminates ALL Qma/Qab/i_Qk/i_Qa D2D copies!).
            const auto* sp_ptr = is_strong ? &st.strong_pairs[st.pair_to_strong_idx[ij]] : nullptr;
            const bool direct_q_dst = (is_strong && sp_ptr->q_on_gpu);

            // ---- Step 3.1: Small DF slices (q_pair, q_io, q_jo, q_iv, q_jv) + TRSMs ----
            auto ts0 = clock::now();
            const size_t n_io = static_cast<size_t>(naux_u) * static_cast<size_t>(nlmo_u);
            const size_t n_iv_pao = static_cast<size_t>(naux_u) * static_cast<size_t>(npao_u);
            const size_t n_iv = static_cast<size_t>(naux_u) * static_cast<size_t>(npno_u);

            w.d_B_pair.ensure(naux_u, "CCSD B_pair");
            double* p_B_io = direct_q_dst ? (st.d_i_Qk.get() + sp_ptr->qk_ij_off) : nullptr;
            double* p_B_jo = (direct_q_dst && off_diag) ? (st.d_i_Qk.get() + sp_ptr->qk_ji_off) : nullptr;
            double* p_B_iv = direct_q_dst ? (st.d_i_Qa.get() + sp_ptr->qa_ij_off) : nullptr;
            double* p_B_jv = (direct_q_dst && off_diag) ? (st.d_i_Qa.get() + sp_ptr->qa_ji_off) : nullptr;
            if (!direct_q_dst) {
                w.d_B_io.ensure(n_io, "CCSD B_io");
                p_B_io = w.d_B_io.get();
                w.d_B_iv.ensure(n_iv, "CCSD B_iv");
                p_B_iv = w.d_B_iv.get();
                if (off_diag) {
                    w.d_B_jo.ensure(n_io, "CCSD B_jo");
                    p_B_jo = w.d_B_jo.get();
                    w.d_B_jv.ensure(n_iv, "CCSD B_jv");
                    p_B_jv = w.d_B_jv.get();
                }
            }
            if (is_strong) {
                w.d_C_io.ensure(n_io, "CCSD C_io");
                w.d_C_iv.ensure(n_iv, "CCSD C_iv");
                if (off_diag) {
                    w.d_C_jo.ensure(n_io, "CCSD C_jo");
                    w.d_C_jv.ensure(n_iv, "CCSD C_jv");
                }
            }

            if (chunk_small_batched) {
                ccsd_unpack_small_strided_kernel<<<static_cast<unsigned int>(naux_u), 128, 0, w_stream>>>(
                    naux_u, nlmo_u, npno_u, L_max_chk, P_max_chk, W_max_chk,
                    off_diag ? 1 : 0, is_strong ? 1 : 0,
                    d_small_B_chunk.get() + static_cast<size_t>(b) * small_stride,
                    is_strong ? (d_small_C_chunk.get() + static_cast<size_t>(b) * small_stride) : nullptr,
                    w.d_B_pair.get(), p_B_io, p_B_jo, p_B_iv, p_B_jv,
                    is_strong ? w.d_C_io.get() : nullptr, (is_strong && off_diag) ? w.d_C_jo.get() : nullptr,
                    is_strong ? w.d_C_iv.get() : nullptr, (is_strong && off_diag) ? w.d_C_jv.get() : nullptr);
                CHECK_CUDA(cudaGetLastError());
            } else {
                w.d_q_iv_pao.ensure(n_iv_pao, "CCSD q_iv_pao");
                if (off_diag) w.d_q_jv_pao.ensure(n_iv_pao, "CCSD q_jv_pao");

                if (df_on_gpu) {
                    ccsd_gather_small_df_kernel<<<static_cast<unsigned int>(naux_u), 128, 0, w_stream>>>(
                        naux_u, nlmo_u, npao_u, i, j, naocc, nbf,
                        d_ribfs_b, d_lmos_b, d_paos_b,
                        d_q_to_center.get(), d_atom_nlmo.get(), d_atom_npao.get(),
                        d_atom_lmo_dense.get(), d_atom_pao_dense.get(),
                        d_qij_off.get(), d_qij_data.get(), d_qia_off.get(), d_qia_data.get(),
                        w.d_B_pair.get(), p_B_io, p_B_jo,
                        w.d_q_iv_pao.get(), off_diag ? w.d_q_jv_pao.get() : nullptr);
                    CHECK_CUDA(cudaGetLastError());
                } else {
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
                    CHECK_CUDA(cudaMemcpyAsync(w.d_B_pair.get(), h_qpair.data(), naux_u * sizeof(double), cudaMemcpyHostToDevice, w_stream));
                    CHECK_CUDA(cudaMemcpyAsync(p_B_io, h_qio.data(), n_io * sizeof(double), cudaMemcpyHostToDevice, w_stream));
                    if (off_diag) CHECK_CUDA(cudaMemcpyAsync(p_B_jo, h_qjo.data(), n_io * sizeof(double), cudaMemcpyHostToDevice, w_stream));
                    CHECK_CUDA(cudaMemcpyAsync(w.d_q_iv_pao.get(), h_qivp.data(), n_iv_pao * sizeof(double), cudaMemcpyHostToDevice, w_stream));
                    if (off_diag) CHECK_CUDA(cudaMemcpyAsync(w.d_q_jv_pao.get(), h_qjvp.data(), n_iv_pao * sizeof(double), cudaMemcpyHostToDevice, w_stream));
                    CHECK_CUDA(cudaStreamSynchronize(w_stream));
                }

                CHECK_CUBLAS(cublasDgemm(
                    w_cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                    npno_u, naux_u, npao_u, &one, d_X_ij, npno_u, w.d_q_iv_pao.get(), npao_u, &zero, p_B_iv, npno_u));
                if (off_diag) {
                    CHECK_CUBLAS(cublasDgemm(
                        w_cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                        npno_u, naux_u, npao_u, &one, d_X_ij, npno_u, w.d_q_jv_pao.get(), npao_u, &zero, p_B_jv, npno_u));
                }

                CHECK_CUBLAS(cublasDtrsm(
                    w_cublas, CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_T, CUBLAS_DIAG_NON_UNIT,
                    1, naux_u, &one, d_L_ij, A, w.d_B_pair.get(), 1));
                CHECK_CUBLAS(cublasDtrsm(
                    w_cublas, CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_T, CUBLAS_DIAG_NON_UNIT,
                    nlmo_u, naux_u, &one, d_L_ij, A, p_B_io, nlmo_u));
                CHECK_CUBLAS(cublasDtrsm(
                    w_cublas, CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_T, CUBLAS_DIAG_NON_UNIT,
                    npno_u, naux_u, &one, d_L_ij, A, p_B_iv, npno_u));
                if (off_diag) {
                    CHECK_CUBLAS(cublasDtrsm(
                        w_cublas, CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_T, CUBLAS_DIAG_NON_UNIT,
                        nlmo_u, naux_u, &one, d_L_ij, A, p_B_jo, nlmo_u));
                    CHECK_CUBLAS(cublasDtrsm(
                        w_cublas, CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_T, CUBLAS_DIAG_NON_UNIT,
                        npno_u, naux_u, &one, d_L_ij, A, p_B_jv, npno_u));
                }

                if (is_strong) {
                    CHECK_CUDA(cudaMemcpyAsync(w.d_C_io.get(), p_B_io, n_io * sizeof(double), cudaMemcpyDeviceToDevice, w_stream));
                    CHECK_CUDA(cudaMemcpyAsync(w.d_C_iv.get(), p_B_iv, n_iv * sizeof(double), cudaMemcpyDeviceToDevice, w_stream));
                    CHECK_CUBLAS(cublasDtrsm(
                        w_cublas, CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT,
                        nlmo_u, naux_u, &one, d_L_ij, A, w.d_C_io.get(), nlmo_u));
                    CHECK_CUBLAS(cublasDtrsm(
                        w_cublas, CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT,
                        npno_u, naux_u, &one, d_L_ij, A, w.d_C_iv.get(), npno_u));
                    if (off_diag) {
                        CHECK_CUDA(cudaMemcpyAsync(w.d_C_jo.get(), p_B_jo, n_io * sizeof(double), cudaMemcpyDeviceToDevice, w_stream));
                        CHECK_CUDA(cudaMemcpyAsync(w.d_C_jv.get(), p_B_jv, n_iv * sizeof(double), cudaMemcpyDeviceToDevice, w_stream));
                        CHECK_CUBLAS(cublasDtrsm(
                            w_cublas, CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT,
                            nlmo_u, naux_u, &one, d_L_ij, A, w.d_C_jo.get(), nlmo_u));
                        CHECK_CUBLAS(cublasDtrsm(
                            w_cublas, CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT,
                            npno_u, naux_u, &one, d_L_ij, A, w.d_C_jv.get(), npno_u));
                    }
                }
            }

            // Pack fused C_ijo [naux_u, mul_od * nlmo_u] & C_ijv [naux_u, mul_od * npno_u] when df_on_gpu && is_strong.
            const double* d_C_ijo_ptr = is_strong ? w.d_C_io.get() : nullptr;
            const double* d_C_ijv_ptr = is_strong ? w.d_C_iv.get() : nullptr;
            if (df_on_gpu && is_strong && off_diag) {
                w.d_C_ijo.ensure(2 * n_io, "CCSD C_ijo");
                w.d_C_ijv.ensure(2 * n_iv, "CCSD C_ijv");
                ccsd_pack_two_cols_kernel<<<static_cast<unsigned int>(naux_u), 128, 0, w_stream>>>(
                    naux_u, nlmo_u, w.d_C_io.get(), w.d_C_jo.get(), w.d_C_ijo.get());
                ccsd_pack_two_cols_kernel<<<static_cast<unsigned int>(naux_u), 128, 0, w_stream>>>(
                    naux_u, npno_u, w.d_C_iv.get(), w.d_C_jv.get(), w.d_C_ijv.get());
                CHECK_CUDA(cudaGetLastError());
                d_C_ijo_ptr = w.d_C_ijo.get();
                d_C_ijv_ptr = w.d_C_ijv.get();
            }
            t_chol_s += secs_since(ts0);

            // ---- Step 3.2: B_ov [naux_u, nlmo_u * npno_u] (+ K_oviv/K_ovjv for strong pairs) ----
            auto tov0 = clock::now();
            if (prof_ev) ev_a.record(w_stream);
            const size_t ov_row_elems = static_cast<size_t>(nlmo_u) * static_cast<size_t>(npno_u);
            const size_t total_ov_q = static_cast<size_t>(naux_u) * ov_row_elems;
            double* p_B_ov = direct_q_dst ? (st.d_Qma.get() + sp_ptr->qma_off) : nullptr;
            if (!direct_q_dst) {
                w.d_B_ov.ensure(total_ov_q, "CCSD B_ov");
                p_B_ov = w.d_B_ov.get();
            }
            double* p_B_ov_raw = p_B_ov;
            if (use_linv_trmm) {
                if (direct_q_dst) {
                    w.d_B_ov.ensure(total_ov_q, "CCSD B_ov_raw");
                    p_B_ov_raw = w.d_B_ov.get();
                } else {
                    w.d_B_ov_tmp.ensure(total_ov_q, "CCSD B_ov_tmp");
                    p_B_ov_raw = w.d_B_ov_tmp.get();
                }
            }

            if (df_on_gpu) {
                CHECK_CUDA(cudaMemsetAsync(p_B_ov_raw, 0, total_ov_q * sizeof(double), w_stream));
                const size_t m_ext = static_cast<size_t>(nlmo_u) * static_cast<size_t>(npao_ext);
                if (is_strong) {
                    const size_t k_ov_elems = m_ext * static_cast<size_t>(npno_u);
                    w.d_K_oviv.ensure(k_ov_elems, "CCSD K_oviv");
                    CHECK_CUDA(cudaMemsetAsync(w.d_K_oviv.get(), 0, k_ov_elems * sizeof(double), w_stream));
                    if (off_diag) {
                        w.d_K_ovjv.ensure(k_ov_elems, "CCSD K_ovjv");
                        CHECK_CUDA(cudaMemsetAsync(w.d_K_ovjv.get(), 0, k_ov_elems * sizeof(double), w_stream));
                    }
                }
                const int nv_comb = mul_od * npno_u;
                const int q_step_ov_dense = static_cast<int>(std::max<size_t>(
                    1, std::min<size_t>(naux_u, per_stream_tile_budget / std::max<size_t>(1, m_ext * sizeof(double)))));
                auto is_dense_ov = [&](const PairAtomRunHost& r) {
                    return (r.n_m == nlmo_u && r.n_u == npao_u && r.n_v == npao_ext);
                };

                size_t ri = 0;
                while (ri < prep.runs.size()) {
                    const auto& run0 = prep.runs[ri];
                    if (run0.n_m == 0 || run0.n_v == 0) {
                        ++ri;
                        continue;
                    }
                    // Coalesce consecutive fully-dense RI atoms into ONE big super-tile:
                    // keeps fast atom-reused gather AND eliminates per-atom scatter-add / tiny k GEMMs!
                    if (is_dense_ov(run0) && run0.n_q <= q_step_ov_dense) {
                        int qn_big = run0.n_q;
                        size_t rj = ri + 1;
                        while (rj < prep.runs.size() && is_dense_ov(prep.runs[rj]) &&
                               qn_big + prep.runs[rj].n_q <= q_step_ov_dense) {
                            qn_big += prep.runs[rj].n_q;
                            ++rj;
                        }
                        const int q_start_big = run0.q_start;
                        w.d_ov_tile1.ensure(static_cast<size_t>(qn_big) * m_ext, "CCSD q_ov_dense tile");

                        for (size_t rk = ri; rk < rj; ++rk) {
                            const auto& rk_run = prep.runs[rk];
                            const int npao_q = h_atom_npao[rk_run.center];
                            const int* d_v_loc = w.d_atom_idx.get() + rk_run.v_loc_off;
                            const int* d_m_loc = w.d_atom_idx.get() + rk_run.m_loc_off;
                            dim3 grid(static_cast<unsigned int>(nlmo_u),
                                      static_cast<unsigned int>((npao_ext + 127) / 128), 1);
                            ccsd_gather_qov_atom_kernel<<<grid, 128, 0, w_stream>>>(
                                rk_run.n_q, nlmo_u, npao_ext, npao_q,
                                d_ribfs_b + rk_run.q_start, d_m_loc, d_v_loc,
                                d_qia_off.get(), d_qia_data.get(),
                                w.d_ov_tile1.get() + static_cast<size_t>(rk_run.q_start - q_start_big) * m_ext);
                            CHECK_CUDA(cudaGetLastError());
                        }

                        // First npao_u cols ARE pair_paos -> zero extract_cols copy!
                        CHECK_CUBLAS(cublasDgemm(
                            w_cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                            npno_u, qn_big * nlmo_u, npao_u,
                            &one, d_X_ij, npno_u, w.d_ov_tile1.get(), npao_ext,
                            &zero, p_B_ov_raw + static_cast<size_t>(q_start_big) * ov_row_elems, npno_u));

                        if (is_strong) {
                            CHECK_CUBLAS(cublasDgemm(
                                w_cublas, CUBLAS_OP_N, CUBLAS_OP_T,
                                npno_u, static_cast<int>(m_ext), qn_big,
                                &one, w.d_C_iv.get() + static_cast<size_t>(q_start_big) * npno_u, npno_u,
                                w.d_ov_tile1.get(), static_cast<int>(m_ext),
                                &one, w.d_K_oviv.get(), npno_u));
                            if (off_diag) {
                                CHECK_CUBLAS(cublasDgemm(
                                    w_cublas, CUBLAS_OP_N, CUBLAS_OP_T,
                                    npno_u, static_cast<int>(m_ext), qn_big,
                                    &one, w.d_C_jv.get() + static_cast<size_t>(q_start_big) * npno_u, npno_u,
                                    w.d_ov_tile1.get(), static_cast<int>(m_ext),
                                    &one, w.d_K_ovjv.get(), npno_u));
                            }
                        }
                        ri = rj;
                        continue;
                    }

                    // Sparse RI atom (or tight tile cap): compact active (M_c, U_c, V_c) path.
                    const auto& run = run0;
                    const int npao_q = h_atom_npao[run.center];
                    const int* d_u_pao = w.d_atom_idx.get() + run.u_pao_off;
                    const int* d_v_ext = w.d_atom_idx.get() + run.v_ext_off;
                    const int* d_v_loc = w.d_atom_idx.get() + run.v_loc_off;
                    const int* d_m_lmo = w.d_atom_idx.get() + run.m_lmo_off;
                    const int* d_m_loc = w.d_atom_idx.get() + run.m_loc_off;

                    const double* d_X_c_ptr = d_X_ij;
                    if (run.n_u > 0 && run.n_u < npao_u) {
                        w.d_X_c.ensure(static_cast<size_t>(run.n_u) * npno_u, "CCSD X_c");
                        ccsd_gather_rows_kernel<<<static_cast<unsigned int>(run.n_u), 128, 0, w_stream>>>(
                            run.n_u, npno_u, d_u_pao, d_X_ij, w.d_X_c.get());
                        CHECK_CUDA(cudaGetLastError());
                        d_X_c_ptr = w.d_X_c.get();
                    }

                    const size_t mv_c = static_cast<size_t>(run.n_m) * static_cast<size_t>(run.n_v);
                    const size_t per_q_bytes =
                        (mv_c + ((run.n_m < nlmo_u) ? static_cast<size_t>(run.n_m) * npno_u : 0)) * sizeof(double);
                    const int q_step = static_cast<int>(std::max<size_t>(
                        1, std::min<size_t>(run.n_q, per_stream_tile_budget / std::max<size_t>(1, per_q_bytes))));
                    w.d_ov_tile1.ensure(static_cast<size_t>(q_step) * mv_c, "CCSD q_ov_atom tile");
                    if (run.n_u > 0 && run.n_m < nlmo_u) {
                        w.d_ov_tile2.ensure(static_cast<size_t>(q_step) * run.n_m * npno_u, "CCSD bov_atom tile");
                    }
                    if (is_strong) {
                        w.d_tmp_K.ensure(mv_c * static_cast<size_t>(nv_comb), "CCSD tmp_Kov");
                    }

                    for (int q_sub = 0; q_sub < run.n_q; q_sub += q_step) {
                        const int qn = std::min(q_step, run.n_q - q_sub);
                        const int q_abs = run.q_start + q_sub;
                        dim3 grid(static_cast<unsigned int>(run.n_m),
                                  static_cast<unsigned int>((run.n_v + 127) / 128), 1);
                        ccsd_gather_qov_atom_kernel<<<grid, 128, 0, w_stream>>>(
                            qn, run.n_m, run.n_v, npao_q,
                            d_ribfs_b + q_abs, d_m_loc, d_v_loc,
                            d_qia_off.get(), d_qia_data.get(), w.d_ov_tile1.get());
                        CHECK_CUDA(cudaGetLastError());

                        if (run.n_u > 0) {
                            double* bov_dst = (run.n_m == nlmo_u)
                                                  ? (p_B_ov_raw + static_cast<size_t>(q_abs) * ov_row_elems)
                                                  : w.d_ov_tile2.get();
                            CHECK_CUBLAS(cublasDgemm(
                                w_cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                                npno_u, qn * run.n_m, run.n_u,
                                &one, d_X_c_ptr, npno_u, w.d_ov_tile1.get(), run.n_v,
                                &zero, bov_dst, npno_u));
                            if (run.n_m < nlmo_u) {
                                dim3 sgrid(static_cast<unsigned int>(qn), static_cast<unsigned int>(run.n_m), 1);
                                ccsd_scatter_bov_atom_kernel<<<sgrid, 64, 0, w_stream>>>(
                                    qn, run.n_m, nlmo_u, npno_u, d_m_lmo,
                                    w.d_ov_tile2.get(), p_B_ov_raw + static_cast<size_t>(q_abs) * ov_row_elems);
                                CHECK_CUDA(cudaGetLastError());
                            }
                        }

                        if (is_strong) {
                            CHECK_CUBLAS(cublasDgemm(
                                w_cublas, CUBLAS_OP_N, CUBLAS_OP_T,
                                nv_comb, static_cast<int>(mv_c), qn,
                                &one, d_C_ijv_ptr + static_cast<size_t>(q_abs) * nv_comb, nv_comb,
                                w.d_ov_tile1.get(), static_cast<int>(mv_c),
                                &zero, w.d_tmp_K.get(), nv_comb));
                            dim3 kgrid(static_cast<unsigned int>(run.n_m), static_cast<unsigned int>(run.n_v), 1);
                            ccsd_scatter_add_kov_kernel<<<kgrid, 64, 0, w_stream>>>(
                                run.n_m, run.n_v, npno_u, npao_ext, off_diag ? 1 : 0,
                                d_m_lmo, d_v_ext, w.d_tmp_K.get(),
                                w.d_K_oviv.get(), off_diag ? w.d_K_ovjv.get() : nullptr);
                            CHECK_CUDA(cudaGetLastError());
                        }
                    }
                    ++ri;
                }
            } else if (!is_strong) {
                const size_t per_q_ov = static_cast<size_t>(nlmo_u) * static_cast<size_t>(npao_u) * sizeof(double);
                const int q_blk = static_cast<int>(std::max<size_t>(
                    1, std::min<size_t>(naux_u, per_stream_tile_budget / std::max<size_t>(1, per_q_ov))));
                w.d_ov_tile1.ensure(static_cast<size_t>(q_blk) * nlmo_u * npao_u, "CCSD q_ov_pao tile");

                for (int q0 = 0; q0 < naux_u; q0 += q_blk) {
                    const int qn = std::min(q_blk, naux_u - q0);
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
                    CHECK_CUDA(cudaMemcpyAsync(w.d_ov_tile1.get(), hp, el * sizeof(double),
                                               cudaMemcpyHostToDevice, w_stream));
                    CHECK_CUBLAS(cublasDgemm(
                        w_cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                        npno_u, qn * nlmo_u, npao_u,
                        &one, d_X_ij, npno_u, w.d_ov_tile1.get(), npao_u,
                        &zero, p_B_ov_raw + static_cast<size_t>(q0) * ov_row_elems, npno_u));
                    if (q0 + q_blk < naux_u) CHECK_CUDA(cudaStreamSynchronize(w_stream));
                }
            } else {
                const size_t m_ext = static_cast<size_t>(nlmo_u) * static_cast<size_t>(npao_ext);
                const size_t k_ov_elems = m_ext * static_cast<size_t>(npno_u);
                w.d_K_oviv.ensure(k_ov_elems, "CCSD K_oviv");
                CHECK_CUDA(cudaMemsetAsync(w.d_K_oviv.get(), 0, k_ov_elems * sizeof(double), w_stream));
                if (off_diag) {
                    w.d_K_ovjv.ensure(k_ov_elems, "CCSD K_ovjv");
                    CHECK_CUDA(cudaMemsetAsync(w.d_K_ovjv.get(), 0, k_ov_elems * sizeof(double), w_stream));
                }

                const size_t per_q_ov = static_cast<size_t>(nlmo_u) * (static_cast<size_t>(npao_ext) + npao_u) * sizeof(double);
                const int q_blk = static_cast<int>(std::max<size_t>(
                    1, std::min<size_t>(naux_u, per_stream_tile_budget / std::max<size_t>(1, per_q_ov))));
                w.d_ov_tile1.ensure(static_cast<size_t>(q_blk) * m_ext, "CCSD q_ov_ext tile");
                w.d_ov_tile2.ensure(static_cast<size_t>(q_blk) * nlmo_u * npao_u, "CCSD q_ov_pao tile");

                for (int q0 = 0; q0 < naux_u; q0 += q_blk) {
                    const int qn = std::min(q_blk, naux_u - q0);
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
                    CHECK_CUDA(cudaMemcpyAsync(w.d_ov_tile1.get(), hp, el * sizeof(double),
                                               cudaMemcpyHostToDevice, w_stream));

                    ccsd_extract_cols_kernel<<<static_cast<unsigned int>(qn * nlmo_u), 128, 0, w_stream>>>(
                        qn * nlmo_u, npao_ext, npao_u, d_ij_in_ext_b, w.d_ov_tile1.get(), w.d_ov_tile2.get());
                    CHECK_CUDA(cudaGetLastError());

                    CHECK_CUBLAS(cublasDgemm(
                        w_cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                        npno_u, qn * nlmo_u, npao_u,
                        &one, d_X_ij, npno_u, w.d_ov_tile2.get(), npao_u,
                        &zero, p_B_ov_raw + static_cast<size_t>(q0) * ov_row_elems, npno_u));

                    CHECK_CUBLAS(cublasDgemm(
                        w_cublas, CUBLAS_OP_N, CUBLAS_OP_T,
                        npno_u, static_cast<int>(m_ext), qn,
                        &one, w.d_C_iv.get() + static_cast<size_t>(q0) * npno_u, npno_u,
                        w.d_ov_tile1.get(), static_cast<int>(m_ext),
                        &one, w.d_K_oviv.get(), npno_u));
                    if (off_diag) {
                        CHECK_CUBLAS(cublasDgemm(
                            w_cublas, CUBLAS_OP_N, CUBLAS_OP_T,
                            npno_u, static_cast<int>(m_ext), qn,
                            &one, w.d_C_jv.get() + static_cast<size_t>(q0) * npno_u, npno_u,
                            w.d_ov_tile1.get(), static_cast<int>(m_ext),
                            &one, w.d_K_ovjv.get(), npno_u));
                    }
                    if (q0 + q_blk < naux_u) CHECK_CUDA(cudaStreamSynchronize(w_stream));
                }
            }

            // B_ov = L_ij^{-1} * q_ov_raw (parallel DTRMM via chunk-batched L_inv, fallback DTRSM)
            if (prof_ev) ev_b.record(w_stream);
            if (use_linv_trmm) {
                const double* d_Linv_ij = d_L_inv_chunk.get() + static_cast<size_t>(b) * aa_stride;
                CHECK_CUBLAS(cublasDtrmm(
                    w_cublas, CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_T, CUBLAS_DIAG_NON_UNIT,
                    static_cast<int>(ov_row_elems), naux_u, &one, d_Linv_ij, A,
                    p_B_ov_raw, static_cast<int>(ov_row_elems),
                    p_B_ov, static_cast<int>(ov_row_elems)));
            } else {
                CHECK_CUBLAS(cublasDtrsm(
                    w_cublas, CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_T, CUBLAS_DIAG_NON_UNIT,
                    static_cast<int>(ov_row_elems), naux_u, &one, d_L_ij, A, p_B_ov, static_cast<int>(ov_row_elems)));
            }
            if (prof_ev) ev_c.record(w_stream);
            t_ov_s += secs_since(tov0);

            // ---- Step 3.3: B_vv [naux_u, npno_u^2] (+ K_iovv/K_jovv for strong pairs) ----
            auto tvv0 = clock::now();
            const size_t vv_row_elems = static_cast<size_t>(npno_u) * static_cast<size_t>(npno_u);
            const size_t total_vv_q = static_cast<size_t>(naux_u) * vv_row_elems;
            w.d_B_vv.ensure(total_vv_q, "CCSD B_vv");
            double* p_B_vv = w.d_B_vv.get();

            if (df_on_gpu) {
                CHECK_CUDA(cudaMemsetAsync(p_B_vv, 0, total_vv_q * sizeof(double), w_stream));
                if (is_strong) {
                    const size_t k_io_elems = static_cast<size_t>(nlmo_u) * static_cast<size_t>(npao_ext) * static_cast<size_t>(npno_u);
                    w.d_K_iovv.ensure(k_io_elems, "CCSD K_iovv");
                    CHECK_CUDA(cudaMemsetAsync(w.d_K_iovv.get(), 0, k_io_elems * sizeof(double), w_stream));
                    if (off_diag) {
                        w.d_K_jovv.ensure(k_io_elems, "CCSD K_jovv");
                        CHECK_CUDA(cudaMemsetAsync(w.d_K_jovv.get(), 0, k_io_elems * sizeof(double), w_stream));
                    }
                }
                const int nm_comb = mul_od * nlmo_u;
                const int n_e_dense = is_strong ? (npao_ext - npao_u) : 0;
                const size_t tmp_E_dense_elems =
                    static_cast<size_t>(nm_comb) * static_cast<size_t>(n_e_dense) * static_cast<size_t>(npao_u);
                const bool use_dual_E_dense =
                    is_strong && (n_e_dense > 0) && (npno_u > nm_comb) &&
                    (tmp_E_dense_elems * sizeof(double) <= per_stream_tile_budget / 2);
                const int nv_p1_dense = use_dual_E_dense ? npao_u : npao_ext;
                const size_t per_q_vv_dense =
                    (static_cast<size_t>(nv_p1_dense) * npao_u + static_cast<size_t>(nv_p1_dense) * npno_u) *
                    sizeof(double);
                const int q_step_vv_dense = static_cast<int>(std::max<size_t>(
                    1, std::min<size_t>(naux_u, per_stream_tile_budget / std::max<size_t>(1, per_q_vv_dense))));
                auto is_dense_vv = [&](const PairAtomRunHost& r) {
                    return (r.n_u == npao_u && r.n_v == npao_ext);
                };

                size_t ri = 0;
                while (ri < prep.runs.size()) {
                    const auto& run0 = prep.runs[ri];
                    if (run0.n_u == 0 || run0.n_v == 0) {
                        ++ri;
                        continue;
                    }
                    // Coalesce consecutive fully-dense RI atoms into ONE big super-tile:
                    // keeps fast atom-reused shared-mem gather AND eliminates per-atom scatter-add & small-batch GEMMs!
                    if (is_dense_vv(run0) && run0.n_q <= q_step_vv_dense) {
                        int qn_big = run0.n_q;
                        size_t rj = ri + 1;
                        while (rj < prep.runs.size() && is_dense_vv(prep.runs[rj]) &&
                               qn_big + prep.runs[rj].n_q <= q_step_vv_dense) {
                            qn_big += prep.runs[rj].n_q;
                            ++rj;
                        }
                        const int q_start_big = run0.q_start;
                        const size_t p1_q_stride = static_cast<size_t>(nv_p1_dense) * static_cast<size_t>(npao_u);
                        w.d_vv_tile1.ensure(static_cast<size_t>(qn_big) * p1_q_stride, "CCSD q_ab_dense tile");
                        w.d_vv_tile2.ensure(static_cast<size_t>(qn_big) * nv_p1_dense * npno_u, "CCSD q_vv_dense out");

                        if (prof_ev) ev_g.record(w_stream);
                        for (size_t rk = ri; rk < rj; ++rk) {
                            const auto& rk_run = prep.runs[rk];
                            const int npao_q = h_atom_npao[rk_run.center];
                            const int* d_uv_map_c = d_atom_uv_map.get() + h_atom_uv_off[rk_run.center];
                            const int* d_u_loc = w.d_atom_idx.get() + rk_run.u_loc_off;
                            const int* d_v_loc = w.d_atom_idx.get() + rk_run.v_loc_off;
                            dim3 grid(static_cast<unsigned int>(nv_p1_dense),
                                      static_cast<unsigned int>((npao_u + 127) / 128), 1);
                            ccsd_gather_qab_atom_kernel<<<grid, 128, 0, w_stream>>>(
                                rk_run.n_q, nv_p1_dense, npao_u, npao_q,
                                d_ribfs_b + rk_run.q_start, d_v_loc, d_u_loc, d_uv_map_c,
                                d_qab_off.get(), d_qab_data.get(),
                                w.d_vv_tile1.get() + static_cast<size_t>(rk_run.q_start - q_start_big) * p1_q_stride);
                            CHECK_CUDA(cudaGetLastError());
                        }
                        if (prof_ev) {
                            ev_h.record(w_stream);
                            CHECK_CUDA(cudaEventSynchronize(ev_h.get()));
                            ev_qab_gath_s += ev_ms(ev_g, ev_h);
                        }

                        // ONE big contiguous DGEMM across all coalesced atoms: out [qn_big * nv_p1, npno_u] = qab * X_ij
                        CHECK_CUBLAS(cublasDgemm(
                            w_cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                            npno_u, qn_big * nv_p1_dense, npao_u,
                            &one, d_X_ij, npno_u, w.d_vv_tile1.get(), npao_u,
                            &zero, w.d_vv_tile2.get(), npno_u));

                        // ONE big strided-batched B_vv_raw across all qn_big (first npao_u rows ARE pair_paos!)
                        CHECK_CUBLAS(cublasDgemmStridedBatched(
                            w_cublas, CUBLAS_OP_N, CUBLAS_OP_T,
                            npno_u, npno_u, npao_u,
                            &one, w.d_vv_tile2.get(), npno_u, static_cast<long long>(nv_p1_dense) * npno_u,
                            d_X_ij, npno_u, 0LL,
                            &zero, p_B_vv + static_cast<size_t>(q_start_big) * vv_row_elems, npno_u,
                            static_cast<long long>(vv_row_elems), qn_big));

                        // Direct beta=1.0 K_iovv/K_jovv accumulation (zero d_tmp_K, zero scatter-add!)
                        if (is_strong) {
                            const int vp1 = nv_p1_dense * npno_u;
                            const int ldc_k = npao_ext * npno_u;
                            CHECK_CUBLAS(cublasDgemm(
                                w_cublas, CUBLAS_OP_N, CUBLAS_OP_T,
                                vp1, nlmo_u, qn_big,
                                &one, w.d_vv_tile2.get(), vp1,
                                w.d_C_io.get() + static_cast<size_t>(q_start_big) * nlmo_u, nlmo_u,
                                &one, w.d_K_iovv.get(), ldc_k));
                            if (off_diag) {
                                CHECK_CUBLAS(cublasDgemm(
                                    w_cublas, CUBLAS_OP_N, CUBLAS_OP_T,
                                    vp1, nlmo_u, qn_big,
                                    &one, w.d_vv_tile2.get(), vp1,
                                    w.d_C_jo.get() + static_cast<size_t>(q_start_big) * nlmo_u, nlmo_u,
                                    &one, w.d_K_jovv.get(), ldc_k));
                            }
                        }

                        // Sub-pass 2 (Path 2 dual contraction on E = [npao_u..npao_ext-1] when npno_u > mul_od * nlmo_u)
                        if (use_dual_E_dense) {
                            w.d_vv_tile3.ensure(tmp_E_dense_elems, "CCSD tmp_E_dense");
                            CHECK_CUDA(cudaMemsetAsync(w.d_vv_tile3.get(), 0, tmp_E_dense_elems * sizeof(double), w_stream));
                            const size_t eu = static_cast<size_t>(n_e_dense) * static_cast<size_t>(npao_u);
                            const int q_stepE = static_cast<int>(std::max<size_t>(
                                1, std::min<size_t>(qn_big, (per_stream_tile_budget / 2) / std::max<size_t>(1, eu * sizeof(double)))));
                            size_t rk = ri;
                            while (rk < rj) {
                                int qn_e = 0;
                                size_t rl = rk;
                                const int q_start_e = prep.runs[rk].q_start;
                                if (prep.runs[rk].n_q <= q_stepE) {
                                    while (rl < rj && qn_e + prep.runs[rl].n_q <= q_stepE) {
                                        qn_e += prep.runs[rl].n_q;
                                        ++rl;
                                    }
                                    w.d_vv_tile1.ensure(static_cast<size_t>(qn_e) * eu, "CCSD q_ab_E_dense");
                                    if (prof_ev) ev_g.record(w_stream);
                                    for (size_t rm = rk; rm < rl; ++rm) {
                                        const auto& rm_run = prep.runs[rm];
                                        const int npao_q = h_atom_npao[rm_run.center];
                                        const int* d_uv_map_c = d_atom_uv_map.get() + h_atom_uv_off[rm_run.center];
                                        const int* d_u_loc = w.d_atom_idx.get() + rm_run.u_loc_off;
                                        const int* d_v_loc = w.d_atom_idx.get() + rm_run.v_loc_off;
                                        dim3 grid(static_cast<unsigned int>(n_e_dense),
                                                  static_cast<unsigned int>((npao_u + 127) / 128), 1);
                                        ccsd_gather_qab_atom_kernel<<<grid, 128, 0, w_stream>>>(
                                            rm_run.n_q, n_e_dense, npao_u, npao_q,
                                            d_ribfs_b + rm_run.q_start, d_v_loc + npao_u, d_u_loc, d_uv_map_c,
                                            d_qab_off.get(), d_qab_data.get(),
                                            w.d_vv_tile1.get() + static_cast<size_t>(rm_run.q_start - q_start_e) * eu);
                                        CHECK_CUDA(cudaGetLastError());
                                    }
                                    if (prof_ev) {
                                        ev_h.record(w_stream);
                                        CHECK_CUDA(cudaEventSynchronize(ev_h.get()));
                                        ev_qab_gath_s += ev_ms(ev_g, ev_h);
                                    }
                                    CHECK_CUBLAS(cublasDgemm(
                                        w_cublas, CUBLAS_OP_N, CUBLAS_OP_T,
                                        static_cast<int>(eu), nm_comb, qn_e,
                                        &one, w.d_vv_tile1.get(), static_cast<int>(eu),
                                        d_C_ijo_ptr + static_cast<size_t>(q_start_e) * nm_comb, nm_comb,
                                        &one, w.d_vv_tile3.get(), static_cast<int>(eu)));
                                    rk = rl;
                                } else {
                                    const auto& rk_run = prep.runs[rk];
                                    const int npao_q = h_atom_npao[rk_run.center];
                                    const int* d_uv_map_c = d_atom_uv_map.get() + h_atom_uv_off[rk_run.center];
                                    const int* d_u_loc = w.d_atom_idx.get() + rk_run.u_loc_off;
                                    const int* d_v_loc = w.d_atom_idx.get() + rk_run.v_loc_off;
                                    w.d_vv_tile1.ensure(static_cast<size_t>(q_stepE) * eu, "CCSD q_ab_E_sub");
                                    for (int q_sub = 0; q_sub < rk_run.n_q; q_sub += q_stepE) {
                                        const int qn = std::min(q_stepE, rk_run.n_q - q_sub);
                                        const int q_abs = rk_run.q_start + q_sub;
                                        if (prof_ev) ev_g.record(w_stream);
                                        dim3 grid(static_cast<unsigned int>(n_e_dense),
                                                  static_cast<unsigned int>((npao_u + 127) / 128), 1);
                                        ccsd_gather_qab_atom_kernel<<<grid, 128, 0, w_stream>>>(
                                            qn, n_e_dense, npao_u, npao_q,
                                            d_ribfs_b + q_abs, d_v_loc + npao_u, d_u_loc, d_uv_map_c,
                                            d_qab_off.get(), d_qab_data.get(), w.d_vv_tile1.get());
                                        CHECK_CUDA(cudaGetLastError());
                                        if (prof_ev) {
                                            ev_h.record(w_stream);
                                            CHECK_CUDA(cudaEventSynchronize(ev_h.get()));
                                            ev_qab_gath_s += ev_ms(ev_g, ev_h);
                                        }
                                        CHECK_CUBLAS(cublasDgemm(
                                            w_cublas, CUBLAS_OP_N, CUBLAS_OP_T,
                                            static_cast<int>(eu), nm_comb, qn,
                                            &one, w.d_vv_tile1.get(), static_cast<int>(eu),
                                            d_C_ijo_ptr + static_cast<size_t>(q_abs) * nm_comb, nm_comb,
                                            &one, w.d_vv_tile3.get(), static_cast<int>(eu)));
                                    }
                                    ++rk;
                                }
                            }
                            // Direct beta=1.0 strided-batched write into d_K_iovv[:, npao_u..npao_ext-1, :] (zero scatter!)
                            CHECK_CUBLAS(cublasDgemmStridedBatched(
                                w_cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                                npno_u, n_e_dense, npao_u,
                                &one, d_X_ij, npno_u, 0LL,
                                w.d_vv_tile3.get(), npao_u, static_cast<long long>(eu),
                                &one, w.d_K_iovv.get() + static_cast<size_t>(npao_u) * npno_u, npno_u,
                                static_cast<long long>(npao_ext) * npno_u, nlmo_u));
                            if (off_diag) {
                                CHECK_CUBLAS(cublasDgemmStridedBatched(
                                    w_cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                                    npno_u, n_e_dense, npao_u,
                                    &one, d_X_ij, npno_u, 0LL,
                                    w.d_vv_tile3.get() + static_cast<size_t>(nlmo_u) * eu, npao_u,
                                    static_cast<long long>(eu),
                                    &one, w.d_K_jovv.get() + static_cast<size_t>(npao_u) * npno_u, npno_u,
                                    static_cast<long long>(npao_ext) * npno_u, nlmo_u));
                            }
                        }

                        ri = rj;
                        continue;
                    }

                    // Sparse RI atom (or tight tile cap): compact active (U_c, V_c) path.
                    const auto& run = run0;
                    const int npao_q = h_atom_npao[run.center];
                    const int* d_uv_map_c = d_atom_uv_map.get() + h_atom_uv_off[run.center];
                    const int* d_u_pao = w.d_atom_idx.get() + run.u_pao_off;
                    const int* d_u_loc = w.d_atom_idx.get() + run.u_loc_off;
                    const int* d_v_ext = w.d_atom_idx.get() + run.v_ext_off;
                    const int* d_v_loc = w.d_atom_idx.get() + run.v_loc_off;

                    const double* d_X_c_ptr = d_X_ij;
                    if (run.n_u < npao_u) {
                        w.d_X_c.ensure(static_cast<size_t>(run.n_u) * npno_u, "CCSD X_c");
                        ccsd_gather_rows_kernel<<<static_cast<unsigned int>(run.n_u), 128, 0, w_stream>>>(
                            run.n_u, npno_u, d_u_pao, d_X_ij, w.d_X_c.get());
                        CHECK_CUDA(cudaGetLastError());
                        d_X_c_ptr = w.d_X_c.get();
                    }

                    const int n_e = is_strong ? (run.n_v - run.n_u) : 0;
                    const size_t tmp_E_elems =
                        static_cast<size_t>(nm_comb) * static_cast<size_t>(n_e) * static_cast<size_t>(run.n_u);
                    const bool use_dual_E =
                        is_strong && (n_e > 0) && (npno_u > nm_comb) &&
                        (tmp_E_elems * sizeof(double) <= per_stream_tile_budget / 2);

                    const int nv_p1 = use_dual_E ? run.n_u : run.n_v;
                    const size_t per_q_p1 =
                        (static_cast<size_t>(nv_p1) * run.n_u + static_cast<size_t>(nv_p1) * npno_u) * sizeof(double);
                    const int q_step1 = static_cast<int>(std::max<size_t>(
                        1, std::min<size_t>(run.n_q, per_stream_tile_budget / std::max<size_t>(1, per_q_p1))));
                    w.d_vv_tile1.ensure(static_cast<size_t>(q_step1) * nv_p1 * run.n_u, "CCSD q_ab_atom tile");
                    w.d_vv_tile2.ensure(static_cast<size_t>(q_step1) * nv_p1 * npno_u, "CCSD q_vv_out tile");
                    if (is_strong) {
                        w.d_tmp_K.ensure(static_cast<size_t>(nm_comb) * nv_p1 * npno_u, "CCSD tmp_Kiovv");
                    }

                    for (int q_sub = 0; q_sub < run.n_q; q_sub += q_step1) {
                        const int qn = std::min(q_step1, run.n_q - q_sub);
                        const int q_abs = run.q_start + q_sub;
                        if (prof_ev) ev_g.record(w_stream);
                        dim3 grid(static_cast<unsigned int>(nv_p1),
                                  static_cast<unsigned int>((run.n_u + 127) / 128), 1);
                        ccsd_gather_qab_atom_kernel<<<grid, 128, 0, w_stream>>>(
                            qn, nv_p1, run.n_u, npao_q,
                            d_ribfs_b + q_abs, d_v_loc, d_u_loc, d_uv_map_c,
                            d_qab_off.get(), d_qab_data.get(), w.d_vv_tile1.get());
                        CHECK_CUDA(cudaGetLastError());
                        if (prof_ev) {
                            ev_h.record(w_stream);
                            CHECK_CUDA(cudaEventSynchronize(ev_h.get()));
                            ev_qab_gath_s += ev_ms(ev_g, ev_h);
                        }

                        CHECK_CUBLAS(cublasDgemm(
                            w_cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                            npno_u, qn * nv_p1, run.n_u,
                            &one, d_X_c_ptr, npno_u, w.d_vv_tile1.get(), run.n_u,
                            &zero, w.d_vv_tile2.get(), npno_u));

                        CHECK_CUBLAS(cublasDgemmStridedBatched(
                            w_cublas, CUBLAS_OP_N, CUBLAS_OP_T,
                            npno_u, npno_u, run.n_u,
                            &one, w.d_vv_tile2.get(), npno_u, static_cast<long long>(nv_p1) * npno_u,
                            d_X_c_ptr, npno_u, 0LL,
                            &zero, p_B_vv + static_cast<size_t>(q_abs) * vv_row_elems, npno_u,
                            static_cast<long long>(vv_row_elems), qn));

                        if (is_strong) {
                            const int vp1 = nv_p1 * npno_u;
                            CHECK_CUBLAS(cublasDgemm(
                                w_cublas, CUBLAS_OP_N, CUBLAS_OP_T,
                                vp1, nm_comb, qn,
                                &one, w.d_vv_tile2.get(), vp1,
                                d_C_ijo_ptr + static_cast<size_t>(q_abs) * nm_comb, nm_comb,
                                &zero, w.d_tmp_K.get(), vp1));
                            dim3 kgrid(static_cast<unsigned int>(nm_comb), static_cast<unsigned int>(nv_p1), 1);
                            ccsd_scatter_add_kiovv_kernel<<<kgrid, 64, 0, w_stream>>>(
                                nlmo_u, nv_p1, npno_u, npao_ext, off_diag ? 1 : 0,
                                d_v_ext, w.d_tmp_K.get(),
                                w.d_K_iovv.get(), off_diag ? w.d_K_jovv.get() : nullptr);
                            CHECK_CUDA(cudaGetLastError());
                        }
                    }

                    if (use_dual_E) {
                        w.d_vv_tile3.ensure(tmp_E_elems, "CCSD tmp_E_dual");
                        CHECK_CUDA(cudaMemsetAsync(w.d_vv_tile3.get(), 0, tmp_E_elems * sizeof(double), w_stream));
                        const size_t per_q_e = static_cast<size_t>(n_e) * run.n_u * sizeof(double);
                        const int q_stepE = static_cast<int>(std::max<size_t>(
                            1, std::min<size_t>(run.n_q, (per_stream_tile_budget / 2) / std::max<size_t>(1, per_q_e))));
                        w.d_vv_tile1.ensure(static_cast<size_t>(q_stepE) * n_e * run.n_u, "CCSD q_ab_E tile");
                        w.d_tmp_K.ensure(static_cast<size_t>(nm_comb) * n_e * npno_u, "CCSD tmp_Kiovv_E");

                        const int eu = n_e * run.n_u;
                        for (int q_sub = 0; q_sub < run.n_q; q_sub += q_stepE) {
                            const int qn = std::min(q_stepE, run.n_q - q_sub);
                            const int q_abs = run.q_start + q_sub;
                            if (prof_ev) ev_g.record(w_stream);
                            dim3 grid(static_cast<unsigned int>(n_e),
                                      static_cast<unsigned int>((run.n_u + 127) / 128), 1);
                            ccsd_gather_qab_atom_kernel<<<grid, 128, 0, w_stream>>>(
                                qn, n_e, run.n_u, npao_q,
                                d_ribfs_b + q_abs, d_v_loc + run.n_u, d_u_loc, d_uv_map_c,
                                d_qab_off.get(), d_qab_data.get(), w.d_vv_tile1.get());
                            CHECK_CUDA(cudaGetLastError());
                            if (prof_ev) {
                                ev_h.record(w_stream);
                                CHECK_CUDA(cudaEventSynchronize(ev_h.get()));
                                ev_qab_gath_s += ev_ms(ev_g, ev_h);
                            }

                            CHECK_CUBLAS(cublasDgemm(
                                w_cublas, CUBLAS_OP_N, CUBLAS_OP_T,
                                eu, nm_comb, qn,
                                &one, w.d_vv_tile1.get(), eu,
                                d_C_ijo_ptr + static_cast<size_t>(q_abs) * nm_comb, nm_comb,
                                &one, w.d_vv_tile3.get(), eu));
                        }
                        CHECK_CUBLAS(cublasDgemm(
                            w_cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                            npno_u, nm_comb * n_e, run.n_u,
                            &one, d_X_c_ptr, npno_u, w.d_vv_tile3.get(), run.n_u,
                            &zero, w.d_tmp_K.get(), npno_u));
                        dim3 kgrid(static_cast<unsigned int>(nm_comb), static_cast<unsigned int>(n_e), 1);
                        ccsd_scatter_add_kiovv_kernel<<<kgrid, 64, 0, w_stream>>>(
                            nlmo_u, n_e, npno_u, npao_ext, off_diag ? 1 : 0,
                            d_v_ext + run.n_u, w.d_tmp_K.get(),
                            w.d_K_iovv.get(), off_diag ? w.d_K_jovv.get() : nullptr);
                        CHECK_CUDA(cudaGetLastError());
                    }
                    ++ri;
                }
            } else if (!is_strong) {
                const size_t per_q_vv =
                    (static_cast<size_t>(npao_u) * npao_u + static_cast<size_t>(npao_u) * npno_u) * sizeof(double);
                const int q_blk = static_cast<int>(std::max<size_t>(
                    1, std::min<size_t>(naux_u, per_stream_tile_budget / std::max<size_t>(1, per_q_vv))));
                w.d_vv_tile1.ensure(static_cast<size_t>(q_blk) * npao_u * npao_u, "CCSD q_vv_pao tile");
                w.d_vv_tile2.ensure(static_cast<size_t>(q_blk) * npao_u * npno_u, "CCSD q_vv_tmp tile");

                for (int q0 = 0; q0 < naux_u; q0 += q_blk) {
                    const int qn = std::min(q_blk, naux_u - q0);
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
                    CHECK_CUDA(cudaMemcpyAsync(w.d_vv_tile1.get(), hp, el * sizeof(double),
                                               cudaMemcpyHostToDevice, w_stream));

                    CHECK_CUBLAS(cublasDgemm(
                        w_cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                        npno_u, qn * npao_u, npao_u,
                        &one, d_X_ij, npno_u, w.d_vv_tile1.get(), npao_u,
                        &zero, w.d_vv_tile2.get(), npno_u));

                    CHECK_CUBLAS(cublasDgemmStridedBatched(
                        w_cublas, CUBLAS_OP_N, CUBLAS_OP_T,
                        npno_u, npno_u, npao_u,
                        &one, w.d_vv_tile2.get(), npno_u, static_cast<long long>(npao_u) * npno_u,
                        d_X_ij, npno_u, 0LL,
                        &zero, p_B_vv + static_cast<size_t>(q0) * vv_row_elems, npno_u,
                        static_cast<long long>(vv_row_elems), qn));
                    if (q0 + q_blk < naux_u) CHECK_CUDA(cudaStreamSynchronize(w_stream));
                }
            } else {
                const size_t n_ext = static_cast<size_t>(npno_u) * static_cast<size_t>(npao_ext);
                const size_t k_io_elems = static_cast<size_t>(nlmo_u) * n_ext;
                w.d_K_iovv.ensure(k_io_elems, "CCSD K_iovv");
                CHECK_CUDA(cudaMemsetAsync(w.d_K_iovv.get(), 0, k_io_elems * sizeof(double), w_stream));
                if (off_diag) {
                    w.d_K_jovv.ensure(k_io_elems, "CCSD K_jovv");
                    CHECK_CUDA(cudaMemsetAsync(w.d_K_jovv.get(), 0, k_io_elems * sizeof(double), w_stream));
                }

                const size_t per_q_vv =
                    (static_cast<size_t>(npao_u) * npao_ext + n_ext + static_cast<size_t>(npno_u) * npao_u) * sizeof(double);
                const int q_blk = static_cast<int>(std::max<size_t>(
                    1, std::min<size_t>(naux_u, per_stream_tile_budget / std::max<size_t>(1, per_q_vv))));
                w.d_vv_tile1.ensure(static_cast<size_t>(q_blk) * npao_u * npao_ext, "CCSD q_ab_ext tile");
                w.d_vv_tile2.ensure(static_cast<size_t>(q_blk) * n_ext, "CCSD q_vv_partial tile");
                w.d_vv_tile3.ensure(static_cast<size_t>(q_blk) * npno_u * npao_u, "CCSD q_vv_half tile");

                for (int q0 = 0; q0 < naux_u; q0 += q_blk) {
                    const int qn = std::min(q_blk, naux_u - q0);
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
                    CHECK_CUDA(cudaMemcpyAsync(w.d_vv_tile1.get(), hp, el * sizeof(double),
                                               cudaMemcpyHostToDevice, w_stream));

                    CHECK_CUBLAS(cublasDgemmStridedBatched(
                        w_cublas, CUBLAS_OP_N, CUBLAS_OP_T,
                        npao_ext, npno_u, npao_u,
                        &one, w.d_vv_tile1.get(), npao_ext, static_cast<long long>(npao_u) * npao_ext,
                        d_X_ij, npno_u, 0LL,
                        &zero, w.d_vv_tile2.get(), npao_ext, static_cast<long long>(n_ext), qn));

                    ccsd_extract_cols_kernel<<<static_cast<unsigned int>(qn * npno_u), 128, 0, w_stream>>>(
                        qn * npno_u, npao_ext, npao_u, d_ij_in_ext_b, w.d_vv_tile2.get(), w.d_vv_tile3.get());
                    CHECK_CUDA(cudaGetLastError());

                    CHECK_CUBLAS(cublasDgemm(
                        w_cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                        npno_u, qn * npno_u, npao_u,
                        &one, d_X_ij, npno_u, w.d_vv_tile3.get(), npao_u,
                        &zero, p_B_vv + static_cast<size_t>(q0) * vv_row_elems, npno_u));

                    CHECK_CUBLAS(cublasDgemm(
                        w_cublas, CUBLAS_OP_N, CUBLAS_OP_T,
                        static_cast<int>(n_ext), nlmo_u, qn,
                        &one, w.d_vv_tile2.get(), static_cast<int>(n_ext),
                        w.d_C_io.get() + static_cast<size_t>(q0) * nlmo_u, nlmo_u,
                        &one, w.d_K_iovv.get(), static_cast<int>(n_ext)));
                    if (off_diag) {
                        CHECK_CUBLAS(cublasDgemm(
                            w_cublas, CUBLAS_OP_N, CUBLAS_OP_T,
                            static_cast<int>(n_ext), nlmo_u, qn,
                            &one, w.d_vv_tile2.get(), static_cast<int>(n_ext),
                            w.d_C_jo.get() + static_cast<size_t>(q0) * nlmo_u, nlmo_u,
                            &one, w.d_K_jovv.get(), static_cast<int>(n_ext)));
                    }
                    if (q0 + q_blk < naux_u) CHECK_CUDA(cudaStreamSynchronize(w_stream));
                }
            }

            // B_vv = L_ij^{-1} * q_vv_raw using symmetric upper-triangle packing (2x fewer columns!) + parallel DTRMM.
            // When direct_q_dst == true, writes packed upper-tri directly into st.d_Qab (halving Q_ab VRAM!).
            const size_t vv_tri_elems = ccsd_tri_size(npno_u);
            const size_t tri_tot = static_cast<size_t>(naux_u) * vv_tri_elems;
            const double* d_B_vv_tri_final = nullptr;
            if (prof_ev) ev_d.record(w_stream);
            {
                dim3 tgrid(static_cast<unsigned int>(naux_u), static_cast<unsigned int>(npno_u), 1);
                if (use_linv_trmm) {
                    const double* d_Linv_ij = d_L_inv_chunk.get() + static_cast<size_t>(b) * aa_stride;
                    w.d_B_vv_tri.ensure(tri_tot, "CCSD B_vv_tri");
                    ccsd_pack_sym_tri_kernel<<<tgrid, 64, 0, w_stream>>>(naux_u, npno_u, p_B_vv, w.d_B_vv_tri.get());
                    CHECK_CUDA(cudaGetLastError());
                    double* tri_out_ptr = nullptr;
                    if (direct_q_dst) {
                        tri_out_ptr = st.d_Qab.get() + sp_ptr->qab_off;
                    } else {
                        w.d_B_vv_tri_out.ensure(tri_tot, "CCSD B_vv_tri_out");
                        tri_out_ptr = w.d_B_vv_tri_out.get();
                    }
                    CHECK_CUBLAS(cublasDtrmm(
                        w_cublas, CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_T, CUBLAS_DIAG_NON_UNIT,
                        static_cast<int>(vv_tri_elems), naux_u, &one, d_Linv_ij, A,
                        w.d_B_vv_tri.get(), static_cast<int>(vv_tri_elems),
                        tri_out_ptr, static_cast<int>(vv_tri_elems)));
                    ccsd_unpack_sym_tri_kernel<<<tgrid, 64, 0, w_stream>>>(naux_u, npno_u, tri_out_ptr, p_B_vv);
                    d_B_vv_tri_final = tri_out_ptr;
                } else {
                    double* tri_ptr = nullptr;
                    if (direct_q_dst) {
                        tri_ptr = st.d_Qab.get() + sp_ptr->qab_off;
                    } else {
                        w.d_B_vv_tri.ensure(tri_tot, "CCSD B_vv_tri");
                        tri_ptr = w.d_B_vv_tri.get();
                    }
                    ccsd_pack_sym_tri_kernel<<<tgrid, 64, 0, w_stream>>>(naux_u, npno_u, p_B_vv, tri_ptr);
                    CHECK_CUDA(cudaGetLastError());
                    CHECK_CUBLAS(cublasDtrsm(
                        w_cublas, CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_T, CUBLAS_DIAG_NON_UNIT,
                        static_cast<int>(vv_tri_elems), naux_u, &one, d_L_ij, A, tri_ptr, static_cast<int>(vv_tri_elems)));
                    ccsd_unpack_sym_tri_kernel<<<tgrid, 64, 0, w_stream>>>(naux_u, npno_u, tri_ptr, p_B_vv);
                    d_B_vv_tri_final = tri_ptr;
                }
                CHECK_CUDA(cudaGetLastError());
            }
            if (prof_ev) ev_e.record(w_stream);
            t_vv_s += secs_since(tvv0);

            // ---- Step 3.4: Strong-pair final non-projected J_ikac & K_iakc projections via grouped-batched GEMM ----
            std::vector<NonProjUnpack> np_unpack;
            size_t np_out_total = 0;
            if (is_strong) {
                auto tnp0 = clock::now();
                struct GemmTask {
                    int npno_k;
                    int npao_k;
                    const double* x_ptr;
                    double* in_ptr;
                    double* out_ptr;
                };
                std::vector<GemmTask> gtasks;
                gtasks.reserve(static_cast<size_t>(mul_od) * 2 * nlmo_u);

                const size_t n_ext_j = static_cast<size_t>(npno_u) * static_cast<size_t>(npao_ext);
                const size_t n_ext_k = static_cast<size_t>(npao_ext) * static_cast<size_t>(npno_u);
                const int j_gather_mode = df_on_gpu ? 1 : 0;

                size_t np_in_total = 0, np_idx_total = 0;
                for (int k_ij = 0; k_ij < nlmo_u; ++k_ij) {
                    const int k = pair_lmos[k_ij];
                    const int kj = args.i_j_to_ij[k][j];
                    const int npao_kj = static_cast<int>(prep.kj_in_ext[k_ij].size());
                    const int npno_kj = args.n_pno[kj];
                    np_in_total += 2 * static_cast<size_t>(npno_u) * npao_kj;
                    np_out_total += 2 * static_cast<size_t>(npno_u) * npno_kj;
                    np_idx_total += npao_kj;
                    if (off_diag) {
                        const int ik = args.i_j_to_ij[i][k];
                        const int npao_ik = static_cast<int>(prep.ik_in_ext[k_ij].size());
                        const int npno_ik = args.n_pno[ik];
                        np_in_total += 2 * static_cast<size_t>(npno_u) * npao_ik;
                        np_out_total += 2 * static_cast<size_t>(npno_u) * npno_ik;
                        np_idx_total += npao_ik;
                    }
                }

                const int n_tasks_est = mul_od * 2 * nlmo_u;
                w.d_nonproj_in.ensure(std::max<size_t>(1, np_in_total), "CCSD nonproj_in");
                if (!ints_resident) {
                    w.d_nonproj_out.ensure(std::max<size_t>(1, np_out_total), "CCSD nonproj_out");
                }
                w.h_np_idx[slot].ensure(std::max<size_t>(1, np_idx_total), "CCSD h_np_idx");
                w.h_np_descs[slot].ensure(std::max<size_t>(1, n_tasks_est), "CCSD h_np_descs");

                int* h_idx_p = w.h_np_idx[slot].get();
                NonProjGatherDesc* h_desc_p = w.h_np_descs[slot].get();
                size_t idx_cur = 0, in_cur = 0, out_cur = 0;
                int desc_cur = 0;

                auto add_pair_tasks = [&](int target_pair, int k_ij, int other_pair,
                                          const std::vector<int>& idx_vec,
                                          const double* d_j_base, const double* d_k_base) {
                    const int npao_k = static_cast<int>(idx_vec.size());
                    const int npno_k = args.n_pno[other_pair];
                    const double* x_ptr = d_X_pno.get() + u_x_off[pair_to_upair[other_pair]];
                    const int idx_off = static_cast<int>(idx_cur);
                    if (npao_k > 0) {
                        std::memcpy(h_idx_p + idx_cur, idx_vec.data(), static_cast<size_t>(npao_k) * sizeof(int));
                        idx_cur += npao_k;
                    }

                    double* j_dst = ints_resident
                                        ? (st.d_J_ikac.get() + st.np_edge_off[target_pair][k_ij])
                                        : (w.d_nonproj_out.get() + out_cur);
                    h_desc_p[desc_cur++] = {d_j_base + static_cast<size_t>(k_ij) * n_ext_j,
                                            w.d_nonproj_in.get() + in_cur, idx_off, npno_u, npao_k, npao_ext, j_gather_mode};
                    gtasks.push_back({npno_k, npao_k, x_ptr, w.d_nonproj_in.get() + in_cur, j_dst});
                    if (!ints_resident) np_unpack.push_back({target_pair, k_ij, 0, npno_k, out_cur});
                    in_cur += static_cast<size_t>(npno_u) * npao_k;
                    out_cur += static_cast<size_t>(npno_u) * npno_k;

                    double* k_dst = ints_resident
                                        ? (st.d_2K_m_J.get() + st.np_edge_off[target_pair][k_ij])
                                        : (w.d_nonproj_out.get() + out_cur);
                    h_desc_p[desc_cur++] = {d_k_base + static_cast<size_t>(k_ij) * n_ext_k,
                                            w.d_nonproj_in.get() + in_cur, idx_off, npno_u, npao_k, npao_ext, 1};
                    gtasks.push_back({npno_k, npao_k, x_ptr, w.d_nonproj_in.get() + in_cur, k_dst});
                    if (!ints_resident) np_unpack.push_back({target_pair, k_ij, 1, npno_k, out_cur});
                    in_cur += static_cast<size_t>(npno_u) * npao_k;
                    out_cur += static_cast<size_t>(npno_u) * npno_k;
                };

                for (int k_ij = 0; k_ij < nlmo_u; ++k_ij) {
                    const int k = pair_lmos[k_ij];
                    add_pair_tasks(ij, k_ij, args.i_j_to_ij[k][j], prep.kj_in_ext[k_ij], w.d_K_iovv.get(), w.d_K_oviv.get());
                    if (off_diag) {
                        add_pair_tasks(ji, k_ij, args.i_j_to_ij[i][k], prep.ik_in_ext[k_ij], w.d_K_jovv.get(), w.d_K_ovjv.get());
                    }
                }

                const int n_tasks = desc_cur;
                if (n_tasks > 0) {
                    w.d_nonproj_idx.ensure(std::max<size_t>(1, idx_cur), "CCSD nonproj_idx");
                    w.d_np_descs.ensure(n_tasks, "CCSD nonproj_descs");
                    if (prof_ev) {
                        ev_nonproj_h_s += secs_since(tnp0);
                        ev_g.record(w_stream);
                    }
                    if (idx_cur > 0) {
                        CHECK_CUDA(cudaMemcpyAsync(w.d_nonproj_idx.get(), h_idx_p, idx_cur * sizeof(int),
                                                   cudaMemcpyHostToDevice, w_stream));
                    }
                    CHECK_CUDA(cudaMemcpyAsync(w.d_np_descs.get(), h_desc_p, n_tasks * sizeof(NonProjGatherDesc),
                                               cudaMemcpyHostToDevice, w_stream));

                    ccsd_gather_nonproj_slices_kernel<<<static_cast<unsigned int>(n_tasks), 128, 0, w_stream>>>(
                        n_tasks, w.d_np_descs.get(), w.d_nonproj_idx.get());
                    CHECK_CUDA(cudaGetLastError());

                    std::sort(gtasks.begin(), gtasks.end(), [](const GemmTask& a, const GemmTask& c) {
                        return std::make_pair(a.npno_k, a.npao_k) < std::make_pair(c.npno_k, c.npao_k);
                    });

                    w.h_np_A[slot].ensure(n_tasks, "CCSD h_np_A");
                    w.h_np_B[slot].ensure(n_tasks, "CCSD h_np_B");
                    w.h_np_C[slot].ensure(n_tasks, "CCSD h_np_C");
                    const double** hA = w.h_np_A[slot].get();
                    const double** hB = w.h_np_B[slot].get();
                    double** hC = w.h_np_C[slot].get();

                    std::vector<cublasOperation_t> opN;
                    std::vector<int> m_a, n_a, k_a, lda_a, ldb_a, ldc_a, gs_a;
                    std::vector<double> al_a, be_a;

                    for (int ti = 0; ti < n_tasks; ++ti) {
                        const auto& gt = gtasks[ti];
                        hA[ti] = gt.x_ptr;
                        hB[ti] = gt.in_ptr;
                        hC[ti] = gt.out_ptr;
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

                    w.d_np_A.ensure(n_tasks, "CCSD np A ptrs");
                    w.d_np_B.ensure(n_tasks, "CCSD np B ptrs");
                    w.d_np_C.ensure(n_tasks, "CCSD np C ptrs");
                    CHECK_CUDA(cudaMemcpyAsync(w.d_np_A.get(), hA, n_tasks * sizeof(const double*), cudaMemcpyHostToDevice, w_stream));
                    CHECK_CUDA(cudaMemcpyAsync(w.d_np_B.get(), hB, n_tasks * sizeof(const double*), cudaMemcpyHostToDevice, w_stream));
                    CHECK_CUDA(cudaMemcpyAsync(w.d_np_C.get(), hC, n_tasks * sizeof(double*), cudaMemcpyHostToDevice, w_stream));

                    CHECK_CUBLAS(cublasDgemmGroupedBatched(
                        w_cublas, opN.data(), opN.data(),
                        m_a.data(), n_a.data(), k_a.data(),
                        al_a.data(),
                        w.d_np_A.get(), lda_a.data(),
                        w.d_np_B.get(), ldb_a.data(),
                        be_a.data(),
                        w.d_np_C.get(), ldc_a.data(),
                        static_cast<int>(gs_a.size()), gs_a.data()));
                    if (prof_ev) {
                        ev_h.record(w_stream);
                        CHECK_CUDA(cudaEventSynchronize(ev_h.get()));
                        ev_nonproj_g_s += ev_ms(ev_g, ev_h);
                    }
                }
                t_nonproj_s += secs_since(tnp0);
            }

            // Record completion of all pinned H2D staging transfers for this pair's slot (double-buffered!).
            if (df_on_gpu || is_strong) {
                w.ev_h2d[slot].record(w_stream);
                w.ev_h2d_armed[slot] = true;
                w.h2d_slot ^= 1;
            }

            // ---- Step 3.5: Final contractions (K_mibj, J_ijmb, K_ivvv) + D2H + Host scatter ----
            auto tcd0 = clock::now();
            if (prof_ev) ev_f.record(w_stream);
            const size_t ov_el = static_cast<size_t>(nlmo_u) * static_cast<size_t>(npno_u);
            const size_t vvv_el = static_cast<size_t>(npno_u) * static_cast<size_t>(npno_u) * static_cast<size_t>(npno_u);
            if (!ints_resident) {
                w.d_K_mibj_ij.ensure(ov_el, "CCSD K_mibj_ij");
                w.d_J_ijmb.ensure(ov_el, "CCSD J_ijmb");
                w.d_K_ivvv_ij.ensure(vvv_el, "CCSD K_ivvv_ij");
                if (off_diag) {
                    w.d_K_mibj_ji.ensure(ov_el, "CCSD K_mibj_ji");
                    w.d_K_ivvv_ji.ensure(vvv_el, "CCSD K_ivvv_ji");
                }
            }

            double* p_km_ij = ints_resident ? (st.d_K_mibj.get() + st.p_ov_off[ij]) : w.d_K_mibj_ij.get();
            double* p_jm_ij = ints_resident ? (st.d_J_ijmb.get() + st.p_ov_off[ij]) : w.d_J_ijmb.get();
            double* p_kv_ij = ints_resident ? (st.d_K_ivvv.get() + st.p_ivvv_off[ij]) : w.d_K_ivvv_ij.get();
            double* p_km_ji = off_diag ? (ints_resident ? (st.d_K_mibj.get() + st.p_ov_off[ji]) : w.d_K_mibj_ji.get()) : nullptr;
            double* p_kv_ji = off_diag ? (ints_resident ? (st.d_K_ivvv.get() + st.p_ivvv_off[ji]) : w.d_K_ivvv_ji.get()) : nullptr;

            const double* d_B_jv_eff = off_diag ? p_B_jv : p_B_iv;

            // K_mibj[ij] [nlmo_u, npno_u] = B_io^T * B_jv_eff
            CHECK_CUBLAS(cublasDgemm(
                w_cublas, CUBLAS_OP_N, CUBLAS_OP_T,
                npno_u, nlmo_u, naux_u, &one, d_B_jv_eff, npno_u, p_B_io, nlmo_u, &zero, p_km_ij, npno_u));
            // J_ijmb[ij] [1, ov_el] = B_pair^T * B_ov
            CHECK_CUBLAS(cublasDgemm(
                w_cublas, CUBLAS_OP_N, CUBLAS_OP_T,
                static_cast<int>(ov_el), 1, naux_u, &one, p_B_ov, static_cast<int>(ov_el),
                w.d_B_pair.get(), 1, &zero, p_jm_ij, static_cast<int>(ov_el)));
            // K_ivvv[ij] [npno_u, npno_u^2] = B_iv^T * B_vv
            CHECK_CUBLAS(cublasDgemm(
                w_cublas, CUBLAS_OP_N, CUBLAS_OP_T,
                static_cast<int>(vv_row_elems), npno_u, naux_u, &one, p_B_vv, static_cast<int>(vv_row_elems),
                p_B_iv, npno_u, &zero, p_kv_ij, static_cast<int>(vv_row_elems)));
            if (off_diag) {
                CHECK_CUBLAS(cublasDgemm(
                    w_cublas, CUBLAS_OP_N, CUBLAS_OP_T,
                    npno_u, nlmo_u, naux_u, &one, p_B_iv, npno_u, p_B_jo, nlmo_u, &zero, p_km_ji, npno_u));
                if (ints_resident && ov_el > 0) {
                    CHECK_CUDA(cudaMemcpyAsync(st.d_J_ijmb.get() + st.p_ov_off[ji], p_jm_ij,
                                               ov_el * sizeof(double), cudaMemcpyDeviceToDevice, w_stream));
                }
                CHECK_CUBLAS(cublasDgemm(
                    w_cublas, CUBLAS_OP_N, CUBLAS_OP_T,
                    static_cast<int>(vv_row_elems), npno_u, naux_u, &one, p_B_vv, static_cast<int>(vv_row_elems),
                    p_B_jv, npno_u, &zero, p_kv_ji, static_cast<int>(vv_row_elems)));
            }

            if (prof_ev) {
                ev_h.record(w_stream);
                CHECK_CUDA(cudaEventSynchronize(ev_h.get()));
                ev_qov_gemm_s += ev_ms(ev_a, ev_b);
                ev_qov_trsm_s += ev_ms(ev_b, ev_c);
                ev_qvv_tot_s += ev_ms(ev_c, ev_d);
                ev_qvv_trsm_s += ev_ms(ev_d, ev_e);
                ev_final_s += ev_ms(ev_f, ev_h);
            }

            if (ints_resident) {
                // Zero-copy GPU-resident PNO integrals: skip ALL K_mibj/J_ijmb/K_ivvv/nonproj D2H copies!
                if (is_strong && !direct_q_dst) {
                    const size_t vv_d2h_el = host_q_packed ? tri_tot : total_vv_q;
                    const double* vv_d2h_src = host_q_packed ? d_B_vv_tri_final : p_B_vv;
                    w.h_i_Qk_ij.ensure(n_io, "CCSD w.h_i_Qk_ij");
                    w.h_i_Qa_ij.ensure(n_iv, "CCSD w.h_i_Qa_ij");
                    w.h_B_ov_out.ensure(total_ov_q, "CCSD w.h_B_ov_out");
                    w.h_B_vv_out.ensure(vv_d2h_el, "CCSD w.h_B_vv_out");
                    CHECK_CUDA(cudaMemcpyAsync(w.h_i_Qk_ij.get(), p_B_io, n_io * sizeof(double), cudaMemcpyDeviceToHost, w_stream));
                    CHECK_CUDA(cudaMemcpyAsync(w.h_i_Qa_ij.get(), p_B_iv, n_iv * sizeof(double), cudaMemcpyDeviceToHost, w_stream));
                    CHECK_CUDA(cudaMemcpyAsync(w.h_B_ov_out.get(), p_B_ov, total_ov_q * sizeof(double), cudaMemcpyDeviceToHost, w_stream));
                    CHECK_CUDA(cudaMemcpyAsync(w.h_B_vv_out.get(), vv_d2h_src, vv_d2h_el * sizeof(double), cudaMemcpyDeviceToHost, w_stream));
                    if (off_diag) {
                        w.h_i_Qk_ji.ensure(n_io, "CCSD w.h_i_Qk_ji");
                        w.h_i_Qa_ji.ensure(n_iv, "CCSD w.h_i_Qa_ji");
                        CHECK_CUDA(cudaMemcpyAsync(w.h_i_Qk_ji.get(), p_B_jo, n_io * sizeof(double), cudaMemcpyDeviceToHost, w_stream));
                        CHECK_CUDA(cudaMemcpyAsync(w.h_i_Qa_ji.get(), p_B_jv, n_iv * sizeof(double), cudaMemcpyDeviceToHost, w_stream));
                    }
                    CHECK_CUDA(cudaStreamSynchronize(w_stream));

                    if (host_q_packed) {
                        // Fast contiguous copy into packed flat host slabs (2x smaller Qab, zero SharedMatrix allocs!)
                        std::memcpy(st.h_i_Qk_slab.get() + sp_ptr->host_qk_ij_off, w.h_i_Qk_ij.get(), n_io * sizeof(double));
                        std::memcpy(st.h_i_Qa_slab.get() + sp_ptr->host_qa_ij_off, w.h_i_Qa_ij.get(), n_iv * sizeof(double));
                        if (off_diag) {
                            std::memcpy(st.h_i_Qk_slab.get() + sp_ptr->host_qk_ji_off, w.h_i_Qk_ji.get(), n_io * sizeof(double));
                            std::memcpy(st.h_i_Qa_slab.get() + sp_ptr->host_qa_ji_off, w.h_i_Qa_ji.get(), n_iv * sizeof(double));
                        }
                        ccsd_parallel_memcpy(st.h_Qma_slab.get() + sp_ptr->host_qma_off, w.h_B_ov_out.get(), total_ov_q);
                        ccsd_parallel_memcpy(st.h_Qab_slab.get() + sp_ptr->host_qab_off, w.h_B_vv_out.get(), tri_tot);
                    } else {
                        args.i_Qk_ij[ij] = std::make_shared<Matrix>(naux_u, nlmo_u);
                        args.i_Qa_ij[ij] = std::make_shared<Matrix>(naux_u, npno_u);
                        std::memcpy(args.i_Qk_ij[ij]->pointer()[0], w.h_i_Qk_ij.get(), n_io * sizeof(double));
                        std::memcpy(args.i_Qa_ij[ij]->pointer()[0], w.h_i_Qa_ij.get(), n_iv * sizeof(double));
                        if (off_diag) {
                            args.i_Qk_ij[ji] = std::make_shared<Matrix>(naux_u, nlmo_u);
                            args.i_Qa_ij[ji] = std::make_shared<Matrix>(naux_u, npno_u);
                            std::memcpy(args.i_Qk_ij[ji]->pointer()[0], w.h_i_Qk_ji.get(), n_io * sizeof(double));
                            std::memcpy(args.i_Qa_ij[ji]->pointer()[0], w.h_i_Qa_ji.get(), n_iv * sizeof(double));
                        }
                        if (!args.write_qia_pno) {
                            args.Qma_ij[ij].resize(naux_u);
#pragma omp parallel for schedule(static)
                            for (int q_ij = 0; q_ij < naux_u; ++q_ij) {
                                auto mat = std::make_shared<Matrix>(nlmo_u, npno_u);
                                std::memcpy(mat->pointer()[0], w.h_B_ov_out.get() + static_cast<size_t>(q_ij) * ov_row_elems,
                                            ov_row_elems * sizeof(double));
                                args.Qma_ij[ij][q_ij] = std::move(mat);
                            }
                        } else {
                            std::stringstream toc_entry;
                            toc_entry << "QIA (PNO) " << ij;
                            auto q_ov_mat = std::make_shared<Matrix>(toc_entry.str(), naux_u, static_cast<int>(ov_row_elems));
                            std::memcpy(q_ov_mat->pointer()[0], w.h_B_ov_out.get(), total_ov_q * sizeof(double));
                            q_ov_mat->save(args.psio, PSIF_DLPNO_QIA_PNO, psi::Matrix::SubBlocks);
                        }
                        if (!args.write_qab_pno) {
                            args.Qab_ij[ij].resize(naux_u);
#pragma omp parallel for schedule(static)
                            for (int q_ij = 0; q_ij < naux_u; ++q_ij) {
                                auto mat = std::make_shared<Matrix>(npno_u, npno_u);
                                std::memcpy(mat->pointer()[0], w.h_B_vv_out.get() + static_cast<size_t>(q_ij) * vv_row_elems,
                                            vv_row_elems * sizeof(double));
                                args.Qab_ij[ij][q_ij] = std::move(mat);
                            }
                        } else {
                            std::stringstream toc_entry;
                            toc_entry << "QAB (PNO) " << ij;
                            auto q_vv_mat = std::make_shared<Matrix>(toc_entry.str(), naux_u, static_cast<int>(vv_row_elems));
                            std::memcpy(q_vv_mat->pointer()[0], w.h_B_vv_out.get(), total_vv_q * sizeof(double));
                            q_vv_mat->save(args.psio, PSIF_DLPNO_QAB_PNO, psi::Matrix::ThreeIndexLowerTriangle);
                        }
                    }
                } else if (!df_on_gpu) {
                    CHECK_CUDA(cudaStreamSynchronize(w_stream));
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
                CHECK_CUDA(cudaMemcpyAsync(hbase + po.kmibj_ij_off, w.d_K_mibj_ij.get(), ov_el * sizeof(double), cudaMemcpyDeviceToHost, w_stream));
                CHECK_CUDA(cudaMemcpyAsync(hbase + po.jijmb_off, w.d_J_ijmb.get(), ov_el * sizeof(double), cudaMemcpyDeviceToHost, w_stream));
                CHECK_CUDA(cudaMemcpyAsync(hbase + po.kivvv_ij_off, w.d_K_ivvv_ij.get(), vvv_el * sizeof(double), cudaMemcpyDeviceToHost, w_stream));
                if (off_diag) {
                    CHECK_CUDA(cudaMemcpyAsync(hbase + po.kmibj_ji_off, w.d_K_mibj_ji.get(), ov_el * sizeof(double), cudaMemcpyDeviceToHost, w_stream));
                    CHECK_CUDA(cudaMemcpyAsync(hbase + po.kivvv_ji_off, w.d_K_ivvv_ji.get(), vvv_el * sizeof(double), cudaMemcpyDeviceToHost, w_stream));
                }
                if (is_strong && np_out_total > 0) {
                    CHECK_CUDA(cudaMemcpyAsync(hbase + po.nonproj_base_off, w.d_nonproj_out.get(),
                                               np_out_total * sizeof(double), cudaMemcpyDeviceToHost, w_stream));
                }
                pending_out.push_back(std::move(po));
            } else {
                h_K_mibj_ij.ensure(ov_el, "CCSD h_K_mibj_ij");
                h_J_ijmb.ensure(ov_el, "CCSD h_J_ijmb");
                h_K_ivvv_ij.ensure(vvv_el, "CCSD h_K_ivvv_ij");
                CHECK_CUDA(cudaMemcpyAsync(h_K_mibj_ij.get(), w.d_K_mibj_ij.get(), ov_el * sizeof(double), cudaMemcpyDeviceToHost, w_stream));
                CHECK_CUDA(cudaMemcpyAsync(h_J_ijmb.get(), w.d_J_ijmb.get(), ov_el * sizeof(double), cudaMemcpyDeviceToHost, w_stream));
                CHECK_CUDA(cudaMemcpyAsync(h_K_ivvv_ij.get(), w.d_K_ivvv_ij.get(), vvv_el * sizeof(double), cudaMemcpyDeviceToHost, w_stream));
                if (off_diag) {
                    h_K_mibj_ji.ensure(ov_el, "CCSD h_K_mibj_ji");
                    h_K_ivvv_ji.ensure(vvv_el, "CCSD h_K_ivvv_ji");
                    CHECK_CUDA(cudaMemcpyAsync(h_K_mibj_ji.get(), w.d_K_mibj_ji.get(), ov_el * sizeof(double), cudaMemcpyDeviceToHost, w_stream));
                    CHECK_CUDA(cudaMemcpyAsync(h_K_ivvv_ji.get(), w.d_K_ivvv_ji.get(), vvv_el * sizeof(double), cudaMemcpyDeviceToHost, w_stream));
                }

                if (is_strong) {
                    if (!direct_q_dst) {
                        const size_t vv_d2h_el = host_q_packed ? tri_tot : total_vv_q;
                        const double* vv_d2h_src = host_q_packed ? d_B_vv_tri_final : p_B_vv;
                        h_i_Qk_ij.ensure(n_io, "CCSD h_i_Qk_ij");
                        h_i_Qa_ij.ensure(n_iv, "CCSD h_i_Qa_ij");
                        h_B_ov_out.ensure(total_ov_q, "CCSD h_B_ov_out");
                        h_B_vv_out.ensure(vv_d2h_el, "CCSD h_B_vv_out");
                        CHECK_CUDA(cudaMemcpyAsync(h_i_Qk_ij.get(), p_B_io, n_io * sizeof(double), cudaMemcpyDeviceToHost, w_stream));
                        CHECK_CUDA(cudaMemcpyAsync(h_i_Qa_ij.get(), p_B_iv, n_iv * sizeof(double), cudaMemcpyDeviceToHost, w_stream));
                        CHECK_CUDA(cudaMemcpyAsync(h_B_ov_out.get(), p_B_ov, total_ov_q * sizeof(double), cudaMemcpyDeviceToHost, w_stream));
                        CHECK_CUDA(cudaMemcpyAsync(h_B_vv_out.get(), vv_d2h_src, vv_d2h_el * sizeof(double), cudaMemcpyDeviceToHost, w_stream));
                        if (off_diag) {
                            h_i_Qk_ji.ensure(n_io, "CCSD h_i_Qk_ji");
                            h_i_Qa_ji.ensure(n_iv, "CCSD h_i_Qa_ji");
                            CHECK_CUDA(cudaMemcpyAsync(h_i_Qk_ji.get(), p_B_jo, n_io * sizeof(double), cudaMemcpyDeviceToHost, w_stream));
                            CHECK_CUDA(cudaMemcpyAsync(h_i_Qa_ji.get(), p_B_jv, n_iv * sizeof(double), cudaMemcpyDeviceToHost, w_stream));
                        }
                    }
                    if (np_out_total > 0) {
                        h_nonproj_out.ensure(np_out_total, "CCSD h_nonproj_out");
                        CHECK_CUDA(cudaMemcpyAsync(h_nonproj_out.get(), w.d_nonproj_out.get(), np_out_total * sizeof(double),
                                                   cudaMemcpyDeviceToHost, w_stream));
                    }
                }
                CHECK_CUDA(cudaStreamSynchronize(w_stream));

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

                    if (!direct_q_dst) {
                        if (host_q_packed) {
                            std::memcpy(st.h_i_Qk_slab.get() + sp_ptr->host_qk_ij_off, h_i_Qk_ij.get(), n_io * sizeof(double));
                            std::memcpy(st.h_i_Qa_slab.get() + sp_ptr->host_qa_ij_off, h_i_Qa_ij.get(), n_iv * sizeof(double));
                            if (off_diag) {
                                std::memcpy(st.h_i_Qk_slab.get() + sp_ptr->host_qk_ji_off, h_i_Qk_ji.get(), n_io * sizeof(double));
                                std::memcpy(st.h_i_Qa_slab.get() + sp_ptr->host_qa_ji_off, h_i_Qa_ji.get(), n_iv * sizeof(double));
                            }
                            ccsd_parallel_memcpy(st.h_Qma_slab.get() + sp_ptr->host_qma_off, h_B_ov_out.get(), total_ov_q);
                            ccsd_parallel_memcpy(st.h_Qab_slab.get() + sp_ptr->host_qab_off, h_B_vv_out.get(), tri_tot);
                        } else {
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
            }

            t_contract_d2h_s += secs_since(tcd0);
        }

        // Order next chunk's Cholesky overwrite AFTER all aux worker streams finish reading this chunk's d_L_chunk/d_chunk_*.
        if (n_workers > 1) {
            for (int wi = 1; wi < n_workers; ++wi) {
                workers[wi]->ev_done.record(workers[wi]->stream);
                CHECK_CUDA(cudaStreamWaitEvent(stream_handle, workers[wi]->ev_done.get(), 0));
            }
        }
        if (batch_chunk_d2h) {
            auto tf0 = clock::now();
            flush_chunk_outputs();
            t_contract_d2h_s += secs_since(tf0);
        }

        pos = end_pos;
    }

    // Drain all streams once before handing off GPU-resident state to LCCSD (or materializing fallbacks).
    {
        auto tf_end0 = clock::now();
        if (n_workers > 1) {
            for (int wi = 1; wi < n_workers; ++wi) {
                CHECK_CUDA(cudaStreamSynchronize(workers[wi]->stream));
            }
        }
        CHECK_CUDA(cudaStreamSynchronize(stream_handle));
        t_contract_d2h_s += secs_since(tf_end0);
    }

    // Capture mode telemetry string before potential release/move of state.
    const std::string q_mode_str = state->q_mode_string();

    // Defensive fallback safety: if any pair had a non-SPD metric block and GPU/slab storage
    // skipped host writes, materialize all GPU/slab-completed tensors cleanly before handing off fallback pairs.
    if (!fallback_pairs.empty()) {
        if (ints_resident) {
            state->materialize_device_integrals_to_host(
                args.ij_to_i_j, args.ij_to_ji, args.i_j_to_ij, args.i_j_to_ij_strong,
                args.lmopair_to_lmos, args.n_pno,
                args.K_mibj, args.J_ijmb, args.L_mibj, args.K_ivvv,
                args.J_ikac_non_proj, args.K_iakc_non_proj);
        }
        if (q_any_gpu || host_q_packed) {
            std::vector<char> is_fb(n_lmo_pairs, 0);
            for (int fb : fallback_pairs) is_fb[fb] = 1;
            st.materialize_q_to_host_impl(args.Qma_ij, args.Qab_ij, args.i_Qk_ij, args.i_Qa_ij, &is_fb);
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

    const double t_total_s = secs_since(t_upload0);
    outfile->Printf(
        "\n    cuEST CCSD PNO Integrals summary: total=%.3fs, upload=%.3fs, chol+small=%.3fs, q_ov+K=%.3fs, q_vv+J=%.3fs, nonproj=%.3fs, contract+d2h=%.3fs\n"
        "      unique_pairs=%d, chol_chunks=%zu, streams=%d, df=%s, q_state=%s (gpu=%.1f MiB, host_slab=%.1f MiB), ints=%s (%.1f MiB), potrf_fallbacks=%zu\n\n",
        t_total_s, t_upload_s, t_chol_s, t_ov_s, t_vv_s, t_nonproj_s, t_contract_d2h_s,
        n_upairs, n_chunks, n_workers, df_on_gpu ? "GPU-resident" : "host-streamed",
        q_mode_str.c_str(),
        static_cast<double>(q_lccsd_gpu_bytes) / (1024.0 * 1024.0),
        static_cast<double>(q_host_slab_bytes) / (1024.0 * 1024.0),
        ints_resident ? "GPU-resident" : "host",
        static_cast<double>(ints_total_bytes) / (1024.0 * 1024.0),
        fallback_pairs.size());
    if (prof_ev) {
        const double ev_qvv_gemm_s = std::max(0.0, ev_qvv_tot_s - ev_qab_gath_s);
        const double qab_act_pct =
            (tot_qab_dense_ops > 0) ? (100.0 * static_cast<double>(tot_qab_active_ops) / static_cast<double>(tot_qab_dense_ops)) : 100.0;
        outfile->Printf(
            "    cuEST CCSD PNO Integrals gpu-events: potrf=%.3fs, small=%.3fs, qov_gemm=%.3fs, qov_trsm=%.3fs, "
            "qab_gath=%.3fs, qvv_gemm=%.3fs, qvv_trsm=%.3fs, nonproj_g=%.3fs (host=%.3fs), final=%.3fs, qab_active=%.1f%%\n\n",
            ev_potrf_s, ev_small_s, ev_qov_gemm_s, ev_qov_trsm_s,
            ev_qab_gath_s, ev_qvv_gemm_s, ev_qvv_trsm_s, ev_nonproj_g_s, ev_nonproj_h_s, ev_final_s, qab_act_pct);
    }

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
