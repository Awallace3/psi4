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

#include "dlpno_gpu_pno.h"

#include "psi4/libfock/cuESTCommon.h"
#include "psi4/libmints/basisset.h"
#include "psi4/libmints/matrix.h"
#include "psi4/libmints/orthog.h"
#include "psi4/libmints/vector.h"
#include "psi4/liboptions/liboptions.h"
#include "psi4/libpsi4util/PsiOutStream.h"
#include "psi4/libpsi4util/exception.h"
#include "psi4/libqt/qt.h"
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
#include <exception>
#include <map>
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
class PnoGpuBuf {
    T* ptr_ = nullptr;
    size_t count_ = 0;

   public:
    PnoGpuBuf() = default;
    explicit PnoGpuBuf(size_t count, const char* label = "DLPNO PNO GPU buffer") : count_(count) {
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
    ~PnoGpuBuf() noexcept { reset(); }
    void reset() noexcept {
        if (ptr_) {
            cudaFree(ptr_);
            ptr_ = nullptr;
            count_ = 0;
        }
    }
    PnoGpuBuf(PnoGpuBuf&& other) noexcept : ptr_(other.ptr_), count_(other.count_) {
        other.ptr_ = nullptr;
        other.count_ = 0;
    }
    PnoGpuBuf& operator=(PnoGpuBuf&& other) noexcept {
        if (this != &other) {
            reset();
            ptr_ = other.ptr_;
            count_ = other.count_;
            other.ptr_ = nullptr;
            other.count_ = 0;
        }
        return *this;
    }
    PnoGpuBuf(const PnoGpuBuf&) = delete;
    PnoGpuBuf& operator=(const PnoGpuBuf&) = delete;

    T* get() const { return ptr_; }
    size_t count() const { return count_; }
    size_t bytes() const { return count_ * sizeof(T); }
};

template <typename T>
class PnoPinnedBuf {
    T* ptr_ = nullptr;
    size_t cap_ = 0;

   public:
    PnoPinnedBuf() = default;
    ~PnoPinnedBuf() noexcept { reset(); }
    void reset() noexcept {
        if (ptr_) {
            cudaFreeHost(ptr_);
            ptr_ = nullptr;
            cap_ = 0;
        }
    }
    void ensure(size_t count, const char* label = "DLPNO PNO pinned buffer") {
        if (count <= cap_) return;
        reset();
        const size_t bytes = count * sizeof(T);
        cudaError_t err = cudaHostAlloc(reinterpret_cast<void**>(&ptr_), bytes, cudaHostAllocDefault);
        if (err != cudaSuccess) {
            std::ostringstream msg;
            msg << label << ": cudaHostAlloc of " << bytes << " B failed: " << cudaGetErrorString(err);
            throw PSIEXCEPTION(msg.str());
        }
        cap_ = count;
    }
    PnoPinnedBuf(const PnoPinnedBuf&) = delete;
    PnoPinnedBuf& operator=(const PnoPinnedBuf&) = delete;
    T* get() const { return ptr_; }
    size_t capacity() const { return cap_; }
};

class CusolverParamsGuard {
    cusolverDnParams_t params_ = nullptr;

   public:
    CusolverParamsGuard() { CHECK_CUSOLVER(cusolverDnCreateParams(&params_)); }
    ~CusolverParamsGuard() noexcept {
        if (params_) cusolverDnDestroyParams(params_);
    }
    CusolverParamsGuard(const CusolverParamsGuard&) = delete;
    CusolverParamsGuard& operator=(const CusolverParamsGuard&) = delete;
    cusolverDnParams_t get() const { return params_; }
};

class PnoCublasGuard {
    cublasMath_t prev_math_ = CUBLAS_DEFAULT_MATH;
    cublasPointerMode_t prev_ptr_mode_ = CUBLAS_POINTER_MODE_HOST;
    bool restore_math_ = false;
    bool restore_ptr_mode_ = false;

   public:
    PnoCublasGuard() {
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
    ~PnoCublasGuard() noexcept {
        if (restore_ptr_mode_) cublasSetPointerMode(cublas_handle, prev_ptr_mode_);
        if (restore_math_) cublasSetMathMode(cublas_handle, prev_math_);
    }
    PnoCublasGuard(const PnoCublasGuard&) = delete;
    PnoCublasGuard& operator=(const PnoCublasGuard&) = delete;
};

int quantize_dim(int d) {
    if (d <= 16) return 16;
    if (d <= 64) return ((d + 15) / 16) * 16;
    if (d <= 512) return ((d + 31) / 32) * 32;
    return ((d + 63) / 64) * 64;
}

int quantize_q(int d) {
    if (d <= 16) return 16;
    if (d <= 128) return ((d + 15) / 16) * 16;
    if (d <= 512) return ((d + 31) / 32) * 32;
    return ((d + 63) / 64) * 64;
}

size_t compute_pno_gpu_budget(Options& options, size_t already_held_bytes, size_t* free_out = nullptr) {
    const int cap_mb = options.get_int("DLPNO_GPU_MEMORY_MB");
    if (cap_mb < 0) {
        throw PSIEXCEPTION("DLPNO_GPU_MEMORY_MB must be >= 0.");
    }
    size_t free_bytes = 0, total_bytes = 0;
    if (!cuest_common::device_memory(&free_bytes, &total_bytes)) {
        throw PSIEXCEPTION("DLPNO cuEST PNO Transform: failed to query GPU memory via cudaMemGetInfo.");
    }
    if (free_out) *free_out = free_bytes;
    const size_t headroom = std::min<size_t>(512ULL << 20, total_bytes / 10);
    const size_t avail_free = (free_bytes > headroom) ? (free_bytes - headroom) : (free_bytes / 2);
    if (cap_mb > 0) {
        const size_t cap_bytes = static_cast<size_t>(cap_mb) << 20;
        const size_t rem_cap = (cap_bytes > already_held_bytes) ? (cap_bytes - already_held_bytes) : 0;
        return std::min(rem_cap, avail_free);
    }
    return avail_free;
}

// Transpose-scatter DFMO tile d_R[naux, n_i, nbf] -> d_qia[i_start..i_start+n_i-1, naux, nbf].
__global__ void scatter_dfmo_tile_to_qia_kernel(
    const double* __restrict__ d_R_tile,
    double* __restrict__ d_qia,
    size_t i_start,
    size_t n_i,
    size_t naux,
    size_t nbf) {
    const size_t q = static_cast<size_t>(blockIdx.x);
    const size_t ii = static_cast<size_t>(blockIdx.y);
    if (q >= naux || ii >= n_i) return;

    const double* src = d_R_tile + (q * n_i + ii) * nbf;
    double* dst = d_qia + ((i_start + ii) * naux + q) * nbf;
    for (size_t u = threadIdx.x; u < nbf; u += blockDim.x) {
        dst[u] = src[u];
    }
}

// Gather DOI_uv-screened (u_local, v) PAO pairs from dense DFMO tile d_R_tile[naux, n_u, nbf]
// into compact per-q output d_compact_out (one block per auxiliary function q).
__global__ void gather_qab_tile_kernel(
    int naux,
    int n_u,
    int nbf,
    const double* __restrict__ d_R_tile,
    const int* __restrict__ d_q_to_center,
    const int* __restrict__ d_center_pair_off,
    const int* __restrict__ d_center_pair_cnt,
    const int* __restrict__ d_pair_u_local,
    const int* __restrict__ d_pair_v,
    const size_t* __restrict__ d_q_out_off,
    double* __restrict__ d_compact_out) {
    const int q = blockIdx.x;
    if (q >= naux) return;

    const int centerQ = d_q_to_center[q];
    const int off = d_center_pair_off[centerQ];
    const int cnt = d_center_pair_cnt[centerQ];
    if (cnt <= 0) return;

    const size_t q_base = static_cast<size_t>(q) * static_cast<size_t>(n_u) * static_cast<size_t>(nbf);
    const size_t out_base = d_q_out_off[q];
    for (int t = threadIdx.x; t < cnt; t += blockDim.x) {
        const int u_loc = d_pair_u_local[off + t];
        const int v = d_pair_v[off + t];
        d_compact_out[out_base + static_cast<size_t>(t)] =
            d_R_tile[q_base + static_cast<size_t>(u_loc) * static_cast<size_t>(nbf) + static_cast<size_t>(v)];
    }
}

// Gather selected rows of row-major [*, ncols] d_src -> row-major [n_rows, ncols] d_dst.
// Grid: (n_rows), Block: 256.
__global__ void gather_rows_kernel(
    int n_rows,
    int ncols,
    const int* __restrict__ d_row_indices,
    const double* __restrict__ d_src,
    double* __restrict__ d_dst) {
    const int r = static_cast<int>(blockIdx.x);
    if (r >= n_rows) return;
    const int src_row = d_row_indices[r];
    const double* src = d_src + static_cast<size_t>(src_row) * static_cast<size_t>(ncols);
    double* dst = d_dst + static_cast<size_t>(r) * static_cast<size_t>(ncols);
    for (int c = static_cast<int>(threadIdx.x); c < ncols; c += static_cast<int>(blockDim.x)) {
        dst[c] = src[c];
    }
}

// Gather selected columns of symmetric col-major [naux, naux] d_Jhalf -> col-major [naux, n_q] d_Jhalf_sub.
// Grid: (n_q), Block: 256.
__global__ void gather_jhalf_cols_kernel(
    int n_q,
    int naux,
    const int* __restrict__ d_q_indices,
    const double* __restrict__ d_Jhalf,
    double* __restrict__ d_Jhalf_sub) {
    const int ql = static_cast<int>(blockIdx.x);
    if (ql >= n_q) return;
    const int q = d_q_indices[ql];
    const double* src = d_Jhalf + static_cast<size_t>(q) * static_cast<size_t>(naux);
    double* dst = d_Jhalf_sub + static_cast<size_t>(ql) * static_cast<size_t>(naux);
    for (int p = static_cast<int>(threadIdx.x); p < naux; p += static_cast<int>(blockDim.x)) {
        dst[p] = src[p];
    }
}

struct ChunkPairMeta {
    int i;
    int j;
    int ribf_off;
    int naux_u;
    int pao_off;
    int npao_u;
    double f_ii_jj;
    double pno_thresh;  // pno_scale * T_CUT_PNO
};

// Gather normalized, kept-PAO i_qa and j_qa directly on GPU from device-resident d_qia[naocc, naux, nbf]
// into compact row-major [A, C] (= col-major [C, A], zero-padded) so Metric TRSM + K_sub run at width C <= P!
__global__ void gather_qia_kept_from_gpu_kernel(
    int B,
    int A,
    int P,
    int C,
    size_t naux_global,
    size_t nbf_global,
    const ChunkPairMeta* __restrict__ meta,
    const int* __restrict__ ribf_idx,
    const int* __restrict__ pao_idx,
    const int* __restrict__ d_n_can,
    const int* __restrict__ d_kept_pao,
    const double* __restrict__ d_inv_sqrt,
    const double* __restrict__ d_qia,
    double* __restrict__ d_i_qa,
    double* __restrict__ d_j_qa) {
    const int b = blockIdx.x;
    if (b >= B) return;

    const ChunkPairMeta m = meta[b];
    const int rank = d_n_can[b];
    const size_t p_off = static_cast<size_t>(b) * static_cast<size_t>(P);
    const size_t base = static_cast<size_t>(b) * static_cast<size_t>(A) * static_cast<size_t>(C);
    const size_t i_slice = static_cast<size_t>(m.i) * naux_global * nbf_global;
    const size_t j_slice = static_cast<size_t>(m.j) * naux_global * nbf_global;
    const int* kept = d_kept_pao + p_off;
    const double* inv_sqrt = d_inv_sqrt + p_off;
    const int total = A * C;

    for (int t = threadIdx.x; t < total; t += blockDim.x) {
        const int c_ij = t % C;
        const int q_ij = t / C;
        double vi = 0.0;
        double vj = 0.0;
        if (q_ij < m.naux_u && c_ij < rank) {
            const int pr = kept[c_ij];
            const double scale = inv_sqrt[pr];
            const size_t q = static_cast<size_t>(ribf_idx[m.ribf_off + q_ij]);
            const size_t a = static_cast<size_t>(pao_idx[m.pao_off + pr]);
            const size_t qa_off = q * nbf_global + a;
            vi = scale * d_qia[i_slice + qa_off];
            vj = scale * d_qia[j_slice + qa_off];
        }
        d_i_qa[base + t] = vi;
        d_j_qa[base + t] = vj;
    }
}

// Gather padded symmetric metric submatrices A_metric (col-major [A, A], identity on padded diag).
__global__ void gather_metric_padded_kernel(
    int B,
    int A,
    int naux_global,
    const ChunkPairMeta* __restrict__ meta,
    const int* __restrict__ ribf_idx,
    const double* __restrict__ d_full_metric,
    double* __restrict__ d_A_metric) {
    const int b = blockIdx.x;
    if (b >= B) return;

    const ChunkPairMeta m = meta[b];
    const size_t base = static_cast<size_t>(b) * static_cast<size_t>(A) * static_cast<size_t>(A);
    const int n2 = A * A;

    for (int t = threadIdx.x; t < n2; t += blockDim.x) {
        const int r = t % A;
        const int c = t / A;
        double val = 0.0;
        if (r < m.naux_u && c < m.naux_u) {
            const int gr = ribf_idx[m.ribf_off + r];
            const int gc = ribf_idx[m.ribf_off + c];
            val = d_full_metric[static_cast<size_t>(gr) * static_cast<size_t>(naux_global) + gc];
        } else if (r == c) {
            val = 1.0;
        }
        d_A_metric[base + t] = val;
    }
}

// Batched GPU Partial Cholesky orthogonalization matching Psi4 BasisSetOrthogonalization::PartialCholesky:
//   1. Normalize S_pao -> S_norm, store inv_sqrt[r] = 1/sqrt(S_pao[r,r]).
//   2. Compute off-diagonal overlap sums od[r] = sum_{c!=r} |S_norm[r,c]| and stable-sort order by od.
//   3. Greedy max-diagonal pivoted Cholesky stopping at diag <= s_cut -> lower factor L_full[0..rank-1, 0..rank-1]
//      and pivot map kept_pao[0..rank-1].
__global__ void pivoted_cholesky_pao_kernel(
    int B,
    int P,
    int nbf,
    double s_cut,
    const ChunkPairMeta* __restrict__ meta,
    const int* __restrict__ pao_idx,
    const double* __restrict__ d_S_pao,
    double* __restrict__ d_inv_sqrt,
    double* __restrict__ d_S_norm,
    double* __restrict__ d_L_full,
    int* __restrict__ d_kept_pao,
    int* __restrict__ d_n_can,
    int* __restrict__ d_int_ws,
    double* __restrict__ d_dbl_ws) {
    const int b = blockIdx.x;
    if (b >= B) return;

    const int tid = threadIdx.x;
    const ChunkPairMeta m = meta[b];
    const int n = m.npao_u;
    const size_t p_off = static_cast<size_t>(b) * static_cast<size_t>(P);
    const size_t m_off = static_cast<size_t>(b) * static_cast<size_t>(P) * static_cast<size_t>(P);

    double* inv_sqrt = d_inv_sqrt + p_off;
    double* S_norm = d_S_norm + m_off;
    double* L = d_L_full + m_off;
    int* kept_pao = d_kept_pao + p_off;

    int* order = d_int_ws + 2 * p_off;
    int* piv = order + P;
    double* diag = d_dbl_ws + 2 * p_off;
    double* od = diag + P;

    // 1. Diagonal normalization factors.
    for (int r = tid; r < P; r += blockDim.x) {
        double inv = 0.0;
        if (r < n) {
            const int gr = pao_idx[m.pao_off + r];
            const double s_rr = d_S_pao[static_cast<size_t>(gr) * static_cast<size_t>(nbf) + gr];
            if (s_rr > 1e-30) {
                inv = rsqrt(s_rr);
            }
        }
        inv_sqrt[r] = inv;
    }
    __syncthreads();

    if (n <= 0) {
        if (tid == 0) d_n_can[b] = 0;
        for (int m_i = tid; m_i < P; m_i += blockDim.x) {
            kept_pao[m_i] = 0;
        }
        return;
    }

    // 2. Gather normalized S_norm (col-major [n, n] with ld=P).
    const int n2 = n * n;
    for (int t = tid; t < n2; t += blockDim.x) {
        const int r = t % n;
        const int c = t / n;
        const int gr = pao_idx[m.pao_off + r];
        const int gc = pao_idx[m.pao_off + c];
        S_norm[r + static_cast<size_t>(c) * P] =
            d_S_pao[static_cast<size_t>(gr) * static_cast<size_t>(nbf) + gc] * inv_sqrt[r] * inv_sqrt[c];
    }
    __syncthreads();

    // 3. Off-diagonal overlap sums for Psi4 sort_indices() ordering.
    for (int r = tid; r < n; r += blockDim.x) {
        double sum = 0.0;
        for (int c = 0; c < n; ++c) {
            if (c != r) sum += fabs(S_norm[r + static_cast<size_t>(c) * P]);
        }
        od[r] = sum;
    }
    __syncthreads();

    // 4. Deterministic parallel stable rank-sort by increasing (od[r], r).
    for (int i = tid; i < n; i += blockDim.x) {
        const double oi = od[i];
        int rk = 0;
        for (int j = 0; j < n; ++j) {
            const double oj = od[j];
            if (oj < oi || (oj == oi && j < i)) {
                ++rk;
            }
        }
        order[rk] = i;
    }
    __syncthreads();

    for (int i = tid; i < n; i += blockDim.x) {
        const int idx = order[i];
        piv[i] = idx;
        diag[i] = S_norm[idx + static_cast<size_t>(idx) * P];
    }
    __syncthreads();

    // 5. Greedy max-diagonal pivoted Cholesky (matching LAPACK DPSTRF stop at ajj <= s_cut).
    __shared__ double s_val[256];
    __shared__ int s_idx[256];
    __shared__ double s_Lk[1536];
    __shared__ int s_rank;

    if (tid == 0) s_rank = n;
    __syncthreads();

    for (int k = 0; k < n; ++k) {
        double best_v = -1.0;
        int best_p = n;
        for (int p = k + tid; p < n; p += blockDim.x) {
            const double v = diag[p];
            if (v > best_v || (v == best_v && p < best_p)) {
                best_v = v;
                best_p = p;
            }
        }
        s_val[tid] = best_v;
        s_idx[tid] = best_p;
        __syncthreads();

        for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
            if (tid < stride) {
                const double v2 = s_val[tid + stride];
                const int p2 = s_idx[tid + stride];
                if (v2 > s_val[tid] || (v2 == s_val[tid] && p2 < s_idx[tid])) {
                    s_val[tid] = v2;
                    s_idx[tid] = p2;
                }
            }
            __syncthreads();
        }

        const double ajj = s_val[0];
        const int pvt = s_idx[0];
        if (!(ajj > s_cut) || pvt >= n) {
            if (tid == 0) s_rank = k;
            __syncthreads();
            break;
        }

        if (pvt != k) {
            if (tid == 0) {
                const int tp = piv[k];
                piv[k] = piv[pvt];
                piv[pvt] = tp;
                const double td = diag[k];
                diag[k] = diag[pvt];
                diag[pvt] = td;
            }
            for (int j = tid; j < k; j += blockDim.x) {
                const size_t col_off = static_cast<size_t>(j) * P;
                const double tmp = L[k + col_off];
                L[k + col_off] = L[pvt + col_off];
                L[pvt + col_off] = tmp;
            }
        }
        __syncthreads();

        const double lkk = sqrt(ajj);
        const double inv_lkk = 1.0 / lkk;
        const int piv_k = piv[k];
        const bool use_sh = (k <= 1536);
        if (use_sh) {
            for (int j = tid; j < k; j += blockDim.x) {
                s_Lk[j] = L[k + static_cast<size_t>(j) * P];
            }
        }
        __syncthreads();

        if (tid == 0) {
            L[k + static_cast<size_t>(k) * P] = lkk;
            diag[k] = 0.0;
        }
        for (int i = k + 1 + tid; i < n; i += blockDim.x) {
            const int piv_i = piv[i];
            double sum = S_norm[piv_i + static_cast<size_t>(piv_k) * P];
            if (use_sh) {
                for (int j = 0; j < k; ++j) {
                    sum -= L[i + static_cast<size_t>(j) * P] * s_Lk[j];
                }
            } else {
                for (int j = 0; j < k; ++j) {
                    sum -= L[i + static_cast<size_t>(j) * P] * L[k + static_cast<size_t>(j) * P];
                }
            }
            const double lik = sum * inv_lkk;
            L[i + static_cast<size_t>(k) * P] = lik;
            diag[i] -= lik * lik;
        }
        __syncthreads();
    }

    const int rank = s_rank;
    if (tid == 0) d_n_can[b] = rank;
    for (int m_i = tid; m_i < P; m_i += blockDim.x) {
        kept_pao[m_i] = (m_i < rank) ? piv[m_i] : 0;
    }
}

// Pack compact [C, C] Cholesky factor L_sub (unit padded diag) and normalized permuted F_sub.
__global__ void pack_cholesky_lf_kernel(
    int B,
    int P,
    int C,
    int nbf,
    const ChunkPairMeta* __restrict__ meta,
    const int* __restrict__ pao_idx,
    const int* __restrict__ d_n_can,
    const int* __restrict__ d_kept_pao,
    const double* __restrict__ d_inv_sqrt,
    const double* __restrict__ d_L_full,
    const double* __restrict__ d_F_pao,
    double* __restrict__ d_L_sub,
    double* __restrict__ d_F_sub) {
    const int b = blockIdx.x;
    if (b >= B) return;

    const ChunkPairMeta m = meta[b];
    const int rank = d_n_can[b];
    const size_t p_off = static_cast<size_t>(b) * static_cast<size_t>(P);
    const size_t pp_off = static_cast<size_t>(b) * static_cast<size_t>(P) * static_cast<size_t>(P);
    const size_t cc_off = static_cast<size_t>(b) * static_cast<size_t>(C) * static_cast<size_t>(C);

    const int* kept = d_kept_pao + p_off;
    const double* inv_sqrt = d_inv_sqrt + p_off;
    const double* L_full = d_L_full + pp_off;

    const int n2 = C * C;
    for (int t = threadIdx.x; t < n2; t += blockDim.x) {
        const int r = t % C;
        const int c = t / C;
        double l_val = 0.0;
        double f_val = 0.0;
        if (r < rank && c < rank) {
            l_val = (r >= c) ? L_full[r + static_cast<size_t>(c) * P] : 0.0;
            const int pr = kept[r];
            const int pc = kept[c];
            const double scale = inv_sqrt[pr] * inv_sqrt[pc];
            const int gr = pao_idx[m.pao_off + pr];
            const int gc = pao_idx[m.pao_off + pc];
            f_val = d_F_pao[static_cast<size_t>(gr) * static_cast<size_t>(nbf) + gc] * scale;
        } else if (r == c) {
            l_val = 1.0;
        }
        d_L_sub[cc_off + t] = l_val;
        d_F_sub[cc_off + t] = f_val;
    }
}

// Pad diagonal [n_active .. N-1] of symmetric block with sign * (||M_active||_F + offset)
// so padded eigenvalues are strictly separated from all physical eigenvalues (by ||M||_2 <= ||M||_F)
// without inflating the matrix norm and losing FP64 precision inside cusolverDnXsyevBatched.
__global__ void pad_sym_diag_kernel(
    int B,
    int N,
    double sign_dir,
    double base_offset,
    const int* __restrict__ d_n_active,
    double* __restrict__ d_mat) {
    const int b = blockIdx.x;
    if (b >= B) return;

    const int na = d_n_active[b];
    const size_t m_off = static_cast<size_t>(b) * static_cast<size_t>(N) * static_cast<size_t>(N);
    const int n2 = N * N;

    double local_sq = 0.0;
    for (int t = threadIdx.x; t < n2; t += blockDim.x) {
        const int r = t % N;
        const int c = t / N;
        if (r < na && c < na) {
            const double v = d_mat[m_off + t];
            local_sq += v * v;
        }
    }
    __shared__ double s_sq[256];
    s_sq[threadIdx.x] = local_sq;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            s_sq[threadIdx.x] += s_sq[threadIdx.x + stride];
        }
        __syncthreads();
    }
    const double sentinel = sign_dir * (sqrt(s_sq[0]) + base_offset);

    for (int t = threadIdx.x; t < n2; t += blockDim.x) {
        const int r = t % N;
        const int c = t / N;
        if (r >= na || c >= na) {
            d_mat[m_off + t] = (r == c) ? sentinel : 0.0;
        }
    }
}

// Zero padded columns >= n_active in [N, N] eigenvector matrix (and optionally reverse active cols to descending).
__global__ void finalize_eigvecs_kernel(
    int B,
    int N,
    bool reverse_active,
    const int* __restrict__ d_n_active,
    const double* __restrict__ d_U_in,
    const double* __restrict__ d_W_in,
    double* __restrict__ d_U_out,
    double* __restrict__ d_W_out) {
    const int b = blockIdx.x;
    if (b >= B) return;

    const int na = d_n_active[b];
    const size_t p_off = static_cast<size_t>(b) * static_cast<size_t>(N);
    const size_t m_off = static_cast<size_t>(b) * static_cast<size_t>(N) * static_cast<size_t>(N);

    for (int k = threadIdx.x; k < N; k += blockDim.x) {
        if (k < na) {
            const int src_k = reverse_active ? (na - 1 - k) : k;
            d_W_out[p_off + k] = d_W_in[p_off + src_k];
        } else {
            d_W_out[p_off + k] = 0.0;
        }
    }

    const int n2 = N * N;
    for (int t = threadIdx.x; t < n2; t += blockDim.x) {
        const int r = t % N;
        const int c = t / N;
        double val = 0.0;
        if (r < na && c < na) {
            const int src_c = reverse_active ? (na - 1 - c) : c;
            val = d_U_in[m_off + r + src_c * N];
        }
        d_U_out[m_off + t] = val;
    }
}

// Stage 1: Fast conditioning / finiteness screen on X_can = L_sub^{-T} * U_F (col-major [C, C]).
// Note ||X_can||_F^2 = tr(S_norm_sub^{-1}) >= 1 / lambda_min(S_norm_sub).
// Emits flag=0 (healthy), flag=1 (candidate for exact GPU check_orth), or flag=2 (hard fail / forced fallback).
__global__ void pno_check_xcan_cond_kernel(
    int B,
    int C,
    double frob2_thresh,
    int force_mode,
    const int* __restrict__ d_n_can,
    const int* __restrict__ d_syev_info,
    const double* __restrict__ d_X_can,
    int* __restrict__ d_bad_flags,
    int* __restrict__ d_bad_count) {
    const int b = blockIdx.x;
    if (b >= B) return;
    const int tid = threadIdx.x;
    const int rank = d_n_can[b];
    int local_bad = (d_syev_info[b] != 0) ? 1 : 0;
    double local_sum = 0.0;
    if (rank > 0 && !local_bad) {
        const double* X = d_X_can + static_cast<size_t>(b) * static_cast<size_t>(C) * static_cast<size_t>(C);
        const int n2 = rank * rank;
        for (int idx = tid; idx < n2; idx += blockDim.x) {
            const int r = idx % rank;
            const int c = idx / rank;
            const double v = X[r + static_cast<size_t>(c) * static_cast<size_t>(C)];
            if (!isfinite(v)) {
                local_bad = 1;
                break;
            }
            local_sum += v * v;
        }
    }
    __shared__ double s_sum[256];
    __shared__ int s_bad[256];
    s_sum[tid] = local_sum;
    s_bad[tid] = local_bad;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s_sum[tid] += s_sum[tid + stride];
            s_bad[tid] |= s_bad[tid + stride];
        }
        __syncthreads();
    }
    if (tid == 0) {
        int flag = 0;
        if (s_bad[0] != 0 || (rank > 0 && (force_mode == 1 || !isfinite(s_sum[0])))) {
            flag = 2;
        } else if (rank > 0 && (force_mode == 2 || s_sum[0] > frob2_thresh)) {
            flag = 1;
        }
        d_bad_flags[b] = flag;
        if (flag != 0) atomicAdd(d_bad_count, 1);
    }
}

// Stage 2a: Pack normalized S_sub (col-major [C, C], zero outside [0..rank-1]) for K flagged candidates.
__global__ void pno_pack_s_sub_cand_kernel(
    int K,
    int P,
    int C,
    int nbf,
    const int* __restrict__ d_cand_b,
    const ChunkPairMeta* __restrict__ meta,
    const int* __restrict__ pao_idx,
    const int* __restrict__ d_n_can,
    const int* __restrict__ d_kept_pao,
    const double* __restrict__ d_inv_sqrt,
    const double* __restrict__ d_S_pao,
    double* __restrict__ d_S_sub) {
    const int m = blockIdx.x;
    if (m >= K) return;
    const int b = d_cand_b[m];
    const int rank = d_n_can[b];
    const ChunkPairMeta mb = meta[b];
    const size_t p_off = static_cast<size_t>(b) * static_cast<size_t>(P);
    const int* kept = d_kept_pao + p_off;
    const double* inv_sqrt = d_inv_sqrt + p_off;
    double* dst = d_S_sub + static_cast<size_t>(m) * static_cast<size_t>(C) * static_cast<size_t>(C);
    const int n2 = C * C;
    for (int t = threadIdx.x; t < n2; t += blockDim.x) {
        const int r = t % C;
        const int c = t / C;
        double val = 0.0;
        if (r < rank && c < rank) {
            const int pr = kept[r];
            const int pc = kept[c];
            const int gr = pao_idx[mb.pao_off + pr];
            const int gc = pao_idx[mb.pao_off + pc];
            val = d_S_pao[static_cast<size_t>(gr) * static_cast<size_t>(nbf) + gc] * inv_sqrt[pr] * inv_sqrt[pc];
        }
        dst[t] = val;
    }
}

// Stage 2b: Exact CPU-equivalent check_orth() on K candidates: ||X_can^T S_norm_sub X_can - I||_F^2 >= 1e-10.
__global__ void pno_check_orth_err_kernel(
    int K,
    int C,
    const int* __restrict__ d_cand_b,
    const int* __restrict__ d_n_can,
    const double* __restrict__ d_XtSX,
    int* __restrict__ d_cand_fail) {
    const int m = blockIdx.x;
    if (m >= K) return;
    const int tid = threadIdx.x;
    const int b = d_cand_b[m];
    const int rank = d_n_can[b];
    const double* M = d_XtSX + static_cast<size_t>(m) * static_cast<size_t>(C) * static_cast<size_t>(C);
    double local_err = 0.0;
    int local_nan = 0;
    const int n2 = rank * rank;
    for (int idx = tid; idx < n2; idx += blockDim.x) {
        const int r = idx % rank;
        const int c = idx / rank;
        const double v = M[r + static_cast<size_t>(c) * static_cast<size_t>(C)];
        const double diff = (r == c) ? (v - 1.0) : v;
        if (!isfinite(diff)) {
            local_nan = 1;
            break;
        }
        local_err += diff * diff;
    }
    __shared__ double s_err[256];
    __shared__ int s_nan[256];
    s_err[tid] = local_err;
    s_nan[tid] = local_nan;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s_err[tid] += s_err[tid + stride];
            s_nan[tid] |= s_nan[tid + stride];
        }
        __syncthreads();
    }
    if (tid == 0) {
        d_cand_fail[m] = (s_nan[0] != 0 || !isfinite(s_err[0]) || s_err[0] >= 1.0e-10) ? 1 : 0;
    }
}

// Rare-domain host canonical orthogonalization fallback matching CPU DLPNO::orthocanonicalizer's
// escalating lindep_tol ladder on a single Cholesky-kept normalized PAO submatrix.
int pno_host_orthocanonicalize_submatrix(
    const SharedMatrix& S_pao,
    const SharedMatrix& F_pao,
    const std::vector<int>& paos,
    const int* kept_pao,
    const double* inv_sqrt,
    int rank,
    int C,
    double s_cut,
    double* out_X_can_colmaj,
    double* out_e_pao) {
    std::memset(out_X_can_colmaj, 0, static_cast<size_t>(C) * static_cast<size_t>(C) * sizeof(double));
    std::memset(out_e_pao, 0, static_cast<size_t>(C) * sizeof(double));
    if (rank <= 0) return 0;

    auto S_sub = std::make_shared<Matrix>("S_norm_sub", rank, rank);
    auto F_sub = std::make_shared<Matrix>("F_norm_sub", rank, rank);
    double** sp = S_sub->pointer();
    double** fp = F_sub->pointer();
    double** S_all = S_pao->pointer();
    double** F_all = F_pao->pointer();
    for (int a = 0; a < rank; ++a) {
        const int la = kept_pao[a];
        const int ga = paos[la];
        const double sa = inv_sqrt[la];
        for (int b = 0; b <= a; ++b) {
            const int lb = kept_pao[b];
            const int gb = paos[lb];
            const double sab = sa * inv_sqrt[lb];
            const double sv = S_all[ga][gb] * sab;
            const double fv = F_all[ga][gb] * sab;
            sp[a][b] = sv;
            sp[b][a] = sv;
            fp[a][b] = fv;
            fp[b][a] = fv;
        }
    }

    SharedMatrix X_sub;
    const double tols[] = {0.0, 1e-2 * s_cut, 1e-1 * s_cut, s_cut, std::max(10.0 * s_cut, 1e-7),
                           std::max(100.0 * s_cut, 1e-6)};
    for (size_t idx = 0; idx < sizeof(tols) / sizeof(tols[0]); ++idx) {
        try {
            BasisSetOrthogonalization orthog(BasisSetOrthogonalization::Canonical, S_sub, tols[idx], 0.0, 0);
            X_sub = orthog.basis_to_orthog_basis();
            break;
        } catch (const PsiException&) {
            if (idx + 1 == sizeof(tols) / sizeof(tols[0])) throw;
        }
    }

    const int n_mo = X_sub->ncol();
    if (n_mo <= 0) return 0;

    auto F_orth = linalg::triplet(X_sub, F_sub, X_sub, true, false, false);
    auto U = std::make_shared<Matrix>("U_F", n_mo, n_mo);
    auto e = std::make_shared<Vector>("e_pao", n_mo);
    F_orth->diagonalize(U, e, descending);

    auto X_can = linalg::doublet(X_sub, U, false, false);
    double** xp = X_can->pointer();
    const double* ep = e->pointer();
    for (int c = 0; c < n_mo; ++c) {
        out_e_pao[c] = ep[c];
        for (int r = 0; r < rank; ++r) {
            out_X_can_colmaj[r + static_cast<size_t>(c) * static_cast<size_t>(C)] = xp[r][c];
        }
    }
    return n_mo;
}

// Host LAPACK fallback for a single padded symmetric matrix when cusolverDnXsyevBatched fails to converge.
// Symmetrizes M_active (na x na), diagonalizes via LAPACK DSYEV (ascending), and packs into col-major [N, N] / [N]
// matching pad_sym_diag_kernel's sentinel layout:
//   - pad_at_bottom=true  (sign_dir=-1, D_ij): physical eigenvalues at [N-na .. N-1] (ascending)
//   - pad_at_bottom=false (sign_dir=+1, F_pno): physical eigenvalues at [0 .. na-1] (ascending)
void pno_host_syev_padded_colmaj(
    const Matrix& M_active,
    int N,
    bool pad_at_bottom,
    double base_offset,
    double* out_U_colmaj,
    double* out_W) {
    const size_t nn = static_cast<size_t>(N) * static_cast<size_t>(N);
    std::memset(out_U_colmaj, 0, nn * sizeof(double));
    std::memset(out_W, 0, static_cast<size_t>(N) * sizeof(double));
    const int na = M_active.nrow();
    if (na <= 0) {
        for (int p = 0; p < N; ++p) {
            out_U_colmaj[p + static_cast<size_t>(p) * N] = 1.0;
            out_W[p] = (pad_at_bottom ? -1.0 : 1.0) * base_offset;
        }
        return;
    }

    auto M_sym = std::make_shared<Matrix>("pno_syev_fb_M", na, na);
    double** mp = M_sym->pointer();
    double** sp = M_active.pointer();
    double frob2 = 0.0;
    for (int r = 0; r < na; ++r) {
        for (int c = 0; c <= r; ++c) {
            const double v = 0.5 * (sp[r][c] + sp[c][r]);
            mp[r][c] = v;
            mp[c][r] = v;
            frob2 += (r == c) ? (v * v) : (2.0 * v * v);
        }
    }

    auto U = std::make_shared<Matrix>("pno_syev_fb_U", na, na);
    auto e = std::make_shared<Vector>("pno_syev_fb_W", na);
    M_sym->diagonalize(U, e, ascending);

    const double sentinel = (pad_at_bottom ? -1.0 : 1.0) * (std::sqrt(frob2) + base_offset);
    double** up = U->pointer();
    const double* ep = e->pointer();
    const int pad_n = N - na;

    if (pad_at_bottom) {
        for (int p = 0; p < pad_n; ++p) {
            out_W[p] = sentinel;
            out_U_colmaj[(na + p) + static_cast<size_t>(p) * N] = 1.0;
        }
        for (int k = 0; k < na; ++k) {
            const int col = pad_n + k;
            out_W[col] = ep[k];
            for (int r = 0; r < na; ++r) {
                out_U_colmaj[r + static_cast<size_t>(col) * N] = up[r][k];
            }
        }
    } else {
        for (int k = 0; k < na; ++k) {
            out_W[k] = ep[k];
            for (int r = 0; r < na; ++r) {
                out_U_colmaj[r + static_cast<size_t>(k) * N] = up[r][k];
            }
        }
        for (int p = na; p < N; ++p) {
            out_W[p] = sentinel;
            out_U_colmaj[p + static_cast<size_t>(p) * N] = 1.0;
        }
    }
}

// Form T_pao, Tt_pao, and initial pair energies (e_init, e_os_init) in canonical PAO basis [0..n_can-1].
__global__ void form_t_tt_init_e_kernel(
    int B,
    int C,
    const ChunkPairMeta* __restrict__ meta,
    const int* __restrict__ d_n_can,
    const double* __restrict__ d_e_pao,
    const double* __restrict__ d_K_can,
    double* __restrict__ d_T_pao,
    double* __restrict__ d_Tt_pao,
    double* __restrict__ d_e_init,
    double* __restrict__ d_e_os_init) {
    const int b = blockIdx.x;
    if (b >= B) return;

    const ChunkPairMeta m = meta[b];
    const int na = d_n_can[b];
    const size_t c_off = static_cast<size_t>(b) * static_cast<size_t>(C);
    const size_t m_off = static_cast<size_t>(b) * static_cast<size_t>(C) * static_cast<size_t>(C);

    double local_e = 0.0;
    double local_os = 0.0;
    const int n2 = C * C;
    for (int t = threadIdx.x; t < n2; t += blockDim.x) {
        const int r = t % C;
        const int c = t / C;
        if (r < na && c < na) {
            const double denom = -d_e_pao[c_off + r] - d_e_pao[c_off + c] + m.f_ii_jj;
            const double k_rc = d_K_can[m_off + r + c * C];
            const double k_cr = d_K_can[m_off + c + r * C];
            const double t_rc = k_rc / denom;
            const double t_cr = k_cr / denom;
            const double tt_rc = 2.0 * t_rc - t_cr;
            if (d_T_pao != nullptr) d_T_pao[m_off + t] = t_rc;
            if (d_Tt_pao != nullptr) d_Tt_pao[m_off + t] = tt_rc;
            local_e += k_rc * tt_rc;
            local_os += k_rc * t_rc;
        } else {
            if (d_T_pao != nullptr) d_T_pao[m_off + t] = 0.0;
            if (d_Tt_pao != nullptr) d_Tt_pao[m_off + t] = 0.0;
        }
    }

    __shared__ double s_e[256];
    __shared__ double s_os[256];
    s_e[threadIdx.x] = local_e;
    s_os[threadIdx.x] = local_os;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            s_e[threadIdx.x] += s_e[threadIdx.x + stride];
            s_os[threadIdx.x] += s_os[threadIdx.x + stride];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        d_e_init[b] = s_e[0];
        d_e_os_init[b] = s_os[0];
    }
}

// Count retained PNOs from ascending eigenvalues of D_ij (physical eigenvalues sit at top [C-n_can .. C-1]).
__global__ void count_pnos_kernel(
    int B,
    int C,
    int min_pno,
    const ChunkPairMeta* __restrict__ meta,
    const int* __restrict__ d_n_can,
    const double* __restrict__ d_W_D,
    int* __restrict__ d_n_pno) {
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;

    const int na = d_n_can[b];
    const size_t c_off = static_cast<size_t>(b) * static_cast<size_t>(C);
    const double thresh = meta[b].pno_thresh;
    int kept = (min_pno < na) ? min_pno : na;
    for (int k = kept; k < na; ++k) {
        const double occ = d_W_D[c_off + (C - 1 - k)];
        if (fabs(occ) >= thresh) {
            ++kept;
        }
    }
    d_n_pno[b] = kept;
}

// Count retained PNOs for CCSD prescreening (matching ccsd.cc:784-828):
//   - Scales diagonal-pair (i == j) occupation numbers by 0.5
//   - Applies OR'd (occ >= thresh || occ_pno/occ_total < t_cut_trace || |e_pno| < t_cut_energy*|e_init| || a < min_pno)
//   - Preserves exact pre-push e_pno lag via O(a) parallel reduction per step
//   - Enforces min_pnos_floor (1 for CCSD) when n_can > 0
__global__ void count_pnos_ccsd_kernel(
    int B,
    int C,
    int min_pno,
    int min_pnos_floor,
    double t_cut_trace,
    double t_cut_energy,
    const ChunkPairMeta* __restrict__ meta,
    const int* __restrict__ d_n_can,
    const double* __restrict__ d_W_D,
    const double* __restrict__ d_e_init,
    const double* __restrict__ d_K_pno_init,
    const double* __restrict__ d_Tt_pno_init,
    int* __restrict__ d_n_pno,
    double* __restrict__ d_occ_last,
    double* __restrict__ d_trace_out) {
    const int b = blockIdx.x;
    if (b >= B) return;

    const int tid = threadIdx.x;
    const ChunkPairMeta m = meta[b];
    const int na = d_n_can[b];
    const size_t c_off = static_cast<size_t>(b) * static_cast<size_t>(C);
    const double diag_factor = (m.i == m.j) ? 0.5 : 1.0;

    __shared__ double s_red[256];

    double local_occ = 0.0;
    for (int a = tid; a < na; a += blockDim.x) {
        local_occ += diag_factor * d_W_D[c_off + (C - 1 - a)];
    }
    s_red[tid] = local_occ;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s_red[tid] += s_red[tid + stride];
        }
        __syncthreads();
    }
    const double occ_total = s_red[0];
    __syncthreads();

    const double thresh = m.pno_thresh;
    const double e_target = t_cut_energy * fabs(d_e_init[b]);
    const bool use_energy = (t_cut_energy > 0.0 && d_K_pno_init != nullptr && d_Tt_pno_init != nullptr);
    const size_t cc_off = static_cast<size_t>(b) * static_cast<size_t>(C) * static_cast<size_t>(C);
    const double* K_init = use_energy ? (d_K_pno_init + cc_off) : nullptr;
    const double* Tt_init = use_energy ? (d_Tt_pno_init + cc_off) : nullptr;

    double e_pno = 0.0;
    double e_sub = 0.0;
    double occ_pno = 0.0;
    int cnt = 0;

    for (int a = 0; a < na; ++a) {
        const double occ_a = diag_factor * d_W_D[c_off + (C - 1 - a)];
        const bool keep =
            (fabs(occ_a) >= thresh) ||
            (occ_total != 0.0 && (occ_pno / occ_total) < t_cut_trace) ||
            (use_energy && fabs(e_pno) < e_target) ||
            (a < min_pno);
        if (!keep) break;

        // Exact pre-push energy value (dot over previous a_curr before appending a).
        e_pno = e_sub;
        occ_pno += occ_a;

        if (use_energy) {
            const int ia = C - 1 - a;
            double local_de = 0.0;
            if (tid == 0) {
                const size_t diag_idx = static_cast<size_t>(ia) * static_cast<size_t>(C) + ia;
                local_de += K_init[diag_idx] * Tt_init[diag_idx];
            }
            for (int p = tid; p < cnt; p += blockDim.x) {
                const int ip = C - 1 - p;
                const size_t idx1 = static_cast<size_t>(ia) * static_cast<size_t>(C) + ip;
                const size_t idx2 = static_cast<size_t>(ip) * static_cast<size_t>(C) + ia;
                local_de += K_init[idx1] * Tt_init[idx1] + K_init[idx2] * Tt_init[idx2];
            }
            s_red[tid] = local_de;
            __syncthreads();
            for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
                if (tid < stride) {
                    s_red[tid] += s_red[tid + stride];
                }
                __syncthreads();
            }
            e_sub += s_red[0];
            __syncthreads();
        }
        ++cnt;
    }

    int final_cnt = cnt;
    if (na > 0 && final_cnt < min_pnos_floor) {
        final_cnt = (min_pnos_floor < na) ? min_pnos_floor : na;
    }

    if (tid == 0) {
        d_n_pno[b] = final_cnt;
        if (d_occ_last != nullptr) {
            d_occ_last[b] = (final_cnt > 0) ? (diag_factor * d_W_D[c_off + (C - final_cnt)]) : 0.0;
        }
        if (d_trace_out != nullptr) {
            d_trace_out[b] = (occ_total != 0.0) ? (occ_pno / occ_total) : 0.0;
        }
    }
}

// Pack top n_pno[b] eigenvectors of D_ij ([C, C]) into compact X_pno_sub [Bs, C, Qs] (descending)
// for a Q-band subset d_sub_idx[0..Bs-1], and build FX_pno_sub[r, c] = e_pao[r] * X_pno_sub[r, c].
__global__ void pack_pno_sub_and_scaled_kernel(
    int Bs,
    int C,
    int Qs,
    const int* __restrict__ d_sub_idx,
    const int* __restrict__ d_n_can,
    const int* __restrict__ d_n_pno,
    const double* __restrict__ d_e_pao,
    const double* __restrict__ d_V_D,
    double* __restrict__ d_X_pno_sub,
    double* __restrict__ d_FX_pno_sub) {
    const int s = blockIdx.x;
    if (s >= Bs) return;

    const int b = d_sub_idx[s];
    const int na = d_n_can[b];
    const int np = d_n_pno[b];
    const size_t c_off = static_cast<size_t>(b) * static_cast<size_t>(C);
    const size_t src_base = static_cast<size_t>(b) * static_cast<size_t>(C) * static_cast<size_t>(C);
    const size_t dst_base = static_cast<size_t>(s) * static_cast<size_t>(C) * static_cast<size_t>(Qs);
    const int total = C * Qs;

    for (int t = threadIdx.x; t < total; t += blockDim.x) {
        const int r = t % C;
        const int col = t / C;
        double val = 0.0;
        double fval = 0.0;
        if (r < na && col < np) {
            const int src_col = C - 1 - col;
            val = d_V_D[src_base + r + src_col * C];
            fval = d_e_pao[c_off + r] * val;
        }
        d_X_pno_sub[dst_base + t] = val;
        d_FX_pno_sub[dst_base + t] = fval;
    }
}

// Compute truncated PNO pair energies (<K_pno, 2*T_pno - T_pno^T> and <K_pno, T_pno>) over active [0..n_pno-1].
__global__ void pno_trunc_energy_kernel(
    int B,
    int Q,
    const int* __restrict__ d_n_pno,
    const double* __restrict__ d_K_pno,
    const double* __restrict__ d_T_pno,
    double* __restrict__ d_e_trunc,
    double* __restrict__ d_e_os_trunc) {
    const int b = blockIdx.x;
    if (b >= B) return;

    const int np = d_n_pno[b];
    const size_t base = static_cast<size_t>(b) * static_cast<size_t>(Q) * static_cast<size_t>(Q);
    const int n2 = Q * Q;
    double local_e = 0.0;
    double local_os = 0.0;

    for (int t = threadIdx.x; t < n2; t += blockDim.x) {
        const int r = t % Q;
        const int c = t / Q;
        if (r < np && c < np) {
            const double k = d_K_pno[base + t];
            const double t_rc = d_T_pno[base + t];
            const double t_cr = d_T_pno[base + c + r * Q];
            local_e += k * (2.0 * t_rc - t_cr);
            local_os += k * t_rc;
        }
    }

    __shared__ double s_e[256];
    __shared__ double s_os[256];
    s_e[threadIdx.x] = local_e;
    s_os[threadIdx.x] = local_os;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            s_e[threadIdx.x] += s_e[threadIdx.x + stride];
            s_os[threadIdx.x] += s_os[threadIdx.x + stride];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        d_e_trunc[b] = s_e[0];
        d_e_os_trunc[b] = s_os[0];
    }
}

// Scatter W_final = X_can * X_pno_can ([Bs, C, Qs]) back to full PAO rows [Bs, P, Qs] via kept_pao & inv_sqrt.
// Caller must zero d_X_final beforehand so unkept PAO rows remain exact 0.0.
__global__ void scatter_x_final_kernel(
    int Bs,
    int P,
    int C,
    int Qs,
    const int* __restrict__ d_sub_idx,
    const int* __restrict__ d_n_can,
    const int* __restrict__ d_n_pno,
    const int* __restrict__ d_kept_pao,
    const double* __restrict__ d_inv_sqrt,
    const double* __restrict__ d_W_final,
    double* __restrict__ d_X_final) {
    const int s = blockIdx.x;
    if (s >= Bs) return;

    const int b = d_sub_idx[s];
    const int rank = d_n_can[b];
    const int np = d_n_pno[b];
    if (rank <= 0 || np <= 0) return;

    const size_t p_off = static_cast<size_t>(b) * static_cast<size_t>(P);
    const size_t cq_off = static_cast<size_t>(s) * static_cast<size_t>(C) * static_cast<size_t>(Qs);
    const size_t pq_off = static_cast<size_t>(s) * static_cast<size_t>(P) * static_cast<size_t>(Qs);

    const int* kept = d_kept_pao + p_off;
    const double* inv_sqrt = d_inv_sqrt + p_off;
    const int total = rank * np;

    for (int t = threadIdx.x; t < total; t += blockDim.x) {
        const int r = t % rank;
        const int col = t / rank;
        const int pr = kept[r];
        d_X_final[pq_off + pr + static_cast<size_t>(col) * P] =
            inv_sqrt[pr] * d_W_final[cq_off + r + static_cast<size_t>(col) * C];
    }
}

// Host LU fallback for a single non-SPD metric block; row_major_i_qa has layout [A, P] (= col-major [P, A]).
void host_lu_solve_fallback_row_major(
    const SharedMatrix& full_metric,
    const std::vector<int>& ribfs,
    int A,
    int P,
    int npao_u,
    double* row_major_i_qa) {
    const int naux_u = static_cast<int>(ribfs.size());
    if (naux_u == 0 || npao_u == 0) return;

    std::vector<double> mat(static_cast<size_t>(naux_u) * static_cast<size_t>(naux_u));
    for (int r = 0; r < naux_u; ++r) {
        const double* row = full_metric->pointer()[ribfs[r]];
        for (int c = 0; c < naux_u; ++c) {
            mat[static_cast<size_t>(r) * naux_u + c] = row[ribfs[c]];
        }
    }
    // Pack compact col-major [naux_u, npao_u] for Fortran DGESV via Psi4's C_DGESV.
    std::vector<double> rhs(static_cast<size_t>(naux_u) * static_cast<size_t>(npao_u));
    for (int c = 0; c < npao_u; ++c) {
        for (int r = 0; r < naux_u; ++r) {
            rhs[static_cast<size_t>(c) * naux_u + r] = row_major_i_qa[static_cast<size_t>(r) * P + c];
        }
    }
    std::vector<int> ipiv(naux_u, 0);
    int info = C_DGESV(naux_u, npao_u, mat.data(), naux_u, ipiv.data(), rhs.data(), naux_u);
    if (info != 0) {
        std::ostringstream msg;
        msg << "DLPNO cuEST PNO Transform: fallback host C_DGESV failed with info=" << info << ".";
        throw PSIEXCEPTION(msg.str());
    }
    std::memset(row_major_i_qa, 0, static_cast<size_t>(A) * static_cast<size_t>(P) * sizeof(double));
    for (int c = 0; c < npao_u; ++c) {
        for (int r = 0; r < naux_u; ++r) {
            row_major_i_qa[static_cast<size_t>(r) * P + c] = rhs[static_cast<size_t>(c) * naux_u + r];
        }
    }
}

}  // namespace

// ---- DlpnoGpuQia implementation ----

struct DlpnoGpuQia::Impl {
    PnoGpuBuf<double> d_qia;
    size_t naocc = 0;
    size_t naux = 0;
    size_t nbf = 0;
};

DlpnoGpuQia::DlpnoGpuQia(size_t naocc, size_t naux, size_t nbf) : impl_(std::make_unique<Impl>()) {
    impl_->naocc = naocc;
    impl_->naux = naux;
    impl_->nbf = nbf;
    impl_->d_qia = PnoGpuBuf<double>(naocc * naux * nbf, "DLPNO GPU-resident (Q|iu)");
}

DlpnoGpuQia::~DlpnoGpuQia() noexcept = default;

void DlpnoGpuQia::scatter_tile_from_device(const double* d_R_tile, size_t i_start, size_t n_i) {
    if (!impl_ || !impl_->d_qia.get() || n_i == 0 || impl_->naux == 0 || impl_->nbf == 0) return;
    dim3 grid(static_cast<unsigned int>(impl_->naux), static_cast<unsigned int>(n_i), 1);
    scatter_dfmo_tile_to_qia_kernel<<<grid, 256, 0, stream_handle>>>(
        d_R_tile, impl_->d_qia.get(), i_start, n_i, impl_->naux, impl_->nbf);
    CHECK_CUDA(cudaGetLastError());
}

size_t DlpnoGpuQia::scatter_to_host_sparse(
    const std::vector<int>& q_to_center,
    const std::vector<std::vector<int>>& riatom_to_lmos_ext,
    const std::vector<std::vector<int>>& riatom_to_lmos_ext_dense,
    const std::vector<std::vector<int>>& riatom_to_paos_ext,
    std::vector<SharedMatrix>& qia_out) const {
    if (!impl_ || !impl_->d_qia.get()) return 0;
    const size_t naocc = impl_->naocc;
    const size_t naux = impl_->naux;
    const size_t nbf = impl_->nbf;

    qia_out.clear();
    qia_out.resize(naux);
    size_t total_doubles = 0;

#pragma omp parallel for schedule(static) reduction(+ : total_doubles)
    for (size_t q = 0; q < naux; ++q) {
        const int centerQ = q_to_center[q];
        const size_t nlmo_q = riatom_to_lmos_ext[centerQ].size();
        const size_t npao_q = riatom_to_paos_ext[centerQ].size();
        qia_out[q] = std::make_shared<Matrix>("(iu|Q)", nlmo_q, npao_q);
        total_doubles += nlmo_q * npao_q;
    }

    if (naocc == 0 || naux == 0 || nbf == 0) {
        return total_doubles;
    }

    const size_t per_i_elems = naux * nbf;
    const size_t per_i_bytes = per_i_elems * sizeof(double);
    const size_t max_stage_bytes = 256ULL << 20;
    const size_t chunk_i = std::max<size_t>(1, std::min(naocc, max_stage_bytes / std::max<size_t>(1, per_i_bytes)));

    PnoPinnedBuf<double> h_stage;
    h_stage.ensure(chunk_i * per_i_elems, "DLPNO GPU->host qia scatter staging");

    for (size_t i_start = 0; i_start < naocc; i_start += chunk_i) {
        const size_t n_i = std::min(chunk_i, naocc - i_start);
        CHECK_CUDA(cudaMemcpyAsync(
            h_stage.get(),
            impl_->d_qia.get() + i_start * per_i_elems,
            n_i * per_i_bytes,
            cudaMemcpyDeviceToHost,
            stream_handle));
        CHECK_CUDA(cudaStreamSynchronize(stream_handle));

        const double* h_ptr = h_stage.get();
#pragma omp parallel for schedule(static)
        for (size_t q = 0; q < naux; ++q) {
            const int centerQ = q_to_center[q];
            const auto& lmo_dense = riatom_to_lmos_ext_dense[centerQ];
            const auto& pao_list = riatom_to_paos_ext[centerQ];
            const size_t npao_q = pao_list.size();
            if (npao_q == 0 || riatom_to_lmos_ext[centerQ].empty()) continue;

            double** qia_q = qia_out[q]->pointer();
            for (size_t ii = 0; ii < n_i; ++ii) {
                const int i_local = lmo_dense[i_start + ii];
                if (i_local == -1) continue;
                double* dst = qia_q[i_local];
                const double* src = h_ptr + (ii * naux + q) * nbf;
                for (size_t u_local = 0; u_local < npao_q; ++u_local) {
                    dst[u_local] = src[pao_list[u_local]];
                }
            }
        }
    }

    return total_doubles;
}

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
    double* d_compact_out) {
    if (naux <= 0 || n_u <= 0 || nbf <= 0) return;
    gather_qab_tile_kernel<<<static_cast<unsigned int>(naux), 256, 0, stream_handle>>>(
        naux, n_u, nbf, d_R_tile, d_q_to_center, d_center_pair_off, d_center_pair_cnt,
        d_pair_u_local, d_pair_v, d_q_out_off, d_compact_out);
    CHECK_CUDA(cudaGetLastError());
}

void gather_rows_from_device(
    int n_rows,
    int ncols,
    const int* d_row_indices,
    const double* d_src,
    double* d_dst) {
    if (n_rows <= 0 || ncols <= 0) return;
    gather_rows_kernel<<<static_cast<unsigned int>(n_rows), 256, 0, stream_handle>>>(
        n_rows, ncols, d_row_indices, d_src, d_dst);
    CHECK_CUDA(cudaGetLastError());
}

void gather_jhalf_cols_from_device(
    int n_q,
    int naux,
    const int* d_q_indices,
    const double* d_Jhalf,
    double* d_Jhalf_sub) {
    if (n_q <= 0 || naux <= 0) return;
    gather_jhalf_cols_kernel<<<static_cast<unsigned int>(n_q), 256, 0, stream_handle>>>(
        n_q, naux, d_q_indices, d_Jhalf, d_Jhalf_sub);
    CHECK_CUDA(cudaGetLastError());
}

double* DlpnoGpuQia::data() const noexcept { return impl_ ? impl_->d_qia.get() : nullptr; }
size_t DlpnoGpuQia::naocc() const noexcept { return impl_ ? impl_->naocc : 0; }
size_t DlpnoGpuQia::naux() const noexcept { return impl_ ? impl_->naux : 0; }
size_t DlpnoGpuQia::nbf() const noexcept { return impl_ ? impl_->nbf : 0; }
size_t DlpnoGpuQia::bytes() const noexcept { return impl_ ? impl_->d_qia.bytes() : 0; }
void DlpnoGpuQia::release() noexcept {
    if (impl_) impl_->d_qia.reset();
}

// ---- Batched GPU PNO Transform ----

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
    const DlpnoGpuPnoCriteria& criteria) {
    using clock = std::chrono::steady_clock;
    auto secs_since = [](clock::time_point t0) {
        return std::chrono::duration<double>(clock::now() - t0).count();
    };

    const int nbf = basisset->nbf();
    const int naux = ribasis->nbf();
    const int n_lmo_pairs = static_cast<int>(ij_to_i_j.size());
    const int min_pno = options.get_int("MIN_PNOS");
    const double s_cut = options.get_double("S_CUT");
    const bool has_gpu_qia = (gpu_qia != nullptr && gpu_qia->data() != nullptr);

    if (criteria.sc_only) {
        outfile->Printf("\n  ==> Semi-Canonical MP2 Pair Prescreening (cuEST GPU) <==\n\n");
    } else if (criteria.ccsd_mode) {
        outfile->Printf("\n  ==> Forming Pair Natural Orbitals (for LMP2, cuEST GPU) <==\n");
    } else {
        outfile->Printf("\n  ==> Forming Pair Natural Orbitals (cuEST GPU) <==\n");
    }

    DlpnoGpuPnoOutput out{};
    out.e_ijs_init.assign(n_lmo_pairs, 0.0);

    if (!criteria.sc_only) {
        K_iajb.resize(n_lmo_pairs);
        T_iajb.resize(n_lmo_pairs);
        Tt_iajb.resize(n_lmo_pairs);
        X_pno.resize(n_lmo_pairs);
        e_pno.resize(n_lmo_pairs);
        n_pno.resize(n_lmo_pairs, 0);
        de_pno.resize(n_lmo_pairs, 0.0);
        de_pno_os.resize(n_lmo_pairs, 0.0);
        de_pno_ss.resize(n_lmo_pairs, 0.0);
        if (criteria.occ_pno_out) criteria.occ_pno_out->assign(n_lmo_pairs, 0.0);
        if (criteria.trace_pno_out) criteria.trace_pno_out->assign(n_lmo_pairs, 0.0);
        if (criteria.e_ratio_pno_out) criteria.e_ratio_pno_out->assign(n_lmo_pairs, 0.0);
    }

    if (n_lmo_pairs == 0) {
        return out;
    }

    cuest_common::ensure_cuest_initialized();
    PnoCublasGuard cublas_guard;
    CusolverParamsGuard syev_params;

    size_t free_bytes = 0;
    const size_t held_bytes = has_gpu_qia ? gpu_qia->bytes() : 0;
    const size_t budget = compute_pno_gpu_budget(options, held_bytes, &free_bytes);

    // 1. Collect unique pairs (i <= j) into P-primary buckets, sorted by naux_u ascending within each P.
    std::map<int, std::vector<int>> p_buckets;
    int n_unique = 0;
    for (int ij = 0; ij < n_lmo_pairs; ++ij) {
        if (ij_to_i_j[ij].first > ij_to_i_j[ij].second) continue;
        const int npao_u = static_cast<int>(lmopair_to_paos[ij].size());
        const int P = quantize_dim(npao_u);
        p_buckets[P].push_back(ij);
        ++n_unique;
    }
    for (auto& kv : p_buckets) {
        std::sort(kv.second.begin(), kv.second.end(), [&](int a, int b) {
            return lmopair_to_ribfs[a].size() < lmopair_to_ribfs[b].size();
        });
    }

    // 2. Upload global static matrices (full_metric, S_pao, F_pao).
    const size_t global_bytes =
        (static_cast<size_t>(naux) * static_cast<size_t>(naux) +
         2 * static_cast<size_t>(nbf) * static_cast<size_t>(nbf)) * sizeof(double);
    if (global_bytes >= budget) {
        std::ostringstream msg;
        msg << "DLPNO cuEST PNO Transform: static matrices (" << global_bytes
            << " B) exceed GPU budget " << budget << " B (free=" << free_bytes << " B).";
        throw PSIEXCEPTION(msg.str());
    }

    PnoGpuBuf<double> d_full_metric(static_cast<size_t>(naux) * static_cast<size_t>(naux), "DLPNO full_metric");
    PnoGpuBuf<double> d_S_pao(static_cast<size_t>(nbf) * static_cast<size_t>(nbf), "DLPNO S_pao");
    PnoGpuBuf<double> d_F_pao(static_cast<size_t>(nbf) * static_cast<size_t>(nbf), "DLPNO F_pao");

    CHECK_CUDA(cudaMemcpyAsync(d_full_metric.get(), full_metric->pointer()[0],
                               static_cast<size_t>(naux) * static_cast<size_t>(naux) * sizeof(double),
                               cudaMemcpyHostToDevice, stream_handle));
    CHECK_CUDA(cudaMemcpyAsync(d_S_pao.get(), S_pao->pointer()[0],
                               static_cast<size_t>(nbf) * static_cast<size_t>(nbf) * sizeof(double),
                               cudaMemcpyHostToDevice, stream_handle));
    CHECK_CUDA(cudaMemcpyAsync(d_F_pao.get(), F_pao->pointer()[0],
                               static_cast<size_t>(nbf) * static_cast<size_t>(nbf) * sizeof(double),
                               cudaMemcpyHostToDevice, stream_handle));

    std::vector<int> q_to_center;
    PnoPinnedBuf<double> h_i_qa_pin, h_j_qa_pin;
    if (!has_gpu_qia) {
        q_to_center.resize(naux);
        for (int q = 0; q < naux; ++q) {
            q_to_center[q] = ribasis->function_to_center(q);
        }
    }

    const size_t rem_budget = budget - global_bytes;
    const size_t max_chunk_target = std::min<size_t>(2048ULL << 20, rem_budget);

    double t_gather_s = 0.0;
    double t_metric_k_s = 0.0;
    double t_orth_can_s = 0.0;
    double t_pno_eig_s = 0.0;
    double t_d2h_scatter_s = 0.0;
    int potrf_fallbacks = 0;
    int orth_fallbacks = 0;
    int orth_checked = 0;
    int syev_fallbacks = 0;
    const char* force_syev_env = std::getenv("PSI4_DLPNO_FORCE_SYEV_FALLBACK");
    const bool force_syev_fb = (force_syev_env != nullptr && force_syev_env[0] == '1');
    const char* force_orth_env = std::getenv("PSI4_DLPNO_FORCE_ORTH_FALLBACK");
    const int force_orth_mode =
        (force_orth_env != nullptr && force_orth_env[0] == '1')
            ? 1
            : ((force_orth_env != nullptr && force_orth_env[0] == '2') ? 2 : 0);
    const double frob2_thresh = std::min(1.0e9, 10.0 / std::max(s_cut, 1.0e-12));
    size_t n_chunks_total = 0;
    double sum_naux_eff = 0.0, sum_A_eff = 0.0;
    double sum_ncan_eff = 0.0, sum_C_eff = 0.0;
    double sum_npao_eff = 0.0, sum_P_eff = 0.0;

    const double one = 1.0, zero = 0.0;

    // Helper: check if a chunk of size B with dims (A, P) fits within target_bytes (and rem_budget).
    const size_t s2_cc_mats =
        criteria.sc_only ? 6ULL : ((criteria.ccsd_mode && criteria.t_cut_energy > 0.0) ? 9ULL : 8ULL);
    auto chunk_fits = [&](int B, int A, int P, size_t target_bytes) -> bool {
        const size_t stage1_per_pair =
            (static_cast<size_t>(A) * A + 2ULL * static_cast<size_t>(A) * P + 3ULL * static_cast<size_t>(P) * P) *
            sizeof(double);
        const size_t stage2_per_pair =
            (s2_cc_mats * static_cast<size_t>(P) * P + 8ULL * static_cast<size_t>(P)) * sizeof(double);
        const size_t peak_s1 = static_cast<size_t>(B) * stage1_per_pair;
        if (peak_s1 + (8ULL << 20) > target_bytes) return false;
        const size_t peak_s2_base = static_cast<size_t>(B) * stage2_per_pair;
        if (peak_s2_base + (8ULL << 20) > target_bytes) return false;

        size_t d_ws = 0, h_ws = 0;
        CHECK_CUSOLVER(cusolverDnXsyevBatched_bufferSize(
            cusolver_handle, syev_params.get(), CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_UPPER,
            static_cast<int64_t>(P), CUDA_R_64F, d_full_metric.get(), static_cast<int64_t>(P),
            CUDA_R_64F, d_full_metric.get(), CUDA_R_64F,
            &d_ws, &h_ws, static_cast<int64_t>(B)));
        const size_t peak = std::max(peak_s1, peak_s2_base + d_ws) + (8ULL << 20);
        return (peak <= target_bytes && peak <= rem_budget);
    };

    // 3. Process each P-primary bucket in GPU-budgeted, A-sorted chunks for high SM utilization.
    for (const auto& kv : p_buckets) {
        const int P = kv.first;
        const auto& bucket_pairs = kv.second;
        const int bucket_total = static_cast<int>(bucket_pairs.size());

        int pos = 0;
        while (pos < bucket_total) {
            // Grow chunk B greedily along A-sorted pairs while keeping A-padding tight once B >= 64.
            const int A_first = quantize_dim(static_cast<int>(lmopair_to_ribfs[bucket_pairs[pos]].size()));
            int end_pos = pos + 1;
            int A = A_first;

            if (!chunk_fits(1, A_first, P, rem_budget)) {
                std::ostringstream msg;
                msg << "DLPNO cuEST PNO Transform: even a 1-pair chunk for bucket (A=" << A_first << ", P=" << P
                    << ") does not fit inside GPU budget " << budget << " B (remaining=" << rem_budget
                    << " B, free=" << free_bytes << " B).";
                throw PSIEXCEPTION(msg.str());
            }

            // First find max end_pos allowed by A-spread policy, then shrink by binary search if over memory target.
            int max_end = pos + 1;
            while (max_end < bucket_total) {
                const int B_try = max_end - pos + 1;
                const int A_try = quantize_dim(static_cast<int>(lmopair_to_ribfs[bucket_pairs[max_end]].size()));
                if (B_try > 64 && A_try > (A_first * 9) / 8) break;
                if (B_try > 512) break;
                ++max_end;
            }

            // Binary search largest valid end_pos in [pos + 1, max_end] fitting in max_chunk_target.
            int lo = pos + 1;
            int hi = max_end;
            while (lo < hi) {
                const int mid = lo + (hi - lo + 1) / 2;
                const int A_mid = quantize_dim(static_cast<int>(lmopair_to_ribfs[bucket_pairs[mid - 1]].size()));
                if (chunk_fits(mid - pos, A_mid, P, max_chunk_target)) {
                    lo = mid;
                } else {
                    hi = mid - 1;
                }
            }
            end_pos = lo;
            const int B = end_pos - pos;
            A = quantize_dim(static_cast<int>(lmopair_to_ribfs[bucket_pairs[end_pos - 1]].size()));
            ++n_chunks_total;

            const size_t aa_stride = static_cast<size_t>(A) * static_cast<size_t>(A);
            const size_t pp_stride = static_cast<size_t>(P) * static_cast<size_t>(P);

            // ---- Stage 0a: Metadata + Index Tables ----
            timer_on("cuEST PNO: Gather (Q|ia)");
            auto t0 = clock::now();

            std::vector<ChunkPairMeta> h_meta(B);
            std::vector<int> h_ribf_idx;
            std::vector<int> h_pao_idx;
            h_ribf_idx.reserve(static_cast<size_t>(B) * A);
            h_pao_idx.reserve(static_cast<size_t>(B) * P);

            for (int b = 0; b < B; ++b) {
                const int ij = bucket_pairs[pos + b];
                const int i = ij_to_i_j[ij].first;
                const int j = ij_to_i_j[ij].second;
                double scale = (i < ncore || j < ncore) ? t_cut_pno_core_scale : 1.0;
                if (i == j) scale *= criteria.t_cut_pno_diag_scale;
                h_meta[b] = {
                    i,
                    j,
                    static_cast<int>(h_ribf_idx.size()),
                    static_cast<int>(lmopair_to_ribfs[ij].size()),
                    static_cast<int>(h_pao_idx.size()),
                    static_cast<int>(lmopair_to_paos[ij].size()),
                    F_lmo->get(i, i) + F_lmo->get(j, j),
                    scale * t_cut_pno,
                };
                h_ribf_idx.insert(h_ribf_idx.end(), lmopair_to_ribfs[ij].begin(), lmopair_to_ribfs[ij].end());
                h_pao_idx.insert(h_pao_idx.end(), lmopair_to_paos[ij].begin(), lmopair_to_paos[ij].end());
            }

            PnoGpuBuf<ChunkPairMeta> d_meta(B, "DLPNO PNO chunk meta");
            PnoGpuBuf<int> d_ribf_idx(h_ribf_idx.size(), "DLPNO PNO ribf idx");
            PnoGpuBuf<int> d_pao_idx(h_pao_idx.size(), "DLPNO PNO pao idx");
            CHECK_CUDA(cudaMemcpyAsync(d_meta.get(), h_meta.data(), B * sizeof(ChunkPairMeta),
                                       cudaMemcpyHostToDevice, stream_handle));
            CHECK_CUDA(cudaMemcpyAsync(d_ribf_idx.get(), h_ribf_idx.data(), h_ribf_idx.size() * sizeof(int),
                                       cudaMemcpyHostToDevice, stream_handle));
            CHECK_CUDA(cudaMemcpyAsync(d_pao_idx.get(), h_pao_idx.data(), h_pao_idx.size() * sizeof(int),
                                       cudaMemcpyHostToDevice, stream_handle));
            t_gather_s += secs_since(t0);
            timer_off("cuEST PNO: Gather (Q|ia)");

            // ---- Stage 1a: Pre-Metric GPU Batched Partial Cholesky -> shrink PAO width P -> C! ----
            timer_on("cuEST PNO: PAO Orthocanonicalize");
            auto t2a = clock::now();

            PnoGpuBuf<double> d_inv_sqrt(static_cast<size_t>(B) * P, "DLPNO PNO inv_sqrt");
            PnoGpuBuf<int> d_kept_pao(static_cast<size_t>(B) * P, "DLPNO PNO kept_pao");
            PnoGpuBuf<int> d_n_can(B, "DLPNO PNO n_can");
            PnoGpuBuf<double> d_L_full(static_cast<size_t>(B) * pp_stride, "DLPNO PNO L_full");

            {
                PnoGpuBuf<double> d_S_norm(static_cast<size_t>(B) * pp_stride, "DLPNO PNO S_norm");
                PnoGpuBuf<int> d_piv_int_ws(static_cast<size_t>(B) * 2 * P, "DLPNO PNO piv int ws");
                PnoGpuBuf<double> d_piv_dbl_ws(static_cast<size_t>(B) * 2 * P, "DLPNO PNO piv dbl ws");

                pivoted_cholesky_pao_kernel<<<static_cast<unsigned int>(B), 256, 0, stream_handle>>>(
                    B, P, nbf, s_cut, d_meta.get(), d_pao_idx.get(), d_S_pao.get(),
                    d_inv_sqrt.get(), d_S_norm.get(), d_L_full.get(), d_kept_pao.get(), d_n_can.get(),
                    d_piv_int_ws.get(), d_piv_dbl_ws.get());
                CHECK_CUDA(cudaGetLastError());
                CHECK_CUDA(cudaStreamSynchronize(stream_handle));
            }

            std::vector<int> h_n_can(B, 0);
            CHECK_CUDA(cudaMemcpyAsync(h_n_can.data(), d_n_can.get(), B * sizeof(int),
                                       cudaMemcpyDeviceToHost, stream_handle));
            std::vector<int> h_kept_pao;
            std::vector<double> h_inv_sqrt;
            if (!has_gpu_qia) {
                h_kept_pao.resize(static_cast<size_t>(B) * P, 0);
                h_inv_sqrt.resize(static_cast<size_t>(B) * P, 0.0);
                CHECK_CUDA(cudaMemcpyAsync(h_kept_pao.data(), d_kept_pao.get(),
                                           h_kept_pao.size() * sizeof(int), cudaMemcpyDeviceToHost, stream_handle));
                CHECK_CUDA(cudaMemcpyAsync(h_inv_sqrt.data(), d_inv_sqrt.get(),
                                           h_inv_sqrt.size() * sizeof(double), cudaMemcpyDeviceToHost, stream_handle));
            }
            CHECK_CUDA(cudaStreamSynchronize(stream_handle));

            int max_n_can = 0;
            for (int b = 0; b < B; ++b) max_n_can = std::max(max_n_can, h_n_can[b]);
            const int C = (max_n_can > 0) ? std::min(P, quantize_dim(max_n_can)) : 0;
            for (int b = 0; b < B; ++b) {
                sum_naux_eff += static_cast<double>(h_meta[b].naux_u);
                sum_A_eff += static_cast<double>(A);
                sum_npao_eff += static_cast<double>(h_meta[b].npao_u);
                sum_P_eff += static_cast<double>(P);
                sum_ncan_eff += static_cast<double>(h_n_can[b]);
                sum_C_eff += static_cast<double>(C);
            }

            if (C == 0) {
                d_L_full.reset();
                t_orth_can_s += secs_since(t2a);
                timer_off("cuEST PNO: PAO Orthocanonicalize");
                if (!criteria.sc_only) {
                    for (int b = 0; b < B; ++b) {
                        const int ij = bucket_pairs[pos + b];
                        const int ji = ij_to_ji[ij];
                        const int i = ij_to_i_j[ij].first;
                        const int j = ij_to_i_j[ij].second;
                        auto K_mat = std::make_shared<Matrix>("K_pno", 0, 0);
                        auto T_mat = std::make_shared<Matrix>("T_pno", 0, 0);
                        auto X_mat = std::make_shared<Matrix>("X_pno", h_meta[b].npao_u, 0);
                        auto e_vec = std::make_shared<Vector>("e_pno", 0);
                        K_iajb[ij] = K_mat;
                        T_iajb[ij] = T_mat;
                        X_pno[ij] = X_mat;
                        e_pno[ij] = e_vec;
                        n_pno[ij] = 0;
                        if (i < j) {
                            K_iajb[ji] = K_mat;
                            T_iajb[ji] = T_mat;
                            X_pno[ji] = X_mat;
                            e_pno[ji] = e_vec;
                            n_pno[ji] = 0;
                        }
                    }
                }
                pos = end_pos;
                continue;
            }

            const size_t cc_stride = static_cast<size_t>(C) * static_cast<size_t>(C);
            const size_t ac_stride = static_cast<size_t>(A) * static_cast<size_t>(C);

            PnoGpuBuf<double> d_L_sub(static_cast<size_t>(B) * cc_stride, "DLPNO PNO L_sub");
            PnoGpuBuf<double> d_work(static_cast<size_t>(B) * cc_stride, "DLPNO PNO F_orth/D work");

            pack_cholesky_lf_kernel<<<static_cast<unsigned int>(B), 256, 0, stream_handle>>>(
                B, P, C, nbf, d_meta.get(), d_pao_idx.get(), d_n_can.get(), d_kept_pao.get(),
                d_inv_sqrt.get(), d_L_full.get(), d_F_pao.get(), d_L_sub.get(), d_work.get());
            CHECK_CUDA(cudaGetLastError());
            CHECK_CUDA(cudaStreamSynchronize(stream_handle));
            d_L_full.reset();
            t_orth_can_s += secs_since(t2a);
            timer_off("cuEST PNO: PAO Orthocanonicalize");

            // ---- Stage 0b: Host-pinned kept-PAO gather (only when gpu_qia is absent) ----
            if (!has_gpu_qia) {
                timer_on("cuEST PNO: Gather (Q|ia)");
                auto t0b = clock::now();
                const size_t total_ac = static_cast<size_t>(B) * ac_stride;
                h_i_qa_pin.ensure(total_ac, "DLPNO PNO pinned i_qa");
                h_j_qa_pin.ensure(total_ac, "DLPNO PNO pinned j_qa");
                double* h_i_ptr = h_i_qa_pin.get();
                double* h_j_ptr = h_j_qa_pin.get();

#pragma omp parallel for schedule(static)
                for (int b = 0; b < B; ++b) {
                    const int ij = bucket_pairs[pos + b];
                    const int i = ij_to_i_j[ij].first;
                    const int j = ij_to_i_j[ij].second;
                    const auto& ribfs = lmopair_to_ribfs[ij];
                    const auto& paos = lmopair_to_paos[ij];
                    const int naux_u = static_cast<int>(ribfs.size());
                    const int rank = h_n_can[b];
                    const int* kept = h_kept_pao.data() + static_cast<size_t>(b) * P;
                    const double* inv_s = h_inv_sqrt.data() + static_cast<size_t>(b) * P;
                    double* dst_i = h_i_ptr + static_cast<size_t>(b) * ac_stride;
                    double* dst_j = h_j_ptr + static_cast<size_t>(b) * ac_stride;
                    std::memset(dst_i, 0, ac_stride * sizeof(double));
                    std::memset(dst_j, 0, ac_stride * sizeof(double));

                    std::vector<int> kept_global(rank);
                    std::vector<double> kept_scale(rank);
                    for (int c_ij = 0; c_ij < rank; ++c_ij) {
                        const int pr = kept[c_ij];
                        kept_global[c_ij] = paos[pr];
                        kept_scale[c_ij] = inv_s[pr];
                    }

                    for (int q_ij = 0; q_ij < naux_u; ++q_ij) {
                        const int q = ribfs[q_ij];
                        const int centerq = q_to_center[q];
                        const int i_loc = riatom_to_lmos_ext_dense[centerq][i];
                        const int j_loc = riatom_to_lmos_ext_dense[centerq][j];
                        const double* row_i = qia[q]->pointer()[i_loc];
                        const double* row_j = qia[q]->pointer()[j_loc];
                        const auto& pao_dense = riatom_to_paos_ext_dense[centerq];
                        double* out_i = dst_i + static_cast<size_t>(q_ij) * C;
                        double* out_j = dst_j + static_cast<size_t>(q_ij) * C;
                        for (int c_ij = 0; c_ij < rank; ++c_ij) {
                            const int p_loc = pao_dense[kept_global[c_ij]];
                            const double sc = kept_scale[c_ij];
                            out_i[c_ij] = sc * row_i[p_loc];
                            out_j[c_ij] = sc * row_j[p_loc];
                        }
                    }
                }
                t_gather_s += secs_since(t0b);
                timer_off("cuEST PNO: Gather (Q|ia)");
            }

            // ---- Stage 1b: Compact [A, C] Metric Solve + K_sub = Y^T * j_qa (direct into [C, C]!) ----
            timer_on("cuEST PNO: Metric Solve + K_pao");
            auto t1 = clock::now();

            PnoGpuBuf<double> d_K_sub(static_cast<size_t>(B) * cc_stride, "DLPNO PNO K_sub");
            {
                PnoGpuBuf<double> d_A_metric(static_cast<size_t>(B) * aa_stride, "DLPNO PNO A_metric");
                PnoGpuBuf<double> d_i_qa(static_cast<size_t>(B) * ac_stride, "DLPNO PNO i_qa");
                PnoGpuBuf<double> d_j_qa(static_cast<size_t>(B) * ac_stride, "DLPNO PNO j_qa");

                if (has_gpu_qia) {
                    gather_qia_kept_from_gpu_kernel<<<static_cast<unsigned int>(B), 256, 0, stream_handle>>>(
                        B, A, P, C, static_cast<size_t>(naux), static_cast<size_t>(nbf),
                        d_meta.get(), d_ribf_idx.get(), d_pao_idx.get(),
                        d_n_can.get(), d_kept_pao.get(), d_inv_sqrt.get(),
                        gpu_qia->data(), d_i_qa.get(), d_j_qa.get());
                    CHECK_CUDA(cudaGetLastError());
                } else {
                    const size_t ac_bytes = static_cast<size_t>(B) * ac_stride * sizeof(double);
                    CHECK_CUDA(cudaMemcpyAsync(d_i_qa.get(), h_i_qa_pin.get(), ac_bytes,
                                               cudaMemcpyHostToDevice, stream_handle));
                    CHECK_CUDA(cudaMemcpyAsync(d_j_qa.get(), h_j_qa_pin.get(), ac_bytes,
                                               cudaMemcpyHostToDevice, stream_handle));
                }

                gather_metric_padded_kernel<<<static_cast<unsigned int>(B), 256, 0, stream_handle>>>(
                    B, A, naux, d_meta.get(), d_ribf_idx.get(), d_full_metric.get(), d_A_metric.get());
                CHECK_CUDA(cudaGetLastError());

                std::vector<double*> h_A_ptrs(B), h_Y_ptrs(B);
                for (int b = 0; b < B; ++b) {
                    h_A_ptrs[b] = d_A_metric.get() + static_cast<size_t>(b) * aa_stride;
                    h_Y_ptrs[b] = d_i_qa.get() + static_cast<size_t>(b) * ac_stride;
                }
                PnoGpuBuf<double*> d_A_ptrs(B, "DLPNO potrf A_ptrs");
                PnoGpuBuf<double*> d_Y_ptrs(B, "DLPNO trsm Y_ptrs");
                PnoGpuBuf<int> d_potrf_info(B, "DLPNO potrf info");

                CHECK_CUDA(cudaMemcpyAsync(d_A_ptrs.get(), h_A_ptrs.data(), B * sizeof(double*),
                                           cudaMemcpyHostToDevice, stream_handle));
                CHECK_CUDA(cudaMemcpyAsync(d_Y_ptrs.get(), h_Y_ptrs.data(), B * sizeof(double*),
                                           cudaMemcpyHostToDevice, stream_handle));

                CHECK_CUSOLVER(cusolverDnDpotrfBatched(
                    cusolver_handle, CUBLAS_FILL_MODE_LOWER, A, d_A_ptrs.get(), A, d_potrf_info.get(), B));

                std::vector<int> h_potrf_info(B, 0);
                CHECK_CUDA(cudaMemcpyAsync(h_potrf_info.data(), d_potrf_info.get(), B * sizeof(int),
                                           cudaMemcpyDeviceToHost, stream_handle));
                CHECK_CUDA(cudaStreamSynchronize(stream_handle));

                bool any_bad_potrf = false;
                for (int b = 0; b < B; ++b) {
                    if (h_potrf_info[b] != 0) {
                        any_bad_potrf = true;
                        break;
                    }
                }

                std::map<int, std::vector<double>> saved_bad_i_qa;
                if (any_bad_potrf && has_gpu_qia) {
                    for (int b = 0; b < B; ++b) {
                        if (h_potrf_info[b] == 0) continue;
                        auto& buf = saved_bad_i_qa[b];
                        buf.resize(ac_stride);
                        CHECK_CUDA(cudaMemcpyAsync(buf.data(), d_i_qa.get() + static_cast<size_t>(b) * ac_stride,
                                                   ac_stride * sizeof(double), cudaMemcpyDeviceToHost, stream_handle));
                    }
                    CHECK_CUDA(cudaStreamSynchronize(stream_handle));
                }

                // d_i_qa is col-major [C, A] (= I_kept^T). Solve Z^T * L^T = I_kept^T, then Y^T * L = Z^T.
                CHECK_CUBLAS(cublasDtrsmBatched(
                    cublas_handle, CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_T, CUBLAS_DIAG_NON_UNIT,
                    C, A, &one, d_A_ptrs.get(), A, d_Y_ptrs.get(), C, B));
                CHECK_CUBLAS(cublasDtrsmBatched(
                    cublas_handle, CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT,
                    C, A, &one, d_A_ptrs.get(), A, d_Y_ptrs.get(), C, B));

                if (any_bad_potrf) {
                    CHECK_CUDA(cudaStreamSynchronize(stream_handle));
                    for (int b = 0; b < B; ++b) {
                        if (h_potrf_info[b] == 0) continue;
                        ++potrf_fallbacks;
                        const int ij = bucket_pairs[pos + b];
                        double* row_i = has_gpu_qia ? saved_bad_i_qa[b].data()
                                                    : (h_i_qa_pin.get() + static_cast<size_t>(b) * ac_stride);
                        host_lu_solve_fallback_row_major(full_metric, lmopair_to_ribfs[ij], A, C, h_n_can[b], row_i);
                        CHECK_CUDA(cudaMemcpyAsync(d_i_qa.get() + static_cast<size_t>(b) * ac_stride,
                                                   row_i, ac_stride * sizeof(double),
                                                   cudaMemcpyHostToDevice, stream_handle));
                    }
                    CHECK_CUDA(cudaStreamSynchronize(stream_handle));
                }

                // K_sub (col-major [C, C]) = Y^T [C, A] * (j_qa_kept^T)^T [A, C].
                CHECK_CUBLAS(cublasDgemmStridedBatched(
                    cublas_handle, CUBLAS_OP_N, CUBLAS_OP_T,
                    C, C, A,
                    &one, d_i_qa.get(), C, static_cast<long long>(ac_stride),
                    d_j_qa.get(), C, static_cast<long long>(ac_stride),
                    &zero, d_K_sub.get(), C, static_cast<long long>(cc_stride),
                    B));
                CHECK_CUDA(cudaStreamSynchronize(stream_handle));
            }
            // d_A_metric, d_i_qa, d_j_qa are now freed before Stage 2!
            t_metric_k_s += secs_since(t1);
            timer_off("cuEST PNO: Metric Solve + K_pao");

            // ---- Stage 2: C x C Orthogonalization TRSM + Canonical Fock + X_can = L_sub^{-T} * U_F ----
            timer_on("cuEST PNO: PAO Orthocanonicalize");
            auto t2 = clock::now();

            // Form F_orth = L_sub^{-1} F_sub L_sub^{-T} (2 TRSMs; K_sub stays untransformed until X_can is built!).
            std::vector<double*> h_L_ptrs(B), h_F_ptrs(B);
            for (int b = 0; b < B; ++b) {
                h_L_ptrs[b] = d_L_sub.get() + static_cast<size_t>(b) * cc_stride;
                h_F_ptrs[b] = d_work.get() + static_cast<size_t>(b) * cc_stride;
            }
            PnoGpuBuf<double*> d_L_ptrs(B, "DLPNO L_sub ptrs");
            PnoGpuBuf<double*> d_F_ptrs(B, "DLPNO F_sub ptrs");
            CHECK_CUDA(cudaMemcpyAsync(d_L_ptrs.get(), h_L_ptrs.data(), B * sizeof(double*),
                                       cudaMemcpyHostToDevice, stream_handle));
            CHECK_CUDA(cudaMemcpyAsync(d_F_ptrs.get(), h_F_ptrs.data(), B * sizeof(double*),
                                       cudaMemcpyHostToDevice, stream_handle));

            CHECK_CUBLAS(cublasDtrsmBatched(
                cublas_handle, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT,
                C, C, &one, d_L_ptrs.get(), C, d_F_ptrs.get(), C, B));
            CHECK_CUBLAS(cublasDtrsmBatched(
                cublas_handle, CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_T, CUBLAS_DIAG_NON_UNIT,
                C, C, &one, d_L_ptrs.get(), C, d_F_ptrs.get(), C, B));

            pad_sym_diag_kernel<<<static_cast<unsigned int>(B), 256, 0, stream_handle>>>(
                B, C, 1.0, 10.0, d_n_can.get(), d_work.get());
            CHECK_CUDA(cudaGetLastError());

            size_t c_syev_d_bytes = 0, c_syev_h_bytes = 0;
            CHECK_CUSOLVER(cusolverDnXsyevBatched_bufferSize(
                cusolver_handle, syev_params.get(), CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_UPPER,
                static_cast<int64_t>(C), CUDA_R_64F, d_work.get(), static_cast<int64_t>(C),
                CUDA_R_64F, d_work.get(), CUDA_R_64F,
                &c_syev_d_bytes, &c_syev_h_bytes, static_cast<int64_t>(B)));

            PnoGpuBuf<double> d_U_F(static_cast<size_t>(B) * cc_stride, "DLPNO PNO X_can");
            PnoGpuBuf<double> d_tmp1(static_cast<size_t>(B) * cc_stride, "DLPNO PNO tmp1");
            PnoGpuBuf<double> d_T_pao(criteria.sc_only ? 0 : static_cast<size_t>(B) * cc_stride, "DLPNO PNO T_pao");
            PnoGpuBuf<double> d_Tt_pao(criteria.sc_only ? 0 : static_cast<size_t>(B) * cc_stride, "DLPNO PNO Tt_pao");
            PnoGpuBuf<double> d_W(static_cast<size_t>(B) * C, "DLPNO PNO W");
            PnoGpuBuf<double> d_e_pao(static_cast<size_t>(B) * C, "DLPNO PNO e_pao");
            PnoGpuBuf<int> d_syev_info(B, "DLPNO PNO syev info");
            PnoGpuBuf<char> d_syev_work(c_syev_d_bytes, "DLPNO PNO syev dev ws");
            std::vector<char> h_syev_work(c_syev_h_bytes);

            CHECK_CUDA(cudaMemsetAsync(d_syev_info.get(), 0, B * sizeof(int), stream_handle));
            CHECK_CUSOLVER(cusolverDnXsyevBatched(
                cusolver_handle, syev_params.get(), CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_UPPER,
                static_cast<int64_t>(C), CUDA_R_64F, d_work.get(), static_cast<int64_t>(C),
                CUDA_R_64F, d_W.get(), CUDA_R_64F,
                d_syev_work.get(), c_syev_d_bytes,
                h_syev_work.empty() ? nullptr : h_syev_work.data(), c_syev_h_bytes,
                d_syev_info.get(), static_cast<int64_t>(B)));

            std::vector<int> h_syev_info(B, 0);

            finalize_eigvecs_kernel<<<static_cast<unsigned int>(B), 256, 0, stream_handle>>>(
                B, C, true, d_n_can.get(), d_work.get(), d_W.get(), d_U_F.get(), d_e_pao.get());
            CHECK_CUDA(cudaGetLastError());

            // Form X_can = L_sub^{-T} * U_F in-place in d_U_F (1 TRSM replaces 2 K_orth TRSMs + 1 W_final TRSM!),
            // then verify conditioning/finiteness before freeing d_L_sub.
            std::vector<double*> h_U_ptrs(B);
            for (int b = 0; b < B; ++b) {
                h_U_ptrs[b] = d_U_F.get() + static_cast<size_t>(b) * cc_stride;
            }
            CHECK_CUDA(cudaMemcpyAsync(d_F_ptrs.get(), h_U_ptrs.data(), B * sizeof(double*),
                                       cudaMemcpyHostToDevice, stream_handle));
            CHECK_CUBLAS(cublasDtrsmBatched(
                cublas_handle, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_T, CUBLAS_DIAG_NON_UNIT,
                C, C, &one, d_L_ptrs.get(), C, d_F_ptrs.get(), C, B));

            PnoGpuBuf<int> d_n_mo(B, "DLPNO PNO n_mo");
            PnoGpuBuf<int> d_orth_bad(B, "DLPNO PNO orth bad");
            PnoGpuBuf<int> d_orth_bad_count(1, "DLPNO PNO orth bad count");
            CHECK_CUDA(cudaMemcpyAsync(d_n_mo.get(), d_n_can.get(), B * sizeof(int),
                                       cudaMemcpyDeviceToDevice, stream_handle));
            CHECK_CUDA(cudaMemsetAsync(d_orth_bad_count.get(), 0, sizeof(int), stream_handle));
            pno_check_xcan_cond_kernel<<<static_cast<unsigned int>(B), 256, 0, stream_handle>>>(
                B, C, frob2_thresh, force_orth_mode, d_n_can.get(), d_syev_info.get(), d_U_F.get(),
                d_orth_bad.get(), d_orth_bad_count.get());
            CHECK_CUDA(cudaGetLastError());

            int h_orth_bad_count = 0;
            CHECK_CUDA(cudaMemcpyAsync(&h_orth_bad_count, d_orth_bad_count.get(), sizeof(int),
                                       cudaMemcpyDeviceToHost, stream_handle));
            CHECK_CUDA(cudaStreamSynchronize(stream_handle));

            if (h_orth_bad_count > 0) {
                std::vector<int> h_orth_bad(B, 0);
                CHECK_CUDA(cudaMemcpy(h_orth_bad.data(), d_orth_bad.get(), B * sizeof(int), cudaMemcpyDeviceToHost));
                std::vector<int> cand_b, true_bad_b;
                cand_b.reserve(h_orth_bad_count);
                true_bad_b.reserve(h_orth_bad_count);
                for (int b = 0; b < B; ++b) {
                    if (h_orth_bad[b] == 1) {
                        cand_b.push_back(b);
                    } else if (h_orth_bad[b] == 2) {
                        true_bad_b.push_back(b);
                    }
                }

                // Stage 2: Exact GPU check_orth() (||X_can^T S_norm_sub X_can - I||_F^2 >= 1e-10) on candidates only,
                // reusing dead d_L_sub and d_work with zero extra matrix allocations.
                if (!cand_b.empty()) {
                    const int K = static_cast<int>(cand_b.size());
                    orth_checked += K;
                    CHECK_CUDA(cudaMemcpyAsync(d_orth_bad.get(), cand_b.data(), K * sizeof(int),
                                               cudaMemcpyHostToDevice, stream_handle));
                    pno_pack_s_sub_cand_kernel<<<static_cast<unsigned int>(K), 256, 0, stream_handle>>>(
                        K, P, C, nbf, d_orth_bad.get(), d_meta.get(), d_pao_idx.get(), d_n_can.get(),
                        d_kept_pao.get(), d_inv_sqrt.get(), d_S_pao.get(), d_L_sub.get());
                    CHECK_CUDA(cudaGetLastError());

                    std::vector<double*> h_pS(K), h_pX(K), h_pSX(K);
                    for (int m = 0; m < K; ++m) {
                        h_pS[m] = d_L_sub.get() + static_cast<size_t>(m) * cc_stride;
                        h_pX[m] = d_U_F.get() + static_cast<size_t>(cand_b[m]) * cc_stride;
                        h_pSX[m] = d_work.get() + static_cast<size_t>(m) * cc_stride;
                    }
                    PnoGpuBuf<double*> d_pSX(K, "DLPNO PNO orth SX ptrs");
                    PnoGpuBuf<int> d_orth_fail(K, "DLPNO PNO orth fail");
                    CHECK_CUDA(cudaMemcpyAsync(d_L_ptrs.get(), h_pS.data(), K * sizeof(double*),
                                               cudaMemcpyHostToDevice, stream_handle));
                    CHECK_CUDA(cudaMemcpyAsync(d_F_ptrs.get(), h_pX.data(), K * sizeof(double*),
                                               cudaMemcpyHostToDevice, stream_handle));
                    CHECK_CUDA(cudaMemcpyAsync(d_pSX.get(), h_pSX.data(), K * sizeof(double*),
                                               cudaMemcpyHostToDevice, stream_handle));

                    CHECK_CUBLAS(cublasDgemmBatched(
                        cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N, C, C, C, &one,
                        static_cast<const double* const*>(d_L_ptrs.get()), C,
                        static_cast<const double* const*>(d_F_ptrs.get()), C,
                        &zero, d_pSX.get(), C, K));
                    CHECK_CUBLAS(cublasDgemmBatched(
                        cublas_handle, CUBLAS_OP_T, CUBLAS_OP_N, C, C, C, &one,
                        static_cast<const double* const*>(d_F_ptrs.get()), C,
                        static_cast<const double* const*>(d_pSX.get()), C,
                        &zero, d_L_ptrs.get(), C, K));

                    pno_check_orth_err_kernel<<<static_cast<unsigned int>(K), 256, 0, stream_handle>>>(
                        K, C, d_orth_bad.get(), d_n_can.get(), d_L_sub.get(), d_orth_fail.get());
                    CHECK_CUDA(cudaGetLastError());

                    std::vector<int> h_orth_fail(K, 0);
                    CHECK_CUDA(cudaMemcpyAsync(h_orth_fail.data(), d_orth_fail.get(), K * sizeof(int),
                                               cudaMemcpyDeviceToHost, stream_handle));
                    CHECK_CUDA(cudaStreamSynchronize(stream_handle));
                    for (int m = 0; m < K; ++m) {
                        if (h_orth_fail[m] != 0) true_bad_b.push_back(cand_b[m]);
                    }
                }

                // Stage 3: OpenMP-parallel canonical orthogonalization host fallback for true failures only.
                if (!true_bad_b.empty()) {
                    const int M = static_cast<int>(true_bad_b.size());
                    std::vector<int> h_kept_all(static_cast<size_t>(M) * static_cast<size_t>(P), 0);
                    std::vector<double> h_inv_all(static_cast<size_t>(M) * static_cast<size_t>(P), 0.0);
                    for (int m = 0; m < M; ++m) {
                        const int b = true_bad_b[m];
                        const int rank = h_n_can[b];
                        const int npao_u = h_meta[b].npao_u;
                        if (rank > 0) {
                            CHECK_CUDA(cudaMemcpyAsync(
                                h_kept_all.data() + static_cast<size_t>(m) * P,
                                d_kept_pao.get() + static_cast<size_t>(b) * P,
                                static_cast<size_t>(rank) * sizeof(int), cudaMemcpyDeviceToHost, stream_handle));
                        }
                        if (npao_u > 0) {
                            CHECK_CUDA(cudaMemcpyAsync(
                                h_inv_all.data() + static_cast<size_t>(m) * P,
                                d_inv_sqrt.get() + static_cast<size_t>(b) * P,
                                static_cast<size_t>(npao_u) * sizeof(double), cudaMemcpyDeviceToHost, stream_handle));
                        }
                    }
                    CHECK_CUDA(cudaStreamSynchronize(stream_handle));

                    std::vector<double> h_X_fix_all(static_cast<size_t>(M) * cc_stride, 0.0);
                    std::vector<double> h_e_fix_all(static_cast<size_t>(M) * C, 0.0);
                    std::vector<int> h_n_mo_fix(M, 0);
                    std::exception_ptr first_exc = nullptr;

#pragma omp parallel for schedule(dynamic, 1) if (M > 1)
                    for (int m = 0; m < M; ++m) {
                        try {
                            const int b = true_bad_b[m];
                            const int ij = bucket_pairs[pos + b];
                            h_n_mo_fix[m] = pno_host_orthocanonicalize_submatrix(
                                S_pao, F_pao, lmopair_to_paos[ij],
                                h_kept_all.data() + static_cast<size_t>(m) * P,
                                h_inv_all.data() + static_cast<size_t>(m) * P,
                                h_n_can[b], C, s_cut,
                                h_X_fix_all.data() + static_cast<size_t>(m) * cc_stride,
                                h_e_fix_all.data() + static_cast<size_t>(m) * C);
                        } catch (...) {
#pragma omp critical
                            {
                                if (!first_exc) first_exc = std::current_exception();
                            }
                        }
                    }
                    if (first_exc) std::rethrow_exception(first_exc);

                    std::vector<int> h_n_mo = h_n_can;
                    for (int m = 0; m < M; ++m) {
                        const int b = true_bad_b[m];
                        h_n_mo[b] = h_n_mo_fix[m];
                        CHECK_CUDA(cudaMemcpyAsync(
                            d_U_F.get() + static_cast<size_t>(b) * cc_stride,
                            h_X_fix_all.data() + static_cast<size_t>(m) * cc_stride,
                            cc_stride * sizeof(double), cudaMemcpyHostToDevice, stream_handle));
                        CHECK_CUDA(cudaMemcpyAsync(
                            d_e_pao.get() + static_cast<size_t>(b) * C,
                            h_e_fix_all.data() + static_cast<size_t>(m) * C,
                            static_cast<size_t>(C) * sizeof(double), cudaMemcpyHostToDevice, stream_handle));
                    }
                    orth_fallbacks += M;
                    CHECK_CUDA(cudaMemcpyAsync(d_n_mo.get(), h_n_mo.data(), B * sizeof(int),
                                               cudaMemcpyHostToDevice, stream_handle));
                    CHECK_CUDA(cudaStreamSynchronize(stream_handle));
                }
            }
            d_L_sub.reset();
            d_L_ptrs.reset();
            d_F_ptrs.reset();

            // K_pao_can = X_can^T * K_sub * X_can (overwrites d_K_sub; F_pao_can is exact diag(d_e_pao)).
            CHECK_CUBLAS(cublasDgemmStridedBatched(
                cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N,
                C, C, C, &one, d_K_sub.get(), C, static_cast<long long>(cc_stride),
                d_U_F.get(), C, static_cast<long long>(cc_stride),
                &zero, d_tmp1.get(), C, static_cast<long long>(cc_stride), B));
            CHECK_CUBLAS(cublasDgemmStridedBatched(
                cublas_handle, CUBLAS_OP_T, CUBLAS_OP_N,
                C, C, C, &one, d_U_F.get(), C, static_cast<long long>(cc_stride),
                d_tmp1.get(), C, static_cast<long long>(cc_stride),
                &zero, d_K_sub.get(), C, static_cast<long long>(cc_stride), B));

            CHECK_CUDA(cudaStreamSynchronize(stream_handle));
            t_orth_can_s += secs_since(t2);
            timer_off("cuEST PNO: PAO Orthocanonicalize");

            // ---- Stage 3: T_pao, D_ij, PNO Eigensolve, Truncation, Canonicalizer ----
            timer_on("cuEST PNO: PNO Eig + Canonicalize");
            auto t3 = clock::now();

            PnoGpuBuf<double> d_e_init(B, "DLPNO PNO e_init");
            PnoGpuBuf<double> d_e_os_init(B, "DLPNO PNO e_os_init");
            PnoGpuBuf<double> d_e_trunc(B, "DLPNO PNO e_trunc");
            PnoGpuBuf<double> d_e_os_trunc(B, "DLPNO PNO e_os_trunc");
            PnoGpuBuf<int> d_n_pno(B, "DLPNO PNO n_pno");

            form_t_tt_init_e_kernel<<<static_cast<unsigned int>(B), 256, 0, stream_handle>>>(
                B, C, d_meta.get(), d_n_mo.get(), d_e_pao.get(), d_K_sub.get(),
                d_T_pao.get(), d_Tt_pao.get(), d_e_init.get(), d_e_os_init.get());
            CHECK_CUDA(cudaGetLastError());

            if (criteria.sc_only) {
                std::vector<double> h_e_init(B, 0.0);
                CHECK_CUDA(cudaMemcpyAsync(h_e_init.data(), d_e_init.get(), B * sizeof(double),
                                           cudaMemcpyDeviceToHost, stream_handle));
                CHECK_CUDA(cudaStreamSynchronize(stream_handle));
                for (int b = 0; b < B; ++b) {
                    const int ij = bucket_pairs[pos + b];
                    const int ji = ij_to_ji[ij];
                    out.e_ijs_init[ij] = h_e_init[b];
                    if (ji != ij) out.e_ijs_init[ji] = h_e_init[b];
                }
                t_pno_eig_s += secs_since(t3);
                timer_off("cuEST PNO: PNO Eig + Canonicalize");
                pos = end_pos;
                continue;
            }

            // D_ij = Tt_pao * T_pao^T + Tt_pao^T * T_pao (stored in d_work)
            CHECK_CUBLAS(cublasDgemmStridedBatched(
                cublas_handle, CUBLAS_OP_N, CUBLAS_OP_T,
                C, C, C, &one, d_Tt_pao.get(), C, static_cast<long long>(cc_stride),
                d_T_pao.get(), C, static_cast<long long>(cc_stride),
                &zero, d_work.get(), C, static_cast<long long>(cc_stride), B));
            CHECK_CUBLAS(cublasDgemmStridedBatched(
                cublas_handle, CUBLAS_OP_T, CUBLAS_OP_N,
                C, C, C, &one, d_Tt_pao.get(), C, static_cast<long long>(cc_stride),
                d_T_pao.get(), C, static_cast<long long>(cc_stride),
                &one, d_work.get(), C, static_cast<long long>(cc_stride), B));

            // Pad inactive diagonal with -(||D||_F + 1) so physical eigenvalues sit at top [C-n_mo .. C-1].
            pad_sym_diag_kernel<<<static_cast<unsigned int>(B), 256, 0, stream_handle>>>(
                B, C, -1.0, 1.0, d_n_mo.get(), d_work.get());
            CHECK_CUDA(cudaGetLastError());

            CHECK_CUDA(cudaMemsetAsync(d_syev_info.get(), 0, B * sizeof(int), stream_handle));
            CHECK_CUSOLVER(cusolverDnXsyevBatched(
                cusolver_handle, syev_params.get(), CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_UPPER,
                static_cast<int64_t>(C), CUDA_R_64F, d_work.get(), static_cast<int64_t>(C),
                CUDA_R_64F, d_W.get(), CUDA_R_64F,
                d_syev_work.get(), c_syev_d_bytes,
                h_syev_work.empty() ? nullptr : h_syev_work.data(), c_syev_h_bytes,
                d_syev_info.get(), static_cast<int64_t>(B)));

            CHECK_CUDA(cudaMemcpyAsync(h_syev_info.data(), d_syev_info.get(), B * sizeof(int),
                                       cudaMemcpyDeviceToHost, stream_handle));
            CHECK_CUDA(cudaStreamSynchronize(stream_handle));
            {
                std::vector<int> syev_bad_b;
                for (int b = 0; b < B; ++b) {
                    if (h_syev_info[b] != 0 || force_syev_fb) {
                        syev_bad_b.push_back(b);
                    }
                }
                if (!syev_bad_b.empty()) {
                    std::vector<double> h_T_buf(cc_stride), h_Tt_buf(cc_stride), h_U_buf(cc_stride), h_W_buf(C);
                    for (int b : syev_bad_b) {
                        int na = 0;
                        CHECK_CUDA(cudaMemcpy(&na, d_n_mo.get() + b, sizeof(int), cudaMemcpyDeviceToHost));
                        SharedMatrix D_mat;
                        if (na > 0) {
                            CHECK_CUDA(cudaMemcpy(h_T_buf.data(), d_T_pao.get() + static_cast<size_t>(b) * cc_stride,
                                                  cc_stride * sizeof(double), cudaMemcpyDeviceToHost));
                            CHECK_CUDA(cudaMemcpy(h_Tt_buf.data(), d_Tt_pao.get() + static_cast<size_t>(b) * cc_stride,
                                                  cc_stride * sizeof(double), cudaMemcpyDeviceToHost));
                            auto T_mat = std::make_shared<Matrix>("pno_fb_T", na, na);
                            auto Tt_mat = std::make_shared<Matrix>("pno_fb_Tt", na, na);
                            double** tp = T_mat->pointer();
                            double** ttp = Tt_mat->pointer();
                            for (int c = 0; c < na; ++c) {
                                const size_t col_off = static_cast<size_t>(c) * static_cast<size_t>(C);
                                for (int r = 0; r < na; ++r) {
                                    tp[r][c] = h_T_buf[r + col_off];
                                    ttp[r][c] = h_Tt_buf[r + col_off];
                                }
                            }
                            D_mat = linalg::doublet(Tt_mat, T_mat, false, true);
                            D_mat->add(linalg::doublet(Tt_mat, T_mat, true, false));
                        } else {
                            D_mat = std::make_shared<Matrix>("pno_fb_D_empty", 0, 0);
                        }
                        pno_host_syev_padded_colmaj(*D_mat, C, true, 1.0, h_U_buf.data(), h_W_buf.data());
                        CHECK_CUDA(cudaMemcpyAsync(d_work.get() + static_cast<size_t>(b) * cc_stride,
                                                   h_U_buf.data(), cc_stride * sizeof(double),
                                                   cudaMemcpyHostToDevice, stream_handle));
                        CHECK_CUDA(cudaMemcpyAsync(d_W.get() + static_cast<size_t>(b) * C,
                                                   h_W_buf.data(), static_cast<size_t>(C) * sizeof(double),
                                                   cudaMemcpyHostToDevice, stream_handle));
                        ++syev_fallbacks;
                    }
                    CHECK_CUDA(cudaStreamSynchronize(stream_handle));
                }
            }

            std::vector<double> h_occ_last, h_trace;
            if (criteria.ccsd_mode) {
                PnoGpuBuf<double> d_occ_last(criteria.occ_pno_out ? B : 0, "DLPNO PNO occ_last");
                PnoGpuBuf<double> d_trace_out(criteria.trace_pno_out ? B : 0, "DLPNO PNO trace_out");
                PnoGpuBuf<double> d_K_pno_init;
                if (criteria.t_cut_energy > 0.0) {
                    d_K_pno_init = PnoGpuBuf<double>(static_cast<size_t>(B) * cc_stride, "DLPNO PNO K_pno_init");
                    // K_pno_init = V_D^T * K_pao_can * V_D
                    CHECK_CUBLAS(cublasDgemmStridedBatched(
                        cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N,
                        C, C, C, &one, d_K_sub.get(), C, static_cast<long long>(cc_stride),
                        d_work.get(), C, static_cast<long long>(cc_stride),
                        &zero, d_tmp1.get(), C, static_cast<long long>(cc_stride), B));
                    CHECK_CUBLAS(cublasDgemmStridedBatched(
                        cublas_handle, CUBLAS_OP_T, CUBLAS_OP_N,
                        C, C, C, &one, d_work.get(), C, static_cast<long long>(cc_stride),
                        d_tmp1.get(), C, static_cast<long long>(cc_stride),
                        &zero, d_K_pno_init.get(), C, static_cast<long long>(cc_stride), B));
                    // Tt_pno_init = V_D^T * Tt_pao * V_D (overwrites d_Tt_pao, which is scratch after D_ij!)
                    CHECK_CUBLAS(cublasDgemmStridedBatched(
                        cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N,
                        C, C, C, &one, d_Tt_pao.get(), C, static_cast<long long>(cc_stride),
                        d_work.get(), C, static_cast<long long>(cc_stride),
                        &zero, d_tmp1.get(), C, static_cast<long long>(cc_stride), B));
                    CHECK_CUBLAS(cublasDgemmStridedBatched(
                        cublas_handle, CUBLAS_OP_T, CUBLAS_OP_N,
                        C, C, C, &one, d_work.get(), C, static_cast<long long>(cc_stride),
                        d_tmp1.get(), C, static_cast<long long>(cc_stride),
                        &zero, d_Tt_pao.get(), C, static_cast<long long>(cc_stride), B));
                }

                count_pnos_ccsd_kernel<<<static_cast<unsigned int>(B), 256, 0, stream_handle>>>(
                    B, C, min_pno, criteria.min_pnos_floor, criteria.t_cut_trace, criteria.t_cut_energy,
                    d_meta.get(), d_n_mo.get(), d_W.get(), d_e_init.get(),
                    d_K_pno_init.get(), criteria.t_cut_energy > 0.0 ? d_Tt_pao.get() : nullptr,
                    d_n_pno.get(), d_occ_last.get(), d_trace_out.get());
                CHECK_CUDA(cudaGetLastError());

                if (criteria.occ_pno_out) {
                    h_occ_last.resize(B, 0.0);
                    CHECK_CUDA(cudaMemcpyAsync(h_occ_last.data(), d_occ_last.get(), B * sizeof(double),
                                               cudaMemcpyDeviceToHost, stream_handle));
                }
                if (criteria.trace_pno_out) {
                    h_trace.resize(B, 0.0);
                    CHECK_CUDA(cudaMemcpyAsync(h_trace.data(), d_trace_out.get(), B * sizeof(double),
                                               cudaMemcpyDeviceToHost, stream_handle));
                }
                CHECK_CUDA(cudaStreamSynchronize(stream_handle));
            } else {
                count_pnos_kernel<<<static_cast<unsigned int>((B + 127) / 128), 128, 0, stream_handle>>>(
                    B, C, min_pno, d_meta.get(), d_n_mo.get(), d_W.get(), d_n_pno.get());
                CHECK_CUDA(cudaGetLastError());
            }

            std::vector<int> h_n_pno(B, 0);
            std::vector<double> h_e_init(B, 0.0), h_e_os_init(B, 0.0);
            CHECK_CUDA(cudaMemcpyAsync(h_n_pno.data(), d_n_pno.get(), B * sizeof(int),
                                       cudaMemcpyDeviceToHost, stream_handle));
            CHECK_CUDA(cudaMemcpyAsync(h_e_init.data(), d_e_init.get(), B * sizeof(double),
                                       cudaMemcpyDeviceToHost, stream_handle));
            CHECK_CUDA(cudaMemcpyAsync(h_e_os_init.data(), d_e_os_init.get(), B * sizeof(double),
                                       cudaMemcpyDeviceToHost, stream_handle));
            CHECK_CUDA(cudaStreamSynchronize(stream_handle));

            for (int b = 0; b < B; ++b) {
                const int ij = bucket_pairs[pos + b];
                const int ji = ij_to_ji[ij];
                out.e_ijs_init[ij] = h_e_init[b];
                if (ji != ij) out.e_ijs_init[ji] = h_e_init[b];
            }

            // Partition active pairs into up to 3 Q-bands (<=32, 33..64, >64) so weak pairs with 10..30 PNOs
            // don't pay Q=112 eigensolve, GEMM, or D2H padding caused by a few strong pairs in the same chunk!
            std::vector<int> q_bands[3];
            for (int b = 0; b < B; ++b) {
                const int np = h_n_pno[b];
                if (np <= 0) {
                    const int ij = bucket_pairs[pos + b];
                    const int ji = ij_to_ji[ij];
                    const int i = ij_to_i_j[ij].first;
                    const int j = ij_to_i_j[ij].second;
                    auto K_mat = std::make_shared<Matrix>("K_pno", 0, 0);
                    auto T_mat = std::make_shared<Matrix>("T_pno", 0, 0);
                    auto X_mat = std::make_shared<Matrix>("X_pno", h_meta[b].npao_u, 0);
                    auto e_vec = std::make_shared<Vector>("e_pno", 0);
                    const double de_ij = h_e_init[b];
                    const double de_os_ij = h_e_os_init[b];
                    const double de_ss_ij = h_e_init[b] - h_e_os_init[b];
                    K_iajb[ij] = K_mat;
                    T_iajb[ij] = T_mat;
                    X_pno[ij] = X_mat;
                    e_pno[ij] = e_vec;
                    n_pno[ij] = 0;
                    de_pno[ij] = de_ij;
                    de_pno_os[ij] = de_os_ij;
                    de_pno_ss[ij] = de_ss_ij;
                    if (i < j) {
                        K_iajb[ji] = K_mat;
                        T_iajb[ji] = T_mat;
                        X_pno[ji] = X_mat;
                        e_pno[ji] = e_vec;
                        n_pno[ji] = 0;
                        de_pno[ji] = de_ij;
                        de_pno_os[ji] = de_os_ij;
                        de_pno_ss[ji] = de_os_ij;
                    }
                } else if (np <= 32) {
                    q_bands[0].push_back(b);
                } else if (np <= 64) {
                    q_bands[1].push_back(b);
                } else {
                    q_bands[2].push_back(b);
                }
            }

            t_pno_eig_s += secs_since(t3);
            timer_off("cuEST PNO: PNO Eig + Canonicalize");

            for (int band = 0; band < 3; ++band) {
                const auto& sub_b = q_bands[band];
                if (sub_b.empty()) continue;

                timer_on("cuEST PNO: PNO Eig + Canonicalize");
                auto t3b = clock::now();

                const int Bs = static_cast<int>(sub_b.size());
                int max_np_sub = 0;
                std::vector<int> h_n_pno_sub(Bs, 0);
                for (int s = 0; s < Bs; ++s) {
                    h_n_pno_sub[s] = h_n_pno[sub_b[s]];
                    max_np_sub = std::max(max_np_sub, h_n_pno_sub[s]);
                }
                const int Qs = std::min(C, quantize_q(max_np_sub));
                const size_t cq_stride = static_cast<size_t>(C) * static_cast<size_t>(Qs);
                const size_t pq_stride = static_cast<size_t>(P) * static_cast<size_t>(Qs);
                const size_t qq_stride = static_cast<size_t>(Qs) * static_cast<size_t>(Qs);

                PnoGpuBuf<int> d_sub_idx(Bs, "DLPNO PNO band idx");
                PnoGpuBuf<int> d_n_pno_sub(Bs, "DLPNO PNO band n_pno");
                CHECK_CUDA(cudaMemcpyAsync(d_sub_idx.get(), sub_b.data(), Bs * sizeof(int),
                                           cudaMemcpyHostToDevice, stream_handle));
                CHECK_CUDA(cudaMemcpyAsync(d_n_pno_sub.get(), h_n_pno_sub.data(), Bs * sizeof(int),
                                           cudaMemcpyHostToDevice, stream_handle));

                // Reuse d_Tt_pao for X_pno_sub [Bs, C, Qs] and d_tmp1 for FX_pno_sub [Bs, C, Qs].
                pack_pno_sub_and_scaled_kernel<<<static_cast<unsigned int>(Bs), 256, 0, stream_handle>>>(
                    Bs, C, Qs, d_sub_idx.get(), d_n_mo.get(), d_n_pno.get(), d_e_pao.get(), d_work.get(),
                    d_Tt_pao.get(), d_tmp1.get());
                CHECK_CUDA(cudaGetLastError());

                PnoGpuBuf<double> d_F_pno(static_cast<size_t>(Bs) * qq_stride, "DLPNO PNO F_pno");
                PnoGpuBuf<double> d_U_pno(static_cast<size_t>(Bs) * qq_stride, "DLPNO PNO U_pno");
                PnoGpuBuf<double> d_W_pno(static_cast<size_t>(Bs) * Qs, "DLPNO PNO W_pno");
                PnoGpuBuf<double> d_e_pno_b(static_cast<size_t>(Bs) * Qs, "DLPNO PNO e_pno_b");
                PnoGpuBuf<double> d_X_pno_can(static_cast<size_t>(Bs) * cq_stride, "DLPNO PNO X_pno_can");
                PnoGpuBuf<double> d_K_pno(static_cast<size_t>(Bs) * qq_stride, "DLPNO PNO K_pno");
                PnoGpuBuf<double> d_T_pno(static_cast<size_t>(Bs) * qq_stride, "DLPNO PNO T_pno");
                PnoGpuBuf<double> d_X_final(static_cast<size_t>(Bs) * pq_stride, "DLPNO PNO X_final");

                // F_pno = X_pno_sub^T * (diag(e_pao) * X_pno_sub)
                CHECK_CUBLAS(cublasDgemmStridedBatched(
                    cublas_handle, CUBLAS_OP_T, CUBLAS_OP_N,
                    Qs, Qs, C, &one, d_Tt_pao.get(), C, static_cast<long long>(cq_stride),
                    d_tmp1.get(), C, static_cast<long long>(cq_stride),
                    &zero, d_F_pno.get(), Qs, static_cast<long long>(qq_stride), Bs));

                pad_sym_diag_kernel<<<static_cast<unsigned int>(Bs), 256, 0, stream_handle>>>(
                    Bs, Qs, 1.0, 10.0, d_n_pno_sub.get(), d_F_pno.get());
                CHECK_CUDA(cudaGetLastError());

                size_t q_d_bytes = 0, q_h_bytes = 0;
                CHECK_CUSOLVER(cusolverDnXsyevBatched_bufferSize(
                    cusolver_handle, syev_params.get(), CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_UPPER,
                    static_cast<int64_t>(Qs), CUDA_R_64F, d_F_pno.get(), static_cast<int64_t>(Qs),
                    CUDA_R_64F, d_W_pno.get(), CUDA_R_64F,
                    &q_d_bytes, &q_h_bytes, static_cast<int64_t>(Bs)));

                PnoGpuBuf<char> d_q_work_extra;
                void* q_d_ptr = d_syev_work.get();
                if (q_d_bytes > c_syev_d_bytes) {
                    d_q_work_extra = PnoGpuBuf<char>(q_d_bytes, "DLPNO PNO Q syev ws");
                    q_d_ptr = d_q_work_extra.get();
                }
                if (q_h_bytes > h_syev_work.size()) {
                    h_syev_work.resize(q_h_bytes);
                }

                CHECK_CUSOLVER(cusolverDnXsyevBatched(
                    cusolver_handle, syev_params.get(), CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_UPPER,
                    static_cast<int64_t>(Qs), CUDA_R_64F, d_F_pno.get(), static_cast<int64_t>(Qs),
                    CUDA_R_64F, d_W_pno.get(), CUDA_R_64F,
                    q_d_ptr, q_d_bytes,
                    q_h_bytes == 0 ? nullptr : h_syev_work.data(), q_h_bytes,
                    d_syev_info.get(), static_cast<int64_t>(Bs)));

                std::vector<int> h_syev_info_sub(Bs, 0);
                CHECK_CUDA(cudaMemcpyAsync(h_syev_info_sub.data(), d_syev_info.get(), Bs * sizeof(int),
                                           cudaMemcpyDeviceToHost, stream_handle));
                CHECK_CUDA(cudaStreamSynchronize(stream_handle));
                {
                    std::vector<int> syev_bad_s;
                    for (int s = 0; s < Bs; ++s) {
                        if (h_syev_info_sub[s] != 0 || force_syev_fb) {
                            syev_bad_s.push_back(s);
                        }
                    }
                    if (!syev_bad_s.empty()) {
                        std::vector<double> h_X_buf(cq_stride), h_FX_buf(cq_stride), h_U_buf(qq_stride), h_W_buf(Qs);
                        for (int s : syev_bad_s) {
                            const int np = h_n_pno_sub[s];
                            SharedMatrix F_mat;
                            if (np > 0) {
                                CHECK_CUDA(cudaMemcpy(h_X_buf.data(), d_Tt_pao.get() + static_cast<size_t>(s) * cq_stride,
                                                      cq_stride * sizeof(double), cudaMemcpyDeviceToHost));
                                CHECK_CUDA(cudaMemcpy(h_FX_buf.data(), d_tmp1.get() + static_cast<size_t>(s) * cq_stride,
                                                      cq_stride * sizeof(double), cudaMemcpyDeviceToHost));
                                auto X_mat = std::make_shared<Matrix>("pno_fb_X", C, np);
                                auto FX_mat = std::make_shared<Matrix>("pno_fb_FX", C, np);
                                double** xp = X_mat->pointer();
                                double** fxp = FX_mat->pointer();
                                for (int c = 0; c < np; ++c) {
                                    const size_t col_off = static_cast<size_t>(c) * static_cast<size_t>(C);
                                    for (int r = 0; r < C; ++r) {
                                        xp[r][c] = h_X_buf[r + col_off];
                                        fxp[r][c] = h_FX_buf[r + col_off];
                                    }
                                }
                                F_mat = linalg::doublet(X_mat, FX_mat, true, false);
                            } else {
                                F_mat = std::make_shared<Matrix>("pno_fb_F_empty", 0, 0);
                            }
                            pno_host_syev_padded_colmaj(*F_mat, Qs, false, 10.0, h_U_buf.data(), h_W_buf.data());
                            CHECK_CUDA(cudaMemcpyAsync(d_F_pno.get() + static_cast<size_t>(s) * qq_stride,
                                                       h_U_buf.data(), qq_stride * sizeof(double),
                                                       cudaMemcpyHostToDevice, stream_handle));
                            CHECK_CUDA(cudaMemcpyAsync(d_W_pno.get() + static_cast<size_t>(s) * Qs,
                                                       h_W_buf.data(), static_cast<size_t>(Qs) * sizeof(double),
                                                       cudaMemcpyHostToDevice, stream_handle));
                            ++syev_fallbacks;
                        }
                        CHECK_CUDA(cudaStreamSynchronize(stream_handle));
                    }
                }

                finalize_eigvecs_kernel<<<static_cast<unsigned int>(Bs), 256, 0, stream_handle>>>(
                    Bs, Qs, true, d_n_pno_sub.get(), d_F_pno.get(), d_W_pno.get(), d_U_pno.get(), d_e_pno_b.get());
                CHECK_CUDA(cudaGetLastError());

                // X_pno_can = X_pno_sub * U_pno ([Bs, C, Qs], keeping d_work/V_D intact for remaining bands!)
                CHECK_CUBLAS(cublasDgemmStridedBatched(
                    cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N,
                    C, Qs, Qs, &one, d_Tt_pao.get(), C, static_cast<long long>(cq_stride),
                    d_U_pno.get(), Qs, static_cast<long long>(qq_stride),
                    &zero, d_X_pno_can.get(), C, static_cast<long long>(cq_stride), Bs));

                // Pointer arrays into [C, C] chunk buffers for zero-copy batched band GEMMs.
                std::vector<const double*> h_K_band(Bs), h_T_band(Bs), h_Xcan_band(Bs), h_Xpno_band(Bs);
                std::vector<double*> h_tmp1_band(Bs);
                for (int s = 0; s < Bs; ++s) {
                    const size_t b_cc = static_cast<size_t>(sub_b[s]) * cc_stride;
                    const size_t s_cq = static_cast<size_t>(s) * cq_stride;
                    h_K_band[s] = d_K_sub.get() + b_cc;
                    h_T_band[s] = d_T_pao.get() + b_cc;
                    h_Xcan_band[s] = d_U_F.get() + b_cc;
                    h_Xpno_band[s] = d_X_pno_can.get() + s_cq;
                    h_tmp1_band[s] = d_tmp1.get() + s_cq;
                }
                PnoGpuBuf<const double*> d_K_band(Bs, "DLPNO band K ptrs");
                PnoGpuBuf<const double*> d_T_band(Bs, "DLPNO band T ptrs");
                PnoGpuBuf<const double*> d_Xcan_band(Bs, "DLPNO band Xcan ptrs");
                PnoGpuBuf<const double*> d_Xpno_band(Bs, "DLPNO band Xpno ptrs");
                PnoGpuBuf<double*> d_tmp1_band(Bs, "DLPNO band tmp1 ptrs");
                CHECK_CUDA(cudaMemcpyAsync(d_K_band.get(), h_K_band.data(), Bs * sizeof(const double*),
                                           cudaMemcpyHostToDevice, stream_handle));
                CHECK_CUDA(cudaMemcpyAsync(d_T_band.get(), h_T_band.data(), Bs * sizeof(const double*),
                                           cudaMemcpyHostToDevice, stream_handle));
                CHECK_CUDA(cudaMemcpyAsync(d_Xcan_band.get(), h_Xcan_band.data(), Bs * sizeof(const double*),
                                           cudaMemcpyHostToDevice, stream_handle));
                CHECK_CUDA(cudaMemcpyAsync(d_Xpno_band.get(), h_Xpno_band.data(), Bs * sizeof(const double*),
                                           cudaMemcpyHostToDevice, stream_handle));
                CHECK_CUDA(cudaMemcpyAsync(d_tmp1_band.get(), h_tmp1_band.data(), Bs * sizeof(double*),
                                           cudaMemcpyHostToDevice, stream_handle));

                // K_pno = X_pno_can^T * K_pao_can[b] * X_pno_can
                CHECK_CUBLAS(cublasDgemmBatched(
                    cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N,
                    C, Qs, C, &one, d_K_band.get(), C, d_Xpno_band.get(), C, &zero, d_tmp1_band.get(), C, Bs));
                CHECK_CUBLAS(cublasDgemmStridedBatched(
                    cublas_handle, CUBLAS_OP_T, CUBLAS_OP_N,
                    Qs, Qs, C, &one, d_X_pno_can.get(), C, static_cast<long long>(cq_stride),
                    d_tmp1.get(), C, static_cast<long long>(cq_stride),
                    &zero, d_K_pno.get(), Qs, static_cast<long long>(qq_stride), Bs));

                // T_pno = X_pno_can^T * T_pao[b] * X_pno_can
                CHECK_CUBLAS(cublasDgemmBatched(
                    cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N,
                    C, Qs, C, &one, d_T_band.get(), C, d_Xpno_band.get(), C, &zero, d_tmp1_band.get(), C, Bs));
                CHECK_CUBLAS(cublasDgemmStridedBatched(
                    cublas_handle, CUBLAS_OP_T, CUBLAS_OP_N,
                    Qs, Qs, C, &one, d_X_pno_can.get(), C, static_cast<long long>(cq_stride),
                    d_tmp1.get(), C, static_cast<long long>(cq_stride),
                    &zero, d_T_pno.get(), Qs, static_cast<long long>(qq_stride), Bs));

                // W_final = X_can[b] * X_pno_can (already includes L_sub^{-T} -> zero TRSM needed!), then scatter!
                CHECK_CUBLAS(cublasDgemmBatched(
                    cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N,
                    C, Qs, C, &one, d_Xcan_band.get(), C, d_Xpno_band.get(), C, &zero, d_tmp1_band.get(), C, Bs));

                CHECK_CUDA(cudaMemsetAsync(d_X_final.get(), 0,
                                           static_cast<size_t>(Bs) * pq_stride * sizeof(double), stream_handle));
                scatter_x_final_kernel<<<static_cast<unsigned int>(Bs), 256, 0, stream_handle>>>(
                    Bs, P, C, Qs, d_sub_idx.get(), d_n_can.get(), d_n_pno.get(), d_kept_pao.get(), d_inv_sqrt.get(),
                    d_tmp1.get(), d_X_final.get());
                CHECK_CUDA(cudaGetLastError());

                // Truncated pair energies directly from K_pno & T_pno.
                pno_trunc_energy_kernel<<<static_cast<unsigned int>(Bs), 256, 0, stream_handle>>>(
                    Bs, Qs, d_n_pno_sub.get(), d_K_pno.get(), d_T_pno.get(),
                    d_e_trunc.get(), d_e_os_trunc.get());
                CHECK_CUDA(cudaGetLastError());

                CHECK_CUDA(cudaStreamSynchronize(stream_handle));
                t_pno_eig_s += secs_since(t3b);
                timer_off("cuEST PNO: PNO Eig + Canonicalize");

                // ---- Stage 4: Compact Q-band D2H + scatter to Psi4 Matrices ----
                timer_on("cuEST PNO: D2H + Scatter");
                auto t4 = clock::now();

                std::vector<double> h_K_pno(static_cast<size_t>(Bs) * qq_stride);
                std::vector<double> h_T_pno(static_cast<size_t>(Bs) * qq_stride);
                std::vector<double> h_X_final(static_cast<size_t>(Bs) * pq_stride);
                std::vector<double> h_e_pno_out(static_cast<size_t>(Bs) * Qs);
                std::vector<double> h_e_trunc(Bs, 0.0), h_e_os_trunc(Bs, 0.0);

                CHECK_CUDA(cudaMemcpyAsync(h_K_pno.data(), d_K_pno.get(), h_K_pno.size() * sizeof(double),
                                           cudaMemcpyDeviceToHost, stream_handle));
                CHECK_CUDA(cudaMemcpyAsync(h_T_pno.data(), d_T_pno.get(), h_T_pno.size() * sizeof(double),
                                           cudaMemcpyDeviceToHost, stream_handle));
                CHECK_CUDA(cudaMemcpyAsync(h_X_final.data(), d_X_final.get(), h_X_final.size() * sizeof(double),
                                           cudaMemcpyDeviceToHost, stream_handle));
                CHECK_CUDA(cudaMemcpyAsync(h_e_pno_out.data(), d_e_pno_b.get(), h_e_pno_out.size() * sizeof(double),
                                           cudaMemcpyDeviceToHost, stream_handle));
                CHECK_CUDA(cudaMemcpyAsync(h_e_trunc.data(), d_e_trunc.get(), Bs * sizeof(double),
                                           cudaMemcpyDeviceToHost, stream_handle));
                CHECK_CUDA(cudaMemcpyAsync(h_e_os_trunc.data(), d_e_os_trunc.get(), Bs * sizeof(double),
                                           cudaMemcpyDeviceToHost, stream_handle));
                CHECK_CUDA(cudaStreamSynchronize(stream_handle));

#pragma omp parallel for schedule(static)
                for (int s = 0; s < Bs; ++s) {
                    const int b = sub_b[s];
                    const int ij = bucket_pairs[pos + b];
                    const int ji = ij_to_ji[ij];
                    const int i = ij_to_i_j[ij].first;
                    const int j = ij_to_i_j[ij].second;
                    const int np = h_n_pno_sub[s];
                    const int npao_u = h_meta[b].npao_u;

                    auto K_mat = std::make_shared<Matrix>("K_pno", np, np);
                    auto T_mat = std::make_shared<Matrix>("T_pno", np, np);
                    auto X_mat = std::make_shared<Matrix>("X_pno", npao_u, np);
                    auto e_vec = std::make_shared<Vector>("e_pno", np);

                    const double* src_k = h_K_pno.data() + static_cast<size_t>(s) * qq_stride;
                    const double* src_t = h_T_pno.data() + static_cast<size_t>(s) * qq_stride;
                    const double* src_x = h_X_final.data() + static_cast<size_t>(s) * pq_stride;
                    const double* src_e = h_e_pno_out.data() + static_cast<size_t>(s) * Qs;

                    double** kp = K_mat->pointer();
                    double** tp = T_mat->pointer();
                    double** xp = X_mat->pointer();
                    double* ep = e_vec->pointer();

                    for (int r = 0; r < np; ++r) {
                        ep[r] = src_e[r];
                        for (int c = 0; c < np; ++c) {
                            kp[r][c] = src_k[static_cast<size_t>(c) * Qs + r];
                            tp[r][c] = src_t[static_cast<size_t>(c) * Qs + r];
                        }
                    }
                    for (int r = 0; r < npao_u; ++r) {
                        for (int c = 0; c < np; ++c) {
                            xp[r][c] = src_x[static_cast<size_t>(c) * P + r];
                        }
                    }

                    const double de_ij = h_e_init[b] - h_e_trunc[s];
                    const double de_os_ij = h_e_os_init[b] - h_e_os_trunc[s];
                    const double de_ss_ij = (h_e_init[b] - h_e_os_init[b]) - (h_e_trunc[s] - h_e_os_trunc[s]);

                    K_iajb[ij] = K_mat;
                    T_iajb[ij] = T_mat;
                    X_pno[ij] = X_mat;
                    e_pno[ij] = e_vec;
                    n_pno[ij] = np;
                    de_pno[ij] = de_ij;
                    de_pno_os[ij] = de_os_ij;
                    de_pno_ss[ij] = de_ss_ij;
                    if (criteria.occ_pno_out) (*criteria.occ_pno_out)[ij] = h_occ_last[b];
                    if (criteria.trace_pno_out) (*criteria.trace_pno_out)[ij] = h_trace[b];
                    if (criteria.e_ratio_pno_out) {
                        (*criteria.e_ratio_pno_out)[ij] = (h_e_init[b] != 0.0) ? (h_e_trunc[s] / h_e_init[b]) : 0.0;
                    }

                    if (i < j) {
                        K_iajb[ji] = K_mat->transpose();
                        T_iajb[ji] = T_mat->transpose();
                        X_pno[ji] = X_mat;
                        e_pno[ji] = e_vec;
                        n_pno[ji] = np;
                        de_pno[ji] = de_ij;
                        de_pno_os[ji] = de_os_ij;
                        // Match upstream dlpno.cc:1971 parity (de_pno_ss_[ji] = de_pno_ij_os).
                        de_pno_ss[ji] = de_os_ij;
                        if (criteria.occ_pno_out) (*criteria.occ_pno_out)[ji] = (*criteria.occ_pno_out)[ij];
                        if (criteria.trace_pno_out) (*criteria.trace_pno_out)[ji] = (*criteria.trace_pno_out)[ij];
                        if (criteria.e_ratio_pno_out) (*criteria.e_ratio_pno_out)[ji] = (*criteria.e_ratio_pno_out)[ij];
                    }
                }
                t_d2h_scatter_s += secs_since(t4);
                timer_off("cuEST PNO: D2H + Scatter");
            }

            pos = end_pos;
        }
    }

    if (!criteria.sc_only) {
        int pno_count_total = 0, pno_count_min = nbf, pno_count_max = 0;
        for (int ij = 0; ij < n_lmo_pairs; ++ij) {
            pno_count_total += n_pno[ij];
            pno_count_min = std::min(pno_count_min, n_pno[ij]);
            pno_count_max = std::max(pno_count_max, n_pno[ij]);
            out.de_pno_total += de_pno[ij];
            out.de_pno_total_os += de_pno_os[ij];
            out.de_pno_total_ss += de_pno_ss[ij];
        }

        if (!criteria.ccsd_mode) {
            outfile->Printf("  \n");
            outfile->Printf("    Natural Orbitals per Local MO pair:\n");
            outfile->Printf("      Avg: %3d NOs \n", pno_count_total / n_lmo_pairs);
            outfile->Printf("      Min: %3d NOs \n", pno_count_min);
            outfile->Printf("      Max: %3d NOs \n", pno_count_max);
            outfile->Printf("  \n");
            outfile->Printf("    PNO truncation energy = %.12f\n", out.de_pno_total);
        }
    }

    outfile->Printf(
        "\n    cuEST PNO Transform summary: gather=%.3fs, metric+K=%.3fs, orth+can=%.3fs, pno_eig=%.3fs, d2h+scatter=%.3fs\n"
        "      unique_pairs=%d, p_buckets=%zu, chunks=%zu, qia=%s, potrf_fallbacks=%d, orth_fallbacks=%d, orth_checked=%d, syev_fallbacks=%d, pad(A=%.2fx P=%.2fx C=%.2fx)\n\n",
        t_gather_s, t_metric_k_s, t_orth_can_s, t_pno_eig_s, t_d2h_scatter_s,
        n_unique, p_buckets.size(), n_chunks_total,
        has_gpu_qia ? "GPU-resident" : "host-pinned",
        potrf_fallbacks, orth_fallbacks, orth_checked, syev_fallbacks,
        (sum_naux_eff > 0.0) ? (sum_A_eff / sum_naux_eff) : 1.0,
        (sum_npao_eff > 0.0) ? (sum_P_eff / sum_npao_eff) : 1.0,
        (sum_ncan_eff > 0.0) ? (sum_C_eff / sum_ncan_eff) : 1.0);

    if (!criteria.sc_only) {
#pragma omp parallel for schedule(static, 1)
        for (int ij = 0; ij < n_lmo_pairs; ++ij) {
            Tt_iajb[ij] = T_iajb[ij]->clone();
            Tt_iajb[ij]->scale(2.0);
            Tt_iajb[ij]->subtract(T_iajb[ij]->transpose());
        }
    }

    return out;
}

}  // namespace dlpno
}  // namespace psi

#endif  // USING_cuEST
