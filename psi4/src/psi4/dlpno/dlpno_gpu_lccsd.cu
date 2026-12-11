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
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <limits>
#include <sstream>
#include <unordered_map>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

extern cublasHandle_t cublas_handle;
extern cudaStream_t stream_handle;

namespace psi {
namespace dlpno {

namespace {

template <typename T>
class LccsdGpuBuf {
    T* ptr_ = nullptr;
    size_t cap_ = 0;

   public:
    LccsdGpuBuf() = default;
    explicit LccsdGpuBuf(size_t count, const char* label = "DLPNO LCCSD GPU buffer") {
        ensure(count, label);
    }
    ~LccsdGpuBuf() noexcept { reset(); }

    void reset() noexcept {
        if (ptr_) {
            cudaFree(ptr_);
            ptr_ = nullptr;
            cap_ = 0;
        }
    }

    void ensure(size_t count, const char* label = "DLPNO LCCSD GPU buffer") {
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

    LccsdGpuBuf(const LccsdGpuBuf&) = delete;
    LccsdGpuBuf& operator=(const LccsdGpuBuf&) = delete;
    LccsdGpuBuf(LccsdGpuBuf&& o) noexcept : ptr_(o.ptr_), cap_(o.cap_) {
        o.ptr_ = nullptr;
        o.cap_ = 0;
    }
    LccsdGpuBuf& operator=(LccsdGpuBuf&& o) noexcept {
        if (this != &o) {
            reset();
            ptr_ = o.ptr_;
            cap_ = o.cap_;
            o.ptr_ = nullptr;
            o.cap_ = 0;
        }
        return *this;
    }

    T* get() const { return ptr_; }
    size_t capacity() const { return cap_; }
};

class LccsdCublasGuard {
    cublasMath_t prev_math_ = CUBLAS_DEFAULT_MATH;
    cublasPointerMode_t prev_ptr_mode_ = CUBLAS_POINTER_MODE_HOST;
    bool restore_math_ = false;
    bool restore_ptr_mode_ = false;

   public:
    LccsdCublasGuard() {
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
    ~LccsdCublasGuard() noexcept {
        if (restore_ptr_mode_) cublasSetPointerMode(cublas_handle, prev_ptr_mode_);
        if (restore_math_) cublasSetMathMode(cublas_handle, prev_math_);
    }
    LccsdCublasGuard(const LccsdCublasGuard&) = delete;
    LccsdCublasGuard& operator=(const LccsdCublasGuard&) = delete;
};

constexpr int kLccsdTileSizes[3] = {16, 24, 32};

inline int lccsd_pick_tile_idx(int M, int N) {
    static constexpr int kWeights[3] = {15, 11, 9};
    int best_idx = 0;
    int64_t best_cost = std::numeric_limits<int64_t>::max();
    for (int idx = 0; idx < 3; ++idx) {
        const int T = kLccsdTileSizes[idx];
        const int64_t pm = static_cast<int64_t>((M + T - 1) / T) * T;
        const int64_t pn = static_cast<int64_t>((N + T - 1) / T) * T;
        const int64_t cost = pm * pn * kWeights[idx];
        if (cost <= best_cost) {
            best_cost = cost;
            best_idx = idx;
        }
    }
    return best_idx;
}

struct LccsdTileWork {
    int item_idx;
    uint16_t tm;
    uint16_t tn;
};

struct LccsdGemmMeta {
    const double* A;
    const double* B;
    double* C;
    int M;
    int N;
    int K;
    int lda;
    int ldb;
    int ldc;
    double alpha;
    double beta;
    const double* alpha_ptr;
    int flags;  // bit 0: transA, bit 1: transB
};

struct LccsdAccumDst {
    double* C;
    int M;
    int N;
    int ldc;
    int edge_start;
    int edge_end;
    double beta;
};

struct LccsdAccumEdge {
    const double* A;
    const double* B;
    int K;
    int lda;
    int ldb;
    double alpha;
    const double* alpha_ptr;
    int flags;  // bit 0: transA, bit 1: transB
};

struct LccsdGemvMeta {
    const double* A;  // row-major [M, K] (or [K, M] if transA)
    const double* x;  // length K
    double* y;        // length M
    int M;
    int K;
    int lda;
    double alpha;
    double beta;
    int transA;
};

struct LccsdGemvAccumDst {
    double* y;
    int M;
    int edge_start;
    int edge_end;
    double beta;
};

struct LccsdGemvAccumEdge {
    const double* A;
    const double* x;
    int K;
    int lda;
    double alpha;
    int transA;
};

// General row-major {16, 24, 32} register-tiled batched small GEMM:
//   C[M, N] = scale * opA(A) * opB(B) + beta * C[M, N], where scale = alpha * (alpha_ptr ? *alpha_ptr : 1).
template <int R, int BK, int MIN_BLOCKS>
__global__ void __launch_bounds__(64, MIN_BLOCKS) lccsd_tiled_gemm_kernel(
    int n_tiles,
    const LccsdGemmMeta* __restrict__ metas,
    const LccsdTileWork* __restrict__ tiles) {
    constexpr int TILE = 8 * R;
    constexpr int S_PAD = (BK == 8) ? 2 : 1;
    constexpr int NLOADS = (TILE * BK) / 64;
    static_assert((TILE * BK) % 64 == 0, "TILE * BK must be divisible by 64");
    static_assert((BK & (BK - 1)) == 0, "BK must be a power of 2");

    const int bid = blockIdx.x;
    if (bid >= n_tiles) return;

    const LccsdTileWork tw = tiles[bid];
    const LccsdGemmMeta d = metas[tw.item_idx];
    const int m0 = static_cast<int>(tw.tm) * TILE;
    const int n0 = static_cast<int>(tw.tn) * TILE;

    const int tid = threadIdx.x;
    const int tx = tid & 7;
    const int ty = tid >> 3;

    __shared__ double sA[BK][TILE + S_PAD];
    __shared__ double sB[BK][TILE + S_PAD];

    double acc[R][R];
#pragma unroll
    for (int ir = 0; ir < R; ++ir) {
#pragma unroll
        for (int jc = 0; jc < R; ++jc) {
            acc[ir][jc] = 0.0;
        }
    }

    const int M = d.M;
    const int N = d.N;
    const int K = d.K;
    const int transA = d.flags & 1;
    const int transB = (d.flags >> 1) & 1;

    for (int k0 = 0; k0 < K; k0 += BK) {
#pragma unroll
        for (int p = 0; p < NLOADS; ++p) {
            const int idx = tid + p * 64;
            const int ii = idx % TILE;
            const int kk = idx / TILE;
            const int gr = m0 + ii;
            const int gk = k0 + kk;
            double vA = 0.0;
            if (gr < M && gk < K) {
                vA = transA ? d.A[static_cast<size_t>(gk) * d.lda + gr]
                            : d.A[static_cast<size_t>(gr) * d.lda + gk];
            }
            sA[kk][ii] = vA;

            const int tk = idx & (BK - 1);
            const int tj = idx / BK;
            const int gc = n0 + tj;
            const int gk_b = k0 + tk;
            double vB = 0.0;
            if (gk_b < K && gc < N) {
                vB = transB ? d.B[static_cast<size_t>(gc) * d.ldb + gk_b]
                            : d.B[static_cast<size_t>(gk_b) * d.ldb + gc];
            }
            sB[tk][tj] = vB;
        }
        __syncthreads();

        const int klim = (k0 + BK <= K) ? BK : (K - k0);
        if (klim == BK) {
#pragma unroll
            for (int kk = 0; kk < BK; ++kk) {
                double a[R], b[R];
#pragma unroll
                for (int ir = 0; ir < R; ++ir) a[ir] = sA[kk][tx + ir * 8];
#pragma unroll
                for (int jc = 0; jc < R; ++jc) b[jc] = sB[kk][ty + jc * 8];
#pragma unroll
                for (int ir = 0; ir < R; ++ir) {
#pragma unroll
                    for (int jc = 0; jc < R; ++jc) {
                        acc[ir][jc] = fma(a[ir], b[jc], acc[ir][jc]);
                    }
                }
            }
        } else {
            for (int kk = 0; kk < klim; ++kk) {
                double a[R], b[R];
#pragma unroll
                for (int ir = 0; ir < R; ++ir) a[ir] = sA[kk][tx + ir * 8];
#pragma unroll
                for (int jc = 0; jc < R; ++jc) b[jc] = sB[kk][ty + jc * 8];
#pragma unroll
                for (int ir = 0; ir < R; ++ir) {
#pragma unroll
                    for (int jc = 0; jc < R; ++jc) {
                        acc[ir][jc] = fma(a[ir], b[jc], acc[ir][jc]);
                    }
                }
            }
        }
        __syncthreads();
    }

    const double scale = d.alpha * (d.alpha_ptr ? (*d.alpha_ptr) : 1.0);
#pragma unroll
    for (int ir = 0; ir < R; ++ir) {
        const int r = m0 + tx + ir * 8;
        if (r < M) {
#pragma unroll
            for (int jc = 0; jc < R; ++jc) {
                const int c = n0 + ty + jc * 8;
                if (c < N) {
                    double& out = d.C[static_cast<size_t>(r) * d.ldc + c];
                    out = (d.beta == 0.0) ? (scale * acc[ir][jc]) : (scale * acc[ir][jc] + d.beta * out);
                }
            }
        }
    }
}

// Fused multi-edge register-tiled reduction GEMM (zero atomics, deterministic FP64 accumulation):
//   C[dst] = beta * C[dst] + sum_{e in [edge_start, edge_end)} w_e * opA(A_e) * opB(B_e).
template <int R, int BK, int MIN_BLOCKS>
__global__ void __launch_bounds__(64, MIN_BLOCKS) lccsd_tiled_gemm_accum_kernel(
    int n_tiles,
    const LccsdAccumDst* __restrict__ dsts,
    const LccsdAccumEdge* __restrict__ edges,
    const LccsdTileWork* __restrict__ tiles) {
    constexpr int TILE = 8 * R;
    constexpr int S_PAD = (BK == 8) ? 2 : 1;
    constexpr int NLOADS = (TILE * BK) / 64;
    static_assert((TILE * BK) % 64 == 0, "TILE * BK must be divisible by 64");
    static_assert((BK & (BK - 1)) == 0, "BK must be a power of 2");

    const int bid = blockIdx.x;
    if (bid >= n_tiles) return;

    const LccsdTileWork tw = tiles[bid];
    const LccsdAccumDst dst = dsts[tw.item_idx];
    const int m0 = static_cast<int>(tw.tm) * TILE;
    const int n0 = static_cast<int>(tw.tn) * TILE;

    const int tid = threadIdx.x;
    const int tx = tid & 7;
    const int ty = tid >> 3;

    __shared__ double sA[BK][TILE + S_PAD];
    __shared__ double sB[BK][TILE + S_PAD];

    double acc[R][R];
#pragma unroll
    for (int ir = 0; ir < R; ++ir) {
#pragma unroll
        for (int jc = 0; jc < R; ++jc) {
            acc[ir][jc] = 0.0;
        }
    }

    const int M = dst.M;
    const int N = dst.N;

    for (int e = dst.edge_start; e < dst.edge_end; ++e) {
        const LccsdAccumEdge ed = edges[e];
        const double w = ed.alpha * (ed.alpha_ptr ? (*ed.alpha_ptr) : 1.0);
        if (w == 0.0 || ed.K == 0) continue;

        const int K = ed.K;
        const int transA = ed.flags & 1;
        const int transB = (ed.flags >> 1) & 1;

        for (int k0 = 0; k0 < K; k0 += BK) {
#pragma unroll
            for (int p = 0; p < NLOADS; ++p) {
                const int idx = tid + p * 64;
                const int ii = idx % TILE;
                const int kk = idx / TILE;
                const int gr = m0 + ii;
                const int gk = k0 + kk;
                double vA = 0.0;
                if (gr < M && gk < K) {
                    vA = w * (transA ? ed.A[static_cast<size_t>(gk) * ed.lda + gr]
                                     : ed.A[static_cast<size_t>(gr) * ed.lda + gk]);
                }
                sA[kk][ii] = vA;

                const int tk = idx & (BK - 1);
                const int tj = idx / BK;
                const int gc = n0 + tj;
                const int gk_b = k0 + tk;
                double vB = 0.0;
                if (gk_b < K && gc < N) {
                    vB = transB ? ed.B[static_cast<size_t>(gc) * ed.ldb + gk_b]
                                : ed.B[static_cast<size_t>(gk_b) * ed.ldb + gc];
                }
                sB[tk][tj] = vB;
            }
            __syncthreads();

            const int klim = (k0 + BK <= K) ? BK : (K - k0);
            if (klim == BK) {
#pragma unroll
                for (int kk = 0; kk < BK; ++kk) {
                    double a[R], b[R];
#pragma unroll
                    for (int ir = 0; ir < R; ++ir) a[ir] = sA[kk][tx + ir * 8];
#pragma unroll
                    for (int jc = 0; jc < R; ++jc) b[jc] = sB[kk][ty + jc * 8];
#pragma unroll
                    for (int ir = 0; ir < R; ++ir) {
#pragma unroll
                        for (int jc = 0; jc < R; ++jc) {
                            acc[ir][jc] = fma(a[ir], b[jc], acc[ir][jc]);
                        }
                    }
                }
            } else {
                for (int kk = 0; kk < klim; ++kk) {
                    double a[R], b[R];
#pragma unroll
                    for (int ir = 0; ir < R; ++ir) a[ir] = sA[kk][tx + ir * 8];
#pragma unroll
                    for (int jc = 0; jc < R; ++jc) b[jc] = sB[kk][ty + jc * 8];
#pragma unroll
                    for (int ir = 0; ir < R; ++ir) {
#pragma unroll
                        for (int jc = 0; jc < R; ++jc) {
                            acc[ir][jc] = fma(a[ir], b[jc], acc[ir][jc]);
                        }
                    }
                }
            }
            __syncthreads();
        }
    }

#pragma unroll
    for (int ir = 0; ir < R; ++ir) {
        const int r = m0 + tx + ir * 8;
        if (r < M) {
#pragma unroll
            for (int jc = 0; jc < R; ++jc) {
                const int c = n0 + ty + jc * 8;
                if (c < N) {
                    double& out = dst.C[static_cast<size_t>(r) * dst.ldc + c];
                    out = (dst.beta == 0.0) ? acc[ir][jc] : (acc[ir][jc] + dst.beta * out);
                }
            }
        }
    }
}

// Batched small GEMV: y[M] = alpha * opA(A) * x[K] + beta * y[M]. Grid: n_tasks, Block: 64.
__global__ void lccsd_batched_gemv_kernel(
    int n_tasks,
    const LccsdGemvMeta* __restrict__ metas) {
    const int ti = blockIdx.x;
    if (ti >= n_tasks) return;
    const LccsdGemvMeta d = metas[ti];
    for (int r = threadIdx.x; r < d.M; r += blockDim.x) {
        double sum = 0.0;
        if (d.transA) {
            for (int k = 0; k < d.K; ++k) {
                sum = fma(d.A[static_cast<size_t>(k) * d.lda + r], d.x[k], sum);
            }
        } else {
            const double* arow = d.A + static_cast<size_t>(r) * d.lda;
            for (int k = 0; k < d.K; ++k) {
                sum = fma(arow[k], d.x[k], sum);
            }
        }
        d.y[r] = (d.beta == 0.0) ? (d.alpha * sum) : (d.alpha * sum + d.beta * d.y[r]);
    }
}

// Batched multi-edge accumulating GEMV: y[dst] = beta * y[dst] + sum_e alpha_e * opA(A_e) * x_e.
__global__ void lccsd_batched_gemv_accum_kernel(
    int n_dsts,
    const LccsdGemvAccumDst* __restrict__ dsts,
    const LccsdGemvAccumEdge* __restrict__ edges) {
    const int di = blockIdx.x;
    if (di >= n_dsts) return;
    const LccsdGemvAccumDst dst = dsts[di];
    for (int r = threadIdx.x; r < dst.M; r += blockDim.x) {
        double acc = 0.0;
        for (int e = dst.edge_start; e < dst.edge_end; ++e) {
            const LccsdGemvAccumEdge ed = edges[e];
            double s = 0.0;
            if (ed.transA) {
                for (int k = 0; k < ed.K; ++k) {
                    s = fma(ed.A[static_cast<size_t>(k) * ed.lda + r], ed.x[k], s);
                }
            } else {
                const double* arow = ed.A + static_cast<size_t>(r) * ed.lda;
                for (int k = 0; k < ed.K; ++k) {
                    s = fma(arow[k], ed.x[k], s);
                }
            }
            acc = fma(ed.alpha, s, acc);
        }
        dst.y[r] = (dst.beta == 0.0) ? acc : (acc + dst.beta * dst.y[r]);
    }
}

// Split-K batched multi-edge accumulating GEMV (for small n_dsts like R1 with naocc=30..80):
//   Stage 1: partial[sp, di, r] = sum_{e in slice(sp)} alpha_e * opA(A_e) * x_e
//   Stage 2: y[di, r] = beta * y[di, r] + sum_{sp=0..n_splits-1} partial[sp, di, r]
__global__ void lccsd_batched_gemv_accum_split_kernel(
    int n_dsts,
    int n_splits,
    size_t tot_m,
    const LccsdGemvAccumDst* __restrict__ dsts,
    const LccsdGemvAccumEdge* __restrict__ edges,
    const size_t* __restrict__ dst_m_off,
    double* __restrict__ d_partial) {
    const int bid = blockIdx.x;
    const int di = bid / n_splits;
    const int sp = bid - di * n_splits;
    if (di >= n_dsts) return;
    const LccsdGemvAccumDst dst = dsts[di];
    const int n_e = dst.edge_end - dst.edge_start;
    const int e_per = (n_e + n_splits - 1) / n_splits;
    const int e0 = dst.edge_start + sp * e_per;
    const int e1 = (e0 + e_per < dst.edge_end) ? (e0 + e_per) : dst.edge_end;
    double* out = d_partial + static_cast<size_t>(sp) * tot_m + dst_m_off[di];
    for (int r = threadIdx.x; r < dst.M; r += blockDim.x) {
        double acc = 0.0;
        for (int e = e0; e < e1; ++e) {
            const LccsdGemvAccumEdge ed = edges[e];
            double s = 0.0;
            if (ed.transA) {
                for (int k = 0; k < ed.K; ++k) {
                    s = fma(ed.A[static_cast<size_t>(k) * ed.lda + r], ed.x[k], s);
                }
            } else {
                const double* arow = ed.A + static_cast<size_t>(r) * ed.lda;
                for (int k = 0; k < ed.K; ++k) {
                    s = fma(arow[k], ed.x[k], s);
                }
            }
            acc = fma(ed.alpha, s, acc);
        }
        out[r] = acc;
    }
}

__global__ void lccsd_batched_gemv_accum_reduce_kernel(
    int n_dsts,
    int n_splits,
    size_t tot_m,
    const LccsdGemvAccumDst* __restrict__ dsts,
    const size_t* __restrict__ dst_m_off,
    const double* __restrict__ d_partial) {
    const int di = blockIdx.x;
    if (di >= n_dsts) return;
    const LccsdGemvAccumDst dst = dsts[di];
    const size_t off = dst_m_off[di];
    for (int r = threadIdx.x; r < dst.M; r += blockDim.x) {
        double acc = 0.0;
        for (int sp = 0; sp < n_splits; ++sp) {
            acc += d_partial[static_cast<size_t>(sp) * tot_m + off + r];
        }
        dst.y[r] = (dst.beta == 0.0) ? acc : (acc + dst.beta * dst.y[r]);
    }
}

// ---- Reusable GPU plan wrappers (built once, launched every iteration!) ----

struct LccsdTiledGemmPlan {
    LccsdGpuBuf<LccsdGemmMeta> d_metas;
    LccsdGpuBuf<LccsdTileWork> d_tiles[3];
    int n_tiles[3] = {0, 0, 0};

    void build(const std::vector<LccsdGemmMeta>& metas) {
        for (int b = 0; b < 3; ++b) n_tiles[b] = 0;
        if (metas.empty()) return;
        std::vector<LccsdTileWork> h_tiles[3];
        for (int i = 0; i < static_cast<int>(metas.size()); ++i) {
            const auto& m = metas[i];
            if (m.M <= 0 || m.N <= 0) continue;
            const int bi = lccsd_pick_tile_idx(m.M, m.N);
            const int T = kLccsdTileSizes[bi];
            const int ntm = (m.M + T - 1) / T;
            const int ntn = (m.N + T - 1) / T;
            for (int tm = 0; tm < ntm; ++tm) {
                for (int tn = 0; tn < ntn; ++tn) {
                    h_tiles[bi].push_back({i, static_cast<uint16_t>(tm), static_cast<uint16_t>(tn)});
                }
            }
        }
        d_metas.ensure(metas.size(), "LCCSD gemm metas");
        CHECK_CUDA(cudaMemcpyAsync(d_metas.get(), metas.data(), metas.size() * sizeof(LccsdGemmMeta),
                                   cudaMemcpyHostToDevice, stream_handle));
        for (int b = 0; b < 3; ++b) {
            n_tiles[b] = static_cast<int>(h_tiles[b].size());
            if (n_tiles[b] > 0) {
                d_tiles[b].ensure(n_tiles[b], "LCCSD gemm tiles");
                CHECK_CUDA(cudaMemcpyAsync(d_tiles[b].get(), h_tiles[b].data(),
                                           n_tiles[b] * sizeof(LccsdTileWork), cudaMemcpyHostToDevice, stream_handle));
            }
        }
        CHECK_CUDA(cudaStreamSynchronize(stream_handle));
    }

    void launch() const {
        if (n_tiles[0] > 0) {
            lccsd_tiled_gemm_kernel<2, 16, 12><<<static_cast<unsigned int>(n_tiles[0]), 64, 0, stream_handle>>>(
                n_tiles[0], d_metas.get(), d_tiles[0].get());
            CHECK_CUDA(cudaGetLastError());
        }
        if (n_tiles[1] > 0) {
            lccsd_tiled_gemm_kernel<3, 16, 8><<<static_cast<unsigned int>(n_tiles[1]), 64, 0, stream_handle>>>(
                n_tiles[1], d_metas.get(), d_tiles[1].get());
            CHECK_CUDA(cudaGetLastError());
        }
        if (n_tiles[2] > 0) {
            lccsd_tiled_gemm_kernel<4, 8, 8><<<static_cast<unsigned int>(n_tiles[2]), 64, 0, stream_handle>>>(
                n_tiles[2], d_metas.get(), d_tiles[2].get());
            CHECK_CUDA(cudaGetLastError());
        }
    }
};

struct LccsdTiledAccumPlan {
    LccsdGpuBuf<LccsdAccumDst> d_dsts;
    LccsdGpuBuf<LccsdAccumEdge> d_edges;
    LccsdGpuBuf<LccsdTileWork> d_tiles[3];
    int n_tiles[3] = {0, 0, 0};

    void build(const std::vector<LccsdAccumDst>& dsts, const std::vector<LccsdAccumEdge>& edges) {
        for (int b = 0; b < 3; ++b) n_tiles[b] = 0;
        if (dsts.empty()) return;
        std::vector<LccsdTileWork> h_tiles[3];
        for (int i = 0; i < static_cast<int>(dsts.size()); ++i) {
            const auto& d = dsts[i];
            if (d.M <= 0 || d.N <= 0) continue;
            if (d.edge_start == d.edge_end && d.beta != 0.0) continue;
            const int bi = lccsd_pick_tile_idx(d.M, d.N);
            const int T = kLccsdTileSizes[bi];
            const int ntm = (d.M + T - 1) / T;
            const int ntn = (d.N + T - 1) / T;
            for (int tm = 0; tm < ntm; ++tm) {
                for (int tn = 0; tn < ntn; ++tn) {
                    h_tiles[bi].push_back({i, static_cast<uint16_t>(tm), static_cast<uint16_t>(tn)});
                }
            }
        }
        d_dsts.ensure(dsts.size(), "LCCSD accum dsts");
        CHECK_CUDA(cudaMemcpyAsync(d_dsts.get(), dsts.data(), dsts.size() * sizeof(LccsdAccumDst),
                                   cudaMemcpyHostToDevice, stream_handle));
        if (!edges.empty()) {
            d_edges.ensure(edges.size(), "LCCSD accum edges");
            CHECK_CUDA(cudaMemcpyAsync(d_edges.get(), edges.data(), edges.size() * sizeof(LccsdAccumEdge),
                                       cudaMemcpyHostToDevice, stream_handle));
        }
        for (int b = 0; b < 3; ++b) {
            n_tiles[b] = static_cast<int>(h_tiles[b].size());
            if (n_tiles[b] > 0) {
                d_tiles[b].ensure(n_tiles[b], "LCCSD accum tiles");
                CHECK_CUDA(cudaMemcpyAsync(d_tiles[b].get(), h_tiles[b].data(),
                                           n_tiles[b] * sizeof(LccsdTileWork), cudaMemcpyHostToDevice, stream_handle));
            }
        }
        CHECK_CUDA(cudaStreamSynchronize(stream_handle));
    }

    void launch() const {
        if (n_tiles[0] > 0) {
            lccsd_tiled_gemm_accum_kernel<2, 16, 12><<<static_cast<unsigned int>(n_tiles[0]), 64, 0, stream_handle>>>(
                n_tiles[0], d_dsts.get(), d_edges.get(), d_tiles[0].get());
            CHECK_CUDA(cudaGetLastError());
        }
        if (n_tiles[1] > 0) {
            lccsd_tiled_gemm_accum_kernel<3, 16, 8><<<static_cast<unsigned int>(n_tiles[1]), 64, 0, stream_handle>>>(
                n_tiles[1], d_dsts.get(), d_edges.get(), d_tiles[1].get());
            CHECK_CUDA(cudaGetLastError());
        }
        if (n_tiles[2] > 0) {
            lccsd_tiled_gemm_accum_kernel<4, 8, 8><<<static_cast<unsigned int>(n_tiles[2]), 64, 0, stream_handle>>>(
                n_tiles[2], d_dsts.get(), d_edges.get(), d_tiles[2].get());
            CHECK_CUDA(cudaGetLastError());
        }
    }
};

struct LccsdGemvPlan {
    LccsdGpuBuf<LccsdGemvMeta> d_metas;
    int n_tasks = 0;

    void build(const std::vector<LccsdGemvMeta>& metas) {
        n_tasks = static_cast<int>(metas.size());
        if (n_tasks == 0) return;
        d_metas.ensure(n_tasks, "LCCSD gemv metas");
        CHECK_CUDA(cudaMemcpyAsync(d_metas.get(), metas.data(), metas.size() * sizeof(LccsdGemvMeta),
                                   cudaMemcpyHostToDevice, stream_handle));
        CHECK_CUDA(cudaStreamSynchronize(stream_handle));
    }

    void launch() const {
        if (n_tasks == 0) return;
        lccsd_batched_gemv_kernel<<<static_cast<unsigned int>(n_tasks), 64, 0, stream_handle>>>(
            n_tasks, d_metas.get());
        CHECK_CUDA(cudaGetLastError());
    }
};

struct LccsdGemvAccumPlan {
    LccsdGpuBuf<LccsdGemvAccumDst> d_dsts;
    LccsdGpuBuf<LccsdGemvAccumEdge> d_edges;
    LccsdGpuBuf<size_t> d_dst_m_off;
    LccsdGpuBuf<double> d_partial;
    int n_dsts = 0;
    int n_splits = 1;
    size_t tot_m = 0;

    void build(const std::vector<LccsdGemvAccumDst>& dsts, const std::vector<LccsdGemvAccumEdge>& edges) {
        n_dsts = static_cast<int>(dsts.size());
        n_splits = 1;
        tot_m = 0;
        if (n_dsts == 0) return;
        d_dsts.ensure(n_dsts, "LCCSD gemv accum dsts");
        CHECK_CUDA(cudaMemcpyAsync(d_dsts.get(), dsts.data(), dsts.size() * sizeof(LccsdGemvAccumDst),
                                   cudaMemcpyHostToDevice, stream_handle));
        if (!edges.empty()) {
            d_edges.ensure(edges.size(), "LCCSD gemv accum edges");
            CHECK_CUDA(cudaMemcpyAsync(d_edges.get(), edges.data(), edges.size() * sizeof(LccsdGemvAccumEdge),
                                       cudaMemcpyHostToDevice, stream_handle));
        }
        int max_edges = 0;
        std::vector<size_t> h_off(n_dsts, 0);
        for (int i = 0; i < n_dsts; ++i) {
            max_edges = std::max(max_edges, dsts[i].edge_end - dsts[i].edge_start);
            h_off[i] = tot_m;
            tot_m += static_cast<size_t>(std::max(0, dsts[i].M));
        }
        if (n_dsts < 256 && max_edges >= 64 && tot_m > 0) {
            n_splits = std::min(16, std::max(1, 512 / n_dsts));
            n_splits = std::min(n_splits, std::max(1, max_edges / 16));
        }
        if (n_splits > 1) {
            d_dst_m_off.ensure(n_dsts, "LCCSD gemv accum m_off");
            d_partial.ensure(static_cast<size_t>(n_splits) * tot_m, "LCCSD gemv accum partial");
            CHECK_CUDA(cudaMemcpyAsync(d_dst_m_off.get(), h_off.data(), h_off.size() * sizeof(size_t),
                                       cudaMemcpyHostToDevice, stream_handle));
        }
        CHECK_CUDA(cudaStreamSynchronize(stream_handle));
    }

    void launch() const {
        if (n_dsts == 0) return;
        if (n_splits > 1) {
            lccsd_batched_gemv_accum_split_kernel<<<static_cast<unsigned int>(n_dsts * n_splits), 64, 0, stream_handle>>>(
                n_dsts, n_splits, tot_m, d_dsts.get(), d_edges.get(), d_dst_m_off.get(), d_partial.get());
            CHECK_CUDA(cudaGetLastError());
            lccsd_batched_gemv_accum_reduce_kernel<<<static_cast<unsigned int>(n_dsts), 64, 0, stream_handle>>>(
                n_dsts, n_splits, tot_m, d_dsts.get(), d_dst_m_off.get(), d_partial.get());
            CHECK_CUDA(cudaGetLastError());
        } else {
            lccsd_batched_gemv_accum_kernel<<<static_cast<unsigned int>(n_dsts), 64, 0, stream_handle>>>(
                n_dsts, d_dsts.get(), d_edges.get());
            CHECK_CUDA(cudaGetLastError());
        }
    }
};

// ---- Phase 5A Tensor-Core B_ij + F_bc'' Engine helpers ----
// Packs M_u = [T2[p_lo]; E_sum[u]] (shape [2*n, n] row-major) where
// E_sum[u] = -(E_kl[p_lo] + (p_lo != p_hi ? E_kl[p_hi] : 0)).
struct LccsdBfMklPackDesc {
    const double* T2_lo;
    const double* E_lo;
    const double* E_hi;  // nullptr if p_lo == p_hi
    double* M_dst;
    int n;
};

__global__ void lccsd_pack_bf_mkl_kernel(
    int n_upairs,
    const LccsdBfMklPackDesc* __restrict__ descs) {
    const int u = blockIdx.x;
    if (u >= n_upairs) return;
    const LccsdBfMklPackDesc d = descs[u];
    const int n2 = d.n * d.n;
    for (int t = threadIdx.x; t < n2; t += blockDim.x) {
        d.M_dst[t] = d.T2_lo[t];
        d.M_dst[n2 + t] = (d.E_hi != nullptr) ? -(d.E_lo[t] + d.E_hi[t]) : -d.E_lo[t];
    }
}

struct LccsdBfEdge {
    const double* s_ptr;
    const double* beta1_ptr;
    const double* beta2_ptr;  // nullptr if k_ij == l_ij
    double* s_u_base;         // S_by_u slab [n_kl, N_u]
    double* w_u_base;         // W_by_u slab [2*n_kl, N_u]
    double* s_s_base;         // S_by_s slab [K_s, np]
    double* w3_s_base;        // W3_by_s slab [K_s, 3*np]
    int n_kl;
    int np;
    int s_ld;
    int s_trans;
    int N_u;
    int col_off;
    int row_off;
};

__global__ void lccsd_bf_gather_su_kernel(
    int n_edges,
    const LccsdBfEdge* __restrict__ edges) {
    const int ei = blockIdx.x;
    if (ei >= n_edges) return;
    const LccsdBfEdge e = edges[ei];
    const int total = e.n_kl * e.np;
    for (int t = threadIdx.x; t < total; t += blockDim.x) {
        const int r = t / e.np;
        const int c = t - r * e.np;
        const double v = e.s_trans ? e.s_ptr[static_cast<size_t>(c) * e.s_ld + r]
                                   : e.s_ptr[static_cast<size_t>(r) * e.s_ld + c];
        e.s_u_base[static_cast<size_t>(r) * e.N_u + static_cast<size_t>(e.col_off + c)] = v;
    }
}

struct LccsdBfScatterSDesc {
    const double* x_src;  // X_pno[s] [npao_s, np_s] row-major
    const int* pao_idx;   // lmopair_to_paos[s] [npao_s]
    int npao_s;
    int np_s;
    int s_col_off;        // column offset in [nbf, S_cols]
};

__global__ void lccsd_bf_scatter_x_rowmajor_kernel(
    int n_active_s,
    int S_cols,
    const LccsdBfScatterSDesc* __restrict__ descs,
    double* __restrict__ d_X_chunk) {
    const int ls = blockIdx.x;
    if (ls >= n_active_s) return;
    const LccsdBfScatterSDesc d = descs[ls];
    const int total = d.npao_s * d.np_s;
    for (int t = threadIdx.x; t < total; t += blockDim.x) {
        const int a = t / d.np_s;
        const int c = t - a * d.np_s;
        const int g_pao = d.pao_idx[a];
        d_X_chunk[static_cast<size_t>(g_pao) * S_cols + static_cast<size_t>(d.s_col_off + c)] = d.x_src[t];
    }
}

struct LccsdBfGatherWgDesc {
    const int* pao_idx_u;  // lmopair_to_paos[u_kl] [npao_u]
    double* wg_u_base;     // W_gathered_u [npao_u, N_u] row-major
    int npao_u;
    int np_s;
    int s_col_off;         // column offset in W_chunk [nbf, S_cols]
    int N_u;
    int u_col_off;         // column offset in W_gathered_u [npao_u, N_u]
};

__global__ void lccsd_bf_gather_wg_kernel(
    int n_edges,
    int S_cols,
    const double* __restrict__ d_W_chunk,
    const LccsdBfGatherWgDesc* __restrict__ descs) {
    const int ei = blockIdx.x;
    if (ei >= n_edges) return;
    const LccsdBfGatherWgDesc d = descs[ei];
    const int total = d.npao_u * d.np_s;
    for (int t = threadIdx.x; t < total; t += blockDim.x) {
        const int a = t / d.np_s;
        const int c = t - a * d.np_s;
        const int g_pao = d.pao_idx_u[a];
        const double v = d_W_chunk[static_cast<size_t>(g_pao) * S_cols + static_cast<size_t>(d.s_col_off + c)];
        d.wg_u_base[static_cast<size_t>(a) * d.N_u + static_cast<size_t>(d.u_col_off + c)] = v;
    }
}

__global__ void lccsd_bf_repack_s_w3_kernel(
    int n_edges,
    const LccsdBfEdge* __restrict__ edges) {
    const int ei = blockIdx.x;
    if (ei >= n_edges) return;
    const LccsdBfEdge e = edges[ei];
    const double b1 = *e.beta1_ptr;
    const double b2 = (e.beta2_ptr != nullptr) ? (*e.beta2_ptr) : 0.0;
    const int total = e.n_kl * e.np;
    const size_t n3 = static_cast<size_t>(3 * e.np);
    for (int t = threadIdx.x; t < total; t += blockDim.x) {
        const int r = t / e.np;
        const int c = t - r * e.np;
        const double vS = e.s_trans ? e.s_ptr[static_cast<size_t>(c) * e.s_ld + r]
                                    : e.s_ptr[static_cast<size_t>(r) * e.s_ld + c];
        const size_t row_s = static_cast<size_t>(e.row_off + r);
        e.s_s_base[row_s * e.np + c] = vS;
        const size_t wu_col = static_cast<size_t>(e.col_off + c);
        const double wB = e.w_u_base[static_cast<size_t>(r) * e.N_u + wu_col];
        const double wF = e.w_u_base[static_cast<size_t>(e.n_kl + r) * e.N_u + wu_col];
        double* w3_row = e.w3_s_base + row_s * n3;
        w3_row[c] = b1 * wB;
        w3_row[e.np + c] = b2 * wB;
        w3_row[2 * e.np + c] = wF;
    }
}

struct LccsdBfUnpackDesc {
    const double* C3;  // [np, 3*np] row-major holding [B1, B2, F_delta]
    double* B_dst;
    double* Fbc_dst;
    int np;
};

__global__ void lccsd_bf_unpack_kernel(
    int n_items,
    const LccsdBfUnpackDesc* __restrict__ descs) {
    const int idx = blockIdx.x;
    if (idx >= n_items) return;
    const LccsdBfUnpackDesc d = descs[idx];
    const int n = d.np;
    const int n2 = n * n;
    const size_t n3 = static_cast<size_t>(3 * n);
    for (int t = threadIdx.x; t < n2; t += blockDim.x) {
        const int a = t / n;
        const int b = t - a * n;
        d.B_dst[t] = d.C3[static_cast<size_t>(a) * n3 + b] + d.C3[static_cast<size_t>(b) * n3 + n + a];
        d.Fbc_dst[t] += d.C3[static_cast<size_t>(a) * n3 + 2 * n + b];
    }
}

inline bool lccsd_cuda_graph_enabled() noexcept {
    static const bool enabled = []() {
        const char* env = std::getenv("PSI4_DLPNO_NO_CUDA_GRAPH");
        return !(env && env[0] == '1');
    }();
    return enabled;
}

struct LccsdGraphCache {
    cudaGraphExec_t exec = nullptr;
    bool warmed = false;
    bool disabled = false;

    void reset() noexcept {
        if (exec) {
            cudaGraphExecDestroy(exec);
            exec = nullptr;
        }
        warmed = false;
        disabled = false;
    }

    template <typename Fn>
    void run(cudaStream_t stream, bool allow_graph, Fn&& body) {
        if (!allow_graph || disabled || !lccsd_cuda_graph_enabled()) {
            body();
            return;
        }
        if (!warmed) {
            body();
            warmed = true;
            return;
        }
        if (exec != nullptr) {
            CHECK_CUDA(cudaGraphLaunch(exec, stream));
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

    ~LccsdGraphCache() noexcept { reset(); }
    LccsdGraphCache() = default;
    LccsdGraphCache(const LccsdGraphCache&) = delete;
    LccsdGraphCache& operator=(const LccsdGraphCache&) = delete;
};

struct LccsdBfStreams {
    static constexpr int kN = 8;
    cudaStream_t streams[kN] = {};
    cublasHandle_t handles[kN] = {};
    LccsdGpuBuf<uint8_t> ws[kN];
    cublasHandle_t main_handle = nullptr;
    LccsdGpuBuf<uint8_t> main_ws;
    cudaEvent_t ev_fork = nullptr;
    cudaEvent_t ev_join[kN] = {};
    size_t ws_bytes_each = 0;

    void init(size_t ws_per_stream, cudaStream_t main_stream) {
        ws_bytes_each = ws_per_stream;
        CHECK_CUDA(cudaEventCreateWithFlags(&ev_fork, cudaEventDisableTiming));
        CHECK_CUBLAS(cublasCreate(&main_handle));
        CHECK_CUBLAS(cublasSetStream(main_handle, main_stream));
        CHECK_CUBLAS(cublasSetMathMode(main_handle, CUBLAS_DEFAULT_MATH));
        CHECK_CUBLAS(cublasSetPointerMode(main_handle, CUBLAS_POINTER_MODE_HOST));
        if (ws_per_stream > 0) {
            main_ws.ensure(ws_per_stream, "LCCSD BF main cublas ws");
            CHECK_CUBLAS(cublasSetWorkspace(main_handle, main_ws.get(), ws_per_stream));
        }
        for (int k = 0; k < kN; ++k) {
            CHECK_CUDA(cudaStreamCreateWithFlags(&streams[k], cudaStreamNonBlocking));
            CHECK_CUBLAS(cublasCreate(&handles[k]));
            CHECK_CUBLAS(cublasSetStream(handles[k], streams[k]));
            CHECK_CUBLAS(cublasSetMathMode(handles[k], CUBLAS_DEFAULT_MATH));
            CHECK_CUBLAS(cublasSetPointerMode(handles[k], CUBLAS_POINTER_MODE_HOST));
            if (ws_per_stream > 0) {
                ws[k].ensure(ws_per_stream, "LCCSD BF cublas ws");
                CHECK_CUBLAS(cublasSetWorkspace(handles[k], ws[k].get(), ws_per_stream));
            }
            CHECK_CUDA(cudaEventCreateWithFlags(&ev_join[k], cudaEventDisableTiming));
        }
    }

    void fork_from(cudaStream_t main_stream) const {
        CHECK_CUDA(cudaEventRecord(ev_fork, main_stream));
        for (int k = 0; k < kN; ++k) {
            CHECK_CUDA(cudaStreamWaitEvent(streams[k], ev_fork, 0));
        }
    }

    void join_to(cudaStream_t main_stream) const {
        for (int k = 0; k < kN; ++k) {
            CHECK_CUDA(cudaEventRecord(ev_join[k], streams[k]));
            CHECK_CUDA(cudaStreamWaitEvent(main_stream, ev_join[k], 0));
        }
    }

    ~LccsdBfStreams() noexcept {
        for (int k = 0; k < kN; ++k) {
            if (handles[k]) cublasDestroy(handles[k]);
            if (ev_join[k]) cudaEventDestroy(ev_join[k]);
            if (streams[k]) cudaStreamDestroy(streams[k]);
            ws[k].reset();
        }
        if (main_handle) cublasDestroy(main_handle);
        main_ws.reset();
        if (ev_fork) cudaEventDestroy(ev_fork);
    }

    LccsdBfStreams() = default;
    LccsdBfStreams(const LccsdBfStreams&) = delete;
    LccsdBfStreams& operator=(const LccsdBfStreams&) = delete;
};

struct LccsdEventTimer {
    static constexpr int kMarks = 9;
    cudaEvent_t ev[kMarks] = {};

    LccsdEventTimer() {
        for (int i = 0; i < kMarks; ++i) {
            CHECK_CUDA(cudaEventCreate(&ev[i]));
        }
    }
    ~LccsdEventTimer() noexcept {
        for (int i = 0; i < kMarks; ++i) {
            if (ev[i]) cudaEventDestroy(ev[i]);
        }
    }
    void mark(int idx, cudaStream_t s) const {
        CHECK_CUDA(cudaEventRecord(ev[idx], s));
    }
    double secs(int a, int b) const {
        float ms = 0.0f;
        CHECK_CUDA(cudaEventElapsedTime(&ms, ev[a], ev[b]));
        return static_cast<double>(ms) * 1.0e-3;
    }
    LccsdEventTimer(const LccsdEventTimer&) = delete;
    LccsdEventTimer& operator=(const LccsdEventTimer&) = delete;
};

// ---- Small specialized LCCSD elementwise / reduction kernels ----

struct LccsdFijBarDesc {
    int f_idx;  // i * naocc + j
    int n_el;
    size_t tn_off;
    size_t j_off;
    size_t kji_off;
};

__global__ void lccsd_fij_bar_kernel(
    int n_pairs,
    const LccsdFijBarDesc* __restrict__ descs,
    const double* __restrict__ d_T_n,
    const double* __restrict__ d_J_ijmb,
    const double* __restrict__ d_K_mibj,
    double* __restrict__ d_Fij_bar) {
    const int p = blockIdx.x;
    if (p >= n_pairs) return;
    const LccsdFijBarDesc d = descs[p];
    const double* tn = d_T_n + d.tn_off;
    const double* jm = d_J_ijmb + d.j_off;
    const double* km = d_K_mibj + d.kji_off;

    double sum = 0.0;
    for (int t = threadIdx.x; t < d.n_el; t += blockDim.x) {
        sum = fma(tn[t], 2.0 * jm[t] - km[t], sum);
    }
    __shared__ double s_red[128];
    s_red[threadIdx.x] = sum;
    __syncthreads();
    for (int s = 64; s > 0; s >>= 1) {
        if (threadIdx.x < s) s_red[threadIdx.x] += s_red[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        d_Fij_bar[d.f_idx] += s_red[0];
    }
}

struct LccsdFkjDesc {
    int f_idx;  // i * naocc + j
    int npno_jj;
    const double* fkc_row;  // Fkc_bar[jj][i_jj, :]
    const double* t1_j;     // T1[j]
};

__global__ void lccsd_fkj_kernel(
    int n_pairs,
    const LccsdFkjDesc* __restrict__ descs,
    double* __restrict__ d_Fkj) {
    const int p = blockIdx.x;
    if (p >= n_pairs) return;
    const LccsdFkjDesc d = descs[p];
    double sum = 0.0;
    for (int a = threadIdx.x; a < d.npno_jj; a += blockDim.x) {
        sum = fma(d.fkc_row[a], d.t1_j[a], sum);
    }
    __shared__ double s_red[64];
    s_red[threadIdx.x] = sum;
    __syncthreads();
    for (int s = 32; s > 0; s >>= 1) {
        if (threadIdx.x < s) s_red[threadIdx.x] += s_red[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        d_Fkj[d.f_idx] += s_red[0];
    }
}

// Order-independent copy of diagonal Fai_bar slices into i-ordered d_Fai buffer.
struct LccsdCopySpanDesc {
    const double* src;
    double* dst;
    int count;
};

__global__ void lccsd_copy_spans_kernel(
    int n_spans,
    const LccsdCopySpanDesc* __restrict__ descs) {
    const int s = blockIdx.x;
    if (s >= n_spans) return;
    const LccsdCopySpanDesc d = descs[s];
    for (int i = threadIdx.x; i < d.count; i += blockDim.x) {
        d.dst[i] = d.src[i];
    }
}

// Used for BOTH:
//   - Fai[i](a) -= sum_{k_i} T_n[ii](k_i, a) * Fij_bar(k, i)
//   - R1[i](a)  -= sum_{l_ii} T_n[ii](l_ii, a) * delta_Fkj(l, i)
struct LccsdDiagMatVecDesc {
    int i;
    int nlmo_ii;
    int npno_ii;
    int lmo_off;
    size_t tn_ii_off;
    double* dst_vec;  // Fai[i] or R1[i]
};

__global__ void lccsd_diag_tn_f_sub_kernel(
    int n_descs,
    int naocc,
    const LccsdDiagMatVecDesc* __restrict__ descs,
    const int* __restrict__ d_diag_lmos,
    const double* __restrict__ d_T_n,
    const double* __restrict__ d_Fmat) {
    const int bi = blockIdx.x;
    if (bi >= n_descs) return;
    const LccsdDiagMatVecDesc d = descs[bi];
    const double* tn = d_T_n + d.tn_ii_off;
    const int* lmos = d_diag_lmos + d.lmo_off;
    for (int a = threadIdx.x; a < d.npno_ii; a += blockDim.x) {
        double acc = 0.0;
        for (int ki = 0; ki < d.nlmo_ii; ++ki) {
            const int k = lmos[ki];
            acc = fma(tn[static_cast<size_t>(ki) * d.npno_ii + a], d_Fmat[k * naocc + d.i], acc);
        }
        d.dst_vec[a] -= acc;
    }
}

// Compute delta_Fkj(i, j) += sum_{e in [edge_start, edge_end)} dot(K_iajb[li_e], U_e)
// and optionally add delta_Fkj into d_Fkj_dt.
struct LccsdFkjDtDst {
    int f_idx;
    int edge_start;
    int edge_end;
};

struct LccsdFkjDtEdge {
    const double* K_li;
    const double* U_e;
    int n2;
};

__global__ void lccsd_fkj_dt_reduce_kernel(
    int n_dsts,
    const LccsdFkjDtDst* __restrict__ dsts,
    const LccsdFkjDtEdge* __restrict__ edges,
    double* __restrict__ d_delta_Fkj,
    double* __restrict__ d_Fkj_dt) {
    const int di = blockIdx.x;
    if (di >= n_dsts) return;
    const LccsdFkjDtDst dst = dsts[di];
    double sum = 0.0;
    for (int e = dst.edge_start; e < dst.edge_end; ++e) {
        const LccsdFkjDtEdge ed = edges[e];
        for (int t = threadIdx.x; t < ed.n2; t += blockDim.x) {
            sum = fma(ed.K_li[t], ed.U_e[t], sum);
        }
    }
    __shared__ double s_red[128];
    s_red[threadIdx.x] = sum;
    __syncthreads();
    for (int s = 64; s > 0; s >>= 1) {
        if (threadIdx.x < s) s_red[threadIdx.x] += s_red[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        d_delta_Fkj[dst.f_idx] += s_red[0];
        d_Fkj_dt[dst.f_idx] += s_red[0];
    }
}

// Gamma Eq. 83b: gamma[ki](a, c) += sum_b T_n[u_ki](i_ki, b) * K_ivvv[ki](b, a*n + c)
struct LccsdIvvvContractDesc {
    int npno;
    const double* t_row;   // length npno
    const double* k_ivvv;  // [npno, npno * npno]
    double* out_mat;       // [npno, npno]
};

__global__ void lccsd_gamma_83b_kernel(
    int n_pairs,
    const LccsdIvvvContractDesc* __restrict__ descs) {
    const int p = blockIdx.x;
    if (p >= n_pairs) return;
    const LccsdIvvvContractDesc d = descs[p];
    const int n = d.npno;
    const int n2 = n * n;
    for (int ac = threadIdx.x; ac < n2; ac += blockDim.x) {
        double sum = 0.0;
        for (int b = 0; b < n; ++b) {
            sum = fma(d.t_row[b], d.k_ivvv[static_cast<size_t>(b) * n2 + ac], sum);
        }
        d.out_mat[ac] += sum;
    }
}

// Delta Eq. 84b: delta[ik](a, c) += sum_b T_i(b) * [2*K_ivvv[ki](c, a*n + b) - K_ivvv[ki](b, a*n + c)]
__global__ void lccsd_delta_84b_kernel(
    int n_pairs,
    const LccsdIvvvContractDesc* __restrict__ descs) {
    const int p = blockIdx.x;
    if (p >= n_pairs) return;
    const LccsdIvvvContractDesc d = descs[p];
    const int n = d.npno;
    const int n2 = n * n;
    for (int ac = threadIdx.x; ac < n2; ac += blockDim.x) {
        const int a = ac / n;
        const int c = ac - a * n;
        const double* k_c_a = d.k_ivvv + static_cast<size_t>(c) * n2 + static_cast<size_t>(a) * n;
        double sum = 0.0;
        for (int b = 0; b < n; ++b) {
            const double val = 2.0 * k_c_a[b] - d.k_ivvv[static_cast<size_t>(b) * n2 + ac];
            sum = fma(d.t_row[b], val, sum);
        }
        d.out_mat[ac] += sum;
    }
}

// Symmetrize-add strong-unique-pair matrix X[s] [n, n] into R2[ij] (+= X) and R2[ji] (+= X^T if off_diag).
struct LccsdSymAddDesc {
    const double* src;
    double* dst_ij;
    double* dst_ji;  // nullptr if diag
    int npno;
};

__global__ void lccsd_sym_add_strong_kernel(
    int n_strong,
    const LccsdSymAddDesc* __restrict__ descs) {
    const int s = blockIdx.x;
    if (s >= n_strong) return;
    const LccsdSymAddDesc d = descs[s];
    const int n = d.npno;
    const int n2 = n * n;
    for (int t = threadIdx.x; t < n2; t += blockDim.x) {
        const double v = d.src[t];
        d.dst_ij[t] += v;
        if (d.dst_ji != nullptr) {
            const int r = t / n;
            const int c = t - r * n;
            d.dst_ji[c * n + r] += v;
        }
    }
}

// Add 0.5 * C[k] + C[k]^T into Rn2[k] for all strong pairs in chunk.
struct LccsdCAddDesc {
    const double* C_src;
    double* Rn_dst;
    int npno;
};

__global__ void lccsd_add_c_term_kernel(
    int n_items,
    const LccsdCAddDesc* __restrict__ descs) {
    const int idx = blockIdx.x;
    if (idx >= n_items) return;
    const LccsdCAddDesc d = descs[idx];
    const int n = d.npno;
    const int n2 = n * n;
    for (int t = threadIdx.x; t < n2; t += blockDim.x) {
        const int r = t / n;
        const int c = t - r * n;
        d.Rn_dst[t] += 0.5 * d.C_src[t] + d.C_src[c * n + r];
    }
}

// Final R2 symmetrization for strong pairs: R2[ij] += Rn2[ij] + Rn2[ji]^T.
struct LccsdR2FinishDesc {
    double* R2_ij;
    const double* Rn2_ij;
    const double* Rn2_ji;
    int npno;
};

__global__ void lccsd_finish_r2_kernel(
    int n_strong_all,
    const LccsdR2FinishDesc* __restrict__ descs) {
    const int idx = blockIdx.x;
    if (idx >= n_strong_all) return;
    const LccsdR2FinishDesc d = descs[idx];
    const int n = d.npno;
    const int n2 = n * n;
    for (int t = threadIdx.x; t < n2; t += blockDim.x) {
        const int r = t / n;
        const int c = t - r * n;
        d.R2_ij[t] += d.Rn2_ij[t] + d.Rn2_ji[c * n + r];
    }
}

// Per-vector/matrix RMS (matching Psi4 Matrix::rms() = sqrt(sum(x^2) / count)).
struct LccsdRmsDesc {
    const double* ptr;
    int count;
};

__global__ void lccsd_rms_kernel(
    int n_items,
    const LccsdRmsDesc* __restrict__ descs,
    double* __restrict__ d_rms_out) {
    const int idx = blockIdx.x;
    if (idx >= n_items) return;
    const LccsdRmsDesc d = descs[idx];
    double sum = 0.0;
    for (int t = threadIdx.x; t < d.count; t += blockDim.x) {
        const double v = d.ptr[t];
        sum = fma(v, v, sum);
    }
    __shared__ double s_red[128];
    s_red[threadIdx.x] = sum;
    __syncthreads();
    for (int s = 64; s > 0; s >>= 1) {
        if (threadIdx.x < s) s_red[threadIdx.x] += s_red[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        d_rms_out[idx] = (d.count > 0) ? sqrt(s_red[0] / static_cast<double>(d.count)) : 0.0;
    }
}

// Jacobi update for singles (T1) and doubles (T2).
struct LccsdJacobiT1Desc {
    double* T1;
    const double* R1;
    const double* e_pno;
    int npno;
    double f_ii;
};

__global__ void lccsd_jacobi_t1_kernel(
    int naocc,
    const LccsdJacobiT1Desc* __restrict__ descs) {
    const int i = blockIdx.x;
    if (i >= naocc) return;
    const LccsdJacobiT1Desc d = descs[i];
    for (int a = threadIdx.x; a < d.npno; a += blockDim.x) {
        d.T1[a] -= d.R1[a] / (d.e_pno[a] - d.f_ii);
    }
}

struct LccsdJacobiT2Desc {
    double* T2;
    const double* R2;
    const double* e_pno;
    int npno;
    double f_ii_jj;
};

__global__ void lccsd_jacobi_t2_kernel(
    int n_pairs,
    const LccsdJacobiT2Desc* __restrict__ descs) {
    const int p = blockIdx.x;
    if (p >= n_pairs) return;
    const LccsdJacobiT2Desc d = descs[p];
    const int n = d.npno;
    const int n2 = n * n;
    for (int t = threadIdx.x; t < n2; t += blockDim.x) {
        const int a = t / n;
        const int b = t - a * n;
        d.T2[t] -= d.R2[t] / (d.e_pno[a] + d.e_pno[b] - d.f_ii_jj);
    }
}

// Form U2[ij](a, b) = 2*T2[ij](a, b) - T2[ij](b, a).
struct LccsdPairMatDesc {
    const double* T2;
    double* U2;
    int npno;
};

__global__ void lccsd_form_u2_kernel(
    int n_pairs,
    const LccsdPairMatDesc* __restrict__ descs) {
    const int p = blockIdx.x;
    if (p >= n_pairs) return;
    const LccsdPairMatDesc d = descs[p];
    const int n = d.npno;
    const int n2 = n * n;
    for (int t = threadIdx.x; t < n2; t += blockDim.x) {
        const int a = t / n;
        const int b = t - a * n;
        d.U2[t] = 2.0 * d.T2[t] - d.T2[b * n + a];
    }
}

// Compute LCCSD pair correlation energy: e[ij] = sum_{a,b} (T2[ij](a,b) + T_i(a)*T_j(b)) * L_iajb[ij](a,b).
struct LccsdEnergyDesc {
    const double* T2;
    const double* L_iajb;
    const double* T_i;  // row i_ij of T_n[u_ij]
    const double* T_j;  // row j_ij of T_n[u_ij]
    int npno;
};

__global__ void lccsd_energy_kernel(
    int n_pairs,
    const LccsdEnergyDesc* __restrict__ descs,
    double* __restrict__ d_e_pair) {
    const int p = blockIdx.x;
    if (p >= n_pairs) return;
    const LccsdEnergyDesc d = descs[p];
    const int n = d.npno;
    const int n2 = n * n;
    double sum = 0.0;
    for (int t = threadIdx.x; t < n2; t += blockDim.x) {
        const int a = t / n;
        const int b = t - a * n;
        const double tau = d.T2[t] + d.T_i[a] * d.T_j[b];
        sum = fma(tau, d.L_iajb[t], sum);
    }
    __shared__ double s_red[128];
    s_red[threadIdx.x] = sum;
    __syncthreads();
    for (int s = 64; s > 0; s >>= 1) {
        if (threadIdx.x < s) s_red[threadIdx.x] += s_red[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        d_e_pair[p] = s_red[0];
    }
}

// Solve Pulay DIIS coefficients on host matching Psi4 DIISManager.
bool lccsd_solve_pulay_diis(const std::vector<std::vector<double>>& B_mat, int m, std::vector<double>& coeffs) {
    coeffs.assign(m, 0.0);
    if (m <= 0) return false;
    if (m == 1) {
        coeffs[0] = 1.0;
        return true;
    }

    double max_diag = 0.0;
    for (int i = 0; i < m; ++i) {
        max_diag = std::max(max_diag, std::fabs(B_mat[i][i]));
    }
    if (max_diag == 0.0) return false;

    const int n = m + 1;
    std::vector<double> A(static_cast<size_t>(n) * n, 0.0);
    std::vector<double> rhs(n, 0.0);
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < m; ++j) {
            A[static_cast<size_t>(i) * n + j] = B_mat[i][j] / max_diag;
        }
        A[static_cast<size_t>(i) * n + m] = -1.0;
        A[static_cast<size_t>(m) * n + i] = -1.0;
    }
    rhs[m] = -1.0;

    std::vector<int> ipiv(n, 0);
    const int info = C_DGESV(n, 1, A.data(), n, ipiv.data(), rhs.data(), n);
    if (info != 0) return false;
    for (int i = 0; i < m; ++i) {
        if (!std::isfinite(rhs[i])) return false;
        coeffs[i] = rhs[i];
    }
    return true;
}

// Compute out[idx] = 2.0 * a[idx] - b[idx] (safe both out-of-place and in-place when out == a).
__global__ void lccsd_form_2a_minus_b_kernel(
    size_t n,
    const double* a,
    const double* b,
    double* out) {
    for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < n;
         idx += static_cast<size_t>(gridDim.x) * blockDim.x) {
        out[idx] = fma(2.0, a[idx], -b[idx]);
    }
}

}  // namespace

bool solve_lccsd_gpu(DlpnoGpuLccsdArgs& args) {
    using clock = std::chrono::steady_clock;
    auto secs_since = [](clock::time_point t0) {
        return std::chrono::duration<double>(clock::now() - t0).count();
    };

    const int naocc = args.naocc;
    const int n_lmo_pairs = static_cast<int>(args.ij_to_i_j.size());
    if (n_lmo_pairs == 0 || naocc == 0) return false;
    if (!args.state.has_attached_overlaps()) {
        return false;
    }
    const bool semi_direct_bf = args.low_memory_overlap;
    const bool q_resident = args.state.q_resident();
    const bool needs_external_host_q = !q_resident && !args.state.has_packed_host_q();
    if (needs_external_host_q && (!args.host_q.Qma_ij || !args.host_q.Qab_ij || !args.host_q.i_Qk_ij || !args.host_q.i_Qa_ij)) {
        return false;
    }
    if (semi_direct_bf && !args.S_pao) {
        return false;
    }

    cuest_common::ensure_cuest_initialized();
    LccsdCublasGuard cublas_guard;

    // 1. Check GPU memory budget before allocating full-solver state.
    const bool use_dev_ovl = args.state.has_device_overlaps();
    const bool use_dev_ints = args.state.has_device_integrals();
    const int cap_mb = args.options.get_int("DLPNO_GPU_MEMORY_MB");
    size_t free_bytes = 0, total_bytes = 0;
    if (!cuest_common::device_memory(&free_bytes, &total_bytes)) return false;
    const size_t headroom = std::min<size_t>(512ULL << 20, total_bytes / 10);
    const size_t avail_free = (free_bytes > headroom) ? (free_bytes - headroom) : (free_bytes / 2);
    size_t avail_budget = avail_free;
    if (cap_mb > 0) {
        const size_t cap_bytes = static_cast<size_t>(cap_mb) << 20;
        const size_t already_held =
            args.state.q_resident_bytes() + args.state.device_overlaps_bytes() + args.state.device_integrals_bytes();
        if (cap_bytes <= already_held + (64ULL << 20)) return false;
        avail_budget = std::min(avail_free, cap_bytes - already_held);
    }

    auto t_setup0 = clock::now();

    const double* dev_ovl_ptr = nullptr;
    size_t dev_ovl_elems = 0;
    const std::vector<std::pair<int, int>>* ovl_edges_ptr = nullptr;
    const std::vector<SharedMatrix>* ovl_mats_ptr = nullptr;
    const std::vector<size_t>* dev_ovl_off_ptr = nullptr;
    const std::vector<int>* dev_ovl_nrow_ptr = nullptr;
    const std::vector<int>* dev_ovl_ncol_ptr = nullptr;
    const std::vector<int>* pair_to_upair_ptr = nullptr;
    if (use_dev_ovl) {
        args.state.get_device_overlaps(dev_ovl_ptr, dev_ovl_elems, ovl_edges_ptr,
                                       dev_ovl_off_ptr, dev_ovl_nrow_ptr, dev_ovl_ncol_ptr, pair_to_upair_ptr);
    } else {
        args.state.get_attached_overlaps(ovl_edges_ptr, ovl_mats_ptr, pair_to_upair_ptr);
    }
    const auto& ovl_edges = *ovl_edges_ptr;
    const auto& pair_to_upair = *pair_to_upair_ptr;

    std::vector<int> unique_pairs;
    unique_pairs.reserve(n_lmo_pairs);
    for (int ij = 0; ij < n_lmo_pairs; ++ij) {
        if (args.ij_to_i_j[ij].first <= args.ij_to_i_j[ij].second) {
            unique_pairs.push_back(ij);
        }
    }
    const int n_upairs = static_cast<int>(unique_pairs.size());

    // Strong-pair layout from Phase 3A state.
    std::vector<DlpnoGpuStrongPairRef> strong_refs;
    size_t tot_fkc_s = 0, tot_fab_s = 0, tot_fai_s = 0, tot_beta_s = 0, tot_ka_s = 0;
    args.state.get_strong_pair_layout(strong_refs, tot_fkc_s, tot_fab_s, tot_fai_s, tot_beta_s, tot_ka_s);
    const int n_strong_u = static_cast<int>(strong_refs.size());
    std::vector<int> pair_to_strong_u(n_lmo_pairs, -1);
    for (int s = 0; s < n_strong_u; ++s) {
        pair_to_strong_u[strong_refs[s].ij] = s;
    }

    // Build flat element offsets for all static & dynamic GPU arrays.
    std::vector<size_t> ovl_off_local;
    const std::vector<size_t>* ovl_off_active = nullptr;
    size_t tot_ovl = 0;
    std::unordered_map<uint64_t, size_t> ovl_map;
    ovl_map.reserve(ovl_edges.size() * 2);
    if (use_dev_ovl) {
        ovl_off_active = dev_ovl_off_ptr;
        tot_ovl = dev_ovl_elems;
        for (size_t eid = 0; eid < ovl_edges.size(); ++eid) {
            const uint64_t key =
                (static_cast<uint64_t>(ovl_edges[eid].first) << 32) | static_cast<uint64_t>(ovl_edges[eid].second);
            ovl_map.emplace(key, eid);
        }
    } else {
        const auto& ovl_mats = *ovl_mats_ptr;
        ovl_off_local.assign(ovl_edges.size(), 0);
        for (size_t eid = 0; eid < ovl_edges.size(); ++eid) {
            const uint64_t key =
                (static_cast<uint64_t>(ovl_edges[eid].first) << 32) | static_cast<uint64_t>(ovl_edges[eid].second);
            ovl_map.emplace(key, eid);
            ovl_off_local[eid] = tot_ovl;
            tot_ovl += static_cast<size_t>(ovl_mats[eid]->nrow()) * static_cast<size_t>(ovl_mats[eid]->ncol());
        }
        ovl_off_active = &ovl_off_local;
    }
    const auto& ovl_off = *ovl_off_active;

    std::vector<size_t> i_t1_off(naocc, 0);
    size_t tot_t1 = 0;
    for (int i = 0; i < naocc; ++i) {
        i_t1_off[i] = tot_t1;
        tot_t1 += static_cast<size_t>(args.n_pno[args.i_j_to_ij[i][i]]);
    }

    std::vector<size_t> p_vv_off(n_lmo_pairs, 0), p_ov_off(n_lmo_pairs, 0), p_ivvv_off(n_lmo_pairs, 0),
        p_v1_off(n_lmo_pairs, 0), p_epno_off(n_lmo_pairs, 0);
    size_t tot_vv = 0, tot_ov = 0, tot_ivvv = 0, tot_v1 = 0;
    for (int ij = 0; ij < n_lmo_pairs; ++ij) {
        const size_t np = static_cast<size_t>(args.n_pno[ij]);
        const size_t nl = args.lmopair_to_lmos[ij].size();
        p_vv_off[ij] = tot_vv;
        tot_vv += np * np;
        p_ov_off[ij] = tot_ov;
        tot_ov += nl * np;
        p_ivvv_off[ij] = tot_ivvv;
        tot_ivvv += np * np * np;
        p_v1_off[ij] = tot_v1;
        p_epno_off[ij] = tot_v1;
        tot_v1 += np;
    }

    std::vector<size_t> u_tn_off(n_upairs, 0), pair_tn_off(n_lmo_pairs, 0);
    size_t tot_tn_u = 0;
    for (int u = 0; u < n_upairs; ++u) {
        const int ij = unique_pairs[u];
        u_tn_off[u] = tot_tn_u;
        pair_tn_off[ij] = tot_tn_u;
        pair_tn_off[args.ij_to_ji[ij]] = tot_tn_u;
        tot_tn_u += args.lmopair_to_lmos[ij].size() * static_cast<size_t>(args.n_pno[ij]);
    }

    // Flat offsets for strong-pair non-projected J_ikac and (2*K_iakc - J_ikac).
    std::vector<int> strong_all_pairs;
    std::vector<std::vector<size_t>> np_edge_off(n_lmo_pairs);
    size_t tot_nonproj = 0;
    for (int ij = 0; ij < n_lmo_pairs; ++ij) {
        const int i = args.ij_to_i_j[ij].first;
        const int j = args.ij_to_i_j[ij].second;
        if (args.i_j_to_ij_strong[i][j] == -1) continue;
        strong_all_pairs.push_back(ij);
        const int nl = static_cast<int>(args.lmopair_to_lmos[ij].size());
        np_edge_off[ij].resize(nl, 0);
        for (int k_ij = 0; k_ij < nl; ++k_ij) {
            const int k = args.lmopair_to_lmos[ij][k_ij];
            const int kj = args.i_j_to_ij[k][j];
            np_edge_off[ij][k_ij] = tot_nonproj;
            tot_nonproj += static_cast<size_t>(args.n_pno[ij]) * static_cast<size_t>(args.n_pno[kj]);
        }
    }

    const int max_diis = std::max(0, args.options.get_int("DIIS_MAX_VECS"));
    const size_t n_diis = tot_t1 + tot_vv;
    if (n_diis > static_cast<size_t>(std::numeric_limits<int>::max())) {
        return false;
    }
    const size_t diis_bytes = static_cast<size_t>(max_diis) * 2 * n_diis * sizeof(double);

    // Estimate static + dynamic + DIIS + BF Tensor-Core buffers + optional semi-direct S_pao/X_pno + Q-state scratch.
    std::vector<size_t> u_mkl_off(n_upairs, 0);
    size_t tot_mkl = 0;
    for (int u = 0; u < n_upairs; ++u) {
        const size_t n = static_cast<size_t>(args.n_pno[unique_pairs[u]]);
        u_mkl_off[u] = tot_mkl;
        tot_mkl += 2 * n * n;
    }

    int nbf = 0;
    std::vector<size_t> u_x_off;
    std::vector<int> u_pao_off, u_npao;
    size_t total_x_elems = 0;
    size_t total_pao_idx = 0;
    size_t semi_direct_static_bytes = 0;
    if (semi_direct_bf) {
        nbf = args.S_pao->nrow();
        u_x_off.assign(n_upairs, 0);
        u_pao_off.assign(n_upairs, 0);
        u_npao.assign(n_upairs, 0);
        for (int u = 0; u < n_upairs; ++u) {
            const int ij = unique_pairs[u];
            u_x_off[u] = total_x_elems;
            u_pao_off[u] = static_cast<int>(total_pao_idx);
            u_npao[u] = static_cast<int>(args.lmopair_to_paos[ij].size());
            total_x_elems += static_cast<size_t>(u_npao[u]) * static_cast<size_t>(args.n_pno[ij]);
            total_pao_idx += static_cast<size_t>(u_npao[u]);
        }
        semi_direct_static_bytes =
            (static_cast<size_t>(nbf) * static_cast<size_t>(nbf) + total_x_elems) * sizeof(double) +
            total_pao_idx * sizeof(int);
    }

    const size_t bf_ws_each = (avail_budget >= (512ULL << 20)) ? (4ULL << 20) : (2ULL << 20);
    const size_t bf_ws_total = static_cast<size_t>(LccsdBfStreams::kN + 1) * bf_ws_each;

    // When use_dev_ovl / use_dev_ints == true, those tensors are ALREADY allocated on the GPU
    // (reflected in free_bytes & already_held).
    const bool has_fkc_bare = (args.Fkc_bare != nullptr && !args.Fkc_bare->empty());
    const size_t ovl_new_elems = use_dev_ovl ? 0 : tot_ovl;
    const size_t ints_new_elems = use_dev_ints ? 0 : (3 * tot_ov + tot_ivvv + 2 * tot_nonproj);
    const size_t solver_fixed_bytes =
        (ovl_new_elems + 2 * tot_vv + ints_new_elems + tot_v1 + (has_fkc_bare ? tot_v1 : 0) +
         2 * n_diis + 5 * tot_vv + tot_mkl + tot_tn_u + 5 * tot_v1 + 2 * tot_ov + 5 * tot_fab_s + tot_t1 +
         5 * static_cast<size_t>(naocc) * naocc) *
            sizeof(double) +
        diis_bytes + bf_ws_total + semi_direct_static_bytes + args.state.q_work_bytes();
    const size_t min_edge_scratch = 64ULL << 20;
    if (solver_fixed_bytes + min_edge_scratch > (avail_budget * 4) / 5) {
        return false;
    }
    const size_t max_edge_cap =
        (total_bytes > (64ULL << 30))
            ? (24576ULL << 20)
            : ((total_bytes > (36ULL << 30))
                   ? (12288ULL << 20)
                   : ((total_bytes > (18ULL << 30)) ? (2048ULL << 20) : (1024ULL << 20)));
    const size_t edge_scratch_budget =
        std::max<size_t>(min_edge_scratch, std::min<size_t>(max_edge_cap, (avail_budget - solver_fixed_bytes) / 2));

    // Helper to look up S_PNO(p, q) (or its transpose if want_trans == true).
    struct OvlRef {
        const double* ptr;
        int ld;
        int trans;
    };
    bool missing_ovl = false;

    // 2. Allocate and upload static LCCSD tensors onto GPU.
    LccsdGpuBuf<double> d_S_pno_owned;
    const double* d_S_pno_ptr = nullptr;
    if (use_dev_ovl) {
        d_S_pno_ptr = dev_ovl_ptr;
    } else {
        d_S_pno_owned.ensure(std::max<size_t>(1, tot_ovl), "LCCSD S_pno");
        d_S_pno_ptr = d_S_pno_owned.get();
    }
    LccsdGpuBuf<double> d_K_iajb(std::max<size_t>(1, tot_vv), "LCCSD K_iajb");
    LccsdGpuBuf<double> d_L_iajb(std::max<size_t>(1, tot_vv), "LCCSD L_iajb");
    LccsdGpuBuf<double> d_K_mibj_owned, d_J_ijmb_owned, d_M_iklc_owned, d_K_ivvv_owned, d_J_ikac_owned, d_2K_m_J_owned;
    double *d_K_mibj_ptr = nullptr, *d_J_ijmb_ptr = nullptr, *d_M_iklc_ptr = nullptr;
    double *d_K_ivvv_ptr = nullptr, *d_J_ikac_ptr = nullptr, *d_2K_m_J_ptr = nullptr;
    if (use_dev_ints) {
        const std::vector<size_t>* dev_ov_off = nullptr;
        const std::vector<size_t>* dev_ivvv_off = nullptr;
        const std::vector<std::vector<size_t>>* dev_np_off = nullptr;
        args.state.get_device_integrals(
            d_K_mibj_ptr, d_J_ijmb_ptr, d_M_iklc_ptr, d_K_ivvv_ptr, d_J_ikac_ptr, d_2K_m_J_ptr,
            dev_ov_off, dev_ivvv_off, dev_np_off);
    } else {
        d_K_mibj_owned.ensure(std::max<size_t>(1, tot_ov), "LCCSD K_mibj");
        d_J_ijmb_owned.ensure(std::max<size_t>(1, tot_ov), "LCCSD J_ijmb");
        d_M_iklc_owned.ensure(std::max<size_t>(1, tot_ov), "LCCSD M_iklc");
        d_K_ivvv_owned.ensure(std::max<size_t>(1, tot_ivvv), "LCCSD K_ivvv");
        d_J_ikac_owned.ensure(std::max<size_t>(1, tot_nonproj), "LCCSD J_ikac");
        d_2K_m_J_owned.ensure(std::max<size_t>(1, tot_nonproj), "LCCSD 2K-J");
        d_K_mibj_ptr = d_K_mibj_owned.get();
        d_J_ijmb_ptr = d_J_ijmb_owned.get();
        d_M_iklc_ptr = d_M_iklc_owned.get();
        d_K_ivvv_ptr = d_K_ivvv_owned.get();
        d_J_ikac_ptr = d_J_ikac_owned.get();
        d_2K_m_J_ptr = d_2K_m_J_owned.get();
    }
    LccsdGpuBuf<double> d_e_pno_all(std::max<size_t>(1, tot_v1), "LCCSD e_pno_all");
    LccsdGpuBuf<double> d_F_lmo(static_cast<size_t>(naocc) * naocc, "LCCSD F_lmo");

    LccsdGpuBuf<double> d_S_pao, d_X_pno_all;
    LccsdGpuBuf<int> d_pao_idx_all;
    if (semi_direct_bf) {
        const size_t s_pao_elems = static_cast<size_t>(nbf) * static_cast<size_t>(nbf);
        d_S_pao.ensure(std::max<size_t>(1, s_pao_elems), "LCCSD semi-direct S_pao");
        d_X_pno_all.ensure(std::max<size_t>(1, total_x_elems), "LCCSD semi-direct X_pno");
        d_pao_idx_all.ensure(std::max<size_t>(1, total_pao_idx), "LCCSD semi-direct pao_idx");

        std::vector<double> h_X_pno(total_x_elems);
        std::vector<int> h_pao_idx(total_pao_idx);
        for (int u = 0; u < n_upairs; ++u) {
            const int ij = unique_pairs[u];
            const size_t el = static_cast<size_t>(u_npao[u]) * static_cast<size_t>(args.n_pno[ij]);
            if (el > 0) {
                std::memcpy(h_X_pno.data() + u_x_off[u], args.X_pno[ij]->pointer()[0], el * sizeof(double));
            }
            if (u_npao[u] > 0) {
                std::memcpy(h_pao_idx.data() + u_pao_off[u], args.lmopair_to_paos[ij].data(),
                            static_cast<size_t>(u_npao[u]) * sizeof(int));
            }
        }
        if (s_pao_elems > 0) {
            CHECK_CUDA(cudaMemcpyAsync(d_S_pao.get(), args.S_pao->pointer()[0], s_pao_elems * sizeof(double),
                                       cudaMemcpyHostToDevice, stream_handle));
        }
        if (total_x_elems > 0) {
            CHECK_CUDA(cudaMemcpyAsync(d_X_pno_all.get(), h_X_pno.data(), total_x_elems * sizeof(double),
                                       cudaMemcpyHostToDevice, stream_handle));
        }
        if (total_pao_idx > 0) {
            CHECK_CUDA(cudaMemcpyAsync(d_pao_idx_all.get(), h_pao_idx.data(), total_pao_idx * sizeof(int),
                                       cudaMemcpyHostToDevice, stream_handle));
        }
        CHECK_CUDA(cudaStreamSynchronize(stream_handle));
    }

    if (!use_dev_ovl) {
        const auto& ovl_mats = *ovl_mats_ptr;
        std::vector<double> h_buf(tot_ovl);
#pragma omp parallel for schedule(static)
        for (size_t eid = 0; eid < ovl_edges.size(); ++eid) {
            const size_t el = static_cast<size_t>(ovl_mats[eid]->nrow()) * static_cast<size_t>(ovl_mats[eid]->ncol());
            if (el > 0) std::memcpy(h_buf.data() + ovl_off[eid], ovl_mats[eid]->pointer()[0], el * sizeof(double));
        }
        if (tot_ovl > 0) {
            CHECK_CUDA(cudaMemcpyAsync(d_S_pno_owned.get(), h_buf.data(), tot_ovl * sizeof(double),
                                       cudaMemcpyHostToDevice, stream_handle));
        }
        CHECK_CUDA(cudaStreamSynchronize(stream_handle));
    }

    auto get_ovl = [&](int p, int q, bool want_trans = false) -> OvlRef {
        const int u1 = pair_to_upair[p];
        const int u2 = pair_to_upair[q];
        const int lo = (u1 <= u2) ? u1 : u2;
        const int hi = (u1 <= u2) ? u2 : u1;
        const uint64_t key = (static_cast<uint64_t>(lo) << 32) | static_cast<uint64_t>(hi);
        auto it = ovl_map.find(key);
        if (it == ovl_map.end()) {
            missing_ovl = true;
            return {nullptr, 1, 0};
        }
        const size_t eid = it->second;
        const int ld = use_dev_ovl ? (*dev_ovl_ncol_ptr)[eid] : (*ovl_mats_ptr)[eid]->ncol();  // npno_hi
        const int trans = ((u1 > u2) ? 1 : 0) ^ (want_trans ? 1 : 0);
        return {d_S_pno_ptr + ovl_off[eid], ld, trans};
    };

    {
        std::vector<double> h_K(tot_vv), h_L(tot_vv), h_ep(tot_v1);
        std::vector<double> h_Km, h_Jm, h_Mik;
        if (!use_dev_ints) {
            h_Km.resize(tot_ov);
            h_Jm.resize(tot_ov);
            h_Mik.resize(tot_ov);
        }
#pragma omp parallel for schedule(static)
        for (int ij = 0; ij < n_lmo_pairs; ++ij) {
            const size_t np = static_cast<size_t>(args.n_pno[ij]);
            const size_t nl = args.lmopair_to_lmos[ij].size();
            const size_t vv = np * np;
            const size_t ov = nl * np;
            if (vv > 0) {
                std::memcpy(h_K.data() + p_vv_off[ij], args.K_iajb[ij]->pointer()[0], vv * sizeof(double));
                std::memcpy(h_L.data() + p_vv_off[ij], args.L_iajb[ij]->pointer()[0], vv * sizeof(double));
            }
            if (!use_dev_ints && ov > 0) {
                const double* km = args.K_mibj[ij]->pointer()[0];
                const double* jm = args.J_ijmb[ij]->pointer()[0];
                std::memcpy(h_Km.data() + p_ov_off[ij], km, ov * sizeof(double));
                std::memcpy(h_Jm.data() + p_ov_off[ij], jm, ov * sizeof(double));
                double* mik = h_Mik.data() + p_ov_off[ij];
                for (size_t t = 0; t < ov; ++t) mik[t] = 2.0 * km[t] - jm[t];
            }
            if (np > 0) {
                std::memcpy(h_ep.data() + p_epno_off[ij], args.e_pno[ij]->pointer(), np * sizeof(double));
            }
        }
        if (tot_vv > 0) {
            CHECK_CUDA(cudaMemcpyAsync(d_K_iajb.get(), h_K.data(), tot_vv * sizeof(double), cudaMemcpyHostToDevice, stream_handle));
            CHECK_CUDA(cudaMemcpyAsync(d_L_iajb.get(), h_L.data(), tot_vv * sizeof(double), cudaMemcpyHostToDevice, stream_handle));
        }
        if (!use_dev_ints && tot_ov > 0) {
            CHECK_CUDA(cudaMemcpyAsync(d_K_mibj_ptr, h_Km.data(), tot_ov * sizeof(double), cudaMemcpyHostToDevice, stream_handle));
            CHECK_CUDA(cudaMemcpyAsync(d_J_ijmb_ptr, h_Jm.data(), tot_ov * sizeof(double), cudaMemcpyHostToDevice, stream_handle));
            CHECK_CUDA(cudaMemcpyAsync(d_M_iklc_ptr, h_Mik.data(), tot_ov * sizeof(double), cudaMemcpyHostToDevice, stream_handle));
        }
        if (tot_v1 > 0) {
            CHECK_CUDA(cudaMemcpyAsync(d_e_pno_all.get(), h_ep.data(), tot_v1 * sizeof(double), cudaMemcpyHostToDevice, stream_handle));
        }
        CHECK_CUDA(cudaMemcpyAsync(d_F_lmo.get(), args.F_lmo->pointer()[0],
                                   static_cast<size_t>(naocc) * naocc * sizeof(double), cudaMemcpyHostToDevice, stream_handle));
        CHECK_CUDA(cudaStreamSynchronize(stream_handle));
    }

    if (!use_dev_ints) {
        std::vector<double> h_ivvv(tot_ivvv);
#pragma omp parallel for schedule(static)
        for (int ij = 0; ij < n_lmo_pairs; ++ij) {
            const size_t np = static_cast<size_t>(args.n_pno[ij]);
            const size_t el = np * np * np;
            if (el > 0) std::memcpy(h_ivvv.data() + p_ivvv_off[ij], args.K_ivvv[ij]->pointer()[0], el * sizeof(double));
        }
        if (tot_ivvv > 0) {
            CHECK_CUDA(cudaMemcpyAsync(d_K_ivvv_ptr, h_ivvv.data(), tot_ivvv * sizeof(double),
                                       cudaMemcpyHostToDevice, stream_handle));
        }
        std::vector<double> h_Jnp(tot_nonproj), h_2KmJ(tot_nonproj);
#pragma omp parallel for schedule(dynamic, 1)
        for (int si = 0; si < static_cast<int>(strong_all_pairs.size()); ++si) {
            const int ij = strong_all_pairs[si];
            const int nl = static_cast<int>(args.lmopair_to_lmos[ij].size());
            const int np = args.n_pno[ij];
            const int j = args.ij_to_i_j[ij].second;
            for (int k_ij = 0; k_ij < nl; ++k_ij) {
                const int kj = args.i_j_to_ij[args.lmopair_to_lmos[ij][k_ij]][j];
                const size_t el = static_cast<size_t>(np) * static_cast<size_t>(args.n_pno[kj]);
                if (el == 0) continue;
                const size_t off = np_edge_off[ij][k_ij];
                const double* jp = args.J_ikac_non_proj[ij][k_ij]->pointer()[0];
                const double* kp = args.K_iakc_non_proj[ij][k_ij]->pointer()[0];
                std::memcpy(h_Jnp.data() + off, jp, el * sizeof(double));
                double* dst = h_2KmJ.data() + off;
                for (size_t t = 0; t < el; ++t) dst[t] = 2.0 * kp[t] - jp[t];
            }
        }
        if (tot_nonproj > 0) {
            CHECK_CUDA(cudaMemcpyAsync(d_J_ikac_ptr, h_Jnp.data(), tot_nonproj * sizeof(double), cudaMemcpyHostToDevice, stream_handle));
            CHECK_CUDA(cudaMemcpyAsync(d_2K_m_J_ptr, h_2KmJ.data(), tot_nonproj * sizeof(double), cudaMemcpyHostToDevice, stream_handle));
        }
        CHECK_CUDA(cudaStreamSynchronize(stream_handle));
    }

    // 3. Allocate dynamic per-iteration GPU state (T1+T2 and R1+R2 packed contiguously for zero-copy DIIS!).
    LccsdGpuBuf<double> d_T_vec(std::max<size_t>(1, n_diis), "LCCSD T_vec");
    LccsdGpuBuf<double> d_R_vec(std::max<size_t>(1, n_diis), "LCCSD R_vec");
    double* d_T1 = d_T_vec.get();
    double* d_T2 = d_T_vec.get() + tot_t1;
    double* d_R1 = d_R_vec.get();
    double* d_R2 = d_R_vec.get() + tot_t1;

    LccsdGpuBuf<double> d_U2(std::max<size_t>(1, tot_vv), "LCCSD U2");
    LccsdGpuBuf<double> d_Rn2(std::max<size_t>(1, tot_vv), "LCCSD Rn2");
    LccsdGpuBuf<double> d_gamma(std::max<size_t>(1, tot_vv), "LCCSD gamma");
    LccsdGpuBuf<double> d_delta(std::max<size_t>(1, tot_vv), "LCCSD delta");
    LccsdGpuBuf<double> d_E_kl(std::max<size_t>(1, tot_vv), "LCCSD E_kl");
    LccsdGpuBuf<double> d_T_n(std::max<size_t>(1, tot_tn_u), "LCCSD T_n");
    LccsdGpuBuf<double> d_Fkc(std::max<size_t>(1, tot_v1), "LCCSD Fkc");
    LccsdGpuBuf<double> d_Fkc_bare;
    LccsdGpuBuf<double> d_Fia_diag;
    if (has_fkc_bare && tot_v1 > 0) {
        std::vector<double> h_fkc_bare(tot_v1, 0.0);
        const auto& fkc_bare_ref = *args.Fkc_bare;
        for (int ij = 0; ij < n_lmo_pairs; ++ij) {
            const int np = args.n_pno[ij];
            if (np > 0 && ij < static_cast<int>(fkc_bare_ref.size()) && fkc_bare_ref[ij]) {
                std::memcpy(h_fkc_bare.data() + p_v1_off[ij], fkc_bare_ref[ij]->pointer()[0],
                            static_cast<size_t>(np) * sizeof(double));
            }
        }
        d_Fkc_bare.ensure(tot_v1, "LCCSD Fkc_bare");
        CHECK_CUDA(cudaMemcpyAsync(d_Fkc_bare.get(), h_fkc_bare.data(), tot_v1 * sizeof(double),
                                   cudaMemcpyHostToDevice, stream_handle));
        if (tot_t1 > 0) {
            std::vector<double> h_fia_diag(tot_t1, 0.0);
            for (int i = 0; i < naocc; ++i) {
                const int ii = args.i_j_to_ij[i][i];
                const int np = args.n_pno[ii];
                if (np > 0 && ii < static_cast<int>(fkc_bare_ref.size()) && fkc_bare_ref[ii]) {
                    std::memcpy(h_fia_diag.data() + i_t1_off[i], fkc_bare_ref[ii]->pointer()[0],
                                static_cast<size_t>(np) * sizeof(double));
                }
            }
            d_Fia_diag.ensure(tot_t1, "LCCSD Fia_diag");
            CHECK_CUDA(cudaMemcpyAsync(d_Fia_diag.get(), h_fia_diag.data(), tot_t1 * sizeof(double),
                                       cudaMemcpyHostToDevice, stream_handle));
        }
        CHECK_CUDA(cudaStreamSynchronize(stream_handle));
    }
    LccsdGpuBuf<double> d_T_k_in_ik(std::max<size_t>(1, tot_v1), "LCCSD T_k_in_ik");
    LccsdGpuBuf<double> d_tmp_ik(std::max<size_t>(1, tot_v1), "LCCSD tmp_ik");
    LccsdGpuBuf<double> d_tmp_c(std::max<size_t>(1, tot_v1), "LCCSD tmp_c");
    LccsdGpuBuf<double> d_v_ki(std::max<size_t>(1, tot_v1), "LCCSD v_ki");
    LccsdGpuBuf<double> d_ov_tmp1(std::max<size_t>(1, tot_ov), "LCCSD ov_tmp1");
    LccsdGpuBuf<double> d_ov_tmp2(std::max<size_t>(1, tot_ov), "LCCSD ov_tmp2");
    LccsdGpuBuf<double> d_Fab(std::max<size_t>(1, tot_fab_s), "LCCSD Fab");
    LccsdGpuBuf<double> d_Fbc_dt(std::max<size_t>(1, tot_fab_s), "LCCSD Fbc_dt");
    LccsdGpuBuf<double> d_B_or_E(std::max<size_t>(1, tot_fab_s), "LCCSD B_or_E");
    LccsdGpuBuf<double> d_Fai(std::max<size_t>(1, tot_t1), "LCCSD Fai");
    LccsdGpuBuf<double> d_Fij_bar(static_cast<size_t>(naocc) * naocc, "LCCSD Fij_bar");
    LccsdGpuBuf<double> d_Fkj(static_cast<size_t>(naocc) * naocc, "LCCSD Fkj");
    LccsdGpuBuf<double> d_delta_Fkj(static_cast<size_t>(naocc) * naocc, "LCCSD delta_Fkj");
    LccsdGpuBuf<double> d_Fkj_dt(static_cast<size_t>(naocc) * naocc, "LCCSD Fkj_dt");
    LccsdGpuBuf<double> d_rms_out(static_cast<size_t>(naocc + n_lmo_pairs), "LCCSD rms_out");
    LccsdGpuBuf<double> d_e_pair(static_cast<size_t>(n_lmo_pairs), "LCCSD e_pair");

    // Pre-allocate Phase 3A device output buffers so their pointers are fixed for all static GPU plans!
    CHECK_CUDA(cudaMemsetAsync(d_T_vec.get(), 0, std::max<size_t>(1, n_diis) * sizeof(double), stream_handle));
    CHECK_CUDA(cudaMemsetAsync(d_T_n.get(), 0, std::max<size_t>(1, tot_tn_u) * sizeof(double), stream_handle));
    CHECK_CUDA(cudaMemsetAsync(d_T_k_in_ik.get(), 0, std::max<size_t>(1, tot_v1) * sizeof(double), stream_handle));
    {
        // Upload initial MP2 T_iajb_ and Tt_iajb_ into d_T2 and d_U2 (T1 starts at 0).
        std::vector<double> h_t2(tot_vv), h_u2(tot_vv);
#pragma omp parallel for schedule(static)
        for (int ij = 0; ij < n_lmo_pairs; ++ij) {
            const size_t el = static_cast<size_t>(args.n_pno[ij]) * static_cast<size_t>(args.n_pno[ij]);
            if (el > 0) {
                std::memcpy(h_t2.data() + p_vv_off[ij], args.T_iajb[ij]->pointer()[0], el * sizeof(double));
                std::memcpy(h_u2.data() + p_vv_off[ij], args.Tt_iajb[ij]->pointer()[0], el * sizeof(double));
            }
        }
        if (tot_vv > 0) {
            CHECK_CUDA(cudaMemcpyAsync(d_T2, h_t2.data(), tot_vv * sizeof(double), cudaMemcpyHostToDevice, stream_handle));
            CHECK_CUDA(cudaMemcpyAsync(d_U2.get(), h_u2.data(), tot_vv * sizeof(double), cudaMemcpyHostToDevice, stream_handle));
        }
        CHECK_CUDA(cudaStreamSynchronize(stream_handle));
    }

    // Pre-allocate Phase 3A strong-pair device output buffers (zero FLOPs) so their device addresses are fixed.
    double* d_Fkc_bar_ptr = nullptr;
    double* d_Fab_bar_ptr = nullptr;
    double* d_Fai_bar_ptr = nullptr;
    double* d_beta_ptr = nullptr;
    double* d_KA_ptr = nullptr;
    args.state.ensure_device_outputs(d_Fkc_bar_ptr, d_Fab_bar_ptr, d_Fai_bar_ptr, d_beta_ptr, d_KA_ptr);

    // Unified scratch pool bounded strictly by edge_scratch_budget, smart-sized to actual BF + stage need
    // so large GPUs fit BF in minimal chunks without over-allocating multi-GiB pools on small molecules!
    size_t bf_total_s_elems = 0;
    size_t bf_total_wg_elems = 0;
    size_t bf_all_s_cols = 0;
    for (int s = 0; s < n_strong_u; ++s) {
        const auto& sp = strong_refs[s];
        const int np = sp.npno;
        if (np == 0) continue;
        bf_all_s_cols += static_cast<size_t>(np);
        const auto& lmos = args.lmopair_to_lmos[sp.ij];
        const int nl = sp.nlmo;
        for (int k_ij = 0; k_ij < nl; ++k_ij) {
            const int k = lmos[k_ij];
            for (int l_ij = k_ij; l_ij < nl; ++l_ij) {
                const int kl = args.i_j_to_ij[k][lmos[l_ij]];
                if (kl == -1 || args.n_pno[kl] == 0) continue;
                const int u_kl = pair_to_upair[kl];
                const int n_kl = args.n_pno[unique_pairs[u_kl]];
                bf_total_s_elems += static_cast<size_t>(n_kl) * static_cast<size_t>(np);
                if (semi_direct_bf) {
                    bf_total_wg_elems += static_cast<size_t>(u_npao[u_kl]) * static_cast<size_t>(np);
                }
            }
        }
    }
    const size_t bf_one_chunk_doubles =
        semi_direct_bf
            ? std::max(7 * bf_total_s_elems,
                       std::max((7 * bf_total_wg_elems + 4) / 5, 7 * static_cast<size_t>(nbf) * bf_all_s_cols))
            : (6 * bf_total_s_elems);
    const size_t non_bf_cap = (total_bytes > (36ULL << 30)) ? (1024ULL << 20) : (256ULL << 20);
    const size_t non_bf_need_bytes =
        std::max<size_t>(min_edge_scratch, std::min<size_t>(non_bf_cap, 8 * tot_vv * sizeof(double) + (64ULL << 20)));
    const size_t bf_need_bytes =
        (bf_one_chunk_doubles > (edge_scratch_budget / sizeof(double)))
            ? edge_scratch_budget
            : (bf_one_chunk_doubles * sizeof(double) + (16ULL << 20));
    const size_t actual_edge_bytes =
        std::max<size_t>(min_edge_scratch, std::min<size_t>(edge_scratch_budget, std::max(non_bf_need_bytes, bf_need_bytes)));

    // Aliased cleanly across sequential stages:
    //   - Fkj'' / gamma / delta / C / D / G: d_scr1 (42%), d_scr2 (42%), d_scr3 (16%)
    //   - B_ij + F_bc'' full-memory mode: d_bf_Su==d_bf_Ss (1/6), d_bf_Wu (2/6), d_bf_W3s (3/6)
    //   - B_ij + F_bc'' semi-direct mode:
    //       Phase A: d_bf_Su (1/7), d_bf_Wchunk (1/7), d_bf_Xchunk (1/7) -> then d_bf_Wg (5/7)
    //       Phase B: d_bf_Su (1/7), d_bf_Ss (1/7), d_bf_Wu (2/7), d_bf_W3s (3/7)
    const size_t edge_pool_doubles = std::max<size_t>(7ULL << 20, actual_edge_bytes / sizeof(double));
    LccsdGpuBuf<double> d_edge_pool(edge_pool_doubles, "LCCSD edge pool");
    const size_t scratch_half_doubles = (edge_pool_doubles * 42) / 100;
    const size_t scr_third_doubles = edge_pool_doubles - 2 * scratch_half_doubles;
    double* d_scr1 = d_edge_pool.get();
    double* d_scr2 = d_scr1 + scratch_half_doubles;
    double* d_scr3 = d_scr2 + scratch_half_doubles;

    const size_t bf_tot_s_cap = semi_direct_bf ? (edge_pool_doubles / 7) : (edge_pool_doubles / 6);
    const size_t bf_wg_cap = semi_direct_bf ? (5 * bf_tot_s_cap) : 0;
    double* d_bf_Su = d_edge_pool.get();
    double* d_bf_Ss = semi_direct_bf ? (d_bf_Su + bf_tot_s_cap) : d_bf_Su;
    double* d_bf_Wu = d_bf_Ss + bf_tot_s_cap;
    double* d_bf_W3s = d_bf_Wu + 2 * bf_tot_s_cap;
    double* d_bf_Wchunk = semi_direct_bf ? (d_bf_Su + bf_tot_s_cap) : nullptr;
    double* d_bf_Xchunk = semi_direct_bf ? (d_bf_Wchunk + bf_tot_s_cap) : nullptr;
    double* d_bf_Wg = semi_direct_bf ? (d_bf_Wchunk + bf_tot_s_cap) : nullptr;

    LccsdGpuBuf<double> d_M_ukl(std::max<size_t>(1, tot_mkl), "LCCSD BF M_ukl");
    LccsdGpuBuf<double> d_bf_C3(std::max<size_t>(1, 3 * tot_fab_s), "LCCSD BF C3");
    LccsdBfStreams bf_streams;
    bf_streams.init(bf_ws_each, stream_handle);
    LccsdGraphCache bf_graph;

    // 4. Pre-build ALL static GPU execution plans ONCE!

    // (4.1) Stage 1: T_n[u][n_ij, :] = S(ij, nn) * T1[n]
    LccsdGemvPlan plan_T_n;
    {
        std::vector<LccsdGemvMeta> metas;
        for (int u = 0; u < n_upairs; ++u) {
            const int ij = unique_pairs[u];
            const int np = args.n_pno[ij];
            const int nl = static_cast<int>(args.lmopair_to_lmos[ij].size());
            if (np == 0) continue;
            for (int n_ij = 0; n_ij < nl; ++n_ij) {
                const int n = args.lmopair_to_lmos[ij][n_ij];
                const int nn = args.i_j_to_ij[n][n];
                const int np_nn = args.n_pno[nn];
                if (np_nn == 0) continue;
                auto ov = get_ovl(ij, nn);
                metas.push_back({ov.ptr, d_T1 + i_t1_off[n],
                                 d_T_n.get() + u_tn_off[u] + static_cast<size_t>(n_ij) * np,
                                 np, np_nn, ov.ld, 1.0, 0.0, ov.trans});
            }
        }
        plan_T_n.build(metas);
    }

    // (4.2) Stage 3: t1_fock Step 1a (Fij_bar) & Step 2 (T_k_in_ik, Fkj, Fkc, Fab, Fai)
    LccsdGpuBuf<LccsdFijBarDesc> d_fij_bar_descs;
    LccsdGpuBuf<LccsdFkjDesc> d_fkj_descs;
    LccsdGpuBuf<LccsdCopySpanDesc> d_fai_copy_descs;
    LccsdGemvPlan plan_T_k_in_ik, plan_tmp_ik, plan_Fai_Fab;
    LccsdGemvAccumPlan plan_Fkc;
    LccsdTiledGemmPlan plan_Fab;
    LccsdGpuBuf<LccsdDiagMatVecDesc> d_fai_fij_descs, d_r1_a2_descs;
    LccsdGpuBuf<int> d_diag_lmos;
    int n_fkj_descs = 0;
    int n_diag_descs = 0;
    int n_fai_copy_descs = 0;
    {
        std::vector<LccsdFijBarDesc> h_fij;
        std::vector<LccsdFkjDesc> h_fkj;
        std::vector<LccsdCopySpanDesc> h_fai_copy;
        std::vector<LccsdGemvMeta> m_tk, m_tik;
        std::vector<LccsdGemvAccumDst> fkc_dsts;
        std::vector<LccsdGemvAccumEdge> fkc_edges;
        h_fij.reserve(n_lmo_pairs);
        h_fkj.reserve(n_lmo_pairs);
        m_tk.reserve(n_lmo_pairs);
        m_tik.reserve(n_lmo_pairs);
        fkc_dsts.reserve(n_lmo_pairs);

        for (int ij = 0; ij < n_lmo_pairs; ++ij) {
            const int i = args.ij_to_i_j[ij].first;
            const int j = args.ij_to_i_j[ij].second;
            const int ji = args.ij_to_ji[ij];
            const int jj = args.i_j_to_ij[j][j];
            const int np = args.n_pno[ij];
            const int nl = static_cast<int>(args.lmopair_to_lmos[ij].size());
            h_fij.push_back({i * naocc + j, nl * np, pair_tn_off[ij], p_ov_off[ij], p_ov_off[ji]});

            const int s_jj = pair_to_strong_u[jj];
            const int i_jj = args.lmopair_to_lmos_dense[jj][i];
            const int np_jj = args.n_pno[jj];
            if (s_jj >= 0 && i_jj >= 0 && np_jj > 0) {
                h_fkj.push_back({i * naocc + j, np_jj,
                                 d_Fkc_bar_ptr + strong_refs[s_jj].fkc_off + static_cast<size_t>(i_jj) * np_jj,
                                 d_T1 + i_t1_off[j]});
            }

            if (np > 0) {
                if (np_jj > 0) {
                    auto ov_jk = get_ovl(ij, jj);
                    m_tk.push_back({ov_jk.ptr, d_T1 + i_t1_off[j], d_T_k_in_ik.get() + p_v1_off[ij],
                                    np, np_jj, ov_jk.ld, 1.0, 0.0, ov_jk.trans});
                }
                m_tik.push_back({d_L_iajb.get() + p_vv_off[ij], d_T_k_in_ik.get() + p_v1_off[ij],
                                 d_tmp_ik.get() + p_v1_off[ij], np, np, np, 1.0, 0.0, 0});
                const int es = static_cast<int>(fkc_edges.size());
                for (int k_ij = 0; k_ij < nl; ++k_ij) {
                    const int k = args.lmopair_to_lmos[ij][k_ij];
                    const int ik = args.i_j_to_ij[i][k];
                    const int np_ik = args.n_pno[ik];
                    if (np_ik == 0) continue;
                    auto ov = get_ovl(ij, ik);
                    fkc_edges.push_back({ov.ptr, d_tmp_ik.get() + p_v1_off[ik], np_ik, ov.ld, 1.0, ov.trans});
                }
                fkc_dsts.push_back({d_Fkc.get() + p_v1_off[ij], np, es, static_cast<int>(fkc_edges.size()),
                                    has_fkc_bare ? 1.0 : 0.0});
            }
        }
        d_fij_bar_descs.ensure(h_fij.size(), "LCCSD fij_bar_descs");
        CHECK_CUDA(cudaMemcpyAsync(d_fij_bar_descs.get(), h_fij.data(), h_fij.size() * sizeof(LccsdFijBarDesc),
                                   cudaMemcpyHostToDevice, stream_handle));
        if (!h_fkj.empty()) {
            d_fkj_descs.ensure(h_fkj.size(), "LCCSD fkj_descs");
            CHECK_CUDA(cudaMemcpyAsync(d_fkj_descs.get(), h_fkj.data(), h_fkj.size() * sizeof(LccsdFkjDesc),
                                       cudaMemcpyHostToDevice, stream_handle));
        }
        plan_T_k_in_ik.build(m_tk);
        plan_tmp_ik.build(m_tik);
        plan_Fkc.build(fkc_dsts, fkc_edges);

        std::vector<LccsdGemmMeta> m_fab;
        std::vector<LccsdGemvMeta> m_fai_fab;
        std::vector<LccsdDiagMatVecDesc> h_fai_fij, h_r1_a2;
        std::vector<int> h_diag_lmos;
        for (int s = 0; s < n_strong_u; ++s) {
            const auto& sp = strong_refs[s];
            if (sp.npno == 0) continue;
            if (sp.nlmo > 0) {
                m_fab.push_back({d_T_n.get() + pair_tn_off[sp.ij], d_Fkc_bar_ptr + sp.fkc_off,
                                 d_Fab.get() + sp.fab_off, sp.npno, sp.npno, sp.nlmo,
                                 sp.npno, sp.npno, sp.npno, -1.0, 1.0, nullptr, 1});
            }
            if (!sp.off_diag) {
                h_fai_copy.push_back({d_Fai_bar_ptr + sp.fai_off, d_Fai.get() + i_t1_off[sp.i], sp.npno});
                m_fai_fab.push_back({d_Fab.get() + sp.fab_off, d_T1 + i_t1_off[sp.i], d_Fai.get() + i_t1_off[sp.i],
                                     sp.npno, sp.npno, sp.npno, 1.0, 1.0, 0});
                const int loff = static_cast<int>(h_diag_lmos.size());
                const auto& lmos = args.lmopair_to_lmos[sp.ij];
                h_diag_lmos.insert(h_diag_lmos.end(), lmos.begin(), lmos.end());
                h_fai_fij.push_back({sp.i, sp.nlmo, sp.npno, loff, pair_tn_off[sp.ij], d_Fai.get() + i_t1_off[sp.i]});
                h_r1_a2.push_back({sp.i, sp.nlmo, sp.npno, loff, pair_tn_off[sp.ij], d_R1 + i_t1_off[sp.i]});
            }
        }
        plan_Fab.build(m_fab);
        plan_Fai_Fab.build(m_fai_fab);
        n_fkj_descs = static_cast<int>(h_fkj.size());
        n_diag_descs = static_cast<int>(h_fai_fij.size());
        n_fai_copy_descs = static_cast<int>(h_fai_copy.size());
        if (!h_fai_copy.empty()) {
            d_fai_copy_descs.ensure(h_fai_copy.size(), "LCCSD fai_copy_descs");
            CHECK_CUDA(cudaMemcpyAsync(d_fai_copy_descs.get(), h_fai_copy.data(),
                                       h_fai_copy.size() * sizeof(LccsdCopySpanDesc), cudaMemcpyHostToDevice, stream_handle));
        }
        if (!h_diag_lmos.empty()) {
            d_diag_lmos.ensure(h_diag_lmos.size(), "LCCSD diag_lmos");
            CHECK_CUDA(cudaMemcpyAsync(d_diag_lmos.get(), h_diag_lmos.data(), h_diag_lmos.size() * sizeof(int),
                                       cudaMemcpyHostToDevice, stream_handle));
        }
        if (!h_fai_fij.empty()) {
            d_fai_fij_descs.ensure(h_fai_fij.size(), "LCCSD fai_fij_descs");
            CHECK_CUDA(cudaMemcpyAsync(d_fai_fij_descs.get(), h_fai_fij.data(),
                                       h_fai_fij.size() * sizeof(LccsdDiagMatVecDesc), cudaMemcpyHostToDevice, stream_handle));
            d_r1_a2_descs.ensure(h_r1_a2.size(), "LCCSD r1_a2_descs");
            CHECK_CUDA(cudaMemcpyAsync(d_r1_a2_descs.get(), h_r1_a2.data(),
                                       h_r1_a2.size() * sizeof(LccsdDiagMatVecDesc), cudaMemcpyHostToDevice, stream_handle));
        }
        CHECK_CUDA(cudaStreamSynchronize(stream_handle));
    }

    // (4.3) Stage 4: Fkj'' (chunked over ij)
    struct FkjDtChunk {
        LccsdTiledGemmPlan step1;
        LccsdTiledGemmPlan step2;
        LccsdGpuBuf<LccsdFkjDtDst> d_dsts;
        LccsdGpuBuf<LccsdFkjDtEdge> d_edges;
        int n_dsts = 0;
    };
    std::vector<FkjDtChunk> fkj_dt_chunks;
    {
        int p0 = 0;
        while (p0 < n_lmo_pairs) {
            std::vector<LccsdGemmMeta> m1, m2;
            std::vector<LccsdFkjDtDst> h_dsts;
            std::vector<LccsdFkjDtEdge> h_edges;
            size_t s1_cur = 0, s2_cur = 0;
            int p1 = p0;
            while (p1 < n_lmo_pairs) {
                const int ij = p1;
                const int i = args.ij_to_i_j[ij].first;
                const int j = args.ij_to_i_j[ij].second;
                size_t add1 = 0, add2 = 0;
                for (int l : args.lmopair_to_lmos[ij]) {
                    const int li = args.i_j_to_ij[l][i];
                    const int lj = args.i_j_to_ij[l][j];
                    if (li == -1 || lj == -1) continue;
                    const size_t n_li = static_cast<size_t>(args.n_pno[li]);
                    const size_t n_lj = static_cast<size_t>(args.n_pno[lj]);
                    add1 += n_li * n_lj;
                    add2 += n_li * n_li;
                }
                if (p1 > p0 && (s1_cur + add1 > scratch_half_doubles || s2_cur + add2 > scratch_half_doubles)) break;
                if (add1 > scratch_half_doubles || add2 > scratch_half_doubles) return false;

                const int es = static_cast<int>(h_edges.size());
                for (int l : args.lmopair_to_lmos[ij]) {
                    const int li = args.i_j_to_ij[l][i];
                    const int lj = args.i_j_to_ij[l][j];
                    if (li == -1 || lj == -1) continue;
                    const int n_li = args.n_pno[li];
                    const int n_lj = args.n_pno[lj];
                    if (n_li == 0 || n_lj == 0) continue;
                    auto ov1 = get_ovl(li, lj);
                    auto ov2 = get_ovl(lj, li);
                    double* ptr1 = d_scr1 + s1_cur;
                    double* ptr2 = d_scr2 + s2_cur;
                    m1.push_back({ov1.ptr, d_U2.get() + p_vv_off[lj], ptr1,
                                  n_li, n_lj, n_lj, ov1.ld, n_lj, n_lj, 1.0, 0.0, nullptr, ov1.trans});
                    m2.push_back({ptr1, ov2.ptr, ptr2,
                                  n_li, n_li, n_lj, n_lj, ov2.ld, n_li, 1.0, 0.0, nullptr, ov2.trans << 1});
                    h_edges.push_back({d_K_iajb.get() + p_vv_off[li], ptr2, n_li * n_li});
                    s1_cur += static_cast<size_t>(n_li) * n_lj;
                    s2_cur += static_cast<size_t>(n_li) * n_li;
                }
                if (static_cast<int>(h_edges.size()) > es) {
                    h_dsts.push_back({i * naocc + j, es, static_cast<int>(h_edges.size())});
                }
                ++p1;
            }
            if (!h_dsts.empty()) {
                FkjDtChunk ch;
                ch.step1.build(m1);
                ch.step2.build(m2);
                ch.n_dsts = static_cast<int>(h_dsts.size());
                ch.d_dsts.ensure(h_dsts.size(), "LCCSD fkj_dt dsts");
                ch.d_edges.ensure(h_edges.size(), "LCCSD fkj_dt edges");
                CHECK_CUDA(cudaMemcpyAsync(ch.d_dsts.get(), h_dsts.data(), h_dsts.size() * sizeof(LccsdFkjDtDst),
                                           cudaMemcpyHostToDevice, stream_handle));
                CHECK_CUDA(cudaMemcpyAsync(ch.d_edges.get(), h_edges.data(), h_edges.size() * sizeof(LccsdFkjDtEdge),
                                           cudaMemcpyHostToDevice, stream_handle));
                CHECK_CUDA(cudaStreamSynchronize(stream_handle));
                fkj_dt_chunks.push_back(std::move(ch));
            }
            p0 = p1;
        }
    }

    // (4.4) Stage 5: R1 (A1: K_ivvv^T * U2, C: U2 * Fkc, B: (K_mibj + T_n*K_iajb)*U2^T, and fused R1 projection)
    LccsdGemvPlan plan_r1_vki, plan_r1_tmpc;
    LccsdTiledGemmPlan plan_r1_kkilc, plan_r1_bia;
    LccsdGemvAccumPlan plan_r1_accum;
    {
        std::vector<LccsdGemvMeta> m_vki, m_tmpc;
        std::vector<LccsdGemmMeta> m_kkilc, m_bia;
        for (int p = 0; p < n_lmo_pairs; ++p) {
            const int np = args.n_pno[p];
            const int nl = static_cast<int>(args.lmopair_to_lmos[p].size());
            const int p_rev = args.ij_to_ji[p];
            if (np == 0) continue;
            // v_ki[p] = K_ivvv[p]^T * U2[p] where K_ivvv[p] is [np^2, np]
            m_vki.push_back({d_K_ivvv_ptr + p_ivvv_off[p], d_U2.get() + p_vv_off[p],
                             d_v_ki.get() + p_v1_off[p], np, np * np, np, 1.0, 0.0, 1});
            // tmp_c[p] = U2[p] * Fkc[p_rev]
            m_tmpc.push_back({d_U2.get() + p_vv_off[p], d_Fkc.get() + p_v1_off[p_rev],
                              d_tmp_c.get() + p_v1_off[p], np, np, np, 1.0, 0.0, 0});
            if (nl > 0) {
                // ov_tmp1[p] = K_mibj[p] + T_n[p] * K_iajb[p]
                m_kkilc.push_back({d_T_n.get() + pair_tn_off[p], d_K_iajb.get() + p_vv_off[p],
                                   d_ov_tmp1.get() + p_ov_off[p], nl, np, np, np, np, np, 1.0, 1.0, nullptr, 0});
                // ov_tmp2[p] = ov_tmp1[p] * U2[p]^T
                m_bia.push_back({d_ov_tmp1.get() + p_ov_off[p], d_U2.get() + p_vv_off[p],
                                 d_ov_tmp2.get() + p_ov_off[p], nl, np, np, np, np, np, 1.0, 0.0, nullptr, 2});
            }
        }
        plan_r1_vki.build(m_vki);
        plan_r1_tmpc.build(m_tmpc);
        plan_r1_kkilc.build(m_kkilc);
        plan_r1_bia.build(m_bia);

        // Group A1 (+S(ki,ii)^T * v_ki), C (+S(ik,ii)^T * tmp_c), and B (-S(kl,ii)^T * B_ia[i_kl,:]) by i!
        std::vector<std::vector<LccsdGemvAccumEdge>> per_i_edges(naocc);
        for (int ik = 0; ik < n_lmo_pairs; ++ik) {
            const int i = args.ij_to_i_j[ik].first;
            const int ki = args.ij_to_ji[ik];
            const int ii = args.i_j_to_ij[i][i];
            const int np_ik = args.n_pno[ik];
            if (np_ik == 0 || args.n_pno[ii] == 0) continue;
            auto ov_ki_ii = get_ovl(ki, ii, true);
            per_i_edges[i].push_back({ov_ki_ii.ptr, d_v_ki.get() + p_v1_off[ki], np_ik, ov_ki_ii.ld, 1.0, ov_ki_ii.trans});
            auto ov_ik_ii = get_ovl(ik, ii, true);
            per_i_edges[i].push_back({ov_ik_ii.ptr, d_tmp_c.get() + p_v1_off[ik], np_ik, ov_ik_ii.ld, 1.0, ov_ik_ii.trans});
        }
        for (int kl = 0; kl < n_lmo_pairs; ++kl) {
            const int np_kl = args.n_pno[kl];
            const int nl_kl = static_cast<int>(args.lmopair_to_lmos[kl].size());
            if (np_kl == 0) continue;
            for (int i_kl = 0; i_kl < nl_kl; ++i_kl) {
                const int i = args.lmopair_to_lmos[kl][i_kl];
                const int ii = args.i_j_to_ij[i][i];
                if (args.n_pno[ii] == 0) continue;
                auto ov_kl_ii = get_ovl(kl, ii, true);
                per_i_edges[i].push_back({ov_kl_ii.ptr,
                                          d_ov_tmp2.get() + p_ov_off[kl] + static_cast<size_t>(i_kl) * np_kl,
                                          np_kl, ov_kl_ii.ld, -1.0, ov_kl_ii.trans});
            }
        }
        std::vector<LccsdGemvAccumDst> r1_dsts;
        std::vector<LccsdGemvAccumEdge> r1_edges;
        for (int i = 0; i < naocc; ++i) {
            const int ii = args.i_j_to_ij[i][i];
            const int np_ii = args.n_pno[ii];
            if (np_ii == 0) continue;
            const int es = static_cast<int>(r1_edges.size());
            r1_edges.insert(r1_edges.end(), per_i_edges[i].begin(), per_i_edges[i].end());
            r1_dsts.push_back({d_R1 + i_t1_off[i], np_ii, es, static_cast<int>(r1_edges.size()), 1.0});
        }
        plan_r1_accum.build(r1_dsts, r1_edges);
    }

    // (4.5) Stage 7 & 8: gamma & delta (83a/b/c/d and 84a/b/c/d)
    LccsdTiledGemmPlan plan_gamma_83a, plan_gamma_83c_gemm, plan_delta_84a, plan_delta_84c_gemm;
    LccsdGpuBuf<LccsdIvvvContractDesc> d_gamma_83b_descs, d_delta_84b_descs;
    int n_gamma_83b = 0;
    int n_delta_84b = 0;
    LccsdGemvPlan plan_gamma_83c_v1, plan_gamma_83c_v2, plan_delta_84c_v1, plan_delta_84c_v2;
    struct FourStepChunk {
        LccsdTiledGemmPlan s1;
        LccsdTiledGemmPlan s2;
        LccsdTiledGemmPlan s3;
        LccsdTiledAccumPlan s4;
    };
    std::vector<FourStepChunk> gamma_83d_chunks, delta_84d_chunks;
    {
        std::vector<LccsdGemmMeta> m_g83a, m_g83c, m_d84a, m_d84c;
        std::vector<LccsdIvvvContractDesc> h_g83b, h_d84b;
        std::vector<LccsdGemvMeta> mg1, mg2, md1, md2;

        // Check total edge vector size for 83c/84c v1 scratch (uses d_scr1).
        size_t g83c_v1_off = 0, d84c_v1_off = 0;
        for (int p = 0; p < n_lmo_pairs; ++p) {
            const int i1 = args.ij_to_i_j[p].first;
            const int i2 = args.ij_to_i_j[p].second;
            const int p_rev = args.ij_to_ji[p];
            const int np = args.n_pno[p];
            const int nl = static_cast<int>(args.lmopair_to_lmos[p].size());
            if (np == 0) continue;

            // gamma (p = ki: k = i1, i = i2)
            if (nl > 0) {
                m_g83a.push_back({d_T_n.get() + pair_tn_off[p], d_J_ijmb_ptr + p_ov_off[p],
                                  d_gamma.get() + p_vv_off[p], np, np, nl, np, np, np, -1.0, 0.0, nullptr, 1});
                m_g83c.push_back({d_T_n.get() + pair_tn_off[p], d_ov_tmp1.get() + p_ov_off[p],
                                  d_gamma.get() + p_vv_off[p], np, np, nl, np, np, np, -1.0, 1.0, nullptr, 1});
                // delta (p = ik: i = i1, k = i2)
                m_d84a.push_back({d_T_n.get() + pair_tn_off[p], d_M_iklc_ptr + p_ov_off[p],
                                  d_delta.get() + p_vv_off[p], np, np, nl, np, np, np, -1.0, 0.0, nullptr, 1});
                m_d84c.push_back({d_T_n.get() + pair_tn_off[p], d_ov_tmp1.get() + p_ov_off[p],
                                  d_delta.get() + p_vv_off[p], np, np, nl, np, np, np, -1.0, 1.0, nullptr, 1});
            }

            const int i2_loc = args.lmopair_to_lmos_dense[p][i2];
            const int i1_loc = args.lmopair_to_lmos_dense[p][i1];
            h_g83b.push_back({np, d_T_n.get() + pair_tn_off[p] + static_cast<size_t>(i2_loc) * np,
                              d_K_ivvv_ptr + p_ivvv_off[p], d_gamma.get() + p_vv_off[p]});
            h_d84b.push_back({np, d_T_n.get() + pair_tn_off[p] + static_cast<size_t>(i1_loc) * np,
                              d_K_ivvv_ptr + p_ivvv_off[p_rev], d_delta.get() + p_vv_off[p]});

            for (int l_p = 0; l_p < nl; ++l_p) {
                const int l = args.lmopair_to_lmos[p][l_p];
                // gamma 83c: p = ki, kl = (k, l) = (i1, l), T_i_kl = T_n[kl][i2_kl, :]
                {
                    const int kl = args.i_j_to_ij[i1][l];
                    const int np_kl = args.n_pno[kl];
                    const int i_kl = args.lmopair_to_lmos_dense[kl][i2];
                    if (np_kl > 0 && i_kl >= 0) {
                        if (g83c_v1_off + np_kl > scratch_half_doubles) return false;
                        double* v_ptr = d_scr1 + g83c_v1_off;
                        g83c_v1_off += np_kl;
                        mg1.push_back({d_K_iajb.get() + p_vv_off[kl],
                                       d_T_n.get() + pair_tn_off[kl] + static_cast<size_t>(i_kl) * np_kl,
                                       v_ptr, np_kl, np_kl, np_kl, 1.0, 0.0, 1});
                        auto ov = get_ovl(p, kl);
                        mg2.push_back({ov.ptr, v_ptr, d_ov_tmp1.get() + p_ov_off[p] + static_cast<size_t>(l_p) * np,
                                       np, np_kl, ov.ld, 1.0, 0.0, ov.trans});
                    }
                }
                // delta 84c: p = ik, lk = (l, k) = (l, i2), T_i_lk = T_n[lk][i1_lk, :]
                {
                    const int lk = args.i_j_to_ij[l][i2];
                    const int np_lk = args.n_pno[lk];
                    const int i_lk = args.lmopair_to_lmos_dense[lk][i1];
                    if (np_lk > 0 && i_lk >= 0) {
                        if (d84c_v1_off + np_lk > scratch_half_doubles) return false;
                        double* v_ptr = d_scr1 + d84c_v1_off;
                        d84c_v1_off += np_lk;
                        md1.push_back({d_L_iajb.get() + p_vv_off[lk],
                                       d_T_n.get() + pair_tn_off[lk] + static_cast<size_t>(i_lk) * np_lk,
                                       v_ptr, np_lk, np_lk, np_lk, 1.0, 0.0, 1});
                        auto ov = get_ovl(lk, p, true);
                        md2.push_back({ov.ptr, v_ptr, d_ov_tmp1.get() + p_ov_off[p] + static_cast<size_t>(l_p) * np,
                                       np, np_lk, ov.ld, 1.0, 0.0, ov.trans});
                    }
                }
            }
        }
        plan_gamma_83a.build(m_g83a);
        plan_gamma_83c_gemm.build(m_g83c);
        plan_delta_84a.build(m_d84a);
        plan_delta_84c_gemm.build(m_d84c);
        plan_gamma_83c_v1.build(mg1);
        plan_gamma_83c_v2.build(mg2);
        plan_delta_84c_v1.build(md1);
        plan_delta_84c_v2.build(md2);
        n_gamma_83b = static_cast<int>(h_g83b.size());
        n_delta_84b = static_cast<int>(h_d84b.size());
        if (!h_g83b.empty()) {
            d_gamma_83b_descs.ensure(h_g83b.size(), "LCCSD gamma 83b descs");
            CHECK_CUDA(cudaMemcpyAsync(d_gamma_83b_descs.get(), h_g83b.data(),
                                       h_g83b.size() * sizeof(LccsdIvvvContractDesc), cudaMemcpyHostToDevice, stream_handle));
        }
        if (!h_d84b.empty()) {
            d_delta_84b_descs.ensure(h_d84b.size(), "LCCSD delta 84b descs");
            CHECK_CUDA(cudaMemcpyAsync(d_delta_84b_descs.get(), h_d84b.data(),
                                       h_d84b.size() * sizeof(LccsdIvvvContractDesc), cudaMemcpyHostToDevice, stream_handle));
        }
        CHECK_CUDA(cudaStreamSynchronize(stream_handle));

        // Build chunked 4-step plans for gamma 83d (-0.5) and delta 84d (+0.5).
        auto build_4step = [&](bool is_delta, std::vector<FourStepChunk>& out_chunks) {
            int p0 = 0;
            while (p0 < n_lmo_pairs) {
                std::vector<LccsdGemmMeta> m1, m2, m3;
                std::vector<LccsdAccumDst> dsts;
                std::vector<LccsdAccumEdge> edges;
                size_t s1_cur = 0, s2_cur = 0;
                int p1 = p0;
                while (p1 < n_lmo_pairs) {
                    const int p = p1;
                    const int a1 = args.ij_to_i_j[p].first;
                    const int a2 = args.ij_to_i_j[p].second;
                    const int np = args.n_pno[p];
                    size_t add1 = 0, add2 = 0;
                    if (np > 0) {
                        for (int l : args.lmopair_to_lmos[p]) {
                            const int q1 = is_delta ? args.i_j_to_ij[a1][l] : args.i_j_to_ij[l][a2];
                            const int q2 = is_delta ? args.i_j_to_ij[l][a2] : args.i_j_to_ij[a1][l];
                            const size_t n1 = static_cast<size_t>(args.n_pno[q1]);
                            const size_t n2 = static_cast<size_t>(args.n_pno[q2]);
                            // scr1 holds s1 ([np, n1]) then s3 ([np, n2]); scr2 holds s2 ([np, n2])!
                            add1 += static_cast<size_t>(np) * std::max(n1, n2);
                            add2 += static_cast<size_t>(np) * n2;
                        }
                    }
                    if (p1 > p0 && (s1_cur + add1 > scratch_half_doubles || s2_cur + add2 > scratch_half_doubles)) break;
                    if (add1 > scratch_half_doubles || add2 > scratch_half_doubles) {
                        missing_ovl = true;
                        return;
                    }
                    if (np > 0) {
                        const int es = static_cast<int>(edges.size());
                        for (int l : args.lmopair_to_lmos[p]) {
                            const int q1 = is_delta ? args.i_j_to_ij[a1][l] : args.i_j_to_ij[l][a2];
                            const int q2 = is_delta ? args.i_j_to_ij[l][a2] : args.i_j_to_ij[a1][l];
                            const int n1 = args.n_pno[q1];
                            const int n2 = args.n_pno[q2];
                            if (n1 == 0 || n2 == 0) continue;
                            auto ov_p_q1 = get_ovl(p, q1);
                            auto ov_q1_q2 = get_ovl(q1, q2);
                            auto ov_q2_p = get_ovl(q2, p);
                            double* b1 = d_scr1 + s1_cur;
                            double* b2 = d_scr2 + s2_cur;
                            const double* mat_amp = (is_delta ? d_U2.get() : d_T2) + p_vv_off[q1];
                            const double* mat_int = (is_delta ? d_L_iajb.get() : d_K_iajb.get()) + p_vv_off[q2];
                            // s1: b1 [np, n1] = S(p, q1) * amp[q1]
                            m1.push_back({ov_p_q1.ptr, mat_amp, b1, np, n1, n1, ov_p_q1.ld, n1, n1, 1.0, 0.0, nullptr, ov_p_q1.trans});
                            // s2: b2 [np, n2] = b1 [np, n1] * S(q1, q2)
                            m2.push_back({b1, ov_q1_q2.ptr, b2, np, n2, n1, n1, ov_q1_q2.ld, n2, 1.0, 0.0, nullptr, ov_q1_q2.trans << 1});
                            // s3: b1 [np, n2] = b2 [np, n2] * int[q2]
                            m3.push_back({b2, mat_int, b1, np, n2, n2, n2, n2, n2, 1.0, 0.0, nullptr, 0});
                            // s4: dst[p] += (+/-0.5) * b1 [np, n2] * S(q2, p)
                            edges.push_back({b1, ov_q2_p.ptr, n2, n2, ov_q2_p.ld, is_delta ? 0.5 : -0.5, nullptr, ov_q2_p.trans << 1});
                            s1_cur += static_cast<size_t>(np) * static_cast<size_t>(std::max(n1, n2));
                            s2_cur += static_cast<size_t>(np) * static_cast<size_t>(n2);
                        }
                        if (static_cast<int>(edges.size()) > es) {
                            dsts.push_back({(is_delta ? d_delta.get() : d_gamma.get()) + p_vv_off[p],
                                            np, np, np, es, static_cast<int>(edges.size()), 1.0});
                        }
                    }
                    ++p1;
                }
                if (!dsts.empty()) {
                    FourStepChunk ch;
                    ch.s1.build(m1);
                    ch.s2.build(m2);
                    ch.s3.build(m3);
                    ch.s4.build(dsts, edges);
                    out_chunks.push_back(std::move(ch));
                }
                p0 = p1;
            }
        };
        build_4step(false, gamma_83d_chunks);
        build_4step(true, delta_84d_chunks);
    }

    // (4.6) Stage 9: R2 plans (E_kl, KA sym-add, B_ij + F_bc'', E_ij, C_ij, D_ij, G_ij, finish R2)
    LccsdTiledGemmPlan plan_E_kl, plan_E_ij_1, plan_E_ij_2;
    LccsdGpuBuf<LccsdSymAddDesc> d_sym_ka_descs, d_sym_be_descs;
    int n_sym_descs = 0;
    {
        std::vector<LccsdGemmMeta> m_ekl, m_e1, m_e2;
        for (int kl = 0; kl < n_lmo_pairs; ++kl) {
            const int np = args.n_pno[kl];
            if (np == 0) continue;
            m_ekl.push_back({d_U2.get() + p_vv_off[kl], d_K_iajb.get() + p_vv_off[kl],
                             d_E_kl.get() + p_vv_off[kl], np, np, np, np, np, np, 1.0, 0.0, nullptr, 2});
        }
        std::vector<LccsdSymAddDesc> h_ska, h_sbe;
        for (int s = 0; s < n_strong_u; ++s) {
            const auto& sp = strong_refs[s];
            if (sp.npno == 0) continue;
            double* r_ji = sp.off_diag ? (d_R2 + p_vv_off[sp.ji]) : nullptr;
            h_ska.push_back({d_KA_ptr + sp.ka_off, d_R2 + p_vv_off[sp.ij], r_ji, sp.npno});
            h_sbe.push_back({d_B_or_E.get() + sp.fab_off, d_R2 + p_vv_off[sp.ij], r_ji, sp.npno});
            m_e1.push_back({d_T2 + p_vv_off[sp.ij], d_Fbc_dt.get() + sp.fab_off, d_B_or_E.get() + sp.fab_off,
                            sp.npno, sp.npno, sp.npno, sp.npno, sp.npno, sp.npno, 1.0, 0.0, nullptr, 2});
            m_e2.push_back({d_Fbc_dt.get() + sp.fab_off, d_T2 + p_vv_off[sp.ij], d_B_or_E.get() + sp.fab_off,
                            sp.npno, sp.npno, sp.npno, sp.npno, sp.npno, sp.npno, 1.0, 1.0, nullptr, 0});
        }
        plan_E_kl.build(m_ekl);
        plan_E_ij_1.build(m_e1);
        plan_E_ij_2.build(m_e2);
        n_sym_descs = static_cast<int>(h_ska.size());
        if (!h_ska.empty()) {
            d_sym_ka_descs.ensure(h_ska.size(), "LCCSD sym_ka descs");
            d_sym_be_descs.ensure(h_sbe.size(), "LCCSD sym_be descs");
            CHECK_CUDA(cudaMemcpyAsync(d_sym_ka_descs.get(), h_ska.data(), h_ska.size() * sizeof(LccsdSymAddDesc),
                                       cudaMemcpyHostToDevice, stream_handle));
            CHECK_CUDA(cudaMemcpyAsync(d_sym_be_descs.get(), h_sbe.data(), h_sbe.size() * sizeof(LccsdSymAddDesc),
                                       cudaMemcpyHostToDevice, stream_handle));
            CHECK_CUDA(cudaStreamSynchronize(stream_handle));
        }
    }

    // B_ij & F_bc'' Tensor-Core Engine ({k <= l} deduplication + grouped-by-u_kl s1 + stacked [B1, B2, F] s2)
    LccsdGpuBuf<LccsdBfMklPackDesc> d_bf_mkl_descs;
    int n_bf_mkl_descs = 0;
    {
        std::vector<LccsdBfMklPackDesc> h_mkl;
        h_mkl.reserve(n_upairs);
        for (int u = 0; u < n_upairs; ++u) {
            const int p_lo = unique_pairs[u];
            const int p_hi = args.ij_to_ji[p_lo];
            const int n = args.n_pno[p_lo];
            if (n == 0) continue;
            h_mkl.push_back({d_T2 + p_vv_off[p_lo],
                             d_E_kl.get() + p_vv_off[p_lo],
                             (p_hi != p_lo) ? (d_E_kl.get() + p_vv_off[p_hi]) : nullptr,
                             d_M_ukl.get() + u_mkl_off[u],
                             n});
        }
        n_bf_mkl_descs = static_cast<int>(h_mkl.size());
        if (!h_mkl.empty()) {
            d_bf_mkl_descs.ensure(h_mkl.size(), "LCCSD BF mkl descs");
            CHECK_CUDA(cudaMemcpyAsync(d_bf_mkl_descs.get(), h_mkl.data(),
                                       h_mkl.size() * sizeof(LccsdBfMklPackDesc), cudaMemcpyHostToDevice, stream_handle));
            CHECK_CUDA(cudaStreamSynchronize(stream_handle));
        }
    }

    struct BfUSlab {
        int u_kl;
        int n_kl;
        int N_u;
        int npao_u;
        const double* M_ptr;
        const double* X_u_ptr;
        double* Wg_u_ptr;
        double* S_u_ptr;
        double* W_u_ptr;
    };
    struct BfSSlab {
        int s;
        int np;
        int K_s;
        double beta_c;
        double* S_s_ptr;
        double* W3_s_ptr;
        double* C3_ptr;
    };
    struct BfTensorChunk {
        LccsdGpuBuf<LccsdBfEdge> d_edges;
        LccsdGpuBuf<LccsdBfScatterSDesc> d_scatter_s;
        LccsdGpuBuf<LccsdBfGatherWgDesc> d_gather_wg;
        int n_edges = 0;
        int n_active_s = 0;
        int S_cols = 0;
        std::vector<BfUSlab> u_slabs;
        std::vector<BfSSlab> s_slabs;
    };
    std::vector<BfTensorChunk> bf_chunks;
    LccsdGpuBuf<LccsdBfUnpackDesc> d_bf_unpack_descs;
    int n_bf_unpack = 0;
    {
        struct RawBfEdge {
            int s;
            int u_kl;
            int n_kl;
            int np;
            OvlRef ov;
            const double* beta1_ptr;
            const double* beta2_ptr;
        };
        std::vector<RawBfEdge> raw_edges;
        std::vector<char> s_has_edge(n_strong_u, 0);
        for (int s = 0; s < n_strong_u; ++s) {
            const auto& sp = strong_refs[s];
            const int np = sp.npno;
            if (np == 0) continue;
            const auto& lmos = args.lmopair_to_lmos[sp.ij];
            const int nl = sp.nlmo;
            const double* beta_base = d_beta_ptr + sp.beta_off;
            for (int k_ij = 0; k_ij < nl; ++k_ij) {
                const int k = lmos[k_ij];
                for (int l_ij = k_ij; l_ij < nl; ++l_ij) {
                    const int l = lmos[l_ij];
                    const int kl = args.i_j_to_ij[k][l];
                    if (kl == -1 || args.n_pno[kl] == 0) continue;
                    const int u_kl = pair_to_upair[kl];
                    const int p_lo = unique_pairs[u_kl];
                    const int n_kl = args.n_pno[p_lo];
                    if (static_cast<size_t>(n_kl) * static_cast<size_t>(np) > bf_tot_s_cap) {
                        return false;
                    }
                    OvlRef ov = semi_direct_bf ? OvlRef{nullptr, 1, 0} : get_ovl(p_lo, sp.ij, false);
                    const double* b1 = nullptr;
                    const double* b2 = nullptr;
                    if (k_ij == l_ij) {
                        b1 = beta_base + static_cast<size_t>(k_ij) * nl + k_ij;
                        b2 = nullptr;
                    } else if (kl == p_lo) {
                        b1 = beta_base + static_cast<size_t>(k_ij) * nl + l_ij;
                        b2 = beta_base + static_cast<size_t>(l_ij) * nl + k_ij;
                    } else {
                        b1 = beta_base + static_cast<size_t>(l_ij) * nl + k_ij;
                        b2 = beta_base + static_cast<size_t>(k_ij) * nl + l_ij;
                    }
                    raw_edges.push_back({s, u_kl, n_kl, np, ov, b1, b2});
                    s_has_edge[s] = 1;
                }
            }
        }

        std::vector<char> s_seen(n_strong_u, 0);
        std::vector<int> u_to_local(n_upairs, -1);
        std::vector<int> s_to_local(n_strong_u, -1);
        std::vector<char> s_in_chunk(n_strong_u, 0);
        size_t e0 = 0;
        while (e0 < raw_edges.size()) {
            size_t e1 = e0;
            size_t s_elems = 0;
            size_t wg_elems = 0;
            size_t s_cols_cur = 0;
            std::vector<int> touched_s;
            while (e1 < raw_edges.size()) {
                const auto& re = raw_edges[e1];
                const size_t el = static_cast<size_t>(re.n_kl) * static_cast<size_t>(re.np);
                const size_t add_wg = semi_direct_bf ? (static_cast<size_t>(u_npao[re.u_kl]) * static_cast<size_t>(re.np)) : 0;
                const size_t add_scols = (semi_direct_bf && !s_in_chunk[re.s]) ? static_cast<size_t>(re.np) : 0;
                if (e1 > e0 && (s_elems + el > bf_tot_s_cap ||
                                (semi_direct_bf && (wg_elems + add_wg > bf_wg_cap ||
                                                    (s_cols_cur + add_scols) * static_cast<size_t>(nbf) > bf_tot_s_cap)))) {
                    break;
                }
                if (el > bf_tot_s_cap ||
                    (semi_direct_bf && (add_wg > bf_wg_cap || add_scols * static_cast<size_t>(nbf) > bf_tot_s_cap))) {
                    return false;
                }
                s_elems += el;
                wg_elems += add_wg;
                if (add_scols > 0) {
                    s_in_chunk[re.s] = 1;
                    touched_s.push_back(re.s);
                    s_cols_cur += add_scols;
                }
                ++e1;
            }
            for (int s_id : touched_s) s_in_chunk[s_id] = 0;

            BfTensorChunk ch;
            const size_t n_e = e1 - e0;
            std::vector<int> active_u, active_s;
            std::vector<int> u_N, s_K;
            for (size_t ei = e0; ei < e1; ++ei) {
                const auto& re = raw_edges[ei];
                if (u_to_local[re.u_kl] < 0) {
                    u_to_local[re.u_kl] = static_cast<int>(active_u.size());
                    active_u.push_back(re.u_kl);
                    u_N.push_back(0);
                }
                u_N[u_to_local[re.u_kl]] += re.np;
                if (s_to_local[re.s] < 0) {
                    s_to_local[re.s] = static_cast<int>(active_s.size());
                    active_s.push_back(re.s);
                    s_K.push_back(0);
                }
                s_K[s_to_local[re.s]] += re.n_kl;
            }

            // Assign contiguous slab offsets in d_bf_Su / d_bf_Wu / d_bf_Wg (for u_slabs) and d_bf_Ss / d_bf_W3s (for s_slabs).
            size_t su_off = 0, wu_off = 0, wg_off = 0;
            ch.u_slabs.resize(active_u.size());
            std::vector<int> u_col_cur(active_u.size(), 0);
            for (size_t lu = 0; lu < active_u.size(); ++lu) {
                const int u_kl = active_u[lu];
                const int n_kl = args.n_pno[unique_pairs[u_kl]];
                const int N_u = u_N[lu];
                const int npao_u = semi_direct_bf ? u_npao[u_kl] : 0;
                const double* x_u_ptr = semi_direct_bf ? (d_X_pno_all.get() + u_x_off[u_kl]) : nullptr;
                double* wg_u_ptr = semi_direct_bf ? (d_bf_Wg + wg_off) : nullptr;
                ch.u_slabs[lu] = {u_kl, n_kl, N_u, npao_u, d_M_ukl.get() + u_mkl_off[u_kl],
                                  x_u_ptr, wg_u_ptr, d_bf_Su + su_off, d_bf_Wu + wu_off};
                su_off += static_cast<size_t>(n_kl) * static_cast<size_t>(N_u);
                wu_off += static_cast<size_t>(2 * n_kl) * static_cast<size_t>(N_u);
                if (semi_direct_bf) {
                    wg_off += static_cast<size_t>(npao_u) * static_cast<size_t>(N_u);
                }
            }

            size_t ss_off = 0, w3_off = 0;
            int s_cols_acc = 0;
            ch.s_slabs.resize(active_s.size());
            std::vector<int> s_row_cur(active_s.size(), 0);
            std::vector<int> s_col_off(active_s.size(), 0);
            std::vector<LccsdBfScatterSDesc> h_scatter_s;
            if (semi_direct_bf) h_scatter_s.resize(active_s.size());
            for (size_t ls = 0; ls < active_s.size(); ++ls) {
                const int s = active_s[ls];
                const auto& sp = strong_refs[s];
                const int np = sp.npno;
                const int K_s = s_K[ls];
                const double beta_c = s_seen[s] ? 1.0 : 0.0;
                s_seen[s] = 1;
                ch.s_slabs[ls] = {s, np, K_s, beta_c, d_bf_Ss + ss_off, d_bf_W3s + w3_off,
                                  d_bf_C3.get() + 3 * sp.fab_off};
                ss_off += static_cast<size_t>(K_s) * static_cast<size_t>(np);
                w3_off += static_cast<size_t>(K_s) * static_cast<size_t>(3 * np);
                if (semi_direct_bf) {
                    const int u_s = pair_to_upair[sp.ij];
                    s_col_off[ls] = s_cols_acc;
                    h_scatter_s[ls] = {d_X_pno_all.get() + u_x_off[u_s],
                                       d_pao_idx_all.get() + u_pao_off[u_s],
                                       u_npao[u_s], np, s_cols_acc};
                    s_cols_acc += np;
                }
            }
            ch.n_active_s = static_cast<int>(active_s.size());
            ch.S_cols = s_cols_acc;

            std::vector<LccsdBfEdge> h_edges(n_e);
            std::vector<LccsdBfGatherWgDesc> h_gather_wg;
            if (semi_direct_bf) h_gather_wg.resize(n_e);
            for (size_t ei = e0; ei < e1; ++ei) {
                const auto& re = raw_edges[ei];
                const int lu = u_to_local[re.u_kl];
                const int ls = s_to_local[re.s];
                const auto& us = ch.u_slabs[lu];
                const auto& ss = ch.s_slabs[ls];
                const double* edge_s_ptr = semi_direct_bf ? (us.S_u_ptr + u_col_cur[lu]) : re.ov.ptr;
                const int edge_s_ld = semi_direct_bf ? us.N_u : re.ov.ld;
                const int edge_s_trans = semi_direct_bf ? 0 : re.ov.trans;
                h_edges[ei - e0] = {
                    edge_s_ptr, re.beta1_ptr, re.beta2_ptr,
                    us.S_u_ptr, us.W_u_ptr, ss.S_s_ptr, ss.W3_s_ptr,
                    re.n_kl, re.np, edge_s_ld, edge_s_trans,
                    us.N_u, u_col_cur[lu], s_row_cur[ls]
                };
                if (semi_direct_bf) {
                    h_gather_wg[ei - e0] = {
                        d_pao_idx_all.get() + u_pao_off[re.u_kl],
                        us.Wg_u_ptr,
                        us.npao_u,
                        re.np,
                        s_col_off[ls],
                        us.N_u,
                        u_col_cur[lu]
                    };
                }
                u_col_cur[lu] += re.np;
                s_row_cur[ls] += re.n_kl;
            }

            // Reset local maps for next chunk.
            for (int u_kl : active_u) u_to_local[u_kl] = -1;
            for (int s : active_s) s_to_local[s] = -1;

            // LPT-sort u_slabs and s_slabs by descending FLOPs for balanced 4-stream dispatch.
            std::sort(ch.u_slabs.begin(), ch.u_slabs.end(), [](const BfUSlab& a, const BfUSlab& b) {
                return static_cast<int64_t>(a.n_kl) * a.n_kl * a.N_u >
                       static_cast<int64_t>(b.n_kl) * b.n_kl * b.N_u;
            });
            std::sort(ch.s_slabs.begin(), ch.s_slabs.end(), [](const BfSSlab& a, const BfSSlab& b) {
                return static_cast<int64_t>(a.np) * a.np * a.K_s >
                       static_cast<int64_t>(b.np) * b.np * b.K_s;
            });

            ch.n_edges = static_cast<int>(h_edges.size());
            ch.d_edges.ensure(h_edges.size(), "LCCSD BF edges");
            CHECK_CUDA(cudaMemcpyAsync(ch.d_edges.get(), h_edges.data(),
                                       h_edges.size() * sizeof(LccsdBfEdge), cudaMemcpyHostToDevice, stream_handle));
            if (semi_direct_bf) {
                ch.d_scatter_s.ensure(h_scatter_s.size(), "LCCSD BF scatter_s");
                ch.d_gather_wg.ensure(h_gather_wg.size(), "LCCSD BF gather_wg");
                CHECK_CUDA(cudaMemcpyAsync(ch.d_scatter_s.get(), h_scatter_s.data(),
                                           h_scatter_s.size() * sizeof(LccsdBfScatterSDesc), cudaMemcpyHostToDevice, stream_handle));
                CHECK_CUDA(cudaMemcpyAsync(ch.d_gather_wg.get(), h_gather_wg.data(),
                                           h_gather_wg.size() * sizeof(LccsdBfGatherWgDesc), cudaMemcpyHostToDevice, stream_handle));
            }
            CHECK_CUDA(cudaStreamSynchronize(stream_handle));
            bf_chunks.push_back(std::move(ch));
            e0 = e1;
        }

        std::vector<LccsdBfUnpackDesc> h_unpack;
        h_unpack.reserve(n_strong_u);
        for (int s = 0; s < n_strong_u; ++s) {
            if (!s_has_edge[s]) continue;
            const auto& sp = strong_refs[s];
            h_unpack.push_back({d_bf_C3.get() + 3 * sp.fab_off,
                                d_B_or_E.get() + sp.fab_off,
                                d_Fbc_dt.get() + sp.fab_off,
                                sp.npno});
        }
        n_bf_unpack = static_cast<int>(h_unpack.size());
        if (!h_unpack.empty()) {
            d_bf_unpack_descs.ensure(h_unpack.size(), "LCCSD BF unpack descs");
            CHECK_CUDA(cudaMemcpyAsync(d_bf_unpack_descs.get(), h_unpack.data(),
                                       h_unpack.size() * sizeof(LccsdBfUnpackDesc), cudaMemcpyHostToDevice, stream_handle));
            CHECK_CUDA(cudaStreamSynchronize(stream_handle));
        }
    }

    // C_ij & D_ij chunked plans (all strong pairs ij in strong_all_pairs)
    struct CdChunk {
        LccsdTiledGemmPlan s1;
        LccsdTiledGemmPlan s2;
        LccsdTiledGemmPlan s3;
        LccsdTiledAccumPlan s4;
        // For C_ij only: copy J_ikac -> d_scr2, and add 0.5*C + C^T into Rn2
        size_t copy_src_off = 0;
        size_t copy_elems = 0;
        LccsdGpuBuf<LccsdCAddDesc> d_c_add;
        int n_c_add = 0;
    };
    std::vector<CdChunk> c_chunks, d_chunks;
    {
        auto build_cd = [&](bool is_D, std::vector<CdChunk>& out_chunks) {
            const int n_sa = static_cast<int>(strong_all_pairs.size());
            int s0 = 0;
            while (s0 < n_sa) {
                std::vector<LccsdGemmMeta> m1, m2, m3;
                std::vector<LccsdAccumDst> dsts;
                std::vector<LccsdAccumEdge> edges;
                std::vector<LccsdCAddDesc> c_adds;
                size_t s1_cur = 0, s3_cur = 0;
                bool have_copy = false;
                size_t copy_base = 0, copy_end = 0;
                int s1 = s0;
                while (s1 < n_sa) {
                    const int ij = strong_all_pairs[s1];
                    const int i = args.ij_to_i_j[ij].first;
                    const int j = args.ij_to_i_j[ij].second;
                    const int np = args.n_pno[ij];
                    const int nl = static_cast<int>(args.lmopair_to_lmos[ij].size());
                    size_t add1 = 0;
                    size_t cand_base = copy_base;
                    size_t cand_end = copy_end;
                    bool cand_have = have_copy;
                    const size_t add3 = is_D ? 0 : (static_cast<size_t>(np) * np);
                    if (np > 0) {
                        for (int k_ij = 0; k_ij < nl; ++k_ij) {
                            const int k = args.lmopair_to_lmos[ij][k_ij];
                            const int p1_idx = is_D ? args.i_j_to_ij[i][k] : args.i_j_to_ij[k][i];
                            const int p2_idx = is_D ? args.i_j_to_ij[j][k] : args.i_j_to_ij[k][j];
                            const size_t n1 = static_cast<size_t>(args.n_pno[p1_idx]);
                            const size_t n2 = static_cast<size_t>(args.n_pno[p2_idx]);
                            if (n2 == 0) continue;
                            // scr1 holds tmp1 ([np, n1]) then tmp2 ([np, n2]); scr2 holds gamma_tot/delta_tot ([np, n2])!
                            add1 += static_cast<size_t>(np) * std::max(n1, n2);
                            const size_t off = np_edge_off[ij][k_ij];
                            if (!cand_have) {
                                cand_base = off;
                                cand_have = true;
                            }
                            cand_end = off + static_cast<size_t>(np) * n2;
                        }
                    }
                    const size_t cand_copy_len = cand_have ? (cand_end - cand_base) : 0;
                    if (s1 > s0 && (s1_cur + add1 > scratch_half_doubles || cand_copy_len > scratch_half_doubles ||
                                    (!is_D && s3_cur + add3 > scr_third_doubles))) {
                        break;
                    }
                    if (add1 > scratch_half_doubles || cand_copy_len > scratch_half_doubles || (!is_D && add3 > scr_third_doubles)) {
                        missing_ovl = true;
                        return;
                    }
                    have_copy = cand_have;
                    copy_base = cand_base;
                    copy_end = cand_end;
                    if (np > 0) {
                        const int es = static_cast<int>(edges.size());
                        for (int k_ij = 0; k_ij < nl; ++k_ij) {
                            const int k = args.lmopair_to_lmos[ij][k_ij];
                            const int p1_idx = is_D ? args.i_j_to_ij[i][k] : args.i_j_to_ij[k][i];
                            const int p2_idx = is_D ? args.i_j_to_ij[j][k] : args.i_j_to_ij[k][j];
                            const int n1 = args.n_pno[p1_idx];
                            const int n2 = args.n_pno[p2_idx];
                            if (n2 == 0) continue;
                            double* b1 = d_scr1 + s1_cur;
                            double* b2 = d_scr2 + (np_edge_off[ij][k_ij] - copy_base);
                            if (n1 > 0) {
                                auto ov_ij_p1 = get_ovl(ij, p1_idx);
                                auto ov_p1_p2 = get_ovl(p1_idx, p2_idx);
                                const double* gd_mat = (is_D ? d_delta.get() : d_gamma.get()) + p_vv_off[p1_idx];
                                // s1: b1 [np, n1] = S(ij, p1) * (gamma/delta)[p1]
                                m1.push_back({ov_ij_p1.ptr, gd_mat, b1, np, n1, n1, ov_ij_p1.ld, n1, n1, 1.0, 0.0, nullptr, ov_ij_p1.trans});
                                // s2: b2 [np, n2] += b1 [np, n1] * S(p1, p2)  (b2 initialized by single contiguous D2D copy!)
                                m2.push_back({b1, ov_p1_p2.ptr, b2, np, n2, n1, n1, ov_p1_p2.ld, n2, 1.0, 1.0, nullptr, ov_p1_p2.trans << 1});
                            }
                            auto ov_p2_ij = get_ovl(p2_idx, ij);
                            const double* tu_mat = (is_D ? d_U2.get() : d_T2) + p_vv_off[p2_idx];
                            // s3: b1 [np, n2] = b2 [np, n2] * (T2/U2)[p2]^T
                            m3.push_back({b2, tu_mat, b1, np, n2, n2, n2, n2, n2, 1.0, 0.0, nullptr, 2});
                            // s4: dst += (-1.0 for C, +0.5 for D) * b1 [np, n2] * S(p2, ij)
                            edges.push_back({b1, ov_p2_ij.ptr, n2, n2, ov_p2_ij.ld, is_D ? 0.5 : -1.0, nullptr, ov_p2_ij.trans << 1});
                            s1_cur += static_cast<size_t>(np) * static_cast<size_t>(std::max(n1, n2));
                        }
                        if (static_cast<int>(edges.size()) > es) {
                            if (is_D) {
                                dsts.push_back({d_Rn2.get() + p_vv_off[ij], np, np, np, es, static_cast<int>(edges.size()), 1.0});
                            } else {
                                double* c_ptr = d_scr3 + s3_cur;
                                dsts.push_back({c_ptr, np, np, np, es, static_cast<int>(edges.size()), 0.0});
                                c_adds.push_back({c_ptr, d_Rn2.get() + p_vv_off[ij], np});
                                s3_cur += add3;
                            }
                        }
                    }
                    ++s1;
                }
                if (!dsts.empty()) {
                    CdChunk ch;
                    ch.s1.build(m1);
                    ch.s2.build(m2);
                    ch.s3.build(m3);
                    ch.s4.build(dsts, edges);
                    ch.copy_src_off = copy_base;
                    ch.copy_elems = have_copy ? (copy_end - copy_base) : 0;
                    if (!c_adds.empty()) {
                        ch.n_c_add = static_cast<int>(c_adds.size());
                        ch.d_c_add.ensure(c_adds.size(), "LCCSD c_add descs");
                        CHECK_CUDA(cudaMemcpyAsync(ch.d_c_add.get(), c_adds.data(),
                                                   c_adds.size() * sizeof(LccsdCAddDesc), cudaMemcpyHostToDevice, stream_handle));
                        CHECK_CUDA(cudaStreamSynchronize(stream_handle));
                    }
                    out_chunks.push_back(std::move(ch));
                }
                s0 = s1;
            }
        };
        build_cd(false, c_chunks);
        build_cd(true, d_chunks);
    }

    // G_ij chunked plans (all strong pairs ij in strong_all_pairs)
    struct GChunk {
        LccsdTiledGemmPlan s1;
        LccsdTiledAccumPlan s2;
    };
    std::vector<GChunk> g_chunks;
    {
        const int n_sa = static_cast<int>(strong_all_pairs.size());
        int s0 = 0;
        while (s0 < n_sa) {
            std::vector<LccsdGemmMeta> m1;
            std::vector<LccsdAccumDst> dsts;
            std::vector<LccsdAccumEdge> edges;
            size_t scr_cur = 0;
            int s1 = s0;
            while (s1 < n_sa) {
                const int ij = strong_all_pairs[s1];
                const int i = args.ij_to_i_j[ij].first;
                const int j = args.ij_to_i_j[ij].second;
                const int np = args.n_pno[ij];
                size_t add = 0;
                if (np > 0) {
                    for (int k = 0; k < naocc; ++k) {
                        const int ik = args.i_j_to_ij[i][k];
                        if (ik == -1 || args.n_pno[ik] == 0) continue;
                        add += static_cast<size_t>(np) * static_cast<size_t>(args.n_pno[ik]);
                    }
                }
                if (s1 > s0 && scr_cur + add > scratch_half_doubles) break;
                if (add > scratch_half_doubles) return false;
                if (np > 0) {
                    const int es = static_cast<int>(edges.size());
                    for (int k = 0; k < naocc; ++k) {
                        const int ik = args.i_j_to_ij[i][k];
                        if (ik == -1 || args.n_pno[ik] == 0) continue;
                        const int n_ik = args.n_pno[ik];
                        auto ov1 = get_ovl(ij, ik);
                        auto ov2 = get_ovl(ik, ij);
                        double* tmp = d_scr1 + scr_cur;
                        const double* fkj_ptr = d_Fkj_dt.get() + k * naocc + j;
                        m1.push_back({ov1.ptr, d_T2 + p_vv_off[ik], tmp,
                                      np, n_ik, n_ik, ov1.ld, n_ik, n_ik, -1.0, 0.0, fkj_ptr, ov1.trans});
                        edges.push_back({tmp, ov2.ptr, n_ik, n_ik, ov2.ld, 1.0, nullptr, ov2.trans << 1});
                        scr_cur += static_cast<size_t>(np) * static_cast<size_t>(n_ik);
                    }
                    if (static_cast<int>(edges.size()) > es) {
                        dsts.push_back({d_Rn2.get() + p_vv_off[ij], np, np, np, es, static_cast<int>(edges.size()), 1.0});
                    }
                }
                ++s1;
            }
            if (!dsts.empty()) {
                GChunk ch;
                ch.s1.build(m1);
                ch.s2.build(dsts, edges);
                g_chunks.push_back(std::move(ch));
            }
            s0 = s1;
        }
    }

    if (missing_ovl) {
        return false;
    }

    // (4.7) Final R2 symmetrize, RMS, Jacobi, U2, and Energy descriptors
    LccsdGpuBuf<LccsdR2FinishDesc> d_r2_fin_descs;
    LccsdGpuBuf<LccsdRmsDesc> d_rms_descs;
    LccsdGpuBuf<LccsdJacobiT1Desc> d_jac_t1_descs;
    LccsdGpuBuf<LccsdJacobiT2Desc> d_jac_t2_descs;
    LccsdGpuBuf<LccsdPairMatDesc> d_u2_descs;
    LccsdGpuBuf<LccsdEnergyDesc> d_ene_descs;
    std::vector<char> pair_is_weak(n_lmo_pairs, 0);
    int n_r2_fin = 0;
    {
        std::vector<LccsdR2FinishDesc> h_fin;
        for (int ij : strong_all_pairs) {
            const int ji = args.ij_to_ji[ij];
            const int np = args.n_pno[ij];
            if (np > 0) {
                h_fin.push_back({d_R2 + p_vv_off[ij], d_Rn2.get() + p_vv_off[ij], d_Rn2.get() + p_vv_off[ji], np});
            }
        }
        n_r2_fin = static_cast<int>(h_fin.size());
        if (!h_fin.empty()) {
            d_r2_fin_descs.ensure(h_fin.size(), "LCCSD r2_fin_descs");
            CHECK_CUDA(cudaMemcpyAsync(d_r2_fin_descs.get(), h_fin.data(), h_fin.size() * sizeof(LccsdR2FinishDesc),
                                       cudaMemcpyHostToDevice, stream_handle));
        }

        std::vector<LccsdRmsDesc> h_rms;
        std::vector<LccsdJacobiT1Desc> h_jt1;
        std::vector<LccsdJacobiT2Desc> h_jt2;
        std::vector<LccsdPairMatDesc> h_u2;
        std::vector<LccsdEnergyDesc> h_ene;
        h_rms.reserve(naocc + n_lmo_pairs);
        h_jt1.reserve(naocc);
        h_jt2.reserve(n_lmo_pairs);
        h_u2.reserve(n_lmo_pairs);
        h_ene.reserve(n_lmo_pairs);

        for (int i = 0; i < naocc; ++i) {
            const int ii = args.i_j_to_ij[i][i];
            const int np = args.n_pno[ii];
            h_rms.push_back({d_R1 + i_t1_off[i], np});
            h_jt1.push_back({d_T1 + i_t1_off[i], d_R1 + i_t1_off[i], d_e_pno_all.get() + p_epno_off[ii],
                             np, args.F_lmo->get(i, i)});
        }
        for (int ij = 0; ij < n_lmo_pairs; ++ij) {
            const int i = args.ij_to_i_j[ij].first;
            const int j = args.ij_to_i_j[ij].second;
            const int np = args.n_pno[ij];
            pair_is_weak[ij] = (args.i_j_to_ij_strong[i][j] == -1) ? 1 : 0;
            h_rms.push_back({d_R2 + p_vv_off[ij], np * np});
            h_jt2.push_back({d_T2 + p_vv_off[ij], d_R2 + p_vv_off[ij], d_e_pno_all.get() + p_epno_off[ij],
                             np, args.F_lmo->get(i, i) + args.F_lmo->get(j, j)});
            h_u2.push_back({d_T2 + p_vv_off[ij], d_U2.get() + p_vv_off[ij], np});
            const int i_ij = args.lmopair_to_lmos_dense[ij][i];
            const int j_ij = args.lmopair_to_lmos_dense[ij][j];
            h_ene.push_back({d_T2 + p_vv_off[ij], d_L_iajb.get() + p_vv_off[ij],
                             d_T_n.get() + pair_tn_off[ij] + static_cast<size_t>(i_ij) * np,
                             d_T_n.get() + pair_tn_off[ij] + static_cast<size_t>(j_ij) * np, np});
        }
        d_rms_descs.ensure(h_rms.size(), "LCCSD rms_descs");
        d_jac_t1_descs.ensure(h_jt1.size(), "LCCSD jac_t1_descs");
        d_jac_t2_descs.ensure(h_jt2.size(), "LCCSD jac_t2_descs");
        d_u2_descs.ensure(h_u2.size(), "LCCSD u2_descs");
        d_ene_descs.ensure(h_ene.size(), "LCCSD ene_descs");
        CHECK_CUDA(cudaMemcpyAsync(d_rms_descs.get(), h_rms.data(), h_rms.size() * sizeof(LccsdRmsDesc), cudaMemcpyHostToDevice, stream_handle));
        CHECK_CUDA(cudaMemcpyAsync(d_jac_t1_descs.get(), h_jt1.data(), h_jt1.size() * sizeof(LccsdJacobiT1Desc), cudaMemcpyHostToDevice, stream_handle));
        CHECK_CUDA(cudaMemcpyAsync(d_jac_t2_descs.get(), h_jt2.data(), h_jt2.size() * sizeof(LccsdJacobiT2Desc), cudaMemcpyHostToDevice, stream_handle));
        CHECK_CUDA(cudaMemcpyAsync(d_u2_descs.get(), h_u2.data(), h_u2.size() * sizeof(LccsdPairMatDesc), cudaMemcpyHostToDevice, stream_handle));
        CHECK_CUDA(cudaMemcpyAsync(d_ene_descs.get(), h_ene.data(), h_ene.size() * sizeof(LccsdEnergyDesc), cudaMemcpyHostToDevice, stream_handle));
        // Now committed to GPU solver (past all return-false guards): finalize zero-copy M_iklc and 2K-J on GPU.
        if (use_dev_ints) {
            if (tot_ov > 0) {
                const unsigned int nb = static_cast<unsigned int>(std::min<size_t>(65535, (tot_ov + 255) / 256));
                lccsd_form_2a_minus_b_kernel<<<nb, 256, 0, stream_handle>>>(
                    tot_ov, d_K_mibj_ptr, d_J_ijmb_ptr, d_M_iklc_ptr);
                CHECK_CUDA(cudaGetLastError());
            }
            if (tot_nonproj > 0) {
                const unsigned int nb = static_cast<unsigned int>(std::min<size_t>(65535, (tot_nonproj + 255) / 256));
                lccsd_form_2a_minus_b_kernel<<<nb, 256, 0, stream_handle>>>(
                    tot_nonproj, d_2K_m_J_ptr, d_J_ikac_ptr, d_2K_m_J_ptr);
                CHECK_CUDA(cudaGetLastError());
            }
        }
        CHECK_CUDA(cudaStreamSynchronize(stream_handle));
    }

    // Clear host SharedMatrix refs to unique overlaps now that d_S_pno is uploaded
    // (keep device-resident d_S_pno alive until iterations complete!).
    if (!use_dev_ovl) {
        args.state.clear_attached_overlaps();
    }

    // GPU Pulay DIIS history buffers
    std::vector<LccsdGpuBuf<double>> diis_T(max_diis);
    std::vector<LccsdGpuBuf<double>> diis_R(max_diis);
    std::vector<std::vector<double>> diis_B(max_diis, std::vector<double>(max_diis, 0.0));
    int diis_count = 0;

    const double t_setup_s = secs_since(t_setup0);

    // 5. Run Full GPU-Resident LCCSD Iterations!
    outfile->Printf("\n  ==> Local CCSD (cuEST GPU-Resident Solver) <==\n\n");
    const double e_conv = args.options.get_double("E_CONVERGENCE");
    const double r_conv = args.options.get_double("R_CONVERGENCE");
    const int max_iteration = args.options.get_int("DLPNO_MAXITER");
    outfile->Printf("    E_CONVERGENCE = %.2e\n", e_conv);
    outfile->Printf("    R_CONVERGENCE = %.2e\n\n", r_conv);
    outfile->Printf("                      Corr. Energy    Delta E     Max R1     Max R2     Time (s)\n");

    int iteration = 1;
    double e_curr = 0.0, e_prev = 0.0, e_weak = 0.0;
    bool e_converged = false, r_converged = false;
    std::vector<double> h_rms(naocc + n_lmo_pairs, 0.0);
    std::vector<double> h_epair(n_lmo_pairs, 0.0);

    double t_q_s = 0.0, t_fock_r1_s = 0.0, t_gd_s = 0.0, t_bf_s = 0.0, t_cdeg_s = 0.0, t_upd_s = 0.0;
    LccsdEventTimer ev_timer;

    const DlpnoGpuQHostRefs* host_q_ptr = needs_external_host_q ? &args.host_q : nullptr;

    while (!(e_converged && r_converged)) {
        std::time_t time_start = std::time(nullptr);
        auto it0 = clock::now();

        // Stage 2: T1-dressed Q-integrals (on GPU, using current d_T_n; iter 1 already has d_T_n == 0).
        ev_timer.mark(0, stream_handle);
        args.state.t1_ints_device(d_T_n.get(), pair_tn_off, host_q_ptr);
        args.state.t1_fock_q_terms_device(d_T_n.get(), pair_tn_off, d_Fkc_bar_ptr, d_Fab_bar_ptr, d_Fai_bar_ptr, host_q_ptr);
        ev_timer.mark(1, stream_handle);

        // Stage 3: T1-Fock (Fij_bar, Fkj, Fkc, Fab, Fai) + Stage 4 (Fkj'') + Stage 5 (R1)
        CHECK_CUDA(cudaMemcpyAsync(d_Fij_bar.get(), d_F_lmo.get(),
                                   static_cast<size_t>(naocc) * naocc * sizeof(double), cudaMemcpyDeviceToDevice, stream_handle));
        lccsd_fij_bar_kernel<<<static_cast<unsigned int>(n_lmo_pairs), 128, 0, stream_handle>>>(
            n_lmo_pairs, d_fij_bar_descs.get(), d_T_n.get(), d_J_ijmb_ptr, d_K_mibj_ptr, d_Fij_bar.get());
        CHECK_CUDA(cudaGetLastError());

        CHECK_CUDA(cudaMemcpyAsync(d_Fkj.get(), d_Fij_bar.get(),
                                   static_cast<size_t>(naocc) * naocc * sizeof(double), cudaMemcpyDeviceToDevice, stream_handle));
        if (n_fkj_descs > 0) {
            lccsd_fkj_kernel<<<static_cast<unsigned int>(n_fkj_descs), 64, 0, stream_handle>>>(
                n_fkj_descs, d_fkj_descs.get(), d_Fkj.get());
            CHECK_CUDA(cudaGetLastError());
        }

        plan_T_k_in_ik.launch();
        plan_tmp_ik.launch();
        if (has_fkc_bare && tot_v1 > 0) {
            CHECK_CUDA(cudaMemcpyAsync(d_Fkc.get(), d_Fkc_bare.get(), tot_v1 * sizeof(double),
                                       cudaMemcpyDeviceToDevice, stream_handle));
        }
        plan_Fkc.launch();

        if (tot_fab_s > 0) {
            CHECK_CUDA(cudaMemcpyAsync(d_Fab.get(), d_Fab_bar_ptr, tot_fab_s * sizeof(double),
                                       cudaMemcpyDeviceToDevice, stream_handle));
        }
        plan_Fab.launch();

        if (tot_t1 > 0) {
            CHECK_CUDA(cudaMemsetAsync(d_Fai.get(), 0, tot_t1 * sizeof(double), stream_handle));
        }
        if (n_fai_copy_descs > 0) {
            lccsd_copy_spans_kernel<<<static_cast<unsigned int>(n_fai_copy_descs), 64, 0, stream_handle>>>(
                n_fai_copy_descs, d_fai_copy_descs.get());
            CHECK_CUDA(cudaGetLastError());
        }
        plan_Fai_Fab.launch();
        if (n_diag_descs > 0) {
            lccsd_diag_tn_f_sub_kernel<<<static_cast<unsigned int>(n_diag_descs), 64, 0, stream_handle>>>(
                n_diag_descs, naocc, d_fai_fij_descs.get(), d_diag_lmos.get(), d_T_n.get(), d_Fij_bar.get());
            CHECK_CUDA(cudaGetLastError());
        }

        // Stage 4: Fkj'' (and delta_Fkj = Fkj'' - Fkj for R1 Eq. 88b!)
        CHECK_CUDA(cudaMemsetAsync(d_delta_Fkj.get(), 0, static_cast<size_t>(naocc) * naocc * sizeof(double), stream_handle));
        CHECK_CUDA(cudaMemcpyAsync(d_Fkj_dt.get(), d_Fkj.get(),
                                   static_cast<size_t>(naocc) * naocc * sizeof(double), cudaMemcpyDeviceToDevice, stream_handle));
        for (const auto& ch : fkj_dt_chunks) {
            ch.step1.launch();
            ch.step2.launch();
            lccsd_fkj_dt_reduce_kernel<<<static_cast<unsigned int>(ch.n_dsts), 128, 0, stream_handle>>>(
                ch.n_dsts, ch.d_dsts.get(), ch.d_edges.get(), d_delta_Fkj.get(), d_Fkj_dt.get());
            CHECK_CUDA(cudaGetLastError());
        }

        // Stage 5: Compute R1
        if (tot_t1 > 0) {
            CHECK_CUDA(cudaMemcpyAsync(d_R1, d_Fai.get(), tot_t1 * sizeof(double), cudaMemcpyDeviceToDevice, stream_handle));
        }
        plan_r1_vki.launch();
        plan_r1_tmpc.launch();
        if (tot_ov > 0) {
            CHECK_CUDA(cudaMemcpyAsync(d_ov_tmp1.get(), d_K_mibj_ptr, tot_ov * sizeof(double),
                                       cudaMemcpyDeviceToDevice, stream_handle));
        }
        plan_r1_kkilc.launch();
        plan_r1_bia.launch();
        plan_r1_accum.launch();
        if (n_diag_descs > 0) {
            lccsd_diag_tn_f_sub_kernel<<<static_cast<unsigned int>(n_diag_descs), 64, 0, stream_handle>>>(
                n_diag_descs, naocc, d_r1_a2_descs.get(), d_diag_lmos.get(), d_T_n.get(), d_delta_Fkj.get());
            CHECK_CUDA(cudaGetLastError());
        }
        ev_timer.mark(2, stream_handle);

        // Stage 6: beta + K+A (on GPU, zero D2H!)
        args.state.compute_beta_device(d_T2, p_vv_off, d_beta_ptr, host_q_ptr);
        args.state.compute_K_and_A_device(d_T_n.get(), pair_tn_off, d_T2, p_vv_off, d_KA_ptr, host_q_ptr);
        ev_timer.mark(3, stream_handle);

        // Stage 7 & 8: gamma & delta
        if (tot_vv > 0) {
            CHECK_CUDA(cudaMemsetAsync(d_gamma.get(), 0, tot_vv * sizeof(double), stream_handle));
            CHECK_CUDA(cudaMemsetAsync(d_delta.get(), 0, tot_vv * sizeof(double), stream_handle));
        }
        plan_gamma_83a.launch();
        if (n_gamma_83b > 0) {
            lccsd_gamma_83b_kernel<<<static_cast<unsigned int>(n_gamma_83b), 128, 0, stream_handle>>>(
                n_gamma_83b, d_gamma_83b_descs.get());
            CHECK_CUDA(cudaGetLastError());
        }
        if (tot_ov > 0) {
            CHECK_CUDA(cudaMemsetAsync(d_ov_tmp1.get(), 0, tot_ov * sizeof(double), stream_handle));
        }
        plan_gamma_83c_v1.launch();
        plan_gamma_83c_v2.launch();
        plan_gamma_83c_gemm.launch();
        for (const auto& ch : gamma_83d_chunks) {
            ch.s1.launch();
            ch.s2.launch();
            ch.s3.launch();
            ch.s4.launch();
        }

        plan_delta_84a.launch();
        if (n_delta_84b > 0) {
            lccsd_delta_84b_kernel<<<static_cast<unsigned int>(n_delta_84b), 128, 0, stream_handle>>>(
                n_delta_84b, d_delta_84b_descs.get());
            CHECK_CUDA(cudaGetLastError());
        }
        if (tot_ov > 0) {
            CHECK_CUDA(cudaMemsetAsync(d_ov_tmp1.get(), 0, tot_ov * sizeof(double), stream_handle));
        }
        plan_delta_84c_v1.launch();
        plan_delta_84c_v2.launch();
        plan_delta_84c_gemm.launch();
        for (const auto& ch : delta_84d_chunks) {
            ch.s1.launch();
            ch.s2.launch();
            ch.s3.launch();
            ch.s4.launch();
        }
        ev_timer.mark(4, stream_handle);

        // Stage 9: Compute R2
        if (tot_vv > 0) {
            CHECK_CUDA(cudaMemsetAsync(d_R2, 0, tot_vv * sizeof(double), stream_handle));
            CHECK_CUDA(cudaMemsetAsync(d_Rn2.get(), 0, tot_vv * sizeof(double), stream_handle));
        }
        plan_E_kl.launch();

        // Add K_ij + A_ij into R2
        if (n_sym_descs > 0) {
            lccsd_sym_add_strong_kernel<<<static_cast<unsigned int>(n_sym_descs), 128, 0, stream_handle>>>(
                n_sym_descs, d_sym_ka_descs.get());
            CHECK_CUDA(cudaGetLastError());
        }

        // B_ij & F_bc'' (Phase 7B: 8-stream cuBLAS Tensor-Core engine + CUDA Graph capture!)
        ev_timer.mark(5, stream_handle);
        bf_graph.run(stream_handle, !bf_chunks.empty(), [&]() {
            if (tot_fab_s > 0) {
                CHECK_CUDA(cudaMemcpyAsync(d_Fbc_dt.get(), d_Fab.get(), tot_fab_s * sizeof(double),
                                           cudaMemcpyDeviceToDevice, stream_handle));
                CHECK_CUDA(cudaMemsetAsync(d_B_or_E.get(), 0, tot_fab_s * sizeof(double), stream_handle));
            }
            if (n_bf_mkl_descs > 0) {
                lccsd_pack_bf_mkl_kernel<<<static_cast<unsigned int>(n_bf_mkl_descs), 128, 0, stream_handle>>>(
                    n_bf_mkl_descs, d_bf_mkl_descs.get());
                CHECK_CUDA(cudaGetLastError());
            }
            const double one = 1.0, zero = 0.0;
            for (const auto& ch : bf_chunks) {
                if (semi_direct_bf) {
                    // Step 1a (semi-direct GPU): compute S_u [n_kl, N_u] on the fly via W = S_pao * X_s, S_u = X_u^T * W_u
                    if (ch.S_cols > 0 && nbf > 0) {
                        CHECK_CUDA(cudaMemsetAsync(d_bf_Xchunk, 0,
                                                   static_cast<size_t>(nbf) * static_cast<size_t>(ch.S_cols) * sizeof(double),
                                                   stream_handle));
                        lccsd_bf_scatter_x_rowmajor_kernel<<<static_cast<unsigned int>(ch.n_active_s), 128, 0, stream_handle>>>(
                            ch.n_active_s, ch.S_cols, ch.d_scatter_s.get(), d_bf_Xchunk);
                        CHECK_CUDA(cudaGetLastError());

                        CHECK_CUBLAS(cublasDgemm(
                            bf_streams.main_handle, CUBLAS_OP_N, CUBLAS_OP_N,
                            ch.S_cols, nbf, nbf,
                            &one, d_bf_Xchunk, ch.S_cols, d_S_pao.get(), nbf,
                            &zero, d_bf_Wchunk, ch.S_cols));

                        lccsd_bf_gather_wg_kernel<<<static_cast<unsigned int>(ch.n_edges), 128, 0, stream_handle>>>(
                            ch.n_edges, ch.S_cols, d_bf_Wchunk, ch.d_gather_wg.get());
                        CHECK_CUDA(cudaGetLastError());

                        bf_streams.fork_from(stream_handle);
                        for (size_t lu = 0; lu < ch.u_slabs.size(); ++lu) {
                            const auto& us = ch.u_slabs[lu];
                            if (us.npao_u == 0) continue;
                            cublasHandle_t h = bf_streams.handles[lu % LccsdBfStreams::kN];
                            CHECK_CUBLAS(cublasDgemm(
                                h, CUBLAS_OP_N, CUBLAS_OP_T,
                                us.N_u, us.n_kl, us.npao_u,
                                &one, us.Wg_u_ptr, us.N_u, us.X_u_ptr, us.n_kl,
                                &zero, us.S_u_ptr, us.N_u));
                        }
                        bf_streams.join_to(stream_handle);
                    }
                } else {
                    // Step 1a (full-memory): Gather S(u_kl, ij) from d_S_pno into per-u_kl slabs S_by_u [n_kl, N_u]
                    lccsd_bf_gather_su_kernel<<<static_cast<unsigned int>(ch.n_edges), 128, 0, stream_handle>>>(
                        ch.n_edges, ch.d_edges.get());
                    CHECK_CUDA(cudaGetLastError());
                }

                // Step 1b: W_u [2*n_kl, N_u] = M_u [2*n_kl, n_kl] * S_u [n_kl, N_u] via 8-stream cublasDgemm
                bf_streams.fork_from(stream_handle);
                for (size_t lu = 0; lu < ch.u_slabs.size(); ++lu) {
                    const auto& us = ch.u_slabs[lu];
                    cublasHandle_t h = bf_streams.handles[lu % LccsdBfStreams::kN];
                    CHECK_CUBLAS(cublasDgemm(h, CUBLAS_OP_N, CUBLAS_OP_N,
                                             us.N_u, 2 * us.n_kl, us.n_kl,
                                             &one, us.S_u_ptr, us.N_u, us.M_ptr, us.n_kl,
                                             &zero, us.W_u_ptr, us.N_u));
                }
                bf_streams.join_to(stream_handle);

                // Step 2: Repack S_by_s [K_s, np] (from d_S_pno) & W3_by_s [K_s, 3*np] (fusing beta1/beta2)
                lccsd_bf_repack_s_w3_kernel<<<static_cast<unsigned int>(ch.n_edges), 128, 0, stream_handle>>>(
                    ch.n_edges, ch.d_edges.get());
                CHECK_CUDA(cudaGetLastError());

                // Step 3: C3 [np, 3*np] += S_by_s^T [np, K_s] * W3_by_s [K_s, 3*np] via 8-stream cublasDgemm
                bf_streams.fork_from(stream_handle);
                for (size_t ls = 0; ls < ch.s_slabs.size(); ++ls) {
                    const auto& ss = ch.s_slabs[ls];
                    cublasHandle_t h = bf_streams.handles[ls % LccsdBfStreams::kN];
                    const double beta_c = ss.beta_c;
                    CHECK_CUBLAS(cublasDgemm(h, CUBLAS_OP_N, CUBLAS_OP_T,
                                             3 * ss.np, ss.np, ss.K_s,
                                             &one, ss.W3_s_ptr, 3 * ss.np, ss.S_s_ptr, ss.np,
                                             &beta_c, ss.C3_ptr, 3 * ss.np));
                }
                bf_streams.join_to(stream_handle);
            }
            if (n_bf_unpack > 0) {
                lccsd_bf_unpack_kernel<<<static_cast<unsigned int>(n_bf_unpack), 128, 0, stream_handle>>>(
                    n_bf_unpack, d_bf_unpack_descs.get());
                CHECK_CUDA(cudaGetLastError());
            }
            if (n_sym_descs > 0) {
                lccsd_sym_add_strong_kernel<<<static_cast<unsigned int>(n_sym_descs), 128, 0, stream_handle>>>(
                    n_sym_descs, d_sym_be_descs.get());
                CHECK_CUDA(cudaGetLastError());
            }
        });
        ev_timer.mark(6, stream_handle);

        // E_ij (reuses d_B_or_E)
        plan_E_ij_1.launch();
        plan_E_ij_2.launch();
        if (n_sym_descs > 0) {
            lccsd_sym_add_strong_kernel<<<static_cast<unsigned int>(n_sym_descs), 128, 0, stream_handle>>>(
                n_sym_descs, d_sym_be_descs.get());
            CHECK_CUDA(cudaGetLastError());
        }

        // C_ij
        for (const auto& ch : c_chunks) {
            if (ch.copy_elems > 0) {
                CHECK_CUDA(cudaMemcpyAsync(d_scr2, d_J_ikac_ptr + ch.copy_src_off,
                                           ch.copy_elems * sizeof(double), cudaMemcpyDeviceToDevice, stream_handle));
            }
            ch.s1.launch();
            ch.s2.launch();
            ch.s3.launch();
            ch.s4.launch();
            if (ch.n_c_add > 0) {
                lccsd_add_c_term_kernel<<<static_cast<unsigned int>(ch.n_c_add), 128, 0, stream_handle>>>(
                    ch.n_c_add, ch.d_c_add.get());
                CHECK_CUDA(cudaGetLastError());
            }
        }

        // D_ij
        for (const auto& ch : d_chunks) {
            if (ch.copy_elems > 0) {
                CHECK_CUDA(cudaMemcpyAsync(d_scr2, d_2K_m_J_ptr + ch.copy_src_off,
                                           ch.copy_elems * sizeof(double), cudaMemcpyDeviceToDevice, stream_handle));
            }
            ch.s1.launch();
            ch.s2.launch();
            ch.s3.launch();
            ch.s4.launch();
        }

        // G_ij
        for (const auto& ch : g_chunks) {
            ch.s1.launch();
            ch.s2.launch();
        }

        // Final R2 symmetrization: R2[ij] += Rn2[ij] + Rn2[ji]^T for strong pairs
        if (n_r2_fin > 0) {
            lccsd_finish_r2_kernel<<<static_cast<unsigned int>(n_r2_fin), 128, 0, stream_handle>>>(
                n_r2_fin, d_r2_fin_descs.get());
            CHECK_CUDA(cudaGetLastError());
        }
        ev_timer.mark(7, stream_handle);

        // Stage 10: RMS + Jacobi + GPU Pulay DIIS + U2 + T_n + Energy!
        lccsd_rms_kernel<<<static_cast<unsigned int>(naocc + n_lmo_pairs), 128, 0, stream_handle>>>(
            naocc + n_lmo_pairs, d_rms_descs.get(), d_rms_out.get());
        CHECK_CUDA(cudaGetLastError());
        CHECK_CUDA(cudaMemcpyAsync(h_rms.data(), d_rms_out.get(),
                                   static_cast<size_t>(naocc + n_lmo_pairs) * sizeof(double),
                                   cudaMemcpyDeviceToHost, stream_handle));

        // Jacobi update
        lccsd_jacobi_t1_kernel<<<static_cast<unsigned int>(naocc), 64, 0, stream_handle>>>(
            naocc, d_jac_t1_descs.get());
        CHECK_CUDA(cudaGetLastError());
        lccsd_jacobi_t2_kernel<<<static_cast<unsigned int>(n_lmo_pairs), 128, 0, stream_handle>>>(
            n_lmo_pairs, d_jac_t2_descs.get());
        CHECK_CUDA(cudaGetLastError());

        // GPU Pulay DIIS
        if (max_diis >= 2 && n_diis > 0) {
            int slot = 0;
            if (diis_count < max_diis) {
                slot = diis_count++;
                diis_T[slot].ensure(n_diis, "LCCSD DIIS T");
                diis_R[slot].ensure(n_diis, "LCCSD DIIS R");
            } else {
                // RemovalPolicy::LargestError
                double max_err = -1.0;
                for (int k = 0; k < max_diis; ++k) {
                    if (diis_B[k][k] > max_err) {
                        max_err = diis_B[k][k];
                        slot = k;
                    }
                }
            }
            CHECK_CUDA(cudaMemcpyAsync(diis_T[slot].get(), d_T_vec.get(), n_diis * sizeof(double),
                                       cudaMemcpyDeviceToDevice, stream_handle));
            CHECK_CUDA(cudaMemcpyAsync(diis_R[slot].get(), d_R_vec.get(), n_diis * sizeof(double),
                                       cudaMemcpyDeviceToDevice, stream_handle));

            for (int k = 0; k < diis_count; ++k) {
                double dot_val = 0.0;
                CHECK_CUBLAS(cublasDdot(cublas_handle, static_cast<int>(n_diis),
                                        diis_R[slot].get(), 1, diis_R[k].get(), 1, &dot_val));
                diis_B[slot][k] = dot_val;
                diis_B[k][slot] = dot_val;
            }
            std::vector<double> c;
            if (diis_count >= 2 && lccsd_solve_pulay_diis(diis_B, diis_count, c)) {
                CHECK_CUDA(cudaMemsetAsync(d_T_vec.get(), 0, n_diis * sizeof(double), stream_handle));
                for (int k = 0; k < diis_count; ++k) {
                    const double ck = c[k];
                    if (ck != 0.0) {
                        CHECK_CUBLAS(cublasDaxpy(cublas_handle, static_cast<int>(n_diis), &ck,
                                                 diis_T[k].get(), 1, d_T_vec.get(), 1));
                    }
                }
            }
        }

        // Update U2 and T_n (T_n is used BOTH for energy below AND for next iteration!)
        lccsd_form_u2_kernel<<<static_cast<unsigned int>(n_lmo_pairs), 128, 0, stream_handle>>>(
            n_lmo_pairs, d_u2_descs.get());
        CHECK_CUDA(cudaGetLastError());
        plan_T_n.launch();

        // Compute LCCSD pair energies
        lccsd_energy_kernel<<<static_cast<unsigned int>(n_lmo_pairs), 128, 0, stream_handle>>>(
            n_lmo_pairs, d_ene_descs.get(), d_e_pair.get());
        CHECK_CUDA(cudaGetLastError());
        CHECK_CUDA(cudaMemcpyAsync(h_epair.data(), d_e_pair.get(),
                                   static_cast<size_t>(n_lmo_pairs) * sizeof(double),
                                   cudaMemcpyDeviceToHost, stream_handle));
        ev_timer.mark(8, stream_handle);
        CHECK_CUDA(cudaStreamSynchronize(stream_handle));

        t_q_s += ev_timer.secs(0, 1) + ev_timer.secs(2, 3);
        t_fock_r1_s += ev_timer.secs(1, 2);
        t_gd_s += ev_timer.secs(3, 4);
        t_bf_s += ev_timer.secs(5, 6);
        t_cdeg_s += ev_timer.secs(4, 5) + ev_timer.secs(6, 7);
        t_upd_s += ev_timer.secs(7, 8);

        e_prev = e_curr;
        e_curr = 0.0;
        e_weak = 0.0;
        if (has_fkc_bare && tot_t1 > 0) {
            double e_singles_fia = 0.0;
            CHECK_CUBLAS(cublasDdot(cublas_handle, static_cast<int>(tot_t1),
                                    d_Fia_diag.get(), 1, d_T1, 1, &e_singles_fia));
            e_curr += 2.0 * e_singles_fia;
        }
        for (int ij = 0; ij < n_lmo_pairs; ++ij) {
            e_curr += h_epair[ij];
            if (pair_is_weak[ij]) e_weak += h_epair[ij];
        }
        const double r_curr1 = *std::max_element(h_rms.begin(), h_rms.begin() + naocc);
        const double r_curr2 = *std::max_element(h_rms.begin() + naocc, h_rms.end());
        r_converged = (std::fabs(r_curr1) < r_conv) && (std::fabs(r_curr2) < r_conv);
        e_converged = (std::fabs(e_curr - e_prev) < e_conv);

        std::time_t time_stop = std::time(nullptr);
        (void)it0;

        outfile->Printf("  @LCCSD iter %3d: %16.12f %10.3e %10.3e %10.3e %8d\n",
                        iteration, e_curr, e_curr - e_prev, r_curr1, r_curr2,
                        static_cast<int>(time_stop - time_start));

        iteration++;
        if (iteration > max_iteration + 1) {
            throw PSIEXCEPTION("Maximum DLPNO iterations exceeded.");
        }
    }

    // 6. Copy final converged T_ia_, T_iajb_, Tt_iajb_ back to host once for print_results() / triples.cc.
    auto td2h0 = clock::now();
    std::vector<double> h_T_final(n_diis), h_U_final(tot_vv);
    if (n_diis > 0) {
        CHECK_CUDA(cudaMemcpyAsync(h_T_final.data(), d_T_vec.get(), n_diis * sizeof(double),
                                   cudaMemcpyDeviceToHost, stream_handle));
    }
    if (tot_vv > 0) {
        CHECK_CUDA(cudaMemcpyAsync(h_U_final.data(), d_U2.get(), tot_vv * sizeof(double),
                                   cudaMemcpyDeviceToHost, stream_handle));
    }
    CHECK_CUDA(cudaStreamSynchronize(stream_handle));

    args.T_ia.resize(naocc);
#pragma omp parallel for schedule(static)
    for (int i = 0; i < naocc; ++i) {
        const int ii = args.i_j_to_ij[i][i];
        const int np = args.n_pno[ii];
        args.T_ia[i] = std::make_shared<Matrix>(np, 1);
        if (np > 0) {
            std::memcpy(args.T_ia[i]->pointer()[0], h_T_final.data() + i_t1_off[i],
                        static_cast<size_t>(np) * sizeof(double));
        }
    }
#pragma omp parallel for schedule(static)
    for (int ij = 0; ij < n_lmo_pairs; ++ij) {
        const int np = args.n_pno[ij];
        const size_t el = static_cast<size_t>(np) * static_cast<size_t>(np);
        args.T_iajb[ij] = std::make_shared<Matrix>(np, np);
        args.Tt_iajb[ij] = std::make_shared<Matrix>(np, np);
        if (el > 0) {
            std::memcpy(args.T_iajb[ij]->pointer()[0], h_T_final.data() + tot_t1 + p_vv_off[ij], el * sizeof(double));
            std::memcpy(args.Tt_iajb[ij]->pointer()[0], h_U_final.data() + p_vv_off[ij], el * sizeof(double));
        }
    }
    const double t_d2h_s = secs_since(td2h0);

    args.e_lccsd = e_curr - e_weak;
    args.de_weak = e_weak;

    if (use_dev_ovl) {
        args.state.clear_attached_overlaps();
    }
    if (use_dev_ints) {
        args.state.clear_device_integrals();
    }

    const std::string q_mode_str = args.state.q_mode_string();
    outfile->Printf(
        "\n    cuEST GPU-Resident LCCSD summary (%d iters, Q=%s, ints=%s, S_pno=%.1f MiB (%s%s), fixed=%.1f MiB, edge_scr=%.1f MiB, bf_chunks=%zu, bf_graph=%s):\n"
        "      setup=%.3fs, Q_terms=%.3fs, fock+Fkj+R1=%.3fs, gamma+delta=%.3fs, BF=%.3fs, CDEG=%.3fs, upd+diis+E=%.3fs, final_d2h=%.3fs\n\n",
        iteration - 1,
        q_mode_str.c_str(),
        use_dev_ints ? "zero-copy" : "uploaded",
        static_cast<double>(tot_ovl * sizeof(double)) / (1024.0 * 1024.0),
        use_dev_ovl ? "zero-copy" : "uploaded",
        semi_direct_bf ? ", semi-direct BF" : "",
        static_cast<double>(solver_fixed_bytes) / (1024.0 * 1024.0),
        static_cast<double>(edge_pool_doubles * sizeof(double)) / (1024.0 * 1024.0),
        bf_chunks.size(),
        bf_graph.exec ? "on" : "off",
        t_setup_s, t_q_s, t_fock_r1_s, t_gd_s, t_bf_s, t_cdeg_s, t_upd_s, t_d2h_s);

    return true;
}

}  // namespace dlpno
}  // namespace psi

#endif  // USING_cuEST
