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
#include <numeric>
#include <sstream>
#include <tuple>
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
    T* release_raw() noexcept {
        T* p = ptr_;
        ptr_ = nullptr;
        count_ = 0;
        return p;
    }
};

struct GpuOvlUnpackDesc {
    size_t dst_off;
    size_t src_off;
    int n_d;
    int n_s;
};

__global__ void unpack_s_batch_col_to_row_kernel(
    int n_edges,
    const GpuOvlUnpackDesc* __restrict__ descs,
    const double* __restrict__ d_S_batch,
    double* __restrict__ d_S_pno_flat) {
    const int ei = blockIdx.x;
    if (ei >= n_edges) return;
    const GpuOvlUnpackDesc d = descs[ei];
    const int total = d.n_d * d.n_s;
    const double* src = d_S_batch + d.src_off;
    double* dst = d_S_pno_flat + d.dst_off;
    for (int t = threadIdx.x; t < total; t += blockDim.x) {
        const int r = t / d.n_s;
        const int c = t - r * d.n_s;
        dst[t] = src[static_cast<size_t>(c) * d.n_d + r];
    }
}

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

struct GatherColEdgeDesc {
    int pao_off_u;
    int npao_u;
    int col_off_v;
    int n_s;
    size_t w_col_dst_off;
};

struct ScaleEdgeDesc {
    size_t m_off;
    int n_elems;
    double weight;
};

struct TileWorkItem {
    int item_idx;
    uint16_t tm;  // m0 = tm * TILE
    uint16_t tn;  // n0 = tn * TILE
};

constexpr int kTileSizes[3] = {16, 24, 32};

// Pick tile size T in {16, 24, 32} (returns index 0, 1, 2) minimizing a compute + memory-traffic
// cost model proportional to padded tile area weighted by {15, 11, 9} (reflecting 1.0/1.5/2.0
// FMA/smem_load arithmetic intensity and 2x/1.33x/1x global traffic).
inline int pick_tile_idx(int M, int N) {
    static constexpr int kTileWeights[3] = {15, 11, 9};
    int best_idx = 0;
    int64_t best_cost = std::numeric_limits<int64_t>::max();
    for (int idx = 0; idx < 3; ++idx) {
        const int T = kTileSizes[idx];
        const int64_t pm = static_cast<int64_t>((M + T - 1) / T) * T;
        const int64_t pn = static_cast<int64_t>((N + T - 1) / T) * T;
        const int64_t cost = pm * pn * kTileWeights[idx];
        if (cost <= best_cost) {
            best_cost = cost;
            best_idx = idx;
        }
    }
    return best_idx;
}

struct OvlSliceMeta {
    const double* X;  // col-major [n_d, npao_u], ld = n_d
    const double* W;  // col-major [npao_u, k_sub], ld = npao_u
    double* S;        // col-major [n_d, k_sub], ld = n_d
    int n_d;
    int k_sub;
    int npao_u;
};

struct Step1EdgeMeta {
    const double* S;  // col-major [n_d, n_s], ld = n_d
    const double* T;  // row-major [n_s, n_s] (= col-major T^T, ld = n_s)
    double* M;        // col-major [n_d, n_s], ld = n_d
    int n_d;
    int n_s;
    double weight;
};

struct Step2SliceMeta {
    const double* M;  // col-major [n_d, k_sub], ld = n_d
    const double* S;  // col-major [n_d, k_sub], ld = n_d
    double* R;        // col-major [n_d, n_d], ld = n_d
    int n_d;
    int k_sub;
};

struct UniquePairDeviceDesc {
    size_t u_mat_off;
    size_t all_ij_off;
    size_t all_ji_off;
    int e_off;
    int np;
    int is_diag;         // 1 for i == j, 0 for i < j
    double f_ii_jj;
    double weight;       // 1.0 for i == j, 2.0 for i < j
    double sqrt_weight;  // 1.0 for i == j, sqrt(2.0) for i < j
};

// Scatter compact X_pno[v] (row-major [npao, np]) into zeroed col-major d_X_chunk ([nbf, chunk_cols], ld=nbf).
__global__ void scatter_pno_to_full_colmajor_kernel(
    int n_pairs,
    int nbf,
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
        d_X_chunk[static_cast<size_t>(d.col_off + b) * static_cast<size_t>(nbf) + global_pao] =
            d_X_pno[d.x_off + t];
    }
}

// Coalesced gather of col-major W_chunk[nbf, chunk_cols] -> col-major W_gathered[npao_u, n_s] per edge,
// packed contiguously across each dst_u's edges to form [npao_u, K_sub] for fused dst_u GEMMs.
__global__ void gather_w_colmajor_for_edges_kernel(
    int n_edges,
    int nbf,
    const GatherColEdgeDesc* __restrict__ descs,
    const int* __restrict__ pao_idx,
    const double* __restrict__ d_W_chunk,
    double* __restrict__ d_W_gathered) {
    const int e = blockIdx.x;
    if (e >= n_edges) return;

    const GatherColEdgeDesc d = descs[e];
    const int total = d.npao_u * d.n_s;
    for (int t = threadIdx.x; t < total; t += blockDim.x) {
        const int p = t % d.npao_u;
        const int b = t / d.npao_u;
        const int global_pao = pao_idx[d.pao_off_u + p];
        d_W_gathered[d.w_col_dst_off + t] =
            d_W_chunk[static_cast<size_t>(d.col_off_v + b) * static_cast<size_t>(nbf) + global_pao];
    }
}

// Scale each edge's M_e block in d_M_scratch by its Fock coupling weight (-F_lmo) before fused Step-2 GEMM.
__global__ void scale_m_edges_kernel(
    int n_edges,
    const ScaleEdgeDesc* __restrict__ descs,
    double* __restrict__ d_M_scratch) {
    const int e = blockIdx.x;
    if (e >= n_edges) return;

    const ScaleEdgeDesc d = descs[e];
    double* ptr = d_M_scratch + d.m_off;
    const double w = d.weight;
    for (int t = threadIdx.x; t < d.n_elems; t += blockDim.x) {
        ptr[t] *= w;
    }
}

// Unified tiled Overlap GEMM (64 threads = 8x8 with R x R register tile, TILE = 8*R):
//   S[n_d, k_sub] = X[n_d, npao_u] * W[npao_u, k_sub] (all col-major).
// Instantiated for (R=2, BK=16) -> 16x16, (R=3, BK=16) -> 24x24, (R=4, BK=8) -> 32x32.
// S_PAD = (BK == 8) ? 2 : 1 gives zero shared-memory bank conflicts for both loads and FMA reads.
template <int R, int BK>
__global__ void __launch_bounds__(64, 12) ovl_tiled_kernel(
    int n_tiles,
    const OvlSliceMeta* __restrict__ metas,
    const TileWorkItem* __restrict__ tiles) {
    constexpr int TILE = 8 * R;
    constexpr int S_PAD = (BK == 8) ? 2 : 1;
    constexpr int NLOADS = (TILE * BK) / 64;
    static_assert((TILE * BK) % 64 == 0, "TILE * BK must be divisible by 64");
    static_assert((BK & (BK - 1)) == 0, "BK must be a power of 2");

    const int bid = blockIdx.x;
    if (bid >= n_tiles) return;

    const TileWorkItem tw = tiles[bid];
    const OvlSliceMeta d = metas[tw.item_idx];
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

    const int M = d.n_d;
    const int N = d.k_sub;
    const int K = d.npao_u;

    for (int k0 = 0; k0 < K; k0 += BK) {
#pragma unroll
        for (int p = 0; p < NLOADS; ++p) {
            const int idx = tid + p * 64;
            const int ii = idx % TILE;
            const int kk = idx / TILE;
            const int gr = m0 + ii;
            const int gk = k0 + kk;
            sA[kk][ii] = (gr < M && gk < K) ? d.X[gr + static_cast<size_t>(gk) * M] : 0.0;

            const int tk = idx & (BK - 1);
            const int tj = idx / BK;
            const int gc = n0 + tj;
            const int gk_b = k0 + tk;
            sB[tk][tj] = (gc < N && gk_b < K) ? d.W[gk_b + static_cast<size_t>(gc) * K] : 0.0;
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
                for (int jc = 0; jc < R; ++jc) {
#pragma unroll
                    for (int ir = 0; ir < R; ++ir) {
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
                for (int jc = 0; jc < R; ++jc) {
#pragma unroll
                    for (int ir = 0; ir < R; ++ir) {
                        acc[ir][jc] = fma(a[ir], b[jc], acc[ir][jc]);
                    }
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int jc = 0; jc < R; ++jc) {
        const int c = n0 + ty + jc * 8;
        if (c < N) {
#pragma unroll
            for (int ir = 0; ir < R; ++ir) {
                const int r = m0 + tx + ir * 8;
                if (r < M) {
                    d.S[r + static_cast<size_t>(c) * M] = acc[ir][jc];
                }
            }
        }
    }
}

// Unified tiled fused LMP2 Step 1 + weight scaling:
//   M_e[n_d, n_s] = weight_e * S_e[n_d, n_s] * T_src^T[n_s, n_s] (S, M col-major; T row-major).
template <int R, int BK>
__global__ void __launch_bounds__(64, 12) lmp2_step1_tiled_kernel(
    int n_tiles,
    const Step1EdgeMeta* __restrict__ metas,
    const TileWorkItem* __restrict__ tiles) {
    constexpr int TILE = 8 * R;
    constexpr int S_PAD = (BK == 8) ? 2 : 1;
    constexpr int NLOADS = (TILE * BK) / 64;
    static_assert((TILE * BK) % 64 == 0, "TILE * BK must be divisible by 64");
    static_assert((BK & (BK - 1)) == 0, "BK must be a power of 2");

    const int bid = blockIdx.x;
    if (bid >= n_tiles) return;

    const TileWorkItem tw = tiles[bid];
    const Step1EdgeMeta d = metas[tw.item_idx];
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

    const int M = d.n_d;
    const int N = d.n_s;

    for (int k0 = 0; k0 < N; k0 += BK) {
#pragma unroll
        for (int p = 0; p < NLOADS; ++p) {
            const int idx = tid + p * 64;
            const int ii = idx % TILE;
            const int kk = idx / TILE;
            const int gr = m0 + ii;
            const int gk = k0 + kk;
            sA[kk][ii] = (gr < M && gk < N) ? d.S[gr + static_cast<size_t>(gk) * M] : 0.0;

            // T is row-major [N, N], so T^T(gk_b, gc) = T[gc * N + gk_b] -> coalesced in tk!
            const int tk = idx & (BK - 1);
            const int tj = idx / BK;
            const int gc = n0 + tj;
            const int gk_b = k0 + tk;
            sB[tk][tj] = (gc < N && gk_b < N) ? d.T[static_cast<size_t>(gc) * N + gk_b] : 0.0;
        }
        __syncthreads();

        const int klim = (k0 + BK <= N) ? BK : (N - k0);
        if (klim == BK) {
#pragma unroll
            for (int kk = 0; kk < BK; ++kk) {
                double a[R], b[R];
#pragma unroll
                for (int ir = 0; ir < R; ++ir) a[ir] = sA[kk][tx + ir * 8];
#pragma unroll
                for (int jc = 0; jc < R; ++jc) b[jc] = sB[kk][ty + jc * 8];
#pragma unroll
                for (int jc = 0; jc < R; ++jc) {
#pragma unroll
                    for (int ir = 0; ir < R; ++ir) {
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
                for (int jc = 0; jc < R; ++jc) {
#pragma unroll
                    for (int ir = 0; ir < R; ++ir) {
                        acc[ir][jc] = fma(a[ir], b[jc], acc[ir][jc]);
                    }
                }
            }
        }
        __syncthreads();
    }

    const double w = d.weight;
#pragma unroll
    for (int jc = 0; jc < R; ++jc) {
        const int c = n0 + ty + jc * 8;
        if (c < N) {
#pragma unroll
            for (int ir = 0; ir < R; ++ir) {
                const int r = m0 + tx + ir * 8;
                if (r < M) {
                    d.M[r + static_cast<size_t>(c) * M] = w * acc[ir][jc];
                }
            }
        }
    }
}

// Unified tiled fused LMP2 Step 2 + Reduction:
//   R_u[n_d, n_d] += M_slice[n_d, k_sub] * S_slice^T[k_sub, n_d] (all col-major, beta = 1.0).
template <int R, int BK>
__global__ void __launch_bounds__(64, 12) lmp2_step2_tiled_kernel(
    int n_tiles,
    const Step2SliceMeta* __restrict__ metas,
    const TileWorkItem* __restrict__ tiles) {
    constexpr int TILE = 8 * R;
    constexpr int S_PAD = (BK == 8) ? 2 : 1;
    constexpr int NLOADS = (TILE * BK) / 64;
    static_assert((TILE * BK) % 64 == 0, "TILE * BK must be divisible by 64");
    static_assert((BK & (BK - 1)) == 0, "BK must be a power of 2");

    const int bid = blockIdx.x;
    if (bid >= n_tiles) return;

    const TileWorkItem tw = tiles[bid];
    const Step2SliceMeta d = metas[tw.item_idx];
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

    const int M = d.n_d;
    const int K = d.k_sub;

    for (int k0 = 0; k0 < K; k0 += BK) {
#pragma unroll
        for (int p = 0; p < NLOADS; ++p) {
            const int idx = tid + p * 64;
            const int ii = idx % TILE;
            const int kk = idx / TILE;
            const int gk = k0 + kk;
            const int gr = m0 + ii;
            const int gc = n0 + ii;
            sA[kk][ii] = (gr < M && gk < K) ? d.M[gr + static_cast<size_t>(gk) * M] : 0.0;
            sB[kk][ii] = (gc < M && gk < K) ? d.S[gc + static_cast<size_t>(gk) * M] : 0.0;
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
                for (int jc = 0; jc < R; ++jc) {
#pragma unroll
                    for (int ir = 0; ir < R; ++ir) {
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
                for (int jc = 0; jc < R; ++jc) {
#pragma unroll
                    for (int ir = 0; ir < R; ++ir) {
                        acc[ir][jc] = fma(a[ir], b[jc], acc[ir][jc]);
                    }
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int jc = 0; jc < R; ++jc) {
        const int c = n0 + ty + jc * 8;
        if (c < M) {
#pragma unroll
            for (int ir = 0; ir < R; ++ir) {
                const int r = m0 + tx + ir * 8;
                if (r < M) {
                    d.R[r + static_cast<size_t>(c) * M] += acc[ir][jc];
                }
            }
        }
    }
}

void launch_ovl_tiled(int ti, int n_tiles, const OvlSliceMeta* metas, const TileWorkItem* tiles) {
    if (n_tiles <= 0) return;
    if (ti == 0) {
        ovl_tiled_kernel<2, 16><<<static_cast<unsigned int>(n_tiles), 64, 0, stream_handle>>>(n_tiles, metas, tiles);
    } else if (ti == 1) {
        ovl_tiled_kernel<3, 16><<<static_cast<unsigned int>(n_tiles), 64, 0, stream_handle>>>(n_tiles, metas, tiles);
    } else {
        ovl_tiled_kernel<4, 8><<<static_cast<unsigned int>(n_tiles), 64, 0, stream_handle>>>(n_tiles, metas, tiles);
    }
    CHECK_CUDA(cudaGetLastError());
}

void launch_step1_tiled(int ti, int n_tiles, const Step1EdgeMeta* metas, const TileWorkItem* tiles) {
    if (n_tiles <= 0) return;
    if (ti == 0) {
        lmp2_step1_tiled_kernel<2, 16><<<static_cast<unsigned int>(n_tiles), 64, 0, stream_handle>>>(n_tiles, metas, tiles);
    } else if (ti == 1) {
        lmp2_step1_tiled_kernel<3, 16><<<static_cast<unsigned int>(n_tiles), 64, 0, stream_handle>>>(n_tiles, metas, tiles);
    } else {
        lmp2_step1_tiled_kernel<4, 8><<<static_cast<unsigned int>(n_tiles), 64, 0, stream_handle>>>(n_tiles, metas, tiles);
    }
    CHECK_CUDA(cudaGetLastError());
}

void launch_step2_tiled(int ti, int n_tiles, const Step2SliceMeta* metas, const TileWorkItem* tiles) {
    if (n_tiles <= 0) return;
    if (ti == 0) {
        lmp2_step2_tiled_kernel<2, 16><<<static_cast<unsigned int>(n_tiles), 64, 0, stream_handle>>>(n_tiles, metas, tiles);
    } else if (ti == 1) {
        lmp2_step2_tiled_kernel<3, 16><<<static_cast<unsigned int>(n_tiles), 64, 0, stream_handle>>>(n_tiles, metas, tiles);
    } else {
        lmp2_step2_tiled_kernel<4, 8><<<static_cast<unsigned int>(n_tiles), 64, 0, stream_handle>>>(n_tiles, metas, tiles);
    }
    CHECK_CUDA(cudaGetLastError());
}

// Finalize R_u after fused Step-2 off-diagonal accumulation:
//   i < j:  R_u[a,b] += K_u[a,b] + (e_u[a] + e_u[b] - f_ii_jj) * T_u[a,b]
//   i == j: R_u[a,b]  = K_u[a,b] + (e_u[a] + e_u[b] - f_ii_jj) * T_u[a,b] + R_off[a,b] + R_off[b,a]
//           (upper-triangle thread ownership avoids any read/write race on (a,b)/(b,a)).
__global__ void finalize_residual_kernel(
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
    const size_t base = p.u_mat_off;

    if (!p.is_diag) {
        for (int t = threadIdx.x; t < n2; t += blockDim.x) {
            const int a = t / np;
            const int b = t - a * np;
            const double diag = d_e_u[p.e_off + a] + d_e_u[p.e_off + b] - p.f_ii_jj;
            d_R_u[base + t] += d_K_u[base + t] + diag * d_T_u[base + t];
        }
    } else {
        for (int t = threadIdx.x; t < n2; t += blockDim.x) {
            const int a = t / np;
            const int b = t - a * np;
            if (a > b) continue;
            const size_t off_ab = base + static_cast<size_t>(a) * np + b;
            const size_t off_ba = base + static_cast<size_t>(b) * np + a;
            const double diag = d_e_u[p.e_off + a] + d_e_u[p.e_off + b] - p.f_ii_jj;
            const double r_sym = d_R_u[off_ab] + d_R_u[off_ba];
            d_R_u[off_ab] = d_K_u[off_ab] + diag * d_T_u[off_ab] + r_sym;
            if (a < b) {
                d_R_u[off_ba] = d_K_u[off_ba] + diag * d_T_u[off_ba] + r_sym;
            }
        }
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

// Coalesced row gather from row-major d_C_lmo[nbf, naocc] and d_C_pao[nbf, npao]
// into packed block coefficient rows indexed by d_bf_map[0..total_bf_entries-1].
__global__ void gather_doi_c_rows_kernel(
    int total_bf_entries,
    int naocc,
    int npao,
    const int* __restrict__ d_bf_map,
    const double* __restrict__ d_C_lmo,
    const double* __restrict__ d_C_pao,
    double* __restrict__ d_c_lmo_blk,
    double* __restrict__ d_c_pao_blk) {
    const int k = blockIdx.x;
    if (k >= total_bf_entries) return;

    const int g = d_bf_map[k];
    const double* src_lmo = d_C_lmo + static_cast<size_t>(g) * static_cast<size_t>(naocc);
    double* dst_lmo = d_c_lmo_blk + static_cast<size_t>(k) * static_cast<size_t>(naocc);
    for (int i = threadIdx.x; i < naocc; i += blockDim.x) {
        dst_lmo[i] = src_lmo[i];
    }

    const double* src_pao = d_C_pao + static_cast<size_t>(g) * static_cast<size_t>(npao);
    double* dst_pao = d_c_pao_blk + static_cast<size_t>(k) * static_cast<size_t>(npao);
    for (int u = threadIdx.x; u < npao; u += blockDim.x) {
        dst_pao[u] = src_pao[u];
    }
}

// Fused in-place squaring of row-major phi_mo[chunk_pts, ncol] and optional point-weight scaling.
__global__ void square_and_weight_doi_kernel(
    size_t total_elems,
    int ncol,
    const double* __restrict__ d_w,
    double* __restrict__ d_phi_mo,
    double* __restrict__ d_phi_mo_w) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_elems) return;

    const double v = d_phi_mo[idx];
    const double v2 = v * v;
    d_phi_mo[idx] = v2;
    if (d_phi_mo_w != nullptr) {
        const size_t p = idx / static_cast<size_t>(ncol);
        d_phi_mo_w[idx] = v2 * d_w[p];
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
    // Every edge in dst_u-contiguous layout corresponds to one unique (dst_u, src_u) overlap block
    // (diagonal pairs i==j emit only ik and symmetrize R_off + R_off^T in finalize_residual_kernel).
    // Within each dst_u, edges are sorted by src_u ascending so S_u is stored as a single contiguous
    // col-major [n_d, K_u] matrix in d_S_pno (or h_S_pno).
    struct EdgeSpec {
        int dst_u;
        int src_ij;
        int src_u;
        int n_d;
        int n_s;
        int u_col_off;  // column offset inside S_u [n_d, K_u]
        size_t s_off;   // element offset in d_S_pno / h_S_pno
        double weight;
    };

    int n_lmo_pairs = 0;
    int n_upairs = 0;
    std::vector<int> unique_pairs;    // u -> ij (i <= j, n_pno > 0)
    std::vector<int> pair_to_upair;   // ij -> u (or -1)

    std::vector<int> u_edge_start;    // [n_upairs]
    std::vector<int> u_edge_end;      // [n_upairs]
    std::vector<int> u_K;             // [n_upairs] total cols in S_u
    std::vector<size_t> u_s_off;      // [n_upairs] element offset of S_u in d_S_pno / h_S_pno
    std::vector<EdgeSpec> edges;      // grouped by dst_u, sorted by src_u within each dst_u
    size_t total_ovl_elems = 0;

    bool overlaps_resident = false;
    GpuBuf<double> d_S_pno;           // col-major [n_d, K_u] per u when overlaps_resident == true
    std::vector<double> h_S_pno;      // col-major [n_d, K_u] per u when overlaps_resident == false

    size_t budget_at_ovl = 0;
    bool initialized = false;

    void reset() noexcept {
        d_S_pno.reset();
        h_S_pno.clear();
        h_S_pno.shrink_to_fit();
        unique_pairs.clear();
        pair_to_upair.clear();
        u_edge_start.clear();
        u_edge_end.clear();
        u_K.clear();
        u_s_off.clear();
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
        const int i = ij_to_i_j[ij].first;
        const int j = ij_to_i_j[ij].second;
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

    // 2. Enumerate unique coupling edges grouped by dst_u, sorted by src_u ascending within each dst_u.
    impl_->u_edge_start.assign(n_upairs, 0);
    impl_->u_edge_end.assign(n_upairs, 0);
    impl_->u_K.assign(n_upairs, 0);
    impl_->u_s_off.assign(n_upairs, 0);
    std::vector<int> src_has_edges(n_upairs, 0);

    impl_->edges.reserve(static_cast<size_t>(n_upairs) * 32);
    for (int u = 0; u < n_upairs; ++u) {
        const int ij = impl_->unique_pairs[u];
        const int i = ij_to_i_j[ij].first;
        const int j = ij_to_i_j[ij].second;
        const int n_d = n_pno[ij];

        impl_->u_edge_start[u] = static_cast<int>(impl_->edges.size());
        impl_->u_s_off[u] = impl_->total_ovl_elems;

        if (i < j) {
            for (int k = 0; k < naocc; ++k) {
                const int kj = i_j_to_ij[k][j];
                if (kj != -1 && i != k && std::fabs(F_lmo->get(i, k)) > f_cut && n_pno[kj] > 0) {
                    const int src_u = impl_->pair_to_upair[kj];
                    impl_->edges.push_back({u, kj, src_u, n_d, n_pno[kj], 0, 0, -F_lmo->get(i, k)});
                    src_has_edges[src_u] = 1;
                }
                const int ik = i_j_to_ij[i][k];
                if (ik != -1 && j != k && std::fabs(F_lmo->get(k, j)) > f_cut && n_pno[ik] > 0) {
                    const int src_u = impl_->pair_to_upair[ik];
                    impl_->edges.push_back({u, ik, src_u, n_d, n_pno[ik], 0, 0, -F_lmo->get(k, j)});
                    src_has_edges[src_u] = 1;
                }
            }
        } else {
            // Diagonal pair (i == j): emit only ik (kj = ji(ik) has identical S and transposed T -> symmetrized in LMP2).
            for (int k = 0; k < naocc; ++k) {
                const int ik = i_j_to_ij[i][k];
                if (ik != -1 && i != k && std::fabs(F_lmo->get(k, i)) > f_cut && n_pno[ik] > 0) {
                    const int src_u = impl_->pair_to_upair[ik];
                    impl_->edges.push_back({u, ik, src_u, n_d, n_pno[ik], 0, 0, -F_lmo->get(k, i)});
                    src_has_edges[src_u] = 1;
                }
            }
        }

        const int eb = impl_->u_edge_start[u];
        const int ee = static_cast<int>(impl_->edges.size());
        impl_->u_edge_end[u] = ee;

        std::sort(impl_->edges.begin() + eb, impl_->edges.begin() + ee,
                  [](const Impl::EdgeSpec& a, const Impl::EdgeSpec& b) {
                      return std::make_pair(a.src_u, a.src_ij) < std::make_pair(b.src_u, b.src_ij);
                  });

        int col_cur = 0;
        for (int e = eb; e < ee; ++e) {
            impl_->edges[e].u_col_off = col_cur;
            impl_->edges[e].s_off = impl_->u_s_off[u] + static_cast<size_t>(col_cur) * static_cast<size_t>(n_d);
            col_cur += impl_->edges[e].n_s;
        }
        impl_->u_K[u] = col_cur;
        impl_->total_ovl_elems += static_cast<size_t>(n_d) * static_cast<size_t>(col_cur);
    }

    // 3. Determine GPU memory budget and whether d_S_pno stays resident on GPU or streams from host.
    size_t free_bytes = 0;
    const size_t budget = compute_gpu_budget(options, &free_bytes);
    impl_->budget_at_ovl = budget;

    if (impl_->edges.empty()) {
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

    const size_t used_now = s_pao_bytes + x_compact_bytes + (impl_->overlaps_resident ? s_pno_bytes : 0);
    const size_t rem_ovl = (budget > used_now) ? (budget - used_now) : 0;
    const size_t w_chunk_budget = std::min<size_t>(512ULL << 20, rem_ovl / 2);
    const size_t max_chunk_cols =
        std::max<size_t>(static_cast<size_t>(max_np),
                         w_chunk_budget / std::max<size_t>(1, 2 * static_cast<size_t>(nbf) * sizeof(double)));
    const size_t edge_scratch_budget =
        std::max<size_t>(static_cast<size_t>(max_npao) * static_cast<size_t>(max_np) * sizeof(double) +
                             static_cast<size_t>(max_np) * static_cast<size_t>(max_np) * sizeof(double),
                         std::min<size_t>(384ULL << 20, (rem_ovl > w_chunk_budget ? (rem_ovl - w_chunk_budget) : 0) * 3 / 4));

    const double t_upload_s = secs_since(t_upload0);
    double t_sx_s = 0.0;
    double t_xt_w_s = 0.0;
    size_t n_src_chunks = 0;
    size_t n_fused_gemms = 0;

    // Persistent per-dst_u edge cursor advancing across sorted src_u chunks.
    std::vector<int> u_edge_cursor = impl_->u_edge_start;

    // 5. Chunk over source pairs v: col-major W = S_pao * X -> dst_u-fused big GEMMs X_u^T * W_u.
    int v_start = 0;
    while (v_start < n_upairs) {
        int v_end = v_start;
        size_t chunk_cols = 0;
        std::vector<ScatterPairDesc> scatter_descs;
        std::vector<int> v_col_off(n_upairs, -1);

        while (v_end < n_upairs) {
            if (!src_has_edges[v_end]) {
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

        scatter_pno_to_full_colmajor_kernel<<<static_cast<unsigned int>(scatter_descs.size()), 256, 0, stream_handle>>>(
            static_cast<int>(scatter_descs.size()), nbf,
            d_scatter_descs.get(), d_pao_idx.get(), d_X_pno.get(), d_X_chunk.get());
        CHECK_CUDA(cudaGetLastError());

        // Col-major W[nbf, chunk_cols] = S_pao[nbf, nbf] * X_chunk[nbf, chunk_cols] (S_pao symmetric).
        const double one = 1.0, zero = 0.0;
        CHECK_CUBLAS(cublasDgemm(
            cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N,
            nbf, static_cast<int>(chunk_cols), nbf,
            &one, d_S_pao.get(), nbf,
            d_X_chunk.get(), nbf,
            &zero, d_W_chunk.get(), nbf));
        CHECK_CUDA(cudaStreamSynchronize(stream_handle));
        d_X_chunk.reset();
        t_sx_s += secs_since(t0);
        timer_off("cuEST PNO Overlaps: S*X GEMM");

        // Build dst_u-grouped slices covering edges whose src_u lies in [v_start, v_end).
        timer_on("cuEST PNO Overlaps: Gather + X^T*W");
        auto t1 = clock::now();

        struct OvlDstSlice {
            int u;
            int e_beg;
            int e_end;
            int k_sub;
            int col_begin;
            int npao_u;
            int n_d;
        };

        std::vector<OvlDstSlice> slices;
        slices.reserve(n_upairs);
        for (int u = 0; u < n_upairs; ++u) {
            int eb = u_edge_cursor[u];
            int ee = eb;
            while (ee < impl_->u_edge_end[u] && impl_->edges[ee].src_u < v_end) {
                ++ee;
            }
            u_edge_cursor[u] = ee;
            if (eb == ee) continue;

            // Split u's range only if a single dst_u alone exceeds edge_scratch_budget (tight cap case).
            int cur = eb;
            while (cur < ee) {
                int sub_end = cur;
                int k_sub = 0;
                while (sub_end < ee) {
                    const int next_k = k_sub + impl_->edges[sub_end].n_s;
                    const size_t next_bytes =
                        (static_cast<size_t>(u_npao[u]) * next_k +
                         (impl_->overlaps_resident ? 0 : static_cast<size_t>(u_np[u]) * next_k)) *
                        sizeof(double);
                    if (sub_end > cur && next_bytes > edge_scratch_budget) break;
                    k_sub = next_k;
                    ++sub_end;
                }
                slices.push_back({u, cur, sub_end, k_sub, impl_->edges[cur].u_col_off, u_npao[u], u_np[u]});
                cur = sub_end;
            }
        }

        // Pack dst_u slices into sub-batches under edge_scratch_budget and execute 1 big GEMM per slice.
        size_t s_pos = 0;
        while (s_pos < slices.size()) {
            std::vector<OvlDstSlice> batch_slices;
            size_t batch_w_elems = 0;
            size_t batch_s_elems = 0;
            size_t batch_edges = 0;
            while (s_pos < slices.size()) {
                const auto& sl = slices[s_pos];
                const size_t w_el = static_cast<size_t>(sl.npao_u) * static_cast<size_t>(sl.k_sub);
                const size_t s_el = static_cast<size_t>(sl.n_d) * static_cast<size_t>(sl.k_sub);
                const size_t next_bytes =
                    (batch_w_elems + w_el) * sizeof(double) +
                    (impl_->overlaps_resident ? 0 : (batch_s_elems + s_el) * sizeof(double));
                if (!batch_slices.empty() && next_bytes > edge_scratch_budget) {
                    break;
                }
                batch_slices.push_back(sl);
                batch_w_elems += w_el;
                batch_s_elems += s_el;
                batch_edges += static_cast<size_t>(sl.e_end - sl.e_beg);
                ++s_pos;
            }

            // Sort slices by (n_d, k_sub, npao_u) to coalesce identical shapes in cublasDgemmGroupedBatched.
            std::sort(batch_slices.begin(), batch_slices.end(),
                      [](const OvlDstSlice& a, const OvlDstSlice& b) {
                          return std::make_tuple(a.n_d, a.k_sub, a.npao_u) <
                                 std::make_tuple(b.n_d, b.k_sub, b.npao_u);
                      });

            const int scount = static_cast<int>(batch_slices.size());
            n_fused_gemms += static_cast<size_t>(scount);

            GpuBuf<double> d_W_gathered(batch_w_elems, "DLPNO overlap W_gathered");
            GpuBuf<double> d_S_batch(impl_->overlaps_resident ? 0 : batch_s_elems, "DLPNO overlap S_batch");

            std::vector<GatherColEdgeDesc> gdescs;
            gdescs.reserve(batch_edges);
            std::vector<size_t> batch_s_local_off(scount, 0);

            // Dispatch n_d <= 128 -> custom {16x16, 24x24, 32x32} tiled kernels; > 128 -> cuBLAS.
            std::vector<OvlSliceMeta> h_ovl_metas[3];
            std::vector<TileWorkItem> h_ovl_tiles[3];
            std::vector<const double*> h_A_lg, h_B_lg;
            std::vector<double*> h_C_lg;
            std::vector<cublasOperation_t> transa_arr, transb_arr;
            std::vector<int> m_arr, n_arr, k_arr, lda_arr, ldb_arr, ldc_arr, gsize_arr;
            std::vector<double> alpha_arr, beta_arr;

            size_t w_cursor = 0;
            size_t s_cursor = 0;
            for (int si = 0; si < scount; ++si) {
                const auto& sl = batch_slices[si];
                const size_t sl_w_off = w_cursor;
                size_t local_col = 0;
                for (int e = sl.e_beg; e < sl.e_end; ++e) {
                    const auto& ed = impl_->edges[e];
                    gdescs.push_back({
                        u_pao_off[sl.u],
                        sl.npao_u,
                        v_col_off[ed.src_u],
                        ed.n_s,
                        sl_w_off + local_col * static_cast<size_t>(sl.npao_u),
                    });
                    local_col += static_cast<size_t>(ed.n_s);
                }

                const double* a_ptr = d_X_pno.get() + u_x_off[sl.u];
                const double* b_ptr = d_W_gathered.get() + sl_w_off;
                double* c_ptr = nullptr;
                if (impl_->overlaps_resident) {
                    c_ptr = impl_->d_S_pno.get() + impl_->u_s_off[sl.u] +
                            static_cast<size_t>(sl.col_begin) * static_cast<size_t>(sl.n_d);
                } else {
                    batch_s_local_off[si] = s_cursor;
                    c_ptr = d_S_batch.get() + s_cursor;
                    s_cursor += static_cast<size_t>(sl.n_d) * static_cast<size_t>(sl.k_sub);
                }
                w_cursor += static_cast<size_t>(sl.npao_u) * static_cast<size_t>(sl.k_sub);

                if (sl.n_d <= 128) {
                    const int ti = pick_tile_idx(sl.n_d, sl.k_sub);
                    const int T = kTileSizes[ti];
                    const int meta_id = static_cast<int>(h_ovl_metas[ti].size());
                    h_ovl_metas[ti].push_back({a_ptr, b_ptr, c_ptr, sl.n_d, sl.k_sub, sl.npao_u});
                    const int ntm = (sl.n_d + T - 1) / T;
                    const int ntn = (sl.k_sub + T - 1) / T;
                    for (int tn = 0; tn < ntn; ++tn) {
                        for (int tm = 0; tm < ntm; ++tm) {
                            h_ovl_tiles[ti].push_back({meta_id, static_cast<uint16_t>(tm), static_cast<uint16_t>(tn)});
                        }
                    }
                } else {
                    h_A_lg.push_back(a_ptr);
                    h_B_lg.push_back(b_ptr);
                    h_C_lg.push_back(c_ptr);
                    if (!m_arr.empty() && m_arr.back() == sl.n_d && n_arr.back() == sl.k_sub &&
                        k_arr.back() == sl.npao_u) {
                        gsize_arr.back() += 1;
                    } else {
                        transa_arr.push_back(CUBLAS_OP_N);
                        transb_arr.push_back(CUBLAS_OP_N);
                        m_arr.push_back(sl.n_d);
                        n_arr.push_back(sl.k_sub);
                        k_arr.push_back(sl.npao_u);
                        alpha_arr.push_back(1.0);
                        beta_arr.push_back(0.0);
                        lda_arr.push_back(sl.n_d);
                        ldb_arr.push_back(sl.npao_u);
                        ldc_arr.push_back(sl.n_d);
                        gsize_arr.push_back(1);
                    }
                }
            }

            GpuBuf<GatherColEdgeDesc> d_gdescs(gdescs.size(), "DLPNO gather col descs");
            CHECK_CUDA(cudaMemcpyAsync(d_gdescs.get(), gdescs.data(), gdescs.size() * sizeof(GatherColEdgeDesc),
                                       cudaMemcpyHostToDevice, stream_handle));
            gather_w_colmajor_for_edges_kernel<<<static_cast<unsigned int>(gdescs.size()), 256, 0, stream_handle>>>(
                static_cast<int>(gdescs.size()), nbf,
                d_gdescs.get(), d_pao_idx.get(), d_W_chunk.get(), d_W_gathered.get());
            CHECK_CUDA(cudaGetLastError());

            GpuBuf<OvlSliceMeta> d_ovl_metas[3];
            GpuBuf<TileWorkItem> d_ovl_tiles[3];
            for (int ti = 0; ti < 3; ++ti) {
                if (h_ovl_tiles[ti].empty()) continue;
                d_ovl_metas[ti] = GpuBuf<OvlSliceMeta>(h_ovl_metas[ti].size(), "DLPNO ovl tiled metas");
                d_ovl_tiles[ti] = GpuBuf<TileWorkItem>(h_ovl_tiles[ti].size(), "DLPNO ovl tiled tiles");
                CHECK_CUDA(cudaMemcpyAsync(d_ovl_metas[ti].get(), h_ovl_metas[ti].data(),
                                           h_ovl_metas[ti].size() * sizeof(OvlSliceMeta),
                                           cudaMemcpyHostToDevice, stream_handle));
                CHECK_CUDA(cudaMemcpyAsync(d_ovl_tiles[ti].get(), h_ovl_tiles[ti].data(),
                                           h_ovl_tiles[ti].size() * sizeof(TileWorkItem),
                                           cudaMemcpyHostToDevice, stream_handle));
                launch_ovl_tiled(ti, static_cast<int>(h_ovl_tiles[ti].size()),
                                 d_ovl_metas[ti].get(), d_ovl_tiles[ti].get());
            }

            GpuBuf<const double*> d_A_lg(h_A_lg.size(), "DLPNO ovl ptr A");
            GpuBuf<const double*> d_B_lg(h_B_lg.size(), "DLPNO ovl ptr B");
            GpuBuf<double*> d_C_lg(h_C_lg.size(), "DLPNO ovl ptr C");
            if (!h_A_lg.empty()) {
                CHECK_CUDA(cudaMemcpyAsync(d_A_lg.get(), h_A_lg.data(), h_A_lg.size() * sizeof(const double*),
                                           cudaMemcpyHostToDevice, stream_handle));
                CHECK_CUDA(cudaMemcpyAsync(d_B_lg.get(), h_B_lg.data(), h_B_lg.size() * sizeof(const double*),
                                           cudaMemcpyHostToDevice, stream_handle));
                CHECK_CUDA(cudaMemcpyAsync(d_C_lg.get(), h_C_lg.data(), h_C_lg.size() * sizeof(double*),
                                           cudaMemcpyHostToDevice, stream_handle));
                CHECK_CUBLAS(cublasDgemmGroupedBatched(
                    cublas_handle,
                    transa_arr.data(), transb_arr.data(),
                    m_arr.data(), n_arr.data(), k_arr.data(),
                    alpha_arr.data(),
                    d_A_lg.get(), lda_arr.data(),
                    d_B_lg.get(), ldb_arr.data(),
                    beta_arr.data(),
                    d_C_lg.get(), ldc_arr.data(),
                    static_cast<int>(gsize_arr.size()),
                    gsize_arr.data()));
            }

            if (!impl_->overlaps_resident) {
                std::vector<double> h_S_batch(batch_s_elems);
                CHECK_CUDA(cudaMemcpyAsync(h_S_batch.data(), d_S_batch.get(),
                                           batch_s_elems * sizeof(double),
                                           cudaMemcpyDeviceToHost, stream_handle));
                CHECK_CUDA(cudaStreamSynchronize(stream_handle));
                for (int si = 0; si < scount; ++si) {
                    const auto& sl = batch_slices[si];
                    const size_t el = static_cast<size_t>(sl.n_d) * static_cast<size_t>(sl.k_sub);
                    const size_t dst_off = impl_->u_s_off[sl.u] +
                                           static_cast<size_t>(sl.col_begin) * static_cast<size_t>(sl.n_d);
                    std::memcpy(impl_->h_S_pno.data() + dst_off,
                                h_S_batch.data() + batch_s_local_off[si],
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
        "      unique_pairs=%d, unique_overlaps=%zu, fused_gemms=%zu, S_pno=%.3f GiB (%s), src_chunks=%zu\n\n",
        t_upload_s, t_sx_s, t_xt_w_s,
        n_upairs, impl_->edges.size(), n_fused_gemms,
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
    Options& options,
    double e_conv_override,
    double r_conv_override) {
    using clock = std::chrono::steady_clock;
    auto secs_since = [](clock::time_point t0) {
        return std::chrono::duration<double>(clock::now() - t0).count();
    };

    if (!impl_->initialized) {
        throw PSIEXCEPTION("DlpnoGpuLmp2::solve_lmp2 called before compute_pno_overlaps.");
    }

    cuest_common::ensure_cuest_initialized();
    CublasStateGuard cublas_guard;

    const double e_conv = (e_conv_override > 0.0) ? e_conv_override : options.get_double("E_CONVERGENCE");
    const double r_conv = (r_conv_override > 0.0) ? r_conv_override : options.get_double("R_CONVERGENCE");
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
        const bool is_diag = (i == j);
        const double w = is_diag ? 1.0 : 2.0;

        h_pairs[u] = {
            total_u_elems,
            all_pair_off[ij],
            all_pair_off[ji],
            total_e_elems,
            np,
            is_diag ? 1 : 0,
            F_lmo->get(i, i) + F_lmo->get(j, j),
            w,
            std::sqrt(w),
        };
        total_u_elems += static_cast<size_t>(np) * static_cast<size_t>(np);
        total_e_elems += np;
    }

    // 2. Check GPU memory budget for state + DIIS + fused residual GEMM batches (zero d_P_scratch!).
    size_t free_bytes = 0;
    const size_t current_free_budget = compute_gpu_budget(options, &free_bytes);
    const size_t s_res_bytes = impl_->overlaps_resident ? impl_->d_S_pno.bytes() : 0;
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

    const size_t gpu_diis_bytes = 2ULL * static_cast<size_t>(diis_max_vecs) * total_u_elems * sizeof(double);
    const bool use_gpu_diis = (gpu_diis_bytes <= rem_after_state / 2);
    if (use_gpu_diis) {
        rem_after_state -= gpu_diis_bytes;
    }

    // Pack and upload initial K_u, T_u, e_u.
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

    form_tt_and_mirror_t_all_kernel<<<static_cast<unsigned int>(n_upairs), 256, 0, stream_handle>>>(
        n_upairs, d_pairs.get(), d_T_u.get(), d_Tt_u.get(), d_T_all.get());
    CHECK_CUDA(cudaGetLastError());

    // 3. Pre-plan fused residual batches:
    //    Step 1:   M_e = S_e * T_src^T  (grouped batched by (n_d, n_s), written into dst_u-contiguous d_M_scratch)
    //    Step 1.5: M_e *= w_e           (scale_m_edges_kernel)
    //    Step 2:   R_u += M_slice * S_slice^T (ONE tall-K GEMM per dst_u slice, beta=1.0, ZERO d_P_scratch!)
    struct DstSlice {
        int u;
        int n_d;
        int k_sub;
        int u_col_begin;
        int e_beg;
        int e_end;
        size_t m_slice_off;
        size_t s_stream_slice_off;
    };

    struct ResidualBatch {
        std::vector<DstSlice> slices;  // at most 1 slice per dst_u in a batch -> race-free beta=1.0!
        size_t m_elems = 0;
        size_t s_stream_elems = 0;
        int n_edges = 0;

        // Step 1 custom tiled {16x16, 24x24, 32x32} fused M_e = w_e * S_e * T_src^T (<= 128)
        int n_s1_tiles[3] = {0, 0, 0};
        GpuBuf<Step1EdgeMeta> d_s1_metas[3];
        GpuBuf<TileWorkItem> d_s1_tiles[3];

        // Step 1 large (> 128) cuBLAS grouped-batched + weight scaling
        int n_s1_large = 0;
        std::vector<cublasOperation_t> opN1;
        std::vector<int> m1, n1, k1, lda1, ldb1, ldc1, gsize1;
        std::vector<double> alpha1, beta0;
        GpuBuf<const double*> d_A1, d_B1;
        GpuBuf<double*> d_C1;
        GpuBuf<ScaleEdgeDesc> d_scale_descs;

        // Step 2 custom tiled {16x16, 24x24, 32x32} fused R_u += M_slice * S_slice^T (<= 128)
        int n_s2_tiles[3] = {0, 0, 0};
        GpuBuf<Step2SliceMeta> d_s2_metas[3];
        GpuBuf<TileWorkItem> d_s2_tiles[3];

        // Step 2 large (n_d > 128) cuBLAS grouped-batched
        std::vector<cublasOperation_t> opN2, opT2;
        std::vector<int> m2, n2, k2, lda2, ldb2, ldc2, gsize2;
        std::vector<double> alpha2, beta1;
        GpuBuf<const double*> d_A2, d_B2;
        GpuBuf<double*> d_C2;
    };

    const size_t total_edges = impl_->edges.size();
    const size_t ptr_reserve = total_edges * (sizeof(Step1EdgeMeta) + 16 * sizeof(TileWorkItem) + 16) +
                               static_cast<size_t>(n_upairs) * (sizeof(Step2SliceMeta) + 16 * sizeof(TileWorkItem) + 32);
    const size_t scratch_cap =
        (rem_after_state > ptr_reserve)
            ? std::min<size_t>(512ULL << 20, (rem_after_state - ptr_reserve) * 3 / 4)
            : (rem_after_state / 2);

    std::vector<ResidualBatch> batches;
    size_t max_m_elems = 0;
    size_t max_s_stream_elems = 0;

    if (total_edges > 0) {
        // Pack edges monotonically in (u, edge_idx) order so each dst_u appears at most once per batch.
        ResidualBatch cur_b;
        auto flush_batch = [&]() {
            if (cur_b.slices.empty()) return;
            max_m_elems = std::max(max_m_elems, cur_b.m_elems);
            max_s_stream_elems = std::max(max_s_stream_elems, cur_b.s_stream_elems);
            batches.push_back(std::move(cur_b));
            cur_b = ResidualBatch{};
        };

        for (int u = 0; u < n_upairs; ++u) {
            const int eb = impl_->u_edge_start[u];
            const int ee = impl_->u_edge_end[u];
            if (eb == ee) continue;
            const int n_d = h_pairs[u].np;

            int e_pos = eb;
            while (e_pos < ee) {
                int sub_end = e_pos;
                int k_sub = 0;
                while (sub_end < ee) {
                    const int next_k = k_sub + impl_->edges[sub_end].n_s;
                    const size_t add_m = static_cast<size_t>(n_d) * static_cast<size_t>(next_k);
                    const size_t add_s = impl_->overlaps_resident ? 0 : add_m;
                    const size_t next_bytes =
                        (cur_b.m_elems + add_m + cur_b.s_stream_elems + add_s) * sizeof(double);
                    if (next_bytes > scratch_cap) {
                        if (!cur_b.slices.empty() || sub_end > e_pos) {
                            break;
                        }
                        if (next_bytes > rem_after_state) {
                            std::ostringstream msg;
                            msg << "DLPNO cuEST LMP2: single coupling edge scratch (" << next_bytes
                                << " B) exceeds remaining GPU budget " << rem_after_state << " B.";
                            throw PSIEXCEPTION(msg.str());
                        }
                    }
                    k_sub = next_k;
                    ++sub_end;
                }

                if (sub_end == e_pos) {
                    // Current batch had earlier dst_u slices; flush and start fresh for this dst_u.
                    flush_batch();
                    continue;
                }

                const size_t sl_elems = static_cast<size_t>(n_d) * static_cast<size_t>(k_sub);
                cur_b.slices.push_back({
                    u,
                    n_d,
                    k_sub,
                    impl_->edges[e_pos].u_col_off,
                    e_pos,
                    sub_end,
                    cur_b.m_elems,
                    impl_->overlaps_resident ? 0 : cur_b.s_stream_elems,
                });
                cur_b.m_elems += sl_elems;
                if (!impl_->overlaps_resident) cur_b.s_stream_elems += sl_elems;
                cur_b.n_edges += (sub_end - e_pos);
                e_pos = sub_end;

                // If u was split (more edges left for same u), flush batch now so u never appears twice in one batch.
                if (e_pos < ee) {
                    flush_batch();
                }
            }
        }
        flush_batch();
    }

    GpuBuf<double> d_M_scratch(max_m_elems, "DLPNO LMP2 M scratch");
    GpuBuf<double> d_S_stream(impl_->overlaps_resident ? 0 : max_s_stream_elems, "DLPNO LMP2 S stream");

    for (auto& b : batches) {
        // Build Step-1 edge list with exact dst_u-contiguous M and S offsets.
        struct Step1Edge {
            int n_d;
            int n_s;
            const double* s_ptr;
            const double* t_ptr;
            double* m_ptr;
            size_t m_off;
            double weight;
        };
        std::vector<Step1Edge> s1_edges;
        s1_edges.reserve(b.n_edges);
        for (const auto& sl : b.slices) {
            const double* s_base =
                impl_->overlaps_resident
                    ? (impl_->d_S_pno.get() + impl_->u_s_off[sl.u] +
                       static_cast<size_t>(sl.u_col_begin) * static_cast<size_t>(sl.n_d))
                    : (d_S_stream.get() + sl.s_stream_slice_off);
            for (int e_idx = sl.e_beg; e_idx < sl.e_end; ++e_idx) {
                const auto& ed = impl_->edges[e_idx];
                const size_t local_off =
                    static_cast<size_t>(ed.u_col_off - sl.u_col_begin) * static_cast<size_t>(sl.n_d);
                s1_edges.push_back({
                    ed.n_d,
                    ed.n_s,
                    s_base + local_off,
                    d_T_all.get() + all_pair_off[ed.src_ij],
                    d_M_scratch.get() + sl.m_slice_off + local_off,
                    sl.m_slice_off + local_off,
                    ed.weight,
                });
            }
        }

        std::sort(s1_edges.begin(), s1_edges.end(), [](const Step1Edge& a, const Step1Edge& c) {
            return std::make_pair(a.n_d, a.n_s) < std::make_pair(c.n_d, c.n_s);
        });

        // Split Step 1: <= 128 -> custom {16x16, 24x24, 32x32} fused; > 128 -> cuBLAS + scale.
        std::vector<Step1EdgeMeta> h_s1_metas[3];
        std::vector<TileWorkItem> h_s1_tiles[3];
        std::vector<const double*> h_A1, h_B1;
        std::vector<double*> h_C1;
        std::vector<ScaleEdgeDesc> h_scale;

        for (const auto& e : s1_edges) {
            if (e.n_d <= 128 && e.n_s <= 128) {
                const int ti = pick_tile_idx(e.n_d, e.n_s);
                const int T = kTileSizes[ti];
                const int mid = static_cast<int>(h_s1_metas[ti].size());
                h_s1_metas[ti].push_back({e.s_ptr, e.t_ptr, e.m_ptr, e.n_d, e.n_s, e.weight});
                const int ntm = (e.n_d + T - 1) / T;
                const int ntn = (e.n_s + T - 1) / T;
                for (int tn = 0; tn < ntn; ++tn) {
                    for (int tm = 0; tm < ntm; ++tm) {
                        h_s1_tiles[ti].push_back({mid, static_cast<uint16_t>(tm), static_cast<uint16_t>(tn)});
                    }
                }
            } else {
                h_A1.push_back(e.s_ptr);
                h_B1.push_back(e.t_ptr);
                h_C1.push_back(e.m_ptr);
                h_scale.push_back({e.m_off, e.n_d * e.n_s, e.weight});
                if (!b.gsize1.empty() && b.m1.back() == e.n_d && b.n1.back() == e.n_s) {
                    b.gsize1.back() += 1;
                } else {
                    b.opN1.push_back(CUBLAS_OP_N);
                    b.alpha1.push_back(1.0);
                    b.beta0.push_back(0.0);
                    b.m1.push_back(e.n_d);
                    b.n1.push_back(e.n_s);
                    b.k1.push_back(e.n_s);
                    b.lda1.push_back(e.n_d);
                    b.ldb1.push_back(e.n_s);
                    b.ldc1.push_back(e.n_d);
                    b.gsize1.push_back(1);
                }
            }
        }

        for (int ti = 0; ti < 3; ++ti) {
            b.n_s1_tiles[ti] = static_cast<int>(h_s1_tiles[ti].size());
            if (b.n_s1_tiles[ti] > 0) {
                b.d_s1_metas[ti] = GpuBuf<Step1EdgeMeta>(h_s1_metas[ti].size(), "DLPNO LMP2 s1 tiled metas");
                b.d_s1_tiles[ti] = GpuBuf<TileWorkItem>(h_s1_tiles[ti].size(), "DLPNO LMP2 s1 tiled tiles");
                CHECK_CUDA(cudaMemcpyAsync(b.d_s1_metas[ti].get(), h_s1_metas[ti].data(),
                                           h_s1_metas[ti].size() * sizeof(Step1EdgeMeta),
                                           cudaMemcpyHostToDevice, stream_handle));
                CHECK_CUDA(cudaMemcpyAsync(b.d_s1_tiles[ti].get(), h_s1_tiles[ti].data(),
                                           h_s1_tiles[ti].size() * sizeof(TileWorkItem),
                                           cudaMemcpyHostToDevice, stream_handle));
            }
        }

        b.n_s1_large = static_cast<int>(h_A1.size());
        if (b.n_s1_large > 0) {
            b.d_A1 = GpuBuf<const double*>(b.n_s1_large, "DLPNO LMP2 A1");
            b.d_B1 = GpuBuf<const double*>(b.n_s1_large, "DLPNO LMP2 B1");
            b.d_C1 = GpuBuf<double*>(b.n_s1_large, "DLPNO LMP2 C1");
            b.d_scale_descs = GpuBuf<ScaleEdgeDesc>(b.n_s1_large, "DLPNO LMP2 scale descs");
            CHECK_CUDA(cudaMemcpyAsync(b.d_A1.get(), h_A1.data(), b.n_s1_large * sizeof(const double*),
                                       cudaMemcpyHostToDevice, stream_handle));
            CHECK_CUDA(cudaMemcpyAsync(b.d_B1.get(), h_B1.data(), b.n_s1_large * sizeof(const double*),
                                       cudaMemcpyHostToDevice, stream_handle));
            CHECK_CUDA(cudaMemcpyAsync(b.d_C1.get(), h_C1.data(), b.n_s1_large * sizeof(double*),
                                       cudaMemcpyHostToDevice, stream_handle));
            CHECK_CUDA(cudaMemcpyAsync(b.d_scale_descs.get(), h_scale.data(), b.n_s1_large * sizeof(ScaleEdgeDesc),
                                       cudaMemcpyHostToDevice, stream_handle));
        }

        // Split Step 2: n_d <= 128 -> custom {16x16, 24x24, 32x32}; > 128 -> cuBLAS.
        std::vector<int> sl_order(b.slices.size());
        std::iota(sl_order.begin(), sl_order.end(), 0);
        std::sort(sl_order.begin(), sl_order.end(), [&](int a, int c) {
            return std::make_pair(b.slices[a].n_d, b.slices[a].k_sub) <
                   std::make_pair(b.slices[c].n_d, b.slices[c].k_sub);
        });

        std::vector<Step2SliceMeta> h_s2_metas[3];
        std::vector<TileWorkItem> h_s2_tiles[3];
        std::vector<const double*> h_A2, h_B2;
        std::vector<double*> h_C2;
        for (int idx_o : sl_order) {
            const auto& sl = b.slices[idx_o];
            const double* s_base =
                impl_->overlaps_resident
                    ? (impl_->d_S_pno.get() + impl_->u_s_off[sl.u] +
                       static_cast<size_t>(sl.u_col_begin) * static_cast<size_t>(sl.n_d))
                    : (d_S_stream.get() + sl.s_stream_slice_off);
            const double* m_base = d_M_scratch.get() + sl.m_slice_off;
            double* r_base = d_R_u.get() + h_pairs[sl.u].u_mat_off;

            if (sl.n_d <= 128) {
                const int ti = pick_tile_idx(sl.n_d, sl.n_d);
                const int T = kTileSizes[ti];
                const int mid = static_cast<int>(h_s2_metas[ti].size());
                h_s2_metas[ti].push_back({m_base, s_base, r_base, sl.n_d, sl.k_sub});
                const int ntm = (sl.n_d + T - 1) / T;
                for (int tn = 0; tn < ntm; ++tn) {
                    for (int tm = 0; tm < ntm; ++tm) {
                        h_s2_tiles[ti].push_back({mid, static_cast<uint16_t>(tm), static_cast<uint16_t>(tn)});
                    }
                }
            } else {
                h_A2.push_back(m_base);
                h_B2.push_back(s_base);
                h_C2.push_back(r_base);
                if (!b.gsize2.empty() && b.m2.back() == sl.n_d && b.k2.back() == sl.k_sub) {
                    b.gsize2.back() += 1;
                } else {
                    b.opN2.push_back(CUBLAS_OP_N);
                    b.opT2.push_back(CUBLAS_OP_T);
                    b.alpha2.push_back(1.0);
                    b.beta1.push_back(1.0);
                    b.m2.push_back(sl.n_d);
                    b.n2.push_back(sl.n_d);
                    b.k2.push_back(sl.k_sub);
                    b.lda2.push_back(sl.n_d);
                    b.ldb2.push_back(sl.n_d);
                    b.ldc2.push_back(sl.n_d);
                    b.gsize2.push_back(1);
                }
            }
        }

        for (int ti = 0; ti < 3; ++ti) {
            b.n_s2_tiles[ti] = static_cast<int>(h_s2_tiles[ti].size());
            if (b.n_s2_tiles[ti] > 0) {
                b.d_s2_metas[ti] = GpuBuf<Step2SliceMeta>(h_s2_metas[ti].size(), "DLPNO LMP2 s2 tiled metas");
                b.d_s2_tiles[ti] = GpuBuf<TileWorkItem>(h_s2_tiles[ti].size(), "DLPNO LMP2 s2 tiled tiles");
                CHECK_CUDA(cudaMemcpyAsync(b.d_s2_metas[ti].get(), h_s2_metas[ti].data(),
                                           h_s2_metas[ti].size() * sizeof(Step2SliceMeta),
                                           cudaMemcpyHostToDevice, stream_handle));
                CHECK_CUDA(cudaMemcpyAsync(b.d_s2_tiles[ti].get(), h_s2_tiles[ti].data(),
                                           h_s2_tiles[ti].size() * sizeof(TileWorkItem),
                                           cudaMemcpyHostToDevice, stream_handle));
            }
        }

        if (!h_A2.empty()) {
            const int sc_lg = static_cast<int>(h_A2.size());
            b.d_A2 = GpuBuf<const double*>(sc_lg, "DLPNO LMP2 A2");
            b.d_B2 = GpuBuf<const double*>(sc_lg, "DLPNO LMP2 B2");
            b.d_C2 = GpuBuf<double*>(sc_lg, "DLPNO LMP2 C2");
            CHECK_CUDA(cudaMemcpyAsync(b.d_A2.get(), h_A2.data(), sc_lg * sizeof(const double*),
                                       cudaMemcpyHostToDevice, stream_handle));
            CHECK_CUDA(cudaMemcpyAsync(b.d_B2.get(), h_B2.data(), sc_lg * sizeof(const double*),
                                       cudaMemcpyHostToDevice, stream_handle));
            CHECK_CUDA(cudaMemcpyAsync(b.d_C2.get(), h_C2.data(), sc_lg * sizeof(double*),
                                       cudaMemcpyHostToDevice, stream_handle));
        }

        // Ensure all pageable host staging vectors finish DMA before leaving loop scope.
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

        CHECK_CUDA(cudaMemsetAsync(d_R_u.get(), 0, total_u_elems * sizeof(double), stream_handle));

        for (const auto& b : batches) {
            if (!impl_->overlaps_resident) {
                for (const auto& sl : b.slices) {
                    const size_t el = static_cast<size_t>(sl.n_d) * static_cast<size_t>(sl.k_sub);
                    const size_t src_off = impl_->u_s_off[sl.u] +
                                           static_cast<size_t>(sl.u_col_begin) * static_cast<size_t>(sl.n_d);
                    std::memcpy(h_S_stream_stage.data() + sl.s_stream_slice_off,
                                impl_->h_S_pno.data() + src_off, el * sizeof(double));
                }
                CHECK_CUDA(cudaMemcpyAsync(d_S_stream.get(), h_S_stream_stage.data(),
                                           b.s_stream_elems * sizeof(double),
                                           cudaMemcpyHostToDevice, stream_handle));
            }

            // Step 1 + 1.5 (<= 128 custom {16x16, 24x24, 32x32} fused; > 128 cuBLAS + scale)
            for (int ti = 0; ti < 3; ++ti) {
                launch_step1_tiled(ti, b.n_s1_tiles[ti], b.d_s1_metas[ti].get(), b.d_s1_tiles[ti].get());
            }
            if (b.n_s1_large > 0) {
                CHECK_CUBLAS(cublasDgemmGroupedBatched(
                    cublas_handle,
                    b.opN1.data(), b.opN1.data(),
                    b.m1.data(), b.n1.data(), b.k1.data(),
                    b.alpha1.data(),
                    b.d_A1.get(), b.lda1.data(),
                    b.d_B1.get(), b.ldb1.data(),
                    b.beta0.data(),
                    b.d_C1.get(), b.ldc1.data(),
                    static_cast<int>(b.gsize1.size()),
                    b.gsize1.data()));
                scale_m_edges_kernel<<<static_cast<unsigned int>(b.n_s1_large), 128, 0, stream_handle>>>(
                    b.n_s1_large, b.d_scale_descs.get(), d_M_scratch.get());
                CHECK_CUDA(cudaGetLastError());
            }

            // Step 2 + Reduction FUSED (<= 128 custom {16x16, 24x24, 32x32}; > 128 cuBLAS grouped-batched)
            for (int ti = 0; ti < 3; ++ti) {
                launch_step2_tiled(ti, b.n_s2_tiles[ti], b.d_s2_metas[ti].get(), b.d_s2_tiles[ti].get());
            }
            if (!b.gsize2.empty()) {
                CHECK_CUBLAS(cublasDgemmGroupedBatched(
                    cublas_handle,
                    b.opN2.data(), b.opT2.data(),
                    b.m2.data(), b.n2.data(), b.k2.data(),
                    b.alpha2.data(),
                    b.d_A2.get(), b.lda2.data(),
                    b.d_B2.get(), b.ldb2.data(),
                    b.beta1.data(),
                    b.d_C2.get(), b.ldc2.data(),
                    static_cast<int>(b.gsize2.size()),
                    b.gsize2.data()));
            }

            if (!impl_->overlaps_resident && batches.size() > 1) {
                // Ensure H2D from reusable h_S_stream_stage completes before next batch overwrites it.
                CHECK_CUDA(cudaStreamSynchronize(stream_handle));
            }
        }

        finalize_residual_kernel<<<static_cast<unsigned int>(n_upairs), 256, 0, stream_handle>>>(
            n_upairs, d_pairs.get(), d_K_u.get(), d_T_u.get(), d_e_u.get(), d_R_u.get());
        CHECK_CUDA(cudaGetLastError());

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

void compute_pno_overlaps_batch_gpu(
    const SharedMatrix& S_pao,
    const std::vector<int>& unique_pairs,
    const std::vector<std::vector<int>>& lmopair_to_paos,
    const std::vector<SharedMatrix>& X_pno,
    const std::vector<int>& n_pno,
    const std::vector<std::pair<int, int>>& unique_u_edges,
    Options& options,
    std::vector<SharedMatrix>& out_overlaps,
    DlpnoGpuDeviceOverlaps* out_device_overlaps) {
    using clock = std::chrono::steady_clock;
    auto secs_since = [](clock::time_point t0) {
        return std::chrono::duration<double>(clock::now() - t0).count();
    };

    const int n_upairs = static_cast<int>(unique_pairs.size());
    const size_t n_req = unique_u_edges.size();
    out_overlaps.clear();
    if (out_device_overlaps) {
        out_device_overlaps->d_S_pno = nullptr;
        out_device_overlaps->total_elems = 0;
        out_device_overlaps->ovl_off.clear();
        out_device_overlaps->ovl_nrow.clear();
        out_device_overlaps->ovl_ncol.clear();
    }
    if (n_upairs == 0 || n_req == 0) {
        out_overlaps.resize(n_req);
        return;
    }

    cuest_common::ensure_cuest_initialized();
    CublasStateGuard cublas_guard;

    const int nbf = S_pao->nrow();

    struct BatchEdge {
        int dst_u;
        int src_u;
        int n_d;
        int n_s;
        size_t orig_idx;
    };

    std::vector<std::vector<BatchEdge>> u_edges(n_upairs);
    std::vector<int> src_has_edges(n_upairs, 0);
    size_t total_active_edges = 0;
    size_t total_ovl_elems = 0;
    std::vector<size_t> ovl_off(n_req, 0);
    std::vector<int> ovl_nrow(n_req, 0);
    std::vector<int> ovl_ncol(n_req, 0);

    for (size_t e = 0; e < n_req; ++e) {
        const int u = unique_u_edges[e].first;
        const int v = unique_u_edges[e].second;
        const int n_d = n_pno[unique_pairs[u]];
        const int n_s = n_pno[unique_pairs[v]];
        ovl_nrow[e] = n_d;
        ovl_ncol[e] = n_s;
        ovl_off[e] = total_ovl_elems;
        if (n_d <= 0 || n_s <= 0) {
            continue;
        }
        u_edges[u].push_back({u, v, n_d, n_s, e});
        src_has_edges[v] = 1;
        ++total_active_edges;
        total_ovl_elems += static_cast<size_t>(n_d) * static_cast<size_t>(n_s);
    }

    if (total_active_edges == 0) {
        out_overlaps.resize(n_req);
        for (size_t e = 0; e < n_req; ++e) {
            out_overlaps[e] = std::make_shared<Matrix>(ovl_nrow[e], ovl_ncol[e]);
        }
        return;
    }

    std::vector<int> u_edge_start(n_upairs, 0), u_edge_end(n_upairs, 0);
    std::vector<BatchEdge> flat_edges;
    flat_edges.reserve(total_active_edges);
    for (int u = 0; u < n_upairs; ++u) {
        u_edge_start[u] = static_cast<int>(flat_edges.size());
        auto& ue = u_edges[u];
        std::sort(ue.begin(), ue.end(), [](const BatchEdge& a, const BatchEdge& b) {
            return a.src_u < b.src_u;
        });
        flat_edges.insert(flat_edges.end(), ue.begin(), ue.end());
        u_edge_end[u] = static_cast<int>(flat_edges.size());
    }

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
        const int ij = unique_pairs[u];
        u_x_off[u] = total_x_elems;
        u_pao_off[u] = static_cast<int>(total_pao_idx);
        u_npao[u] = static_cast<int>(lmopair_to_paos[ij].size());
        u_np[u] = n_pno[ij];
        total_x_elems += static_cast<size_t>(u_npao[u]) * static_cast<size_t>(u_np[u]);
        total_pao_idx += static_cast<size_t>(u_npao[u]);
        max_np = std::max(max_np, u_np[u]);
        max_npao = std::max(max_npao, u_npao[u]);
    }

    size_t free_bytes = 0;
    const size_t budget = compute_gpu_budget(options, &free_bytes);
    const size_t s_pao_bytes = static_cast<size_t>(nbf) * static_cast<size_t>(nbf) * sizeof(double);
    const size_t x_compact_bytes = total_x_elems * sizeof(double) + total_pao_idx * sizeof(int);
    const size_t min_chunk_bytes =
        2 * static_cast<size_t>(nbf) * static_cast<size_t>(max_np) * sizeof(double) +
        (static_cast<size_t>(max_npao) + static_cast<size_t>(max_np)) * static_cast<size_t>(max_np) * sizeof(double) +
        (8ULL << 20);

    if (s_pao_bytes + x_compact_bytes + min_chunk_bytes > budget) {
        std::ostringstream msg;
        msg << "DLPNO cuEST CCSD PNO Overlaps: minimum working set ("
            << (s_pao_bytes + x_compact_bytes + min_chunk_bytes)
            << " B) exceeds GPU budget " << budget << " B (free=" << free_bytes << " B).";
        throw PSIEXCEPTION(msg.str());
    }

    auto t_upload0 = clock::now();
    std::vector<double> h_X_pno(total_x_elems);
    std::vector<int> h_pao_idx(total_pao_idx);
    for (int u = 0; u < n_upairs; ++u) {
        const int ij = unique_pairs[u];
        const size_t elems = static_cast<size_t>(u_npao[u]) * static_cast<size_t>(u_np[u]);
        if (elems > 0) {
            std::memcpy(h_X_pno.data() + u_x_off[u], X_pno[ij]->pointer()[0], elems * sizeof(double));
        }
        const auto& paos = lmopair_to_paos[ij];
        if (!paos.empty()) {
            std::memcpy(h_pao_idx.data() + u_pao_off[u], paos.data(), paos.size() * sizeof(int));
        }
    }

    GpuBuf<double> d_S_pao(static_cast<size_t>(nbf) * static_cast<size_t>(nbf), "DLPNO CCSD S_pao");
    GpuBuf<double> d_X_pno(total_x_elems, "DLPNO CCSD compact X_pno");
    GpuBuf<int> d_pao_idx(total_pao_idx, "DLPNO CCSD PAO indices");

    CHECK_CUDA(cudaMemcpyAsync(d_S_pao.get(), S_pao->pointer()[0], s_pao_bytes,
                               cudaMemcpyHostToDevice, stream_handle));
    CHECK_CUDA(cudaMemcpyAsync(d_X_pno.get(), h_X_pno.data(), total_x_elems * sizeof(double),
                               cudaMemcpyHostToDevice, stream_handle));
    CHECK_CUDA(cudaMemcpyAsync(d_pao_idx.get(), h_pao_idx.data(), total_pao_idx * sizeof(int),
                               cudaMemcpyHostToDevice, stream_handle));

    const size_t dev_ovl_bytes = total_ovl_elems * sizeof(double);
    size_t keep_budget = budget;
    if (out_device_overlaps != nullptr) {
        const int cap_mb_ovl = options.get_int("DLPNO_GPU_MEMORY_MB");
        if (cap_mb_ovl > 0) {
            const size_t cap_b = static_cast<size_t>(cap_mb_ovl) << 20;
            keep_budget = (cap_b > out_device_overlaps->already_held_bytes)
                              ? std::min(budget, cap_b - out_device_overlaps->already_held_bytes)
                              : 0;
        }
    }
    const bool keep_on_gpu =
        (out_device_overlaps != nullptr) &&
        (dev_ovl_bytes <= (keep_budget * 3) / 5) &&
        (dev_ovl_bytes + s_pao_bytes + x_compact_bytes + min_chunk_bytes <= keep_budget);

    if (!keep_on_gpu) {
        out_overlaps.resize(n_req);
        for (size_t e = 0; e < n_req; ++e) {
            if (ovl_nrow[e] <= 0 || ovl_ncol[e] <= 0) {
                out_overlaps[e] = std::make_shared<Matrix>(ovl_nrow[e], ovl_ncol[e]);
            }
        }
    }

    GpuBuf<double> d_S_pno_out;
    if (keep_on_gpu) {
        d_S_pno_out = GpuBuf<double>(total_ovl_elems, "DLPNO CCSD GPU-resident S_pno");
    }

    const size_t fixed_ovl_bytes = s_pao_bytes + x_compact_bytes + (keep_on_gpu ? dev_ovl_bytes : 0);
    const size_t rem_ovl = (budget > fixed_ovl_bytes) ? (budget - fixed_ovl_bytes) : 0;
    const size_t w_chunk_budget = std::min<size_t>(512ULL << 20, rem_ovl / 2);
    const size_t max_chunk_cols =
        std::max<size_t>(static_cast<size_t>(max_np),
                         w_chunk_budget / std::max<size_t>(1, 2 * static_cast<size_t>(nbf) * sizeof(double)));
    const size_t edge_scratch_budget =
        std::max<size_t>((static_cast<size_t>(max_npao) + static_cast<size_t>(max_np)) *
                             static_cast<size_t>(max_np) * sizeof(double),
                         std::min<size_t>(256ULL << 20, (rem_ovl > w_chunk_budget ? (rem_ovl - w_chunk_budget) : 0) * 3 / 4));

    const double t_upload_s = secs_since(t_upload0);
    double t_sx_s = 0.0;
    double t_xt_w_s = 0.0;
    double t_d2h_s = 0.0;
    size_t n_src_chunks = 0;
    size_t n_fused_gemms = 0;

    std::vector<int> u_edge_cursor = u_edge_start;

    int v_start = 0;
    while (v_start < n_upairs) {
        int v_end = v_start;
        size_t chunk_cols = 0;
        std::vector<ScatterPairDesc> scatter_descs;
        std::vector<int> v_col_off(n_upairs, -1);

        while (v_end < n_upairs) {
            if (!src_has_edges[v_end]) {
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
            ++v_end;
        }
        if (scatter_descs.empty()) {
            v_start = v_end;
            continue;
        }
        ++n_src_chunks;

        timer_on("cuEST CCSD Overlaps: S*X GEMM");
        auto t0 = clock::now();
        const size_t xw_elems = static_cast<size_t>(nbf) * chunk_cols;
        GpuBuf<double> d_X_chunk(xw_elems, "DLPNO CCSD ovl X_chunk");
        GpuBuf<double> d_W_chunk(xw_elems, "DLPNO CCSD ovl W_chunk");
        GpuBuf<ScatterPairDesc> d_scatter_descs(scatter_descs.size(), "DLPNO CCSD scatter descs");

        CHECK_CUDA(cudaMemsetAsync(d_X_chunk.get(), 0, xw_elems * sizeof(double), stream_handle));
        CHECK_CUDA(cudaMemcpyAsync(d_scatter_descs.get(), scatter_descs.data(),
                                   scatter_descs.size() * sizeof(ScatterPairDesc),
                                   cudaMemcpyHostToDevice, stream_handle));

        scatter_pno_to_full_colmajor_kernel<<<static_cast<unsigned int>(scatter_descs.size()), 256, 0, stream_handle>>>(
            static_cast<int>(scatter_descs.size()), nbf,
            d_scatter_descs.get(), d_pao_idx.get(), d_X_pno.get(), d_X_chunk.get());
        CHECK_CUDA(cudaGetLastError());

        const double one = 1.0, zero = 0.0;
        CHECK_CUBLAS(cublasDgemm(
            cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N,
            nbf, static_cast<int>(chunk_cols), nbf,
            &one, d_S_pao.get(), nbf,
            d_X_chunk.get(), nbf,
            &zero, d_W_chunk.get(), nbf));
        CHECK_CUDA(cudaStreamSynchronize(stream_handle));
        d_X_chunk.reset();
        t_sx_s += secs_since(t0);
        timer_off("cuEST CCSD Overlaps: S*X GEMM");

        struct BatchDstSlice {
            int u;
            int e_beg;
            int e_end;
            int k_sub;
            int npao_u;
            int n_d;
        };

        std::vector<BatchDstSlice> slices;
        slices.reserve(n_upairs);
        for (int u = 0; u < n_upairs; ++u) {
            int eb = u_edge_cursor[u];
            int ee = eb;
            while (ee < u_edge_end[u] && flat_edges[ee].src_u < v_end) {
                ++ee;
            }
            u_edge_cursor[u] = ee;
            if (eb == ee) continue;

            int cur = eb;
            while (cur < ee) {
                int sub_end = cur;
                int k_sub = 0;
                while (sub_end < ee) {
                    const int next_k = k_sub + flat_edges[sub_end].n_s;
                    const size_t next_bytes =
                        (static_cast<size_t>(u_npao[u]) + static_cast<size_t>(u_np[u])) *
                        static_cast<size_t>(next_k) * sizeof(double);
                    if (sub_end > cur && next_bytes > edge_scratch_budget) break;
                    k_sub = next_k;
                    ++sub_end;
                }
                slices.push_back({u, cur, sub_end, k_sub, u_npao[u], u_np[u]});
                cur = sub_end;
            }
        }

        size_t s_pos = 0;
        while (s_pos < slices.size()) {
            timer_on("cuEST CCSD Overlaps: Gather + X^T*W");
            auto t1 = clock::now();

            std::vector<BatchDstSlice> batch_slices;
            size_t batch_w_elems = 0;
            size_t batch_s_elems = 0;
            size_t batch_edges = 0;
            while (s_pos < slices.size()) {
                const auto& sl = slices[s_pos];
                const size_t w_el = static_cast<size_t>(sl.npao_u) * static_cast<size_t>(sl.k_sub);
                const size_t s_el = static_cast<size_t>(sl.n_d) * static_cast<size_t>(sl.k_sub);
                const size_t next_bytes = (batch_w_elems + w_el + batch_s_elems + s_el) * sizeof(double);
                if (!batch_slices.empty() && next_bytes > edge_scratch_budget) {
                    break;
                }
                batch_slices.push_back(sl);
                batch_w_elems += w_el;
                batch_s_elems += s_el;
                batch_edges += static_cast<size_t>(sl.e_end - sl.e_beg);
                ++s_pos;
            }

            std::sort(batch_slices.begin(), batch_slices.end(),
                      [](const BatchDstSlice& a, const BatchDstSlice& b) {
                          return std::make_tuple(a.n_d, a.k_sub, a.npao_u) <
                                 std::make_tuple(b.n_d, b.k_sub, b.npao_u);
                      });

            const int scount = static_cast<int>(batch_slices.size());
            n_fused_gemms += static_cast<size_t>(scount);

            GpuBuf<double> d_W_gathered(batch_w_elems, "DLPNO CCSD ovl W_gathered");
            GpuBuf<double> d_S_batch(batch_s_elems, "DLPNO CCSD ovl S_batch");

            std::vector<GatherColEdgeDesc> gdescs;
            gdescs.reserve(batch_edges);
            struct EdgeUnpackDesc {
                size_t orig_idx;
                int n_d;
                int n_s;
                size_t s_batch_off;
            };
            std::vector<EdgeUnpackDesc> unpack_descs;
            unpack_descs.reserve(batch_edges);

            std::vector<OvlSliceMeta> h_ovl_metas[3];
            std::vector<TileWorkItem> h_ovl_tiles[3];
            std::vector<const double*> h_A_lg, h_B_lg;
            std::vector<double*> h_C_lg;
            std::vector<cublasOperation_t> transa_arr, transb_arr;
            std::vector<int> m_arr, n_arr, k_arr, lda_arr, ldb_arr, ldc_arr, gsize_arr;
            std::vector<double> alpha_arr, beta_arr;

            size_t w_cursor = 0;
            size_t s_cursor = 0;
            for (int si = 0; si < scount; ++si) {
                const auto& sl = batch_slices[si];
                const size_t sl_w_off = w_cursor;
                const size_t sl_s_off = s_cursor;
                size_t local_col = 0;
                for (int e = sl.e_beg; e < sl.e_end; ++e) {
                    const auto& ed = flat_edges[e];
                    gdescs.push_back({
                        u_pao_off[sl.u],
                        sl.npao_u,
                        v_col_off[ed.src_u],
                        ed.n_s,
                        sl_w_off + local_col * static_cast<size_t>(sl.npao_u),
                    });
                    unpack_descs.push_back({
                        ed.orig_idx,
                        ed.n_d,
                        ed.n_s,
                        sl_s_off + local_col * static_cast<size_t>(sl.n_d),
                    });
                    local_col += static_cast<size_t>(ed.n_s);
                }

                const double* a_ptr = d_X_pno.get() + u_x_off[sl.u];
                const double* b_ptr = d_W_gathered.get() + sl_w_off;
                double* c_ptr = d_S_batch.get() + sl_s_off;
                w_cursor += static_cast<size_t>(sl.npao_u) * static_cast<size_t>(sl.k_sub);
                s_cursor += static_cast<size_t>(sl.n_d) * static_cast<size_t>(sl.k_sub);

                if (sl.n_d <= 128) {
                    const int ti = pick_tile_idx(sl.n_d, sl.k_sub);
                    const int T = kTileSizes[ti];
                    const int meta_id = static_cast<int>(h_ovl_metas[ti].size());
                    h_ovl_metas[ti].push_back({a_ptr, b_ptr, c_ptr, sl.n_d, sl.k_sub, sl.npao_u});
                    const int ntm = (sl.n_d + T - 1) / T;
                    const int ntn = (sl.k_sub + T - 1) / T;
                    for (int tn = 0; tn < ntn; ++tn) {
                        for (int tm = 0; tm < ntm; ++tm) {
                            h_ovl_tiles[ti].push_back({meta_id, static_cast<uint16_t>(tm), static_cast<uint16_t>(tn)});
                        }
                    }
                } else {
                    h_A_lg.push_back(a_ptr);
                    h_B_lg.push_back(b_ptr);
                    h_C_lg.push_back(c_ptr);
                    if (!m_arr.empty() && m_arr.back() == sl.n_d && n_arr.back() == sl.k_sub &&
                        k_arr.back() == sl.npao_u) {
                        gsize_arr.back() += 1;
                    } else {
                        transa_arr.push_back(CUBLAS_OP_N);
                        transb_arr.push_back(CUBLAS_OP_N);
                        m_arr.push_back(sl.n_d);
                        n_arr.push_back(sl.k_sub);
                        k_arr.push_back(sl.npao_u);
                        alpha_arr.push_back(1.0);
                        beta_arr.push_back(0.0);
                        lda_arr.push_back(sl.n_d);
                        ldb_arr.push_back(sl.npao_u);
                        ldc_arr.push_back(sl.n_d);
                        gsize_arr.push_back(1);
                    }
                }
            }

            GpuBuf<GatherColEdgeDesc> d_gdescs(gdescs.size(), "DLPNO CCSD gather col descs");
            CHECK_CUDA(cudaMemcpyAsync(d_gdescs.get(), gdescs.data(), gdescs.size() * sizeof(GatherColEdgeDesc),
                                       cudaMemcpyHostToDevice, stream_handle));
            gather_w_colmajor_for_edges_kernel<<<static_cast<unsigned int>(gdescs.size()), 256, 0, stream_handle>>>(
                static_cast<int>(gdescs.size()), nbf,
                d_gdescs.get(), d_pao_idx.get(), d_W_chunk.get(), d_W_gathered.get());
            CHECK_CUDA(cudaGetLastError());

            GpuBuf<OvlSliceMeta> d_ovl_metas[3];
            GpuBuf<TileWorkItem> d_ovl_tiles[3];
            for (int ti = 0; ti < 3; ++ti) {
                if (h_ovl_tiles[ti].empty()) continue;
                d_ovl_metas[ti] = GpuBuf<OvlSliceMeta>(h_ovl_metas[ti].size(), "DLPNO CCSD ovl metas");
                d_ovl_tiles[ti] = GpuBuf<TileWorkItem>(h_ovl_tiles[ti].size(), "DLPNO CCSD ovl tiles");
                CHECK_CUDA(cudaMemcpyAsync(d_ovl_metas[ti].get(), h_ovl_metas[ti].data(),
                                           h_ovl_metas[ti].size() * sizeof(OvlSliceMeta),
                                           cudaMemcpyHostToDevice, stream_handle));
                CHECK_CUDA(cudaMemcpyAsync(d_ovl_tiles[ti].get(), h_ovl_tiles[ti].data(),
                                           h_ovl_tiles[ti].size() * sizeof(TileWorkItem),
                                           cudaMemcpyHostToDevice, stream_handle));
                launch_ovl_tiled(ti, static_cast<int>(h_ovl_tiles[ti].size()),
                                 d_ovl_metas[ti].get(), d_ovl_tiles[ti].get());
            }

            GpuBuf<const double*> d_A_lg(h_A_lg.size(), "DLPNO CCSD ovl ptr A");
            GpuBuf<const double*> d_B_lg(h_B_lg.size(), "DLPNO CCSD ovl ptr B");
            GpuBuf<double*> d_C_lg(h_C_lg.size(), "DLPNO CCSD ovl ptr C");
            if (!h_A_lg.empty()) {
                CHECK_CUDA(cudaMemcpyAsync(d_A_lg.get(), h_A_lg.data(), h_A_lg.size() * sizeof(const double*),
                                           cudaMemcpyHostToDevice, stream_handle));
                CHECK_CUDA(cudaMemcpyAsync(d_B_lg.get(), h_B_lg.data(), h_B_lg.size() * sizeof(const double*),
                                           cudaMemcpyHostToDevice, stream_handle));
                CHECK_CUDA(cudaMemcpyAsync(d_C_lg.get(), h_C_lg.data(), h_C_lg.size() * sizeof(double*),
                                           cudaMemcpyHostToDevice, stream_handle));
                CHECK_CUBLAS(cublasDgemmGroupedBatched(
                    cublas_handle,
                    transa_arr.data(), transb_arr.data(),
                    m_arr.data(), n_arr.data(), k_arr.data(),
                    alpha_arr.data(),
                    d_A_lg.get(), lda_arr.data(),
                    d_B_lg.get(), ldb_arr.data(),
                    beta_arr.data(),
                    d_C_lg.get(), ldc_arr.data(),
                    static_cast<int>(gsize_arr.size()),
                    gsize_arr.data()));
            }

            CHECK_CUDA(cudaStreamSynchronize(stream_handle));
            t_xt_w_s += secs_since(t1);
            timer_off("cuEST CCSD Overlaps: Gather + X^T*W");

            auto t2 = clock::now();
            if (keep_on_gpu) {
                const size_t n_unpack = unpack_descs.size();
                if (n_unpack > 0) {
                    std::vector<GpuOvlUnpackDesc> h_gup(n_unpack);
                    for (size_t ui = 0; ui < n_unpack; ++ui) {
                        const auto& ud = unpack_descs[ui];
                        h_gup[ui] = {ovl_off[ud.orig_idx], ud.s_batch_off, ud.n_d, ud.n_s};
                    }
                    GpuBuf<GpuOvlUnpackDesc> d_gup(n_unpack, "DLPNO CCSD ovl gpu unpack descs");
                    CHECK_CUDA(cudaMemcpyAsync(d_gup.get(), h_gup.data(),
                                               n_unpack * sizeof(GpuOvlUnpackDesc),
                                               cudaMemcpyHostToDevice, stream_handle));
                    unpack_s_batch_col_to_row_kernel<<<static_cast<unsigned int>(n_unpack), 128, 0, stream_handle>>>(
                        static_cast<int>(n_unpack), d_gup.get(), d_S_batch.get(), d_S_pno_out.get());
                    CHECK_CUDA(cudaGetLastError());
                    CHECK_CUDA(cudaStreamSynchronize(stream_handle));
                }
            } else {
                std::vector<double> h_S_batch(batch_s_elems);
                CHECK_CUDA(cudaMemcpyAsync(h_S_batch.data(), d_S_batch.get(),
                                           batch_s_elems * sizeof(double),
                                           cudaMemcpyDeviceToHost, stream_handle));
                CHECK_CUDA(cudaStreamSynchronize(stream_handle));

                const size_t n_unpack = unpack_descs.size();
#pragma omp parallel for schedule(static)
                for (size_t ui = 0; ui < n_unpack; ++ui) {
                    const auto& ud = unpack_descs[ui];
                    auto mat = std::make_shared<Matrix>(ud.n_d, ud.n_s);
                    double** mp = mat->pointer();
                    const double* src = h_S_batch.data() + ud.s_batch_off;
                    for (int r = 0; r < ud.n_d; ++r) {
                        for (int c = 0; c < ud.n_s; ++c) {
                            mp[r][c] = src[static_cast<size_t>(c) * ud.n_d + r];
                        }
                    }
                    out_overlaps[ud.orig_idx] = std::move(mat);
                }
            }
            t_d2h_s += secs_since(t2);
        }

        v_start = v_end;
    }

    if (keep_on_gpu) {
        out_device_overlaps->d_S_pno = d_S_pno_out.release_raw();
        out_device_overlaps->total_elems = total_ovl_elems;
        out_device_overlaps->ovl_off = std::move(ovl_off);
        out_device_overlaps->ovl_nrow = std::move(ovl_nrow);
        out_device_overlaps->ovl_ncol = std::move(ovl_ncol);
    }

    outfile->Printf(
        "\n    cuEST CCSD PNO Overlaps summary: upload=%.3fs, S*X=%.3fs, gather+X^T*W=%.3fs, %s=%.3fs\n"
        "      unique_pairs=%d, unique_overlaps=%zu, fused_gemms=%zu, S_pno=%.3f GiB (%s), src_chunks=%zu\n\n",
        t_upload_s, t_sx_s, t_xt_w_s, keep_on_gpu ? "gpu_pack" : "d2h+unpack", t_d2h_s,
        n_upairs, total_active_edges, n_fused_gemms,
        static_cast<double>(total_ovl_elems * sizeof(double)) / (1024.0 * 1024.0 * 1024.0),
        keep_on_gpu ? "GPU-resident, 0 D2H" : "host",
        n_src_chunks);
}

struct DlpnoGpuDoi::Impl {
    int nbf = 0;
    int naocc = 0;
    int npao = 0;
    bool need_uv = false;
    size_t rem_budget = 0;
    size_t chunk_budget = 0;

    GpuBuf<double> d_C_lmo;
    GpuBuf<double> d_C_pao;
    GpuBuf<double> d_DOI_ij;
    GpuBuf<double> d_DOI_iu;
    GpuBuf<double> d_DOI_uv;

    size_t n_chunks = 0;
    size_t n_blocks = 0;
    size_t n_points = 0;
    double t_gpu_s = 0.0;
};

DlpnoGpuDoi::DlpnoGpuDoi(const SharedMatrix& C_lmo, const SharedMatrix& C_pao, bool need_uv, Options& options)
    : impl_(std::make_unique<Impl>()) {
    cuest_common::ensure_cuest_initialized();

    impl_->nbf = C_lmo->nrow();
    impl_->naocc = C_lmo->ncol();
    impl_->npao = C_pao->ncol();
    impl_->need_uv = need_uv;

    size_t free_bytes = 0;
    const size_t budget = compute_gpu_budget(options, &free_bytes);

    const size_t c_lmo_elems = static_cast<size_t>(impl_->nbf) * static_cast<size_t>(impl_->naocc);
    const size_t c_pao_elems = static_cast<size_t>(impl_->nbf) * static_cast<size_t>(impl_->npao);
    const size_t doi_ij_elems = static_cast<size_t>(impl_->naocc) * static_cast<size_t>(impl_->naocc);
    const size_t doi_iu_elems = static_cast<size_t>(impl_->naocc) * static_cast<size_t>(impl_->npao);
    const size_t doi_uv_elems = need_uv ? (static_cast<size_t>(impl_->npao) * static_cast<size_t>(impl_->npao)) : 0;
    const size_t fixed_bytes = (c_lmo_elems + c_pao_elems + doi_ij_elems + doi_iu_elems + doi_uv_elems) * sizeof(double);

    if (fixed_bytes >= budget) {
        std::ostringstream msg;
        msg << "DLPNO cuEST DOI Integration: fixed matrix state (" << fixed_bytes
            << " B) exceeds GPU budget " << budget << " B (free=" << free_bytes << " B).";
        throw PSIEXCEPTION(msg.str());
    }

    impl_->rem_budget = budget - fixed_bytes;
    impl_->chunk_budget = std::min<size_t>(256ULL << 20, (impl_->rem_budget * 3) / 4);

    impl_->d_C_lmo = GpuBuf<double>(c_lmo_elems, "DLPNO DOI C_lmo");
    impl_->d_C_pao = GpuBuf<double>(c_pao_elems, "DLPNO DOI C_pao");
    impl_->d_DOI_ij = GpuBuf<double>(doi_ij_elems, "DLPNO DOI_ij");
    impl_->d_DOI_iu = GpuBuf<double>(doi_iu_elems, "DLPNO DOI_iu");
    if (need_uv) {
        impl_->d_DOI_uv = GpuBuf<double>(doi_uv_elems, "DLPNO DOI_uv");
    }

    if (c_lmo_elems > 0) {
        CHECK_CUDA(cudaMemcpyAsync(impl_->d_C_lmo.get(), C_lmo->pointer()[0], c_lmo_elems * sizeof(double),
                                   cudaMemcpyHostToDevice, stream_handle));
    }
    if (c_pao_elems > 0) {
        CHECK_CUDA(cudaMemcpyAsync(impl_->d_C_pao.get(), C_pao->pointer()[0], c_pao_elems * sizeof(double),
                                   cudaMemcpyHostToDevice, stream_handle));
    }
    if (doi_ij_elems > 0) {
        CHECK_CUDA(cudaMemsetAsync(impl_->d_DOI_ij.get(), 0, doi_ij_elems * sizeof(double), stream_handle));
    }
    if (doi_iu_elems > 0) {
        CHECK_CUDA(cudaMemsetAsync(impl_->d_DOI_iu.get(), 0, doi_iu_elems * sizeof(double), stream_handle));
    }
    if (doi_uv_elems > 0) {
        CHECK_CUDA(cudaMemsetAsync(impl_->d_DOI_uv.get(), 0, doi_uv_elems * sizeof(double), stream_handle));
    }
    CHECK_CUDA(cudaStreamSynchronize(stream_handle));
}

DlpnoGpuDoi::~DlpnoGpuDoi() noexcept = default;

size_t DlpnoGpuDoi::chunk_budget_bytes() const { return impl_->chunk_budget; }

void DlpnoGpuDoi::accumulate_chunk(
    const std::vector<DoiBlockSpan>& blocks,
    const double* h_phi_packed,
    size_t phi_elems,
    const double* h_w_packed,
    int chunk_pts,
    const int* h_bf_map,
    int total_bf_entries) {
    if (blocks.empty() || chunk_pts <= 0 || total_bf_entries <= 0 || impl_->naocc <= 0 || impl_->npao <= 0) {
        return;
    }

    using clock = std::chrono::steady_clock;
    auto t0 = clock::now();
    CublasStateGuard cublas_guard;

    const int naocc = impl_->naocc;
    const int npao = impl_->npao;
    const size_t nblk = blocks.size();

    const size_t c_lmo_blk_elems = static_cast<size_t>(total_bf_entries) * static_cast<size_t>(naocc);
    const size_t c_pao_blk_elems = static_cast<size_t>(total_bf_entries) * static_cast<size_t>(npao);
    const size_t phi_lmo_elems = static_cast<size_t>(chunk_pts) * static_cast<size_t>(naocc);
    const size_t phi_pao_elems = static_cast<size_t>(chunk_pts) * static_cast<size_t>(npao);
    const size_t chunk_bytes =
        (phi_elems + static_cast<size_t>(chunk_pts) + c_lmo_blk_elems + c_pao_blk_elems +
         2 * phi_lmo_elems + (impl_->need_uv ? 2 : 1) * phi_pao_elems) * sizeof(double) +
        static_cast<size_t>(total_bf_entries) * sizeof(int) +
        5 * nblk * sizeof(void*);

    if (chunk_bytes > impl_->rem_budget) {
        std::ostringstream msg;
        msg << "DLPNO cuEST DOI Integration: chunk working set (" << chunk_bytes
            << " B) exceeds remaining GPU budget " << impl_->rem_budget << " B.";
        throw PSIEXCEPTION(msg.str());
    }

    GpuBuf<double> d_phi(phi_elems, "DLPNO DOI phi");
    GpuBuf<double> d_w(static_cast<size_t>(chunk_pts), "DLPNO DOI w");
    GpuBuf<int> d_bf_map(static_cast<size_t>(total_bf_entries), "DLPNO DOI bf_map");
    GpuBuf<double> d_c_lmo_blk(c_lmo_blk_elems, "DLPNO DOI c_lmo_blk");
    GpuBuf<double> d_c_pao_blk(c_pao_blk_elems, "DLPNO DOI c_pao_blk");
    GpuBuf<double> d_phi_lmo(phi_lmo_elems, "DLPNO DOI phi_lmo");
    GpuBuf<double> d_phi_lmo_w(phi_lmo_elems, "DLPNO DOI phi_lmo_w");
    GpuBuf<double> d_phi_pao(phi_pao_elems, "DLPNO DOI phi_pao");
    GpuBuf<double> d_phi_pao_w(impl_->need_uv ? phi_pao_elems : 0, "DLPNO DOI phi_pao_w");

    CHECK_CUDA(cudaMemcpyAsync(d_phi.get(), h_phi_packed, phi_elems * sizeof(double),
                               cudaMemcpyHostToDevice, stream_handle));
    CHECK_CUDA(cudaMemcpyAsync(d_w.get(), h_w_packed, static_cast<size_t>(chunk_pts) * sizeof(double),
                               cudaMemcpyHostToDevice, stream_handle));
    CHECK_CUDA(cudaMemcpyAsync(d_bf_map.get(), h_bf_map, static_cast<size_t>(total_bf_entries) * sizeof(int),
                               cudaMemcpyHostToDevice, stream_handle));

    gather_doi_c_rows_kernel<<<static_cast<unsigned int>(total_bf_entries), 256, 0, stream_handle>>>(
        total_bf_entries, naocc, npao, d_bf_map.get(),
        impl_->d_C_lmo.get(), impl_->d_C_pao.get(),
        d_c_lmo_blk.get(), d_c_pao_blk.get());
    CHECK_CUDA(cudaGetLastError());

    // Group grid blocks by (npts, nbf_blk) for cublasDgemmGroupedBatched AO -> LMO/PAO projections.
    std::vector<int> order(nblk);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        return std::make_pair(blocks[a].npts, blocks[a].nbf_blk) <
               std::make_pair(blocks[b].npts, blocks[b].nbf_blk);
    });

    std::vector<const double*> h_A_lmo(nblk), h_A_pao(nblk), h_B_phi(nblk);
    std::vector<double*> h_C_lmo_out(nblk), h_C_pao_out(nblk);
    std::vector<cublasOperation_t> opN;
    std::vector<int> m_lmo, m_pao, n_arr, k_arr, lda_lmo, lda_pao, ldb_arr, gsize;
    std::vector<double> alpha_arr, beta_arr;

    for (size_t idx = 0; idx < nblk; ++idx) {
        const auto& sp = blocks[order[idx]];
        h_A_lmo[idx] = d_c_lmo_blk.get() + static_cast<size_t>(sp.bf_off) * static_cast<size_t>(naocc);
        h_A_pao[idx] = d_c_pao_blk.get() + static_cast<size_t>(sp.bf_off) * static_cast<size_t>(npao);
        h_B_phi[idx] = d_phi.get() + sp.phi_off;
        h_C_lmo_out[idx] = d_phi_lmo.get() + static_cast<size_t>(sp.pts_off) * static_cast<size_t>(naocc);
        h_C_pao_out[idx] = d_phi_pao.get() + static_cast<size_t>(sp.pts_off) * static_cast<size_t>(npao);

        if (!gsize.empty() && n_arr.back() == sp.npts && k_arr.back() == sp.nbf_blk) {
            gsize.back() += 1;
        } else {
            opN.push_back(CUBLAS_OP_N);
            m_lmo.push_back(naocc);
            m_pao.push_back(npao);
            n_arr.push_back(sp.npts);
            k_arr.push_back(sp.nbf_blk);
            lda_lmo.push_back(naocc);
            lda_pao.push_back(npao);
            ldb_arr.push_back(sp.nbf_blk);
            alpha_arr.push_back(1.0);
            beta_arr.push_back(0.0);
            gsize.push_back(1);
        }
    }

    GpuBuf<const double*> d_A_lmo(nblk, "DLPNO DOI ptr A_lmo");
    GpuBuf<const double*> d_A_pao(nblk, "DLPNO DOI ptr A_pao");
    GpuBuf<const double*> d_B_phi(nblk, "DLPNO DOI ptr B_phi");
    GpuBuf<double*> d_C_lmo_out(nblk, "DLPNO DOI ptr C_lmo");
    GpuBuf<double*> d_C_pao_out(nblk, "DLPNO DOI ptr C_pao");

    CHECK_CUDA(cudaMemcpyAsync(d_A_lmo.get(), h_A_lmo.data(), nblk * sizeof(const double*),
                               cudaMemcpyHostToDevice, stream_handle));
    CHECK_CUDA(cudaMemcpyAsync(d_A_pao.get(), h_A_pao.data(), nblk * sizeof(const double*),
                               cudaMemcpyHostToDevice, stream_handle));
    CHECK_CUDA(cudaMemcpyAsync(d_B_phi.get(), h_B_phi.data(), nblk * sizeof(const double*),
                               cudaMemcpyHostToDevice, stream_handle));
    CHECK_CUDA(cudaMemcpyAsync(d_C_lmo_out.get(), h_C_lmo_out.data(), nblk * sizeof(double*),
                               cudaMemcpyHostToDevice, stream_handle));
    CHECK_CUDA(cudaMemcpyAsync(d_C_pao_out.get(), h_C_pao_out.data(), nblk * sizeof(double*),
                               cudaMemcpyHostToDevice, stream_handle));

    const int n_groups = static_cast<int>(gsize.size());
    CHECK_CUBLAS(cublasDgemmGroupedBatched(
        cublas_handle, opN.data(), opN.data(),
        m_lmo.data(), n_arr.data(), k_arr.data(),
        alpha_arr.data(),
        d_A_lmo.get(), lda_lmo.data(),
        d_B_phi.get(), ldb_arr.data(),
        beta_arr.data(),
        d_C_lmo_out.get(), lda_lmo.data(),
        n_groups, gsize.data()));

    CHECK_CUBLAS(cublasDgemmGroupedBatched(
        cublas_handle, opN.data(), opN.data(),
        m_pao.data(), n_arr.data(), k_arr.data(),
        alpha_arr.data(),
        d_A_pao.get(), lda_pao.data(),
        d_B_phi.get(), ldb_arr.data(),
        beta_arr.data(),
        d_C_pao_out.get(), lda_pao.data(),
        n_groups, gsize.data()));

    const unsigned int lmo_grid = static_cast<unsigned int>((phi_lmo_elems + 255) / 256);
    square_and_weight_doi_kernel<<<lmo_grid, 256, 0, stream_handle>>>(
        phi_lmo_elems, naocc, d_w.get(), d_phi_lmo.get(), d_phi_lmo_w.get());
    CHECK_CUDA(cudaGetLastError());

    const unsigned int pao_grid = static_cast<unsigned int>((phi_pao_elems + 255) / 256);
    square_and_weight_doi_kernel<<<pao_grid, 256, 0, stream_handle>>>(
        phi_pao_elems, npao, d_w.get(), d_phi_pao.get(), impl_->need_uv ? d_phi_pao_w.get() : nullptr);
    CHECK_CUDA(cudaGetLastError());

    // Dense chunk-wide accumulation across all chunk_pts points in one BLAS-3 GEMM per DOI matrix.
    const double one = 1.0;
    CHECK_CUBLAS(cublasDgemm(
        cublas_handle, CUBLAS_OP_N, CUBLAS_OP_T,
        naocc, naocc, chunk_pts,
        &one, d_phi_lmo.get(), naocc,
        d_phi_lmo_w.get(), naocc,
        &one, impl_->d_DOI_ij.get(), naocc));

    CHECK_CUBLAS(cublasDgemm(
        cublas_handle, CUBLAS_OP_N, CUBLAS_OP_T,
        npao, naocc, chunk_pts,
        &one, d_phi_pao.get(), npao,
        d_phi_lmo_w.get(), naocc,
        &one, impl_->d_DOI_iu.get(), npao));

    if (impl_->need_uv) {
        CHECK_CUBLAS(cublasDgemm(
            cublas_handle, CUBLAS_OP_N, CUBLAS_OP_T,
            npao, npao, chunk_pts,
            &one, d_phi_pao.get(), npao,
            d_phi_pao_w.get(), npao,
            &one, impl_->d_DOI_uv.get(), npao));
    }

    CHECK_CUDA(cudaStreamSynchronize(stream_handle));
    impl_->n_chunks += 1;
    impl_->n_blocks += nblk;
    impl_->n_points += static_cast<size_t>(chunk_pts);
    impl_->t_gpu_s += std::chrono::duration<double>(clock::now() - t0).count();
}

void DlpnoGpuDoi::finalize(SharedMatrix& DOI_ij, SharedMatrix& DOI_iu, SharedMatrix& DOI_uv) {
    const size_t doi_ij_elems = static_cast<size_t>(impl_->naocc) * static_cast<size_t>(impl_->naocc);
    const size_t doi_iu_elems = static_cast<size_t>(impl_->naocc) * static_cast<size_t>(impl_->npao);
    const size_t doi_uv_elems = impl_->need_uv ? (static_cast<size_t>(impl_->npao) * static_cast<size_t>(impl_->npao)) : 0;

    if (doi_ij_elems > 0) {
        CHECK_CUDA(cudaMemcpyAsync(DOI_ij->pointer()[0], impl_->d_DOI_ij.get(), doi_ij_elems * sizeof(double),
                                   cudaMemcpyDeviceToHost, stream_handle));
    }
    if (doi_iu_elems > 0) {
        CHECK_CUDA(cudaMemcpyAsync(DOI_iu->pointer()[0], impl_->d_DOI_iu.get(), doi_iu_elems * sizeof(double),
                                   cudaMemcpyDeviceToHost, stream_handle));
    }
    if (doi_uv_elems > 0) {
        CHECK_CUDA(cudaMemcpyAsync(DOI_uv->pointer()[0], impl_->d_DOI_uv.get(), doi_uv_elems * sizeof(double),
                                   cudaMemcpyDeviceToHost, stream_handle));
    }
    CHECK_CUDA(cudaStreamSynchronize(stream_handle));

    DOI_ij->sqrt_this();
    DOI_iu->sqrt_this();
    if (impl_->need_uv) {
        DOI_uv->sqrt_this();
    }

    outfile->Printf(
        "\n    cuEST DOI Integration summary: chunks=%zu, blocks=%zu, points=%zu, gpu=%.3fs\n\n",
        impl_->n_chunks, impl_->n_blocks, impl_->n_points, impl_->t_gpu_s);
}

}  // namespace dlpno
}  // namespace psi

#endif  // USING_cuEST
