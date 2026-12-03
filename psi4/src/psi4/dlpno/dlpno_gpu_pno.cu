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
#include <cstring>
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
    if (d <= 256) return ((d + 31) / 32) * 32;
    if (d <= 1024) return ((d + 63) / 64) * 64;
    return ((d + 127) / 128) * 128;
}

size_t compute_pno_gpu_budget(Options& options, size_t* free_out = nullptr) {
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
    const size_t cap_bytes = (cap_mb > 0) ? (static_cast<size_t>(cap_mb) << 20) : 0;
    return (cap_bytes > 0) ? std::min(cap_bytes, avail_free) : avail_free;
}

struct ChunkPairMeta {
    int ribf_off;
    int naux_u;
    int pao_off;
    int npao_u;
    double f_ii_jj;
    double pno_thresh;  // pno_scale * T_CUT_PNO
};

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

// Gather normalized S_pao (padded diag = -1.0 < S_CUT), F_pao (zero padded), and inv_sqrt_diag.
__global__ void gather_pao_sf_norm_kernel(
    int B,
    int P,
    int nbf,
    const ChunkPairMeta* __restrict__ meta,
    const int* __restrict__ pao_idx,
    const double* __restrict__ d_S_pao,
    const double* __restrict__ d_F_pao,
    double* __restrict__ d_inv_sqrt,
    double* __restrict__ d_S_norm,
    double* __restrict__ d_F_sub) {
    const int b = blockIdx.x;
    if (b >= B) return;

    const ChunkPairMeta m = meta[b];
    const size_t p_off = static_cast<size_t>(b) * static_cast<size_t>(P);
    const size_t m_off = static_cast<size_t>(b) * static_cast<size_t>(P) * static_cast<size_t>(P);

    for (int r = threadIdx.x; r < P; r += blockDim.x) {
        double inv = 0.0;
        if (r < m.npao_u) {
            const int gr = pao_idx[m.pao_off + r];
            const double s_rr = d_S_pao[static_cast<size_t>(gr) * static_cast<size_t>(nbf) + gr];
            if (s_rr > 1e-30) {
                inv = rsqrt(s_rr);
            }
        }
        d_inv_sqrt[p_off + r] = inv;
    }
    __syncthreads();

    const int n2 = P * P;
    for (int t = threadIdx.x; t < n2; t += blockDim.x) {
        const int r = t % P;
        const int c = t / P;
        double s_val = 0.0;
        double f_val = 0.0;
        if (r < m.npao_u && c < m.npao_u) {
            const int gr = pao_idx[m.pao_off + r];
            const int gc = pao_idx[m.pao_off + c];
            const size_t g_idx = static_cast<size_t>(gr) * static_cast<size_t>(nbf) + gc;
            s_val = d_S_pao[g_idx] * d_inv_sqrt[p_off + r] * d_inv_sqrt[p_off + c];
            f_val = d_F_pao[g_idx];
        } else if (r == c) {
            s_val = -1.0;
        }
        d_S_norm[m_off + t] = s_val;
        d_F_sub[m_off + t] = f_val;
    }
}

// Build X_orth from ascending eigenvectors/eigenvalues of normalized S_pao, keeping W[k] > s_cut.
__global__ void build_x_orth_kernel(
    int B,
    int P,
    double s_cut,
    const ChunkPairMeta* __restrict__ meta,
    const double* __restrict__ d_inv_sqrt,
    const double* __restrict__ d_V_S,
    const double* __restrict__ d_W_S,
    int* __restrict__ d_n_can,
    double* __restrict__ d_X_orth) {
    const int b = blockIdx.x;
    if (b >= B) return;

    const ChunkPairMeta m = meta[b];
    const size_t p_off = static_cast<size_t>(b) * static_cast<size_t>(P);
    const size_t m_off = static_cast<size_t>(b) * static_cast<size_t>(P) * static_cast<size_t>(P);

    __shared__ int s_first_kept;
    if (threadIdx.x == 0) {
        int fk = P;
        for (int k = 0; k < P; ++k) {
            if (d_W_S[p_off + k] > s_cut) {
                fk = k;
                break;
            }
        }
        s_first_kept = fk;
        d_n_can[b] = P - fk;
    }
    __syncthreads();

    const int fk = s_first_kept;
    const int n_can = P - fk;
    const int n2 = P * P;
    for (int t = threadIdx.x; t < n2; t += blockDim.x) {
        const int r = t % P;
        const int col = t / P;
        double val = 0.0;
        if (r < m.npao_u && col < n_can) {
            const int src_k = fk + col;
            val = d_inv_sqrt[p_off + r] * rsqrt(d_W_S[p_off + src_k]) * d_V_S[m_off + r + src_k * P];
        }
        d_X_orth[m_off + t] = val;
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

// Form T_pao, Tt_pao, and initial pair energies (e_init, e_os_init) in canonical PAO basis [0..n_can-1].
__global__ void form_t_tt_init_e_kernel(
    int B,
    int P,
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
    const size_t p_off = static_cast<size_t>(b) * static_cast<size_t>(P);
    const size_t m_off = static_cast<size_t>(b) * static_cast<size_t>(P) * static_cast<size_t>(P);

    double local_e = 0.0;
    double local_os = 0.0;
    const int n2 = P * P;
    for (int t = threadIdx.x; t < n2; t += blockDim.x) {
        const int r = t % P;
        const int c = t / P;
        if (r < na && c < na) {
            const double denom = -d_e_pao[p_off + r] - d_e_pao[p_off + c] + m.f_ii_jj;
            const double k_rc = d_K_can[m_off + r + c * P];
            const double k_cr = d_K_can[m_off + c + r * P];
            const double t_rc = k_rc / denom;
            const double t_cr = k_cr / denom;
            const double tt_rc = 2.0 * t_rc - t_cr;
            d_T_pao[m_off + t] = t_rc;
            d_Tt_pao[m_off + t] = tt_rc;
            local_e += k_rc * tt_rc;
            local_os += k_rc * t_rc;
        } else {
            d_T_pao[m_off + t] = 0.0;
            d_Tt_pao[m_off + t] = 0.0;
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

// Count retained PNOs from ascending eigenvalues of D_ij (padded dummies at bottom = -1e30, top at P-1).
__global__ void count_pnos_kernel(
    int B,
    int P,
    int min_pno,
    const ChunkPairMeta* __restrict__ meta,
    const int* __restrict__ d_n_can,
    const double* __restrict__ d_W_D,
    int* __restrict__ d_n_pno) {
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;

    const int na = d_n_can[b];
    const size_t p_off = static_cast<size_t>(b) * static_cast<size_t>(P);
    const double thresh = meta[b].pno_thresh;
    int kept = (min_pno < na) ? min_pno : na;
    for (int k = kept; k < na; ++k) {
        const double occ = d_W_D[p_off + (P - 1 - k)];
        if (fabs(occ) >= thresh) {
            ++kept;
        }
    }
    d_n_pno[b] = kept;
}

// Pack top n_pno[b] eigenvectors of D_ij (col-major [P, P]) into compact [P, Q] (descending order).
__global__ void pack_pno_sub_kernel(
    int B,
    int P,
    int Q,
    const int* __restrict__ d_n_can,
    const int* __restrict__ d_n_pno,
    const double* __restrict__ d_V_D,
    double* __restrict__ d_X_pno_sub) {
    const int b = blockIdx.x;
    if (b >= B) return;

    const int na = d_n_can[b];
    const int np = d_n_pno[b];
    const size_t src_base = static_cast<size_t>(b) * static_cast<size_t>(P) * static_cast<size_t>(P);
    const size_t dst_base = static_cast<size_t>(b) * static_cast<size_t>(P) * static_cast<size_t>(Q);
    const int total = P * Q;

    for (int t = threadIdx.x; t < total; t += blockDim.x) {
        const int r = t % P;
        const int col = t / P;
        double val = 0.0;
        if (r < na && col < np) {
            const int src_col = P - 1 - col;
            val = d_V_D[src_base + r + src_col * P];
        }
        d_X_pno_sub[dst_base + t] = val;
    }
}

// Compute truncated PNO pair energies (<K_pno, Tt_pno> and <K_pno, T_pno>) over active [0..n_pno-1].
__global__ void pno_trunc_energy_kernel(
    int B,
    int Q,
    const int* __restrict__ d_n_pno,
    const double* __restrict__ d_K_pno,
    const double* __restrict__ d_T_pno,
    const double* __restrict__ d_Tt_pno,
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
            local_e += k * d_Tt_pno[base + t];
            local_os += k * d_T_pno[base + t];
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

void host_lu_solve_fallback(
    const SharedMatrix& full_metric,
    const std::vector<int>& ribfs,
    int A,
    int P,
    int npao_u,
    double* col_major_i_qa) {
    const int naux_u = static_cast<int>(ribfs.size());
    if (naux_u == 0 || npao_u == 0) return;

    // Row-major submatrix for LAPACK (symmetric => identical to col-major)
    std::vector<double> mat(static_cast<size_t>(naux_u) * static_cast<size_t>(naux_u));
    for (int r = 0; r < naux_u; ++r) {
        const double* row = full_metric->pointer()[ribfs[r]];
        for (int c = 0; c < naux_u; ++c) {
            mat[static_cast<size_t>(r) * naux_u + c] = row[ribfs[c]];
        }
    }
    // Pack RHS compactly as col-major [naux_u, npao_u] -> C_DGESV expects row-major B[naux_u, nrhs]?
    // Psi4's C_DGESV wrapper takes (n, nrhs, A_col_major, lda, ipiv, B_col_major, ldb) directly via Fortran DGESV!
    // Wait: let's check Psi4's C_DGESV calling convention by using C_DGESV on col-major buffers directly,
    // or solving via Matrix + C_DGESV_wrapper-style transpose. Since Psi4's C_DGESV calls Fortran dgesv_
    // with column-major A(n, n) and B(n, nrhs):
    std::vector<double> rhs(static_cast<size_t>(naux_u) * static_cast<size_t>(npao_u));
    for (int c = 0; c < npao_u; ++c) {
        for (int r = 0; r < naux_u; ++r) {
            rhs[static_cast<size_t>(c) * naux_u + r] = col_major_i_qa[static_cast<size_t>(c) * A + r];
        }
    }
    std::vector<int> ipiv(naux_u, 0);
    int info = C_DGESV(naux_u, npao_u, mat.data(), naux_u, ipiv.data(), rhs.data(), naux_u);
    if (info != 0) {
        std::ostringstream msg;
        msg << "DLPNO cuEST PNO Transform: fallback host C_DGESV failed with info=" << info << ".";
        throw PSIEXCEPTION(msg.str());
    }
    std::memset(col_major_i_qa, 0, static_cast<size_t>(A) * static_cast<size_t>(P) * sizeof(double));
    for (int c = 0; c < npao_u; ++c) {
        for (int r = 0; r < naux_u; ++r) {
            col_major_i_qa[static_cast<size_t>(c) * A + r] = rhs[static_cast<size_t>(c) * naux_u + r];
        }
    }
}

}  // namespace

DlpnoGpuPnoOutput pno_transform_gpu(
    const std::shared_ptr<BasisSet>& basisset,
    const std::shared_ptr<BasisSet>& ribasis,
    const SharedMatrix& full_metric,
    const SharedMatrix& S_pao,
    const SharedMatrix& F_pao,
    const SharedMatrix& F_lmo,
    const std::vector<SharedMatrix>& qia,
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
    std::vector<double>& de_pno_ss) {
    using clock = std::chrono::steady_clock;
    auto secs_since = [](clock::time_point t0) {
        return std::chrono::duration<double>(clock::now() - t0).count();
    };

    const int nbf = basisset->nbf();
    const int naux = ribasis->nbf();
    const int n_lmo_pairs = static_cast<int>(ij_to_i_j.size());
    const int min_pno = options.get_int("MIN_PNOS");
    const double s_cut = options.get_double("S_CUT");

    outfile->Printf("\n  ==> Forming Pair Natural Orbitals (cuEST GPU) <==\n");

    K_iajb.resize(n_lmo_pairs);
    T_iajb.resize(n_lmo_pairs);
    Tt_iajb.resize(n_lmo_pairs);
    X_pno.resize(n_lmo_pairs);
    e_pno.resize(n_lmo_pairs);
    n_pno.resize(n_lmo_pairs, 0);
    de_pno.resize(n_lmo_pairs, 0.0);
    de_pno_os.resize(n_lmo_pairs, 0.0);
    de_pno_ss.resize(n_lmo_pairs, 0.0);

    DlpnoGpuPnoOutput out{};
    if (n_lmo_pairs == 0) {
        return out;
    }

    cuest_common::ensure_cuest_initialized();
    PnoCublasGuard cublas_guard;
    CusolverParamsGuard syev_params;

    size_t free_bytes = 0;
    const size_t budget = compute_pno_gpu_budget(options, &free_bytes);

    // 1. Collect unique pairs (i <= j) and group them into size buckets (N_aux_b, N_pao_b).
    std::map<std::pair<int, int>, std::vector<int>> buckets;
    size_t total_ribf_idx = 0;
    size_t total_pao_idx = 0;
    int n_unique = 0;
    for (int ij = 0; ij < n_lmo_pairs; ++ij) {
        if (ij_to_i_j[ij].first > ij_to_i_j[ij].second) continue;
        const int naux_u = static_cast<int>(lmopair_to_ribfs[ij].size());
        const int npao_u = static_cast<int>(lmopair_to_paos[ij].size());
        const int A = quantize_dim(naux_u);
        const int P = quantize_dim(npao_u);
        buckets[{A, P}].push_back(ij);
        total_ribf_idx += static_cast<size_t>(naux_u);
        total_pao_idx += static_cast<size_t>(npao_u);
        ++n_unique;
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

    std::vector<int> q_to_center(naux);
    for (int q = 0; q < naux; ++q) {
        q_to_center[q] = ribasis->function_to_center(q);
    }

    const size_t rem_budget = budget - global_bytes;
    const size_t max_chunk_target = std::min<size_t>(1536ULL << 20, rem_budget);

    double t_gather_s = 0.0;
    double t_metric_k_s = 0.0;
    double t_orth_can_s = 0.0;
    double t_pno_eig_s = 0.0;
    double t_d2h_scatter_s = 0.0;
    int potrf_fallbacks = 0;
    size_t n_chunks_total = 0;

    const double one = 1.0, zero = 0.0;

    // 3. Process each size bucket (A, P) in GPU-budgeted chunks.
    for (const auto& kv : buckets) {
        const int A = kv.first.first;
        const int P = kv.first.second;
        const auto& bucket_pairs = kv.second;
        const int bucket_total = static_cast<int>(bucket_pairs.size());

        // Size chunk B so both Stage 1 (metric+K_pao) and Stage 2 (PAO/PNO + syev workspace) fit in rem_budget.
        const size_t stage1_per_pair =
            (static_cast<size_t>(A) * A + 2ULL * static_cast<size_t>(A) * P + static_cast<size_t>(P) * P) * sizeof(double);
        const size_t stage2_fixed_per_pair =
            (10ULL * static_cast<size_t>(P) * P + 6ULL * static_cast<size_t>(P)) * sizeof(double);
        const size_t base_per_pair = std::max(stage1_per_pair, stage2_fixed_per_pair);

        int max_B = std::min(bucket_total, static_cast<int>(std::max<size_t>(1, max_chunk_target / std::max<size_t>(1, base_per_pair))));
        int chosen_B = 0;
        size_t syev_d_bytes = 0;
        size_t syev_h_bytes = 0;

        while (max_B >= 1) {
            size_t d_ws = 0, h_ws = 0;
            CHECK_CUSOLVER(cusolverDnXsyevBatched_bufferSize(
                cusolver_handle, syev_params.get(), CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_UPPER,
                static_cast<int64_t>(P), CUDA_R_64F, d_full_metric.get(), static_cast<int64_t>(P),
                CUDA_R_64F, d_full_metric.get(), CUDA_R_64F,
                &d_ws, &h_ws, static_cast<int64_t>(max_B)));
            const size_t peak_s1 = static_cast<size_t>(max_B) * stage1_per_pair;
            const size_t peak_s2 = static_cast<size_t>(max_B) * stage2_fixed_per_pair + d_ws;
            const size_t peak = std::max(peak_s1, peak_s2) + (8ULL << 20);
            if (peak <= rem_budget) {
                chosen_B = max_B;
                syev_d_bytes = d_ws;
                syev_h_bytes = h_ws;
                break;
            }
            if (max_B == 1) break;
            max_B /= 2;
        }

        if (chosen_B == 0) {
            std::ostringstream msg;
            msg << "DLPNO cuEST PNO Transform: even a 1-pair chunk for bucket (A=" << A << ", P=" << P
                << ") does not fit inside GPU budget " << budget << " B (remaining=" << rem_budget
                << " B, free=" << free_bytes << " B).";
            throw PSIEXCEPTION(msg.str());
        }

        for (int pos = 0; pos < bucket_total; pos += chosen_B) {
            const int B = std::min(chosen_B, bucket_total - pos);
            ++n_chunks_total;

            // Re-query exact syev workspace if tail chunk has B < chosen_B.
            size_t cur_syev_d_bytes = syev_d_bytes;
            size_t cur_syev_h_bytes = syev_h_bytes;
            if (B != chosen_B) {
                CHECK_CUSOLVER(cusolverDnXsyevBatched_bufferSize(
                    cusolver_handle, syev_params.get(), CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_UPPER,
                    static_cast<int64_t>(P), CUDA_R_64F, d_full_metric.get(), static_cast<int64_t>(P),
                    CUDA_R_64F, d_full_metric.get(), CUDA_R_64F,
                    &cur_syev_d_bytes, &cur_syev_h_bytes, static_cast<int64_t>(B)));
            }

            // ---- Stage 0: Host OpenMP gather of i_qa, j_qa (col-major [A, P]) & index tables ----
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
                const double scale = (i < ncore || j < ncore) ? t_cut_pno_core_scale : 1.0;
                h_meta[b] = {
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

            const size_t ap_stride = static_cast<size_t>(A) * static_cast<size_t>(P);
            const size_t aa_stride = static_cast<size_t>(A) * static_cast<size_t>(A);
            const size_t pp_stride = static_cast<size_t>(P) * static_cast<size_t>(P);

            std::vector<double> h_i_qa(static_cast<size_t>(B) * ap_stride, 0.0);
            std::vector<double> h_j_qa(static_cast<size_t>(B) * ap_stride, 0.0);

#pragma omp parallel for schedule(static)
            for (int b = 0; b < B; ++b) {
                const int ij = bucket_pairs[pos + b];
                const int i = ij_to_i_j[ij].first;
                const int j = ij_to_i_j[ij].second;
                const auto& ribfs = lmopair_to_ribfs[ij];
                const auto& paos = lmopair_to_paos[ij];
                const int naux_u = static_cast<int>(ribfs.size());
                const int npao_u = static_cast<int>(paos.size());
                double* dst_i = h_i_qa.data() + static_cast<size_t>(b) * ap_stride;
                double* dst_j = h_j_qa.data() + static_cast<size_t>(b) * ap_stride;

                for (int q_ij = 0; q_ij < naux_u; ++q_ij) {
                    const int q = ribfs[q_ij];
                    const int centerq = q_to_center[q];
                    const int i_loc = riatom_to_lmos_ext_dense[centerq][i];
                    const int j_loc = riatom_to_lmos_ext_dense[centerq][j];
                    const double* row_i = qia[q]->pointer()[i_loc];
                    const double* row_j = qia[q]->pointer()[j_loc];
                    const auto& pao_dense = riatom_to_paos_ext_dense[centerq];
                    for (int a_ij = 0; a_ij < npao_u; ++a_ij) {
                        const int p_loc = pao_dense[paos[a_ij]];
                        const size_t col_idx = static_cast<size_t>(a_ij) * A + q_ij;
                        dst_i[col_idx] = row_i[p_loc];
                        dst_j[col_idx] = row_j[p_loc];
                    }
                }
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

            // ---- Stage 1: Batched Cholesky J_ij \ i_qa + K_pao = Y^T * j_qa ----
            timer_on("cuEST PNO: Metric Solve + K_pao");
            auto t1 = clock::now();

            PnoGpuBuf<double> d_K_pao(static_cast<size_t>(B) * pp_stride, "DLPNO PNO K_pao");
            {
                PnoGpuBuf<double> d_A_metric(static_cast<size_t>(B) * aa_stride, "DLPNO PNO A_metric");
                PnoGpuBuf<double> d_i_qa(static_cast<size_t>(B) * ap_stride, "DLPNO PNO i_qa");
                PnoGpuBuf<double> d_j_qa(static_cast<size_t>(B) * ap_stride, "DLPNO PNO j_qa");

                CHECK_CUDA(cudaMemcpyAsync(d_i_qa.get(), h_i_qa.data(), h_i_qa.size() * sizeof(double),
                                           cudaMemcpyHostToDevice, stream_handle));
                CHECK_CUDA(cudaMemcpyAsync(d_j_qa.get(), h_j_qa.data(), h_j_qa.size() * sizeof(double),
                                           cudaMemcpyHostToDevice, stream_handle));

                gather_metric_padded_kernel<<<static_cast<unsigned int>(B), 256, 0, stream_handle>>>(
                    B, A, naux, d_meta.get(), d_ribf_idx.get(), d_full_metric.get(), d_A_metric.get());
                CHECK_CUDA(cudaGetLastError());

                std::vector<double*> h_A_ptrs(B), h_Y_ptrs(B);
                for (int b = 0; b < B; ++b) {
                    h_A_ptrs[b] = d_A_metric.get() + static_cast<size_t>(b) * aa_stride;
                    h_Y_ptrs[b] = d_i_qa.get() + static_cast<size_t>(b) * ap_stride;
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

                // Solve L * Z = i_qa, then L^T * Y = Z on GPU for all pairs.
                CHECK_CUBLAS(cublasDtrsmBatched(
                    cublas_handle, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT,
                    A, P, &one, d_A_ptrs.get(), A, d_Y_ptrs.get(), A, B));
                CHECK_CUBLAS(cublasDtrsmBatched(
                    cublas_handle, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_T, CUBLAS_DIAG_NON_UNIT,
                    A, P, &one, d_A_ptrs.get(), A, d_Y_ptrs.get(), A, B));

                // Defensively overwrite any non-SPD metric block with host LU solution.
                bool any_bad_potrf = false;
                for (int b = 0; b < B; ++b) {
                    if (h_potrf_info[b] != 0) {
                        any_bad_potrf = true;
                        break;
                    }
                }
                if (any_bad_potrf) {
                    CHECK_CUDA(cudaStreamSynchronize(stream_handle));
                    for (int b = 0; b < B; ++b) {
                        if (h_potrf_info[b] == 0) continue;
                        ++potrf_fallbacks;
                        const int ij = bucket_pairs[pos + b];
                        double* col_i = h_i_qa.data() + static_cast<size_t>(b) * ap_stride;
                        host_lu_solve_fallback(full_metric, lmopair_to_ribfs[ij], A, P, h_meta[b].npao_u, col_i);
                        CHECK_CUDA(cudaMemcpyAsync(d_i_qa.get() + static_cast<size_t>(b) * ap_stride,
                                                   col_i, ap_stride * sizeof(double),
                                                   cudaMemcpyHostToDevice, stream_handle));
                    }
                }

                // K_pao = Y^T * j_qa ([P, A] * [A, P] -> [P, P])
                CHECK_CUBLAS(cublasDgemmStridedBatched(
                    cublas_handle, CUBLAS_OP_T, CUBLAS_OP_N,
                    P, P, A,
                    &one, d_i_qa.get(), A, static_cast<long long>(ap_stride),
                    d_j_qa.get(), A, static_cast<long long>(ap_stride),
                    &zero, d_K_pao.get(), P, static_cast<long long>(pp_stride),
                    B));
                CHECK_CUDA(cudaStreamSynchronize(stream_handle));
            }
            // d_A_metric, d_i_qa, d_j_qa are now freed before Stage 2!
            t_metric_k_s += secs_since(t1);
            timer_off("cuEST PNO: Metric Solve + K_pao");

            // ---- Stage 2: PAO Canonical Orthogonalization + Canonical Fock ----
            timer_on("cuEST PNO: PAO Orthocanonicalize");
            auto t2 = clock::now();

            PnoGpuBuf<double> d_S_work(static_cast<size_t>(B) * pp_stride, "DLPNO PNO S/F_orth/D work");
            PnoGpuBuf<double> d_F_pao_b(static_cast<size_t>(B) * pp_stride, "DLPNO PNO F_pao_b");
            PnoGpuBuf<double> d_X_orth(static_cast<size_t>(B) * pp_stride, "DLPNO PNO X_orth");
            PnoGpuBuf<double> d_X_pao(static_cast<size_t>(B) * pp_stride, "DLPNO PNO X_pao");
            PnoGpuBuf<double> d_tmp1(static_cast<size_t>(B) * pp_stride, "DLPNO PNO tmp1");
            PnoGpuBuf<double> d_T_pao(static_cast<size_t>(B) * pp_stride, "DLPNO PNO T_pao");
            PnoGpuBuf<double> d_Tt_pao(static_cast<size_t>(B) * pp_stride, "DLPNO PNO Tt_pao");
            PnoGpuBuf<double> d_inv_sqrt(static_cast<size_t>(B) * P, "DLPNO PNO inv_sqrt");
            PnoGpuBuf<double> d_W(static_cast<size_t>(B) * P, "DLPNO PNO W");
            PnoGpuBuf<double> d_e_pao(static_cast<size_t>(B) * P, "DLPNO PNO e_pao");
            PnoGpuBuf<int> d_n_can(B, "DLPNO PNO n_can");
            PnoGpuBuf<int> d_syev_info(B, "DLPNO PNO syev info");
            PnoGpuBuf<char> d_syev_work(cur_syev_d_bytes, "DLPNO PNO syev dev ws");
            std::vector<char> h_syev_work(cur_syev_h_bytes);

            gather_pao_sf_norm_kernel<<<static_cast<unsigned int>(B), 256, 0, stream_handle>>>(
                B, P, nbf, d_meta.get(), d_pao_idx.get(), d_S_pao.get(), d_F_pao.get(),
                d_inv_sqrt.get(), d_S_work.get(), d_F_pao_b.get());
            CHECK_CUDA(cudaGetLastError());

            // 2a. Diagonalize normalized S_pao (ascending, padded dummies = -1.0 < S_CUT).
            CHECK_CUSOLVER(cusolverDnXsyevBatched(
                cusolver_handle, syev_params.get(), CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_UPPER,
                static_cast<int64_t>(P), CUDA_R_64F, d_S_work.get(), static_cast<int64_t>(P),
                CUDA_R_64F, d_W.get(), CUDA_R_64F,
                d_syev_work.get(), cur_syev_d_bytes,
                h_syev_work.empty() ? nullptr : h_syev_work.data(), cur_syev_h_bytes,
                d_syev_info.get(), static_cast<int64_t>(B)));

            std::vector<int> h_syev_info(B, 0);
            CHECK_CUDA(cudaMemcpyAsync(h_syev_info.data(), d_syev_info.get(), B * sizeof(int),
                                       cudaMemcpyDeviceToHost, stream_handle));
            CHECK_CUDA(cudaStreamSynchronize(stream_handle));
            for (int b = 0; b < B; ++b) {
                if (h_syev_info[b] != 0) {
                    std::ostringstream msg;
                    msg << "DLPNO cuEST PNO Transform: S_pao cusolverDnXsyevBatched failed at batch item "
                        << b << " with info=" << h_syev_info[b] << ".";
                    throw PSIEXCEPTION(msg.str());
                }
            }

            build_x_orth_kernel<<<static_cast<unsigned int>(B), 256, 0, stream_handle>>>(
                B, P, s_cut, d_meta.get(), d_inv_sqrt.get(), d_S_work.get(), d_W.get(),
                d_n_can.get(), d_X_orth.get());
            CHECK_CUDA(cudaGetLastError());

            // 2b. Form F_orth = X_orth^T * F_pao * X_orth and diagonalize.
            CHECK_CUBLAS(cublasDgemmStridedBatched(
                cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N,
                P, P, P, &one, d_F_pao_b.get(), P, static_cast<long long>(pp_stride),
                d_X_orth.get(), P, static_cast<long long>(pp_stride),
                &zero, d_tmp1.get(), P, static_cast<long long>(pp_stride), B));
            CHECK_CUBLAS(cublasDgemmStridedBatched(
                cublas_handle, CUBLAS_OP_T, CUBLAS_OP_N,
                P, P, P, &one, d_X_orth.get(), P, static_cast<long long>(pp_stride),
                d_tmp1.get(), P, static_cast<long long>(pp_stride),
                &zero, d_S_work.get(), P, static_cast<long long>(pp_stride), B));

            pad_sym_diag_kernel<<<static_cast<unsigned int>(B), 256, 0, stream_handle>>>(
                B, P, 1.0, 10.0, d_n_can.get(), d_S_work.get());
            CHECK_CUDA(cudaGetLastError());

            CHECK_CUSOLVER(cusolverDnXsyevBatched(
                cusolver_handle, syev_params.get(), CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_UPPER,
                static_cast<int64_t>(P), CUDA_R_64F, d_S_work.get(), static_cast<int64_t>(P),
                CUDA_R_64F, d_W.get(), CUDA_R_64F,
                d_syev_work.get(), cur_syev_d_bytes,
                h_syev_work.empty() ? nullptr : h_syev_work.data(), cur_syev_h_bytes,
                d_syev_info.get(), static_cast<int64_t>(B)));

            CHECK_CUDA(cudaMemcpyAsync(h_syev_info.data(), d_syev_info.get(), B * sizeof(int),
                                       cudaMemcpyDeviceToHost, stream_handle));
            CHECK_CUDA(cudaStreamSynchronize(stream_handle));
            for (int b = 0; b < B; ++b) {
                if (h_syev_info[b] != 0) {
                    std::ostringstream msg;
                    msg << "DLPNO cuEST PNO Transform: F_orth cusolverDnXsyevBatched failed at batch item "
                        << b << " with info=" << h_syev_info[b] << ".";
                    throw PSIEXCEPTION(msg.str());
                }
            }

            // Zero padded cols >= n_can in U_F (into d_tmp1) and copy physical eigenvalues into d_e_pao.
            finalize_eigvecs_kernel<<<static_cast<unsigned int>(B), 256, 0, stream_handle>>>(
                B, P, true, d_n_can.get(), d_S_work.get(), d_W.get(), d_tmp1.get(), d_e_pao.get());
            CHECK_CUDA(cudaGetLastError());

            // X_pao = X_orth * U_F
            CHECK_CUBLAS(cublasDgemmStridedBatched(
                cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N,
                P, P, P, &one, d_X_orth.get(), P, static_cast<long long>(pp_stride),
                d_tmp1.get(), P, static_cast<long long>(pp_stride),
                &zero, d_X_pao.get(), P, static_cast<long long>(pp_stride), B));

            // F_pao_can = X_pao^T * F_pao * X_pao (overwrites d_F_pao_b)
            CHECK_CUBLAS(cublasDgemmStridedBatched(
                cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N,
                P, P, P, &one, d_F_pao_b.get(), P, static_cast<long long>(pp_stride),
                d_X_pao.get(), P, static_cast<long long>(pp_stride),
                &zero, d_tmp1.get(), P, static_cast<long long>(pp_stride), B));
            CHECK_CUBLAS(cublasDgemmStridedBatched(
                cublas_handle, CUBLAS_OP_T, CUBLAS_OP_N,
                P, P, P, &one, d_X_pao.get(), P, static_cast<long long>(pp_stride),
                d_tmp1.get(), P, static_cast<long long>(pp_stride),
                &zero, d_F_pao_b.get(), P, static_cast<long long>(pp_stride), B));

            // K_pao_can = X_pao^T * K_pao * X_pao (overwrites d_K_pao)
            CHECK_CUBLAS(cublasDgemmStridedBatched(
                cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N,
                P, P, P, &one, d_K_pao.get(), P, static_cast<long long>(pp_stride),
                d_X_pao.get(), P, static_cast<long long>(pp_stride),
                &zero, d_tmp1.get(), P, static_cast<long long>(pp_stride), B));
            CHECK_CUBLAS(cublasDgemmStridedBatched(
                cublas_handle, CUBLAS_OP_T, CUBLAS_OP_N,
                P, P, P, &one, d_X_pao.get(), P, static_cast<long long>(pp_stride),
                d_tmp1.get(), P, static_cast<long long>(pp_stride),
                &zero, d_K_pao.get(), P, static_cast<long long>(pp_stride), B));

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
                B, P, d_meta.get(), d_n_can.get(), d_e_pao.get(), d_K_pao.get(),
                d_T_pao.get(), d_Tt_pao.get(), d_e_init.get(), d_e_os_init.get());
            CHECK_CUDA(cudaGetLastError());

            // D_ij = Tt_pao * T_pao^T + Tt_pao^T * T_pao (stored in d_S_work)
            CHECK_CUBLAS(cublasDgemmStridedBatched(
                cublas_handle, CUBLAS_OP_N, CUBLAS_OP_T,
                P, P, P, &one, d_Tt_pao.get(), P, static_cast<long long>(pp_stride),
                d_T_pao.get(), P, static_cast<long long>(pp_stride),
                &zero, d_S_work.get(), P, static_cast<long long>(pp_stride), B));
            CHECK_CUBLAS(cublasDgemmStridedBatched(
                cublas_handle, CUBLAS_OP_T, CUBLAS_OP_N,
                P, P, P, &one, d_Tt_pao.get(), P, static_cast<long long>(pp_stride),
                d_T_pao.get(), P, static_cast<long long>(pp_stride),
                &one, d_S_work.get(), P, static_cast<long long>(pp_stride), B));

            // Pad inactive diagonal with -(||D||_F + 1) so physical eigenvalues sit at top [P-n_can .. P-1].
            pad_sym_diag_kernel<<<static_cast<unsigned int>(B), 256, 0, stream_handle>>>(
                B, P, -1.0, 1.0, d_n_can.get(), d_S_work.get());
            CHECK_CUDA(cudaGetLastError());

            CHECK_CUSOLVER(cusolverDnXsyevBatched(
                cusolver_handle, syev_params.get(), CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_UPPER,
                static_cast<int64_t>(P), CUDA_R_64F, d_S_work.get(), static_cast<int64_t>(P),
                CUDA_R_64F, d_W.get(), CUDA_R_64F,
                d_syev_work.get(), cur_syev_d_bytes,
                h_syev_work.empty() ? nullptr : h_syev_work.data(), cur_syev_h_bytes,
                d_syev_info.get(), static_cast<int64_t>(B)));

            CHECK_CUDA(cudaMemcpyAsync(h_syev_info.data(), d_syev_info.get(), B * sizeof(int),
                                       cudaMemcpyDeviceToHost, stream_handle));
            CHECK_CUDA(cudaStreamSynchronize(stream_handle));
            for (int b = 0; b < B; ++b) {
                if (h_syev_info[b] != 0) {
                    std::ostringstream msg;
                    msg << "DLPNO cuEST PNO Transform: D_ij cusolverDnXsyevBatched failed at batch item "
                        << b << " with info=" << h_syev_info[b] << ".";
                    throw PSIEXCEPTION(msg.str());
                }
            }

            count_pnos_kernel<<<static_cast<unsigned int>((B + 127) / 128), 128, 0, stream_handle>>>(
                B, P, min_pno, d_meta.get(), d_n_can.get(), d_W.get(), d_n_pno.get());
            CHECK_CUDA(cudaGetLastError());

            std::vector<int> h_n_pno(B, 0);
            std::vector<double> h_e_init(B, 0.0), h_e_os_init(B, 0.0);
            CHECK_CUDA(cudaMemcpyAsync(h_n_pno.data(), d_n_pno.get(), B * sizeof(int),
                                       cudaMemcpyDeviceToHost, stream_handle));
            CHECK_CUDA(cudaMemcpyAsync(h_e_init.data(), d_e_init.get(), B * sizeof(double),
                                       cudaMemcpyDeviceToHost, stream_handle));
            CHECK_CUDA(cudaMemcpyAsync(h_e_os_init.data(), d_e_os_init.get(), B * sizeof(double),
                                       cudaMemcpyDeviceToHost, stream_handle));
            CHECK_CUDA(cudaStreamSynchronize(stream_handle));

            int max_np = 0;
            for (int b = 0; b < B; ++b) max_np = std::max(max_np, h_n_pno[b]);
            const int Q = (max_np > 0) ? std::min(P, quantize_dim(max_np)) : 0;

            std::vector<double> h_K_pno, h_T_pno, h_X_final, h_e_pno_out;
            std::vector<double> h_e_trunc(B, 0.0), h_e_os_trunc(B, 0.0);

            if (Q > 0) {
                const size_t pq_stride = static_cast<size_t>(P) * static_cast<size_t>(Q);
                const size_t qq_stride = static_cast<size_t>(Q) * static_cast<size_t>(Q);

                // Reuse d_X_orth for X_pno_sub [P, Q] and d_tmp1 for scratch [P, Q].
                pack_pno_sub_kernel<<<static_cast<unsigned int>(B), 256, 0, stream_handle>>>(
                    B, P, Q, d_n_can.get(), d_n_pno.get(), d_S_work.get(), d_X_orth.get());
                CHECK_CUDA(cudaGetLastError());

                PnoGpuBuf<double> d_F_pno(static_cast<size_t>(B) * qq_stride, "DLPNO PNO F_pno");
                PnoGpuBuf<double> d_U_pno(static_cast<size_t>(B) * qq_stride, "DLPNO PNO U_pno");
                PnoGpuBuf<double> d_W_pno(static_cast<size_t>(B) * Q, "DLPNO PNO W_pno");
                PnoGpuBuf<double> d_e_pno_b(static_cast<size_t>(B) * Q, "DLPNO PNO e_pno_b");
                PnoGpuBuf<double> d_K_pno(static_cast<size_t>(B) * qq_stride, "DLPNO PNO K_pno");
                PnoGpuBuf<double> d_T_pno(static_cast<size_t>(B) * qq_stride, "DLPNO PNO T_pno");
                PnoGpuBuf<double> d_Tt_pno(static_cast<size_t>(B) * qq_stride, "DLPNO PNO Tt_pno");

                // F_pno = X_pno_sub^T * F_pao_can * X_pno_sub ([Q, P] * [P, P] * [P, Q] -> [Q, Q])
                CHECK_CUBLAS(cublasDgemmStridedBatched(
                    cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N,
                    P, Q, P, &one, d_F_pao_b.get(), P, static_cast<long long>(pp_stride),
                    d_X_orth.get(), P, static_cast<long long>(pq_stride),
                    &zero, d_tmp1.get(), P, static_cast<long long>(pq_stride), B));
                CHECK_CUBLAS(cublasDgemmStridedBatched(
                    cublas_handle, CUBLAS_OP_T, CUBLAS_OP_N,
                    Q, Q, P, &one, d_X_orth.get(), P, static_cast<long long>(pq_stride),
                    d_tmp1.get(), P, static_cast<long long>(pq_stride),
                    &zero, d_F_pno.get(), Q, static_cast<long long>(qq_stride), B));

                pad_sym_diag_kernel<<<static_cast<unsigned int>(B), 256, 0, stream_handle>>>(
                    B, Q, 1.0, 10.0, d_n_pno.get(), d_F_pno.get());
                CHECK_CUDA(cudaGetLastError());

                size_t q_d_bytes = 0, q_h_bytes = 0;
                CHECK_CUSOLVER(cusolverDnXsyevBatched_bufferSize(
                    cusolver_handle, syev_params.get(), CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_UPPER,
                    static_cast<int64_t>(Q), CUDA_R_64F, d_F_pno.get(), static_cast<int64_t>(Q),
                    CUDA_R_64F, d_W_pno.get(), CUDA_R_64F,
                    &q_d_bytes, &q_h_bytes, static_cast<int64_t>(B)));

                PnoGpuBuf<char> d_q_work_extra;
                void* q_d_ptr = d_syev_work.get();
                size_t q_d_cap = cur_syev_d_bytes;
                if (q_d_bytes > q_d_cap) {
                    d_q_work_extra = PnoGpuBuf<char>(q_d_bytes, "DLPNO PNO Q syev ws");
                    q_d_ptr = d_q_work_extra.get();
                    q_d_cap = q_d_bytes;
                }
                if (q_h_bytes > h_syev_work.size()) {
                    h_syev_work.resize(q_h_bytes);
                }

                CHECK_CUSOLVER(cusolverDnXsyevBatched(
                    cusolver_handle, syev_params.get(), CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_UPPER,
                    static_cast<int64_t>(Q), CUDA_R_64F, d_F_pno.get(), static_cast<int64_t>(Q),
                    CUDA_R_64F, d_W_pno.get(), CUDA_R_64F,
                    q_d_ptr, q_d_bytes,
                    q_h_bytes == 0 ? nullptr : h_syev_work.data(), q_h_bytes,
                    d_syev_info.get(), static_cast<int64_t>(B)));

                CHECK_CUDA(cudaMemcpyAsync(h_syev_info.data(), d_syev_info.get(), B * sizeof(int),
                                           cudaMemcpyDeviceToHost, stream_handle));
                CHECK_CUDA(cudaStreamSynchronize(stream_handle));
                for (int b = 0; b < B; ++b) {
                    if (h_syev_info[b] != 0) {
                        std::ostringstream msg;
                        msg << "DLPNO cuEST PNO Transform: F_pno cusolverDnXsyevBatched failed at batch item "
                            << b << " with info=" << h_syev_info[b] << ".";
                        throw PSIEXCEPTION(msg.str());
                    }
                }

                // Reverse active cols to descending order (matching Psi4 canonicalizer) and zero padded cols.
                finalize_eigvecs_kernel<<<static_cast<unsigned int>(B), 256, 0, stream_handle>>>(
                    B, Q, true, d_n_pno.get(), d_F_pno.get(), d_W_pno.get(), d_U_pno.get(), d_e_pno_b.get());
                CHECK_CUDA(cudaGetLastError());

                // X_pno_can = X_pno_sub * U_pno ([P, Q] * [Q, Q] -> [P, Q], into d_S_work)
                CHECK_CUBLAS(cublasDgemmStridedBatched(
                    cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N,
                    P, Q, Q, &one, d_X_orth.get(), P, static_cast<long long>(pq_stride),
                    d_U_pno.get(), Q, static_cast<long long>(qq_stride),
                    &zero, d_S_work.get(), P, static_cast<long long>(pq_stride), B));

                // K_pno = X_pno_can^T * K_pao_can * X_pno_can
                CHECK_CUBLAS(cublasDgemmStridedBatched(
                    cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N,
                    P, Q, P, &one, d_K_pao.get(), P, static_cast<long long>(pp_stride),
                    d_S_work.get(), P, static_cast<long long>(pq_stride),
                    &zero, d_tmp1.get(), P, static_cast<long long>(pq_stride), B));
                CHECK_CUBLAS(cublasDgemmStridedBatched(
                    cublas_handle, CUBLAS_OP_T, CUBLAS_OP_N,
                    Q, Q, P, &one, d_S_work.get(), P, static_cast<long long>(pq_stride),
                    d_tmp1.get(), P, static_cast<long long>(pq_stride),
                    &zero, d_K_pno.get(), Q, static_cast<long long>(qq_stride), B));

                // T_pno = X_pno_can^T * T_pao * X_pno_can
                CHECK_CUBLAS(cublasDgemmStridedBatched(
                    cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N,
                    P, Q, P, &one, d_T_pao.get(), P, static_cast<long long>(pp_stride),
                    d_S_work.get(), P, static_cast<long long>(pq_stride),
                    &zero, d_tmp1.get(), P, static_cast<long long>(pq_stride), B));
                CHECK_CUBLAS(cublasDgemmStridedBatched(
                    cublas_handle, CUBLAS_OP_T, CUBLAS_OP_N,
                    Q, Q, P, &one, d_S_work.get(), P, static_cast<long long>(pq_stride),
                    d_tmp1.get(), P, static_cast<long long>(pq_stride),
                    &zero, d_T_pno.get(), Q, static_cast<long long>(qq_stride), B));

                // Tt_pno = X_pno_can^T * Tt_pao * X_pno_can
                CHECK_CUBLAS(cublasDgemmStridedBatched(
                    cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N,
                    P, Q, P, &one, d_Tt_pao.get(), P, static_cast<long long>(pp_stride),
                    d_S_work.get(), P, static_cast<long long>(pq_stride),
                    &zero, d_tmp1.get(), P, static_cast<long long>(pq_stride), B));
                CHECK_CUBLAS(cublasDgemmStridedBatched(
                    cublas_handle, CUBLAS_OP_T, CUBLAS_OP_N,
                    Q, Q, P, &one, d_S_work.get(), P, static_cast<long long>(pq_stride),
                    d_tmp1.get(), P, static_cast<long long>(pq_stride),
                    &zero, d_Tt_pno.get(), Q, static_cast<long long>(qq_stride), B));

                // X_final = X_pao * X_pno_can ([P, P] * [P, Q] -> [P, Q], into d_X_orth)
                CHECK_CUBLAS(cublasDgemmStridedBatched(
                    cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N,
                    P, Q, P, &one, d_X_pao.get(), P, static_cast<long long>(pp_stride),
                    d_S_work.get(), P, static_cast<long long>(pq_stride),
                    &zero, d_X_orth.get(), P, static_cast<long long>(pq_stride), B));

                // Truncated pair energies
                pno_trunc_energy_kernel<<<static_cast<unsigned int>(B), 256, 0, stream_handle>>>(
                    B, Q, d_n_pno.get(), d_K_pno.get(), d_T_pno.get(), d_Tt_pno.get(),
                    d_e_trunc.get(), d_e_os_trunc.get());
                CHECK_CUDA(cudaGetLastError());

                CHECK_CUDA(cudaStreamSynchronize(stream_handle));
                t_pno_eig_s += secs_since(t3);
                timer_off("cuEST PNO: PNO Eig + Canonicalize");

                // ---- Stage 4: Compact D2H + scatter to Psi4 Matrices ----
                timer_on("cuEST PNO: D2H + Scatter");
                auto t4 = clock::now();

                h_K_pno.resize(static_cast<size_t>(B) * qq_stride);
                h_T_pno.resize(static_cast<size_t>(B) * qq_stride);
                h_X_final.resize(static_cast<size_t>(B) * pq_stride);
                h_e_pno_out.resize(static_cast<size_t>(B) * Q);

                CHECK_CUDA(cudaMemcpyAsync(h_K_pno.data(), d_K_pno.get(), h_K_pno.size() * sizeof(double),
                                           cudaMemcpyDeviceToHost, stream_handle));
                CHECK_CUDA(cudaMemcpyAsync(h_T_pno.data(), d_T_pno.get(), h_T_pno.size() * sizeof(double),
                                           cudaMemcpyDeviceToHost, stream_handle));
                CHECK_CUDA(cudaMemcpyAsync(h_X_final.data(), d_X_orth.get(), h_X_final.size() * sizeof(double),
                                           cudaMemcpyDeviceToHost, stream_handle));
                CHECK_CUDA(cudaMemcpyAsync(h_e_pno_out.data(), d_e_pno_b.get(), h_e_pno_out.size() * sizeof(double),
                                           cudaMemcpyDeviceToHost, stream_handle));
                CHECK_CUDA(cudaMemcpyAsync(h_e_trunc.data(), d_e_trunc.get(), B * sizeof(double),
                                           cudaMemcpyDeviceToHost, stream_handle));
                CHECK_CUDA(cudaMemcpyAsync(h_e_os_trunc.data(), d_e_os_trunc.get(), B * sizeof(double),
                                           cudaMemcpyDeviceToHost, stream_handle));
                CHECK_CUDA(cudaStreamSynchronize(stream_handle));

#pragma omp parallel for schedule(static)
                for (int b = 0; b < B; ++b) {
                    const int ij = bucket_pairs[pos + b];
                    const int ji = ij_to_ji[ij];
                    const int i = ij_to_i_j[ij].first;
                    const int j = ij_to_i_j[ij].second;
                    const int np = h_n_pno[b];
                    const int npao_u = h_meta[b].npao_u;

                    auto K_mat = std::make_shared<Matrix>("K_pno", np, np);
                    auto T_mat = std::make_shared<Matrix>("T_pno", np, np);
                    auto X_mat = std::make_shared<Matrix>("X_pno", npao_u, np);
                    auto e_vec = std::make_shared<Vector>("e_pno", np);

                    if (np > 0) {
                        const double* src_k = h_K_pno.data() + static_cast<size_t>(b) * qq_stride;
                        const double* src_t = h_T_pno.data() + static_cast<size_t>(b) * qq_stride;
                        const double* src_x = h_X_final.data() + static_cast<size_t>(b) * pq_stride;
                        const double* src_e = h_e_pno_out.data() + static_cast<size_t>(b) * Q;

                        double** kp = K_mat->pointer();
                        double** tp = T_mat->pointer();
                        double** xp = X_mat->pointer();
                        double* ep = e_vec->pointer();

                        for (int r = 0; r < np; ++r) {
                            ep[r] = src_e[r];
                            for (int c = 0; c < np; ++c) {
                                kp[r][c] = src_k[static_cast<size_t>(c) * Q + r];
                                tp[r][c] = src_t[static_cast<size_t>(c) * Q + r];
                            }
                        }
                        for (int r = 0; r < npao_u; ++r) {
                            for (int c = 0; c < np; ++c) {
                                xp[r][c] = src_x[static_cast<size_t>(c) * P + r];
                            }
                        }
                    }

                    const double de_ij = h_e_init[b] - h_e_trunc[b];
                    const double de_os_ij = h_e_os_init[b] - h_e_os_trunc[b];
                    const double de_ss_ij = (h_e_init[b] - h_e_os_init[b]) - (h_e_trunc[b] - h_e_os_trunc[b]);

                    K_iajb[ij] = K_mat;
                    T_iajb[ij] = T_mat;
                    X_pno[ij] = X_mat;
                    e_pno[ij] = e_vec;
                    n_pno[ij] = np;
                    de_pno[ij] = de_ij;
                    de_pno_os[ij] = de_os_ij;
                    de_pno_ss[ij] = de_ss_ij;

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
                    }
                }
                t_d2h_scatter_s += secs_since(t4);
                timer_off("cuEST PNO: D2H + Scatter");
            } else {
                t_pno_eig_s += secs_since(t3);
                timer_off("cuEST PNO: PNO Eig + Canonicalize");
                for (int b = 0; b < B; ++b) {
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
                }
            }
        }
    }

    int pno_count_total = 0, pno_count_min = nbf, pno_count_max = 0;
    for (int ij = 0; ij < n_lmo_pairs; ++ij) {
        pno_count_total += n_pno[ij];
        pno_count_min = std::min(pno_count_min, n_pno[ij]);
        pno_count_max = std::max(pno_count_max, n_pno[ij]);
        out.de_pno_total += de_pno[ij];
        out.de_pno_total_os += de_pno_os[ij];
        out.de_pno_total_ss += de_pno_ss[ij];
    }

    outfile->Printf("  \n");
    outfile->Printf("    Natural Orbitals per Local MO pair:\n");
    outfile->Printf("      Avg: %3d NOs \n", pno_count_total / n_lmo_pairs);
    outfile->Printf("      Min: %3d NOs \n", pno_count_min);
    outfile->Printf("      Max: %3d NOs \n", pno_count_max);
    outfile->Printf("  \n");
    outfile->Printf("    PNO truncation energy = %.12f\n", out.de_pno_total);
    outfile->Printf(
        "\n    cuEST PNO Transform summary: gather=%.3fs, metric+K=%.3fs, orth+can=%.3fs, pno_eig=%.3fs, d2h+scatter=%.3fs\n"
        "      unique_pairs=%d, buckets=%zu, chunks=%zu, potrf_fallbacks=%d\n\n",
        t_gather_s, t_metric_k_s, t_orth_can_s, t_pno_eig_s, t_d2h_scatter_s,
        n_unique, buckets.size(), n_chunks_total, potrf_fallbacks);

#pragma omp parallel for schedule(static, 1)
    for (int ij = 0; ij < n_lmo_pairs; ++ij) {
        Tt_iajb[ij] = T_iajb[ij]->clone();
        Tt_iajb[ij]->scale(2.0);
        Tt_iajb[ij]->subtract(T_iajb[ij]->transpose());
    }

    return out;
}

}  // namespace dlpno
}  // namespace psi

#endif  // USING_cuEST
