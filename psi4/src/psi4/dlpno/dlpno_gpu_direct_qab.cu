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

#include "psi4/dlpno/dlpno_gpu_direct_qab.h"
#include "psi4/libfock/cuESTCommon.h"
#include "psi4/libfock/cuESTMemory.h"
#include "psi4/libmints/basisset.h"
#include "psi4/libmints/matrix.h"
#include "psi4/libmints/molecule.h"
#include "psi4/libmints/vector.h"
#include "psi4/liboptions/liboptions.h"
#include "psi4/libpsi4util/PsiOutStream.h"
#include "psi4/libpsi4util/exception.h"
#include "psi4/psi4-dec.h"

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cusolverDn.h>

#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <numeric>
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

inline void dq_check_cuda(cudaError_t err, const char* expr, int line) {
    if (err != cudaSuccess) {
        std::ostringstream oss;
        oss << "DLPNO DirectQab CUDA error at line " << line << " (" << expr
            << "): " << cudaGetErrorString(err);
        throw PSIEXCEPTION(oss.str());
    }
}

inline void dq_check_cublas(cublasStatus_t st, const char* expr, int line) {
    if (st != CUBLAS_STATUS_SUCCESS) {
        std::ostringstream oss;
        oss << "DLPNO DirectQab cuBLAS error at line " << line << " (" << expr
            << "): status=" << static_cast<int>(st);
        throw PSIEXCEPTION(oss.str());
    }
}

inline void dq_check_cusolver(cusolverStatus_t st, const char* expr, int line) {
    if (st != CUSOLVER_STATUS_SUCCESS) {
        std::ostringstream oss;
        oss << "DLPNO DirectQab cuSOLVER error at line " << line << " (" << expr
            << "): status=" << static_cast<int>(st);
        throw PSIEXCEPTION(oss.str());
    }
}

#define DQ_CHECK_CUDA(expr) dq_check_cuda((expr), #expr, __LINE__)
#define DQ_CHECK_CUBLAS(expr) dq_check_cublas((expr), #expr, __LINE__)
#define DQ_CHECK_CUSOLVER(expr) dq_check_cusolver((expr), #expr, __LINE__)

template <typename T>
class DqDevBuf {
   public:
    DqDevBuf() = default;
    explicit DqDevBuf(size_t n, const char* label) { ensure(n, label); }
    ~DqDevBuf() noexcept { reset(); }
    DqDevBuf(const DqDevBuf&) = delete;
    DqDevBuf& operator=(const DqDevBuf&) = delete;

    void ensure(size_t n, const char* label) {
        if (n <= cap_) return;
        reset();
        if (n == 0) return;
        cudaError_t err = cudaMalloc(reinterpret_cast<void**>(&ptr_), n * sizeof(T));
        if (err != cudaSuccess) {
            ptr_ = nullptr;
            cap_ = 0;
            size_t free_b = 0, total_b = 0;
            std::ostringstream oss;
            oss << "DLPNO DirectQab cudaMalloc failed for " << label << " (" << (n * sizeof(T))
                << " B): " << cudaGetErrorString(err);
            if (cuest_common::device_memory(&free_b, &total_b)) {
                oss << " (free=" << free_b << " B, total=" << total_b << " B)";
            }
            throw PSIEXCEPTION(oss.str());
        }
        cap_ = n;
    }

    void reset() noexcept {
        if (ptr_) {
            cudaFree(ptr_);
            ptr_ = nullptr;
        }
        cap_ = 0;
    }

    T* release() noexcept {
        T* p = ptr_;
        ptr_ = nullptr;
        cap_ = 0;
        return p;
    }

    T* get() noexcept { return ptr_; }
    const T* get() const noexcept { return ptr_; }
    size_t capacity() const noexcept { return cap_; }
    size_t bytes() const noexcept { return cap_ * sizeof(T); }

   private:
    T* ptr_ = nullptr;
    size_t cap_ = 0;
};

class DqCusolverParamsGuard {
   public:
    DqCusolverParamsGuard() { DQ_CHECK_CUSOLVER(cusolverDnCreateParams(&params_)); }
    ~DqCusolverParamsGuard() noexcept {
        if (params_) cusolverDnDestroyParams(params_);
    }
    cusolverDnParams_t get() const noexcept { return params_; }
    DqCusolverParamsGuard(const DqCusolverParamsGuard&) = delete;
    DqCusolverParamsGuard& operator=(const DqCusolverParamsGuard&) = delete;

   private:
    cusolverDnParams_t params_ = nullptr;
};

class DqCublasGuard {
   public:
    DqCublasGuard() {
        DQ_CHECK_CUBLAS(cublasGetMathMode(cublas_handle, &prev_math_));
        DQ_CHECK_CUBLAS(cublasGetPointerMode(cublas_handle, &prev_ptr_));
        DQ_CHECK_CUBLAS(cublasSetStream(cublas_handle, stream_handle));
        if (prev_math_ != CUBLAS_DEFAULT_MATH) {
            DQ_CHECK_CUBLAS(cublasSetMathMode(cublas_handle, CUBLAS_DEFAULT_MATH));
            changed_math_ = true;
        }
        if (prev_ptr_ != CUBLAS_POINTER_MODE_HOST) {
            DQ_CHECK_CUBLAS(cublasSetPointerMode(cublas_handle, CUBLAS_POINTER_MODE_HOST));
            changed_ptr_ = true;
        }
    }
    ~DqCublasGuard() noexcept {
        if (changed_math_) (void)cublasSetMathMode(cublas_handle, prev_math_);
        if (changed_ptr_) (void)cublasSetPointerMode(cublas_handle, prev_ptr_);
    }
    DqCublasGuard(const DqCublasGuard&) = delete;
    DqCublasGuard& operator=(const DqCublasGuard&) = delete;

   private:
    cublasMath_t prev_math_ = CUBLAS_DEFAULT_MATH;
    cublasPointerMode_t prev_ptr_ = CUBLAS_POINTER_MODE_HOST;
    bool changed_math_ = false;
    bool changed_ptr_ = false;
};

inline uint32_t expand_bits_10(uint32_t v) noexcept {
    v &= 0x3FFu;
    v = (v | (v << 16)) & 0x030000FFu;
    v = (v | (v << 8)) & 0x0300F00Fu;
    v = (v | (v << 4)) & 0x030C30C3u;
    v = (v | (v << 2)) & 0x09249249u;
    return v;
}

// Gather selected rows of row-major [nbf, nbf] d_Cpao -> row-major [n_rows, nbf] d_dst.
// Grid: (n_rows), Block: 256.
__global__ void direct_qab_gather_rows_kernel(
    int n_rows,
    int nbf,
    const int* __restrict__ row_indices,
    const double* __restrict__ d_src,
    double* __restrict__ d_dst) {
    const int r = static_cast<int>(blockIdx.x);
    if (r >= n_rows) return;
    const int src_row = row_indices[r];
    const double* s = d_src + static_cast<size_t>(src_row) * static_cast<size_t>(nbf);
    double* d = d_dst + static_cast<size_t>(r) * static_cast<size_t>(nbf);
    for (int c = static_cast<int>(threadIdx.x); c < nbf; c += static_cast<int>(blockDim.x)) {
        d[c] = s[c];
    }
}

// Gather selected columns of symmetric col-major [naux, naux] d_Jhalf -> col-major [naux, n_q] d_Jhalf_sub.
// Grid: (n_q), Block: 256.
__global__ void direct_qab_gather_jhalf_cols_kernel(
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

// Fused DOI_uv + riatom_to_paos_ext exact mask kernel on raw unfitted slab d_R_slab[n_q, n_u, n_v].
// Zeroes any element (ql, u_loc, v_loc) unless:
//   d_doi_mask[u * nbf + v] != 0 &&
//   d_atom_pao_dense[center(q) * nbf + u] >= 0 &&
//   d_atom_pao_dense[center(q) * nbf + v] >= 0.
// Grid: dim3(n_q, n_u, 1), Block: 256.
__global__ void direct_qab_mask_slab_kernel(
    int n_q,
    int n_u,
    int n_v,
    int nbf,
    const int* __restrict__ d_q_indices,
    const int* __restrict__ d_q_to_center,
    const int* __restrict__ d_u_paos,
    const int* __restrict__ d_v_paos,
    const uint8_t* __restrict__ d_doi_mask,
    const int* __restrict__ d_atom_pao_dense,
    double* __restrict__ d_R_slab) {
    const int ql = static_cast<int>(blockIdx.x);
    const int u_loc = static_cast<int>(blockIdx.y);
    if (ql >= n_q || u_loc >= n_u) return;

    const int q = d_q_indices[ql];
    const int cQ = d_q_to_center[q];
    const int u = d_u_paos[u_loc];
    const size_t nbf_sz = static_cast<size_t>(nbf);
    const int* atom_row = d_atom_pao_dense + static_cast<size_t>(cQ) * nbf_sz;
    double* r_row = d_R_slab + (static_cast<size_t>(ql) * static_cast<size_t>(n_u) + static_cast<size_t>(u_loc)) *
                                   static_cast<size_t>(n_v);

    if (atom_row[u] < 0) {
        for (int v_loc = static_cast<int>(threadIdx.x); v_loc < n_v; v_loc += static_cast<int>(blockDim.x)) {
            r_row[v_loc] = 0.0;
        }
        return;
    }

    const uint8_t* doi_row = d_doi_mask + static_cast<size_t>(u) * nbf_sz;
    for (int v_loc = static_cast<int>(threadIdx.x); v_loc < n_v; v_loc += static_cast<int>(blockDim.x)) {
        const int v = d_v_paos[v_loc];
        if (!doi_row[v] || atom_row[v] < 0) {
            r_row[v_loc] = 0.0;
        }
    }
}

}  // namespace

void dlpno_build_jhalf_on_gpu(
    const SharedMatrix& full_metric,
    size_t naux,
    double condition,
    size_t plan_persistent,
    size_t budget,
    size_t free_bytes,
    double*& out_d_Jhalf,
    int& n_dropped_eigs) {
    if (out_d_Jhalf) {
        cudaFree(out_d_Jhalf);
        out_d_Jhalf = nullptr;
    }
    n_dropped_eigs = 0;
    if (naux == 0) return;

    cuest_common::ensure_cuest_initialized();
    DqCublasGuard cublas_guard;
    DQ_CHECK_CUSOLVER(cusolverDnSetStream(cusolver_handle, stream_handle));

    const size_t jhalf_bytes = naux * naux * sizeof(double);
    DqCusolverParamsGuard syev_params;
    DqDevBuf<double> d_U(naux * naux, "DLPNO metric eigenvectors");
    DqDevBuf<double> d_W(naux, "DLPNO metric eigenvalues");

    size_t work_dev_bytes = 0;
    size_t work_host_bytes = 0;
    DQ_CHECK_CUSOLVER(cusolverDnXsyevd_bufferSize(
        cusolver_handle, syev_params.get(), CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_UPPER,
        static_cast<int64_t>(naux), CUDA_R_64F, d_U.get(), static_cast<int64_t>(naux),
        CUDA_R_64F, d_W.get(), CUDA_R_64F, &work_dev_bytes, &work_host_bytes));

    const size_t syev_phase_bytes = jhalf_bytes + naux * sizeof(double) + work_dev_bytes + sizeof(int);
    const size_t gemm_phase_bytes = 3 * jhalf_bytes + 2 * naux * sizeof(double);
    const size_t metric_peak = plan_persistent + std::max(syev_phase_bytes, gemm_phase_bytes);
    if (budget > 0 && metric_peak > budget) {
        std::ostringstream msg;
        msg << "DLPNO cuEST DF Ints (Metric J^1/2): required " << metric_peak
            << " B exceeds GPU budget " << budget << " B (plan_persistent=" << plan_persistent
            << " B, naux=" << naux << ", work_dev=" << work_dev_bytes << " B, free=" << free_bytes << " B).";
        throw PSIEXCEPTION(msg.str());
    }

    const size_t temp_peak = std::max(syev_phase_bytes, gemm_phase_bytes) - jhalf_bytes;
    cuest_common::print_memory_row("Metric J^1/2", jhalf_bytes, temp_peak);

    DqDevBuf<uint8_t> d_work(work_dev_bytes, "DLPNO xsyevd device scratch");
    std::vector<uint8_t> h_work(work_host_bytes, 0);
    DqDevBuf<int> d_info(1, "DLPNO xsyevd info");

    DQ_CHECK_CUDA(cudaMemcpyAsync(d_U.get(), full_metric->pointer()[0], jhalf_bytes,
                                  cudaMemcpyHostToDevice, stream_handle));
    DQ_CHECK_CUDA(cudaMemsetAsync(d_W.get(), 0, naux * sizeof(double), stream_handle));
    if (work_dev_bytes > 0) {
        DQ_CHECK_CUDA(cudaMemsetAsync(d_work.get(), 0, work_dev_bytes, stream_handle));
    }
    DQ_CHECK_CUDA(cudaMemsetAsync(d_info.get(), 0, sizeof(int), stream_handle));
    DQ_CHECK_CUSOLVER(cusolverDnXsyevd(
        cusolver_handle, syev_params.get(), CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_UPPER,
        static_cast<int64_t>(naux), CUDA_R_64F, d_U.get(), static_cast<int64_t>(naux),
        CUDA_R_64F, d_W.get(), CUDA_R_64F,
        work_dev_bytes > 0 ? static_cast<void*>(d_work.get()) : nullptr, work_dev_bytes,
        work_host_bytes > 0 ? static_cast<void*>(h_work.data()) : nullptr, work_host_bytes,
        d_info.get()));

    int h_info = 0;
    std::vector<double> h_W(naux);
    DQ_CHECK_CUDA(cudaMemcpyAsync(&h_info, d_info.get(), sizeof(int), cudaMemcpyDeviceToHost, stream_handle));
    DQ_CHECK_CUDA(cudaMemcpyAsync(h_W.data(), d_W.get(), naux * sizeof(double), cudaMemcpyDeviceToHost, stream_handle));
    DQ_CHECK_CUDA(cudaStreamSynchronize(stream_handle));

    const char* force_syev_env = std::getenv("PSI4_DLPNO_FORCE_SYEV_FALLBACK");
    const bool force_syev_fb = (force_syev_env != nullptr && force_syev_env[0] == '1');
    if (h_info != 0 || force_syev_fb) {
        outfile->Printf("    DLPNO cuEST DF Ints: cusolverDnXsyevd returned info=%d; falling back to host LAPACK.\n",
                        h_info);
        auto U_host = std::make_shared<Matrix>("DLPNO metric eigvecs (host fallback)", naux, naux);
        auto W_host = std::make_shared<Vector>("DLPNO metric eigvals (host fallback)", naux);
        full_metric->diagonalize(U_host, W_host, ascending);
        std::memcpy(h_W.data(), W_host->pointer(), naux * sizeof(double));
        std::vector<double> h_U_colmaj(naux * naux);
        double** up = U_host->pointer();
        for (size_t c = 0; c < naux; ++c) {
            for (size_t r = 0; r < naux; ++r) {
                h_U_colmaj[r + c * naux] = up[r][c];
            }
        }
        DQ_CHECK_CUDA(cudaMemcpyAsync(d_U.get(), h_U_colmaj.data(), jhalf_bytes,
                                      cudaMemcpyHostToDevice, stream_handle));
        DQ_CHECK_CUDA(cudaStreamSynchronize(stream_handle));
    }

    d_work.reset();
    d_info.reset();
    h_work.clear();
    h_work.shrink_to_fit();

    const double lam_max = (naux > 0) ? h_W[naux - 1] : 0.0;
    const double thresh = condition * lam_max;
    std::vector<double> h_S(naux, 0.0);
    for (size_t k = 0; k < naux; ++k) {
        if (h_W[k] > thresh && h_W[k] > 0.0) {
            h_S[k] = std::sqrt(h_W[k]);
        } else {
            ++n_dropped_eigs;
        }
    }

    DqDevBuf<double> d_Jhalf(naux * naux, "DLPNO J^{+1/2}");
    DqDevBuf<double> d_S(naux, "DLPNO sqrt eigenvalues");
    DqDevBuf<double> d_US(naux * naux, "DLPNO scaled eigenvectors");
    DQ_CHECK_CUDA(cudaMemcpyAsync(d_S.get(), h_S.data(), naux * sizeof(double), cudaMemcpyHostToDevice, stream_handle));

    DQ_CHECK_CUBLAS(cublasDdgmm(
        cublas_handle, CUBLAS_SIDE_RIGHT, static_cast<int>(naux), static_cast<int>(naux),
        d_U.get(), static_cast<int>(naux), d_S.get(), 1, d_US.get(), static_cast<int>(naux)));

    const double one = 1.0, zero = 0.0;
    DQ_CHECK_CUBLAS(cublasDgemm(
        cublas_handle, CUBLAS_OP_N, CUBLAS_OP_T,
        static_cast<int>(naux), static_cast<int>(naux), static_cast<int>(naux),
        &one, d_US.get(), static_cast<int>(naux), d_U.get(), static_cast<int>(naux),
        &zero, d_Jhalf.get(), static_cast<int>(naux)));
    DQ_CHECK_CUDA(cudaStreamSynchronize(stream_handle));
    out_d_Jhalf = d_Jhalf.release();
}

std::vector<uint32_t> dlpno_atom_morton_codes(const std::shared_ptr<Molecule>& molecule) {
    const int natom = molecule ? molecule->natom() : 0;
    std::vector<uint32_t> codes(natom, 0);
    if (natom <= 1) return codes;

    double xmin = 1e300, xmax = -1e300;
    double ymin = 1e300, ymax = -1e300;
    double zmin = 1e300, zmax = -1e300;
    for (int a = 0; a < natom; ++a) {
        const Vector3 xyz = molecule->xyz(a);
        xmin = std::min(xmin, xyz[0]);
        xmax = std::max(xmax, xyz[0]);
        ymin = std::min(ymin, xyz[1]);
        ymax = std::max(ymax, xyz[1]);
        zmin = std::min(zmin, xyz[2]);
        zmax = std::max(zmax, xyz[2]);
    }
    const double dx = xmax - xmin;
    const double dy = ymax - ymin;
    const double dz = zmax - zmin;
    const double span = std::max({dx, dy, dz, 1e-12});

    for (int a = 0; a < natom; ++a) {
        const Vector3 xyz = molecule->xyz(a);
        const auto norm10 = [&](double val, double vmin) -> uint32_t {
            const double t = std::max(0.0, std::min(1.0, (val - vmin) / span));
            return static_cast<uint32_t>(std::min(1023.0, std::floor(t * 1023.0 + 1e-9)));
        };
        const uint32_t ix = norm10(xyz[0], xmin);
        const uint32_t iy = norm10(xyz[1], ymin);
        const uint32_t iz = norm10(xyz[2], zmin);
        codes[a] = expand_bits_10(ix) | (expand_bits_10(iy) << 1) | (expand_bits_10(iz) << 2);
    }
    return codes;
}

struct DlpnoDirectQabStreamer::Impl {
    std::shared_ptr<BasisSet> primary;
    std::shared_ptr<BasisSet> auxiliary;
    std::shared_ptr<Molecule> molecule;
    SharedMatrix full_metric;
    SharedMatrix C_pao;
    SharedMatrix DOI_uv;
    std::vector<std::vector<int>> riatom_to_paos_ext_dense;
    double t_cut_do_uv = 0.0;
    Options& options;

    int nbf = 0;
    int naux = 0;
    int natom = 0;
    std::vector<int> q_to_center;
    std::vector<int> pao_to_center;

    // Device state (lazily populated by ensure_device(), freed by release_device())
    std::unique_ptr<CuestDfPlanCache> df_cache;
    DqDevBuf<double> d_Cpao;
    DqDevBuf<uint8_t> d_doi_mask;
    DqDevBuf<int> d_atom_pao_dense;
    DqDevBuf<int> d_q_to_center;
    bool static_meta_ready = false;

    // Reusable streaming buffers (freed on release_device())
    DqDevBuf<int> d_row_idx;
    DqDevBuf<double> d_Cleft_batch;
    DqDevBuf<double> d_Cright_batch;
    DqDevBuf<double> d_B_batch;
    DqDevBuf<double> d_Jhalf_sub;
    DqDevBuf<double> d_R_slab;
    DqDevBuf<int> d_q_indices;
    DqDevBuf<int> d_u_paos;
    DqDevBuf<int> d_v_paos;
    DqDevBuf<int> d_pao_to_u;
    DqDevBuf<int> d_pao_to_v;

    // Last sweep telemetry
    size_t last_cuest_calls = 0;
    size_t last_q_slabs = 0;
    double last_cuest_s = 0.0;
    double last_unfit_s = 0.0;
    double last_mask_s = 0.0;
    double last_cb_s = 0.0;

    Impl(std::shared_ptr<BasisSet> prim,
         std::shared_ptr<BasisSet> aux,
         std::shared_ptr<Molecule> mol,
         const SharedMatrix& metric,
         const SharedMatrix& cpao,
         const SharedMatrix& doi_uv,
         const std::vector<std::vector<int>>& ext_dense,
         double t_cut,
         Options& opts,
         std::unique_ptr<CuestDfPlanCache> existing_cache)
        : primary(std::move(prim)),
          auxiliary(std::move(aux)),
          molecule(std::move(mol)),
          full_metric(metric),
          C_pao(cpao),
          DOI_uv(doi_uv),
          riatom_to_paos_ext_dense(ext_dense),
          t_cut_do_uv(t_cut),
          options(opts),
          df_cache(std::move(existing_cache)) {
        nbf = primary ? primary->nbf() : 0;
        naux = auxiliary ? auxiliary->nbf() : 0;
        natom = molecule ? molecule->natom() : 0;
        q_to_center.resize(naux);
        for (int q = 0; q < naux; ++q) q_to_center[q] = auxiliary->function_to_center(q);
        pao_to_center.resize(nbf);
        for (int u = 0; u < nbf; ++u) pao_to_center[u] = primary->function_to_center(u);
    }

    size_t device_resident_bytes() const noexcept {
        size_t total = 0;
        if (df_cache) {
            if (df_cache->mo_ints) total += df_cache->mo_ints->persistent_device_bytes();
            if (df_cache->d_Jhalf) total += df_cache->naux * df_cache->naux * sizeof(double);
        }
        total += d_Cpao.bytes() + d_doi_mask.bytes() + d_atom_pao_dense.bytes() + d_q_to_center.bytes();
        return total;
    }

    void release_scratch() noexcept {
        d_row_idx.reset();
        d_Cleft_batch.reset();
        d_Cright_batch.reset();
        d_B_batch.reset();
        d_Jhalf_sub.reset();
        d_R_slab.reset();
        d_q_indices.reset();
        d_u_paos.reset();
        d_v_paos.reset();
        d_pao_to_u.reset();
        d_pao_to_v.reset();
    }

    void release_device() noexcept {
        release_scratch();
        d_Cpao.reset();
        d_doi_mask.reset();
        d_atom_pao_dense.reset();
        d_q_to_center.reset();
        static_meta_ready = false;
        if (df_cache) {
            df_cache->reset();
            df_cache.reset();
        }
    }

    ~Impl() noexcept { release_device(); }
};

DlpnoDirectQabStreamer::DlpnoDirectQabStreamer(
    std::shared_ptr<BasisSet> primary,
    std::shared_ptr<BasisSet> auxiliary,
    std::shared_ptr<Molecule> molecule,
    const SharedMatrix& full_metric,
    const SharedMatrix& C_pao,
    const SharedMatrix& DOI_uv,
    const std::vector<std::vector<int>>& riatom_to_paos_ext_dense,
    double t_cut_do_uv,
    Options& options,
    std::unique_ptr<CuestDfPlanCache> existing_cache)
    : impl_(std::make_unique<Impl>(std::move(primary),
                                   std::move(auxiliary),
                                   std::move(molecule),
                                   full_metric,
                                   C_pao,
                                   DOI_uv,
                                   riatom_to_paos_ext_dense,
                                   t_cut_do_uv,
                                   options,
                                   std::move(existing_cache))) {}

DlpnoDirectQabStreamer::~DlpnoDirectQabStreamer() noexcept {
    if (impl_) impl_->release_device();
}

DirectQabTilePlan DlpnoDirectQabStreamer::build_tile_plan(int target_tile_u, size_t streamer_budget_hint) const {
    DirectQabTilePlan plan;
    plan.nbf = impl_->nbf;
    plan.naux = impl_->naux;
    plan.natom = impl_->natom;
    if (plan.nbf == 0 || plan.naux == 0 || plan.natom == 0) return plan;

    // 1. Sort atoms in 3D Morton Z-order.
    const std::vector<uint32_t> codes = dlpno_atom_morton_codes(impl_->molecule);
    plan.morton_atoms.resize(plan.natom);
    std::iota(plan.morton_atoms.begin(), plan.morton_atoms.end(), 0);
    std::sort(plan.morton_atoms.begin(), plan.morton_atoms.end(), [&](int a, int b) {
        if (codes[a] != codes[b]) return codes[a] < codes[b];
        return a < b;
    });
    plan.atom_morton_rank.assign(plan.natom, 0);
    for (int rank = 0; rank < plan.natom; ++rank) {
        plan.atom_morton_rank[plan.morton_atoms[rank]] = rank;
    }

    // Build global-atom-indexed aux function CSR.
    plan.q_to_atom = impl_->q_to_center;
    plan.atom_q_off.assign(plan.natom + 1, 0);
    for (int q = 0; q < plan.naux; ++q) {
        plan.atom_q_off[plan.q_to_atom[q] + 1]++;
    }
    for (int a = 0; a < plan.natom; ++a) {
        plan.atom_q_off[a + 1] += plan.atom_q_off[a];
    }
    plan.atom_q_list.assign(plan.naux, 0);
    std::vector<int> q_cur = plan.atom_q_off;
    for (int q = 0; q < plan.naux; ++q) {
        const int a = plan.q_to_atom[q];
        plan.atom_q_list[q_cur[a]++] = q;
    }

    // 2. Sort all PAOs by parent atom Morton rank.
    std::vector<int> sorted_paos(plan.nbf);
    std::iota(sorted_paos.begin(), sorted_paos.end(), 0);
    std::sort(sorted_paos.begin(), sorted_paos.end(), [&](int u, int v) {
        const int ru = plan.atom_morton_rank[impl_->pao_to_center[u]];
        const int rv = plan.atom_morton_rank[impl_->pao_to_center[v]];
        if (ru != rv) return ru < rv;
        return u < v;
    });

    // 3. Determine target_tile_u.
    int tile_u = target_tile_u;
    if (tile_u <= 0) {
        if (const char* env_tu = std::getenv("PSI4_DLPNO_DIRECT_TILE_U"); env_tu && env_tu[0] != '\0') {
            const int parsed = std::atoi(env_tu);
            if (parsed > 0) tile_u = parsed;
        }
    }
    if (tile_u <= 0) {
        const double* const* doi_p = impl_->DOI_uv->pointer();
        const double t_cut = impl_->t_cut_do_uv;
        size_t total_deg = 0;
#pragma omp parallel for schedule(static) reduction(+ : total_deg)
        for (int u = 0; u < plan.nbf; ++u) {
            const double* row = doi_p[u];
            size_t cnt = 0;
            for (int v = 0; v < plan.nbf; ++v) {
                if (std::fabs(row[v]) > t_cut) ++cnt;
            }
            total_deg += cnt;
        }
        const size_t avg_v_upper = std::max<size_t>(1, (total_deg / static_cast<size_t>(plan.nbf) + 1) / 2);
        size_t eff_budget = streamer_budget_hint;
        if (eff_budget == 0) {
            size_t free_b = 0, total_b = 0;
            const int cap_mb = impl_->options.get_int("DLPNO_GPU_MEMORY_MB");
            if (cap_mb > 0) {
                eff_budget = (static_cast<size_t>(cap_mb) << 20) / 2;
            } else if (cuest_common::device_memory(&free_b, &total_b)) {
                eff_budget = free_b / 2;
            } else {
                eff_budget = 8ULL << 30;
            }
        }
        const size_t res_est = impl_->device_resident_bytes();
        if (eff_budget > res_est + (32ULL << 20)) {
            eff_budget -= res_est;
        }
        const size_t per_u_bytes = static_cast<size_t>(plan.naux) * avg_v_upper * sizeof(double);
        const size_t target_tile_bytes = std::max<size_t>(16ULL << 20, eff_budget / 4);
        const size_t raw_u = std::max<size_t>(1, target_tile_bytes / std::max<size_t>(1, per_u_bytes));
        tile_u = static_cast<int>(std::min<size_t>(static_cast<size_t>(plan.nbf), std::min<size_t>(384ULL, raw_u)));
        // Under explicit tight DLPNO_GPU_MEMORY_MB (<= 4 GiB), ensure multi-tile streaming (T >= 4)
        // is exercised even on medium/small test molecules.
        const int cap_mb = impl_->options.get_int("DLPNO_GPU_MEMORY_MB");
        if (cap_mb > 0 && cap_mb <= 4096 && plan.nbf >= 16) {
            tile_u = std::min(tile_u, std::max(4, plan.nbf / 4));
        }
    }
    tile_u = std::max(1, std::min(plan.nbf, tile_u));

    // 4. Partition sorted_paos into contiguous Morton tiles U_0 .. U_{T-1}.
    const int n_tiles = (plan.nbf + tile_u - 1) / tile_u;
    plan.tiles.resize(n_tiles);
    plan.tile_of_pao.assign(plan.nbf, -1);
    for (int t = 0; t < n_tiles; ++t) {
        const int beg = t * tile_u;
        const int end = std::min(plan.nbf, beg + tile_u);
        auto& tile = plan.tiles[t];
        tile.tile_id = t;
        tile.u_paos.assign(sorted_paos.begin() + beg, sorted_paos.begin() + end);
        tile.n_v_diag = static_cast<int>(tile.u_paos.size());
        for (int u : tile.u_paos) {
            plan.tile_of_pao[u] = t;
        }
    }

    // 5. Build V_upper(t) = U_t || V_strict_upper(t) and active_q_atoms(t) in parallel over tiles.
    const double* const* doi_p = impl_->DOI_uv->pointer();
    const double t_cut = impl_->t_cut_do_uv;

#pragma omp parallel for schedule(dynamic, 1)
    for (int t = 0; t < n_tiles; ++t) {
        auto& tile = plan.tiles[t];
        const int n_u = static_cast<int>(tile.u_paos.size());

        // Find all v with tile(v) > t that have |DOI_uv(u, v)| > t_cut for some u in U_t.
        std::vector<uint8_t> v_mark(plan.nbf, 0);
        for (int ui = 0; ui < n_u; ++ui) {
            const int u = tile.u_paos[ui];
            const double* doi_u = doi_p[u];
            for (int v = 0; v < plan.nbf; ++v) {
                if (plan.tile_of_pao[v] > t && std::fabs(doi_u[v]) > t_cut) {
                    v_mark[v] = 1;
                }
            }
        }

        tile.v_paos = tile.u_paos;  // First n_v_diag entries are ALWAYS U_t (diagonal block).
        // Append V_strict_upper(t) in Morton order (scanning sorted_paos starting after tile t).
        const int strict_start = (t + 1) * tile_u;
        for (int idx = strict_start; idx < plan.nbf; ++idx) {
            const int v = sorted_paos[idx];
            if (v_mark[v]) tile.v_paos.push_back(v);
        }

        // Determine active_q_atoms(t) in Morton atom order (short-circuiting on first surviving (u,v) pair).
        std::vector<int> u_in_a, v_in_a;
        u_in_a.reserve(n_u);
        v_in_a.reserve(tile.v_paos.size());
        for (int rank = 0; rank < plan.natom; ++rank) {
            const int A = plan.morton_atoms[rank];
            if (plan.atom_q_off[A] == plan.atom_q_off[A + 1]) continue;
            const auto& ext_d = impl_->riatom_to_paos_ext_dense[A];
            u_in_a.clear();
            for (int u : tile.u_paos) {
                if (ext_d[u] >= 0) u_in_a.push_back(u);
            }
            if (u_in_a.empty()) continue;
            v_in_a.clear();
            for (int v : tile.v_paos) {
                if (ext_d[v] >= 0) v_in_a.push_back(v);
            }
            if (v_in_a.empty()) continue;

            bool active = false;
            for (int u : u_in_a) {
                const double* doi_u = doi_p[u];
                for (int v : v_in_a) {
                    if (std::fabs(doi_u[v]) > t_cut) {
                        active = true;
                        break;
                    }
                }
                if (active) break;
            }
            if (active) {
                tile.active_q_atoms.push_back(A);
            }
        }
    }

    return plan;
}

void DlpnoDirectQabStreamer::ensure_device(size_t budget_bytes) {
    if (impl_->nbf == 0 || impl_->naux == 0) return;

    cuest_common::ensure_cuest_initialized();
    const bool mixed_precision = impl_->options.get_bool("CUEST_MIXED_PRECISION");
    cuest_common::configure_math_mode(mixed_precision);

    size_t free_bytes = 0, total_bytes = 0;
    if (!cuest_common::device_memory(&free_bytes, &total_bytes)) {
        throw PSIEXCEPTION("DLPNO DirectQabStreamer: failed to query GPU memory via cudaMemGetInfo.");
    }
    const size_t headroom = std::min<size_t>(512ULL << 20, total_bytes / 10);
    const size_t avail_free = (free_bytes > headroom) ? (free_bytes - headroom) : (free_bytes / 2);
    const int cap_mb = impl_->options.get_int("DLPNO_GPU_MEMORY_MB");
    const size_t cap_bytes = (cap_mb > 0) ? (static_cast<size_t>(cap_mb) << 20) : 0;

    size_t budget = budget_bytes;
    if (budget == 0) {
        budget = (cap_bytes > 0) ? std::min(cap_bytes, avail_free) : avail_free;
    }

    const double pq_tol =
        std::min(impl_->options.get_double("INTS_TOLERANCE"), impl_->options.get_double("DLPNO_AO_INTS_TOL"));
    const double df_cond = impl_->options.get_double("DF_FITTING_CONDITION");
    const size_t naux_sz = static_cast<size_t>(impl_->naux);
    const size_t nbf_sz = static_cast<size_t>(impl_->nbf);
    const size_t natom_sz = static_cast<size_t>(impl_->natom);
    const size_t jhalf_bytes = naux_sz * naux_sz * sizeof(double);

    const bool cache_valid = impl_->df_cache && impl_->df_cache->mo_ints && impl_->df_cache->d_Jhalf &&
                             impl_->df_cache->primary == impl_->primary.get() &&
                             impl_->df_cache->auxiliary == impl_->auxiliary.get() &&
                             impl_->df_cache->naux == naux_sz && impl_->df_cache->pq_tol == pq_tol &&
                             impl_->df_cache->condition == df_cond;

    if (!cache_valid) {
        if (impl_->df_cache) {
            impl_->df_cache->reset();
            impl_->df_cache.reset();
            if (cuest_common::device_memory(&free_bytes, &total_bytes)) {
                const size_t af = (free_bytes > headroom) ? (free_bytes - headroom) : (free_bytes / 2);
                if (budget_bytes == 0) budget = (cap_bytes > 0) ? std::min(cap_bytes, af) : af;
            }
        }
        if (!impl_->auxiliary->has_puream()) {
            throw PSIEXCEPTION(
                "DLPNO cuEST DirectQabStreamer requires a spherical-harmonic auxiliary basis; '" +
                impl_->auxiliary->name() + "' is Cartesian.");
        }

        // Reserve room for J^{+1/2} and static metadata when negotiating cuESTMOInts plan direct/stored mode.
        const size_t static_meta_bytes =
            nbf_sz * nbf_sz * sizeof(double) + nbf_sz * nbf_sz * sizeof(uint8_t) +
            natom_sz * nbf_sz * sizeof(int) + naux_sz * sizeof(int);
        const size_t plan_budget =
            (budget > jhalf_bytes + static_meta_bytes + (64ULL << 20))
                ? (budget - jhalf_bytes - static_meta_bytes)
                : budget;

        auto cache = std::make_unique<CuestDfPlanCache>();
        cache->mo_ints = std::make_unique<cuESTMOInts>(impl_->primary, impl_->auxiliary, impl_->options, plan_budget, pq_tol);
        const size_t plan_persistent = cache->mo_ints->persistent_device_bytes();
        dlpno_build_jhalf_on_gpu(impl_->full_metric, naux_sz, df_cond, plan_persistent,
                                 budget, free_bytes, cache->d_Jhalf, cache->n_dropped_eigs);
        cache->naux = naux_sz;
        cache->pq_tol = pq_tol;
        cache->condition = df_cond;
        cache->primary = impl_->primary.get();
        cache->auxiliary = impl_->auxiliary.get();
        impl_->df_cache = std::move(cache);
    }

    if (!impl_->static_meta_ready) {
        SharedMatrix C_paoT = impl_->C_pao->transpose();
        impl_->d_Cpao.ensure(nbf_sz * nbf_sz, "DirectQab d_Cpao");
        DQ_CHECK_CUDA(cudaMemcpyAsync(impl_->d_Cpao.get(), C_paoT->pointer()[0],
                                      nbf_sz * nbf_sz * sizeof(double), cudaMemcpyHostToDevice, stream_handle));

        std::vector<uint8_t> h_doi_mask(nbf_sz * nbf_sz, 0);
        const double* const* doi_p = impl_->DOI_uv->pointer();
        const double t_cut = impl_->t_cut_do_uv;
#pragma omp parallel for schedule(static)
        for (int u = 0; u < impl_->nbf; ++u) {
            const double* row = doi_p[u];
            uint8_t* dst = h_doi_mask.data() + static_cast<size_t>(u) * nbf_sz;
            for (int v = 0; v < impl_->nbf; ++v) {
                dst[v] = (std::fabs(row[v]) > t_cut) ? 1u : 0u;
            }
        }
        impl_->d_doi_mask.ensure(nbf_sz * nbf_sz, "DirectQab d_doi_mask");
        DQ_CHECK_CUDA(cudaMemcpyAsync(impl_->d_doi_mask.get(), h_doi_mask.data(),
                                      h_doi_mask.size() * sizeof(uint8_t), cudaMemcpyHostToDevice, stream_handle));

        std::vector<int> h_atom_pao_dense(natom_sz * nbf_sz, -1);
#pragma omp parallel for schedule(static)
        for (int a = 0; a < impl_->natom; ++a) {
            std::memcpy(h_atom_pao_dense.data() + static_cast<size_t>(a) * nbf_sz,
                        impl_->riatom_to_paos_ext_dense[a].data(), nbf_sz * sizeof(int));
        }
        impl_->d_atom_pao_dense.ensure(h_atom_pao_dense.size(), "DirectQab d_atom_pao_dense");
        DQ_CHECK_CUDA(cudaMemcpyAsync(impl_->d_atom_pao_dense.get(), h_atom_pao_dense.data(),
                                      h_atom_pao_dense.size() * sizeof(int), cudaMemcpyHostToDevice, stream_handle));

        impl_->d_q_to_center.ensure(naux_sz, "DirectQab d_q_to_center");
        DQ_CHECK_CUDA(cudaMemcpyAsync(impl_->d_q_to_center.get(), impl_->q_to_center.data(),
                                      naux_sz * sizeof(int), cudaMemcpyHostToDevice, stream_handle));
        DQ_CHECK_CUDA(cudaStreamSynchronize(stream_handle));
        impl_->static_meta_ready = true;
    }
}

void DlpnoDirectQabStreamer::release_device() noexcept {
    if (impl_) impl_->release_device();
}

size_t DlpnoDirectQabStreamer::device_resident_bytes() const noexcept {
    return impl_ ? impl_->device_resident_bytes() : 0;
}

std::unique_ptr<CuestDfPlanCache> DlpnoDirectQabStreamer::release_plan_cache() noexcept {
    if (!impl_) return nullptr;
    impl_->release_scratch();
    impl_->d_Cpao.reset();
    impl_->d_doi_mask.reset();
    impl_->d_atom_pao_dense.reset();
    impl_->d_q_to_center.reset();
    impl_->static_meta_ready = false;
    return std::move(impl_->df_cache);
}

void DlpnoDirectQabStreamer::stream_tiles(
    const DirectQabTilePlan& plan,
    const std::vector<int>& active_tile_ids,
    const std::vector<std::vector<int>>& tile_active_q_atoms,
    size_t streamer_vram_budget,
    const std::function<void(int tile_id)>& on_tile_begin,
    const std::function<void(const DirectQabSlabView&)>& on_q_slab,
    const std::function<void(int tile_id)>& on_tile_end) {
    using clock = std::chrono::steady_clock;
    auto secs_since = [](clock::time_point t0) {
        return std::chrono::duration<double>(clock::now() - t0).count();
    };

    impl_->last_cuest_calls = 0;
    impl_->last_q_slabs = 0;
    impl_->last_cuest_s = 0.0;
    impl_->last_unfit_s = 0.0;
    impl_->last_mask_s = 0.0;
    impl_->last_cb_s = 0.0;

    if (active_tile_ids.empty() || plan.nbf == 0 || plan.naux == 0) return;

    ensure_device(streamer_vram_budget);
    DqCublasGuard cublas_guard;

    cuESTMOInts& mo_ints = *impl_->df_cache->mo_ints;
    const double* d_Jhalf = impl_->df_cache->d_Jhalf;
    const size_t nbf_sz = static_cast<size_t>(plan.nbf);
    const size_t naux_sz = static_cast<size_t>(plan.naux);

    // Effective transient VRAM available for d_B_batch + cuEST temp workspace + d_R_slab.
    size_t free_b = 0, total_b = 0;
    size_t avail_vram = streamer_vram_budget;
    if (cuest_common::device_memory(&free_b, &total_b)) {
        const size_t headroom = std::min<size_t>(256ULL << 20, total_b / 16);
        const size_t live_free = (free_b > headroom) ? (free_b - headroom) : (free_b / 2);
        const size_t held_already = impl_->d_B_batch.bytes() + impl_->d_R_slab.bytes() +
                                    impl_->d_Jhalf_sub.bytes() + impl_->d_Cleft_batch.bytes() +
                                    impl_->d_Cright_batch.bytes();
        const size_t live_avail = live_free + held_already;
        const size_t res_bytes = impl_->device_resident_bytes();
        if (streamer_vram_budget > res_bytes) {
            avail_vram = std::min(live_avail, streamer_vram_budget - res_bytes);
        } else {
            avail_vram = live_avail;
        }
    }
    avail_vram = std::max<size_t>(avail_vram, 64ULL << 20);

    // Precompute intersected Q-atom lists per entry in active_tile_ids.
    const size_t n_act_tiles = active_tile_ids.size();
    std::vector<std::vector<int>> eff_q_atoms(n_act_tiles);
    std::vector<uint8_t> atom_mask(plan.natom, 0);
    for (size_t i = 0; i < n_act_tiles; ++i) {
        const int t = active_tile_ids[i];
        const auto& tile = plan.tiles[t];
        if (tile.u_paos.empty() || tile.v_paos.empty() || tile.active_q_atoms.empty()) continue;
        if (tile_active_q_atoms.empty()) {
            eff_q_atoms[i] = tile.active_q_atoms;
        } else if (static_cast<size_t>(t) < tile_active_q_atoms.size() && !tile_active_q_atoms[t].empty()) {
            for (int A : tile_active_q_atoms[t]) {
                if (A >= 0 && A < plan.natom) atom_mask[A] = 1;
            }
            for (int A : tile.active_q_atoms) {
                if (atom_mask[A]) eff_q_atoms[i].push_back(A);
            }
            for (int A : tile_active_q_atoms[t]) {
                if (A >= 0 && A < plan.natom) atom_mask[A] = 0;
            }
        }
    }

    int env_q_slab = 0;
    if (const char* env_qs = std::getenv("PSI4_DLPNO_DIRECT_Q_SLAB"); env_qs && env_qs[0] != '\0') {
        env_q_slab = std::atoi(env_qs);
    }
    const int cap_mb = impl_->options.get_int("DLPNO_GPU_MEMORY_MB");
    const double one = 1.0, zero = 0.0;

    std::vector<int> h_pao_to_u(plan.nbf, -1);
    std::vector<int> h_pao_to_v(plan.nbf, -1);
    impl_->d_pao_to_u.ensure(nbf_sz, "DirectQab d_pao_to_u");
    impl_->d_pao_to_v.ensure(nbf_sz, "DirectQab d_pao_to_v");

    size_t idx = 0;
    while (idx < n_act_tiles) {
        // Tiles with no active Q-atoms still fire on_tile_begin/on_tile_end in exact order.
        if (eff_q_atoms[idx].empty()) {
            const int t = active_tile_ids[idx];
            auto tcb0 = clock::now();
            if (on_tile_begin) on_tile_begin(t);
            if (on_tile_end) on_tile_end(t);
            impl_->last_cb_s += secs_since(tcb0);
            ++idx;
            continue;
        }

        // Release previous super-call's scratch (including d_B_batch) so cuESTMOInts::compute_3c_ints
        // gets maximum live transient VRAM, and re-query live free memory after any callback allocations.
        impl_->d_R_slab.reset();
        impl_->d_Jhalf_sub.reset();
        impl_->d_B_batch.reset();

        if (cuest_common::device_memory(&free_b, &total_b)) {
            const size_t headroom = std::min<size_t>(256ULL << 20, total_b / 16);
            const size_t live_free = (free_b > headroom) ? (free_b - headroom) : (free_b / 2);
            const size_t held_already = impl_->d_Cleft_batch.bytes() + impl_->d_Cright_batch.bytes();
            const size_t live_avail = live_free + held_already;
            const size_t res_bytes = impl_->device_resident_bytes();
            if (streamer_vram_budget > res_bytes) {
                avail_vram = std::min(live_avail, streamer_vram_budget - res_bytes);
            } else {
                avail_vram = live_avail;
            }
            avail_vram = std::max<size_t>(avail_vram, 64ULL << 20);
        }

        // Greedily pack consecutive non-empty tiles into one batched compute_3c_ints call.
        std::vector<size_t> batch_indices;
        std::vector<uint64_t> nleft_vec, nright_vec;
        size_t batch_b_elems = 0;
        size_t batch_c_rows = 0;
        size_t chosen_var = 0;
        size_t chosen_temp_ws = 0;
        cuestStatus_t last_fail_status = CUEST_STATUS_SUCCESS;
        size_t max_var_tried = 0;
        size_t min_queried_temp = std::numeric_limits<size_t>::max();

        auto probe_batch = [&](const std::vector<uint64_t>& nl, const std::vector<uint64_t>& nr,
                               size_t b_el, size_t c_rows, size_t& out_var, size_t& out_temp) -> bool {
            const size_t b_bytes = b_el * sizeof(double);
            const size_t c_bytes = c_rows * nbf_sz * sizeof(double) + c_rows * sizeof(int);
            // Leave headroom for cuEST temp workspace + a minimum Q-slab during unfit.
            if (b_bytes + c_bytes + (16ULL << 20) >= avail_vram) return false;
            const size_t rem_for_ws = avail_vram - b_bytes - c_bytes;
            for (size_t var_try : dlpno_build_cuest_var_candidates(rem_for_ws)) {
                max_var_tried = std::max(max_var_tried, var_try);
                cuestWorkspaceDescriptor_t desc{};
                cuestStatus_t st = CUEST_STATUS_SUCCESS;
                if (mo_ints.try_query_3c_ints_workspace(nl, nr, var_try, &desc, &st)) {
                    min_queried_temp = std::min(min_queried_temp, desc.deviceBufferSizeInBytes);
                    if (desc.deviceBufferSizeInBytes <= rem_for_ws) {
                        out_var = var_try;
                        out_temp = desc.deviceBufferSizeInBytes;
                        return true;
                    }
                } else {
                    last_fail_status = st;
                }
            }
            return false;
        };

        constexpr size_t kMaxBatchTiles = 16;
        for (size_t j = idx; j < n_act_tiles && batch_indices.size() < kMaxBatchTiles; ++j) {
            if (eff_q_atoms[j].empty()) break;
            const int t = active_tile_ids[j];
            const auto& tile = plan.tiles[t];
            const uint64_t nu = static_cast<uint64_t>(tile.u_paos.size());
            const uint64_t nv = static_cast<uint64_t>(tile.v_paos.size());
            const size_t tile_b_el = naux_sz * static_cast<size_t>(nu) * static_cast<size_t>(nv);
            const size_t cand_b_el = batch_b_elems + tile_b_el;
            const size_t cand_c_rows = batch_c_rows + static_cast<size_t>(nu) + static_cast<size_t>(nv);

            // Cap batch d_B_batch to <= 70% of avail_vram when packing multiple tiles so unfit slabs stay healthy.
            if (!batch_indices.empty() && cand_b_el * sizeof(double) > (avail_vram * 7) / 10) {
                break;
            }

            std::vector<uint64_t> nl_try = nleft_vec;
            std::vector<uint64_t> nr_try = nright_vec;
            nl_try.push_back(nu);
            nr_try.push_back(nv);

            size_t var_ok = 0, temp_ok = 0;
            if (probe_batch(nl_try, nr_try, cand_b_el, cand_c_rows, var_ok, temp_ok)) {
                batch_indices.push_back(j);
                nleft_vec = std::move(nl_try);
                nright_vec = std::move(nr_try);
                batch_b_elems = cand_b_el;
                batch_c_rows = cand_c_rows;
                chosen_var = var_ok;
                chosen_temp_ws = temp_ok;
            } else {
                break;
            }
        }

        if (batch_indices.empty()) {
            const int t = active_tile_ids[idx];
            const auto& tile = plan.tiles[t];
            std::ostringstream oss;
            oss << "DLPNO DirectQabStreamer: even single tile " << t << " (n_u=" << tile.u_paos.size()
                << ", n_v=" << tile.v_paos.size() << ", naux=" << plan.naux
                << ", B_bytes=" << (naux_sz * tile.u_paos.size() * tile.v_paos.size() * sizeof(double))
                << " B) does not fit inside streamer VRAM budget (" << avail_vram << " B";
            if (min_queried_temp != std::numeric_limits<size_t>::max()) {
                oss << ", min DFMO scratch=" << min_queried_temp << " B";
            }
            if (max_var_tried > 0) {
                oss << ", max_var_tried=" << max_var_tried << " B";
            }
            if (last_fail_status != CUEST_STATUS_SUCCESS) {
                oss << ", last_cuest_status=" << cuest_common::status_name(last_fail_status)
                    << "(" << static_cast<int>(last_fail_status) << ")";
            }
            oss << ").";
            throw PSIEXCEPTION(oss.str());
        }

        // Gather concatenated d_Cleft_batch and d_Cright_batch on GPU from d_Cpao.
        std::vector<int> h_left_rows, h_right_rows;
        std::vector<size_t> tile_b_off(batch_indices.size(), 0);
        size_t tot_left = 0, tot_right = 0, cur_b_off = 0;
        for (size_t k = 0; k < batch_indices.size(); ++k) {
            const auto& tile = plan.tiles[active_tile_ids[batch_indices[k]]];
            tile_b_off[k] = cur_b_off;
            cur_b_off += naux_sz * tile.u_paos.size() * tile.v_paos.size();
            tot_left += tile.u_paos.size();
            tot_right += tile.v_paos.size();
        }
        h_left_rows.reserve(tot_left);
        h_right_rows.reserve(tot_right);
        for (size_t k = 0; k < batch_indices.size(); ++k) {
            const auto& tile = plan.tiles[active_tile_ids[batch_indices[k]]];
            h_left_rows.insert(h_left_rows.end(), tile.u_paos.begin(), tile.u_paos.end());
            h_right_rows.insert(h_right_rows.end(), tile.v_paos.begin(), tile.v_paos.end());
        }

        impl_->d_Cleft_batch.ensure(tot_left * nbf_sz, "DirectQab d_Cleft_batch");
        impl_->d_Cright_batch.ensure(tot_right * nbf_sz, "DirectQab d_Cright_batch");
        impl_->d_row_idx.ensure(std::max(tot_left, tot_right), "DirectQab d_row_idx");

        DQ_CHECK_CUDA(cudaMemcpyAsync(impl_->d_row_idx.get(), h_left_rows.data(),
                                      tot_left * sizeof(int), cudaMemcpyHostToDevice, stream_handle));
        direct_qab_gather_rows_kernel<<<static_cast<unsigned int>(tot_left), 256, 0, stream_handle>>>(
            static_cast<int>(tot_left), plan.nbf, impl_->d_row_idx.get(),
            impl_->d_Cpao.get(), impl_->d_Cleft_batch.get());
        DQ_CHECK_CUDA(cudaGetLastError());

        DQ_CHECK_CUDA(cudaMemcpyAsync(impl_->d_row_idx.get(), h_right_rows.data(),
                                      tot_right * sizeof(int), cudaMemcpyHostToDevice, stream_handle));
        direct_qab_gather_rows_kernel<<<static_cast<unsigned int>(tot_right), 256, 0, stream_handle>>>(
            static_cast<int>(tot_right), plan.nbf, impl_->d_row_idx.get(),
            impl_->d_Cpao.get(), impl_->d_Cright_batch.get());
        DQ_CHECK_CUDA(cudaGetLastError());

        // Allocate d_B_batch (may shrink/grow cleanly) and run ONE batched cuESTMOInts::compute_3c_ints pass.
        if (batch_b_elems > impl_->d_B_batch.capacity()) {
            impl_->d_B_batch.reset();
        }
        impl_->d_B_batch.ensure(batch_b_elems, "DirectQab d_B_batch");
        const size_t max_temp_bytes =
            (avail_vram > batch_b_elems * sizeof(double) + (tot_left + tot_right) * nbf_sz * sizeof(double))
                ? (avail_vram - batch_b_elems * sizeof(double) - (tot_left + tot_right) * nbf_sz * sizeof(double))
                : chosen_temp_ws;

        auto tc0 = clock::now();
        mo_ints.compute_3c_ints(nleft_vec, nright_vec, impl_->d_Cleft_batch.get(), impl_->d_Cright_batch.get(),
                                impl_->d_B_batch.get(), chosen_var, max_temp_bytes);
        DQ_CHECK_CUDA(cudaStreamSynchronize(stream_handle));
        impl_->last_cuest_s += secs_since(tc0);
        impl_->last_cuest_calls++;

        // Release C_batch staging before slab unfitting so d_R_slab gets maximum room.
        impl_->d_Cleft_batch.reset();
        impl_->d_Cright_batch.reset();

        // Process each tile in this completed super-call in strict order.
        for (size_t k = 0; k < batch_indices.size(); ++k) {
            const size_t act_i = batch_indices[k];
            const int t = active_tile_ids[act_i];
            const auto& tile = plan.tiles[t];
            const int n_u = static_cast<int>(tile.u_paos.size());
            const int n_v = static_cast<int>(tile.v_paos.size());
            const size_t M_t = static_cast<size_t>(n_u) * static_cast<size_t>(n_v);
            if (M_t > static_cast<size_t>(INT_MAX)) {
                throw PSIEXCEPTION("DLPNO DirectQabStreamer: tile M_t = n_u * n_v exceeds INT_MAX for cuBLAS.");
            }
            const double* d_B_t = impl_->d_B_batch.get() + tile_b_off[k];

            // Upload per-tile PAO index maps once per tile.
            std::fill(h_pao_to_u.begin(), h_pao_to_u.end(), -1);
            std::fill(h_pao_to_v.begin(), h_pao_to_v.end(), -1);
            for (int ul = 0; ul < n_u; ++ul) h_pao_to_u[tile.u_paos[ul]] = ul;
            for (int vl = 0; vl < n_v; ++vl) h_pao_to_v[tile.v_paos[vl]] = vl;

            impl_->d_u_paos.ensure(static_cast<size_t>(n_u), "DirectQab d_u_paos");
            impl_->d_v_paos.ensure(static_cast<size_t>(n_v), "DirectQab d_v_paos");
            DQ_CHECK_CUDA(cudaMemcpyAsync(impl_->d_u_paos.get(), tile.u_paos.data(),
                                          static_cast<size_t>(n_u) * sizeof(int), cudaMemcpyHostToDevice, stream_handle));
            DQ_CHECK_CUDA(cudaMemcpyAsync(impl_->d_v_paos.get(), tile.v_paos.data(),
                                          static_cast<size_t>(n_v) * sizeof(int), cudaMemcpyHostToDevice, stream_handle));
            DQ_CHECK_CUDA(cudaMemcpyAsync(impl_->d_pao_to_u.get(), h_pao_to_u.data(),
                                          nbf_sz * sizeof(int), cudaMemcpyHostToDevice, stream_handle));
            DQ_CHECK_CUDA(cudaMemcpyAsync(impl_->d_pao_to_v.get(), h_pao_to_v.data(),
                                          nbf_sz * sizeof(int), cudaMemcpyHostToDevice, stream_handle));

            auto tcb_beg = clock::now();
            if (on_tile_begin) on_tile_begin(t);
            impl_->last_cb_s += secs_since(tcb_beg);

            // Size Q-slabs aligned to atom boundaries (fitting d_R_slab + d_Jhalf_sub cleanly inside remaining VRAM).
            const size_t per_q_slab_bytes = (M_t + naux_sz) * sizeof(double);
            size_t avail_for_slab = (avail_vram > impl_->d_B_batch.bytes() + (32ULL << 20))
                                        ? (avail_vram - impl_->d_B_batch.bytes() - (32ULL << 20))
                                        : (64ULL << 20);
            if (cuest_common::device_memory(&free_b, &total_b)) {
                const size_t live_slab_cap =
                    (free_b + impl_->d_R_slab.bytes() + impl_->d_Jhalf_sub.bytes()) / 3;
                avail_for_slab = std::min(avail_for_slab, std::max<size_t>(live_slab_cap, per_q_slab_bytes));
            }
            const size_t target_slab_bytes = std::min<size_t>(1ULL << 30, avail_for_slab);
            int max_q_slab = static_cast<int>(
                std::max<size_t>(1ULL, std::min<size_t>(2048ULL, target_slab_bytes / std::max<size_t>(1ULL, per_q_slab_bytes))));
            if (cap_mb > 0 && cap_mb <= 4096 && plan.naux >= 128) {
                max_q_slab = std::min(max_q_slab, std::max(64, plan.naux / 3));
            }
            if (env_q_slab > 0) {
                max_q_slab = std::max(1, std::min(max_q_slab, env_q_slab));
            }

            // Build atom-aligned Q-slabs for eff_q_atoms[act_i].
            const auto& q_atoms = eff_q_atoms[act_i];
            std::vector<int> slab_q_idx;
            std::vector<int> slab_atoms;
            slab_q_idx.reserve(static_cast<size_t>(max_q_slab) + 128);
            slab_atoms.reserve(64);
            int q_slab_idx = 0;

            auto flush_q_slab = [&]() {
                if (slab_q_idx.empty()) return;
                const int n_q = static_cast<int>(slab_q_idx.size());

                impl_->d_q_indices.ensure(static_cast<size_t>(n_q), "DirectQab d_q_indices");
                impl_->d_Jhalf_sub.ensure(naux_sz * static_cast<size_t>(n_q), "DirectQab d_Jhalf_sub");
                impl_->d_R_slab.ensure(static_cast<size_t>(n_q) * M_t, "DirectQab d_R_slab");

                DQ_CHECK_CUDA(cudaMemcpyAsync(impl_->d_q_indices.get(), slab_q_idx.data(),
                                              static_cast<size_t>(n_q) * sizeof(int), cudaMemcpyHostToDevice, stream_handle));

                auto tu0 = clock::now();
                direct_qab_gather_jhalf_cols_kernel<<<static_cast<unsigned int>(n_q), 256, 0, stream_handle>>>(
                    n_q, plan.naux, impl_->d_q_indices.get(), d_Jhalf, impl_->d_Jhalf_sub.get());
                DQ_CHECK_CUDA(cudaGetLastError());

                // Col-major unfit: R_slab[M_t, n_q] = B_t[M_t, naux] * Jhalf_sub[naux, n_q].
                // Row-major interpretation of R_slab is [n_q, n_u, n_v].
                DQ_CHECK_CUBLAS(cublasDgemm(
                    cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N,
                    static_cast<int>(M_t), n_q, plan.naux,
                    &one, d_B_t, static_cast<int>(M_t), impl_->d_Jhalf_sub.get(), plan.naux,
                    &zero, impl_->d_R_slab.get(), static_cast<int>(M_t)));
                DQ_CHECK_CUDA(cudaStreamSynchronize(stream_handle));
                impl_->last_unfit_s += secs_since(tu0);

                auto tm0 = clock::now();
                direct_qab_mask_slab_kernel<<<dim3(static_cast<unsigned int>(n_q), static_cast<unsigned int>(n_u), 1),
                                              256, 0, stream_handle>>>(
                    n_q, n_u, n_v, plan.nbf,
                    impl_->d_q_indices.get(), impl_->d_q_to_center.get(),
                    impl_->d_u_paos.get(), impl_->d_v_paos.get(),
                    impl_->d_doi_mask.get(), impl_->d_atom_pao_dense.get(),
                    impl_->d_R_slab.get());
                DQ_CHECK_CUDA(cudaGetLastError());
                impl_->last_mask_s += secs_since(tm0);

                DirectQabSlabView view;
                view.tile_id = t;
                view.q_slab_idx = q_slab_idx++;
                view.n_q = n_q;
                view.n_u = n_u;
                view.n_v = n_v;
                view.n_v_diag = tile.n_v_diag;
                view.h_q_indices = slab_q_idx.data();
                view.h_q_atoms = slab_atoms.data();
                view.n_q_atoms = static_cast<int>(slab_atoms.size());
                view.d_q_indices = impl_->d_q_indices.get();
                view.d_u_paos = impl_->d_u_paos.get();
                view.d_v_paos = impl_->d_v_paos.get();
                view.d_pao_to_u = impl_->d_pao_to_u.get();
                view.d_pao_to_v = impl_->d_pao_to_v.get();
                view.d_R_slab = impl_->d_R_slab.get();

                auto tcb_s = clock::now();
                if (on_q_slab) on_q_slab(view);
                DQ_CHECK_CUDA(cudaStreamSynchronize(stream_handle));
                impl_->last_cb_s += secs_since(tcb_s);
                impl_->last_q_slabs++;

                slab_q_idx.clear();
                slab_atoms.clear();
            };

            for (int A : q_atoms) {
                const int q_beg = plan.atom_q_off[A];
                const int q_end = plan.atom_q_off[A + 1];
                const int nq_a = q_end - q_beg;
                if (nq_a <= 0) continue;

                if (!slab_q_idx.empty() && static_cast<int>(slab_q_idx.size()) + nq_a > max_q_slab) {
                    flush_q_slab();
                }
                if (nq_a <= max_q_slab) {
                    slab_atoms.push_back(A);
                    for (int p = q_beg; p < q_end; ++p) {
                        slab_q_idx.push_back(plan.atom_q_list[p]);
                    }
                } else {
                    // Pathological tiny budget where a single atom exceeds max_q_slab: slice atom cleanly.
                    for (int p = q_beg; p < q_end; p += max_q_slab) {
                        const int p_end = std::min(q_end, p + max_q_slab);
                        slab_atoms.push_back(A);
                        for (int qpos = p; qpos < p_end; ++qpos) {
                            slab_q_idx.push_back(plan.atom_q_list[qpos]);
                        }
                        flush_q_slab();
                    }
                }
            }
            flush_q_slab();

            // Release transient slab buffers before on_tile_end(t) when free VRAM is tight so
            // finalization kernels get full headroom, without causing cudaFree/cudaMalloc churn
            // when plenty of VRAM is free.
            {
                size_t free_b = 0, total_b = 0;
                const bool tight_vram =
                    cuest_common::device_memory(&free_b, &total_b) &&
                    (free_b < std::max<size_t>(2ULL << 30, total_b / 4));
                if (tight_vram) {
                    impl_->d_R_slab.reset();
                    impl_->d_Jhalf_sub.reset();
                    if (k + 1 == batch_indices.size()) {
                        impl_->d_B_batch.reset();
                    }
                }
            }

            auto tcb_end = clock::now();
            if (on_tile_end) on_tile_end(t);
            impl_->last_cb_s += secs_since(tcb_end);
        }

        idx += batch_indices.size();
    }

    impl_->release_scratch();
}

size_t DlpnoDirectQabStreamer::last_sweep_cuest_calls() const noexcept { return impl_ ? impl_->last_cuest_calls : 0; }
size_t DlpnoDirectQabStreamer::last_sweep_q_slabs() const noexcept { return impl_ ? impl_->last_q_slabs : 0; }
double DlpnoDirectQabStreamer::last_sweep_cuest_s() const noexcept { return impl_ ? impl_->last_cuest_s : 0.0; }
double DlpnoDirectQabStreamer::last_sweep_unfit_s() const noexcept { return impl_ ? impl_->last_unfit_s : 0.0; }
double DlpnoDirectQabStreamer::last_sweep_mask_s() const noexcept { return impl_ ? impl_->last_mask_s : 0.0; }
double DlpnoDirectQabStreamer::last_sweep_callback_s() const noexcept { return impl_ ? impl_->last_cb_s : 0.0; }

}  // namespace dlpno
}  // namespace psi

#endif  // USING_cuEST
