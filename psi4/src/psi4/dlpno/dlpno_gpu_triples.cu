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

#include "dlpno_gpu_triples.h"
#include "dlpno_gpu_direct_qab.h"

#include "psi4/libfock/cuESTCommon.h"
#include "psi4/libmints/basisset.h"
#include "psi4/libmints/matrix.h"
#include "psi4/libmints/orthog.h"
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
#include <exception>
#include <new>
#include <sstream>
#include <unordered_map>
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
class TriplesGpuBuf {
    T* ptr_ = nullptr;
    size_t cap_ = 0;

   public:
    TriplesGpuBuf() = default;
    explicit TriplesGpuBuf(size_t count, const char* label = "DLPNO Triples GPU buffer") {
        ensure(count, label);
    }
    ~TriplesGpuBuf() noexcept { reset(); }

    void reset() noexcept {
        if (ptr_) {
            cudaFree(ptr_);
            ptr_ = nullptr;
            cap_ = 0;
        }
    }

    void ensure(size_t count, const char* label = "DLPNO Triples GPU buffer") {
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

    TriplesGpuBuf(const TriplesGpuBuf&) = delete;
    TriplesGpuBuf& operator=(const TriplesGpuBuf&) = delete;
    TriplesGpuBuf(TriplesGpuBuf&& o) noexcept : ptr_(o.ptr_), cap_(o.cap_) {
        o.ptr_ = nullptr;
        o.cap_ = 0;
    }
    TriplesGpuBuf& operator=(TriplesGpuBuf&& o) noexcept {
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

class TriplesGpuSlabPool {
    std::vector<TriplesGpuBuf<double>> slabs_;
    size_t slab_pos_ = 0;
    size_t total_allocated_bytes_ = 0;
    size_t total_used_bytes_ = 0;
    size_t min_slab_elems_ = 32ULL << 20;  // 256 MiB default

   public:
    void set_min_slab_bytes(size_t bytes) noexcept {
        min_slab_elems_ = std::max<size_t>(1, bytes / sizeof(double));
    }

    double* alloc(size_t elems, size_t max_budget_bytes, const char* label) {
        if (elems == 0) return nullptr;
        if (!slabs_.empty() && slab_pos_ + elems <= slabs_.back().capacity()) {
            double* p = slabs_.back().get() + slab_pos_;
            slab_pos_ += elems;
            total_used_bytes_ += elems * sizeof(double);
            return p;
        }
        const size_t need_bytes = elems * sizeof(double);
        if (total_allocated_bytes_ + need_bytes > max_budget_bytes) return nullptr;
        const size_t rem_elems = (max_budget_bytes - total_allocated_bytes_) / sizeof(double);
        const size_t slab_elems = std::min(rem_elems, std::max(elems, min_slab_elems_));
        TriplesGpuBuf<double> buf(slab_elems, label);
        double* p = buf.get();
        total_allocated_bytes_ += slab_elems * sizeof(double);
        total_used_bytes_ += need_bytes;
        slab_pos_ = elems;
        slabs_.push_back(std::move(buf));
        return p;
    }

    size_t allocated_bytes() const noexcept { return total_allocated_bytes_; }
    size_t used_bytes() const noexcept { return total_used_bytes_; }

    TriplesGpuSlabPool() = default;
    TriplesGpuSlabPool(const TriplesGpuSlabPool&) = delete;
    TriplesGpuSlabPool& operator=(const TriplesGpuSlabPool&) = delete;
    TriplesGpuSlabPool(TriplesGpuSlabPool&& o) noexcept
        : slabs_(std::move(o.slabs_)),
          slab_pos_(o.slab_pos_),
          total_allocated_bytes_(o.total_allocated_bytes_),
          total_used_bytes_(o.total_used_bytes_),
          min_slab_elems_(o.min_slab_elems_) {
        o.slab_pos_ = 0;
        o.total_allocated_bytes_ = 0;
        o.total_used_bytes_ = 0;
    }
    TriplesGpuSlabPool& operator=(TriplesGpuSlabPool&& o) noexcept {
        if (this != &o) {
            slabs_ = std::move(o.slabs_);
            slab_pos_ = o.slab_pos_;
            total_allocated_bytes_ = o.total_allocated_bytes_;
            total_used_bytes_ = o.total_used_bytes_;
            min_slab_elems_ = o.min_slab_elems_;
            o.slab_pos_ = 0;
            o.total_allocated_bytes_ = 0;
            o.total_used_bytes_ = 0;
        }
        return *this;
    }

    void clear() noexcept {
        slabs_.clear();
        slab_pos_ = 0;
        total_allocated_bytes_ = 0;
        total_used_bytes_ = 0;
    }
};

template <typename T>
class TriplesPinnedBuf {
    T* ptr_ = nullptr;
    size_t cap_ = 0;

   public:
    TriplesPinnedBuf() = default;
    ~TriplesPinnedBuf() noexcept { reset(); }

    void reset() noexcept {
        if (ptr_) {
            cudaFreeHost(ptr_);
            ptr_ = nullptr;
            cap_ = 0;
        }
    }

    void ensure(size_t count, const char* label = "DLPNO Triples pinned buffer") {
        if (count <= cap_) return;
        reset();
        if (count == 0) return;
        const size_t bytes = count * sizeof(T);
        cudaError_t err = cudaMallocHost(reinterpret_cast<void**>(&ptr_), bytes);
        if (err != cudaSuccess) {
            std::ostringstream msg;
            msg << label << ": cudaMallocHost of " << bytes << " B failed: " << cudaGetErrorString(err);
            throw PSIEXCEPTION(msg.str());
        }
        cap_ = count;
    }

    TriplesPinnedBuf(const TriplesPinnedBuf&) = delete;
    TriplesPinnedBuf& operator=(const TriplesPinnedBuf&) = delete;

    T* get() const { return ptr_; }
    size_t capacity() const { return cap_; }
};

class TriplesCublasGuard {
    cublasMath_t prev_math_ = CUBLAS_DEFAULT_MATH;
    cublasPointerMode_t prev_ptr_mode_ = CUBLAS_POINTER_MODE_HOST;
    bool restore_math_ = false;
    bool restore_ptr_mode_ = false;

   public:
    TriplesCublasGuard() {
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
    ~TriplesCublasGuard() noexcept {
        if (restore_ptr_mode_) cublasSetPointerMode(cublas_handle, prev_ptr_mode_);
        if (restore_math_) cublasSetMathMode(cublas_handle, prev_math_);
    }
    TriplesCublasGuard(const TriplesCublasGuard&) = delete;
    TriplesCublasGuard& operator=(const TriplesCublasGuard&) = delete;
};

class TriplesSyevParamsGuard {
    cusolverDnParams_t params_ = nullptr;

   public:
    TriplesSyevParamsGuard() { CHECK_CUSOLVER(cusolverDnCreateParams(&params_)); }
    ~TriplesSyevParamsGuard() noexcept {
        if (params_) cusolverDnDestroyParams(params_);
    }
    cusolverDnParams_t get() const { return params_; }
    TriplesSyevParamsGuard(const TriplesSyevParamsGuard&) = delete;
    TriplesSyevParamsGuard& operator=(const TriplesSyevParamsGuard&) = delete;
};

class TriplesCudaEvent {
    cudaEvent_t ev_ = nullptr;

   public:
    TriplesCudaEvent() { CHECK_CUDA(cudaEventCreate(&ev_)); }
    ~TriplesCudaEvent() noexcept {
        if (ev_) cudaEventDestroy(ev_);
    }
    TriplesCudaEvent(const TriplesCudaEvent&) = delete;
    TriplesCudaEvent& operator=(const TriplesCudaEvent&) = delete;
    TriplesCudaEvent(TriplesCudaEvent&& o) noexcept : ev_(o.ev_) { o.ev_ = nullptr; }
    TriplesCudaEvent& operator=(TriplesCudaEvent&& o) noexcept {
        if (this != &o) {
            if (ev_) cudaEventDestroy(ev_);
            ev_ = o.ev_;
            o.ev_ = nullptr;
        }
        return *this;
    }
    cudaEvent_t get() const { return ev_; }
    void record(cudaStream_t stream) const { CHECK_CUDA(cudaEventRecord(ev_, stream)); }
    static double elapsed_sec(const TriplesCudaEvent& a, const TriplesCudaEvent& b) {
        float ms = 0.0f;
        CHECK_CUDA(cudaEventElapsedTime(&ms, a.ev_, b.ev_));
        return static_cast<double>(ms) * 1.0e-3;
    }
};

struct TriplesGrpGemmOp {
    cublasOperation_t opA;
    cublasOperation_t opB;
    int m;
    int n;
    int k;
    int lda;
    int ldb;
    int ldc;
    double alpha;
    double beta;
    const double* A;
    const double* B;
    double* C;
};

// Reusable grouped-batched cuBLAS FP64 Tensor-Core GEMM runner.
// Groups operations sharing identical (opA, opB, m, n, k, lda, ldb, ldc, alpha, beta)
// so cublasDgemmGroupedBatched runs with minimal group_count and full Tensor-Core utilization.
class TriplesGroupedGemmRunner {
    struct Key {
        int m, n, k, lda, ldb, ldc;
        int opA, opB;
        uint64_t alpha_bits, beta_bits;
        bool operator<(const Key& o) const noexcept {
            if (m != o.m) return m < o.m;
            if (n != o.n) return n < o.n;
            if (k != o.k) return k < o.k;
            if (opA != o.opA) return opA < o.opA;
            if (opB != o.opB) return opB < o.opB;
            if (lda != o.lda) return lda < o.lda;
            if (ldb != o.ldb) return ldb < o.ldb;
            if (ldc != o.ldc) return ldc < o.ldc;
            if (alpha_bits != o.alpha_bits) return alpha_bits < o.alpha_bits;
            return beta_bits < o.beta_bits;
        }
        bool operator==(const Key& o) const noexcept {
            return m == o.m && n == o.n && k == o.k &&
                   opA == o.opA && opB == o.opB &&
                   lda == o.lda && ldb == o.ldb && ldc == o.ldc &&
                   alpha_bits == o.alpha_bits && beta_bits == o.beta_bits;
        }
    };

    struct OrderItem {
        Key key;
        int idx;
    };

    std::vector<OrderItem> order_;
    std::vector<cublasOperation_t> transA_, transB_;
    std::vector<int> m_arr_, n_arr_, k_arr_, lda_arr_, ldb_arr_, ldc_arr_, grp_sz_;
    std::vector<double> alpha_arr_, beta_arr_;
    TriplesPinnedBuf<const double*> h_A_[2], h_B_[2];
    TriplesPinnedBuf<double*> h_C_[2];
    TriplesCudaEvent ev_h2d_[2];
    bool ev_armed_[2] = {false, false};
    int slot_ = 0;
    TriplesGpuBuf<const double*> d_A_, d_B_;
    TriplesGpuBuf<double*> d_C_;

    static uint64_t dbl_bits(double v) noexcept {
        if (v == 0.0) v = 0.0;  // normalize -0.0
        uint64_t bits = 0;
        std::memcpy(&bits, &v, sizeof(bits));
        return bits;
    }

   public:
    ~TriplesGroupedGemmRunner() noexcept { reset(); }

    void run(const std::vector<TriplesGrpGemmOp>& ops, cudaStream_t stream) {
        const size_t n_ops = ops.size();
        if (n_ops == 0) return;

        order_.resize(n_ops);
        for (size_t i = 0; i < n_ops; ++i) {
            const auto& op = ops[i];
            order_[i] = {
                {op.m, op.n, op.k, op.lda, op.ldb, op.ldc,
                 static_cast<int>(op.opA), static_cast<int>(op.opB),
                 dbl_bits(op.alpha), dbl_bits(op.beta)},
                static_cast<int>(i),
            };
        }
        if (n_ops > 1) {
            bool already_sorted = true;
            for (size_t i = 1; i < n_ops; ++i) {
                if (order_[i].key < order_[i - 1].key) {
                    already_sorted = false;
                    break;
                }
            }
            if (!already_sorted) {
                std::sort(order_.begin(), order_.end(),
                          [](const OrderItem& a, const OrderItem& b) { return a.key < b.key; });
            }
        }

        const int s = slot_;
        if (ev_armed_[s]) {
            CHECK_CUDA(cudaEventSynchronize(ev_h2d_[s].get()));
            ev_armed_[s] = false;
        }
        h_A_[s].ensure(n_ops, "TriplesGrpGemm pin h_A");
        h_B_[s].ensure(n_ops, "TriplesGrpGemm pin h_B");
        h_C_[s].ensure(n_ops, "TriplesGrpGemm pin h_C");
        const double** hpA = h_A_[s].get();
        const double** hpB = h_B_[s].get();
        double** hpC = h_C_[s].get();

        transA_.clear();
        transB_.clear();
        m_arr_.clear();
        n_arr_.clear();
        k_arr_.clear();
        lda_arr_.clear();
        ldb_arr_.clear();
        ldc_arr_.clear();
        alpha_arr_.clear();
        beta_arr_.clear();
        grp_sz_.clear();

        size_t pos = 0;
        while (pos < n_ops) {
            const Key& k0 = order_[pos].key;
            const auto& op0 = ops[order_[pos].idx];
            size_t end = pos;
            while (end < n_ops && order_[end].key == k0) {
                const auto& op = ops[order_[end].idx];
                hpA[end] = op.A;
                hpB[end] = op.B;
                hpC[end] = op.C;
                ++end;
            }
            transA_.push_back(op0.opA);
            transB_.push_back(op0.opB);
            m_arr_.push_back(op0.m);
            n_arr_.push_back(op0.n);
            k_arr_.push_back(op0.k);
            lda_arr_.push_back(op0.lda);
            ldb_arr_.push_back(op0.ldb);
            ldc_arr_.push_back(op0.ldc);
            alpha_arr_.push_back(op0.alpha);
            beta_arr_.push_back(op0.beta);
            grp_sz_.push_back(static_cast<int>(end - pos));
            pos = end;
        }

        if (n_ops > d_A_.capacity() || n_ops > d_B_.capacity() || n_ops > d_C_.capacity()) {
            CHECK_CUDA(cudaStreamSynchronize(stream));
            d_A_.ensure(n_ops, "TriplesGrpGemm A_ptrs");
            d_B_.ensure(n_ops, "TriplesGrpGemm B_ptrs");
            d_C_.ensure(n_ops, "TriplesGrpGemm C_ptrs");
        }
        CHECK_CUDA(cudaMemcpyAsync(d_A_.get(), hpA, n_ops * sizeof(const double*), cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_B_.get(), hpB, n_ops * sizeof(const double*), cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_C_.get(), hpC, n_ops * sizeof(double*), cudaMemcpyHostToDevice, stream));
        ev_h2d_[s].record(stream);
        ev_armed_[s] = true;
        slot_ ^= 1;

        CHECK_CUBLAS(cublasDgemmGroupedBatched(
            cublas_handle,
            transA_.data(), transB_.data(),
            m_arr_.data(), n_arr_.data(), k_arr_.data(),
            alpha_arr_.data(),
            d_A_.get(), lda_arr_.data(),
            d_B_.get(), ldb_arr_.data(),
            beta_arr_.data(),
            d_C_.get(), ldc_arr_.data(),
            static_cast<int>(grp_sz_.size()),
            grp_sz_.data()));
    }

    size_t last_group_count() const noexcept { return grp_sz_.size(); }

    void reset() noexcept {
        for (int s = 0; s < 2; ++s) {
            if (ev_armed_[s]) {
                cudaEventSynchronize(ev_h2d_[s].get());
                ev_armed_[s] = false;
            }
            h_A_[s].reset();
            h_B_[s].reset();
            h_C_[s].reset();
        }
        d_A_.reset();
        d_B_.reset();
        d_C_.reset();
    }
};

inline int triples_pad_iter_tno(int n) noexcept {
    if (n <= 0) return 0;
    if (n <= 96) return ((n + 7) / 8) * 8;
    return ((n + 15) / 16) * 16;
}

inline int triples_quantize_dim(int d) {
    if (d <= 32) return 32;
    if (d <= 128) return ((d + 15) / 16) * 16;
    if (d <= 512) return ((d + 31) / 32) * 32;
    return ((d + 63) / 64) * 64;
}

inline int triples_quantize_q(int d) {
    if (d <= 16) return 16;
    if (d <= 128) return ((d + 15) / 16) * 16;
    if (d <= 512) return ((d + 31) / 32) * 32;
    return ((d + 63) / 64) * 64;
}

size_t triples_compute_gpu_budget(Options& options, size_t already_held_bytes, size_t* free_out = nullptr) {
    const int cap_mb = options.get_int("DLPNO_GPU_MEMORY_MB");
    if (cap_mb < 0) {
        throw PSIEXCEPTION("DLPNO_GPU_MEMORY_MB must be >= 0.");
    }
    size_t free_bytes = 0, total_bytes = 0;
    if (!cuest_common::device_memory(&free_bytes, &total_bytes)) {
        throw PSIEXCEPTION("DLPNO cuEST Triples: failed to query GPU memory via cudaMemGetInfo.");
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

// ---- Kernels for GPU Triples Static State & TNO Transform ----

// Gather rows of global S_pao [nbf, nbf] for a pair's PAOs: out[r, c] = S_pao[paos[r], c].
__global__ void triples_gather_s_rows_kernel(
    int npao_u,
    int nbf,
    const int* __restrict__ d_paos,
    const double* __restrict__ d_S_pao,
    double* __restrict__ d_out) {
    const int r = blockIdx.x;
    if (r >= npao_u) return;
    const int gr = d_paos[r];
    const double* src = d_S_pao + static_cast<size_t>(gr) * nbf;
    double* dst = d_out + static_cast<size_t>(r) * nbf;
    for (int c = threadIdx.x; c < nbf; c += blockDim.x) {
        dst[c] = src[c];
    }
}

struct TnoChunkMeta {
    int pao_off;
    int npao_u;
    int u_ij;
    int u_jk;
    int u_ik;
    double tno_thresh;
};

// GPU batched PartialCholesky matching BasisSetOrthogonalization::PartialCholesky(S, S_CUT).
__global__ void triples_partial_cholesky_kernel(
    int B,
    int P,
    int nbf,
    double s_cut,
    const TnoChunkMeta* __restrict__ meta,
    const int* __restrict__ pao_idx,
    const double* __restrict__ d_S_pao,
    double* __restrict__ d_S_norm,
    double* __restrict__ d_L_full,
    double* __restrict__ d_inv_sqrt,
    double* __restrict__ d_od,
    double* __restrict__ d_diag,
    int* __restrict__ d_order,
    int* __restrict__ d_piv,
    int* __restrict__ d_kept_pao,
    int* __restrict__ d_n_can) {
    const int b = blockIdx.x;
    if (b >= B) return;

    const int tid = threadIdx.x;
    const TnoChunkMeta m = meta[b];
    const int n = m.npao_u;

    const size_t p_off = static_cast<size_t>(b) * static_cast<size_t>(P);
    const size_t pp_off = static_cast<size_t>(b) * static_cast<size_t>(P) * static_cast<size_t>(P);

    double* S_norm = d_S_norm + pp_off;
    double* L = d_L_full + pp_off;
    double* inv_sqrt = d_inv_sqrt + p_off;
    double* od = d_od + p_off;
    double* diag = d_diag + p_off;
    int* order = d_order + p_off;
    int* piv = d_piv + p_off;
    int* kept_pao = d_kept_pao + p_off;

    for (int r = tid; r < P; r += blockDim.x) {
        double v = 0.0;
        if (r < n) {
            const int g = pao_idx[m.pao_off + r];
            const double d = d_S_pao[static_cast<size_t>(g) * static_cast<size_t>(nbf) + g];
            v = (d > 0.0) ? rsqrt(d) : 0.0;
        }
        inv_sqrt[r] = v;
    }
    __syncthreads();

    if (n <= 0) {
        if (tid == 0) d_n_can[b] = 0;
        for (int mi = tid; mi < P; mi += blockDim.x) kept_pao[mi] = 0;
        return;
    }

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

    for (int r = tid; r < n; r += blockDim.x) {
        double sum = 0.0;
        for (int c = 0; c < n; ++c) {
            if (c != r) sum += fabs(S_norm[r + static_cast<size_t>(c) * P]);
        }
        od[r] = sum;
    }
    __syncthreads();

    for (int i = tid; i < n; i += blockDim.x) {
        const double oi = od[i];
        int rk = 0;
        for (int j = 0; j < n; ++j) {
            const double oj = od[j];
            if (oj < oi || (oj == oi && j < i)) ++rk;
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
                for (int j = 0; j < k; ++j) sum -= L[i + static_cast<size_t>(j) * P] * s_Lk[j];
            } else {
                for (int j = 0; j < k; ++j) sum -= L[i + static_cast<size_t>(j) * P] * L[k + static_cast<size_t>(j) * P];
            }
            const double lik = sum * inv_lkk;
            L[i + static_cast<size_t>(k) * P] = lik;
            diag[i] -= lik * lik;
        }
        __syncthreads();
    }

    const int rank = s_rank;
    if (tid == 0) d_n_can[b] = rank;
    for (int mi = tid; mi < P; mi += blockDim.x) {
        kept_pao[mi] = (mi < rank) ? piv[mi] : 0;
    }
}

__global__ void triples_pack_lf_kernel(
    int B,
    int P,
    int C,
    int nbf,
    const TnoChunkMeta* __restrict__ meta,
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

    const TnoChunkMeta m = meta[b];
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

// Stage 1: Fast conditioning / finiteness screen on X_can = L_sub^{-T} * U_F (col-major [C, C]).
// Note ||X_can||_F^2 = tr(S_norm_sub^{-1}) >= 1 / lambda_min(S_norm_sub).
// Emits flag=0 (healthy), flag=1 (candidate for exact GPU check_orth), or flag=2 (hard fail / forced fallback).
__global__ void triples_check_xcan_cond_kernel(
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
__global__ void triples_pack_s_sub_cand_kernel(
    int K,
    int P,
    int C,
    int nbf,
    const int* __restrict__ d_cand_b,
    const TnoChunkMeta* __restrict__ meta,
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
    const TnoChunkMeta mb = meta[b];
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
__global__ void triples_check_orth_err_kernel(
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
// escalating lindep_tol ladder on a single Cholesky-kept normalized triplet PAO submatrix.
int triples_host_orthocanonicalize_submatrix(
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
// matching triples_pad_sym_diag_kernel's sentinel layout:
//   - pad_at_bottom=true  (sign_dir=-1, D_ijk): physical eigenvalues at [N-na .. N-1] (ascending)
//   - pad_at_bottom=false (sign_dir=+1, F_tno): physical eigenvalues at [0 .. na-1] (ascending)
void triples_host_syev_padded_colmaj(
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

    auto M_sym = std::make_shared<Matrix>("tno_syev_fb_M", na, na);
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

    auto U = std::make_shared<Matrix>("tno_syev_fb_U", na, na);
    auto e = std::make_shared<Vector>("tno_syev_fb_W", na);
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

__global__ void triples_pad_sym_diag_kernel(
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
        if (threadIdx.x < stride) s_sq[threadIdx.x] += s_sq[threadIdx.x + stride];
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

__global__ void triples_finalize_eigvecs_kernel(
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
            val = d_U_in[m_off + r + static_cast<size_t>(src_c) * N];
        }
        d_U_out[m_off + t] = val;
    }
}

// Gather M_slot[slot, Qp, C] (col-major) and D_slot[slot, Qp, Qp] (col-major) for all 3*B triplet-pair slots
// using precomputed d_G_pno[u] = X_pno[u]^T * S_pao[paos_u, :] ([npno_u, nbf], row-major).
__global__ void triples_pack_pair_proj_from_g_kernel(
    int B,
    int P,
    int C,
    int Qp,
    int nbf,
    const TnoChunkMeta* __restrict__ meta,
    const int* __restrict__ pao_idx,
    const int* __restrict__ d_n_can,
    const int* __restrict__ d_kept_pao,
    const double* __restrict__ d_inv_sqrt,
    const int* __restrict__ d_u_npno,
    const size_t* __restrict__ d_u_g_off,
    const size_t* __restrict__ d_u_d_off,
    const double* __restrict__ d_G_pno,
    const double* __restrict__ d_D_pair,
    double* __restrict__ d_M_slot,
    double* __restrict__ d_D_slot) {
    const int slot = blockIdx.x;
    if (slot >= 3 * B) return;

    const int b = slot / 3;
    const int m_idx = slot - 3 * b;
    const TnoChunkMeta m = meta[b];
    const int u = (m_idx == 0) ? m.u_ij : ((m_idx == 1) ? m.u_jk : m.u_ik);
    const int npno_u = d_u_npno[u];
    const int rank = d_n_can[b];

    const size_t p_off = static_cast<size_t>(b) * static_cast<size_t>(P);
    const int* kept = d_kept_pao + p_off;
    const double* inv_sqrt = d_inv_sqrt + p_off;
    const double* G_u = d_G_pno + d_u_g_off[u];
    const double* D_u = d_D_pair + d_u_d_off[u];

    const size_t m_base = static_cast<size_t>(slot) * static_cast<size_t>(Qp) * static_cast<size_t>(C);
    const int m_tot = Qp * C;
    for (int t = threadIdx.x; t < m_tot; t += blockDim.x) {
        const int a = t % Qp;
        const int r = t / Qp;
        double val = 0.0;
        if (a < npno_u && r < rank) {
            const int pr = kept[r];
            const int gp = pao_idx[m.pao_off + pr];
            val = G_u[static_cast<size_t>(a) * nbf + gp] * inv_sqrt[pr];
        }
        d_M_slot[m_base + t] = val;
    }

    const size_t d_base = static_cast<size_t>(slot) * static_cast<size_t>(Qp) * static_cast<size_t>(Qp);
    const int d_tot = Qp * Qp;
    for (int t = threadIdx.x; t < d_tot; t += blockDim.x) {
        const int r = t % Qp;
        const int c = t / Qp;
        double val = 0.0;
        if (r < npno_u && c < npno_u) {
            val = D_u[static_cast<size_t>(r) * npno_u + c];
        }
        d_D_slot[d_base + t] = val;
    }
}

// Fallback kernel when !g_pno_on_gpu: pack D_slot only (M_slot computed on-the-fly from S_pao & X_pno).
__global__ void triples_pack_d_slot_kernel(
    int B,
    int Qp,
    const TnoChunkMeta* __restrict__ meta,
    const int* __restrict__ d_u_npno,
    const size_t* __restrict__ d_u_d_off,
    const double* __restrict__ d_D_pair,
    double* __restrict__ d_D_slot) {
    const int slot = blockIdx.x;
    if (slot >= 3 * B) return;
    const int b = slot / 3;
    const int m_idx = slot - 3 * b;
    const TnoChunkMeta m = meta[b];
    const int u = (m_idx == 0) ? m.u_ij : ((m_idx == 1) ? m.u_jk : m.u_ik);
    const int npno_u = d_u_npno[u];
    const double* D_u = d_D_pair + d_u_d_off[u];
    const size_t d_base = static_cast<size_t>(slot) * static_cast<size_t>(Qp) * static_cast<size_t>(Qp);
    const int d_tot = Qp * Qp;
    for (int t = threadIdx.x; t < d_tot; t += blockDim.x) {
        const int r = t % Qp;
        const int c = t / Qp;
        d_D_slot[d_base + t] = (r < npno_u && c < npno_u) ? D_u[static_cast<size_t>(r) * npno_u + c] : 0.0;
    }
}

// Gather scaled S_pao[paos_u, paos_ijk[kept[0..rank-1]]] (row-major [npao_u, rank]) for fallback !g_pno_on_gpu.
__global__ void triples_gather_s_sub_scaled_kernel(
    int npao_u,
    int rank,
    int nbf,
    const int* __restrict__ d_paos_u,
    const int* __restrict__ d_paos_ijk,
    const int* __restrict__ d_kept,
    const double* __restrict__ d_inv_sqrt,
    const double* __restrict__ d_S_pao,
    double* __restrict__ d_out) {
    const int r = blockIdx.x;
    if (r >= npao_u) return;
    const int gr = d_paos_u[r];
    const double* src = d_S_pao + static_cast<size_t>(gr) * nbf;
    double* dst = d_out + static_cast<size_t>(r) * rank;
    for (int c = threadIdx.x; c < rank; c += blockDim.x) {
        const int pr = d_kept[c];
        dst[c] = src[d_paos_ijk[pr]] * d_inv_sqrt[pr];
    }
}

// Copy row-major [npno_u, rank] into padded col-major [Qp, C].
__global__ void triples_copy_rowmaj_to_padded_colmaj_kernel(
    int npno_u,
    int rank,
    int Qp,
    int C,
    const double* __restrict__ src_rowmaj,
    double* __restrict__ dst_colmaj) {
    const int tot = Qp * C;
    for (int t = blockIdx.x * blockDim.x + threadIdx.x; t < tot; t += gridDim.x * blockDim.x) {
        const int r = t % Qp;
        const int c = t / Qp;
        dst_colmaj[t] = (r < npno_u && c < rank) ? src_rowmaj[static_cast<size_t>(r) * rank + c] : 0.0;
    }
}

// Count retained TNOs from ascending eigenvalues of D_ijk (physical eigenvalues at [C-n_can .. C-1]).
__global__ void triples_count_tnos_kernel(
    int B,
    int C,
    int min_tnos,
    const TnoChunkMeta* __restrict__ meta,
    const int* __restrict__ d_n_can,
    const double* __restrict__ d_W_D,
    int* __restrict__ d_n_tno) {
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;
    const int na = d_n_can[b];
    if (na <= 0) {
        d_n_tno[b] = 0;
        return;
    }
    const size_t c_off = static_cast<size_t>(b) * static_cast<size_t>(C);
    const double thresh = meta[b].tno_thresh;
    int kept = 0;
    for (int a = 0; a < na; ++a) {
        const double occ = d_W_D[c_off + (C - 1 - a)];
        if (fabs(occ) >= thresh || a < min_tnos) {
            ++kept;
        }
    }
    if (kept < 1) kept = 1;
    if (kept > na) kept = na;
    d_n_tno[b] = kept;
}

// Pack top n_tno[b] descending eigenvectors of D_ijk ([C, C]) into X_tno_raw [B_sub, C, Qt] and FX_tno_raw
// using an indirection list d_sub_b[bs] -> b for tight Qt-bucketed Step-5 canonicalization.
__global__ void triples_pack_tno_raw_indexed_kernel(
    int B_sub,
    int C,
    int Qt,
    const int* __restrict__ d_sub_b,
    const int* __restrict__ d_n_can,
    const int* __restrict__ d_sub_nt,
    const double* __restrict__ d_e_pao,
    const double* __restrict__ d_V_D,
    double* __restrict__ d_X_raw,
    double* __restrict__ d_FX_raw) {
    const int bs = blockIdx.x;
    if (bs >= B_sub) return;
    const int b = d_sub_b[bs];
    const int na = d_n_can[b];
    const int nt = d_sub_nt[bs];
    const size_t c_off = static_cast<size_t>(b) * static_cast<size_t>(C);
    const size_t src_base = static_cast<size_t>(b) * static_cast<size_t>(C) * static_cast<size_t>(C);
    const size_t dst_base = static_cast<size_t>(bs) * static_cast<size_t>(C) * static_cast<size_t>(Qt);
    const int tot = C * Qt;
    for (int t = threadIdx.x; t < tot; t += blockDim.x) {
        const int r = t % C;
        const int col = t / C;
        double val = 0.0;
        double fval = 0.0;
        if (r < na && col < nt) {
            const int src_col = C - 1 - col;
            val = d_V_D[src_base + r + static_cast<size_t>(src_col) * C];
            fval = d_e_pao[c_off + r] * val;
        }
        d_X_raw[dst_base + t] = val;
        d_FX_raw[dst_base + t] = fval;
    }
}

// Scatter final col-major W_final [B_sub, C, Qt] directly into packed row-major X_tno outputs [npao_u, ntno_u]
// using d_sub_b[bs] -> b.
__global__ void triples_scatter_x_tno_indexed_kernel(
    int B_sub,
    int P,
    int C,
    int Qt,
    const int* __restrict__ d_sub_b,
    const size_t* __restrict__ d_out_off,
    const int* __restrict__ d_n_can,
    const int* __restrict__ d_sub_nt,
    const int* __restrict__ d_kept_pao,
    const double* __restrict__ d_inv_sqrt,
    const double* __restrict__ d_W_final,
    double* __restrict__ d_X_rowmaj_all) {
    const int bs = blockIdx.x;
    if (bs >= B_sub) return;
    const int b = d_sub_b[bs];
    const int rank = d_n_can[b];
    const int nt = d_sub_nt[bs];
    if (rank <= 0 || nt <= 0) return;

    const size_t p_off = static_cast<size_t>(b) * static_cast<size_t>(P);
    const size_t cq_off = static_cast<size_t>(bs) * static_cast<size_t>(C) * static_cast<size_t>(Qt);
    const int* kept = d_kept_pao + p_off;
    const double* inv_sqrt = d_inv_sqrt + p_off;
    double* dst = d_X_rowmaj_all + d_out_off[bs];

    const int tot = rank * nt;
    for (int t = threadIdx.x; t < tot; t += blockDim.x) {
        const int r = t % rank;
        const int col = t / rank;
        const int pr = kept[r];
        dst[static_cast<size_t>(pr) * nt + col] =
            inv_sqrt[pr] * d_W_final[cq_off + r + static_cast<size_t>(col) * C];
    }
}

// Pack compact e_tno vectors from padded [B_sub, Qt] into GPU-resident slab storage.
__global__ void triples_pack_e_tno_kernel(
    int B_sub,
    int Qt,
    const size_t* __restrict__ d_e_off,
    const int* __restrict__ d_sub_nt,
    const double* __restrict__ d_e_tno_padded,
    double* __restrict__ d_e_out) {
    const int bs = blockIdx.x;
    if (bs >= B_sub) return;
    const int nt = d_sub_nt[bs];
    if (nt <= 0) return;
    const double* src = d_e_tno_padded + static_cast<size_t>(bs) * static_cast<size_t>(Qt);
    double* dst = d_e_out + d_e_off[bs];
    for (int t = threadIdx.x; t < nt; t += blockDim.x) {
        dst[t] = src[t];
    }
}

// Pack contiguous padded e_tno array for GPU iterative (T) directly from per-triplet device pointers.
__global__ void triples_pack_iter_e_tno_padded_kernel(
    int n_triplets,
    const int* __restrict__ d_n_true,
    const int* __restrict__ d_n_pad,
    const size_t* __restrict__ d_e_pad_off,
    const double* const* __restrict__ d_e_src_ptrs,
    double* __restrict__ d_e_dst) {
    const int ijk = blockIdx.x;
    if (ijk >= n_triplets) return;
    const int nt = d_n_true[ijk];
    const int np = d_n_pad[ijk];
    if (np <= 0) return;
    const double* src = d_e_src_ptrs[ijk];
    double* dst = d_e_dst + d_e_pad_off[ijk];
    for (int t = threadIdx.x; t < np; t += blockDim.x) {
        dst[t] = (t < nt && src != nullptr) ? src[t] : 1.0;
    }
}

// Unpack a single fallback triplet's unpadded [n_true^3] tensor into padded [n_pad^3] GPU storage.
__global__ void triples_unpack_padded_cube_kernel(
    int n_true,
    int n_pad,
    const double* __restrict__ src,
    double* __restrict__ dst) {
    const int np2 = n_pad * n_pad;
    const int np3 = np2 * n_pad;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= np3) return;
    const int a = idx / np2;
    const int rem = idx - a * np2;
    const int b = rem / n_pad;
    const int c = rem - b * n_pad;
    dst[idx] = (a < n_true && b < n_true && c < n_true)
                   ? src[(static_cast<size_t>(a) * n_true + b) * n_true + c]
                   : 0.0;
}

struct TriplesUnpackCubeItem {
    int n_true;
    int n_pad;
    size_t src_off;
    size_t dst_off;
};

// Batched unpack of contiguous unpadded [n_true^3] cubes into padded [n_pad^3] GPU storage.
__global__ void triples_unpack_padded_cube_batch_kernel(
    int B,
    const TriplesUnpackCubeItem* __restrict__ d_items,
    const double* __restrict__ d_src,
    double* __restrict__ d_dst) {
    const int bi = blockIdx.y;
    if (bi >= B) return;
    const TriplesUnpackCubeItem it = d_items[bi];
    const int nt = it.n_true;
    const int np = it.n_pad;
    if (np <= 0) return;
    const int np2 = np * np;
    const int np3 = np2 * np;
    const double* src = d_src + it.src_off;
    double* dst = d_dst + it.dst_off;
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < np3; idx += gridDim.x * blockDim.x) {
        const int a = idx / np2;
        const int rem = idx - a * np2;
        const int b = rem / np;
        const int c = rem - b * np;
        dst[idx] = (a < nt && b < nt && c < nt)
                       ? src[(static_cast<size_t>(a) * nt + b) * nt + c]
                       : 0.0;
    }
}

// Pack compact col-major [nt, nt] uncanonicalized F_tno blocks from padded [B, Qt, Qt] into Step-2->3 cache.
__global__ void triples_pack_f_cache_kernel(
    int B,
    int Qt,
    const size_t* __restrict__ d_f_off,
    const int* __restrict__ d_n_tno,
    const double* __restrict__ d_F_tno,
    double* __restrict__ d_cache_F) {
    const int b = blockIdx.x;
    if (b >= B) return;
    const int nt = d_n_tno[b];
    if (nt <= 0) return;
    const double* src = d_F_tno + static_cast<size_t>(b) * static_cast<size_t>(Qt) * Qt;
    double* dst = d_cache_F + d_f_off[b];
    const int tot = nt * nt;
    for (int t = threadIdx.x; t < tot; t += blockDim.x) {
        const int r = t % nt;
        const int c = t / nt;
        dst[t] = src[r + static_cast<size_t>(c) * Qt];
    }
}

// Unpack leading [n3, n3] subblocks of cached col-major [n_kept, n_kept] F_tno into padded [B, Qt, Qt].
__global__ void triples_pack_f_sub_from_cache_kernel(
    int B,
    int Qt,
    const double* const* __restrict__ d_src_ptrs,
    const int* __restrict__ d_n_kept,
    const int* __restrict__ d_n3,
    double* __restrict__ d_F_tno) {
    const int b = blockIdx.x;
    if (b >= B) return;
    const int nk = d_n_kept[b];
    const int n3 = d_n3[b];
    const double* src = d_src_ptrs[b];
    double* dst = d_F_tno + static_cast<size_t>(b) * static_cast<size_t>(Qt) * Qt;
    const int tot = Qt * Qt;
    for (int t = threadIdx.x; t < tot; t += blockDim.x) {
        const int r = t % Qt;
        const int c = t / Qt;
        dst[t] = (r < n3 && c < n3 && src != nullptr) ? src[r + static_cast<size_t>(c) * nk] : 0.0;
    }
}

// ---- Kernels for GPU compute_lccsd_t0 ----

struct TriplesMetricSpan {
    int ribf_off;
    int naux_u;
};

__global__ void triples_gather_metric_padded_kernel(
    int B,
    int A,
    int naux_global,
    const TriplesMetricSpan* __restrict__ spans,
    const int* __restrict__ ribf_idx,
    const double* __restrict__ d_full_metric,
    double* __restrict__ d_L_chunk) {
    const int b = blockIdx.x;
    if (b >= B) return;
    const TriplesMetricSpan sp = spans[b];
    const size_t base = static_cast<size_t>(b) * static_cast<size_t>(A) * static_cast<size_t>(A);
    const int n2 = A * A;
    for (int t = threadIdx.x; t < n2; t += blockDim.x) {
        const int r = t % A;
        const int c = t / A;
        double val = 0.0;
        if (r < sp.naux_u && c < sp.naux_u) {
            const int gr = ribf_idx[sp.ribf_off + r];
            const int gc = ribf_idx[sp.ribf_off + c];
            val = d_full_metric[static_cast<size_t>(gr) * naux_global + gc];
        } else if (r == c) {
            val = 1.0;
        }
        d_L_chunk[base + t] = val;
    }
}

// Gather q_io, q_jo, q_ko into packed [A, 3*L_max] (row-major, ld_qo=3*L_max) and
// q_iv, q_jv, q_kv contiguously into [3, naux_u, npao_u] on GPU from sparse DF arrays.
__global__ void triples_gather_qij_qia_kernel(
    int i_lmo,
    int j_lmo,
    int k_lmo,
    int naux_u,
    int nlmo_u,
    int L_max,
    int npao_u,
    int naocc,
    int nbf,
    const int* __restrict__ d_ribfs,
    const int* __restrict__ d_lmos,
    const int* __restrict__ d_paos,
    const int* __restrict__ d_q_to_center,
    const int* __restrict__ d_atom_nlmo,
    const int* __restrict__ d_atom_npao,
    const int* __restrict__ d_atom_lmo_dense,
    const int* __restrict__ d_atom_pao_dense,
    const size_t* __restrict__ d_qij_off,
    const size_t* __restrict__ d_qia_off,
    const double* __restrict__ d_qij_data,
    const double* __restrict__ d_qia_data,
    double* __restrict__ d_qo_packed,
    double* __restrict__ d_q_3v_pao) {
    const int q_loc = blockIdx.x;
    if (q_loc >= naux_u) return;

    const int q = d_ribfs[q_loc];
    const int c = d_q_to_center[q];
    const int nl_c = d_atom_nlmo[c];
    const int np_c = d_atom_npao[c];
    const int* lmo_d = d_atom_lmo_dense + static_cast<size_t>(c) * naocc;
    const int* pao_d = d_atom_pao_dense + static_cast<size_t>(c) * nbf;
    const int i_q = lmo_d[i_lmo];
    const int j_q = lmo_d[j_lmo];
    const int k_q = lmo_d[k_lmo];

    if (nlmo_u > 0) {
        const double* qij_q = d_qij_data + d_qij_off[q];
        const size_t L3 = 3 * static_cast<size_t>(L_max);
        double* qo_row = d_qo_packed + static_cast<size_t>(q_loc) * L3;
        for (int l = threadIdx.x; l < nlmo_u; l += blockDim.x) {
            const int l_q = lmo_d[d_lmos[l]];
            qo_row[l] = qij_q[static_cast<size_t>(i_q) * nl_c + l_q];
            qo_row[static_cast<size_t>(L_max) + l] = qij_q[static_cast<size_t>(j_q) * nl_c + l_q];
            qo_row[2 * static_cast<size_t>(L_max) + l] = qij_q[static_cast<size_t>(k_q) * nl_c + l_q];
        }
    }

    const double* qia_q = d_qia_data + d_qia_off[q];
    const size_t plane = static_cast<size_t>(naux_u) * static_cast<size_t>(npao_u);
    double* iv_row = d_q_3v_pao + static_cast<size_t>(q_loc) * npao_u;
    double* jv_row = iv_row + plane;
    double* kv_row = jv_row + plane;
    for (int u = threadIdx.x; u < npao_u; u += blockDim.x) {
        const int u_q = pao_d[d_paos[u]];
        iv_row[u] = qia_q[static_cast<size_t>(i_q) * np_c + u_q];
        jv_row[u] = qia_q[static_cast<size_t>(j_q) * np_c + u_q];
        kv_row[u] = qia_q[static_cast<size_t>(k_q) * np_c + u_q];
    }
}

// Gather q_vv tile [qb, npao_u, npao_u] on GPU from sparse d_qab_data.
// Caches atom-local PAO map s_pao_c[npao_u] in shared memory (eliminating ~280x redundant global lookups
// and integer divisions, with coalesced row-wise zero skipping).
__global__ void triples_gather_qab_tile_kernel(
    int q0,
    int qb,
    int npao_u,
    int nbf,
    int use_smem,
    const int* __restrict__ d_ribfs,
    const int* __restrict__ d_paos,
    const int* __restrict__ d_q_to_center,
    const int* __restrict__ d_atom_npao,
    const int* __restrict__ d_atom_pao_dense,
    const size_t* __restrict__ d_atom_uv_off,
    const int* __restrict__ d_atom_uv_map,
    const size_t* __restrict__ d_qab_off,
    const double* __restrict__ d_qab_data,
    double* __restrict__ d_vv_tile) {
    const int ql = blockIdx.x;
    if (ql >= qb) return;
    const int q = d_ribfs[q0 + ql];
    const int c = d_q_to_center[q];
    const int np_c = d_atom_npao[c];
    const int* pao_d = d_atom_pao_dense + static_cast<size_t>(c) * nbf;
    const int* uv_map = d_atom_uv_map + d_atom_uv_off[c];
    const double* qab_q = d_qab_data + d_qab_off[q];

    double* dst = d_vv_tile + static_cast<size_t>(ql) * static_cast<size_t>(npao_u) * static_cast<size_t>(npao_u);
    if (use_smem) {
        extern __shared__ int s_pao_c[];
        for (int u = threadIdx.x; u < npao_u; u += blockDim.x) {
            s_pao_c[u] = pao_d[d_paos[u]];
        }
        __syncthreads();

        for (int u_loc = 0; u_loc < npao_u; ++u_loc) {
            const int u_c = s_pao_c[u_loc];
            double* dst_row = dst + static_cast<size_t>(u_loc) * static_cast<size_t>(npao_u);
            if (u_c < 0) {
                for (int v_loc = threadIdx.x; v_loc < npao_u; v_loc += blockDim.x) {
                    dst_row[v_loc] = 0.0;
                }
            } else {
                const int* uv_row = uv_map + static_cast<size_t>(u_c) * static_cast<size_t>(np_c);
                for (int v_loc = threadIdx.x; v_loc < npao_u; v_loc += blockDim.x) {
                    const int v_c = s_pao_c[v_loc];
                    double val = 0.0;
                    if (v_c >= 0) {
                        const int uv = uv_row[v_c];
                        if (uv >= 0) val = qab_q[uv];
                    }
                    dst_row[v_loc] = val;
                }
            }
        }
    } else {
        for (int u_loc = 0; u_loc < npao_u; ++u_loc) {
            const int u_c = pao_d[d_paos[u_loc]];
            double* dst_row = dst + static_cast<size_t>(u_loc) * static_cast<size_t>(npao_u);
            if (u_c < 0) {
                for (int v_loc = threadIdx.x; v_loc < npao_u; v_loc += blockDim.x) {
                    dst_row[v_loc] = 0.0;
                }
            } else {
                const int* uv_row = uv_map + static_cast<size_t>(u_c) * static_cast<size_t>(np_c);
                for (int v_loc = threadIdx.x; v_loc < npao_u; v_loc += blockDim.x) {
                    const int v_c = pao_d[d_paos[v_loc]];
                    double val = 0.0;
                    if (v_c >= 0) {
                        const int uv = uv_row[v_c];
                        if (uv >= 0) val = qab_q[uv];
                    }
                    dst_row[v_loc] = val;
                }
            }
        }
    }
}

struct TriplesQabBatchItem {
    int q;
    int pao_off;
    int npao_u;
    double* dst;
};

// Multi-triplet batched q_vv gather across a q-wave of triplets (1 launch per wave instead of per triplet).
__global__ void triples_gather_qab_batch_kernel(
    int n_items,
    int nbf,
    int use_smem,
    const TriplesQabBatchItem* __restrict__ d_items,
    const int* __restrict__ d_chunk_paos,
    const int* __restrict__ d_q_to_center,
    const int* __restrict__ d_atom_npao,
    const int* __restrict__ d_atom_pao_dense,
    const size_t* __restrict__ d_atom_uv_off,
    const int* __restrict__ d_atom_uv_map,
    const size_t* __restrict__ d_qab_off,
    const double* __restrict__ d_qab_data) {
    const int bi = blockIdx.x;
    if (bi >= n_items) return;
    const TriplesQabBatchItem it = d_items[bi];
    const int npao_u = it.npao_u;
    const int* d_paos = d_chunk_paos + it.pao_off;
    const int c = d_q_to_center[it.q];
    const int np_c = d_atom_npao[c];
    const int* pao_d = d_atom_pao_dense + static_cast<size_t>(c) * nbf;
    const int* uv_map = d_atom_uv_map + d_atom_uv_off[c];
    const double* qab_q = d_qab_data + d_qab_off[it.q];
    double* dst = it.dst;

    if (use_smem) {
        extern __shared__ int s_pao_c[];
        for (int u = threadIdx.x; u < npao_u; u += blockDim.x) {
            s_pao_c[u] = pao_d[d_paos[u]];
        }
        __syncthreads();

        for (int u_loc = 0; u_loc < npao_u; ++u_loc) {
            const int u_c = s_pao_c[u_loc];
            double* dst_row = dst + static_cast<size_t>(u_loc) * static_cast<size_t>(npao_u);
            if (u_c < 0) {
                for (int v_loc = threadIdx.x; v_loc < npao_u; v_loc += blockDim.x) {
                    dst_row[v_loc] = 0.0;
                }
            } else {
                const int* uv_row = uv_map + static_cast<size_t>(u_c) * static_cast<size_t>(np_c);
                for (int v_loc = threadIdx.x; v_loc < npao_u; v_loc += blockDim.x) {
                    const int v_c = s_pao_c[v_loc];
                    double val = 0.0;
                    if (v_c >= 0) {
                        const int uv = uv_row[v_c];
                        if (uv >= 0) val = qab_q[uv];
                    }
                    dst_row[v_loc] = val;
                }
            }
        }
    } else {
        for (int u_loc = 0; u_loc < npao_u; ++u_loc) {
            const int u_c = pao_d[d_paos[u_loc]];
            double* dst_row = dst + static_cast<size_t>(u_loc) * static_cast<size_t>(npao_u);
            if (u_c < 0) {
                for (int v_loc = threadIdx.x; v_loc < npao_u; v_loc += blockDim.x) {
                    dst_row[v_loc] = 0.0;
                }
            } else {
                const int* uv_row = uv_map + static_cast<size_t>(u_c) * static_cast<size_t>(np_c);
                for (int v_loc = threadIdx.x; v_loc < npao_u; v_loc += blockDim.x) {
                    const int v_c = pao_d[d_paos[v_loc]];
                    double val = 0.0;
                    if (v_c >= 0) {
                        const int uv = uv_row[v_c];
                        if (uv >= 0) val = qab_q[uv];
                    }
                    dst_row[v_loc] = val;
                }
            }
        }
    }
}

// Phase 8B: Atom-centric shared-Q_c scatter of X_tno into stacked [m_U, N_G] row-major buffer.
struct TriplesXStackItem {
    const double* src_x;  // d_X_tno for triplet vi: [npao_vi, ntno_vi] row-major
    double* dst_x_base;   // d_X_c base for atom sub-group: [m_U, N_G] row-major
    int map_off;          // offset into d_u_map (length npao_vi; maps u_loc -> u_G in [0, m_U), or -1)
    int npao_vi;
    int ntno_vi;
    int col_off;          // column offset in [0, N_G)
    int N_G;              // total columns of group
};

__global__ void triples_scatter_x_stack_kernel(
    int n_items,
    const TriplesXStackItem* __restrict__ d_items,
    const int* __restrict__ d_u_map) {
    const int bi = blockIdx.x;
    if (bi >= n_items) return;
    const TriplesXStackItem it = d_items[bi];
    const int* u_map = d_u_map + it.map_off;
    const int nt = it.ntno_vi;
    const int ng = it.N_G;
    const int npa = it.npao_vi;
    for (int u_loc = 0; u_loc < npa; ++u_loc) {
        const int u_g = u_map[u_loc];
        if (u_g < 0) continue;
        const double* srow = it.src_x + static_cast<size_t>(u_loc) * static_cast<size_t>(nt);
        double* drow = it.dst_x_base + static_cast<size_t>(u_g) * static_cast<size_t>(ng) + static_cast<size_t>(it.col_off);
        for (int a = threadIdx.x; a < nt; a += blockDim.x) {
            drow[a] = srow[a];
        }
    }
}

// Phase 8B: Atom-centric shared-Q_c gather: reads uv_map ONCE across all qb_c aux functions (<= 256)
// and ONCE across all triplets in the atom sub-group, writing [qb_c, m_U, m_U] row-major.
struct TriplesQabAtomGroup {
    int atom_c;
    int q_list_off;   // offset into d_q_list (length qb_c, qb_c <= 256)
    int qb_c;
    int uc_list_off;  // offset into d_uc_list (length m_U; pre-translated atom-local PAO indices >= 0)
    int m_U;
    double* dst;      // [qb_c, m_U, m_U] row-major
};

__global__ void triples_gather_qab_atom_kernel(
    int n_groups,
    const TriplesQabAtomGroup* __restrict__ d_groups,
    const int* __restrict__ d_q_list,
    const int* __restrict__ d_uc_list,
    const int* __restrict__ d_atom_npao,
    const size_t* __restrict__ d_atom_uv_off,
    const int* __restrict__ d_atom_uv_map,
    const size_t* __restrict__ d_qab_off,
    const double* __restrict__ d_qab_data) {
    const int gi = blockIdx.y;
    if (gi >= n_groups) return;
    const TriplesQabAtomGroup grp = d_groups[gi];
    const int m_U = grp.m_U;
    const int u_loc = blockIdx.x;
    if (u_loc >= m_U) return;

    __shared__ size_t s_qoff[256];
    const int qb_c = grp.qb_c;
    if (threadIdx.x < qb_c) {
        s_qoff[threadIdx.x] = d_qab_off[d_q_list[grp.q_list_off + threadIdx.x]];
    }
    __syncthreads();

    const int c = grp.atom_c;
    const int np_c = d_atom_npao[c];
    const int* uv_map = d_atom_uv_map + d_atom_uv_off[c];
    const int* uc_list = d_uc_list + grp.uc_list_off;
    const int u_c = uc_list[u_loc];
    const int* uv_row = uv_map + static_cast<size_t>(u_c) * static_cast<size_t>(np_c);
    double* dst = grp.dst;
    const size_t stride_q = static_cast<size_t>(m_U) * static_cast<size_t>(m_U);
    const size_t row_off = static_cast<size_t>(u_loc) * static_cast<size_t>(m_U);

    for (int v_loc = threadIdx.x; v_loc < m_U; v_loc += blockDim.x) {
        const int uv = uv_row[uc_list[v_loc]];
        const size_t cell = row_off + static_cast<size_t>(v_loc);
        if (uv >= 0) {
            for (int ql = 0; ql < qb_c; ++ql) {
                dst[static_cast<size_t>(ql) * stride_q + cell] = d_qab_data[s_qoff[ql] + static_cast<size_t>(uv)];
            }
        } else {
            for (int ql = 0; ql < qb_c; ++ql) {
                dst[static_cast<size_t>(ql) * stride_q + cell] = 0.0;
            }
        }
    }
}

// Stage 3 (Direct qab_-free): Atom-centric shared-Q_c gather directly from masked DlpnoDirectQabStreamer slab.
// Reads d_R_slab[n_q, n_u_tile, n_v_tile] ONCE per atom sub-group across all qb_c <= 256 aux functions,
// producing compact R_diag[qb_c, m_U, m_U] (from columns [0, n_v_diag)) and R_up[qb_c, m_U, m_V]
// (from strict-upper columns [n_v_diag, n_v_tile)).
struct TriplesDirectRAtomGroup {
    int q_sl_off;
    int qb_c;
    int u_t_off;
    int m_U;
    int v_t_off;
    int m_V;
    double* dst_diag;
    double* dst_up;
};

__global__ void triples_gather_direct_r_atom_kernel(
    int n_groups,
    int n_u_tile,
    int n_v_tile,
    const TriplesDirectRAtomGroup* __restrict__ d_groups,
    const int* __restrict__ d_q_sl_list,
    const int* __restrict__ d_u_t_list,
    const int* __restrict__ d_v_t_list,
    const double* __restrict__ d_R_slab) {
    const int gi = static_cast<int>(blockIdx.y);
    if (gi >= n_groups) return;
    const TriplesDirectRAtomGroup grp = d_groups[gi];
    const int u_g = static_cast<int>(blockIdx.x);
    if (u_g >= grp.m_U) return;

    __shared__ int s_qsl[256];
    const int qb_c = grp.qb_c;
    for (int ql = static_cast<int>(threadIdx.x); ql < qb_c; ql += static_cast<int>(blockDim.x)) {
        s_qsl[ql] = d_q_sl_list[grp.q_sl_off + ql];
    }
    __syncthreads();

    const int m_U = grp.m_U;
    const int m_V = grp.m_V;
    const int* u_t_list = d_u_t_list + grp.u_t_off;
    const int u_tile = u_t_list[u_g];
    const size_t tile_q_stride = static_cast<size_t>(n_u_tile) * static_cast<size_t>(n_v_tile);
    const size_t u_row_off = static_cast<size_t>(u_tile) * static_cast<size_t>(n_v_tile);

    const size_t diag_q_stride = static_cast<size_t>(m_U) * static_cast<size_t>(m_U);
    const size_t diag_row_off = static_cast<size_t>(u_g) * static_cast<size_t>(m_U);
    for (int v_g = static_cast<int>(threadIdx.x); v_g < m_U; v_g += static_cast<int>(blockDim.x)) {
        const int v_tile = u_t_list[v_g];
        const size_t src_cell = u_row_off + static_cast<size_t>(v_tile);
        const size_t dst_cell = diag_row_off + static_cast<size_t>(v_g);
        for (int ql = 0; ql < qb_c; ++ql) {
            grp.dst_diag[static_cast<size_t>(ql) * diag_q_stride + dst_cell] =
                d_R_slab[static_cast<size_t>(s_qsl[ql]) * tile_q_stride + src_cell];
        }
    }

    if (m_V > 0 && grp.dst_up != nullptr) {
        const int* v_t_list = d_v_t_list + grp.v_t_off;
        const size_t up_q_stride = static_cast<size_t>(m_U) * static_cast<size_t>(m_V);
        const size_t up_row_off = static_cast<size_t>(u_g) * static_cast<size_t>(m_V);
        for (int v_g = static_cast<int>(threadIdx.x); v_g < m_V; v_g += static_cast<int>(blockDim.x)) {
            const int v_tile = v_t_list[v_g];
            const size_t src_cell = u_row_off + static_cast<size_t>(v_tile);
            const size_t dst_cell = up_row_off + static_cast<size_t>(v_g);
            for (int ql = 0; ql < qb_c; ++ql) {
                grp.dst_up[static_cast<size_t>(ql) * up_q_stride + dst_cell] =
                    d_R_slab[static_cast<size_t>(s_qsl[ql]) * tile_q_stride + src_cell];
            }
        }
    }
}

// Batched symmetrize-add for strict-upper tile contributions: dst_Qvv[ql, a, b] += src_M[ql, a, b] + src_M[ql, b, a].
// Grid: dim3(max_qb, n_items, 1), Block: 256.
struct TriplesSymAddItem {
    const double* src_M;
    double* dst_Qvv;
    int qb_c;
    int nt;
};

__global__ void triples_sym_add_batch_kernel(
    int n_items,
    const TriplesSymAddItem* __restrict__ d_items) {
    const int ii = static_cast<int>(blockIdx.y);
    if (ii >= n_items) return;
    const TriplesSymAddItem it = d_items[ii];
    const int ql = static_cast<int>(blockIdx.x);
    if (ql >= it.qb_c) return;
    const int nt = it.nt;
    const int nt2 = nt * nt;
    const size_t off = static_cast<size_t>(ql) * static_cast<size_t>(nt2);
    const double* M = it.src_M + off;
    double* Q = it.dst_Qvv + off;
    for (int idx = static_cast<int>(threadIdx.x); idx < nt2; idx += static_cast<int>(blockDim.x)) {
        const int a = idx / nt;
        const int b = idx - a * nt;
        Q[idx] += M[idx] + M[b * nt + a];
    }
}

// Gather selected rows of row-major [naux_u, cols] d_src -> [n_rows, cols] d_dst (row_idx < 0 writes 0.0).
__global__ void triples_gather_zv_rows_kernel(
    int n_rows,
    int cols,
    const int* __restrict__ d_row_idx,
    const double* __restrict__ d_src,
    double* __restrict__ d_dst) {
    const int r = static_cast<int>(blockIdx.x);
    if (r >= n_rows) return;
    const int sr = d_row_idx[r];
    double* drow = d_dst + static_cast<size_t>(r) * static_cast<size_t>(cols);
    if (sr < 0) {
        for (int c = static_cast<int>(threadIdx.x); c < cols; c += static_cast<int>(blockDim.x)) {
            drow[c] = 0.0;
        }
    } else {
        const double* srow = d_src + static_cast<size_t>(sr) * static_cast<size_t>(cols);
        for (int c = static_cast<int>(threadIdx.x); c < cols; c += static_cast<int>(blockDim.x)) {
            drow[c] = srow[c];
        }
    }
}

// Inline host LAPACK metric fallback for direct_qab mode (zero CPU qab_ fallback!).
// Tries Fortran col-major lower C_DPOTRF('L', ...); if non-SPD (or force_mode == 2),
// forms symmetric J^{-1/2} via Matrix::diagonalize with 1.0e-14 cutoff (matching triples.cc).
struct TriplesMetricFallbackFactor {
    bool is_eig = false;
    std::vector<double> L_padded;  // col-major [A_pad, A_pad] lower triangular L (J = L L^T)
    std::vector<double> J_mhalf;   // symmetric [naux_u, naux_u] J^{-1/2}
};

TriplesMetricFallbackFactor triples_solve_metric_host_fallback(
    const std::vector<int>& ribfs,
    const SharedMatrix& full_metric,
    int A_pad,
    int force_mode) {
    TriplesMetricFallbackFactor out;
    const int n = static_cast<int>(ribfs.size());
    if (n <= 0) return out;

    const double* const* Jp = full_metric->pointer();
    std::vector<double> L_cm(static_cast<size_t>(n) * static_cast<size_t>(n), 0.0);
    for (int c = 0; c < n; ++c) {
        const int gc = ribfs[c];
        for (int r = 0; r < n; ++r) {
            L_cm[static_cast<size_t>(c) * static_cast<size_t>(n) + static_cast<size_t>(r)] = Jp[ribfs[r]][gc];
        }
    }

    int info = (force_mode == 2) ? 1 : C_DPOTRF('L', n, L_cm.data(), n);
    if (info == 0) {
        out.is_eig = false;
        out.L_padded.assign(static_cast<size_t>(A_pad) * static_cast<size_t>(A_pad), 0.0);
        for (int c = 0; c < A_pad; ++c) {
            for (int r = c; r < A_pad; ++r) {
                if (r < n && c < n) {
                    out.L_padded[static_cast<size_t>(c) * static_cast<size_t>(A_pad) + static_cast<size_t>(r)] =
                        L_cm[static_cast<size_t>(c) * static_cast<size_t>(n) + static_cast<size_t>(r)];
                } else if (r == c) {
                    out.L_padded[static_cast<size_t>(c) * static_cast<size_t>(A_pad) + static_cast<size_t>(r)] = 1.0;
                }
            }
        }
        return out;
    }

    // Non-SPD or forced eigen-inverse: symmetric J^{-1/2} = U diag(lam^{-1/2}) U^T with 1e-14 cutoff.
    out.is_eig = true;
    auto J_mat = std::make_shared<Matrix>(n, n);
    double** jmp = J_mat->pointer();
    for (int r = 0; r < n; ++r) {
        const int gr = ribfs[r];
        for (int c = 0; c < n; ++c) {
            jmp[r][c] = Jp[gr][ribfs[c]];
        }
    }
    auto evecs = std::make_shared<Matrix>(n, n);
    auto evals = std::make_shared<Vector>(n);
    J_mat->diagonalize(evecs, evals);
    const double* ev = evals->pointer();
    const double* const* U = evecs->pointer();
    double lam_max = 0.0;
    for (int i = 0; i < n; ++i) lam_max = std::max(lam_max, ev[i]);
    const double thresh = 1.0e-14 * lam_max;

    std::vector<double> inv_sqrt(n, 0.0);
    for (int i = 0; i < n; ++i) {
        if (ev[i] > thresh) inv_sqrt[i] = 1.0 / std::sqrt(ev[i]);
    }
    out.J_mhalf.assign(static_cast<size_t>(n) * static_cast<size_t>(n), 0.0);
    for (int r = 0; r < n; ++r) {
        for (int c = r; c < n; ++c) {
            double s = 0.0;
            for (int k = 0; k < n; ++k) s += U[r][k] * inv_sqrt[k] * U[c][k];
            out.J_mhalf[static_cast<size_t>(r) * static_cast<size_t>(n) + static_cast<size_t>(c)] = s;
            out.J_mhalf[static_cast<size_t>(c) * static_cast<size_t>(n) + static_cast<size_t>(r)] = s;
        }
    }
    return out;
}

// Gather stacked G_pno rows across a sub-chunk of triplets into M_stack_chunk (row-major per triplet).
struct TriplesChunkStackSpan {
    size_t g_off;
    size_t m_dst_off;
    int pao_off;
    int npao_u;
    int npno_u;
};

__global__ void triples_gather_g_stack_chunk_kernel(
    int n_spans,
    int nbf,
    const TriplesChunkStackSpan* __restrict__ spans,
    const int* __restrict__ d_chunk_paos,
    const double* __restrict__ d_G_pno,
    double* __restrict__ d_M_stack_chunk) {
    const int si = blockIdx.x;
    if (si >= n_spans) return;
    const TriplesChunkStackSpan sp = spans[si];
    const double* G_u = d_G_pno + sp.g_off;
    const int* paos = d_chunk_paos + sp.pao_off;
    double* dst = d_M_stack_chunk + sp.m_dst_off;
    const int npa = sp.npao_u;
    const int tot = sp.npno_u * npa;
    for (int t = threadIdx.x; t < tot; t += blockDim.x) {
        const int a = t / npa;
        const int p = t - a * npa;
        dst[t] = G_u[static_cast<size_t>(a) * nbf + paos[p]];
    }
}

// Gather S_pao[paos_u, paos_ijk] (row-major [npao_u, npao_ijk]) for fallback !g_pno_on_gpu.
__global__ void triples_gather_s_rect_kernel(
    int npao_u,
    int npao_ijk,
    int nbf,
    const int* __restrict__ d_paos_u,
    const int* __restrict__ d_paos_ijk,
    const double* __restrict__ d_S_pao,
    double* __restrict__ d_out) {
    const int r = blockIdx.x;
    if (r >= npao_u) return;
    const int gr = d_paos_u[r];
    const double* src = d_S_pao + static_cast<size_t>(gr) * nbf;
    double* dst = d_out + static_cast<size_t>(r) * npao_ijk;
    for (int c = threadIdx.x; c < npao_ijk; c += blockDim.x) {
        dst[c] = src[d_paos_ijk[c]];
    }
}

// Form W_ijk, V_ijk, T_ijk ([n_pad, n_pad, n_pad], zero-padded outside [0..n_true)^3) from 3 paired Wpairs
// ([n_true^2, 2*n_true] each), projected singles T_i/j/k, K_jk/ik/ij (row stride ld_kvv), e_tno, f_ijk.
__global__ void triples_form_wvt_kernel(
    int n_true,
    int n_pad,
    int ld_kvv,
    double f_ijk,
    const double* __restrict__ Wp0,
    const double* __restrict__ Wp1,
    const double* __restrict__ Wp2,
    const double* __restrict__ T_i,
    const double* __restrict__ T_j,
    const double* __restrict__ T_k,
    const double* __restrict__ K_jk,
    const double* __restrict__ K_ik,
    const double* __restrict__ K_ij,
    const double* __restrict__ e_tno,
    double* __restrict__ W_out,
    double* __restrict__ V_out,
    double* __restrict__ T_out) {
    const int np2 = n_pad * n_pad;
    const int np3 = np2 * n_pad;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= np3) return;

    const int a = idx / np2;
    const int rem = idx - a * np2;
    const int b = rem / n_pad;
    const int c = rem - b * n_pad;
    if (a >= n_true || b >= n_true || c >= n_true) {
        W_out[idx] = 0.0;
        V_out[idx] = 0.0;
        T_out[idx] = 0.0;
        return;
    }

    const int n2w = 2 * n_true;
    const double w =
        Wp0[(a * n_true + b) * n2w + c] +
        Wp0[(a * n_true + c) * n2w + n_true + b] +
        Wp1[(b * n_true + a) * n2w + c] +
        Wp1[(b * n_true + c) * n2w + n_true + a] +
        Wp2[(c * n_true + a) * n2w + b] +
        Wp2[(c * n_true + b) * n2w + n_true + a];

    const double v = w + T_i[a] * K_jk[b * ld_kvv + c] + T_j[b] * K_ik[a * ld_kvv + c] + T_k[c] * K_ij[a * ld_kvv + b];
    const double denom = e_tno[a] + e_tno[b] + e_tno[c] - f_ijk;
    const double t = -w / denom;

    W_out[idx] = w;
    V_out[idx] = v;
    T_out[idx] = t;
}

struct TriplesWvtBatchDesc {
    int n_true;
    int n_pad;
    int ld_kvv;
    double f_ijk;
    const double* Wp0;
    const double* Wp1;
    const double* Wp2;
    const double* T_i;
    const double* T_j;
    const double* T_k;
    const double* K_jk;
    const double* K_ik;
    const double* K_ij;
    const double* e_tno;
    double* W_out;
    double* V_out;
    double* T_out;
};

// Multi-triplet batched W, V, T formation (W_out may be nullptr when !keep_iter_on_gpu to save 1/3 bandwidth).
__global__ void triples_form_wvt_batch_kernel(
    int B,
    const TriplesWvtBatchDesc* __restrict__ d_descs) {
    const int bi = blockIdx.y;
    if (bi >= B) return;
    const TriplesWvtBatchDesc ds = d_descs[bi];
    const int n_true = ds.n_true;
    const int n_pad = ds.n_pad;
    if (n_pad <= 0) return;
    const int np2 = n_pad * n_pad;
    const int np3 = np2 * n_pad;
    const int n2w = 2 * n_true;
    const int ld_kvv = ds.ld_kvv;
    const double f_ijk = ds.f_ijk;

    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < np3; idx += gridDim.x * blockDim.x) {
        const int a = idx / np2;
        const int rem = idx - a * np2;
        const int b = rem / n_pad;
        const int c = rem - b * n_pad;
        if (a >= n_true || b >= n_true || c >= n_true) {
            if (ds.W_out) ds.W_out[idx] = 0.0;
            ds.V_out[idx] = 0.0;
            ds.T_out[idx] = 0.0;
            continue;
        }
        const double w =
            ds.Wp0[(a * n_true + b) * n2w + c] +
            ds.Wp0[(a * n_true + c) * n2w + n_true + b] +
            ds.Wp1[(b * n_true + a) * n2w + c] +
            ds.Wp1[(b * n_true + c) * n2w + n_true + a] +
            ds.Wp2[(c * n_true + a) * n2w + b] +
            ds.Wp2[(c * n_true + b) * n2w + n_true + a];

        const double v = w + ds.T_i[a] * ds.K_jk[b * ld_kvv + c] +
                         ds.T_j[b] * ds.K_ik[a * ld_kvv + c] +
                         ds.T_k[c] * ds.K_ij[a * ld_kvv + b];
        const double denom = ds.e_tno[a] + ds.e_tno[b] + ds.e_tno[c] - f_ijk;
        const double t = -w / denom;

        if (ds.W_out) ds.W_out[idx] = w;
        ds.V_out[idx] = v;
        ds.T_out[idx] = t;
    }
}

// Compute exact (T) energy for one triplet ijk without forming permuted copies of V (multi-block atomicAdd):
//   e_ijk = prefactor * sum_{a,b,c} T(a,b,c) * (8*V(a,b,c) - 4*V(c,b,a) - 4*V(a,c,b) - 4*V(b,a,c) + 2*V(b,c,a) + 2*V(c,a,b))
__global__ void triples_t_energy_kernel(
    int n,
    double prefactor,
    const double* __restrict__ V,
    const double* __restrict__ T,
    double* __restrict__ d_e_out) {
    const int n2 = n * n;
    const int n3 = n2 * n;

    double sum = 0.0;
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < n3; idx += gridDim.x * blockDim.x) {
        const int a = idx / n2;
        const int rem = idx - a * n2;
        const int b = rem / n;
        const int c = rem - b * n;

        const double v_abc = V[idx];
        const double v_cba = V[(c * n + b) * n + a];
        const double v_acb = V[(a * n + c) * n + b];
        const double v_bac = V[(b * n + a) * n + c];
        const double v_bca = V[(b * n + c) * n + a];
        const double v_cab = V[(c * n + a) * n + b];

        const double comb = 8.0 * v_abc - 4.0 * (v_cba + v_acb + v_bac) + 2.0 * (v_bca + v_cab);
        sum = fma(T[idx], comb, sum);
    }

    __shared__ double s_red[256];
    s_red[threadIdx.x] = sum;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (threadIdx.x < s) s_red[threadIdx.x] += s_red[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        atomicAdd(d_e_out, prefactor * s_red[0]);
    }
}

// ---- Kernels for Phase 4B: Full GPU Iterative (T) ----

inline int triples_perm_index(int i, int j, int k) {
    if (i <= j && j <= k && i <= k) {
        return 0;
    } else if (i <= k && k <= j && i <= j) {
        return 1;
    } else if (j <= i && i <= k && j <= k) {
        return 2;
    } else if (j <= k && k <= i && j <= i) {
        return 3;
    } else if (k <= i && i <= j && k <= j) {
        return 4;
    }
    return 5;
}

struct TriplesEdgeGatherSpan {
    int pao_off;
    int npao_b;
    size_t m_off;
};

// Gather M_e[ntno_a, npao_b] = G_a[:, paos_b] for all neighbor edges e of anchor triplet a.
__global__ void triples_gather_g_cols_batch_kernel(
    int n_edges,
    int ntno_a,
    int nbf,
    const TriplesEdgeGatherSpan* __restrict__ spans,
    const int* __restrict__ d_edge_paos,
    const double* __restrict__ d_G_a,
    double* __restrict__ d_M_batch) {
    const int e = blockIdx.x;
    if (e >= n_edges) return;
    const TriplesEdgeGatherSpan sp = spans[e];
    const int npb = sp.npao_b;
    const int tot = ntno_a * npb;
    const int* paos_b = d_edge_paos + sp.pao_off;
    double* dst = d_M_batch + sp.m_off;
    for (int t = threadIdx.x; t < tot; t += blockDim.x) {
        const int r = t / npb;
        const int c = t - r * npb;
        dst[t] = d_G_a[static_cast<size_t>(r) * nbf + paos_b[c]];
    }
}

struct TriplesIterChunkTriplet {
    int ijk;
    int n_true;
    int n_pad;
    double f_ijk;
    size_t n3_off;
    size_t e_off;
    size_t r_off;
    int task_start;
    int task_end;
};

__global__ void triples_iter_init_r_chunk_kernel(
    int B,
    const TriplesIterChunkTriplet* __restrict__ d_tr,
    const double* __restrict__ d_W,
    const double* __restrict__ d_T,
    const double* __restrict__ d_e_tno,
    double* __restrict__ d_R_chunk) {
    const int b = blockIdx.y;
    if (b >= B) return;
    const TriplesIterChunkTriplet tr = d_tr[b];
    const int nt = tr.n_true;
    const int np = tr.n_pad;
    if (nt <= 0) return;
    const int nt2 = nt * nt;
    const int nt3 = nt2 * nt;
    const double* W = d_W + tr.n3_off;
    const double* T = d_T + tr.n3_off;
    const double* e = d_e_tno + tr.e_off;
    double* R = d_R_chunk + tr.r_off;
    const double f_ijk = tr.f_ijk;

    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < nt3; idx += gridDim.x * blockDim.x) {
        const int a = idx / nt2;
        const int rem = idx - a * nt2;
        const int bi = rem / nt;
        const int c = rem - bi * nt;
        const size_t p_idx = (static_cast<size_t>(a) * np + bi) * np + c;
        const double denom = e[a] + e[bi] + e[c] - f_ijk;
        R[p_idx] = fma(T[p_idx], denom, W[p_idx]);
    }
}

struct TriplesIterPermTask {
    const double* src;
    double* dst;
    int n;
    int perm_idx;
};

// Coalesced 16x16 shared-memory tiled 3D tensor permutation for all 5 non-identity perms (1..5).
// Block dim must be dim3(16, 16).
__global__ void triples_iter_perm_batch_kernel(
    int n_tasks,
    const TriplesIterPermTask* __restrict__ d_tasks) {
    const int t = blockIdx.y;
    if (t >= n_tasks) return;
    const TriplesIterPermTask tk = d_tasks[t];
    const int n = tk.n;
    if (n <= 0) return;
    const size_t n_sz = static_cast<size_t>(n);
    const double* src = tk.src;
    double* dst = tk.dst;
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int p = tk.perm_idx;

    if (p == 2) {
        // dst[a, b, c] = src[b, a, c]: c is stride-1 in both src and dst (already 100% coalesced).
        const int n2 = n * n;
        const int t_ab = (n2 + 15) / 16;
        const int t_c = (n + 15) / 16;
        const int tot_tiles = t_ab * t_c;
        for (int tid = blockIdx.x; tid < tot_tiles; tid += gridDim.x) {
            const int ab_tile = tid / t_c;
            const int c = (tid - ab_tile * t_c) * 16 + tx;
            const int ab = ab_tile * 16 + ty;
            if (ab < n2 && c < n) {
                const int a = ab / n;
                const int b = ab - a * n;
                dst[(static_cast<size_t>(a) * n_sz + b) * n_sz + c] =
                    src[(static_cast<size_t>(b) * n_sz + a) * n_sz + c];
            }
        }
        return;
    }

    __shared__ double s_tile[16][17];
    const int nt = (n + 15) / 16;
    const int nt2 = nt * nt;
    const int tot_tiles = n * nt2;
    for (int tid = blockIdx.x; tid < tot_tiles; tid += gridDim.x) {
        const int fixed = tid / nt2;
        const int rem = tid - fixed * nt2;
        const int u_blk = (rem / nt) * 16;
        const int c_blk = (rem % nt) * 16;

        const int u_in = u_blk + tx;
        const int c_in = c_blk + ty;
        if (u_in < n && c_in < n) {
            size_t s_idx = 0;
            if (p == 1) {
                // src[a, c, b] (fixed=a, u=b)
                s_idx = (static_cast<size_t>(fixed) * n_sz + c_in) * n_sz + u_in;
            } else if (p == 3) {
                // src[b, c, a] (fixed=b, u=a)
                s_idx = (static_cast<size_t>(fixed) * n_sz + c_in) * n_sz + u_in;
            } else if (p == 4) {
                // src[c, a, b] (fixed=a, u=b)
                s_idx = (static_cast<size_t>(c_in) * n_sz + fixed) * n_sz + u_in;
            } else {
                // p == 5: src[c, b, a] (fixed=b, u=a)
                s_idx = (static_cast<size_t>(c_in) * n_sz + fixed) * n_sz + u_in;
            }
            s_tile[ty][tx] = src[s_idx];
        }
        __syncthreads();

        const int u_out = u_blk + ty;
        const int c_out = c_blk + tx;
        if (u_out < n && c_out < n) {
            size_t d_idx = 0;
            if (p == 1 || p == 4) {
                // dst[a, b, c] (fixed=a, u=b)
                d_idx = (static_cast<size_t>(fixed) * n_sz + u_out) * n_sz + c_out;
            } else {
                // p == 3 || p == 5: dst[a, b, c] (fixed=b, u=a)
                d_idx = (static_cast<size_t>(u_out) * n_sz + fixed) * n_sz + c_out;
            }
            dst[d_idx] = s_tile[tx][ty];
        }
        __syncthreads();
    }
}

struct TriplesIterTrTask {
    const double* src;
    double* dst;
    int n_new;
    int n_old;
};

// Coalesced 16x16 shared-memory tiled transpose: A_T[(a * nn + b) * no + c] = M2[(a * no + c) * nn + b].
// Block dim must be dim3(16, 16).
__global__ void triples_iter_tr_acb_batch_kernel(
    int n_tasks,
    const TriplesIterTrTask* __restrict__ d_tasks) {
    const int t = blockIdx.y;
    if (t >= n_tasks) return;
    const TriplesIterTrTask tk = d_tasks[t];
    const int nn = tk.n_new;
    const int no = tk.n_old;
    if (nn <= 0 || no <= 0) return;

    __shared__ double s_tile[16][17];
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tb = (nn + 15) / 16;
    const int tc = (no + 15) / 16;
    const int tbc = tb * tc;
    const int tot_tiles = nn * tbc;
    const double* src = tk.src;
    double* dst = tk.dst;

    for (int tid = blockIdx.x; tid < tot_tiles; tid += gridDim.x) {
        const int a = tid / tbc;
        const int rem = tid - a * tbc;
        const int b_blk = (rem / tc) * 16;
        const int c_blk = (rem % tc) * 16;

        const int b_in = b_blk + tx;
        const int c_in = c_blk + ty;
        if (c_in < no && b_in < nn) {
            s_tile[ty][tx] = src[(static_cast<size_t>(a) * no + c_in) * nn + b_in];
        }
        __syncthreads();

        const int b_out = b_blk + ty;
        const int c_out = c_blk + tx;
        if (b_out < nn && c_out < no) {
            dst[(static_cast<size_t>(a) * nn + b_out) * no + c_out] = s_tile[tx][ty];
        }
        __syncthreads();
    }
}

struct TriplesIterAccumTask {
    const double* M3;
    double coeff;
};

// Coalesced 16x16 shared-memory tiled accumulate + transpose:
//   R[a, b, c] += sum_{t} coeff[t] * M3[t][a, c, b] (with padded stride n_pad, tiled over physical [0..n_true)).
// Block dim must be dim3(16, 16).
__global__ void triples_iter_accum_r_batch_kernel(
    int B,
    const TriplesIterChunkTriplet* __restrict__ d_tr,
    const TriplesIterAccumTask* __restrict__ d_accum,
    double* __restrict__ d_R_chunk) {
    const int b = blockIdx.y;
    if (b >= B) return;
    const TriplesIterChunkTriplet tr = d_tr[b];
    const int nt = tr.n_true;
    const int np = tr.n_pad;
    if (nt <= 0 || tr.task_start >= tr.task_end) return;

    __shared__ double s_tile[16][17];
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tt = (nt + 15) / 16;
    const int tt2 = tt * tt;
    const int tot_tiles = nt * tt2;
    double* R = d_R_chunk + tr.r_off;

    for (int tid = blockIdx.x; tid < tot_tiles; tid += gridDim.x) {
        const int a = tid / tt2;
        const int rem = tid - a * tt2;
        const int b_blk = (rem / tt) * 16;
        const int c_blk = (rem % tt) * 16;

        const int b_in = b_blk + tx;
        const int c_in = c_blk + ty;
        double acc = 0.0;
        if (c_in < nt && b_in < nt) {
            const size_t src_idx = (static_cast<size_t>(a) * np + c_in) * np + b_in;
            for (int t = tr.task_start; t < tr.task_end; ++t) {
                const TriplesIterAccumTask tk = d_accum[t];
                acc = fma(tk.coeff, tk.M3[src_idx], acc);
            }
        }
        s_tile[ty][tx] = acc;
        __syncthreads();

        const int b_out = b_blk + ty;
        const int c_out = c_blk + tx;
        if (b_out < nt && c_out < nt) {
            const size_t dst_idx = (static_cast<size_t>(a) * np + b_out) * np + c_out;
            R[dst_idx] += s_tile[tx][ty];
        }
        __syncthreads();
    }
}

// Update T_ijk -= R_ijk / denom over physical [0..n_true)^3 (stride n_pad) and compute exact RMS = sqrt(sum(R^2)/n_true^3).
__global__ void triples_iter_update_rms_kernel(
    int B,
    const TriplesIterChunkTriplet* __restrict__ d_tr,
    const double* __restrict__ d_R_chunk,
    const double* __restrict__ d_e_tno,
    double* __restrict__ d_T,
    double* __restrict__ d_rms) {
    const int b = blockIdx.x;
    if (b >= B) return;
    const TriplesIterChunkTriplet tr = d_tr[b];
    const int nt = tr.n_true;
    const int np = tr.n_pad;
    if (nt <= 0) {
        if (threadIdx.x == 0) d_rms[tr.ijk] = 0.0;
        return;
    }
    const int nt2 = nt * nt;
    const int nt3 = nt2 * nt;
    const double* R = d_R_chunk + tr.r_off;
    const double* e = d_e_tno + tr.e_off;
    double* T = d_T + tr.n3_off;
    const double f_ijk = tr.f_ijk;

    double sum_sq = 0.0;
    for (int idx = threadIdx.x; idx < nt3; idx += blockDim.x) {
        const int a = idx / nt2;
        const int rem = idx - a * nt2;
        const int bi = rem / nt;
        const int c = rem - bi * nt;
        const size_t p_idx = (static_cast<size_t>(a) * np + bi) * np + c;
        const double r = R[p_idx];
        const double denom = e[a] + e[bi] + e[c] - f_ijk;
        T[p_idx] -= r / denom;
        sum_sq = fma(r, r, sum_sq);
    }

    __shared__ double s_red[256];
    s_red[threadIdx.x] = sum_sq;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (threadIdx.x < s) s_red[threadIdx.x] += s_red[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        d_rms[tr.ijk] = sqrt(s_red[0] / static_cast<double>(nt3));
    }
}

// Evaluate exact (T) energy for all n_triplets in one batched kernel launch (supports padded stride n_pad
// and optional output index map d_out_idx).
__global__ void triples_t_energy_batch_kernel(
    int n_triplets,
    const int* __restrict__ d_n_true,
    const int* __restrict__ d_n_pad,
    const size_t* __restrict__ d_n3_off,
    const double* __restrict__ d_pref,
    const double* __restrict__ d_V,
    const double* __restrict__ d_T,
    double* __restrict__ d_e_out,
    const int* __restrict__ d_out_idx = nullptr) {
    const int ijk = blockIdx.x;
    if (ijk >= n_triplets) return;
    const int out_i = d_out_idx ? d_out_idx[ijk] : ijk;
    const int nt = d_n_true[ijk];
    const int np = d_n_pad[ijk];
    if (nt <= 0) {
        if (threadIdx.x == 0) d_e_out[out_i] = 0.0;
        return;
    }
    const int nt2 = nt * nt;
    const int nt3 = nt2 * nt;
    const double* V = d_V + d_n3_off[ijk];
    const double* T = d_T + d_n3_off[ijk];

    double sum = 0.0;
    for (int idx = threadIdx.x; idx < nt3; idx += blockDim.x) {
        const int a = idx / nt2;
        const int rem = idx - a * nt2;
        const int bi = rem / nt;
        const int c = rem - bi * nt;

        const size_t p_abc = (static_cast<size_t>(a) * np + bi) * np + c;
        const double v_abc = V[p_abc];
        const double v_cba = V[(static_cast<size_t>(c) * np + bi) * np + a];
        const double v_acb = V[(static_cast<size_t>(a) * np + c) * np + bi];
        const double v_bac = V[(static_cast<size_t>(bi) * np + a) * np + c];
        const double v_bca = V[(static_cast<size_t>(bi) * np + c) * np + a];
        const double v_cab = V[(static_cast<size_t>(c) * np + a) * np + bi];

        const double comb = 8.0 * v_abc - 4.0 * (v_cba + v_acb + v_bac) + 2.0 * (v_bca + v_cab);
        sum = fma(T[p_abc], comb, sum);
    }

    __shared__ double s_red[256];
    s_red[threadIdx.x] = sum;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (threadIdx.x < s) s_red[threadIdx.x] += s_red[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        d_e_out[out_i] = d_pref[ijk] * s_red[0];
    }
}

}  // namespace

// ---- DlpnoGpuTriplesState::Impl ----

struct DlpnoGpuTriplesState::Impl {
    int nbf = 0;
    int naux = 0;
    int natom = 0;
    int naocc = 0;
    int n_lmo_pairs = 0;
    int n_upairs = 0;

    std::vector<int> q_to_center;
    std::vector<int> atom_npao;
    std::vector<int> unique_pairs;
    std::vector<int> pair_to_upair;
    std::vector<std::vector<int>> i_j_to_ij;
    std::vector<std::vector<int>> u_paos;
    std::vector<int> u_npno;
    std::vector<int> pair_npno;
    std::vector<double> f_lmo_diag;

    std::vector<size_t> u_x_off;
    std::vector<size_t> u_g_off;
    std::vector<size_t> u_d_off;
    std::vector<size_t> p_t2_off;
    std::vector<size_t> i_t1_off;
    size_t tot_x_pno = 0;
    size_t tot_g_pno = 0;
    size_t tot_d_pair = 0;
    size_t tot_t2 = 0;
    size_t tot_t1 = 0;

    bool g_pno_on_gpu = false;
    bool df_oq_on_gpu = false;
    bool df_ab_on_gpu = false;
    size_t static_held_bytes = 0;

    // Static device arrays cached across all 3 TNO passes + 3 (T0) passes + iterative (T)
    TriplesGpuBuf<double> d_full_metric;
    TriplesGpuBuf<double> d_S_pao;
    TriplesGpuBuf<double> d_F_pao;
    TriplesGpuBuf<double> d_X_pno;
    TriplesGpuBuf<double> d_D_pair;
    TriplesGpuBuf<double> d_G_pno;
    TriplesGpuBuf<double> d_T1;
    TriplesGpuBuf<double> d_T2;
    SharedMatrix S_pao_host;
    SharedMatrix F_pao_host;
    SharedMatrix full_metric_host;

    TriplesGpuBuf<int> d_u_npno;
    TriplesGpuBuf<size_t> d_u_g_off;
    TriplesGpuBuf<size_t> d_u_d_off;

    // Optional GPU-resident sparse DF arrays (when within memory budget)
    TriplesGpuBuf<int> d_q_to_center, d_atom_nlmo, d_atom_npao, d_atom_lmo_dense, d_atom_pao_dense, d_atom_uv_map;
    TriplesGpuBuf<size_t> d_atom_uv_off, d_qij_off, d_qia_off, d_qab_off;
    TriplesGpuBuf<double> d_qij_data, d_qia_data, d_qab_data;

    // Phase 4B/6D: GPU-resident iterative (T) state populated directly by Pass-3 compute_lccsd_t0_gpu(save_memory=true)
    bool iter_on_gpu = false;
    bool iter_padded = false;
    size_t iter_held_bytes = 0;
    int iter_n_triplets = 0;
    std::vector<int> iter_n_tno;
    std::vector<int> iter_n_pad;
    std::vector<size_t> iter_t_n3_off;
    std::vector<size_t> iter_t_e_off;
    std::vector<const double*> iter_x_ptrs;
    TriplesGpuSlabPool iter_x_pool;
    TriplesGpuBuf<double> d_iter_W;
    TriplesGpuBuf<double> d_iter_V;
    TriplesGpuBuf<double> d_iter_T;
    TriplesGpuBuf<double> d_iter_X_tno;
    TriplesGpuBuf<double> d_iter_e_tno;
    TriplesGpuBuf<double> d_iter_e_ijk;

    // Phase 6D: Zero-copy GPU-resident current X_tno / e_tno from tno_transform_gpu() -> compute_lccsd_t0_gpu()
    bool cur_tno_on_gpu = false;
    int cur_tno_n_triplets = 0;
    std::vector<int> cur_tno_npao;
    std::vector<int> cur_tno_ntno;
    std::vector<const double*> cur_tno_x_ptrs;
    std::vector<const double*> cur_tno_e_ptrs;
    TriplesGpuSlabPool cur_tno_pool;

    // Phase 6B/6D: Step-2 -> Step-3 uncanonicalized TNO subspace cache (slab-pooled; cleared right after Step 3)
    bool tno_cache_valid = false;
    double tno_cache_s_cut = 0.0;
    std::vector<std::tuple<int, int, int>> tno_cache_ijk;
    std::vector<std::vector<int>> tno_cache_paos;
    std::vector<int> tno_cache_n_kept;
    std::vector<std::vector<double>> tno_cache_occ;
    std::vector<const double*> tno_cache_x_ptrs;
    std::vector<const double*> tno_cache_f_ptrs;
    TriplesGpuSlabPool tno_cache_pool;

    size_t tno_cache_bytes() const noexcept { return tno_cache_pool.allocated_bytes(); }
    size_t cur_tno_bytes() const noexcept { return cur_tno_pool.allocated_bytes(); }

    void clear_cur_tno() noexcept {
        cur_tno_pool.clear();
        cur_tno_x_ptrs.clear();
        cur_tno_e_ptrs.clear();
        cur_tno_npao.clear();
        cur_tno_ntno.clear();
        cur_tno_n_triplets = 0;
        cur_tno_on_gpu = false;
    }

    void clear_tno_cache() noexcept {
        tno_cache_pool.clear();
        tno_cache_x_ptrs.clear();
        tno_cache_f_ptrs.clear();
        tno_cache_occ.clear();
        tno_cache_n_kept.clear();
        tno_cache_paos.clear();
        tno_cache_ijk.clear();
        tno_cache_s_cut = 0.0;
        tno_cache_valid = false;
    }

    void clear_iter_state() noexcept {
        d_iter_W.reset();
        d_iter_V.reset();
        d_iter_T.reset();
        d_iter_X_tno.reset();
        d_iter_e_tno.reset();
        d_iter_e_ijk.reset();
        iter_x_pool.clear();
        iter_x_ptrs.clear();
        iter_n_tno.clear();
        iter_n_pad.clear();
        iter_t_n3_off.clear();
        iter_t_e_off.clear();
        iter_n_triplets = 0;
        iter_held_bytes = 0;
        iter_padded = false;
        iter_on_gpu = false;
    }

    // Free static buffers no longer needed once Pass-3 (T0) is finished (only d_S_pao + d_iter_* are needed by iter (T))
    void release_pre_iter_static() noexcept {
        clear_tno_cache();
        clear_cur_tno();
        d_full_metric.reset();
        d_F_pao.reset();
        d_X_pno.reset();
        d_D_pair.reset();
        d_G_pno.reset();
        d_T1.reset();
        d_T2.reset();
        d_u_npno.reset();
        d_u_g_off.reset();
        d_u_d_off.reset();
        d_q_to_center.reset();
        d_atom_nlmo.reset();
        d_atom_npao.reset();
        d_atom_lmo_dense.reset();
        d_atom_pao_dense.reset();
        d_atom_uv_map.reset();
        d_atom_uv_off.reset();
        d_qij_off.reset();
        d_qia_off.reset();
        d_qab_off.reset();
        d_qij_data.reset();
        d_qia_data.reset();
        d_qab_data.reset();
        g_pno_on_gpu = false;
        df_oq_on_gpu = false;
        df_ab_on_gpu = false;
        static_held_bytes = (d_S_pao.get() != nullptr)
                                ? (static_cast<size_t>(nbf) * static_cast<size_t>(nbf) * sizeof(double))
                                : 0;
    }

    void release() noexcept {
        clear_tno_cache();
        clear_cur_tno();
        clear_iter_state();
        d_S_pao.reset();
        release_pre_iter_static();
    }
};

DlpnoGpuTriplesState::DlpnoGpuTriplesState() : impl_(std::make_unique<Impl>()) {}
DlpnoGpuTriplesState::~DlpnoGpuTriplesState() noexcept {
    if (impl_) impl_->release();
}
void DlpnoGpuTriplesState::release() noexcept {
    if (impl_) impl_->release();
}

std::unique_ptr<DlpnoGpuTriplesState> init_triples_gpu_state(const DlpnoGpuTriplesInitArgs& args) {
    using clock = std::chrono::steady_clock;
    auto t0 = clock::now();

    cuest_common::ensure_cuest_initialized();
    TriplesCublasGuard cublas_guard;

    auto state = std::make_unique<DlpnoGpuTriplesState>();
    auto& st = *state->impl_;

    st.nbf = args.basisset->nbf();
    st.naux = args.ribasis->nbf();
    st.natom = args.natom;
    st.naocc = args.naocc;
    st.n_lmo_pairs = static_cast<int>(args.ij_to_i_j.size());
    st.i_j_to_ij = args.i_j_to_ij;
    st.pair_npno = args.n_pno;
    st.f_lmo_diag.resize(st.naocc, 0.0);
    for (int i = 0; i < st.naocc; ++i) st.f_lmo_diag[i] = args.F_lmo->get(i, i);

    st.q_to_center.resize(st.naux);
    for (int q = 0; q < st.naux; ++q) st.q_to_center[q] = args.ribasis->function_to_center(q);

    st.pair_to_upair.assign(st.n_lmo_pairs, -1);
    st.unique_pairs.reserve(st.n_lmo_pairs);
    for (int ij = 0; ij < st.n_lmo_pairs; ++ij) {
        if (args.ij_to_i_j[ij].first <= args.ij_to_i_j[ij].second) {
            const int u = static_cast<int>(st.unique_pairs.size());
            st.unique_pairs.push_back(ij);
            st.pair_to_upair[ij] = u;
            st.pair_to_upair[args.ij_to_ji[ij]] = u;
        }
    }
    st.n_upairs = static_cast<int>(st.unique_pairs.size());

    st.u_paos.resize(st.n_upairs);
    st.u_npno.resize(st.n_upairs, 0);
    st.u_x_off.assign(st.n_upairs, 0);
    st.u_g_off.assign(st.n_upairs, 0);
    st.u_d_off.assign(st.n_upairs, 0);
    st.tot_x_pno = st.tot_g_pno = st.tot_d_pair = 0;
    for (int u = 0; u < st.n_upairs; ++u) {
        const int ij = st.unique_pairs[u];
        st.u_paos[u] = args.lmopair_to_paos[ij];
        const int np = args.n_pno[ij];
        const size_t npa = st.u_paos[u].size();
        st.u_npno[u] = np;
        st.u_x_off[u] = st.tot_x_pno;
        st.tot_x_pno += npa * static_cast<size_t>(np);
        st.u_g_off[u] = st.tot_g_pno;
        st.tot_g_pno += static_cast<size_t>(np) * static_cast<size_t>(st.nbf);
        st.u_d_off[u] = st.tot_d_pair;
        st.tot_d_pair += static_cast<size_t>(np) * static_cast<size_t>(np);
    }

    st.p_t2_off.assign(st.n_lmo_pairs, 0);
    st.tot_t2 = 0;
    for (int ij = 0; ij < st.n_lmo_pairs; ++ij) {
        st.p_t2_off[ij] = st.tot_t2;
        const size_t np = static_cast<size_t>(args.n_pno[ij]);
        st.tot_t2 += np * np;
    }

    st.i_t1_off.assign(st.naocc, 0);
    st.tot_t1 = 0;
    for (int i = 0; i < st.naocc; ++i) {
        st.i_t1_off[i] = st.tot_t1;
        const int ii = args.i_j_to_ij[i][i];
        st.tot_t1 += static_cast<size_t>(args.n_pno[ii]);
    }

    size_t free_bytes = 0;
    const size_t budget = triples_compute_gpu_budget(args.options, 0, &free_bytes);

    const size_t core_bytes =
        (static_cast<size_t>(st.naux) * st.naux + 2 * static_cast<size_t>(st.nbf) * st.nbf +
         st.tot_x_pno + st.tot_d_pair + st.tot_t2 + st.tot_t1) *
        sizeof(double);
    if (core_bytes + (16ULL << 20) > budget) {
        std::ostringstream msg;
        msg << "DLPNO cuEST Triples: core static arrays (" << core_bytes << " B) exceed GPU budget "
            << budget << " B (free=" << free_bytes << " B).";
        throw PSIEXCEPTION(msg.str());
    }

    // Precompute pair densities D_pair[u] = Tt_ij * T_ij^T + Tt_ij^T * T_ij (scaled by 0.5 if i == j) in parallel.
    std::vector<double> h_X_pno(st.tot_x_pno);
    std::vector<double> h_D_pair(st.tot_d_pair);
#pragma omp parallel for schedule(dynamic, 1)
    for (int u = 0; u < st.n_upairs; ++u) {
        const int ij = st.unique_pairs[u];
        const int i = args.ij_to_i_j[ij].first;
        const int j = args.ij_to_i_j[ij].second;
        const int np = st.u_npno[u];
        const size_t x_el = st.u_paos[u].size() * static_cast<size_t>(np);
        if (x_el > 0) {
            std::memcpy(h_X_pno.data() + st.u_x_off[u], args.X_pno[ij]->pointer()[0], x_el * sizeof(double));
        }
        if (np > 0) {
            auto D_ij = linalg::doublet(args.Tt_iajb[ij], args.T_iajb[ij], false, true);
            D_ij->add(linalg::doublet(args.Tt_iajb[ij], args.T_iajb[ij], true, false));
            if (i == j) D_ij->scale(0.5);
            std::memcpy(h_D_pair.data() + st.u_d_off[u], D_ij->pointer()[0],
                        static_cast<size_t>(np) * np * sizeof(double));
        }
    }

    std::vector<double> h_T2(st.tot_t2), h_T1(st.tot_t1);
#pragma omp parallel for schedule(static)
    for (int ij = 0; ij < st.n_lmo_pairs; ++ij) {
        const size_t el = static_cast<size_t>(args.n_pno[ij]) * static_cast<size_t>(args.n_pno[ij]);
        if (el > 0) std::memcpy(h_T2.data() + st.p_t2_off[ij], args.T_iajb[ij]->pointer()[0], el * sizeof(double));
    }
    for (int i = 0; i < st.naocc; ++i) {
        const int ii = args.i_j_to_ij[i][i];
        const size_t np = static_cast<size_t>(args.n_pno[ii]);
        if (np > 0) std::memcpy(h_T1.data() + st.i_t1_off[i], args.T_ia[i]->pointer()[0], np * sizeof(double));
    }

    st.S_pao_host = args.S_pao;
    st.F_pao_host = args.F_pao;
    st.full_metric_host = args.full_metric;
    st.d_full_metric.ensure(static_cast<size_t>(st.naux) * st.naux, "Triples full_metric");
    st.d_S_pao.ensure(static_cast<size_t>(st.nbf) * st.nbf, "Triples S_pao");
    st.d_F_pao.ensure(static_cast<size_t>(st.nbf) * st.nbf, "Triples F_pao");
    st.d_X_pno.ensure(std::max<size_t>(1, st.tot_x_pno), "Triples X_pno");
    st.d_D_pair.ensure(std::max<size_t>(1, st.tot_d_pair), "Triples D_pair");
    st.d_T2.ensure(std::max<size_t>(1, st.tot_t2), "Triples T2");
    st.d_T1.ensure(std::max<size_t>(1, st.tot_t1), "Triples T1");
    st.d_u_npno.ensure(std::max<size_t>(1, st.n_upairs), "Triples u_npno");
    st.d_u_d_off.ensure(std::max<size_t>(1, st.n_upairs), "Triples u_d_off");

    CHECK_CUDA(cudaMemcpyAsync(st.d_full_metric.get(), args.full_metric->pointer()[0],
                               static_cast<size_t>(st.naux) * st.naux * sizeof(double), cudaMemcpyHostToDevice, stream_handle));
    CHECK_CUDA(cudaMemcpyAsync(st.d_S_pao.get(), args.S_pao->pointer()[0],
                               static_cast<size_t>(st.nbf) * st.nbf * sizeof(double), cudaMemcpyHostToDevice, stream_handle));
    CHECK_CUDA(cudaMemcpyAsync(st.d_F_pao.get(), args.F_pao->pointer()[0],
                               static_cast<size_t>(st.nbf) * st.nbf * sizeof(double), cudaMemcpyHostToDevice, stream_handle));
    if (st.tot_x_pno > 0) CHECK_CUDA(cudaMemcpyAsync(st.d_X_pno.get(), h_X_pno.data(), st.tot_x_pno * sizeof(double), cudaMemcpyHostToDevice, stream_handle));
    if (st.tot_d_pair > 0) CHECK_CUDA(cudaMemcpyAsync(st.d_D_pair.get(), h_D_pair.data(), st.tot_d_pair * sizeof(double), cudaMemcpyHostToDevice, stream_handle));
    if (st.tot_t2 > 0) CHECK_CUDA(cudaMemcpyAsync(st.d_T2.get(), h_T2.data(), st.tot_t2 * sizeof(double), cudaMemcpyHostToDevice, stream_handle));
    if (st.tot_t1 > 0) CHECK_CUDA(cudaMemcpyAsync(st.d_T1.get(), h_T1.data(), st.tot_t1 * sizeof(double), cudaMemcpyHostToDevice, stream_handle));
    if (st.n_upairs > 0) {
        CHECK_CUDA(cudaMemcpyAsync(st.d_u_npno.get(), st.u_npno.data(), st.n_upairs * sizeof(int), cudaMemcpyHostToDevice, stream_handle));
        CHECK_CUDA(cudaMemcpyAsync(st.d_u_d_off.get(), st.u_d_off.data(), st.n_upairs * sizeof(size_t), cudaMemcpyHostToDevice, stream_handle));
    }
    CHECK_CUDA(cudaStreamSynchronize(stream_handle));

    st.static_held_bytes = core_bytes;
    size_t rem_budget = budget - core_bytes;

    // Precompute G_pno[u] = X_pno[u]^T * S_pao[paos_u, :] ([npno_u, nbf], row-major) when within budget.
    const size_t g_bytes = st.tot_g_pno * sizeof(double);
    if (st.tot_g_pno > 0 && g_bytes <= rem_budget / 3 && (rem_budget - g_bytes >= std::min<size_t>(48ULL << 20, rem_budget / 2))) {
        st.g_pno_on_gpu = true;
        st.d_G_pno.ensure(st.tot_g_pno, "Triples G_pno");
        st.d_u_g_off.ensure(st.n_upairs, "Triples u_g_off");
        CHECK_CUDA(cudaMemcpyAsync(st.d_u_g_off.get(), st.u_g_off.data(), st.n_upairs * sizeof(size_t), cudaMemcpyHostToDevice, stream_handle));

        size_t max_npao_u = 0;
        for (int u = 0; u < st.n_upairs; ++u) max_npao_u = std::max(max_npao_u, st.u_paos[u].size());
        TriplesGpuBuf<int> d_paos_tmp(std::max<size_t>(1, max_npao_u), "Triples G paos tmp");
        TriplesGpuBuf<double> d_S_rows(std::max<size_t>(1, max_npao_u * st.nbf), "Triples G S_rows");
        const double one = 1.0, zero = 0.0;
        for (int u = 0; u < st.n_upairs; ++u) {
            const int np = st.u_npno[u];
            const int npa = static_cast<int>(st.u_paos[u].size());
            if (np == 0 || npa == 0) continue;
            CHECK_CUDA(cudaMemcpyAsync(d_paos_tmp.get(), st.u_paos[u].data(), npa * sizeof(int), cudaMemcpyHostToDevice, stream_handle));
            triples_gather_s_rows_kernel<<<static_cast<unsigned int>(npa), 128, 0, stream_handle>>>(
                npa, st.nbf, d_paos_tmp.get(), st.d_S_pao.get(), d_S_rows.get());
            CHECK_CUDA(cudaGetLastError());
            // Row-major G[np, nbf] = X[npa, np]^T * S_rows[npa, nbf]
            // Col-major G^T[nbf, np] = S_rows^T[nbf, npa] * X^T[np, npa]^T
            CHECK_CUBLAS(cublasDgemm(
                cublas_handle, CUBLAS_OP_N, CUBLAS_OP_T,
                st.nbf, np, npa, &one,
                d_S_rows.get(), st.nbf,
                st.d_X_pno.get() + st.u_x_off[u], np,
                &zero, st.d_G_pno.get() + st.u_g_off[u], st.nbf));
        }
        CHECK_CUDA(cudaStreamSynchronize(stream_handle));
        st.static_held_bytes += g_bytes;
        rem_budget -= g_bytes;
    }

    // Upload sparse DF arrays decoupling qij+qia (df_oq_on_gpu) from qab (df_ab_on_gpu).
    const bool has_qab = (!args.qab.empty() && static_cast<int>(args.qab.size()) == st.naux);
    size_t qij_elems = 0, qia_elems = 0, qab_elems = 0, uv_map_elems = 0;
    std::vector<size_t> h_qij_off(st.naux, 0), h_qia_off(st.naux, 0), h_qab_off(st.naux, 0);
    for (int q = 0; q < st.naux; ++q) {
        h_qij_off[q] = qij_elems;
        h_qia_off[q] = qia_elems;
        h_qab_off[q] = qab_elems;
        qij_elems += static_cast<size_t>(args.qij[q]->nrow()) * static_cast<size_t>(args.qij[q]->ncol());
        qia_elems += static_cast<size_t>(args.qia[q]->nrow()) * static_cast<size_t>(args.qia[q]->ncol());
        if (has_qab && args.qab[q]) {
            qab_elems += static_cast<size_t>(args.qab[q]->nrow());
        }
    }
    std::vector<int> h_atom_nlmo(st.natom, 0), h_atom_npao(st.natom, 0);
    std::vector<size_t> h_atom_uv_off(st.natom, 0);
    for (int a = 0; a < st.natom; ++a) {
        h_atom_nlmo[a] = static_cast<int>(args.riatom_to_lmos_ext[a].size());
        h_atom_npao[a] = static_cast<int>(args.riatom_to_paos_ext[a].size());
        h_atom_uv_off[a] = uv_map_elems;
        if (has_qab) {
            uv_map_elems += static_cast<size_t>(h_atom_npao[a]) * static_cast<size_t>(h_atom_npao[a]);
        }
    }
    st.atom_npao = h_atom_npao;

    const size_t df_oq_bytes =
        (qij_elems + qia_elems) * sizeof(double) +
        (static_cast<size_t>(st.natom) * st.naocc + static_cast<size_t>(st.natom) * st.nbf +
         2 * static_cast<size_t>(st.natom) + static_cast<size_t>(st.naux)) *
            sizeof(int) +
        (2 * static_cast<size_t>(st.naux)) * sizeof(size_t);
    const size_t df_ab_bytes =
        has_qab
            ? (qab_elems * sizeof(double) + uv_map_elems * sizeof(int) +
               (static_cast<size_t>(st.naux) + static_cast<size_t>(st.natom)) * sizeof(size_t))
            : 0;

    // Keep qij+qia GPU-resident whenever remaining budget covers TNO + (T0) working scratch,
    // and additionally keep stored qab GPU-resident if both fit together.
    // If W+V+T later does not fit alongside DF during Pass 3, Pass 3 releases DF before staging W+V+T.
    const size_t min_triples_work =
        std::max<size_t>(std::min<size_t>(64ULL << 20, rem_budget / 2),
                         std::min<size_t>(4ULL << 30, rem_budget / 4));
    if (df_oq_bytes + min_triples_work <= rem_budget) {
        st.df_oq_on_gpu = true;
        st.df_ab_on_gpu = has_qab && (df_oq_bytes + df_ab_bytes + min_triples_work <= rem_budget);
        const size_t df_bytes = df_oq_bytes + (st.df_ab_on_gpu ? df_ab_bytes : 0);

        std::vector<int> h_atom_lmo_dense(static_cast<size_t>(st.natom) * st.naocc, -1);
        std::vector<int> h_atom_pao_dense(static_cast<size_t>(st.natom) * st.nbf, -1);
        std::unique_ptr<int[]> h_atom_uv_map((st.df_ab_on_gpu && uv_map_elems > 0) ? new int[uv_map_elems] : nullptr);
#pragma omp parallel for schedule(dynamic, 1)
        for (int a = 0; a < st.natom; ++a) {
            std::memcpy(h_atom_lmo_dense.data() + static_cast<size_t>(a) * st.naocc,
                        args.riatom_to_lmos_ext_dense[a].data(), static_cast<size_t>(st.naocc) * sizeof(int));
            std::memcpy(h_atom_pao_dense.data() + static_cast<size_t>(a) * st.nbf,
                        args.riatom_to_paos_ext_dense[a].data(), static_cast<size_t>(st.nbf) * sizeof(int));
            if (st.df_ab_on_gpu && h_atom_uv_map) {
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

        st.d_q_to_center.ensure(st.naux, "Triples q_to_center");
        st.d_atom_nlmo.ensure(st.natom, "Triples atom_nlmo");
        st.d_atom_npao.ensure(st.natom, "Triples atom_npao");
        st.d_atom_lmo_dense.ensure(h_atom_lmo_dense.size(), "Triples atom_lmo_dense");
        st.d_atom_pao_dense.ensure(h_atom_pao_dense.size(), "Triples atom_pao_dense");
        st.d_qij_off.ensure(st.naux, "Triples qij_off");
        st.d_qia_off.ensure(st.naux, "Triples qia_off");
        st.d_qij_data.ensure(std::max<size_t>(1, qij_elems), "Triples qij_data");
        st.d_qia_data.ensure(std::max<size_t>(1, qia_elems), "Triples qia_data");

        CHECK_CUDA(cudaMemcpyAsync(st.d_q_to_center.get(), st.q_to_center.data(), st.naux * sizeof(int), cudaMemcpyHostToDevice, stream_handle));
        CHECK_CUDA(cudaMemcpyAsync(st.d_atom_nlmo.get(), h_atom_nlmo.data(), st.natom * sizeof(int), cudaMemcpyHostToDevice, stream_handle));
        CHECK_CUDA(cudaMemcpyAsync(st.d_atom_npao.get(), h_atom_npao.data(), st.natom * sizeof(int), cudaMemcpyHostToDevice, stream_handle));
        CHECK_CUDA(cudaMemcpyAsync(st.d_atom_lmo_dense.get(), h_atom_lmo_dense.data(), h_atom_lmo_dense.size() * sizeof(int), cudaMemcpyHostToDevice, stream_handle));
        CHECK_CUDA(cudaMemcpyAsync(st.d_atom_pao_dense.get(), h_atom_pao_dense.data(), h_atom_pao_dense.size() * sizeof(int), cudaMemcpyHostToDevice, stream_handle));
        CHECK_CUDA(cudaMemcpyAsync(st.d_qij_off.get(), h_qij_off.data(), st.naux * sizeof(size_t), cudaMemcpyHostToDevice, stream_handle));
        CHECK_CUDA(cudaMemcpyAsync(st.d_qia_off.get(), h_qia_off.data(), st.naux * sizeof(size_t), cudaMemcpyHostToDevice, stream_handle));

        if (st.df_ab_on_gpu) {
            st.d_atom_uv_off.ensure(st.natom, "Triples atom_uv_off");
            st.d_atom_uv_map.ensure(std::max<size_t>(1, uv_map_elems), "Triples atom_uv_map");
            st.d_qab_off.ensure(st.naux, "Triples qab_off");
            st.d_qab_data.ensure(std::max<size_t>(1, qab_elems), "Triples qab_data");
            CHECK_CUDA(cudaMemcpyAsync(st.d_atom_uv_off.get(), h_atom_uv_off.data(), st.natom * sizeof(size_t), cudaMemcpyHostToDevice, stream_handle));
            if (uv_map_elems > 0) CHECK_CUDA(cudaMemcpyAsync(st.d_atom_uv_map.get(), h_atom_uv_map.get(), uv_map_elems * sizeof(int), cudaMemcpyHostToDevice, stream_handle));
            CHECK_CUDA(cudaMemcpyAsync(st.d_qab_off.get(), h_qab_off.data(), st.naux * sizeof(size_t), cudaMemcpyHostToDevice, stream_handle));
        }

        // Double-buffered pinned streaming upload of sparse DF tensors (avoids GB serial zero-init + pageable H2D).
        constexpr size_t DF_STAGE_ELEMS = 4ULL << 20;  // 32 MiB per staging slot
        TriplesPinnedBuf<double> h_stage[2];
        TriplesCudaEvent ev_stage[2];
        bool ev_armed[2] = {false, false};
        int slot = 0;
        auto stream_upload_df = [&](const std::vector<SharedMatrix>& mats, const std::vector<size_t>& offs,
                                    size_t total_el, double* d_dst, bool is_1d) {
            if (total_el == 0) return;
            int q0 = 0;
            while (q0 < st.naux) {
                int q1 = q0;
                size_t chunk_el = 0;
                while (q1 < st.naux) {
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
                h_stage[slot].ensure(chunk_el, "Triples DF stage");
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
        stream_upload_df(args.qij, h_qij_off, qij_elems, st.d_qij_data.get(), false);
        stream_upload_df(args.qia, h_qia_off, qia_elems, st.d_qia_data.get(), false);
        if (st.df_ab_on_gpu) {
            stream_upload_df(args.qab, h_qab_off, qab_elems, st.d_qab_data.get(), true);
        }
        CHECK_CUDA(cudaStreamSynchronize(stream_handle));
        st.static_held_bytes += df_bytes;
    }

    const double dt = std::chrono::duration<double>(clock::now() - t0).count();
    const char* df_str = st.df_ab_on_gpu ? "GPU-resident"
                       : (st.df_oq_on_gpu ? (has_qab ? "oq=GPU/ab=host" : "oq=GPU/ab=direct")
                                          : (has_qab ? "host-streamed" : "oq=host/ab=direct"));
    outfile->Printf(
        "    cuEST Triples GPU state initialized in %.3fs (held=%.1f MiB, G_pno=%s, DF=%s)\n",
        dt, static_cast<double>(st.static_held_bytes) / (1024.0 * 1024.0),
        st.g_pno_on_gpu ? "GPU-resident" : "on-the-fly",
        df_str);
    return state;
}

// ---- GPU Batched TNO Transform ----

void DlpnoGpuTriplesState::tno_transform_gpu(DlpnoGpuTnoArgs& args) {
    using clock = std::chrono::steady_clock;
    auto t_all0 = clock::now();

    auto& st = *impl_;
    st.clear_iter_state();
    st.clear_cur_tno();
    const int n_triplets = static_cast<int>(args.ijk_to_i_j_k.size());
    args.X_tno.assign(n_triplets, nullptr);
    args.e_tno.assign(n_triplets, nullptr);
    args.n_tno.assign(n_triplets, 0);
    if (n_triplets == 0) {
        st.clear_tno_cache();
        return;
    }

    cuest_common::ensure_cuest_initialized();
    TriplesCublasGuard cublas_guard;
    TriplesSyevParamsGuard syev_params;
    const char* force_syev_env = std::getenv("PSI4_DLPNO_FORCE_SYEV_FALLBACK");
    const bool force_syev_fb = (force_syev_env != nullptr && force_syev_env[0] == '1');

    // Phase 6B/6D: Step-3 fast path reusing Step-2 uncanonicalized TNO subspace (X_raw_pao, occ_tno, F_raw_tno)
    // and keeping X_tno / e_tno zero-copy on GPU when within budget.
    if (st.tno_cache_valid) {
        bool cache_match =
            (st.tno_cache_s_cut == args.s_cut) &&
            (static_cast<int>(st.tno_cache_n_kept.size()) == n_triplets) &&
            (st.tno_cache_ijk == args.ijk_to_i_j_k) &&
            (st.tno_cache_paos == args.lmotriplet_to_paos);

        std::vector<int> new_n_tno;
        if (cache_match) {
            new_n_tno.assign(n_triplets, 0);
            for (int ijk = 0; ijk < n_triplets; ++ijk) {
                const auto& occ = st.tno_cache_occ[ijk];
                const int na = static_cast<int>(occ.size());
                if (na <= 0) {
                    new_n_tno[ijk] = 0;
                    continue;
                }
                const double thresh = args.tno_scale[ijk] * args.t_cut_tno;
                int kept = 0;
                for (int a = 0; a < na; ++a) {
                    if (std::fabs(occ[a]) >= thresh || a < args.min_tnos) {
                        ++kept;
                    }
                }
                if (kept < 1) kept = 1;
                if (kept > na) kept = na;
                if (kept > st.tno_cache_n_kept[ijk]) {
                    cache_match = false;
                    break;
                }
                new_n_tno[ijk] = kept;
            }
        }

        if (cache_match) {
            const size_t work_budget = triples_compute_gpu_budget(
                args.options, st.static_held_bytes + st.tno_cache_bytes() + args.extra_held_bytes);

            size_t exact_tot_x = 0, exact_tot_e = 0;
            std::vector<int> active_triplets;
            active_triplets.reserve(n_triplets);
            for (int ijk = 0; ijk < n_triplets; ++ijk) {
                const int n3 = new_n_tno[ijk];
                if (n3 <= 0) {
                    args.n_tno[ijk] = 0;
                } else {
                    active_triplets.push_back(ijk);
                    exact_tot_x += args.lmotriplet_to_paos[ijk].size() * static_cast<size_t>(n3);
                    exact_tot_e += static_cast<size_t>(n3);
                }
            }
            const size_t exact_cur_bytes = (exact_tot_x + exact_tot_e) * sizeof(double);
            const size_t cur_tno_budget = (work_budget * 2) / 5;
            const bool keep_cur_tno_on_gpu = (exact_cur_bytes > 0) && (exact_cur_bytes <= cur_tno_budget);

            double* d_all_cur_x = nullptr;
            double* d_all_cur_e = nullptr;
            if (keep_cur_tno_on_gpu) {
                st.cur_tno_pool.set_min_slab_bytes(std::max<size_t>(1ULL << 20, exact_cur_bytes));
                d_all_cur_x = st.cur_tno_pool.alloc(exact_tot_x, cur_tno_budget, "TNO cache cur X");
                d_all_cur_e = st.cur_tno_pool.alloc(exact_tot_e, cur_tno_budget, "TNO cache cur e");
                st.cur_tno_n_triplets = n_triplets;
                st.cur_tno_npao.assign(n_triplets, 0);
                st.cur_tno_ntno.assign(n_triplets, 0);
                st.cur_tno_x_ptrs.assign(n_triplets, nullptr);
                st.cur_tno_e_ptrs.assign(n_triplets, nullptr);
                for (int ijk = 0; ijk < n_triplets; ++ijk) {
                    st.cur_tno_npao[ijk] = static_cast<int>(args.lmotriplet_to_paos[ijk].size());
                    st.cur_tno_ntno[ijk] = new_n_tno[ijk];
                }
                st.cur_tno_on_gpu = true;
            } else {
                for (int ijk = 0; ijk < n_triplets; ++ijk) {
                    if (new_n_tno[ijk] <= 0) {
                        args.X_tno[ijk] = std::make_shared<Matrix>(static_cast<int>(args.lmotriplet_to_paos[ijk].size()), 0);
                        args.e_tno[ijk] = std::make_shared<Vector>(0);
                    }
                }
            }

            const size_t rem_for_chunks = (work_budget > st.cur_tno_bytes() + (16ULL << 20))
                                              ? (work_budget - st.cur_tno_bytes())
                                              : (16ULL << 20);
            const size_t chunk_mem_target = std::max<size_t>(32ULL << 20, (rem_for_chunks * 3) / 5);

            std::sort(active_triplets.begin(), active_triplets.end(), [&](int a, int b) {
                if (new_n_tno[a] != new_n_tno[b]) return new_n_tno[a] < new_n_tno[b];
                return args.lmotriplet_to_paos[a].size() < args.lmotriplet_to_paos[b].size();
            });

            // Hoisted chunk buffers for Step-3 cached canonicalization
            TriplesGpuBuf<const double*> d_f_src_ptrs;
            TriplesGpuBuf<int> d_n_kept, d_n3, d_syev_info;
            TriplesGpuBuf<size_t> d_e_off;
            TriplesGpuBuf<double> d_F_tno, d_tno_canon, d_W_q, d_e_tno_out, d_X_rowmaj;
            TriplesGpuBuf<char> d_syev_work;
            std::vector<char> h_syev_work;
            TriplesGroupedGemmRunner grp_x;

            std::vector<const double*> h_f_src_ptrs;
            std::vector<int> h_n_kept, h_n3, h_syev_info;
            std::vector<size_t> h_out_off, h_e_off;
            std::vector<TriplesGrpGemmOp> h_x_ops;
            std::vector<double> h_X_rowmaj, h_e_tno;

            size_t cur_x_pos = 0, cur_e_pos = 0;
            size_t n_chunks = 0;
            int cached_syev_fallbacks = 0;
            const int n_act = static_cast<int>(active_triplets.size());
            int pos = 0;
            while (pos < n_act) {
                const int ijk0 = active_triplets[pos];
                const int Qt_first = triples_quantize_q(std::max(1, new_n_tno[ijk0]));
                int Qt = Qt_first;
                size_t sum_out_el = args.lmotriplet_to_paos[ijk0].size() * static_cast<size_t>(new_n_tno[ijk0]);
                int end_pos = pos + 1;
                while (end_pos < n_act) {
                    const int B_try = end_pos - pos + 1;
                    const int ijk_t = active_triplets[end_pos];
                    const int Qt_try = triples_quantize_q(std::max(1, new_n_tno[ijk_t]));
                    const size_t add_out = args.lmotriplet_to_paos[ijk_t].size() * static_cast<size_t>(new_n_tno[ijk_t]);
                    if (B_try > 512) break;
                    if (B_try > 16 && Qt_try > (Qt_first * 9) / 8) break;
                    const size_t est_bytes =
                        (static_cast<size_t>(B_try) * 6 * static_cast<size_t>(Qt_try) * Qt_try +
                         (keep_cur_tno_on_gpu ? 0 : (sum_out_el + add_out))) *
                            sizeof(double) +
                        (16ULL << 20);
                    if (est_bytes > chunk_mem_target) break;
                    Qt = Qt_try;
                    sum_out_el += add_out;
                    ++end_pos;
                }
                const int B = end_pos - pos;
                const size_t qt2 = static_cast<size_t>(Qt) * Qt;
                ++n_chunks;

                h_f_src_ptrs.resize(B);
                h_n_kept.resize(B);
                h_n3.resize(B);
                h_out_off.resize(B);
                h_e_off.resize(B);
                size_t tot_out_el = 0, tot_e_el = 0;
                for (int b = 0; b < B; ++b) {
                    const int ijk = active_triplets[pos + b];
                    h_f_src_ptrs[b] = st.tno_cache_f_ptrs[ijk];
                    h_n_kept[b] = st.tno_cache_n_kept[ijk];
                    h_n3[b] = new_n_tno[ijk];
                    h_out_off[b] = tot_out_el;
                    h_e_off[b] = tot_e_el;
                    tot_out_el += args.lmotriplet_to_paos[ijk].size() * static_cast<size_t>(new_n_tno[ijk]);
                    tot_e_el += static_cast<size_t>(new_n_tno[ijk]);
                }

                d_f_src_ptrs.ensure(B, "TNO cache f_src_ptrs");
                d_n_kept.ensure(B, "TNO cache n_kept");
                d_n3.ensure(B, "TNO cache n3");
                d_syev_info.ensure(B, "TNO cache syev_info");
                d_F_tno.ensure(static_cast<size_t>(B) * qt2, "TNO cache F_tno");
                d_tno_canon.ensure(static_cast<size_t>(B) * qt2, "TNO cache tno_canon");
                d_W_q.ensure(static_cast<size_t>(B) * Qt, "TNO cache W_q");
                d_e_tno_out.ensure(static_cast<size_t>(B) * Qt, "TNO cache e_tno");

                CHECK_CUDA(cudaMemcpyAsync(d_f_src_ptrs.get(), h_f_src_ptrs.data(), B * sizeof(const double*), cudaMemcpyHostToDevice, stream_handle));
                CHECK_CUDA(cudaMemcpyAsync(d_n_kept.get(), h_n_kept.data(), B * sizeof(int), cudaMemcpyHostToDevice, stream_handle));
                CHECK_CUDA(cudaMemcpyAsync(d_n3.get(), h_n3.data(), B * sizeof(int), cudaMemcpyHostToDevice, stream_handle));

                triples_pack_f_sub_from_cache_kernel<<<static_cast<unsigned int>(B), 256, 0, stream_handle>>>(
                    B, Qt, d_f_src_ptrs.get(), d_n_kept.get(), d_n3.get(), d_F_tno.get());
                CHECK_CUDA(cudaGetLastError());

                triples_pad_sym_diag_kernel<<<static_cast<unsigned int>(B), 256, 0, stream_handle>>>(
                    B, Qt, 1.0, 10.0, d_n3.get(), d_F_tno.get());
                CHECK_CUDA(cudaGetLastError());

                size_t q_syev_d = 0, q_syev_h = 0;
                CHECK_CUSOLVER(cusolverDnXsyevBatched_bufferSize(
                    cusolver_handle, syev_params.get(), CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_UPPER,
                    static_cast<int64_t>(Qt), CUDA_R_64F, d_F_tno.get(), static_cast<int64_t>(Qt),
                    CUDA_R_64F, d_W_q.get(), CUDA_R_64F, &q_syev_d, &q_syev_h, static_cast<int64_t>(B)));

                d_syev_work.ensure(std::max<size_t>(1, q_syev_d), "TNO cache syev_work");
                if (h_syev_work.size() < q_syev_h) h_syev_work.resize(q_syev_h, 0);

                CHECK_CUDA(cudaMemsetAsync(d_W_q.get(), 0, static_cast<size_t>(B) * Qt * sizeof(double), stream_handle));
                if (q_syev_d > 0) CHECK_CUDA(cudaMemsetAsync(d_syev_work.get(), 0, q_syev_d, stream_handle));
                CHECK_CUDA(cudaMemsetAsync(d_syev_info.get(), 0, B * sizeof(int), stream_handle));

                CHECK_CUSOLVER(cusolverDnXsyevBatched(
                    cusolver_handle, syev_params.get(), CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_UPPER,
                    static_cast<int64_t>(Qt), CUDA_R_64F, d_F_tno.get(), static_cast<int64_t>(Qt),
                    CUDA_R_64F, d_W_q.get(), CUDA_R_64F,
                    d_syev_work.get(), q_syev_d, h_syev_work.empty() ? nullptr : h_syev_work.data(), q_syev_h,
                    d_syev_info.get(), static_cast<int64_t>(B)));

                h_syev_info.resize(B);
                CHECK_CUDA(cudaMemcpyAsync(h_syev_info.data(), d_syev_info.get(), B * sizeof(int), cudaMemcpyDeviceToHost, stream_handle));
                CHECK_CUDA(cudaStreamSynchronize(stream_handle));
                {
                    std::vector<int> syev_bad_b;
                    for (int b = 0; b < B; ++b) {
                        if (h_syev_info[b] != 0 || force_syev_fb) {
                            syev_bad_b.push_back(b);
                        }
                    }
                    if (!syev_bad_b.empty()) {
                        std::vector<double> h_U_buf(qt2), h_W_buf(Qt);
                        for (int b : syev_bad_b) {
                            const int nk = h_n_kept[b];
                            const int n3 = h_n3[b];
                            SharedMatrix F_mat;
                            if (n3 > 0 && nk > 0 && h_f_src_ptrs[b] != nullptr) {
                                std::vector<double> h_src(static_cast<size_t>(nk) * static_cast<size_t>(nk));
                                CHECK_CUDA(cudaMemcpy(h_src.data(), h_f_src_ptrs[b],
                                                      h_src.size() * sizeof(double), cudaMemcpyDeviceToHost));
                                F_mat = std::make_shared<Matrix>("tno_cache_fb_F", n3, n3);
                                double** fp = F_mat->pointer();
                                for (int c = 0; c < n3; ++c) {
                                    const size_t col_off = static_cast<size_t>(c) * static_cast<size_t>(nk);
                                    for (int r = 0; r < n3; ++r) {
                                        fp[r][c] = h_src[r + col_off];
                                    }
                                }
                            } else {
                                F_mat = std::make_shared<Matrix>("tno_cache_fb_F_empty", 0, 0);
                            }
                            triples_host_syev_padded_colmaj(*F_mat, Qt, false, 10.0, h_U_buf.data(), h_W_buf.data());
                            CHECK_CUDA(cudaMemcpyAsync(d_F_tno.get() + static_cast<size_t>(b) * qt2,
                                                       h_U_buf.data(), qt2 * sizeof(double),
                                                       cudaMemcpyHostToDevice, stream_handle));
                            CHECK_CUDA(cudaMemcpyAsync(d_W_q.get() + static_cast<size_t>(b) * Qt,
                                                       h_W_buf.data(), static_cast<size_t>(Qt) * sizeof(double),
                                                       cudaMemcpyHostToDevice, stream_handle));
                            ++cached_syev_fallbacks;
                        }
                        CHECK_CUDA(cudaStreamSynchronize(stream_handle));
                    }
                }

                triples_finalize_eigvecs_kernel<<<static_cast<unsigned int>(B), 256, 0, stream_handle>>>(
                    B, Qt, true, d_n3.get(), d_F_tno.get(), d_W_q.get(), d_tno_canon.get(), d_e_tno_out.get());
                CHECK_CUDA(cudaGetLastError());

                double* x_dst_base = nullptr;
                if (keep_cur_tno_on_gpu) {
                    x_dst_base = d_all_cur_x + cur_x_pos;
                } else {
                    d_X_rowmaj.ensure(std::max<size_t>(1, tot_out_el), "TNO cache X_rowmaj");
                    x_dst_base = d_X_rowmaj.get();
                }

                // Row-major X_tno[npao, n3] = X_raw_pao[npao, :n3] * U_3[:n3, :n3]
                // Col-major: X_tno^T[n3, npao] = U_3^T[n3, n3] * X_raw_pao^T[n3, npao]
                h_x_ops.clear();
                h_x_ops.reserve(B);
                for (int b = 0; b < B; ++b) {
                    const int ijk = active_triplets[pos + b];
                    const int npa = static_cast<int>(args.lmotriplet_to_paos[ijk].size());
                    const int n3 = h_n3[b];
                    const int nk = h_n_kept[b];
                    if (npa <= 0 || n3 <= 0 || st.tno_cache_x_ptrs[ijk] == nullptr) continue;
                    h_x_ops.push_back({
                        CUBLAS_OP_T, CUBLAS_OP_N,
                        n3, npa, n3,
                        Qt, nk, n3,
                        1.0, 0.0,
                        d_tno_canon.get() + static_cast<size_t>(b) * qt2,
                        st.tno_cache_x_ptrs[ijk],
                        x_dst_base + h_out_off[b],
                    });
                }
                grp_x.run(h_x_ops, stream_handle);

                if (keep_cur_tno_on_gpu) {
                    d_e_off.ensure(B, "TNO cache e_off");
                    CHECK_CUDA(cudaMemcpyAsync(d_e_off.get(), h_e_off.data(), B * sizeof(size_t), cudaMemcpyHostToDevice, stream_handle));
                    double* e_dst_base = d_all_cur_e + cur_e_pos;
                    triples_pack_e_tno_kernel<<<static_cast<unsigned int>(B), 256, 0, stream_handle>>>(
                        B, Qt, d_e_off.get(), d_n3.get(), d_e_tno_out.get(), e_dst_base);
                    CHECK_CUDA(cudaGetLastError());
                    for (int b = 0; b < B; ++b) {
                        const int ijk = active_triplets[pos + b];
                        const int npa = static_cast<int>(args.lmotriplet_to_paos[ijk].size());
                        const int n3 = h_n3[b];
                        st.cur_tno_x_ptrs[ijk] = (npa > 0 && n3 > 0) ? (x_dst_base + h_out_off[b]) : nullptr;
                        st.cur_tno_e_ptrs[ijk] = (n3 > 0) ? (e_dst_base + h_e_off[b]) : nullptr;
                        args.n_tno[ijk] = n3;
                    }
                    cur_x_pos += tot_out_el;
                    cur_e_pos += tot_e_el;
                } else {
                    h_X_rowmaj.resize(tot_out_el);
                    h_e_tno.resize(static_cast<size_t>(B) * Qt);
                    if (tot_out_el > 0) {
                        CHECK_CUDA(cudaMemcpyAsync(h_X_rowmaj.data(), d_X_rowmaj.get(), tot_out_el * sizeof(double), cudaMemcpyDeviceToHost, stream_handle));
                    }
                    CHECK_CUDA(cudaMemcpyAsync(h_e_tno.data(), d_e_tno_out.get(), static_cast<size_t>(B) * Qt * sizeof(double), cudaMemcpyDeviceToHost, stream_handle));
                    CHECK_CUDA(cudaStreamSynchronize(stream_handle));

#pragma omp parallel for schedule(static)
                    for (int b = 0; b < B; ++b) {
                        const int ijk = active_triplets[pos + b];
                        const int npa = static_cast<int>(args.lmotriplet_to_paos[ijk].size());
                        const int n3 = h_n3[b];
                        auto Xm = std::make_shared<Matrix>(npa, n3);
                        auto ev = std::make_shared<Vector>(n3);
                        if (npa > 0 && n3 > 0) {
                            std::memcpy(Xm->pointer()[0], h_X_rowmaj.data() + h_out_off[b],
                                        static_cast<size_t>(npa) * n3 * sizeof(double));
                        }
                        if (n3 > 0) {
                            std::memcpy(ev->pointer(), h_e_tno.data() + static_cast<size_t>(b) * Qt,
                                        static_cast<size_t>(n3) * sizeof(double));
                        }
                        args.X_tno[ijk] = std::move(Xm);
                        args.e_tno[ijk] = std::move(ev);
                        args.n_tno[ijk] = n3;
                    }
                }

                pos = end_pos;
            }
            if (keep_cur_tno_on_gpu) {
                CHECK_CUDA(cudaStreamSynchronize(stream_handle));
            }

            // Immediately release TNO cache so 0 bytes remain during Step-3 (T0) / iterative (T).
            st.clear_tno_cache();
            const double dt = std::chrono::duration<double>(clock::now() - t_all0).count();
            outfile->Printf("    cuEST GPU TNO transform (cached): %d triplets in %zu chunks (%.3fs, syev_fallbacks=%d%s)\n",
                            n_triplets, n_chunks, dt, cached_syev_fallbacks,
                            keep_cur_tno_on_gpu ? ", X_tno=GPU-resident" : "");
            return;
        }
        // Cache did not match this call -> invalidate before running full uncached transform.
        st.clear_tno_cache();
    }

    const size_t work_budget = triples_compute_gpu_budget(
        args.options, st.static_held_bytes + st.tno_cache_bytes() + args.extra_held_bytes);

    // Populate Step-2 -> Step-3 TNO cache when running Step 2 of full iterative (T).
    double min_tno_scale = 1.0e300;
    for (double sc : args.tno_scale) min_tno_scale = std::min(min_tno_scale, sc);
    const bool want_cache =
        !args.options.get_bool("T0_APPROXIMATION") &&
        (args.t_cut_tno <= args.options.get_double("T_CUT_TNO") * (1.0 + 1.0e-12)) &&
        (min_tno_scale <= 1.0 + 1.0e-12);

    size_t est_sum_pao = 0;
    for (int t = 0; t < n_triplets; ++t) est_sum_pao += args.lmotriplet_to_paos[t].size();
    const size_t est_x_bytes = est_sum_pao * 64ULL * sizeof(double);
    const size_t slab_bytes = std::min<size_t>(256ULL << 20, std::max<size_t>(4ULL << 20, est_x_bytes / 4));

    const size_t tno_cache_budget = want_cache ? (work_budget / 3) : 0;
    bool cache_active = want_cache && (tno_cache_budget >= (16ULL << 20));
    if (cache_active) {
        st.tno_cache_pool.set_min_slab_bytes(slab_bytes);
        st.tno_cache_n_kept.assign(n_triplets, 0);
        st.tno_cache_occ.assign(n_triplets, {});
        st.tno_cache_x_ptrs.assign(n_triplets, nullptr);
        st.tno_cache_f_ptrs.assign(n_triplets, nullptr);
    }

    const size_t cur_tno_budget = cache_active ? (work_budget / 4) : (work_budget / 3);
    bool keep_cur_tno_on_gpu = (cur_tno_budget >= (8ULL << 20));
    if (keep_cur_tno_on_gpu) {
        st.cur_tno_pool.set_min_slab_bytes(slab_bytes);
        st.cur_tno_n_triplets = n_triplets;
        st.cur_tno_npao.assign(n_triplets, 0);
        st.cur_tno_ntno.assign(n_triplets, 0);
        st.cur_tno_x_ptrs.assign(n_triplets, nullptr);
        st.cur_tno_e_ptrs.assign(n_triplets, nullptr);
        for (int t = 0; t < n_triplets; ++t) st.cur_tno_npao[t] = static_cast<int>(args.lmotriplet_to_paos[t].size());
    }

    auto fallback_cur_tno_to_host = [&]() {
        if (!keep_cur_tno_on_gpu) return;
        CHECK_CUDA(cudaStreamSynchronize(stream_handle));
        for (int t = 0; t < n_triplets; ++t) {
            const int npa = st.cur_tno_npao[t];
            const int nt = st.cur_tno_ntno[t];
            if (args.X_tno[t] == nullptr && (nt > 0 || st.cur_tno_x_ptrs[t] != nullptr)) {
                auto Xm = std::make_shared<Matrix>(npa, nt);
                auto ev = std::make_shared<Vector>(nt);
                if (npa > 0 && nt > 0 && st.cur_tno_x_ptrs[t] != nullptr) {
                    CHECK_CUDA(cudaMemcpy(Xm->pointer()[0], st.cur_tno_x_ptrs[t],
                                          static_cast<size_t>(npa) * nt * sizeof(double), cudaMemcpyDeviceToHost));
                }
                if (nt > 0 && st.cur_tno_e_ptrs[t] != nullptr) {
                    CHECK_CUDA(cudaMemcpy(ev->pointer(), st.cur_tno_e_ptrs[t],
                                          static_cast<size_t>(nt) * sizeof(double), cudaMemcpyDeviceToHost));
                }
                args.X_tno[t] = std::move(Xm);
                args.e_tno[t] = std::move(ev);
            }
        }
        st.clear_cur_tno();
        keep_cur_tno_on_gpu = false;
    };

    const size_t chunk_mem_target =
        std::max<size_t>(32ULL << 20, cache_active ? (work_budget / 3) : (work_budget / 2));

    std::vector<int> sorted_triplets(n_triplets);
    for (int t = 0; t < n_triplets; ++t) sorted_triplets[t] = t;
    std::sort(sorted_triplets.begin(), sorted_triplets.end(), [&](int a, int b) {
        return args.lmotriplet_to_paos[a].size() < args.lmotriplet_to_paos[b].size();
    });

    auto chunk_fits = [&](int B, int P, int Qp) -> bool {
        const size_t pp = static_cast<size_t>(P) * P;
        const size_t qp_p = static_cast<size_t>(Qp) * P;
        const size_t qp2 = static_cast<size_t>(Qp) * Qp;
        const size_t est =
            (static_cast<size_t>(B) * (12 * pp + 9 * qp_p + 3 * qp2) * sizeof(double)) + (16ULL << 20);
        return est <= chunk_mem_target;
    };

    const double one = 1.0, zero = 0.0, one_third = 1.0 / 3.0;
    const char* force_orth_env = std::getenv("PSI4_DLPNO_FORCE_ORTH_FALLBACK");
    const int force_orth_mode =
        (force_orth_env != nullptr && force_orth_env[0] == '1')
            ? 1
            : ((force_orth_env != nullptr && force_orth_env[0] == '2') ? 2 : 0);
    const double frob2_thresh = std::min(1.0e9, 10.0 / std::max(args.s_cut, 1.0e-12));
    size_t n_chunks = 0;
    int orth_fallbacks = 0;
    int orth_checked = 0;
    int syev_fallbacks = 0;

    // Hoisted reusable chunk GPU buffers (eliminating per-chunk cudaMalloc/cudaFree stalls)
    TriplesGpuBuf<TnoChunkMeta> d_meta;
    TriplesGpuBuf<int> d_pao_idx, d_order, d_piv, d_kept_pao, d_n_can, d_n_mo, d_orth_bad, d_orth_bad_count, d_orth_fail, d_n_tno, d_syev_info;
    TriplesGpuBuf<int> d_sub_b, d_sub_nt;
    TriplesGpuBuf<double> d_S_norm, d_L_full, d_inv_sqrt, d_od, d_diag;
    TriplesGpuBuf<double> d_L_sub, d_F_work, d_X_can, d_W_c, d_e_pao;
    TriplesGpuBuf<double*> d_L_ptrs, d_F_ptrs;
    TriplesGpuBuf<char> d_syev_work;
    TriplesGpuBuf<double> d_M_slot, d_S_slot, d_W_slot, d_D_slot;
    TriplesGpuBuf<const double*> d_pA, d_pB;
    TriplesGpuBuf<double*> d_pC;
    TriplesGpuBuf<double> d_X_raw, d_FX_raw, d_F_tno, d_tno_canon, d_W_q, d_e_tno_out, d_X_rowmaj;
    TriplesGpuBuf<size_t> d_out_off, d_f_off, d_e_off;
    std::vector<char> h_syev_work;

    // Reusable fallback scratch when !g_pno_on_gpu
    TriplesGpuBuf<int> d_fb_paos_u;
    TriplesGpuBuf<double> d_fb_s_sub, d_fb_m_tmp;

    // Reusable host chunk vectors
    std::vector<TnoChunkMeta> h_meta;
    std::vector<int> h_pao_idx, h_n_can, h_n_mo, h_orth_bad, h_syev_info, h_n_tno;
    std::vector<int> h_sub_order, h_sub_b, h_sub_nt;
    std::vector<double*> h_L_ptrs, h_F_ptrs, h_Xcan_ptrs, h_pC;
    std::vector<const double*> h_pA, h_pB;
    std::vector<size_t> h_out_off, h_f_off, h_e_off;
    std::vector<double> h_W_c, h_X_rowmaj, h_e_tno;

    int pos = 0;
    while (pos < n_triplets) {
        const int p_first = static_cast<int>(args.lmotriplet_to_paos[sorted_triplets[pos]].size());
        const int P_first = triples_quantize_dim(std::max(1, p_first));
        int P = P_first;
        auto triplet_max_npno = [&](int ijk) {
            int i, j, k;
            std::tie(i, j, k) = args.ijk_to_i_j_k[ijk];
            const int ij = st.i_j_to_ij[i][j], jk = st.i_j_to_ij[j][k], ik = st.i_j_to_ij[i][k];
            return std::max({st.pair_npno[ij], st.pair_npno[jk], st.pair_npno[ik], 1});
        };
        int Qp = triples_quantize_q(triplet_max_npno(sorted_triplets[pos]));

        int end_pos = pos + 1;
        while (end_pos < n_triplets) {
            const int B_try = end_pos - pos + 1;
            const int P_try = triples_quantize_dim(std::max(1, static_cast<int>(args.lmotriplet_to_paos[sorted_triplets[end_pos]].size())));
            const int Qp_try = std::max(Qp, triples_quantize_q(triplet_max_npno(sorted_triplets[end_pos])));
            if (B_try > 256) break;
            if (B_try > 8 && P_try > (P_first * 9) / 8) break;
            if (!chunk_fits(B_try, P_try, Qp_try)) break;
            P = P_try;
            Qp = Qp_try;
            ++end_pos;
        }
        const int B = end_pos - pos;
        ++n_chunks;

        h_meta.resize(B);
        h_pao_idx.clear();
        h_pao_idx.reserve(static_cast<size_t>(B) * P);
        for (int b = 0; b < B; ++b) {
            const int ijk = sorted_triplets[pos + b];
            int i, j, k;
            std::tie(i, j, k) = args.ijk_to_i_j_k[ijk];
            const auto& paos = args.lmotriplet_to_paos[ijk];
            h_meta[b] = {
                static_cast<int>(h_pao_idx.size()),
                static_cast<int>(paos.size()),
                st.pair_to_upair[st.i_j_to_ij[i][j]],
                st.pair_to_upair[st.i_j_to_ij[j][k]],
                st.pair_to_upair[st.i_j_to_ij[i][k]],
                args.tno_scale[ijk] * args.t_cut_tno,
            };
            h_pao_idx.insert(h_pao_idx.end(), paos.begin(), paos.end());
        }

        const size_t bp = static_cast<size_t>(B) * P;
        const size_t bpp = bp * P;
        d_meta.ensure(B, "TNO meta");
        d_pao_idx.ensure(std::max<size_t>(1, h_pao_idx.size()), "TNO pao_idx");
        d_S_norm.ensure(bpp, "TNO S_norm");
        d_L_full.ensure(bpp, "TNO L_full");
        d_inv_sqrt.ensure(bp, "TNO inv_sqrt");
        d_od.ensure(bp, "TNO od");
        d_diag.ensure(bp, "TNO diag");
        d_order.ensure(bp, "TNO order");
        d_piv.ensure(bp, "TNO piv");
        d_kept_pao.ensure(bp, "TNO kept_pao");
        d_n_can.ensure(B, "TNO n_can");

        CHECK_CUDA(cudaMemcpyAsync(d_meta.get(), h_meta.data(), B * sizeof(TnoChunkMeta), cudaMemcpyHostToDevice, stream_handle));
        if (!h_pao_idx.empty()) {
            CHECK_CUDA(cudaMemcpyAsync(d_pao_idx.get(), h_pao_idx.data(), h_pao_idx.size() * sizeof(int), cudaMemcpyHostToDevice, stream_handle));
        }
        CHECK_CUDA(cudaMemsetAsync(d_L_full.get(), 0, bpp * sizeof(double), stream_handle));

        // 1. Batched PartialCholesky PAO orthogonalization
        triples_partial_cholesky_kernel<<<static_cast<unsigned int>(B), 256, 0, stream_handle>>>(
            B, P, st.nbf, args.s_cut, d_meta.get(), d_pao_idx.get(), st.d_S_pao.get(),
            d_S_norm.get(), d_L_full.get(), d_inv_sqrt.get(), d_od.get(), d_diag.get(),
            d_order.get(), d_piv.get(), d_kept_pao.get(), d_n_can.get());
        CHECK_CUDA(cudaGetLastError());

        h_n_can.resize(B);
        CHECK_CUDA(cudaMemcpyAsync(h_n_can.data(), d_n_can.get(), B * sizeof(int), cudaMemcpyDeviceToHost, stream_handle));
        CHECK_CUDA(cudaStreamSynchronize(stream_handle));

        int max_n_can = 0;
        for (int b = 0; b < B; ++b) max_n_can = std::max(max_n_can, h_n_can[b]);
        if (max_n_can == 0) {
            for (int b = 0; b < B; ++b) {
                const int ijk = sorted_triplets[pos + b];
                args.n_tno[ijk] = 0;
                if (!keep_cur_tno_on_gpu) {
                    args.X_tno[ijk] = std::make_shared<Matrix>(h_meta[b].npao_u, 0);
                    args.e_tno[ijk] = std::make_shared<Vector>(0);
                } else {
                    st.cur_tno_ntno[ijk] = 0;
                    st.cur_tno_x_ptrs[ijk] = nullptr;
                    st.cur_tno_e_ptrs[ijk] = nullptr;
                }
                if (cache_active) {
                    st.tno_cache_n_kept[ijk] = 0;
                    st.tno_cache_occ[ijk].clear();
                    st.tno_cache_x_ptrs[ijk] = nullptr;
                    st.tno_cache_f_ptrs[ijk] = nullptr;
                }
            }
            pos = end_pos;
            continue;
        }
        const int C = triples_quantize_dim(max_n_can);
        const size_t cc = static_cast<size_t>(C) * C;

        // 2. Pack compact [C, C] L_sub and F_sub -> canonicalize F_orth -> form X_can = L_sub^{-T} * U_F
        d_L_sub.ensure(static_cast<size_t>(B) * cc, "TNO L_sub");
        d_F_work.ensure(static_cast<size_t>(B) * cc, "TNO F_work");
        triples_pack_lf_kernel<<<static_cast<unsigned int>(B), 256, 0, stream_handle>>>(
            B, P, C, st.nbf, d_meta.get(), d_pao_idx.get(), d_n_can.get(), d_kept_pao.get(),
            d_inv_sqrt.get(), d_L_full.get(), st.d_F_pao.get(), d_L_sub.get(), d_F_work.get());
        CHECK_CUDA(cudaGetLastError());

        h_L_ptrs.resize(B);
        h_F_ptrs.resize(B);
        for (int b = 0; b < B; ++b) {
            h_L_ptrs[b] = d_L_sub.get() + static_cast<size_t>(b) * cc;
            h_F_ptrs[b] = d_F_work.get() + static_cast<size_t>(b) * cc;
        }
        d_L_ptrs.ensure(B, "TNO L_ptrs");
        d_F_ptrs.ensure(B, "TNO F_ptrs");
        CHECK_CUDA(cudaMemcpyAsync(d_L_ptrs.get(), h_L_ptrs.data(), B * sizeof(double*), cudaMemcpyHostToDevice, stream_handle));
        CHECK_CUDA(cudaMemcpyAsync(d_F_ptrs.get(), h_F_ptrs.data(), B * sizeof(double*), cudaMemcpyHostToDevice, stream_handle));

        CHECK_CUBLAS(cublasDtrsmBatched(cublas_handle, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT,
                                        C, C, &one, d_L_ptrs.get(), C, d_F_ptrs.get(), C, B));
        CHECK_CUBLAS(cublasDtrsmBatched(cublas_handle, CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_T, CUBLAS_DIAG_NON_UNIT,
                                        C, C, &one, d_L_ptrs.get(), C, d_F_ptrs.get(), C, B));
        triples_pad_sym_diag_kernel<<<static_cast<unsigned int>(B), 256, 0, stream_handle>>>(
            B, C, 1.0, 10.0, d_n_can.get(), d_F_work.get());
        CHECK_CUDA(cudaGetLastError());

        d_X_can.ensure(static_cast<size_t>(B) * cc, "TNO X_can");
        d_W_c.ensure(static_cast<size_t>(B) * C, "TNO W_c");
        d_e_pao.ensure(static_cast<size_t>(B) * C, "TNO e_pao");
        d_syev_info.ensure(B, "TNO syev_info");

        size_t c_syev_d = 0, c_syev_h = 0;
        CHECK_CUSOLVER(cusolverDnXsyevBatched_bufferSize(
            cusolver_handle, syev_params.get(), CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_UPPER,
            static_cast<int64_t>(C), CUDA_R_64F, d_F_work.get(), static_cast<int64_t>(C),
            CUDA_R_64F, d_W_c.get(), CUDA_R_64F, &c_syev_d, &c_syev_h, static_cast<int64_t>(B)));

        d_syev_work.ensure(std::max<size_t>(1, c_syev_d), "TNO syev_work");
        if (h_syev_work.size() < c_syev_h) h_syev_work.resize(c_syev_h, 0);

        CHECK_CUDA(cudaMemsetAsync(d_W_c.get(), 0, static_cast<size_t>(B) * C * sizeof(double), stream_handle));
        if (c_syev_d > 0) CHECK_CUDA(cudaMemsetAsync(d_syev_work.get(), 0, c_syev_d, stream_handle));
        CHECK_CUDA(cudaMemsetAsync(d_syev_info.get(), 0, B * sizeof(int), stream_handle));

        CHECK_CUSOLVER(cusolverDnXsyevBatched(
            cusolver_handle, syev_params.get(), CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_UPPER,
            static_cast<int64_t>(C), CUDA_R_64F, d_F_work.get(), static_cast<int64_t>(C),
            CUDA_R_64F, d_W_c.get(), CUDA_R_64F,
            d_syev_work.get(), c_syev_d, h_syev_work.empty() ? nullptr : h_syev_work.data(), c_syev_h,
            d_syev_info.get(), static_cast<int64_t>(B)));

        h_syev_info.resize(B);

        triples_finalize_eigvecs_kernel<<<static_cast<unsigned int>(B), 256, 0, stream_handle>>>(
            B, C, true, d_n_can.get(), d_F_work.get(), d_W_c.get(), d_X_can.get(), d_e_pao.get());
        CHECK_CUDA(cudaGetLastError());

        // X_can = L_sub^{-T} * U_F, then verify conditioning / finiteness (zero overhead on healthy domains).
        h_Xcan_ptrs.resize(B);
        for (int b = 0; b < B; ++b) h_Xcan_ptrs[b] = d_X_can.get() + static_cast<size_t>(b) * cc;
        CHECK_CUDA(cudaMemcpyAsync(d_F_ptrs.get(), h_Xcan_ptrs.data(), B * sizeof(double*), cudaMemcpyHostToDevice, stream_handle));
        CHECK_CUBLAS(cublasDtrsmBatched(cublas_handle, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_T, CUBLAS_DIAG_NON_UNIT,
                                        C, C, &one, d_L_ptrs.get(), C, d_F_ptrs.get(), C, B));

        d_n_mo.ensure(B, "TNO n_mo");
        d_orth_bad.ensure(B, "TNO orth bad");
        d_orth_bad_count.ensure(1, "TNO orth bad count");
        CHECK_CUDA(cudaMemcpyAsync(d_n_mo.get(), d_n_can.get(), B * sizeof(int), cudaMemcpyDeviceToDevice, stream_handle));
        CHECK_CUDA(cudaMemsetAsync(d_orth_bad_count.get(), 0, sizeof(int), stream_handle));
        triples_check_xcan_cond_kernel<<<static_cast<unsigned int>(B), 256, 0, stream_handle>>>(
            B, C, frob2_thresh, force_orth_mode, d_n_can.get(), d_syev_info.get(), d_X_can.get(),
            d_orth_bad.get(), d_orth_bad_count.get());
        CHECK_CUDA(cudaGetLastError());

        int h_orth_bad_count = 0;
        CHECK_CUDA(cudaMemcpyAsync(&h_orth_bad_count, d_orth_bad_count.get(), sizeof(int), cudaMemcpyDeviceToHost, stream_handle));
        CHECK_CUDA(cudaStreamSynchronize(stream_handle));

        h_n_mo = h_n_can;
        if (h_orth_bad_count > 0) {
            h_orth_bad.assign(B, 0);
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
            // reusing dead d_L_sub and d_F_work with zero extra matrix allocations.
            if (!cand_b.empty()) {
                const int K = static_cast<int>(cand_b.size());
                orth_checked += K;
                CHECK_CUDA(cudaMemcpyAsync(d_orth_bad.get(), cand_b.data(), K * sizeof(int),
                                           cudaMemcpyHostToDevice, stream_handle));
                triples_pack_s_sub_cand_kernel<<<static_cast<unsigned int>(K), 256, 0, stream_handle>>>(
                    K, P, C, st.nbf, d_orth_bad.get(), d_meta.get(), d_pao_idx.get(), d_n_can.get(),
                    d_kept_pao.get(), d_inv_sqrt.get(), st.d_S_pao.get(), d_L_sub.get());
                CHECK_CUDA(cudaGetLastError());

                h_L_ptrs.resize(K);
                h_Xcan_ptrs.resize(K);
                h_pC.resize(K);
                for (int m = 0; m < K; ++m) {
                    h_L_ptrs[m] = d_L_sub.get() + static_cast<size_t>(m) * cc;
                    h_Xcan_ptrs[m] = d_X_can.get() + static_cast<size_t>(cand_b[m]) * cc;
                    h_pC[m] = d_F_work.get() + static_cast<size_t>(m) * cc;
                }
                d_pC.ensure(K, "TNO orth SX ptrs");
                d_orth_fail.ensure(K, "TNO orth fail");
                CHECK_CUDA(cudaMemcpyAsync(d_L_ptrs.get(), h_L_ptrs.data(), K * sizeof(double*),
                                           cudaMemcpyHostToDevice, stream_handle));
                CHECK_CUDA(cudaMemcpyAsync(d_F_ptrs.get(), h_Xcan_ptrs.data(), K * sizeof(double*),
                                           cudaMemcpyHostToDevice, stream_handle));
                CHECK_CUDA(cudaMemcpyAsync(d_pC.get(), h_pC.data(), K * sizeof(double*),
                                           cudaMemcpyHostToDevice, stream_handle));

                CHECK_CUBLAS(cublasDgemmBatched(
                    cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N, C, C, C, &one,
                    static_cast<const double* const*>(d_L_ptrs.get()), C,
                    static_cast<const double* const*>(d_F_ptrs.get()), C,
                    &zero, d_pC.get(), C, K));
                CHECK_CUBLAS(cublasDgemmBatched(
                    cublas_handle, CUBLAS_OP_T, CUBLAS_OP_N, C, C, C, &one,
                    static_cast<const double* const*>(d_F_ptrs.get()), C,
                    static_cast<const double* const*>(d_pC.get()), C,
                    &zero, d_L_ptrs.get(), C, K));

                triples_check_orth_err_kernel<<<static_cast<unsigned int>(K), 256, 0, stream_handle>>>(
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

                std::vector<double> h_X_fix_all(static_cast<size_t>(M) * cc, 0.0);
                std::vector<double> h_e_fix_all(static_cast<size_t>(M) * C, 0.0);
                std::vector<int> h_n_mo_fix(M, 0);
                std::exception_ptr first_exc = nullptr;

#pragma omp parallel for schedule(dynamic, 1) if (M > 1)
                for (int m = 0; m < M; ++m) {
                    try {
                        const int b = true_bad_b[m];
                        const int ijk = sorted_triplets[pos + b];
                        h_n_mo_fix[m] = triples_host_orthocanonicalize_submatrix(
                            st.S_pao_host, st.F_pao_host, args.lmotriplet_to_paos[ijk],
                            h_kept_all.data() + static_cast<size_t>(m) * P,
                            h_inv_all.data() + static_cast<size_t>(m) * P,
                            h_n_can[b], C, args.s_cut,
                            h_X_fix_all.data() + static_cast<size_t>(m) * cc,
                            h_e_fix_all.data() + static_cast<size_t>(m) * C);
                    } catch (...) {
#pragma omp critical
                        {
                            if (!first_exc) first_exc = std::current_exception();
                        }
                    }
                }
                if (first_exc) std::rethrow_exception(first_exc);

                for (int m = 0; m < M; ++m) {
                    const int b = true_bad_b[m];
                    h_n_mo[b] = h_n_mo_fix[m];
                    CHECK_CUDA(cudaMemcpyAsync(
                        d_X_can.get() + static_cast<size_t>(b) * cc,
                        h_X_fix_all.data() + static_cast<size_t>(m) * cc,
                        cc * sizeof(double), cudaMemcpyHostToDevice, stream_handle));
                    CHECK_CUDA(cudaMemcpyAsync(
                        d_e_pao.get() + static_cast<size_t>(b) * C,
                        h_e_fix_all.data() + static_cast<size_t>(m) * C,
                        static_cast<size_t>(C) * sizeof(double), cudaMemcpyHostToDevice, stream_handle));
                }
                orth_fallbacks += M;
                CHECK_CUDA(cudaMemcpyAsync(d_n_mo.get(), h_n_mo.data(), B * sizeof(int), cudaMemcpyHostToDevice, stream_handle));
                CHECK_CUDA(cudaStreamSynchronize(stream_handle));
            }
        }

        // 3. Build D_ijk = (1/3) * sum_{p in {ij,jk,ik}} S_p^T * D_pair[p] * S_p (reuse d_F_work for D_ijk!)
        {
            const size_t n_slots = static_cast<size_t>(3) * B;
            const size_t qpc = static_cast<size_t>(Qp) * C;
            const size_t qpq = static_cast<size_t>(Qp) * Qp;
            d_M_slot.ensure(n_slots * qpc, "TNO M_slot");
            d_S_slot.ensure(n_slots * qpc, "TNO S_slot");
            d_W_slot.ensure(n_slots * qpc, "TNO W_slot");
            d_D_slot.ensure(n_slots * qpq, "TNO D_slot");

            if (st.g_pno_on_gpu) {
                triples_pack_pair_proj_from_g_kernel<<<static_cast<unsigned int>(n_slots), 256, 0, stream_handle>>>(
                    B, P, C, Qp, st.nbf, d_meta.get(), d_pao_idx.get(), d_n_can.get(), d_kept_pao.get(),
                    d_inv_sqrt.get(), st.d_u_npno.get(), st.d_u_g_off.get(), st.d_u_d_off.get(),
                    st.d_G_pno.get(), st.d_D_pair.get(), d_M_slot.get(), d_D_slot.get());
                CHECK_CUDA(cudaGetLastError());
            } else {
                triples_pack_d_slot_kernel<<<static_cast<unsigned int>(n_slots), 256, 0, stream_handle>>>(
                    B, Qp, d_meta.get(), st.d_u_npno.get(), st.d_u_d_off.get(), st.d_D_pair.get(), d_D_slot.get());
                CHECK_CUDA(cudaGetLastError());
                for (int slot = 0; slot < static_cast<int>(n_slots); ++slot) {
                    const int b = slot / 3;
                    const int m_idx = slot - 3 * b;
                    const int u = (m_idx == 0) ? h_meta[b].u_ij : ((m_idx == 1) ? h_meta[b].u_jk : h_meta[b].u_ik);
                    const int npno_u = st.u_npno[u];
                    const int npao_u = static_cast<int>(st.u_paos[u].size());
                    const int rank = h_n_can[b];
                    double* dst = d_M_slot.get() + static_cast<size_t>(slot) * qpc;
                    if (npno_u == 0 || npao_u == 0 || rank == 0) {
                        CHECK_CUDA(cudaMemsetAsync(dst, 0, qpc * sizeof(double), stream_handle));
                        continue;
                    }
                    d_fb_paos_u.ensure(npao_u, "TNO fb paos_u");
                    d_fb_s_sub.ensure(static_cast<size_t>(npao_u) * rank, "TNO fb s_sub");
                    d_fb_m_tmp.ensure(static_cast<size_t>(npno_u) * rank, "TNO fb m_tmp");
                    CHECK_CUDA(cudaMemcpyAsync(d_fb_paos_u.get(), st.u_paos[u].data(), npao_u * sizeof(int), cudaMemcpyHostToDevice, stream_handle));
                    triples_gather_s_sub_scaled_kernel<<<static_cast<unsigned int>(npao_u), 128, 0, stream_handle>>>(
                        npao_u, rank, st.nbf, d_fb_paos_u.get(), d_pao_idx.get() + h_meta[b].pao_off,
                        d_kept_pao.get() + static_cast<size_t>(b) * P, d_inv_sqrt.get() + static_cast<size_t>(b) * P,
                        st.d_S_pao.get(), d_fb_s_sub.get());
                    CHECK_CUDA(cudaGetLastError());
                    CHECK_CUBLAS(cublasDgemm(
                        cublas_handle, CUBLAS_OP_N, CUBLAS_OP_T,
                        rank, npno_u, npao_u, &one,
                        d_fb_s_sub.get(), rank,
                        st.d_X_pno.get() + st.u_x_off[u], npno_u,
                        &zero, d_fb_m_tmp.get(), rank));
                    const unsigned int nb = static_cast<unsigned int>((qpc + 255) / 256);
                    triples_copy_rowmaj_to_padded_colmaj_kernel<<<nb, 256, 0, stream_handle>>>(
                        npno_u, rank, Qp, C, d_fb_m_tmp.get(), dst);
                    CHECK_CUDA(cudaGetLastError());
                }
            }

            h_pA.resize(n_slots);
            h_pB.resize(n_slots);
            h_pC.resize(n_slots);
            for (size_t s = 0; s < n_slots; ++s) {
                h_pA[s] = d_M_slot.get() + s * qpc;
                h_pB[s] = d_X_can.get() + (s / 3) * cc;
                h_pC[s] = d_S_slot.get() + s * qpc;
            }
            d_pA.ensure(n_slots, "TNO pA");
            d_pB.ensure(n_slots, "TNO pB");
            d_pC.ensure(n_slots, "TNO pC");
            CHECK_CUDA(cudaMemcpyAsync(d_pA.get(), h_pA.data(), n_slots * sizeof(double*), cudaMemcpyHostToDevice, stream_handle));
            CHECK_CUDA(cudaMemcpyAsync(d_pB.get(), h_pB.data(), n_slots * sizeof(double*), cudaMemcpyHostToDevice, stream_handle));
            CHECK_CUDA(cudaMemcpyAsync(d_pC.get(), h_pC.data(), n_slots * sizeof(double*), cudaMemcpyHostToDevice, stream_handle));

            CHECK_CUBLAS(cublasDgemmBatched(
                cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N,
                Qp, C, C, &one, d_pA.get(), Qp, d_pB.get(), C, &zero, d_pC.get(), Qp, static_cast<int>(n_slots)));

            CHECK_CUBLAS(cublasDgemmStridedBatched(
                cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N,
                Qp, C, Qp, &one,
                d_D_slot.get(), Qp, static_cast<long long>(qpq),
                d_S_slot.get(), Qp, static_cast<long long>(qpc),
                &zero, d_W_slot.get(), Qp, static_cast<long long>(qpc),
                static_cast<int>(n_slots)));

            for (int m_idx = 0; m_idx < 3; ++m_idx) {
                const double beta = (m_idx == 0) ? 0.0 : 1.0;
                CHECK_CUBLAS(cublasDgemmStridedBatched(
                    cublas_handle, CUBLAS_OP_T, CUBLAS_OP_N,
                    C, C, Qp, &one_third,
                    d_S_slot.get() + static_cast<size_t>(m_idx) * qpc, Qp, static_cast<long long>(3 * qpc),
                    d_W_slot.get() + static_cast<size_t>(m_idx) * qpc, Qp, static_cast<long long>(3 * qpc),
                    &beta, d_F_work.get(), C, static_cast<long long>(cc),
                    B));
            }
        }

        // 4. Diagonalize D_ijk (negative sentinel so top n_mo physical eigenvalues sit at [C-n_mo..C-1])
        triples_pad_sym_diag_kernel<<<static_cast<unsigned int>(B), 256, 0, stream_handle>>>(
            B, C, -1.0, 10.0, d_n_mo.get(), d_F_work.get());
        CHECK_CUDA(cudaGetLastError());

        CHECK_CUDA(cudaMemsetAsync(d_W_c.get(), 0, static_cast<size_t>(B) * C * sizeof(double), stream_handle));
        if (c_syev_d > 0) CHECK_CUDA(cudaMemsetAsync(d_syev_work.get(), 0, c_syev_d, stream_handle));
        CHECK_CUDA(cudaMemsetAsync(d_syev_info.get(), 0, B * sizeof(int), stream_handle));

        CHECK_CUSOLVER(cusolverDnXsyevBatched(
            cusolver_handle, syev_params.get(), CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_UPPER,
            static_cast<int64_t>(C), CUDA_R_64F, d_F_work.get(), static_cast<int64_t>(C),
            CUDA_R_64F, d_W_c.get(), CUDA_R_64F,
            d_syev_work.get(), c_syev_d, h_syev_work.empty() ? nullptr : h_syev_work.data(), c_syev_h,
            d_syev_info.get(), static_cast<int64_t>(B)));

        d_n_tno.ensure(B, "TNO n_tno");
        triples_count_tnos_kernel<<<static_cast<unsigned int>((B + 63) / 64), 64, 0, stream_handle>>>(
            B, C, args.min_tnos, d_meta.get(), d_n_mo.get(), d_W_c.get(), d_n_tno.get());
        CHECK_CUDA(cudaGetLastError());

        h_n_tno.resize(B);
        CHECK_CUDA(cudaMemcpyAsync(h_syev_info.data(), d_syev_info.get(), B * sizeof(int), cudaMemcpyDeviceToHost, stream_handle));
        CHECK_CUDA(cudaMemcpyAsync(h_n_tno.data(), d_n_tno.get(), B * sizeof(int), cudaMemcpyDeviceToHost, stream_handle));
        if (cache_active) {
            h_W_c.resize(static_cast<size_t>(B) * C);
            CHECK_CUDA(cudaMemcpyAsync(h_W_c.data(), d_W_c.get(), static_cast<size_t>(B) * C * sizeof(double), cudaMemcpyDeviceToHost, stream_handle));
        }
        CHECK_CUDA(cudaStreamSynchronize(stream_handle));
        {
            std::vector<int> syev_bad_b;
            for (int b = 0; b < B; ++b) {
                if (h_syev_info[b] != 0 || force_syev_fb) {
                    syev_bad_b.push_back(b);
                }
            }
            if (!syev_bad_b.empty()) {
                const size_t qpc = static_cast<size_t>(Qp) * static_cast<size_t>(C);
                std::vector<double> h_S_buf(qpc), h_Wslot_buf(qpc), h_U_buf(cc), h_W_buf(C);
                for (int b : syev_bad_b) {
                    const int na = h_n_mo[b];
                    auto D_mat = std::make_shared<Matrix>("tno_fb_D", na, na);
                    if (na > 0 && Qp > 0) {
                        auto S_mat = std::make_shared<Matrix>("tno_fb_S", Qp, na);
                        auto W_mat = std::make_shared<Matrix>("tno_fb_W", Qp, na);
                        double** sp = S_mat->pointer();
                        double** wp = W_mat->pointer();
                        for (int m_idx = 0; m_idx < 3; ++m_idx) {
                            const size_t slot_off = (static_cast<size_t>(3) * b + m_idx) * qpc;
                            CHECK_CUDA(cudaMemcpy(h_S_buf.data(), d_S_slot.get() + slot_off,
                                                  qpc * sizeof(double), cudaMemcpyDeviceToHost));
                            CHECK_CUDA(cudaMemcpy(h_Wslot_buf.data(), d_W_slot.get() + slot_off,
                                                  qpc * sizeof(double), cudaMemcpyDeviceToHost));
                            for (int c = 0; c < na; ++c) {
                                const size_t col_off = static_cast<size_t>(c) * static_cast<size_t>(Qp);
                                for (int r = 0; r < Qp; ++r) {
                                    sp[r][c] = h_S_buf[r + col_off];
                                    wp[r][c] = h_Wslot_buf[r + col_off];
                                }
                            }
                            auto term = linalg::doublet(S_mat, W_mat, true, false);
                            term->scale(one_third);
                            D_mat->add(term);
                        }
                    }
                    triples_host_syev_padded_colmaj(*D_mat, C, true, 10.0, h_U_buf.data(), h_W_buf.data());
                    CHECK_CUDA(cudaMemcpyAsync(d_F_work.get() + static_cast<size_t>(b) * cc,
                                               h_U_buf.data(), cc * sizeof(double),
                                               cudaMemcpyHostToDevice, stream_handle));
                    CHECK_CUDA(cudaMemcpyAsync(d_W_c.get() + static_cast<size_t>(b) * C,
                                               h_W_buf.data(), static_cast<size_t>(C) * sizeof(double),
                                               cudaMemcpyHostToDevice, stream_handle));
                    if (cache_active) {
                        std::memcpy(h_W_c.data() + static_cast<size_t>(b) * C,
                                    h_W_buf.data(), static_cast<size_t>(C) * sizeof(double));
                    }
                    ++syev_fallbacks;
                }
                triples_count_tnos_kernel<<<static_cast<unsigned int>((B + 63) / 64), 64, 0, stream_handle>>>(
                    B, C, args.min_tnos, d_meta.get(), d_n_mo.get(), d_W_c.get(), d_n_tno.get());
                CHECK_CUDA(cudaGetLastError());
                CHECK_CUDA(cudaMemcpyAsync(h_n_tno.data(), d_n_tno.get(), B * sizeof(int),
                                           cudaMemcpyDeviceToHost, stream_handle));
                CHECK_CUDA(cudaStreamSynchronize(stream_handle));
            }
        }

        // 5. Tight Qt-bucketed Step-5 canonicalization inside the B<=256 chunk (eliminating O(B*Qt^3) padding waste!).
        h_sub_order.clear();
        h_sub_order.reserve(B);
        for (int b = 0; b < B; ++b) {
            if (h_n_tno[b] <= 0) {
                const int ijk = sorted_triplets[pos + b];
                args.n_tno[ijk] = 0;
                if (!keep_cur_tno_on_gpu) {
                    args.X_tno[ijk] = std::make_shared<Matrix>(h_meta[b].npao_u, 0);
                    args.e_tno[ijk] = std::make_shared<Vector>(0);
                } else {
                    st.cur_tno_ntno[ijk] = 0;
                    st.cur_tno_x_ptrs[ijk] = nullptr;
                    st.cur_tno_e_ptrs[ijk] = nullptr;
                }
                if (cache_active) {
                    st.tno_cache_n_kept[ijk] = 0;
                    st.tno_cache_occ[ijk].clear();
                    st.tno_cache_x_ptrs[ijk] = nullptr;
                    st.tno_cache_f_ptrs[ijk] = nullptr;
                }
            } else {
                h_sub_order.push_back(b);
            }
        }
        std::sort(h_sub_order.begin(), h_sub_order.end(), [&](int a, int b) {
            return h_n_tno[a] < h_n_tno[b];
        });

        const int n_sub_all = static_cast<int>(h_sub_order.size());
        int sub_pos = 0;
        while (sub_pos < n_sub_all) {
            const int Qt_first = triples_quantize_q(std::max(1, h_n_tno[h_sub_order[sub_pos]]));
            int Qt = Qt_first;
            int sub_end = sub_pos + 1;
            while (sub_end < n_sub_all) {
                const int Qt_try = triples_quantize_q(std::max(1, h_n_tno[h_sub_order[sub_end]]));
                if ((sub_end - sub_pos + 1) > 8 && Qt_try > (Qt_first * 9) / 8) break;
                Qt = Qt_try;
                ++sub_end;
            }
            const int B_sub = sub_end - sub_pos;
            const size_t cqt = static_cast<size_t>(C) * Qt;
            const size_t qt2 = static_cast<size_t>(Qt) * Qt;

            h_sub_b.resize(B_sub);
            h_sub_nt.resize(B_sub);
            h_out_off.resize(B_sub);
            h_f_off.resize(B_sub);
            h_e_off.resize(B_sub);
            size_t tot_out_el = 0, tot_f_el = 0, tot_e_el = 0;
            for (int bs = 0; bs < B_sub; ++bs) {
                const int b = h_sub_order[sub_pos + bs];
                const int nt = h_n_tno[b];
                h_sub_b[bs] = b;
                h_sub_nt[bs] = nt;
                h_out_off[bs] = tot_out_el;
                h_f_off[bs] = tot_f_el;
                h_e_off[bs] = tot_e_el;
                tot_out_el += static_cast<size_t>(h_meta[b].npao_u) * static_cast<size_t>(nt);
                tot_f_el += static_cast<size_t>(nt) * static_cast<size_t>(nt);
                tot_e_el += static_cast<size_t>(nt);
            }

            d_sub_b.ensure(B_sub, "TNO sub_b");
            d_sub_nt.ensure(B_sub, "TNO sub_nt");
            d_out_off.ensure(B_sub, "TNO out_off");
            d_X_raw.ensure(static_cast<size_t>(B_sub) * cqt, "TNO X_raw");
            d_FX_raw.ensure(static_cast<size_t>(B_sub) * cqt, "TNO FX_raw");
            d_F_tno.ensure(static_cast<size_t>(B_sub) * qt2, "TNO F_tno");

            CHECK_CUDA(cudaMemcpyAsync(d_sub_b.get(), h_sub_b.data(), B_sub * sizeof(int), cudaMemcpyHostToDevice, stream_handle));
            CHECK_CUDA(cudaMemcpyAsync(d_sub_nt.get(), h_sub_nt.data(), B_sub * sizeof(int), cudaMemcpyHostToDevice, stream_handle));
            CHECK_CUDA(cudaMemcpyAsync(d_out_off.get(), h_out_off.data(), B_sub * sizeof(size_t), cudaMemcpyHostToDevice, stream_handle));

            triples_pack_tno_raw_indexed_kernel<<<static_cast<unsigned int>(B_sub), 256, 0, stream_handle>>>(
                B_sub, C, Qt, d_sub_b.get(), d_n_mo.get(), d_sub_nt.get(), d_e_pao.get(),
                d_F_work.get(), d_X_raw.get(), d_FX_raw.get());
            CHECK_CUDA(cudaGetLastError());

            CHECK_CUBLAS(cublasDgemmStridedBatched(
                cublas_handle, CUBLAS_OP_T, CUBLAS_OP_N,
                Qt, Qt, C, &one,
                d_X_raw.get(), C, static_cast<long long>(cqt),
                d_FX_raw.get(), C, static_cast<long long>(cqt),
                &zero, d_F_tno.get(), Qt, static_cast<long long>(qt2), B_sub));

            // Multiply X_can[b] * X_raw[bs] FIRST (zero extra GEMMs vs (X_can * (X_raw * tno_canon))!)
            h_pA.resize(B_sub);
            h_pB.resize(B_sub);
            h_pC.resize(B_sub);
            for (int bs = 0; bs < B_sub; ++bs) {
                h_pA[bs] = d_X_can.get() + static_cast<size_t>(h_sub_b[bs]) * cc;
                h_pB[bs] = d_X_raw.get() + static_cast<size_t>(bs) * cqt;
                h_pC[bs] = d_FX_raw.get() + static_cast<size_t>(bs) * cqt;
            }
            d_pA.ensure(B_sub, "TNO step5 pA");
            d_pB.ensure(B_sub, "TNO step5 pB");
            d_pC.ensure(B_sub, "TNO step5 pC");
            CHECK_CUDA(cudaMemcpyAsync(d_pA.get(), h_pA.data(), B_sub * sizeof(double*), cudaMemcpyHostToDevice, stream_handle));
            CHECK_CUDA(cudaMemcpyAsync(d_pB.get(), h_pB.data(), B_sub * sizeof(double*), cudaMemcpyHostToDevice, stream_handle));
            CHECK_CUDA(cudaMemcpyAsync(d_pC.get(), h_pC.data(), B_sub * sizeof(double*), cudaMemcpyHostToDevice, stream_handle));
            CHECK_CUBLAS(cublasDgemmBatched(
                cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N,
                C, Qt, C, &one, d_pA.get(), C, d_pB.get(), C, &zero, d_pC.get(), C, B_sub));

            if (cache_active) {
                double* cx_base = st.tno_cache_pool.alloc(tot_out_el, tno_cache_budget, "TNO cache X slab");
                double* cf_base = st.tno_cache_pool.alloc(tot_f_el, tno_cache_budget, "TNO cache F slab");
                if ((tot_out_el == 0 || cx_base != nullptr) && (tot_f_el == 0 || cf_base != nullptr)) {
                    d_f_off.ensure(B_sub, "TNO cache f_off");
                    CHECK_CUDA(cudaMemcpyAsync(d_f_off.get(), h_f_off.data(), B_sub * sizeof(size_t), cudaMemcpyHostToDevice, stream_handle));
                    if (tot_f_el > 0) {
                        triples_pack_f_cache_kernel<<<static_cast<unsigned int>(B_sub), 256, 0, stream_handle>>>(
                            B_sub, Qt, d_f_off.get(), d_sub_nt.get(), d_F_tno.get(), cf_base);
                        CHECK_CUDA(cudaGetLastError());
                    }
                    if (tot_out_el > 0) {
                        CHECK_CUDA(cudaMemsetAsync(cx_base, 0, tot_out_el * sizeof(double), stream_handle));
                        triples_scatter_x_tno_indexed_kernel<<<static_cast<unsigned int>(B_sub), 256, 0, stream_handle>>>(
                            B_sub, P, C, Qt, d_sub_b.get(), d_out_off.get(), d_n_can.get(), d_sub_nt.get(),
                            d_kept_pao.get(), d_inv_sqrt.get(), d_FX_raw.get(), cx_base);
                        CHECK_CUDA(cudaGetLastError());
                    }
                    for (int bs = 0; bs < B_sub; ++bs) {
                        const int b = h_sub_b[bs];
                        const int ijk = sorted_triplets[pos + b];
                        const int na = h_n_mo[b];
                        const int nt = h_sub_nt[bs];
                        st.tno_cache_n_kept[ijk] = nt;
                        st.tno_cache_x_ptrs[ijk] = (h_meta[b].npao_u > 0 && nt > 0) ? (cx_base + h_out_off[bs]) : nullptr;
                        st.tno_cache_f_ptrs[ijk] = (nt > 0) ? (cf_base + h_f_off[bs]) : nullptr;
                        auto& occ = st.tno_cache_occ[ijk];
                        occ.resize(na);
                        const size_t c_off = static_cast<size_t>(b) * static_cast<size_t>(C);
                        for (int a = 0; a < na; ++a) {
                            occ[a] = h_W_c[c_off + (C - 1 - a)];
                        }
                    }
                } else {
                    cache_active = false;
                    st.clear_tno_cache();
                }
            }

            triples_pad_sym_diag_kernel<<<static_cast<unsigned int>(B_sub), 256, 0, stream_handle>>>(
                B_sub, Qt, 1.0, 10.0, d_sub_nt.get(), d_F_tno.get());
            CHECK_CUDA(cudaGetLastError());

            d_tno_canon.ensure(static_cast<size_t>(B_sub) * qt2, "TNO tno_canon");
            d_W_q.ensure(static_cast<size_t>(B_sub) * Qt, "TNO W_q");
            d_e_tno_out.ensure(static_cast<size_t>(B_sub) * Qt, "TNO e_tno");

            size_t q_syev_d = 0, q_syev_h = 0;
            CHECK_CUSOLVER(cusolverDnXsyevBatched_bufferSize(
                cusolver_handle, syev_params.get(), CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_UPPER,
                static_cast<int64_t>(Qt), CUDA_R_64F, d_F_tno.get(), static_cast<int64_t>(Qt),
                CUDA_R_64F, d_W_q.get(), CUDA_R_64F, &q_syev_d, &q_syev_h, static_cast<int64_t>(B_sub)));

            d_syev_work.ensure(std::max<size_t>(1, q_syev_d), "TNO q_syev_work");
            if (h_syev_work.size() < q_syev_h) h_syev_work.resize(q_syev_h, 0);

            CHECK_CUDA(cudaMemsetAsync(d_W_q.get(), 0, static_cast<size_t>(B_sub) * Qt * sizeof(double), stream_handle));
            if (q_syev_d > 0) CHECK_CUDA(cudaMemsetAsync(d_syev_work.get(), 0, q_syev_d, stream_handle));
            CHECK_CUDA(cudaMemsetAsync(d_syev_info.get(), 0, B_sub * sizeof(int), stream_handle));

            CHECK_CUSOLVER(cusolverDnXsyevBatched(
                cusolver_handle, syev_params.get(), CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_UPPER,
                static_cast<int64_t>(Qt), CUDA_R_64F, d_F_tno.get(), static_cast<int64_t>(Qt),
                CUDA_R_64F, d_W_q.get(), CUDA_R_64F,
                d_syev_work.get(), q_syev_d, h_syev_work.empty() ? nullptr : h_syev_work.data(), q_syev_h,
                d_syev_info.get(), static_cast<int64_t>(B_sub)));

            CHECK_CUDA(cudaMemcpyAsync(h_syev_info.data(), d_syev_info.get(), B_sub * sizeof(int), cudaMemcpyDeviceToHost, stream_handle));
            CHECK_CUDA(cudaStreamSynchronize(stream_handle));
            {
                std::vector<int> syev_bad_bs;
                for (int bs = 0; bs < B_sub; ++bs) {
                    if (h_syev_info[bs] != 0 || force_syev_fb) {
                        syev_bad_bs.push_back(bs);
                    }
                }
                if (!syev_bad_bs.empty()) {
                    std::vector<double> h_X_buf(cqt), h_e_buf(C), h_U_buf(qt2), h_W_buf(Qt);
                    for (int bs : syev_bad_bs) {
                        const int b = h_sub_b[bs];
                        const int na = h_n_mo[b];
                        const int nt = h_sub_nt[bs];
                        SharedMatrix F_mat;
                        if (na > 0 && nt > 0) {
                            CHECK_CUDA(cudaMemcpy(h_X_buf.data(), d_X_raw.get() + static_cast<size_t>(bs) * cqt,
                                                  cqt * sizeof(double), cudaMemcpyDeviceToHost));
                            CHECK_CUDA(cudaMemcpy(h_e_buf.data(), d_e_pao.get() + static_cast<size_t>(b) * C,
                                                  static_cast<size_t>(C) * sizeof(double), cudaMemcpyDeviceToHost));
                            auto X_mat = std::make_shared<Matrix>("tno_fb_X", na, nt);
                            auto FX_mat = std::make_shared<Matrix>("tno_fb_FX", na, nt);
                            double** xp = X_mat->pointer();
                            double** fxp = FX_mat->pointer();
                            for (int c = 0; c < nt; ++c) {
                                const size_t col_off = static_cast<size_t>(c) * static_cast<size_t>(C);
                                for (int r = 0; r < na; ++r) {
                                    const double xv = h_X_buf[r + col_off];
                                    xp[r][c] = xv;
                                    fxp[r][c] = h_e_buf[r] * xv;
                                }
                            }
                            F_mat = linalg::doublet(X_mat, FX_mat, true, false);
                        } else {
                            F_mat = std::make_shared<Matrix>("tno_fb_F_empty", 0, 0);
                        }
                        triples_host_syev_padded_colmaj(*F_mat, Qt, false, 10.0, h_U_buf.data(), h_W_buf.data());
                        CHECK_CUDA(cudaMemcpyAsync(d_F_tno.get() + static_cast<size_t>(bs) * qt2,
                                                   h_U_buf.data(), qt2 * sizeof(double),
                                                   cudaMemcpyHostToDevice, stream_handle));
                        CHECK_CUDA(cudaMemcpyAsync(d_W_q.get() + static_cast<size_t>(bs) * Qt,
                                                   h_W_buf.data(), static_cast<size_t>(Qt) * sizeof(double),
                                                   cudaMemcpyHostToDevice, stream_handle));
                        ++syev_fallbacks;
                    }
                    CHECK_CUDA(cudaStreamSynchronize(stream_handle));
                }
            }

            triples_finalize_eigvecs_kernel<<<static_cast<unsigned int>(B_sub), 256, 0, stream_handle>>>(
                B_sub, Qt, true, d_sub_nt.get(), d_F_tno.get(), d_W_q.get(), d_tno_canon.get(), d_e_tno_out.get());
            CHECK_CUDA(cudaGetLastError());

            // d_X_raw = (X_can * X_raw) * tno_canon (col-major [C, Qt])
            CHECK_CUBLAS(cublasDgemmStridedBatched(
                cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N,
                C, Qt, Qt, &one,
                d_FX_raw.get(), C, static_cast<long long>(cqt),
                d_tno_canon.get(), Qt, static_cast<long long>(qt2),
                &zero, d_X_raw.get(), C, static_cast<long long>(cqt), B_sub));

            double* dst_x = nullptr;
            double* dst_e = nullptr;
            if (keep_cur_tno_on_gpu) {
                dst_x = st.cur_tno_pool.alloc(tot_out_el, cur_tno_budget, "TNO cur X slab");
                dst_e = st.cur_tno_pool.alloc(tot_e_el, cur_tno_budget, "TNO cur e slab");
                if ((tot_out_el > 0 && dst_x == nullptr) || (tot_e_el > 0 && dst_e == nullptr)) {
                    fallback_cur_tno_to_host();
                }
            }

            if (keep_cur_tno_on_gpu) {
                if (tot_out_el > 0) {
                    CHECK_CUDA(cudaMemsetAsync(dst_x, 0, tot_out_el * sizeof(double), stream_handle));
                    triples_scatter_x_tno_indexed_kernel<<<static_cast<unsigned int>(B_sub), 256, 0, stream_handle>>>(
                        B_sub, P, C, Qt, d_sub_b.get(), d_out_off.get(), d_n_can.get(), d_sub_nt.get(),
                        d_kept_pao.get(), d_inv_sqrt.get(), d_X_raw.get(), dst_x);
                    CHECK_CUDA(cudaGetLastError());
                }
                if (tot_e_el > 0) {
                    d_e_off.ensure(B_sub, "TNO cur e_off");
                    CHECK_CUDA(cudaMemcpyAsync(d_e_off.get(), h_e_off.data(), B_sub * sizeof(size_t), cudaMemcpyHostToDevice, stream_handle));
                    triples_pack_e_tno_kernel<<<static_cast<unsigned int>(B_sub), 256, 0, stream_handle>>>(
                        B_sub, Qt, d_e_off.get(), d_sub_nt.get(), d_e_tno_out.get(), dst_e);
                    CHECK_CUDA(cudaGetLastError());
                }
                for (int bs = 0; bs < B_sub; ++bs) {
                    const int b = h_sub_b[bs];
                    const int ijk = sorted_triplets[pos + b];
                    const int npa = h_meta[b].npao_u;
                    const int nt = h_sub_nt[bs];
                    st.cur_tno_ntno[ijk] = nt;
                    st.cur_tno_x_ptrs[ijk] = (npa > 0 && nt > 0) ? (dst_x + h_out_off[bs]) : nullptr;
                    st.cur_tno_e_ptrs[ijk] = (nt > 0) ? (dst_e + h_e_off[bs]) : nullptr;
                    args.n_tno[ijk] = nt;
                }
            } else {
                d_X_rowmaj.ensure(std::max<size_t>(1, tot_out_el), "TNO X_rowmaj");
                if (tot_out_el > 0) {
                    CHECK_CUDA(cudaMemsetAsync(d_X_rowmaj.get(), 0, tot_out_el * sizeof(double), stream_handle));
                    triples_scatter_x_tno_indexed_kernel<<<static_cast<unsigned int>(B_sub), 256, 0, stream_handle>>>(
                        B_sub, P, C, Qt, d_sub_b.get(), d_out_off.get(), d_n_can.get(), d_sub_nt.get(),
                        d_kept_pao.get(), d_inv_sqrt.get(), d_X_raw.get(), d_X_rowmaj.get());
                    CHECK_CUDA(cudaGetLastError());
                }

                h_X_rowmaj.resize(tot_out_el);
                h_e_tno.resize(static_cast<size_t>(B_sub) * Qt);
                if (tot_out_el > 0) {
                    CHECK_CUDA(cudaMemcpyAsync(h_X_rowmaj.data(), d_X_rowmaj.get(), tot_out_el * sizeof(double), cudaMemcpyDeviceToHost, stream_handle));
                }
                CHECK_CUDA(cudaMemcpyAsync(h_e_tno.data(), d_e_tno_out.get(), static_cast<size_t>(B_sub) * Qt * sizeof(double), cudaMemcpyDeviceToHost, stream_handle));
                CHECK_CUDA(cudaStreamSynchronize(stream_handle));

#pragma omp parallel for schedule(static)
                for (int bs = 0; bs < B_sub; ++bs) {
                    const int b = h_sub_b[bs];
                    const int ijk = sorted_triplets[pos + b];
                    const int npa = h_meta[b].npao_u;
                    const int nt = h_sub_nt[bs];
                    auto Xm = std::make_shared<Matrix>(npa, nt);
                    auto ev = std::make_shared<Vector>(nt);
                    if (npa > 0 && nt > 0) {
                        std::memcpy(Xm->pointer()[0], h_X_rowmaj.data() + h_out_off[bs],
                                    static_cast<size_t>(npa) * nt * sizeof(double));
                    }
                    if (nt > 0) {
                        std::memcpy(ev->pointer(), h_e_tno.data() + static_cast<size_t>(bs) * Qt,
                                    static_cast<size_t>(nt) * sizeof(double));
                    }
                    args.X_tno[ijk] = std::move(Xm);
                    args.e_tno[ijk] = std::move(ev);
                    args.n_tno[ijk] = nt;
                }
            }

            sub_pos = sub_end;
        }

        pos = end_pos;
    }

    if (keep_cur_tno_on_gpu) {
        CHECK_CUDA(cudaStreamSynchronize(stream_handle));
        st.cur_tno_on_gpu = true;
    }
    if (cache_active) {
        st.tno_cache_valid = true;
        st.tno_cache_s_cut = args.s_cut;
        st.tno_cache_ijk = args.ijk_to_i_j_k;
        st.tno_cache_paos = args.lmotriplet_to_paos;
    }

    const double dt = std::chrono::duration<double>(clock::now() - t_all0).count();
    outfile->Printf("    cuEST GPU TNO transform: %d triplets in %zu chunks (%.3fs, orth_fallbacks=%d, orth_checked=%d, syev_fallbacks=%d%s%s)\n",
                    n_triplets, n_chunks, dt, orth_fallbacks, orth_checked, syev_fallbacks,
                    cache_active ? ", cached for Step 3" : "",
                    keep_cur_tno_on_gpu ? ", X_tno=GPU-resident" : "");
}

// ---- GPU LCCSD(T0) ----

double DlpnoGpuTriplesState::compute_lccsd_t0_gpu(DlpnoGpuT0Args& args) {
    using clock = std::chrono::steady_clock;
    auto secs_since = [](clock::time_point t0) {
        return std::chrono::duration<double>(clock::now() - t0).count();
    };
    auto t_all0 = clock::now();

    auto& st = *impl_;
    st.clear_iter_state();
    const int n_triplets = static_cast<int>(args.ijk_to_i_j_k.size());
    args.e_ijk.assign(n_triplets, 0.0);
    args.fallback_triplets.clear();
    if (args.save_memory) {
        args.W_iajbkc.assign(n_triplets, nullptr);
        args.V_iajbkc.assign(n_triplets, nullptr);
        args.T_iajbkc.assign(n_triplets, nullptr);
    }
    if (n_triplets == 0) {
        st.clear_cur_tno();
        return 0.0;
    }

    cuest_common::ensure_cuest_initialized();
    TriplesCublasGuard cublas_guard;

    // Check if zero-copy GPU-resident X_tno / e_tno from tno_transform_gpu() matches this pass.
    bool tno_zero_copy = st.cur_tno_on_gpu && (st.cur_tno_n_triplets == n_triplets);
    if (tno_zero_copy) {
        for (int ijk = 0; ijk < n_triplets; ++ijk) {
            if (st.cur_tno_ntno[ijk] != args.n_tno[ijk] ||
                st.cur_tno_npao[ijk] != static_cast<int>(args.lmotriplet_to_paos[ijk].size())) {
                tno_zero_copy = false;
                break;
            }
        }
    }
    if (!tno_zero_copy) {
        st.clear_cur_tno();
    }

    const bool is_direct = (args.direct_qab_streamer != nullptr);
    size_t streamer_res_bytes = 0;
    if (is_direct) {
        const size_t pre_res = args.direct_qab_streamer->device_resident_bytes();
        const size_t avail_for_ensure = triples_compute_gpu_budget(
            args.options, st.static_held_bytes + st.tno_cache_bytes() + st.cur_tno_bytes() + pre_res);
        args.direct_qab_streamer->ensure_device(avail_for_ensure + pre_res);
        streamer_res_bytes = args.direct_qab_streamer->device_resident_bytes();
    }

    const size_t work_budget = triples_compute_gpu_budget(
        args.options,
        st.static_held_bytes + st.tno_cache_bytes() + st.cur_tno_bytes() + streamer_res_bytes);

    // Compute raw and 8/16-padded sizes / offsets and max dims.
    std::vector<size_t> t_x_off(n_triplets, 0), t_e_off(n_triplets, 0);
    std::vector<int> t_n_pad(n_triplets, 0);
    std::vector<size_t> t_n3_pad_off(n_triplets, 0), t_n3_raw_off(n_triplets, 0);
    std::vector<size_t> t_e_pad_off(n_triplets, 0), t_e_raw_off(n_triplets, 0);
    size_t tot_xt = 0, tot_et = 0, tot_n3_raw = 0, tot_n3_pad = 0, tot_et_pad = 0;
    size_t max_naux = 1, max_nlmo = 1, max_npao = 1, max_ntno = 1;
    std::vector<int> active_triplets;
    active_triplets.reserve(n_triplets);
    for (int ijk = 0; ijk < n_triplets; ++ijk) {
        t_x_off[ijk] = tot_xt;
        t_e_off[ijk] = tot_et;
        t_n3_raw_off[ijk] = tot_n3_raw;
        t_n3_pad_off[ijk] = tot_n3_pad;
        t_e_raw_off[ijk] = tot_et;
        t_e_pad_off[ijk] = tot_et_pad;
        const int nt = args.n_tno[ijk];
        const int np = triples_pad_iter_tno(nt);
        t_n_pad[ijk] = np;
        const size_t npa = args.lmotriplet_to_paos[ijk].size();
        const size_t nt_sz = static_cast<size_t>(nt);
        const size_t np_sz = static_cast<size_t>(np);
        tot_xt += npa * nt_sz;
        tot_et += nt_sz;
        tot_n3_raw += nt_sz * nt_sz * nt_sz;
        tot_n3_pad += np_sz * np_sz * np_sz;
        tot_et_pad += np_sz;
        if (nt > 0) {
            active_triplets.push_back(ijk);
            max_naux = std::max(max_naux, args.lmotriplet_to_ribfs[ijk].size());
            max_nlmo = std::max(max_nlmo, args.lmotriplet_to_lmos[ijk].size());
            max_npao = std::max(max_npao, npa);
            max_ntno = std::max(max_ntno, nt_sz);
        }
    }
    if (active_triplets.empty()) {
        if (!args.save_memory) st.clear_cur_tno();
        return 0.0;
    }

    const size_t max_ntno2 = max_ntno * max_ntno;
    const size_t max_ntno3 = max_ntno2 * max_ntno;

    // Set up device pointers for X_tno and e_tno (zero-copy when already GPU-resident!).
    TriplesGpuBuf<double> d_X_tno_all, d_e_tno_all;
    std::vector<const double*> t_x_ptrs(n_triplets, nullptr), t_e_ptrs(n_triplets, nullptr);
    size_t xt_extra_bytes = 0;
    if (tno_zero_copy) {
        t_x_ptrs = st.cur_tno_x_ptrs;
        t_e_ptrs = st.cur_tno_e_ptrs;
    } else {
        std::vector<double> h_xt(tot_xt), h_et(tot_et);
#pragma omp parallel for schedule(static)
        for (int ijk = 0; ijk < n_triplets; ++ijk) {
            const int nt = args.n_tno[ijk];
            if (nt == 0) continue;
            const size_t npa = args.lmotriplet_to_paos[ijk].size();
            if (npa > 0) {
                std::memcpy(h_xt.data() + t_x_off[ijk], args.X_tno[ijk]->pointer()[0], npa * nt * sizeof(double));
            }
            std::memcpy(h_et.data() + t_e_off[ijk], args.e_tno[ijk]->pointer(), static_cast<size_t>(nt) * sizeof(double));
        }
        d_X_tno_all.ensure(std::max<size_t>(1, tot_xt), "T0 X_tno_all");
        d_e_tno_all.ensure(std::max<size_t>(1, tot_et), "T0 e_tno_all");
        if (tot_xt > 0) CHECK_CUDA(cudaMemcpyAsync(d_X_tno_all.get(), h_xt.data(), tot_xt * sizeof(double), cudaMemcpyHostToDevice, stream_handle));
        if (tot_et > 0) CHECK_CUDA(cudaMemcpyAsync(d_e_tno_all.get(), h_et.data(), tot_et * sizeof(double), cudaMemcpyHostToDevice, stream_handle));
        CHECK_CUDA(cudaStreamSynchronize(stream_handle));
        for (int ijk = 0; ijk < n_triplets; ++ijk) {
            const int nt = args.n_tno[ijk];
            const size_t npa = args.lmotriplet_to_paos[ijk].size();
            t_x_ptrs[ijk] = (npa > 0 && nt > 0) ? (d_X_tno_all.get() + t_x_off[ijk]) : nullptr;
            t_e_ptrs[ijk] = (nt > 0) ? (d_e_tno_all.get() + t_e_off[ijk]) : nullptr;
        }
        xt_extra_bytes = (tot_xt + tot_et) * sizeof(double);
    }

    // Phase 4B/6D: 3-tier iterative (T) GPU residency policy:
    //   Tier 1 (zero-transfer): keep W, V, T directly on GPU alongside DF during Pass 3 when all fit.
    //   Tier 2 (post-Pass-3 release + H2D stage): if DF + W+V+T don't fit together, stream W, V, T to
    //          flat host buffers during Pass 3, release DF/pre-iter static GPU memory, then upload W+V+T
    //          to GPU so iterative (T1) still runs 100% on GPU.
    //   Tier 3 (host fallback): only if W+V+T still exceeds GPU VRAM even after releasing DF.
    std::vector<int> t_n_pad_aligned = t_n_pad;
    size_t total_bytes_dev = 0, cur_free_bytes_dev = 0;
    cuest_common::device_memory(&cur_free_bytes_dev, &total_bytes_dev);
    const size_t dev_headroom = std::min<size_t>(512ULL << 20, total_bytes_dev / 10);
    const size_t s_pao_bytes =
        (st.d_S_pao.get() != nullptr) ? (static_cast<size_t>(st.nbf) * static_cast<size_t>(st.nbf) * sizeof(double)) : 0;
    const size_t reclaimable_static =
        (st.static_held_bytes > s_pao_bytes ? (st.static_held_bytes - s_pao_bytes) : 0) +
        st.tno_cache_bytes() + streamer_res_bytes;
    const size_t x_keep_bytes = tno_zero_copy ? st.cur_tno_bytes() : (tot_xt * sizeof(double));
    const size_t eijk_bytes = static_cast<size_t>(n_triplets) * sizeof(double);
    const size_t est_free_after_release = cur_free_bytes_dev + reclaimable_static;
    const size_t avail_free_after_release =
        (est_free_after_release > dev_headroom) ? (est_free_after_release - dev_headroom) : (est_free_after_release / 2);
    size_t post_release_budget_est =
        (avail_free_after_release > eijk_bytes) ? (avail_free_after_release - eijk_bytes) : 0;
    {
        const int cap_mb = args.options.get_int("DLPNO_GPU_MEMORY_MB");
        if (cap_mb > 0) {
            const size_t cap_bytes = static_cast<size_t>(cap_mb) << 20;
            const size_t post_held = s_pao_bytes + x_keep_bytes + eijk_bytes;
            const size_t rem_cap = (cap_bytes > post_held) ? (cap_bytes - post_held) : 0;
            post_release_budget_est = std::min(rem_cap, avail_free_after_release);
        }
    }

    auto compute_min_iter_work = [&](size_t avail_budget) -> size_t {
        const size_t max_npad_val = static_cast<size_t>(triples_pad_iter_tno(static_cast<int>(max_ntno)));
        const size_t max_npad3 = max_npad_val * max_npad_val * max_npad_val;
        const size_t min_s_build =
            (max_npao + max_ntno) * static_cast<size_t>(st.nbf) * sizeof(double) +
            std::min<size_t>(64ULL << 20, avail_budget / 8);
        const size_t min_chunk =
            4 * max_npad3 * sizeof(double) + std::min<size_t>(64ULL << 20, avail_budget / 8);
        return std::max<size_t>(min_s_build + min_chunk, std::min<size_t>(2ULL << 30, avail_budget / 10));
    };

    const size_t fixed_t0_est =
        (12 * max_ntno3 + 12 * max_naux * max_npao + 6 * max_nlmo * max_ntno + 3 * max_nlmo * max_ntno2) * sizeof(double) +
        (is_direct ? std::min<size_t>(128ULL << 20, work_budget / 3) : std::min<size_t>(32ULL << 20, work_budget / 4));
    const size_t iter_wvt_pad_bytes = (3 * tot_n3_pad + tot_et_pad) * sizeof(double);
    const size_t iter_wvt_raw_bytes = (3 * tot_n3_raw + tot_et) * sizeof(double);
    const size_t min_iter_work_est = compute_min_iter_work(post_release_budget_est);
    bool keep_iter_on_gpu = false;
    bool use_iter_pad = false;
    bool stage_iter_after_release = false;
    if (args.save_memory && !args.write_intermediates && !args.write_amplitudes && tot_n3_raw > 0) {
        if (xt_extra_bytes + iter_wvt_pad_bytes + fixed_t0_est <= work_budget &&
            iter_wvt_pad_bytes + min_iter_work_est <= post_release_budget_est) {
            keep_iter_on_gpu = true;
            use_iter_pad = true;
        } else if (xt_extra_bytes + iter_wvt_raw_bytes + fixed_t0_est <= work_budget &&
                   iter_wvt_raw_bytes + min_iter_work_est <= post_release_budget_est) {
            keep_iter_on_gpu = true;
            use_iter_pad = false;
        } else if (iter_wvt_raw_bytes + min_iter_work_est <= post_release_budget_est) {
            stage_iter_after_release = true;
        }
    }
    if (!use_iter_pad) {
        t_n_pad = args.n_tno;
    }
    const std::vector<size_t>& t_n3_off_use = use_iter_pad ? t_n3_pad_off : t_n3_raw_off;
    const std::vector<size_t>& t_e_off_use = use_iter_pad ? t_e_pad_off : t_e_raw_off;
    const size_t tot_n3_use = use_iter_pad ? tot_n3_pad : tot_n3_raw;
    const size_t tot_et_use = use_iter_pad ? tot_et_pad : tot_et;
    const size_t iter_wvt_bytes = keep_iter_on_gpu ? ((3 * tot_n3_use + tot_et_use) * sizeof(double)) : 0;

    // Flat uninitialized host staging buffers for Tier 2 (parallel page-touched to avoid serial OS page faults).
    std::unique_ptr<double[]> h_W_stage, h_V_stage, h_T_stage;
    if (stage_iter_after_release) {
        h_W_stage.reset(new (std::nothrow) double[tot_n3_raw]);
        h_V_stage.reset(new (std::nothrow) double[tot_n3_raw]);
        h_T_stage.reset(new (std::nothrow) double[tot_n3_raw]);
        if (!h_W_stage || !h_V_stage || !h_T_stage) {
            h_W_stage.reset();
            h_V_stage.reset();
            h_T_stage.reset();
            stage_iter_after_release = false;
        } else {
            constexpr size_t PAGE_DOUBLES = 512;  // 4 KiB
            double* pw = h_W_stage.get();
            double* pv = h_V_stage.get();
            double* pt = h_T_stage.get();
#pragma omp parallel for schedule(static)
            for (size_t idx = 0; idx < tot_n3_raw; idx += PAGE_DOUBLES) {
                pw[idx] = 0.0;
                pv[idx] = 0.0;
                pt[idx] = 0.0;
            }
        }
    }

    if (keep_iter_on_gpu) {
        st.d_iter_W.ensure(tot_n3_use, "Iter W_all");
        st.d_iter_V.ensure(tot_n3_use, "Iter V_all");
        st.d_iter_T.ensure(tot_n3_use, "Iter T_all");
        st.d_iter_e_tno.ensure(std::max<size_t>(1, tot_et_use), "Iter e_tno_all");

        TriplesGpuBuf<int> d_nt_p(n_triplets, "Iter pack nt");
        TriplesGpuBuf<int> d_np_p(n_triplets, "Iter pack np");
        TriplesGpuBuf<size_t> d_eo_p(n_triplets, "Iter pack e_off");
        TriplesGpuBuf<const double*> d_ep_p(n_triplets, "Iter pack e_ptrs");
        CHECK_CUDA(cudaMemcpyAsync(d_nt_p.get(), args.n_tno.data(), n_triplets * sizeof(int), cudaMemcpyHostToDevice, stream_handle));
        CHECK_CUDA(cudaMemcpyAsync(d_np_p.get(), t_n_pad.data(), n_triplets * sizeof(int), cudaMemcpyHostToDevice, stream_handle));
        CHECK_CUDA(cudaMemcpyAsync(d_eo_p.get(), t_e_off_use.data(), n_triplets * sizeof(size_t), cudaMemcpyHostToDevice, stream_handle));
        CHECK_CUDA(cudaMemcpyAsync(d_ep_p.get(), t_e_ptrs.data(), n_triplets * sizeof(const double*), cudaMemcpyHostToDevice, stream_handle));
        triples_pack_iter_e_tno_padded_kernel<<<static_cast<unsigned int>(n_triplets), 128, 0, stream_handle>>>(
            n_triplets, d_nt_p.get(), d_np_p.get(), d_eo_p.get(), d_ep_p.get(), st.d_iter_e_tno.get());
        CHECK_CUDA(cudaGetLastError());
        CHECK_CUDA(cudaStreamSynchronize(stream_handle));
    }

    const size_t held_t0 = xt_extra_bytes + iter_wvt_bytes;
    const size_t rem_work = (work_budget > held_t0 + (16ULL << 20)) ? (work_budget - held_t0) : (16ULL << 20);
    const size_t max_chunk_bytes = std::max<size_t>(16ULL << 20, std::min<size_t>(4096ULL << 20, rem_work / 6));
    const size_t tile_scratch_budget = std::max<size_t>(16ULL << 20, std::min<size_t>(6144ULL << 20, rem_work / 4));
    const size_t proj_scratch_budget = std::max<size_t>(16ULL << 20, std::min<size_t>(3072ULL << 20, rem_work / 6));

    // When DF is GPU-resident, precompute 64-bit PAO bitmasks & centroids and sort by
    // (coarse naux bin, PAO centroid bin, (i, j, k)) for BOTH tight Cholesky chunks AND high PAO overlap!
    std::vector<uint64_t> t_pao_mask(n_triplets, 0ULL);
    std::vector<int> t_pao_mean(n_triplets, 0);
    if (st.df_ab_on_gpu || is_direct) {
        if (st.nbf > 0) {
            for (int ijk : active_triplets) {
                const auto& paos = args.lmotriplet_to_paos[ijk];
                if (paos.empty()) continue;
                uint64_t m = 0ULL;
                size_t s = 0;
                for (int u : paos) {
                    const int bin = static_cast<int>((static_cast<size_t>(u) * 64ULL) / static_cast<size_t>(st.nbf));
                    m |= (1ULL << (bin < 64 ? bin : 63));
                    s += static_cast<size_t>(u);
                }
                t_pao_mask[ijk] = m;
                t_pao_mean[ijk] = static_cast<int>(s / paos.size());
            }
        }
        const int pao_bin_w = std::max(1, st.nbf / 16);
        std::sort(active_triplets.begin(), active_triplets.end(), [&](int a, int b) {
            const int qa = triples_quantize_dim(std::max(1, static_cast<int>(args.lmotriplet_to_ribfs[a].size()))) / 256;
            const int qb = triples_quantize_dim(std::max(1, static_cast<int>(args.lmotriplet_to_ribfs[b].size()))) / 256;
            if (qa != qb) return qa < qb;
            const int pa = t_pao_mean[a] / pao_bin_w;
            const int pb = t_pao_mean[b] / pao_bin_w;
            if (pa != pb) return pa < pb;
            return args.ijk_to_i_j_k[a] < args.ijk_to_i_j_k[b];
        });
    } else {
        std::sort(active_triplets.begin(), active_triplets.end(), [&](int a, int b) {
            const int qa = triples_quantize_dim(std::max(1, static_cast<int>(args.lmotriplet_to_ribfs[a].size())));
            const int qb = triples_quantize_dim(std::max(1, static_cast<int>(args.lmotriplet_to_ribfs[b].size())));
            if (qa != qb) return qa < qb;
            if (args.n_tno[a] != args.n_tno[b]) return args.n_tno[a] < args.n_tno[b];
            return args.lmotriplet_to_ribfs[a].size() < args.lmotriplet_to_ribfs[b].size();
        });
    }

    // Keep persistent e_ijk output + summary counters outside the Pass-3 scratch block so that
    // all temporary Pass-3 GPU buffers are destroyed before Tier-2 DF-release + H2D staging.
    size_t direct_super_batches = 0;
    int direct_n_tiles = 0;
    size_t direct_cuest_calls = 0, direct_q_slabs = 0, direct_potrf_fallbacks = 0;
    double direct_cuest_s = 0.0, direct_unfit_s = 0.0, direct_mask_s = 0.0;
    TriplesGpuBuf<double> d_e_ijk_all(n_triplets, "T0 e_ijk_all");
    CHECK_CUDA(cudaMemsetAsync(d_e_ijk_all.get(), 0, static_cast<size_t>(n_triplets) * sizeof(double), stream_handle));
    const int n_act = static_cast<int>(active_triplets.size());
    size_t atom_grp_cnt = 0, atom_grp_triplets = 0;
    double atom_grp_exp_sum = 0.0;
    double t_chol_s = 0.0, t_qvv_s = 0.0, t_wvt_s = 0.0, t_save_s = 0.0;
    double t_qvv_gather_s = 0.0, t_qvv_vv1_s = 0.0, t_qvv_vv2_s = 0.0, t_qvv_kvvv_s = 0.0;
    double pao_act_lin = 0.0, pao_act_sq = 0.0;

    {  // Scoped Pass-3 scratch lifetime
    constexpr int T0_B_MAX = 64;
    TriplesGpuBuf<TriplesMetricSpan> d_spans(T0_B_MAX, "T0 spans");
    TriplesGpuBuf<int> d_chunk_ribfs, d_chunk_paos, d_chunk_lmos;
    TriplesGpuBuf<double> d_L_chunk;
    TriplesGpuBuf<double> d_qo_chunk, d_Yv_chunk, d_Zv_chunk, d_K_ooov_chunk, d_K_vv_chunk;
    TriplesGpuBuf<double*> d_L_ptrs(T0_B_MAX, "T0 L_ptrs");
    TriplesGpuBuf<double*> d_L_valid_ptrs(T0_B_MAX, "T0 L_valid_ptrs");
    TriplesGpuBuf<double*> d_qo_valid_ptrs(T0_B_MAX, "T0 qo_valid_ptrs");
    TriplesGpuBuf<double*> d_Yv_valid_ptrs(T0_B_MAX, "T0 Yv_valid_ptrs");
    TriplesGpuBuf<double*> d_Zv_valid_ptrs(T0_B_MAX, "T0 Zv_valid_ptrs");
    TriplesGpuBuf<int> d_potrf_info(T0_B_MAX, "T0 potrf_info");

    TriplesGpuBuf<double> d_q_3v_pao(3 * max_naux * max_npao, "T0 q_3v_pao");
    TriplesGpuBuf<double> d_K_3vvv(3 * max_ntno3, "T0 K_3vvv");

    TriplesGpuBuf<double> d_vv_tile1, d_vv_tile2, d_vv_tile3, d_X_stack;
    TriplesGpuBuf<double> d_M_stack_chunk, d_S_stack_chunk;
    TriplesGpuBuf<TriplesChunkStackSpan> d_chunk_stack_spans;
    TriplesGpuBuf<int> d_fb_paos_u;
    TriplesGpuBuf<double> d_fb_s_rect, d_fb_m_pair;

    // Chunk-batched projection & q_vv+K / Eq.109a/b runners (1 call per batch instead of 1 per triplet!)
    TriplesGroupedGemmRunner grp_s_stack, grp_s1, grp_s2, grp_t1;
    TriplesGroupedGemmRunner grp_vv1, grp_vv2, grp_kvvv, grp_109a, grp_109b;
    TriplesGpuBuf<TriplesQabBatchItem> d_qab_items;
    TriplesGpuBuf<TriplesXStackItem> d_xstack_items;
    TriplesGpuBuf<int> d_xstack_u_map;
    TriplesGpuBuf<TriplesQabAtomGroup> d_qab_atom_groups;
    TriplesGpuBuf<int> d_atom_q_list, d_atom_uc_list;
    TriplesGpuBuf<TriplesWvtBatchDesc> d_wvt_descs;
    TriplesGpuBuf<int> d_batch_nt, d_batch_ijk;
    TriplesGpuBuf<size_t> d_batch_vt_off;
    TriplesGpuBuf<double> d_batch_pref;
    TriplesGpuBuf<double> d_proj_tmp, d_T_rk_chunk, d_T_l_chunk, d_T1_chunk;
    TriplesGpuBuf<double> d_Wperms(6 * max_ntno3, "T0 Wperms");

    std::vector<TriplesQabBatchItem> h_qab_items;
    std::vector<TriplesXStackItem> h_xstack_items;
    std::vector<int> h_xstack_u_map, h_atom_q_list, h_atom_uc_list;
    std::vector<TriplesQabAtomGroup> h_qab_atom_groups;
    std::vector<int> pao_mark(st.nbf, -1), pao_to_ug(st.nbf, -1), atom_wave_slot(st.natom, -1);
    int pao_mark_tag = 0;
    std::vector<TriplesWvtBatchDesc> h_wvt_descs;
    std::vector<TriplesGrpGemmOp> h_vv1_ops, h_vv2_ops, h_kvvv_ops, h_109a_ops, h_109b_ops;
    std::vector<std::vector<TriplesGrpGemmOp>> h_kvvv_by_atom;
    std::vector<int> h_batch_nt, h_batch_ijk;
    std::vector<size_t> h_batch_vt_off;
    std::vector<double> h_batch_pref;

    // Pinned ring buffer for 6-way cublasDgemmBatched Eq. 109b (zero sort, zero pageable sync!)
    constexpr int W109B_RING = 128;
    TriplesPinnedBuf<const double*> h_w109b_A, h_w109b_B;
    TriplesPinnedBuf<double*> h_w109b_C;
    h_w109b_A.ensure(W109B_RING * 6, "T0 pin w109b A");
    h_w109b_B.ensure(W109B_RING * 6, "T0 pin w109b B");
    h_w109b_C.ensure(W109B_RING * 6, "T0 pin w109b C");
    TriplesGpuBuf<const double*> d_w109b_A(W109B_RING * 6, "T0 w109b A");
    TriplesGpuBuf<const double*> d_w109b_B(W109B_RING * 6, "T0 w109b B");
    TriplesGpuBuf<double*> d_w109b_C(W109B_RING * 6, "T0 w109b C");
    std::vector<TriplesCudaEvent> ev_w109b(W109B_RING);
    std::vector<bool> w109b_armed(W109B_RING, false);
    int w109b_slot = 0;

    TriplesGpuBuf<double> d_W_ijk, d_V_ijk, d_T_ijk;
    if (!keep_iter_on_gpu) {
        d_W_ijk.ensure(max_ntno3, "T0 W_ijk");
        d_V_ijk.ensure(max_ntno3, "T0 V_ijk");
        d_T_ijk.ensure(max_ntno3, "T0 T_ijk");
    }

    TriplesPinnedBuf<double> h_stage_q, h_stage_vv;
    TriplesPinnedBuf<double> h_W_pin, h_V_pin, h_T_pin;
    constexpr size_t D2H_STAGE_ELEMS = 4ULL << 20;  // 32 MiB per pinned slot
    TriplesPinnedBuf<double> h_d2h_pin[2];
    TriplesCudaEvent ev_d2h[2];
    bool d2h_armed[2] = {false, false};
    struct D2hBatchSlot {
        int tensor_id = 0;  // 0=W, 1=V, 2=T
        std::vector<int> ijks;
        std::vector<int> ntnos;
        std::vector<size_t> pin_offs;
    };
    D2hBatchSlot d2h_slots[2];
    int d2h_cur_slot = 0;
    const size_t d2h_cap_elems = std::max(D2H_STAGE_ELEMS, max_ntno3);
    if (args.save_memory && !keep_iter_on_gpu) {
        if (st.df_ab_on_gpu || is_direct) {
            h_d2h_pin[0].ensure(d2h_cap_elems, "T0 D2H pin0");
            h_d2h_pin[1].ensure(d2h_cap_elems, "T0 D2H pin1");
        } else {
            h_W_pin.ensure(max_ntno3, "T0 W_pin");
            h_V_pin.ensure(max_ntno3, "T0 V_pin");
            h_T_pin.ensure(max_ntno3, "T0 T_pin");
        }
    }

    auto flush_d2h_slot = [&](int s) {
        if (!d2h_armed[s]) return;
        auto tf0 = clock::now();
        CHECK_CUDA(cudaEventSynchronize(ev_d2h[s].get()));
        const auto& sl = d2h_slots[s];
        const int nb = static_cast<int>(sl.ijks.size());
        const double* hp = h_d2h_pin[s].get();
        if (stage_iter_after_release) {
            double* dst_base = (sl.tensor_id == 0) ? h_W_stage.get()
                             : (sl.tensor_id == 1) ? h_V_stage.get()
                                                   : h_T_stage.get();
#pragma omp parallel for schedule(dynamic, 1) if (nb >= 4)
            for (int m = 0; m < nb; ++m) {
                const int ijk_m = sl.ijks[m];
                const size_t nt_m = static_cast<size_t>(sl.ntnos[m]);
                const size_t n3_m = nt_m * nt_m * nt_m;
                if (n3_m > 0) {
                    std::memcpy(dst_base + t_n3_raw_off[ijk_m], hp + sl.pin_offs[m], n3_m * sizeof(double));
                }
            }
        } else {
            const bool to_disk = (sl.tensor_id < 2) ? args.write_intermediates : args.write_amplitudes;
            const char* pfx = (sl.tensor_id == 0) ? "W " : (sl.tensor_id == 1) ? "V " : "T ";
            if (!to_disk) {
                auto& vec = (sl.tensor_id == 0) ? args.W_iajbkc
                          : (sl.tensor_id == 1) ? args.V_iajbkc
                                                : args.T_iajbkc;
#pragma omp parallel for schedule(dynamic, 1) if (nb >= 4)
                for (int m = 0; m < nb; ++m) {
                    const int ijk_m = sl.ijks[m];
                    const int nt_m = sl.ntnos[m];
                    const size_t n2_m = static_cast<size_t>(nt_m) * nt_m;
                    const size_t n3_m = n2_m * nt_m;
                    std::stringstream ss;
                    ss << pfx << ijk_m;
                    auto M = std::make_shared<Matrix>(ss.str(), nt_m, static_cast<int>(n2_m));
                    if (n3_m > 0) {
                        std::memcpy(M->pointer()[0], hp + sl.pin_offs[m], n3_m * sizeof(double));
                    }
                    vec[ijk_m] = std::move(M);
                }
            } else {
                for (int m = 0; m < nb; ++m) {
                    const int ijk_m = sl.ijks[m];
                    const int nt_m = sl.ntnos[m];
                    const size_t n2_m = static_cast<size_t>(nt_m) * nt_m;
                    const size_t n3_m = n2_m * nt_m;
                    std::stringstream ss;
                    ss << pfx << ijk_m;
                    auto M = std::make_shared<Matrix>(ss.str(), nt_m, static_cast<int>(n2_m));
                    if (n3_m > 0) {
                        std::memcpy(M->pointer()[0], hp + sl.pin_offs[m], n3_m * sizeof(double));
                    }
                    M->save(args.psio.get(), PSIF_DLPNO_TRIPLES, psi::Matrix::SubBlocks);
                }
            }
        }
        d2h_armed[s] = false;
        t_save_s += secs_since(tf0);
    };

    // Zero-bleed GPU-event stage timers (no extra stream syncs!)
    TriplesCudaEvent ev_chol0, ev_chol1, ev_2abc0, ev_2abc1;
    std::vector<TriplesCudaEvent> ev_proj0(T0_B_MAX), ev_proj1(T0_B_MAX);
    std::vector<TriplesCudaEvent> ev_qvv0(T0_B_MAX), ev_qvv1(T0_B_MAX), ev_wvt0(T0_B_MAX), ev_wvt1(T0_B_MAX);
    struct QvvWaveEv {
        TriplesCudaEvent e0, e1, e2, e3, e4;
    };
    std::vector<QvvWaveEv> ev_qvv_waves;
    size_t prev_wave_cnt = 0;
    bool prev_has_2abc = false;
    int prev_proj_cnt = 0;
    int prev_valid_cnt = 0;

    auto drain_prev_chunk_events = [&]() {
        if (prev_has_2abc) {
            t_qvv_s += TriplesCudaEvent::elapsed_sec(ev_2abc0, ev_2abc1);
            prev_has_2abc = false;
        }
        for (int k = 0; k < prev_proj_cnt; ++k) {
            t_wvt_s += TriplesCudaEvent::elapsed_sec(ev_proj0[k], ev_proj1[k]);
        }
        prev_proj_cnt = 0;
        for (int k = 0; k < prev_valid_cnt; ++k) {
            t_qvv_s += TriplesCudaEvent::elapsed_sec(ev_qvv0[k], ev_qvv1[k]);
            t_wvt_s += TriplesCudaEvent::elapsed_sec(ev_wvt0[k], ev_wvt1[k]);
        }
        prev_valid_cnt = 0;
        for (size_t w = 0; w < prev_wave_cnt; ++w) {
            t_qvv_gather_s += TriplesCudaEvent::elapsed_sec(ev_qvv_waves[w].e0, ev_qvv_waves[w].e1);
            t_qvv_vv1_s += TriplesCudaEvent::elapsed_sec(ev_qvv_waves[w].e1, ev_qvv_waves[w].e2);
            t_qvv_vv2_s += TriplesCudaEvent::elapsed_sec(ev_qvv_waves[w].e2, ev_qvv_waves[w].e3);
            t_qvv_kvvv_s += TriplesCudaEvent::elapsed_sec(ev_qvv_waves[w].e3, ev_qvv_waves[w].e4);
        }
        prev_wave_cnt = 0;
    };

    // Sample active-PAO fraction m_c / npao_u across up to 128 evenly-spaced active triplets (< 0.5 ms host cost).
    {
        size_t n_samp_q = 0;
        const int n_t_samp = std::min(128, n_act);
        const int step = std::max(1, n_act / std::max(1, n_t_samp));
        for (int idx = 0, tag = 0; idx < n_act && tag < n_t_samp; idx += step, ++tag) {
            const int ijk = active_triplets[idx];
            const auto& paos = args.lmotriplet_to_paos[ijk];
            const auto& ribfs = args.lmotriplet_to_ribfs[ijk];
            const int npa = static_cast<int>(paos.size());
            if (npa <= 0 || ribfs.empty()) continue;
            std::vector<int> atom_cnt(st.natom, 0);
            for (int q : ribfs) atom_cnt[st.q_to_center[q]]++;
            for (int c = 0; c < st.natom; ++c) {
                if (atom_cnt[c] == 0) continue;
                const auto& pao_d = args.riatom_to_paos_ext_dense[c];
                int mc = 0;
                for (int u : paos) {
                    if (pao_d[u] >= 0) ++mc;
                }
                const double r = static_cast<double>(mc) / static_cast<double>(npa);
                pao_act_lin += r * atom_cnt[c];
                pao_act_sq += (r * r) * atom_cnt[c];
                n_samp_q += static_cast<size_t>(atom_cnt[c]);
            }
        }
        if (n_samp_q > 0) {
            pao_act_lin /= static_cast<double>(n_samp_q);
            pao_act_sq /= static_cast<double>(n_samp_q);
        }
    }

    auto ensure_sync = [&](auto& buf, size_t need, const char* label) {
        if (need > buf.capacity()) {
            CHECK_CUDA(cudaStreamSynchronize(stream_handle));
            buf.ensure(need, label);
        }
    };

    const double one = 1.0, zero = 0.0, minus_one = -1.0;

    // Host lookup scratch reused per chunk (no reallocations)
    std::vector<int> u_seen(st.n_upairs, -1);
    std::vector<int> u_list;
    u_list.reserve(64);
    struct ProjPairRec {
        int u;
        int row_off;
        int np;
    };
    struct ProjT2Rec {
        size_t s_off;
        int pair_idx;
        int np;
        int ntno_u;
        size_t dst_off;
        bool is_rk;
        size_t tmp_off;
    };
    struct ProjT1Rec {
        size_t s_off;
        int diag_lmo;
        int np;
        int ntno_u;
        size_t dst_off;
    };
    std::vector<int> valid_b;
    valid_b.reserve(T0_B_MAX);
    std::vector<TriplesChunkStackSpan> h_chunk_stack_spans;
    std::vector<TriplesGrpGemmOp> h_s_stack_ops, h_s1, h_s2, h_t1_ops;
    std::vector<ProjT2Rec> h_t2_recs;
    std::vector<ProjT1Rec> h_t1_recs;
    std::vector<std::vector<ProjPairRec>> pb_pairs(T0_B_MAX);
    std::vector<size_t> pb_m_off(T0_B_MAX), pb_s_off(T0_B_MAX), pb_trk_off(T0_B_MAX), pb_tl_off(T0_B_MAX), pb_t1_off(T0_B_MAX);
    std::vector<int> pb_sum_npno(T0_B_MAX);

    std::vector<TriplesMetricSpan> h_spans;
    std::vector<int> h_chunk_ribfs, h_chunk_paos, h_chunk_lmos, h_pao_off, h_lmo_off;
    std::vector<double*> h_L_ptrs, h_L_val, h_qo_val, h_Yv_val, h_Zv_val;
    std::vector<int> h_potrf_info;

    if (is_direct) {
        // =========================================================================
        // STAGE 3: Direct qab_-Free Morton Super-Batch Streaming Engine
        //   - Zero qab_ allocation; reuses DlpnoDirectQabStreamer across Pass 1/2/3.
        //   - Morton-ordered triplet super-batches (M >= 1) with exact (ft, lt)
        //     cohort sliding-window allocations -> zero fragmentation, immediate
        //     VRAM reclamation back to cudaMemGetInfo.
        //   - Adapts Phase-8B atom-shared X_stack roofline grouper to (U_loc, V_up)
        //     with exact diagonal (U_t x U_t) + symmetrized strict-upper (U_t x V_strict).
        //   - Inline host LAPACK potrf/eigen fallback (zero CPU qab_ fallback!).
        // =========================================================================
        DlpnoDirectQabStreamer& streamer = *args.direct_qab_streamer;
        int force_potrf_fb = 0;
        if (const char* env_fp = std::getenv("PSI4_DLPNO_FORCE_POTRF_FALLBACK"); env_fp && env_fp[0] != '\0') {
            force_potrf_fb = std::atoi(env_fp);
        }
        int env_max_sb = 0;
        if (const char* env_sb = std::getenv("PSI4_DLPNO_TRIPLES_MAX_SB_TRIPLETS"); env_sb && env_sb[0] != '\0') {
            env_max_sb = std::atoi(env_sb);
        }

        const size_t direct_streamer_transient = std::max<size_t>(64ULL << 20, (rem_work * 40) / 100);
        const size_t direct_streamer_budget = direct_streamer_transient + streamer_res_bytes;
        const size_t direct_active_budget = std::max<size_t>(32ULL << 20, (rem_work * 25) / 100);
        const size_t direct_scratch_budget =
            std::max<size_t>(16ULL << 20, std::min<size_t>(512ULL << 20, (rem_work * 12) / 100));

        const DirectQabTilePlan plan = streamer.build_tile_plan(0, direct_streamer_budget);
        const int n_tiles = static_cast<int>(plan.tiles.size());
        direct_n_tiles = n_tiles;

        // Filter active triplets with non-empty ribfs and paos, compute Morton tile span [ft, lt].
        struct DirectTripletMeta {
            int ijk;
            int first_tile;
            int last_tile;
            int mean_tile;
            size_t active_bytes;
        };
        std::vector<DirectTripletMeta> tmetas;
        tmetas.reserve(n_act);
        for (int ijk : active_triplets) {
            const auto& ribfs = args.lmotriplet_to_ribfs[ijk];
            const auto& paos = args.lmotriplet_to_paos[ijk];
            const auto& lmos = args.lmotriplet_to_lmos[ijk];
            const int nt = args.n_tno[ijk];
            if (nt <= 0 || ribfs.empty() || paos.empty() || n_tiles == 0) continue;
            int ft = n_tiles, lt = -1;
            size_t sum_t = 0;
            for (int u : paos) {
                const int tp = plan.tile_of_pao[u];
                if (tp < ft) ft = tp;
                if (tp > lt) lt = tp;
                sum_t += static_cast<size_t>(tp);
            }
            if (ft > lt || ft < 0 || lt >= n_tiles) continue;
            const size_t na = ribfs.size();
            const size_t nl = lmos.size();
            const size_t nt_sz = static_cast<size_t>(nt);
            const size_t nt2 = nt_sz * nt_sz;
            const size_t nt3 = nt2 * nt_sz;
            // Tightly packed active buffers: Zv [na, 3*nt], K_ooov [3*nl, 3*nt], K_vv [3*nt, 3*nt],
            // T_rk [6*nt^2], T_l [3*nl*nt^2], T1 [3*nt], K_3vvv [3*nt^3].
            const size_t el = 3 * na * nt_sz + 9 * nl * nt_sz + 9 * nt2 + 6 * nt2 + 3 * nl * nt2 + 3 * nt_sz + 3 * nt3;
            tmetas.push_back({ijk, ft, lt, static_cast<int>(sum_t / paos.size()), el * sizeof(double)});
        }

        // Sort in Morton tile-window order for minimal active span and minimal per-super-batch tiles.
        std::sort(tmetas.begin(), tmetas.end(), [](const DirectTripletMeta& a, const DirectTripletMeta& b) {
            if (a.first_tile != b.first_tile) return a.first_tile < b.first_tile;
            if (a.last_tile != b.last_tile) return a.last_tile < b.last_tile;
            if (a.mean_tile != b.mean_tile) return a.mean_tile < b.mean_tile;
            return a.ijk < b.ijk;
        });

        const int n_dir = static_cast<int>(tmetas.size());
        int max_sb_triplets = n_dir;
        const int cap_mb_sb = args.options.get_int("DLPNO_GPU_MEMORY_MB");
        if (cap_mb_sb > 0 && cap_mb_sb <= 4096 && n_dir >= 4) {
            max_sb_triplets = std::min(max_sb_triplets, std::max(2, n_dir / 2));
        }
        if (env_max_sb > 0) {
            max_sb_triplets = std::min(max_sb_triplets, env_max_sb);
        }
        max_sb_triplets = std::max(1, max_sb_triplets);

        // Partition into M >= 1 contiguous super-batches bounded by exact sliding-window peak VRAM.
        std::vector<std::pair<int, int>> super_batches;
        {
            std::vector<size_t> tile_load(n_tiles, 0);
            int sb_beg = 0;
            while (sb_beg < n_dir) {
                std::fill(tile_load.begin(), tile_load.end(), 0);
                int sb_end = sb_beg;
                while (sb_end < n_dir) {
                    const auto& tm = tmetas[sb_end];
                    size_t cand_peak = 0;
                    for (int t = tm.first_tile; t <= tm.last_tile; ++t) {
                        cand_peak = std::max(cand_peak, tile_load[t] + tm.active_bytes);
                    }
                    if (sb_end > sb_beg &&
                        (cand_peak > direct_active_budget || (sb_end - sb_beg) >= max_sb_triplets)) {
                        break;
                    }
                    for (int t = tm.first_tile; t <= tm.last_tile; ++t) {
                        tile_load[t] += tm.active_bytes;
                    }
                    ++sb_end;
                }
                super_batches.emplace_back(sb_beg, sb_end);
                sb_beg = sb_end;
            }
        }
        direct_super_batches = super_batches.size();

        // Reusable device scratch across super-batches (allocated inside scoped Pass-3 lifetime).
        TriplesGpuBuf<double> d_qo_one, d_Yv_one, d_J_eig_op, d_eig_tmp;
        TriplesGpuBuf<double> d_X_U_stack, d_X_V_stack, d_R_diag, d_R_up, d_Y_diag, d_Y_up, d_dQ_vv, d_M_up, d_zv_nc;
        TriplesGpuBuf<TriplesDirectRAtomGroup> d_dir_r_groups;
        TriplesGpuBuf<int> d_dir_q_sl, d_dir_u_t, d_dir_v_t, d_zv_nc_idx;
        TriplesGpuBuf<TriplesSymAddItem> d_sym_items;

        std::vector<int> h_pao_to_u_tile(st.nbf, -1), h_pao_to_v_tile(st.nbf, -1);
        std::vector<int> h_pao_to_vg(st.nbf, -1);
        std::vector<int> h_q_global_to_slab(st.naux, -1);
        std::vector<int> atom_to_slab_idx(st.natom, -1);
        std::vector<uint8_t> tile_atom_seen(st.natom, 0);

        struct DirectProjT2Rec {
            size_t s_off;
            int pair_idx;
            int np;
            int ntno_u;
            double* dst_ptr;
            size_t tmp_off;
        };
        struct DirectProjT1Rec {
            size_t s_off;
            int diag_lmo;
            int np;
            int ntno_u;
            double* dst_ptr;
        };
        std::vector<DirectProjT2Rec> h_dir_t2_recs;
        std::vector<DirectProjT1Rec> h_dir_t1_recs;

        for (size_t sb_idx = 0; sb_idx < super_batches.size(); ++sb_idx) {
            const int sb_beg = super_batches[sb_idx].first;
            const int sb_end = super_batches[sb_idx].second;
            const int n_sb = sb_end - sb_beg;

            // Per-triplet active device pointers (populated in on_tile_begin, released in on_tile_end via cohort).
            struct ActiveTripletSlot {
                double* d_Zv = nullptr;      // [naux_u, 3 * ntno_u] row-major
                double* d_K_ooov = nullptr;  // [3 * nlmo_u, 3 * ntno_u] row-major
                double* d_K_vv = nullptr;    // [3 * ntno_u, 3 * ntno_u] row-major
                double* d_T_rk = nullptr;    // [6 * ntno_u^2]
                double* d_T_l = nullptr;     // [3 * nlmo_u * ntno_u^2]
                double* d_T1 = nullptr;      // [3 * ntno_u]
                double* d_K_3vvv = nullptr;  // [3 * ntno_u^3]
            };
            std::vector<ActiveTripletSlot> sb_slots(n_sb);

            // Build per-tile start/end/active triplet lists and exact cohorts keyed by (ft, lt).
            std::vector<std::vector<int>> sb_start(n_tiles), sb_end_t(n_tiles), sb_active(n_tiles);
            std::vector<std::vector<int>> sb_tile_q_atoms(n_tiles);
            std::vector<int> active_tiles_sb;
            std::vector<uint8_t> tile_used(n_tiles, 0);

            struct TileCohort {
                int ft = 0;
                int lt = 0;
                std::vector<int> s_list;
                size_t total_elems = 0;
                TriplesGpuBuf<double> d_buf;
            };
            std::vector<TileCohort> cohorts;
            std::vector<std::vector<int>> cohorts_start_at(n_tiles), cohorts_end_at(n_tiles);
            {
                std::unordered_map<int64_t, int> cohort_map;
                for (int s = 0; s < n_sb; ++s) {
                    const auto& tm = tmetas[sb_beg + s];
                    const int ijk = tm.ijk;
                    sb_start[tm.first_tile].push_back(s);
                    sb_end_t[tm.last_tile].push_back(s);
                    tile_used[tm.first_tile] = 1;
                    tile_used[tm.last_tile] = 1;
                    const int64_t ckey = static_cast<int64_t>(tm.first_tile) * static_cast<int64_t>(n_tiles) +
                                         static_cast<int64_t>(tm.last_tile);
                    auto it = cohort_map.find(ckey);
                    int cid = -1;
                    if (it == cohort_map.end()) {
                        cid = static_cast<int>(cohorts.size());
                        cohort_map.emplace(ckey, cid);
                        cohorts.push_back({tm.first_tile, tm.last_tile, {}, 0, {}});
                        cohorts_start_at[tm.first_tile].push_back(cid);
                        cohorts_end_at[tm.last_tile].push_back(cid);
                    } else {
                        cid = it->second;
                    }
                    cohorts[cid].s_list.push_back(s);
                    cohorts[cid].total_elems += tm.active_bytes / sizeof(double);

                    const auto& paos = args.lmotriplet_to_paos[ijk];
                    for (int u : paos) {
                        const int tp = plan.tile_of_pao[u];
                        if (sb_active[tp].empty() || sb_active[tp].back() != s) {
                            sb_active[tp].push_back(s);
                        }
                        tile_used[tp] = 1;
                    }
                }
            }
            for (int t = 0; t < n_tiles; ++t) {
                if (!sb_active[t].empty()) {
                    std::sort(sb_active[t].begin(), sb_active[t].end());
                    sb_active[t].erase(std::unique(sb_active[t].begin(), sb_active[t].end()), sb_active[t].end());
                    std::fill(tile_atom_seen.begin(), tile_atom_seen.end(), 0);
                    for (int s : sb_active[t]) {
                        const int ijk = tmetas[sb_beg + s].ijk;
                        for (int q : args.lmotriplet_to_ribfs[ijk]) {
                            tile_atom_seen[st.q_to_center[q]] = 1;
                        }
                    }
                    for (int a = 0; a < st.natom; ++a) {
                        if (tile_atom_seen[a]) sb_tile_q_atoms[t].push_back(a);
                    }
                }
                if (tile_used[t]) active_tiles_sb.push_back(t);
            }

            // ---- Callback 1: on_tile_begin(t) ----
            auto on_tile_begin = [&](int t) {
                std::fill(h_pao_to_u_tile.begin(), h_pao_to_u_tile.end(), -1);
                std::fill(h_pao_to_v_tile.begin(), h_pao_to_v_tile.end(), -1);
                const auto& tile = plan.tiles[t];
                for (size_t ul = 0; ul < tile.u_paos.size(); ++ul) h_pao_to_u_tile[tile.u_paos[ul]] = static_cast<int>(ul);
                for (size_t vl = 0; vl < tile.v_paos.size(); ++vl) h_pao_to_v_tile[tile.v_paos[vl]] = static_cast<int>(vl);

                if (sb_start[t].empty()) return;
                auto tbeg0 = clock::now();

                // 1. Allocate & zero cohort buffers born at tile t (O(T) allocations, zero fragmentation).
                for (int cid : cohorts_start_at[t]) {
                    auto& coh = cohorts[cid];
                    if (coh.total_elems == 0) continue;
                    coh.d_buf.ensure(coh.total_elems, "T0 direct cohort");
                    CHECK_CUDA(cudaMemsetAsync(coh.d_buf.get(), 0, coh.total_elems * sizeof(double), stream_handle));
                    size_t cur = 0;
                    for (int s : coh.s_list) {
                        const int ijk = tmetas[sb_beg + s].ijk;
                        const size_t na = args.lmotriplet_to_ribfs[ijk].size();
                        const size_t nl = args.lmotriplet_to_lmos[ijk].size();
                        const size_t nt = static_cast<size_t>(args.n_tno[ijk]);
                        const size_t nt2 = nt * nt;
                        const size_t nt3 = nt2 * nt;
                        auto& sl = sb_slots[s];
                        double* base = coh.d_buf.get();
                        sl.d_Zv = base + cur;
                        cur += 3 * na * nt;
                        sl.d_K_ooov = (nl > 0) ? (base + cur) : nullptr;
                        cur += 9 * nl * nt;
                        sl.d_K_vv = base + cur;
                        cur += 9 * nt2;
                        sl.d_T_rk = base + cur;
                        cur += 6 * nt2;
                        sl.d_T_l = (nl > 0) ? (base + cur) : nullptr;
                        cur += 3 * nl * nt2;
                        sl.d_T1 = base + cur;
                        cur += 3 * nt;
                        sl.d_K_3vvv = base + cur;
                        cur += 3 * nt3;
                    }
                }

                // 2. Sort newly born triplets by naux for tight batched Cholesky chunks.
                std::vector<int> born = sb_start[t];
                std::sort(born.begin(), born.end(), [&](int sa, int sb_i) {
                    return args.lmotriplet_to_ribfs[tmetas[sb_beg + sa].ijk].size() <
                           args.lmotriplet_to_ribfs[tmetas[sb_beg + sb_i].ijk].size();
                });

                const size_t chol_cap = std::max<size_t>(8ULL << 20, direct_scratch_budget / 2);
                const size_t proj_cap = std::max<size_t>(8ULL << 20, direct_scratch_budget / 2);
                const int n_born = static_cast<int>(born.size());
                int bpos = 0;
                while (bpos < n_born) {
                    const int ijk0 = tmetas[sb_beg + born[bpos]].ijk;
                    const int A_first = triples_quantize_dim(std::max(1, static_cast<int>(args.lmotriplet_to_ribfs[ijk0].size())));
                    int A = A_first;
                    int bend = bpos + 1;
                    while (bend < n_born) {
                        const int B_try = bend - bpos + 1;
                        const int ijk_t = tmetas[sb_beg + born[bend]].ijk;
                        const int A_try = std::max(
                            A, triples_quantize_dim(std::max(1, static_cast<int>(args.lmotriplet_to_ribfs[ijk_t].size()))));
                        if (B_try > T0_B_MAX) break;
                        if (B_try > 8 && A_try > (A_first * 9) / 8) break;
                        if (static_cast<size_t>(B_try) * static_cast<size_t>(A_try) * static_cast<size_t>(A_try) * sizeof(double) > chol_cap) {
                            break;
                        }
                        A = A_try;
                        ++bend;
                    }
                    const int B = bend - bpos;
                    const size_t aa_stride = static_cast<size_t>(A) * static_cast<size_t>(A);

                    h_spans.resize(B);
                    h_pao_off.resize(B);
                    h_lmo_off.resize(B);
                    h_chunk_ribfs.clear();
                    h_chunk_paos.clear();
                    h_chunk_lmos.clear();
                    for (int b = 0; b < B; ++b) {
                        const int ijk = tmetas[sb_beg + born[bpos + b]].ijk;
                        const auto& ribfs = args.lmotriplet_to_ribfs[ijk];
                        const auto& paos = args.lmotriplet_to_paos[ijk];
                        const auto& lmos = args.lmotriplet_to_lmos[ijk];
                        h_spans[b] = {static_cast<int>(h_chunk_ribfs.size()), static_cast<int>(ribfs.size())};
                        h_pao_off[b] = static_cast<int>(h_chunk_paos.size());
                        h_lmo_off[b] = static_cast<int>(h_chunk_lmos.size());
                        h_chunk_ribfs.insert(h_chunk_ribfs.end(), ribfs.begin(), ribfs.end());
                        h_chunk_paos.insert(h_chunk_paos.end(), paos.begin(), paos.end());
                        if (st.df_oq_on_gpu) h_chunk_lmos.insert(h_chunk_lmos.end(), lmos.begin(), lmos.end());
                    }

                    ensure_sync(d_chunk_ribfs, std::max<size_t>(1, h_chunk_ribfs.size()), "T0 dir chunk_ribfs");
                    ensure_sync(d_chunk_paos, std::max<size_t>(1, h_chunk_paos.size()), "T0 dir chunk_paos");
                    if (st.df_oq_on_gpu) ensure_sync(d_chunk_lmos, std::max<size_t>(1, h_chunk_lmos.size()), "T0 dir chunk_lmos");
                    ensure_sync(d_L_chunk, static_cast<size_t>(B) * aa_stride, "T0 dir L_chunk");
                    CHECK_CUDA(cudaMemcpyAsync(d_spans.get(), h_spans.data(), B * sizeof(TriplesMetricSpan),
                                               cudaMemcpyHostToDevice, stream_handle));
                    if (!h_chunk_ribfs.empty()) {
                        CHECK_CUDA(cudaMemcpyAsync(d_chunk_ribfs.get(), h_chunk_ribfs.data(),
                                                   h_chunk_ribfs.size() * sizeof(int), cudaMemcpyHostToDevice, stream_handle));
                    }
                    if (!h_chunk_paos.empty()) {
                        CHECK_CUDA(cudaMemcpyAsync(d_chunk_paos.get(), h_chunk_paos.data(),
                                                   h_chunk_paos.size() * sizeof(int), cudaMemcpyHostToDevice, stream_handle));
                    }
                    if (st.df_oq_on_gpu && !h_chunk_lmos.empty()) {
                        CHECK_CUDA(cudaMemcpyAsync(d_chunk_lmos.get(), h_chunk_lmos.data(),
                                                   h_chunk_lmos.size() * sizeof(int), cudaMemcpyHostToDevice, stream_handle));
                    }

                    h_potrf_info.assign(B, 0);
                    if (force_potrf_fb > 0) {
                        std::fill(h_potrf_info.begin(), h_potrf_info.end(), 1);
                    } else {
                        triples_gather_metric_padded_kernel<<<static_cast<unsigned int>(B), 256, 0, stream_handle>>>(
                            B, A, st.naux, d_spans.get(), d_chunk_ribfs.get(), st.d_full_metric.get(), d_L_chunk.get());
                        CHECK_CUDA(cudaGetLastError());
                        h_L_ptrs.resize(B);
                        for (int b = 0; b < B; ++b) h_L_ptrs[b] = d_L_chunk.get() + static_cast<size_t>(b) * aa_stride;
                        CHECK_CUDA(cudaMemcpyAsync(d_L_ptrs.get(), h_L_ptrs.data(), B * sizeof(double*),
                                                   cudaMemcpyHostToDevice, stream_handle));
                        CHECK_CUSOLVER(cusolverDnDpotrfBatched(
                            cusolver_handle, CUBLAS_FILL_MODE_LOWER, A, d_L_ptrs.get(), A, d_potrf_info.get(), B));
                        CHECK_CUDA(cudaMemcpyAsync(h_potrf_info.data(), d_potrf_info.get(), B * sizeof(int),
                                                   cudaMemcpyDeviceToHost, stream_handle));
                        CHECK_CUDA(cudaStreamSynchronize(stream_handle));
                    }

                    // 3. Per-triplet qij+qia gather, L^{-1} / J^{-1/2} solve -> Zv, K_ooov, K_vv.
                    for (int b = 0; b < B; ++b) {
                        const int s = born[bpos + b];
                        const int ijk = tmetas[sb_beg + s].ijk;
                        auto& sl = sb_slots[s];
                        int i, j, k;
                        std::tie(i, j, k) = args.ijk_to_i_j_k[ijk];
                        const auto& ribfs = args.lmotriplet_to_ribfs[ijk];
                        const auto& lmos = args.lmotriplet_to_lmos[ijk];
                        const auto& paos = args.lmotriplet_to_paos[ijk];
                        const int naux_u = static_cast<int>(ribfs.size());
                        const int nlmo_u = static_cast<int>(lmos.size());
                        const int npao_u = static_cast<int>(paos.size());
                        const int ntno_u = args.n_tno[ijk];
                        const int L3_u = 3 * nlmo_u;
                        const int T3_u = 3 * ntno_u;

                        double* d_L_b = d_L_chunk.get() + static_cast<size_t>(b) * aa_stride;
                        bool use_eig = false;
                        TriplesMetricFallbackFactor fb;
                        if (h_potrf_info[b] != 0) {
                            ++direct_potrf_fallbacks;
                            fb = triples_solve_metric_host_fallback(ribfs, st.full_metric_host, A, force_potrf_fb);
                            if (!fb.is_eig) {
                                CHECK_CUDA(cudaMemcpyAsync(d_L_b, fb.L_padded.data(), aa_stride * sizeof(double),
                                                           cudaMemcpyHostToDevice, stream_handle));
                            } else {
                                use_eig = true;
                            }
                        }

                        const size_t qo_el = static_cast<size_t>(naux_u) * static_cast<size_t>(L3_u);
                        const size_t yv_el = static_cast<size_t>(naux_u) * static_cast<size_t>(T3_u);
                        if (qo_el > 0) ensure_sync(d_qo_one, qo_el, "T0 dir qo_one");
                        ensure_sync(d_Yv_one, yv_el, "T0 dir Yv_one");

                        if (st.df_oq_on_gpu) {
                            const int* d_ribfs_b = d_chunk_ribfs.get() + h_spans[b].ribf_off;
                            const int* d_lmos_b = d_chunk_lmos.get() + h_lmo_off[b];
                            const int* d_paos_b = d_chunk_paos.get() + h_pao_off[b];
                            triples_gather_qij_qia_kernel<<<static_cast<unsigned int>(naux_u), 128, 0, stream_handle>>>(
                                i, j, k, naux_u, nlmo_u, nlmo_u, npao_u, st.naocc, st.nbf,
                                d_ribfs_b, d_lmos_b, d_paos_b,
                                st.d_q_to_center.get(), st.d_atom_nlmo.get(), st.d_atom_npao.get(),
                                st.d_atom_lmo_dense.get(), st.d_atom_pao_dense.get(),
                                st.d_qij_off.get(), st.d_qia_off.get(), st.d_qij_data.get(), st.d_qia_data.get(),
                                (nlmo_u > 0) ? d_qo_one.get() : nullptr, d_q_3v_pao.get());
                            CHECK_CUDA(cudaGetLastError());
                        } else {
                            const size_t iv_el = static_cast<size_t>(naux_u) * static_cast<size_t>(npao_u);
                            h_stage_q.ensure(qo_el + 3 * iv_el, "T0 dir host stage q");
                            double* h_qo = h_stage_q.get();
                            double* h_iv = h_qo + qo_el;
                            double* h_jv = h_iv + iv_el;
                            double* h_kv = h_jv + iv_el;
#pragma omp parallel for schedule(static) if (naux_u >= 64)
                            for (int ql = 0; ql < naux_u; ++ql) {
                                const int q = ribfs[ql];
                                const int c = st.q_to_center[q];
                                const auto& ld = args.riatom_to_lmos_ext_dense[c];
                                const auto& pd = args.riatom_to_paos_ext_dense[c];
                                const int iq = ld[i], jq = ld[j], kq = ld[k];
                                const double* const* qij_q = args.qij[q]->pointer();
                                const double* const* qia_q = args.qia[q]->pointer();
                                if (nlmo_u > 0) {
                                    double* qr = h_qo + static_cast<size_t>(ql) * static_cast<size_t>(L3_u);
                                    for (int l = 0; l < nlmo_u; ++l) {
                                        const int lq = ld[lmos[l]];
                                        qr[l] = qij_q[iq][lq];
                                        qr[static_cast<size_t>(nlmo_u) + l] = qij_q[jq][lq];
                                        qr[2 * static_cast<size_t>(nlmo_u) + l] = qij_q[kq][lq];
                                    }
                                }
                                for (int u = 0; u < npao_u; ++u) {
                                    const int uq = pd[paos[u]];
                                    h_iv[static_cast<size_t>(ql) * npao_u + u] = qia_q[iq][uq];
                                    h_jv[static_cast<size_t>(ql) * npao_u + u] = qia_q[jq][uq];
                                    h_kv[static_cast<size_t>(ql) * npao_u + u] = qia_q[kq][uq];
                                }
                            }
                            if (qo_el > 0) {
                                CHECK_CUDA(cudaMemcpyAsync(d_qo_one.get(), h_qo, qo_el * sizeof(double),
                                                           cudaMemcpyHostToDevice, stream_handle));
                            }
                            CHECK_CUDA(cudaMemcpyAsync(d_q_3v_pao.get(), h_iv, 3 * iv_el * sizeof(double),
                                                       cudaMemcpyHostToDevice, stream_handle));
                            CHECK_CUDA(cudaStreamSynchronize(stream_handle));
                        }

                        // Yv[naux_u, 3*ntno_u] = q_3v_pao * X_tno
                        CHECK_CUBLAS(cublasDgemmStridedBatched(
                            cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N,
                            ntno_u, naux_u, npao_u, &one,
                            t_x_ptrs[ijk], ntno_u, 0LL,
                            d_q_3v_pao.get(), npao_u, static_cast<long long>(naux_u) * npao_u,
                            &zero, d_Yv_one.get(), T3_u, static_cast<long long>(ntno_u), 3));

                        if (!use_eig) {
                            if (nlmo_u > 0) {
                                CHECK_CUBLAS(cublasDtrsm(
                                    cublas_handle, CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_T, CUBLAS_DIAG_NON_UNIT,
                                    L3_u, naux_u, &one, d_L_b, A, d_qo_one.get(), L3_u));
                            }
                            CHECK_CUBLAS(cublasDtrsm(
                                cublas_handle, CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_T, CUBLAS_DIAG_NON_UNIT,
                                T3_u, naux_u, &one, d_L_b, A, d_Yv_one.get(), T3_u));
                            CHECK_CUDA(cudaMemcpyAsync(sl.d_Zv, d_Yv_one.get(), yv_el * sizeof(double),
                                                       cudaMemcpyDeviceToDevice, stream_handle));
                            CHECK_CUBLAS(cublasDtrsm(
                                cublas_handle, CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT,
                                T3_u, naux_u, &one, d_L_b, A, sl.d_Zv, T3_u));
                        } else {
                            const size_t n2 = static_cast<size_t>(naux_u) * static_cast<size_t>(naux_u);
                            ensure_sync(d_J_eig_op, n2, "T0 dir J_eig_op");
                            ensure_sync(d_eig_tmp, std::max(qo_el, yv_el), "T0 dir eig_tmp");
                            CHECK_CUDA(cudaMemcpyAsync(d_J_eig_op.get(), fb.J_mhalf.data(), n2 * sizeof(double),
                                                       cudaMemcpyHostToDevice, stream_handle));
                            if (nlmo_u > 0) {
                                CHECK_CUBLAS(cublasDgemm(
                                    cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N,
                                    L3_u, naux_u, naux_u, &one, d_qo_one.get(), L3_u, d_J_eig_op.get(), naux_u,
                                    &zero, d_eig_tmp.get(), L3_u));
                                CHECK_CUDA(cudaMemcpyAsync(d_qo_one.get(), d_eig_tmp.get(), qo_el * sizeof(double),
                                                           cudaMemcpyDeviceToDevice, stream_handle));
                            }
                            CHECK_CUBLAS(cublasDgemm(
                                cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N,
                                T3_u, naux_u, naux_u, &one, d_Yv_one.get(), T3_u, d_J_eig_op.get(), naux_u,
                                &zero, d_eig_tmp.get(), T3_u));
                            CHECK_CUDA(cudaMemcpyAsync(d_Yv_one.get(), d_eig_tmp.get(), yv_el * sizeof(double),
                                                       cudaMemcpyDeviceToDevice, stream_handle));
                            CHECK_CUBLAS(cublasDgemm(
                                cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N,
                                T3_u, naux_u, naux_u, &one, d_Yv_one.get(), T3_u, d_J_eig_op.get(), naux_u,
                                &zero, sl.d_Zv, T3_u));
                        }

                        if (nlmo_u > 0) {
                            CHECK_CUBLAS(cublasDgemm(
                                cublas_handle, CUBLAS_OP_N, CUBLAS_OP_T,
                                T3_u, L3_u, naux_u, &one,
                                d_Yv_one.get(), T3_u, d_qo_one.get(), L3_u,
                                &zero, sl.d_K_ooov, T3_u));
                        }
                        CHECK_CUBLAS(cublasDgemm(
                            cublas_handle, CUBLAS_OP_N, CUBLAS_OP_T,
                            T3_u, T3_u, naux_u, &one,
                            d_Yv_one.get(), T3_u, d_Yv_one.get(), T3_u,
                            &zero, sl.d_K_vv, T3_u));
                    }

                    // 4. Batched PNO->TNO projection directly into each triplet's sl.d_T_rk, sl.d_T_l, sl.d_T1.
                    int p_start = 0;
                    while (p_start < B) {
                        h_chunk_stack_spans.clear();
                        h_dir_t2_recs.clear();
                        h_dir_t1_recs.clear();
                        size_t tot_m_el = 0, tot_s_el = 0, tot_tmp_el = 0;
                        int p_end = p_start;
                        while (p_end < B) {
                            const int pb = p_end - p_start;
                            const int s = born[bpos + p_end];
                            const int ijk = tmetas[sb_beg + s].ijk;
                            auto& sl = sb_slots[s];
                            int i, j, k;
                            std::tie(i, j, k) = args.ijk_to_i_j_k[ijk];
                            const auto& lmos = args.lmotriplet_to_lmos[ijk];
                            const int nlmo_u = static_cast<int>(lmos.size());
                            const int npao_u = static_cast<int>(args.lmotriplet_to_paos[ijk].size());
                            const int ntno_u = args.n_tno[ijk];
                            const size_t ntno2 = static_cast<size_t>(ntno_u) * static_cast<size_t>(ntno_u);

                            u_list.clear();
                            auto reg_pair = [&](int p_idx) -> int {
                                const int u = st.pair_to_upair[p_idx];
                                if (u_seen[u] == -1) {
                                    u_seen[u] = static_cast<int>(u_list.size());
                                    u_list.push_back(u);
                                }
                                return u_seen[u];
                            };
                            const int perms[6][3] = {{i, j, k}, {i, k, j}, {j, i, k}, {j, k, i}, {k, i, j}, {k, j, i}};
                            int perm_rk[6];
                            for (int pi = 0; pi < 6; ++pi) {
                                perm_rk[pi] = st.i_j_to_ij[perms[pi][2]][perms[pi][1]];
                                reg_pair(perm_rk[pi]);
                            }
                            const int lead_lmos[3] = {i, j, k};
                            for (int g = 0; g < 3; ++g) {
                                for (int l_loc = 0; l_loc < nlmo_u; ++l_loc) {
                                    reg_pair(st.i_j_to_ij[lead_lmos[g]][lmos[l_loc]]);
                                }
                            }
                            const int ii_p = st.i_j_to_ij[i][i];
                            const int jj_p = st.i_j_to_ij[j][j];
                            const int kk_p = st.i_j_to_ij[k][k];
                            reg_pair(ii_p);
                            reg_pair(jj_p);
                            reg_pair(kk_p);

                            int sum_npno = 0;
                            for (int u : u_list) sum_npno += st.u_npno[u];
                            const size_t add_m = st.g_pno_on_gpu ? (static_cast<size_t>(sum_npno) * npao_u) : 0;
                            const size_t add_s = static_cast<size_t>(sum_npno) * ntno_u;
                            size_t add_tmp = 0;
                            for (int pi = 0; pi < 6; ++pi) {
                                add_tmp += static_cast<size_t>(ntno_u) * st.u_npno[st.pair_to_upair[perm_rk[pi]]];
                            }
                            for (int g = 0; g < 3; ++g) {
                                for (int l_loc = 0; l_loc < nlmo_u; ++l_loc) {
                                    add_tmp += static_cast<size_t>(ntno_u) *
                                               st.u_npno[st.pair_to_upair[st.i_j_to_ij[lead_lmos[g]][lmos[l_loc]]]];
                                }
                            }
                            const size_t try_bytes = (tot_m_el + add_m + tot_s_el + add_s + tot_tmp_el + add_tmp) * sizeof(double);
                            if (pb > 0 && try_bytes > proj_cap) {
                                for (int u : u_list) u_seen[u] = -1;
                                break;
                            }

                            pb_m_off[pb] = tot_m_el;
                            pb_s_off[pb] = tot_s_el;
                            pb_sum_npno[pb] = sum_npno;

                            auto& precs = pb_pairs[pb];
                            precs.resize(u_list.size());
                            int r_cur = 0;
                            for (size_t ui = 0; ui < u_list.size(); ++ui) {
                                const int u = u_list[ui];
                                const int np = st.u_npno[u];
                                precs[ui] = {u, r_cur, np};
                                if (st.g_pno_on_gpu && np > 0) {
                                    h_chunk_stack_spans.push_back({
                                        st.u_g_off[u],
                                        tot_m_el + static_cast<size_t>(r_cur) * npao_u,
                                        h_pao_off[p_end],
                                        npao_u,
                                        np,
                                    });
                                }
                                r_cur += np;
                            }

                            auto add_t2 = [&](int pair_idx, double* dst_ptr) {
                                const int u = st.pair_to_upair[pair_idx];
                                const int ui = u_seen[u];
                                const int np = st.u_npno[u];
                                if (np == 0) return;  // cohort buffer already zeroed!
                                h_dir_t2_recs.push_back({
                                    tot_s_el + static_cast<size_t>(precs[ui].row_off) * ntno_u,
                                    pair_idx, np, ntno_u, dst_ptr, tot_tmp_el,
                                });
                                tot_tmp_el += static_cast<size_t>(ntno_u) * np;
                            };
                            for (int pi = 0; pi < 6; ++pi) {
                                add_t2(perm_rk[pi], sl.d_T_rk + static_cast<size_t>(pi) * ntno2);
                            }
                            for (int g = 0; g < 3; ++g) {
                                for (int l_loc = 0; l_loc < nlmo_u; ++l_loc) {
                                    add_t2(st.i_j_to_ij[lead_lmos[g]][lmos[l_loc]],
                                           sl.d_T_l + (static_cast<size_t>(g) * nlmo_u + l_loc) * ntno2);
                                }
                            }
                            const int diag_pairs[3] = {ii_p, jj_p, kk_p};
                            const int diag_lmos[3] = {i, j, k};
                            for (int g = 0; g < 3; ++g) {
                                const int u = st.pair_to_upair[diag_pairs[g]];
                                const int ui = u_seen[u];
                                const int np = st.u_npno[u];
                                if (np > 0) {
                                    h_dir_t1_recs.push_back({
                                        tot_s_el + static_cast<size_t>(precs[ui].row_off) * ntno_u,
                                        diag_lmos[g], np, ntno_u, sl.d_T1 + static_cast<size_t>(g) * ntno_u,
                                    });
                                }
                            }

                            for (int u : u_list) u_seen[u] = -1;
                            tot_m_el += add_m;
                            tot_s_el += add_s;
                            ++p_end;
                        }
                        const int B_proj = p_end - p_start;
                        ensure_sync(d_S_stack_chunk, std::max<size_t>(1, tot_s_el), "T0 dir S_stack");
                        ensure_sync(d_proj_tmp, std::max<size_t>(1, tot_tmp_el), "T0 dir proj_tmp");

                        if (tot_s_el > 0) {
                            if (st.g_pno_on_gpu) {
                                const int n_sp = static_cast<int>(h_chunk_stack_spans.size());
                                ensure_sync(d_chunk_stack_spans, std::max<size_t>(1, h_chunk_stack_spans.size()), "T0 dir stack_spans");
                                ensure_sync(d_M_stack_chunk, std::max<size_t>(1, tot_m_el), "T0 dir M_stack");
                                if (n_sp > 0) {
                                    CHECK_CUDA(cudaMemcpyAsync(d_chunk_stack_spans.get(), h_chunk_stack_spans.data(),
                                                               n_sp * sizeof(TriplesChunkStackSpan), cudaMemcpyHostToDevice, stream_handle));
                                    triples_gather_g_stack_chunk_kernel<<<static_cast<unsigned int>(n_sp), 256, 0, stream_handle>>>(
                                        n_sp, st.nbf, d_chunk_stack_spans.get(), d_chunk_paos.get(), st.d_G_pno.get(), d_M_stack_chunk.get());
                                    CHECK_CUDA(cudaGetLastError());
                                }
                                h_s_stack_ops.clear();
                                h_s_stack_ops.reserve(B_proj);
                                for (int pb = 0; pb < B_proj; ++pb) {
                                    if (pb_sum_npno[pb] <= 0) continue;
                                    const int ijk = tmetas[sb_beg + born[bpos + p_start + pb]].ijk;
                                    const int npao_u = static_cast<int>(args.lmotriplet_to_paos[ijk].size());
                                    const int ntno_u = args.n_tno[ijk];
                                    h_s_stack_ops.push_back({
                                        CUBLAS_OP_N, CUBLAS_OP_N,
                                        ntno_u, pb_sum_npno[pb], npao_u,
                                        ntno_u, npao_u, ntno_u,
                                        1.0, 0.0,
                                        t_x_ptrs[ijk],
                                        d_M_stack_chunk.get() + pb_m_off[pb],
                                        d_S_stack_chunk.get() + pb_s_off[pb],
                                    });
                                }
                                grp_s_stack.run(h_s_stack_ops, stream_handle);
                            } else {
                                for (int pb = 0; pb < B_proj; ++pb) {
                                    const int b_cur = p_start + pb;
                                    const int ijk = tmetas[sb_beg + born[bpos + b_cur]].ijk;
                                    const int npao_u = static_cast<int>(args.lmotriplet_to_paos[ijk].size());
                                    const int ntno_u = args.n_tno[ijk];
                                    const int* d_paos_b = d_chunk_paos.get() + h_pao_off[b_cur];
                                    const double* d_X_tno = t_x_ptrs[ijk];
                                    for (const auto& pr : pb_pairs[pb]) {
                                        const int np = pr.np;
                                        const int npa_u = static_cast<int>(st.u_paos[pr.u].size());
                                        if (np == 0 || npa_u == 0) continue;
                                        ensure_sync(d_fb_paos_u, npa_u, "T0 dir fb paos_u");
                                        ensure_sync(d_fb_s_rect, static_cast<size_t>(npa_u) * npao_u, "T0 dir fb s_rect");
                                        ensure_sync(d_fb_m_pair, static_cast<size_t>(np) * npao_u, "T0 dir fb m_pair");
                                        CHECK_CUDA(cudaMemcpyAsync(d_fb_paos_u.get(), st.u_paos[pr.u].data(),
                                                                   npa_u * sizeof(int), cudaMemcpyHostToDevice, stream_handle));
                                        triples_gather_s_rect_kernel<<<static_cast<unsigned int>(npa_u), 128, 0, stream_handle>>>(
                                            npa_u, npao_u, st.nbf, d_fb_paos_u.get(), d_paos_b, st.d_S_pao.get(), d_fb_s_rect.get());
                                        CHECK_CUDA(cudaGetLastError());
                                        CHECK_CUBLAS(cublasDgemm(cublas_handle, CUBLAS_OP_N, CUBLAS_OP_T, npao_u, np, npa_u, &one,
                                                                 d_fb_s_rect.get(), npao_u, st.d_X_pno.get() + st.u_x_off[pr.u], np,
                                                                 &zero, d_fb_m_pair.get(), npao_u));
                                        CHECK_CUBLAS(cublasDgemm(cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N, ntno_u, np, npao_u, &one,
                                                                 d_X_tno, ntno_u, d_fb_m_pair.get(), npao_u,
                                                                 &zero, d_S_stack_chunk.get() + pb_s_off[pb] + static_cast<size_t>(pr.row_off) * ntno_u, ntno_u));
                                    }
                                }
                            }
                        }

                        if (!h_dir_t2_recs.empty()) {
                            const size_t n_rec = h_dir_t2_recs.size();
                            h_s1.resize(n_rec);
                            h_s2.resize(n_rec);
                            for (size_t ri = 0; ri < n_rec; ++ri) {
                                const auto& rc = h_dir_t2_recs[ri];
                                const double* S_u = d_S_stack_chunk.get() + rc.s_off;
                                const double* T2_p = st.d_T2.get() + st.p_t2_off[rc.pair_idx];
                                double* tp = d_proj_tmp.get() + rc.tmp_off;
                                h_s1[ri] = {CUBLAS_OP_N, CUBLAS_OP_T, rc.np, rc.ntno_u, rc.np, rc.np, rc.ntno_u, rc.np, 1.0, 0.0, T2_p, S_u, tp};
                                h_s2[ri] = {CUBLAS_OP_N, CUBLAS_OP_N, rc.ntno_u, rc.ntno_u, rc.np, rc.ntno_u, rc.np, rc.ntno_u, 1.0, 0.0, S_u, tp, rc.dst_ptr};
                            }
                            grp_s1.run(h_s1, stream_handle);
                            grp_s2.run(h_s2, stream_handle);
                        }
                        if (!h_dir_t1_recs.empty()) {
                            h_t1_ops.resize(h_dir_t1_recs.size());
                            for (size_t ri = 0; ri < h_dir_t1_recs.size(); ++ri) {
                                const auto& rc = h_dir_t1_recs[ri];
                                h_t1_ops[ri] = {
                                    CUBLAS_OP_N, CUBLAS_OP_N,
                                    rc.ntno_u, 1, rc.np,
                                    rc.ntno_u, rc.np, rc.ntno_u,
                                    1.0, 0.0,
                                    d_S_stack_chunk.get() + rc.s_off,
                                    st.d_T1.get() + st.i_t1_off[rc.diag_lmo],
                                    rc.dst_ptr,
                                };
                            }
                            grp_t1.run(h_t1_ops, stream_handle);
                        }
                        p_start = p_end;
                    }
                    CHECK_CUDA(cudaStreamSynchronize(stream_handle));
                    bpos = bend;
                }
                // Release phase-exclusive Cholesky/projection scratch when free VRAM is tight.
                {
                    size_t live_free_b = 0, live_tot_b = 0;
                    if (cuest_common::device_memory(&live_free_b, &live_tot_b) &&
                        live_free_b < std::max<size_t>(2ULL << 30, live_tot_b / 4)) {
                        d_L_chunk.reset();
                        d_M_stack_chunk.reset();
                        d_S_stack_chunk.reset();
                        d_proj_tmp.reset();
                        d_qo_one.reset();
                        d_Yv_one.reset();
                        d_J_eig_op.reset();
                        d_eig_tmp.reset();
                    }
                }
                t_chol_s += secs_since(tbeg0);
            };

            // ---- Callback 2: on_q_slab(slab) — Phase-8B Atom-Shared X_stack on (U_loc, V_up) ----
            auto on_q_slab = [&](const DirectQabSlabView& slab) {
                const int t = slab.tile_id;
                if (slab.n_q <= 0 || sb_active[t].empty()) return;
                auto tq0 = clock::now();

                const int n_u_tile = slab.n_u;
                const int n_v_tile = slab.n_v;
                const int n_v_diag = slab.n_v_diag;

                // Map slab q indices by atom (preserving exact slab order).
                std::vector<int> slab_atoms;
                std::vector<std::vector<int>> atom_slab_ql;
                std::vector<std::vector<int>> atom_slab_qglob;
                for (int ql = 0; ql < slab.n_q; ++ql) {
                    const int q = slab.h_q_indices[ql];
                    h_q_global_to_slab[q] = ql;
                    const int c = st.q_to_center[q];
                    int a_idx = atom_to_slab_idx[c];
                    if (a_idx < 0) {
                        a_idx = static_cast<int>(slab_atoms.size());
                        atom_to_slab_idx[c] = a_idx;
                        slab_atoms.push_back(c);
                        atom_slab_ql.emplace_back();
                        atom_slab_qglob.emplace_back();
                    }
                    atom_slab_ql[a_idx].push_back(ql);
                    atom_slab_qglob[a_idx].push_back(q);
                }
                const int n_sa = static_cast<int>(slab_atoms.size());

                // Find active triplets per slab atom with >= 1 active PAO in U_t ∩ pao_d[c].
                struct SlabAtomCand {
                    int s;
                    int ijk;
                    int nt;
                    int act_u;
                    int act_v;
                    bool has_v;
                    bool contiguous;
                    int q_match_start;
                    std::vector<int> q_pos;
                    uint64_t mask;
                };
                std::vector<std::vector<SlabAtomCand>> atom_cands(n_sa);
                std::vector<int> seen_sa(n_sa, -1);
                for (int s : sb_active[t]) {
                    const int ijk = tmetas[sb_beg + s].ijk;
                    const int nt = args.n_tno[ijk];
                    if (nt <= 0 || t_x_ptrs[ijk] == nullptr) continue;
                    const auto& paos_s = args.lmotriplet_to_paos[ijk];
                    const auto& ribfs_s = args.lmotriplet_to_ribfs[ijk];
                    const int nf_s = static_cast<int>(ribfs_s.size());

                    int qp = 0;
                    while (qp < nf_s) {
                        const int c = st.q_to_center[ribfs_s[qp]];
                        const int q_run_beg = qp;
                        while (qp < nf_s && st.q_to_center[ribfs_s[qp]] == c) ++qp;
                        const int a_idx = atom_to_slab_idx[c];
                        if (a_idx < 0 || seen_sa[a_idx] == s) continue;
                        seen_sa[a_idx] = s;

                        const auto& pao_d = args.riatom_to_paos_ext_dense[c];
                        int act_u = 0;
                        int act_v = 0;
                        for (int u : paos_s) {
                            if (pao_d[u] < 0) continue;
                            if (h_pao_to_u_tile[u] >= 0) {
                                ++act_u;
                            } else if (h_pao_to_v_tile[u] >= n_v_diag) {
                                ++act_v;
                            }
                        }
                        if (act_u == 0) continue;
                        const bool has_v = (act_v > 0);

                        const auto& sqg = atom_slab_qglob[a_idx];
                        const int nqc = static_cast<int>(sqg.size());
                        bool contig = false;
                        int q_match_start = -1;
                        if (qp - q_run_beg >= nqc) {
                            for (int r = q_run_beg; r <= qp - nqc; ++r) {
                                if (ribfs_s[r] == sqg[0]) {
                                    if (std::equal(sqg.begin(), sqg.end(), ribfs_s.begin() + r)) {
                                        contig = true;
                                        q_match_start = r;
                                    }
                                    break;
                                }
                            }
                        }
                        std::vector<int> q_pos;
                        if (!contig) {
                            q_pos.assign(nqc, -1);
                            bool any_q = false;
                            for (int r = 0; r < nf_s; ++r) {
                                const int q = ribfs_s[r];
                                if (st.q_to_center[q] != c) continue;
                                const int sl = h_q_global_to_slab[q];
                                if (sl < 0) continue;
                                for (int m = 0; m < nqc; ++m) {
                                    if (atom_slab_ql[a_idx][m] == sl) {
                                        q_pos[m] = r;
                                        any_q = true;
                                        break;
                                    }
                                }
                            }
                            if (!any_q) continue;
                        }
                        atom_cands[a_idx].push_back(
                            {s, ijk, nt, act_u, act_v, has_v, contig, q_match_start, std::move(q_pos), t_pao_mask[ijk]});
                    }
                }

                // Greedy Phase-8B roofline grouping per atom into DirectAtomSubGroups.
                struct DirectAtomSubGroup {
                    int a_idx;
                    int atom_c;
                    int n_q_c;
                    std::vector<int> u_glob;
                    std::vector<int> u_tile;
                    std::vector<int> v_glob;
                    std::vector<int> v_tile;
                    std::vector<int> s_list;
                    std::vector<int> col_off_list;
                    std::vector<uint8_t> has_v_list;
                    std::vector<uint8_t> contig_list;
                    std::vector<int> q_match_list;
                    std::vector<std::vector<int>> q_pos_list;
                    int N_G = 0;
                    size_t sum_nt2 = 0;
                    size_t sum_nt2_v = 0;
                    size_t per_q_el = 0;
                    size_t x_el = 0;
                    int q_cur = 0;
                };
                std::vector<DirectAtomSubGroup> atom_groups;
                atom_groups.reserve(static_cast<size_t>(n_sa) * 2);

                size_t wave_budget = direct_scratch_budget;
                {
                    size_t live_free_b = 0, live_tot_b = 0;
                    if (cuest_common::device_memory(&live_free_b, &live_tot_b)) {
                        const size_t wave_held =
                            (d_X_U_stack.capacity() + d_X_V_stack.capacity() + d_R_diag.capacity() +
                             d_R_up.capacity() + d_Y_diag.capacity() + d_Y_up.capacity() +
                             d_dQ_vv.capacity() + d_M_up.capacity() + d_zv_nc.capacity()) *
                            sizeof(double);
                        const size_t wave_headroom = std::min<size_t>(512ULL << 20, live_tot_b / 16);
                        const size_t avail_wave = (live_free_b + wave_held > wave_headroom)
                                                      ? (live_free_b + wave_held - wave_headroom)
                                                      : (32ULL << 20);
                        wave_budget = std::max<size_t>(16ULL << 20, std::min(direct_scratch_budget, (avail_wave * 3) / 4));
                    }
                }
                const size_t max_per_q_bytes = std::max<size_t>(4ULL << 20, wave_budget / 4);
                const size_t max_x_bytes = std::max<size_t>(2ULL << 20, wave_budget / 8);

                auto next_mark = [&]() -> int {
                    if (pao_mark_tag >= 2000000000) {
                        std::fill(pao_mark.begin(), pao_mark.end(), -1);
                        pao_mark_tag = 0;
                    }
                    return ++pao_mark_tag;
                };
                auto roofline_cost = [](double m_u, double m_v, double n_g) -> double {
                    const double ramp = std::min(1.0, n_g / 512.0);
                    const double n_eff = 32.0 + 30.0 * ramp;
                    return (m_u * (m_u + m_v)) * (3.0 + std::max(1.0, n_g / n_eff));
                };

                std::vector<uint8_t> cand_used;
                for (int a_idx = 0; a_idx < n_sa; ++a_idx) {
                    auto& cands = atom_cands[a_idx];
                    if (cands.empty()) continue;
                    const int c = slab_atoms[a_idx];
                    const int n_q_c = static_cast<int>(atom_slab_ql[a_idx].size());
                    const auto& pao_d = args.riatom_to_paos_ext_dense[c];
                    const int n_cands = static_cast<int>(cands.size());
                    cand_used.assign(n_cands, 0);
                    int n_rem = n_cands;

                    while (n_rem > 0) {
                        int seed = -1;
                        for (int ci = 0; ci < n_cands; ++ci) {
                            if (cand_used[ci]) continue;
                            if (seed < 0 || cands[ci].act_u < cands[seed].act_u) seed = ci;
                        }
                        DirectAtomSubGroup cur;
                        cur.a_idx = a_idx;
                        cur.atom_c = c;
                        cur.n_q_c = n_q_c;
                        const int tag_u = next_mark();
                        const int tag_v = next_mark();
                        double cur_sum_act2 = 0.0;
                        uint64_t cur_mask = 0ULL;

                        auto add_cand = [&](int ci) {
                            auto& cd = cands[ci];
                            const auto& paos_s = args.lmotriplet_to_paos[cd.ijk];
                            for (int u : paos_s) {
                                if (pao_d[u] < 0) continue;
                                if (h_pao_to_u_tile[u] >= 0) {
                                    if (pao_mark[u] != tag_u) {
                                        pao_mark[u] = tag_u;
                                        cur.u_glob.push_back(u);
                                    }
                                } else if (h_pao_to_v_tile[u] >= n_v_diag) {
                                    if (pao_mark[u] != tag_v) {
                                        pao_mark[u] = tag_v;
                                        cur.v_glob.push_back(u);
                                    }
                                }
                            }
                            cur.s_list.push_back(cd.s);
                            cur.col_off_list.push_back(cur.N_G);
                            cur.has_v_list.push_back(cd.has_v ? 1 : 0);
                            cur.contig_list.push_back(cd.contiguous ? 1 : 0);
                            cur.q_match_list.push_back(cd.q_match_start);
                            cur.q_pos_list.push_back(std::move(cd.q_pos));
                            cur.N_G += cd.nt;
                            const size_t nt2 = static_cast<size_t>(cd.nt) * static_cast<size_t>(cd.nt);
                            cur.sum_nt2 += nt2;
                            if (cd.has_v) cur.sum_nt2_v += nt2;
                            cur_sum_act2 += static_cast<double>(cd.act_u) * static_cast<double>(cd.act_u);
                            cur_mask |= cd.mask;
                            cand_used[ci] = 1;
                            --n_rem;
                        };

                        add_cand(seed);

                        while (n_rem > 0) {
                            int best = -1;
                            int best_nb = 100;
                            for (int ci = 0; ci < n_cands; ++ci) {
                                if (cand_used[ci]) continue;
                                const int nb = __builtin_popcountll(cands[ci].mask & ~cur_mask);
                                if (best < 0 || nb < best_nb ||
                                    (nb == best_nb && cands[ci].act_u < cands[best].act_u)) {
                                    best = ci;
                                    best_nb = nb;
                                }
                            }
                            const auto& cd = cands[best];
                            const auto& paos_s = args.lmotriplet_to_paos[cd.ijk];
                            int add_u = 0, add_v = 0;
                            for (int u : paos_s) {
                                if (pao_d[u] < 0) continue;
                                if (h_pao_to_u_tile[u] >= 0) {
                                    if (pao_mark[u] != tag_u) ++add_u;
                                } else if (h_pao_to_v_tile[u] >= n_v_diag) {
                                    if (pao_mark[u] != tag_v) ++add_v;
                                }
                            }
                            const size_t new_mU = cur.u_glob.size() + static_cast<size_t>(add_u);
                            const size_t new_mV = cur.v_glob.size() + static_cast<size_t>(add_v);
                            const size_t new_NG = static_cast<size_t>(cur.N_G) + static_cast<size_t>(cd.nt);
                            const size_t cd_nt2 = static_cast<size_t>(cd.nt) * static_cast<size_t>(cd.nt);
                            const size_t new_sum_nt2 = cur.sum_nt2 + cd_nt2;
                            const size_t new_sum_nt2_v = cur.sum_nt2_v + (cd.has_v ? cd_nt2 : 0);
                            const size_t new_x_bytes = (new_mU + new_mV) * new_NG * sizeof(double);
                            const size_t new_per_q_bytes =
                                (new_mU * new_mU + new_mU * new_mV + (new_mV > 0 ? 2 : 1) * new_mU * new_NG +
                                 new_sum_nt2 + new_sum_nt2_v) *
                                sizeof(double);
                            const double new_avg_act2 =
                                (cur_sum_act2 + static_cast<double>(cd.act_u) * static_cast<double>(cd.act_u)) /
                                static_cast<double>(cur.s_list.size() + 1);
                            if (new_per_q_bytes > max_per_q_bytes || new_x_bytes > max_x_bytes ||
                                static_cast<double>(new_mU) * static_cast<double>(new_mU) > 2.2 * new_avg_act2) {
                                break;
                            }
                            const double c_merged =
                                roofline_cost(static_cast<double>(new_mU), static_cast<double>(new_mV), static_cast<double>(new_NG));
                            const double c_sep =
                                roofline_cost(static_cast<double>(cur.u_glob.size()), static_cast<double>(cur.v_glob.size()),
                                              static_cast<double>(cur.N_G)) +
                                roofline_cost(static_cast<double>(cd.act_u), static_cast<double>(cd.act_v), static_cast<double>(cd.nt));
                            if (c_merged >= c_sep) break;
                            add_cand(best);
                        }

                        if (!cur.s_list.empty() && !cur.u_glob.empty()) {
                            std::sort(cur.u_glob.begin(), cur.u_glob.end());
                            cur.u_tile.resize(cur.u_glob.size());
                            for (size_t i = 0; i < cur.u_glob.size(); ++i) cur.u_tile[i] = h_pao_to_u_tile[cur.u_glob[i]];
                            std::sort(cur.v_glob.begin(), cur.v_glob.end());
                            cur.v_tile.resize(cur.v_glob.size());
                            for (size_t i = 0; i < cur.v_glob.size(); ++i) cur.v_tile[i] = h_pao_to_v_tile[cur.v_glob[i]];

                            const size_t mU = cur.u_glob.size();
                            const size_t mV = cur.v_glob.size();
                            cur.x_el = (mU + mV) * static_cast<size_t>(cur.N_G);
                            cur.per_q_el = mU * mU + mU * mV + (mV > 0 ? 2 : 1) * mU * static_cast<size_t>(cur.N_G) +
                                           cur.sum_nt2 + cur.sum_nt2_v;
                            atom_grp_cnt++;
                            atom_grp_triplets += cur.s_list.size();
                            const double avg_act2 = cur_sum_act2 / static_cast<double>(cur.s_list.size());
                            if (avg_act2 > 0.0) {
                                atom_grp_exp_sum += (static_cast<double>(mU) * static_cast<double>(mU)) / avg_act2;
                            }
                            atom_groups.push_back(std::move(cur));
                        }
                    }
                }

                // Wave loop over DirectAtomSubGroups (packed into direct_scratch_budget, qb_c <= 256 per wave).
                const size_t n_ag = atom_groups.size();
                size_t ag_start = 0;
                std::vector<TriplesDirectRAtomGroup> h_dir_r_groups;
                std::vector<int> h_dir_q_sl, h_dir_u_t, h_dir_v_t;
                std::vector<TriplesSymAddItem> h_sym_items;

                while (ag_start < n_ag) {
                    while (ag_start < n_ag && atom_groups[ag_start].q_cur >= atom_groups[ag_start].n_q_c) {
                        ++ag_start;
                    }
                    if (ag_start >= n_ag) break;

                    struct DirWaveSlice {
                        size_t gi;
                        int q0_c;
                        int qb_c;
                    };
                    std::vector<DirWaveSlice> w_slices;
                    size_t used_b = 0;
                    size_t w_xU = 0, w_xV = 0, w_rdiag = 0, w_rup = 0, w_ydiag = 0, w_yup = 0, w_dqvv = 0, w_mup = 0, w_zv_nc = 0;
                    size_t tot_members = 0;
                    int max_mU = 0, max_qb = 0;

                    for (size_t gi = ag_start; gi < n_ag; ++gi) {
                        auto& G = atom_groups[gi];
                        const int rq = G.n_q_c - G.q_cur;
                        if (rq <= 0) continue;
                        const size_t x_b = G.x_el * sizeof(double);
                        const size_t pq_b = std::max<size_t>(1, G.per_q_el * sizeof(double));
                        if (!w_slices.empty()) {
                            if (used_b + x_b + pq_b > wave_budget) break;
                            if (w_slices.size() >= 32768 || tot_members + G.s_list.size() > 32768) break;
                        }
                        const size_t avail_b = (wave_budget > used_b + x_b) ? (wave_budget - used_b - x_b) : 0;
                        const int take = static_cast<int>(std::min<size_t>(
                            static_cast<size_t>(std::min(rq, 256)),
                            std::max<size_t>(1, avail_b / pq_b)));
                        w_slices.push_back({gi, G.q_cur, take});
                        const size_t mU = G.u_glob.size();
                        const size_t mV = G.v_glob.size();
                        w_xU += mU * static_cast<size_t>(G.N_G);
                        w_xV += mV * static_cast<size_t>(G.N_G);
                        w_rdiag += static_cast<size_t>(take) * mU * mU;
                        w_rup += static_cast<size_t>(take) * mU * mV;
                        w_ydiag += static_cast<size_t>(take) * mU * static_cast<size_t>(G.N_G);
                        if (mV > 0) w_yup += static_cast<size_t>(take) * mU * static_cast<size_t>(G.N_G);
                        w_dqvv += static_cast<size_t>(take) * G.sum_nt2;
                        w_mup += static_cast<size_t>(take) * G.sum_nt2_v;
                        for (size_t mi = 0; mi < G.s_list.size(); ++mi) {
                            if (!G.contig_list[mi]) {
                                const int nt_s = args.n_tno[tmetas[sb_beg + G.s_list[mi]].ijk];
                                w_zv_nc += static_cast<size_t>(take) * 3 * static_cast<size_t>(nt_s);
                            }
                        }
                        used_b += x_b + static_cast<size_t>(take) * pq_b;
                        tot_members += G.s_list.size();
                        max_mU = std::max(max_mU, static_cast<int>(mU));
                        max_qb = std::max(max_qb, take);
                        G.q_cur += take;
                        if (take < rq) break;
                    }

                    // Only reset all 9 wave buffers when growing a buffer would push their combined
                    // high-watermark above wave_budget (avoids per-wave cudaFree/cudaMalloc churn).
                    const size_t projected_wave_b =
                        (std::max(d_X_U_stack.capacity(), std::max<size_t>(1, w_xU)) +
                         std::max(d_X_V_stack.capacity(), w_xV) +
                         std::max(d_R_diag.capacity(), std::max<size_t>(1, w_rdiag)) +
                         std::max(d_R_up.capacity(), w_rup) +
                         std::max(d_Y_diag.capacity(), std::max<size_t>(1, w_ydiag)) +
                         std::max(d_Y_up.capacity(), w_yup) +
                         std::max(d_dQ_vv.capacity(), std::max<size_t>(1, w_dqvv)) +
                         std::max(d_M_up.capacity(), w_mup) +
                         std::max(d_zv_nc.capacity(), w_zv_nc)) *
                        sizeof(double);
                    const bool need_wave_grow =
                        (std::max<size_t>(1, w_xU) > d_X_U_stack.capacity()) ||
                        (w_xV > d_X_V_stack.capacity()) ||
                        (std::max<size_t>(1, w_rdiag) > d_R_diag.capacity()) ||
                        (w_rup > d_R_up.capacity()) ||
                        (std::max<size_t>(1, w_ydiag) > d_Y_diag.capacity()) ||
                        (w_yup > d_Y_up.capacity()) ||
                        (std::max<size_t>(1, w_dqvv) > d_dQ_vv.capacity()) ||
                        (w_mup > d_M_up.capacity()) ||
                        (w_zv_nc > d_zv_nc.capacity());
                    if (need_wave_grow && projected_wave_b > wave_budget) {
                        CHECK_CUDA(cudaStreamSynchronize(stream_handle));
                        d_X_U_stack.reset();
                        d_X_V_stack.reset();
                        d_R_diag.reset();
                        d_R_up.reset();
                        d_Y_diag.reset();
                        d_Y_up.reset();
                        d_dQ_vv.reset();
                        d_M_up.reset();
                        d_zv_nc.reset();
                    }

                    // Ensure ALL wave buffers BEFORE forming any device pointers into them!
                    ensure_sync(d_X_U_stack, std::max<size_t>(1, w_xU), "T0 dir X_U_stack");
                    if (w_xV > 0) ensure_sync(d_X_V_stack, w_xV, "T0 dir X_V_stack");
                    ensure_sync(d_R_diag, std::max<size_t>(1, w_rdiag), "T0 dir R_diag");
                    if (w_rup > 0) ensure_sync(d_R_up, w_rup, "T0 dir R_up");
                    ensure_sync(d_Y_diag, std::max<size_t>(1, w_ydiag), "T0 dir Y_diag");
                    if (w_yup > 0) ensure_sync(d_Y_up, w_yup, "T0 dir Y_up");
                    ensure_sync(d_dQ_vv, std::max<size_t>(1, w_dqvv), "T0 dir dQ_vv");
                    if (w_mup > 0) ensure_sync(d_M_up, w_mup, "T0 dir M_up");
                    if (w_zv_nc > 0) ensure_sync(d_zv_nc, w_zv_nc, "T0 dir zv_nc");

                    h_xstack_items.clear();
                    h_xstack_u_map.clear();
                    h_dir_r_groups.clear();
                    h_dir_q_sl.clear();
                    h_dir_u_t.clear();
                    h_dir_v_t.clear();
                    h_vv1_ops.clear();
                    h_vv2_ops.clear();
                    h_sym_items.clear();
                    std::vector<TriplesGrpGemmOp> h_vv1_big;
                    std::vector<int> wave_atoms;
                    h_kvvv_by_atom.clear();

                    struct NcZvGather {
                        const double* src_zv;
                        double* dst_zv;
                        int qb_c;
                        int cols;
                        std::vector<int> row_idx;
                    };
                    std::vector<NcZvGather> nc_zv_tasks;

                    size_t off_xU = 0, off_xV = 0, off_rd = 0, off_ru = 0, off_yd = 0, off_yu = 0, off_dq = 0, off_mu = 0, off_nc = 0;
                    for (const auto& ws : w_slices) {
                        const auto& G = atom_groups[ws.gi];
                        const int c = G.atom_c;
                        const int mU = static_cast<int>(G.u_glob.size());
                        const int mV = static_cast<int>(G.v_glob.size());
                        const int qb_c = ws.qb_c;
                        const int q0_c = ws.q0_c;

                        double* p_xU = d_X_U_stack.get() + off_xU;
                        double* p_xV = (mV > 0) ? (d_X_V_stack.get() + off_xV) : nullptr;
                        double* p_rd = d_R_diag.get() + off_rd;
                        double* p_ru = (mV > 0) ? (d_R_up.get() + off_ru) : nullptr;
                        double* p_yd = d_Y_diag.get() + off_yd;
                        double* p_yu = (mV > 0) ? (d_Y_up.get() + off_yu) : nullptr;
                        double* p_dq_grp = d_dQ_vv.get() + off_dq;
                        double* p_mu_grp = (G.sum_nt2_v > 0) ? (d_M_up.get() + off_mu) : nullptr;

                        int a_slot = atom_wave_slot[c];
                        if (a_slot < 0) {
                            a_slot = static_cast<int>(wave_atoms.size());
                            atom_wave_slot[c] = a_slot;
                            wave_atoms.push_back(c);
                            h_kvvv_by_atom.emplace_back();
                        }
                        auto& kv_atom_ops = h_kvvv_by_atom[a_slot];

                        for (int idx = 0; idx < mU; ++idx) pao_to_ug[G.u_glob[idx]] = idx;
                        for (int idx = 0; idx < mV; ++idx) h_pao_to_vg[G.v_glob[idx]] = idx;

                        const int q_sl_off = static_cast<int>(h_dir_q_sl.size());
                        h_dir_q_sl.insert(h_dir_q_sl.end(),
                                          atom_slab_ql[G.a_idx].begin() + q0_c,
                                          atom_slab_ql[G.a_idx].begin() + q0_c + qb_c);
                        const int u_t_off = static_cast<int>(h_dir_u_t.size());
                        h_dir_u_t.insert(h_dir_u_t.end(), G.u_tile.begin(), G.u_tile.end());
                        const int v_t_off = static_cast<int>(h_dir_v_t.size());
                        if (mV > 0) h_dir_v_t.insert(h_dir_v_t.end(), G.v_tile.begin(), G.v_tile.end());

                        h_dir_r_groups.push_back({q_sl_off, qb_c, u_t_off, mU, v_t_off, mV, p_rd, p_ru});

                        // Diagonal vv1: Y_diag[qb_c, mU, N_G] = R_diag[qb_c*mU, mU] * X_U[mU, N_G]
                        const TriplesGrpGemmOp vv1_d{
                            CUBLAS_OP_N, CUBLAS_OP_N,
                            G.N_G, qb_c * mU, mU,
                            G.N_G, mU, G.N_G,
                            1.0, 0.0,
                            p_xU, p_rd, p_yd,
                        };
                        if (G.N_G >= 512 && qb_c * mU >= 2048) h_vv1_big.push_back(vv1_d);
                        else h_vv1_ops.push_back(vv1_d);

                        // Strict-upper vv1: Y_up[qb_c, mU, N_G] = R_up[qb_c*mU, mV] * X_V[mV, N_G]
                        if (mV > 0) {
                            const TriplesGrpGemmOp vv1_u{
                                CUBLAS_OP_N, CUBLAS_OP_N,
                                G.N_G, qb_c * mU, mV,
                                G.N_G, mV, G.N_G,
                                1.0, 0.0,
                                p_xV, p_ru, p_yu,
                            };
                            if (G.N_G >= 512 && qb_c * mU >= 2048) h_vv1_big.push_back(vv1_u);
                            else h_vv1_ops.push_back(vv1_u);
                        }

                        const size_t y_q_stride = static_cast<size_t>(mU) * static_cast<size_t>(G.N_G);
                        size_t dq_s_off = 0, mu_s_off = 0;
                        for (size_t mi = 0; mi < G.s_list.size(); ++mi) {
                            const int s = G.s_list[mi];
                            const int ijk = tmetas[sb_beg + s].ijk;
                            const auto& paos_s = args.lmotriplet_to_paos[ijk];
                            const int npao_s = static_cast<int>(paos_s.size());
                            const int nt_s = args.n_tno[ijk];
                            const int col_off = G.col_off_list[mi];
                            const size_t nt2 = static_cast<size_t>(nt_s) * static_cast<size_t>(nt_s);
                            const size_t nt3 = nt2 * static_cast<size_t>(nt_s);

                            // Scatter X_U for triplet s.
                            const int u_map_off = static_cast<int>(h_xstack_u_map.size());
                            for (int u : paos_s) h_xstack_u_map.push_back(pao_to_ug[u]);
                            h_xstack_items.push_back({t_x_ptrs[ijk], p_xU, u_map_off, npao_s, nt_s, col_off, G.N_G});

                            // Scatter X_V for triplet s (if it has active strict-upper PAOs).
                            const bool has_v_s = (mV > 0 && G.has_v_list[mi] != 0);
                            if (has_v_s) {
                                const int v_map_off = static_cast<int>(h_xstack_u_map.size());
                                for (int u : paos_s) h_xstack_u_map.push_back(h_pao_to_vg[u]);
                                h_xstack_items.push_back({t_x_ptrs[ijk], p_xV, v_map_off, npao_s, nt_s, col_off, G.N_G});
                            }

                            double* p_dq_s = p_dq_grp + dq_s_off;
                            const double* xU_col = p_xU + static_cast<size_t>(col_off);
                            for (int ql = 0; ql < qb_c; ++ql) {
                                h_vv2_ops.push_back({
                                    CUBLAS_OP_N, CUBLAS_OP_T,
                                    nt_s, nt_s, mU,
                                    G.N_G, G.N_G, nt_s,
                                    1.0, 0.0,
                                    p_yd + static_cast<size_t>(ql) * y_q_stride + static_cast<size_t>(col_off),
                                    xU_col,
                                    p_dq_s + static_cast<size_t>(ql) * nt2,
                                });
                            }
                            if (has_v_s) {
                                double* p_mu_s = p_mu_grp + mu_s_off;
                                for (int ql = 0; ql < qb_c; ++ql) {
                                    h_vv2_ops.push_back({
                                        CUBLAS_OP_N, CUBLAS_OP_T,
                                        nt_s, nt_s, mU,
                                        G.N_G, G.N_G, nt_s,
                                        1.0, 0.0,
                                        p_yu + static_cast<size_t>(ql) * y_q_stride + static_cast<size_t>(col_off),
                                        xU_col,
                                        p_mu_s + static_cast<size_t>(ql) * nt2,
                                    });
                                }
                                h_sym_items.push_back({p_mu_s, p_dq_s, qb_c, nt_s});
                                mu_s_off += static_cast<size_t>(qb_c) * nt2;
                            }

                            const auto& sl = sb_slots[s];
                            const int T3_s = 3 * nt_s;
                            const double* zv_base = nullptr;
                            if (G.contig_list[mi]) {
                                zv_base = sl.d_Zv + static_cast<size_t>(G.q_match_list[mi] + q0_c) * static_cast<size_t>(T3_s);
                            } else {
                                double* dst_nc = d_zv_nc.get() + off_nc;
                                std::vector<int> ridx(G.q_pos_list[mi].begin() + q0_c,
                                                      G.q_pos_list[mi].begin() + q0_c + qb_c);
                                nc_zv_tasks.push_back({sl.d_Zv, dst_nc, qb_c, T3_s, std::move(ridx)});
                                zv_base = dst_nc;
                                off_nc += static_cast<size_t>(qb_c) * static_cast<size_t>(T3_s);
                            }
                            for (int g = 0; g < 3; ++g) {
                                kv_atom_ops.push_back({
                                    CUBLAS_OP_N, CUBLAS_OP_T,
                                    static_cast<int>(nt2), nt_s, qb_c,
                                    static_cast<int>(nt2), T3_s, static_cast<int>(nt2),
                                    1.0, 1.0,
                                    p_dq_s,
                                    zv_base + static_cast<size_t>(g) * static_cast<size_t>(nt_s),
                                    sl.d_K_3vvv + static_cast<size_t>(g) * nt3,
                                });
                            }
                            dq_s_off += static_cast<size_t>(qb_c) * nt2;
                        }

                        for (int idx = 0; idx < mU; ++idx) pao_to_ug[G.u_glob[idx]] = -1;
                        for (int idx = 0; idx < mV; ++idx) h_pao_to_vg[G.v_glob[idx]] = -1;

                        off_xU += static_cast<size_t>(mU) * static_cast<size_t>(G.N_G);
                        off_xV += static_cast<size_t>(mV) * static_cast<size_t>(G.N_G);
                        off_rd += static_cast<size_t>(qb_c) * static_cast<size_t>(mU) * static_cast<size_t>(mU);
                        off_ru += static_cast<size_t>(qb_c) * static_cast<size_t>(mU) * static_cast<size_t>(mV);
                        off_yd += static_cast<size_t>(qb_c) * y_q_stride;
                        if (mV > 0) off_yu += static_cast<size_t>(qb_c) * y_q_stride;
                        off_dq += static_cast<size_t>(qb_c) * G.sum_nt2;
                        off_mu += static_cast<size_t>(qb_c) * G.sum_nt2_v;
                    }
                    for (int c : wave_atoms) atom_wave_slot[c] = -1;

                    // Upload wave metadata & run fused gather + vv1 + vv2 + symmetrize + kvvv.
                    ensure_sync(d_xstack_items, std::max<size_t>(1, h_xstack_items.size()), "T0 dir xstack_items");
                    ensure_sync(d_xstack_u_map, std::max<size_t>(1, h_xstack_u_map.size()), "T0 dir xstack_u_map");
                    ensure_sync(d_dir_r_groups, std::max<size_t>(1, h_dir_r_groups.size()), "T0 dir r_groups");
                    ensure_sync(d_dir_q_sl, std::max<size_t>(1, h_dir_q_sl.size()), "T0 dir q_sl");
                    ensure_sync(d_dir_u_t, std::max<size_t>(1, h_dir_u_t.size()), "T0 dir u_t");
                    if (!h_dir_v_t.empty()) ensure_sync(d_dir_v_t, h_dir_v_t.size(), "T0 dir v_t");

                    CHECK_CUDA(cudaMemcpyAsync(d_xstack_items.get(), h_xstack_items.data(),
                                               h_xstack_items.size() * sizeof(TriplesXStackItem), cudaMemcpyHostToDevice, stream_handle));
                    CHECK_CUDA(cudaMemcpyAsync(d_xstack_u_map.get(), h_xstack_u_map.data(),
                                               h_xstack_u_map.size() * sizeof(int), cudaMemcpyHostToDevice, stream_handle));
                    CHECK_CUDA(cudaMemcpyAsync(d_dir_r_groups.get(), h_dir_r_groups.data(),
                                               h_dir_r_groups.size() * sizeof(TriplesDirectRAtomGroup), cudaMemcpyHostToDevice, stream_handle));
                    CHECK_CUDA(cudaMemcpyAsync(d_dir_q_sl.get(), h_dir_q_sl.data(),
                                               h_dir_q_sl.size() * sizeof(int), cudaMemcpyHostToDevice, stream_handle));
                    CHECK_CUDA(cudaMemcpyAsync(d_dir_u_t.get(), h_dir_u_t.data(),
                                               h_dir_u_t.size() * sizeof(int), cudaMemcpyHostToDevice, stream_handle));
                    if (!h_dir_v_t.empty()) {
                        CHECK_CUDA(cudaMemcpyAsync(d_dir_v_t.get(), h_dir_v_t.data(),
                                                   h_dir_v_t.size() * sizeof(int), cudaMemcpyHostToDevice, stream_handle));
                    }

                    CHECK_CUDA(cudaMemsetAsync(d_X_U_stack.get(), 0, w_xU * sizeof(double), stream_handle));
                    if (w_xV > 0) CHECK_CUDA(cudaMemsetAsync(d_X_V_stack.get(), 0, w_xV * sizeof(double), stream_handle));
                    if (!h_xstack_items.empty()) {
                        triples_scatter_x_stack_kernel<<<static_cast<unsigned int>(h_xstack_items.size()), 128, 0, stream_handle>>>(
                            static_cast<int>(h_xstack_items.size()), d_xstack_items.get(), d_xstack_u_map.get());
                        CHECK_CUDA(cudaGetLastError());
                    }

                    triples_gather_direct_r_atom_kernel<<<
                        dim3(static_cast<unsigned int>(max_mU), static_cast<unsigned int>(h_dir_r_groups.size()), 1),
                        256, 0, stream_handle>>>(
                        static_cast<int>(h_dir_r_groups.size()), n_u_tile, n_v_tile,
                        d_dir_r_groups.get(), d_dir_q_sl.get(), d_dir_u_t.get(),
                        !h_dir_v_t.empty() ? d_dir_v_t.get() : nullptr, slab.d_R_slab);
                    CHECK_CUDA(cudaGetLastError());

                    for (const auto& op : h_vv1_big) {
                        CHECK_CUBLAS(cublasDgemm(
                            cublas_handle, op.opA, op.opB, op.m, op.n, op.k,
                            &op.alpha, op.A, op.lda, op.B, op.ldb, &op.beta, op.C, op.ldc));
                    }
                    if (!h_vv1_ops.empty()) grp_vv1.run(h_vv1_ops, stream_handle);
                    if (!h_vv2_ops.empty()) grp_vv2.run(h_vv2_ops, stream_handle);

                    if (!h_sym_items.empty()) {
                        ensure_sync(d_sym_items, h_sym_items.size(), "T0 dir sym_items");
                        CHECK_CUDA(cudaMemcpyAsync(d_sym_items.get(), h_sym_items.data(),
                                                   h_sym_items.size() * sizeof(TriplesSymAddItem),
                                                   cudaMemcpyHostToDevice, stream_handle));
                        triples_sym_add_batch_kernel<<<
                            dim3(static_cast<unsigned int>(max_qb), static_cast<unsigned int>(h_sym_items.size()), 1),
                            256, 0, stream_handle>>>(
                            static_cast<int>(h_sym_items.size()), d_sym_items.get());
                        CHECK_CUDA(cudaGetLastError());
                    }

                    for (const auto& nc : nc_zv_tasks) {
                        ensure_sync(d_zv_nc_idx, nc.row_idx.size(), "T0 dir zv_nc_idx");
                        CHECK_CUDA(cudaMemcpyAsync(d_zv_nc_idx.get(), nc.row_idx.data(),
                                                   nc.row_idx.size() * sizeof(int), cudaMemcpyHostToDevice, stream_handle));
                        triples_gather_zv_rows_kernel<<<static_cast<unsigned int>(nc.qb_c), 128, 0, stream_handle>>>(
                            nc.qb_c, nc.cols, d_zv_nc_idx.get(), nc.src_zv, nc.dst_zv);
                        CHECK_CUDA(cudaGetLastError());
                    }

                    for (const auto& kv_ops : h_kvvv_by_atom) {
                        if (!kv_ops.empty()) grp_kvvv.run(kv_ops, stream_handle);
                    }
                    CHECK_CUDA(cudaStreamSynchronize(stream_handle));
                }

                for (int ql = 0; ql < slab.n_q; ++ql) h_q_global_to_slab[slab.h_q_indices[ql]] = -1;
                for (int c : slab_atoms) atom_to_slab_idx[c] = -1;
                t_qvv_s += secs_since(tq0);
            };

            // ---- Callback 3: on_tile_end(t) — Batched Eq. 109a/b + W/V/T + (T0) Energy + Cohort Release ----
            auto on_tile_end = [&](int t) {
                // Release Q-slab wave scratch before finalization/next tile only when VRAM is tight.
                {
                    size_t live_free_b = 0, live_tot_b = 0;
                    if (cuest_common::device_memory(&live_free_b, &live_tot_b) &&
                        live_free_b < std::max<size_t>(2ULL << 30, live_tot_b / 4)) {
                        d_X_U_stack.reset();
                        d_X_V_stack.reset();
                        d_R_diag.reset();
                        d_R_up.reset();
                        d_Y_diag.reset();
                        d_Y_up.reset();
                        d_dQ_vv.reset();
                        d_M_up.reset();
                        d_zv_nc.reset();
                    }
                }

                const auto& done_s = sb_end_t[t];
                if (done_s.empty()) return;
                auto tend0 = clock::now();

                size_t kw_budget = std::max<size_t>(16ULL << 20, direct_scratch_budget);
                {
                    size_t live_free_b = 0, live_tot_b = 0;
                    if (cuest_common::device_memory(&live_free_b, &live_tot_b)) {
                        const size_t kw_held =
                            (d_Wperms.capacity() + (!keep_iter_on_gpu ? (d_W_ijk.capacity() + d_V_ijk.capacity() + d_T_ijk.capacity()) : 0ULL)) *
                            sizeof(double);
                        const size_t kw_headroom = std::min<size_t>(512ULL << 20, live_tot_b / 16);
                        const size_t avail_kw = (live_free_b + kw_held > kw_headroom)
                                                    ? (live_free_b + kw_held - kw_headroom)
                                                    : (32ULL << 20);
                        kw_budget = std::max<size_t>(16ULL << 20, std::min(kw_budget, (avail_kw * 3) / 4));
                    }
                }
                const size_t n_wvt_bufs = args.save_memory ? 3 : 2;
                const int n_done = static_cast<int>(done_s.size());
                int v0 = 0;
                while (v0 < n_done) {
                    size_t tot_wp = 0, tot_vt = 0;
                    int v1 = v0;
                    while (v1 < n_done) {
                        const int ijk = tmetas[sb_beg + done_s[v1]].ijk;
                        const size_t nt = static_cast<size_t>(args.n_tno[ijk]);
                        const size_t nt3 = nt * nt * nt;
                        const size_t add_wp = 6 * nt3;
                        const size_t add_vt = keep_iter_on_gpu ? 0 : nt3;
                        const size_t try_bytes = (tot_wp + add_wp + n_wvt_bufs * (tot_vt + add_vt)) * sizeof(double);
                        if (v1 > v0 && try_bytes > kw_budget) break;
                        tot_wp += add_wp;
                        tot_vt += add_vt;
                        ++v1;
                    }
                    const int B_vv = v1 - v0;
                    ensure_sync(d_Wperms, std::max<size_t>(1, tot_wp), "T0 dir Wperms");
                    if (!keep_iter_on_gpu) {
                        if (args.save_memory) ensure_sync(d_W_ijk, std::max<size_t>(1, tot_vt), "T0 dir W_batch");
                        ensure_sync(d_V_ijk, std::max<size_t>(1, tot_vt), "T0 dir V_batch");
                        ensure_sync(d_T_ijk, std::max<size_t>(1, tot_vt), "T0 dir T_batch");
                    }

                    std::vector<size_t> wp_off(B_vv), vt_off(B_vv);
                    std::vector<int> v_ntno(B_vv);
                    size_t c_wp = 0, c_vt = 0;
                    for (int vi = 0; vi < B_vv; ++vi) {
                        const int ijk = tmetas[sb_beg + done_s[v0 + vi]].ijk;
                        const int nt = args.n_tno[ijk];
                        const size_t nt3 = static_cast<size_t>(nt) * nt * nt;
                        v_ntno[vi] = nt;
                        wp_off[vi] = c_wp;
                        vt_off[vi] = c_vt;
                        c_wp += 6 * nt3;
                        if (!keep_iter_on_gpu) c_vt += nt3;
                    }

                    h_109a_ops.clear();
                    h_109b_ops.clear();
                    h_wvt_descs.resize(B_vv);
                    h_batch_nt.clear();
                    h_batch_ijk.clear();
                    h_batch_vt_off.clear();
                    h_batch_pref.clear();
                    size_t max_npad3 = 1;

                    for (int vi = 0; vi < B_vv; ++vi) {
                        const int s = done_s[v0 + vi];
                        const int ijk = tmetas[sb_beg + s].ijk;
                        const auto& sl = sb_slots[s];
                        int i, j, k;
                        std::tie(i, j, k) = args.ijk_to_i_j_k[ijk];
                        const int nlmo_u = static_cast<int>(args.lmotriplet_to_lmos[ijk].size());
                        const int nt = v_ntno[vi];
                        const int npad_u = keep_iter_on_gpu ? t_n_pad[ijk] : nt;
                        const int T3_s = 3 * nt;
                        const size_t nt2 = static_cast<size_t>(nt) * static_cast<size_t>(nt);
                        const size_t nt3 = nt2 * static_cast<size_t>(nt);
                        max_npad3 = std::max(max_npad3, static_cast<size_t>(npad_u) * npad_u * npad_u);

                        double* wp_base = d_Wperms.get() + wp_off[vi];
                        for (int g = 0; g < 3; ++g) {
                            h_109a_ops.push_back({
                                CUBLAS_OP_T, CUBLAS_OP_N,
                                2 * nt, static_cast<int>(nt2), nt,
                                nt, nt, 2 * nt,
                                1.0, 0.0,
                                sl.d_T_rk + static_cast<size_t>(g) * 2 * nt2,
                                sl.d_K_3vvv + static_cast<size_t>(g) * nt3,
                                wp_base + static_cast<size_t>(g) * 2 * nt3,
                            });
                        }

                        if (nlmo_u > 0 && sl.d_K_ooov) {
                            const double* K_ooov_ptrs[6] = {
                                sl.d_K_ooov + static_cast<size_t>(1 * nlmo_u) * T3_s + 2 * nt,
                                sl.d_K_ooov + static_cast<size_t>(2 * nlmo_u) * T3_s + 1 * nt,
                                sl.d_K_ooov + static_cast<size_t>(0 * nlmo_u) * T3_s + 2 * nt,
                                sl.d_K_ooov + static_cast<size_t>(2 * nlmo_u) * T3_s + 0 * nt,
                                sl.d_K_ooov + static_cast<size_t>(0 * nlmo_u) * T3_s + 1 * nt,
                                sl.d_K_ooov + static_cast<size_t>(1 * nlmo_u) * T3_s + 0 * nt,
                            };
                            for (int g = 0; g < 3; ++g) {
                                double* d_Wp = wp_base + static_cast<size_t>(g) * 2 * nt3;
                                const double* d_Tl = sl.d_T_l + static_cast<size_t>(g) * nlmo_u * nt2;
                                h_109b_ops.push_back({
                                    CUBLAS_OP_N, CUBLAS_OP_T,
                                    nt, static_cast<int>(nt2), nlmo_u,
                                    T3_s, static_cast<int>(nt2), 2 * nt,
                                    -1.0, 1.0,
                                    K_ooov_ptrs[2 * g], d_Tl, d_Wp,
                                });
                                h_109b_ops.push_back({
                                    CUBLAS_OP_N, CUBLAS_OP_T,
                                    nt, static_cast<int>(nt2), nlmo_u,
                                    T3_s, static_cast<int>(nt2), 2 * nt,
                                    -1.0, 1.0,
                                    K_ooov_ptrs[2 * g + 1], d_Tl, d_Wp + nt,
                                });
                            }
                        }

                        double* w_dst = keep_iter_on_gpu
                                            ? (st.d_iter_W.get() + t_n3_off_use[ijk])
                                            : (args.save_memory ? (d_W_ijk.get() + vt_off[vi]) : nullptr);
                        double* v_dst = keep_iter_on_gpu ? (st.d_iter_V.get() + t_n3_off_use[ijk]) : (d_V_ijk.get() + vt_off[vi]);
                        double* t_dst = keep_iter_on_gpu ? (st.d_iter_T.get() + t_n3_off_use[ijk]) : (d_T_ijk.get() + vt_off[vi]);
                        h_wvt_descs[vi] = {
                            nt, npad_u, T3_s,
                            st.f_lmo_diag[i] + st.f_lmo_diag[j] + st.f_lmo_diag[k],
                            wp_base + 0 * 2 * nt3, wp_base + 1 * 2 * nt3, wp_base + 2 * 2 * nt3,
                            sl.d_T1 + 0 * nt, sl.d_T1 + 1 * nt, sl.d_T1 + 2 * nt,
                            sl.d_K_vv + static_cast<size_t>(1 * nt) * T3_s + 2 * nt,
                            sl.d_K_vv + static_cast<size_t>(0 * nt) * T3_s + 2 * nt,
                            sl.d_K_vv + static_cast<size_t>(0 * nt) * T3_s + 1 * nt,
                            t_e_ptrs[ijk], w_dst, v_dst, t_dst,
                        };
                        if (!keep_iter_on_gpu) {
                            double prefactor = 1.0;
                            if (i == j && j == k) prefactor /= 6.0;
                            else if (i == j || j == k || i == k) prefactor /= 2.0;
                            h_batch_nt.push_back(nt);
                            h_batch_ijk.push_back(ijk);
                            h_batch_vt_off.push_back(vt_off[vi]);
                            h_batch_pref.push_back(prefactor);
                        }
                    }

                    grp_109a.run(h_109a_ops, stream_handle);
                    if (!h_109b_ops.empty()) grp_109b.run(h_109b_ops, stream_handle);

                    ensure_sync(d_wvt_descs, B_vv, "T0 dir wvt_descs");
                    CHECK_CUDA(cudaMemcpyAsync(d_wvt_descs.get(), h_wvt_descs.data(),
                                               B_vv * sizeof(TriplesWvtBatchDesc), cudaMemcpyHostToDevice, stream_handle));
                    const unsigned int bpt_wvt = static_cast<unsigned int>(
                        std::min<size_t>(32, std::max<size_t>(1, (max_npad3 + 255) / 256)));
                    triples_form_wvt_batch_kernel<<<dim3(bpt_wvt, static_cast<unsigned int>(B_vv)), 256, 0, stream_handle>>>(
                        B_vv, d_wvt_descs.get());
                    CHECK_CUDA(cudaGetLastError());

                    if (!keep_iter_on_gpu) {
                        ensure_sync(d_batch_nt, B_vv, "T0 dir batch_nt");
                        ensure_sync(d_batch_ijk, B_vv, "T0 dir batch_ijk");
                        ensure_sync(d_batch_vt_off, B_vv, "T0 dir batch_vt_off");
                        ensure_sync(d_batch_pref, B_vv, "T0 dir batch_pref");
                        CHECK_CUDA(cudaMemcpyAsync(d_batch_nt.get(), h_batch_nt.data(), B_vv * sizeof(int), cudaMemcpyHostToDevice, stream_handle));
                        CHECK_CUDA(cudaMemcpyAsync(d_batch_ijk.get(), h_batch_ijk.data(), B_vv * sizeof(int), cudaMemcpyHostToDevice, stream_handle));
                        CHECK_CUDA(cudaMemcpyAsync(d_batch_vt_off.get(), h_batch_vt_off.data(), B_vv * sizeof(size_t), cudaMemcpyHostToDevice, stream_handle));
                        CHECK_CUDA(cudaMemcpyAsync(d_batch_pref.get(), h_batch_pref.data(), B_vv * sizeof(double), cudaMemcpyHostToDevice, stream_handle));
                        triples_t_energy_batch_kernel<<<static_cast<unsigned int>(B_vv), 256, 0, stream_handle>>>(
                            B_vv, d_batch_nt.get(), d_batch_nt.get(), d_batch_vt_off.get(), d_batch_pref.get(),
                            d_V_ijk.get(), d_T_ijk.get(), d_e_ijk_all.get(), d_batch_ijk.get());
                        CHECK_CUDA(cudaGetLastError());
                    }

                    if (args.save_memory && !keep_iter_on_gpu && tot_vt > 0) {
                        const double* src_ptrs[3] = {d_W_ijk.get(), d_V_ijk.get(), d_T_ijk.get()};
                        for (int tid = 0; tid < 3; ++tid) {
                            int vi0 = 0;
                            while (vi0 < B_vv) {
                                int vi1 = vi0;
                                size_t span_el = 0;
                                while (vi1 < B_vv) {
                                    const size_t nt_v = static_cast<size_t>(v_ntno[vi1]);
                                    const size_t n3_v = nt_v * nt_v * nt_v;
                                    if (vi1 > vi0 && span_el + n3_v > d2h_cap_elems) break;
                                    span_el += n3_v;
                                    ++vi1;
                                }
                                if (span_el == 0) {
                                    vi0 = vi1;
                                    continue;
                                }
                                const int ds = d2h_cur_slot;
                                flush_d2h_slot(ds);
                                auto& dsl = d2h_slots[ds];
                                dsl.tensor_id = tid;
                                dsl.ijks.clear();
                                dsl.ntnos.clear();
                                dsl.pin_offs.clear();
                                dsl.ijks.reserve(vi1 - vi0);
                                dsl.ntnos.reserve(vi1 - vi0);
                                dsl.pin_offs.reserve(vi1 - vi0);
                                const size_t base_vt = vt_off[vi0];
                                for (int vi = vi0; vi < vi1; ++vi) {
                                    dsl.ijks.push_back(tmetas[sb_beg + done_s[v0 + vi]].ijk);
                                    dsl.ntnos.push_back(v_ntno[vi]);
                                    dsl.pin_offs.push_back(vt_off[vi] - base_vt);
                                }
                                CHECK_CUDA(cudaMemcpyAsync(h_d2h_pin[ds].get(), src_ptrs[tid] + base_vt,
                                                           span_el * sizeof(double), cudaMemcpyDeviceToHost, stream_handle));
                                ev_d2h[ds].record(stream_handle);
                                d2h_armed[ds] = true;
                                d2h_cur_slot ^= 1;
                                vi0 = vi1;
                            }
                        }
                    }
                    v0 = v1;
                }

                // Sync stream so all kernels reading cohort buffers complete before freeing cohorts.
                CHECK_CUDA(cudaStreamSynchronize(stream_handle));
                for (int cid : cohorts_end_at[t]) {
                    cohorts[cid].d_buf.reset();
                }
                {
                    size_t live_free_b = 0, live_tot_b = 0;
                    if (cuest_common::device_memory(&live_free_b, &live_tot_b) &&
                        live_free_b < std::max<size_t>(2ULL << 30, live_tot_b / 4)) {
                        d_Wperms.reset();
                        if (!keep_iter_on_gpu) {
                            d_W_ijk.reset();
                            d_V_ijk.reset();
                            d_T_ijk.reset();
                        }
                    }
                }
                t_wvt_s += secs_since(tend0);
            };

            streamer.stream_tiles(plan, active_tiles_sb, sb_tile_q_atoms, direct_streamer_budget,
                                  on_tile_begin, on_q_slab, on_tile_end);
            direct_cuest_calls += streamer.last_sweep_cuest_calls();
            direct_q_slabs += streamer.last_sweep_q_slabs();
            direct_cuest_s += streamer.last_sweep_cuest_s();
            direct_unfit_s += streamer.last_sweep_unfit_s();
            direct_mask_s += streamer.last_sweep_mask_s();
        }
    } else {
    int pos = 0;
    while (pos < n_act) {
        const int ijk0 = active_triplets[pos];
        const int nf = static_cast<int>(args.lmotriplet_to_ribfs[ijk0].size());
        const int A_first = triples_quantize_dim(std::max(1, nf));
        const int T_first = args.n_tno[ijk0];
        int A = A_first;
        int A_min = A_first;
        int L_max = static_cast<int>(args.lmotriplet_to_lmos[ijk0].size());
        int T_max = T_first;
        int end_pos = pos + 1;
        while (end_pos < n_act) {
            const int B_try = end_pos - pos + 1;
            const int ijk_t = active_triplets[end_pos];
            const int A_cur = triples_quantize_dim(std::max(1, static_cast<int>(args.lmotriplet_to_ribfs[ijk_t].size())));
            const int A_try = std::max(A, A_cur);
            const int A_min_try = std::min(A_min, A_cur);
            const int L_try = std::max(L_max, static_cast<int>(args.lmotriplet_to_lmos[ijk_t].size()));
            const int T_try = std::max(T_max, args.n_tno[ijk_t]);
            const size_t L3_t = 3 * static_cast<size_t>(L_try);
            const size_t T3_t = 3 * static_cast<size_t>(T_try);
            const size_t chunk_try_bytes =
                static_cast<size_t>(B_try) *
                (static_cast<size_t>(A_try) * A_try + static_cast<size_t>(A_try) * L3_t +
                 2 * static_cast<size_t>(A_try) * T3_t + L3_t * T3_t + T3_t * T3_t) *
                sizeof(double);
            if (B_try > T0_B_MAX) break;
            if (st.df_ab_on_gpu) {
                if (B_try > 16 && A_try > A_min_try * 2) break;
            } else {
                if (B_try > 8 && A_try > (A_first * 9) / 8) break;
                if (B_try > 8 && T_try > (T_first * 9) / 8) break;
            }
            if (chunk_try_bytes > max_chunk_bytes) break;
            A = A_try;
            A_min = A_min_try;
            L_max = L_try;
            T_max = T_try;
            ++end_pos;
        }
        const int B = end_pos - pos;
        const int L3 = 3 * L_max;
        const int T3 = 3 * T_max;

        // 1. Chunk-batched Cholesky J_ijk = L_ijk * L_ijk^T (pack ribfs/paos/lmos once per chunk)
        h_spans.resize(B);
        h_pao_off.resize(B);
        h_lmo_off.resize(B);
        h_chunk_ribfs.clear();
        h_chunk_paos.clear();
        h_chunk_lmos.clear();
        for (int b = 0; b < B; ++b) {
            const int ijk = active_triplets[pos + b];
            const auto& ribfs = args.lmotriplet_to_ribfs[ijk];
            const auto& paos = args.lmotriplet_to_paos[ijk];
            const auto& lmos = args.lmotriplet_to_lmos[ijk];
            h_spans[b] = {static_cast<int>(h_chunk_ribfs.size()), static_cast<int>(ribfs.size())};
            h_pao_off[b] = static_cast<int>(h_chunk_paos.size());
            h_lmo_off[b] = static_cast<int>(h_chunk_lmos.size());
            h_chunk_ribfs.insert(h_chunk_ribfs.end(), ribfs.begin(), ribfs.end());
            h_chunk_paos.insert(h_chunk_paos.end(), paos.begin(), paos.end());
            if (st.df_oq_on_gpu) {
                h_chunk_lmos.insert(h_chunk_lmos.end(), lmos.begin(), lmos.end());
            }
        }
        const size_t aa_stride = static_cast<size_t>(A) * A;
        ensure_sync(d_chunk_ribfs, std::max<size_t>(1, h_chunk_ribfs.size()), "T0 chunk_ribfs");
        ensure_sync(d_chunk_paos, std::max<size_t>(1, h_chunk_paos.size()), "T0 chunk_paos");
        if (st.df_oq_on_gpu) {
            ensure_sync(d_chunk_lmos, std::max<size_t>(1, h_chunk_lmos.size()), "T0 chunk_lmos");
        }
        ensure_sync(d_L_chunk, static_cast<size_t>(B) * aa_stride, "T0 L_chunk");
        CHECK_CUDA(cudaMemcpyAsync(d_spans.get(), h_spans.data(), B * sizeof(TriplesMetricSpan), cudaMemcpyHostToDevice, stream_handle));
        if (!h_chunk_ribfs.empty()) {
            CHECK_CUDA(cudaMemcpyAsync(d_chunk_ribfs.get(), h_chunk_ribfs.data(), h_chunk_ribfs.size() * sizeof(int), cudaMemcpyHostToDevice, stream_handle));
        }
        if (!h_chunk_paos.empty()) {
            CHECK_CUDA(cudaMemcpyAsync(d_chunk_paos.get(), h_chunk_paos.data(), h_chunk_paos.size() * sizeof(int), cudaMemcpyHostToDevice, stream_handle));
        }
        if (st.df_oq_on_gpu && !h_chunk_lmos.empty()) {
            CHECK_CUDA(cudaMemcpyAsync(d_chunk_lmos.get(), h_chunk_lmos.data(), h_chunk_lmos.size() * sizeof(int), cudaMemcpyHostToDevice, stream_handle));
        }
        ev_chol0.record(stream_handle);
        triples_gather_metric_padded_kernel<<<static_cast<unsigned int>(B), 256, 0, stream_handle>>>(
            B, A, st.naux, d_spans.get(), d_chunk_ribfs.get(), st.d_full_metric.get(), d_L_chunk.get());
        CHECK_CUDA(cudaGetLastError());

        h_L_ptrs.resize(B);
        for (int b = 0; b < B; ++b) h_L_ptrs[b] = d_L_chunk.get() + static_cast<size_t>(b) * aa_stride;
        CHECK_CUDA(cudaMemcpyAsync(d_L_ptrs.get(), h_L_ptrs.data(), B * sizeof(double*), cudaMemcpyHostToDevice, stream_handle));
        CHECK_CUSOLVER(cusolverDnDpotrfBatched(
            cusolver_handle, CUBLAS_FILL_MODE_LOWER, A, d_L_ptrs.get(), A, d_potrf_info.get(), B));
        ev_chol1.record(stream_handle);

        h_potrf_info.assign(B, 0);
        CHECK_CUDA(cudaMemcpyAsync(h_potrf_info.data(), d_potrf_info.get(), B * sizeof(int), cudaMemcpyDeviceToHost, stream_handle));
        CHECK_CUDA(cudaStreamSynchronize(stream_handle));
        drain_prev_chunk_events();
        t_chol_s += TriplesCudaEvent::elapsed_sec(ev_chol0, ev_chol1);

        // 2a. Gather q_o (into d_qo_chunk) and q_v_pao -> Y_v (into d_Yv_chunk) for all valid triplets in chunk
        const size_t qo_stride = static_cast<size_t>(A) * static_cast<size_t>(L3);
        const size_t yv_stride = static_cast<size_t>(A) * static_cast<size_t>(T3);
        const size_t kooov_stride = static_cast<size_t>(L3) * static_cast<size_t>(T3);
        const size_t kvv_stride = static_cast<size_t>(T3) * static_cast<size_t>(T3);
        if (L_max > 0) {
            d_qo_chunk.ensure(static_cast<size_t>(B) * qo_stride, "T0 qo_chunk");
            d_K_ooov_chunk.ensure(static_cast<size_t>(B) * kooov_stride, "T0 K_ooov_chunk");
            CHECK_CUDA(cudaMemsetAsync(d_qo_chunk.get(), 0, static_cast<size_t>(B) * qo_stride * sizeof(double), stream_handle));
        }
        d_Yv_chunk.ensure(static_cast<size_t>(B) * yv_stride, "T0 Yv_chunk");
        d_Zv_chunk.ensure(static_cast<size_t>(B) * yv_stride, "T0 Zv_chunk");
        d_K_vv_chunk.ensure(static_cast<size_t>(B) * kvv_stride, "T0 K_vv_chunk");
        CHECK_CUDA(cudaMemsetAsync(d_Yv_chunk.get(), 0, static_cast<size_t>(B) * yv_stride * sizeof(double), stream_handle));

        h_L_val.clear();
        h_qo_val.clear();
        h_Yv_val.clear();
        h_Zv_val.clear();
        valid_b.clear();
        ev_2abc0.record(stream_handle);

        for (int b = 0; b < B; ++b) {
            const int ijk = active_triplets[pos + b];
            if (h_potrf_info[b] != 0) {
                args.fallback_triplets.push_back(ijk);
                continue;
            }
            int i, j, k;
            std::tie(i, j, k) = args.ijk_to_i_j_k[ijk];
            const auto& ribfs = args.lmotriplet_to_ribfs[ijk];
            const auto& lmos = args.lmotriplet_to_lmos[ijk];
            const auto& paos = args.lmotriplet_to_paos[ijk];
            const int naux_u = static_cast<int>(ribfs.size());
            const int nlmo_u = static_cast<int>(lmos.size());
            const int npao_u = static_cast<int>(paos.size());
            const int ntno_u = args.n_tno[ijk];
            if (naux_u == 0 || npao_u == 0 || ntno_u == 0) continue;

            valid_b.push_back(b);
            double* qo_b = (L_max > 0) ? (d_qo_chunk.get() + static_cast<size_t>(b) * qo_stride) : nullptr;
            double* Yv_b = d_Yv_chunk.get() + static_cast<size_t>(b) * yv_stride;
            double* Zv_b = d_Zv_chunk.get() + static_cast<size_t>(b) * yv_stride;
            h_L_val.push_back(d_L_chunk.get() + static_cast<size_t>(b) * aa_stride);
            h_qo_val.push_back(qo_b);
            h_Yv_val.push_back(Yv_b);
            h_Zv_val.push_back(Zv_b);

            const double* d_X_tno = t_x_ptrs[ijk];
            if (st.df_oq_on_gpu) {
                const int* d_ribfs_b = d_chunk_ribfs.get() + h_spans[b].ribf_off;
                const int* d_lmos_b = d_chunk_lmos.get() + h_lmo_off[b];
                const int* d_paos_b = d_chunk_paos.get() + h_pao_off[b];
                triples_gather_qij_qia_kernel<<<static_cast<unsigned int>(naux_u), 128, 0, stream_handle>>>(
                    i, j, k, naux_u, nlmo_u, L_max, npao_u, st.naocc, st.nbf,
                    d_ribfs_b, d_lmos_b, d_paos_b,
                    st.d_q_to_center.get(), st.d_atom_nlmo.get(), st.d_atom_npao.get(),
                    st.d_atom_lmo_dense.get(), st.d_atom_pao_dense.get(),
                    st.d_qij_off.get(), st.d_qia_off.get(), st.d_qij_data.get(), st.d_qia_data.get(),
                    qo_b, d_q_3v_pao.get());
                CHECK_CUDA(cudaGetLastError());
            } else {
                const size_t qo_el = (nlmo_u > 0) ? (static_cast<size_t>(naux_u) * static_cast<size_t>(L3)) : 0;
                const size_t iv_el = static_cast<size_t>(naux_u) * static_cast<size_t>(npao_u);
                h_stage_q.ensure(qo_el + 3 * iv_el, "T0 host stage q");
                double* h_qo = h_stage_q.get();
                if (qo_el > 0) std::memset(h_qo, 0, qo_el * sizeof(double));
                double* h_iv = h_qo + qo_el;
                double* h_jv = h_iv + iv_el;
                double* h_kv = h_jv + iv_el;
#pragma omp parallel for schedule(static) if (naux_u >= 64)
                for (int ql = 0; ql < naux_u; ++ql) {
                    const int q = ribfs[ql];
                    const int c = st.q_to_center[q];
                    const auto& ld = args.riatom_to_lmos_ext_dense[c];
                    const auto& pd = args.riatom_to_paos_ext_dense[c];
                    const int iq = ld[i], jq = ld[j], kq = ld[k];
                    const double* const* qij_q = args.qij[q]->pointer();
                    const double* const* qia_q = args.qia[q]->pointer();
                    if (nlmo_u > 0) {
                        double* qr = h_qo + static_cast<size_t>(ql) * static_cast<size_t>(L3);
                        for (int l = 0; l < nlmo_u; ++l) {
                            const int lq = ld[lmos[l]];
                            qr[l] = qij_q[iq][lq];
                            qr[static_cast<size_t>(L_max) + l] = qij_q[jq][lq];
                            qr[2 * static_cast<size_t>(L_max) + l] = qij_q[kq][lq];
                        }
                    }
                    for (int u = 0; u < npao_u; ++u) {
                        const int uq = pd[paos[u]];
                        h_iv[static_cast<size_t>(ql) * npao_u + u] = qia_q[iq][uq];
                        h_jv[static_cast<size_t>(ql) * npao_u + u] = qia_q[jq][uq];
                        h_kv[static_cast<size_t>(ql) * npao_u + u] = qia_q[kq][uq];
                    }
                }
                if (qo_el > 0) {
                    CHECK_CUDA(cudaMemcpyAsync(qo_b, h_qo, qo_el * sizeof(double), cudaMemcpyHostToDevice, stream_handle));
                }
                CHECK_CUDA(cudaMemcpyAsync(d_q_3v_pao.get(), h_iv, 3 * iv_el * sizeof(double), cudaMemcpyHostToDevice, stream_handle));
                CHECK_CUDA(cudaStreamSynchronize(stream_handle));
            }

            CHECK_CUBLAS(cublasDgemmStridedBatched(
                cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N,
                ntno_u, naux_u, npao_u, &one,
                d_X_tno, ntno_u, 0LL,
                d_q_3v_pao.get(), npao_u, static_cast<long long>(naux_u) * npao_u,
                &zero, Yv_b, T3, static_cast<long long>(T_max), 3));
        }

        // 2b. Chunk-batched TRSMs (3 calls for the entire chunk!)
        const int B_valid = static_cast<int>(h_L_val.size());
        if (B_valid > 0) {
            CHECK_CUDA(cudaMemcpyAsync(d_L_valid_ptrs.get(), h_L_val.data(), B_valid * sizeof(double*), cudaMemcpyHostToDevice, stream_handle));
            CHECK_CUDA(cudaMemcpyAsync(d_Yv_valid_ptrs.get(), h_Yv_val.data(), B_valid * sizeof(double*), cudaMemcpyHostToDevice, stream_handle));
            CHECK_CUDA(cudaMemcpyAsync(d_Zv_valid_ptrs.get(), h_Zv_val.data(), B_valid * sizeof(double*), cudaMemcpyHostToDevice, stream_handle));
            if (L_max > 0) {
                CHECK_CUDA(cudaMemcpyAsync(d_qo_valid_ptrs.get(), h_qo_val.data(), B_valid * sizeof(double*), cudaMemcpyHostToDevice, stream_handle));
                CHECK_CUBLAS(cublasDtrsmBatched(
                    cublas_handle, CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_T, CUBLAS_DIAG_NON_UNIT,
                    L3, A, &one, d_L_valid_ptrs.get(), A, d_qo_valid_ptrs.get(), L3, B_valid));
            }
            CHECK_CUBLAS(cublasDtrsmBatched(
                cublas_handle, CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_T, CUBLAS_DIAG_NON_UNIT,
                T3, A, &one, d_L_valid_ptrs.get(), A, d_Yv_valid_ptrs.get(), T3, B_valid));
            CHECK_CUDA(cudaMemcpyAsync(d_Zv_chunk.get(), d_Yv_chunk.get(),
                                       static_cast<size_t>(B) * yv_stride * sizeof(double),
                                       cudaMemcpyDeviceToDevice, stream_handle));
            CHECK_CUBLAS(cublasDtrsmBatched(
                cublas_handle, CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT,
                T3, A, &one, d_L_valid_ptrs.get(), A, d_Zv_valid_ptrs.get(), T3, B_valid));

            // 2c. Chunk-batched K_ooov_chunk [B, L3, T3] and K_vv_chunk [B, T3, T3]
            if (L_max > 0) {
                CHECK_CUBLAS(cublasDgemmStridedBatched(
                    cublas_handle, CUBLAS_OP_N, CUBLAS_OP_T,
                    T3, L3, A, &one,
                    d_Yv_chunk.get(), T3, static_cast<long long>(yv_stride),
                    d_qo_chunk.get(), L3, static_cast<long long>(qo_stride),
                    &zero, d_K_ooov_chunk.get(), T3, static_cast<long long>(kooov_stride), B));
            }
            CHECK_CUBLAS(cublasDgemmStridedBatched(
                cublas_handle, CUBLAS_OP_N, CUBLAS_OP_T,
                T3, T3, A, &one,
                d_Yv_chunk.get(), T3, static_cast<long long>(yv_stride),
                d_Yv_chunk.get(), T3, static_cast<long long>(yv_stride),
                &zero, d_K_vv_chunk.get(), T3, static_cast<long long>(kvv_stride), B));
        }
        ev_2abc1.record(stream_handle);
        prev_has_2abc = true;

        // 2e-2f chunk-batched in projection sub-chunks [p_start, p_end), then 2d + 2g + 2h + 2i per triplet!
        int p_start = 0;
        while (p_start < B_valid) {
            h_chunk_stack_spans.clear();
            h_t2_recs.clear();
            h_t1_recs.clear();
            size_t tot_m_el = 0, tot_s_el = 0, tot_trk_el = 0, tot_tl_el = 0, tot_t1_el = 0, tot_tmp_el = 0;
            bool any_zero_trk = false, any_zero_tl = false, any_zero_t1 = false;

            int p_end = p_start;
            while (p_end < B_valid) {
                const int pb = p_end - p_start;
                const int b = valid_b[p_end];
                const int ijk = active_triplets[pos + b];
                int i, j, k;
                std::tie(i, j, k) = args.ijk_to_i_j_k[ijk];
                const auto& lmos = args.lmotriplet_to_lmos[ijk];
                const int nlmo_u = static_cast<int>(lmos.size());
                const int npao_u = static_cast<int>(args.lmotriplet_to_paos[ijk].size());
                const int ntno_u = args.n_tno[ijk];
                const size_t ntno2 = static_cast<size_t>(ntno_u) * ntno_u;

                u_list.clear();
                auto reg_pair = [&](int p_idx) -> int {
                    const int u = st.pair_to_upair[p_idx];
                    if (u_seen[u] == -1) {
                        u_seen[u] = static_cast<int>(u_list.size());
                        u_list.push_back(u);
                    }
                    return u_seen[u];
                };
                const int perms[6][3] = {{i, j, k}, {i, k, j}, {j, i, k}, {j, k, i}, {k, i, j}, {k, j, i}};
                int perm_rk[6];
                for (int pi = 0; pi < 6; ++pi) {
                    perm_rk[pi] = st.i_j_to_ij[perms[pi][2]][perms[pi][1]];
                    reg_pair(perm_rk[pi]);
                }
                const int lead_lmos[3] = {i, j, k};
                for (int g = 0; g < 3; ++g) {
                    for (int l_loc = 0; l_loc < nlmo_u; ++l_loc) {
                        reg_pair(st.i_j_to_ij[lead_lmos[g]][lmos[l_loc]]);
                    }
                }
                const int ii_p = st.i_j_to_ij[i][i];
                const int jj_p = st.i_j_to_ij[j][j];
                const int kk_p = st.i_j_to_ij[k][k];
                reg_pair(ii_p);
                reg_pair(jj_p);
                reg_pair(kk_p);

                int sum_npno = 0;
                for (int u : u_list) sum_npno += st.u_npno[u];
                size_t add_m = st.g_pno_on_gpu ? (static_cast<size_t>(sum_npno) * npao_u) : 0;
                size_t add_s = static_cast<size_t>(sum_npno) * ntno_u;
                size_t add_trk = 6 * ntno2;
                size_t add_tl = 3 * static_cast<size_t>(nlmo_u) * ntno2;
                size_t add_t1 = 3 * static_cast<size_t>(ntno_u);
                size_t add_tmp = 0;
                for (int pi = 0; pi < 6; ++pi) {
                    add_tmp += static_cast<size_t>(ntno_u) * st.u_npno[st.pair_to_upair[perm_rk[pi]]];
                }
                for (int g = 0; g < 3; ++g) {
                    for (int l_loc = 0; l_loc < nlmo_u; ++l_loc) {
                        const int pl = st.i_j_to_ij[lead_lmos[g]][lmos[l_loc]];
                        add_tmp += static_cast<size_t>(ntno_u) * st.u_npno[st.pair_to_upair[pl]];
                    }
                }

                const size_t try_bytes =
                    (tot_m_el + add_m + tot_s_el + add_s + tot_trk_el + add_trk +
                     tot_tl_el + add_tl + tot_t1_el + add_t1 + tot_tmp_el + add_tmp) *
                    sizeof(double);
                if (pb > 0 && try_bytes > proj_scratch_budget) {
                    for (int u : u_list) u_seen[u] = -1;
                    break;
                }

                pb_m_off[pb] = tot_m_el;
                pb_s_off[pb] = tot_s_el;
                pb_trk_off[pb] = tot_trk_el;
                pb_tl_off[pb] = tot_tl_el;
                pb_t1_off[pb] = tot_t1_el;
                pb_sum_npno[pb] = sum_npno;

                auto& precs = pb_pairs[pb];
                precs.resize(u_list.size());
                int r_cur = 0;
                for (size_t ui = 0; ui < u_list.size(); ++ui) {
                    const int u = u_list[ui];
                    const int np = st.u_npno[u];
                    precs[ui] = {u, r_cur, np};
                    if (st.g_pno_on_gpu && np > 0) {
                        h_chunk_stack_spans.push_back({
                            st.u_g_off[u],
                            tot_m_el + static_cast<size_t>(r_cur) * npao_u,
                            h_pao_off[b],
                            npao_u,
                            np,
                        });
                    }
                    r_cur += np;
                }

                auto add_t2 = [&](int pair_idx, size_t dst_off, bool is_rk) {
                    const int u = st.pair_to_upair[pair_idx];
                    const int ui = u_seen[u];
                    const int np = st.u_npno[u];
                    if (np == 0) {
                        if (is_rk) any_zero_trk = true;
                        else any_zero_tl = true;
                        return;
                    }
                    h_t2_recs.push_back({
                        tot_s_el + static_cast<size_t>(precs[ui].row_off) * ntno_u,
                        pair_idx, np, ntno_u, dst_off, is_rk, tot_tmp_el,
                    });
                    tot_tmp_el += static_cast<size_t>(ntno_u) * np;
                };
                for (int pi = 0; pi < 6; ++pi) {
                    add_t2(perm_rk[pi], tot_trk_el + static_cast<size_t>(pi) * ntno2, true);
                }
                for (int g = 0; g < 3; ++g) {
                    const size_t g_off = tot_tl_el + static_cast<size_t>(g) * nlmo_u * ntno2;
                    for (int l_loc = 0; l_loc < nlmo_u; ++l_loc) {
                        add_t2(st.i_j_to_ij[lead_lmos[g]][lmos[l_loc]], g_off + static_cast<size_t>(l_loc) * ntno2, false);
                    }
                }
                const int diag_pairs[3] = {ii_p, jj_p, kk_p};
                const int diag_lmos[3] = {i, j, k};
                for (int g = 0; g < 3; ++g) {
                    const int u = st.pair_to_upair[diag_pairs[g]];
                    const int ui = u_seen[u];
                    const int np = st.u_npno[u];
                    if (np > 0) {
                        h_t1_recs.push_back({
                            tot_s_el + static_cast<size_t>(precs[ui].row_off) * ntno_u,
                            diag_lmos[g], np, ntno_u, tot_t1_el + static_cast<size_t>(g) * ntno_u,
                        });
                    } else {
                        any_zero_t1 = true;
                    }
                }

                for (int u : u_list) u_seen[u] = -1;
                tot_m_el += add_m;
                tot_s_el += add_s;
                tot_trk_el += add_trk;
                tot_tl_el += add_tl;
                tot_t1_el += add_t1;
                ++p_end;
            }
            const int B_proj = p_end - p_start;
            const int proj_ev_idx = prev_proj_cnt++;
            ev_proj0[proj_ev_idx].record(stream_handle);

            // Ensure all sub-chunk projection buffers BEFORE building device pointers!
            ensure_sync(d_S_stack_chunk, std::max<size_t>(1, tot_s_el), "T0 S_stack_chunk");
            ensure_sync(d_T_rk_chunk, std::max<size_t>(1, tot_trk_el), "T0 T_rk_chunk");
            ensure_sync(d_T_l_chunk, std::max<size_t>(1, tot_tl_el), "T0 T_l_chunk");
            ensure_sync(d_T1_chunk, std::max<size_t>(1, tot_t1_el), "T0 T1_chunk");
            ensure_sync(d_proj_tmp, std::max<size_t>(1, tot_tmp_el), "T0 proj_tmp");
            if (any_zero_trk && tot_trk_el > 0) CHECK_CUDA(cudaMemsetAsync(d_T_rk_chunk.get(), 0, tot_trk_el * sizeof(double), stream_handle));
            if (any_zero_tl && tot_tl_el > 0) CHECK_CUDA(cudaMemsetAsync(d_T_l_chunk.get(), 0, tot_tl_el * sizeof(double), stream_handle));
            if (any_zero_t1 && tot_t1_el > 0) CHECK_CUDA(cudaMemsetAsync(d_T1_chunk.get(), 0, tot_t1_el * sizeof(double), stream_handle));

            // 2e. Build S_stack_chunk for all B_proj triplets at once!
            if (tot_s_el > 0) {
                if (st.g_pno_on_gpu) {
                    const int n_sp = static_cast<int>(h_chunk_stack_spans.size());
                    ensure_sync(d_chunk_stack_spans, std::max<size_t>(1, h_chunk_stack_spans.size()), "T0 chunk_stack_spans");
                    ensure_sync(d_M_stack_chunk, std::max<size_t>(1, tot_m_el), "T0 M_stack_chunk");
                    if (n_sp > 0) {
                        CHECK_CUDA(cudaMemcpyAsync(d_chunk_stack_spans.get(), h_chunk_stack_spans.data(),
                                                   n_sp * sizeof(TriplesChunkStackSpan), cudaMemcpyHostToDevice, stream_handle));
                        triples_gather_g_stack_chunk_kernel<<<static_cast<unsigned int>(n_sp), 256, 0, stream_handle>>>(
                            n_sp, st.nbf, d_chunk_stack_spans.get(), d_chunk_paos.get(), st.d_G_pno.get(), d_M_stack_chunk.get());
                        CHECK_CUDA(cudaGetLastError());
                    }
                    h_s_stack_ops.clear();
                    h_s_stack_ops.reserve(B_proj);
                    for (int pb = 0; pb < B_proj; ++pb) {
                        if (pb_sum_npno[pb] <= 0) continue;
                        const int b = valid_b[p_start + pb];
                        const int ijk = active_triplets[pos + b];
                        const int npao_u = static_cast<int>(args.lmotriplet_to_paos[ijk].size());
                        const int ntno_u = args.n_tno[ijk];
                        h_s_stack_ops.push_back({
                            CUBLAS_OP_N, CUBLAS_OP_N,
                            ntno_u, pb_sum_npno[pb], npao_u,
                            ntno_u, npao_u, ntno_u,
                            1.0, 0.0,
                            t_x_ptrs[ijk],
                            d_M_stack_chunk.get() + pb_m_off[pb],
                            d_S_stack_chunk.get() + pb_s_off[pb],
                        });
                    }
                    grp_s_stack.run(h_s_stack_ops, stream_handle);
                } else {
                    for (int pb = 0; pb < B_proj; ++pb) {
                        const int b = valid_b[p_start + pb];
                        const int ijk = active_triplets[pos + b];
                        const int npao_u = static_cast<int>(args.lmotriplet_to_paos[ijk].size());
                        const int ntno_u = args.n_tno[ijk];
                        const int* d_paos_b = d_chunk_paos.get() + h_pao_off[b];
                        const double* d_X_tno = t_x_ptrs[ijk];
                        for (const auto& pr : pb_pairs[pb]) {
                            const int np = pr.np;
                            const int npa_u = static_cast<int>(st.u_paos[pr.u].size());
                            if (np == 0 || npa_u == 0) continue;
                            ensure_sync(d_fb_paos_u, npa_u, "T0 fb paos_u");
                            ensure_sync(d_fb_s_rect, static_cast<size_t>(npa_u) * npao_u, "T0 fb s_rect");
                            ensure_sync(d_fb_m_pair, static_cast<size_t>(np) * npao_u, "T0 fb m_pair");
                            CHECK_CUDA(cudaMemcpyAsync(d_fb_paos_u.get(), st.u_paos[pr.u].data(), npa_u * sizeof(int), cudaMemcpyHostToDevice, stream_handle));
                            triples_gather_s_rect_kernel<<<static_cast<unsigned int>(npa_u), 128, 0, stream_handle>>>(
                                npa_u, npao_u, st.nbf, d_fb_paos_u.get(), d_paos_b, st.d_S_pao.get(), d_fb_s_rect.get());
                            CHECK_CUDA(cudaGetLastError());
                            CHECK_CUBLAS(cublasDgemm(cublas_handle, CUBLAS_OP_N, CUBLAS_OP_T, npao_u, np, npa_u, &one,
                                                     d_fb_s_rect.get(), npao_u, st.d_X_pno.get() + st.u_x_off[pr.u], np,
                                                     &zero, d_fb_m_pair.get(), npao_u));
                            CHECK_CUBLAS(cublasDgemm(cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N, ntno_u, np, npao_u, &one,
                                                     d_X_tno, ntno_u, d_fb_m_pair.get(), npao_u,
                                                     &zero, d_S_stack_chunk.get() + pb_s_off[pb] + static_cast<size_t>(pr.row_off) * ntno_u, ntno_u));
                        }
                    }
                }
            }

            // 2f. Project ALL T_rk, T_l, and T1 across all B_proj triplets in 3 grouped-batched cuBLAS calls!
            if (!h_t2_recs.empty()) {
                const size_t n_rec = h_t2_recs.size();
                h_s1.resize(n_rec);
                h_s2.resize(n_rec);
                for (size_t ri = 0; ri < n_rec; ++ri) {
                    const auto& rc = h_t2_recs[ri];
                    const double* S_u = d_S_stack_chunk.get() + rc.s_off;
                    const double* T2_p = st.d_T2.get() + st.p_t2_off[rc.pair_idx];
                    double* tp = d_proj_tmp.get() + rc.tmp_off;
                    double* dst = (rc.is_rk ? d_T_rk_chunk.get() : d_T_l_chunk.get()) + rc.dst_off;
                    h_s1[ri] = {CUBLAS_OP_N, CUBLAS_OP_T, rc.np, rc.ntno_u, rc.np, rc.np, rc.ntno_u, rc.np, 1.0, 0.0, T2_p, S_u, tp};
                    h_s2[ri] = {CUBLAS_OP_N, CUBLAS_OP_N, rc.ntno_u, rc.ntno_u, rc.np, rc.ntno_u, rc.np, rc.ntno_u, 1.0, 0.0, S_u, tp, dst};
                }
                grp_s1.run(h_s1, stream_handle);
                grp_s2.run(h_s2, stream_handle);
            }
            if (!h_t1_recs.empty()) {
                h_t1_ops.resize(h_t1_recs.size());
                for (size_t ri = 0; ri < h_t1_recs.size(); ++ri) {
                    const auto& rc = h_t1_recs[ri];
                    h_t1_ops[ri] = {
                        CUBLAS_OP_N, CUBLAS_OP_N,
                        rc.ntno_u, 1, rc.np,
                        rc.ntno_u, rc.np, rc.ntno_u,
                        1.0, 0.0,
                        d_S_stack_chunk.get() + rc.s_off,
                        st.d_T1.get() + st.i_t1_off[rc.diag_lmo],
                        d_T1_chunk.get() + rc.dst_off,
                    };
                }
                grp_t1.run(h_t1_ops, stream_handle);
            }
            ev_proj1[proj_ev_idx].record(stream_handle);

            // 2d + 2g + 2h + 2i across all B_proj triplets in this projection sub-chunk
            if (st.df_ab_on_gpu) {
                // Phase 6E / 8B: Chunk-batched atom-centric shared-Q_c q_vv+K + Eq.109a/b + fused W/V/T!
                // Works for Pass 1/2, Tier-1 direct GPU iter, AND Tier-2/3 save_memory via batched async D2H!
                const size_t kw_budget = std::max<size_t>(16ULL << 20, std::min<size_t>(4096ULL << 20, rem_work / 6));
                const size_t n_wvt_bufs = args.save_memory ? 3 : 2;
                int v0 = 0;
                while (v0 < B_proj) {
                    size_t tot_k3 = 0, tot_wp = 0, tot_vt = 0;
                    int v1 = v0;
                    while (v1 < B_proj) {
                        const int b = valid_b[p_start + v1];
                        const int ijk = active_triplets[pos + b];
                        const size_t nt = static_cast<size_t>(args.n_tno[ijk]);
                        const size_t nt3 = nt * nt * nt;
                        const size_t add_k3 = 3 * nt3;
                        const size_t add_wp = 6 * nt3;
                        const size_t add_vt = keep_iter_on_gpu ? 0 : nt3;
                        const size_t try_bytes =
                            (tot_k3 + add_k3 + tot_wp + add_wp + n_wvt_bufs * (tot_vt + add_vt)) * sizeof(double);
                        if (v1 > v0 && try_bytes > kw_budget) break;
                        tot_k3 += add_k3;
                        tot_wp += add_wp;
                        tot_vt += add_vt;
                        ++v1;
                    }
                    const int B_vv = v1 - v0;
                    const int ev_idx = prev_valid_cnt++;
                    ev_qvv0[ev_idx].record(stream_handle);

                    ensure_sync(d_K_3vvv, std::max<size_t>(1, tot_k3), "T0 K_3vvv_batch");

                    std::vector<size_t> k3_off(B_vv), wp_off(B_vv), vt_off(B_vv);
                    std::vector<int> q_cur(B_vv, 0), v_naux(B_vv), v_npao(B_vv), v_ntno(B_vv);
                    std::vector<size_t> v_per_q(B_vv);
                    size_t c_k3 = 0, c_wp = 0, c_vt = 0;
                    for (int vi = 0; vi < B_vv; ++vi) {
                        const int pb = v0 + vi;
                        const int b = valid_b[p_start + pb];
                        const int ijk = active_triplets[pos + b];
                        const int naux_u = static_cast<int>(args.lmotriplet_to_ribfs[ijk].size());
                        const int npao_u = static_cast<int>(args.lmotriplet_to_paos[ijk].size());
                        const int ntno_u = args.n_tno[ijk];
                        const size_t nt2 = static_cast<size_t>(ntno_u) * ntno_u;
                        const size_t nt3 = nt2 * ntno_u;
                        k3_off[vi] = c_k3;
                        wp_off[vi] = c_wp;
                        vt_off[vi] = c_vt;
                        c_k3 += 3 * nt3;
                        c_wp += 6 * nt3;
                        if (!keep_iter_on_gpu) c_vt += nt3;
                        v_naux[vi] = naux_u;
                        v_npao[vi] = npao_u;
                        v_ntno[vi] = ntno_u;
                        v_per_q[vi] = (static_cast<size_t>(npao_u) * npao_u +
                                       static_cast<size_t>(npao_u) * ntno_u + nt2) * sizeof(double);
                    }

                    // Phase 8B: Atom-centric shared-Q_c q_vv+K across B_vv spatially-clustered triplets.
                    // Verify each triplet's ribfs is a sequence of unique contiguous per-atom runs matching
                    // across all triplets in this sub-chunk (always true in DLPNO; falls back cleanly otherwise).
                    struct AtomTripletRef {
                        int vi;
                        int q_start;
                    };
                    std::vector<std::vector<int>> atom_q_ref(st.natom);
                    std::vector<std::vector<AtomTripletRef>> atom_members(st.natom);
                    std::vector<int> atom_seen_vi(st.natom, -1);
                    bool use_atom_shared = (B_vv >= 1 && tot_k3 > 0);
                    for (int vi = 0; vi < B_vv && use_atom_shared; ++vi) {
                        const int pb = v0 + vi;
                        const int b = valid_b[p_start + pb];
                        const int ijk = active_triplets[pos + b];
                        const auto& ribfs = args.lmotriplet_to_ribfs[ijk];
                        const int nf_vi = static_cast<int>(ribfs.size());
                        int qp = 0;
                        while (qp < nf_vi) {
                            const int c = st.q_to_center[ribfs[qp]];
                            if (atom_seen_vi[c] == vi) {
                                use_atom_shared = false;
                                break;
                            }
                            atom_seen_vi[c] = vi;
                            const int q_start = qp;
                            while (qp < nf_vi && st.q_to_center[ribfs[qp]] == c) ++qp;
                            const int run_len = qp - q_start;
                            if (atom_q_ref[c].empty()) {
                                atom_q_ref[c].assign(ribfs.begin() + q_start, ribfs.begin() + qp);
                            } else {
                                if (static_cast<int>(atom_q_ref[c].size()) != run_len ||
                                    !std::equal(atom_q_ref[c].begin(), atom_q_ref[c].end(), ribfs.begin() + q_start)) {
                                    use_atom_shared = false;
                                    break;
                                }
                            }
                            atom_members[c].push_back({vi, q_start});
                        }
                    }

                    if (use_atom_shared) {
                        CHECK_CUDA(cudaMemsetAsync(d_K_3vvv.get(), 0, tot_k3 * sizeof(double), stream_handle));

                        struct AtomSubGroup {
                            int atom_c;
                            int n_q_c;
                            std::vector<int> u_list;
                            std::vector<int> uc_list;
                            std::vector<int> vi_list;
                            std::vector<int> q_start_list;
                            std::vector<int> col_off_list;
                            int N_G = 0;
                            size_t sum_nt2 = 0;
                            size_t per_q_el = 0;
                            size_t x_el = 0;
                            int q_cur = 0;
                        };
                        std::vector<AtomSubGroup> atom_groups;
                        atom_groups.reserve(static_cast<size_t>(st.natom) * 2);

                        const size_t max_per_q_bytes = std::max<size_t>(4ULL << 20, tile_scratch_budget / 4);
                        const size_t max_x_bytes = std::max<size_t>(2ULL << 20, tile_scratch_budget / 8);

                        auto next_mark = [&]() -> int {
                            if (pao_mark_tag >= 2000000000) {
                                std::fill(pao_mark.begin(), pao_mark.end(), -1);
                                pao_mark_tag = 0;
                            }
                            return ++pao_mark_tag;
                        };

                        auto roofline_cost = [](double m_u, double n_g) -> double {
                            const double ramp = std::min(1.0, n_g / 512.0);
                            const double n_eff = 32.0 + 30.0 * ramp;
                            return (m_u * m_u) * (3.0 + std::max(1.0, n_g / n_eff));
                        };

                        struct AtomCand {
                            int vi;
                            int q_start;
                            int ijk;
                            int nt_vi;
                            int act_vi;
                            uint64_t mask;
                        };
                        std::vector<AtomCand> cands;
                        std::vector<uint8_t> cand_used;

                        for (int c = 0; c < st.natom; ++c) {
                            const auto& mems = atom_members[c];
                            if (mems.empty()) continue;
                            const auto& pao_d = args.riatom_to_paos_ext_dense[c];
                            const int n_q_c = static_cast<int>(atom_q_ref[c].size());
                            if (n_q_c <= 0) continue;

                            cands.clear();
                            cands.reserve(mems.size());
                            for (const auto& ref : mems) {
                                const int vi = ref.vi;
                                const int pb = v0 + vi;
                                const int b = valid_b[p_start + pb];
                                const int ijk = active_triplets[pos + b];
                                const auto& paos_vi = args.lmotriplet_to_paos[ijk];
                                const int nt_vi = v_ntno[vi];
                                if (nt_vi <= 0 || paos_vi.empty() || t_x_ptrs[ijk] == nullptr) continue;
                                int act_vi = 0;
                                for (int u : paos_vi) {
                                    if (pao_d[u] >= 0) ++act_vi;
                                }
                                if (act_vi == 0) continue;
                                cands.push_back({vi, ref.q_start, ijk, nt_vi, act_vi, t_pao_mask[ijk]});
                            }
                            if (cands.empty()) continue;

                            const int n_cands = static_cast<int>(cands.size());
                            cand_used.assign(static_cast<size_t>(n_cands), 0);
                            int n_rem = n_cands;

                            while (n_rem > 0) {
                                int seed = -1;
                                for (int ci = 0; ci < n_cands; ++ci) {
                                    if (cand_used[ci]) continue;
                                    if (seed < 0 || cands[ci].act_vi < cands[seed].act_vi) seed = ci;
                                }
                                AtomSubGroup cur;
                                cur.atom_c = c;
                                cur.n_q_c = n_q_c;
                                const int tag = next_mark();
                                double cur_sum_npao2 = 0.0;
                                uint64_t cur_mask = 0ULL;

                                auto add_cand_to_cur = [&](int ci) {
                                    const auto& cd = cands[ci];
                                    const auto& paos_vi = args.lmotriplet_to_paos[cd.ijk];
                                    for (int u : paos_vi) {
                                        if (pao_d[u] >= 0 && pao_mark[u] != tag) {
                                            pao_mark[u] = tag;
                                            cur.u_list.push_back(u);
                                        }
                                    }
                                    cur.vi_list.push_back(cd.vi);
                                    cur.q_start_list.push_back(cd.q_start);
                                    cur.col_off_list.push_back(cur.N_G);
                                    cur.N_G += cd.nt_vi;
                                    cur.sum_nt2 += static_cast<size_t>(cd.nt_vi) * static_cast<size_t>(cd.nt_vi);
                                    cur_sum_npao2 += static_cast<double>(cd.act_vi) * static_cast<double>(cd.act_vi);
                                    cur_mask |= cd.mask;
                                    cand_used[ci] = 1;
                                    --n_rem;
                                };

                                add_cand_to_cur(seed);

                                while (n_rem > 0) {
                                    int best = -1;
                                    int best_new_bits = 100;
                                    for (int ci = 0; ci < n_cands; ++ci) {
                                        if (cand_used[ci]) continue;
                                        const int nb = __builtin_popcountll(cands[ci].mask & ~cur_mask);
                                        if (best < 0 || nb < best_new_bits ||
                                            (nb == best_new_bits && cands[ci].act_vi < cands[best].act_vi)) {
                                            best = ci;
                                            best_new_bits = nb;
                                        }
                                    }
                                    const auto& cd = cands[best];
                                    const auto& paos_vi = args.lmotriplet_to_paos[cd.ijk];
                                    int added = 0;
                                    for (int u : paos_vi) {
                                        if (pao_d[u] >= 0 && pao_mark[u] != tag) ++added;
                                    }
                                    const size_t new_m_U = cur.u_list.size() + static_cast<size_t>(added);
                                    const size_t new_N_G = static_cast<size_t>(cur.N_G) + static_cast<size_t>(cd.nt_vi);
                                    const size_t new_sum_nt2 =
                                        cur.sum_nt2 + static_cast<size_t>(cd.nt_vi) * static_cast<size_t>(cd.nt_vi);
                                    const size_t new_x_bytes = new_m_U * new_N_G * sizeof(double);
                                    const size_t new_per_q_bytes =
                                        (new_m_U * new_m_U + new_m_U * new_N_G + new_sum_nt2) * sizeof(double);
                                    const double new_avg_np2 =
                                        (cur_sum_npao2 + static_cast<double>(cd.act_vi) * static_cast<double>(cd.act_vi)) /
                                        static_cast<double>(cur.vi_list.size() + 1);

                                    if (new_per_q_bytes > max_per_q_bytes || new_x_bytes > max_x_bytes ||
                                        static_cast<double>(new_m_U) * static_cast<double>(new_m_U) > 2.2 * new_avg_np2) {
                                        break;
                                    }
                                    const double c_merged =
                                        roofline_cost(static_cast<double>(new_m_U), static_cast<double>(new_N_G));
                                    const double c_sep =
                                        roofline_cost(static_cast<double>(cur.u_list.size()), static_cast<double>(cur.N_G)) +
                                        roofline_cost(static_cast<double>(cd.act_vi), static_cast<double>(cd.nt_vi));
                                    if (c_merged >= c_sep) {
                                        break;
                                    }
                                    add_cand_to_cur(best);
                                }

                                if (!cur.vi_list.empty() && !cur.u_list.empty()) {
                                    std::sort(cur.u_list.begin(), cur.u_list.end());
                                    cur.uc_list.resize(cur.u_list.size());
                                    for (size_t idx = 0; idx < cur.u_list.size(); ++idx) {
                                        cur.uc_list[idx] = pao_d[cur.u_list[idx]];
                                    }
                                    const size_t m_U = cur.u_list.size();
                                    cur.x_el = m_U * static_cast<size_t>(cur.N_G);
                                    cur.per_q_el = m_U * m_U + cur.x_el + cur.sum_nt2;
                                    atom_grp_cnt++;
                                    atom_grp_triplets += cur.vi_list.size();
                                    const double avg_np2 = cur_sum_npao2 / static_cast<double>(cur.vi_list.size());
                                    if (avg_np2 > 0.0) {
                                        atom_grp_exp_sum += (static_cast<double>(m_U) * static_cast<double>(m_U)) / avg_np2;
                                    }
                                    atom_groups.push_back(std::move(cur));
                                }
                            }
                        }

                        // Wave loop over atom sub-groups: pack multiple atoms per wave up to tile_scratch_budget.
                        const size_t n_ag = atom_groups.size();
                        size_t ag_start = 0;
                        while (ag_start < n_ag) {
                            while (ag_start < n_ag && atom_groups[ag_start].q_cur >= atom_groups[ag_start].n_q_c) {
                                ++ag_start;
                            }
                            if (ag_start >= n_ag) break;

                            struct WaveSlice {
                                size_t gi;
                                int q0_c;
                                int qb_c;
                            };
                            std::vector<WaveSlice> w_slices;
                            size_t used_b = 0;
                            size_t w_t1 = 0, w_t2 = 0, w_t3 = 0, w_x = 0;
                            int max_m_U = 0;

                            for (size_t gi = ag_start; gi < n_ag; ++gi) {
                                auto& G = atom_groups[gi];
                                const int rq = G.n_q_c - G.q_cur;
                                if (rq <= 0) continue;
                                const size_t x_b = G.x_el * sizeof(double);
                                const size_t pq_b = std::max<size_t>(1, G.per_q_el * sizeof(double));
                                if (!w_slices.empty()) {
                                    if (used_b + x_b + pq_b > tile_scratch_budget) break;
                                    if (w_slices.size() >= 32768) break;
                                }
                                const size_t avail_b = (tile_scratch_budget > used_b + x_b) ? (tile_scratch_budget - used_b - x_b) : 0;
                                int take = static_cast<int>(std::min<size_t>(
                                    static_cast<size_t>(std::min(rq, 256)),
                                    std::max<size_t>(1, avail_b / pq_b)));
                                w_slices.push_back({gi, G.q_cur, take});
                                const size_t m_U = G.u_list.size();
                                w_x += G.x_el;
                                w_t1 += static_cast<size_t>(take) * m_U * m_U;
                                w_t2 += static_cast<size_t>(take) * m_U * static_cast<size_t>(G.N_G);
                                w_t3 += static_cast<size_t>(take) * G.sum_nt2;
                                used_b += x_b + static_cast<size_t>(take) * pq_b;
                                max_m_U = std::max(max_m_U, static_cast<int>(m_U));
                                G.q_cur += take;
                                if (take < rq) break;  // this group filled the wave budget
                            }

                            ensure_sync(d_vv_tile1, std::max<size_t>(1, w_t1), "T0 atom vv_tile1");
                            ensure_sync(d_vv_tile2, std::max<size_t>(1, w_t2), "T0 atom vv_tile2");
                            ensure_sync(d_vv_tile3, std::max<size_t>(1, w_t3), "T0 atom vv_tile3");
                            ensure_sync(d_X_stack, std::max<size_t>(1, w_x), "T0 atom X_stack");

                            h_xstack_items.clear();
                            h_xstack_u_map.clear();
                            h_qab_atom_groups.clear();
                            h_atom_q_list.clear();
                            h_atom_uc_list.clear();
                            h_vv1_ops.clear();
                            h_vv2_ops.clear();
                            std::vector<TriplesGrpGemmOp> h_vv1_big;
                            std::vector<int> wave_atoms;
                            h_kvvv_by_atom.clear();

                            size_t off_x = 0, off1 = 0, off2 = 0, off3 = 0;
                            for (const auto& ws : w_slices) {
                                const auto& G = atom_groups[ws.gi];
                                const int c = G.atom_c;
                                const int m_U = static_cast<int>(G.u_list.size());
                                const int qb_c = ws.qb_c;
                                const int q0_c = ws.q0_c;
                                double* p_x = d_X_stack.get() + off_x;
                                double* p_t1 = d_vv_tile1.get() + off1;
                                double* p_t2 = d_vv_tile2.get() + off2;
                                double* p_t3_grp = d_vv_tile3.get() + off3;

                                int a_slot = atom_wave_slot[c];
                                if (a_slot < 0) {
                                    a_slot = static_cast<int>(wave_atoms.size());
                                    atom_wave_slot[c] = a_slot;
                                    wave_atoms.push_back(c);
                                    h_kvvv_by_atom.emplace_back();
                                }
                                auto& kv_atom_ops = h_kvvv_by_atom[a_slot];

                                for (int idx = 0; idx < m_U; ++idx) pao_to_ug[G.u_list[idx]] = idx;
                                const int q_list_off = static_cast<int>(h_atom_q_list.size());
                                h_atom_q_list.insert(h_atom_q_list.end(),
                                                     atom_q_ref[c].begin() + q0_c,
                                                     atom_q_ref[c].begin() + q0_c + qb_c);
                                const int uc_list_off = static_cast<int>(h_atom_uc_list.size());
                                h_atom_uc_list.insert(h_atom_uc_list.end(), G.uc_list.begin(), G.uc_list.end());

                                h_qab_atom_groups.push_back({c, q_list_off, qb_c, uc_list_off, m_U, p_t1});

                                const TriplesGrpGemmOp vv1_op{
                                    CUBLAS_OP_N, CUBLAS_OP_N,
                                    G.N_G, qb_c * m_U, m_U,
                                    G.N_G, m_U, G.N_G,
                                    1.0, 0.0,
                                    p_x, p_t1, p_t2,
                                };
                                if (G.N_G >= 512 && qb_c * m_U >= 2048) {
                                    h_vv1_big.push_back(vv1_op);
                                } else {
                                    h_vv1_ops.push_back(vv1_op);
                                }

                                const size_t y_q_stride = static_cast<size_t>(m_U) * static_cast<size_t>(G.N_G);
                                size_t t3_vi_off = 0;
                                for (size_t mi = 0; mi < G.vi_list.size(); ++mi) {
                                    const int vi = G.vi_list[mi];
                                    const int pb = v0 + vi;
                                    const int b = valid_b[p_start + pb];
                                    const int ijk = active_triplets[pos + b];
                                    const auto& paos_vi = args.lmotriplet_to_paos[ijk];
                                    const int npao_vi = static_cast<int>(paos_vi.size());
                                    const int nt_vi = v_ntno[vi];
                                    const int col_off = G.col_off_list[mi];
                                    const int q_start_vi = G.q_start_list[mi];
                                    const size_t nt2 = static_cast<size_t>(nt_vi) * static_cast<size_t>(nt_vi);
                                    const size_t nt3 = nt2 * static_cast<size_t>(nt_vi);

                                    const int map_off = static_cast<int>(h_xstack_u_map.size());
                                    for (int u : paos_vi) h_xstack_u_map.push_back(pao_to_ug[u]);
                                    h_xstack_items.push_back({
                                        t_x_ptrs[ijk], p_x, map_off, npao_vi, nt_vi, col_off, G.N_G,
                                    });

                                    double* p_t3_vi = p_t3_grp + t3_vi_off;
                                    const double* x_vi_col = p_x + static_cast<size_t>(col_off);
                                    for (int ql = 0; ql < qb_c; ++ql) {
                                        h_vv2_ops.push_back({
                                            CUBLAS_OP_N, CUBLAS_OP_T,
                                            nt_vi, nt_vi, m_U,
                                            G.N_G, G.N_G, nt_vi,
                                            1.0, 0.0,
                                            p_t2 + static_cast<size_t>(ql) * y_q_stride + static_cast<size_t>(col_off),
                                            x_vi_col,
                                            p_t3_vi + static_cast<size_t>(ql) * nt2,
                                        });
                                    }

                                    const double* Zv_b = d_Zv_chunk.get() + static_cast<size_t>(b) * yv_stride;
                                    double* k3_base = d_K_3vvv.get() + k3_off[vi];
                                    for (int g = 0; g < 3; ++g) {
                                        kv_atom_ops.push_back({
                                            CUBLAS_OP_N, CUBLAS_OP_T,
                                            static_cast<int>(nt2), nt_vi, qb_c,
                                            static_cast<int>(nt2), T3, static_cast<int>(nt2),
                                            1.0, 1.0,
                                            p_t3_vi,
                                            Zv_b + static_cast<size_t>(q_start_vi + q0_c) * T3 + static_cast<size_t>(g) * T_max,
                                            k3_base + static_cast<size_t>(g) * nt3,
                                        });
                                    }
                                    t3_vi_off += static_cast<size_t>(qb_c) * nt2;
                                }
                                for (int idx = 0; idx < m_U; ++idx) pao_to_ug[G.u_list[idx]] = -1;

                                off_x += G.x_el;
                                off1 += static_cast<size_t>(qb_c) * static_cast<size_t>(m_U) * static_cast<size_t>(m_U);
                                off2 += static_cast<size_t>(qb_c) * y_q_stride;
                                off3 += static_cast<size_t>(qb_c) * G.sum_nt2;
                            }
                            for (int c : wave_atoms) atom_wave_slot[c] = -1;

                            ensure_sync(d_xstack_items, std::max<size_t>(1, h_xstack_items.size()), "T0 xstack_items");
                            ensure_sync(d_xstack_u_map, std::max<size_t>(1, h_xstack_u_map.size()), "T0 xstack_u_map");
                            ensure_sync(d_qab_atom_groups, std::max<size_t>(1, h_qab_atom_groups.size()), "T0 qab_atom_groups");
                            ensure_sync(d_atom_q_list, std::max<size_t>(1, h_atom_q_list.size()), "T0 atom_q_list");
                            ensure_sync(d_atom_uc_list, std::max<size_t>(1, h_atom_uc_list.size()), "T0 atom_uc_list");

                            CHECK_CUDA(cudaMemcpyAsync(d_xstack_items.get(), h_xstack_items.data(),
                                                       h_xstack_items.size() * sizeof(TriplesXStackItem),
                                                       cudaMemcpyHostToDevice, stream_handle));
                            CHECK_CUDA(cudaMemcpyAsync(d_xstack_u_map.get(), h_xstack_u_map.data(),
                                                       h_xstack_u_map.size() * sizeof(int),
                                                       cudaMemcpyHostToDevice, stream_handle));
                            CHECK_CUDA(cudaMemcpyAsync(d_qab_atom_groups.get(), h_qab_atom_groups.data(),
                                                       h_qab_atom_groups.size() * sizeof(TriplesQabAtomGroup),
                                                       cudaMemcpyHostToDevice, stream_handle));
                            CHECK_CUDA(cudaMemcpyAsync(d_atom_q_list.get(), h_atom_q_list.data(),
                                                       h_atom_q_list.size() * sizeof(int),
                                                       cudaMemcpyHostToDevice, stream_handle));
                            CHECK_CUDA(cudaMemcpyAsync(d_atom_uc_list.get(), h_atom_uc_list.data(),
                                                       h_atom_uc_list.size() * sizeof(int),
                                                       cudaMemcpyHostToDevice, stream_handle));

                            if (prev_wave_cnt >= ev_qvv_waves.size()) {
                                ev_qvv_waves.emplace_back();
                            }
                            auto& wev = ev_qvv_waves[prev_wave_cnt++];
                            wev.e0.record(stream_handle);

                            CHECK_CUDA(cudaMemsetAsync(d_X_stack.get(), 0, w_x * sizeof(double), stream_handle));
                            triples_scatter_x_stack_kernel<<<static_cast<unsigned int>(h_xstack_items.size()), 128, 0, stream_handle>>>(
                                static_cast<int>(h_xstack_items.size()), d_xstack_items.get(), d_xstack_u_map.get());
                            CHECK_CUDA(cudaGetLastError());

                            triples_gather_qab_atom_kernel<<<
                                dim3(static_cast<unsigned int>(max_m_U), static_cast<unsigned int>(h_qab_atom_groups.size()), 1),
                                256, 0, stream_handle>>>(
                                static_cast<int>(h_qab_atom_groups.size()), d_qab_atom_groups.get(),
                                d_atom_q_list.get(), d_atom_uc_list.get(),
                                st.d_atom_npao.get(), st.d_atom_uv_off.get(), st.d_atom_uv_map.get(),
                                st.d_qab_off.get(), st.d_qab_data.get());
                            CHECK_CUDA(cudaGetLastError());
                            wev.e1.record(stream_handle);

                            for (const auto& op : h_vv1_big) {
                                CHECK_CUBLAS(cublasDgemm(
                                    cublas_handle, op.opA, op.opB, op.m, op.n, op.k,
                                    &op.alpha, op.A, op.lda, op.B, op.ldb, &op.beta, op.C, op.ldc));
                            }
                            if (!h_vv1_ops.empty()) {
                                grp_vv1.run(h_vv1_ops, stream_handle);
                            }
                            wev.e2.record(stream_handle);

                            grp_vv2.run(h_vv2_ops, stream_handle);
                            wev.e3.record(stream_handle);

                            for (const auto& kv_ops : h_kvvv_by_atom) {
                                if (!kv_ops.empty()) grp_kvvv.run(kv_ops, stream_handle);
                            }
                            wev.e4.record(stream_handle);
                        }
                    } else {
                    // Fallback: original per-triplet q-waves (non-contiguous atom runs).
                    std::vector<int> v_ord(B_vv);
                    for (int vi = 0; vi < B_vv; ++vi) v_ord[vi] = vi;
                    std::sort(v_ord.begin(), v_ord.end(), [&](int a, int c) {
                        if (v_ntno[a] != v_ntno[c]) return v_ntno[a] < v_ntno[c];
                        return v_npao[a] < v_npao[c];
                    });

                    while (true) {
                        size_t rem_bytes = 0;
                        int n_rem = 0;
                        for (int vi = 0; vi < B_vv; ++vi) {
                            const int rq = v_naux[vi] - q_cur[vi];
                            if (rq > 0) {
                                rem_bytes += static_cast<size_t>(rq) * v_per_q[vi];
                                ++n_rem;
                            }
                        }
                        if (n_rem == 0) break;

                        std::vector<int> qb_vec(B_vv, 0);
                        size_t w_t1 = 0, w_t2 = 0, w_t3 = 0;
                        int max_npao_w = 0;
                        if (rem_bytes <= tile_scratch_budget) {
                            for (int vi : v_ord) {
                                const int rq = v_naux[vi] - q_cur[vi];
                                if (rq <= 0) continue;
                                qb_vec[vi] = rq;
                                const size_t npa = static_cast<size_t>(v_npao[vi]);
                                const size_t nt = static_cast<size_t>(v_ntno[vi]);
                                w_t1 += static_cast<size_t>(rq) * npa * npa;
                                w_t2 += static_cast<size_t>(rq) * npa * nt;
                                w_t3 += static_cast<size_t>(rq) * nt * nt;
                                max_npao_w = std::max(max_npao_w, v_npao[vi]);
                            }
                        } else {
                            size_t used_b = 0;
                            const double scale = static_cast<double>(tile_scratch_budget) / static_cast<double>(rem_bytes);
                            for (int vi : v_ord) {
                                const int rq = v_naux[vi] - q_cur[vi];
                                if (rq <= 0) continue;
                                int take = static_cast<int>(std::floor(static_cast<double>(rq) * scale));
                                if (take < 1) take = 1;
                                if (take > rq) take = rq;
                                const size_t add_b = static_cast<size_t>(take) * v_per_q[vi];
                                if (used_b > 0 && used_b + add_b > tile_scratch_budget) {
                                    const size_t left_b = (tile_scratch_budget > used_b) ? (tile_scratch_budget - used_b) : 0;
                                    const int fit = static_cast<int>(left_b / std::max<size_t>(1, v_per_q[vi]));
                                    if (fit <= 0) continue;
                                    take = std::min(take, fit);
                                }
                                qb_vec[vi] = take;
                                used_b += static_cast<size_t>(take) * v_per_q[vi];
                                const size_t npa = static_cast<size_t>(v_npao[vi]);
                                const size_t nt = static_cast<size_t>(v_ntno[vi]);
                                w_t1 += static_cast<size_t>(take) * npa * npa;
                                w_t2 += static_cast<size_t>(take) * npa * nt;
                                w_t3 += static_cast<size_t>(take) * nt * nt;
                                max_npao_w = std::max(max_npao_w, v_npao[vi]);
                            }
                        }

                        ensure_sync(d_vv_tile1, std::max<size_t>(1, w_t1), "T0 vv_tile1_batch");
                        ensure_sync(d_vv_tile2, std::max<size_t>(1, w_t2), "T0 vv_tile2_batch");
                        ensure_sync(d_vv_tile3, std::max<size_t>(1, w_t3), "T0 vv_tile3_batch");

                        h_qab_items.clear();
                        h_vv1_ops.clear();
                        h_vv2_ops.clear();
                        h_kvvv_ops.clear();
                        size_t off1 = 0, off2 = 0, off3 = 0;
                        for (int vi : v_ord) {
                            const int qb = qb_vec[vi];
                            if (qb <= 0) continue;
                            const int pb = v0 + vi;
                            const int b = valid_b[p_start + pb];
                            const int ijk = active_triplets[pos + b];
                            const auto& ribfs = args.lmotriplet_to_ribfs[ijk];
                            const int npao_u = v_npao[vi];
                            const int ntno_u = v_ntno[vi];
                            const size_t npa2 = static_cast<size_t>(npao_u) * npao_u;
                            const size_t npa_nt = static_cast<size_t>(npao_u) * ntno_u;
                            const size_t nt2 = static_cast<size_t>(ntno_u) * ntno_u;
                            const size_t nt3 = nt2 * ntno_u;
                            const int q0 = q_cur[vi];
                            const double* d_X_tno = t_x_ptrs[ijk];
                            const double* Zv_b = d_Zv_chunk.get() + static_cast<size_t>(b) * yv_stride;
                            double* p_t1 = d_vv_tile1.get() + off1;
                            double* p_t2 = d_vv_tile2.get() + off2;
                            double* p_t3 = d_vv_tile3.get() + off3;

                            for (int ql = 0; ql < qb; ++ql) {
                                h_qab_items.push_back({ribfs[q0 + ql], h_pao_off[b], npao_u, p_t1 + static_cast<size_t>(ql) * npa2});
                            }
                            h_vv1_ops.push_back({
                                CUBLAS_OP_N, CUBLAS_OP_N,
                                ntno_u, qb * npao_u, npao_u,
                                ntno_u, npao_u, ntno_u,
                                1.0, 0.0,
                                d_X_tno, p_t1, p_t2,
                            });
                            for (int ql = 0; ql < qb; ++ql) {
                                h_vv2_ops.push_back({
                                    CUBLAS_OP_N, CUBLAS_OP_T,
                                    ntno_u, ntno_u, npao_u,
                                    ntno_u, ntno_u, ntno_u,
                                    1.0, 0.0,
                                    p_t2 + static_cast<size_t>(ql) * npa_nt, d_X_tno, p_t3 + static_cast<size_t>(ql) * nt2,
                                });
                            }
                            const double beta = (q0 == 0) ? 0.0 : 1.0;
                            double* k3_base = d_K_3vvv.get() + k3_off[vi];
                            for (int g = 0; g < 3; ++g) {
                                h_kvvv_ops.push_back({
                                    CUBLAS_OP_N, CUBLAS_OP_T,
                                    static_cast<int>(nt2), ntno_u, qb,
                                    static_cast<int>(nt2), T3, static_cast<int>(nt2),
                                    1.0, beta,
                                    p_t3,
                                    Zv_b + static_cast<size_t>(q0) * T3 + static_cast<size_t>(g) * T_max,
                                    k3_base + static_cast<size_t>(g) * nt3,
                                });
                            }
                            off1 += static_cast<size_t>(qb) * npa2;
                            off2 += static_cast<size_t>(qb) * npa_nt;
                            off3 += static_cast<size_t>(qb) * nt2;
                            q_cur[vi] += qb;
                        }

                        const int n_qitems = static_cast<int>(h_qab_items.size());
                        ensure_sync(d_qab_items, std::max<size_t>(1, h_qab_items.size()), "T0 qab_items");
                        CHECK_CUDA(cudaMemcpyAsync(d_qab_items.get(), h_qab_items.data(),
                                                   h_qab_items.size() * sizeof(TriplesQabBatchItem),
                                                   cudaMemcpyHostToDevice, stream_handle));
                        const int use_smem = (max_npao_w <= 11000) ? 1 : 0;
                        const size_t smem_bytes = use_smem ? (static_cast<size_t>(max_npao_w) * sizeof(int)) : 0;
                        if (prev_wave_cnt >= ev_qvv_waves.size()) {
                            ev_qvv_waves.emplace_back();
                        }
                        auto& wev = ev_qvv_waves[prev_wave_cnt++];
                        wev.e0.record(stream_handle);
                        triples_gather_qab_batch_kernel<<<static_cast<unsigned int>(n_qitems), 256, smem_bytes, stream_handle>>>(
                            n_qitems, st.nbf, use_smem, d_qab_items.get(), d_chunk_paos.get(),
                            st.d_q_to_center.get(), st.d_atom_npao.get(), st.d_atom_pao_dense.get(),
                            st.d_atom_uv_off.get(), st.d_atom_uv_map.get(), st.d_qab_off.get(),
                            st.d_qab_data.get());
                        CHECK_CUDA(cudaGetLastError());
                        wev.e1.record(stream_handle);

                        grp_vv1.run(h_vv1_ops, stream_handle);
                        wev.e2.record(stream_handle);
                        grp_vv2.run(h_vv2_ops, stream_handle);
                        wev.e3.record(stream_handle);
                        grp_kvvv.run(h_kvvv_ops, stream_handle);
                        wev.e4.record(stream_handle);
                    }
                    }
                    ev_qvv1[ev_idx].record(stream_handle);

                    // 2g + 2h: Chunk-batched Eq.109a + Eq.109b + fused W/V/T + batched (T0) energy!
                    ev_wvt0[ev_idx].record(stream_handle);
                    ensure_sync(d_Wperms, std::max<size_t>(1, tot_wp), "T0 Wperms_batch");
                    if (!keep_iter_on_gpu) {
                        if (args.save_memory) ensure_sync(d_W_ijk, std::max<size_t>(1, tot_vt), "T0 W_batch");
                        ensure_sync(d_V_ijk, std::max<size_t>(1, tot_vt), "T0 V_batch");
                        ensure_sync(d_T_ijk, std::max<size_t>(1, tot_vt), "T0 T_batch");
                    }

                    h_109a_ops.clear();
                    h_109b_ops.clear();
                    h_wvt_descs.resize(B_vv);
                    h_batch_nt.clear();
                    h_batch_ijk.clear();
                    h_batch_vt_off.clear();
                    h_batch_pref.clear();
                    size_t max_npad3 = 1;

                    for (int vi = 0; vi < B_vv; ++vi) {
                        const int pb = v0 + vi;
                        const int b = valid_b[p_start + pb];
                        const int ijk = active_triplets[pos + b];
                        int i, j, k;
                        std::tie(i, j, k) = args.ijk_to_i_j_k[ijk];
                        const int nlmo_u = static_cast<int>(args.lmotriplet_to_lmos[ijk].size());
                        const int ntno_u = v_ntno[vi];
                        const int npad_u = keep_iter_on_gpu ? t_n_pad[ijk] : ntno_u;
                        const size_t ntno2 = static_cast<size_t>(ntno_u) * ntno_u;
                        const size_t ntno3 = ntno2 * ntno_u;
                        max_npad3 = std::max(max_npad3, static_cast<size_t>(npad_u) * npad_u * npad_u);

                        const double* d_T_rk_b = d_T_rk_chunk.get() + pb_trk_off[pb];
                        const double* d_T_l_b = d_T_l_chunk.get() + pb_tl_off[pb];
                        const double* d_T1_b = d_T1_chunk.get() + pb_t1_off[pb];
                        const double* k3_base = d_K_3vvv.get() + k3_off[vi];
                        double* wp_base = d_Wperms.get() + wp_off[vi];

                        for (int g = 0; g < 3; ++g) {
                            h_109a_ops.push_back({
                                CUBLAS_OP_T, CUBLAS_OP_N,
                                2 * ntno_u, static_cast<int>(ntno2), ntno_u,
                                ntno_u, ntno_u, 2 * ntno_u,
                                1.0, 0.0,
                                d_T_rk_b + static_cast<size_t>(g) * 2 * ntno2,
                                k3_base + static_cast<size_t>(g) * ntno3,
                                wp_base + static_cast<size_t>(g) * 2 * ntno3,
                            });
                        }

                        const double* K_ooov_b = (L_max > 0) ? (d_K_ooov_chunk.get() + static_cast<size_t>(b) * kooov_stride) : nullptr;
                        if (nlmo_u > 0 && K_ooov_b) {
                            const double* K_ooov_ptrs[6] = {
                                K_ooov_b + static_cast<size_t>(1 * L_max) * T3 + 2 * T_max,
                                K_ooov_b + static_cast<size_t>(2 * L_max) * T3 + 1 * T_max,
                                K_ooov_b + static_cast<size_t>(0 * L_max) * T3 + 2 * T_max,
                                K_ooov_b + static_cast<size_t>(2 * L_max) * T3 + 0 * T_max,
                                K_ooov_b + static_cast<size_t>(0 * L_max) * T3 + 1 * T_max,
                                K_ooov_b + static_cast<size_t>(1 * L_max) * T3 + 0 * T_max,
                            };
                            for (int g = 0; g < 3; ++g) {
                                double* d_Wp = wp_base + static_cast<size_t>(g) * 2 * ntno3;
                                const double* d_Tl = d_T_l_b + static_cast<size_t>(g) * nlmo_u * ntno2;
                                h_109b_ops.push_back({
                                    CUBLAS_OP_N, CUBLAS_OP_T,
                                    ntno_u, static_cast<int>(ntno2), nlmo_u,
                                    T3, static_cast<int>(ntno2), 2 * ntno_u,
                                    -1.0, 1.0,
                                    K_ooov_ptrs[2 * g], d_Tl, d_Wp,
                                });
                                h_109b_ops.push_back({
                                    CUBLAS_OP_N, CUBLAS_OP_T,
                                    ntno_u, static_cast<int>(ntno2), nlmo_u,
                                    T3, static_cast<int>(ntno2), 2 * ntno_u,
                                    -1.0, 1.0,
                                    K_ooov_ptrs[2 * g + 1], d_Tl, d_Wp + ntno_u,
                                });
                            }
                        }

                        const double* K_vv_b = d_K_vv_chunk.get() + static_cast<size_t>(b) * kvv_stride;
                        double* w_dst = keep_iter_on_gpu
                                            ? (st.d_iter_W.get() + t_n3_off_use[ijk])
                                            : (args.save_memory ? (d_W_ijk.get() + vt_off[vi]) : nullptr);
                        double* v_dst = keep_iter_on_gpu ? (st.d_iter_V.get() + t_n3_off_use[ijk]) : (d_V_ijk.get() + vt_off[vi]);
                        double* t_dst = keep_iter_on_gpu ? (st.d_iter_T.get() + t_n3_off_use[ijk]) : (d_T_ijk.get() + vt_off[vi]);
                        h_wvt_descs[vi] = {
                            ntno_u, npad_u, T3,
                            st.f_lmo_diag[i] + st.f_lmo_diag[j] + st.f_lmo_diag[k],
                            wp_base + 0 * 2 * ntno3, wp_base + 1 * 2 * ntno3, wp_base + 2 * 2 * ntno3,
                            d_T1_b + 0 * ntno_u, d_T1_b + 1 * ntno_u, d_T1_b + 2 * ntno_u,
                            K_vv_b + static_cast<size_t>(1 * T_max) * T3 + 2 * T_max,
                            K_vv_b + static_cast<size_t>(0 * T_max) * T3 + 2 * T_max,
                            K_vv_b + static_cast<size_t>(0 * T_max) * T3 + 1 * T_max,
                            t_e_ptrs[ijk], w_dst, v_dst, t_dst,
                        };
                        if (!keep_iter_on_gpu) {
                            double prefactor = 1.0;
                            if (i == j && j == k) prefactor /= 6.0;
                            else if (i == j || j == k || i == k) prefactor /= 2.0;
                            h_batch_nt.push_back(ntno_u);
                            h_batch_ijk.push_back(ijk);
                            h_batch_vt_off.push_back(vt_off[vi]);
                            h_batch_pref.push_back(prefactor);
                        }
                    }

                    grp_109a.run(h_109a_ops, stream_handle);
                    if (!h_109b_ops.empty()) {
                        grp_109b.run(h_109b_ops, stream_handle);
                    }

                    ensure_sync(d_wvt_descs, B_vv, "T0 wvt_descs");
                    CHECK_CUDA(cudaMemcpyAsync(d_wvt_descs.get(), h_wvt_descs.data(),
                                               B_vv * sizeof(TriplesWvtBatchDesc), cudaMemcpyHostToDevice, stream_handle));
                    const unsigned int bpt_wvt = static_cast<unsigned int>(std::min<size_t>(32, std::max<size_t>(1, (max_npad3 + 255) / 256)));
                    triples_form_wvt_batch_kernel<<<dim3(bpt_wvt, static_cast<unsigned int>(B_vv)), 256, 0, stream_handle>>>(
                        B_vv, d_wvt_descs.get());
                    CHECK_CUDA(cudaGetLastError());

                    if (!keep_iter_on_gpu) {
                        ensure_sync(d_batch_nt, B_vv, "T0 batch_nt");
                        ensure_sync(d_batch_ijk, B_vv, "T0 batch_ijk");
                        ensure_sync(d_batch_vt_off, B_vv, "T0 batch_vt_off");
                        ensure_sync(d_batch_pref, B_vv, "T0 batch_pref");
                        CHECK_CUDA(cudaMemcpyAsync(d_batch_nt.get(), h_batch_nt.data(), B_vv * sizeof(int), cudaMemcpyHostToDevice, stream_handle));
                        CHECK_CUDA(cudaMemcpyAsync(d_batch_ijk.get(), h_batch_ijk.data(), B_vv * sizeof(int), cudaMemcpyHostToDevice, stream_handle));
                        CHECK_CUDA(cudaMemcpyAsync(d_batch_vt_off.get(), h_batch_vt_off.data(), B_vv * sizeof(size_t), cudaMemcpyHostToDevice, stream_handle));
                        CHECK_CUDA(cudaMemcpyAsync(d_batch_pref.get(), h_batch_pref.data(), B_vv * sizeof(double), cudaMemcpyHostToDevice, stream_handle));
                        triples_t_energy_batch_kernel<<<static_cast<unsigned int>(B_vv), 256, 0, stream_handle>>>(
                            B_vv, d_batch_nt.get(), d_batch_nt.get(), d_batch_vt_off.get(), d_batch_pref.get(),
                            d_V_ijk.get(), d_T_ijk.get(), d_e_ijk_all.get(), d_batch_ijk.get());
                        CHECK_CUDA(cudaGetLastError());
                    }
                    ev_wvt1[ev_idx].record(stream_handle);
                    if (args.save_memory && !keep_iter_on_gpu && tot_vt > 0) {
                        const double* src_ptrs[3] = {d_W_ijk.get(), d_V_ijk.get(), d_T_ijk.get()};
                        for (int tid = 0; tid < 3; ++tid) {
                            int vi0 = 0;
                            while (vi0 < B_vv) {
                                int vi1 = vi0;
                                size_t span_el = 0;
                                while (vi1 < B_vv) {
                                    const size_t nt_v = static_cast<size_t>(v_ntno[vi1]);
                                    const size_t n3_v = nt_v * nt_v * nt_v;
                                    if (vi1 > vi0 && span_el + n3_v > d2h_cap_elems) break;
                                    span_el += n3_v;
                                    ++vi1;
                                }
                                if (span_el == 0) {
                                    vi0 = vi1;
                                    continue;
                                }
                                const int s = d2h_cur_slot;
                                flush_d2h_slot(s);
                                auto& sl = d2h_slots[s];
                                sl.tensor_id = tid;
                                sl.ijks.clear();
                                sl.ntnos.clear();
                                sl.pin_offs.clear();
                                sl.ijks.reserve(vi1 - vi0);
                                sl.ntnos.reserve(vi1 - vi0);
                                sl.pin_offs.reserve(vi1 - vi0);
                                const size_t base_vt = vt_off[vi0];
                                for (int vi = vi0; vi < vi1; ++vi) {
                                    const int b_v = valid_b[p_start + v0 + vi];
                                    sl.ijks.push_back(active_triplets[pos + b_v]);
                                    sl.ntnos.push_back(v_ntno[vi]);
                                    sl.pin_offs.push_back(vt_off[vi] - base_vt);
                                }
                                CHECK_CUDA(cudaMemcpyAsync(h_d2h_pin[s].get(), src_ptrs[tid] + base_vt,
                                                           span_el * sizeof(double), cudaMemcpyDeviceToHost,
                                                           stream_handle));
                                ev_d2h[s].record(stream_handle);
                                d2h_armed[s] = true;
                                d2h_cur_slot ^= 1;
                                vi0 = vi1;
                            }
                        }
                    }
                    v0 = v1;
                }
            } else {
            // Host-streamed DF fallback: per-triplet loop
            for (int pb = 0; pb < B_proj; ++pb) {
                const int b = valid_b[p_start + pb];
                const int ijk = active_triplets[pos + b];
                int i, j, k;
                std::tie(i, j, k) = args.ijk_to_i_j_k[ijk];
                const auto& ribfs = args.lmotriplet_to_ribfs[ijk];
                const auto& lmos = args.lmotriplet_to_lmos[ijk];
                const auto& paos = args.lmotriplet_to_paos[ijk];
                const int naux_u = static_cast<int>(ribfs.size());
                const int nlmo_u = static_cast<int>(lmos.size());
                const int npao_u = static_cast<int>(paos.size());
                const int ntno_u = args.n_tno[ijk];
                const int npad_u = keep_iter_on_gpu ? t_n_pad[ijk] : ntno_u;

                const int ev_idx = prev_valid_cnt++;
                const int* d_ribfs_b = d_chunk_ribfs.get() + h_spans[b].ribf_off;
                const int* d_paos_b = d_chunk_paos.get() + h_pao_off[b];

                const size_t ntno2 = static_cast<size_t>(ntno_u) * ntno_u;
                const size_t ntno3 = ntno2 * ntno_u;
                const double* d_X_tno = t_x_ptrs[ijk];
                const double* d_e_tno = t_e_ptrs[ijk];
                const double* Zv_b = d_Zv_chunk.get() + static_cast<size_t>(b) * yv_stride;
                const double* K_ooov_b = (L_max > 0) ? (d_K_ooov_chunk.get() + static_cast<size_t>(b) * kooov_stride) : nullptr;
                const double* K_vv_b = d_K_vv_chunk.get() + static_cast<size_t>(b) * kvv_stride;

                const double* d_K_jokv = K_ooov_b ? (K_ooov_b + static_cast<size_t>(1 * L_max) * T3 + 2 * T_max) : nullptr;
                const double* d_K_kojv = K_ooov_b ? (K_ooov_b + static_cast<size_t>(2 * L_max) * T3 + 1 * T_max) : nullptr;
                const double* d_K_iokv = K_ooov_b ? (K_ooov_b + static_cast<size_t>(0 * L_max) * T3 + 2 * T_max) : nullptr;
                const double* d_K_koiv = K_ooov_b ? (K_ooov_b + static_cast<size_t>(2 * L_max) * T3 + 0 * T_max) : nullptr;
                const double* d_K_iojv = K_ooov_b ? (K_ooov_b + static_cast<size_t>(0 * L_max) * T3 + 1 * T_max) : nullptr;
                const double* d_K_joiv = K_ooov_b ? (K_ooov_b + static_cast<size_t>(1 * L_max) * T3 + 0 * T_max) : nullptr;
                const double* d_K_jk = K_vv_b + static_cast<size_t>(1 * T_max) * T3 + 2 * T_max;
                const double* d_K_ik = K_vv_b + static_cast<size_t>(0 * T_max) * T3 + 2 * T_max;
                const double* d_K_ij = K_vv_b + static_cast<size_t>(0 * T_max) * T3 + 1 * T_max;

                ev_qvv0[ev_idx].record(stream_handle);

                // 2d. Tiled q_vv PAO->TNO transform (shared-mem cached gather) + zero-padding StridedBatched K_3vvv!
                const size_t per_q_vv = (static_cast<size_t>(npao_u) * npao_u + static_cast<size_t>(npao_u) * ntno_u + ntno2) * sizeof(double);
                const int qb_max = static_cast<int>(std::max<size_t>(1, std::min<size_t>(naux_u, tile_scratch_budget / std::max<size_t>(1, per_q_vv))));
                ensure_sync(d_vv_tile1, static_cast<size_t>(qb_max) * npao_u * npao_u, "T0 vv_tile1");
                ensure_sync(d_vv_tile2, static_cast<size_t>(qb_max) * npao_u * ntno_u, "T0 vv_tile2");
                ensure_sync(d_vv_tile3, static_cast<size_t>(qb_max) * ntno2, "T0 vv_tile3");

                const int use_smem = (npao_u <= 11000) ? 1 : 0;
                const size_t smem_bytes = use_smem ? (static_cast<size_t>(npao_u) * sizeof(int)) : 0;

                for (int q0 = 0; q0 < naux_u; q0 += qb_max) {
                    const int qb = std::min(qb_max, naux_u - q0);
                    if (st.df_ab_on_gpu) {
                        triples_gather_qab_tile_kernel<<<static_cast<unsigned int>(qb), 256, smem_bytes, stream_handle>>>(
                            q0, qb, npao_u, st.nbf, use_smem, d_ribfs_b, d_paos_b,
                            st.d_q_to_center.get(), st.d_atom_npao.get(), st.d_atom_pao_dense.get(),
                            st.d_atom_uv_off.get(), st.d_atom_uv_map.get(), st.d_qab_off.get(),
                            st.d_qab_data.get(), d_vv_tile1.get());
                        CHECK_CUDA(cudaGetLastError());
                    } else {
                        const size_t t_el = static_cast<size_t>(qb) * npao_u * npao_u;
                        h_stage_vv.ensure(t_el, "T0 h_stage_vv");
                        double* hp = h_stage_vv.get();
                        std::memset(hp, 0, t_el * sizeof(double));
#pragma omp parallel for schedule(static) if (qb >= 16)
                        for (int ql = 0; ql < qb; ++ql) {
                            const int q = ribfs[q0 + ql];
                            const int c = st.q_to_center[q];
                            const auto& pao_d = args.riatom_to_paos_ext_dense[c];
                            const size_t npao_q = static_cast<size_t>(st.atom_npao[c]);
                            const int* uv_compact = args.riatom_to_pao_pairs_compact[c].data();
                            const double* qab_q = (args.qab[q]->rowdim() > 0) ? args.qab[q]->pointer()[0] : nullptr;
                            if (!qab_q || npao_q == 0) continue;
                            double* dst_q = hp + static_cast<size_t>(ql) * npao_u * npao_u;
                            for (int u = 0; u < npao_u; ++u) {
                                const int ul = pao_d[paos[u]];
                                if (ul < 0) continue;
                                const int* pr = uv_compact + static_cast<size_t>(ul) * npao_q;
                                double* row = dst_q + static_cast<size_t>(u) * npao_u;
                                for (int v = 0; v < npao_u; ++v) {
                                    const int vl = pao_d[paos[v]];
                                    if (vl < 0) continue;
                                    const int uv = pr[vl];
                                    if (uv >= 0) row[v] = qab_q[uv];
                                }
                            }
                        }
                        CHECK_CUDA(cudaMemcpyAsync(d_vv_tile1.get(), hp, t_el * sizeof(double), cudaMemcpyHostToDevice, stream_handle));
                    }

                    CHECK_CUBLAS(cublasDgemm(
                        cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N,
                        ntno_u, qb * npao_u, npao_u, &one,
                        d_X_tno, ntno_u, d_vv_tile1.get(), npao_u,
                        &zero, d_vv_tile2.get(), ntno_u));
                    CHECK_CUBLAS(cublasDgemmStridedBatched(
                        cublas_handle, CUBLAS_OP_N, CUBLAS_OP_T,
                        ntno_u, ntno_u, npao_u, &one,
                        d_vv_tile2.get(), ntno_u, static_cast<long long>(npao_u) * ntno_u,
                        d_X_tno, ntno_u, 0LL,
                        &zero, d_vv_tile3.get(), ntno_u, static_cast<long long>(ntno2), qb));

                    // Compute exact [K_ivvv, K_jvvv, K_kvvv] (only 3*ntno_u columns, zero T_max padding waste!)
                    const double beta = (q0 == 0) ? 0.0 : 1.0;
                    CHECK_CUBLAS(cublasDgemmStridedBatched(
                        cublas_handle, CUBLAS_OP_N, CUBLAS_OP_T,
                        static_cast<int>(ntno2), ntno_u, qb, &one,
                        d_vv_tile3.get(), static_cast<int>(ntno2), 0LL,
                        Zv_b + static_cast<size_t>(q0) * T3, T3, static_cast<long long>(T_max),
                        &beta, d_K_3vvv.get(), static_cast<int>(ntno2), static_cast<long long>(ntno3), 3));
                    if (!st.df_ab_on_gpu) CHECK_CUDA(cudaStreamSynchronize(stream_handle));
                }
                ev_qvv1[ev_idx].record(stream_handle);

                // 2g. Form 3 paired Wpairs via 1 StridedBatched Eq. 109a + 1 pinned-ring cublasDgemmBatched(6) Eq. 109b
                ev_wvt0[ev_idx].record(stream_handle);
                const double* d_T_rk_b = d_T_rk_chunk.get() + pb_trk_off[pb];
                const double* d_T_l_b = d_T_l_chunk.get() + pb_tl_off[pb];
                const double* d_T1_b = d_T1_chunk.get() + pb_t1_off[pb];

                CHECK_CUBLAS(cublasDgemmStridedBatched(
                    cublas_handle, CUBLAS_OP_T, CUBLAS_OP_N,
                    2 * ntno_u, static_cast<int>(ntno2), ntno_u, &one,
                    d_T_rk_b, ntno_u, static_cast<long long>(2 * ntno2),
                    d_K_3vvv.get(), ntno_u, static_cast<long long>(ntno3),
                    &zero, d_Wperms.get(), 2 * ntno_u, static_cast<long long>(2 * ntno3), 3));

                if (nlmo_u > 0) {
                    const int s = w109b_slot;
                    if (w109b_armed[s]) {
                        CHECK_CUDA(cudaEventSynchronize(ev_w109b[s].get()));
                        w109b_armed[s] = false;
                    }
                    const double* K_ooov_ptrs[6] = {d_K_jokv, d_K_kojv, d_K_iokv, d_K_koiv, d_K_iojv, d_K_joiv};
                    const double** hA = h_w109b_A.get() + static_cast<size_t>(s) * 6;
                    const double** hB = h_w109b_B.get() + static_cast<size_t>(s) * 6;
                    double** hC = h_w109b_C.get() + static_cast<size_t>(s) * 6;
                    for (int g = 0; g < 3; ++g) {
                        double* d_Wp = d_Wperms.get() + static_cast<size_t>(g) * 2 * ntno3;
                        const double* d_Tl = d_T_l_b + static_cast<size_t>(g) * nlmo_u * ntno2;
                        hA[2 * g] = K_ooov_ptrs[2 * g];
                        hB[2 * g] = d_Tl;
                        hC[2 * g] = d_Wp;
                        hA[2 * g + 1] = K_ooov_ptrs[2 * g + 1];
                        hB[2 * g + 1] = d_Tl;
                        hC[2 * g + 1] = d_Wp + ntno_u;
                    }
                    const double** dA = d_w109b_A.get() + static_cast<size_t>(s) * 6;
                    const double** dB = d_w109b_B.get() + static_cast<size_t>(s) * 6;
                    double** dC = d_w109b_C.get() + static_cast<size_t>(s) * 6;
                    CHECK_CUDA(cudaMemcpyAsync(dA, hA, 6 * sizeof(const double*), cudaMemcpyHostToDevice, stream_handle));
                    CHECK_CUDA(cudaMemcpyAsync(dB, hB, 6 * sizeof(const double*), cudaMemcpyHostToDevice, stream_handle));
                    CHECK_CUDA(cudaMemcpyAsync(dC, hC, 6 * sizeof(double*), cudaMemcpyHostToDevice, stream_handle));
                    CHECK_CUBLAS(cublasDgemmBatched(
                        cublas_handle, CUBLAS_OP_N, CUBLAS_OP_T,
                        ntno_u, static_cast<int>(ntno2), nlmo_u, &minus_one,
                        dA, T3, dB, static_cast<int>(ntno2),
                        &one, dC, 2 * ntno_u, 6));
                    ev_w109b[s].record(stream_handle);
                    w109b_armed[s] = true;
                    w109b_slot = (w109b_slot + 1) % W109B_RING;
                }

                // 2h. Fused W, V, T formation (writing zero-padded [npad_u^3] directly when keep_iter_on_gpu!)
                double* w_dst = keep_iter_on_gpu ? (st.d_iter_W.get() + t_n3_off_use[ijk]) : d_W_ijk.get();
                double* v_dst = keep_iter_on_gpu ? (st.d_iter_V.get() + t_n3_off_use[ijk]) : d_V_ijk.get();
                double* t_dst = keep_iter_on_gpu ? (st.d_iter_T.get() + t_n3_off_use[ijk]) : d_T_ijk.get();
                const double f_ijk = st.f_lmo_diag[i] + st.f_lmo_diag[j] + st.f_lmo_diag[k];
                const size_t npad3 = static_cast<size_t>(npad_u) * npad_u * npad_u;
                const unsigned int nb_wvt = static_cast<unsigned int>((npad3 + 255) / 256);
                triples_form_wvt_kernel<<<nb_wvt, 256, 0, stream_handle>>>(
                    ntno_u, npad_u, T3, f_ijk,
                    d_Wperms.get() + 0 * 2 * ntno3,
                    d_Wperms.get() + 1 * 2 * ntno3,
                    d_Wperms.get() + 2 * 2 * ntno3,
                    d_T1_b + 0 * ntno_u, d_T1_b + 1 * ntno_u, d_T1_b + 2 * ntno_u,
                    d_K_jk, d_K_ik, d_K_ij, d_e_tno,
                    w_dst, v_dst, t_dst);
                CHECK_CUDA(cudaGetLastError());

                if (!keep_iter_on_gpu) {
                    double prefactor = 1.0;
                    if (i == j && j == k) {
                        prefactor /= 6.0;
                    } else if (i == j || j == k || i == k) {
                        prefactor /= 2.0;
                    }
                    const unsigned int nb_e = static_cast<unsigned int>(std::min<size_t>(16, std::max<size_t>(1, (ntno3 + 255) / 256)));
                    triples_t_energy_kernel<<<nb_e, 256, 0, stream_handle>>>(
                        ntno_u, prefactor, v_dst, t_dst, d_e_ijk_all.get() + ijk);
                    CHECK_CUDA(cudaGetLastError());
                }
                ev_wvt1[ev_idx].record(stream_handle);

                // 2i. If save_memory and not keeping GPU-resident (disk I/O or tight memory cap), D2H W, V, T to host/disk
                if (args.save_memory && !keep_iter_on_gpu) {
                    auto ts0 = clock::now();
                    CHECK_CUDA(cudaMemcpyAsync(h_W_pin.get(), d_W_ijk.get(), ntno3 * sizeof(double), cudaMemcpyDeviceToHost, stream_handle));
                    CHECK_CUDA(cudaMemcpyAsync(h_V_pin.get(), d_V_ijk.get(), ntno3 * sizeof(double), cudaMemcpyDeviceToHost, stream_handle));
                    CHECK_CUDA(cudaMemcpyAsync(h_T_pin.get(), d_T_ijk.get(), ntno3 * sizeof(double), cudaMemcpyDeviceToHost, stream_handle));
                    CHECK_CUDA(cudaStreamSynchronize(stream_handle));

                    if (stage_iter_after_release) {
                        const size_t dst_off = t_n3_raw_off[ijk];
                        std::memcpy(h_W_stage.get() + dst_off, h_W_pin.get(), ntno3 * sizeof(double));
                        std::memcpy(h_V_stage.get() + dst_off, h_V_pin.get(), ntno3 * sizeof(double));
                        std::memcpy(h_T_stage.get() + dst_off, h_T_pin.get(), ntno3 * sizeof(double));
                    } else {
                        std::stringstream wn, vn, tn;
                        wn << "W " << ijk;
                        vn << "V " << ijk;
                        tn << "T " << ijk;
                        auto W_m = std::make_shared<Matrix>(wn.str(), ntno_u, static_cast<int>(ntno2));
                        auto V_m = std::make_shared<Matrix>(vn.str(), ntno_u, static_cast<int>(ntno2));
                        auto T_m = std::make_shared<Matrix>(tn.str(), ntno_u, static_cast<int>(ntno2));
                        std::memcpy(W_m->pointer()[0], h_W_pin.get(), ntno3 * sizeof(double));
                        std::memcpy(V_m->pointer()[0], h_V_pin.get(), ntno3 * sizeof(double));
                        std::memcpy(T_m->pointer()[0], h_T_pin.get(), ntno3 * sizeof(double));

                        if (!args.write_intermediates) {
                            args.W_iajbkc[ijk] = std::move(W_m);
                            args.V_iajbkc[ijk] = std::move(V_m);
                        } else {
                            W_m->save(args.psio.get(), PSIF_DLPNO_TRIPLES, psi::Matrix::SubBlocks);
                            V_m->save(args.psio.get(), PSIF_DLPNO_TRIPLES, psi::Matrix::SubBlocks);
                        }
                        if (!args.write_amplitudes) {
                            args.T_iajbkc[ijk] = std::move(T_m);
                        } else {
                            T_m->save(args.psio.get(), PSIF_DLPNO_TRIPLES, psi::Matrix::SubBlocks);
                        }
                    }
                    t_save_s += secs_since(ts0);
                }
            }
            }

            p_start = p_end;
        }
        pos = end_pos;
    }
    }  // End if (is_direct) / else (stored qab_)

    flush_d2h_slot(0);
    flush_d2h_slot(1);

    if (keep_iter_on_gpu) {
        std::vector<int> h_nt_gpu = args.n_tno;
        for (int fb_ijk : args.fallback_triplets) h_nt_gpu[fb_ijk] = 0;
        std::vector<double> h_pref(n_triplets, 1.0);
        for (int ijk = 0; ijk < n_triplets; ++ijk) {
            int i, j, k;
            std::tie(i, j, k) = args.ijk_to_i_j_k[ijk];
            if (i == j && j == k) {
                h_pref[ijk] = 1.0 / 6.0;
            } else if (i == j || j == k || i == k) {
                h_pref[ijk] = 0.5;
            }
        }
        TriplesGpuBuf<int> d_nt_gpu(n_triplets, "T0 nt_gpu");
        TriplesGpuBuf<int> d_np_gpu(n_triplets, "T0 np_gpu");
        TriplesGpuBuf<size_t> d_n3_gpu(n_triplets, "T0 n3_gpu");
        TriplesGpuBuf<double> d_pref_gpu(n_triplets, "T0 pref_gpu");
        CHECK_CUDA(cudaMemcpyAsync(d_nt_gpu.get(), h_nt_gpu.data(), n_triplets * sizeof(int), cudaMemcpyHostToDevice, stream_handle));
        CHECK_CUDA(cudaMemcpyAsync(d_np_gpu.get(), t_n_pad.data(), n_triplets * sizeof(int), cudaMemcpyHostToDevice, stream_handle));
        CHECK_CUDA(cudaMemcpyAsync(d_n3_gpu.get(), t_n3_off_use.data(), n_triplets * sizeof(size_t), cudaMemcpyHostToDevice, stream_handle));
        CHECK_CUDA(cudaMemcpyAsync(d_pref_gpu.get(), h_pref.data(), n_triplets * sizeof(double), cudaMemcpyHostToDevice, stream_handle));
        triples_t_energy_batch_kernel<<<static_cast<unsigned int>(n_triplets), 256, 0, stream_handle>>>(
            n_triplets, d_nt_gpu.get(), d_np_gpu.get(), d_n3_gpu.get(), d_pref_gpu.get(),
            st.d_iter_V.get(), st.d_iter_T.get(), d_e_ijk_all.get());
        CHECK_CUDA(cudaGetLastError());
        CHECK_CUDA(cudaStreamSynchronize(stream_handle));
    }

    CHECK_CUDA(cudaMemcpyAsync(args.e_ijk.data(), d_e_ijk_all.get(),
                               static_cast<size_t>(n_triplets) * sizeof(double), cudaMemcpyDeviceToHost, stream_handle));
    CHECK_CUDA(cudaStreamSynchronize(stream_handle));
    drain_prev_chunk_events();
    }  // End scoped Pass-3 scratch lifetime: all temporary Pass-3 GPU buffers are now freed!

    if (is_direct) {
        const int cap_mb_rel = args.options.get_int("DLPNO_GPU_MEMORY_MB");
        if (args.save_memory || (cap_mb_rel > 0 && cap_mb_rel <= 4096)) {
            args.direct_qab_streamer->release_device();
        }
    }

    // Lazily materialize host X_tno / e_tno ONLY if needed for fallback triplets or host-fallback iterative (T).
    auto materialize_one = [&](int ijk) {
        if (args.X_tno[ijk] != nullptr && args.e_tno[ijk] != nullptr) return;
        const int npa = static_cast<int>(args.lmotriplet_to_paos[ijk].size());
        const int nt = args.n_tno[ijk];
        auto Xm = std::make_shared<Matrix>(npa, nt);
        auto ev = std::make_shared<Vector>(nt);
        if (npa > 0 && nt > 0 && t_x_ptrs[ijk] != nullptr) {
            CHECK_CUDA(cudaMemcpy(Xm->pointer()[0], t_x_ptrs[ijk],
                                  static_cast<size_t>(npa) * nt * sizeof(double), cudaMemcpyDeviceToHost));
        }
        if (nt > 0 && t_e_ptrs[ijk] != nullptr) {
            CHECK_CUDA(cudaMemcpy(ev->pointer(), t_e_ptrs[ijk],
                                  static_cast<size_t>(nt) * sizeof(double), cudaMemcpyDeviceToHost));
        }
        args.X_tno[ijk] = std::move(Xm);
        args.e_tno[ijk] = std::move(ev);
    };

    bool staged_iter_on_gpu = false;
    bool staged_iter_pad = false;
    double t_stage_h2d_s = 0.0;
    size_t staged_wvt_bytes = 0;

    if (keep_iter_on_gpu) {
        if (tno_zero_copy && !args.fallback_triplets.empty()) {
            for (int fb_ijk : args.fallback_triplets) materialize_one(fb_ijk);
        }
        st.iter_on_gpu = true;
        st.iter_padded = use_iter_pad;
        st.iter_n_triplets = n_triplets;
        st.iter_n_tno = args.n_tno;
        st.iter_n_pad = std::move(t_n_pad);
        st.iter_t_n3_off = use_iter_pad ? std::move(t_n3_pad_off) : std::move(t_n3_raw_off);
        st.iter_t_e_off = use_iter_pad ? std::move(t_e_pad_off) : std::move(t_e_raw_off);
        st.iter_x_ptrs = std::move(t_x_ptrs);
        size_t iter_x_bytes = 0;
        if (tno_zero_copy) {
            st.iter_x_pool = std::move(st.cur_tno_pool);
            iter_x_bytes = st.iter_x_pool.allocated_bytes();
            st.clear_cur_tno();
        } else {
            st.d_iter_X_tno = std::move(d_X_tno_all);
            iter_x_bytes = tot_xt * sizeof(double);
        }
        st.d_iter_e_ijk = std::move(d_e_ijk_all);
        st.iter_held_bytes = iter_x_bytes + iter_wvt_bytes + static_cast<size_t>(n_triplets) * sizeof(double);
    } else if (stage_iter_after_release) {
        // Tier 2: Release DF + pre-iter static GPU state (keeping d_S_pao + X_tno + d_e_ijk_all),
        // verify actual post-release VRAM budget, then stream W+V+T onto GPU for full GPU (T1)!
        if (tno_zero_copy && !args.fallback_triplets.empty()) {
            for (int fb_ijk : args.fallback_triplets) materialize_one(fb_ijk);
        }
        for (int fb_ijk : args.fallback_triplets) {
            const size_t nt_fb = static_cast<size_t>(args.n_tno[fb_ijk]);
            const size_t n3_fb = nt_fb * nt_fb * nt_fb;
            if (n3_fb > 0) {
                const size_t off_fb = t_n3_raw_off[fb_ijk];
                std::memset(h_W_stage.get() + off_fb, 0, n3_fb * sizeof(double));
                std::memset(h_V_stage.get() + off_fb, 0, n3_fb * sizeof(double));
                std::memset(h_T_stage.get() + off_fb, 0, n3_fb * sizeof(double));
            }
        }

        size_t iter_x_bytes = 0;
        if (tno_zero_copy) {
            st.iter_x_pool = std::move(st.cur_tno_pool);
            iter_x_bytes = st.iter_x_pool.allocated_bytes();
            st.clear_cur_tno();
        } else {
            st.d_iter_X_tno = std::move(d_X_tno_all);
            iter_x_bytes = tot_xt * sizeof(double);
        }

        // Release DF, G_pno, D_pair, X_pno, full_metric, F_pao, T1, T2, tno_cache!
        st.release_pre_iter_static();

        const size_t e_tno_tmp_bytes = tno_zero_copy ? 0 : (d_e_tno_all.capacity() * sizeof(double));
        const size_t eijk_bytes_now = static_cast<size_t>(n_triplets) * sizeof(double);
        const size_t post_avail =
            triples_compute_gpu_budget(args.options, st.static_held_bytes + iter_x_bytes + e_tno_tmp_bytes + eijk_bytes_now);
        const size_t min_iter_work_real = compute_min_iter_work(post_avail);
        const size_t min_pad_work_real =
            std::max<size_t>(min_iter_work_real, std::min<size_t>(4ULL << 30, post_avail / 8));

        bool stage_ok = false;
        bool stage_pad = false;
        if (iter_wvt_pad_bytes + min_pad_work_real <= post_avail) {
            stage_ok = true;
            stage_pad = true;
        } else if (iter_wvt_raw_bytes + min_iter_work_real <= post_avail) {
            stage_ok = true;
            stage_pad = false;
        }

        if (stage_ok) {
            auto t_h2d0 = clock::now();
            const std::vector<int>& n_pad_st = stage_pad ? t_n_pad_aligned : args.n_tno;
            const std::vector<size_t>& e_off_st = stage_pad ? t_e_pad_off : t_e_raw_off;
            const size_t tot_n3_st = stage_pad ? tot_n3_pad : tot_n3_raw;
            const size_t tot_et_st = stage_pad ? tot_et_pad : tot_et;
            staged_wvt_bytes = (3 * tot_n3_st + tot_et_st) * sizeof(double);

            st.d_iter_W.ensure(tot_n3_st, "Iter staged W_all");
            st.d_iter_V.ensure(tot_n3_st, "Iter staged V_all");
            st.d_iter_T.ensure(tot_n3_st, "Iter staged T_all");
            st.d_iter_e_tno.ensure(std::max<size_t>(1, tot_et_st), "Iter staged e_tno_all");

            {
                TriplesGpuBuf<int> d_nt_p(n_triplets, "Iter stage pack nt");
                TriplesGpuBuf<int> d_np_p(n_triplets, "Iter stage pack np");
                TriplesGpuBuf<size_t> d_eo_p(n_triplets, "Iter stage pack e_off");
                TriplesGpuBuf<const double*> d_ep_p(n_triplets, "Iter stage pack e_ptrs");
                CHECK_CUDA(cudaMemcpyAsync(d_nt_p.get(), args.n_tno.data(), n_triplets * sizeof(int), cudaMemcpyHostToDevice, stream_handle));
                CHECK_CUDA(cudaMemcpyAsync(d_np_p.get(), n_pad_st.data(), n_triplets * sizeof(int), cudaMemcpyHostToDevice, stream_handle));
                CHECK_CUDA(cudaMemcpyAsync(d_eo_p.get(), e_off_st.data(), n_triplets * sizeof(size_t), cudaMemcpyHostToDevice, stream_handle));
                CHECK_CUDA(cudaMemcpyAsync(d_ep_p.get(), t_e_ptrs.data(), n_triplets * sizeof(const double*), cudaMemcpyHostToDevice, stream_handle));
                triples_pack_iter_e_tno_padded_kernel<<<static_cast<unsigned int>(n_triplets), 128, 0, stream_handle>>>(
                    n_triplets, d_nt_p.get(), d_np_p.get(), d_eo_p.get(), d_ep_p.get(), st.d_iter_e_tno.get());
                CHECK_CUDA(cudaGetLastError());
                CHECK_CUDA(cudaStreamSynchronize(stream_handle));
            }
            if (!tno_zero_copy) d_e_tno_all.reset();

            const size_t h2d_chunk_elems = std::max<size_t>(
                max_ntno3,
                std::min<size_t>(4ULL << 20, std::max<size_t>(1ULL << 18, post_avail / (32 * sizeof(double)))));
            TriplesPinnedBuf<double> h_pin[2];
            h_pin[0].ensure(h2d_chunk_elems, "Iter stage H2D pin0");
            h_pin[1].ensure(h2d_chunk_elems, "Iter stage H2D pin1");
            TriplesCudaEvent ev_h2d[2];
            bool ev_armed[2] = {false, false};
            int slot = 0;

            auto copy_to_pin = [](double* hp, const double* h_src, size_t cnt) {
                constexpr size_t PAR_CHUNK = 1ULL << 18;  // 2 MiB
                if (cnt >= PAR_CHUNK) {
#pragma omp parallel for schedule(static)
                    for (size_t b = 0; b < cnt; b += PAR_CHUNK) {
                        const size_t c = std::min(PAR_CHUNK, cnt - b);
                        std::memcpy(hp + b, h_src + b, c * sizeof(double));
                    }
                } else if (cnt > 0) {
                    std::memcpy(hp, h_src, cnt * sizeof(double));
                }
            };

            if (!stage_pad) {
                auto stream_upload_raw = [&](const double* h_src, double* d_dst) {
                    size_t off = 0;
                    while (off < tot_n3_raw) {
                        const size_t cnt = std::min(h2d_chunk_elems, tot_n3_raw - off);
                        if (ev_armed[slot]) CHECK_CUDA(cudaEventSynchronize(ev_h2d[slot].get()));
                        copy_to_pin(h_pin[slot].get(), h_src + off, cnt);
                        CHECK_CUDA(cudaMemcpyAsync(d_dst + off, h_pin[slot].get(), cnt * sizeof(double),
                                                   cudaMemcpyHostToDevice, stream_handle));
                        ev_h2d[slot].record(stream_handle);
                        ev_armed[slot] = true;
                        slot ^= 1;
                        off += cnt;
                    }
                };
                stream_upload_raw(h_W_stage.get(), st.d_iter_W.get());
                stream_upload_raw(h_V_stage.get(), st.d_iter_V.get());
                stream_upload_raw(h_T_stage.get(), st.d_iter_T.get());
            } else {
                TriplesGpuBuf<double> d_unpack_tmp(h2d_chunk_elems, "Iter stage unpack tmp");
                TriplesGpuBuf<TriplesUnpackCubeItem> d_unpack_items;
                TriplesPinnedBuf<TriplesUnpackCubeItem> h_items_pin[2];
                constexpr int MAX_UNPACK_BATCH = 65000;
                auto stream_upload_padded = [&](const double* h_src, double* d_dst) {
                    int ijk0 = 0;
                    while (ijk0 < n_triplets) {
                        if (args.n_tno[ijk0] <= 0) {
                            ++ijk0;
                            continue;
                        }
                        int ijk1 = ijk0;
                        size_t span_el = 0;
                        int n_items = 0;
                        size_t max_chunk_npad3 = 1;
                        while (ijk1 < n_triplets && n_items < MAX_UNPACK_BATCH) {
                            const int nt = args.n_tno[ijk1];
                            const size_t n3 = static_cast<size_t>(nt) * nt * nt;
                            if (n_items > 0 && span_el + n3 > h2d_chunk_elems) break;
                            if (nt > 0) {
                                const size_t np = static_cast<size_t>(t_n_pad_aligned[ijk1]);
                                max_chunk_npad3 = std::max(max_chunk_npad3, np * np * np);
                                ++n_items;
                            }
                            span_el += n3;
                            ++ijk1;
                        }
                        if (span_el == 0 || n_items == 0) {
                            ijk0 = ijk1;
                            continue;
                        }
                        if (ev_armed[slot]) CHECK_CUDA(cudaEventSynchronize(ev_h2d[slot].get()));
                        h_items_pin[slot].ensure(n_items, "Iter stage unpack items pin");
                        TriplesUnpackCubeItem* hit = h_items_pin[slot].get();
                        const size_t base_raw = t_n3_raw_off[ijk0];
                        int out_i = 0;
                        for (int q = ijk0; q < ijk1; ++q) {
                            const int nt = args.n_tno[q];
                            if (nt <= 0) continue;
                            hit[out_i++] = {nt, t_n_pad_aligned[q], t_n3_raw_off[q] - base_raw, t_n3_pad_off[q]};
                        }
                        copy_to_pin(h_pin[slot].get(), h_src + base_raw, span_el);
                        if (static_cast<size_t>(n_items) > d_unpack_items.capacity()) {
                            CHECK_CUDA(cudaStreamSynchronize(stream_handle));
                            d_unpack_items.ensure(n_items, "Iter stage unpack items");
                        }
                        CHECK_CUDA(cudaMemcpyAsync(d_unpack_tmp.get(), h_pin[slot].get(), span_el * sizeof(double),
                                                   cudaMemcpyHostToDevice, stream_handle));
                        CHECK_CUDA(cudaMemcpyAsync(d_unpack_items.get(), hit,
                                                   static_cast<size_t>(n_items) * sizeof(TriplesUnpackCubeItem),
                                                   cudaMemcpyHostToDevice, stream_handle));
                        ev_h2d[slot].record(stream_handle);
                        ev_armed[slot] = true;
                        const unsigned int bpt =
                            static_cast<unsigned int>(std::min<size_t>(32, std::max<size_t>(1, (max_chunk_npad3 + 255) / 256)));
                        triples_unpack_padded_cube_batch_kernel<<<dim3(bpt, static_cast<unsigned int>(n_items)), 256, 0, stream_handle>>>(
                            n_items, d_unpack_items.get(), d_unpack_tmp.get(), d_dst);
                        CHECK_CUDA(cudaGetLastError());
                        slot ^= 1;
                        ijk0 = ijk1;
                    }
                };
                stream_upload_padded(h_W_stage.get(), st.d_iter_W.get());
                stream_upload_padded(h_V_stage.get(), st.d_iter_V.get());
                stream_upload_padded(h_T_stage.get(), st.d_iter_T.get());
            }
            CHECK_CUDA(cudaStreamSynchronize(stream_handle));
            h_W_stage.reset();
            h_V_stage.reset();
            h_T_stage.reset();
            t_stage_h2d_s = secs_since(t_h2d0);

            st.iter_on_gpu = true;
            st.iter_padded = stage_pad;
            st.iter_n_triplets = n_triplets;
            st.iter_n_tno = args.n_tno;
            st.iter_n_pad = stage_pad ? std::move(t_n_pad_aligned) : args.n_tno;
            st.iter_t_n3_off = stage_pad ? std::move(t_n3_pad_off) : std::move(t_n3_raw_off);
            st.iter_t_e_off = stage_pad ? std::move(t_e_pad_off) : std::move(t_e_raw_off);
            st.iter_x_ptrs = std::move(t_x_ptrs);
            st.d_iter_e_ijk = std::move(d_e_ijk_all);
            st.iter_held_bytes = iter_x_bytes + staged_wvt_bytes + eijk_bytes_now;
            staged_iter_on_gpu = true;
            staged_iter_pad = stage_pad;
        } else {
            // Post-release budget fell short unexpectedly: gracefully materialize host matrices for CPU (T1).
            if (tno_zero_copy) {
                for (int ijk = 0; ijk < n_triplets; ++ijk) materialize_one(ijk);
            }
            std::vector<char> is_fb(n_triplets, 0);
            for (int fb_ijk : args.fallback_triplets) is_fb[fb_ijk] = 1;
#pragma omp parallel for schedule(dynamic, 1)
            for (int ijk = 0; ijk < n_triplets; ++ijk) {
                const int nt = args.n_tno[ijk];
                if (nt <= 0 || is_fb[ijk]) continue;
                const size_t n2 = static_cast<size_t>(nt) * nt;
                const size_t n3 = n2 * nt;
                const size_t off = t_n3_raw_off[ijk];
                std::stringstream wn, vn, tn;
                wn << "W " << ijk;
                vn << "V " << ijk;
                tn << "T " << ijk;
                auto W_m = std::make_shared<Matrix>(wn.str(), nt, static_cast<int>(n2));
                auto V_m = std::make_shared<Matrix>(vn.str(), nt, static_cast<int>(n2));
                auto T_m = std::make_shared<Matrix>(tn.str(), nt, static_cast<int>(n2));
                std::memcpy(W_m->pointer()[0], h_W_stage.get() + off, n3 * sizeof(double));
                std::memcpy(V_m->pointer()[0], h_V_stage.get() + off, n3 * sizeof(double));
                std::memcpy(T_m->pointer()[0], h_T_stage.get() + off, n3 * sizeof(double));
                args.W_iajbkc[ijk] = std::move(W_m);
                args.V_iajbkc[ijk] = std::move(V_m);
                args.T_iajbkc[ijk] = std::move(T_m);
            }
            h_W_stage.reset();
            h_V_stage.reset();
            h_T_stage.reset();
            st.clear_iter_state();
        }
    } else {
        if (tno_zero_copy) {
            if (args.save_memory) {
                for (int ijk = 0; ijk < n_triplets; ++ijk) materialize_one(ijk);
            } else if (!args.fallback_triplets.empty()) {
                for (int fb_ijk : args.fallback_triplets) materialize_one(fb_ijk);
            }
        }
        st.clear_cur_tno();
    }

    double E_T0 = 0.0;
    for (int ijk = 0; ijk < n_triplets; ++ijk) E_T0 += args.e_ijk[ijk];

    const double dt_all = secs_since(t_all0);
    const double avg_ag_t = (atom_grp_cnt > 0) ? (static_cast<double>(atom_grp_triplets) / static_cast<double>(atom_grp_cnt)) : 0.0;
    const double avg_ag_exp = (atom_grp_cnt > 0) ? (atom_grp_exp_sum / static_cast<double>(atom_grp_cnt)) : 1.0;
    const char* iter_gpu_str = keep_iter_on_gpu
                                   ? (use_iter_pad ? "yes(pad8)" : "yes")
                                   : (staged_iter_on_gpu ? (staged_iter_pad ? "staged(pad8)" : "staged(raw)") : "no");
    if (is_direct) {
        outfile->Printf(
            "    cuEST Direct GPU LCCSD(T0) summary (%d triplets, save_mem=%s, iter_gpu=%s%s, total=%.3fs):\n"
            "      direct_qab=true, qab_memory=0 B, super_batches=%zu, tiles=%d, cuest=%.3fs (%zu calls), unfit=%.3fs (%zu slabs), mask=%.3fs\n"
            "      chol+proj=%.3fs, q_vv+K=%.3fs (atom_grp=%.1fx/exp=%.2f), W+V+T+E=%.3fs, save_d2h=%.3fs, potrf_fallbacks=%zu, fallback_triplets=%zu\n",
            n_act, args.save_memory ? "true" : "false", iter_gpu_str,
            tno_zero_copy ? ", X_tno=zero-copy" : "",
            dt_all,
            direct_super_batches, direct_n_tiles, direct_cuest_s, direct_cuest_calls,
            direct_unfit_s, direct_q_slabs, direct_mask_s,
            t_chol_s, t_qvv_s, avg_ag_t, avg_ag_exp, t_wvt_s, t_save_s,
            direct_potrf_fallbacks, args.fallback_triplets.size());
    } else {
        outfile->Printf(
            "    cuEST GPU LCCSD(T0) summary (%d triplets, save_mem=%s, iter_gpu=%s%s, total=%.3fs):\n"
            "      chol=%.3fs, q_vv+K=%.3fs (gather=%.3fs, vv1=%.3fs, vv2=%.3fs, kvvv=%.3fs, pao_act=%.2f/sq=%.2f, atom_grp=%.1fx/exp=%.2f), W+V+T+E=%.3fs, save_d2h=%.3fs, fallbacks=%zu\n",
            n_act, args.save_memory ? "true" : "false", iter_gpu_str,
            tno_zero_copy ? ", X_tno=zero-copy" : "",
            dt_all, t_chol_s, t_qvv_s, t_qvv_gather_s, t_qvv_vv1_s, t_qvv_vv2_s, t_qvv_kvvv_s,
            pao_act_lin, pao_act_sq, avg_ag_t, avg_ag_exp, t_wvt_s, t_save_s, args.fallback_triplets.size());
    }
    if (staged_iter_on_gpu) {
        outfile->Printf(
            "    cuEST GPU LCCSD(T) iter staging: released pre-iter DF state and uploaded W+V+T to GPU (%.2f GiB, %s, h2d=%.3fs)\n",
            static_cast<double>(staged_wvt_bytes) / (1024.0 * 1024.0 * 1024.0),
            staged_iter_pad ? "pad8" : "raw", t_stage_h2d_s);
    }

    return E_T0;
}

bool DlpnoGpuTriplesState::has_gpu_iter_state() const noexcept {
    return impl_ && impl_->iter_on_gpu;
}

void DlpnoGpuTriplesState::upload_fallback_triplet_wvt(
    int ijk, const SharedMatrix& W, const SharedMatrix& V, const SharedMatrix& T) {
    if (!impl_ || !impl_->iter_on_gpu) return;
    auto& st = *impl_;
    if (ijk < 0 || ijk >= st.iter_n_triplets) return;
    const int nt = st.iter_n_tno[ijk];
    const int np = st.iter_n_pad[ijk];
    const size_t n3 = static_cast<size_t>(nt) * nt * nt;
    if (n3 == 0) return;
    const size_t off = st.iter_t_n3_off[ijk];
    if (np == nt) {
        CHECK_CUDA(cudaMemcpyAsync(st.d_iter_W.get() + off, W->pointer()[0], n3 * sizeof(double), cudaMemcpyHostToDevice, stream_handle));
        CHECK_CUDA(cudaMemcpyAsync(st.d_iter_V.get() + off, V->pointer()[0], n3 * sizeof(double), cudaMemcpyHostToDevice, stream_handle));
        CHECK_CUDA(cudaMemcpyAsync(st.d_iter_T.get() + off, T->pointer()[0], n3 * sizeof(double), cudaMemcpyHostToDevice, stream_handle));
    } else {
        TriplesGpuBuf<double> d_tmp(n3, "Iter fb unpack tmp");
        const size_t np3 = static_cast<size_t>(np) * np * np;
        const unsigned int nb = static_cast<unsigned int>((np3 + 255) / 256);
        auto upload_one = [&](const SharedMatrix& M, double* dst) {
            CHECK_CUDA(cudaMemcpyAsync(d_tmp.get(), M->pointer()[0], n3 * sizeof(double), cudaMemcpyHostToDevice, stream_handle));
            triples_unpack_padded_cube_kernel<<<nb, 256, 0, stream_handle>>>(nt, np, d_tmp.get(), dst);
            CHECK_CUDA(cudaGetLastError());
        };
        upload_one(W, st.d_iter_W.get() + off);
        upload_one(V, st.d_iter_V.get() + off);
        upload_one(T, st.d_iter_T.get() + off);
    }
    CHECK_CUDA(cudaStreamSynchronize(stream_handle));
}

// ---- Phase 4B: Full GPU-Resident Iterative LCCSD(T) ----

double DlpnoGpuTriplesState::lccsd_t_iterations_gpu(DlpnoGpuTriplesIterArgs& args) {
    using clock = std::chrono::steady_clock;
    auto secs_since = [](clock::time_point t0) {
        return std::chrono::duration<double>(clock::now() - t0).count();
    };
    auto t_all0 = clock::now();

    auto& st = *impl_;
    if (!st.iter_on_gpu) {
        throw PSIEXCEPTION("DLPNO cuEST Triples: lccsd_t_iterations_gpu() called without GPU-resident iter state.");
    }

    cuest_common::ensure_cuest_initialized();
    TriplesCublasGuard cublas_guard;

    // Free DF, PNO, metric, and F_pao GPU buffers — only d_S_pao + d_iter_* are needed from here on!
    st.release_pre_iter_static();

    const int naocc = args.naocc;
    const int n_triplets = static_cast<int>(args.ijk_to_i_j_k.size());
    if (n_triplets != st.iter_n_triplets) {
        throw PSIEXCEPTION("DLPNO cuEST Triples: triplet count mismatch in lccsd_t_iterations_gpu().");
    }

    const double e_conv = args.options.get_double("E_CONVERGENCE");
    const double r_conv = args.options.get_double("R_CONVERGENCE");
    const double F_CUT = args.options.get_double("F_CUT_T");
    const double T_CUT_ITER = args.options.get_double("T_CUT_ITER");
    const int max_iteration = args.options.get_int("DLPNO_MAXITER");

    outfile->Printf("\n  ==> Local CCSD(T) <==\n\n");
    outfile->Printf("    E_CONVERGENCE = %.2e\n", e_conv);
    outfile->Printf("    R_CONVERGENCE = %.2e\n\n", r_conv);
    outfile->Printf("                         Corr. Energy    Delta E     Max R     Time (s)\n");

    const size_t rem_iter_budget =
        triples_compute_gpu_budget(args.options, st.static_held_bytes + st.iter_held_bytes);

    // 1. Build exact directed neighbor terms + deduplicated unordered triplet-triplet overlap edges {a <= b}.
    struct NbrTerm {
        int nbr;
        int perm_idx;
        double coeff;
        int edge_id;
        int transS;
    };
    std::vector<std::vector<NbrTerm>> nbr_terms(n_triplets);
    std::vector<int> edge_a, edge_b;
    std::vector<size_t> edge_s_off;
    size_t tot_s_elems = 0;
    std::unordered_map<uint64_t, int> edge_map;
    edge_map.reserve(static_cast<size_t>(n_triplets) * 16);

    auto get_or_add_edge = [&](int u, int v, int& transS_out) -> int {
        int a = u, b = v;
        if (a <= b) {
            transS_out = 0;
        } else {
            std::swap(a, b);
            transS_out = 1;
        }
        const uint64_t key = (static_cast<uint64_t>(a) << 32) | static_cast<uint64_t>(b);
        auto it = edge_map.find(key);
        if (it != edge_map.end()) return it->second;
        const int eid = static_cast<int>(edge_a.size());
        edge_map.emplace(key, eid);
        edge_a.push_back(a);
        edge_b.push_back(b);
        edge_s_off.push_back(tot_s_elems);
        tot_s_elems += static_cast<size_t>(st.iter_n_pad[a]) * static_cast<size_t>(st.iter_n_pad[b]);
        return eid;
    };

    const double* const* F_ptr = args.F_lmo->pointer();
    const int64_t naocc64 = static_cast<int64_t>(naocc);
    auto tkey = [naocc64](int a, int b, int c) noexcept -> int64_t {
        return (static_cast<int64_t>(a) * naocc64 + static_cast<int64_t>(b)) * naocc64 + static_cast<int64_t>(c);
    };
    for (int ijk = 0; ijk < n_triplets; ++ijk) {
        if (args.n_tno[ijk] <= 0) continue;
        int i, j, k;
        std::tie(i, j, k) = args.ijk_to_i_j_k[ijk];
        auto& terms = nbr_terms[ijk];
        for (int l = 0; l < naocc; ++l) {
            if (l != k) {
                const double flk = F_ptr[l][k];
                if (std::fabs(flk) >= F_CUT) {
                    auto it = args.i_j_k_to_ijk.find(tkey(i, j, l));
                    if (it != args.i_j_k_to_ijk.end() && args.n_tno[it->second] > 0) {
                        int transS = 0;
                        const int eid = get_or_add_edge(ijk, it->second, transS);
                        terms.push_back({it->second, triples_perm_index(i, j, l), -flk, eid, transS});
                    }
                }
            }
            if (l != j) {
                const double flj = F_ptr[l][j];
                if (std::fabs(flj) >= F_CUT) {
                    auto it = args.i_j_k_to_ijk.find(tkey(i, l, k));
                    if (it != args.i_j_k_to_ijk.end() && args.n_tno[it->second] > 0) {
                        int transS = 0;
                        const int eid = get_or_add_edge(ijk, it->second, transS);
                        terms.push_back({it->second, triples_perm_index(i, l, k), -flj, eid, transS});
                    }
                }
            }
            if (l != i) {
                const double fli = F_ptr[l][i];
                if (std::fabs(fli) >= F_CUT) {
                    auto it = args.i_j_k_to_ijk.find(tkey(l, j, k));
                    if (it != args.i_j_k_to_ijk.end() && args.n_tno[it->second] > 0) {
                        int transS = 0;
                        const int eid = get_or_add_edge(ijk, it->second, transS);
                        terms.push_back({it->second, triples_perm_index(l, j, k), -fli, eid, transS});
                    }
                }
            }
        }
    }
    const int n_edges_total = static_cast<int>(edge_a.size());

    size_t max_npao = 1, max_ntno = 1;
    for (int ijk = 0; ijk < n_triplets; ++ijk) {
        max_npao = std::max(max_npao, args.lmotriplet_to_paos[ijk].size());
        max_ntno = std::max(max_ntno, static_cast<size_t>(args.n_tno[ijk]));
    }

    // Reusable scratch for computing triplet-triplet TNO overlaps S_a_b = (X_tno[a]^T * S_pao[paos_a,:])[:,paos_b] * X_tno[b]
    TriplesGpuBuf<int> d_paos_a(max_npao, "Iter paos_a");
    TriplesGpuBuf<double> d_S_rows_a(max_npao * static_cast<size_t>(st.nbf), "Iter S_rows_a");
    TriplesGpuBuf<double> d_G_a(max_ntno * static_cast<size_t>(st.nbf), "Iter G_a");
    TriplesGpuBuf<TriplesEdgeGatherSpan> d_edge_spans;
    TriplesGpuBuf<int> d_edge_paos;
    TriplesGpuBuf<double> d_M_edge_batch;
    TriplesGroupedGemmRunner grp_s;

    auto ensure_sync = [&](auto& buf, size_t need, const char* label) {
        if (need > buf.capacity()) {
            CHECK_CUDA(cudaStreamSynchronize(stream_handle));
            buf.ensure(need, label);
        }
    };

    const double one = 1.0, zero = 0.0;
    auto compute_s_edges = [&](const std::vector<int>& eids, const std::vector<size_t>& dst_offs, double* d_S_dst) {
        if (eids.empty()) return;
        // Group requested edges by anchor triplet a = edge_a[e]
        std::vector<std::pair<int, int>> sorted_idx(eids.size());
        for (size_t idx = 0; idx < eids.size(); ++idx) {
            sorted_idx[idx] = {edge_a[eids[idx]], static_cast<int>(idx)};
        }
        std::sort(sorted_idx.begin(), sorted_idx.end());

        constexpr size_t MAX_M_BATCH_ELEMS = 8ULL << 20;  // 64 MiB max per M_batch slice
        std::vector<TriplesEdgeGatherSpan> h_spans;
        std::vector<int> h_paos_cat;
        std::vector<TriplesGrpGemmOp> h_s_ops;

        size_t pos = 0;
        while (pos < sorted_idx.size()) {
            const int a = sorted_idx[pos].first;
            size_t end_a = pos + 1;
            while (end_a < sorted_idx.size() && sorted_idx[end_a].first == a) ++end_a;

            const auto& paos_a = args.lmotriplet_to_paos[a];
            const int npa = static_cast<int>(paos_a.size());
            const int nta = args.n_tno[a];
            if (npa > 0 && nta > 0) {
                CHECK_CUDA(cudaMemcpyAsync(d_paos_a.get(), paos_a.data(), npa * sizeof(int), cudaMemcpyHostToDevice, stream_handle));
                triples_gather_s_rows_kernel<<<static_cast<unsigned int>(npa), 128, 0, stream_handle>>>(
                    npa, st.nbf, d_paos_a.get(), st.d_S_pao.get(), d_S_rows_a.get());
                CHECK_CUDA(cudaGetLastError());
                // Row-major G_a[nta, nbf] = X_tno[a][npa, nta]^T * S_rows_a[npa, nbf]
                CHECK_CUBLAS(cublasDgemm(
                    cublas_handle, CUBLAS_OP_N, CUBLAS_OP_T,
                    st.nbf, nta, npa, &one,
                    d_S_rows_a.get(), st.nbf,
                    st.iter_x_ptrs[a], nta,
                    &zero, d_G_a.get(), st.nbf));

                size_t cur = pos;
                while (cur < end_a) {
                    h_spans.clear();
                    h_paos_cat.clear();
                    h_s_ops.clear();
                    size_t m_elems = 0;
                    size_t next_cur = cur;
                    while (next_cur < end_a) {
                        const int loc_i = sorted_idx[next_cur].second;
                        const int eid = eids[loc_i];
                        const int b = edge_b[eid];
                        const int npb = static_cast<int>(args.lmotriplet_to_paos[b].size());
                        const int ntb = args.n_tno[b];
                        const int npb_pad = st.iter_n_pad[b];
                        const size_t need = static_cast<size_t>(nta) * npb;
                        if (!h_spans.empty() && m_elems + need > MAX_M_BATCH_ELEMS) break;
                        const int p_off = static_cast<int>(h_paos_cat.size());
                        const auto& paos_b = args.lmotriplet_to_paos[b];
                        h_paos_cat.insert(h_paos_cat.end(), paos_b.begin(), paos_b.end());
                        h_spans.push_back({p_off, npb, m_elems});
                        // Row-major padded S_e[npa_pad, npb_pad]: write physical [nta, ntb] with row stride npb_pad
                        // Col-major S_e^T[npb_pad, npa_pad]: write top-left [ntb, nta] = X_b^T[ntb, npb] * M_e^T[npb, nta], ldc = npb_pad
                        h_s_ops.push_back({
                            CUBLAS_OP_N, CUBLAS_OP_N,
                            ntb, nta, npb,
                            ntb, npb, npb_pad,
                            1.0, 0.0,
                            st.iter_x_ptrs[b],
                            nullptr,
                            d_S_dst + dst_offs[loc_i],
                        });
                        m_elems += need;
                        ++next_cur;
                    }
                    const int ne = static_cast<int>(h_spans.size());
                    ensure_sync(d_edge_spans, ne, "Iter edge_spans");
                    ensure_sync(d_edge_paos, std::max<size_t>(1, h_paos_cat.size()), "Iter edge_paos");
                    ensure_sync(d_M_edge_batch, std::max<size_t>(1, m_elems), "Iter M_edge_batch");
                    for (int ei = 0; ei < ne; ++ei) {
                        h_s_ops[ei].B = d_M_edge_batch.get() + h_spans[ei].m_off;
                    }
                    CHECK_CUDA(cudaMemcpyAsync(d_edge_spans.get(), h_spans.data(), ne * sizeof(TriplesEdgeGatherSpan), cudaMemcpyHostToDevice, stream_handle));
                    if (!h_paos_cat.empty()) {
                        CHECK_CUDA(cudaMemcpyAsync(d_edge_paos.get(), h_paos_cat.data(), h_paos_cat.size() * sizeof(int), cudaMemcpyHostToDevice, stream_handle));
                    }
                    triples_gather_g_cols_batch_kernel<<<static_cast<unsigned int>(ne), 256, 0, stream_handle>>>(
                        ne, nta, st.nbf, d_edge_spans.get(), d_edge_paos.get(), d_G_a.get(), d_M_edge_batch.get());
                    CHECK_CUDA(cudaGetLastError());
                    grp_s.run(h_s_ops, stream_handle);
                    cur = next_cur;
                }
            }
            pos = end_a;
        }
    };

    // 2. Precompute ALL unique S_a_b once on GPU if they fit within half of remaining GPU budget.
    auto ts_pre0 = clock::now();
    const size_t s_edges_bytes = tot_s_elems * sizeof(double);
    const bool s_edges_cached = (tot_s_elems > 0) && (s_edges_bytes <= rem_iter_budget / 2);
    TriplesGpuBuf<double> d_S_edges;
    TriplesGpuBuf<double> d_S_chunk;
    if (s_edges_cached) {
        d_S_edges.ensure(tot_s_elems, "Iter S_edges");
        if (st.iter_padded) {
            CHECK_CUDA(cudaMemsetAsync(d_S_edges.get(), 0, s_edges_bytes, stream_handle));
        }
        std::vector<int> all_eids(n_edges_total);
        for (int e = 0; e < n_edges_total; ++e) all_eids[e] = e;
        compute_s_edges(all_eids, edge_s_off, d_S_edges.get());
        CHECK_CUDA(cudaStreamSynchronize(stream_handle));
        // Free S_pao, X_tno, and edge-builder buffers now that all padded overlaps are cached!
        d_paos_a.reset();
        d_S_rows_a.reset();
        d_G_a.reset();
        d_edge_spans.reset();
        d_edge_paos.reset();
        d_M_edge_batch.reset();
        grp_s.reset();
        const size_t freed_x_bytes = st.iter_x_pool.allocated_bytes() + st.d_iter_X_tno.capacity() * sizeof(double);
        st.iter_x_pool.clear();
        st.d_iter_X_tno.reset();
        st.iter_x_ptrs.clear();
        st.d_S_pao.reset();
        st.static_held_bytes = 0;
        st.iter_held_bytes = (st.iter_held_bytes > freed_x_bytes) ? (st.iter_held_bytes - freed_x_bytes) : 0;
    }
    const double t_s_precomp_s = secs_since(ts_pre0);

    // 3. Static per-triplet metadata for batched (T) energy evaluation & RMS.
    std::vector<double> h_pref(n_triplets, 1.0);
    for (int ijk = 0; ijk < n_triplets; ++ijk) {
        int i, j, k;
        std::tie(i, j, k) = args.ijk_to_i_j_k[ijk];
        if (i == j && j == k) {
            h_pref[ijk] = 1.0 / 6.0;
        } else if (i == j || j == k || i == k) {
            h_pref[ijk] = 0.5;
        }
    }
    TriplesGpuBuf<int> d_n_tno(std::max(1, n_triplets), "Iter n_tno");
    TriplesGpuBuf<int> d_n_pad(std::max(1, n_triplets), "Iter n_pad");
    TriplesGpuBuf<size_t> d_n3_off(std::max(1, n_triplets), "Iter n3_off");
    TriplesGpuBuf<double> d_pref(std::max(1, n_triplets), "Iter pref");
    TriplesGpuBuf<double> d_rms(std::max(1, n_triplets), "Iter rms");
    if (n_triplets > 0) {
        CHECK_CUDA(cudaMemcpyAsync(d_n_tno.get(), args.n_tno.data(), n_triplets * sizeof(int), cudaMemcpyHostToDevice, stream_handle));
        CHECK_CUDA(cudaMemcpyAsync(d_n_pad.get(), st.iter_n_pad.data(), n_triplets * sizeof(int), cudaMemcpyHostToDevice, stream_handle));
        CHECK_CUDA(cudaMemcpyAsync(d_n3_off.get(), st.iter_t_n3_off.data(), n_triplets * sizeof(size_t), cudaMemcpyHostToDevice, stream_handle));
        CHECK_CUDA(cudaMemcpyAsync(d_pref.get(), h_pref.data(), n_triplets * sizeof(double), cudaMemcpyHostToDevice, stream_handle));
    }

    // Order triplets by ntno descending, then greedy-color the triplet coupling graph so each color is an
    // independent set: updating each color in parallel on GPU is 100% exact Gauss-Seidel (zero Jacobi slowdown!).
    std::vector<int> triplets_by_ntno(n_triplets);
    for (int ijk = 0; ijk < n_triplets; ++ijk) triplets_by_ntno[ijk] = ijk;
    std::sort(triplets_by_ntno.begin(), triplets_by_ntno.end(), [&](int a, int b) {
        if (args.n_tno[a] != args.n_tno[b]) return args.n_tno[a] > args.n_tno[b];
        return a < b;
    });
    std::vector<int> triplet_color(n_triplets, -1);
    std::vector<int> used_stamp;
    int n_colors = 0;
    for (int u : triplets_by_ntno) {
        if (args.n_tno[u] <= 0) continue;
        for (const auto& tm : nbr_terms[u]) {
            const int c = triplet_color[tm.nbr];
            if (c >= 0) {
                if (c >= static_cast<int>(used_stamp.size())) used_stamp.resize(c + 1, -1);
                used_stamp[c] = u;
            }
        }
        int chosen = 0;
        while (chosen < static_cast<int>(used_stamp.size()) && used_stamp[chosen] == u) ++chosen;
        triplet_color[u] = chosen;
        if (chosen >= n_colors) n_colors = chosen + 1;
    }
    std::vector<std::vector<int>> color_triplets(n_colors);
    for (int u : triplets_by_ntno) {
        if (triplet_color[u] >= 0) color_triplets[triplet_color[u]].push_back(u);
    }

    const size_t rem_chunk_budget =
        triples_compute_gpu_budget(args.options, st.static_held_bytes + st.iter_held_bytes + (s_edges_cached ? s_edges_bytes : 0));
    // Cap d_R_chunk (<=17-20%) and each of d_bufA, d_bufB independently (<=25% each) so that
    // high-water marks d_R_chunk + d_bufA + d_bufB never exceed 70% of rem_chunk_budget,
    // leaving >=30% headroom for on-the-fly d_S_chunk, grouped-GEMM pointer arrays, and cuBLAS workspace.
    const size_t r_chunk_budget =
        std::max<size_t>(8ULL << 20, std::min<size_t>(8192ULL << 20, rem_chunk_budget / (s_edges_cached ? 5 : 6)));
    const size_t task_buf_each =
        std::max<size_t>(8ULL << 20, std::min<size_t>(24576ULL << 20, rem_chunk_budget / 4));

    // Reusable per-chunk / per-sub-batch GPU buffers
    TriplesGpuBuf<TriplesIterChunkTriplet> d_tr;
    TriplesGpuBuf<double> d_R_chunk, d_bufA, d_bufB;
    TriplesGpuBuf<TriplesIterPermTask> d_perm_tasks;
    TriplesGroupedGemmRunner grp_g0, grp_g2, grp_g1;
    TriplesGpuBuf<TriplesIterTrTask> d_tr_tasks;
    TriplesGpuBuf<TriplesIterAccumTask> d_accum_tasks;

    std::vector<double> e_ijk_old(n_triplets, 0.0);
    std::vector<double> h_e_ijk(n_triplets, 0.0);
    std::vector<double> h_rms(n_triplets, 0.0);
    std::vector<int> active;
    active.reserve(n_triplets);

    struct ChunkTask {
        int b;
        int ijk;
        int n_new_pad;
        int nbr;
        int n_old_pad;
        int perm_idx;
        double coeff;
        int edge_id;
        int transS;
    };
    std::vector<TriplesIterChunkTriplet> h_tr;
    std::vector<int> chunk_tstart, chunk_tend;
    std::vector<ChunkTask> chunk_tasks;
    std::vector<int> edge_to_chunk_slot;
    if (!s_edges_cached) edge_to_chunk_slot.assign(n_edges_total, -1);
    std::vector<int> chunk_eids;
    std::vector<size_t> chunk_s_offs;

    std::vector<TriplesIterPermTask> h_perm;
    std::vector<TriplesGrpGemmOp> h_g0, h_g2, h_g1;
    std::vector<TriplesIterTrTask> h_tr_acb;
    std::vector<TriplesIterAccumTask> h_accum;

    size_t max_groups = 0;
    size_t total_sub_batches = 0;

    int iteration = 1;
    double e_curr = 0.0, e_prev = 0.0;
    bool e_converged = false, r_converged = false;
    auto t_iter_all0 = clock::now();

    while (!(e_converged && r_converged)) {
        std::time_t time_start = std::time(nullptr);
        if (n_triplets > 0) {
            CHECK_CUDA(cudaMemsetAsync(d_rms.get(), 0, static_cast<size_t>(n_triplets) * sizeof(double), stream_handle));
        }

        for (int col = 0; col < n_colors; ++col) {
            active.clear();
            for (int ijk : color_triplets[col]) {
                if (std::fabs(args.e_ijk[ijk] - e_ijk_old[ijk]) < std::fabs(e_ijk_old[ijk] * T_CUT_ITER)) continue;
                active.push_back(ijk);
            }

            const int n_act = static_cast<int>(active.size());
            int pos = 0;
            while (pos < n_act) {
                const int n_first = args.n_tno[active[pos]];
                const int np_first = st.iter_n_pad[active[pos]];
                size_t r_elems = static_cast<size_t>(np_first) * np_first * np_first;
                int end_pos = pos + 1;
                while (end_pos < n_act) {
                    const int B_try = end_pos - pos + 1;
                    const int n_cur = args.n_tno[active[end_pos]];
                    const int np_cur = st.iter_n_pad[active[end_pos]];
                    const size_t add_r = static_cast<size_t>(np_cur) * np_cur * np_cur;
                    if (B_try > 2048) break;
                    if (B_try > 128 && n_cur * 3 < n_first) break;
                    if ((r_elems + add_r) * sizeof(double) > r_chunk_budget) break;
                    r_elems += add_r;
                    ++end_pos;
                }
                const int B = end_pos - pos;

                h_tr.resize(B);
                chunk_tstart.resize(B);
                chunk_tend.resize(B);
                chunk_tasks.clear();
                size_t r_cur = 0;
                size_t max_chunk_n3 = 1;
                size_t max_acc_tiles = 1;
                for (int b = 0; b < B; ++b) {
                    const int ijk = active[pos + b];
                    int i, j, k;
                    std::tie(i, j, k) = args.ijk_to_i_j_k[ijk];
                    const int nt = args.n_tno[ijk];
                    const int np = st.iter_n_pad[ijk];
                    const size_t nt3 = static_cast<size_t>(nt) * nt * nt;
                    const size_t np3 = static_cast<size_t>(np) * np * np;
                    const size_t tt = (static_cast<size_t>(nt) + 15) / 16;
                    max_chunk_n3 = std::max(max_chunk_n3, nt3);
                    max_acc_tiles = std::max(max_acc_tiles, static_cast<size_t>(nt) * tt * tt);
                    h_tr[b] = {
                        ijk, nt, np,
                        st.f_lmo_diag[i] + st.f_lmo_diag[j] + st.f_lmo_diag[k],
                        st.iter_t_n3_off[ijk], st.iter_t_e_off[ijk], r_cur,
                        0, 0
                    };
                    r_cur += np3;
                    chunk_tstart[b] = static_cast<int>(chunk_tasks.size());
                    for (const auto& tm : nbr_terms[ijk]) {
                        chunk_tasks.push_back({b, ijk, np, tm.nbr, st.iter_n_pad[tm.nbr], tm.perm_idx, tm.coeff, tm.edge_id, tm.transS});
                    }
                    chunk_tend[b] = static_cast<int>(chunk_tasks.size());
                }

                // Initialize R_chunk[b] = W_ijk + T_ijk * (e_a + e_b + e_c - f_ijk) over [0..n_true)^3
                ensure_sync(d_tr, B, "Iter d_tr");
                ensure_sync(d_R_chunk, std::max<size_t>(1, r_cur), "Iter d_R_chunk");
                CHECK_CUDA(cudaMemcpyAsync(d_tr.get(), h_tr.data(), B * sizeof(TriplesIterChunkTriplet), cudaMemcpyHostToDevice, stream_handle));
                const unsigned int bpt_r = static_cast<unsigned int>(std::min<size_t>(16, std::max<size_t>(1, (max_chunk_n3 + 255) / 256)));
                triples_iter_init_r_chunk_kernel<<<dim3(bpt_r, static_cast<unsigned int>(B)), 256, 0, stream_handle>>>(
                    B, d_tr.get(), st.d_iter_W.get(), st.d_iter_T.get(), st.d_iter_e_tno.get(), d_R_chunk.get());
                CHECK_CUDA(cudaGetLastError());

                // If S edges are not cached globally, compute unique padded S_e for this chunk on-the-fly.
                if (!s_edges_cached && !chunk_tasks.empty()) {
                    chunk_eids.clear();
                    chunk_s_offs.clear();
                    size_t cs_tot = 0;
                    for (const auto& ct : chunk_tasks) {
                        if (edge_to_chunk_slot[ct.edge_id] == -1) {
                            edge_to_chunk_slot[ct.edge_id] = static_cast<int>(chunk_eids.size());
                            chunk_eids.push_back(ct.edge_id);
                            chunk_s_offs.push_back(cs_tot);
                            cs_tot += static_cast<size_t>(st.iter_n_pad[edge_a[ct.edge_id]]) *
                                      static_cast<size_t>(st.iter_n_pad[edge_b[ct.edge_id]]);
                        }
                    }
                    ensure_sync(d_S_chunk, std::max<size_t>(1, cs_tot), "Iter S_chunk");
                    if (st.iter_padded && cs_tot > 0) {
                        CHECK_CUDA(cudaMemsetAsync(d_S_chunk.get(), 0, cs_tot * sizeof(double), stream_handle));
                    }
                    compute_s_edges(chunk_eids, chunk_s_offs, d_S_chunk.get());
                }

                // Sub-batch chunk_tasks so d_bufA and d_bufB each stay strictly within task_buf_each (and <= 65000 < gridDim.y limit 65535).
                constexpr int MAX_SUB_TASKS = 65000;
                const int n_ctasks = static_cast<int>(chunk_tasks.size());
                int ts = 0;
                while (ts < n_ctasks) {
                    size_t sum_p0 = 0, sum_m1 = 0, sum_m2 = 0, sum_at = 0, sum_m3 = 0;
                    int te = ts;
                    while (te < n_ctasks && (te - ts) < MAX_SUB_TASKS) {
                        const auto& ct = chunk_tasks[te];
                        const size_t no = static_cast<size_t>(ct.n_old_pad);
                        const size_t nn = static_cast<size_t>(ct.n_new_pad);
                        const size_t add_p0 = (ct.perm_idx != 0) ? (no * no * no) : 0;
                        const size_t add_m1 = nn * no * no;
                        const size_t add_m2 = nn * nn * no;
                        const size_t add_at = nn * nn * no;
                        const size_t add_m3 = nn * nn * nn;
                        const size_t try_A = std::max({sum_p0 + add_p0, sum_m2 + add_m2, sum_m3 + add_m3});
                        const size_t try_B = std::max(sum_m1 + add_m1, sum_at + add_at);
                        if (te > ts && (try_A * sizeof(double) > task_buf_each || try_B * sizeof(double) > task_buf_each)) break;
                        sum_p0 += add_p0;
                        sum_m1 += add_m1;
                        sum_m2 += add_m2;
                        sum_at += add_at;
                        sum_m3 += add_m3;
                        ++te;
                    }
                    const int nt_sub = te - ts;
                    ++total_sub_batches;
                    const size_t need_A = std::max({size_t(1), sum_p0, sum_m2, sum_m3});
                    const size_t need_B = std::max({size_t(1), sum_m1, sum_at});
                    ensure_sync(d_bufA, need_A, "Iter bufA");
                    ensure_sync(d_bufB, need_B, "Iter bufB");

                    h_perm.clear();
                    h_g0.resize(nt_sub);
                    h_g2.resize(nt_sub);
                    h_tr_acb.resize(nt_sub);
                    h_g1.resize(nt_sub);
                    h_accum.resize(nt_sub);

                    size_t off_p0 = 0, off_m1 = 0, off_m2 = 0, off_at = 0, off_m3 = 0;
                    size_t max_perm_tiles = 1, max_tr_tiles = 1;
                    for (int ti = 0; ti < nt_sub; ++ti) {
                        const auto& ct = chunk_tasks[ts + ti];
                        const int nn = ct.n_new_pad;
                        const int no = ct.n_old_pad;
                        const size_t no_sz = static_cast<size_t>(no);
                        const size_t nn_sz = static_cast<size_t>(nn);

                        const double* S_ptr = s_edges_cached
                                                  ? (d_S_edges.get() + edge_s_off[ct.edge_id])
                                                  : (d_S_chunk.get() + chunk_s_offs[edge_to_chunk_slot[ct.edge_id]]);
                        const int ldS = (ct.transS == 0) ? no : nn;

                        const double* P0_ptr = nullptr;
                        if (ct.perm_idx == 0) {
                            P0_ptr = st.d_iter_T.get() + st.iter_t_n3_off[ct.nbr];
                        } else {
                            double* dst_p0 = d_bufA.get() + off_p0;
                            h_perm.push_back({st.d_iter_T.get() + st.iter_t_n3_off[ct.nbr], dst_p0, no, ct.perm_idx});
                            P0_ptr = dst_p0;
                            off_p0 += no_sz * no_sz * no_sz;
                            const size_t nt_no = (no_sz + 15) / 16;
                            const size_t p_tiles = (ct.perm_idx == 2)
                                                       ? (((no_sz * no_sz + 15) / 16) * nt_no)
                                                       : (no_sz * nt_no * nt_no);
                            max_perm_tiles = std::max(max_perm_tiles, p_tiles);
                        }
                        double* M1_ptr = d_bufB.get() + off_m1;
                        off_m1 += nn_sz * no_sz * no_sz;
                        double* M2_ptr = d_bufA.get() + off_m2;
                        off_m2 += nn_sz * nn_sz * no_sz;
                        double* AT_ptr = d_bufB.get() + off_at;
                        off_at += nn_sz * nn_sz * no_sz;
                        double* M3_ptr = d_bufA.get() + off_m3;
                        off_m3 += nn_sz * nn_sz * nn_sz;
                        max_tr_tiles = std::max(max_tr_tiles, nn_sz * ((nn_sz + 15) / 16) * ((no_sz + 15) / 16));

                        // Mode 0: row-major M1[nn, no^2] = op_S(S)[nn, no] * P0[no, no^2]
                        //         col-major M1^T[no^2, nn] = P0^T[no^2, no] * opB(S_cm)[no, nn]
                        h_g0[ti] = {
                            CUBLAS_OP_N, ct.transS ? CUBLAS_OP_T : CUBLAS_OP_N,
                            no * no, nn, no,
                            no * no, ldS, no * no,
                            1.0, 0.0,
                            P0_ptr, S_ptr, M1_ptr,
                        };

                        // Mode 2: row-major M2[nn * no, nn] = M1[nn * no, no] * op_ST(S)[no, nn]
                        //         col-major M2^T[nn, nn * no] = opA(S_cm)[nn, no] * M1^T[no, nn * no]
                        h_g2[ti] = {
                            (ct.transS == 0) ? CUBLAS_OP_T : CUBLAS_OP_N, CUBLAS_OP_N,
                            nn, nn * no, no,
                            ldS, no, nn,
                            1.0, 0.0,
                            S_ptr, M1_ptr, M2_ptr,
                        };

                        // Transpose (a, c_old, b_new) -> (a, b_new, c_old)
                        h_tr_acb[ti] = {M2_ptr, AT_ptr, nn, no};

                        // Mode 1: row-major M3[nn^2, nn] = AT[nn^2, no] * op_ST(S)[no, nn]
                        //         col-major M3^T[nn, nn^2] = opA(S_cm)[nn, no] * AT^T[no, nn^2]
                        h_g1[ti] = {
                            (ct.transS == 0) ? CUBLAS_OP_T : CUBLAS_OP_N, CUBLAS_OP_N,
                            nn, nn * nn, no,
                            ldS, no, nn,
                            1.0, 0.0,
                            S_ptr, AT_ptr, M3_ptr,
                        };

                        h_accum[ti] = {M3_ptr, ct.coeff};
                    }

                    for (int b = 0; b < B; ++b) {
                        const int s = std::max(chunk_tstart[b], ts);
                        const int e = std::min(chunk_tend[b], te);
                        if (s < e) {
                            h_tr[b].task_start = s - ts;
                            h_tr[b].task_end = e - ts;
                        } else {
                            h_tr[b].task_start = 0;
                            h_tr[b].task_end = 0;
                        }
                    }

                    ensure_sync(d_tr_tasks, nt_sub, "Iter tr_tasks");
                    ensure_sync(d_accum_tasks, nt_sub, "Iter accum_tasks");
                    CHECK_CUDA(cudaMemcpyAsync(d_tr.get(), h_tr.data(), B * sizeof(TriplesIterChunkTriplet), cudaMemcpyHostToDevice, stream_handle));
                    CHECK_CUDA(cudaMemcpyAsync(d_tr_tasks.get(), h_tr_acb.data(), nt_sub * sizeof(TriplesIterTrTask), cudaMemcpyHostToDevice, stream_handle));
                    CHECK_CUDA(cudaMemcpyAsync(d_accum_tasks.get(), h_accum.data(), nt_sub * sizeof(TriplesIterAccumTask), cudaMemcpyHostToDevice, stream_handle));

                    if (!h_perm.empty()) {
                        const int n_perm = static_cast<int>(h_perm.size());
                        ensure_sync(d_perm_tasks, n_perm, "Iter perm_tasks");
                        CHECK_CUDA(cudaMemcpyAsync(d_perm_tasks.get(), h_perm.data(), n_perm * sizeof(TriplesIterPermTask), cudaMemcpyHostToDevice, stream_handle));
                        const unsigned int bpt_p = static_cast<unsigned int>(std::min<size_t>(16, std::max<size_t>(1, max_perm_tiles)));
                        triples_iter_perm_batch_kernel<<<dim3(bpt_p, static_cast<unsigned int>(n_perm)), dim3(16, 16), 0, stream_handle>>>(
                            n_perm, d_perm_tasks.get());
                        CHECK_CUDA(cudaGetLastError());
                    }

                    grp_g0.run(h_g0, stream_handle);
                    grp_g2.run(h_g2, stream_handle);

                    const unsigned int bpt_tr = static_cast<unsigned int>(std::min<size_t>(16, std::max<size_t>(1, max_tr_tiles)));
                    triples_iter_tr_acb_batch_kernel<<<dim3(bpt_tr, static_cast<unsigned int>(nt_sub)), dim3(16, 16), 0, stream_handle>>>(
                        nt_sub, d_tr_tasks.get());
                    CHECK_CUDA(cudaGetLastError());

                    grp_g1.run(h_g1, stream_handle);
                    max_groups = std::max({max_groups, grp_g0.last_group_count(), grp_g2.last_group_count(), grp_g1.last_group_count()});

                    const unsigned int bpt_acc = static_cast<unsigned int>(std::min<size_t>(32, std::max<size_t>(1, max_acc_tiles)));
                    triples_iter_accum_r_batch_kernel<<<dim3(bpt_acc, static_cast<unsigned int>(B)), dim3(16, 16), 0, stream_handle>>>(
                        B, d_tr.get(), d_accum_tasks.get(), d_R_chunk.get());
                    CHECK_CUDA(cudaGetLastError());

                    ts = te;
                }

                if (!s_edges_cached) {
                    for (int eid : chunk_eids) edge_to_chunk_slot[eid] = -1;
                }

                // Update T_ijk -= R_ijk / denom and compute exact per-triplet RMS
                triples_iter_update_rms_kernel<<<static_cast<unsigned int>(B), 256, 0, stream_handle>>>(
                    B, d_tr.get(), d_R_chunk.get(), st.d_iter_e_tno.get(), st.d_iter_T.get(), d_rms.get());
                CHECK_CUDA(cudaGetLastError());

                pos = end_pos;
            }
        }

        // Evaluate exact (T) energy across all triplets in one batched launch
        if (n_triplets > 0) {
            triples_t_energy_batch_kernel<<<static_cast<unsigned int>(n_triplets), 256, 0, stream_handle>>>(
                n_triplets, d_n_tno.get(), d_n_pad.get(), d_n3_off.get(), d_pref.get(),
                st.d_iter_V.get(), st.d_iter_T.get(), st.d_iter_e_ijk.get());
            CHECK_CUDA(cudaGetLastError());
            CHECK_CUDA(cudaMemcpyAsync(h_e_ijk.data(), st.d_iter_e_ijk.get(), n_triplets * sizeof(double), cudaMemcpyDeviceToHost, stream_handle));
            CHECK_CUDA(cudaMemcpyAsync(h_rms.data(), d_rms.get(), n_triplets * sizeof(double), cudaMemcpyDeviceToHost, stream_handle));
            CHECK_CUDA(cudaStreamSynchronize(stream_handle));
        }

        e_prev = e_curr;
        e_ijk_old = args.e_ijk;
        args.e_ijk = h_e_ijk;
        e_curr = 0.0;
        double r_curr = 0.0;
        for (int ijk = 0; ijk < n_triplets; ++ijk) {
            e_curr += args.e_ijk[ijk];
            if (h_rms[ijk] > r_curr) r_curr = h_rms[ijk];
        }

        r_converged = std::fabs(r_curr) < r_conv;
        e_converged = std::fabs(e_curr - e_prev) < e_conv;

        std::time_t time_stop = std::time(nullptr);
        outfile->Printf("  @LCCSD(T) iter %3d: %16.12f %10.3e %10.3e %8d\n",
                        iteration, e_curr, e_curr - e_prev, r_curr, (int)time_stop - (int)time_start);

        iteration++;
        if (iteration > max_iteration + 1) {
            st.clear_iter_state();
            throw PSIEXCEPTION("Maximum DLPNO iterations exceeded.");
        }
    }

    const double t_iter_s = secs_since(t_iter_all0);
    const double t_total_s = secs_since(t_all0);
    outfile->Printf(
        "    cuEST GPU LCCSD(T) iterations complete: %d iters in %.3fs (S_precomp=%.3fs, iters=%.3fs, S_edges=%s, n_edges=%d, gs_colors=%d, pad=%s, max_groups=%zu, sub_batches=%zu)\n",
        iteration - 1, t_total_s, t_s_precomp_s, t_iter_s,
        s_edges_cached ? "GPU-cached" : "on-the-fly", n_edges_total, n_colors,
        st.iter_padded ? "8" : "off", max_groups, total_sub_batches);

    st.clear_iter_state();
    return e_curr;
}

}  // namespace dlpno
}  // namespace psi

#endif  // USING_cuEST
