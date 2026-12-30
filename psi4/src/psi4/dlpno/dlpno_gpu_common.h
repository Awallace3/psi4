/*
 * @BEGIN LICENSE
 *
 * Psi4: an open-source quantum chemistry software package
 *
 * Copyright (c) 2007-2025 The Psi4 Developers.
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

#ifndef PSI4_DLPNO_GPU_COMMON_H
#define PSI4_DLPNO_GPU_COMMON_H

#ifdef USING_cuEST

#include "psi4/libfock/cuESTCommon.h"
#include "psi4/libmints/matrix.h"
#include "psi4/liboptions/liboptions.h"
#include "psi4/libpsi4util/exception.h"

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cusolverDn.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <sstream>
#include <string>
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
namespace gpu_detail {

template <typename T>
class GpuBuf {
    T* ptr_ = nullptr;
    size_t cap_ = 0;

   public:
    GpuBuf() = default;
    explicit GpuBuf(size_t count, const char* label = "DLPNO GPU buffer") { ensure(count, label); }
    ~GpuBuf() noexcept { reset(); }

    void reset() noexcept {
        if (ptr_) {
            cudaFree(ptr_);
            ptr_ = nullptr;
            cap_ = 0;
        }
    }

    void ensure(size_t count, const char* label = "DLPNO GPU buffer") {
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

    GpuBuf(const GpuBuf&) = delete;
    GpuBuf& operator=(const GpuBuf&) = delete;
    GpuBuf(GpuBuf&& o) noexcept : ptr_(o.ptr_), cap_(o.cap_) {
        o.ptr_ = nullptr;
        o.cap_ = 0;
    }
    GpuBuf& operator=(GpuBuf&& o) noexcept {
        if (this != &o) {
            reset();
            ptr_ = o.ptr_;
            cap_ = o.cap_;
            o.ptr_ = nullptr;
            o.cap_ = 0;
        }
        return *this;
    }

    T* get() const noexcept { return ptr_; }
    size_t count() const noexcept { return cap_; }
    size_t capacity() const noexcept { return cap_; }
    size_t bytes() const noexcept { return cap_ * sizeof(T); }

    T* release_raw() noexcept {
        T* p = ptr_;
        ptr_ = nullptr;
        cap_ = 0;
        return p;
    }
};

template <typename T>
class PinnedBuf {
    T* ptr_ = nullptr;
    size_t cap_ = 0;

   public:
    PinnedBuf() = default;
    ~PinnedBuf() noexcept { reset(); }

    void reset() noexcept {
        if (ptr_) {
            cudaFreeHost(ptr_);
            ptr_ = nullptr;
            cap_ = 0;
        }
    }

    void ensure(size_t count, const char* label = "DLPNO pinned buffer") {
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

    PinnedBuf(const PinnedBuf&) = delete;
    PinnedBuf& operator=(const PinnedBuf&) = delete;
    PinnedBuf(PinnedBuf&& o) noexcept : ptr_(o.ptr_), cap_(o.cap_) {
        o.ptr_ = nullptr;
        o.cap_ = 0;
    }
    PinnedBuf& operator=(PinnedBuf&& o) noexcept {
        if (this != &o) {
            reset();
            ptr_ = o.ptr_;
            cap_ = o.cap_;
            o.ptr_ = nullptr;
            o.cap_ = 0;
        }
        return *this;
    }

    T* get() const noexcept { return ptr_; }
    size_t capacity() const noexcept { return cap_; }
};

class CudaEvent {
    cudaEvent_t ev_ = nullptr;

   public:
    CudaEvent() { CHECK_CUDA(cudaEventCreate(&ev_)); }
    ~CudaEvent() noexcept {
        if (ev_) cudaEventDestroy(ev_);
    }
    CudaEvent(const CudaEvent&) = delete;
    CudaEvent& operator=(const CudaEvent&) = delete;
    CudaEvent(CudaEvent&& o) noexcept : ev_(o.ev_) { o.ev_ = nullptr; }
    CudaEvent& operator=(CudaEvent&& o) noexcept {
        if (this != &o) {
            if (ev_) cudaEventDestroy(ev_);
            ev_ = o.ev_;
            o.ev_ = nullptr;
        }
        return *this;
    }

    cudaEvent_t get() const noexcept { return ev_; }
    void record(cudaStream_t stream) const { CHECK_CUDA(cudaEventRecord(ev_, stream)); }
    static double elapsed_sec(const CudaEvent& a, const CudaEvent& b) {
        float ms = 0.0f;
        CHECK_CUDA(cudaEventElapsedTime(&ms, a.ev_, b.ev_));
        return static_cast<double>(ms) * 1.0e-3;
    }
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
    cusolverDnParams_t get() const noexcept { return params_; }
};

class CublasGuard {
    cublasMath_t prev_math_ = CUBLAS_DEFAULT_MATH;
    cublasPointerMode_t prev_ptr_mode_ = CUBLAS_POINTER_MODE_HOST;
    bool restore_math_ = false;
    bool restore_ptr_mode_ = false;

   public:
    explicit CublasGuard(bool bind_cusolver = true) {
        CHECK_CUBLAS(cublasSetStream(cublas_handle, stream_handle));
        if (bind_cusolver) {
            CHECK_CUSOLVER(cusolverDnSetStream(cusolver_handle, stream_handle));
        }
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
    ~CublasGuard() noexcept {
        if (restore_ptr_mode_) cublasSetPointerMode(cublas_handle, prev_ptr_mode_);
        if (restore_math_) cublasSetMathMode(cublas_handle, prev_math_);
    }
    CublasGuard(const CublasGuard&) = delete;
    CublasGuard& operator=(const CublasGuard&) = delete;
};

inline bool cuda_graph_enabled() noexcept {
    static const bool enabled = []() {
        const char* env = std::getenv("PSI4_DLPNO_NO_CUDA_GRAPH");
        return !(env && env[0] == '1');
    }();
    return enabled;
}

struct GpuStreamPool {
    static constexpr int kMaxN = 8;
    int n_streams = 0;
    cudaStream_t streams[kMaxN] = {};
    cublasHandle_t handles[kMaxN] = {};
    GpuBuf<uint8_t> ws[kMaxN];
    cublasHandle_t main_handle = nullptr;
    GpuBuf<uint8_t> main_ws;
    cudaEvent_t ev_fork = nullptr;
    cudaEvent_t ev_join[kMaxN] = {};
    size_t ws_bytes_each = 0;

    void init(int n_req, size_t ws_per_stream, cudaStream_t main_stream_opt = nullptr,
              const char* ws_label = "DLPNO cublas ws") {
        reset();
        if (n_req <= 0) return;
        n_streams = std::min(n_req, kMaxN);
        ws_bytes_each = ws_per_stream;
        CHECK_CUDA(cudaEventCreateWithFlags(&ev_fork, cudaEventDisableTiming));
        if (main_stream_opt != nullptr) {
            CHECK_CUBLAS(cublasCreate(&main_handle));
            CHECK_CUBLAS(cublasSetStream(main_handle, main_stream_opt));
            CHECK_CUBLAS(cublasSetMathMode(main_handle, CUBLAS_DEFAULT_MATH));
            CHECK_CUBLAS(cublasSetPointerMode(main_handle, CUBLAS_POINTER_MODE_HOST));
            if (ws_per_stream > 0) {
                main_ws.ensure(ws_per_stream, ws_label);
                CHECK_CUBLAS(cublasSetWorkspace(main_handle, main_ws.get(), ws_per_stream));
            }
        }
        for (int k = 0; k < n_streams; ++k) {
            CHECK_CUDA(cudaStreamCreateWithFlags(&streams[k], cudaStreamNonBlocking));
            CHECK_CUBLAS(cublasCreate(&handles[k]));
            CHECK_CUBLAS(cublasSetStream(handles[k], streams[k]));
            CHECK_CUBLAS(cublasSetMathMode(handles[k], CUBLAS_DEFAULT_MATH));
            CHECK_CUBLAS(cublasSetPointerMode(handles[k], CUBLAS_POINTER_MODE_HOST));
            if (ws_per_stream > 0) {
                ws[k].ensure(ws_per_stream, ws_label);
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
        if (main_handle) {
            cublasDestroy(main_handle);
            main_handle = nullptr;
        }
        main_ws.reset();
        if (ev_fork) {
            cudaEventDestroy(ev_fork);
            ev_fork = nullptr;
        }
        n_streams = 0;
        ws_bytes_each = 0;
    }

    ~GpuStreamPool() noexcept { reset(); }
    GpuStreamPool() = default;
    GpuStreamPool(const GpuStreamPool&) = delete;
    GpuStreamPool& operator=(const GpuStreamPool&) = delete;
};

struct GpuGraphCache {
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
        if (!allow_graph || disabled || !cuda_graph_enabled()) {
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

    template <typename Fn>
    void run(cudaStream_t stream, bool allow_graph, Fn&& body) {
        run(stream, nullptr, nullptr, allow_graph, std::forward<Fn>(body));
    }

    ~GpuGraphCache() noexcept { reset(); }
    GpuGraphCache() = default;
    GpuGraphCache(const GpuGraphCache&) = delete;
    GpuGraphCache& operator=(const GpuGraphCache&) = delete;
};

inline size_t compute_gpu_budget(Options& options, size_t already_held_bytes = 0,
                                 const char* stage_label = "DLPNO cuEST", size_t* free_out = nullptr) {
    const int cap_mb = options.get_int("DLPNO_GPU_MEMORY_MB");
    if (cap_mb < 0) {
        throw PSIEXCEPTION("DLPNO_GPU_MEMORY_MB must be >= 0.");
    }
    size_t free_bytes = 0, total_bytes = 0;
    if (!cuest_common::device_memory(&free_bytes, &total_bytes)) {
        throw PSIEXCEPTION(std::string(stage_label) + ": failed to query GPU memory via cudaMemGetInfo.");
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

inline int quantize_dim(int d, int small_min = 16, int small_max = 64) noexcept {
    if (d <= small_min) return small_min;
    if (d <= small_max) return ((d + 15) / 16) * 16;
    if (d <= 512) return ((d + 31) / 32) * 32;
    return ((d + 63) / 64) * 64;
}

inline int quantize_q(int d) noexcept { return quantize_dim(d, 16, 128); }

struct DomainSpan {
    int off;
    int len;
};

struct SparseDfLayout {
    size_t qij_elems = 0;
    size_t qia_elems = 0;
    size_t qab_elems = 0;
    size_t uv_map_elems = 0;
    size_t total_bytes = 0;
    std::vector<size_t> h_qij_off;
    std::vector<size_t> h_qia_off;
    std::vector<size_t> h_qab_off;
    std::vector<size_t> h_atom_uv_off;
    std::vector<int> h_atom_nlmo;
    std::vector<int> h_atom_npao;
};

inline SparseDfLayout prepare_sparse_df_layout(
    int natom, int naux, int naocc, int nbf,
    const std::vector<SharedMatrix>& qij,
    const std::vector<SharedMatrix>& qia,
    const std::vector<SharedMatrix>& qab,
    const std::vector<std::vector<int>>& riatom_to_lmos_ext,
    const std::vector<std::vector<int>>& riatom_to_paos_ext) {
    SparseDfLayout L;
    L.h_qij_off.assign(naux, 0);
    L.h_qia_off.assign(naux, 0);
    L.h_qab_off.assign(naux, 0);
    for (int q = 0; q < naux; ++q) {
        L.h_qij_off[q] = L.qij_elems;
        L.h_qia_off[q] = L.qia_elems;
        L.h_qab_off[q] = L.qab_elems;
        L.qij_elems += static_cast<size_t>(qij[q]->nrow()) * static_cast<size_t>(qij[q]->ncol());
        L.qia_elems += static_cast<size_t>(qia[q]->nrow()) * static_cast<size_t>(qia[q]->ncol());
        L.qab_elems += static_cast<size_t>(qab[q]->nrow());
    }
    L.h_atom_nlmo.assign(natom, 0);
    L.h_atom_npao.assign(natom, 0);
    L.h_atom_uv_off.assign(natom, 0);
    for (int a = 0; a < natom; ++a) {
        L.h_atom_nlmo[a] = static_cast<int>(riatom_to_lmos_ext[a].size());
        L.h_atom_npao[a] = static_cast<int>(riatom_to_paos_ext[a].size());
        L.h_atom_uv_off[a] = L.uv_map_elems;
        L.uv_map_elems += static_cast<size_t>(L.h_atom_npao[a]) * static_cast<size_t>(L.h_atom_npao[a]);
    }
    L.total_bytes =
        (L.qij_elems + L.qia_elems + L.qab_elems) * sizeof(double) +
        (static_cast<size_t>(natom) * naocc + static_cast<size_t>(natom) * nbf + L.uv_map_elems +
         2 * static_cast<size_t>(natom) + static_cast<size_t>(naux)) *
            sizeof(int) +
        (3 * static_cast<size_t>(naux) + static_cast<size_t>(natom)) * sizeof(size_t);
    return L;
}

struct SparseDfGpuBundle {
    GpuBuf<int> d_q_to_center;
    GpuBuf<int> d_atom_nlmo;
    GpuBuf<int> d_atom_npao;
    GpuBuf<int> d_atom_lmo_dense;
    GpuBuf<int> d_atom_pao_dense;
    GpuBuf<size_t> d_atom_uv_off;
    GpuBuf<int> d_atom_uv_map;
    GpuBuf<size_t> d_qij_off;
    GpuBuf<size_t> d_qia_off;
    GpuBuf<size_t> d_qab_off;
    GpuBuf<double> d_qij_data;
    GpuBuf<double> d_qia_data;
    GpuBuf<double> d_qab_data;

    void reset() noexcept {
        d_q_to_center.reset();
        d_atom_nlmo.reset();
        d_atom_npao.reset();
        d_atom_lmo_dense.reset();
        d_atom_pao_dense.reset();
        d_atom_uv_off.reset();
        d_atom_uv_map.reset();
        d_qij_off.reset();
        d_qia_off.reset();
        d_qab_off.reset();
        d_qij_data.reset();
        d_qia_data.reset();
        d_qab_data.reset();
    }

    void upload(
        int natom, int naux, int naocc, int nbf,
        const std::vector<int>& q_to_center,
        const SparseDfLayout& L,
        const std::vector<SharedMatrix>& qij,
        const std::vector<SharedMatrix>& qia,
        const std::vector<SharedMatrix>& qab,
        const std::vector<std::vector<int>>& riatom_to_paos_ext,
        const std::vector<std::vector<int>>& riatom_to_lmos_ext_dense,
        const std::vector<std::vector<int>>& riatom_to_paos_ext_dense,
        const std::vector<std::vector<std::vector<int>>>& riatom_to_pao_pairs_dense,
        const char* tag,
        cudaStream_t stream) {
        std::vector<int> h_atom_lmo_dense(static_cast<size_t>(natom) * naocc, -1);
        std::vector<int> h_atom_pao_dense(static_cast<size_t>(natom) * nbf, -1);
        std::unique_ptr<int[]> h_atom_uv_map(L.uv_map_elems > 0 ? new int[L.uv_map_elems] : nullptr);
#pragma omp parallel for schedule(dynamic, 1)
        for (int a = 0; a < natom; ++a) {
            std::memcpy(h_atom_lmo_dense.data() + static_cast<size_t>(a) * naocc,
                        riatom_to_lmos_ext_dense[a].data(), static_cast<size_t>(naocc) * sizeof(int));
            std::memcpy(h_atom_pao_dense.data() + static_cast<size_t>(a) * nbf,
                        riatom_to_paos_ext_dense[a].data(), static_cast<size_t>(nbf) * sizeof(int));
            const auto& paos_a = riatom_to_paos_ext[a];
            const int m = static_cast<int>(paos_a.size());
            if (m == 0) continue;
            int* dst_uv = h_atom_uv_map.get() + L.h_atom_uv_off[a];
            for (int ul = 0; ul < m; ++ul) {
                const int u = paos_a[ul];
                const auto& row_dense = riatom_to_pao_pairs_dense[a][u];
                for (int vl = 0; vl < m; ++vl) {
                    dst_uv[static_cast<size_t>(ul) * m + vl] = row_dense[paos_a[vl]];
                }
            }
        }

        d_q_to_center.ensure(naux, tag);
        d_atom_nlmo.ensure(natom, tag);
        d_atom_npao.ensure(natom, tag);
        d_atom_lmo_dense.ensure(h_atom_lmo_dense.size(), tag);
        d_atom_pao_dense.ensure(h_atom_pao_dense.size(), tag);
        d_atom_uv_off.ensure(natom, tag);
        d_atom_uv_map.ensure(std::max<size_t>(1, L.uv_map_elems), tag);
        d_qij_off.ensure(naux, tag);
        d_qia_off.ensure(naux, tag);
        d_qab_off.ensure(naux, tag);
        d_qij_data.ensure(std::max<size_t>(1, L.qij_elems), tag);
        d_qia_data.ensure(std::max<size_t>(1, L.qia_elems), tag);
        d_qab_data.ensure(std::max<size_t>(1, L.qab_elems), tag);

        CHECK_CUDA(cudaMemcpyAsync(d_q_to_center.get(), q_to_center.data(), naux * sizeof(int), cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_atom_nlmo.get(), L.h_atom_nlmo.data(), natom * sizeof(int), cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_atom_npao.get(), L.h_atom_npao.data(), natom * sizeof(int), cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_atom_lmo_dense.get(), h_atom_lmo_dense.data(), h_atom_lmo_dense.size() * sizeof(int), cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_atom_pao_dense.get(), h_atom_pao_dense.data(), h_atom_pao_dense.size() * sizeof(int), cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_atom_uv_off.get(), L.h_atom_uv_off.data(), natom * sizeof(size_t), cudaMemcpyHostToDevice, stream));
        if (L.uv_map_elems > 0) {
            CHECK_CUDA(cudaMemcpyAsync(d_atom_uv_map.get(), h_atom_uv_map.get(), L.uv_map_elems * sizeof(int), cudaMemcpyHostToDevice, stream));
        }
        CHECK_CUDA(cudaMemcpyAsync(d_qij_off.get(), L.h_qij_off.data(), naux * sizeof(size_t), cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_qia_off.get(), L.h_qia_off.data(), naux * sizeof(size_t), cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_qab_off.get(), L.h_qab_off.data(), naux * sizeof(size_t), cudaMemcpyHostToDevice, stream));

        // Double-buffered pinned streaming upload of sparse DF tensors.
        constexpr size_t DF_STAGE_ELEMS = 4ULL << 20;  // 32 MiB per staging slot
        PinnedBuf<double> h_stage[2];
        CudaEvent ev_stage[2];
        bool ev_armed[2] = {false, false};
        int slot = 0;
        auto stream_upload = [&](const std::vector<SharedMatrix>& mats, const std::vector<size_t>& offs,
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
                if (ev_armed[slot]) CHECK_CUDA(cudaEventSynchronize(ev_stage[slot].get()));
                h_stage[slot].ensure(chunk_el, tag);
                double* hp = h_stage[slot].get();
                const size_t base_off = offs[q0];
#pragma omp parallel for schedule(static) if (q1 - q0 >= 8)
                for (int q = q0; q < q1; ++q) {
                    const size_t el = is_1d
                                          ? static_cast<size_t>(mats[q]->nrow())
                                          : (static_cast<size_t>(mats[q]->nrow()) * static_cast<size_t>(mats[q]->ncol()));
                    if (el > 0) std::memcpy(hp + (offs[q] - base_off), mats[q]->pointer()[0], el * sizeof(double));
                }
                CHECK_CUDA(cudaMemcpyAsync(d_dst + base_off, hp, chunk_el * sizeof(double), cudaMemcpyHostToDevice, stream));
                ev_stage[slot].record(stream);
                ev_armed[slot] = true;
                slot ^= 1;
                q0 = q1;
            }
        };
        stream_upload(qij, L.h_qij_off, L.qij_elems, d_qij_data.get(), false);
        stream_upload(qia, L.h_qia_off, L.qia_elems, d_qia_data.get(), false);
        stream_upload(qab, L.h_qab_off, L.qab_elems, d_qab_data.get(), true);
        CHECK_CUDA(cudaStreamSynchronize(stream));
    }
};

inline void run_batched_syev(
    cusolverDnHandle_t handle, cusolverDnParams_t params,
    int dim, int batch, double* d_A, double* d_W,
    GpuBuf<char>& d_work, std::vector<char>& h_work,
    int* d_info, const char* work_label, cudaStream_t stream,
    bool zero_ws = false) {
    size_t lwork_d = 0, lwork_h = 0;
    CHECK_CUSOLVER(cusolverDnXsyevBatched_bufferSize(
        handle, params, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_UPPER,
        static_cast<int64_t>(dim), CUDA_R_64F, d_A, static_cast<int64_t>(dim),
        CUDA_R_64F, d_W, CUDA_R_64F, &lwork_d, &lwork_h, static_cast<int64_t>(batch)));
    d_work.ensure(std::max<size_t>(1, lwork_d), work_label);
    if (h_work.size() < lwork_h) h_work.resize(lwork_h, 0);
    if (zero_ws) {
        CHECK_CUDA(cudaMemsetAsync(d_W, 0, static_cast<size_t>(batch) * dim * sizeof(double), stream));
        if (lwork_d > 0) CHECK_CUDA(cudaMemsetAsync(d_work.get(), 0, lwork_d, stream));
    }
    CHECK_CUDA(cudaMemsetAsync(d_info, 0, static_cast<size_t>(batch) * sizeof(int), stream));
    CHECK_CUSOLVER(cusolverDnXsyevBatched(
        handle, params, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_UPPER,
        static_cast<int64_t>(dim), CUDA_R_64F, d_A, static_cast<int64_t>(dim),
        CUDA_R_64F, d_W, CUDA_R_64F,
        d_work.get(), lwork_d, lwork_h == 0 ? nullptr : h_work.data(), lwork_h,
        d_info, static_cast<int64_t>(batch)));
}

// Shared host/GPU orthocanonicalization, symmetric-pad/eigvec, and metric-gather primitives
// (implemented once in dlpno_gpu_pno.cu and shared with dlpno_gpu_ccsd.cu and dlpno_gpu_triples.cu).
void launch_gather_metric_padded(int B, int A, int naux_global, const DomainSpan* d_spans,
                                 const int* d_ribf_idx, const double* d_full_metric, double* d_L_chunk,
                                 cudaStream_t stream);

void launch_partial_cholesky_pao(int B, int P, int nbf, double s_cut, const DomainSpan* d_pao_spans,
                                 const int* d_pao_idx, const double* d_S_pao, double* d_inv_sqrt,
                                 double* d_S_norm, double* d_L_full, int* d_kept_pao, int* d_n_can,
                                 int* d_int_ws, double* d_dbl_ws, cudaStream_t stream);

void launch_pack_cholesky_lf(int B, int P, int C, int nbf, const DomainSpan* d_pao_spans,
                             const int* d_pao_idx, const int* d_n_can, const int* d_kept_pao,
                             const double* d_inv_sqrt, const double* d_L_full, const double* d_F_pao,
                             double* d_L_sub, double* d_F_sub, cudaStream_t stream);

void launch_pad_sym_diag(int B, int N, double sign_dir, double base_offset, const int* d_n_active,
                         double* d_mat, cudaStream_t stream);

void launch_finalize_eigvecs(int B, int N, bool reverse_active, const int* d_n_active,
                             const double* d_U_in, const double* d_W_in, double* d_U_out,
                             double* d_W_out, cudaStream_t stream);

void host_syev_padded_colmaj(const Matrix& M_active, int N, bool pad_at_bottom, double base_offset,
                             double* out_U_colmaj, double* out_W);

void verify_and_fix_pao_orthocanonicalizer(
    int B, int P, int C, int nbf, double s_cut, double frob2_thresh, int force_orth_mode,
    const SharedMatrix& S_pao_host, const SharedMatrix& F_pao_host,
    const std::function<const std::vector<int>&(int)>& get_paos,
    const std::vector<int>& h_n_can,
    const DomainSpan* d_pao_spans, const int* d_pao_idx, const double* d_S_pao,
    const int* d_n_can, const int* d_kept_pao, const double* d_inv_sqrt, const int* d_syev_info,
    double* d_L_sub, double* d_work, double* d_X_can, double* d_e_pao, int* d_n_mo,
    double** d_ptr_a, double** d_ptr_b,
    std::vector<int>* h_n_mo_out, int& orth_checked, int& orth_fallbacks, cudaStream_t stream);

}  // namespace gpu_detail
}  // namespace dlpno
}  // namespace psi

#endif  // USING_cuEST
#endif  // PSI4_DLPNO_GPU_COMMON_H
