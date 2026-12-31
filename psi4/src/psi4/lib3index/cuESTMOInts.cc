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

#include "cuESTMOInts.h"

#ifdef USING_cuEST

#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <sstream>

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cusolverDn.h>

#include "psi4/lib3index/dftensor.h"
#include "psi4/libfock/cuESTCommon.h"
#include "psi4/libfock/cuESTMemory.h"
#include "psi4/libmints/basisset.h"
#include "psi4/libmints/gshell.h"
#include "psi4/libmints/matrix.h"
#include "psi4/libmints/molecule.h"
#include "psi4/libmints/vector.h"
#include "psi4/liboptions/liboptions.h"
#include "psi4/libpsi4util/PsiOutStream.h"
#include "psi4/libpsi4util/exception.h"
#include "psi4/psi4-dec.h"

extern cublasHandle_t cublas_handle;
extern cusolverDnHandle_t cusolver_handle;
extern cudaStream_t stream_handle;

namespace psi {

namespace {

template <typename HandleT>
class cuESTMOIntsParamGuard {
    cuestParametersType_t type_;
    HandleT handle_ = nullptr;

   public:
    explicit cuESTMOIntsParamGuard(cuestParametersType_t type) : type_(type) {
        CHECK_CUEST(cuestParametersCreate(type_, reinterpret_cast<void**>(&handle_)));
    }
    ~cuESTMOIntsParamGuard() noexcept {
        if (handle_) {
            cuestParametersDestroy(type_, handle_);
            handle_ = nullptr;
        }
    }
    cuESTMOIntsParamGuard(const cuESTMOIntsParamGuard&) = delete;
    cuESTMOIntsParamGuard& operator=(const cuESTMOIntsParamGuard&) = delete;
    HandleT get() const { return handle_; }
};

template <typename T>
class DeviceBuf {
    T* ptr_ = nullptr;
    size_t count_ = 0;

   public:
    DeviceBuf() = default;
    explicit DeviceBuf(size_t count, const char* label = "cuESTMOInts device buffer") { ensure(count, label); }
    ~DeviceBuf() noexcept { reset(); }

    void reset() noexcept {
        if (ptr_) {
            cudaFree(ptr_);
            ptr_ = nullptr;
            count_ = 0;
        }
    }

    void ensure(size_t count, const char* label = "cuESTMOInts device buffer") {
        if (count <= count_) return;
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
        count_ = count;
    }

    DeviceBuf(const DeviceBuf&) = delete;
    DeviceBuf& operator=(const DeviceBuf&) = delete;
    DeviceBuf(DeviceBuf&& o) noexcept : ptr_(o.ptr_), count_(o.count_) {
        o.ptr_ = nullptr;
        o.count_ = 0;
    }
    DeviceBuf& operator=(DeviceBuf&& o) noexcept {
        if (this != &o) {
            reset();
            ptr_ = o.ptr_;
            count_ = o.count_;
            o.ptr_ = nullptr;
            o.count_ = 0;
        }
        return *this;
    }

    T* get() const noexcept { return ptr_; }
    size_t count() const noexcept { return count_; }
};

class ScopedCudaEvent {
    cudaEvent_t ev_ = nullptr;

   public:
    ScopedCudaEvent() { CHECK_CUDA(cudaEventCreate(&ev_)); }
    ~ScopedCudaEvent() noexcept {
        if (ev_) cudaEventDestroy(ev_);
    }
    ScopedCudaEvent(const ScopedCudaEvent&) = delete;
    ScopedCudaEvent& operator=(const ScopedCudaEvent&) = delete;
    void record(cudaStream_t stream) const { CHECK_CUDA(cudaEventRecord(ev_, stream)); }
    cudaEvent_t get() const noexcept { return ev_; }

    static double elapsed_sec(const ScopedCudaEvent& start, const ScopedCudaEvent& stop) {
        CHECK_CUDA(cudaEventSynchronize(stop.ev_));
        float ms = 0.0f;
        CHECK_CUDA(cudaEventElapsedTime(&ms, start.ev_, stop.ev_));
        return static_cast<double>(ms) * 1.0e-3;
    }
};

class ScopedCublasFp64Guard {
    cublasMath_t prev_mode_ = CUBLAS_DEFAULT_MATH;
    bool active_ = false;

   public:
    ScopedCublasFp64Guard() {
        cuest_common::ensure_cuest_initialized();
        CHECK_CUBLAS(cublasGetMathMode(cublas_handle, &prev_mode_));
        CHECK_CUBLAS(cublasSetMathMode(cublas_handle, CUBLAS_DEFAULT_MATH));
        CHECK_CUBLAS(cublasSetStream(cublas_handle, stream_handle));
        CHECK_CUSOLVER(cusolverDnSetStream(cusolver_handle, stream_handle));
        active_ = true;
    }
    ~ScopedCublasFp64Guard() noexcept {
        if (active_) {
            cublasSetMathMode(cublas_handle, prev_mode_);
        }
    }
    ScopedCublasFp64Guard(const ScopedCublasFp64Guard&) = delete;
    ScopedCublasFp64Guard& operator=(const ScopedCublasFp64Guard&) = delete;
};

struct AuxSubBasis {
    cuest_common::WorkspacePtr ws;
    cuestAOBasis_t handle = nullptr;
    size_t persistent_bytes = 0;
    std::vector<int> global_q;
    size_t active_c_beg = 0;
    size_t active_c_end = 0;

    size_t naux_chunk() const { return global_q.size(); }
    size_t n_active() const { return active_c_end - active_c_beg; }

    void reset() noexcept {
        if (handle) {
            cuestAOBasisDestroy(handle);
            handle = nullptr;
        }
        ws.reset();
        persistent_bytes = 0;
        global_q.clear();
        active_c_beg = 0;
        active_c_end = 0;
    }

    ~AuxSubBasis() noexcept { reset(); }
    AuxSubBasis() = default;
    AuxSubBasis(const AuxSubBasis&) = delete;
    AuxSubBasis& operator=(const AuxSubBasis&) = delete;
};

struct StoredDfPlan {
    cuest_common::WorkspacePtr ws;
    cuestDFIntPlan_t handle = nullptr;
    size_t persistent_bytes = 0;

    ~StoredDfPlan() noexcept {
        if (handle) {
            cuestDFIntPlanDestroy(handle);
            handle = nullptr;
        }
        ws.reset();
    }
    StoredDfPlan() = default;
    StoredDfPlan(const StoredDfPlan&) = delete;
    StoredDfPlan& operator=(const StoredDfPlan&) = delete;
};

bool cuest_moints_plan_fits(size_t already_held, size_t persistent_bytes, size_t temporary_bytes,
                            size_t max_device_bytes, bool require_headroom) {
    const size_t peak = already_held + persistent_bytes + temporary_bytes;
    if (max_device_bytes > 0) {
        if (peak > max_device_bytes) return false;
        if (require_headroom && (already_held + persistent_bytes) > (max_device_bytes * 3) / 4) return false;
    }
    size_t free_bytes = 0, total_bytes = 0;
    if (cuest_common::device_memory(&free_bytes, &total_bytes)) {
        if ((persistent_bytes + temporary_bytes) > free_bytes) return false;
        if (require_headroom && persistent_bytes > (free_bytes * 3) / 4) return false;
    }
    return true;
}

void cuest_moints_check_plan_budget(const char* step, size_t already_held, size_t persistent_bytes,
                                    size_t temporary_bytes, size_t max_device_bytes) {
    const size_t peak = already_held + persistent_bytes + temporary_bytes;
    if (max_device_bytes > 0 && peak > max_device_bytes) {
        std::ostringstream msg;
        msg << "cuESTMOInts (" << step << "): peak device requirement " << peak << " B (held=" << already_held
            << " B + persistent=" << persistent_bytes << " B + temporary=" << temporary_bytes
            << " B) exceeds configured cap of " << max_device_bytes << " B.";
        throw PSIEXCEPTION(msg.str());
    }
    size_t free_bytes = 0, total_bytes = 0;
    if (cuest_common::device_memory(&free_bytes, &total_bytes) && (persistent_bytes + temporary_bytes) > free_bytes) {
        std::ostringstream msg;
        msg << "cuESTMOInts (" << step << "): required " << (persistent_bytes + temporary_bytes)
            << " device bytes (persistent=" << persistent_bytes << " B + temporary=" << temporary_bytes
            << " B) exceeds available free VRAM (" << free_bytes << " B of " << total_bytes << " B).";
        throw PSIEXCEPTION(msg.str());
    }
}

bool try_query_dfmo_ws_for_plan(cuestDFIntPlan_t plan, size_t nleft, size_t nright, size_t var_bytes,
                                cuestWorkspaceDescriptor_t* out_desc) {
    if (!plan || !out_desc || nleft == 0 || nright == 0 || var_bytes == 0) return false;
    cuESTMOIntsParamGuard<cuestDFMOIntegralsComputeParameters_t> params(CUEST_DFMOINTEGRALSCOMPUTE_PARAMETERS);
    cuestWorkspaceDescriptor_t var_desc{};
    var_desc.hostBufferSizeInBytes = 0;
    var_desc.deviceBufferSizeInBytes = var_bytes;
    cuestWorkspaceDescriptor_t temp_desc{};
    const uint64_t nl = static_cast<uint64_t>(nleft);
    const uint64_t nr = static_cast<uint64_t>(nright);
    cuestStatus_t status = cuestDFMOIntegralsComputeWorkspaceQuery(cuest_handle, plan, params.get(), &var_desc,
                                                                   &temp_desc, 1, &nl, &nr, nullptr, nullptr, nullptr);
    if (status == CUEST_STATUS_SUCCESS) {
        *out_desc = temp_desc;
        return true;
    }
    if (status == CUEST_STATUS_EXCEPTION || status == CUEST_STATUS_INVALID_ARGUMENT ||
        status == CUEST_STATUS_INVALID_SIZE) {
        return false;
    }
    CHECK_CUEST(status);
    return false;
}

void compute_dfmo_for_plan(cuestDFIntPlan_t plan, size_t nleft, size_t nright, const double* d_Cleft,
                           const double* d_Cright, double* d_out, size_t var_bytes, size_t max_temp_bytes) {
    cuESTMOIntsParamGuard<cuestDFMOIntegralsComputeParameters_t> params(CUEST_DFMOINTEGRALSCOMPUTE_PARAMETERS);
    cuestWorkspaceDescriptor_t var_desc{};
    var_desc.hostBufferSizeInBytes = 0;
    var_desc.deviceBufferSizeInBytes = var_bytes;
    cuestWorkspaceDescriptor_t temp_desc{};
    const uint64_t nl = static_cast<uint64_t>(nleft);
    const uint64_t nr = static_cast<uint64_t>(nright);
    CHECK_CUEST(cuestDFMOIntegralsComputeWorkspaceQuery(cuest_handle, plan, params.get(), &var_desc, &temp_desc, 1, &nl,
                                                        &nr, d_Cleft, d_Cright, d_out));
    auto temp_ws =
        cuest_common::allocateWorkspaceSafe(temp_desc, max_temp_bytes, "cuEST Q-chunked DFMO transform scratch");
    CHECK_CUEST(cuestDFMOIntegralsCompute(cuest_handle, plan, params.get(), &var_desc, temp_ws.get(), 1, &nl, &nr,
                                          d_Cleft, d_Cright, d_out));
}

}  // namespace

namespace cuest_moints {

size_t query_metric_power_peak_bytes(size_t naux, size_t held_bytes) {
    if (naux == 0) return held_bytes;
    cuest_common::ensure_cuest_initialized();
    const size_t mat_bytes = naux * naux * sizeof(double);
    int lwork = 0;
    CHECK_CUSOLVER(cusolverDnDsyevd_bufferSize(cusolver_handle, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_UPPER,
                                               static_cast<int>(naux), nullptr, static_cast<int>(naux), nullptr,
                                               &lwork));
    return held_bytes + 3 * mat_bytes + 2 * naux * sizeof(double) + static_cast<size_t>(lwork) * sizeof(double) +
           sizeof(int);
}

int compute_metric_power_gpu(const SharedMatrix& metric, double power, double condition, size_t held_bytes,
                             size_t budget, size_t free_bytes, double* d_out, bool print_mem_row) {
    if (!metric) {
        throw PSIEXCEPTION("cuest_moints::compute_metric_power_gpu: metric matrix must be non-null.");
    }
    const size_t naux = static_cast<size_t>(metric->nrow());
    if (naux != static_cast<size_t>(metric->ncol())) {
        throw PSIEXCEPTION("cuest_moints::compute_metric_power_gpu: metric matrix must be square.");
    }
    if (naux == 0) return 0;
    if (!d_out) {
        throw PSIEXCEPTION("cuest_moints::compute_metric_power_gpu: d_out must be non-null.");
    }

    ScopedCublasFp64Guard cublas_guard;
    const size_t mat_bytes = naux * naux * sizeof(double);
    int n_dropped_eigs = 0;

    int lwork = 0;
    CHECK_CUSOLVER(cusolverDnDsyevd_bufferSize(cusolver_handle, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_UPPER,
                                               static_cast<int>(naux), d_out, static_cast<int>(naux), d_out, &lwork));

    const size_t metric_peak = held_bytes + 3 * mat_bytes + 2 * naux * sizeof(double) +
                               static_cast<size_t>(lwork) * sizeof(double) + sizeof(int);
    if (budget > 0 && metric_peak > budget) {
        std::ostringstream msg;
        msg << "cuESTMOInts (Metric J^p): required " << metric_peak << " B exceeds GPU budget " << budget
            << " B (held=" << held_bytes << " B, naux=" << naux << ", free=" << free_bytes << " B).";
        throw PSIEXCEPTION(msg.str());
    }

    if (print_mem_row) {
        const char* label = (power < 0.0) ? "Metric J^-1/2" : "Metric J^1/2";
        cuest_common::print_memory_row(label, mat_bytes, 2 * mat_bytes + static_cast<size_t>(lwork) * sizeof(double));
    }

    DeviceBuf<double> d_U(naux * naux, "cuESTMOInts metric eigenvectors");
    DeviceBuf<double> d_W(naux, "cuESTMOInts metric eigenvalues");
    DeviceBuf<double> d_work(static_cast<size_t>(lwork), "cuESTMOInts syevd scratch");
    DeviceBuf<int> d_info(1, "cuESTMOInts syevd info");

    CHECK_CUDA(cudaMemcpyAsync(d_U.get(), metric->pointer()[0], mat_bytes, cudaMemcpyHostToDevice, stream_handle));
    // Zero cuSOLVER workspace so sytrd4_gpu padding reads remain initcheck-clean.
    CHECK_CUDA(cudaMemsetAsync(d_W.get(), 0, naux * sizeof(double), stream_handle));
    CHECK_CUDA(cudaMemsetAsync(d_work.get(), 0, static_cast<size_t>(lwork) * sizeof(double), stream_handle));
    CHECK_CUDA(cudaMemsetAsync(d_info.get(), 0, sizeof(int), stream_handle));
    CHECK_CUSOLVER(cusolverDnDsyevd(cusolver_handle, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_UPPER,
                                    static_cast<int>(naux), d_U.get(), static_cast<int>(naux), d_W.get(), d_work.get(),
                                    lwork, d_info.get()));

    int h_info = 0;
    std::vector<double> h_W(naux);
    CHECK_CUDA(cudaMemcpyAsync(&h_info, d_info.get(), sizeof(int), cudaMemcpyDeviceToHost, stream_handle));
    CHECK_CUDA(cudaMemcpyAsync(h_W.data(), d_W.get(), naux * sizeof(double), cudaMemcpyDeviceToHost, stream_handle));
    CHECK_CUDA(cudaStreamSynchronize(stream_handle));

    const char* force_syev_env = std::getenv("PSI4_DLPNO_FORCE_SYEV_FALLBACK");
    const bool force_syev_fb = (force_syev_env != nullptr && force_syev_env[0] == '1');
    if (h_info != 0 || force_syev_fb) {
        outfile->Printf("    cuESTMOInts: cusolverDnDsyevd returned info=%d; falling back to host LAPACK.\n", h_info);
        auto U_host = std::make_shared<Matrix>("cuESTMOInts metric eigvecs (host fallback)", naux, naux);
        auto W_host = std::make_shared<Vector>("cuESTMOInts metric eigvals (host fallback)", naux);
        metric->diagonalize(U_host, W_host, ascending);
        std::memcpy(h_W.data(), W_host->pointer(), naux * sizeof(double));
        std::vector<double> h_U_colmaj(naux * naux);
        double** up = U_host->pointer();
        for (size_t c = 0; c < naux; ++c) {
            for (size_t r = 0; r < naux; ++r) {
                h_U_colmaj[r + c * naux] = up[r][c];
            }
        }
        CHECK_CUDA(cudaMemcpyAsync(d_U.get(), h_U_colmaj.data(), mat_bytes, cudaMemcpyHostToDevice, stream_handle));
        CHECK_CUDA(cudaStreamSynchronize(stream_handle));
    }

    d_work.reset();
    d_info.reset();

    const double lam_max = h_W[naux - 1];
    const double thresh = condition * lam_max;
    std::vector<double> h_S(naux, 0.0);
    for (size_t k = 0; k < naux; ++k) {
        if (h_W[k] > thresh && h_W[k] > 0.0) {
            if (power == 0.5) {
                h_S[k] = std::sqrt(h_W[k]);
            } else if (power == -0.5) {
                h_S[k] = 1.0 / std::sqrt(h_W[k]);
            } else {
                h_S[k] = std::pow(h_W[k], power);
            }
        } else {
            ++n_dropped_eigs;
        }
    }

    DeviceBuf<double> d_S(naux, "cuESTMOInts scaled eigenvalues");
    DeviceBuf<double> d_US(naux * naux, "cuESTMOInts scaled eigenvectors");
    CHECK_CUDA(cudaMemcpyAsync(d_S.get(), h_S.data(), naux * sizeof(double), cudaMemcpyHostToDevice, stream_handle));

    CHECK_CUBLAS(cublasDdgmm(cublas_handle, CUBLAS_SIDE_RIGHT, static_cast<int>(naux), static_cast<int>(naux),
                             d_U.get(), static_cast<int>(naux), d_S.get(), 1, d_US.get(), static_cast<int>(naux)));

    const double one = 1.0, zero = 0.0;
    CHECK_CUBLAS(cublasDgemm(cublas_handle, CUBLAS_OP_N, CUBLAS_OP_T, static_cast<int>(naux), static_cast<int>(naux),
                             static_cast<int>(naux), &one, d_US.get(), static_cast<int>(naux), d_U.get(),
                             static_cast<int>(naux), &zero, d_out, static_cast<int>(naux)));
    CHECK_CUDA(cudaStreamSynchronize(stream_handle));
    return n_dropped_eigs;
}

SharedMatrix compute_coulomb_metric(std::shared_ptr<BasisSet> auxiliary) {
    if (!auxiliary) {
        throw PSIEXCEPTION("cuest_moints::compute_coulomb_metric: auxiliary basis must be non-null.");
    }
    FittingMetric metric(auxiliary, true);
    metric.form_fitting_metric();
    return std::make_shared<Matrix>(metric.get_metric());
}

}  // namespace cuest_moints

cuESTMOInts::cuESTMOInts(std::shared_ptr<BasisSet> primary, std::shared_ptr<BasisSet> auxiliary, Options& options,
                         size_t max_device_bytes, double pq_threshold_override)
    : primary_(primary),
      auxiliary_(auxiliary),
      pq_threshold_(1.0E-14),
      condition_(1.0E-12),
      integral_direct_(false),
      mixed_precision_(options.get_bool("CUEST_MIXED_PRECISION")),
      max_device_bytes_(max_device_bytes) {
    if (!primary_ || !auxiliary_) {
        throw PSIEXCEPTION("cuESTMOInts: primary and auxiliary basis sets must be non-null.");
    }
    if (!auxiliary_->has_puream()) {
        throw PSIEXCEPTION("cuESTMOInts requires a spherical-harmonic auxiliary basis set; '" + auxiliary_->name() +
                           "' is Cartesian.");
    }

    pq_threshold_ = (pq_threshold_override >= 0.0) ? pq_threshold_override : options.get_double("INTS_TOLERANCE");
    integral_direct_ = options.get_bool("CUEST_INTS_DIRECT");
    condition_ = options.get_double("DF_FITTING_CONDITION");
    try {
        common_init();
    } catch (...) {
        destroy_cuest_objects();
        throw;
    }
}

void cuESTMOInts::destroy_cuest_objects() noexcept {
    if (cuest_df_plan_) {
        cuestDFIntPlanDestroy(cuest_df_plan_);
        cuest_df_plan_ = nullptr;
    }
    if (cuest_pair_list_) {
        cuestAOPairListDestroy(cuest_pair_list_);
        cuest_pair_list_ = nullptr;
    }
    cuest_dfint_plan_ws_.reset();
    cuest_pair_list_ws_.reset();
    persistent_device_bytes_ = 0;
}

cuESTMOInts::~cuESTMOInts() noexcept { destroy_cuest_objects(); }

void cuESTMOInts::common_init() {
    cuest_common::ensure_cuest_initialized();
    cuest_common::configure_math_mode(mixed_precision_);

    // basis handles
    cuest_primary_basis_ = primary_->cuest_basis();
    cuest_auxiliary_basis_ = auxiliary_->cuest_basis();

    cuestWorkspaceDescriptor_t persistentWorkspaceDescriptor{};
    cuestWorkspaceDescriptor_t temporaryWorkspaceDescriptor{};

    // AO Pair List
    auto mol = primary_->molecule();
    size_t natom = mol->natom();

    cuESTMOIntsParamGuard<cuestAOPairListParameters_t> pair_params(CUEST_AOPAIRLIST_PARAMETERS);

    CHECK_CUEST(cuestAOPairListCreateWorkspaceQuery(
        cuest_handle, cuest_primary_basis_, static_cast<uint64_t>(natom), mol->geometry().pointer()[0], pq_threshold_,
        pair_params.get(), &persistentWorkspaceDescriptor, &temporaryWorkspaceDescriptor, nullptr));

    cuest_common::print_memory_row("AO pair list", persistentWorkspaceDescriptor.deviceBufferSizeInBytes,
                                   temporaryWorkspaceDescriptor.deviceBufferSizeInBytes);
    cuest_moints_check_plan_budget("AO pair list", 0, persistentWorkspaceDescriptor.deviceBufferSizeInBytes,
                                   temporaryWorkspaceDescriptor.deviceBufferSizeInBytes, max_device_bytes_);

    cuest_pair_list_ws_ =
        cuest_common::allocateWorkspaceSafe(persistentWorkspaceDescriptor, max_device_bytes_, "cuEST AO pair list");
    {
        auto temporaryPairListWorkspace = cuest_common::allocateWorkspaceSafe(
            temporaryWorkspaceDescriptor, max_device_bytes_, "cuEST AO pair list scratch");

        CHECK_CUEST(cuestAOPairListCreate(cuest_handle, cuest_primary_basis_, static_cast<uint64_t>(natom),
                                          mol->geometry().pointer()[0], pq_threshold_, pair_params.get(),
                                          cuest_pair_list_ws_.get(), temporaryPairListWorkspace.get(),
                                          &cuest_pair_list_));
    }
    persistent_device_bytes_ = persistentWorkspaceDescriptor.deviceBufferSizeInBytes;

    cuESTMOIntsParamGuard<cuestDFIntPlanParameters_t> dfint_params(CUEST_DFINTPLAN_PARAMETERS);

    int32_t integral_direct = integral_direct_;
    CHECK_CUEST(cuestParametersConfigure(CUEST_DFINTPLAN_PARAMETERS, dfint_params.get(),
                                         CUEST_DFINTPLAN_PARAMETERS_THREE_INDEX_INTEGRAL_DIRECT, &integral_direct,
                                         sizeof(int32_t)));

    cuestDFIntPlanParametersFittingAlgorithm_t fitting_algorithm =
        CUEST_DFINTPLAN_PARAMETERS_FITTING_ALGORITHM_MATRIXPOWER;
    int32_t fitting_relative = 1;
    double fitting_cutoff = condition_;

    CHECK_CUEST(cuestParametersConfigure(CUEST_DFINTPLAN_PARAMETERS, dfint_params.get(),
                                         CUEST_DFINTPLAN_PARAMETERS_FITTING_ALGORITHM, &fitting_algorithm,
                                         sizeof(cuestDFIntPlanParametersFittingAlgorithm_t)));

    CHECK_CUEST(cuestParametersConfigure(CUEST_DFINTPLAN_PARAMETERS, dfint_params.get(),
                                         CUEST_DFINTPLAN_PARAMETERS_FITTING_RELATIVE_CONDITIONING, &fitting_relative,
                                         sizeof(int32_t)));

    CHECK_CUEST(cuestParametersConfigure(CUEST_DFINTPLAN_PARAMETERS, dfint_params.get(),
                                         CUEST_DFINTPLAN_PARAMETERS_FITTING_CUTOFF, &fitting_cutoff, sizeof(double)));

    persistentWorkspaceDescriptor = {};
    temporaryWorkspaceDescriptor = {};
    CHECK_CUEST(cuestDFIntPlanCreateWorkspaceQuery(cuest_handle, cuest_primary_basis_, cuest_auxiliary_basis_,
                                                   cuest_pair_list_, dfint_params.get(), &persistentWorkspaceDescriptor,
                                                   &temporaryWorkspaceDescriptor, nullptr));

    cuest_common::print_memory_row("DF plan", persistentWorkspaceDescriptor.deviceBufferSizeInBytes,
                                   temporaryWorkspaceDescriptor.deviceBufferSizeInBytes);
    if (!integral_direct_ &&
        !cuest_moints_plan_fits(persistent_device_bytes_, persistentWorkspaceDescriptor.deviceBufferSizeInBytes,
                                temporaryWorkspaceDescriptor.deviceBufferSizeInBytes, max_device_bytes_, true)) {
        const double gib = 1024.0 * 1024.0 * 1024.0;
        outfile->Printf(
            "    cuESTMOInts (DF plan): stored 3-center plan (persistent=%.3f GiB, temp=%.3f GiB) exceeds GPU budget;\n"
            "      automatically switching to integral-direct mode.\n",
            static_cast<double>(persistentWorkspaceDescriptor.deviceBufferSizeInBytes) / gib,
            static_cast<double>(temporaryWorkspaceDescriptor.deviceBufferSizeInBytes) / gib);
        integral_direct_ = 1;
        integral_direct = 1;
        CHECK_CUEST(cuestParametersConfigure(CUEST_DFINTPLAN_PARAMETERS, dfint_params.get(),
                                             CUEST_DFINTPLAN_PARAMETERS_THREE_INDEX_INTEGRAL_DIRECT, &integral_direct,
                                             sizeof(int32_t)));
        persistentWorkspaceDescriptor = {};
        temporaryWorkspaceDescriptor = {};
        CHECK_CUEST(cuestDFIntPlanCreateWorkspaceQuery(
            cuest_handle, cuest_primary_basis_, cuest_auxiliary_basis_, cuest_pair_list_, dfint_params.get(),
            &persistentWorkspaceDescriptor, &temporaryWorkspaceDescriptor, nullptr));
        cuest_common::print_memory_row("DF plan (direct)", persistentWorkspaceDescriptor.deviceBufferSizeInBytes,
                                       temporaryWorkspaceDescriptor.deviceBufferSizeInBytes);
    }
    cuest_moints_check_plan_budget("DF plan", persistent_device_bytes_,
                                   persistentWorkspaceDescriptor.deviceBufferSizeInBytes,
                                   temporaryWorkspaceDescriptor.deviceBufferSizeInBytes, max_device_bytes_);

    // peak memory usage is bound by the allocation of these two workspaces if NOT using integral direct
    cuest_dfint_plan_ws_ =
        cuest_common::allocateWorkspaceSafe(persistentWorkspaceDescriptor, max_device_bytes_, "cuEST DF plan");
    {
        auto temporaryDFIntPlanWorkspace = cuest_common::allocateWorkspaceSafe(
            temporaryWorkspaceDescriptor, max_device_bytes_, "cuEST DF plan scratch");

        CHECK_CUEST(cuestDFIntPlanCreate(cuest_handle, cuest_primary_basis_, cuest_auxiliary_basis_, cuest_pair_list_,
                                         dfint_params.get(), cuest_dfint_plan_ws_.get(),
                                         temporaryDFIntPlanWorkspace.get(), &cuest_df_plan_));
    }
    persistent_device_bytes_ += persistentWorkspaceDescriptor.deviceBufferSizeInBytes;
}

cuestWorkspaceDescriptor_t cuESTMOInts::query_3c_ints_workspace(const std::vector<uint64_t>& nleft,
                                                                const std::vector<uint64_t>& nright,
                                                                size_t variable_device_bytes) const {
    if (nleft.empty() || nleft.size() != nright.size()) {
        throw PSIEXCEPTION("cuESTMOInts::query_3c_ints_workspace: need one or more (left, right) coefficient pairs.");
    }
    for (size_t i = 0; i < nleft.size(); ++i) {
        if (nleft[i] == 0 || nright[i] == 0) {
            throw PSIEXCEPTION(
                "cuESTMOInts::query_3c_ints_workspace: cuEST requires at least one left and one right orbital.");
        }
    }

    cuESTMOIntsParamGuard<cuestDFMOIntegralsComputeParameters_t> params(CUEST_DFMOINTEGRALSCOMPUTE_PARAMETERS);
    cuestWorkspaceDescriptor_t variableBufferSize{};
    variableBufferSize.hostBufferSizeInBytes = 0;
    variableBufferSize.deviceBufferSizeInBytes = variable_device_bytes;

    cuestWorkspaceDescriptor_t temporaryWorkspaceDescriptor{};
    CHECK_CUEST(cuestDFMOIntegralsComputeWorkspaceQuery(cuest_handle, cuest_df_plan_, params.get(), &variableBufferSize,
                                                        &temporaryWorkspaceDescriptor, nleft.size(), nleft.data(),
                                                        nright.data(), nullptr, nullptr, nullptr));
    return temporaryWorkspaceDescriptor;
}

bool cuESTMOInts::try_query_3c_ints_workspace(const std::vector<uint64_t>& nleft, const std::vector<uint64_t>& nright,
                                              size_t variable_device_bytes,
                                              cuestWorkspaceDescriptor_t* out_desc) const {
    if (!out_desc) {
        throw PSIEXCEPTION("cuESTMOInts::try_query_3c_ints_workspace: out_desc must not be null.");
    }
    if (nleft.empty() || nleft.size() != nright.size()) {
        throw PSIEXCEPTION(
            "cuESTMOInts::try_query_3c_ints_workspace: need one or more (left, right) coefficient pairs.");
    }
    for (size_t i = 0; i < nleft.size(); ++i) {
        if (nleft[i] == 0 || nright[i] == 0) {
            throw PSIEXCEPTION(
                "cuESTMOInts::try_query_3c_ints_workspace: cuEST requires at least one left and one right orbital.");
        }
    }
    if (variable_device_bytes == 0) {
        return false;
    }

    cuESTMOIntsParamGuard<cuestDFMOIntegralsComputeParameters_t> params(CUEST_DFMOINTEGRALSCOMPUTE_PARAMETERS);
    cuestWorkspaceDescriptor_t variableBufferSize{};
    variableBufferSize.hostBufferSizeInBytes = 0;
    variableBufferSize.deviceBufferSizeInBytes = variable_device_bytes;

    cuestWorkspaceDescriptor_t temporaryWorkspaceDescriptor{};
    cuestStatus_t status = cuestDFMOIntegralsComputeWorkspaceQuery(
        cuest_handle, cuest_df_plan_, params.get(), &variableBufferSize, &temporaryWorkspaceDescriptor, nleft.size(),
        nleft.data(), nright.data(), nullptr, nullptr, nullptr);
    if (status == CUEST_STATUS_SUCCESS) {
        *out_desc = temporaryWorkspaceDescriptor;
        return true;
    }
    if (status == CUEST_STATUS_EXCEPTION || status == CUEST_STATUS_INVALID_ARGUMENT ||
        status == CUEST_STATUS_INVALID_SIZE) {
        return false;
    }
    CHECK_CUEST(status);
    return false;
}

void cuESTMOInts::compute_3c_ints(const std::vector<uint64_t>& nleft, const std::vector<uint64_t>& nright,
                                  const double* d_Cleft, const double* d_Cright, double* d_out) {
    size_t variable_device_bytes = 2000000000ULL;
    size_t free_bytes = 0, total_bytes = 0;
    if (cuest_common::device_memory(&free_bytes, &total_bytes)) {
        variable_device_bytes = std::min<size_t>(variable_device_bytes, std::max<size_t>(64ULL << 20, free_bytes / 4));
    }
    if (max_device_bytes_ > persistent_device_bytes_) {
        variable_device_bytes =
            std::min<size_t>(variable_device_bytes, (max_device_bytes_ - persistent_device_bytes_) / 2);
    }
    compute_3c_ints(nleft, nright, d_Cleft, d_Cright, d_out, variable_device_bytes, 0);
}

void cuESTMOInts::compute_3c_ints(const std::vector<uint64_t>& nleft, const std::vector<uint64_t>& nright,
                                  const double* d_Cleft, const double* d_Cright, double* d_out,
                                  size_t variable_device_bytes, size_t max_temp_device_bytes) {
    if (nleft.empty() || nleft.size() != nright.size()) {
        throw PSIEXCEPTION("cuESTMOInts::compute_3c_ints: need one or more (left, right) coefficient pairs.");
    }
    for (size_t i = 0; i < nleft.size(); ++i) {
        if (nleft[i] == 0 || nright[i] == 0) {
            throw PSIEXCEPTION("cuESTMOInts::compute_3c_ints: cuEST requires at least one left and one right orbital.");
        }
    }

    cuest_common::configure_math_mode(mixed_precision_);

    // each (left, right) pair -> a [naux, nleft, nright] tensor, concatenated in d_out
    const uint64_t num_matrices = nleft.size();

    cuESTMOIntsParamGuard<cuestDFMOIntegralsComputeParameters_t> params(CUEST_DFMOINTEGRALSCOMPUTE_PARAMETERS);

    cuestWorkspaceDescriptor_t variableBufferSize{};
    variableBufferSize.hostBufferSizeInBytes = 0;
    variableBufferSize.deviceBufferSizeInBytes = variable_device_bytes;

    cuestWorkspaceDescriptor_t temporaryWorkspaceDescriptor{};

    CHECK_CUEST(cuestDFMOIntegralsComputeWorkspaceQuery(cuest_handle, cuest_df_plan_, params.get(), &variableBufferSize,
                                                        &temporaryWorkspaceDescriptor, num_matrices, nleft.data(),
                                                        nright.data(), d_Cleft, d_Cright, d_out));

    cuest_common::print_memory_row("AO->MO transform", 0, temporaryWorkspaceDescriptor.deviceBufferSizeInBytes);

    // peak memory usage is bound by the allocation of this workspace + the size of the output & MO coefficient buffers if using integral direct
    auto temporaryDFMOWorkspace = cuest_common::allocateWorkspaceSafe(
        temporaryWorkspaceDescriptor, max_temp_device_bytes, "cuEST DFMO transform scratch");

    CHECK_CUEST(cuestDFMOIntegralsCompute(cuest_handle, cuest_df_plan_, params.get(), &variableBufferSize,
                                          temporaryDFMOWorkspace.get(), num_matrices, nleft.data(), nright.data(),
                                          d_Cleft, d_Cright, d_out));
}

// ============================================================================
// cuESTQChunkedMOInts: RI-atom Q-chunked stored (direct=false) DFMO builder
// ============================================================================

cuESTQChunkedMOInts::cuESTQChunkedMOInts(std::shared_ptr<BasisSet> primary, std::shared_ptr<BasisSet> auxiliary,
                                         Options& options, SharedMatrix full_metric, size_t max_device_bytes,
                                         double pq_threshold_override, size_t max_chunk_atoms)
    : primary_(std::move(primary)),
      auxiliary_(std::move(auxiliary)),
      full_metric_(std::move(full_metric)),
      pq_threshold_(1.0E-14),
      condition_(1.0E-12),
      mixed_precision_(options.get_bool("CUEST_MIXED_PRECISION")),
      max_device_bytes_(max_device_bytes),
      max_chunk_atoms_(max_chunk_atoms) {
    if (!primary_ || !auxiliary_) {
        throw PSIEXCEPTION("cuESTQChunkedMOInts: primary and auxiliary basis sets must be non-null.");
    }
    if (!auxiliary_->has_puream()) {
        throw PSIEXCEPTION("cuESTQChunkedMOInts requires a spherical-harmonic auxiliary basis set; '" +
                           auxiliary_->name() + "' is Cartesian.");
    }
    const size_t naux = static_cast<size_t>(auxiliary_->nbf());
    if (full_metric_) {
        if (static_cast<size_t>(full_metric_->nrow()) != naux || static_cast<size_t>(full_metric_->ncol()) != naux) {
            throw PSIEXCEPTION("cuESTQChunkedMOInts: full_metric dimensions do not match auxiliary nbf.");
        }
    } else {
        full_metric_ = cuest_moints::compute_coulomb_metric(auxiliary_);
    }

    pq_threshold_ = (pq_threshold_override >= 0.0) ? pq_threshold_override : options.get_double("INTS_TOLERANCE");
    condition_ = options.get_double("DF_FITTING_CONDITION");
    try {
        common_init();
    } catch (...) {
        destroy_cuest_objects();
        throw;
    }
}

void cuESTQChunkedMOInts::destroy_cuest_objects() noexcept {
    if (cuest_pair_list_) {
        cuestAOPairListDestroy(cuest_pair_list_);
        cuest_pair_list_ = nullptr;
    }
    cuest_pair_list_ws_.reset();
    persistent_device_bytes_ = 0;
}

cuESTQChunkedMOInts::~cuESTQChunkedMOInts() noexcept { destroy_cuest_objects(); }

void cuESTQChunkedMOInts::common_init() {
    cuest_common::ensure_cuest_initialized();
    cuest_common::configure_math_mode(mixed_precision_);

    auto mol = primary_->molecule();
    const int natom = mol->natom();

    // Precompute the tightest lowest-AM (prefer s-shell, L=0) RI shell on each atom for inactive centers.
    dummy_shell_per_atom_.assign(natom, -1);
    for (int A = 0; A < natom; ++A) {
        const int ns = auxiliary_->nshell_on_center(A);
        if (ns <= 0) continue;
        int best_am = INT_MAX;
        double best_exp = -1.0;
        for (int q = 0; q < ns; ++q) {
            const int sidx = auxiliary_->shell_on_center(A, q);
            const GaussianShell& gs = auxiliary_->shell(sidx);
            if (gs.nprimitive() <= 0) continue;
            const int am = gs.am();
            const double exp0 = gs.exp(0);
            if (am < best_am || (am == best_am && exp0 > best_exp)) {
                best_am = am;
                best_exp = exp0;
                dummy_shell_per_atom_[A] = sidx;
            }
        }
        if (dummy_shell_per_atom_[A] < 0) {
            throw PSIEXCEPTION("cuESTQChunkedMOInts: auxiliary atom has shells without primitives.");
        }
    }

    // Build reusable global AO pair list once across all RI-atom chunks.
    cuest_primary_basis_ = primary_->cuest_basis();
    cuESTMOIntsParamGuard<cuestAOPairListParameters_t> pair_params(CUEST_AOPAIRLIST_PARAMETERS);
    cuestWorkspaceDescriptor_t pers_desc{}, temp_desc{};
    CHECK_CUEST(cuestAOPairListCreateWorkspaceQuery(cuest_handle, cuest_primary_basis_, static_cast<uint64_t>(natom),
                                                    mol->geometry().pointer()[0], pq_threshold_, pair_params.get(),
                                                    &pers_desc, &temp_desc, nullptr));

    cuest_common::print_memory_row("AO pair list (Q-chunk)", pers_desc.deviceBufferSizeInBytes,
                                   temp_desc.deviceBufferSizeInBytes);
    cuest_moints_check_plan_budget("AO pair list (Q-chunk)", 0, pers_desc.deviceBufferSizeInBytes,
                                   temp_desc.deviceBufferSizeInBytes, max_device_bytes_);

    cuest_pair_list_ws_ =
        cuest_common::allocateWorkspaceSafe(pers_desc, max_device_bytes_, "cuEST Q-chunk AO pair list");
    {
        auto pl_tmp =
            cuest_common::allocateWorkspaceSafe(temp_desc, max_device_bytes_, "cuEST Q-chunk AO pair list scratch");
        CHECK_CUEST(cuestAOPairListCreate(cuest_handle, cuest_primary_basis_, static_cast<uint64_t>(natom),
                                          mol->geometry().pointer()[0], pq_threshold_, pair_params.get(),
                                          cuest_pair_list_ws_.get(), pl_tmp.get(), &cuest_pair_list_));
    }
    persistent_device_bytes_ = pers_desc.deviceBufferSizeInBytes;
}

void cuESTQChunkedMOInts::stream_raw_3c_ints(const Raw3cRequest& request, size_t caller_held_bytes, Stats* stats) {
    stream_raw_3c_ints(std::vector<Raw3cRequest>{request}, caller_held_bytes, stats);
}

void cuESTQChunkedMOInts::stream_raw_3c_ints(const std::vector<Raw3cRequest>& requests, size_t caller_held_bytes,
                                             Stats* stats) {
    using clock = std::chrono::steady_clock;
    auto secs_since = [](clock::time_point t0) { return std::chrono::duration<double>(clock::now() - t0).count(); };

    if (requests.empty()) return;
    for (const auto& req : requests) {
        if (req.n_left == 0 || req.n_right == 0) {
            throw PSIEXCEPTION("cuESTQChunkedMOInts::stream_raw_3c_ints: n_left and n_right must be > 0.");
        }
        if (!req.d_Cleft || !req.d_Cright || !req.on_slab) {
            throw PSIEXCEPTION(
                "cuESTQChunkedMOInts::stream_raw_3c_ints: d_Cleft, d_Cright, and on_slab must be non-null.");
        }
    }

    cuest_common::ensure_cuest_initialized();
    cuest_common::configure_math_mode(mixed_precision_);
    ScopedCublasFp64Guard cublas_guard;

    size_t free_bytes = 0, total_bytes = 0;
    if (!cuest_common::device_memory(&free_bytes, &total_bytes)) {
        throw PSIEXCEPTION("cuESTQChunkedMOInts: failed to query GPU memory via cudaMemGetInfo.");
    }
    const size_t headroom = std::min<size_t>(512ULL << 20, total_bytes / 10);
    const size_t avail_free = (free_bytes > headroom) ? (free_bytes - headroom) : (free_bytes / 2);

    size_t chunk_budget = avail_free;
    const size_t base_held = persistent_device_bytes_ + caller_held_bytes;
    if (max_device_bytes_ > 0) {
        if (base_held >= max_device_bytes_) {
            std::ostringstream msg;
            msg << "cuESTQChunkedMOInts: held buffers (" << base_held
                << " B = pair_list + caller buffers) exceed GPU budget " << max_device_bytes_
                << " B (free=" << free_bytes << " B).";
            throw PSIEXCEPTION(msg.str());
        }
        chunk_budget = std::min(avail_free, max_device_bytes_ - base_held);
    }

    const int natom = primary_->molecule()->natom();
    const size_t n_req = requests.size();

    // Stored (direct=false) DFIntPlan parameters: supports L_primary <= 4 (G) and L_aux <= 8 (H/I/...)
    // with bounded DFMO scratch and exact single-pass 3-center ERI evaluation.
    cuESTMOIntsParamGuard<cuestDFIntPlanParameters_t> dfint_params(CUEST_DFINTPLAN_PARAMETERS);
    const int32_t integral_direct_zero = 0;
    const cuestDFIntPlanParametersFittingAlgorithm_t fitting_algorithm =
        CUEST_DFINTPLAN_PARAMETERS_FITTING_ALGORITHM_MATRIXPOWER;
    const int32_t fitting_relative = 1;
    CHECK_CUEST(cuestParametersConfigure(CUEST_DFINTPLAN_PARAMETERS, dfint_params.get(),
                                         CUEST_DFINTPLAN_PARAMETERS_THREE_INDEX_INTEGRAL_DIRECT, &integral_direct_zero,
                                         sizeof(int32_t)));
    CHECK_CUEST(cuestParametersConfigure(CUEST_DFINTPLAN_PARAMETERS, dfint_params.get(),
                                         CUEST_DFINTPLAN_PARAMETERS_FITTING_ALGORITHM, &fitting_algorithm,
                                         sizeof(fitting_algorithm)));
    CHECK_CUEST(cuestParametersConfigure(CUEST_DFINTPLAN_PARAMETERS, dfint_params.get(),
                                         CUEST_DFINTPLAN_PARAMETERS_FITTING_RELATIVE_CONDITIONING, &fitting_relative,
                                         sizeof(int32_t)));
    CHECK_CUEST(cuestParametersConfigure(CUEST_DFINTPLAN_PARAMETERS, dfint_params.get(),
                                         CUEST_DFINTPLAN_PARAMETERS_FITTING_CUTOFF, &condition_, sizeof(double)));

    auto build_aux_subbasis = [&](int atom_beg, int atom_end, AuxSubBasis& out) {
        out.reset();
        cuESTMOIntsParamGuard<cuestAOShellParameters_t> shell_params(CUEST_AOSHELL_PARAMETERS);
        std::vector<cuestAOShell_t> shells;
        std::vector<uint64_t> shells_per_atom(natom, 0);
        struct ShellCleaner {
            std::vector<cuestAOShell_t>& v;
            ~ShellCleaner() noexcept {
                for (auto& s : v) {
                    if (s) cuestAOShellDestroy(s);
                }
            }
        } cleaner{shells};

        for (int A = 0; A < natom; ++A) {
            if (A == atom_beg) out.active_c_beg = out.global_q.size();
            if (A >= atom_beg && A < atom_end) {
                const int ns = auxiliary_->nshell_on_center(A);
                shells_per_atom[A] = static_cast<uint64_t>(ns);
                for (int q = 0; q < ns; ++q) {
                    const GaussianShell& gs = auxiliary_->shell(auxiliary_->shell_on_center(A, q));
                    cuestAOShell_t cs = nullptr;
                    CHECK_CUEST(cuestAOShellCreate(cuest_handle, gs.is_pure() ? 1 : 0, static_cast<uint64_t>(gs.am()),
                                                   static_cast<uint64_t>(gs.nprimitive()), gs.exps(), gs.coefs(),
                                                   shell_params.get(), &cs));
                    shells.push_back(cs);
                    const int q0 = gs.function_index();
                    const int nf = gs.nfunction();
                    for (int f = 0; f < nf; ++f) {
                        out.global_q.push_back(q0 + f);
                    }
                }
            } else if (dummy_shell_per_atom_[A] >= 0) {
                shells_per_atom[A] = 1;
                const GaussianShell& gs = auxiliary_->shell(dummy_shell_per_atom_[A]);
                cuestAOShell_t cs = nullptr;
                CHECK_CUEST(cuestAOShellCreate(cuest_handle, gs.is_pure() ? 1 : 0, static_cast<uint64_t>(gs.am()),
                                               static_cast<uint64_t>(gs.nprimitive()), gs.exps(), gs.coefs(),
                                               shell_params.get(), &cs));
                shells.push_back(cs);
                const int q0 = gs.function_index();
                const int nf = gs.nfunction();
                for (int f = 0; f < nf; ++f) {
                    out.global_q.push_back(q0 + f);
                }
            }
            if (A == atom_end - 1) out.active_c_end = out.global_q.size();
        }

        cuESTMOIntsParamGuard<cuestAOBasisParameters_t> basis_params(CUEST_AOBASIS_PARAMETERS);
        cuestWorkspaceDescriptor_t pers_desc{}, temp_desc{};
        CHECK_CUEST(cuestAOBasisCreateWorkspaceQuery(cuest_handle, static_cast<uint64_t>(natom), shells_per_atom.data(),
                                                     shells.data(), basis_params.get(), &pers_desc, &temp_desc,
                                                     nullptr));
        if (pers_desc.deviceBufferSizeInBytes + temp_desc.deviceBufferSizeInBytes > chunk_budget) {
            throw PSIEXCEPTION("cuESTQChunkedMOInts: auxiliary sub-basis exceeds GPU budget.");
        }
        out.ws = cuest_common::allocateWorkspaceSafe(pers_desc, chunk_budget, "cuEST Q-chunk aux basis");
        auto tmp_ws = cuest_common::allocateWorkspaceSafe(temp_desc, chunk_budget, "cuEST Q-chunk aux basis scratch");
        CHECK_CUEST(cuestAOBasisCreate(cuest_handle, static_cast<uint64_t>(natom), shells_per_atom.data(),
                                       shells.data(), basis_params.get(), out.ws.get(), tmp_ws.get(), &out.handle));
        out.persistent_bytes = pers_desc.deviceBufferSizeInBytes;
    };

    auto probe_chunk_plan = [&](int atom_beg, int cnt) -> bool {
        AuxSubBasis sub;
        try {
            build_aux_subbasis(atom_beg, atom_beg + cnt, sub);
        } catch (const PsiException&) {
            return false;
        }
        cuestWorkspaceDescriptor_t pdesc{}, tdesc{};
        cuestStatus_t st = cuestDFIntPlanCreateWorkspaceQuery(cuest_handle, cuest_primary_basis_, sub.handle,
                                                              cuest_pair_list_, dfint_params.get(), &pdesc, &tdesc,
                                                              nullptr);
        if (st == CUEST_STATUS_INVALID_SIZE || st == CUEST_STATUS_EXCEPTION) {
            return false;
        }
        CHECK_CUEST(st);

        const size_t b_pers = sub.persistent_bytes;
        const size_t p_pers = pdesc.deviceBufferSizeInBytes;
        const size_t p_temp = tdesc.deviceBufferSizeInBytes;
        if (b_pers + p_pers + p_temp > chunk_budget) return false;

        const size_t naux_c = sub.naux_chunk();
        const size_t n_act = sub.n_active();
        const size_t jhalf_c_bytes = naux_c * naux_c * sizeof(double);

        for (const auto& req : requests) {
            const size_t min_row_bytes = (naux_c + n_act) * req.n_right * sizeof(double);
            const size_t min_extra =
                req.extra_device_bytes_fn ? req.extra_device_bytes_fn(atom_beg, atom_beg + cnt, 1, 1) : 0;
            if (b_pers + p_pers + jhalf_c_bytes + min_row_bytes + min_extra >= chunk_budget) return false;
        }

        const size_t metric_peak = cuest_moints::query_metric_power_peak_bytes(naux_c, b_pers + p_pers);
        if (metric_peak > chunk_budget) return false;

        if (cnt > 1 && (b_pers + p_pers + jhalf_c_bytes) > (chunk_budget * 3) / 4) return false;
        return true;
    };

    struct ReqTileSchedule {
        size_t tile = 0;
        size_t slab = 0;
        size_t chosen_var = 0;
        size_t queried_temp = 0;
        size_t extra_bytes = 0;
    };

    ScopedCudaEvent ev_t0, ev_t1, ev_u0, ev_u1;
    Stats local_stats;
    const double one = 1.0, zero = 0.0;
    double** Jf = full_metric_->pointer();

    int atom_beg = 0;
    int prev_cnt = (max_chunk_atoms_ > 0) ? static_cast<int>(max_chunk_atoms_) : natom;

    while (atom_beg < natom) {
        const int rem_atoms = natom - atom_beg;
        const int cap_atoms =
            (max_chunk_atoms_ > 0) ? std::min(rem_atoms, static_cast<int>(max_chunk_atoms_)) : rem_atoms;

        // Binary search largest active atom count in [1, cap_atoms] whose stored plan fits chunk_budget.
        int chosen_cnt = 0;
        const int try_hi = std::min(cap_atoms, std::max(1, prev_cnt));
        if (probe_chunk_plan(atom_beg, try_hi)) {
            chosen_cnt = try_hi;
            if (try_hi < cap_atoms) {
                int lo = try_hi + 1, hi = cap_atoms;
                while (lo <= hi) {
                    const int mid = lo + (hi - lo) / 2;
                    if (probe_chunk_plan(atom_beg, mid)) {
                        chosen_cnt = mid;
                        lo = mid + 1;
                    } else {
                        hi = mid - 1;
                    }
                }
            }
        } else {
            int lo = 1, hi = try_hi - 1;
            while (lo <= hi) {
                const int mid = lo + (hi - lo) / 2;
                if (probe_chunk_plan(atom_beg, mid)) {
                    chosen_cnt = mid;
                    lo = mid + 1;
                } else {
                    hi = mid - 1;
                }
            }
        }

        if (chosen_cnt == 0) {
            std::ostringstream msg;
            msg << "cuESTQChunkedMOInts: even a 1-RI-atom chunk exceeds GPU budget (chunk_budget=" << chunk_budget
                << " B, free=" << free_bytes << " B).";
            throw PSIEXCEPTION(msg.str());
        }

        // Build stored chunk plan and negotiate orbital tiles for every request before running J_chunk^{+1/2}.
        int active_cnt = chosen_cnt;
        while (true) {
            const int atom_end = atom_beg + active_cnt;
            AuxSubBasis chunk_aux;
            StoredDfPlan chunk_plan;

            auto t_p0 = clock::now();
            build_aux_subbasis(atom_beg, atom_end, chunk_aux);
            cuestWorkspaceDescriptor_t pdesc{}, tdesc{};
            CHECK_CUEST(cuestDFIntPlanCreateWorkspaceQuery(cuest_handle, cuest_primary_basis_, chunk_aux.handle,
                                                           cuest_pair_list_, dfint_params.get(), &pdesc, &tdesc,
                                                           nullptr));
            if (local_stats.n_chunks == 0 && active_cnt == chosen_cnt) {
                cuest_common::print_memory_row("DF plan (Q-chunk 0)", pdesc.deviceBufferSizeInBytes,
                                               tdesc.deviceBufferSizeInBytes);
            }
            chunk_plan.ws = cuest_common::allocateWorkspaceSafe(pdesc, chunk_budget, "cuEST Q-chunk DF plan");
            {
                auto tmp_ws = cuest_common::allocateWorkspaceSafe(tdesc, chunk_budget, "cuEST Q-chunk DF plan scratch");
                CHECK_CUEST(cuestDFIntPlanCreate(cuest_handle, cuest_primary_basis_, chunk_aux.handle, cuest_pair_list_,
                                                 dfint_params.get(), chunk_plan.ws.get(), tmp_ws.get(),
                                                 &chunk_plan.handle));
            }
            chunk_plan.persistent_bytes = pdesc.deviceBufferSizeInBytes;
            local_stats.plan_s += secs_since(t_p0);

            const size_t naux_c = chunk_aux.naux_chunk();
            const size_t n_act = chunk_aux.n_active();
            if (n_act == 0) {
                // Chunk atoms carry zero auxiliary functions; advance without launching transforms.
                ++local_stats.n_chunks;
                prev_cnt = active_cnt;
                atom_beg = atom_end;
                break;
            }

            const size_t jhalf_c_bytes = naux_c * naux_c * sizeof(double);
            const size_t held_in_chunk = chunk_aux.persistent_bytes + chunk_plan.persistent_bytes + jhalf_c_bytes;
            if (held_in_chunk >= chunk_budget) {
                if (active_cnt > 1) {
                    active_cnt = std::max(1, active_cnt / 2);
                    continue;
                }
                std::ostringstream msg;
                msg << "cuESTQChunkedMOInts: 1-RI-atom chunk persistent state exceeds GPU budget (chunk_budget="
                    << chunk_budget << " B, free=" << free_bytes << " B).";
                throw PSIEXCEPTION(msg.str());
            }
            const size_t avail_rem = chunk_budget - held_in_chunk;

            // Negotiate tile/slab schedules for all requests before doing metric eigensolve or transforms.
            std::vector<ReqTileSchedule> scheds(n_req);
            bool all_fit = true;
            for (size_t ri = 0; ri < n_req; ++ri) {
                const auto& req = requests[ri];
                const size_t per_row_B = naux_c * req.n_right * sizeof(double);
                const size_t per_row_R = n_act * req.n_right * sizeof(double);
                const size_t max_tile_by_int =
                    std::max<size_t>(1, static_cast<size_t>(INT_MAX) / std::max<size_t>(1, req.n_right));
                const size_t max_tile_by_dev = std::max<size_t>(1, avail_rem / std::max<size_t>(1, per_row_B));
                const size_t init_tile = std::min({req.n_left, max_tile_by_int, max_tile_by_dev});

                std::vector<size_t> var_candidates;
                const size_t raw_vars[] = {
                    std::min<size_t>(2000000000ULL, avail_rem / 2),
                    std::min<size_t>(2000000000ULL, avail_rem / 3),
                    256ULL << 20,
                    64ULL << 20,
                    16ULL << 20,
                    4ULL << 20,
                    1ULL << 20,
                };
                for (size_t v : raw_vars) {
                    if (v > 0 && v <= avail_rem &&
                        std::find(var_candidates.begin(), var_candidates.end(), v) == var_candidates.end()) {
                        var_candidates.push_back(v);
                    }
                }
                if (var_candidates.empty() && avail_rem > 0) var_candidates.push_back(avail_rem);

                ReqTileSchedule best{};
                for (size_t var_try : var_candidates) {
                    auto fits_c = [&](size_t cand, size_t& rt_out, size_t& sl_out, size_t& ex_out) -> bool {
                        if (cand * per_row_B + per_row_R > avail_rem) return false;
                        cuestWorkspaceDescriptor_t desc{};
                        bool ok = try_query_dfmo_ws_for_plan(chunk_plan.handle, cand, req.n_right, var_try, &desc);
                        size_t req_temp = desc.deviceBufferSizeInBytes;
                        if (ok && req.n_left % cand != 0) {
                            cuestWorkspaceDescriptor_t ldesc{};
                            ok = try_query_dfmo_ws_for_plan(chunk_plan.handle, req.n_left % cand, req.n_right, var_try,
                                                            &ldesc);
                            if (ok) req_temp = std::max(req_temp, ldesc.deviceBufferSizeInBytes);
                        }
                        if (!ok || req_temp >= avail_rem) return false;
                        const size_t post_ws = avail_rem - req_temp;
                        const size_t slab_budget = std::min<size_t>(1ULL << 30, post_ws / 6);
                        const size_t s_i = std::min({cand, max_tile_by_int,
                                                     std::max<size_t>(1, slab_budget / std::max<size_t>(1, per_row_R))});
                        const size_t ex_b =
                            req.extra_device_bytes_fn ? req.extra_device_bytes_fn(atom_beg, atom_end, cand, s_i) : 0;
                        if (cand * per_row_B + s_i * per_row_R + ex_b <= post_ws) {
                            rt_out = req_temp;
                            sl_out = s_i;
                            ex_out = ex_b;
                            return true;
                        }
                        return false;
                    };

                    size_t bt = 0, brt = 0, bsl = 0, bex = 0, rt = 0, sl = 0, ex = 0;
                    if (fits_c(init_tile, rt, sl, ex)) {
                        bt = init_tile;
                        brt = rt;
                        bsl = sl;
                        bex = ex;
                    } else if (init_tile > 1) {
                        size_t lo = 1, hi = init_tile - 1;
                        while (lo <= hi) {
                            const size_t mid = lo + (hi - lo) / 2;
                            if (fits_c(mid, rt, sl, ex)) {
                                bt = mid;
                                brt = rt;
                                bsl = sl;
                                bex = ex;
                                lo = mid + 1;
                            } else {
                                if (mid == 1) break;
                                hi = mid - 1;
                            }
                        }
                        if (bt == 0 && fits_c(1, rt, sl, ex)) {
                            bt = 1;
                            brt = rt;
                            bsl = sl;
                            bex = ex;
                        }
                    }
                    if (bt > 0) {
                        best.tile = bt;
                        best.slab = bsl;
                        best.chosen_var = var_try;
                        best.queried_temp = brt;
                        best.extra_bytes = bex;
                        break;
                    }
                }
                if (best.tile == 0) {
                    all_fit = false;
                    break;
                }
                scheds[ri] = best;
            }

            if (!all_fit) {
                if (active_cnt > 1) {
                    active_cnt = std::max(1, active_cnt / 2);
                    continue;
                }
                std::ostringstream msg;
                msg << "cuESTQChunkedMOInts: even a 1-RI-atom / 1-orbital tile does not fit inside GPU budget "
                    << "(chunk_budget=" << chunk_budget << " B, free=" << free_bytes << " B).";
                throw PSIEXCEPTION(msg.str());
            }

            // Slice exact SPD submatrix J_chunk from full_metric_ and build J_chunk^{+1/2} once for this chunk.
            auto t_m0 = clock::now();
            auto J_chunk = std::make_shared<Matrix>("cuEST Q-chunk metric", naux_c, naux_c);
            double** Jc = J_chunk->pointer();
#pragma omp parallel for schedule(static)
            for (size_t a = 0; a < naux_c; ++a) {
                const double* src = Jf[chunk_aux.global_q[a]];
                double* dst = Jc[a];
                for (size_t b = 0; b < naux_c; ++b) {
                    dst[b] = src[chunk_aux.global_q[b]];
                }
            }
            DeviceBuf<double> d_Jhalf_chunk(naux_c * naux_c, "cuEST Q-chunk J^{+1/2}");
            local_stats.dropped_metric_eigs += cuest_moints::compute_metric_power_gpu(
                J_chunk, +0.5, condition_, chunk_aux.persistent_bytes + chunk_plan.persistent_bytes, chunk_budget,
                free_bytes, d_Jhalf_chunk.get(), /*print_mem_row=*/(local_stats.n_chunks == 0));
            local_stats.metric_s += secs_since(t_m0);

            if (local_stats.n_chunks == 0) {
                const size_t row0_b = naux_c * requests[0].n_right * sizeof(double);
                const size_t row0_r = n_act * requests[0].n_right * sizeof(double);
                cuest_common::print_memory_row("DFMO tile (Q-chunk 0)",
                                               scheds[0].tile * row0_b + scheds[0].slab * row0_r + scheds[0].extra_bytes,
                                               scheds[0].queried_temp);
            }

            const size_t nbf = static_cast<size_t>(primary_->nbf());
            const int* active_q_ptr = chunk_aux.global_q.data() + chunk_aux.active_c_beg;

            // Execute every request sequentially against this chunk's live plan + J_chunk^{+1/2}.
            for (size_t ri = 0; ri < n_req; ++ri) {
                const auto& req = requests[ri];
                const auto& sc = scheds[ri];
                const size_t per_row_B = naux_c * req.n_right * sizeof(double);
                const size_t per_row_R = n_act * req.n_right * sizeof(double);
                const size_t tile_static = sc.tile * per_row_B + sc.slab * per_row_R + sc.extra_bytes;
                const size_t max_temp_cap = (avail_rem > tile_static) ? (avail_rem - tile_static) : 0;

                DeviceBuf<double> d_B(naux_c * sc.tile * req.n_right, "cuEST Q-chunk d_B");
                DeviceBuf<double> d_R_slab(n_act * sc.slab * req.n_right, "cuEST Q-chunk d_R_slab");

                for (size_t l_start = 0; l_start < req.n_left; l_start += sc.tile) {
                    const size_t n_l = std::min(sc.tile, req.n_left - l_start);
                    if (req.skip_left_tile_fn && req.skip_left_tile_fn(atom_beg, atom_end, l_start, n_l)) {
                        continue;
                    }
                    const size_t M_full = n_l * req.n_right;
                    ++local_stats.total_tiles;

                    auto t_tile0 = clock::now();
                    double tile_unfit_s = 0.0;
                    ev_t0.record(stream_handle);
                    compute_dfmo_for_plan(chunk_plan.handle, n_l, req.n_right, req.d_Cleft + l_start * nbf,
                                          req.d_Cright, d_B.get(), sc.chosen_var, max_temp_cap);
                    ev_t1.record(stream_handle);

                    for (size_t l_off = 0; l_off < n_l; l_off += sc.slab) {
                        const size_t cur_l = std::min(sc.slab, n_l - l_off);
                        const size_t M_sub = cur_l * req.n_right;

                        // Row-major R_active[n_act, M_sub] = J_chunk^{1/2}[act_beg:act_end, 0:naux_c] * B_chunk[0:naux_c, M_sub]
                        // Col-major: R_active[M_sub, n_act] = B_chunk[M_sub, naux_c] (lda=M_full) *
                        //            J_chunk^{1/2}[0:naux_c, act_beg:act_end] (ldb=naux_c).
                        ev_u0.record(stream_handle);
                        CHECK_CUBLAS(cublasDgemm(
                            cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N, static_cast<int>(M_sub), static_cast<int>(n_act),
                            static_cast<int>(naux_c), &one, d_B.get() + l_off * req.n_right, static_cast<int>(M_full),
                            d_Jhalf_chunk.get() + chunk_aux.active_c_beg * naux_c, static_cast<int>(naux_c), &zero,
                            d_R_slab.get(), static_cast<int>(M_sub)));
                        ev_u1.record(stream_handle);

                        RawSlabView view{};
                        view.d_raw = d_R_slab.get();
                        view.active_global_q = active_q_ptr;
                        view.n_active_q = n_act;
                        view.active_atom_beg = atom_beg;
                        view.active_atom_end = atom_end;
                        view.left_start = l_start + l_off;
                        view.n_left_slab = cur_l;
                        view.n_right = req.n_right;

                        req.on_slab(view);
                        tile_unfit_s += ScopedCudaEvent::elapsed_sec(ev_u0, ev_u1);
                    }
                    const double tile_tr_s = ScopedCudaEvent::elapsed_sec(ev_t0, ev_t1);
                    local_stats.transform_s += tile_tr_s;
                    local_stats.unfit_s += tile_unfit_s;
                    local_stats.callback_s += std::max(0.0, secs_since(t_tile0) - tile_tr_s - tile_unfit_s);
                }
            }

            ++local_stats.n_chunks;
            local_stats.max_chunk_naux = std::max(local_stats.max_chunk_naux, naux_c);
            prev_cnt = active_cnt;
            atom_beg = atom_end;
            break;
        }
    }

    if (stats) {
        stats->n_chunks += local_stats.n_chunks;
        stats->total_tiles += local_stats.total_tiles;
        stats->max_chunk_naux = std::max(stats->max_chunk_naux, local_stats.max_chunk_naux);
        stats->dropped_metric_eigs += local_stats.dropped_metric_eigs;
        stats->plan_s += local_stats.plan_s;
        stats->metric_s += local_stats.metric_s;
        stats->transform_s += local_stats.transform_s;
        stats->unfit_s += local_stats.unfit_s;
        stats->callback_s += local_stats.callback_s;
    }
}

void cuESTQChunkedMOInts::compute_global_fitted_3c_ints(size_t n_left, size_t n_right, const double* d_Cleft,
                                                        const double* d_Cright, double* d_out, size_t caller_held_bytes,
                                                        const double* d_Jinv_full, Stats* stats) {
    if (n_left == 0 || n_right == 0) {
        throw PSIEXCEPTION("cuESTQChunkedMOInts::compute_global_fitted_3c_ints: n_left and n_right must be > 0.");
    }
    if (!d_Cleft || !d_Cright || !d_out) {
        throw PSIEXCEPTION(
            "cuESTQChunkedMOInts::compute_global_fitted_3c_ints: d_Cleft, d_Cright, and d_out must be non-null.");
    }
    const size_t M_total = n_left * n_right;
    if (M_total > static_cast<size_t>(INT_MAX)) {
        throw PSIEXCEPTION("cuESTQChunkedMOInts::compute_global_fitted_3c_ints: n_left * n_right exceeds INT_MAX.");
    }

    cuest_common::ensure_cuest_initialized();
    ScopedCublasFp64Guard cublas_guard;

    const size_t naux_full = static_cast<size_t>(auxiliary_->nbf());
    DeviceBuf<double> local_d_Jinv;
    const double* jinv_ptr = d_Jinv_full;
    size_t extra_held = caller_held_bytes;

    if (!jinv_ptr) {
        size_t free_bytes = 0, total_bytes = 0;
        if (!cuest_common::device_memory(&free_bytes, &total_bytes)) {
            throw PSIEXCEPTION(
                "cuESTQChunkedMOInts::compute_global_fitted_3c_ints: failed to query GPU memory via cudaMemGetInfo.");
        }
        const size_t headroom = std::min<size_t>(512ULL << 20, total_bytes / 10);
        const size_t avail_free = (free_bytes > headroom) ? (free_bytes - headroom) : (free_bytes / 2);
        const size_t base_held = persistent_device_bytes_ + caller_held_bytes;
        size_t eff_budget = avail_free;
        if (max_device_bytes_ > 0) {
            if (base_held >= max_device_bytes_) {
                throw PSIEXCEPTION(
                    "cuESTQChunkedMOInts::compute_global_fitted_3c_ints: held buffers exceed GPU budget.");
            }
            eff_budget = std::min(avail_free, max_device_bytes_ - base_held);
        }
        local_d_Jinv.ensure(naux_full * naux_full, "cuESTQChunkedMOInts global J^{-1/2}");
        cuest_moints::compute_metric_power_gpu(full_metric_, -0.5, condition_, 0, eff_budget, free_bytes,
                                               local_d_Jinv.get(), /*print_mem_row=*/true);
        jinv_ptr = local_d_Jinv.get();
        extra_held += naux_full * naux_full * sizeof(double);
    }

    CHECK_CUDA(cudaMemsetAsync(d_out, 0, naux_full * M_total * sizeof(double), stream_handle));

    DeviceBuf<double> d_Jinv_gather;
    const double one = 1.0;

    Raw3cRequest req{};
    req.n_left = n_left;
    req.n_right = n_right;
    req.d_Cleft = d_Cleft;
    req.d_Cright = d_Cright;
    req.on_slab = [&](const RawSlabView& slab) {
        if (slab.n_active_q == 0 || slab.n_left_slab == 0) return;

        bool contiguous = true;
        const int q0 = slab.active_global_q[0];
        for (size_t a = 1; a < slab.n_active_q; ++a) {
            if (slab.active_global_q[a] != q0 + static_cast<int>(a)) {
                contiguous = false;
                break;
            }
        }

        const double* d_jinv_rows = nullptr;
        if (contiguous) {
            d_jinv_rows = jinv_ptr + static_cast<size_t>(q0) * naux_full;
        } else {
            d_Jinv_gather.ensure(slab.n_active_q * naux_full, "cuESTQChunkedMOInts non-contiguous J^{-1/2} slice");
            for (size_t a = 0; a < slab.n_active_q; ++a) {
                CHECK_CUDA(cudaMemcpyAsync(d_Jinv_gather.get() + a * naux_full,
                                           jinv_ptr + static_cast<size_t>(slab.active_global_q[a]) * naux_full,
                                           naux_full * sizeof(double), cudaMemcpyDeviceToDevice, stream_handle));
            }
            d_jinv_rows = d_Jinv_gather.get();
        }

        // Row-major B_out[P, left_start:left_end, r] += sum_a J_inv[P, Q_act[a]] * R_act[a, l_loc, r].
        // Col-major: B_out[M_sub, naux_full] (ldc=M_total) +=
        //            R_act[M_sub, n_act] (lda=M_sub) * (J_inv_rows[naux_full, n_act])^T (ldb=naux_full).
        const size_t M_sub = slab.n_left_slab * slab.n_right;
        CHECK_CUBLAS(cublasDgemm(cublas_handle, CUBLAS_OP_N, CUBLAS_OP_T, static_cast<int>(M_sub),
                                 static_cast<int>(naux_full), static_cast<int>(slab.n_active_q), &one, slab.d_raw,
                                 static_cast<int>(M_sub), d_jinv_rows, static_cast<int>(naux_full), &one,
                                 d_out + slab.left_start * slab.n_right, static_cast<int>(M_total)));
    };

    stream_raw_3c_ints(req, extra_held, stats);
    CHECK_CUDA(cudaStreamSynchronize(stream_handle));
}

}  // namespace psi

#endif  // USING_cuEST
