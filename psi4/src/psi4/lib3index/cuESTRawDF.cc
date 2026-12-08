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

#include "cuESTRawDF.h"

#ifdef USING_cuEST

#include <algorithm>
#include <chrono>
#include <cmath>
#include <sstream>
#include <vector>

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cusolverDn.h>

#include "psi4/lib3index/cuESTMOInts.h"
#include "psi4/lib3index/3index.h"
#include "psi4/libfock/cuESTCommon.h"
#include "psi4/libmints/basisset.h"
#include "psi4/libmints/matrix.h"
#include "psi4/liboptions/liboptions.h"
#include "psi4/libpsi4util/exception.h"

// The process-global handles live at global scope (cuest_runtime.cc).
extern cudaStream_t stream_handle;
extern cublasHandle_t cublas_handle;
extern cusolverDnHandle_t cusolver_handle;

namespace psi {

namespace {

using clock_type = std::chrono::steady_clock;
double seconds_since(clock_type::time_point t0) {
    return std::chrono::duration<double>(clock_type::now() - t0).count();
}

// Owning device buffer; frees on scope exit so an exception mid-compute leaks nothing.
class DeviceBuf {
    double* ptr_ = nullptr;

   public:
    DeviceBuf() = default;
    DeviceBuf(size_t count, const char* label) {
        if (count == 0) return;
        cudaError_t err = cudaMalloc(reinterpret_cast<void**>(&ptr_), count * sizeof(double));
        if (err != cudaSuccess) {
            ptr_ = nullptr;
            std::ostringstream msg;
            msg << "cuESTRawDF: cudaMalloc of " << count * sizeof(double) << " bytes for " << label
                << " failed: " << cudaGetErrorString(err);
            throw PSIEXCEPTION(msg.str());
        }
    }
    ~DeviceBuf() noexcept {
        if (ptr_) cudaFree(ptr_);
    }
    DeviceBuf(const DeviceBuf&) = delete;
    DeviceBuf& operator=(const DeviceBuf&) = delete;
    double* get() const { return ptr_; }
    double* release() {
        double* p = ptr_;
        ptr_ = nullptr;
        return p;
    }
};

// Registers a pageable host range for DMA for the lifetime of the object. Optional:
// when registration fails the copies still work, only slower.
class HostRegistration {
    void* ptr_ = nullptr;

   public:
    HostRegistration(void* ptr, size_t bytes) {
        if (bytes >= (64ULL << 20) && cudaHostRegister(ptr, bytes, cudaHostRegisterDefault) == cudaSuccess) {
            ptr_ = ptr;
        } else {
            cudaGetLastError();  // clear a failed registration
        }
    }
    ~HostRegistration() noexcept {
        if (ptr_) cudaHostUnregister(ptr_);
    }
    HostRegistration(const HostRegistration&) = delete;
    HostRegistration& operator=(const HostRegistration&) = delete;
};

}  // namespace

cuESTRawDF::cuESTRawDF(std::shared_ptr<BasisSet> primary, std::shared_ptr<BasisSet> auxiliary, Options& options,
                       size_t max_device_bytes, double pq_threshold)
    : primary_(primary),
      auxiliary_(auxiliary),
      nbf_(static_cast<size_t>(primary->nbf())),
      naux_(static_cast<size_t>(auxiliary->nbf())),
      max_device_bytes_(max_device_bytes) {
    auto t0 = clock_type::now();
    mo_ints_ = std::make_unique<cuESTMOInts>(primary_, auxiliary_, options, max_device_bytes, pq_threshold);
    t_plan_ = seconds_since(t0);

    t0 = clock_type::now();
    build_jhalf(options.get_double("DF_FITTING_CONDITION"));
    t_metric_ = seconds_since(t0);
}

cuESTRawDF::~cuESTRawDF() noexcept {
    if (d_Jhalf_) cudaFree(d_Jhalf_);
}

// J^{+1/2} from the eigendecomposition of the Coulomb metric, dropping eigenvalues
// below condition * lambda_max exactly as cuEST's fit drops them, so the unfit
// undoes the fit on the retained space.
void cuESTRawDF::build_jhalf(double condition) {
    const size_t naux = naux_;
    if (naux == 0) return;
    FittingMetric metric(auxiliary_, true);
    metric.form_fitting_metric();
    SharedMatrix J = metric.get_metric();

    const size_t bytes = naux * naux * sizeof(double);
    DeviceBuf d_U(naux * naux, "metric eigenvectors");
    DeviceBuf d_W(naux, "metric eigenvalues");
    CHECK_CUDA(cudaMemcpyAsync(d_U.get(), J->pointer()[0], bytes, cudaMemcpyHostToDevice, stream_handle));

    int lwork = 0;
    CHECK_CUSOLVER(cusolverDnDsyevd_bufferSize(cusolver_handle, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_UPPER,
                                               static_cast<int>(naux), d_U.get(), static_cast<int>(naux), d_W.get(),
                                               &lwork));
    DeviceBuf d_work(static_cast<size_t>(std::max(lwork, 1)), "syevd workspace");
    int* d_info = nullptr;
    CHECK_CUDA(cudaMalloc(reinterpret_cast<void**>(&d_info), sizeof(int)));
    CHECK_CUSOLVER(cusolverDnDsyevd(cusolver_handle, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_UPPER,
                                    static_cast<int>(naux), d_U.get(), static_cast<int>(naux), d_W.get(), d_work.get(),
                                    lwork, d_info));
    int h_info = 0;
    std::vector<double> h_W(naux);
    CHECK_CUDA(cudaMemcpyAsync(&h_info, d_info, sizeof(int), cudaMemcpyDeviceToHost, stream_handle));
    CHECK_CUDA(cudaMemcpyAsync(h_W.data(), d_W.get(), naux * sizeof(double), cudaMemcpyDeviceToHost, stream_handle));
    CHECK_CUDA(cudaStreamSynchronize(stream_handle));
    cudaFree(d_info);
    if (h_info != 0) {
        throw PSIEXCEPTION("cuESTRawDF: cusolverDnDsyevd failed with info = " + std::to_string(h_info));
    }

    const double thresh = condition * h_W[naux - 1];
    std::vector<double> h_S(naux, 0.0);
    n_dropped_eigs_ = 0;
    for (size_t k = 0; k < naux; ++k) {
        if (h_W[k] > thresh && h_W[k] > 0.0) {
            h_S[k] = std::sqrt(h_W[k]);
        } else {
            ++n_dropped_eigs_;
        }
    }
    CHECK_CUDA(cudaMemcpyAsync(d_W.get(), h_S.data(), naux * sizeof(double), cudaMemcpyHostToDevice, stream_handle));
    DeviceBuf d_US(naux * naux, "scaled eigenvectors");
    CHECK_CUBLAS(cublasDdgmm(cublas_handle, CUBLAS_SIDE_RIGHT, static_cast<int>(naux), static_cast<int>(naux),
                             d_U.get(), static_cast<int>(naux), d_W.get(), 1, d_US.get(), static_cast<int>(naux)));
    DeviceBuf d_J(naux * naux, "J^{+1/2}");
    const double one = 1.0, zero = 0.0;
    CHECK_CUBLAS(cublasDgemm(cublas_handle, CUBLAS_OP_N, CUBLAS_OP_T, static_cast<int>(naux), static_cast<int>(naux),
                             static_cast<int>(naux), &one, d_US.get(), static_cast<int>(naux), d_U.get(),
                             static_cast<int>(naux), &zero, d_J.get(), static_cast<int>(naux)));
    CHECK_CUDA(cudaStreamSynchronize(stream_handle));
    d_Jhalf_ = d_J.release();
}

void cuESTRawDF::compute(const double* Cleft_T, size_t nl, const double* Cright_T, size_t nr, double* out,
                         bool aux_fastest) {
    const size_t naux = naux_, nbf = nbf_;
    if (naux == 0 || nl == 0 || nr == 0) return;

    DeviceBuf d_Cl(nl * nbf, "left coefficients");
    DeviceBuf d_Cr(nr * nbf, "right coefficients");
    CHECK_CUDA(cudaMemcpyAsync(d_Cl.get(), Cleft_T, nl * nbf * sizeof(double), cudaMemcpyHostToDevice, stream_handle));
    CHECK_CUDA(cudaMemcpyAsync(d_Cr.get(), Cright_T, nr * nbf * sizeof(double), cudaMemcpyHostToDevice, stream_handle));

    // Tile over left orbitals so the fitted and unfitted tiles (2 * naux * n_l * nr
    // doubles) take at most a third of what is free, leaving the rest to cuEST's
    // own transform scratch.
    size_t free_b = 0, total_b = 0;
    cuest_common::device_memory(&free_b, &total_b);
    size_t avail = free_b > (2ULL << 30) ? free_b - (2ULL << 30) : free_b / 2;
    if (max_device_bytes_ > 0) avail = std::min(avail, max_device_bytes_);
    const size_t per_l = 2 * naux * nr * sizeof(double);
    size_t tile = std::max<size_t>(1, (avail / 3) / per_l);
    tile = std::min(tile, nl);

    DeviceBuf d_B(naux * tile * nr, "fitted tile");
    DeviceBuf d_R(naux * tile * nr, "unfitted tile");
    HostRegistration pin(out, naux * nl * nr * sizeof(double));

    const double one = 1.0, zero = 0.0;
    for (size_t l0 = 0; l0 < nl; l0 += tile) {
        const size_t n_l = std::min(tile, nl - l0);
        const size_t M = n_l * nr;

        auto t0 = clock_type::now();
        mo_ints_->compute_3c_ints({n_l}, {nr}, d_Cl.get() + l0 * nbf, d_Cr.get(), d_B.get());
        CHECK_CUDA(cudaStreamSynchronize(stream_handle));
        t_transform_ += seconds_since(t0);

        // cuEST writes B row-major [P][m], i.e. column-major B[m, P], with m = l * nr + r.
        t0 = clock_type::now();
        if (aux_fastest) {
            // Column-major R[Q, m] = J^{1/2}[Q, P] B[m, P]^T: Q fastest, then r, then l.
            CHECK_CUBLAS(cublasDgemm(cublas_handle, CUBLAS_OP_N, CUBLAS_OP_T, static_cast<int>(naux),
                                     static_cast<int>(M), static_cast<int>(naux), &one, d_Jhalf_,
                                     static_cast<int>(naux), d_B.get(), static_cast<int>(M), &zero, d_R.get(),
                                     static_cast<int>(naux)));
        } else {
            // Column-major R[m, Q] = B[m, P] J^{1/2}[P, Q], i.e. row-major R[Q][m].
            CHECK_CUBLAS(cublasDgemm(cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N, static_cast<int>(M),
                                     static_cast<int>(naux), static_cast<int>(naux), &one, d_B.get(),
                                     static_cast<int>(M), d_Jhalf_, static_cast<int>(naux), &zero, d_R.get(),
                                     static_cast<int>(M)));
        }
        CHECK_CUDA(cudaStreamSynchronize(stream_handle));
        t_unfit_ += seconds_since(t0);

        t0 = clock_type::now();
        if (aux_fastest) {
            // The tile is the contiguous slab out[l0:l0+n_l][:][:].
            CHECK_CUDA(cudaMemcpyAsync(out + l0 * nr * naux, d_R.get(), M * naux * sizeof(double),
                                       cudaMemcpyDeviceToHost, stream_handle));
        } else {
            // Each Q row of the tile lands at out[Q][l0:l0+n_l][:].
            CHECK_CUDA(cudaMemcpy2DAsync(out + l0 * nr, nl * nr * sizeof(double), d_R.get(), M * sizeof(double),
                                         M * sizeof(double), naux, cudaMemcpyDeviceToHost, stream_handle));
        }
        CHECK_CUDA(cudaStreamSynchronize(stream_handle));
        t_d2h_ += seconds_since(t0);
    }
}

}  // namespace psi

#endif  // USING_cuEST
