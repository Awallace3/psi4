// SPDX-License-Identifier: LGPL-3.0-only
#pragma once

#ifdef USING_cuEST
#include "cuESTCommon.h"

#include <chrono>
#include <cstdint>
#include <memory>
#include <vector>

namespace psi::cuest_split {

inline double seconds_since(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

/// Device allocation kept across SCF iterations. It grows when the number of
/// occupied columns exceeds that of the initial guess.
struct DeviceBuffer {
    cuest_common::WorkspacePtr storage;
    double* data() const { return reinterpret_cast<double*>(storage->deviceBuffer); }
    double* reserve(size_t elements, int device) {
        const size_t bytes = elements * sizeof(double);
        if (!storage || storage->deviceBufferSizeInBytes < bytes) {
            storage.reset();
            storage = cuest_common::allocateWorkspaceSafe({0, bytes}, 0, "cuEST DF buffer", device);
        }
        return data();
    }
};

/// Eigenvalues `eps` and eigenvectors of the symmetric n x n device matrix `a`, which the eigenvectors replace.
/// Returns the solver status. The workspace of cusolverDnDsyevd overflows its int at n = 23,170; this interface is
/// 64-bit.
inline int eigensolve(const cuest_common::DeviceContext& ctx, int64_t n, double* a, double* eps, int* d_info,
                      DeviceBuffer& work) {
    struct Destroy {
        void operator()(cusolverDnParams* p) const noexcept { cusolverDnDestroyParams(p); }
    };
    cusolverDnParams_t handle = nullptr;
    CHECK_CUSOLVER(cusolverDnCreateParams(&handle));
    const std::unique_ptr<cusolverDnParams, Destroy> params(handle);

    size_t device_bytes = 0, host_bytes = 0;
    CHECK_CUSOLVER(cusolverDnXsyevd_bufferSize(ctx.cusolver, params.get(), CUSOLVER_EIG_MODE_VECTOR,
                                               CUBLAS_FILL_MODE_LOWER, n, CUDA_R_64F, a, n, CUDA_R_64F, eps,
                                               CUDA_R_64F, &device_bytes, &host_bytes));
    std::vector<char> host_work(host_bytes);
    double* device_work = work.reserve((device_bytes + sizeof(double) - 1) / sizeof(double), ctx.device_id);
    CHECK_CUSOLVER(cusolverDnXsyevd(ctx.cusolver, params.get(), CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, n,
                                    CUDA_R_64F, a, n, CUDA_R_64F, eps, CUDA_R_64F, device_work, device_bytes,
                                    host_work.data(), host_bytes, d_info));
    int info = 0;
    CHECK_CUDA(cudaMemcpyAsync(&info, d_info, sizeof(int), cudaMemcpyDeviceToHost, ctx.stream));
    CHECK_CUDA(cudaStreamSynchronize(ctx.stream));
    return info;
}

/// Page-locked host allocation that every device can copy to or from.
struct PinnedBuffer {
    struct Free {
        void operator()(double* p) const noexcept { cudaFreeHost(p); }
    };
    std::unique_ptr<double, Free> ptr;
    size_t capacity = 0;
    double* reserve(size_t elements) {
        if (elements > capacity) {
            double* p = nullptr;
            CHECK_CUDA(cudaHostAlloc(&p, elements * sizeof(double), cudaHostAllocPortable));
            ptr.reset(p);
            capacity = elements;
        }
        return ptr.get();
    }
};

}  // namespace psi::cuest_split
#endif
