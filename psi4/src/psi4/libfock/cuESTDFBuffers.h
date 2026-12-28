// SPDX-License-Identifier: LGPL-3.0-only
#pragma once

#ifdef USING_cuEST
#include "cuESTCommon.h"

#include <chrono>
#include <memory>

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
