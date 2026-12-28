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
// The interface to cuEST was contributed by NVIDIA under the following terms:
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: LGPL-3.0-only

#ifndef CUEST_COMMON_H
#define CUEST_COMMON_H

#ifdef USING_cuEST

#include <cuest.h>
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cusolverDn.h>

#include "psi4/libmints/basisset.h"
#include "psi4/libmints/molecule.h"
#include "psi4/libpsi4util/exception.h"

#include <cstdlib>
#include <memory>
#include <functional>
#include <future>
#include <sstream>
#include <vector>

extern cuestHandle_t cuest_handle;

namespace psi {
class Options;
namespace cuest_common {

/// Page-locked buffers of one device, defined in cuest_runtime.cc
struct Staging;

struct DeviceContext {
    int device_id;
    int slot_index;
    cudaStream_t stream{};
    cublasHandle_t cublas{};
    cusolverDnHandle_t cusolver{};
    cuestHandle_t cuest{};
    std::shared_ptr<Staging> staging{};
};

void ensure_cuest_initialized();
int ensure_cuest_multigpu_initialized(int requested_gpus);
int num_devices();
int slots_on_device(int active);
const DeviceContext& device_context(int slot);
/// Start a task for each device on threads of its own. Any other thread that asks for a device waits for them.
void run_ahead(int count, std::function<void(int slot)> task);
int active_device_count(const Options& options);
void configure_math_mode(bool mixed_precision);

/// Copy between ordinary host memory and a device, in the order of the context's stream. Large arrays go through
/// page-locked buffers with all threads, which is several times faster than the driver's copy of pageable memory.
/// upload returns once the host array may change. download returns once the host array is complete.
void upload(const DeviceContext& ctx, double* device, const double* host, size_t elements);
void download(const DeviceContext& ctx, double* host, const double* device, size_t elements);

inline void check_cuda(cudaError_t status, const char* func) {
    if (status != cudaSuccess) {
        std::ostringstream msg;
        msg << "CUDA error in " << func << ":" << cudaGetErrorString(status) << " (status code " << static_cast<int>(status) << ")";
        throw PsiException(msg.str(), __FILE__, __LINE__);
    }
}

inline void check_cublas(cublasStatus_t status, const char* func) {
    if (status != CUBLAS_STATUS_SUCCESS) {
        std::ostringstream msg;
        msg << "cuBLAS error in " << func << ":" << cublasGetStatusString(status) << " (status code " << static_cast<int>(status) << ")";
        throw PsiException(msg.str(), __FILE__, __LINE__);
    }
}

inline void check_cuest(cuestStatus_t status, const char* func) {
    if (status != CUEST_STATUS_SUCCESS) {
        std::ostringstream msg;
        msg << "cuEST error in " << func << " (status code " << static_cast<int>(status) << ")";
        throw PsiException(msg.str(), __FILE__, __LINE__);
    }
}

inline void check_cusolver(cusolverStatus_t status, const char* func) {
    if (status != CUSOLVER_STATUS_SUCCESS) {
        std::ostringstream msg;
        msg << "cuSOLVER error in " << func << " (status code " << static_cast<int>(status) << ")";
        throw PsiException(msg.str(), __FILE__, __LINE__);
    }
}

#define CHECK_CUDA(call) ::psi::cuest_common::check_cuda((call), #call)
#define CHECK_CUBLAS(call) ::psi::cuest_common::check_cublas((call), #call)
#define CHECK_CUEST(call) ::psi::cuest_common::check_cuest((call), #call)
#define CHECK_CUSOLVER(call) ::psi::cuest_common::check_cusolver((call), #call)

class ScopedCudaDevice {
    int restore_ = -1;
   public:
    explicit ScopedCudaDevice(int device) {
        if (device < 0) return;
        int current;
        CHECK_CUDA(cudaGetDevice(&current));
        if (current != device) {
            CHECK_CUDA(cudaSetDevice(device));
            restore_ = current;
        }
    }
    // Cleanup must never throw while unwinding an earlier CUDA failure.
    ScopedCudaDevice(int device, std::nothrow_t) noexcept {
        int current;
        if (device >= 0 && cudaGetDevice(&current) == cudaSuccess && current != device &&
            cudaSetDevice(device) == cudaSuccess)
            restore_ = current;
    }
    ~ScopedCudaDevice() { if (restore_ >= 0) cudaSetDevice(restore_); }
    ScopedCudaDevice(const ScopedCudaDevice&) = delete;
    ScopedCudaDevice& operator=(const ScopedCudaDevice&) = delete;
};

// Diagnostics for a completed dispatch on the calling thread. Single-device
// paths do not enter the dispatcher or update the counter.
inline thread_local int last_parallel_slots = 0;

// Every future joins on destruction, including when another worker throws.
// The calling thread runs host_work while the devices are busy.
template <typename Work, typename HostWork>
void parallel_slots(int count, Work work, HostWork host_work) {
    if (count == 1) {
        ScopedCudaDevice device(device_context(0).device_id);
        work(0);
        host_work();
        return;
    }
    std::vector<std::future<void>> workers;
    for (int slot = 0; slot < count; ++slot) {
        workers.emplace_back(std::async(std::launch::async, [&, slot] {
            ScopedCudaDevice device(device_context(slot).device_id);
            work(slot);
        }));
    }
    host_work();
    for (auto& worker : workers) worker.get();
    last_parallel_slots = count;
}
template <typename Work>
void parallel_slots(int count, Work work) {
    parallel_slots(count, work, [] {});
}

inline bool device_memory(size_t* free_bytes, size_t* total_bytes, int device_id = -1) {
    ScopedCudaDevice device(device_id);
    return cudaMemGetInfo(free_bytes, total_bytes) == cudaSuccess;
}

inline bool releaseWorkspaceNoexcept(cuestWorkspace_t* workspace) noexcept {
    if (!workspace) return true;
    bool ok = true;
    if (workspace->deviceBuffer) {
        ok = (cudaFree(reinterpret_cast<void*>(workspace->deviceBuffer)) == cudaSuccess);
    }
    if (workspace->hostBuffer) {
        std::free(reinterpret_cast<void*>(workspace->hostBuffer));
    }
    std::free(workspace);
    return ok;
}

struct WorkspaceDeleter {
    int device_id = -1;
    void operator()(cuestWorkspace_t* workspace) const noexcept {
        ScopedCudaDevice device(device_id, std::nothrow);
        releaseWorkspaceNoexcept(workspace);
    }
};

using WorkspacePtr = std::unique_ptr<cuestWorkspace_t, WorkspaceDeleter>;

inline WorkspacePtr allocateWorkspaceSafe(const cuestWorkspaceDescriptor_t& desc,
                                          size_t max_device_bytes = 0,
                                          const char* label = "cuEST workspace", int device_id = -1) {
    ScopedCudaDevice device(device_id);
    if (max_device_bytes > 0 && desc.deviceBufferSizeInBytes > max_device_bytes) {
        std::ostringstream msg;
        msg << label << " requires " << desc.deviceBufferSizeInBytes
            << " device bytes, exceeding configured cap of " << max_device_bytes << " bytes.";
        throw PsiException(msg.str(), __FILE__, __LINE__);
    }

    WorkspacePtr workspace(static_cast<cuestWorkspace_t*>(std::calloc(1, sizeof(cuestWorkspace_t))),
                           WorkspaceDeleter{device_id});
    if (!workspace) {
        throw PsiException(std::string(label) + ": failed to allocate cuestWorkspace_t struct.", __FILE__, __LINE__);
    }
    workspace->hostBufferSizeInBytes = desc.hostBufferSizeInBytes;
    workspace->deviceBufferSizeInBytes = desc.deviceBufferSizeInBytes;

    if (desc.hostBufferSizeInBytes > 0) {
        void* hostPtr = std::malloc(desc.hostBufferSizeInBytes);
        if (!hostPtr) {
            std::ostringstream msg;
            msg << label << ": failed to allocate " << desc.hostBufferSizeInBytes << " host bytes.";
            throw PsiException(msg.str(), __FILE__, __LINE__);
        }
        workspace->hostBuffer = reinterpret_cast<uintptr_t>(hostPtr);
    }

    if (desc.deviceBufferSizeInBytes > 0) {
        void* devicePtr = nullptr;
        cudaError_t err = cudaMalloc(&devicePtr, desc.deviceBufferSizeInBytes);
        if (err != cudaSuccess) {
            // CUDA would report this error again to a later calculation.
            cudaGetLastError();
            size_t free_bytes = 0, total_bytes = 0;
            std::ostringstream msg;
            msg << label << ": failed to allocate " << desc.deviceBufferSizeInBytes
                << " device bytes: " << cudaGetErrorString(err);
            if (device_memory(&free_bytes, &total_bytes)) {
                msg << " (free=" << free_bytes << " B, total=" << total_bytes << " B)";
            }
            throw PsiException(msg.str(), __FILE__, __LINE__);
        }
        workspace->deviceBuffer = reinterpret_cast<uintptr_t>(devicePtr);
    }

    return workspace;
}

inline cuestWorkspace_t* allocateWorkspace(const cuestWorkspaceDescriptor_t* desc, int device_id = -1) {
    if (!desc) throw PSIEXCEPTION("Missing cuEST workspace descriptor");
    return allocateWorkspaceSafe(*desc, 0, "cuEST workspace", device_id).release();
}

inline void freeWorkspace(cuestWorkspace_t* workspace, int device_id = -1) {
    ScopedCudaDevice device(device_id, std::nothrow);
    releaseWorkspaceNoexcept(workspace);
}

}  // namespace cuest_common
}  // namespace psi

#endif  // USING_cuEST
#endif  // CUEST_COMMON_H
