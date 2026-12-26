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
#include <sstream>
#include <vector>

extern cuestHandle_t cuest_handle;

namespace psi {
namespace cuest_common {

void ensure_cuest_initialized();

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

inline const char* status_name(cuestStatus_t status) noexcept {
    switch (static_cast<int>(status)) {
        case CUEST_STATUS_SUCCESS: return "CUEST_STATUS_SUCCESS";
        case CUEST_STATUS_EXCEPTION: return "CUEST_STATUS_EXCEPTION";
        case CUEST_STATUS_NULL_POINTER: return "CUEST_STATUS_NULL_POINTER";
        case CUEST_STATUS_INVALID_ARGUMENT: return "CUEST_STATUS_INVALID_ARGUMENT";
        case CUEST_STATUS_INVALID_SIZE: return "CUEST_STATUS_INVALID_SIZE";
        case CUEST_STATUS_INVALID_TYPE: return "CUEST_STATUS_INVALID_TYPE";
        case CUEST_STATUS_INVALID_PARAMETER: return "CUEST_STATUS_INVALID_PARAMETER";
        case CUEST_STATUS_INVALID_ATTRIBUTE: return "CUEST_STATUS_INVALID_ATTRIBUTE";
        case CUEST_STATUS_INVALID_HANDLE: return "CUEST_STATUS_INVALID_HANDLE";
        case CUEST_STATUS_UNKNOWN_ERROR: return "CUEST_STATUS_UNKNOWN_ERROR";
        case CUEST_STATUS_UNSUPPORTED_ARGUMENT: return "CUEST_STATUS_UNSUPPORTED_ARGUMENT";
        case CUEST_STATUS_UNSUPPORTED_ARCHITECTURE: return "CUEST_STATUS_UNSUPPORTED_ARCHITECTURE";
        case CUEST_STATUS_INVALID_PLAN: return "CUEST_STATUS_INVALID_PLAN";
        case 13: return "CUEST_STATUS_HOME_NOT_FOUND";
        case 14: return "CUEST_STATUS_UNRECOVERABLE_ERROR";
        case 15: return "CUEST_STATUS_UNRECOVERABLE_ON_ENTRY";
        case 16: return "CUEST_STATUS_EXCEEDS_MAX_L";
        default: return "CUEST_STATUS_UNKNOWN";
    }
}

inline void check_cuest(cuestStatus_t status, const char* func) {
    if (status != CUEST_STATUS_SUCCESS) {
        std::ostringstream msg;
        msg << "cuEST error in " << func << ": " << status_name(status)
            << " (status code " << static_cast<int>(status) << ")";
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

inline bool device_memory(size_t* free_bytes, size_t* total_bytes) {
    return cudaMemGetInfo(free_bytes, total_bytes) == cudaSuccess;
}

inline void configure_math_mode(bool mixed_precision) {
    ensure_cuest_initialized();
    CHECK_CUEST(cuestSetMathMode(
        cuest_handle,
        mixed_precision ? CUEST_DEFAULT_MATH_MODE : CUEST_NATIVE_FP64_MATH_MODE));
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
    void operator()(cuestWorkspace_t* workspace) const noexcept {
        releaseWorkspaceNoexcept(workspace);
    }
};

using WorkspacePtr = std::unique_ptr<cuestWorkspace_t, WorkspaceDeleter>;

inline WorkspacePtr allocateWorkspaceSafe(const cuestWorkspaceDescriptor_t& desc,
                                          size_t max_device_bytes = 0,
                                          const char* label = "cuEST workspace") {
    if (max_device_bytes > 0 && desc.deviceBufferSizeInBytes > max_device_bytes) {
        std::ostringstream msg;
        msg << label << " requires " << desc.deviceBufferSizeInBytes
            << " device bytes, exceeding configured cap of " << max_device_bytes << " bytes.";
        throw PsiException(msg.str(), __FILE__, __LINE__);
    }

    WorkspacePtr workspace(static_cast<cuestWorkspace_t*>(std::calloc(1, sizeof(cuestWorkspace_t))));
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

inline cuestWorkspace_t* allocateWorkspace(const cuestWorkspaceDescriptor_t* workspaceDescriptor)
{
    /* Check that a valid workspace descriptor has been provided. */
    if (workspaceDescriptor == NULL) {
        fprintf(stderr, "Invalid argument: workspaceDescriptor must not be NULL\n");
        exit(EXIT_FAILURE);
    }

    /* Allocate the workspace structure. */
    cuestWorkspace_t* workspace = (cuestWorkspace_t*) malloc(sizeof(cuestWorkspace_t));
    if (!workspace) {
        fprintf(stderr, "Failed to allocate cuestWorkspace_t struct\n");
        exit(EXIT_FAILURE);
    }

    /* Set the length of the host and device buffers. */
    workspace->hostBufferSizeInBytes   = workspaceDescriptor->hostBufferSizeInBytes;
    workspace->deviceBufferSizeInBytes = workspaceDescriptor->deviceBufferSizeInBytes;
    workspace->hostBuffer              = (uintptr_t) NULL;
    workspace->deviceBuffer            = (uintptr_t) NULL;

    /* Allocate the host buffer if the size is non-zero. */
    if (workspace->hostBufferSizeInBytes) {
        void* hostPtr = (void*) malloc(workspace->hostBufferSizeInBytes);
        if (!hostPtr) {
            fprintf(stderr, "Failed to allocate host buffer\n");
            free(workspace);
            exit(EXIT_FAILURE);
        }
        workspace->hostBuffer = (uintptr_t) hostPtr;
    }

    /* Allocate the device buffer if the size is non-zero. */
    if (workspace->deviceBufferSizeInBytes) {
        void* devicePtr = NULL;
        cudaError_t err = cudaMalloc(&devicePtr, workspace->deviceBufferSizeInBytes);
        if (err != cudaSuccess) {
            fprintf(stderr, "Failed to allocate device buffer: %s\n", cudaGetErrorString(err));
            if (workspace->hostBuffer) free((void*) workspace->hostBuffer);
            free(workspace);
            exit(EXIT_FAILURE);
        }
        workspace->deviceBuffer = (uintptr_t) devicePtr;
    }

    /* Return the fully allocated workspace. */
    return workspace;
}

inline void freeWorkspace(cuestWorkspace_t* workspace)
{
    if (!workspace) return;

    /* Free the host buffer if it is not NULL. */
    if (workspace->hostBuffer) {
        free((void*) workspace->hostBuffer);
    }

    /* Free the device buffer if it is not NULL. */
    if (workspace->deviceBuffer) {
        cudaError_t err = cudaFree((void*) workspace->deviceBuffer);
        if (err != cudaSuccess) {
            fprintf(stderr, "cudaFree failed: %s\n", cudaGetErrorString(err));
            free(workspace);
            exit(EXIT_FAILURE);
        }
    }

    /* Free the workspace structure. */
    free(workspace);
}

}  // namespace cuest_common
}  // namespace psi

#endif  // USING_cuEST
#endif  // CUEST_COMMON_H
