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
// The interface to cuEST was contributed by NVIDIA under the following terms:
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: LGPL-3.0-only

/*! \file cuest_runtime.cc
 *  \brief GPU discovery, health checking, and cuEST/CUDA handle lifetime.
 *
 *  Split out of core.cc, which is the pybind11 module definition and has no
 *  business carrying several hundred lines of CUDA diagnostics.  CMake only
 *  compiles this file when cuEST is enabled, but it is additionally guarded so
 *  that it degrades to an empty translation unit rather than a wall of errors
 *  if it is ever compiled without.
 *
 *  Initialization is *lazy*: nothing here runs at import time, so a build with
 *  cuEST enabled still imports and runs normally on a machine with no GPU (or
 *  with an unusable one).  The GPU is not touched until the first computation
 *  that actually asks for cuEST calls ensure_cuest_initialized(), and a failure
 *  at that point is a normal, catchable PsiException.
 */

#ifdef USING_cuEST

#include <algorithm>
#include <mutex>
#include <deque>
#include <functional>
#include <future>
#include <charconv>
#include <cstring>
#include "psi4/liboptions/liboptions.h"
#include <sstream>
#include <string>

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cusolverDn.h>
#include <cuest.h>

#include "psi4/psi4-dec.h"
#include "psi4/libfock/cuESTCommon.h"
#include "psi4/libpsi4util/PsiOutStream.h"
#include "psi4/libpsi4util/exception.h"
#include "psi4/libpsi4util/process.h"

#include "cuest_runtime.h"

using namespace psi;

// Process-global handles. Deliberately at global scope, not in a namespace:
// they are declared `extern` at global scope by every consumer -- libfock
// (cuESTCommon.h, cuESTJK.cc, cubature.cc, v.cc), libmints (basisset.cc,
// mintshelper.cc), libciomr (dsyev_ascending.cc), libscf_solver (hf.cc),
// libpsipcm (cuestpcm.cc), and scfgrad (jk_grad.cc).
//
// A zero handle means "not initialized", and consumers rely on that: the
// cuSOLVER diagonalization in dsyev_ascending.cc falls back to CPU LAPACK on
// cusolver_handle == 0 rather than failing, which is what keeps non-cuEST work
// running in a cuEST-enabled build on a machine with no GPU.
cusolverDnHandle_t cusolver_handle = 0;
cublasHandle_t cublas_handle = 0;
cuestHandle_t cuest_handle = 0;
cudaStream_t stream_handle = 0;

namespace psi::cuest_common {
struct Staging {
    static constexpr size_t BLOCK = size_t(1) << 20;  // doubles, 8 MiB
    static constexpr int COUNT = 4;
    std::mutex mutex;
    double* host = nullptr;
    // Each event marks the last copy that used the buffer of the same index.
    cudaEvent_t events[COUNT]{};

    void allocate() {
        if (host) return;
        for (auto& event : events)
            if (!event) CHECK_CUDA(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
        CHECK_CUDA(cudaHostAlloc(&host, COUNT * BLOCK * sizeof(double), cudaHostAllocDefault));
    }
    ~Staging() {
        for (auto event : events)
            if (event) {
                cudaEventSynchronize(event);
                cudaEventDestroy(event);
            }
        if (host) cudaFreeHost(host);
    }
};
}  // namespace psi::cuest_common

namespace {

std::mutex g_cuest_runtime_mutex;
std::mutex ahead_mutex;
std::vector<std::shared_future<void>> ahead;
thread_local bool is_ahead = false;

void wait_ahead() {
    if (is_ahead) return;
    std::lock_guard<std::mutex> lock(ahead_mutex);
    // A failed task only means that its result has to be made again.
    for (const auto& task : ahead) task.wait();
    ahead.clear();
}

/// Host copy with all threads
void parallel_copy(const double* from, size_t elements, double* to) {
    constexpr size_t PIECE = 16384;
#pragma omp parallel for schedule(static) num_threads(Process::environment.get_n_threads())
    for (size_t first = 0; first < elements; first += PIECE)
        std::copy_n(from + first, std::min(PIECE, elements - first), to + first);
}

// Tear down whatever is up, in reverse order of creation, swallowing errors.
// Used both for the ordinary shutdown path and to unwind a partially completed
// initialization.
using cuest_common::DeviceContext;
std::deque<DeviceContext> contexts;
std::vector<int> devices;
bool simulated = false;

void release_context(DeviceContext& ctx) {
    ctx.staging.reset();
    if (ctx.cuest) cuestDestroy(ctx.cuest);
    if (ctx.cusolver) cusolverDnDestroy(ctx.cusolver);
    if (ctx.cublas) cublasDestroy(ctx.cublas);
    if (ctx.stream) cudaStreamDestroy(ctx.stream);
}

// Some CUDA status codes mean "this GPU or this node is broken/misprovisioned",
// not "Psi4 or cuEST did something wrong". Reported as a bare "Fatal Error"
// they send users hunting through inputs, keywords, and build flags for a
// defect that does not exist -- an uncorrectable ECC fault, for instance, is
// latched by the driver and fails every subsequent context/stream/allocation on
// that device until it is physically reset, so it can even be inherited from an
// unrelated job that ran earlier on the same card. For those codes, name the
// culprit and give the exact command that confirms it.
//
// Returns an empty string for codes that are not known environmental faults.
std::string cuda_unhealthy_environment_hint(cudaError_t err) {
    switch (err) {
        case cudaErrorECCUncorrectable:
            return
                "  The GPU reported an uncorrectable ECC (double-bit) memory error -- a hardware fault in\n"
                "  the device's own memory. The driver latches this state and then fails every context,\n"
                "  stream, and allocation on that GPU until it is physically reset, so the fault may well\n"
                "  have been triggered by an earlier, unrelated job on the same card.\n"
                "\n"
                "  Confirm with:\n"
                "      nvidia-smi -q -d ECC,ROW_REMAPPER\n"
                "      dmesg | grep -i xid          # look for Xid 48, 63, 92, 94, 95, 171\n"
                "  A non-zero 'DRAM Uncorrectable' count, or 'Remapped Rows ... Pending: Yes', confirms it.\n"
                "\n"
                "  Recovery needs 'nvidia-smi -r' (root, with the GPU idle) or a node reboot. Under a batch\n"
                "  scheduler the faulty device often keeps being handed out: ask an administrator to reset\n"
                "  or drain the node, and resubmit onto different hardware.";
        case cudaErrorDevicesUnavailable:
            return
                "  Every visible GPU is busy or is refusing new contexts. Common causes: the device is in\n"
                "  'Exclusive_Process' compute mode and already held by another process, MIG is enabled but\n"
                "  no instance was assigned, or the scheduler granted a GPU that another job still occupies.\n"
                "\n"
                "  Confirm with:\n"
                "      nvidia-smi --query-gpu=index,compute_mode,mig.mode.current --format=csv\n"
                "      nvidia-smi --query-compute-apps=pid,gpu_uuid,used_memory --format=csv\n"
                "  Also check that CUDA_VISIBLE_DEVICES matches what the scheduler actually granted.";
        case cudaErrorSystemNotReady:
            return
                "  The CUDA system stack has not finished initializing. Typically the NVIDIA fabric manager\n"
                "  is not running, or has not converged, on an NVLink/NVSwitch system.\n"
                "\n"
                "  Confirm with:\n"
                "      systemctl status nvidia-fabricmanager\n"
                "      nvidia-smi -q | grep -i -A2 Fabric\n"
                "  This is a node provisioning problem for an administrator to resolve.";
        case cudaErrorInsufficientDriver:
        case cudaErrorSystemDriverMismatch:
            return
                "  The installed NVIDIA kernel driver is older than, or mismatched with, the CUDA runtime\n"
                "  that Psi4/cuEST was built against. This usually means the compute node's driver differs\n"
                "  from the build node's, or a driver upgrade landed without a reboot.\n"
                "\n"
                "  Confirm with:\n"
                "      nvidia-smi --query-gpu=driver_version --format=csv\n"
                "      cat /proc/driver/nvidia/version\n"
                "  Rebuild against the deployed CUDA version, or ask an administrator to align the driver.";
        case cudaErrorNoDevice:
            return
                "  The driver reports no CUDA-capable device at all. Either no GPU was allocated to this\n"
                "  job, CUDA_VISIBLE_DEVICES is empty or names a nonexistent index, or the NVIDIA kernel\n"
                "  module is not loaded on this node.\n"
                "\n"
                "  Confirm with:\n"
                "      echo \"$CUDA_VISIBLE_DEVICES\"; nvidia-smi -L; lsmod | grep nvidia\n"
                "  Under a batch scheduler, verify the job actually requested a GPU (e.g. Slurm --gres=gpu:1).";
        default:
            return std::string();
    }
}

// Compose the text for a failed CUDA call during cuEST startup. `what` is the
// ordinary human-readable description; when the status code is a known
// environmental fault, the health diagnosis is appended. Deliberately returns
// the string rather than throwing, so that PSIEXCEPTION still records the
// caller's __FILE__/__LINE__ instead of a single spot inside this helper.
std::string cuda_failure_message(const std::string& what, cudaError_t err, const std::string& device_desc = "") {
    std::ostringstream msg;
    msg << what << ": " << cudaGetErrorString(err);

    const std::string hint = cuda_unhealthy_environment_hint(err);
    if (hint.empty()) return msg.str();

    msg << "\n\n"
        << "  This is an unhealthy GPU or node, not a defect in Psi4 or cuEST. No change to the input\n"
        << "  file, keywords, basis set, or Psi4 build will clear it.\n"
        << "\n"
        << "  CUDA status:  " << cudaGetErrorName(err) << " (" << static_cast<int>(err) << ")\n";
    if (!device_desc.empty()) {
        msg << "  Device:       " << device_desc << "\n";
    }
    msg << "\n" << hint << "\n";
    return msg.str();
}

// Identify the device well enough that a user can quote it in a ticket: the
// logical index alone is ambiguous under CUDA_VISIBLE_DEVICES remapping, so
// include the model name and the PCI bus ID that nvidia-smi and the kernel log
// also report.
std::string describe_cuda_device(int device_id, const cudaDeviceProp& props) {
    std::ostringstream desc;
    desc << "index " << device_id << " (" << props.name;
    char bus_id[64] = {0};
    if (cudaDeviceGetPCIBusId(bus_id, static_cast<int>(sizeof(bus_id)), device_id) == cudaSuccess && bus_id[0] != '\0') {
        desc << ", PCI " << bus_id;
    }
    desc << ")";
    return desc.str();
}

void discover_devices() {
    int visible, current;
    const auto status = cudaGetDeviceCount(&visible);
    if (status != cudaSuccess)
        throw PSIEXCEPTION(cuda_failure_message("cuEST requested, but CUDA device discovery failed", status));
    if (!visible) throw PSIEXCEPTION("cuEST requested, but no CUDA-capable GPU was found.");
    CHECK_CUDA(cudaGetDevice(&current));
    std::vector<int> eligible;
    if (const char* value = std::getenv("PSI4_CUEST_SIMULATE_GPUS")) {
        int count = 0;
        const char* end = value + std::strlen(value);
        auto parsed = std::from_chars(value, end, count);
        if (parsed.ec != std::errc{} || parsed.ptr != end || count < 2)
            throw PSIEXCEPTION("PSI4_CUEST_SIMULATE_GPUS must be an integer >= 2");
        cudaDeviceProp props;
        CHECK_CUDA(cudaGetDeviceProperties(&props, 0));
        if (props.major >= 8) eligible.assign(count, 0);
        simulated = !eligible.empty();
    } else {
        for (int i = 0; i < visible; ++i) {
            int id = (current + i) % visible;
            cudaDeviceProp props;
            CHECK_CUDA(cudaGetDeviceProperties(&props, id));
            if (props.major >= 8) eligible.push_back(id);
        }
    }
    if (eligible.empty()) throw PSIEXCEPTION("cuEST requires an NVIDIA GPU with compute capability 8.0 or higher.");
    devices.swap(eligible);
}

void initialize_context(DeviceContext& ctx) {
    cudaDeviceProp props;
    CHECK_CUDA(cudaGetDeviceProperties(&props, ctx.device_id));
    const auto desc = describe_cuda_device(ctx.device_id, props);
    const auto status = cudaStreamCreate(&ctx.stream);
    if (status != cudaSuccess) throw PSIEXCEPTION(cuda_failure_message("cudaStreamCreate failed", status, desc));
    CHECK_CUBLAS(cublasCreate(&ctx.cublas));
    CHECK_CUSOLVER(cusolverDnCreate(&ctx.cusolver));
    CHECK_CUBLAS(cublasSetStream(ctx.cublas, ctx.stream));
    CHECK_CUSOLVER(cusolverDnSetStream(ctx.cusolver, ctx.stream));
    cuestHandleParameters_t params{};
    CHECK_CUEST(cuestParametersCreate(CUEST_HANDLE_PARAMETERS, &params));
    try {
        CHECK_CUEST(cuestParametersConfigure(CUEST_HANDLE_PARAMETERS, params, CUEST_HANDLE_PARAMETERS_CUDASTREAM,
                                             &ctx.stream, sizeof(ctx.stream)));
        CHECK_CUEST(cuestParametersConfigure(CUEST_HANDLE_PARAMETERS, params, CUEST_HANDLE_PARAMETERS_CUBLAS,
                                             &ctx.cublas, sizeof(ctx.cublas)));
        CHECK_CUEST(cuestParametersConfigure(CUEST_HANDLE_PARAMETERS, params, CUEST_HANDLE_PARAMETERS_CUSOLVER,
                                             &ctx.cusolver, sizeof(ctx.cusolver)));
        CHECK_CUEST(cuestCreate(params, &ctx.cuest));
    } catch (...) {
        cuestParametersDestroy(CUEST_HANDLE_PARAMETERS, params);
        throw;
    }
    CHECK_CUEST(cuestParametersDestroy(CUEST_HANDLE_PARAMETERS, params));
    outfile->Printf("  cuEST slot %d: GPU %s, CC %d.%d%s\n", ctx.slot_index, desc.c_str(),
                    props.major, props.minor, simulated ? " (simulated slots)" : "");
}
}  // namespace

namespace psi::cuest_common {
int ensure_cuest_multigpu_initialized(int requested) {
    wait_ahead();
    if (requested < 0) throw PSIEXCEPTION("CUEST_NUM_GPUS must be nonnegative");
    std::lock_guard<std::mutex> lock(g_cuest_runtime_mutex);
    if (devices.empty()) discover_devices();
    int count = devices.size();
    if (requested) count = std::min(count, requested);
    while (static_cast<int>(contexts.size()) < count) {
        int slot = contexts.size();
        ScopedCudaDevice device(devices[slot]);
        contexts.push_back({devices[slot], slot});
        auto& ctx = contexts.back();
        ctx.staging = std::make_shared<Staging>();
        try {
            initialize_context(ctx);
        } catch (...) {
            release_context(ctx);
            contexts.pop_back();
            throw;
        }
        if (!slot) {
            cuest_handle = ctx.cuest;
            stream_handle = ctx.stream;
            cublas_handle = ctx.cublas;
            cusolver_handle = ctx.cusolver;
        }
    }
    // Legacy callers use slot zero's handles with implicit current-device allocations.
    int current;
    CHECK_CUDA(cudaGetDevice(&current));
    if (current != devices.front()) CHECK_CUDA(cudaSetDevice(devices.front()));
    return count;
}

void ensure_cuest_initialized() {
    // Multi-device backends explicitly request their pool with active_device_count.
    ensure_cuest_multigpu_initialized(1);
}

int active_device_count(const Options& options) {
    return ensure_cuest_multigpu_initialized(options.get_int("CUEST_NUM_GPUS"));
}

void upload(const DeviceContext& ctx, double* device, const double* host, size_t elements) {
    ScopedCudaDevice guard(ctx.device_id);
    if (elements < Staging::BLOCK / 4) {
        CHECK_CUDA(cudaMemcpyAsync(device, host, elements * sizeof(double), cudaMemcpyHostToDevice, ctx.stream));
        CHECK_CUDA(cudaStreamSynchronize(ctx.stream));
        return;
    }
    auto& staging = *ctx.staging;
    std::lock_guard<std::mutex> lock(staging.mutex);
    staging.allocate();
    for (size_t first = 0, i = 0; first < elements; first += Staging::BLOCK, i = (i + 1) % Staging::COUNT) {
        const size_t size = std::min(Staging::BLOCK, elements - first);
        double* buffer = staging.host + i * Staging::BLOCK;
        CHECK_CUDA(cudaEventSynchronize(staging.events[i]));
        parallel_copy(host + first, size, buffer);
        CHECK_CUDA(cudaMemcpyAsync(device + first, buffer, size * sizeof(double), cudaMemcpyHostToDevice, ctx.stream));
        CHECK_CUDA(cudaEventRecord(staging.events[i], ctx.stream));
    }
}

void download(const DeviceContext& ctx, double* host, const double* device, size_t elements) {
    ScopedCudaDevice guard(ctx.device_id);
    if (elements < Staging::BLOCK / 4) {
        CHECK_CUDA(cudaMemcpyAsync(host, device, elements * sizeof(double), cudaMemcpyDeviceToHost, ctx.stream));
        CHECK_CUDA(cudaStreamSynchronize(ctx.stream));
        return;
    }
    auto& staging = *ctx.staging;
    std::lock_guard<std::mutex> lock(staging.mutex);
    staging.allocate();
    const size_t blocks = (elements + Staging::BLOCK - 1) / Staging::BLOCK;
    const auto size = [&](size_t block) { return std::min(Staging::BLOCK, elements - block * Staging::BLOCK); };
    const auto start = [&](size_t block) {
        const size_t i = block % Staging::COUNT;
        CHECK_CUDA(cudaMemcpyAsync(staging.host + i * Staging::BLOCK, device + block * Staging::BLOCK,
                                   size(block) * sizeof(double), cudaMemcpyDeviceToHost, ctx.stream));
        CHECK_CUDA(cudaEventRecord(staging.events[i], ctx.stream));
    };
    // An earlier upload may still read the buffers, but the stream runs its copies before these.
    for (size_t block = 0; block < std::min<size_t>(blocks, Staging::COUNT); ++block) start(block);
    for (size_t block = 0; block < blocks; ++block) {
        const size_t i = block % Staging::COUNT;
        CHECK_CUDA(cudaEventSynchronize(staging.events[i]));
        parallel_copy(staging.host + i * Staging::BLOCK, size(block), host + block * Staging::BLOCK);
        if (block + Staging::COUNT < blocks) start(block + Staging::COUNT);
    }
}

int slots_on_device(int active) {
    // Simulation is the only case where workers compete for the same VRAM.
    return simulated ? active : 1;
}

int num_devices() {
    std::lock_guard<std::mutex> lock(g_cuest_runtime_mutex);
    return contexts.size();
}

void run_ahead(int count, std::function<void(int slot)> task) {
    wait_ahead();
    std::lock_guard<std::mutex> lock(ahead_mutex);
    for (int slot = 0; slot < count; ++slot)
        ahead.push_back(std::async(std::launch::async, [slot, task] {
            is_ahead = true;
            task(slot);
        }).share());
}
const DeviceContext& device_context(int slot) {
    wait_ahead();
    std::lock_guard<std::mutex> lock(g_cuest_runtime_mutex);
    return contexts.at(slot);
}

void configure_math_mode(bool mixed_precision) {
    if (!cuest_handle) ensure_cuest_initialized();
    std::lock_guard<std::mutex> lock(g_cuest_runtime_mutex);
    for (auto& ctx : contexts) {
        ScopedCudaDevice device(ctx.device_id);
        CHECK_CUEST(cuestSetMathMode(ctx.cuest, mixed_precision ? CUEST_DEFAULT_MATH_MODE : CUEST_NATIVE_FP64_MATH_MODE));
    }
}
}  // namespace psi::cuest_common

namespace psi::cuest_runtime {
void shutdown() {
    wait_ahead();
    std::lock_guard<std::mutex> lock(g_cuest_runtime_mutex);
    for (auto& ctx : contexts) {
        cuest_common::ScopedCudaDevice device(ctx.device_id, std::nothrow);
        release_context(ctx);
    }
    contexts.clear();
    devices.clear();
    simulated = false;
    cuest_handle = nullptr;
    cublas_handle = nullptr;
    cusolver_handle = nullptr;
    stream_handle = nullptr;
}
}  // namespace psi::cuest_runtime
#endif
