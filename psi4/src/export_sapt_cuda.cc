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

/*! \file export_sapt_cuda.cc
 *  \brief Native pybind11 CUDA / cuBLAS / cuSOLVER / cuEST DFMO backend for GPU SAPT0/FISAPT.
 *
 *  Replaces runtime ctypes C-ABI discovery and shell-by-shell cuEST wrapping by reusing
 *  Psi4's initialized CUDA stream, cuBLAS, cuSOLVER, and cuEST handles together with
 *  BasisSet::cuest_basis() and compile-time typed cuEST/CUDA headers.
 */

#include "psi4/pybind11.h"

#ifdef USING_cuEST

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cusolverDn.h>
#include <cuest.h>

#include <cstdint>
#include <cstring>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "psi4/libfock/cuESTCommon.h"
#include "psi4/libfock/cuESTSplit.h"
#include "psi4/libmints/basisset.h"
#include "psi4/libmints/molecule.h"
#include "psi4/libpsi4util/exception.h"

extern cusolverDnHandle_t cusolver_handle;
extern cublasHandle_t cublas_handle;
extern cuestHandle_t cuest_handle;
extern cudaStream_t stream_handle;

namespace py = pybind11;
using namespace pybind11::literals;

namespace {

[[noreturn]] void throw_memory_error(const std::string& msg) {
    PyErr_SetString(PyExc_MemoryError, msg.c_str());
    throw py::error_already_set();
}

void check_cuda(cudaError_t err, const char* what) {
    if (err == cudaSuccess) return;
    std::ostringstream oss;
    oss << what << ": " << cudaGetErrorString(err) << " (code " << static_cast<int>(err) << ")";
    if (err == cudaErrorMemoryAllocation) {
        throw_memory_error(oss.str());
    }
    throw psi::PSIEXCEPTION(oss.str());
}

void check_cublas(cublasStatus_t st, const char* what) {
    if (st == CUBLAS_STATUS_SUCCESS) return;
    std::ostringstream oss;
    oss << what << " failed with cuBLAS status " << static_cast<int>(st);
    throw psi::PSIEXCEPTION(oss.str());
}

void check_cusolver(cusolverStatus_t st, const char* what) {
    if (st == CUSOLVER_STATUS_SUCCESS) return;
    std::ostringstream oss;
    oss << what << " failed with cuSOLVER status " << static_cast<int>(st);
    throw psi::PSIEXCEPTION(oss.str());
}

void check_cuest_status(cuestStatus_t st, const char* what) {
    if (st == CUEST_STATUS_SUCCESS) return;
    std::ostringstream oss;
    oss << what << " failed with cuEST status " << static_cast<int>(st);
    throw psi::PSIEXCEPTION(oss.str());
}

/// Temporarily switch Psi4's shared cuEST handle to native FP64 and restore on scope exit.
class ScopedFP64MathMode {
    cuestMathMode_t prev_ = CUEST_DEFAULT_MATH_MODE;
    bool changed_ = false;
   public:
    ScopedFP64MathMode() {
        check_cuest_status(cuestGetMathMode(cuest_handle, &prev_), "cuestGetMathMode");
        if (prev_ != CUEST_NATIVE_FP64_MATH_MODE) {
            check_cuest_status(cuestSetMathMode(cuest_handle, CUEST_NATIVE_FP64_MATH_MODE), "cuestSetMathMode(FP64)");
            changed_ = true;
        }
    }
    ~ScopedFP64MathMode() {
        if (changed_ && cuest_handle != 0) {
            cuestSetMathMode(cuest_handle, prev_);
        }
    }
    ScopedFP64MathMode(const ScopedFP64MathMode&) = delete;
    ScopedFP64MathMode& operator=(const ScopedFP64MathMode&) = delete;
};

/// Exception-safe RAII cuEST workspace that raises Python MemoryError on GPU OOM instead of exit().
class SafeWorkspace {
    std::vector<std::uint8_t> host_;
    void* dev_ = nullptr;
    cuestWorkspace_t ws_{};
   public:
    SafeWorkspace() = default;
    explicit SafeWorkspace(const cuestWorkspaceDescriptor_t& desc, const char* label) {
        ws_.hostBufferSizeInBytes = desc.hostBufferSizeInBytes;
        ws_.deviceBufferSizeInBytes = desc.deviceBufferSizeInBytes;
        ws_.hostBuffer = 0;
        ws_.deviceBuffer = 0;
        if (desc.hostBufferSizeInBytes > 0) {
            host_.resize(desc.hostBufferSizeInBytes);
            ws_.hostBuffer = reinterpret_cast<std::uintptr_t>(host_.data());
        }
        if (desc.deviceBufferSizeInBytes > 0) {
            cudaError_t err = cudaMalloc(&dev_, desc.deviceBufferSizeInBytes);
            if (err != cudaSuccess) {
                dev_ = nullptr;
                std::ostringstream oss;
                oss << label << " device workspace allocation of " << desc.deviceBufferSizeInBytes
                    << " bytes failed: " << cudaGetErrorString(err);
                if (err == cudaErrorMemoryAllocation) throw_memory_error(oss.str());
                throw psi::PSIEXCEPTION(oss.str());
            }
            ws_.deviceBuffer = reinterpret_cast<std::uintptr_t>(dev_);
        }
    }
    ~SafeWorkspace() { reset(); }
    SafeWorkspace(SafeWorkspace&& other) noexcept
        : host_(std::move(other.host_)), dev_(other.dev_), ws_(other.ws_) {
        other.dev_ = nullptr;
        other.ws_ = {};
    }
    SafeWorkspace& operator=(SafeWorkspace&& other) noexcept {
        if (this != &other) {
            reset();
            host_ = std::move(other.host_);
            dev_ = other.dev_;
            ws_ = other.ws_;
            other.dev_ = nullptr;
            other.ws_ = {};
        }
        return *this;
    }
    SafeWorkspace(const SafeWorkspace&) = delete;
    SafeWorkspace& operator=(const SafeWorkspace&) = delete;

    void reset() noexcept {
        if (dev_) {
            cudaFree(dev_);
            dev_ = nullptr;
        }
        host_.clear();
        host_.shrink_to_fit();
        ws_ = {};
    }
    cuestWorkspace_t* ptr() { return &ws_; }
    std::size_t device_bytes() const { return ws_.deviceBufferSizeInBytes; }
};

class CuestDFMOPlan {
    std::shared_ptr<psi::BasisSet> primary_;
    std::shared_ptr<psi::BasisSet> auxiliary_;
    std::shared_ptr<psi::cuest_split::Pairs> pairs_;
    cuestDFIntPlan_t plan_ = nullptr;
    cuestDFMOIntegralsComputeParameters_t dfmo_params_ = nullptr;
    SafeWorkspace persistent_ws_;
    bool integral_direct_ = false;
    bool closed_ = false;
    std::uint32_t major_ = 0, minor_ = 0, patch_ = 0;
    std::size_t nao_ = 0, naux_ = 0;

   public:
    CuestDFMOPlan(std::shared_ptr<psi::BasisSet> primary,
                  std::shared_ptr<psi::BasisSet> auxiliary,
                  bool integral_direct,
                  double fitting_cutoff,
                  std::size_t memory_limit_bytes)
        : primary_(std::move(primary)),
          auxiliary_(std::move(auxiliary)),
          integral_direct_(integral_direct) {
        if (!primary_ || !auxiliary_) {
            throw psi::PSIEXCEPTION("CuestDFMOPlan requires non-null primary and auxiliary BasisSet objects.");
        }
        if (!primary_->has_puream() || !auxiliary_->has_puream()) {
            throw psi::PSIEXCEPTION("CuestDFMOPlan requires spherical-harmonic (puream) primary and auxiliary bases.");
        }
        nao_ = static_cast<std::size_t>(primary_->nbf());
        naux_ = static_cast<std::size_t>(auxiliary_->nbf());
        if (nao_ == 0 || naux_ == 0) {
            throw psi::PSIEXCEPTION("CuestDFMOPlan requires non-empty primary and auxiliary bases.");
        }

        psi::cuest_common::ensure_cuest_initialized();
        check_cuest_status(cuestGetMajorVersion(cuest_handle, &major_), "cuestGetMajorVersion");
        check_cuest_status(cuestGetMinorVersion(cuest_handle, &minor_), "cuestGetMinorVersion");
        check_cuest_status(cuestGetPatchVersion(cuest_handle, &patch_), "cuestGetPatchVersion");

        ScopedFP64MathMode fp64;
        pairs_ = psi::cuest_split::make_pairs(primary_, 0.0);

        cuestDFIntPlanParameters_t params = nullptr;
        check_cuest_status(cuestParametersCreate(CUEST_DFINTPLAN_PARAMETERS, &params), "cuestParametersCreate(DFINT)");
        try {
            if (integral_direct_) {
#if CUEST_VERSION >= 300
                const std::int32_t direct = 1;
                check_cuest_status(
                    cuestParametersConfigure(CUEST_DFINTPLAN_PARAMETERS, params,
                                             CUEST_DFINTPLAN_PARAMETERS_THREE_INDEX_INTEGRAL_DIRECT,
                                             &direct, sizeof(direct)),
                    "configure THREE_INDEX_INTEGRAL_DIRECT");
#else
                throw psi::PSIEXCEPTION("CUEST_DF_INTEGRAL_DIRECT requires cuEST 0.3 or later.");
#endif
            }
            const std::int32_t rel_cond = 1;
            const auto fit_alg = CUEST_DFINTPLAN_PARAMETERS_FITTING_ALGORITHM_MATRIXPOWER;
            const double alpha = 1.0, beta = 0.0, omega = 0.0;
            check_cuest_status(
                cuestParametersConfigure(CUEST_DFINTPLAN_PARAMETERS, params,
                                         CUEST_DFINTPLAN_PARAMETERS_FITTING_CUTOFF, &fitting_cutoff, sizeof(fitting_cutoff)),
                "configure FITTING_CUTOFF");
            check_cuest_status(
                cuestParametersConfigure(CUEST_DFINTPLAN_PARAMETERS, params,
                                         CUEST_DFINTPLAN_PARAMETERS_FITTING_RELATIVE_CONDITIONING,
                                         &rel_cond, sizeof(rel_cond)),
                "configure FITTING_RELATIVE_CONDITIONING");
            check_cuest_status(
                cuestParametersConfigure(CUEST_DFINTPLAN_PARAMETERS, params,
                                         CUEST_DFINTPLAN_PARAMETERS_FITTING_ALGORITHM, &fit_alg, sizeof(fit_alg)),
                "configure FITTING_ALGORITHM");
            check_cuest_status(
                cuestParametersConfigure(CUEST_DFINTPLAN_PARAMETERS, params,
                                         CUEST_DFINTPLAN_PARAMETERS_EXCHANGE_FRACTION, &alpha, sizeof(alpha)),
                "configure EXCHANGE_FRACTION");
            check_cuest_status(
                cuestParametersConfigure(CUEST_DFINTPLAN_PARAMETERS, params,
                                         CUEST_DFINTPLAN_PARAMETERS_LRC_EXCHANGE_FRACTION, &beta, sizeof(beta)),
                "configure LRC_EXCHANGE_FRACTION");
            check_cuest_status(
                cuestParametersConfigure(CUEST_DFINTPLAN_PARAMETERS, params,
                                         CUEST_DFINTPLAN_PARAMETERS_LRC_EXCHANGE_OMEGA, &omega, sizeof(omega)),
                "configure LRC_EXCHANGE_OMEGA");
#ifdef PSI_CUEST_HAS_DF_EMULATION_MODE
            const auto emul_off = CUEST_EMULATION_USAGE_MODE_OFF;
            check_cuest_status(
                cuestParametersConfigure(
                    CUEST_DFINTPLAN_PARAMETERS, params,
                    CUEST_DFINTPLAN_PARAMETERS_DETAIL_THREE_INDEX_FITTING_FIXEDPOINT_EMULATION_USAGE_MODE,
                    &emul_off, sizeof(emul_off)),
                "configure EMULATION_OFF");
#endif
            cuestWorkspaceDescriptor_t p_desc{}, t_desc{};
            check_cuest_status(
                cuestDFIntPlanCreateWorkspaceQuery(cuest_handle, primary_->cuest_basis(), auxiliary_->cuest_basis(),
                                                   pairs_->list, params, &p_desc, &t_desc, nullptr),
                "cuestDFIntPlanCreateWorkspaceQuery");

            const std::size_t need = p_desc.deviceBufferSizeInBytes + t_desc.deviceBufferSizeInBytes;
            if (memory_limit_bytes > 0 && need > memory_limit_bytes) {
                std::ostringstream oss;
                oss << "cuEST DF plan requires " << need << " device bytes ("
                    << p_desc.deviceBufferSizeInBytes << " persistent + " << t_desc.deviceBufferSizeInBytes
                    << " temporary), exceeding memory limit " << memory_limit_bytes << " bytes";
                if (!integral_direct_) {
                    oss << " (cached cuEST DF plan does not fit in single-device VRAM; "
                        << "do not switch mid-run after a cached cuEST DF SCF — set "
                        << "CUEST_DF_INTEGRAL_DIRECT=True up-front before SCF)";
                }
                throw_memory_error(oss.str());
            }

            persistent_ws_ = SafeWorkspace(p_desc, "cuEST DF plan persistent");
            SafeWorkspace temp_ws(t_desc, "cuEST DF plan temporary");
            check_cuest_status(
                cuestDFIntPlanCreate(cuest_handle, primary_->cuest_basis(), auxiliary_->cuest_basis(),
                                     pairs_->list, params, persistent_ws_.ptr(), temp_ws.ptr(), &plan_),
                "cuestDFIntPlanCreate");
            check_cuda(cudaStreamSynchronize(stream_handle), "cudaStreamSynchronize(DF plan create)");

            check_cuest_status(
                cuestParametersCreate(CUEST_DFMOINTEGRALSCOMPUTE_PARAMETERS, &dfmo_params_),
                "cuestParametersCreate(DFMO)");
#if CUEST_VERSION >= 300
            const auto weighting = CUEST_DFMOINTEGRALSCOMPUTE_PARAMETERS_OPERATOR_WEIGHTING_FULL;
            check_cuest_status(
                cuestParametersConfigure(CUEST_DFMOINTEGRALSCOMPUTE_PARAMETERS, dfmo_params_,
                                         CUEST_DFMOINTEGRALSCOMPUTE_PARAMETERS_OPERATOR_WEIGHTING,
                                         &weighting, sizeof(weighting)),
                "configure DFMO OPERATOR_WEIGHTING");
#endif
        } catch (...) {
            cuestParametersDestroy(CUEST_DFINTPLAN_PARAMETERS, params);
            close();
            throw;
        }
        cuestParametersDestroy(CUEST_DFINTPLAN_PARAMETERS, params);
    }

    ~CuestDFMOPlan() { close(); }

    void close() noexcept {
        if (closed_) return;
        closed_ = true;
        if (stream_handle != 0) {
            cudaStreamSynchronize(stream_handle);
        }
        if (dfmo_params_) {
            cuestParametersDestroy(CUEST_DFMOINTEGRALSCOMPUTE_PARAMETERS, dfmo_params_);
            dfmo_params_ = nullptr;
        }
        if (plan_) {
            cuestDFIntPlanDestroy(plan_);
            plan_ = nullptr;
        }
        persistent_ws_.reset();
        pairs_.reset();
    }

    py::tuple query_dfmo_workspace(const std::vector<std::uint64_t>& nl,
                                   const std::vector<std::uint64_t>& nr,
                                   std::size_t variable_bytes) {
        if (closed_ || !plan_) throw psi::PSIEXCEPTION("CuestDFMOPlan is closed.");
        if (nl.empty() || nl.size() != nr.size()) {
            throw psi::PSIEXCEPTION("query_dfmo_workspace requires matching non-empty nl/nr lists.");
        }
        ScopedFP64MathMode fp64;
        cuestWorkspaceDescriptor_t var_desc{0, variable_bytes};
        cuestWorkspaceDescriptor_t temp_desc{};
        cuestStatus_t st = cuestDFMOIntegralsComputeWorkspaceQuery(
            cuest_handle, plan_, dfmo_params_, &var_desc, &temp_desc,
            static_cast<std::uint64_t>(nl.size()), nl.data(), nr.data(),
            nullptr, nullptr, nullptr);
        return py::make_tuple(static_cast<int>(st),
                              static_cast<std::size_t>(temp_desc.deviceBufferSizeInBytes),
                              static_cast<std::size_t>(temp_desc.hostBufferSizeInBytes));
    }

    void compute_dfmo(const std::vector<std::uint64_t>& nl,
                      const std::vector<std::uint64_t>& nr,
                      std::uint64_t left_ptr,
                      std::uint64_t right_ptr,
                      std::uint64_t out_ptr,
                      std::uint64_t temp_dev_ptr,
                      std::size_t temp_dev_bytes,
                      std::size_t temp_host_bytes,
                      std::size_t variable_bytes) {
        if (closed_ || !plan_) throw psi::PSIEXCEPTION("CuestDFMOPlan is closed.");
        if (nl.empty() || nl.size() != nr.size()) {
            throw psi::PSIEXCEPTION("compute_dfmo requires matching non-empty nl/nr lists.");
        }
        ScopedFP64MathMode fp64;
        std::vector<std::uint8_t> host_buf(temp_host_bytes);
        cuestWorkspaceDescriptor_t var_desc{0, variable_bytes};
        cuestWorkspace_t temp_ws{};
        temp_ws.hostBufferSizeInBytes = temp_host_bytes;
        temp_ws.deviceBufferSizeInBytes = temp_dev_bytes;
        temp_ws.hostBuffer = temp_host_bytes ? reinterpret_cast<std::uintptr_t>(host_buf.data()) : 0;
        temp_ws.deviceBuffer = temp_dev_bytes ? static_cast<std::uintptr_t>(temp_dev_ptr) : 0;

        check_cuest_status(
            cuestDFMOIntegralsCompute(
                cuest_handle, plan_, dfmo_params_, &var_desc, &temp_ws,
                static_cast<std::uint64_t>(nl.size()), nl.data(), nr.data(),
                reinterpret_cast<const double*>(static_cast<std::uintptr_t>(left_ptr)),
                reinterpret_cast<const double*>(static_cast<std::uintptr_t>(right_ptr)),
                reinterpret_cast<double*>(static_cast<std::uintptr_t>(out_ptr))),
            "cuestDFMOIntegralsCompute");
        check_cuda(cudaStreamSynchronize(stream_handle), "cudaStreamSynchronize(DFMO)");
    }

    std::size_t nao() const { return nao_; }
    std::size_t naux() const { return naux_; }
    std::size_t persistent_device_bytes() const { return persistent_ws_.device_bytes(); }
    bool three_index_integral_direct() const { return integral_direct_; }
    bool is_open() const { return !closed_ && plan_ != nullptr; }
    py::tuple cuest_version() const { return py::make_tuple(major_, minor_, patch_); }
};

class CuestPointPotential {
    std::shared_ptr<psi::BasisSet> primary_;
    std::shared_ptr<psi::cuest_split::Pairs> pairs_;
    cuestOEIntPlan_t oe_plan_ = nullptr;
    cuestPotentialComputeParameters_t pot_params_ = nullptr;
    SafeWorkspace oe_ws_;
    SafeWorkspace temp_ws_;
    std::uint64_t num_charges_ = 0;
    bool closed_ = false;

   public:
    CuestPointPotential(std::shared_ptr<psi::BasisSet> primary, std::uint64_t num_charges)
        : primary_(std::move(primary)), num_charges_(num_charges) {
        if (!primary_ || num_charges_ == 0) {
            throw psi::PSIEXCEPTION("CuestPointPotential requires non-null BasisSet and positive num_charges.");
        }
        psi::cuest_common::ensure_cuest_initialized();
        ScopedFP64MathMode fp64;
        pairs_ = psi::cuest_split::make_pairs(primary_, 0.0);

        cuestOEIntPlanParameters_t plan_params = nullptr;
        check_cuest_status(cuestParametersCreate(CUEST_OEINTPLAN_PARAMETERS, &plan_params), "OE plan params create");
        try {
            cuestWorkspaceDescriptor_t p_desc{}, t_desc{};
            check_cuest_status(
                cuestOEIntPlanCreateWorkspaceQuery(cuest_handle, primary_->cuest_basis(), pairs_->list,
                                                   plan_params, &p_desc, &t_desc, nullptr),
                "cuestOEIntPlanCreateWorkspaceQuery");
            oe_ws_ = SafeWorkspace(p_desc, "cuEST OE plan persistent");
            SafeWorkspace tmp(t_desc, "cuEST OE plan temporary");
            check_cuest_status(
                cuestOEIntPlanCreate(cuest_handle, primary_->cuest_basis(), pairs_->list,
                                     plan_params, oe_ws_.ptr(), tmp.ptr(), &oe_plan_),
                "cuestOEIntPlanCreate");
            check_cuest_status(
                cuestParametersCreate(CUEST_POTENTIALCOMPUTE_PARAMETERS, &pot_params_),
                "cuestParametersCreate(POTENTIAL)");
            cuestWorkspaceDescriptor_t pot_desc{};
            check_cuest_status(
                cuestPotentialComputeWorkspaceQuery(cuest_handle, oe_plan_, pot_params_, &pot_desc,
                                                    num_charges_, nullptr, nullptr, nullptr),
                "cuestPotentialComputeWorkspaceQuery");
            temp_ws_ = SafeWorkspace(pot_desc, "cuEST potential temporary");
        } catch (...) {
            cuestParametersDestroy(CUEST_OEINTPLAN_PARAMETERS, plan_params);
            close();
            throw;
        }
        cuestParametersDestroy(CUEST_OEINTPLAN_PARAMETERS, plan_params);
    }

    ~CuestPointPotential() { close(); }

    void close() noexcept {
        if (closed_) return;
        closed_ = true;
        if (stream_handle != 0) cudaStreamSynchronize(stream_handle);
        if (pot_params_) {
            cuestParametersDestroy(CUEST_POTENTIALCOMPUTE_PARAMETERS, pot_params_);
            pot_params_ = nullptr;
        }
        if (oe_plan_) {
            cuestOEIntPlanDestroy(oe_plan_);
            oe_plan_ = nullptr;
        }
        temp_ws_.reset();
        oe_ws_.reset();
        pairs_.reset();
    }

    void compute_device(std::uint64_t xyz_ptr, std::uint64_t q_ptr, std::uint64_t out_ptr) {
        if (closed_ || !oe_plan_) throw psi::PSIEXCEPTION("CuestPointPotential is closed.");
        ScopedFP64MathMode fp64;
        check_cuest_status(
            cuestPotentialCompute(
                cuest_handle, oe_plan_, pot_params_, temp_ws_.ptr(), num_charges_,
                reinterpret_cast<const double*>(static_cast<std::uintptr_t>(xyz_ptr)),
                reinterpret_cast<const double*>(static_cast<std::uintptr_t>(q_ptr)),
                reinterpret_cast<double*>(static_cast<std::uintptr_t>(out_ptr))),
            "cuestPotentialCompute");
        check_cuda(cudaStreamSynchronize(stream_handle), "cudaStreamSynchronize(potential)");
    }

    std::size_t persistent_device_bytes() const { return oe_ws_.device_bytes() + temp_ws_.device_bytes(); }
};

}  // namespace

void export_sapt_cuda(py::module& core) {
    auto m = core.def_submodule("_sapt_cuda", "Native CUDA/cuBLAS/cuSOLVER/cuEST DFMO backend for SAPT");

    m.def("ensure_initialized", []() { psi::cuest_common::ensure_cuest_initialized(); });
    m.def("stream_ptr", []() -> std::uint64_t {
        psi::cuest_common::ensure_cuest_initialized();
        return static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(stream_handle));
    });
    m.def("mem_get_info", []() -> py::tuple {
        psi::cuest_common::ensure_cuest_initialized();
        std::size_t free_b = 0, total_b = 0;
        check_cuda(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo");
        return py::make_tuple(free_b, total_b);
    });
    m.def("malloc", [](std::size_t nbytes) -> std::uint64_t {
        psi::cuest_common::ensure_cuest_initialized();
        void* p = nullptr;
        check_cuda(cudaMalloc(&p, nbytes), "cudaMalloc");
        return static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(p));
    });
    m.def("free", [](std::uint64_t ptr) {
        if (ptr != 0) {
            check_cuda(cudaFree(reinterpret_cast<void*>(static_cast<std::uintptr_t>(ptr))), "cudaFree");
        }
    });
    m.def("memset_zero", [](std::uint64_t ptr, std::size_t nbytes) {
        if (nbytes > 0) {
            check_cuda(cudaMemsetAsync(reinterpret_cast<void*>(static_cast<std::uintptr_t>(ptr)),
                                       0, nbytes, stream_handle), "cudaMemsetAsync");
        }
    });
    m.def("memset_byte", [](std::uint64_t ptr, int value, std::size_t nbytes) {
        if (nbytes > 0) {
            check_cuda(cudaMemsetAsync(reinterpret_cast<void*>(static_cast<std::uintptr_t>(ptr)),
                                       value, nbytes, stream_handle), "cudaMemsetAsync");
        }
    });
    m.def("memcpy_h2d", [](std::uint64_t dst_ptr, py::buffer src) {
        py::buffer_info info = src.request();
        const std::size_t nbytes = static_cast<std::size_t>(info.size) * static_cast<std::size_t>(info.itemsize);
        if (nbytes > 0) {
            check_cuda(cudaMemcpyAsync(reinterpret_cast<void*>(static_cast<std::uintptr_t>(dst_ptr)),
                                       info.ptr, nbytes, cudaMemcpyHostToDevice, stream_handle),
                       "cudaMemcpyAsync(H2D)");
            check_cuda(cudaStreamSynchronize(stream_handle), "cudaStreamSynchronize(H2D)");
        }
    });
    m.def("memcpy_d2h", [](std::uint64_t src_ptr, py::buffer dst) {
        py::buffer_info info = dst.request(true);
        const std::size_t nbytes = static_cast<std::size_t>(info.size) * static_cast<std::size_t>(info.itemsize);
        if (nbytes > 0) {
            check_cuda(cudaMemcpyAsync(info.ptr,
                                       reinterpret_cast<const void*>(static_cast<std::uintptr_t>(src_ptr)),
                                       nbytes, cudaMemcpyDeviceToHost, stream_handle),
                       "cudaMemcpyAsync(D2H)");
            check_cuda(cudaStreamSynchronize(stream_handle), "cudaStreamSynchronize(D2H)");
        }
    });
    m.def("memcpy_d2d", [](std::uint64_t dst_ptr, std::uint64_t src_ptr, std::size_t nbytes) {
        if (nbytes > 0) {
            check_cuda(cudaMemcpyAsync(reinterpret_cast<void*>(static_cast<std::uintptr_t>(dst_ptr)),
                                       reinterpret_cast<const void*>(static_cast<std::uintptr_t>(src_ptr)),
                                       nbytes, cudaMemcpyDeviceToDevice, stream_handle),
                       "cudaMemcpyAsync(D2D)");
        }
    });
    m.def("memcpy_2d_d2d", [](std::uint64_t dst_ptr, std::size_t dst_pitch,
                              std::uint64_t src_ptr, std::size_t src_pitch,
                              std::size_t width_bytes, std::size_t height) {
        if (width_bytes > 0 && height > 0) {
            check_cuda(cudaMemcpy2DAsync(reinterpret_cast<void*>(static_cast<std::uintptr_t>(dst_ptr)), dst_pitch,
                                         reinterpret_cast<const void*>(static_cast<std::uintptr_t>(src_ptr)), src_pitch,
                                         width_bytes, height, cudaMemcpyDeviceToDevice, stream_handle),
                       "cudaMemcpy2DAsync(D2D)");
        }
    });
    m.def("synchronize_stream", []() {
        if (stream_handle != 0) check_cuda(cudaStreamSynchronize(stream_handle), "cudaStreamSynchronize");
    });
    m.def("synchronize_device", []() {
        check_cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
    });

    // cuBLAS FP64 helpers (all stream-ordered on Psi4's stream_handle).
    m.def("dgemm", [](bool transa, bool transb, int m_dim, int n_dim, int k_dim,
                      double alpha, std::uint64_t a_ptr, int lda,
                      std::uint64_t b_ptr, int ldb,
                      double beta, std::uint64_t c_ptr, int ldc) {
        check_cublas(
            cublasDgemm(cublas_handle,
                        transa ? CUBLAS_OP_T : CUBLAS_OP_N,
                        transb ? CUBLAS_OP_T : CUBLAS_OP_N,
                        m_dim, n_dim, k_dim, &alpha,
                        reinterpret_cast<const double*>(static_cast<std::uintptr_t>(a_ptr)), lda,
                        reinterpret_cast<const double*>(static_cast<std::uintptr_t>(b_ptr)), ldb,
                        &beta,
                        reinterpret_cast<double*>(static_cast<std::uintptr_t>(c_ptr)), ldc),
            "cublasDgemm");
    });
    m.def("dgemm_strided_batched", [](bool transa, bool transb, int m_dim, int n_dim, int k_dim,
                                      double alpha, std::uint64_t a_ptr, int lda, std::int64_t stride_a,
                                      std::uint64_t b_ptr, int ldb, std::int64_t stride_b,
                                      double beta, std::uint64_t c_ptr, int ldc, std::int64_t stride_c,
                                      int batch_count) {
        check_cublas(
            cublasDgemmStridedBatched(
                cublas_handle,
                transa ? CUBLAS_OP_T : CUBLAS_OP_N,
                transb ? CUBLAS_OP_T : CUBLAS_OP_N,
                m_dim, n_dim, k_dim, &alpha,
                reinterpret_cast<const double*>(static_cast<std::uintptr_t>(a_ptr)), lda, stride_a,
                reinterpret_cast<const double*>(static_cast<std::uintptr_t>(b_ptr)), ldb, stride_b,
                &beta,
                reinterpret_cast<double*>(static_cast<std::uintptr_t>(c_ptr)), ldc, stride_c,
                batch_count),
            "cublasDgemmStridedBatched");
    });
    m.def("dgeam", [](bool transa, bool transb, int m_dim, int n_dim,
                      double alpha, std::uint64_t a_ptr, int lda,
                      double beta, std::uint64_t b_ptr, int ldb,
                      std::uint64_t c_ptr, int ldc) {
        check_cublas(
            cublasDgeam(cublas_handle,
                        transa ? CUBLAS_OP_T : CUBLAS_OP_N,
                        transb ? CUBLAS_OP_T : CUBLAS_OP_N,
                        m_dim, n_dim, &alpha,
                        reinterpret_cast<const double*>(static_cast<std::uintptr_t>(a_ptr)), lda,
                        &beta,
                        reinterpret_cast<const double*>(static_cast<std::uintptr_t>(b_ptr)), ldb,
                        reinterpret_cast<double*>(static_cast<std::uintptr_t>(c_ptr)), ldc),
            "cublasDgeam");
    });
    m.def("ddgmm", [](bool side_right, int m_dim, int n_dim,
                      std::uint64_t a_ptr, int lda,
                      std::uint64_t x_ptr, int incx,
                      std::uint64_t c_ptr, int ldc) {
        check_cublas(
            cublasDdgmm(cublas_handle,
                        side_right ? CUBLAS_SIDE_RIGHT : CUBLAS_SIDE_LEFT,
                        m_dim, n_dim,
                        reinterpret_cast<const double*>(static_cast<std::uintptr_t>(a_ptr)), lda,
                        reinterpret_cast<const double*>(static_cast<std::uintptr_t>(x_ptr)), incx,
                        reinterpret_cast<double*>(static_cast<std::uintptr_t>(c_ptr)), ldc),
            "cublasDdgmm");
    });
    m.def("ddot", [](int n, std::uint64_t x_ptr, std::uint64_t y_ptr) -> double {
        double out = 0.0;
        check_cublas(
            cublasDdot(cublas_handle, n,
                       reinterpret_cast<const double*>(static_cast<std::uintptr_t>(x_ptr)), 1,
                       reinterpret_cast<const double*>(static_cast<std::uintptr_t>(y_ptr)), 1, &out),
            "cublasDdot");
        check_cuda(cudaStreamSynchronize(stream_handle), "cudaStreamSynchronize(ddot)");
        return out;
    });
    m.def("dscal", [](int n, double alpha, std::uint64_t x_ptr) {
        check_cublas(
            cublasDscal(cublas_handle, n, &alpha,
                        reinterpret_cast<double*>(static_cast<std::uintptr_t>(x_ptr)), 1),
            "cublasDscal");
    });
    m.def("daxpy", [](int n, double alpha, std::uint64_t x_ptr, std::uint64_t y_ptr) {
        check_cublas(
            cublasDaxpy(cublas_handle, n, &alpha,
                        reinterpret_cast<const double*>(static_cast<std::uintptr_t>(x_ptr)), 1,
                        reinterpret_cast<double*>(static_cast<std::uintptr_t>(y_ptr)), 1),
            "cublasDaxpy");
    });

    // cuSOLVER FP64 symmetric eigensolver.
    m.def("dsyevd_buffer_size", [](int n, std::uint64_t a_ptr, std::uint64_t w_ptr) -> int {
        int lwork = 0;
        check_cusolver(
            cusolverDnDsyevd_bufferSize(
                cusolver_handle, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, n,
                reinterpret_cast<const double*>(static_cast<std::uintptr_t>(a_ptr)), n,
                reinterpret_cast<const double*>(static_cast<std::uintptr_t>(w_ptr)), &lwork),
            "cusolverDnDsyevd_bufferSize");
        return lwork;
    });
    m.def("dsyevd", [](int n, std::uint64_t a_ptr, std::uint64_t w_ptr,
                       std::uint64_t work_ptr, int lwork, std::uint64_t info_ptr) {
        check_cusolver(
            cusolverDnDsyevd(
                cusolver_handle, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, n,
                reinterpret_cast<double*>(static_cast<std::uintptr_t>(a_ptr)), n,
                reinterpret_cast<double*>(static_cast<std::uintptr_t>(w_ptr)),
                reinterpret_cast<double*>(static_cast<std::uintptr_t>(work_ptr)), lwork,
                reinterpret_cast<int*>(static_cast<std::uintptr_t>(info_ptr))),
            "cusolverDnDsyevd");
    });

    py::class_<CuestDFMOPlan>(m, "CuestDFMOPlan")
        .def(py::init<std::shared_ptr<psi::BasisSet>, std::shared_ptr<psi::BasisSet>, bool, double, std::size_t>(),
             "primary"_a, "auxiliary"_a, "integral_direct"_a = false,
             "fitting_cutoff"_a = 1e-12, "memory_limit_bytes"_a = 0)
        .def("query_dfmo_workspace", &CuestDFMOPlan::query_dfmo_workspace,
             "num_left"_a, "num_right"_a, "variable_bytes"_a)
        .def("compute_dfmo", &CuestDFMOPlan::compute_dfmo,
             "num_left"_a, "num_right"_a, "left_ptr"_a, "right_ptr"_a, "out_ptr"_a,
             "temp_dev_ptr"_a, "temp_dev_bytes"_a, "temp_host_bytes"_a, "variable_bytes"_a)
        .def("close", &CuestDFMOPlan::close)
        .def_property_readonly("nao", &CuestDFMOPlan::nao)
        .def_property_readonly("naux", &CuestDFMOPlan::naux)
        .def_property_readonly("persistent_device_bytes", &CuestDFMOPlan::persistent_device_bytes)
        .def_property_readonly("three_index_integral_direct", &CuestDFMOPlan::three_index_integral_direct)
        .def_property_readonly("is_open", &CuestDFMOPlan::is_open)
        .def_property_readonly("cuest_version", &CuestDFMOPlan::cuest_version);

    py::class_<CuestPointPotential>(m, "CuestPointPotential")
        .def(py::init<std::shared_ptr<psi::BasisSet>, std::uint64_t>(), "primary"_a, "num_charges"_a)
        .def("compute_device", &CuestPointPotential::compute_device, "xyz_ptr"_a, "q_ptr"_a, "out_ptr"_a)
        .def("close", &CuestPointPotential::close)
        .def_property_readonly("persistent_device_bytes", &CuestPointPotential::persistent_device_bytes);
}

#endif  // USING_cuEST
