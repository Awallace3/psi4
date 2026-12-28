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
#include <sstream>
#include <cuda_runtime.h>

#include "psi4/libfock/cuESTCommon.h"
#include "psi4/libfock/cuESTMemory.h"
#include "psi4/libmints/basisset.h"
#include "psi4/libmints/matrix.h"
#include "psi4/libmints/molecule.h"
#include "psi4/liboptions/liboptions.h"
#include "psi4/libpsi4util/exception.h"
#include "psi4/libpsi4util/PsiOutStream.h"
#include "psi4/psi4-dec.h"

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

}  // namespace

cuESTMOInts::cuESTMOInts(std::shared_ptr<BasisSet> primary, std::shared_ptr<BasisSet> auxiliary, Options& options,
                         size_t max_device_bytes, double pq_threshold_override, int slot)
    : primary_(primary),
      auxiliary_(auxiliary),
      slot_(slot),
      ctx_((cuest_common::active_device_count(options), cuest_common::device_context(slot))),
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
    cuest_common::ScopedCudaDevice device(ctx_.device_id);
    try {
        common_init();
    } catch (...) {
        destroy_cuest_objects();
        throw;
    }
}

void cuESTMOInts::destroy_cuest_objects() noexcept {
    cuest_common::ScopedCudaDevice device(ctx_.device_id, std::nothrow);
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
    CHECK_CUEST(cuestSetMathMode(ctx_.cuest, mixed_precision_ ? CUEST_DEFAULT_MATH_MODE : CUEST_NATIVE_FP64_MATH_MODE));

    // basis handles
    cuest_primary_basis_ = primary_->cuest_basis(slot_);
    cuest_auxiliary_basis_ = auxiliary_->cuest_basis(slot_);

    cuestWorkspaceDescriptor_t persistentWorkspaceDescriptor{};
    cuestWorkspaceDescriptor_t temporaryWorkspaceDescriptor{};

    // AO Pair List
    auto mol = primary_->molecule();
    size_t natom = mol->natom();

    cuESTMOIntsParamGuard<cuestAOPairListParameters_t> pair_params(CUEST_AOPAIRLIST_PARAMETERS);

    CHECK_CUEST(cuestAOPairListCreateWorkspaceQuery(
        ctx_.cuest,
        cuest_primary_basis_,
        static_cast<uint64_t>(natom),
        mol->geometry().pointer()[0],
        pq_threshold_,
        pair_params.get(),
        &persistentWorkspaceDescriptor,
        &temporaryWorkspaceDescriptor,
        nullptr));

    cuest_common::print_memory_row("AO pair list", persistentWorkspaceDescriptor.deviceBufferSizeInBytes,
                                   temporaryWorkspaceDescriptor.deviceBufferSizeInBytes);
    cuest_moints_check_plan_budget("AO pair list", 0, persistentWorkspaceDescriptor.deviceBufferSizeInBytes,
                                   temporaryWorkspaceDescriptor.deviceBufferSizeInBytes, max_device_bytes_);

    cuest_pair_list_ws_ =
        cuest_common::allocateWorkspaceSafe(persistentWorkspaceDescriptor, max_device_bytes_, "cuEST AO pair list");
    {
        auto temporaryPairListWorkspace = cuest_common::allocateWorkspaceSafe(
            temporaryWorkspaceDescriptor, max_device_bytes_, "cuEST AO pair list scratch");

        CHECK_CUEST(cuestAOPairListCreate(
            ctx_.cuest,
            cuest_primary_basis_,
            static_cast<uint64_t>(natom),
            mol->geometry().pointer()[0],
            pq_threshold_,
            pair_params.get(),
            cuest_pair_list_ws_.get(),
            temporaryPairListWorkspace.get(),
            &cuest_pair_list_));
    }
    persistent_device_bytes_ = persistentWorkspaceDescriptor.deviceBufferSizeInBytes;

    cuESTMOIntsParamGuard<cuestDFIntPlanParameters_t> dfint_params(CUEST_DFINTPLAN_PARAMETERS);

    int32_t integral_direct = integral_direct_;
    CHECK_CUEST(cuestParametersConfigure(
        CUEST_DFINTPLAN_PARAMETERS,
        dfint_params.get(),
        CUEST_DFINTPLAN_PARAMETERS_THREE_INDEX_INTEGRAL_DIRECT,
        &integral_direct,
        sizeof(int32_t)));

    cuestDFIntPlanParametersFittingAlgorithm_t fitting_algorithm = CUEST_DFINTPLAN_PARAMETERS_FITTING_ALGORITHM_MATRIXPOWER;
    int32_t fitting_relative = 1;
    double fitting_cutoff = condition_;

    CHECK_CUEST(cuestParametersConfigure(
        CUEST_DFINTPLAN_PARAMETERS,
        dfint_params.get(),
        CUEST_DFINTPLAN_PARAMETERS_FITTING_ALGORITHM,
        &fitting_algorithm,
        sizeof(cuestDFIntPlanParametersFittingAlgorithm_t)));

    CHECK_CUEST(cuestParametersConfigure(
        CUEST_DFINTPLAN_PARAMETERS,
        dfint_params.get(),
        CUEST_DFINTPLAN_PARAMETERS_FITTING_RELATIVE_CONDITIONING,
        &fitting_relative,
        sizeof(int32_t)));

    CHECK_CUEST(cuestParametersConfigure(
        CUEST_DFINTPLAN_PARAMETERS,
        dfint_params.get(),
        CUEST_DFINTPLAN_PARAMETERS_FITTING_CUTOFF,
        &fitting_cutoff,
        sizeof(double)));

    persistentWorkspaceDescriptor = {};
    temporaryWorkspaceDescriptor = {};
    CHECK_CUEST(cuestDFIntPlanCreateWorkspaceQuery(
        ctx_.cuest,
        cuest_primary_basis_,
        cuest_auxiliary_basis_,
        cuest_pair_list_,
        dfint_params.get(),
        &persistentWorkspaceDescriptor,
        &temporaryWorkspaceDescriptor,
        nullptr));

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
        CHECK_CUEST(cuestParametersConfigure(
            CUEST_DFINTPLAN_PARAMETERS,
            dfint_params.get(),
            CUEST_DFINTPLAN_PARAMETERS_THREE_INDEX_INTEGRAL_DIRECT,
            &integral_direct,
            sizeof(int32_t)));
        persistentWorkspaceDescriptor = {};
        temporaryWorkspaceDescriptor = {};
        CHECK_CUEST(cuestDFIntPlanCreateWorkspaceQuery(
            ctx_.cuest,
            cuest_primary_basis_,
            cuest_auxiliary_basis_,
            cuest_pair_list_,
            dfint_params.get(),
            &persistentWorkspaceDescriptor,
            &temporaryWorkspaceDescriptor,
            nullptr));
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

        CHECK_CUEST(cuestDFIntPlanCreate(
            ctx_.cuest,
            cuest_primary_basis_,
            cuest_auxiliary_basis_,
            cuest_pair_list_,
            dfint_params.get(),
            cuest_dfint_plan_ws_.get(),
            temporaryDFIntPlanWorkspace.get(),
            &cuest_df_plan_));
    }
    persistent_device_bytes_ += persistentWorkspaceDescriptor.deviceBufferSizeInBytes;
}

cuestWorkspaceDescriptor_t cuESTMOInts::query_3c_ints_workspace(const std::vector<uint64_t>& nleft,
                                                                const std::vector<uint64_t>& nright,
                                                                size_t variable_device_bytes) const {
    cuest_common::ScopedCudaDevice device(ctx_.device_id);
    if (nleft.empty() || nleft.size() != nright.size()) {
        throw PSIEXCEPTION("cuESTMOInts::query_3c_ints_workspace: need one or more (left, right) coefficient pairs.");
    }
    for (size_t i = 0; i < nleft.size(); ++i) {
        if (nleft[i] == 0 || nright[i] == 0) {
            throw PSIEXCEPTION("cuESTMOInts::query_3c_ints_workspace: cuEST requires at least one left and one right orbital.");
        }
    }

    cuESTMOIntsParamGuard<cuestDFMOIntegralsComputeParameters_t> params(CUEST_DFMOINTEGRALSCOMPUTE_PARAMETERS);
    cuestWorkspaceDescriptor_t variableBufferSize{};
    variableBufferSize.hostBufferSizeInBytes = 0;
    variableBufferSize.deviceBufferSizeInBytes = variable_device_bytes;

    cuestWorkspaceDescriptor_t temporaryWorkspaceDescriptor{};
    CHECK_CUEST(cuestDFMOIntegralsComputeWorkspaceQuery(
        ctx_.cuest,
        cuest_df_plan_,
        params.get(),
        &variableBufferSize,
        &temporaryWorkspaceDescriptor,
        nleft.size(),
        nleft.data(),
        nright.data(),
        nullptr,
        nullptr,
        nullptr));
    return temporaryWorkspaceDescriptor;
}

bool cuESTMOInts::try_query_3c_ints_workspace(const std::vector<uint64_t>& nleft,
                                              const std::vector<uint64_t>& nright,
                                              size_t variable_device_bytes,
                                              cuestWorkspaceDescriptor_t* out_desc) const {
    cuest_common::ScopedCudaDevice device(ctx_.device_id);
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
        ctx_.cuest,
        cuest_df_plan_,
        params.get(),
        &variableBufferSize,
        &temporaryWorkspaceDescriptor,
        nleft.size(),
        nleft.data(),
        nright.data(),
        nullptr,
        nullptr,
        nullptr);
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
    cuest_common::ScopedCudaDevice device(ctx_.device_id);
    size_t variable_device_bytes = 2000000000ULL;
    size_t free_bytes = 0, total_bytes = 0;
    if (cuest_common::device_memory(&free_bytes, &total_bytes)) {
        variable_device_bytes = std::min<size_t>(variable_device_bytes, std::max<size_t>(64ULL << 20, free_bytes / 4));
    }
    if (max_device_bytes_ > persistent_device_bytes_) {
        variable_device_bytes = std::min<size_t>(variable_device_bytes, (max_device_bytes_ - persistent_device_bytes_) / 2);
    }
    compute_3c_ints(nleft, nright, d_Cleft, d_Cright, d_out, variable_device_bytes, 0);
}

void cuESTMOInts::compute_3c_ints(const std::vector<uint64_t>& nleft, const std::vector<uint64_t>& nright,
                                  const double* d_Cleft, const double* d_Cright, double* d_out,
                                  size_t variable_device_bytes, size_t max_temp_device_bytes) {
    cuest_common::ScopedCudaDevice device(ctx_.device_id);
    if (nleft.empty() || nleft.size() != nright.size()) {
        throw PSIEXCEPTION("cuESTMOInts::compute_3c_ints: need one or more (left, right) coefficient pairs.");
    }
    for (size_t i = 0; i < nleft.size(); ++i) {
        if (nleft[i] == 0 || nright[i] == 0) {
            throw PSIEXCEPTION("cuESTMOInts::compute_3c_ints: cuEST requires at least one left and one right orbital.");
        }
    }

    CHECK_CUEST(cuestSetMathMode(ctx_.cuest, mixed_precision_ ? CUEST_DEFAULT_MATH_MODE : CUEST_NATIVE_FP64_MATH_MODE));

    // each (left, right) pair -> a [naux, nleft, nright] tensor, concatenated in d_out
    const uint64_t num_matrices = nleft.size();

    cuESTMOIntsParamGuard<cuestDFMOIntegralsComputeParameters_t> params(CUEST_DFMOINTEGRALSCOMPUTE_PARAMETERS);

    cuestWorkspaceDescriptor_t variableBufferSize{};
    variableBufferSize.hostBufferSizeInBytes = 0;
    variableBufferSize.deviceBufferSizeInBytes = variable_device_bytes;

    cuestWorkspaceDescriptor_t temporaryWorkspaceDescriptor{};

    CHECK_CUEST(cuestDFMOIntegralsComputeWorkspaceQuery(
        ctx_.cuest,
        cuest_df_plan_,
        params.get(),
        &variableBufferSize,
        &temporaryWorkspaceDescriptor,
        num_matrices,
        nleft.data(),
        nright.data(),
        d_Cleft,
        d_Cright,
        d_out));

    if (slot_ == 0) cuest_common::print_memory_row("AO->MO transform", 0, temporaryWorkspaceDescriptor.deviceBufferSizeInBytes);

    // peak memory usage is bound by the allocation of this workspace + the size of the output & MO coefficient buffers if using integral direct
    auto temporaryDFMOWorkspace = cuest_common::allocateWorkspaceSafe(
        temporaryWorkspaceDescriptor, max_temp_device_bytes, "cuEST DFMO transform scratch");

    CHECK_CUEST(cuestDFMOIntegralsCompute(
        ctx_.cuest,
        cuest_df_plan_,
        params.get(),
        &variableBufferSize,
        temporaryDFMOWorkspace.get(),
        num_matrices,
        nleft.data(),
        nright.data(),
        d_Cleft,
        d_Cright,
        d_out));
}

void cuESTMOInts::compute_sharded(std::shared_ptr<BasisSet> primary, std::shared_ptr<BasisSet> auxiliary,
                                  Options& options, size_t nleft, size_t nright, const double* left,
                                  const double* right, double* d_out) {
    if (!nleft || !nright) return;
    const int count = std::min<size_t>(cuest_common::active_device_count(options), nleft);
    const size_t nao = primary->nbf(), naux = auxiliary->nbf();
    std::vector<std::unique_ptr<cuESTMOInts>> plans;
    for (int slot = 0; slot < count; ++slot)
        plans.emplace_back(std::make_unique<cuESTMOInts>(primary, auxiliary, options, 0, -1.0, slot));

    // Peer access is optional. Stage individual slabs through host memory and
    // scatter their Q rows into the caller's slot-zero tensor.
    std::vector<std::vector<double>> slabs(count);
    cuest_common::parallel_slots(count, [&](int slot) {
        size_t first = nleft * slot / count, end = nleft * (slot + 1) / count;
        size_t rows = end - first;
        auto l = cuest_common::allocateWorkspaceSafe({0, sizeof(double) * rows * nao});
        auto r = cuest_common::allocateWorkspaceSafe({0, sizeof(double) * nright * nao});
        auto out = cuest_common::allocateWorkspaceSafe({0, sizeof(double) * naux * rows * nright});
        auto dl = reinterpret_cast<double*>(l->deviceBuffer);
        auto dr = reinterpret_cast<double*>(r->deviceBuffer);
        auto dout = reinterpret_cast<double*>(out->deviceBuffer);
        CHECK_CUDA(cudaMemcpy(dl, left + first * nao, l->deviceBufferSizeInBytes, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dr, right, r->deviceBufferSizeInBytes, cudaMemcpyHostToDevice));
        plans[slot]->compute_3c_ints({rows}, {nright}, dl, dr, dout);
        CHECK_CUDA(cudaStreamSynchronize(plans[slot]->ctx_.stream));
        slabs[slot].resize(naux * rows * nright);
        CHECK_CUDA(cudaMemcpy(slabs[slot].data(), dout, out->deviceBufferSizeInBytes, cudaMemcpyDeviceToHost));
    });
    for (int slot = 0; slot < count; ++slot) {
        size_t first = nleft * slot / count, end = nleft * (slot + 1) / count;
        size_t width = (end - first) * nright * sizeof(double);
        CHECK_CUDA(cudaMemcpy2D(d_out + first * nright, nleft * nright * sizeof(double),
                                slabs[slot].data(), width, width, naux, cudaMemcpyHostToDevice));
    }
}

}  // namespace psi

#endif  // USING_cuEST
