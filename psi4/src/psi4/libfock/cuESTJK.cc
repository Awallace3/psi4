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

#include "cuESTJK.h"

#ifdef USING_cuEST

#include "cuESTCommon.h"

#include "psi4/libfock/cubature.h"
#include "psi4/libmints/molecule.h"
#include "psi4/libmints/matrix.h"
#include "psi4/libmints/integral.h"
#include "psi4/libpsi4util/PsiOutStream.h"
#include "psi4/libpsi4util/process.h"
#include "psi4/liboptions/liboptions.h"
#include "psi4/psi4-dec.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <cublas_v2.h>
#include <cusolverDn.h>

extern cublasHandle_t cublas_handle;

namespace psi {

static bool uses_overlap_fit(const std::string& k_build) {
    return k_build == "GRID" || k_build == "GRID_FIT";
}

cuESTJK::cuESTJK(std::shared_ptr<BasisSet> primary, std::shared_ptr<BasisSet> auxiliary, Options& options)
    : JK(primary), options_(options), auxiliary_(auxiliary) {
    cuest_common::ensure_cuest_initialized();

    condition_ = options.get_double("DF_FITTING_CONDITION");
    pq_threshold_ = options.get_double("INTS_TOLERANCE");
    dfk_slices_ = options.get_int("CUEST_DFK_SLICES");
    dfk_moduli_ = options.get_int("CUEST_DFK_MODULI");
}

cuest_split::DFPlan::~DFPlan() {
    if (params) cuestParametersDestroy(CUEST_DFCOULOMBCOMPUTE_PARAMETERS, params);
    if (plan) cuestDFIntPlanDestroy(plan);
    cuest_common::freeWorkspace(workspace);
}

std::shared_ptr<cuest_split::DFPlan> cuest_split::make_df(std::shared_ptr<Pairs> pairs,
                                                          std::shared_ptr<BasisSet> auxiliary, Exchange exchange,
                                                          double condition, bool allow_direct, bool request_direct,
                                                          bool mixed_precision, int print) {
    auto df = std::make_shared<DFPlan>();
    df->pairs = pairs;
    df->auxiliary = auxiliary;
    if (!auxiliary || auxiliary->name() == "(Empty Basis Set)")
        throw PSIEXCEPTION("cuEST DF requires an auxiliary basis.");
    // Only a tasked DF builder needs a spherical-harmonic auxiliary basis.
    if (!auxiliary->has_puream()) {
        throw PSIEXCEPTION(
            "cuESTJK requires a spherical-harmonic auxiliary (DF) basis set; "
            "the auxiliary basis set '" +
            auxiliary->name() +
            "' is Cartesian. Set DF_BASIS_SCF/DF_BASIS_MP2 to a basis with spherical "
            "harmonics, or add 'puream true' scoped to the auxiliary basis if supported; "
            "the orbital (primary) basis may remain Cartesian.");
    }
    auto primary_basis = pairs->primary->cuest_basis();
    auto auxiliary_basis = auxiliary->cuest_basis();
    cuestWorkspaceDescriptor_t persistent{}, temporary{};
    cuestDFIntPlanParameters_t dfint_params = nullptr;
    CHECK_CUEST(cuestParametersCreate(CUEST_DFINTPLAN_PARAMETERS, reinterpret_cast<void**>(&dfint_params)));
    struct DFParamsGuard {
        cuestDFIntPlanParameters_t& params;
        ~DFParamsGuard() noexcept {
            if (params) {
                cuestParametersDestroy(CUEST_DFINTPLAN_PARAMETERS, params);
                params = nullptr;
            }
        }
    } params_guard{dfint_params};

    // Psi4 and cuEST both represent exact exchange as alpha / r + beta erf(omega r) / r.
    // Guard degenerate combinations (omega == 0 with nonzero beta, or beta == 0 with nonzero
    // omega): passing a nonzero LRC parameter into cuEST activates its LRC DF path even though
    // beta * erf(omega r) / r == 0, introducing non-deterministic Coulomb noise on non-LRC plans.
    double exchange_fraction = exchange.alpha;
    double lrc_exchange_fraction = (exchange.omega == 0.0) ? 0.0 : exchange.beta;
    double lr_exchange_omega =
        (lrc_exchange_fraction == 0.0 && std::isfinite(exchange.omega)) ? 0.0 : exchange.omega;

    // Set omega params if applicable
    CHECK_CUEST(cuestParametersConfigure(CUEST_DFINTPLAN_PARAMETERS, dfint_params,
                                         CUEST_DFINTPLAN_PARAMETERS_EXCHANGE_FRACTION, &exchange_fraction,
                                         sizeof(double)));

    CHECK_CUEST(cuestParametersConfigure(CUEST_DFINTPLAN_PARAMETERS, dfint_params,
                                         CUEST_DFINTPLAN_PARAMETERS_LRC_EXCHANGE_FRACTION, &lrc_exchange_fraction,
                                         sizeof(double)));

    CHECK_CUEST(cuestParametersConfigure(CUEST_DFINTPLAN_PARAMETERS, dfint_params,
                                         CUEST_DFINTPLAN_PARAMETERS_LRC_EXCHANGE_OMEGA, &lr_exchange_omega,
                                         sizeof(double)));

    cuestDFIntPlanParametersFittingAlgorithm_t fitting_algorithm = CUEST_DFINTPLAN_PARAMETERS_FITTING_ALGORITHM_MATRIXPOWER;
    int32_t fitting_relative = 1;
    double fitting_cutoff = condition;

    CHECK_CUEST(cuestParametersConfigure(
        CUEST_DFINTPLAN_PARAMETERS,
        dfint_params,
        CUEST_DFINTPLAN_PARAMETERS_FITTING_ALGORITHM,
        &fitting_algorithm,
        sizeof(cuestDFIntPlanParametersFittingAlgorithm_t)));

    CHECK_CUEST(cuestParametersConfigure(
        CUEST_DFINTPLAN_PARAMETERS,
        dfint_params,
        CUEST_DFINTPLAN_PARAMETERS_FITTING_RELATIVE_CONDITIONING,
        &fitting_relative,
        sizeof(int32_t)));

    CHECK_CUEST(cuestParametersConfigure(
        CUEST_DFINTPLAN_PARAMETERS,
        dfint_params,
        CUEST_DFINTPLAN_PARAMETERS_FITTING_CUTOFF,
        &fitting_cutoff,
        sizeof(double)));

    // cuEST supports THREE_INDEX_INTEGRAL_DIRECT for DF-Coulomb (and pure-Coulomb derivatives),
    // but not for cuestDFSymmetricExchangeCompute (DF-K), so only enable when caller permits.
    int32_t integral_direct = (allow_direct && request_direct) ? 1 : 0;
    if (integral_direct) {
        CHECK_CUEST(cuestParametersConfigure(
            CUEST_DFINTPLAN_PARAMETERS,
            dfint_params,
            CUEST_DFINTPLAN_PARAMETERS_THREE_INDEX_INTEGRAL_DIRECT,
            &integral_direct,
            sizeof(int32_t)));
    }

    CHECK_CUEST(cuestDFIntPlanCreateWorkspaceQuery(cuest_handle, primary_basis, auxiliary_basis, pairs->list,
                                                   dfint_params, &persistent, &temporary, nullptr));

    size_t free_bytes = 0, total_bytes = 0;
    if (allow_direct && !integral_direct && cuest_common::device_memory(&free_bytes, &total_bytes)) {
        const size_t peak = persistent.deviceBufferSizeInBytes + temporary.deviceBufferSizeInBytes;
        const bool exceeds_headroom =
            (peak > (free_bytes / 8) * 7) || (persistent.deviceBufferSizeInBytes > (free_bytes / 4) * 3);
        if (exceeds_headroom) {
            if (print) {
                const double gib = 1024.0 * 1024.0 * 1024.0;
                outfile->Printf(
                    "    cuEST DF-J: stored 3-center plan (persistent=%.3f GiB, temp=%.3f GiB) exceeds GPU headroom\n"
                    "      (free=%.3f GiB); automatically switching to integral-direct 3-center mode.\n\n",
                    static_cast<double>(persistent.deviceBufferSizeInBytes) / gib,
                    static_cast<double>(temporary.deviceBufferSizeInBytes) / gib,
                    static_cast<double>(free_bytes) / gib);
            }
            integral_direct = 1;
            CHECK_CUEST(cuestParametersConfigure(
                CUEST_DFINTPLAN_PARAMETERS,
                dfint_params,
                CUEST_DFINTPLAN_PARAMETERS_THREE_INDEX_INTEGRAL_DIRECT,
                &integral_direct,
                sizeof(int32_t)));
            persistent = {};
            temporary = {};
            CHECK_CUEST(cuestDFIntPlanCreateWorkspaceQuery(cuest_handle, primary_basis, auxiliary_basis, pairs->list,
                                                           dfint_params, &persistent, &temporary, nullptr));
        }
    }

    df->integral_direct = (integral_direct != 0);
    df->workspace = cuest_common::allocateWorkspaceSafe(persistent, 0, "cuEST DF plan").release();
    auto temporaryDFIntPlanWorkspace =
        cuest_common::allocateWorkspaceSafe(temporary, 0, "cuEST DF plan scratch");

    CHECK_CUEST(cuestDFIntPlanCreate(cuest_handle, primary_basis, auxiliary_basis, pairs->list, dfint_params,
                                     df->workspace, temporaryDFIntPlanWorkspace.get(), &df->plan));

    temporaryDFIntPlanWorkspace.reset();
    CHECK_CUEST(cuestParametersCreate(CUEST_DFCOULOMBCOMPUTE_PARAMETERS, reinterpret_cast<void**>(&df->params)));
    const cuestFfloatUsageMode_t ffloat_mode =
        mixed_precision ? CUEST_FFLOAT_USAGE_MODE_DEFAULT : CUEST_FFLOAT_USAGE_MODE_OFF;
    CHECK_CUEST(cuestParametersConfigure(CUEST_DFCOULOMBCOMPUTE_PARAMETERS, df->params,
                                         CUEST_DFCOULOMBCOMPUTE_PARAMETERS_FFLOAT_USAGE_MODE, &ffloat_mode,
                                         sizeof(ffloat_mode)));
    return df;
}

void cuest_split::DFPlan::query(bool, cuestWorkspaceDescriptor_t* desc, const double* d, double* j) {
    CHECK_CUEST(cuestDFCoulombComputeWorkspaceQuery(cuest_handle, plan, params, desc, d, j));
}

void cuest_split::DFPlan::compute(bool, cuestWorkspace_t* scratch, const double* d, double* j) {
    CHECK_CUEST(cuestDFCoulombCompute(cuest_handle, plan, params, scratch, d, j));
}

cuESTJK::~cuESTJK() { destroy_cuest_objects(); }

void cuESTJK::preiterations() {
    cuest_split::configure_math(options_);
    gridk_ = options_.get_str("CUEST_K_BUILD") != "DF";
    directj_ = options_.get_str("CUEST_J_BUILD") == "DIRECT";
    auto pairs = cuest_split::make_pairs(primary_, pq_threshold_);
    cuest_split::Exchange exchange{omega_alpha_, omega_beta_, omega_};
    const bool needs_df_k = (do_K_ && !gridk_);
    if ((do_J_ && !directj_) || needs_df_k)
        df_ = cuest_split::make_df(pairs, auxiliary_, exchange, condition_, /*allow_direct=*/!needs_df_k,
                                   options_.get_bool("CUEST_INTS_DIRECT"), options_.get_bool("CUEST_MIXED_PRECISION"),
                                   print_);
    if (do_J_) coulomb_ = directj_ ? cuest_split::make_direct(pairs, options_) : df_;
    if (do_K_ && gridk_)
        grid_ = cuest_split::make_grid(pairs, options_, exchange, uses_overlap_fit(options_.get_str("CUEST_K_BUILD")),
                                       print_);
    if (do_K_ && !gridk_) {
        CHECK_CUEST(cuestParametersCreate(CUEST_DFSYMMETRICEXCHANGECOMPUTE_PARAMETERS,
                                          reinterpret_cast<void**>(&cuest_exchange_compute_params_)));

        // Set J & K compute parameters
        CHECK_CUEST(cuestParametersConfigure(
            CUEST_DFSYMMETRICEXCHANGECOMPUTE_PARAMETERS, cuest_exchange_compute_params_,
            CUEST_DFSYMMETRICEXCHANGECOMPUTE_PARAMETERS_INT8_SLICE_COUNT, &dfk_slices_, sizeof(uint64_t)));

        CHECK_CUEST(cuestParametersConfigure(
            CUEST_DFSYMMETRICEXCHANGECOMPUTE_PARAMETERS, cuest_exchange_compute_params_,
            CUEST_DFSYMMETRICEXCHANGECOMPUTE_PARAMETERS_INT8_MODULUS_COUNT, &dfk_moduli_, sizeof(uint64_t)));
    }
    cuest_split::configure_math(options_);
}

void cuESTJK::destroy_cuest_objects() {
    grid_.reset();
    coulomb_.reset();
    df_.reset();
    if (cuest_exchange_compute_params_) {
        CHECK_CUEST(
            cuestParametersDestroy(CUEST_DFSYMMETRICEXCHANGECOMPUTE_PARAMETERS, cuest_exchange_compute_params_));
        cuest_exchange_compute_params_ = nullptr;
    }
}

size_t cuESTJK::memory_estimate() {
    return 0;
}

void cuESTJK::print_header() const {
    if (print_) {
        const bool directj = options_.get_str("CUEST_J_BUILD") == "DIRECT";
        const auto k_build = options_.get_str("CUEST_K_BUILD");
        const bool gridk = k_build != "DF";
        const bool direct_dfj = !directj && (!do_K_ || gridk) && options_.get_bool("CUEST_INTS_DIRECT");
        outfile->Printf("  ==> cuESTJK: GPU-Accelerated J/K Matrices <==\n\n");
        outfile->Printf("    J algorithm:           %11s\n", (directj ? "Direct" : direct_dfj ? "DF (direct)" : "DF"));
        outfile->Printf("    K algorithm:           %11s\n", (uses_overlap_fit(k_build) ? "Grid (fit)" : gridk ? "Grid (raw)" : "DF"));
        outfile->Printf("    J tasked:              %11s\n", (do_J_ ? "Yes" : "No"));
        outfile->Printf("    K tasked:              %11s\n", (do_K_ ? "Yes" : "No"));
        outfile->Printf("    wK tasked:             %11s\n", (do_wK_ ? "Yes" : "No"));
        if (do_wK_) 
        outfile->Printf("    Omega:                 %11.3E\n", omega_);
        outfile->Printf("    Pseudoinverse cutoff:  %11.1E\n", condition_);
        outfile->Printf("    Threshold PQ:          %11.1E\n", pq_threshold_);
        if (gridk) {
            outfile->Printf("    Grid-K scratch budget: %8lld MB\n",
                            static_cast<long long>(options_.get_int("CUEST_GRIDK_WORKSPACE_MB")));
        }
        outfile->Printf("\n");
    }
}

void cuESTJK::compute_JK() {
    cuest_split::configure_math(options_);
    if (gridk_) {
        cuest_split::build(D_ao_, lr_symmetric_, do_J_ ? coulomb_.get() : nullptr, J_ao_,
                           do_K_ ? grid_.get() : nullptr, K_ao_, bench_);
        return;
    }
    using clock = std::chrono::high_resolution_clock;
    auto t_total_start = clock::now();
 
    int nbf = primary_->nbf();
    size_t nbf2_bytes = static_cast<size_t>(nbf) * nbf * sizeof(double);
 
    auto t0 = clock::now();
    double* d_D = nullptr;
    double* d_J = nullptr;
    double* d_K = nullptr;
    double* d_C = nullptr;
 
    cudaMalloc(reinterpret_cast<void**>(&d_D), nbf2_bytes);
    cudaMalloc(reinterpret_cast<void**>(&d_J), nbf2_bytes);
    cudaMalloc(reinterpret_cast<void**>(&d_K), nbf2_bytes);
    auto t_alloc = clock::now();
 
    cuestWorkspaceDescriptor_t* j_temp_desc = (cuestWorkspaceDescriptor_t*) malloc(sizeof(cuestWorkspaceDescriptor_t));
    cuestWorkspaceDescriptor_t* k_temp_desc = (cuestWorkspaceDescriptor_t*) malloc(sizeof(cuestWorkspaceDescriptor_t));

    cuestWorkspaceDescriptor_t* variableBufferSize = (cuestWorkspaceDescriptor_t*) malloc(sizeof(cuestWorkspaceDescriptor_t));
    variableBufferSize->hostBufferSizeInBytes = 0;
    size_t free_bytes = 0, total_bytes = 0;
    variableBufferSize->deviceBufferSizeInBytes =
        cuest_common::device_memory(&free_bytes, &total_bytes)
            ? std::min<size_t>(8000000000ULL, free_bytes / 2)
            : 8000000000ULL;
    
    size_t max_host = 0, max_device = 0;
 
    if (do_J_) {
        coulomb_->query(lr_symmetric_, j_temp_desc, d_D, d_J);
        max_host = std::max(max_host, j_temp_desc->hostBufferSizeInBytes);
        max_device = std::max(max_device, j_temp_desc->deviceBufferSizeInBytes);
    }
 
    if (do_K_) {
        for (size_t N = 0; N < D_ao_.size(); N++) {
            int nocc = C_left_ao_[N]->ncol();
            if (nocc == 0) continue;
 
            CHECK_CUEST(cuestDFSymmetricExchangeComputeWorkspaceQuery(
                cuest_handle,
                df_->plan,
                cuest_exchange_compute_params_,
                variableBufferSize,
                k_temp_desc,
                static_cast<uint64_t>(nocc),
                nullptr,
                d_K));
            max_host = std::max(max_host, k_temp_desc->hostBufferSizeInBytes);
            max_device = std::max(max_device, k_temp_desc->deviceBufferSizeInBytes);
        }
    }
 
    cuestWorkspaceDescriptor_t* total_desc = (cuestWorkspaceDescriptor_t*) malloc(sizeof(cuestWorkspaceDescriptor_t));
    total_desc->hostBufferSizeInBytes = max_host;
    total_desc->deviceBufferSizeInBytes = max_device;
 
    cuestWorkspace_t* temporaryJKWorkspace = cuest_common::allocateWorkspace(total_desc);

    auto t_ws = clock::now();
    double ms_J_compute = 0.0, ms_K_compute = 0.0;
    double ms_memcpy_h2d = 0.0, ms_memcpy_d2h = 0.0;
    double ms_transpose = 0.0;
 
    for (size_t N = 0; N < D_ao_.size(); N++) {
        if (do_J_) {
            auto tc0 = clock::now();
            cudaMemcpy(d_D, D_ao_[N]->get_pointer(), nbf2_bytes, cudaMemcpyHostToDevice);
            auto tc1 = clock::now();
            coulomb_->compute(lr_symmetric_, temporaryJKWorkspace, d_D, d_J);
            cudaDeviceSynchronize();
            auto tc2 = clock::now();
            cudaMemcpy(J_ao_[N]->get_pointer(), d_J, nbf2_bytes, cudaMemcpyDeviceToHost);
            auto tc3 = clock::now();
            ms_memcpy_h2d += std::chrono::duration<double, std::milli>(tc1 - tc0).count();
            ms_J_compute += std::chrono::duration<double, std::milli>(tc2 - tc1).count();
            ms_memcpy_d2h += std::chrono::duration<double, std::milli>(tc3 - tc2).count();
        }
 
        if (do_K_) {
            int nocc = C_left_ao_[N]->ncol();
            if (nocc > 0) {
                size_t c_bytes = static_cast<size_t>(nocc) * nbf * sizeof(double);
 
                auto tt0 = clock::now();
                std::vector<double> C_row_major(nocc * nbf);
                double** Cp = C_left_ao_[N]->pointer();
                for (int i = 0; i < nocc; i++) {
                    for (int mu = 0; mu < nbf; mu++) {
                        C_row_major[i * nbf + mu] = Cp[mu][i];
                    }
                }
                auto tt1 = clock::now();
                ms_transpose += std::chrono::duration<double, std::milli>(tt1 - tt0).count();
 
                cudaFree(d_C);
                cudaMalloc(reinterpret_cast<void**>(&d_C), c_bytes);
 
                auto tk0 = clock::now();
                cudaMemcpy(d_C, C_row_major.data(), c_bytes, cudaMemcpyHostToDevice);
                auto tk1 = clock::now();
 
                CHECK_CUEST(cuestDFSymmetricExchangeCompute(
                    cuest_handle,
                    df_->plan,
                    cuest_exchange_compute_params_,
                    variableBufferSize,
                    temporaryJKWorkspace,
                    static_cast<uint64_t>(nocc),
                    d_C,
                    d_K));
                cudaDeviceSynchronize();
                auto tk2 = clock::now();
 
                cudaMemcpy(K_ao_[N]->get_pointer(), d_K, nbf2_bytes, cudaMemcpyDeviceToHost);
                auto tk3 = clock::now();
 
                ms_memcpy_h2d += std::chrono::duration<double, std::milli>(tk1 - tk0).count();
                ms_K_compute += std::chrono::duration<double, std::milli>(tk2 - tk1).count();
                ms_memcpy_d2h += std::chrono::duration<double, std::milli>(tk3 - tk2).count();
            }
        }
    }
 
    free(j_temp_desc);
    free(k_temp_desc);
    free(total_desc);
    free(variableBufferSize);

    cuest_common::freeWorkspace(temporaryJKWorkspace);

    auto t_free_start = clock::now();
    cudaFree(d_D);
    cudaFree(d_J);
    cudaFree(d_K);
    if (d_C) cudaFree(d_C);
    auto t_free_end = clock::now();
 
    double ms_alloc = std::chrono::duration<double, std::milli>(t_alloc - t0).count();
    double ms_wsquery = std::chrono::duration<double, std::milli>(t_ws - t_alloc).count();
    double ms_free = std::chrono::duration<double, std::milli>(t_free_end - t_free_start).count();
    double ms_total = std::chrono::duration<double, std::milli>(t_free_end - t_total_start).count();
 
    outfile->Printf("    cuESTJK compute_JK: total=%7.2fms | alloc=%5.2fms ws=%5.2fms "
                     "J=%6.2fms K=%6.2fms memcpy(H2D)=%5.2fms memcpy(D2H)=%5.2fms "
                     "transpose=%5.2fms free=%5.2fms\n",
                     ms_total, ms_alloc, ms_wsquery, ms_J_compute, ms_K_compute,
                     ms_memcpy_h2d, ms_memcpy_d2h, ms_transpose, ms_free);
}

void cuESTJK::postiterations() 
{
    destroy_cuest_objects();
}

} // namespace psi

#endif // USING_cuEST
