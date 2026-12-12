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

#include "cuESTSplit.h"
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

namespace psi::cuest_split {
namespace {
struct WorkspaceDeleter {
    void operator()(cuestWorkspace_t* ws) const { cuest_common::freeWorkspace(ws); }
};
using Workspace = std::unique_ptr<cuestWorkspace_t, WorkspaceDeleter>;
Workspace make_workspace(const cuestWorkspaceDescriptor_t& desc) {
    return Workspace(cuest_common::allocateWorkspace(&desc));
}
}  // namespace

Pairs::~Pairs() {
    if (list) cuestAOPairListDestroy(list);
    cuest_common::freeWorkspace(workspace);
}

std::shared_ptr<Pairs> make_pairs(std::shared_ptr<BasisSet> primary, double threshold) {
    auto pairs = std::make_shared<Pairs>();
    pairs->primary = primary;
    auto basis = primary->cuest_basis();
    cuestWorkspaceDescriptor_t persistent{}, temporary{};
    auto mol = primary->molecule();
    size_t natom = mol->natom();
    cuestAOPairListParameters_t pair_params;
    CHECK_CUEST(cuestParametersCreate(CUEST_AOPAIRLIST_PARAMETERS, reinterpret_cast<void**>(&pair_params)));

    CHECK_CUEST(cuestAOPairListCreateWorkspaceQuery(cuest_handle, basis, static_cast<uint64_t>(natom),
                                                    mol->geometry().pointer()[0], threshold, pair_params, &persistent,
                                                    &temporary, nullptr));

    pairs->workspace = cuest_common::allocateWorkspace(&persistent);
    cuestWorkspace_t* temporaryPairListWorkspace = cuest_common::allocateWorkspace(&temporary);

    CHECK_CUEST(cuestAOPairListCreate(cuest_handle, basis, static_cast<uint64_t>(natom), mol->geometry().pointer()[0],
                                      threshold, pair_params, pairs->workspace, temporaryPairListWorkspace,
                                      &pairs->list));

    cuest_common::freeWorkspace(temporaryPairListWorkspace);
    CHECK_CUEST(cuestParametersDestroy(CUEST_AOPAIRLIST_PARAMETERS, pair_params));

    return pairs;
}

void configure_math(Options& options) {
    // The handle outlives individual JK objects. Always set both directions:
    // allowing mixed precision must undo native FP64 selected by an earlier build.
    CHECK_CUEST(cuestSetMathMode(
        cuest_handle,
        options.get_bool("CUEST_MIXED_PRECISION") ? CUEST_DEFAULT_MATH_MODE : CUEST_NATIVE_FP64_MATH_MODE));
}

size_t gridk_workspace_bytes(Options& options) {
    const auto mb = options.get_int("CUEST_GRIDK_WORKSPACE_MB");
    if (mb <= 0) throw PSIEXCEPTION("CUEST_GRIDK_WORKSPACE_MB must be positive.");
    return static_cast<size_t>(mb) * size_t(1000000);
}

struct Direct final : Operation {
    std::shared_ptr<Pairs> pairs;
    cuestDirectIntPlan_t cuest_directj_plan_ = nullptr;
    cuestDirectCoulombComputeParameters_t cuest_directj_params_ = nullptr;
    cuestWorkspace_t* cuest_directj_plan_ws_ = nullptr;
    ~Direct() override {
        if (cuest_directj_params_) {
            cuestParametersDestroy(CUEST_DIRECTCOULOMBCOMPUTE_PARAMETERS, cuest_directj_params_);
            cuest_directj_params_ = nullptr;
        }
        if (cuest_directj_plan_) {
            cuestDirectIntPlanDestroy(cuest_directj_plan_);
            cuest_directj_plan_ = nullptr;
        }
        if (cuest_directj_plan_ws_) {
            cuest_common::freeWorkspace(cuest_directj_plan_ws_);
            cuest_directj_plan_ws_ = nullptr;
        }
    }
    size_t device_bytes() const override {
        return cuest_directj_plan_ws_ ? cuest_directj_plan_ws_->deviceBufferSizeInBytes : 0;
    }
    void query(bool symmetric, cuestWorkspaceDescriptor_t* desc, const double* d, double* g) override {
        query_batch(symmetric, 1, desc, d, g);
    }
    void compute(bool symmetric, cuestWorkspace_t* scratch, const double* d, double* g) override {
        compute_batch(symmetric, 1, 0, scratch, d, g);
    }
    void query_batch(bool, size_t count, cuestWorkspaceDescriptor_t* desc, const double* d, double* g) override {
        CHECK_CUEST(cuestDirectCoulombComputeWorkspaceQuery(cuest_handle, cuest_directj_plan_, cuest_directj_params_,
                                                            desc, count, d, g));
    }
    void compute_batch(bool, size_t count, size_t, cuestWorkspace_t* scratch, const double* d, double* g) override {
        // Four-center J sees only the symmetric part of D, so signed and
        // nonsymmetric response densities are passed through unchanged.
        CHECK_CUEST(
            cuestDirectCoulombCompute(cuest_handle, cuest_directj_plan_, cuest_directj_params_, scratch, count, d, g));
    }
    void initialize(Options& options) {
        cuestDirectIntPlanParameters_t params = nullptr;
        CHECK_CUEST(cuestParametersCreate(CUEST_DIRECTINTPLAN_PARAMETERS, reinterpret_cast<void**>(&params)));
        cuestWorkspaceDescriptor_t persistent{}, temporary{};
        CHECK_CUEST(cuestDirectIntPlanCreateWorkspaceQuery(cuest_handle, pairs->primary->cuest_basis(), pairs->list,
                                                           params, &persistent, &temporary, nullptr));
        cuest_directj_plan_ws_ = cuest_common::allocateWorkspace(&persistent);
        {
            auto scratch = make_workspace(temporary);
            CHECK_CUEST(cuestDirectIntPlanCreate(cuest_handle, pairs->primary->cuest_basis(), pairs->list, params,
                                                 cuest_directj_plan_ws_, scratch.get(), &cuest_directj_plan_));
        }
        CHECK_CUEST(cuestParametersDestroy(CUEST_DIRECTINTPLAN_PARAMETERS, params));

        CHECK_CUEST(cuestParametersCreate(CUEST_DIRECTCOULOMBCOMPUTE_PARAMETERS,
                                          reinterpret_cast<void**>(&cuest_directj_params_)));
        // AUTO leaves the policy unset so the SDK chooses.
        const auto jit_policy = options.get_str("SCF_SUBTYPE");
        if (jit_policy == "JIT_ON" || jit_policy == "JIT_OFF") {
            const cuestJITUsageMode_t jit = jit_policy == "JIT_ON" ? CUEST_JIT_USAGE_MODE_ON : CUEST_JIT_USAGE_MODE_OFF;
            CHECK_CUEST(cuestParametersConfigure(CUEST_DIRECTCOULOMBCOMPUTE_PARAMETERS, cuest_directj_params_,
                                                 CUEST_DIRECTCOULOMBCOMPUTE_PARAMETERS_JIT_USAGE_MODE, &jit,
                                                 sizeof(jit)));
        }
        const double threshold = options["CUEST_DIRECTJ_DENSITY_THRESHOLD"].has_changed()
                                     ? options.get_double("CUEST_DIRECTJ_DENSITY_THRESHOLD")
                                     : options.get_double("INTS_TOLERANCE");
        if (!(threshold >= 0)) throw PSIEXCEPTION("CUEST_DIRECTJ_DENSITY_THRESHOLD must be nonnegative.");
        CHECK_CUEST(cuestParametersConfigure(CUEST_DIRECTCOULOMBCOMPUTE_PARAMETERS, cuest_directj_params_,
                                             CUEST_DIRECTCOULOMBCOMPUTE_PARAMETERS_DENSITY_SCHWARZ_THRESHOLD,
                                             &threshold, sizeof(double)));
    }
};

std::shared_ptr<Operation> make_direct(std::shared_ptr<Pairs> pairs, Options& options) {
    auto plan = std::make_shared<Direct>();
    plan->pairs = std::move(pairs);
    plan->initialize(options);
    return plan;
}

struct Grid final : Operation {
    std::shared_ptr<Pairs> pairs;
    // The grid must outlive the Grid-K plan.
    std::unique_ptr<DFTGrid> gridk_grid_;
    cuestGridKIntPlan_t cuest_gridk_plan_ = nullptr;
    cuestGridKSymmetricExchangeComputeParameters_t cuest_gridk_exchange_params_ = nullptr;
    cuestGridKNonsymmetricExchangeComputeParameters_t cuest_gridk_nonsym_exchange_params_ = nullptr;
    cuestWorkspace_t* cuest_gridk_plan_ws_ = nullptr;
    // Grid-K takes its basis, coordinates and AO pairs (and, for the overlap
    // fit, S) from a one-electron plan; it must outlive the Grid-K plan.
    cuestOEIntPlan_t cuest_gridk_oeint_plan_ = nullptr;
    cuestWorkspace_t* cuest_gridk_oeint_plan_ws_ = nullptr;
    cuestWorkspaceDescriptor_t variable{};
    Options* options_ = nullptr;
    ~Grid() override {
        if (cuest_gridk_exchange_params_) {
            cuestParametersDestroy(CUEST_GRIDKSYMMETRICEXCHANGECOMPUTE_PARAMETERS, cuest_gridk_exchange_params_);
            cuest_gridk_exchange_params_ = nullptr;
        }
        if (cuest_gridk_nonsym_exchange_params_) {
            cuestParametersDestroy(CUEST_GRIDKNONSYMMETRICEXCHANGECOMPUTE_PARAMETERS,
                                   cuest_gridk_nonsym_exchange_params_);
            cuest_gridk_nonsym_exchange_params_ = nullptr;
        }
        if (cuest_gridk_plan_) {
            cuestGridKIntPlanDestroy(cuest_gridk_plan_);
            cuest_gridk_plan_ = nullptr;
        }
        if (cuest_gridk_plan_ws_) {
            cuest_common::freeWorkspace(cuest_gridk_plan_ws_);
            cuest_gridk_plan_ws_ = nullptr;
        }
        if (cuest_gridk_oeint_plan_) {
            cuestOEIntPlanDestroy(cuest_gridk_oeint_plan_);
            cuest_gridk_oeint_plan_ = nullptr;
        }
        if (cuest_gridk_oeint_plan_ws_) {
            cuest_common::freeWorkspace(cuest_gridk_oeint_plan_ws_);
            cuest_gridk_oeint_plan_ws_ = nullptr;
        }
        gridk_grid_.reset();  // only after the plan that references it
    }
    size_t device_bytes() const override {
        return (cuest_gridk_plan_ws_ ? cuest_gridk_plan_ws_->deviceBufferSizeInBytes : 0) +
               (cuest_gridk_oeint_plan_ws_ ? cuest_gridk_oeint_plan_ws_->deviceBufferSizeInBytes : 0);
    }
    void query(bool symmetric, cuestWorkspaceDescriptor_t* desc, const double* d, double* g) override {
        query_batch(symmetric, 1, desc, d, g);
    }
    void compute(bool symmetric, cuestWorkspace_t* scratch, const double* d, double* g) override {
        compute_batch(symmetric, 1, 0, scratch, d, g);
    }
    void query_batch(bool symmetric, size_t count, cuestWorkspaceDescriptor_t* desc, const double* d,
                     double* g) override {
        variable.deviceBufferSizeInBytes = gridk_workspace_bytes(*options_);
        if (symmetric) {
            CHECK_CUEST(cuestGridKSymmetricExchangeComputeWorkspaceQuery(
                cuest_handle, cuest_gridk_plan_, cuest_gridk_exchange_params_, &variable, desc, count, d, g));
        } else {
            CHECK_CUEST(cuestGridKNonsymmetricExchangeComputeWorkspaceQuery(
                cuest_handle, cuest_gridk_plan_, cuest_gridk_nonsym_exchange_params_, &variable, desc, count, d, g));
        }
    }
    void compute_batch(bool symmetric, size_t count, size_t, cuestWorkspace_t* scratch, const double* d,
                       double* g) override {
        variable.deviceBufferSizeInBytes = gridk_workspace_bytes(*options_);
        // Response and SAPT densities are signed and nonsymmetric. Never
        // symmetrize D to reach the cheaper SCF kernel.
        if (symmetric) {
            CHECK_CUEST(cuestGridKSymmetricExchangeCompute(cuest_handle, cuest_gridk_plan_,
                                                           cuest_gridk_exchange_params_, &variable, scratch, count, d,
                                                           g));
        } else {
            CHECK_CUEST(cuestGridKNonsymmetricExchangeCompute(
                cuest_handle, cuest_gridk_plan_, cuest_gridk_nonsym_exchange_params_, &variable, scratch, count, d, g));
        }
    }
    void initialize(Options& options, Exchange exchange, bool fit, int print) {
        options_ = &options;
        variable.deviceBufferSizeInBytes = gridk_workspace_bytes(options);
        if (!(options.get_double("CUEST_GRIDK_COLLOCATION_THRESHOLD") >= 0))
            throw PSIEXCEPTION("CUEST_GRIDK_COLLOCATION_THRESHOLD must be nonnegative.");
        if (fit) {
            auto cutoff = options.get_double("CUEST_GRIDK_FIT_CUTOFF");
            if (!(cutoff > 0 && cutoff < 1)) throw PSIEXCEPTION("CUEST_GRIDK_FIT_CUTOFF must be in (0, 1).");
            if (!(options.get_double("CUEST_GRIDK_FIT_ORTHO_CUTOFF") > 0))
                throw PSIEXCEPTION("CUEST_GRIDK_FIT_ORTHO_CUTOFF must be positive.");
        }
        // The exchange quadrature follows the DFT_* grid options; it is a separate
        // GPU-resident grid from any XC grid.
        gridk_grid_ = std::make_unique<DFTGrid>(pairs->primary->molecule(), pairs->primary, options, true);

        // Same operator convention as the DF plan: alpha / r + beta erf(omega r) / r.
        // A non-LRC functional still carries x_beta = 1 with omega = 0; do not hand
        // cuEST a long-range fraction without a range-separation parameter.
        double alpha = exchange.alpha;
        double beta = (exchange.omega == 0.0) ? 0.0 : exchange.beta;
        double omega = (beta == 0.0 && std::isfinite(exchange.omega)) ? 0.0 : exchange.omega;

        cuestGridKIntPlanParameters_t params = nullptr;
        CHECK_CUEST(cuestParametersCreate(CUEST_GRIDKINTPLAN_PARAMETERS, reinterpret_cast<void**>(&params)));
        const double collocation = options.get_double("CUEST_GRIDK_COLLOCATION_THRESHOLD");
        CHECK_CUEST(cuestParametersConfigure(CUEST_GRIDKINTPLAN_PARAMETERS, params,
                                             CUEST_GRIDKINTPLAN_PARAMETERS_THRESHOLD_COLLOCATION, &collocation,
                                             sizeof(double)));
        CHECK_CUEST(cuestParametersConfigure(CUEST_GRIDKINTPLAN_PARAMETERS, params,
                                             CUEST_GRIDKINTPLAN_PARAMETERS_EXCHANGE_FRACTION, &alpha, sizeof(double)));
        CHECK_CUEST(cuestParametersConfigure(CUEST_GRIDKINTPLAN_PARAMETERS, params,
                                             CUEST_GRIDKINTPLAN_PARAMETERS_LRC_EXCHANGE_FRACTION, &beta,
                                             sizeof(double)));
        CHECK_CUEST(cuestParametersConfigure(CUEST_GRIDKINTPLAN_PARAMETERS, params,
                                             CUEST_GRIDKINTPLAN_PARAMETERS_LRC_EXCHANGE_OMEGA, &omega, sizeof(double)));

        // Overlap fit: dress the collocation so the quadrature reproduces the
        // analytic overlap on the retained subspace, removing most of the grid error.
        if (fit) {
            const cuestGridKIntPlanParametersFittingAlgorithm_t algorithm =
                CUEST_GRIDKINTPLAN_PARAMETERS_FITTING_ALGORITHM_OVERLAP_SYMMETRIC;
            const double ortho_cutoff = options.get_double("CUEST_GRIDK_FIT_ORTHO_CUTOFF");
            const double fit_cutoff = options.get_double("CUEST_GRIDK_FIT_CUTOFF");
            CHECK_CUEST(cuestParametersConfigure(CUEST_GRIDKINTPLAN_PARAMETERS, params,
                                                 CUEST_GRIDKINTPLAN_PARAMETERS_FITTING_ALGORITHM, &algorithm,
                                                 sizeof(algorithm)));
            CHECK_CUEST(cuestParametersConfigure(CUEST_GRIDKINTPLAN_PARAMETERS, params,
                                                 CUEST_GRIDKINTPLAN_PARAMETERS_FITTING_ORTHOGONALIZATION_CUTOFF,
                                                 &ortho_cutoff, sizeof(double)));
            CHECK_CUEST(cuestParametersConfigure(CUEST_GRIDKINTPLAN_PARAMETERS, params,
                                                 CUEST_GRIDKINTPLAN_PARAMETERS_FITTING_CUTOFF, &fit_cutoff,
                                                 sizeof(double)));
        }

        cuestWorkspaceDescriptor_t persistent{}, temporary{};
        {
            cuestOEIntPlanParameters_t oe_params = nullptr;
            CHECK_CUEST(cuestParametersCreate(CUEST_OEINTPLAN_PARAMETERS, reinterpret_cast<void**>(&oe_params)));
            CHECK_CUEST(cuestOEIntPlanCreateWorkspaceQuery(cuest_handle, pairs->primary->cuest_basis(), pairs->list,
                                                           oe_params, &persistent, &temporary, nullptr));
            cuest_gridk_oeint_plan_ws_ = cuest_common::allocateWorkspace(&persistent);
            auto scratch = make_workspace(temporary);
            CHECK_CUEST(cuestOEIntPlanCreate(cuest_handle, pairs->primary->cuest_basis(), pairs->list, oe_params,
                                             cuest_gridk_oeint_plan_ws_, scratch.get(), &cuest_gridk_oeint_plan_));
            CHECK_CUEST(cuestParametersDestroy(CUEST_OEINTPLAN_PARAMETERS, oe_params));
        }

        persistent = {};
        temporary = {};
        CHECK_CUEST(cuestGridKIntPlanCreateWorkspaceQuery(cuest_handle, gridk_grid_->cuest_grid(),
                                                          cuest_gridk_oeint_plan_, params, &variable, &persistent,
                                                          &temporary, nullptr));
        cuest_gridk_plan_ws_ = cuest_common::allocateWorkspace(&persistent);
        {
            auto scratch = make_workspace(temporary);
            CHECK_CUEST(cuestGridKIntPlanCreate(cuest_handle, gridk_grid_->cuest_grid(), cuest_gridk_oeint_plan_,
                                                params, &variable, cuest_gridk_plan_ws_, scratch.get(),
                                                &cuest_gridk_plan_));
        }
        if (fit && print) {
            uint64_t nmo = 0;
            double lo = 0.0, hi = 0.0;
            CHECK_CUEST(cuestQuery(cuest_handle, CUEST_GRIDKINTPLAN, cuest_gridk_plan_,
                                   CUEST_GRIDKINTPLAN_FITTING_NUM_MO, &nmo, sizeof(nmo)));
            CHECK_CUEST(cuestQuery(cuest_handle, CUEST_GRIDKINTPLAN, cuest_gridk_plan_,
                                   CUEST_GRIDKINTPLAN_FITTING_MIN_EIGENVALUE, &lo, sizeof(lo)));
            CHECK_CUEST(cuestQuery(cuest_handle, CUEST_GRIDKINTPLAN, cuest_gridk_plan_,
                                   CUEST_GRIDKINTPLAN_FITTING_MAX_EIGENVALUE, &hi, sizeof(hi)));
            outfile->Printf(
                "    Grid-K overlap fit: %llu of %d functions retained, quadrature overlap eigenvalues [%.3e, "
                "%.3e]\n\n",
                static_cast<unsigned long long>(nmo), pairs->primary->nbf(), lo, hi);
        }
        CHECK_CUEST(cuestParametersDestroy(CUEST_GRIDKINTPLAN_PARAMETERS, params));
        CHECK_CUEST(cuestParametersCreate(CUEST_GRIDKSYMMETRICEXCHANGECOMPUTE_PARAMETERS,
                                          reinterpret_cast<void**>(&cuest_gridk_exchange_params_)));
        CHECK_CUEST(cuestParametersCreate(CUEST_GRIDKNONSYMMETRICEXCHANGECOMPUTE_PARAMETERS,
                                          reinterpret_cast<void**>(&cuest_gridk_nonsym_exchange_params_)));
    }
};

std::shared_ptr<Operation> make_grid(std::shared_ptr<Pairs> pairs, Options& options, Exchange exchange, bool fit,
                                     int print) {
    auto plan = std::make_shared<Grid>();
    plan->pairs = std::move(pairs);
    plan->initialize(options, exchange, fit, print);
    return plan;
}

void build(const Matrices& densities, bool symmetric, Operation* j, Matrices& coulomb, Operation* k, Matrices& exchange,
           bool bench) {
    if (densities.empty() || (!j && !k)) return;
    const size_t nbf = densities.front()->nrow();
    const size_t bytes = nbf * nbf * sizeof(double);
    const auto check_cuda = [](cudaError_t status) {
        if (status != cudaSuccess)
            throw PSIEXCEPTION(std::string("cuESTJK Grid-K CUDA error: ") + cudaGetErrorString(status));
    };

    // Grid-K consumes the AO density, not orbital factors, so one staging
    // buffer per matrix serves any number of densities, symmetric or not.
    cuestWorkspaceDescriptor_t matrix{};
    matrix.deviceBufferSizeInBytes = bytes;
    auto density = make_workspace(matrix);
    auto j_buffer = j ? make_workspace(matrix) : Workspace{};
    auto k_buffer = k ? make_workspace(matrix) : Workspace{};
    auto d_D = reinterpret_cast<double*>(density->deviceBuffer);
    auto d_J = j ? reinterpret_cast<double*>(j_buffer->deviceBuffer) : nullptr;
    auto d_K = k ? reinterpret_cast<double*>(k_buffer->deviceBuffer) : nullptr;

    cuestWorkspaceDescriptor_t j_desc{}, k_desc{}, total{};
    if (j) j->query(symmetric, &j_desc, d_D, d_J);
    if (k) k->query(symmetric, &k_desc, d_D, d_K);
    total.deviceBufferSizeInBytes = std::max(j_desc.deviceBufferSizeInBytes, k_desc.deviceBufferSizeInBytes);
    total.hostBufferSizeInBytes = std::max(j_desc.hostBufferSizeInBytes, k_desc.hostBufferSizeInBytes);
    auto scratch = make_workspace(total);

    for (size_t n = 0; n < densities.size(); ++n) {
        check_cuda(cudaMemcpy(d_D, densities[n]->get_pointer(), bytes, cudaMemcpyHostToDevice));
        if (j) {
            j->compute(symmetric, scratch.get(), d_D, d_J);
            check_cuda(cudaDeviceSynchronize());
            check_cuda(cudaMemcpy(coulomb[n]->get_pointer(), d_J, bytes, cudaMemcpyDeviceToHost));
        }
        if (k) {
            k->compute(symmetric, scratch.get(), d_D, d_K);
            check_cuda(cudaDeviceSynchronize());
            check_cuda(cudaMemcpy(exchange[n]->get_pointer(), d_K, bytes, cudaMemcpyDeviceToHost));
        }
    }
    // Surface asynchronous kernel errors before the buffers are released.
    check_cuda(cudaDeviceSynchronize());
    if (bench)
        outfile->Printf("    cuEST density batch: %zu H2D, %zu bytes per density; shared device scratch %zu bytes\n",
                        densities.size(), bytes, total.deviceBufferSizeInBytes);
}

Component::Component(std::shared_ptr<BasisSet> primary, Options& options, std::string type, bool fit)
    : SplitJK(primary, options), type_(std::move(type)), fit_(fit) {}

void Component::initialize(std::shared_ptr<Pairs> pairs, std::shared_ptr<BasisSet> aux, Exchange exchange, int print) {
    if (type_ == "DFJ")
        op_ = make_df(pairs, aux, exchange,
                      DFOptions{options_.get_double("DF_FITTING_CONDITION"), false,
                                options_.get_bool("CUEST_MIXED_PRECISION"), false});
    else if (type_ == "DIRECTJ")
        op_ = make_direct(pairs, options_);
    else if (type_ == "GRIDK")
        op_ = make_grid(pairs, options_, exchange, fit_, print);
    else
        throw PSIEXCEPTION("Unknown cuEST component " + type_);
}

Operation* Component::operation() const {
    if (!op_) throw PSIEXCEPTION(type_ + " was not initialized for this task.");
    return op_.get();
}

void Component::print_header() const {
    if (type_ == "GRIDK")
        outfile->Printf("    cuEST Grid-K: %s; scratch budget %d MB\n", fit_ ? "overlap fit" : "raw",
                        options_.get_int("CUEST_GRIDK_WORKSPACE_MB"));
}

void Component::build_G_component(Matrices& densities, Matrices& result, std::vector<std::shared_ptr<TwoBodyAOInt>>&) {
    Matrices unused;
    build(densities, lr_symmetric_, operation(), result, nullptr, unused, bench_);
}

}  // namespace psi::cuest_split
#endif
