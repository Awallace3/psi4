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
#include <mutex>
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
    cuest_common::ScopedCudaDevice device(device_id, std::nothrow);
    if (list) cuestAOPairListDestroy(list);
    cuest_common::freeWorkspace(workspace);
}

// The list covers the whole basis unless ``shells`` selects a part of it.
static std::shared_ptr<Pairs> create_pairs(std::shared_ptr<BasisSet> primary, double threshold, int slot,
                                           const std::vector<int>* shells) {
    auto pairs = std::make_shared<Pairs>();
    pairs->threshold = threshold;
    const auto coordinates = primary->molecule()->geometry();
    pairs->geometry.assign(coordinates.pointer()[0], coordinates.pointer()[0] + 3 * coordinates.nrow());
    const auto& geometry = pairs->geometry;
    if (slot == 0) cuest_common::ensure_cuest_initialized();
    const auto& ctx = cuest_common::device_context(slot);
    pairs->slot = slot;
    pairs->device_id = ctx.device_id;
    pairs->handle = ctx.cuest;
    cuest_common::ScopedCudaDevice device(ctx.device_id);
    pairs->primary = primary;
    if (shells) {
        pairs->sub_basis = primary->cuest_sub_basis(slot, *shells);
        pairs->basis = *pairs->sub_basis;
    } else {
        pairs->basis = primary->cuest_basis(slot);
    }
    const auto basis = pairs->basis;
    cuestWorkspaceDescriptor_t persistent{}, temporary{};
    const uint64_t natom = geometry.size() / 3;
    cuestAOPairListParameters_t pair_params;
    CHECK_CUEST(cuestParametersCreate(CUEST_AOPAIRLIST_PARAMETERS, reinterpret_cast<void**>(&pair_params)));

    CHECK_CUEST(cuestAOPairListCreateWorkspaceQuery(pairs->handle, basis, natom,
                                                    geometry.data(), threshold, pair_params, &persistent,
                                                    &temporary, nullptr));

    pairs->workspace = cuest_common::allocateWorkspace(&persistent);
    cuestWorkspace_t* temporaryPairListWorkspace = cuest_common::allocateWorkspace(&temporary);

    CHECK_CUEST(cuestAOPairListCreate(pairs->handle, basis, natom, geometry.data(),
                                      threshold, pair_params, pairs->workspace, temporaryPairListWorkspace,
                                      &pairs->list));

    cuest_common::freeWorkspace(temporaryPairListWorkspace);
    CHECK_CUEST(cuestParametersDestroy(CUEST_AOPAIRLIST_PARAMETERS, pair_params));
    return pairs;
}

std::shared_ptr<Pairs> make_pairs(std::shared_ptr<BasisSet> primary, double threshold, int slot) {
    // The cache never extends the lifetime of a pair list.
    static std::mutex cache_mutex;
    static std::vector<std::weak_ptr<Pairs>> cache;
    const auto coordinates = primary->molecule()->geometry();
    const std::vector<double> geometry(coordinates.pointer()[0], coordinates.pointer()[0] + 3 * coordinates.nrow());
    {
        std::lock_guard<std::mutex> lock(cache_mutex);
        cache.erase(std::remove_if(cache.begin(), cache.end(), [](const auto& entry) { return entry.expired(); }),
                    cache.end());
        for (const auto& entry : cache) {
            const auto pairs = entry.lock();
            if (pairs && pairs->primary == primary && pairs->slot == slot && pairs->threshold == threshold &&
                pairs->geometry == geometry)
                return pairs;
        }
    }
    const auto pairs = create_pairs(primary, threshold, slot, nullptr);
    std::lock_guard<std::mutex> lock(cache_mutex);
    cache.push_back(pairs);
    return pairs;
}

std::shared_ptr<Pairs> make_sub_pairs(std::shared_ptr<BasisSet> primary, double threshold, int slot,
                                      const std::vector<int>& shells) {
    return create_pairs(primary, threshold, slot, &shells);
}

void configure_math(Options& options) {
    cuest_common::configure_math_mode(options.get_bool("CUEST_MIXED_PRECISION"));
}

static size_t gridk_workspace_bytes(Options& options) {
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
        cuest_common::ScopedCudaDevice device(pairs->device_id, std::nothrow);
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
    void query(bool symmetric, cuestWorkspaceDescriptor_t* desc, const double* d, double* g) override {
        CHECK_CUEST(cuestDirectCoulombComputeWorkspaceQuery(pairs->handle, cuest_directj_plan_, cuest_directj_params_,
                                                            desc, 1, d, g));
    }
    void compute(bool symmetric, cuestWorkspace_t* scratch, const double* d, double* g) override {
        // Four-center J sees only the symmetric part of D, so signed and
        // nonsymmetric response densities are passed through unchanged.
        CHECK_CUEST(
            cuestDirectCoulombCompute(pairs->handle, cuest_directj_plan_, cuest_directj_params_, scratch, 1, d, g));
    }
    void initialize(Options& options) {
        cuestDirectIntPlanParameters_t params = nullptr;
        CHECK_CUEST(cuestParametersCreate(CUEST_DIRECTINTPLAN_PARAMETERS, reinterpret_cast<void**>(&params)));
        cuestWorkspaceDescriptor_t persistent{}, temporary{};
        CHECK_CUEST(cuestDirectIntPlanCreateWorkspaceQuery(pairs->handle, pairs->basis, pairs->list,
                                                           params, &persistent, &temporary, nullptr));
        cuest_directj_plan_ws_ = cuest_common::allocateWorkspace(&persistent);
        {
            auto scratch = make_workspace(temporary);
            CHECK_CUEST(cuestDirectIntPlanCreate(pairs->handle, pairs->basis, pairs->list, params,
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
    cuest_common::ScopedCudaDevice device(plan->pairs->device_id);
    plan->initialize(options);
    return plan;
}

struct Grid final : Operation {
    std::shared_ptr<Pairs> pairs;
    // The grid must outlive the Grid-K plan.
    std::shared_ptr<DFTGrid> gridk_grid_;
    cuestGridKIntPlan_t cuest_gridk_plan_ = nullptr;
    cuestGridKSymmetricExchangeComputeParameters_t cuest_gridk_exchange_params_ = nullptr;
    cuestGridKNonsymmetricExchangeComputeParameters_t cuest_gridk_nonsym_exchange_params_ = nullptr;
    cuestWorkspace_t* cuest_gridk_plan_ws_ = nullptr;
    // Grid-K takes its basis, coordinates and AO pairs (and, for the overlap
    // fit, S) from a one-electron plan; it must outlive the Grid-K plan.
    cuestOEIntPlan_t cuest_gridk_oeint_plan_ = nullptr;
    cuestWorkspace_t* cuest_gridk_oeint_plan_ws_ = nullptr;
    cuestWorkspaceDescriptor_t variable{};
    ~Grid() override {
        cuest_common::ScopedCudaDevice device(pairs->device_id, std::nothrow);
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
    void query(bool symmetric, cuestWorkspaceDescriptor_t* desc, const double* d, double* g) override {
        if (symmetric) {
            CHECK_CUEST(cuestGridKSymmetricExchangeComputeWorkspaceQuery(
                pairs->handle, cuest_gridk_plan_, cuest_gridk_exchange_params_, &variable, desc, 1, d, g));
        } else {
            CHECK_CUEST(cuestGridKNonsymmetricExchangeComputeWorkspaceQuery(
                pairs->handle, cuest_gridk_plan_, cuest_gridk_nonsym_exchange_params_, &variable, desc, 1, d, g));
        }
    }
    void compute(bool symmetric, cuestWorkspace_t* scratch, const double* d, double* g) override {
        // Response and SAPT densities are signed and nonsymmetric. Never
        // symmetrize D to reach the cheaper SCF kernel.
        if (symmetric) {
            CHECK_CUEST(cuestGridKSymmetricExchangeCompute(pairs->handle, cuest_gridk_plan_,
                                                           cuest_gridk_exchange_params_, &variable, scratch, 1, d, g));
        } else {
            CHECK_CUEST(cuestGridKNonsymmetricExchangeCompute(
                pairs->handle, cuest_gridk_plan_, cuest_gridk_nonsym_exchange_params_, &variable, scratch, 1, d, g));
        }
    }
    void initialize(Options& options, Exchange exchange, bool fit, int print) {
        variable.deviceBufferSizeInBytes = gridk_workspace_bytes(options);
        if (!(options.get_double("CUEST_GRIDK_COLLOCATION_THRESHOLD") >= 0))
            throw PSIEXCEPTION("CUEST_GRIDK_COLLOCATION_THRESHOLD must be nonnegative.");
        if (fit) {
            auto cutoff = options.get_double("CUEST_GRIDK_FIT_CUTOFF");
            if (!(cutoff > 0 && cutoff < 1)) throw PSIEXCEPTION("CUEST_GRIDK_FIT_CUTOFF must be in (0, 1).");
            if (!(options.get_double("CUEST_GRIDK_FIT_ORTHO_CUTOFF") > 0))
                throw PSIEXCEPTION("CUEST_GRIDK_FIT_ORTHO_CUTOFF must be positive.");
        }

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
            CHECK_CUEST(cuestOEIntPlanCreateWorkspaceQuery(pairs->handle, pairs->basis, pairs->list,
                                                           oe_params, &persistent, &temporary, nullptr));
            cuest_gridk_oeint_plan_ws_ = cuest_common::allocateWorkspace(&persistent);
            auto scratch = make_workspace(temporary);
            CHECK_CUEST(cuestOEIntPlanCreate(pairs->handle, pairs->basis, pairs->list, oe_params,
                                             cuest_gridk_oeint_plan_ws_, scratch.get(), &cuest_gridk_oeint_plan_));
            CHECK_CUEST(cuestParametersDestroy(CUEST_OEINTPLAN_PARAMETERS, oe_params));
        }

        persistent = {};
        temporary = {};
        CHECK_CUEST(cuestGridKIntPlanCreateWorkspaceQuery(pairs->handle, gridk_grid_->cuest_grid(),
                                                          cuest_gridk_oeint_plan_, params, &variable, &persistent,
                                                          &temporary, nullptr));
        cuest_gridk_plan_ws_ = cuest_common::allocateWorkspace(&persistent);
        {
            auto scratch = make_workspace(temporary);
            CHECK_CUEST(cuestGridKIntPlanCreate(pairs->handle, gridk_grid_->cuest_grid(), cuest_gridk_oeint_plan_,
                                                params, &variable, cuest_gridk_plan_ws_, scratch.get(),
                                                &cuest_gridk_plan_));
        }
        if (fit && print) {
            uint64_t nmo = 0;
            double lo = 0.0, hi = 0.0;
            CHECK_CUEST(cuestQuery(pairs->handle, CUEST_GRIDKINTPLAN, cuest_gridk_plan_,
                                   CUEST_GRIDKINTPLAN_FITTING_NUM_MO, &nmo, sizeof(nmo)));
            CHECK_CUEST(cuestQuery(pairs->handle, CUEST_GRIDKINTPLAN, cuest_gridk_plan_,
                                   CUEST_GRIDKINTPLAN_FITTING_MIN_EIGENVALUE, &lo, sizeof(lo)));
            CHECK_CUEST(cuestQuery(pairs->handle, CUEST_GRIDKINTPLAN, cuest_gridk_plan_,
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

std::shared_ptr<Operation> make_grid(std::shared_ptr<Pairs> pairs, std::shared_ptr<DFTGrid> grid, Options& options,
                                     Exchange exchange, bool fit, int print) {
    auto plan = std::make_shared<Grid>();
    plan->pairs = std::move(pairs);
    plan->gridk_grid_ = std::move(grid);
    cuest_common::ScopedCudaDevice device(plan->pairs->device_id);
    plan->initialize(options, exchange, fit, print);
    return plan;
}

/// The exchange quadrature follows the DFT_* grid options. It is a separate GPU-resident grid from any XC grid.
static std::shared_ptr<DFTGrid> exchange_grid(std::shared_ptr<BasisSet> primary, Options& options, int slot,
                                              int shards, uint64_t first_load = 0) {
    return std::make_shared<DFTGrid>(primary->molecule(), primary, options, true, slot, shards, first_load);
}

std::shared_ptr<Operation> make_grid(std::shared_ptr<Pairs> pairs, Options& options, Exchange exchange, bool fit,
                                     int print, int shards) {
    auto grid = exchange_grid(pairs->primary, options, pairs->slot, shards);
    return make_grid(std::move(pairs), std::move(grid), options, exchange, fit, print);
}

void build(const Matrices& densities, bool symmetric, Operation* j, Matrices& coulomb, Operation* k, Matrices& exchange,
           bool bench, int slot) {
    if (densities.empty() || (!j && !k)) return;
    const auto stream = cuest_common::device_context(slot).stream;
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
            check_cuda(cudaStreamSynchronize(stream));
            check_cuda(cudaMemcpy(coulomb[n]->get_pointer(), d_J, bytes, cudaMemcpyDeviceToHost));
        }
        if (k) {
            k->compute(symmetric, scratch.get(), d_D, d_K);
            check_cuda(cudaStreamSynchronize(stream));
            check_cuda(cudaMemcpy(exchange[n]->get_pointer(), d_K, bytes, cudaMemcpyDeviceToHost));
        }
    }
    if (bench)
        outfile->Printf("    cuEST density batch: %zu H2D, %zu bytes per density; shared device scratch %zu bytes\n",
                        densities.size(), bytes, total.deviceBufferSizeInBytes);
}

namespace {
/// Makes an operation on first use, on the thread that drives its device, so that no device holds a plan
/// that it never evaluates.
struct Deferred final : Operation {
    std::function<std::shared_ptr<Operation>()> make;
    std::shared_ptr<Operation> made;
    explicit Deferred(std::function<std::shared_ptr<Operation>()> make) : make(std::move(make)) {}
    Operation& get() {
        if (!made) made = make();
        return *made;
    }
    void query(bool symmetric, cuestWorkspaceDescriptor_t* desc, const double* d, double* g) override {
        get().query(symmetric, desc, d, g);
    }
    void compute(bool symmetric, cuestWorkspace_t* scratch, const double* d, double* g) override {
        get().compute(symmetric, scratch, d, g);
    }
};

/// Device memory that cached three-index integrals may take when DF is used for J alone
size_t df_coulomb_cache(int slot, int count) {
    size_t free_bytes = 0, total_bytes = 0;
    if (!cuest_common::device_memory(&free_bytes, &total_bytes, cuest_common::device_context(slot).device_id)) return 0;
    return free_bytes / (4 * cuest_common::slots_on_device(count));
}
}  // namespace

Component::Component(std::shared_ptr<BasisSet> primary, Options& options, std::string type, bool fit)
    : SplitJK(primary, options), type_(std::move(type)), fit_(fit) {}

uint64_t Component::coulomb_load() const {
    // Per atom, from water clusters of 1152 to 5760 functions in cc-pVDZ on an H200
    return uint64_t(primary_->molecule()->natom()) * (type_ == "DIRECTJ" ? 200 : 50);
}

void Component::initialize(double threshold, std::shared_ptr<BasisSet> aux, Exchange exchange, int print, int count,
                           uint64_t first_load) {
    finalize();
    if (type_ != "DFJ" && type_ != "DIRECTJ" && type_ != "GRIDK")
        throw PSIEXCEPTION("Unknown cuEST component " + type_);
    const auto add = [&](Operations& to, std::function<std::shared_ptr<Operation>()> make) {
        if (count > 1) {
            to.push_back(std::make_shared<Deferred>(std::move(make)));
        } else {
            to.push_back(make());
        }
    };
    const int shards = type_ == "GRIDK" && !fit_ ? std::min(count, primary_->molecule()->natom()) : 1;
    for (int slot = 0; slot < count; ++slot) {
        const auto grid = type_ == "GRIDK" ? exchange_grid(primary_, options_, slot, 1) : nullptr;
        add(ops_, [=]() -> std::shared_ptr<Operation> {
            const auto pairs = make_pairs(primary_, threshold, slot);
            if (type_ == "DIRECTJ") return make_direct(pairs, options_);
            if (type_ == "GRIDK") return make_grid(pairs, grid, options_, exchange, fit_, print);
            // The Coulomb operator does not depend on the functional.
            return make_df(pairs, aux, {1.0, 0.0, 0.0}, options_.get_double("DF_FITTING_CONDITION"), false,
                           df_coulomb_cache(slot, count));
        });
        if (shards > 1 && slot < shards) {
            const auto shard = exchange_grid(primary_, options_, slot, shards, first_load);
            add(raw_shards_, [=] {
                return make_grid(make_pairs(primary_, threshold, slot), shard, options_, exchange, false, print);
            });
        }
    }
}

namespace {
/// Run work on count devices while the calling thread runs host_work.
template <typename Work>
void run_devices(int count, const Work& work, const std::function<void()>& host_work) {
    if (!host_work) {
        cuest_common::parallel_slots(count, work);
    } else if (count > 1) {
        cuest_common::parallel_slots(count, work, host_work);
    } else {
        auto device_work = std::async(std::launch::async, [&] {
            cuest_common::ScopedCudaDevice device(cuest_common::device_context(0).device_id);
            work(0);
        });
        host_work();
        device_work.get();
    }
}
}  // namespace

void build_distributed(const Matrices& densities, bool symmetric, const Operations& j, Matrices& coulomb,
                       const Operations& k, Matrices& exchange, const Operations& raw_shards, bool bench,
                       const std::function<void()>& host_work) {
    const int count = std::max(j.size(), k.size());
    if (densities.empty() || !count) return;
    if (count == 1) {
        run_devices(1, [&](int) {
            build(densities, symmetric, j.empty() ? nullptr : j.front().get(), coulomb,
                  k.empty() ? nullptr : k.front().get(), exchange, bench);
        }, host_work);
        return;
    }
    if (densities.size() == 1) {
        const bool raw = !k.empty() && !raw_shards.empty();
        const int k_slot = !j.empty() && !k.empty() ? 1 : 0;
        const size_t workers = raw ? raw_shards.size() : k_slot + 1;
        // The first device writes its part of K in place.
        Matrices partial;
        if (raw) partial.push_back(exchange.front());
        while (raw && partial.size() < workers) partial.push_back(exchange.front()->clone());
        run_devices(workers, [&](int slot) {
            auto* j_op = !slot && !j.empty() ? j[slot].get() : nullptr;
            auto* k_op = raw ? raw_shards[slot].get() : !k.empty() && slot == k_slot ? k[slot].get() : nullptr;
            Matrices out = raw ? Matrices{partial[slot]} : exchange;
            build(densities, symmetric, j_op, coulomb, k_op, out, false, slot);
        }, host_work);
        for (size_t i = 1; i < partial.size(); ++i) exchange.front()->add(partial[i]);
        return;
    }
    int workers = std::min<size_t>(count, densities.size());
    run_devices(workers, [&](int slot) {
        Matrices d, js, ks;
        for (size_t i = slot; i < densities.size(); i += workers) {
            d.push_back(densities[i]);
            if (!j.empty()) js.push_back(coulomb[i]);
            if (!k.empty()) ks.push_back(exchange[i]);
        }
        build(d, symmetric, j.empty() ? nullptr : j[slot].get(), js, k.empty() ? nullptr : k[slot].get(), ks, false, slot);
    }, host_work);
}

void Component::print_header() const {
    if (type_ == "GRIDK")
        outfile->Printf("    cuEST Grid-K: %s; scratch budget %d MB\n", fit_ ? "overlap fit" : "raw",
                        options_.get_int("CUEST_GRIDK_WORKSPACE_MB"));
}

void Component::build_G_component(Matrices& densities, Matrices& result, std::vector<std::shared_ptr<TwoBodyAOInt>>&) {
    Matrices unused;
    build_distributed(densities, lr_symmetric_, ops_, result, {}, unused, {}, bench_);
}

}  // namespace psi::cuest_split
#endif
