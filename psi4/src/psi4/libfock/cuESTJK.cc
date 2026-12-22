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
#include "cuest_response_profile.h"

#include "psi4/libfock/cubature.h"
#include "psi4/libmints/molecule.h"
#include "psi4/libmints/matrix.h"
#include "psi4/libmints/integral.h"
#include "psi4/libpsi4util/PsiOutStream.h"
#include "psi4/libpsi4util/process.h"
#include "psi4/libpsi4util/exception.h"
#include "psi4/liboptions/liboptions.h"
#include "psi4/libqt/qt.h"
#include "psi4/psi4-dec.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <vector>

#include <cublas_v2.h>
#include <cusolverDn.h>

extern cublasHandle_t cublas_handle;

namespace psi {

namespace {

bool uses_overlap_fit(const std::string& k_build) {
    return k_build == "GRID" || k_build == "GRID_FIT";
}

bool has_auxiliary_basis(const std::shared_ptr<BasisSet>& auxiliary) {
    return auxiliary && auxiliary->name() != "(Empty Basis Set)" && auxiliary->molecule();
}

// Initial construction only: building a second basis can symmetrize the shared
// molecule again, moving a coordinate by a few ULPs while the first basis owns
// its original snapshot. Later shell and non-C1 frame dependency keys remain exact.
bool initial_shell_coordinate_matches(double actual, double expected) {
    if (!std::isfinite(actual) || !std::isfinite(expected)) return false;
    const double scale = std::max(1.0, std::max(std::abs(actual), std::abs(expected)));
    return std::abs(actual - expected) <= 1.e-13 * scale;
}

bool release_plan_workspace(cuestWorkspace_t* ws) noexcept {
    if (!ws) return true;
    bool ok = true;
    if (ws->deviceBuffer) ok = cudaFree(reinterpret_cast<void*>(ws->deviceBuffer)) == cudaSuccess;
    if (ws->hostBuffer) std::free(reinterpret_cast<void*>(ws->hostBuffer));
    std::free(ws);
    return ok;
}

struct PlanWorkspaceDeleter {
    void operator()(cuestWorkspace_t* ws) const noexcept { release_plan_workspace(ws); }
};
using PlanWorkspace = std::unique_ptr<cuestWorkspace_t, PlanWorkspaceDeleter>;

PlanWorkspace plan_workspace(const cuestWorkspaceDescriptor_t& desc) {
    PlanWorkspace ws(static_cast<cuestWorkspace_t*>(std::calloc(1, sizeof(cuestWorkspace_t))));
    if (!ws) throw std::bad_alloc();
    ws->hostBufferSizeInBytes = desc.hostBufferSizeInBytes;
    ws->deviceBufferSizeInBytes = desc.deviceBufferSizeInBytes;
    if (desc.hostBufferSizeInBytes) {
        ws->hostBuffer = reinterpret_cast<uintptr_t>(std::malloc(desc.hostBufferSizeInBytes));
        if (!ws->hostBuffer) throw std::bad_alloc();
    }
    if (desc.deviceBufferSizeInBytes) {
        void* device = nullptr;
        const auto status = cudaMalloc(&device, desc.deviceBufferSizeInBytes);
        if (status != cudaSuccess) {
            size_t free_bytes = 0, total_bytes = 0;
            const bool known = cuest_common::device_memory(&free_bytes, &total_bytes);
            std::string message = "cuESTJK workspace allocation of " +
                                  std::to_string(desc.deviceBufferSizeInBytes) + " device bytes failed: " +
                                  cudaGetErrorString(status);
            if (known) message += " (" + std::to_string(free_bytes) + " of " +
                                  std::to_string(total_bytes) + " device bytes free)";
            throw PSIEXCEPTION(message);
        }
        ws->deviceBuffer = reinterpret_cast<uintptr_t>(device);
    }
    return ws;
}

template <typename T>
class PlanParameters {
    decltype(CUEST_AOPAIRLIST_PARAMETERS) kind_;
    T value_ = nullptr;
   public:
    explicit PlanParameters(decltype(CUEST_AOPAIRLIST_PARAMETERS) kind) : kind_(kind) {
        const auto status = cuestParametersCreate(kind_, reinterpret_cast<void**>(&value_));
        if (status != CUEST_STATUS_SUCCESS) {
            if (value_) cuestParametersDestroy(kind_, value_);
            CHECK_CUEST(status);
        }
    }
    ~PlanParameters() noexcept { if (value_) cuestParametersDestroy(kind_, value_); }
    PlanParameters(const PlanParameters&) = delete;
    PlanParameters& operator=(const PlanParameters&) = delete;
    T get() const { return value_; }
    void close() {
        if (value_) CHECK_CUEST(cuestParametersDestroy(kind_, value_));
        value_ = nullptr;
    }
};

template <typename T>
void key_value(std::string& key, const T& value) {
    key.append(reinterpret_cast<const char*>(&value), sizeof(value));
}

void key_string(std::string& key, const std::string& value) {
    key_value(key, value.size());
    key.append(value);
}

void key_double(std::string& key, double value) {
    if (!std::isfinite(value)) throw PSIEXCEPTION("cuESTJK plan dependencies must be finite.");
    key_value(key, value);
}

std::string shell_centers_key(const std::shared_ptr<BasisSet>& primary,
                              const std::shared_ptr<BasisSet>& auxiliary) {
    std::string key;
    for (const auto& basis : {primary, auxiliary}) {
        if (!has_auxiliary_basis(basis)) continue;
        key_value(key, basis->nshell());
        for (int s = 0; s < basis->nshell(); ++s)
            for (int k = 0; k < 3; ++k) key_double(key, basis->shell(s).coord(k));
    }
    return key;
}

std::string molecular_frame_key(const std::shared_ptr<BasisSet>& primary,
                                const std::shared_ptr<BasisSet>& auxiliary) {
    std::string key;
    for (const auto& basis : {primary, auxiliary}) {
        if (!has_auxiliary_basis(basis)) continue;
        const auto mol = basis->molecule();
        const auto xyz = mol->geometry();
        key_value(key, mol->natom());
        for (int a = 0; a < mol->natom(); ++a)
            for (int k = 0; k < 3; ++k) key_double(key, xyz.get(a, k));
    }
    return key;
}

void basis_key(std::string& key, const std::shared_ptr<BasisSet>& basis, bool include_charges = true) {
    if (!has_auxiliary_basis(basis)) return;
    const auto mol = basis->molecule();
    key_value(key, mol->natom());
    key_value(key, basis->nbf());
    key_value(key, basis->nshell());
    key_value(key, basis->has_puream());
    const auto xyz = mol->geometry();
    for (int a = 0; a < mol->natom(); ++a) {
        if (include_charges) {
            key_double(key, mol->Z(a));
            key_value(key, mol->true_atomic_number(a));
        }
        for (int k = 0; k < 3; ++k) key_double(key, xyz.get(a, k));
        key_value(key, basis->nshell_on_center(a));
        for (int q = 0; q < basis->nshell_on_center(a); ++q) {
            const int s = basis->shell_on_center(a, q);
            const auto& shell = basis->shell(s);
            key_value(key, s);
            key_value(key, shell.am());
            key_value(key, shell.is_pure());
            key_value(key, shell.nprimitive());
            for (int p = 0; p < shell.nprimitive(); ++p) {
                key_double(key, shell.exps()[p]);
                key_double(key, shell.coefs()[p]);
            }
        }
    }
}

}  // namespace

cuest_split::DFPlan::~DFPlan() {
    if (params) cuestParametersDestroy(CUEST_DFCOULOMBCOMPUTE_PARAMETERS, params);
    if (plan) cuestDFIntPlanDestroy(plan);
    cuest_common::freeWorkspace(workspace);
}

namespace {
void configure_dfint_params(cuestDFIntPlanParameters_t params, const cuest_split::Exchange& exchange,
                            const cuest_split::DFOptions& df_opts) {
    if (df_opts.integral_direct) {
#if CUEST_VERSION >= 300
        const int32_t direct = 1;
        CHECK_CUEST(cuestParametersConfigure(CUEST_DFINTPLAN_PARAMETERS, params,
                                             CUEST_DFINTPLAN_PARAMETERS_THREE_INDEX_INTEGRAL_DIRECT, &direct,
                                             sizeof(direct)));
#else
        throw PSIEXCEPTION("CUEST_DF_INTEGRAL_DIRECT requires cuEST 0.3 or later.");
#endif
    }

    // Match DFHelper's conditioned metric power, including its relative
    // eigenvalue cutoff. SDK defaults (QR and 1e-12) do not implement
    // DF_FITTING_CONDITION and can retain different auxiliary modes.
    const int32_t relative_conditioning = 1;
    const auto fitting_algorithm = CUEST_DFINTPLAN_PARAMETERS_FITTING_ALGORITHM_MATRIXPOWER;
    CHECK_CUEST(cuestParametersConfigure(CUEST_DFINTPLAN_PARAMETERS, params,
                                         CUEST_DFINTPLAN_PARAMETERS_FITTING_CUTOFF, &df_opts.condition,
                                         sizeof(df_opts.condition)));
    CHECK_CUEST(cuestParametersConfigure(CUEST_DFINTPLAN_PARAMETERS, params,
                                         CUEST_DFINTPLAN_PARAMETERS_FITTING_RELATIVE_CONDITIONING,
                                         &relative_conditioning, sizeof(relative_conditioning)));
    CHECK_CUEST(cuestParametersConfigure(CUEST_DFINTPLAN_PARAMETERS, params,
                                         CUEST_DFINTPLAN_PARAMETERS_FITTING_ALGORITHM, &fitting_algorithm,
                                         sizeof(fitting_algorithm)));

    // Psi4 and cuEST both represent exact exchange as alpha / r + beta erf(omega r) / r.
    // Guard degenerate combinations (omega == 0 with nonzero beta, or beta == 0 with nonzero
    // omega): passing a nonzero LRC parameter into cuEST activates its LRC DF path even though
    // beta * erf(omega r) / r == 0, introducing non-deterministic Coulomb noise on non-LRC plans.
    double exchange_fraction = exchange.alpha;
    double lrc_exchange_fraction = (exchange.omega == 0.0) ? 0.0 : exchange.beta;
    double lr_exchange_omega = (lrc_exchange_fraction == 0.0 && std::isfinite(exchange.omega)) ? 0.0 : exchange.omega;

    CHECK_CUEST(cuestParametersConfigure(CUEST_DFINTPLAN_PARAMETERS, params,
                                         CUEST_DFINTPLAN_PARAMETERS_EXCHANGE_FRACTION, &exchange_fraction,
                                         sizeof(double)));
    CHECK_CUEST(cuestParametersConfigure(CUEST_DFINTPLAN_PARAMETERS, params,
                                         CUEST_DFINTPLAN_PARAMETERS_LRC_EXCHANGE_FRACTION, &lrc_exchange_fraction,
                                         sizeof(double)));
    CHECK_CUEST(cuestParametersConfigure(CUEST_DFINTPLAN_PARAMETERS, params,
                                         CUEST_DFINTPLAN_PARAMETERS_LRC_EXCHANGE_OMEGA, &lr_exchange_omega,
                                         sizeof(double)));
#ifdef PSI_CUEST_HAS_DF_EMULATION_MODE
    if (!df_opts.mixed_precision) {
        const auto emulation_mode = CUEST_EMULATION_USAGE_MODE_OFF;
        CHECK_CUEST(cuestParametersConfigure(
            CUEST_DFINTPLAN_PARAMETERS, params,
            CUEST_DFINTPLAN_PARAMETERS_DETAIL_THREE_INDEX_FITTING_FIXEDPOINT_EMULATION_USAGE_MODE,
            &emulation_mode, sizeof(emulation_mode)));
    }
#endif
}
}  // namespace

void cuest_split::query_df_workspace(const std::shared_ptr<Pairs>& pairs, const std::shared_ptr<BasisSet>& auxiliary,
                                     Exchange exchange, DFOptions df_opts, cuestWorkspaceDescriptor_t* persistent,
                                     cuestWorkspaceDescriptor_t* temporary) {
    if (!auxiliary || auxiliary->name() == "(Empty Basis Set)")
        throw PSIEXCEPTION("cuEST DF requires an auxiliary basis.");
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
    PlanParameters<cuestDFIntPlanParameters_t> dfint_params(CUEST_DFINTPLAN_PARAMETERS);
    configure_dfint_params(dfint_params.get(), exchange, df_opts);
    CHECK_CUEST(cuestDFIntPlanCreateWorkspaceQuery(cuest_handle, primary_basis, auxiliary_basis, pairs->list,
                                                   dfint_params.get(), persistent, temporary, nullptr));
    dfint_params.close();
}

std::shared_ptr<cuest_split::DFPlan> cuest_split::make_df(std::shared_ptr<Pairs> pairs,
                                                          std::shared_ptr<BasisSet> auxiliary, Exchange exchange,
                                                          DFOptions df_opts) {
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
    PlanParameters<cuestDFIntPlanParameters_t> dfint_params(CUEST_DFINTPLAN_PARAMETERS);
    configure_dfint_params(dfint_params.get(), exchange, df_opts);

    CHECK_CUEST(cuestDFIntPlanCreateWorkspaceQuery(cuest_handle, primary_basis, auxiliary_basis, pairs->list,
                                                   dfint_params.get(), &persistent, &temporary, nullptr));

    if (df_opts.log_plan_bytes) {
        outfile->Printf("    cuEST DF plan (%s): persistent %zu bytes, creation scratch %zu bytes\n",
                        df_opts.integral_direct ? "integral-direct" : "cached",
                        static_cast<size_t>(persistent.deviceBufferSizeInBytes),
                        static_cast<size_t>(temporary.deviceBufferSizeInBytes));
    }

    df->workspace = cuest_common::allocateWorkspace(&persistent);
    auto scratch = plan_workspace(temporary);

    {
        cuest_common::SCFProfileTimer plan_create_timer("cuEST JK DF plan create");
        CHECK_CUEST(cuestDFIntPlanCreate(cuest_handle, primary_basis, auxiliary_basis, pairs->list, dfint_params.get(),
                                         df->workspace, scratch.get(), &df->plan));
    }

    dfint_params.close();
    CHECK_CUEST(cuestParametersCreate(CUEST_DFCOULOMBCOMPUTE_PARAMETERS, reinterpret_cast<void**>(&df->params)));
    return df;
}

void cuest_split::DFPlan::query(bool, cuestWorkspaceDescriptor_t* desc, const double* d, double* j) {
    CHECK_CUEST(cuestDFCoulombComputeWorkspaceQuery(cuest_handle, plan, params, desc, d, j));
}

void cuest_split::DFPlan::compute(bool, cuestWorkspace_t* scratch, const double* d, double* j) {
    CHECK_CUEST(cuestDFCoulombCompute(cuest_handle, plan, params, scratch, d, j));
}

cuESTJK::cuESTJK(std::shared_ptr<BasisSet> primary, std::shared_ptr<BasisSet> auxiliary, Options& options)
    : JK(primary), options_(options), auxiliary_(auxiliary) {
    cuest_common::ensure_cuest_initialized();

    const bool no_df = options.get_str("CUEST_J_BUILD") == "DIRECT" && options.get_str("CUEST_K_BUILD") != "DF";
    if (!no_df && has_auxiliary_basis(auxiliary_) && !auxiliary_->has_puream()) {
        throw PSIEXCEPTION(
            "cuESTJK requires a spherical-harmonic auxiliary (DF) basis set; "
            "the auxiliary basis set '" +
            auxiliary_->name() +
            "' is Cartesian. Set DF_BASIS_SCF/DF_BASIS_MP2 to a basis with spherical "
            "harmonics, or add 'puream true' scoped to the auxiliary basis if supported; "
            "the orbital (primary) basis may remain Cartesian.");
    }

    condition_ = options.get_double("DF_FITTING_CONDITION");
    pq_threshold_ = options.get_double("INTS_TOLERANCE");
    dfk_slices_ = options.get_int("CUEST_DFK_SLICES");
    dfk_moduli_ = options.get_int("CUEST_DFK_MODULI");

    for (const auto& basis : {primary_, auxiliary_}) {
        if (!has_auxiliary_basis(basis)) continue;
        const auto xyz = basis->molecule()->geometry();
        for (int s = 0; s < basis->nshell(); ++s)
            for (int k = 0; k < 3; ++k)
                if (!initial_shell_coordinate_matches(basis->shell(s).coord(k),
                                                      xyz.get(basis->shell_to_center(s), k)))
                    throw PSIEXCEPTION("cuESTJK requires basis shell centers consistent with molecule geometry.");
    }
    shell_centers_ = shell_centers_key(primary_, auxiliary_);
    primary_natom_ = primary_->molecule()->natom();
    auxiliary_natom_ = has_auxiliary_basis(auxiliary_) ? auxiliary_->molecule()->natom() : 0;
    primary_symmetry_ = primary_->molecule()->schoenflies_symbol();
    auxiliary_symmetry_ = (no_df || !has_auxiliary_basis(auxiliary_))
                              ? ""
                              : auxiliary_->molecule()->schoenflies_symbol();
    molecular_frame_ = molecular_frame_key(primary_, auxiliary_);
}

cuESTJK::~cuESTJK() { destroy_cuest_objects(); }

std::string cuESTJK::current_plan_key() const {
    if (primary_->molecule()->natom() != primary_natom_ ||
        (has_auxiliary_basis(auxiliary_) && auxiliary_->molecule()->natom() != auxiliary_natom_) ||
        primary_->molecule()->schoenflies_symbol() != primary_symmetry_ ||
        (!auxiliary_symmetry_.empty() && has_auxiliary_basis(auxiliary_) &&
         auxiliary_->molecule()->schoenflies_symbol() != auxiliary_symmetry_))
        throw PSIEXCEPTION("cuESTJK molecular topology/symmetry changed; construct new basis sets and JK.");
    if (AO2USO_->nirrep() != 1 && molecular_frame_key(primary_, auxiliary_) != molecular_frame_)
        throw PSIEXCEPTION("cuESTJK non-C1 geometry changed; construct new basis sets and JK.");
    if (shell_centers_key(primary_, auxiliary_) != shell_centers_)
        throw PSIEXCEPTION("cuESTJK does not support independent BasisSet::move_atom displacements; "
                           "construct new basis sets and JK.");

    std::string key;
    basis_key(key, primary_);
    basis_key(key, auxiliary_);
    key_double(key, omega_alpha_);
    key_double(key, omega_beta_);
    key_double(key, omega_);
    key_double(key, condition_);
    key_double(key, options_.get_double("DF_FITTING_CONDITION"));
    key_double(key, cutoff_overridden_
                        ? pq_threshold_
                        : (options_.get_str("SCREENING") == "NONE" ? 0.0 : options_.get_double("INTS_TOLERANCE")));
    key_value(key, do_J_);
    key_value(key, do_K_);
    key_value(key, do_wK_);
    key_value(key, integral_direct());
    key_value(key, options_.get_bool("CUEST_MIXED_PRECISION"));
    key_value(key, options_.get_int("CUEST_DFK_SLICES"));
    key_value(key, options_.get_int("CUEST_DFK_MODULI"));
    const auto j_build = options_.get_str("CUEST_J_BUILD");
    const auto k_build = options_.get_str("CUEST_K_BUILD");
    key_string(key, j_build);
    key_string(key, k_build);
    if (j_build == "DIRECT" && do_J_) {
        key_string(key, options_.get_str("SCF_SUBTYPE"));
        const double threshold = options_["CUEST_DIRECTJ_DENSITY_THRESHOLD"].has_changed()
                                     ? options_.get_double("CUEST_DIRECTJ_DENSITY_THRESHOLD")
                                     : options_.get_double("INTS_TOLERANCE");
        key_double(key, threshold);
    }
    if (k_build != "DF" && (do_K_ || do_wK_)) {
        for (const auto* name : {"DFT_RADIAL_SCHEME", "DFT_PRUNING_SCHEME", "DFT_GRID_NAME",
                                 "DFT_NUCLEAR_SCHEME", "DFT_BLOCK_SCHEME"})
            key_string(key, options_.get_str(name));
        for (const auto* name : {"DFT_RADIAL_POINTS", "DFT_SPHERICAL_POINTS",
                                 "DFT_BLOCK_MAX_POINTS", "DFT_BLOCK_MIN_POINTS"})
            key_value(key, options_.get_int(name));
        for (const auto* name : {"DFT_BS_RADIUS_ALPHA", "DFT_PRUNING_ALPHA", "DFT_WEIGHTS_TOLERANCE",
                                 "DFT_BASIS_TOLERANCE", "DFT_BLOCK_MAX_RADIUS",
                                 "CUEST_GRIDK_COLLOCATION_THRESHOLD", "CUEST_GRIDK_FIT_ORTHO_CUTOFF",
                                 "CUEST_GRIDK_FIT_CUTOFF"})
            key_double(key, options_.get_double(name));
        key_value(key, options_.get_bool("DFT_REMOVE_DISTANT_POINTS"));
    }
    return key;
}

void cuESTJK::preiterations() {
    cuest_common::SCFProfileTimer timer("cuEST JK preiterations");
    try {
        condition_ = options_.get_double("DF_FITTING_CONDITION");
        const auto key = current_plan_key();
        // The handle is shared by interleaved objects: restore its mode even on hits.
        cuest_split::configure_math(options_);
        if (initialized_ && key == plan_key_) {
            if (print_ >= 3)
                outfile->Printf("    cuESTJK plan reused #%llu\n", static_cast<unsigned long long>(plan_creations_));
            return;
        }
        // Fail closed; never overlap two potentially huge plans during a rebuild.
        destroy_cuest_objects();
        build_cuest_plan(key);
    } catch (...) {
        destroy_cuest_objects();
        throw;
    }
}

void cuESTJK::build_cuest_plan(const std::string& key) {
    cuest_common::SCFProfileTimer total("cuEST JK plan total");
    const auto k_build = options_.get_str("CUEST_K_BUILD");
    gridk_ = k_build != "DF";
    directj_ = options_.get_str("CUEST_J_BUILD") == "DIRECT";

    if (options_.get_int("CUEST_DFK_SLICES") <= 0 || options_.get_int("CUEST_DFK_MODULI") <= 0)
        throw PSIEXCEPTION("cuESTJK precision slice/modulus counts must be positive.");
    dfk_slices_ = options_.get_int("CUEST_DFK_SLICES");
    dfk_moduli_ = options_.get_int("CUEST_DFK_MODULI");
    if (!cutoff_overridden_)
        pq_threshold_ = options_.get_str("SCREENING") == "NONE" ? 0.0 : options_.get_double("INTS_TOLERANCE");
    if (pq_threshold_ < 0.0) throw PSIEXCEPTION("cuESTJK pair threshold must be nonnegative.");

    if (integral_direct() && (options_.get_bool("CUEST_DEVICE_CG") || gridk_ || directj_))
        throw PSIEXCEPTION("CUEST_DF_INTEGRAL_DIRECT requires DF-JK and host-driven response.");

    if (needs_df_plan()) {
        if (!has_auxiliary_basis(auxiliary_))
            throw PSIEXCEPTION("cuEST DF requires an auxiliary basis.");
        const auto xyz = primary_->molecule()->geometry();
        const auto aux_xyz = auxiliary_->molecule()->geometry();
        const size_t natom = primary_->molecule()->natom();
        if (static_cast<size_t>(auxiliary_->molecule()->natom()) != natom)
            throw PSIEXCEPTION("cuESTJK primary and auxiliary must have the same molecular centers.");
        for (size_t a = 0; a < natom; ++a)
            for (int k = 0; k < 3; ++k)
                if (xyz.get(a, k) != aux_xyz.get(a, k))
                    throw PSIEXCEPTION("cuESTJK primary and auxiliary must have the same molecular centers.");
    }

    pairs_ = cuest_split::make_pairs(primary_, pq_threshold_);
    cuest_split::Exchange exchange{omega_alpha_, omega_beta_, omega_};
    if (needs_df_plan()) {
        bool use_direct = integral_direct();
#if CUEST_VERSION >= 300
        // Up-front memory check ONLY before the very first plan is created (plan_creations_ == 0)
        // when the user/driver has not explicitly fixed CUEST_DF_INTEGRAL_DIRECT. Never flips
        // mid-run after a cached SCF DF plan already exists.
        if (!use_direct && plan_creations_ == 0 && !options_.get_bool("CUEST_DEVICE_CG") &&
            !options_["CUEST_DF_INTEGRAL_DIRECT"].has_changed() && !gridk_ && !directj_) {
            cuest_split::DFOptions probe_opts{condition_, false, options_.get_bool("CUEST_MIXED_PRECISION"), false};
            cuestWorkspaceDescriptor_t p_desc{}, t_desc{};
            cuest_split::query_df_workspace(pairs_, auxiliary_, exchange, probe_opts, &p_desc, &t_desc);
            size_t free_dev = 0, total_dev = 0;
            if (cuest_common::device_memory(&free_dev, &total_dev) && free_dev > 0) {
                const size_t p_dev = p_desc.deviceBufferSizeInBytes;
                const size_t peak = p_dev + t_desc.deviceBufferSizeInBytes;
                if (peak > static_cast<size_t>(0.85 * static_cast<double>(free_dev)) ||
                    p_dev > static_cast<size_t>(0.65 * static_cast<double>(free_dev))) {
                    force_integral_direct_ = true;
                    use_direct = true;
                    outfile->Printf(
                        "    cuESTJK up-front memory estimate: cached DF plan needs %.2f GiB persistent "
                        "(%.2f GiB creation peak) vs %.2f GiB free GPU VRAM; selecting integral-direct DF up-front.\n",
                        p_dev * cuest_common::to_gib, peak * cuest_common::to_gib,
                        free_dev * cuest_common::to_gib);
                }
            }
        }
#endif
        cuest_split::DFOptions df_opts{
            condition_, use_direct, options_.get_bool("CUEST_MIXED_PRECISION"),
            print_ >= 3 || force_integral_direct_};
        df_ = cuest_split::make_df(pairs_, auxiliary_, exchange, df_opts);
    }
    if (do_J_) coulomb_ = directj_ ? cuest_split::make_direct(pairs_, options_) : df_;
    if ((do_K_ || do_wK_) && gridk_)
        grid_ = cuest_split::make_grid(pairs_, options_, exchange, uses_overlap_fit(k_build), print_);
    if ((do_K_ || do_wK_) && !gridk_) {
        CHECK_CUEST(cuestParametersCreate(CUEST_DFSYMMETRICEXCHANGECOMPUTE_PARAMETERS,
                                          reinterpret_cast<void**>(&cuest_exchange_compute_params_)));
        CHECK_CUEST(cuestParametersCreate(CUEST_DFNONSYMMETRICEXCHANGECOMPUTE_PARAMETERS,
                                          reinterpret_cast<void**>(&cuest_nonsym_exchange_compute_params_)));
        CHECK_CUEST(cuestParametersConfigure(
            CUEST_DFSYMMETRICEXCHANGECOMPUTE_PARAMETERS, cuest_exchange_compute_params_,
            CUEST_DFSYMMETRICEXCHANGECOMPUTE_PARAMETERS_INT8_SLICE_COUNT, &dfk_slices_, sizeof(uint64_t)));
        CHECK_CUEST(cuestParametersConfigure(
            CUEST_DFSYMMETRICEXCHANGECOMPUTE_PARAMETERS, cuest_exchange_compute_params_,
            CUEST_DFSYMMETRICEXCHANGECOMPUTE_PARAMETERS_INT8_MODULUS_COUNT, &dfk_moduli_, sizeof(uint64_t)));
    }
    if (plan_creations_ != std::numeric_limits<uint64_t>::max()) ++plan_creations_;
    if (print_ >= 3)
        outfile->Printf("    cuESTJK plan created #%llu\n", static_cast<unsigned long long>(plan_creations_));
    cuest_split::configure_math(options_);
    plan_key_ = current_plan_key();
    initialized_ = true;
}

void cuESTJK::destroy_cuest_objects() {
    initialized_ = false;
    plan_key_.clear();
    jk_temp_device_bytes_ = 0;
    grid_.reset();
    coulomb_.reset();
    df_.reset();
    pairs_.reset();
    if (cuest_exchange_compute_params_) {
        cuestParametersDestroy(CUEST_DFSYMMETRICEXCHANGECOMPUTE_PARAMETERS, cuest_exchange_compute_params_);
        cuest_exchange_compute_params_ = nullptr;
    }
    if (cuest_nonsym_exchange_compute_params_) {
        cuestParametersDestroy(CUEST_DFNONSYMMETRICEXCHANGECOMPUTE_PARAMETERS, cuest_nonsym_exchange_compute_params_);
        cuest_nonsym_exchange_compute_params_ = nullptr;
    }
}

bool cuESTJK::integral_direct() const {
    return force_integral_direct_ || options_.get_bool("CUEST_DF_INTEGRAL_DIRECT");
}

void cuESTJK::enable_integral_direct() {
    force_integral_direct_ = true;
    rebuild_cuest_plan();
}

CuestDFPlanMemoryEstimate cuESTJK::estimate_df_plan_memory(const std::shared_ptr<BasisSet>& primary,
                                                           const std::shared_ptr<BasisSet>& auxiliary,
                                                           Options& options, bool integral_direct,
                                                           double pq_threshold) {
    cuest_common::ensure_cuest_initialized();
    CuestDFPlanMemoryEstimate out{};
    CHECK_CUEST(cuestGetMajorVersion(cuest_handle, &out.major));
    CHECK_CUEST(cuestGetMinorVersion(cuest_handle, &out.minor));
    CHECK_CUEST(cuestGetPatchVersion(cuest_handle, &out.patch));
#if CUEST_VERSION >= 300
    out.integral_direct_supported = (out.major > 0) || (out.minor >= 3);
#else
    out.integral_direct_supported = false;
#endif
    cuest_common::device_memory(&out.free_device_bytes, &out.total_device_bytes);
    const double threshold = (pq_threshold >= 0.0)
                                 ? pq_threshold
                                 : (options.get_str("SCREENING") == "NONE" ? 0.0 : options.get_double("INTS_TOLERANCE"));
    auto pairs = cuest_split::make_pairs(primary, threshold);
    cuest_split::Exchange exchange{1.0, 0.0, 0.0};
    cuest_split::DFOptions df_opts{
        options.get_double("DF_FITTING_CONDITION"), integral_direct,
        options.get_bool("CUEST_MIXED_PRECISION"), false};
    cuestWorkspaceDescriptor_t persistent{}, temporary{};
    cuest_split::query_df_workspace(pairs, auxiliary, exchange, df_opts, &persistent, &temporary);
    out.persistent_device_bytes = persistent.deviceBufferSizeInBytes;
    out.temporary_device_bytes = temporary.deviceBufferSizeInBytes;
    out.persistent_host_bytes = persistent.hostBufferSizeInBytes;
    out.temporary_host_bytes = temporary.hostBufferSizeInBytes;
    return out;
}

void cuESTJK::rebuild_cuest_plan() {
    if (!initialized_) return;
    preiterations();
}

void cuESTJK::set_cutoff(double cutoff) {
    cutoff_overridden_ = true;
    cutoff_ = cutoff;
    pq_threshold_ = cutoff;
    rebuild_cuest_plan();
}

void cuESTJK::set_omega_alpha(double alpha) {
    if (alpha == omega_alpha_) return;
    omega_alpha_ = alpha;
    rebuild_cuest_plan();
}

void cuESTJK::set_omega(double omega) {
    if (omega == omega_) return;
    omega_ = omega;
    rebuild_cuest_plan();
}

void cuESTJK::set_omega_beta(double beta) {
    if (beta == omega_beta_) return;
    omega_beta_ = beta;
    rebuild_cuest_plan();
}

size_t cuESTJK::explicit_plan_device_bytes() const {
    size_t total = 0;
    if (pairs_ && pairs_->workspace) total += pairs_->workspace->deviceBufferSizeInBytes;
    if (df_) total += df_->device_bytes();
    if (coulomb_ && coulomb_.get() != df_.get()) total += coulomb_->device_bytes();
    if (grid_) total += grid_->device_bytes();
    return total;
}

size_t cuESTJK::memory_estimate() { return 0; }

void cuESTJK::print_header() const {
    if (print_) {
        const bool directj = options_.get_str("CUEST_J_BUILD") == "DIRECT";
        const auto k_build = options_.get_str("CUEST_K_BUILD");
        const bool gridk = k_build != "DF";
        cuestMathMode_t math_mode = CUEST_DEFAULT_MATH_MODE;
        CHECK_CUEST(cuestGetMathMode(cuest_handle, &math_mode));
        outfile->Printf("  ==> cuESTJK: GPU-Accelerated J/K Matrices <==\n\n");
        if (integral_direct()) outfile->Printf("    Integral-direct DF-J and tiled DFMO exchange\n");
        outfile->Printf("    J algorithm:           %11s\n", (directj ? "Direct" : "DF"));
        outfile->Printf("    K algorithm:           %11s\n",
                        (uses_overlap_fit(k_build) ? "Grid (fit)" : gridk ? "Grid (raw)" : "DF"));
        outfile->Printf("    J tasked:              %11s\n", (do_J_ ? "Yes" : "No"));
        outfile->Printf("    K tasked:              %11s\n", (do_K_ ? "Yes" : "No"));
        outfile->Printf("    wK tasked:             %11s\n", (do_wK_ ? "Yes" : "No"));
        if (do_wK_) outfile->Printf("    Omega:                 %11.3E\n", omega_);
        outfile->Printf("    Pseudoinverse cutoff:  %11.1E\n", condition_);
        outfile->Printf("    Metric inverse:        MATRIXPOWER (relative cutoff)\n");
        outfile->Printf("    Threshold PQ:          %11.1E\n", pq_threshold_);
        outfile->Printf("    Math mode:             %s\n",
                        math_mode == CUEST_NATIVE_FP64_MATH_MODE ? "Native FP64"
                                                                 : "Default (mixed precision permitted)");
        if (gridk) {
            outfile->Printf("    Grid-K scratch budget: %8lld MB\n",
                            static_cast<long long>(options_.get_int("CUEST_GRIDK_WORKSPACE_MB")));
        }
        outfile->Printf("\n");
    }
}

bool cuESTJK::matches_fragment_plan(const std::shared_ptr<BasisSet>& primary,
                                    const std::shared_ptr<BasisSet>& auxiliary) const {
    if (!initialized_ || !df_ || !df_->plan || gridk_ || directj_ || integral_direct() ||
        omega_alpha_ != 1.0 || omega_beta_ != 0.0 || current_plan_key() != plan_key_)
        return false;
    const double threshold = options_.get_str("SCREENING") == "NONE" ? 0.0 : options_.get_double("INTS_TOLERANCE");
    if ((options_["INTS_TOLERANCE"].has_changed() || options_.get_str("SCREENING") == "NONE") &&
        pq_threshold_ != threshold)
        return false;
    std::string source, target;
    basis_key(source, primary_, false);
    basis_key(source, auxiliary_, false);
    basis_key(target, primary, false);
    basis_key(target, auxiliary, false);
    return source == target && shell_centers_key(primary, auxiliary) == shell_centers_;
}

void cuESTJK::with_fragment_task(bool exchange, const std::function<void(JK&)>& visit) {
    if (!initialized_ || !df_ || !df_->plan || current_plan_key() != plan_key_ ||
        integral_direct() || gridk_ || directj_ || omega_alpha_ != 1.0 || omega_beta_ != 0.0)
        throw PSIEXCEPTION("The cached scalar DF plan changed before the F-SAPT orbital build.");
    cuest_split::configure_math(options_);
    class OrbitalTask final : public cuESTJK {
        cuESTJK& plan_;
        void compute_JK() override { compute_df_jk(plan_); }
       public:
        OrbitalTask(cuESTJK& plan, bool exchange)
            : cuESTJK(plan.primary_, plan.auxiliary_, plan.options_), plan_(plan) {
            set_do_J(!exchange);
            set_do_K(exchange);
        }
    };
    OrbitalTask task(*this, exchange);
    visit(task);
}

SharedMatrix cuESTJK::df_pair_dots(const SharedMatrix& left1, const SharedMatrix& right1,
                                   const SharedMatrix& left2, const SharedMatrix& right2) {
    const size_t nao = primary_->nbf(), nq = auxiliary_->nbf();
    const size_t na = left1->ncol(), nb = right1->ncol();
    if (!df_ || !df_->plan || omega_alpha_ != 1.0 || omega_beta_ != 0.0)
        throw PSIEXCEPTION("DF orbital-pair dots require an initialized full Coulomb plan.");
    for (const auto& c : {left1, right1, left2, right2})
        if (c->nirrep() != 1 || c->nrow() != static_cast<int>(nao))
            throw PSIEXCEPTION("Invalid DFMO orbital coefficients.");
    if (left2->ncol() != static_cast<int>(na) || right2->ncol() != static_cast<int>(nb))
        throw PSIEXCEPTION("DFMO pair factors must have the same shape.");
    auto result = std::make_shared<Matrix>("DF orbital-pair dots", na, nb);
    if (!na || !nb) return result;

    cuest_split::configure_math(options_);
    size_t free = 0, total = 0;
    if (!cuest_common::device_memory(&free, &total)) throw PSIEXCEPTION("Cannot size the DFMO exchange tile.");
    const size_t budget = std::min({size_t(1) << 30, free / 8, memory_ * sizeof(double) / 4});
    const size_t pairs = std::max<size_t>(1, budget / (2 * nq * sizeof(double)));
    const size_t bblock = std::min(nb, pairs);
    const size_t ablock = std::min(na, pairs / bblock);
    cuestWorkspaceDescriptor_t buffers{}, variable{};
    buffers.deviceBufferSizeInBytes = sizeof(double) * (2 * (ablock + bblock) * nao + (2 * nq + 1) * ablock * bblock);
    auto storage = plan_workspace(buffers);
    auto dl = reinterpret_cast<double*>(storage->deviceBuffer);
    auto dr = dl + 2 * ablock * nao;
    auto factors = dr + 2 * bblock * nao;
    auto dots = factors + 2 * nq * ablock * bblock;
    variable.deviceBufferSizeInBytes = std::min(size_t(2) << 30, free / 4);

    auto check = [](cudaError_t status) {
        if (status != cudaSuccess) throw PSIEXCEPTION(std::string("DFMO exchange: ") + cudaGetErrorString(status));
    };
    std::vector<double> packed(2 * nao * std::max(ablock, bblock));
    auto upload = [&](const SharedMatrix& first, const SharedMatrix& second, size_t offset, size_t count,
                      double* target) {
        size_t row = 0;
        for (const auto& c : {first, second})
            for (size_t i = offset; i < offset + count; ++i, ++row)
                C_DCOPY(nao, &c->pointer()[0][i], c->ncol(), &packed[row * nao], 1);
        check(cudaMemcpy(target, packed.data(), row * nao * sizeof(double), cudaMemcpyHostToDevice));
    };

    PlanParameters<cuestDFMOIntegralsComputeParameters_t> params(CUEST_DFMOINTEGRALSCOMPUTE_PARAMETERS);
    const double one = 1.0, zero = 0.0;
    for (size_t a = 0; a < na; a += ablock) {
        const uint64_t nl[2] = {std::min(ablock, na - a), std::min(ablock, na - a)};
        upload(left1, left2, a, nl[0], dl);
        for (size_t b = 0; b < nb; b += bblock) {
            const uint64_t nr[2] = {std::min(bblock, nb - b), std::min(bblock, nb - b)};
            upload(right1, right2, b, nr[0], dr);
            cuestWorkspaceDescriptor_t temp{};
            CHECK_CUEST(cuestDFMOIntegralsComputeWorkspaceQuery(cuest_handle, df_->plan, params.get(), &variable,
                                                                &temp, 2, nl, nr, dl, dr, factors));
            auto scratch = plan_workspace(temp);
            CHECK_CUEST(cuestDFMOIntegralsCompute(cuest_handle, df_->plan, params.get(), &variable,
                                                  scratch.get(), 2, nl, nr, dl, dr, factors));
            check(cudaDeviceSynchronize());
            const int stride = static_cast<int>(nl[0] * nr[0]);
            if (cublasDgemmStridedBatched(cublas_handle, CUBLAS_OP_N, CUBLAS_OP_T, 1, 1, nq, &one, factors,
                                          stride, 1, factors + nq * stride, stride, 1, &zero, dots, 1, 1,
                                          stride) != CUBLAS_STATUS_SUCCESS)
                throw PSIEXCEPTION("cuBLAS DFMO orbital-pair reduction failed.");
            check(cudaDeviceSynchronize());
            check(cudaMemcpy2D(&result->pointer()[a][b], nb * sizeof(double), dots, nr[0] * sizeof(double),
                               nr[0] * sizeof(double), nl[0], cudaMemcpyDeviceToHost));
        }
    }
    return result;
}

void cuESTJK::compute_integral_direct_k(size_t nocc, const double* left, const double* right, double* exchange) {
    const size_t nao = primary_->nbf(), nq = auxiliary_->nbf();
    const size_t count = lr_symmetric_ ? 1 : 2;
    const uint64_t nr[2] = {nao, nao};
    size_t free_bytes = 0, total_bytes = 0;
    if (!cuest_common::device_memory(&free_bytes, &total_bytes))
        throw PSIEXCEPTION("Cannot size the cuEST integral-direct exchange workspace.");
    const size_t fixed = sizeof(double) * count * nao * nao;
    const size_t per_occ = sizeof(double) * count * nao * (nq + 1);
    const size_t budget = free_bytes - free_bytes / 8;
    if (budget <= fixed || per_occ > budget - fixed)
        throw PSIEXCEPTION("Insufficient device memory for one occupied DFMO exchange tile.");
    size_t block = std::min({nocc, (budget - fixed) / per_occ,
                             static_cast<size_t>(std::numeric_limits<int>::max()) / nq});
    PlanParameters<cuestDFMOIntegralsComputeParameters_t> params(CUEST_DFMOINTEGRALSCOMPUTE_PARAMETERS);
    cuestWorkspaceDescriptor_t variable{}, scratch_size{};
    variable.deviceBufferSizeInBytes = std::min(size_t(2000000000), budget / 8);
    auto query = [&](size_t occupied) {
        const uint64_t nl[2] = {occupied, occupied};
        cuestWorkspaceDescriptor_t desc{};
        CHECK_CUEST(cuestDFMOIntegralsComputeWorkspaceQuery(cuest_handle, df_->plan, params.get(), &variable,
                                                            &desc, count, nl, nr, nullptr, nullptr, nullptr));
        return desc;
    };
    while (block) {
        scratch_size = query(block);
        if (nocc % block) {
            auto last = query(nocc % block);
            scratch_size.deviceBufferSizeInBytes =
                std::max(scratch_size.deviceBufferSizeInBytes, last.deviceBufferSizeInBytes);
            scratch_size.hostBufferSizeInBytes =
                std::max(scratch_size.hostBufferSizeInBytes, last.hostBufferSizeInBytes);
        }
        if (scratch_size.deviceBufferSizeInBytes <= budget - fixed - block * per_occ) break;
        block /= 2;
    }
    if (!block) throw PSIEXCEPTION("Insufficient GPU space for integral-direct DFMO exchange and SDK scratch.");
    auto scratch = plan_workspace(scratch_size);
    cuestWorkspaceDescriptor_t data_size{};
    data_size.deviceBufferSizeInBytes = fixed + block * per_occ;
    auto data = plan_workspace(data_size);
    auto identity = reinterpret_cast<double*>(data->deviceBuffer);
    auto packed = identity + count * nao * nao;
    auto factors = packed + count * nao * block;
    auto check = [](cudaError_t error) {
        if (error != cudaSuccess)
            throw PSIEXCEPTION(std::string("Integral-direct exchange: ") + cudaGetErrorString(error));
    };
    check(cudaMemset(identity, 0, nao * nao * sizeof(double)));
    std::vector<double> ones(nao, 1.0);
    check(cudaMemcpy2D(identity, (nao + 1) * sizeof(double), ones.data(), sizeof(double),
                       sizeof(double), nao, cudaMemcpyHostToDevice));
    if (count == 2)
        check(cudaMemcpy(identity + nao * nao, identity, nao * nao * sizeof(double), cudaMemcpyDeviceToDevice));
    const double one = 1.0;
    for (size_t start = 0; start < nocc; start += block) {
        const size_t n = std::min(block, nocc - start);
        const uint64_t nl[2] = {n, n};
        const size_t elements = n * nao;
        check(cudaMemcpy(packed, left + start * nao, elements * sizeof(double), cudaMemcpyDeviceToDevice));
        if (count == 2)
            check(cudaMemcpy(packed + elements, right + start * nao, elements * sizeof(double),
                             cudaMemcpyDeviceToDevice));
        CHECK_CUEST(cuestDFMOIntegralsCompute(cuest_handle, df_->plan, params.get(), &variable, scratch.get(),
                                              count, nl, nr, packed, identity, factors));
        check(cudaDeviceSynchronize());
        const double* right_factor = count == 2 ? factors + nq * elements : factors;
        const double beta = start ? 1.0 : 0.0;
        if (cublasDgemm(cublas_handle, CUBLAS_OP_N, CUBLAS_OP_T, nao, nao, nq * n, &one, right_factor, nao,
                        factors, nao, &beta, exchange, nao) != CUBLAS_STATUS_SUCCESS)
            throw PSIEXCEPTION("cuBLAS integral-direct exchange reduction failed.");
        check(cudaDeviceSynchronize());
    }
}

void cuESTJK::compute_JK() {
    if (!initialized_) {
        throw PSIEXCEPTION("cuESTJK plan is not initialized. Call initialize() after "
                           "finalize() or a failed plan rebuild.");
    }
    try {
        if (current_plan_key() != plan_key_) preiterations();
        cuest_split::configure_math(options_);
    } catch (...) {
        destroy_cuest_objects();
        throw;
    }

    if (gridk_) {
        cuest_split::build(D_ao_, lr_symmetric_, do_J_ ? coulomb_.get() : nullptr, J_ao_,
                           do_K_ ? grid_.get() : nullptr, K_ao_, bench_);
        return;
    }
    compute_df_jk(*this);
}

void cuESTJK::compute_df_jk(cuESTJK& plan) {
    using clock = std::chrono::high_resolution_clock;
    auto t_total_start = clock::now();

    int nbf = primary_->nbf();
    size_t nbf2_bytes = static_cast<size_t>(nbf) * nbf * sizeof(double);

    size_t max_nocc = 0;
    if (do_K_) {
        for (size_t N = 0; N < D_ao_.size(); ++N) {
            const int nocc = C_left_ao_[N]->ncol();
            if (!lr_symmetric_ && C_right_ao_[N]->ncol() != nocc) {
                throw PSIEXCEPTION("cuESTJK: C_left and C_right must have the same number of columns; "
                                   "cuEST's nonsymmetric exchange kernel contracts them over a shared "
                                   "occupied index.");
            }
            max_nocc = std::max(max_nocc, static_cast<size_t>(nocc));
        }
    }
    const size_t max_coeffs = max_nocc * static_cast<size_t>(nbf);
    std::vector<double> C_row_major(max_coeffs);
    std::vector<double> C_right_row_major(lr_symmetric_ ? 0 : max_coeffs);

    auto t0 = clock::now();
    if ((!do_J_ && !do_K_) || D_ao_.empty()) return;
    const size_t nao2 = static_cast<size_t>(nbf) * nbf;
    cuestWorkspaceDescriptor_t buffers{};
    buffers.deviceBufferSizeInBytes =
        sizeof(double) * ((2 * do_J_ + do_K_) * nao2 + (lr_symmetric_ ? 1 : 2) * max_coeffs);
    auto matrices = plan_workspace(buffers);
    auto base = reinterpret_cast<double*>(matrices->deviceBuffer);
    auto d_D = do_J_ ? base : nullptr;
    auto d_J = do_J_ ? base + nao2 : nullptr;
    auto d_K = do_K_ ? base + 2 * do_J_ * nao2 : nullptr;
    auto d_C = max_coeffs ? d_K + nao2 : nullptr;
    auto d_C_right = max_coeffs && !lr_symmetric_ ? d_C + max_coeffs : nullptr;
    auto t_alloc = clock::now();

    cuestWorkspaceDescriptor_t j_temp_desc{}, k_temp_desc{}, variable{};
    size_t free_bytes = 0, total_bytes = 0;
    variable.deviceBufferSizeInBytes = cuest_common::device_memory(&free_bytes, &total_bytes)
                                           ? std::min(size_t(8000000000), free_bytes / 2)
                                           : size_t(8000000000);
    size_t max_host = 0, max_device = 0;

    if (do_J_) {
        plan.coulomb_->query(lr_symmetric_, &j_temp_desc, d_D, d_J);
        max_host = std::max(max_host, j_temp_desc.hostBufferSizeInBytes);
        max_device = std::max(max_device, j_temp_desc.deviceBufferSizeInBytes);
    }

    const bool direct_df = plan.integral_direct();
    if (do_K_ && !direct_df) {
        for (size_t N = 0; N < D_ao_.size(); N++) {
            int nocc = C_left_ao_[N]->ncol();
            if (nocc == 0) continue;

            if (lr_symmetric_) {
                CHECK_CUEST(cuestDFSymmetricExchangeComputeWorkspaceQuery(
                    cuest_handle, plan.df_->plan, plan.cuest_exchange_compute_params_, &variable, &k_temp_desc,
                    static_cast<uint64_t>(nocc), nullptr, d_K));
            } else {
                CHECK_CUEST(cuestDFNonsymmetricExchangeComputeWorkspaceQuery(
                    cuest_handle, plan.df_->plan, plan.cuest_nonsym_exchange_compute_params_, &variable, &k_temp_desc,
                    1, static_cast<uint64_t>(nocc), nullptr, nullptr, d_K));
            }
            max_host = std::max(max_host, k_temp_desc.hostBufferSizeInBytes);
            max_device = std::max(max_device, k_temp_desc.deviceBufferSizeInBytes);
        }
    }

    cuestWorkspaceDescriptor_t total_desc{};
    total_desc.hostBufferSizeInBytes = max_host;
    total_desc.deviceBufferSizeInBytes = max_device;

    const bool first_jk_report = (jk_temp_device_bytes_ == 0);
    jk_temp_device_bytes_ = max_device;
    if (print_ && first_jk_report) {
        outfile->Printf("    Device memory, J/K scratch:   %8.3f [GiB]\n\n",
                        jk_temp_device_bytes_ * cuest_common::to_gib);
    }

    auto temporaryJKWorkspace = plan_workspace(total_desc);

    auto t_ws = clock::now();
    double ms_J_compute = 0.0, ms_K_compute = 0.0;
    double ms_memcpy_h2d = 0.0, ms_memcpy_d2h = 0.0;
    double ms_transpose = 0.0;

    for (size_t N = 0; N < D_ao_.size(); N++) {
        if (do_J_) {
            auto tc0 = clock::now();
            cudaMemcpy(d_D, D_ao_[N]->get_pointer(), nbf2_bytes, cudaMemcpyHostToDevice);
            auto tc1 = clock::now();
            {
                CuestResponseProfile profile(options_.get_bool("CUEST_RESPONSE_PROFILE"), "cuEST response: J");
                plan.coulomb_->compute(lr_symmetric_, temporaryJKWorkspace.get(), d_D, d_J);
            }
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

                auto pack_transposed = [nocc, nbf](const SharedMatrix& C, double* out) {
                    double** Cp = C->pointer();
                    for (int i = 0; i < nocc; i++) {
                        for (int mu = 0; mu < nbf; mu++) {
                            out[i * nbf + mu] = Cp[mu][i];
                        }
                    }
                };

                auto tt0 = clock::now();
                pack_transposed(C_left_ao_[N], C_row_major.data());
                if (!lr_symmetric_) {
                    pack_transposed(C_right_ao_[N], C_right_row_major.data());
                }
                auto tt1 = clock::now();
                ms_transpose += std::chrono::duration<double, std::milli>(tt1 - tt0).count();

                auto tk0 = clock::now();
                cudaMemcpy(d_C, C_row_major.data(), c_bytes, cudaMemcpyHostToDevice);
                if (!lr_symmetric_) {
                    cudaMemcpy(d_C_right, C_right_row_major.data(), c_bytes, cudaMemcpyHostToDevice);
                }
                auto tk1 = clock::now();

                {
                    CuestResponseProfile profile(options_.get_bool("CUEST_RESPONSE_PROFILE"), "cuEST response: K");
                    if (direct_df) {
                        plan.compute_integral_direct_k(nocc, d_C, d_C_right, d_K);
                    } else if (lr_symmetric_) {
                        CHECK_CUEST(cuestDFSymmetricExchangeCompute(
                            cuest_handle, plan.df_->plan, plan.cuest_exchange_compute_params_, &variable,
                            temporaryJKWorkspace.get(), static_cast<uint64_t>(nocc), d_C, d_K));
                    } else {
                        CHECK_CUEST(cuestDFNonsymmetricExchangeCompute(
                            cuest_handle, plan.df_->plan, plan.cuest_nonsym_exchange_compute_params_, &variable,
                            temporaryJKWorkspace.get(), 1, static_cast<uint64_t>(nocc), d_C, d_C_right, d_K));
                    }
                }
                cudaDeviceSynchronize();
                auto tk2 = clock::now();

                cudaMemcpy(K_ao_[N]->get_pointer(), d_K, nbf2_bytes, cudaMemcpyDeviceToHost);
                auto tk3 = clock::now();

                ms_memcpy_h2d += std::chrono::duration<double, std::milli>(tk1 - tk0).count();
                ms_K_compute += std::chrono::duration<double, std::milli>(tk2 - tk1).count();
                ms_memcpy_d2h += std::chrono::duration<double, std::milli>(tk3 - tk2).count();
            } else {
                K_ao_[N]->zero();
            }
        }
    }

    auto t_end = clock::now();
    if (bench_) {
        double ms_alloc = std::chrono::duration<double, std::milli>(t_alloc - t0).count();
        double ms_wsquery = std::chrono::duration<double, std::milli>(t_ws - t_alloc).count();
        double ms_total = std::chrono::duration<double, std::milli>(t_end - t_total_start).count();
        outfile->Printf("    cuESTJK compute_JK: total=%7.2fms | alloc=%5.2fms ws=%5.2fms "
                        "J=%6.2fms K=%6.2fms memcpy(H2D)=%5.2fms memcpy(D2H)=%5.2fms "
                        "transpose=%5.2fms\n",
                        ms_total, ms_alloc, ms_wsquery, ms_J_compute, ms_K_compute,
                        ms_memcpy_h2d, ms_memcpy_d2h, ms_transpose);
    }
}

void cuESTJK::postiterations() { destroy_cuest_objects(); }

}  // namespace psi

#endif  // USING_cuEST
