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
#include "cubature.h"

#include "psi4/libmints/molecule.h"
#include "psi4/libmints/matrix.h"
#include "psi4/libmints/integral.h"
#include "psi4/libpsi4util/PsiOutStream.h"
#include "psi4/libpsi4util/process.h"
#include "psi4/liboptions/liboptions.h"
#include "psi4/libqt/qt.h"
#include "psi4/libpsi4util/exception.h"
#include "psi4/psi4-dec.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <vector>
#include "cuest_workspace_policy.h"

#include <cublas_v2.h>
#include <cusolverDn.h>

extern cublasHandle_t cublas_handle;

namespace psi {

namespace {

// Initial construction only: every BasisSet build can re-symmetrize the shared
// molecule, so a basis built first trails the current geometry by rounding.
// Measured on Z-matrix C2v/Td inputs over 16 alternating builds: at most 5.9
// ULPs at the molecule's coordinate scale, bounded rather than growing (C1 and
// Cartesian inputs: <= 0.6). Allow 16 such ULPs; scale-relative because
// rotation noise in a near-zero coordinate follows the molecule's extent, not
// that coordinate. Real displacements (move_atom, finite differences ~1e-3
// bohr) are ~1e10 larger. Later shell and non-C1 frame dependency keys remain exact.
double initial_shell_coordinate_tolerance(const Matrix& xyz) {
    double scale = 1.0;
    for (int a = 0; a < xyz.rowdim(); ++a)
        for (int k = 0; k < 3; ++k) scale = std::max(scale, std::abs(xyz.get(a, k)));
    return 16.0 * std::numeric_limits<double>::epsilon() * scale;
}

bool initial_shell_coordinate_matches(double actual, double expected, double tolerance) {
    return std::isfinite(actual) && std::isfinite(expected) && std::abs(actual - expected) <= tolerance;
}

// Plan construction must unwind on allocation/SDK failure. The older shared
// workspace helper exits on OOM and cannot provide that recovery contract.
bool uses_overlap_fit(const std::string& k_build) { return k_build == "GRID" || k_build == "GRID_FIT"; }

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

void release_plan_scratch(PlanWorkspace& ws) {
    if (!release_plan_workspace(ws.release()))
        throw PSIEXCEPTION("cuESTJK temporary workspace cleanup failed.");
}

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

struct PlanShells {
    std::vector<cuestAOShell_t> values;
    ~PlanShells() noexcept { for (auto shell : values) if (shell) cuestAOShellDestroy(shell); }
    void close() {
        for (auto& shell : values) {
            if (shell) CHECK_CUEST(cuestAOShellDestroy(shell));
            shell = nullptr;
        }
    }
};

template <typename T>
void key_value(std::string& key, const T& value) {
    key.append(reinterpret_cast<const char*>(&value), sizeof(value));
}

void key_double(std::string& key, double value) {
    if (!std::isfinite(value)) throw PSIEXCEPTION("cuESTJK plan dependencies must be finite.");
    key_value(key, value);
}

std::string shell_centers_key(const std::shared_ptr<BasisSet>& primary,
                              const std::shared_ptr<BasisSet>& auxiliary) {
    std::string key;
    for (const auto& basis : {primary, auxiliary}) {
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
        const auto mol = basis->molecule();
        const auto xyz = mol->geometry();
        key_value(key, mol->natom());
        for (int a = 0; a < mol->natom(); ++a)
            for (int k = 0; k < 3; ++k) key_double(key, xyz.get(a, k));
    }
    return key;
}

void basis_key(std::string& key, const std::shared_ptr<BasisSet>& basis, bool include_charges = true) {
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

cuESTJK::cuESTJK(std::shared_ptr<BasisSet> primary, std::shared_ptr<BasisSet> auxiliary, Options& options)
    : JK(primary),
      options_(options),
      auxiliary_(auxiliary),
      condition_(1.0E-12),
      pq_threshold_(1.0E-14),
      initialized_(false),
      cuest_primary_basis_(nullptr),
      cuest_auxiliary_basis_(nullptr),
      cuest_pair_list_(nullptr),
      cuest_df_plan_(nullptr),
      cuest_coulomb_compute_params_(nullptr),
      cuest_exchange_compute_params_(nullptr),
      cuest_nonsym_exchange_compute_params_(nullptr),
      // Set in preiterations(); the destructor and the plan rebuild both free
      // whatever is here, so they must not start out as garbage.
      cuest_pair_list_ws_ptr_(nullptr),
      cuest_dfint_plan_ws_ptr_(nullptr),
      pair_list_device_bytes_(0),
      dfint_plan_device_bytes_(0),
      jk_temp_device_bytes_(0)
{
    cuest_common::ensure_cuest_initialized();

    // cuEST's density-fitting integral plan requires a spherical-harmonic
    // auxiliary basis; the orbital (primary) basis may be Cartesian. Without
    // this check, a Cartesian aux basis fails deep inside cuEST with an
    // opaque "status code" error out of preiterations()/cuestDFIntPlan*.
    if (!auxiliary->has_puream() &&
        !(options.get_str("CUEST_J_BUILD") == "DIRECT" && options.get_str("CUEST_K_BUILD") != "DF")) {
        throw PSIEXCEPTION("cuESTJK requires a spherical-harmonic auxiliary (DF) basis set; "
                           "the auxiliary basis set '" + auxiliary->name() +
                           "' is Cartesian. Set DF_BASIS_SCF/DF_BASIS_MP2 to a basis with spherical "
                           "harmonics, or add 'puream true' scoped to the auxiliary basis if supported; "
                           "the orbital (primary) basis may remain Cartesian.");
    }

    condition_ = options.get_double("DF_FITTING_CONDITION");
    pq_threshold_ = options.get_double("INTS_TOLERANCE");
    dfk_slices_ = options.get_int("CUEST_DFK_SLICES");
    dfk_moduli_ = options.get_int("CUEST_DFK_MODULI");
    // A JK is tied to these BasisSet lifetimes. Geometry may subsequently
    // change on their molecules, but independent shell displacements may not.
    for (const auto& basis : {primary_, auxiliary_}) {
        const auto xyz = basis->molecule()->geometry();
        const double tolerance = initial_shell_coordinate_tolerance(xyz);
        for (int s = 0; s < basis->nshell(); ++s)
            for (int k = 0; k < 3; ++k)
                if (!initial_shell_coordinate_matches(basis->shell(s).coord(k),
                                                      xyz.get(basis->shell_to_center(s), k), tolerance))
                    throw PSIEXCEPTION("cuESTJK requires basis shell centers consistent with molecule geometry.");
    }
    shell_centers_ = shell_centers_key(primary_, auxiliary_);
    primary_natom_ = primary_->molecule()->natom();
    auxiliary_natom_ = auxiliary_->molecule()->natom();
    primary_symmetry_ = primary_->molecule()->schoenflies_symbol();
    // The zero-AO placeholder is a unit s function, not a zero-sized basis,
    // and has no molecular point group. Auxiliary symmetry is irrelevant when
    // Direct-J + Grid-K constructs neither a DF plan nor a GPU auxiliary basis.
    auxiliary_symmetry_ = (options.get_str("CUEST_J_BUILD") == "DIRECT" && options.get_str("CUEST_K_BUILD") != "DF")
                              ? "" : auxiliary_->molecule()->schoenflies_symbol();
    molecular_frame_ = molecular_frame_key(primary_, auxiliary_);
}

cuESTJK::~cuESTJK() noexcept {
    if (!destroy_cuest_objects())
        std::fprintf(stderr, "cuESTJK cleanup failed; GPU resources may remain until context teardown.\n");
}

std::string cuESTJK::current_plan_key() const {
    if (primary_->molecule()->natom() != primary_natom_ ||
        auxiliary_->molecule()->natom() != auxiliary_natom_ ||
        primary_->molecule()->schoenflies_symbol() != primary_symmetry_ ||
        (!auxiliary_symmetry_.empty() &&
         auxiliary_->molecule()->schoenflies_symbol() != auxiliary_symmetry_))
        throw PSIEXCEPTION("cuESTJK molecular topology/symmetry changed; construct new basis sets and JK.");
    // JK's base class constructs AO2USO once. Rebuilding only the backend plan
    // cannot refresh that symmetry transform for a displaced non-C1 frame.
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
    key_double(key, cutoff_overridden_ ? pq_threshold_ :
               (options_.get_str("SCREENING") == "NONE" ? 0.0 : options_.get_double("INTS_TOLERANCE")));
    key_value(key, do_J_);
    key_value(key, do_K_);
    key_value(key, do_wK_);
    key_value(key, integral_direct());
    key_value(key, options_.get_bool("CUEST_MIXED_PRECISION"));
    key_value(key, options_.get_int("CUEST_DFK_SLICES"));
    key_value(key, options_.get_int("CUEST_DFK_MODULI"));
    const auto j_build = options_.get_str("CUEST_J_BUILD");
    const auto k_build = options_.get_str("CUEST_K_BUILD");
    for (const auto& value : {j_build, k_build}) {
        key_value(key, value.size());
        key.append(value);
    }
    if (j_build == "DIRECT" && do_J_) {
        const auto jit = options_.get_str("CUEST_DIRECTJ_JIT");
        key_value(key, jit.size());
        key.append(jit);
        key_double(key, directj_density_threshold());
    }
    if (k_build != "DF" && (do_K_ || do_wK_)) {
        key_double(key, options_.get_double("CUEST_GRIDK_COLLOCATION_THRESHOLD"));
        key_value(key, options_.get_int("CUEST_GRIDK_WORKSPACE_MB"));
        if (uses_overlap_fit(k_build)) {
            key_double(key, options_.get_double("CUEST_GRIDK_FIT_ORTHO_CUTOFF"));
            key_double(key, options_.get_double("CUEST_GRIDK_FIT_CUTOFF"));
        }
        // Keep the exchange quadrature tied to the live DFT grid options, not
        // to CUEST_XC or the lifetime of a separate VBase/XC grid.
        for (const auto* name : {"DFT_RADIAL_SCHEME", "DFT_PRUNING_SCHEME", "DFT_GRID_NAME",
                                 "DFT_NUCLEAR_SCHEME", "DFT_BLOCK_SCHEME"}) {
            const auto value = options_.get_str(name);
            key_value(key, value.size());
            key.append(value);
        }
        for (const auto* name : {"DFT_RADIAL_POINTS", "DFT_SPHERICAL_POINTS",
                                 "DFT_BLOCK_MAX_POINTS", "DFT_BLOCK_MIN_POINTS"})
            key_value(key, options_.get_int(name));
        for (const auto* name : {"DFT_BS_RADIUS_ALPHA", "DFT_PRUNING_ALPHA", "DFT_WEIGHTS_TOLERANCE",
                                 "DFT_BASIS_TOLERANCE", "DFT_BLOCK_MAX_RADIUS"})
            key_double(key, options_.get_double(name));
        key_value(key, options_.get_bool("DFT_REMOVE_DISTANT_POINTS"));
    }
    return key;
}

void cuESTJK::build_cuest_basis(const std::shared_ptr<BasisSet>& basis, cuestAOBasis_t& result,
                               cuestWorkspace_t*& workspace) {
    PlanParameters<cuestAOShellParameters_t> shell_params(CUEST_AOSHELL_PARAMETERS);
    PlanShells shells;
    // Reserve before creating SDK objects so vector growth cannot leak a shell.
    shells.values.reserve(basis->nshell());
    const int natom = basis->molecule()->natom();
    std::vector<uint64_t> shells_per_atom(natom);
    for (int a = 0; a < natom; ++a) {
        shells_per_atom[a] = basis->nshell_on_center(a);
        for (int q = 0; q < basis->nshell_on_center(a); ++q) {
            const auto& shell = basis->shell(basis->shell_on_center(a, q));
            shells.values.push_back(nullptr);
            CHECK_CUEST(cuestAOShellCreate(cuest_handle, shell.is_pure() ? 1 : 0, shell.am(),
                                          shell.nprimitive(), shell.exps(), shell.coefs(), shell_params.get(),
                                          &shells.values.back()));
        }
    }
    PlanParameters<cuestAOBasisParameters_t> params(CUEST_AOBASIS_PARAMETERS);
    cuestWorkspaceDescriptor_t persistent{}, temporary{};
    CHECK_CUEST(cuestAOBasisCreateWorkspaceQuery(cuest_handle, natom, shells_per_atom.data(),
                shells.values.data(), params.get(), &persistent, &temporary, nullptr));
    workspace = plan_workspace(persistent).release();
    auto scratch = plan_workspace(temporary);
    CHECK_CUEST(cuestAOBasisCreate(cuest_handle, natom, shells_per_atom.data(), shells.values.data(),
                                 params.get(), workspace, scratch.get(), &result));
    release_plan_scratch(scratch);
    params.close();
    shells.close();
    shell_params.close();
}

void cuESTJK::preiterations()
{
    cuest_common::SCFProfileTimer timer("cuEST JK preiterations");
    try {
        if (cleanup_failed_) throw PSIEXCEPTION("cuESTJK cleanup failed; construct a new JK object.");
        condition_ = options_.get_double("DF_FITTING_CONDITION");
        const auto key = current_plan_key();
        // The handle is shared by interleaved objects: restore its mode even on hits.
        configure_math_mode();
        if (initialized_ && key == plan_key_) {
            if (print_ >= 3) outfile->Printf("    cuESTJK plan reused #%llu\n",
                                           static_cast<unsigned long long>(plan_creations_));
            return;
        }
        // Fail closed; never overlap two potentially huge plans during a rebuild.
        if (!destroy_cuest_objects()) throw PSIEXCEPTION("cuESTJK cleanup failed; construct a new JK object.");
        build_cuest_plan(key);
    } catch (...) {
        destroy_cuest_objects();
        throw;
    }
}

void cuESTJK::build_cuest_plan(const std::string& key) {
    cuest_common::SCFProfileTimer total("cuEST JK plan total");
    cuest_common::SCFProfileTimer phase("cuEST JK plan validation");
    gridk_ = options_.get_str("CUEST_K_BUILD") != "DF";
    directj_ = options_.get_str("CUEST_J_BUILD") == "DIRECT";
#ifndef PSI_CUEST_HAS_GRIDK
    if (gridk_)
        throw PSIEXCEPTION("CUEST_K_BUILD GRID requires cuEST's Grid-K API (cuEST >= 0.3), which the cuEST this "
                          "Psi4 was built against does not provide. DF-JK remains available.");
#endif
#ifndef PSI_CUEST_HAS_DIRECTJ
    if (directj_)
        throw PSIEXCEPTION("CUEST_J_BUILD DIRECT requires cuEST's Direct-J API (cuEST >= 0.3), which the cuEST this "
                          "Psi4 was built against does not provide. DF-JK remains available.");
#endif
    if (directj_ && !(options_.get_double("CUEST_DIRECTJ_DENSITY_THRESHOLD") >= 0.0))
        throw PSIEXCEPTION("CUEST_DIRECTJ_DENSITY_THRESHOLD must be nonnegative.");
    if (gridk_) {
        (void)gridk_workspace_bytes();  // Validate before allocating plans.
        if (!(options_.get_double("CUEST_GRIDK_COLLOCATION_THRESHOLD") >= 0.0))
            throw PSIEXCEPTION("CUEST_GRIDK_COLLOCATION_THRESHOLD must be nonnegative.");
        if (uses_overlap_fit(options_.get_str("CUEST_K_BUILD"))) {
            const auto cutoff = options_.get_double("CUEST_GRIDK_FIT_CUTOFF");
            if (!(cutoff > 0.0 && cutoff < 1.0)) throw PSIEXCEPTION("CUEST_GRIDK_FIT_CUTOFF must be in (0, 1).");
            if (!(options_.get_double("CUEST_GRIDK_FIT_ORTHO_CUTOFF") > 0.0))
                throw PSIEXCEPTION("CUEST_GRIDK_FIT_ORTHO_CUTOFF must be positive.");
        }
    }
    if (needs_df_plan() && !auxiliary_->has_puream())
        throw PSIEXCEPTION("cuESTJK requires a spherical-harmonic auxiliary basis for density fitting.");
    if (options_.get_int("CUEST_DFK_SLICES") <= 0 || options_.get_int("CUEST_DFK_MODULI") <= 0)
        throw PSIEXCEPTION("cuESTJK precision slice/modulus counts must be positive.");
    dfk_slices_ = options_.get_int("CUEST_DFK_SLICES");
    dfk_moduli_ = options_.get_int("CUEST_DFK_MODULI");
    if (!cutoff_overridden_)
        pq_threshold_ = options_.get_str("SCREENING") == "NONE" ? 0.0 : options_.get_double("INTS_TOLERANCE");
    if (pq_threshold_ < 0.0) throw PSIEXCEPTION("cuESTJK pair threshold must be nonnegative.");

    auto mol = primary_->molecule();
    size_t natom = mol->natom();
    const auto xyz = mol->geometry();
    if (needs_df_plan()) {
        const auto aux_xyz = auxiliary_->molecule()->geometry();
        if (auxiliary_->molecule()->natom() != natom)
            throw PSIEXCEPTION("cuESTJK primary and auxiliary must have the same molecular centers.");
        for (size_t a = 0; a < natom; ++a)
            for (int k = 0; k < 3; ++k)
                if (xyz.get(a, k) != aux_xyz.get(a, k))
                    throw PSIEXCEPTION("cuESTJK primary and auxiliary must have the same molecular centers.");
    }
    phase.next("cuEST JK primary basis");
    build_cuest_basis(primary_, cuest_primary_basis_, cuest_primary_basis_ws_);
    phase.next("cuEST JK auxiliary basis");
    if (needs_df_plan())
        build_cuest_basis(auxiliary_, cuest_auxiliary_basis_, cuest_auxiliary_basis_ws_);

    cuestWorkspaceDescriptor_t persistentWorkspaceDescriptor{}, temporaryWorkspaceDescriptor{};

    phase.next("cuEST JK pair parameters");
    // AO Pair List
    PlanParameters<cuestAOPairListParameters_t> pair_params(CUEST_AOPAIRLIST_PARAMETERS);

    phase.next("cuEST JK pair workspace query");
    CHECK_CUEST(cuestAOPairListCreateWorkspaceQuery(cuest_handle, cuest_primary_basis_,
        static_cast<uint64_t>(natom), xyz.pointer()[0], pq_threshold_, pair_params.get(),
        &persistentWorkspaceDescriptor, &temporaryWorkspaceDescriptor, nullptr));

    pair_list_device_bytes_ = persistentWorkspaceDescriptor.deviceBufferSizeInBytes;

    phase.next("cuEST JK pair workspace alloc");
    cuest_pair_list_ws_ptr_ = plan_workspace(persistentWorkspaceDescriptor).release();
    auto temporaryPairListWorkspace = plan_workspace(temporaryWorkspaceDescriptor);

    phase.next("cuEST JK pair create");
    CHECK_CUEST(cuestAOPairListCreate(cuest_handle, cuest_primary_basis_,
        static_cast<uint64_t>(natom), xyz.pointer()[0], pq_threshold_, pair_params.get(),
        cuest_pair_list_ws_ptr_, temporaryPairListWorkspace.get(), &cuest_pair_list_));
    phase.next("cuEST JK pair cleanup");
    release_plan_scratch(temporaryPairListWorkspace);
    pair_params.close();

    // Only retain a DF tensor when J or K actually uses density fitting.
    // In particular, Direct-J + Grid-K must not allocate a hidden DF plan.
    if (needs_df_plan()) {
        phase.next("cuEST JK DF parameters");
        // DF Int Plan List
        PlanParameters<cuestDFIntPlanParameters_t> dfint_params(CUEST_DFINTPLAN_PARAMETERS);

        if (integral_direct()) {
#if CUEST_VERSION >= 300
            if (options_.get_bool("CUEST_DEVICE_CG") || gridk_ || directj_)
                throw PSIEXCEPTION("CUEST_DF_INTEGRAL_DIRECT requires DF-JK and host-driven response.");
            const int32_t direct = 1;
            CHECK_CUEST(cuestParametersConfigure(CUEST_DFINTPLAN_PARAMETERS, dfint_params.get(),
                CUEST_DFINTPLAN_PARAMETERS_THREE_INDEX_INTEGRAL_DIRECT, &direct, sizeof(direct)));
#else
            throw PSIEXCEPTION("CUEST_DF_INTEGRAL_DIRECT requires cuEST 0.3 or later.");
#endif
        }

        // Match DFHelper's conditioned metric power, including its relative
        // eigenvalue cutoff. SDK defaults (QR and 1e-12) do not implement
        // DF_FITTING_CONDITION and can retain different auxiliary modes.
        const int32_t relative_conditioning = 1;
        const auto fitting_algorithm = CUEST_DFINTPLAN_PARAMETERS_FITTING_ALGORITHM_MATRIXPOWER;
        CHECK_CUEST(cuestParametersConfigure(
            CUEST_DFINTPLAN_PARAMETERS, dfint_params.get(),
            CUEST_DFINTPLAN_PARAMETERS_FITTING_CUTOFF, &condition_, sizeof(condition_)));
        CHECK_CUEST(cuestParametersConfigure(
            CUEST_DFINTPLAN_PARAMETERS, dfint_params.get(),
            CUEST_DFINTPLAN_PARAMETERS_FITTING_RELATIVE_CONDITIONING,
            &relative_conditioning, sizeof(relative_conditioning)));
        CHECK_CUEST(cuestParametersConfigure(
            CUEST_DFINTPLAN_PARAMETERS, dfint_params.get(),
            CUEST_DFINTPLAN_PARAMETERS_FITTING_ALGORITHM,
            &fitting_algorithm, sizeof(fitting_algorithm)));

        // Psi4 and cuEST both represent exact exchange as alpha / r + beta erf(omega r) / r.
        double exchange_fraction = omega_alpha_;
        double lrc_exchange_fraction = omega_beta_;
        double lr_exchange_omega = omega_;

        // Set omega parameters.
        CHECK_CUEST(cuestParametersConfigure(
            CUEST_DFINTPLAN_PARAMETERS,
            dfint_params.get(),
            CUEST_DFINTPLAN_PARAMETERS_EXCHANGE_FRACTION,
            &exchange_fraction,
            sizeof(double)));

        CHECK_CUEST(cuestParametersConfigure(
            CUEST_DFINTPLAN_PARAMETERS,
            dfint_params.get(),
            CUEST_DFINTPLAN_PARAMETERS_LRC_EXCHANGE_FRACTION,
            &lrc_exchange_fraction,
            sizeof(double)));

        CHECK_CUEST(cuestParametersConfigure(
            CUEST_DFINTPLAN_PARAMETERS,
            dfint_params.get(),
            CUEST_DFINTPLAN_PARAMETERS_LRC_EXCHANGE_OMEGA,
            &lr_exchange_omega,
            sizeof(double)));

        phase.next("cuEST JK DF workspace query");
        CHECK_CUEST(cuestDFIntPlanCreateWorkspaceQuery(cuest_handle,
            cuest_primary_basis_, cuest_auxiliary_basis_, cuest_pair_list_,
            dfint_params.get(), &persistentWorkspaceDescriptor, &temporaryWorkspaceDescriptor, nullptr));

        dfint_plan_device_bytes_ = persistentWorkspaceDescriptor.deviceBufferSizeInBytes;

        if (print_ >= 3 || force_integral_direct_) {
            outfile->Printf("    cuEST DF plan (%s): persistent %zu bytes, creation scratch %zu bytes\n",
                            integral_direct() ? "integral-direct" : "cached", dfint_plan_device_bytes_,
                            static_cast<size_t>(temporaryWorkspaceDescriptor.deviceBufferSizeInBytes));
        }
        phase.next("cuEST JK DF workspace alloc");
        cuest_dfint_plan_ws_ptr_ = plan_workspace(persistentWorkspaceDescriptor).release();
        auto temporaryDFIntPlanWorkspace = plan_workspace(temporaryWorkspaceDescriptor);

        phase.next("cuEST JK DF plan create");
        CHECK_CUEST(cuestDFIntPlanCreate(cuest_handle,
            cuest_primary_basis_, cuest_auxiliary_basis_, cuest_pair_list_,
            dfint_params.get(), cuest_dfint_plan_ws_ptr_, temporaryDFIntPlanWorkspace.get(), &cuest_df_plan_));
        // Count SDK creations, including a creation followed by a later configure
        // failure, rather than counting initialize() calls or comparing matrices.
        if (plan_creations_ != std::numeric_limits<uint64_t>::max()) ++plan_creations_;
        if (print_ >= 3) outfile->Printf("    cuESTJK plan created #%llu\n",
                                       static_cast<unsigned long long>(plan_creations_));
        phase.next("cuEST JK DF cleanup");
        release_plan_scratch(temporaryDFIntPlanWorkspace);
        dfint_params.close();

        phase.next("cuEST JK compute configuration");
        // Create J/K parameters
        CHECK_CUEST(cuestParametersCreate(CUEST_DFCOULOMBCOMPUTE_PARAMETERS, reinterpret_cast<void**>(&cuest_coulomb_compute_params_)));
        CHECK_CUEST(cuestParametersCreate(CUEST_DFSYMMETRICEXCHANGECOMPUTE_PARAMETERS, reinterpret_cast<void**>(&cuest_exchange_compute_params_)));
        CHECK_CUEST(cuestParametersCreate(CUEST_DFNONSYMMETRICEXCHANGECOMPUTE_PARAMETERS, reinterpret_cast<void**>(&cuest_nonsym_exchange_compute_params_)));

        // Set J & K compute parameters
        CHECK_CUEST(cuestParametersConfigure(
            CUEST_DFSYMMETRICEXCHANGECOMPUTE_PARAMETERS,
            cuest_exchange_compute_params_,
            CUEST_DFSYMMETRICEXCHANGECOMPUTE_PARAMETERS_INT8_SLICE_COUNT,
            &dfk_slices_,
            sizeof(uint64_t)));

        CHECK_CUEST(cuestParametersConfigure(
            CUEST_DFSYMMETRICEXCHANGECOMPUTE_PARAMETERS,
            cuest_exchange_compute_params_,
            CUEST_DFSYMMETRICEXCHANGECOMPUTE_PARAMETERS_INT8_MODULUS_COUNT,
            &dfk_moduli_,
            sizeof(uint64_t)));

        // The nonsymmetric exchange kernel has the same two emulated-GEMM knobs and
        // must be given the same values: a K built with C_left != C_right would
        // otherwise carry a different precision from the K built beside it in the
        // same SAPT term.
        CHECK_CUEST(cuestParametersConfigure(
            CUEST_DFNONSYMMETRICEXCHANGECOMPUTE_PARAMETERS,
            cuest_nonsym_exchange_compute_params_,
            CUEST_DFNONSYMMETRICEXCHANGECOMPUTE_PARAMETERS_INT8_SLICE_COUNT,
            &dfk_slices_,
            sizeof(uint64_t)));

        CHECK_CUEST(cuestParametersConfigure(
            CUEST_DFNONSYMMETRICEXCHANGECOMPUTE_PARAMETERS,
            cuest_nonsym_exchange_compute_params_,
            CUEST_DFNONSYMMETRICEXCHANGECOMPUTE_PARAMETERS_INT8_MODULUS_COUNT,
            &dfk_moduli_,
            sizeof(uint64_t)));

    }  // needs_df_plan()

#ifdef PSI_CUEST_HAS_DIRECTJ
    if (directj_ && do_J_) build_directj_plan();
#endif
#ifdef PSI_CUEST_HAS_GRIDK
    if (gridk_ && (do_K_ || do_wK_)) build_gridk_plan();
#endif
    if (!needs_df_plan()) {
        if (plan_creations_ != std::numeric_limits<uint64_t>::max()) ++plan_creations_;
        if (print_ >= 3) outfile->Printf("    cuESTJK plan created #%llu\n",
                                       static_cast<unsigned long long>(plan_creations_));
    }

    // Publish validity only after every create/configure succeeded.
    plan_key_ = key;
    initialized_ = true;

    if (print_) {
        // Report what the card is actually being asked for.  Every other JK
        // builder prints its memory. Fixed integral plans still have no
        // out-of-core fallback; the Grid-K variable scratch budget is separate.
        // Include queried sizes and free memory instead of a bare CUDA OOM.
        size_t dev_free = 0, dev_total = 0;
        const bool have_dev = cuest_common::device_memory(&dev_free, &dev_total);
        outfile->Printf("    Device memory, AO pair list:  %8.3f [GiB]\n",
                        pair_list_device_bytes_ * cuest_common::to_gib);
        outfile->Printf("    Device memory, explicit JK plans: %8.3f [GiB]\n",
                        explicit_plan_device_bytes() * cuest_common::to_gib);
        if (cuest_df_plan_)
            outfile->Printf("    Device memory, DF int plan:   %8.3f [GiB]\n",
                            dfint_plan_device_bytes_ * cuest_common::to_gib);
#ifdef PSI_CUEST_HAS_DIRECTJ
        if (cuest_directj_plan_)
            outfile->Printf("    Device memory, Direct-J plan: %8.3f [GiB]\n",
                            directj_plan_device_bytes_ * cuest_common::to_gib);
#endif
#ifdef PSI_CUEST_HAS_GRIDK
        if (cuest_gridk_plan_)
            outfile->Printf("    Device memory, Grid-K plan:   %8.3f [GiB]\n",
                            gridk_plan_device_bytes_ * cuest_common::to_gib);
#endif
        if (have_dev) {
            outfile->Printf("    Device memory, free/total:    %8.3f / %.3f [GiB]\n",
                            dev_free * cuest_common::to_gib, dev_total * cuest_common::to_gib);
        }
        outfile->Printf("\n");
    }
}

void cuESTJK::query_coulomb_workspace(cuestWorkspaceDescriptor_t* desc,
                                      const double* density, double* coulomb, size_t count) {
    if (directj_) {
#ifdef PSI_CUEST_HAS_DIRECTJ
        CHECK_CUEST(cuestDirectCoulombComputeWorkspaceQuery(
            cuest_handle, cuest_directj_plan_, cuest_directj_params_, desc, count, density, coulomb));
        return;
#else
        throw PSIEXCEPTION("CUEST_J_BUILD DIRECT is unavailable in this cuEST build.");
#endif
    }
    if (count != 1) throw PSIEXCEPTION("cuESTJK: DF Coulomb takes one density per call.");
    CHECK_CUEST(cuestDFCoulombComputeWorkspaceQuery(
        cuest_handle, cuest_df_plan_, cuest_coulomb_compute_params_, desc, density, coulomb));
}

void cuESTJK::compute_coulomb(cuestWorkspace_t* scratch, const double* density, double* coulomb, size_t count) {
    CuestResponseProfile profile(options_.get_bool("CUEST_RESPONSE_PROFILE"), "cuEST response: J");
    if (directj_) {
#ifdef PSI_CUEST_HAS_DIRECTJ
        // J depends only on the symmetric part of D; the cuEST J API accepts
        // general signed densities. K continues to receive the full D.
        scale_directj_screen(density, count);
        CHECK_CUEST(cuestDirectCoulombCompute(
            cuest_handle, cuest_directj_plan_, cuest_directj_params_, scratch, count, density, coulomb));
        return;
#else
        throw PSIEXCEPTION("CUEST_J_BUILD DIRECT is unavailable in this cuEST build.");
#endif
    }
    if (count != 1) throw PSIEXCEPTION("cuESTJK: DF Coulomb takes one density per call.");
    CHECK_CUEST(cuestDFCoulombCompute(
        cuest_handle, cuest_df_plan_, cuest_coulomb_compute_params_, scratch, density, coulomb));
}

#ifdef PSI_CUEST_HAS_DIRECTJ
void cuESTJK::build_directj_plan() {
    PlanParameters<cuestDirectIntPlanParameters_t> params(CUEST_DIRECTINTPLAN_PARAMETERS);
    cuestWorkspaceDescriptor_t persistent{}, temporary{};
    CHECK_CUEST(cuestDirectIntPlanCreateWorkspaceQuery(
        cuest_handle, cuest_primary_basis_, cuest_pair_list_, params.get(),
        &persistent, &temporary, nullptr));
    directj_plan_device_bytes_ = persistent.deviceBufferSizeInBytes;
    cuest_directj_plan_ws_ = plan_workspace(persistent).release();
    auto scratch = plan_workspace(temporary);
    CHECK_CUEST(cuestDirectIntPlanCreate(
        cuest_handle, cuest_primary_basis_, cuest_pair_list_, params.get(),
        cuest_directj_plan_ws_, scratch.get(), &cuest_directj_plan_));
    release_plan_scratch(scratch);
    params.close();
    CHECK_CUEST(cuestParametersCreate(CUEST_DIRECTCOULOMBCOMPUTE_PARAMETERS,
                                     reinterpret_cast<void**>(&cuest_directj_params_)));
    // Preserve the SDK's architecture/toolkit-aware default rather than
    // disabling its CUDA 13 JIT path. Explicit modes permit same-input
    // validation and tuning without changing the Coulomb approximation.
    const auto jit_policy = options_.get_str("CUEST_DIRECTJ_JIT");
    if (jit_policy != "DEFAULT") {
        const cuestJITUsageMode_t jit = jit_policy == "ON" ? CUEST_JIT_USAGE_MODE_ON
                                                         : CUEST_JIT_USAGE_MODE_OFF;
        CHECK_CUEST(cuestParametersConfigure(
            CUEST_DIRECTCOULOMBCOMPUTE_PARAMETERS, cuest_directj_params_,
            CUEST_DIRECTCOULOMBCOMPUTE_PARAMETERS_JIT_USAGE_MODE, &jit, sizeof(jit)));
    }
    // The AO pair list follows INTS_TOLERANCE; the density-weighted Schwarz
    // screen follows it too unless CUEST_DIRECTJ_DENSITY_THRESHOLD is set.
    const double threshold = directj_density_threshold();
    CHECK_CUEST(cuestParametersConfigure(
        CUEST_DIRECTCOULOMBCOMPUTE_PARAMETERS, cuest_directj_params_,
        CUEST_DIRECTCOULOMBCOMPUTE_PARAMETERS_DENSITY_SCHWARZ_THRESHOLD, &threshold, sizeof(double)));
}
#endif

#ifdef PSI_CUEST_HAS_GRIDK
void cuESTJK::build_gridk_plan() {
    // The exchange quadrature follows the DFT_* grid options; it is a separate
    // GPU-resident grid from any XC grid.
    gridk_grid_ = std::make_unique<DFTGrid>(primary_->molecule(), primary_, options_, true);

    // Same operator convention as the DF plan: alpha / r + beta erf(omega r) / r.
    // A non-LRC functional still carries x_beta = 1 with omega = 0; do not hand
    // cuEST a long-range fraction without a range-separation parameter.
    double alpha = omega_alpha_;
    double beta = (omega_ == 0.0) ? 0.0 : omega_beta_;
    double omega = (beta == 0.0 && std::isfinite(omega_)) ? 0.0 : omega_;

    PlanParameters<cuestGridKIntPlanParameters_t> params(CUEST_GRIDKINTPLAN_PARAMETERS);
    const double collocation = options_.get_double("CUEST_GRIDK_COLLOCATION_THRESHOLD");
    CHECK_CUEST(cuestParametersConfigure(CUEST_GRIDKINTPLAN_PARAMETERS, params.get(),
                CUEST_GRIDKINTPLAN_PARAMETERS_THRESHOLD_COLLOCATION, &collocation, sizeof(double)));
    CHECK_CUEST(cuestParametersConfigure(CUEST_GRIDKINTPLAN_PARAMETERS, params.get(),
                CUEST_GRIDKINTPLAN_PARAMETERS_EXCHANGE_FRACTION, &alpha, sizeof(double)));
    CHECK_CUEST(cuestParametersConfigure(CUEST_GRIDKINTPLAN_PARAMETERS, params.get(),
                CUEST_GRIDKINTPLAN_PARAMETERS_LRC_EXCHANGE_FRACTION, &beta, sizeof(double)));
    CHECK_CUEST(cuestParametersConfigure(CUEST_GRIDKINTPLAN_PARAMETERS, params.get(),
                CUEST_GRIDKINTPLAN_PARAMETERS_LRC_EXCHANGE_OMEGA, &omega, sizeof(double)));

    // Overlap fit: dress the collocation so the quadrature reproduces the
    // analytic overlap on the retained subspace, removing most of the grid error.
    const bool fit = uses_overlap_fit(options_.get_str("CUEST_K_BUILD"));
    if (fit) {
        const cuestGridKIntPlanParametersFittingAlgorithm_t algorithm =
            CUEST_GRIDKINTPLAN_PARAMETERS_FITTING_ALGORITHM_OVERLAP_SYMMETRIC;
        const double ortho_cutoff = options_.get_double("CUEST_GRIDK_FIT_ORTHO_CUTOFF");
        const double fit_cutoff = options_.get_double("CUEST_GRIDK_FIT_CUTOFF");
        CHECK_CUEST(cuestParametersConfigure(CUEST_GRIDKINTPLAN_PARAMETERS, params.get(),
                    CUEST_GRIDKINTPLAN_PARAMETERS_FITTING_ALGORITHM, &algorithm, sizeof(algorithm)));
        CHECK_CUEST(cuestParametersConfigure(CUEST_GRIDKINTPLAN_PARAMETERS, params.get(),
                    CUEST_GRIDKINTPLAN_PARAMETERS_FITTING_ORTHOGONALIZATION_CUTOFF, &ortho_cutoff, sizeof(double)));
        CHECK_CUEST(cuestParametersConfigure(CUEST_GRIDKINTPLAN_PARAMETERS, params.get(),
                    CUEST_GRIDKINTPLAN_PARAMETERS_FITTING_CUTOFF, &fit_cutoff, sizeof(double)));
    }

    // cuEST 0.3 builds Grid-K on a one-electron integral plan (overlap for the fit).
    {
        PlanParameters<cuestOEIntPlanParameters_t> oe_params(CUEST_OEINTPLAN_PARAMETERS);
        cuestWorkspaceDescriptor_t persistent{}, temporary{};
        CHECK_CUEST(cuestOEIntPlanCreateWorkspaceQuery(cuest_handle, cuest_primary_basis_, cuest_pair_list_,
                                                       oe_params.get(), &persistent, &temporary, nullptr));
        gridk_oeint_plan_device_bytes_ = persistent.deviceBufferSizeInBytes;
        cuest_gridk_oeint_plan_ws_ = plan_workspace(persistent).release();
        auto scratch = plan_workspace(temporary);
        CHECK_CUEST(cuestOEIntPlanCreate(cuest_handle, cuest_primary_basis_, cuest_pair_list_, oe_params.get(),
                                         cuest_gridk_oeint_plan_ws_, scratch.get(), &cuest_gridk_oeint_plan_));
        release_plan_scratch(scratch);
        oe_params.close();
    }

    cuestWorkspaceDescriptor_t variable{}, persistent{}, temporary{};
    variable.deviceBufferSizeInBytes = gridk_workspace_bytes();
    CHECK_CUEST(cuestGridKIntPlanCreateWorkspaceQuery(
        cuest_handle, gridk_grid_->cuest_grid(), cuest_gridk_oeint_plan_, params.get(), &variable,
        &persistent, &temporary, nullptr));
    gridk_plan_device_bytes_ = persistent.deviceBufferSizeInBytes + gridk_oeint_plan_device_bytes_;
    cuest_gridk_plan_ws_ = plan_workspace(persistent).release();
    auto scratch = plan_workspace(temporary);
    CHECK_CUEST(cuestGridKIntPlanCreate(
        cuest_handle, gridk_grid_->cuest_grid(), cuest_gridk_oeint_plan_, params.get(), &variable,
        cuest_gridk_plan_ws_, scratch.get(), &cuest_gridk_plan_));
    release_plan_scratch(scratch);
    if (fit && print_) {
        uint64_t nmo = 0;
        double lo = 0.0, hi = 0.0;
        CHECK_CUEST(cuestQuery(cuest_handle, CUEST_GRIDKINTPLAN, cuest_gridk_plan_, CUEST_GRIDKINTPLAN_FITTING_NUM_MO,
                               &nmo, sizeof(nmo)));
        CHECK_CUEST(cuestQuery(cuest_handle, CUEST_GRIDKINTPLAN, cuest_gridk_plan_,
                               CUEST_GRIDKINTPLAN_FITTING_MIN_EIGENVALUE, &lo, sizeof(lo)));
        CHECK_CUEST(cuestQuery(cuest_handle, CUEST_GRIDKINTPLAN, cuest_gridk_plan_,
                               CUEST_GRIDKINTPLAN_FITTING_MAX_EIGENVALUE, &hi, sizeof(hi)));
        outfile->Printf("    Grid-K overlap fit: %llu of %d functions retained, quadrature overlap eigenvalues [%.3e, %.3e]\n\n",
                        static_cast<unsigned long long>(nmo), primary_->nbf(), lo, hi);
    }
    params.close();
    CHECK_CUEST(cuestParametersCreate(CUEST_GRIDKSYMMETRICEXCHANGECOMPUTE_PARAMETERS,
                                     reinterpret_cast<void**>(&cuest_gridk_exchange_params_)));
    CHECK_CUEST(cuestParametersCreate(CUEST_GRIDKNONSYMMETRICEXCHANGECOMPUTE_PARAMETERS,
                                     reinterpret_cast<void**>(&cuest_gridk_nonsym_exchange_params_)));
}

void cuESTJK::compute_gridk_JK() {
    if (D_ao_.empty() || (!do_J_ && !do_K_)) return;
    using clock = std::chrono::high_resolution_clock;
    const auto start = clock::now();
    const size_t nbf = primary_->nbf();
    const size_t bytes = nbf * nbf * sizeof(double);
    const size_t ndensity = D_ao_.size();
    const auto budget = gridk_workspace_bytes();
    const auto check_cuda = [](cudaError_t status) {
        if (status != cudaSuccess)
            throw PSIEXCEPTION(std::string("cuESTJK Grid-K CUDA error: ") + cudaGetErrorString(status));
    };
    // Several densities (e.g. per-orbital F-SAPT potentials) go to cuEST in
    // one call so the SDK can share integral work across them. Direct-J needs
    // the batch count; DF-J still takes one density per call.
    const int requested = options_.get_int("CUEST_GRIDK_JK_BATCH_SIZE");
    if (requested < 0) throw PSIEXCEPTION("CUEST_GRIDK_JK_BATCH_SIZE must be nonnegative.");
    const size_t per_density = bytes * (1 + size_t(do_J_) + size_t(do_K_));
    size_t free_bytes = 0, total_bytes = 0;
    const bool have_dev = cuest_common::device_memory(&free_bytes, &total_bytes);
    size_t batch = 1;
    if (directj_ || !do_J_) {
        if (requested) {
            batch = std::min<size_t>(requested, ndensity);
        } else {
            // Staging for the batch stays within 2 GiB and an eighth of free memory.
            const size_t staging = have_dev ? std::min<size_t>(size_t(2) << 30, free_bytes / 8) : size_t(256) << 20;
            batch = std::max<size_t>(1, std::min(ndensity, staging / per_density));
        }
    }

    // Direct-J screens every density of a call with one threshold scaled by the
    // smallest max|D| (scale_directj_screen). Start a new call when a density's
    // max|D| differs 100x from the first of the call, so one tiny density cannot
    // strip the screening from the rest.
    std::vector<double> magnitude(ndensity, 0.0);
    if (directj_ && do_J_)
        for (size_t n = 0; n < ndensity; ++n) {
            const double* d = D_ao_[n]->get_pointer();
            const size_t m = static_cast<size_t>(D_ao_[n]->rowdim()) * D_ao_[n]->coldim();
            for (size_t i = 0; i < m; ++i) magnitude[n] = std::max(magnitude[n], std::abs(d[i]));
        }
    const auto density_groups = [&](size_t limit) {
        std::vector<std::pair<size_t, size_t>> out;
        for (size_t n = 0; n < ndensity; ++n) {
            const bool fresh = out.empty() || out.back().second == limit ||
                               (magnitude[n] > 0.0 && magnitude[out.back().first] > 0.0 &&
                                (magnitude[n] > 100.0 * magnitude[out.back().first] ||
                                 100.0 * magnitude[n] < magnitude[out.back().first]));
            if (fresh) out.emplace_back(n, 1);
            else ++out.back().second;
        }
        return out;
    };
    std::vector<std::pair<size_t, size_t>> groups;
    cuestWorkspaceDescriptor_t j_desc{}, k_desc{}, variable{};
    variable.deviceBufferSizeInBytes = budget;
    cuestWorkspaceDescriptor_t matrix_desc{};
    PlanWorkspace density, coulomb, exchange;
    double *d_D = nullptr, *d_J = nullptr, *d_K = nullptr;
    // Query the SDK scratch for both the full and the final partial batch; an
    // automatic batch halves until staging plus scratch fits in half the free memory.
    const auto query = [&](size_t count) {
        cuestWorkspaceDescriptor_t j{}, k{};
        if (do_J_) query_coulomb_workspace(&j, d_D, d_J, count);
        if (do_K_) {
            if (lr_symmetric_) {
                CHECK_CUEST(cuestGridKSymmetricExchangeComputeWorkspaceQuery(
                    cuest_handle, cuest_gridk_plan_, cuest_gridk_exchange_params_, &variable, &k,
                    count, d_D, d_K));
            } else {
                CHECK_CUEST(cuestGridKNonsymmetricExchangeComputeWorkspaceQuery(
                    cuest_handle, cuest_gridk_plan_, cuest_gridk_nonsym_exchange_params_, &variable, &k,
                    count, d_D, d_K));
            }
        }
        j_desc.hostBufferSizeInBytes = std::max(j_desc.hostBufferSizeInBytes, j.hostBufferSizeInBytes);
        j_desc.deviceBufferSizeInBytes = std::max(j_desc.deviceBufferSizeInBytes, j.deviceBufferSizeInBytes);
        k_desc.hostBufferSizeInBytes = std::max(k_desc.hostBufferSizeInBytes, k.hostBufferSizeInBytes);
        k_desc.deviceBufferSizeInBytes = std::max(k_desc.deviceBufferSizeInBytes, k.deviceBufferSizeInBytes);
    };
    for (;;) {
        matrix_desc.deviceBufferSizeInBytes = bytes * batch;
        density = plan_workspace(matrix_desc);
        coulomb = do_J_ ? plan_workspace(matrix_desc) : PlanWorkspace{};
        exchange = do_K_ ? plan_workspace(matrix_desc) : PlanWorkspace{};
        d_D = reinterpret_cast<double*>(density->deviceBuffer);
        d_J = do_J_ ? reinterpret_cast<double*>(coulomb->deviceBuffer) : nullptr;
        d_K = do_K_ ? reinterpret_cast<double*>(exchange->deviceBuffer) : nullptr;
        j_desc = cuestWorkspaceDescriptor_t{};
        k_desc = cuestWorkspaceDescriptor_t{};
        groups = density_groups(batch);
        std::vector<size_t> counts;
        for (const auto& g : groups) counts.push_back(g.second);
        std::sort(counts.begin(), counts.end());
        counts.erase(std::unique(counts.begin(), counts.end()), counts.end());
        for (size_t c : counts) query(c);
        const size_t scratch_bytes = std::max(j_desc.deviceBufferSizeInBytes, k_desc.deviceBufferSizeInBytes);
        if (requested || batch == 1 || !have_dev || per_density * batch + scratch_bytes <= free_bytes / 2) break;
        batch = (batch + 1) / 2;
    }
    cuestWorkspaceDescriptor_t total{};
    total.hostBufferSizeInBytes = std::max(j_desc.hostBufferSizeInBytes, k_desc.hostBufferSizeInBytes);
    total.deviceBufferSizeInBytes = std::max(j_desc.deviceBufferSizeInBytes, k_desc.deviceBufferSizeInBytes);
    const bool report = jk_temp_device_bytes_ != total.deviceBufferSizeInBytes ||
                        last_gridk_budget_bytes_ != budget || last_gridk_batch_ != batch;
    jk_temp_device_bytes_ = total.deviceBufferSizeInBytes;
    last_gridk_budget_bytes_ = budget;
    last_gridk_batch_ = batch;
    if (print_ && report) {
        outfile->Printf("    Device memory, Grid-K variable budget: %8.3f [GiB]\n",
                        budget * cuest_common::to_gib);
        outfile->Printf("    Densities per J/Grid-K call:   %8zu\n", batch);
        outfile->Printf("    Device memory, J scratch query: %8.3f [GiB]\n",
                        j_desc.deviceBufferSizeInBytes * cuest_common::to_gib);
        outfile->Printf("    Device memory, Grid-K scratch query: %8.3f [GiB]\n",
                        k_desc.deviceBufferSizeInBytes * cuest_common::to_gib);
        outfile->Printf("    Device memory, JK AO staging: %8.3f [GiB]\n",
                        per_density * batch * cuest_common::to_gib);
        outfile->Printf("    Device memory, J/Grid-K shared scratch: %8.3f [GiB]\n\n",
                        jk_temp_device_bytes_ * cuest_common::to_gib);
    }
    auto scratch = plan_workspace(total);
    for (const auto& [first, count] : groups) {
        for (size_t n = 0; n < count; ++n)
            check_cuda(cudaMemcpy(d_D + n * nbf * nbf, D_ao_[first + n]->get_pointer(), bytes,
                                  cudaMemcpyHostToDevice));
        if (do_J_) {
            if (directj_) {
                compute_coulomb(scratch.get(), d_D, d_J, count);
            } else {
                for (size_t n = 0; n < count; ++n)
                    compute_coulomb(scratch.get(), d_D + n * nbf * nbf, d_J + n * nbf * nbf);
            }
            check_cuda(cudaDeviceSynchronize());
            for (size_t n = 0; n < count; ++n)
                check_cuda(cudaMemcpy(J_ao_[first + n]->get_pointer(), d_J + n * nbf * nbf, bytes,
                                      cudaMemcpyDeviceToHost));
        }
        if (do_K_) {
            // A response density is signed and generally nonsymmetric. Never
            // symmetrize D (or the returned K) to use the cheaper SCF kernel.
            CuestResponseProfile profile(options_.get_bool("CUEST_RESPONSE_PROFILE"), "cuEST response: K");
            if (lr_symmetric_) {
                CHECK_CUEST(cuestGridKSymmetricExchangeCompute(
                    cuest_handle, cuest_gridk_plan_, cuest_gridk_exchange_params_, &variable,
                    scratch.get(), count, d_D, d_K));
            } else {
                CHECK_CUEST(cuestGridKNonsymmetricExchangeCompute(
                    cuest_handle, cuest_gridk_plan_, cuest_gridk_nonsym_exchange_params_, &variable,
                    scratch.get(), count, d_D, d_K));
            }
            profile.stop();
            check_cuda(cudaDeviceSynchronize());
            for (size_t n = 0; n < count; ++n)
                check_cuda(cudaMemcpy(K_ao_[first + n]->get_pointer(), d_K + n * nbf * nbf, bytes,
                                      cudaMemcpyDeviceToHost));
        }
    }
    // Check asynchronous kernel errors before releasing any of their buffers.
    check_cuda(cudaDeviceSynchronize());
    if (bench_)
        outfile->Printf("    cuESTJK compute_JK (%s + Grid-K): total=%7.2fms\n",
                        directj_ ? "Direct-J" : "DF-J",
                        std::chrono::duration<double, std::milli>(clock::now() - start).count());
}
#endif

SharedMatrix cuESTJK::df_pair_dots(const SharedMatrix& left1, const SharedMatrix& right1,
                                   const SharedMatrix& left2, const SharedMatrix& right2) {
    const size_t nao = primary_->nbf(), nq = auxiliary_->nbf();
    const size_t na = left1->ncol(), nb = right1->ncol();
    if (!cuest_df_plan_ || omega_alpha_ != 1.0 || omega_beta_ != 0.0)
        throw PSIEXCEPTION("DF orbital-pair dots require an initialized full Coulomb plan.");
    for (const auto& c : {left1, right1, left2, right2})
        if (c->nirrep() != 1 || c->nrow() != nao) throw PSIEXCEPTION("Invalid DFMO orbital coefficients.");
    if (left2->ncol() != na || right2->ncol() != nb)
        throw PSIEXCEPTION("DFMO pair factors must have the same shape.");
    auto result = std::make_shared<Matrix>("DF orbital-pair dots", na, nb);
    if (!na || !nb) return result;

    configure_math_mode();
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
    auto upload = [&](const SharedMatrix& first, const SharedMatrix& second, size_t offset, size_t count, double* target) {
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
            CHECK_CUEST(cuestDFMOIntegralsComputeWorkspaceQuery(cuest_handle, cuest_df_plan_, params.get(), &variable,
                                                                &temp, 2, nl, nr, dl, dr, factors));
            auto scratch = plan_workspace(temp);
            CHECK_CUEST(cuestDFMOIntegralsCompute(cuest_handle, cuest_df_plan_, params.get(), &variable,
                                                  scratch.get(), 2, nl, nr, dl, dr, factors));
            check(cudaDeviceSynchronize());
            // Both tensors have layout [Q,a,b]. Each batch reads one strided Q vector
            // from each factor. Only the resulting [a,b] dots cross back to the host.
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
    // A fitted DFMO tensor B[Q,i,mu] is a column-major matrix with nao rows.
    // Sum K(mu,nu) = B_left(Q,i,mu) B_right(Q,i,nu) in occupied tiles.
    const size_t nao = primary_->nbf(), nq = auxiliary_->nbf();
    const size_t count = lr_symmetric_ ? 1 : 2;
    const uint64_t nr[2] = {nao, nao};
    size_t free_bytes = 0, total_bytes = 0;
    if (!cuest_common::device_memory(&free_bytes, &total_bytes))
        throw PSIEXCEPTION("Cannot size the cuEST integral-direct exchange workspace.");
    const size_t fixed = sizeof(double) * count * nao * nao;
    const size_t per_occ = sizeof(double) * count * nao * (nq + 1);
    // Leave room for concurrent SDK allocations and include the queried scratch.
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
        CHECK_CUEST(cuestDFMOIntegralsComputeWorkspaceQuery(cuest_handle, cuest_df_plan_, params.get(), &variable,
                                                            &desc, count, nl, nr, nullptr, nullptr, nullptr));
        return desc;
    };
    while (block) {
        scratch_size = query(block);
        if (nocc % block) {
            auto last = query(nocc % block);
            scratch_size.deviceBufferSizeInBytes = std::max(scratch_size.deviceBufferSizeInBytes, last.deviceBufferSizeInBytes);
            scratch_size.hostBufferSizeInBytes = std::max(scratch_size.hostBufferSizeInBytes, last.hostBufferSizeInBytes);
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
        if (error != cudaSuccess) throw PSIEXCEPTION(std::string("Integral-direct exchange: ") + cudaGetErrorString(error));
    };
    check(cudaMemset(identity, 0, nao * nao * sizeof(double)));
    std::vector<double> ones(nao, 1.0);
    check(cudaMemcpy2D(identity, (nao + 1) * sizeof(double), ones.data(), sizeof(double),
                       sizeof(double), nao, cudaMemcpyHostToDevice));
    if (count == 2) check(cudaMemcpy(identity + nao * nao, identity, nao * nao * sizeof(double), cudaMemcpyDeviceToDevice));
    const double one = 1.0;
    for (size_t start = 0; start < nocc; start += block) {
        const size_t n = std::min(block, nocc - start);
        const uint64_t nl[2] = {n, n};
        const size_t elements = n * nao;
        check(cudaMemcpy(packed, left + start * nao, elements * sizeof(double), cudaMemcpyDeviceToDevice));
        if (count == 2)
            check(cudaMemcpy(packed + elements, right + start * nao, elements * sizeof(double), cudaMemcpyDeviceToDevice));
        CHECK_CUEST(cuestDFMOIntegralsCompute(cuest_handle, cuest_df_plan_, params.get(), &variable, scratch.get(),
                                              count, nl, nr, packed, identity, factors));
        check(cudaDeviceSynchronize());
        const double* right_factor = count == 2 ? factors + nq * elements : factors;
        const double beta = start ? 1.0 : 0.0;
        // cuBLAS writes column-major. Transpose the product for Psi4's row-major K.
        if (cublasDgemm(cublas_handle, CUBLAS_OP_N, CUBLAS_OP_T, nao, nao, nq * n, &one, right_factor, nao,
                        factors, nao, &beta, exchange, nao) != CUBLAS_STATUS_SUCCESS)
            throw PSIEXCEPTION("cuBLAS integral-direct exchange reduction failed.");
        check(cudaDeviceSynchronize());
    }
}

void cuESTJK::configure_math_mode() {
    // The handle outlives individual JK objects. Always set both directions:
    // allowing emulation must undo native FP64 selected by an earlier build.
    // Reapply before compute as well, since SAPT can reuse an initialized JK.
    CHECK_CUEST(cuestSetMathMode(
        cuest_handle,
        options_.get_bool("CUEST_MIXED_PRECISION") ? CUEST_DEFAULT_MATH_MODE : CUEST_NATIVE_FP64_MATH_MODE));
}

bool cuESTJK::destroy_cuest_objects() noexcept {
    // Invalidate first. Destruction must not throw (including during unwind).
    // On an SDK destruction failure retain dependent objects/storage instead
    // of freeing memory still potentially referenced by the failed object.
    initialized_ = false;
    plan_key_.clear();
    jk_temp_device_bytes_ = 0;
    last_gridk_budget_bytes_ = 0;
#ifdef PSI_CUEST_HAS_DIRECTJ
    if (cuest_directj_plan_) {
        if (cuestDirectIntPlanDestroy(cuest_directj_plan_) != CUEST_STATUS_SUCCESS)
            return !(cleanup_failed_ = true);
        cuest_directj_plan_ = nullptr;
    }
    if (cuest_directj_params_) {
        if (cuestParametersDestroy(CUEST_DIRECTCOULOMBCOMPUTE_PARAMETERS,
                                  cuest_directj_params_) != CUEST_STATUS_SUCCESS)
            return !(cleanup_failed_ = true);
        cuest_directj_params_ = nullptr;
    }
    if (!release_plan_workspace(cuest_directj_plan_ws_)) cleanup_failed_ = true;
    cuest_directj_plan_ws_ = nullptr;
    directj_plan_device_bytes_ = 0;
#endif
#ifdef PSI_CUEST_HAS_GRIDK
    if (cuest_gridk_plan_) {
        if (cuestGridKIntPlanDestroy(cuest_gridk_plan_) != CUEST_STATUS_SUCCESS) {
            // A failed SDK destruction may leave a live plan referencing its
            // grid. Preserve that grid even when this JK is destructed.
            gridk_grid_.release();
            return !(cleanup_failed_ = true);
        }
        cuest_gridk_plan_ = nullptr;
    }
    gridk_grid_.reset();
    if (cuest_gridk_exchange_params_) {
        if (cuestParametersDestroy(CUEST_GRIDKSYMMETRICEXCHANGECOMPUTE_PARAMETERS,
                                  cuest_gridk_exchange_params_) != CUEST_STATUS_SUCCESS)
            return !(cleanup_failed_ = true);
        cuest_gridk_exchange_params_ = nullptr;
    }
    if (cuest_gridk_nonsym_exchange_params_) {
        if (cuestParametersDestroy(CUEST_GRIDKNONSYMMETRICEXCHANGECOMPUTE_PARAMETERS,
                                  cuest_gridk_nonsym_exchange_params_) != CUEST_STATUS_SUCCESS)
            return !(cleanup_failed_ = true);
        cuest_gridk_nonsym_exchange_params_ = nullptr;
    }
    if (!release_plan_workspace(cuest_gridk_plan_ws_)) cleanup_failed_ = true;
    cuest_gridk_plan_ws_ = nullptr;
    gridk_plan_device_bytes_ = 0;
    if (cuest_gridk_oeint_plan_) {
        if (cuestOEIntPlanDestroy(cuest_gridk_oeint_plan_) != CUEST_STATUS_SUCCESS)
            return !(cleanup_failed_ = true);
        cuest_gridk_oeint_plan_ = nullptr;
    }
    if (!release_plan_workspace(cuest_gridk_oeint_plan_ws_)) cleanup_failed_ = true;
    cuest_gridk_oeint_plan_ws_ = nullptr;
    gridk_oeint_plan_device_bytes_ = 0;
#endif
    if (cuest_df_plan_) {
        if (cuestDFIntPlanDestroy(cuest_df_plan_) != CUEST_STATUS_SUCCESS)
            return !(cleanup_failed_ = true);
        cuest_df_plan_ = nullptr;
    }
    dfint_plan_device_bytes_ = 0;
    if (cuest_pair_list_) {
        if (cuestAOPairListDestroy(cuest_pair_list_) != CUEST_STATUS_SUCCESS)
            return !(cleanup_failed_ = true);
        cuest_pair_list_ = nullptr;
    }
    if (cuest_coulomb_compute_params_) {
        if (cuestParametersDestroy(CUEST_DFCOULOMBCOMPUTE_PARAMETERS, cuest_coulomb_compute_params_) != CUEST_STATUS_SUCCESS)
            return !(cleanup_failed_ = true);
        cuest_coulomb_compute_params_ = nullptr;
    }
    if (cuest_exchange_compute_params_) {
        if (cuestParametersDestroy(CUEST_DFSYMMETRICEXCHANGECOMPUTE_PARAMETERS, cuest_exchange_compute_params_) != CUEST_STATUS_SUCCESS)
            return !(cleanup_failed_ = true);
        cuest_exchange_compute_params_ = nullptr;
    }
    if (cuest_nonsym_exchange_compute_params_) {
        if (cuestParametersDestroy(CUEST_DFNONSYMMETRICEXCHANGECOMPUTE_PARAMETERS, cuest_nonsym_exchange_compute_params_) != CUEST_STATUS_SUCCESS)
            return !(cleanup_failed_ = true);
        cuest_nonsym_exchange_compute_params_ = nullptr;
    }
    if (cuest_primary_basis_) {
        if (cuestAOBasisDestroy(cuest_primary_basis_) != CUEST_STATUS_SUCCESS)
            return !(cleanup_failed_ = true);
        cuest_primary_basis_ = nullptr;
    }
    if (cuest_auxiliary_basis_) {
        if (cuestAOBasisDestroy(cuest_auxiliary_basis_) != CUEST_STATUS_SUCCESS)
            return !(cleanup_failed_ = true);
        cuest_auxiliary_basis_ = nullptr;
    }
    for (auto ws : {&cuest_pair_list_ws_ptr_, &cuest_dfint_plan_ws_ptr_,
                    &cuest_primary_basis_ws_, &cuest_auxiliary_basis_ws_}) {
        if (!release_plan_workspace(*ws)) cleanup_failed_ = true;
        *ws = nullptr;
    }
    return !cleanup_failed_;
}

bool cuESTJK::integral_direct() const {
    return force_integral_direct_ || options_.get_bool("CUEST_DF_INTEGRAL_DIRECT");
}

void cuESTJK::enable_integral_direct() {
    force_integral_direct_ = true;
    rebuild_cuest_plan();
}

void cuESTJK::rebuild_cuest_plan() {
    // Before initialize() the plan does not exist yet and preiterations() will
    // pick the new fractions up on its own.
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

#ifdef PSI_CUEST_HAS_DIRECTJ
void cuESTJK::scale_directj_screen(const double* densities, size_t count) {
    // The density-weighted Schwarz screen is absolute. CPKS applies J to search
    // directions that shrink as CG converges, so a fixed threshold dropped a
    // growing fraction of J (1e-3 relative at max|D| = 1e-6) and SAPT induction
    // stalled at a 1e-6 residual. Scale it by max|D| below 1 so it is relative
    // for small densities; SCF densities (max|D| >= 1) keep the threshold as set.
    // One threshold serves every density of a call, so take the smallest nonzero
    // per-density max|D|: each density is screened at least as tightly as alone.
    const size_t n2 = static_cast<size_t>(primary_->nbf()) * primary_->nbf();
    double smallest = std::numeric_limits<double>::infinity();
    if (n2 > 0 && n2 <= static_cast<size_t>(std::numeric_limits<int>::max())) {
        if (cudaDeviceSynchronize() != cudaSuccess)
            throw PSIEXCEPTION("cuESTJK Direct-J: cannot read the density magnitude.");
        for (size_t d = 0; d < count; ++d) {
            int index = 0;
            double largest = 0.0;
            if (cublasIdamax(cublas_handle, static_cast<int>(n2), densities + d * n2, 1, &index) != CUBLAS_STATUS_SUCCESS ||
                (index > 0 && cudaMemcpy(&largest, densities + d * n2 + index - 1, sizeof(double),
                                         cudaMemcpyDeviceToHost) != cudaSuccess))
                throw PSIEXCEPTION("cuESTJK Direct-J: cannot read the density magnitude.");
            largest = std::abs(largest);
            if (largest > 0.0) smallest = std::min(smallest, largest);
        }
    }
    const double scale = std::isfinite(smallest) ? std::min(1.0, smallest) : 1.0;
    const double threshold = directj_density_threshold() * scale;
    CHECK_CUEST(cuestParametersConfigure(
        CUEST_DIRECTCOULOMBCOMPUTE_PARAMETERS, cuest_directj_params_,
        CUEST_DIRECTCOULOMBCOMPUTE_PARAMETERS_DENSITY_SCHWARZ_THRESHOLD, &threshold, sizeof(double)));
}
#endif

double cuESTJK::directj_density_threshold() const {
    return options_["CUEST_DIRECTJ_DENSITY_THRESHOLD"].has_changed()
               ? options_.get_double("CUEST_DIRECTJ_DENSITY_THRESHOLD") : pq_threshold_;
}

size_t cuESTJK::gridk_workspace_bytes() const {
    try {
        return cuest_workspace::gridk_variable_bytes(options_.get_int("CUEST_GRIDK_WORKSPACE_MB"));
    } catch (const std::exception& error) {
        throw PSIEXCEPTION(error.what());
    }
}

size_t cuESTJK::explicit_plan_device_bytes() const {
    const auto bytes = [](const cuestWorkspace_t* ws) -> size_t {
        return ws ? ws->deviceBufferSizeInBytes : 0;
    };
    auto result = bytes(cuest_primary_basis_ws_) + bytes(cuest_auxiliary_basis_ws_) +
                  bytes(cuest_pair_list_ws_ptr_) + bytes(cuest_dfint_plan_ws_ptr_);
#ifdef PSI_CUEST_HAS_DIRECTJ
    result += bytes(cuest_directj_plan_ws_);
#endif
#ifdef PSI_CUEST_HAS_GRIDK
    result += bytes(cuest_gridk_plan_ws_);
#endif
    return result;
}

size_t cuESTJK::memory_estimate() {
    return 0;
}

void cuESTJK::print_header() const {
    if (print_) {
        cuestMathMode_t math_mode;
        CHECK_CUEST(cuestGetMathMode(cuest_handle, &math_mode));
        outfile->Printf("  ==> cuESTJK: GPU-Accelerated %s Matrices <==\n\n",
                        options_.get_str("CUEST_J_BUILD") == "DIRECT"
                            ? (options_.get_str("CUEST_K_BUILD") != "DF" ? "Direct-J + Grid-K" : "Direct-J + DF-K")
                            : (options_.get_str("CUEST_K_BUILD") != "DF" ? "DF-J + Grid-K" : "Density-Fitted J/K"));
        if (options_.get_str("CUEST_K_BUILD") != "DF")
            outfile->Printf("    Grid-K exchange:       %11s\n",
                            uses_overlap_fit(options_.get_str("CUEST_K_BUILD")) ? "overlap fit" : "raw");
        if (integral_direct()) outfile->Printf("    Integral-direct DF-J and tiled DFMO exchange\n");
        outfile->Printf("    J tasked:              %11s\n", (do_J_ ? "Yes" : "No"));
        outfile->Printf("    K tasked:              %11s\n", (do_K_ ? "Yes" : "No"));
        outfile->Printf("    wK tasked:             %11s\n", (do_wK_ ? "Yes" : "No"));
        if (do_wK_) 
        outfile->Printf("    Omega:                 %11.3E\n", omega_);
        outfile->Printf("    Pseudoinverse cutoff:  %11.1E\n", condition_);
        outfile->Printf("    Metric inverse:        MATRIXPOWER (relative cutoff)\n");
        outfile->Printf("    Threshold PQ:          %11.1E\n", pq_threshold_);
        outfile->Printf("    Math mode:             %s\n",
                        math_mode == CUEST_NATIVE_FP64_MATH_MODE ? "Native FP64"
                                                               : "Default (mixed precision permitted)");
        outfile->Printf("\n");
    }
}

bool cuESTJK::matches_fragment_plan(const std::shared_ptr<BasisSet>& primary,
                                    const std::shared_ptr<BasisSet>& auxiliary) const {
    if (!initialized_ || !cuest_df_plan_ || gridk_ || directj_ || integral_direct() ||
        omega_alpha_ != 1.0 || omega_beta_ != 0.0 || current_plan_key() != plan_key_)
        return false;
    const double threshold = options_.get_str("SCREENING") == "NONE" ? 0.0 : options_.get_double("INTS_TOLERANCE");
    // FISAPT historically defaults to unscreened separate integrals. For an
    // inherited plan, use the scalar screening unless explicitly overridden.
    if ((options_["INTS_TOLERANCE"].has_changed() || options_.get_str("SCREENING") == "NONE") &&
        pq_threshold_ != threshold) return false;
    // A ghost label changes nuclear attraction, but not the two-electron integrals.
    // Compare the ordered shells and centers actually submitted to cuEST.
    std::string source, target;
    basis_key(source, primary_, false);
    basis_key(source, auxiliary_, false);
    basis_key(target, primary, false);
    basis_key(target, auxiliary, false);
    return source == target && shell_centers_key(primary, auxiliary) == shell_centers_;
}

void cuESTJK::with_fragment_task(bool exchange, const std::function<void(JK&)>& visit) {
    if (!initialized_ || !cuest_df_plan_ || current_plan_key() != plan_key_ ||
        integral_direct() || gridk_ || directj_ || omega_alpha_ != 1.0 || omega_beta_ != 0.0)
        throw PSIEXCEPTION("The cached scalar DF plan changed before the F-SAPT orbital build.");
    configure_math_mode();
    // Each visit has its own coefficients, densities and results. In particular it
    // cannot overwrite a JK matrix retained by scalar SAPT or change its task flags.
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

void cuESTJK::compute_JK() {
    if (!initialized_) {
        throw PSIEXCEPTION("cuESTJK plan is not initialized. Call initialize() after "
                           "finalize() or a failed plan rebuild.");
    }
    // Detect live geometry/shell/options mutations even if a consumer forgot a
    // fresh initialize(). Never resurrect an explicitly finalized/failed plan.
    try {
        if (current_plan_key() != plan_key_) preiterations();
        configure_math_mode();
    } catch (...) {
        destroy_cuest_objects();
        throw;
    }

#ifdef PSI_CUEST_HAS_GRIDK
    if (gridk_) {
        compute_gridk_JK();
        return;
    }
#endif

    compute_df_jk(*this);
}

void cuESTJK::compute_df_jk(cuESTJK& plan) {
    using clock = std::chrono::high_resolution_clock;
    auto t_total_start = clock::now();
 
    int nbf = primary_->nbf();
    size_t nbf2_bytes = static_cast<size_t>(nbf) * nbf * sizeof(double);

    // One pair of coefficient buffers per build, not per density. SAPT cache
    // builds carry several densities and SAD carries alpha/beta together.
    // Keep the lifetime local so retained scratch cannot crowd out later SCFs.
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
    buffers.deviceBufferSizeInBytes = sizeof(double) * ((2 * do_J_ + do_K_) * nao2 +
                                                        (lr_symmetric_ ? 1 : 2) * max_coeffs);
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
        ? std::min(size_t(8000000000), free_bytes / 2) : size_t(8000000000);
    size_t max_host = 0, max_device = 0;
 
    if (do_J_) {
        plan.query_coulomb_workspace(&j_temp_desc, d_D, d_J);
        max_host = std::max(max_host, j_temp_desc.hostBufferSizeInBytes);
        max_device = std::max(max_device, j_temp_desc.deviceBufferSizeInBytes);
    }
 
    const bool direct_df = integral_direct();
    if (do_K_ && !direct_df) {
        for (size_t N = 0; N < D_ao_.size(); N++) {
            int nocc = C_left_ao_[N]->ncol();
            if (nocc == 0) continue;
 
            if (lr_symmetric_) {
                CHECK_CUEST(cuestDFSymmetricExchangeComputeWorkspaceQuery(
                    cuest_handle,
                    plan.cuest_df_plan_,
                    plan.cuest_exchange_compute_params_,
                    &variable,
                    &k_temp_desc,
                    static_cast<uint64_t>(nocc),
                    nullptr,
                    d_K));
            } else {
                CHECK_CUEST(cuestDFNonsymmetricExchangeComputeWorkspaceQuery(
                    cuest_handle,
                    plan.cuest_df_plan_,
                    plan.cuest_nonsym_exchange_compute_params_,
                    &variable,
                    &k_temp_desc,
                    1,
                    static_cast<uint64_t>(nocc),
                    nullptr,
                    nullptr,
                    d_K));
            }
            max_host = std::max(max_host, k_temp_desc.hostBufferSizeInBytes);
            max_device = std::max(max_device, k_temp_desc.deviceBufferSizeInBytes);
        }
    }
 
    cuestWorkspaceDescriptor_t total_desc{};
    total_desc.hostBufferSizeInBytes = max_host;
    total_desc.deviceBufferSizeInBytes = max_device;

    // The temporary workspace is re-queried on every build because it depends on
    // how many densities and occupied columns this build carries.  Report it the
    // first time only: it is the peak the card has to absorb on top of the two
    // persistent workspaces, and repeating it every SCF iteration would bury
    // the output.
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
            plan.compute_coulomb(temporaryJKWorkspace.get(), d_D, d_J);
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
 
                // cuEST wants the occupied index first (nocc x nbf, row-major);
                // a Psi4 coefficient matrix is nbf x nocc.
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
 
                // C_left != C_right happens all over SAPT's exchange terms.  The
                // symmetric kernel would quietly return K built from C_left
                // twice, which is a wrong answer that still converges and still
                // looks plausible -- so the two paths are selected here, never
                // approximated by one another.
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
 
                CuestResponseProfile profile(options_.get_bool("CUEST_RESPONSE_PROFILE"), "cuEST response: K");
                if (direct_df) {
                    compute_integral_direct_k(nocc, d_C, d_C_right, d_K);
                } else if (lr_symmetric_) {
                    CHECK_CUEST(cuestDFSymmetricExchangeCompute(
                        cuest_handle,
                        plan.cuest_df_plan_,
                        plan.cuest_exchange_compute_params_,
                        &variable,
                        temporaryJKWorkspace.get(),
                        static_cast<uint64_t>(nocc),
                        d_C,
                        d_K));
                } else {
                    CHECK_CUEST(cuestDFNonsymmetricExchangeCompute(
                        cuest_handle,
                        plan.cuest_df_plan_,
                        plan.cuest_nonsym_exchange_compute_params_,
                        &variable,
                        temporaryJKWorkspace.get(),
                        1,
                        static_cast<uint64_t>(nocc),
                        d_C,
                        d_C_right,
                        d_K));
                }
                profile.stop();
                cudaDeviceSynchronize();
                auto tk2 = clock::now();
 
                cudaMemcpy(K_ao_[N]->get_pointer(), d_K, nbf2_bytes, cudaMemcpyDeviceToHost);
                auto tk3 = clock::now();
 
                ms_memcpy_h2d += std::chrono::duration<double, std::milli>(tk1 - tk0).count();
                ms_K_compute += std::chrono::duration<double, std::milli>(tk2 - tk1).count();
                ms_memcpy_d2h += std::chrono::duration<double, std::milli>(tk3 - tk2).count();
            } else {
                // In particular, integer-occupation SAD on hydrogen has no
                // beta occupied orbitals. Never leave a previous build's K.
                K_ao_[N]->zero();
            }
        }
    }
 
    auto t_free_start = clock::now();
    release_plan_scratch(temporaryJKWorkspace);
    release_plan_scratch(matrices);
    auto t_free_end = clock::now();
 
    double ms_alloc = std::chrono::duration<double, std::milli>(t_alloc - t0).count();
    double ms_wsquery = std::chrono::duration<double, std::milli>(t_ws - t_alloc).count();
    double ms_free = std::chrono::duration<double, std::milli>(t_free_end - t_free_start).count();
    double ms_total = std::chrono::duration<double, std::milli>(t_free_end - t_total_start).count();
 
    if (bench_) outfile->Printf("    cuESTJK compute_JK: total=%7.2fms | alloc=%5.2fms ws=%5.2fms "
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
