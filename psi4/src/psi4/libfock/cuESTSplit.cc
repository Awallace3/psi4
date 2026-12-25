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

Exchange make_exchange(double alpha, double beta, double omega) {
    // Guard degenerate combinations (omega == 0 with nonzero beta, or beta == 0 with nonzero
    // omega): passing a nonzero LRC parameter into cuEST activates its LRC path even though
    // beta * erf(omega r) / r == 0, introducing non-deterministic Coulomb noise on non-LRC plans.
    if (omega == 0.0) beta = 0.0;
    if (beta == 0.0 && std::isfinite(omega)) omega = 0.0;
    return {alpha, beta, omega};
}

void configure_math(Options& options) {
    // CUEST_NATIVE_FP64_MATH_MODE turns off all forms of mixed precision emulation.
    if (!options.get_bool("CUEST_MIXED_PRECISION")) {
        CHECK_CUEST(cuestSetMathMode(cuest_handle, CUEST_NATIVE_FP64_MATH_MODE));
    }
}

}  // namespace psi::cuest_split
#endif
