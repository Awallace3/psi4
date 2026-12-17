/*
 * @BEGIN LICENSE
 *
 * Psi4: an open-source quantum chemistry software package
 *
 * Copyright (c) 2007-2026 The Psi4 Developers.
 *
 * This file is part of Psi4.
 *
 * Psi4 is free software; you can redistribute it and/or modify
 * it under the terms of the GNU Lesser General Public License as published by
 * the Free Software Foundation, version 3.
 *
 * @END LICENSE
 */

#include "cuest_xc_gpu.h"
#include "psi4/libfunctional/LibXCfunctional.h"
#include "psi4/libfunctional/superfunctional.h"
#include "psi4/libpsi4util/exception.h"

#include <array>
#include <cuda_runtime.h>
#include <memory>
#include <string>
#include <xc.h>

namespace psi {
namespace {

void check_xc_cuda(cudaError_t status) {
    if (status != cudaSuccess)
        throw PSIEXCEPTION(std::string("cuEST XC: ") + cudaGetErrorString(status));
}

}  // namespace

double* CuestXCWorkspace::reserve(size_t count) {
    if (count > capacity_) {
        // No values need preserving. Release the smaller grid before growing
        // so the two workspaces never compete for device memory.
        data_.reset();
        capacity_ = 0;
        double* ptr = nullptr;
        check_xc_cuda(cudaMalloc(&ptr, count * sizeof(double)));
        data_.reset(ptr);
        capacity_ = count;
    }
    return data_.get();
}

// Libxc takes spin-summed inputs for RKS and interleaved spin channels
// (including sigma_ab) for UKS. Only the quadrature sums return to the host.
CuestXCQuadrature evaluate_device_xc(CuestXCWorkspace& workspace, SuperFunctional& functional,
                                     size_t n, size_t components,
                                     const double* weights, const double* da, double* va,
                                     const double* db, double* vb) {
    const bool uks = db != nullptr;
    const size_t nr = uks ? 2 : 1;
    const size_t ng = components >= 4 ? (uks ? 3 : 1) : 0;
    const size_t nt = components >= 5 ? nr : 0;
    const size_t nvalues = nr + 1;
    const size_t fields = (nr + ng + nt) * n;
    const size_t output = n + fields;
    const size_t scratch = cuest_xc_reduce_scratch(nvalues);

    // One allocation: inputs, one component, weighted sums, reduction.
    double* rho = workspace.reserve(fields + 2 * output + scratch + nvalues);
    double* gamma = ng ? rho + nr * n : nullptr;
    double* tau = nt ? rho + (nr + ng) * n : nullptr;
    double* f = rho + fields;
    double* fr = f + n;
    double* fg = ng ? fr + nr * n : nullptr;
    double* ft = nt ? fr + (nr + ng) * n : nullptr;
    double* sum = f + output;
    double* vr = sum + n;
    double* vg = ng ? vr + nr * n : nullptr;
    double* vt = nt ? vr + (nr + ng) * n : nullptr;
    double* partials = sum + output;
    double* result = partials + scratch;

    check_xc_cuda(uks ? cuest_xc_prepare_inputs_polarized(n, components, da, db, rho, gamma, tau)
                      : cuest_xc_prepare_inputs(n, components, da, rho, gamma, tau));
    check_xc_cuda(cudaMemset(sum, 0, output * sizeof(double)));
    const auto accumulate = [&](const auto& terms) {
        for (const auto& term : terms) {
            // validate_cuest_xc_components checked the type and Laplacian requirements.
            auto& libxc = static_cast<LibXCFunctional&>(*term);
            const auto* xc = libxc.xc_functional_device();
            const bool exc = libxc.xc_functional()->info->flags & XC_FLAGS_HAVE_EXC;
            auto* energy = exc ? f : nullptr;
            if (term->is_meta()) {
                xc_mgga_exc_vxc(xc, n, rho, gamma, nullptr, tau, energy, fr, fg, nullptr, ft);
            } else if (term->is_gga()) {
                xc_gga_exc_vxc(xc, n, rho, gamma, energy, fr, fg);
            } else {
                xc_lda_exc_vxc(xc, n, rho, energy, fr);
            }
            check_xc_cuda(cuest_xc_accumulate(n, term->alpha(), exc, nr, term->is_gga() ? ng : 0,
                                              term->is_meta() ? nt : 0, f, fr, fg, ft, sum, vr, vg, vt));
        }
    };
    accumulate(functional.x_functionals());
    accumulate(functional.c_functionals());
    if (uks) {
        check_xc_cuda(cuest_xc_pack_potential_polarized(n, components, da, db, weights, vr, vg, vt, va, vb));
        check_xc_cuda(cuest_xc_reduce_uks(n, weights, sum, rho, partials, result));
    } else {
        check_xc_cuda(cuest_xc_pack_potential(n, components, da, weights, vr, vg, vt, va));
        check_xc_cuda(cuest_xc_reduce_rks(n, weights, sum, rho, partials, result));
    }
    std::array<double, 3> host{};
    check_xc_cuda(cudaMemcpy(host.data(), result, nvalues * sizeof(double), cudaMemcpyDeviceToHost));
    return {host[0], host[1], uks ? host[2] : host[1]};
}

}  // namespace psi
