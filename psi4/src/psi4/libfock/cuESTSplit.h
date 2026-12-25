// SPDX-License-Identifier: LGPL-3.0-only
#pragma once

#ifdef USING_cuEST
#include "SplitJK.h"
#include <cuest.h>

namespace psi::cuest_split {

// alpha / r + beta erf(omega r) / r, the convention of both Psi4 and cuEST.
struct Exchange {
    double alpha, beta, omega;
};
Exchange make_exchange(double alpha, double beta, double omega);

// Shared by all integral plans of one JK initialization, never process-global.
struct Pairs {
    std::shared_ptr<BasisSet> primary;
    cuestAOPairList_t list = nullptr;
    cuestWorkspace_t* workspace = nullptr;
    ~Pairs();
};
std::shared_ptr<Pairs> make_pairs(std::shared_ptr<BasisSet> primary, double threshold);

// Both operands and the caller-provided scratch live on the device.
struct Operation {
    virtual ~Operation() = default;
    virtual void query(bool symmetric, cuestWorkspaceDescriptor_t* desc, const double* d, double* g) = 0;
    virtual void compute(bool symmetric, cuestWorkspace_t* scratch, const double* d, double* g) = 0;
};

// Defined in cuESTJK.cc, whose DF-K and gradients use the same plan.
void check_auxiliary(const std::shared_ptr<BasisSet>&);
struct DFPlan : Operation {
    std::shared_ptr<Pairs> pairs;
    std::shared_ptr<BasisSet> auxiliary;
    cuestDFIntPlan_t plan = nullptr;
    cuestWorkspace_t* workspace = nullptr;
    cuestDFCoulombComputeParameters_t params = nullptr;
    ~DFPlan() override;
    void query(bool, cuestWorkspaceDescriptor_t*, const double*, double*) override;
    void compute(bool, cuestWorkspace_t*, const double*, double*) override;
};
std::shared_ptr<DFPlan> make_df(std::shared_ptr<Pairs>, std::shared_ptr<BasisSet>, Exchange);
void configure_math(Options&);

}  // namespace psi::cuest_split
#endif
