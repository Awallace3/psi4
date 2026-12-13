// SPDX-License-Identifier: LGPL-3.0-only
#pragma once

#ifdef USING_cuEST
#include "SplitJK.h"
#include <cuest.h>

namespace psi::cuest_split {

struct Exchange {
    double alpha, beta, omega;
};

struct DFOptions {
    double condition = 1.0e-12;
    bool integral_direct = false;
    bool mixed_precision = true;
    bool log_plan_bytes = false;
};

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
    virtual size_t device_bytes() const { return 0; }
    virtual void query_batch(bool symmetric, size_t count, cuestWorkspaceDescriptor_t* desc, const double* d,
                             double* g) {
        (void)count;
        query(symmetric, desc, d, g);
    }
    virtual void compute_batch(bool symmetric, size_t count, size_t nbf2, cuestWorkspace_t* scratch, const double* d,
                               double* g) {
        for (size_t n = 0; n < count; ++n) compute(symmetric, scratch, d + n * nbf2, g + n * nbf2);
    }
};

// Defined in cuESTJK.cc. Legacy DF-K/gradients borrow its plan, not its ownership.
struct DFPlan : Operation {
    std::shared_ptr<Pairs> pairs;
    std::shared_ptr<BasisSet> auxiliary;
    cuestDFIntPlan_t plan = nullptr;
    cuestWorkspace_t* workspace = nullptr;
    cuestDFCoulombComputeParameters_t params = nullptr;
    ~DFPlan() override;
    size_t device_bytes() const override { return workspace ? workspace->deviceBufferSizeInBytes : 0; }
    void query(bool, cuestWorkspaceDescriptor_t*, const double*, double*) override;
    void compute(bool, cuestWorkspace_t*, const double*, double*) override;
};
std::shared_ptr<DFPlan> make_df(std::shared_ptr<Pairs>, std::shared_ptr<BasisSet>, Exchange, DFOptions = {});
void query_df_workspace(const std::shared_ptr<Pairs>&, const std::shared_ptr<BasisSet>&, Exchange, DFOptions,
                        cuestWorkspaceDescriptor_t* persistent, cuestWorkspaceDescriptor_t* temporary);
std::shared_ptr<Operation> make_direct(std::shared_ptr<Pairs>, Options&);
std::shared_ptr<Operation> make_grid(std::shared_ptr<Pairs>, Options&, Exchange, bool fit, int print);
size_t gridk_workspace_bytes(Options&);
void configure_math(Options&);

// Execute sequential operators on the same uploaded density and max(J,K) scratch.
using Matrices = std::vector<SharedMatrix>;
void build(const Matrices& densities, bool symmetric, Operation* j, Matrices& coulomb, Operation* k, Matrices& exchange,
           bool bench);

class Component final : public SplitJK {
    std::string type_;
    bool fit_;
    std::shared_ptr<Operation> op_;

   public:
    Component(std::shared_ptr<BasisSet> primary, Options& options, std::string type, bool fit);
    void initialize(std::shared_ptr<Pairs>, std::shared_ptr<BasisSet> aux, Exchange, int print);
    void finalize() { op_.reset(); }
    Operation* operation() const;
    std::string name() override { return type_; }
    void print_header() const override;
    void build_G_component(Matrices&, Matrices&, std::vector<std::shared_ptr<TwoBodyAOInt>>&) override;
};
}  // namespace psi::cuest_split
#endif
