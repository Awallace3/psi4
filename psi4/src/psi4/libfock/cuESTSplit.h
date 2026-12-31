// SPDX-License-Identifier: LGPL-3.0-only
#pragma once

#ifdef USING_cuEST
#include "SplitJK.h"
#include <cuest.h>
#include <cstdint>
#include <functional>
#include <limits>

namespace psi {
class DFTGrid;
}

namespace psi::cuest_split {

struct Exchange {
    double alpha, beta, omega;
};

// Shared by all integral plans over the same basis, geometry, threshold and device.
struct Pairs {
    int slot = 0, device_id = -1;
    cuestHandle_t handle = nullptr;
    std::shared_ptr<BasisSet> primary;
    cuestAOBasis_t basis = nullptr;
    /// Owns ``basis`` if it holds only some of the shells
    std::shared_ptr<cuestAOBasis_t> sub_basis;
    double threshold = 0.0;
    std::vector<double> geometry;
    cuestAOPairList_t list = nullptr;
    cuestWorkspace_t* workspace = nullptr;
    ~Pairs();
};
// Returns the existing pair list if any integral plan still uses it.
std::shared_ptr<Pairs> make_pairs(std::shared_ptr<BasisSet> primary, double threshold, int slot = 0);
// A new pair list for some of the shells, as BasisSet::cuest_sub_basis describes.
std::shared_ptr<Pairs> make_sub_pairs(std::shared_ptr<BasisSet> primary, double threshold, int slot,
                                      const std::vector<int>& shells);

// Both operands and the caller-provided scratch live on the device.
struct Operation {
    virtual ~Operation() = default;
    virtual void query(bool symmetric, cuestWorkspaceDescriptor_t* desc, const double* d, double* g) = 0;
    virtual void compute(bool symmetric, cuestWorkspace_t* scratch, const double* d, double* g) = 0;
};

// Defined in cuESTJK.cc. Legacy DF-K/gradients borrow its plan, not its ownership.
struct DFPlan : Operation {
    std::shared_ptr<Pairs> pairs;
    std::shared_ptr<BasisSet> auxiliary;
    cuestDFIntPlan_t plan = nullptr;
    cuestWorkspace_t* workspace = nullptr;
    cuestDFCoulombComputeParameters_t params = nullptr;
    bool integral_direct = false;
    ~DFPlan() override;
    void query(bool, cuestWorkspaceDescriptor_t*, const double*, double*) override;
    void compute(bool, cuestWorkspace_t*, const double*, double*) override;
};
// A cached plan needing more than cache_budget device bytes becomes integral direct.
std::shared_ptr<DFPlan> make_df(std::shared_ptr<Pairs>, std::shared_ptr<BasisSet>, Exchange,
                                double condition = 1.0e-12, bool integral_direct = false,
                                size_t cache_budget = std::numeric_limits<size_t>::max(), bool qr = false);
/// Device memory that creating a cached plan takes at its peak
size_t df_plan_bytes(std::shared_ptr<Pairs> pairs, std::shared_ptr<BasisSet> auxiliary, Exchange exchange,
                     double condition, bool qr);
std::shared_ptr<Operation> make_direct(std::shared_ptr<Pairs>, Options&);
/// The grid must come from the main thread, because its constructor uses the global timers.
std::shared_ptr<Operation> make_grid(std::shared_ptr<Pairs>, std::shared_ptr<DFTGrid>, Options&, Exchange, bool fit,
                                     int print);
std::shared_ptr<Operation> make_grid(std::shared_ptr<Pairs>, Options&, Exchange, bool fit, int print, int shards = 1);
/// Variable scratch for grid exchange in decimal MB: the option if set, otherwise enough for nbf functions
int gridk_workspace_mb(Options&, int nbf);
void configure_math(Options&);

using Matrices = std::vector<SharedMatrix>;
using Operations = std::vector<std::shared_ptr<Operation>>;
/// Build J and K. The calling thread runs host_work, if any, while the devices are busy. With orbitals, the devices
/// make the densities from them, so the host may still be forming its own as host_work.
void build_distributed(const Matrices& densities, bool symmetric, const Operations& j, Matrices& coulomb,
                       const Operations& k, Matrices& exchange, const Operations& raw_shards, bool bench,
                       std::function<void()> host_work = {}, const Matrices& orbitals = {});

class Component final : public SplitJK {
    std::string type_;
    bool fit_;
    Operations ops_, raw_shards_;

   public:
    Component(std::shared_ptr<BasisSet> primary, Options& options, std::string type, bool fit);
    /// Prepare the operators of count devices. With several devices, each plan waits for its first use.
    /// The first device also spends as much time on other work as exchange takes on atom_load grid points per atom.
    void initialize(double threshold, std::shared_ptr<BasisSet> aux, Exchange, int print, int count,
                    uint64_t atom_load = 0);
    /// Cost of one Coulomb build in grid points of exchange per atom
    uint64_t coulomb_load() const;
    void finalize() { ops_.clear(); raw_shards_.clear(); }
    const Operations& operations() const { return ops_; }
    const Operations& raw_shards() const { return raw_shards_; }
    std::string name() override { return type_; }
    void print_header() const override;
    void build_G_component(Matrices&, Matrices&, std::vector<std::shared_ptr<TwoBodyAOInt>>&) override;
};
}  // namespace psi::cuest_split
#endif
