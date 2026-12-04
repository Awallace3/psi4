/* Psi4: Copyright (c) 2007-2026 The Psi4 Developers.
 * SPDX-License-Identifier: LGPL-3.0-only
 */
#include "partitioned_response.h"
#include "parallel_work.h"
#include "psi4/libmints/matrix.h"
#include "psi4/libqt/qt.h"
#include "psi4/libpsi4util/process.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <set>
#include <stdexcept>
namespace psi { namespace isapol {
namespace {
void property_require(bool ok, const char* message) {
    if (!ok) throw std::invalid_argument(message);
}
void property_finite(const Matrix& m) {
    property_require(m.nirrep() == 1, "Response matrix must have one symmetry block");
    for (int i = 0; i < m.nrow(); ++i) for (int j = 0; j < m.ncol(); ++j)
        property_require(std::isfinite(m.get(i,j)), "Nonfinite response or multipole matrix");
}
}
/// Row axes implied by the declared sites.
void IsaPartitionedMultipoles::declare_sites(const std::vector<IsaMultipoleSite>& sites) {
    property_require(!sites.empty(), "Partitioned multipoles require sites");
    std::set<std::string> seen;
    offsets_.push_back(0);
    for (const auto& site : sites) {
        property_require(!site.label.empty() && seen.insert(site.label).second, "Site labels must be nonempty and unique");
        property_require(site.rank >= 0 && site.rank <= 4, "Multipole rank must be between 0 and 4");
        for (double v : site.origin) property_require(std::isfinite(v), "Site origins must be finite");
        int n = (site.rank+1)*(site.rank+1);
        property_require(offsets_.back() <= std::numeric_limits<int>::max()-n, "Too many multipole components");
        offsets_.push_back(offsets_.back()+n);
        ranks_.push_back(site.rank); labels_.push_back(site.label); origins_.push_back(site.origin);
        for (int l = 0; l <= site.rank; ++l) {
            components_.push_back(std::to_string(l)+"0");
            for (int m = 1; m <= l; ++m) {
                components_.push_back(std::to_string(l)+std::to_string(m)+"c");
                components_.push_back(std::to_string(l)+std::to_string(m)+"s");
            }
        }
    }
}
IsaPartitionedMultipoles::IsaPartitionedMultipoles(const IsaExplicitBasis& auxiliary,
        const std::vector<IsaMultipoleSite>& sites, const std::string& provenance, double cutoff)
    : provenance_(provenance), cutoff_(cutoff) {
    const int columns = auxiliary.nfunction();
    property_require(auxiliary.role() == IsaBasisRole::MolecularAux,
                     "Partitioned multipoles require molecular AUX");
    property_require(!provenance.empty(), "Explicit partition provenance is required");
    property_require(std::isfinite(cutoff) && cutoff >= 0, "Invalid partition denominator cutoff");
    declare_sites(sites);
    q_ = std::make_shared<Matrix>("Partitioned molecular AUX multipoles", offsets_.back(), columns);
    // Avoid staged-prefactor/tiled traversal overhead at the measured low
    // thread counts. Collocation retains its existing worker policy.
    const bool original_accumulation = Process::environment.get_n_threads() <= 2;
    for (const auto& site : sites) {
        const auto& s = site.samples;
        property_require(s.points.size() == s.weights.size() && s.points.size() == s.shape.size() &&
                         s.points.size() == s.shape_sum.size(), "Partition sample dimensions disagree");
        // The explicit provider validates every point and the complete neighbour list,
        // including batches whose denominator is excluded at every point.
        property_require(s.points.size() <= static_cast<size_t>(std::numeric_limits<int>::max()),
                         "Too many partition sample points");
    }
    // AUX contraction needs only a bounded collocation block. Preserve the
    // original point-order running sums; never reduce independent block sums.
    const size_t batch_size = std::min<size_t>(4096,(8*1024*1024)/sizeof(double)/columns);
    property_require(batch_size > 0, "AUX multipole row exceeds collocation scratch budget");
    // Accumulate one collocated batch [begin, end) into site a's rows. The
    // original (<=2 thread) path keeps strict point-order running sums. The
    // threaded path forms prefactor rows and contracts them with the batch's
    // collocation by DGEMM: blocked summation, so last-bit differences only.
    auto accumulate = [&](size_t a, size_t begin, size_t end, const std::shared_ptr<Matrix>& basis,
                          size_t& excluded, size_t& negative, double* stacked = nullptr, size_t ld = 0) {
        const auto& site = sites[a]; const auto& s = site.samples;
        const size_t components = static_cast<size_t>((site.rank+1)*(site.rank+1));
        const size_t count = end-begin;
        if (original_accumulation) {
            for (size_t p = begin; p < end; ++p) {
                property_require(std::isfinite(s.weights[p]) && std::isfinite(s.shape[p]) &&
                                 std::isfinite(s.shape_sum[p]), "Nonfinite partition sample");
                if (std::abs(s.shape_sum[p]) <= cutoff) { ++excluded; continue; }
                double ratio = s.shape[p]/s.shape_sum[p];
                property_require(std::isfinite(ratio), "Nonfinite partition ratio");
                if (ratio < 0) ++negative;
                double weight = s.weights[p]*ratio;
                property_require(std::isfinite(weight), "Nonfinite partition integration weight");
                std::array<double,3> r;
                for (int d = 0; d < 3; ++d) r[d] = s.points[p][d]-site.origin[d];
                auto harmonics = isa_regular_multipoles(site.rank, r);
                for (size_t t = 0; t < harmonics.size(); ++t) {
                    double prefactor = weight*harmonics[t];
                    property_require(std::isfinite(prefactor), "Nonfinite weighted multipole");
                    for (int k = 0; k < columns; ++k)
                        q_->add(offsets_[a]+t, k, prefactor*basis->get(p-begin, k));
                }
            }
            return;
        }
        // Per-batch scratch only, no full-grid samples/cache. Worst-case
        // payload: 4096*(25*sizeof(double)+1) = 823296 bytes. The Python
        // ISA/MBIS planners charge this plus 4 KiB of task-control headroom.
        // Prefactor rows: P[p, t] = w_p (shape/shape_sum)_p R_t(r_p - origin); excluded
        // points stay zero. Written into the caller's stacked buffer, or a local one.
        std::vector<double> local;
        double* pref = stacked;
        if (!pref) { local.assign(components*count, 0.0); pref = local.data(); ld = components; }
        // 0 excluded, 1 active, 2 active with a negative ratio.
        std::vector<unsigned char> active(count,0);
        // Point validation runs AFTER collocation of this exact original batch,
        // even if excluded. Chunks are independent; parallel_work rethrows the
        // lowest failing chunk, and points within a chunk run in order, so the
        // first failing point and its message match the serial loop.
        constexpr size_t chunk = 64;
        const size_t chunks = (count+chunk-1)/chunk;
        detail::parallel_work(chunks,4,[&](size_t c) {
            for (size_t p = begin+c*chunk; p < std::min(end,begin+(c+1)*chunk); ++p) {
                property_require(std::isfinite(s.weights[p]) && std::isfinite(s.shape[p]) &&
                                 std::isfinite(s.shape_sum[p]), "Nonfinite partition sample");
                if (std::abs(s.shape_sum[p]) <= cutoff) continue;
                double ratio = s.shape[p]/s.shape_sum[p];
                property_require(std::isfinite(ratio), "Nonfinite partition ratio");
                double weight = s.weights[p]*ratio;
                property_require(std::isfinite(weight), "Nonfinite partition integration weight");
                std::array<double,3> r;
                for (int d = 0; d < 3; ++d) r[d] = s.points[p][d]-site.origin[d];
                auto harmonics = isa_regular_multipoles(site.rank, r);
                for (size_t t = 0; t < harmonics.size(); ++t) {
                    double prefactor = weight*harmonics[t];
                    property_require(std::isfinite(prefactor), "Nonfinite weighted multipole");
                    pref[(p-begin)*ld+t] = prefactor;
                }
                active[p-begin] = ratio < 0 ? 2 : 1;
            }
        });
        for (size_t i = 0; i < count; ++i) {
            if (!active[i]) ++excluded;
            else if (active[i] == 2) ++negative;
        }
        if (!stacked)  // Q[site rows, :] += P^T Phi
            C_DGEMM('T','N',static_cast<int>(components),columns,static_cast<int>(count),1.0,pref,
                    static_cast<int>(ld),basis->pointer()[0],columns,1.0,q_->pointer()[offsets_[a]],columns);
    };
    // The AUX collocation depends only on the points and the screened AUX
    // sites, not on the site whose weights are integrated. When every site
    // carries the same points and screen (the ISA/MBIS molecular grid), each
    // batch is collocated once and shared by all sites.
    bool shared = true;
    for (size_t a = 1; a < sites.size() && shared; ++a)
        shared = sites[a].samples.auxiliary_sites == sites[0].samples.auxiliary_sites &&
                 sites[a].samples.points == sites[0].samples.points;
    const size_t ns = sites.size();
    std::vector<size_t> excluded(ns,0), negative(ns,0);
    if (shared) {
        const auto& s0 = sites[0].samples;
        for (size_t begin = 0; begin < std::max<size_t>(1,s0.points.size()); begin += batch_size) {
            const size_t end = std::min(s0.points.size(),begin+batch_size);
            std::vector<std::array<double,3>> block(s0.points.begin()+begin,s0.points.begin()+end);
            auto basis = auxiliary.evaluate_screened(block, s0.auxiliary_sites);
            if (end == begin) continue;  // Empty grids still validated their complete screen above.
            if (original_accumulation) {
                for (size_t a = 0; a < ns; ++a) accumulate(a, begin, end, basis, excluded[a], negative[a]);
                continue;
            }
            // All sites' prefactor rows side by side, then one GEMM: Q += P^T Phi.
            const size_t count = end-begin, total = static_cast<size_t>(offsets_.back());
            std::vector<double> stacked(count*total, 0.0);
            for (size_t a = 0; a < ns; ++a)
                accumulate(a, begin, end, basis, excluded[a], negative[a],
                           stacked.data()+offsets_[a], total);
            C_DGEMM('T','N',static_cast<int>(total),columns,static_cast<int>(count),1.0,stacked.data(),
                    static_cast<int>(total),basis->pointer()[0],columns,1.0,q_->pointer()[0],columns);
        }
    } else {
        for (size_t a = 0; a < ns; ++a) {
            const auto& s = sites[a].samples;
            for (size_t begin = 0; begin < std::max<size_t>(1,s.points.size()); begin += batch_size) {
                const size_t end = std::min(s.points.size(),begin+batch_size);
                std::vector<std::array<double,3>> block(s.points.begin()+begin,s.points.begin()+end);
                auto basis = auxiliary.evaluate_screened(block, s.auxiliary_sites);
                if (end == begin) continue;  // Empty grids still validated their complete screen above.
                accumulate(a, begin, end, basis, excluded[a], negative[a]);
            }
        }
    }
    for (size_t a = 0; a < ns; ++a) { excluded_.push_back(excluded[a]); negative_.push_back(negative[a]); }
    property_finite(*q_);
}
std::shared_ptr<Matrix> IsaPartitionedMultipoles::values() const { return q_->clone(); }
} }
