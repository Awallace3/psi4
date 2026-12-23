/* Psi4: Copyright (c) 2007-2026 The Psi4 Developers.
 * SPDX-License-Identifier: LGPL-3.0-only
 */
#include "isa_sweep.h"
#include "parallel_work.h"
#include "psi4/libmints/matrix.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
namespace psi { namespace isapol {
namespace {
void sweep_require(bool ok, const char* message) {
    if (!ok) throw std::invalid_argument(message);
}
void sweep_vector(const std::vector<double>& v, size_t size) {
    sweep_require(v.size() == size, "Sweep coefficient dimension mismatch");
    for (double c : v) sweep_require(std::isfinite(c), "Sweep coefficients must be finite");
}
}
IsaASweep::IsaASweep(const std::vector<IsaExplicitBasis>& atomic,
                             const std::vector<IsaExplicitBasis>& shape,
                             const std::vector<std::vector<int>>& shell_maps,
                             const IsaFixedDensity& density) : shapes_(shape) {
    sweep_require(!atomic.empty() && atomic.size() <= static_cast<size_t>(std::numeric_limits<int>::max()),
                  "Sweep requires a nonempty bounded atom set");
    sweep_require(atomic.size() == shape.size() && atomic.size() == shell_maps.size(),
                  "Sweep basis/map count mismatch");
    for (size_t a = 0; a < atomic.size(); ++a) {
        providers_.emplace_back(atomic[a],density);
        maps_.emplace_back(atomic[a],shape[a],shell_maps[a]);
        atomic_sizes_.push_back(atomic[a].nfunction());
    }
}
IsaNoTailSweepResult IsaASweep::run(const IsaSweepState& old, const std::vector<IsaNoTailGrid>& grids,
                                       const IsaAFitOptions& options) const {
    return run_with_tails(old,grids,std::vector<IsaExponentialTail>(shapes_.size()),
                          std::vector<bool>(shapes_.size(),false),options);
}
IsaNoTailSweepResult IsaASweep::run_with_tails(const IsaSweepState& old, const std::vector<IsaNoTailGrid>& grids,
                                             const std::vector<IsaExponentialTail>& tails,
                                             const std::vector<bool>& apply_tail, const IsaAFitOptions& options) const {
    return run_prepared(old,grids,tails,apply_tail,options,{});
}
std::vector<IsaAFitData> IsaASweep::prepare(const std::vector<IsaNoTailGrid>& grids, size_t max_bytes) const {
    // Admission: basis + twelve point vectors (covering the eleven-vector
    // construction peak) + two metrics and metadata per atom, plus the density
    // block's 8 MiB scratch. Not a process RSS cap; nothing is cached on failure.
    constexpr size_t budget = 192 * 1024 * 1024, scratch = 8 * 1024 * 1024;
    const size_t available = std::min(budget,max_bytes);
    if (available < scratch) return {};
    auto admits = [&](bool full) {
        size_t remaining = (available-scratch)/sizeof(double);
        for (size_t a = 0; a < grids.size(); ++a) {
            const size_t nf = atomic_sizes_[a], np = grids[a].points.size();
            if (!full) {
                // Density-only payload plus 4 KiB/atom metadata margin. The
                // usual uncached assembly workspace is charged by its caller.
                if (remaining < 512 || np > remaining-512) return false;
                remaining -= np+512;
                continue;
            }
            if (nf > remaining / nf / 2) return false;
            remaining -= 2*nf*nf;
            if (nf > remaining/3) return false;
            remaining -= 3*nf;
            if (np > remaining/(nf+12)) return false;
            remaining -= np*(nf+12);
        }
        return true;
    };
    const bool full = admits(true);
    if (!full && !admits(false)) return {};
    std::vector<IsaAFitData> prepared;
    for (size_t a = 0; a < grids.size(); ++a) {
        if (!full) {
            // Every site usually integrates over the same molecular grid: identical
            // ordered points and density sites give bit-identical samples, so copy them.
            IsaAFitData data;
            for (size_t b = 0; b < a; ++b)
                if (grids[b].points == grids[a].points && grids[b].density_sites == grids[a].density_sites) {
                    data.density = prepared[b].density;
                    break;
                }
            if (data.density.empty())
                data.density = providers_[a].density_.evaluate(grids[a].points,grids[a].density_sites);
            prepared.push_back(std::move(data));
            continue;
        }
        IsaAFitSamples samples;
        samples.points = grids[a].points;
        samples.weights = grids[a].weights;
        samples.density_sites = grids[a].density_sites;
        samples.shape.assign(samples.points.size(),0.0);
        samples.shape_sum.assign(samples.points.size(),0.0);
        samples.previous.assign(atomic_sizes_[a],0.0);
        auto data = providers_[a].assemble(samples,IsaAFitOptions{});
        // Only immutable inputs survive construction. Overlap is keyed at use
        // by actual w_eps/s_block_only, never by an activation assumption.
        std::vector<double>().swap(data.shape);
        std::vector<double>().swap(data.shape_sum);
        std::vector<double>().swap(data.previous);
        prepared.push_back(std::move(data));
    }
    return prepared;
}
IsaASweep::SweepPlan IsaASweep::build_plan(const std::vector<IsaNoTailGrid>& grids) const {
    const size_t n = shapes_.size();
    SweepPlan plan;
    plan.representative.resize(n);
    plan.all_same_points = (n > 0);
    plan.all_same_shape_sites = (n > 0);
    plan.all_same_weights = (n > 0);
    for (size_t a = 0; a < n; ++a) {
        plan.representative[a] = a;
        for (size_t b = 0; b < a; ++b) {
            if (grids[a].points == grids[b].points) { plan.representative[a] = plan.representative[b]; break; }
        }
        if (plan.representative[a] != 0) plan.all_same_points = false;
        if (a > 0 && grids[a].shape_sites != grids[0].shape_sites) plan.all_same_shape_sites = false;
        if (a > 0 && grids[a].weights != grids[0].weights) plan.all_same_weights = false;
    }
    plan.overlap_unweighted.resize(n);
    for (size_t a = 0; a < n; ++a) plan.overlap_unweighted[a] = providers_[a].atomic_.overlap(0.0, true);
    return plan;
}

IsaNoTailSweepResult IsaASweep::run_prepared(const IsaSweepState& old, const std::vector<IsaNoTailGrid>& grids,
        const std::vector<IsaExponentialTail>& tails, const std::vector<bool>& apply_tail,
        const IsaAFitOptions& options, const std::vector<IsaAFitData>& prepared,
        const SweepPlan* plan) const {
    const size_t n = shapes_.size();
    sweep_require(tails.size() == n && apply_tail.size() == n, "Sweep tail policy count mismatch");
    sweep_require(grids.size() == n && old.atomic_coefficients.size() == n && old.shape_coefficients.size() == n,
                  "Sweep grid/state atom count mismatch");
    sweep_require(prepared.empty() || prepared.size() == n, "Sweep preparation atom count mismatch");
    for (double v : {options.w_eps, options.damping, options.positive_lambda,
                     options.positive_max_alpha, options.density_cutoff})
        sweep_require(std::isfinite(v) && v >= 0.0, "Fit options must be finite and nonnegative");
    // Validate all old state before computing any atom. Nothing is mutated or
    // partially published if a later atom fails its sampling or solve checks.
    std::vector<IsaGaussianShape> gaussians;
    gaussians.reserve(n);
    for (size_t a = 0; a < n; ++a) {
        sweep_vector(old.atomic_coefficients[a],atomic_sizes_[a]);
        sweep_vector(old.shape_coefficients[a],shapes_[a].nfunction());
        gaussians.emplace_back(shapes_[a],old.shape_coefficients[a]);
        if (tails[a].defined) {
            sweep_require(std::isfinite(tails[a].amplitude), "Tail amplitude must be finite");
            sweep_require(std::isfinite(tails[a].exponent) && tails[a].exponent > 0.0, "Tail exponent must be finite and positive");
            sweep_require(std::isfinite(tails[a].cutoff) && tails[a].cutoff >= 0.0, "Tail cutoff must be finite and nonnegative");
        }
    }
    for (size_t a = 0; a < n; ++a) {
        const auto& grid = grids[a];
        sweep_require(!grid.points.empty() && grid.weights.size() == grid.points.size(), "Sweep grid dimension mismatch");
        std::vector<bool> seen(n, false);
        for (int b : grid.shape_sites) {
            sweep_require(b >= 0 && static_cast<size_t>(b) < n, "Sweep shape neighbour out of range");
            sweep_require(!seen[b], "Duplicate sweep shape neighbour");
            seen[b] = true;
        }
        sweep_require(seen[a], "Sweep shape neighbours must include the selected atom");
    }

    // Resolve cached overlap matrices for active (w_eps, s_block_only) when plan is supplied.
    auto get_overlap = [&](size_t a) -> std::shared_ptr<Matrix> {
        if (!plan) return providers_[a].atomic_.overlap(options.w_eps, options.s_block_only);
        if (options.w_eps == 0.0) return plan->overlap_unweighted[a];
        if (plan->cached_w_eps != options.w_eps || plan->cached_s_block_only != options.s_block_only ||
            plan->overlap_weighted.size() != n) {
            plan->overlap_weighted.resize(n);
            for (size_t b = 0; b < n; ++b)
                plan->overlap_weighted[b] = providers_[b].atomic_.overlap(options.w_eps, options.s_block_only);
            plan->cached_w_eps = options.w_eps;
            plan->cached_s_block_only = options.s_block_only;
        }
        return plan->overlap_weighted[a];
    };

    const bool full = !prepared.empty() && static_cast<bool>(prepared[0].basis_values);

    // Fast shared-grid multi-atom fused path: zero basis_values matrix, zero shape vector
    // allocations, one OpenMP parallel region per 65k-point chunk for ALL atoms together!
    bool all_same_points = false;
    bool all_same_shape_sites = false;
    if (plan) {
        all_same_points = plan->all_same_points;
        all_same_shape_sites = plan->all_same_shape_sites;
    } else if (n > 0) {
        all_same_points = true;
        all_same_shape_sites = true;
        for (size_t a = 1; a < n; ++a) {
            if (grids[a].points != grids[0].points) { all_same_points = false; all_same_shape_sites = false; break; }
            if (grids[a].shape_sites != grids[0].shape_sites) all_same_shape_sites = false;
        }
    }

    if (!full && all_same_points) {
        const auto& pts = grids[0].points;
        const size_t np = pts.size();
        // Ensure densities are available (either from prepared density-only cache or evaluated once per unique screen).
        std::vector<const std::vector<double>*> density_ptrs(n, nullptr);
        std::vector<std::vector<double>> owned_densities;
        if (!prepared.empty()) {
            for (size_t a = 0; a < n; ++a) {
                sweep_require(prepared[a].density.size() == np, "Fit sample/vector dimension mismatch");
                density_ptrs[a] = &prepared[a].density;
            }
        } else {
            owned_densities.resize(n);
            for (size_t a = 0; a < n; ++a) {
                bool reused = false;
                for (size_t b = 0; b < a; ++b) {
                    if (grids[b].density_sites == grids[a].density_sites) {
                        density_ptrs[a] = density_ptrs[b];
                        reused = true;
                        break;
                    }
                }
                if (!reused) {
                    owned_densities[a] = providers_[a].density_.evaluate(pts, grids[a].density_sites);
                    density_ptrs[a] = &owned_densities[a];
                }
            }
        }
        // Validate weights once per unique grid if not already validated.
        if (!plan || !plan->static_validated) {
            for (size_t a = 0; a < n; ++a) {
                if (a > 0 && plan && plan->all_same_weights) break;
                for (double w : grids[a].weights)
                    sweep_require(std::isfinite(w), "Fit sample/vector values must be finite");
            }
            for (size_t a = 0; a < n; ++a) {
                if (a > 0 && density_ptrs[a] == density_ptrs[0]) continue;
                for (double d : *density_ptrs[a])
                    sweep_require(std::isfinite(d), "Fit sample/vector values must be finite");
            }
        }

        // Precompute overlap matrices before the parallel loop.
        std::vector<std::shared_ptr<Matrix>> overlaps(n);
        for (size_t a = 0; a < n; ++a) overlaps[a] = get_overlap(a);

        // Flat offset of each atom's RHS in a per-block buffer.
        std::vector<size_t> rhs_off(n + 1, 0);
        for (size_t a = 0; a < n; ++a) rhs_off[a + 1] = rhs_off[a] + static_cast<size_t>(atomic_sizes_[a]);
        const size_t total_nf = rhs_off[n];

        std::vector<double> rhs_total(total_nf, 0.0);
        std::vector<double> pop_total(n, 0.0);
        std::vector<int> excl_total(n, 0);
        std::vector<int> clip_total(n, 0);

        constexpr size_t kBlock = 256;
        constexpr size_t kChunkBlocks = 512;
        const size_t nblocks = (np + kBlock - 1) / kBlock;
        const size_t alloc_blocks = std::min(nblocks, kChunkBlocks);
        std::vector<double> chunk_rhs(alloc_blocks * total_nf);
        std::vector<double> chunk_pop(alloc_blocks * n);
        std::vector<int> chunk_excl(alloc_blocks * n);
        std::vector<int> chunk_clip(alloc_blocks * n);

        // Pre-identify which sites are needed by any grid.shape_sites.
        std::vector<bool> site_needed(n, false);
        for (size_t a = 0; a < n; ++a)
            for (int b : grids[a].shape_sites) site_needed[b] = true;

        const bool skip_pt_finite = plan && plan->static_validated;
        for (size_t b0 = 0; b0 < nblocks; b0 += kChunkBlocks) {
            const size_t nb = std::min(kChunkBlocks, nblocks - b0);
            int threads = 1;
#ifdef _OPENMP
            if (nb >= 2 && !omp_in_parallel())
                threads = static_cast<int>(std::min(nb, static_cast<size_t>(std::max(1, Process::environment.get_n_threads()))));
#endif
            std::vector<std::exception_ptr> errors(threads);
            std::vector<size_t> failed(threads, nb);
#ifdef _OPENMP
#pragma omp parallel num_threads(threads) if (threads > 1)
#endif
            {
                int worker = 0;
#ifdef _OPENMP
                worker = omp_get_thread_num();
#endif
                // Allocated ONCE per thread (not per 256-point block).
                std::vector<double> shapes_blk(n * kBlock);
                std::vector<double> dx_all(n * kBlock), dy_all(n * kBlock), dz_all(n * kBlock), r2_all(n * kBlock);
                double ssum_shared[kBlock];
                double ssum_local[kBlock];
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 4)
#endif
                for (size_t lb = 0; lb < nb; ++lb) {
                    try {
                        const size_t blk = b0 + lb;
                        const size_t begin = blk * kBlock;
                        const int m = static_cast<int>(std::min(kBlock, np - begin));
                        if (!skip_pt_finite) {
                            for (int p = 0; p < m; ++p) {
                                const auto& pt = pts[begin + p];
                                sweep_require(std::isfinite(pt[0]) && std::isfinite(pt[1]) && std::isfinite(pt[2]),
                                              "Shape sample points must be finite");
                            }
                        }
                        for (size_t a = 0; a < n; ++a) {
                            const auto& cen = providers_[a].centre();
                            double* dxa = dx_all.data() + a * kBlock;
                            double* dya = dy_all.data() + a * kBlock;
                            double* dza = dz_all.data() + a * kBlock;
                            double* r2a = r2_all.data() + a * kBlock;
                            for (int p = 0; p < m; ++p) {
                                const auto& pt = pts[begin + p];
                                const double x = pt[0] - cen[0], y = pt[1] - cen[1], z = pt[2] - cen[2];
                                const double rr = x * x + y * y + z * z;
                                sweep_require(std::isfinite(rr), "Nonfinite shape sample distance");
                                dxa[p] = x; dya[p] = y; dza[p] = z; r2a[p] = rr;
                            }
                            int neg = 0;
                            if (site_needed[a]) {
                                gaussians[a].sample_block_r2(r2a, m, tails[a], apply_tail[a],
                                                             shapes_blk.data() + a * kBlock, neg);
                            }
                            chunk_clip[lb * n + a] = neg;
                        }
                        if (all_same_shape_sites) {
                            std::fill_n(ssum_shared, m, 0.0);
                            for (int b : grids[0].shape_sites) {
                                const double* wb = shapes_blk.data() + static_cast<size_t>(b) * kBlock;
                                for (int p = 0; p < m; ++p) {
                                    ssum_shared[p] += wb[p];
                                    sweep_require(std::isfinite(ssum_shared[p]), "Nonfinite sweep shape sum");
                                }
                            }
                        }
                        for (size_t a = 0; a < n; ++a) {
                            const double* ssum = ssum_shared;
                            if (!all_same_shape_sites) {
                                std::fill_n(ssum_local, m, 0.0);
                                for (int b : grids[a].shape_sites) {
                                    const double* wb = shapes_blk.data() + static_cast<size_t>(b) * kBlock;
                                    for (int p = 0; p < m; ++p) {
                                        ssum_local[p] += wb[p];
                                        sweep_require(std::isfinite(ssum_local[p]), "Nonfinite sweep shape sum");
                                    }
                                }
                                ssum = ssum_local;
                            }
                            providers_[a].accumulate_rhs_block(
                                m,
                                dx_all.data() + a * kBlock, dy_all.data() + a * kBlock,
                                dz_all.data() + a * kBlock, r2_all.data() + a * kBlock,
                                grids[a].weights.data() + begin,
                                density_ptrs[a]->data() + begin,
                                shapes_blk.data() + a * kBlock,
                                ssum,
                                options,
                                chunk_rhs.data() + lb * total_nf + rhs_off[a],
                                chunk_pop[lb * n + a],
                                chunk_excl[lb * n + a]);
                        }
                    } catch (...) {
                        if (lb < failed[worker]) {
                            failed[worker] = lb;
                            errors[worker] = std::current_exception();
                        }
                    }
                }
            }
            const auto first = std::min_element(failed.begin(), failed.end());
            if (*first != nb) std::rethrow_exception(errors[first - failed.begin()]);
            for (size_t lb = 0; lb < nb; ++lb) {
                const double* br = chunk_rhs.data() + lb * total_nf;
                for (size_t k = 0; k < total_nf; ++k) rhs_total[k] += br[k];
                for (size_t a = 0; a < n; ++a) {
                    pop_total[a] += chunk_pop[lb * n + a];
                    excl_total[a] += chunk_excl[lb * n + a];
                    clip_total[a] += chunk_clip[lb * n + a];
                }
            }
        }
        if (plan) plan->static_validated = true;

        IsaNoTailSweepResult result;
        result.next.atomic_coefficients.reserve(n);
        result.next.shape_coefficients.reserve(n);
        result.fits.reserve(n);
        result.clipped_shape_points.reserve(n);
        for (size_t a = 0; a < n; ++a) {
            std::vector<double> rhs_a(rhs_total.begin() + rhs_off[a], rhs_total.begin() + rhs_off[a + 1]);
            auto fit = providers_[a].solve_from_rhs(rhs_a, pop_total[a], excl_total[a],
                                                    old.atomic_coefficients[a], overlaps[a], options);
            std::vector<double> coefficients(atomic_sizes_[a]);
            for (int k = 0; k < atomic_sizes_[a]; ++k) coefficients[k] = fit.coefficients->get(k, 0);
            result.next.shape_coefficients.push_back(maps_[a].project(coefficients));
            result.next.atomic_coefficients.push_back(std::move(coefficients));
            result.fits.push_back(std::move(fit));
            result.clipped_shape_points.push_back(clip_total[a]);
        }
        return result;
    }

    // General path (full prepared basis cache or distinct per-atom grids).
    std::vector<size_t> local_rep;
    if (!plan) {
        local_rep.resize(n);
        for (size_t a = 0; a < n; ++a) {
            local_rep[a] = a;
            for (size_t b = 0; b < a; ++b)
                if (grids[a].points == grids[b].points) { local_rep[a] = local_rep[b]; break; }
        }
    }
    const auto& representative = plan ? plan->representative : local_rep;
    struct ShapeSamples { size_t grid, site; std::vector<double> values; int clipped; };
    std::vector<ShapeSamples> shared;
    size_t shape_budget = 32 * 1024 * 1024 / sizeof(double);
    IsaNoTailSweepResult result;
    for (size_t a = 0; a < n; ++a) {
        const auto& grid = grids[a];
        std::vector<double> shape_sum(grid.points.size(), 0.0);
        size_t shape_idx = 0;
        bool has_shape_idx = false;
        std::vector<double> shape_owned;
        int clipped = 0;
        for (int b : grid.shape_sites) {
            size_t cached_idx = shared.size();
            for (size_t idx = 0; idx < shared.size(); ++idx) {
                if (shared[idx].grid == representative[a] && shared[idx].site == static_cast<size_t>(b)) {
                    cached_idx = idx;
                    break;
                }
            }
            std::vector<double> temporary;
            int negative = 0;
            if (cached_idx == shared.size()) {
                temporary = gaussians[b].sample_counted(grid.points,tails[b],apply_tail[b],&negative);
                if (temporary.size() <= shape_budget) {
                    shape_budget -= temporary.size();
                    cached_idx = shared.size();
                    shared.push_back({representative[a],static_cast<size_t>(b),std::move(temporary),negative});
                }
            }
            const bool is_cached = (cached_idx < shared.size());
            const auto& w = is_cached ? shared[cached_idx].values : temporary;
            for (size_t p = 0; p < grid.points.size(); ++p) {
                shape_sum[p] += w[p];
                sweep_require(std::isfinite(shape_sum[p]), "Nonfinite sweep shape sum");
            }
            if (static_cast<size_t>(b) == a) {
                if (is_cached) {
                    shape_idx = cached_idx;
                    has_shape_idx = true;
                    clipped = shared[cached_idx].clipped;
                } else {
                    shape_owned = std::move(temporary);
                    has_shape_idx = false;
                    clipped = negative;
                }
            }
        }
        const auto& shape_vec = has_shape_idx ? shared[shape_idx].values : shape_owned;
        IsaAFitResult fit;
        if (!full) {
            std::vector<double> density_owned;
            const std::vector<double>* dptr = nullptr;
            if (!prepared.empty()) {
                dptr = &prepared[a].density;
            } else {
                density_owned = providers_[a].density_.evaluate(grid.points, grid.density_sites);
                dptr = &density_owned;
            }
            fit = providers_[a].fit_fused(grid.points, grid.weights, *dptr, shape_vec, shape_sum,
                                          old.atomic_coefficients[a], get_overlap(a), options,
                                          plan && plan->static_validated);
        } else {
            auto data = prepared[a]; // Private matrices shared read-only; vectors owned per call.
            data.shape = shape_vec;
            data.shape_sum = std::move(shape_sum);
            data.previous = old.atomic_coefficients[a];
            if (options.w_eps != 0.0) data.overlap = get_overlap(a);
            fit = isa_a_fit_step(data,options);
        }
        std::vector<double> coefficients(atomic_sizes_[a]);
        for (int k = 0; k < atomic_sizes_[a]; ++k) coefficients[k] = fit.coefficients->get(k,0);
        result.next.shape_coefficients.push_back(maps_[a].project(coefficients));
        result.next.atomic_coefficients.push_back(std::move(coefficients));
        result.fits.push_back(std::move(fit));
        result.clipped_shape_points.push_back(clipped);
    }
    return result;
}
} }
