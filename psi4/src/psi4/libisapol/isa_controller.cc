/* Psi4: Copyright (c) 2007-2026 The Psi4 Developers.
 * SPDX-License-Identifier: LGPL-3.0-only
 */
#include "isa_controller.h"
#include "psi4/libqt/qt.h"
#include <algorithm>
#include <cmath>
#include <deque>
#include <limits>
#include <stdexcept>
namespace psi { namespace isapol {
namespace {
void controller_require(bool ok, const char* message) {
    if (!ok) throw std::invalid_argument(message);
}
void controller_vector(const std::vector<double>& v, size_t n) {
    controller_require(v.size() == n, "Controller state vector dimension mismatch");
    for (double x : v) controller_require(std::isfinite(x), "Controller state values must be finite");
}
}
IsaAController::IsaAController(const std::vector<IsaExplicitBasis>& atomic,
        const std::vector<IsaExplicitBasis>& shape, const std::vector<std::vector<int>>& shell_maps,
        const IsaFixedDensity& density, const std::vector<IsaNoTailGrid>& grids,
        const IsaAControllerOptions& options)
    : sweep_(atomic,shape,shell_maps,density), shapes_(shape), grids_(grids), options_(options) {
    const size_t n = shape.size();
    controller_require(grids.size() == n, "Controller grid count mismatch");
    for (double x : {options.convergence,options.w_eps_activation,options.positive_activation,
                     options.tail_activation,options.fit.w_eps,options.fit.positive_lambda,
                     options.fit.damping,options.fit.positive_max_alpha,options.fit.density_cutoff})
        controller_require(std::isfinite(x) && x >= 0, "Controller thresholds/settings must be finite and nonnegative");
    controller_require(options.convergence > 0, "Controller convergence threshold must be positive");
    controller_require(std::isfinite(options.mixing) && options.mixing >= 0 && options.mixing <= 1,
                       "Controller mixing must be in [0,1]");
    controller_require(options.tail_fit_policy == IsaTailFitPolicy::Always ||
                       options.tail_fit_policy == IsaTailFitPolicy::WhenEnabled, "Invalid controller tail fit policy");
    controller_require(options.max_iterations > 0 && options.mixing_skip >= 0 && options.tail_iteration_limit >= 0,
                       "Controller iteration limits must be valid");
    controller_require(options.anderson_depth >= 0 && options.anderson_start >= 0,
                       "Controller Anderson settings must be nonnegative");
    if (options.anderson_depth > 0) {
        controller_require(options.mixing == 0 && options.fit.damping == 0 && options.fix_tails,
                           "Anderson acceleration requires tails and excludes mixing and damping");
        controller_require(std::isfinite(options.charge_convergence) && options.charge_convergence > 0,
                           "Controller charge convergence must be positive");
    }
    if (options_.tail_allowed.empty()) options_.tail_allowed.assign(n,true);
    if (options_.convergence_included.empty()) options_.convergence_included.assign(n,true);
    controller_require(options_.tail_allowed.size() == n && options_.convergence_included.size() == n,
                       "Controller site mask dimension mismatch");
    controller_require(std::any_of(options_.convergence_included.begin(),options_.convergence_included.end(),
                                  [](bool v) { return v; }), "Controller MaxDelta requires an included site");
    if (options.fix_tails || !options.tail_cutoffs.empty()) {
        controller_require(options.tail_cutoffs.size() == n, "Controller requires explicit per-site tail cutoffs");
        for (double r : options.tail_cutoffs)
            controller_require(std::isfinite(r) && r >= 1e-8, "Controller tail cutoffs must be finite and at least 1e-8");
    }
    for (size_t a = 0; a < n; ++a) {
        atomic_sizes_.push_back(atomic[a].nfunction());
        overlaps_.push_back(shape[a].overlap());
    }
    plan_ = sweep_.build_plan(grids_);
    prepared_ = sweep_.prepare(grids_,options_.cache_max_bytes);
}
std::shared_ptr<IsaAController> IsaAController::without_prepared_cache() const {
    auto snapshot = std::make_shared<IsaAController>(*this);
    snapshot->prepared_.clear();
    return snapshot;
}
void IsaAController::validate(const IsaAControllerState& state) const {
    const size_t n = shapes_.size();
    controller_require(state.coefficients.atomic_coefficients.size() == n &&
                       state.coefficients.shape_coefficients.size() == n && state.tails.size() == n,
                       "Controller state atom count mismatch");
    controller_require(state.iteration >= 0 && state.iteration <= options_.max_iterations, "Invalid controller iteration");
    controller_require(std::isfinite(state.max_delta) && state.max_delta >= 0, "Invalid controller MaxDelta");
    controller_require((state.active_w_eps == 0 || state.active_w_eps == options_.fit.w_eps) &&
                       (state.active_positive_lambda == 0 || state.active_positive_lambda == options_.fit.positive_lambda),
                       "Controller active settings disagree with configuration");
    controller_vector(state.saved_shape_charges,n);
    for (size_t a = 0; a < n; ++a) {
        controller_vector(state.coefficients.atomic_coefficients[a],atomic_sizes_[a]);
        controller_vector(state.coefficients.shape_coefficients[a],shapes_[a].nfunction());
        IsaGaussianShape(shapes_[a],state.coefficients.shape_coefficients[a]).sample({},state.tails[a],false);
    }
}
IsaAControllerState IsaAController::initialize(const IsaSweepState& coefficients) const {
    IsaAControllerState state;
    state.coefficients = coefficients;
    state.tails.resize(shapes_.size());
    state.saved_shape_charges.assign(shapes_.size(),0.0);
    state.active_w_eps = options_.w_eps_activation > 0 ? 0 : options_.fit.w_eps;
    state.active_positive_lambda = options_.positive_activation > 0 ? 0 : options_.fit.positive_lambda;
    validate(state);
    for (size_t a = 0; a < shapes_.size(); ++a)
        state.saved_shape_charges[a] = IsaGaussianShape(shapes_[a],coefficients.shape_coefficients[a]).exterior_charge(0);
    return state;
}
IsaAControllerStep IsaAController::step(const IsaAControllerState& old) const {
    validate(old);
    controller_require(!old.converged, "Controller is already converged");
    controller_require(old.iteration < options_.max_iterations, "Controller maximum iterations reached");
    IsaAFitOptions active = options_.fit;
    active.w_eps = old.active_w_eps; active.positive_lambda = old.active_positive_lambda;
    std::vector<bool> apply(shapes_.size(),false);
    for (size_t a = 0; a < shapes_.size(); ++a) apply[a] = old.apply_tails && options_.tail_allowed[a];
    IsaAControllerStep result;
    result.raw_sweep = sweep_.run_prepared(old.coefficients,grids_,old.tails,apply,active,prepared_,&plan_);
    result.next = old;
    result.next.iteration = old.iteration+1;
    result.next.coefficients = result.raw_sweep.next;
    result.next.max_delta = 0;
    result.next.converged = true;
    for (size_t a = 0; a < shapes_.size(); ++a) {
        const auto& raw = result.raw_sweep.next.shape_coefficients[a];
        const auto& previous = old.coefficients.shape_coefficients[a];
        const double delta = isa_overlap_change(raw,previous,overlaps_[a]);
        const bool converged = delta < options_.convergence;
        result.deltas.push_back(delta); result.atom_converged.push_back(converged);
        result.shape_charges.push_back(IsaGaussianShape(shapes_[a],raw).exterior_charge(0));
        result.next.saved_shape_charges[a] = result.shape_charges.back();
        if (options_.convergence_included[a]) {
            result.next.converged = result.next.converged && converged;
            result.next.max_delta = std::max(result.next.max_delta,delta);
        }
        // Convergence/charge are deliberately PRE-mixing; full D is never mixed here.
        if (!converged && options_.mixing > 0 && result.next.iteration > options_.mixing_skip)
            for (size_t k = 0; k < raw.size(); ++k)
                result.next.coefficients.shape_coefficients[a][k] = (1-options_.mixing)*raw[k]+options_.mixing*previous[k];
    }
    if (options_.w_eps_activation > 0)
        result.next.active_w_eps = result.next.max_delta <= options_.w_eps_activation ? options_.fit.w_eps : 0;
    if (options_.positive_activation > 0)
        result.next.active_positive_lambda = result.next.max_delta <= options_.positive_activation ? options_.fit.positive_lambda : 0;
    result.next.apply_tails = options_.fix_tails &&
        (result.next.max_delta <= options_.tail_activation || result.next.iteration > options_.tail_iteration_limit);
    // Source lag: fit NEXT tails from OLD Gaussian shapes, before committing the
    // next mixed shapes. Do not silently replace this with fitting the new state.
    // WhenEnabled gates on the ENTERING flag; a skipped step keeps next.tails as
    // the copied old.tails (possibly still undefined) and reports no new fit.
    const bool fit = options_.tail_fit_policy == IsaTailFitPolicy::Always || old.apply_tails;
    if (!options_.tail_cutoffs.empty())
        for (size_t a = 0; a < shapes_.size(); ++a) {
            if (!fit) {
                IsaTailFitResult skipped;
                skipped.tail = old.tails[a];
                skipped.gaussian_tail_charge = skipped.ionization_potential = std::nan("");
                skipped.status = "skipped_tail_fix_off";
                result.tail_fits.push_back(std::move(skipped));
                continue;
            }
            auto tail = IsaGaussianShape(shapes_[a],old.coefficients.shape_coefficients[a]).fit_tail(options_.tail_cutoffs[a],old.tails[a]);
            result.next.tails[a] = tail.tail;
            result.tail_fits.push_back(std::move(tail));
        }
    return result;
}
IsaAControllerResult IsaAController::run(const IsaAControllerState& initial) const {
    if (options_.anderson_depth > 0) return run_fixed_point(initial);
    validate(initial);
    IsaAControllerResult result;
    result.state = initial;
    while (!result.state.converged && result.state.iteration < options_.max_iterations) {
        auto iteration = step(result.state);
        result.state = iteration.next;
        result.history.push_back(std::move(iteration));
    }
    finish(result);
    return result;
}
void IsaAController::finish(IsaAControllerResult& result) const {
    result.termination = result.state.converged ? "converged" : "max_iterations";
    // Postconvergence refit. The loop's own fits lag one iteration behind by
    // construction; CamCASP closes that lag once, after w0 := w, by refitting from
    // the final shape and STORING the result for every downstream stage. Do not fold
    // this back into step(): the in-loop lag is the recurrence and must stay.
    result.final_tails = result.state.tails;
    if (!options_.tail_cutoffs.empty())
        for (size_t a = 0; a < shapes_.size(); ++a) {
            auto tail = IsaGaussianShape(shapes_[a],result.state.coefficients.shape_coefficients[a])
                            .fit_tail(options_.tail_cutoffs[a],result.state.tails[a]);
            result.final_tails[a] = tail.tail;
            result.final_tail_fits.push_back(std::move(tail));
        }
}
IsaAControllerResult IsaAController::run_fixed_point(const IsaAControllerState& initial) const {
    validate(initial);
    const size_t n = shapes_.size();
    std::vector<size_t> offset(n+1,0);
    for (size_t a = 0; a < n; ++a) offset[a+1] = offset[a]+shapes_[a].nfunction();
    const size_t nx = offset[n];
    // Residuals are weighted by primitive charge, so they are in electrons.
    std::vector<double> charge(nx);
    for (size_t a = 0; a < n; ++a) {
        std::vector<double> unit(shapes_[a].nfunction(),0.0);
        for (size_t k = 0; k < unit.size(); ++k) {
            unit[k] = 1;
            charge[offset[a]+k] = IsaGaussianShape(shapes_[a],unit).exterior_charge(0);
            unit[k] = 0;
        }
    }
    auto pack = [&](const IsaSweepState& s) {
        std::vector<double> x; x.reserve(nx);
        for (const auto& c : s.shape_coefficients) x.insert(x.end(),c.begin(),c.end());
        return x;
    };
    // Tails are a function of the shape here, with no one-step lag.
    auto enter = [&](IsaAControllerState& s, const std::vector<double>& x) {
        for (size_t a = 0; a < n; ++a) {
            auto& c = s.coefficients.shape_coefficients[a];
            c.assign(x.begin()+offset[a],x.begin()+offset[a+1]);
            s.tails[a] = IsaGaussianShape(shapes_[a],c).fit_tail(options_.tail_cutoffs[a],s.tails[a]).tail;
        }
        s.active_w_eps = options_.fit.w_eps;
        s.active_positive_lambda = options_.fit.positive_lambda;
        s.apply_tails = true;
        s.converged = false;
    };
    IsaAControllerResult result;
    result.state = initial;
    result.state.converged = false;
    for (int k = 0; k < options_.anderson_start && result.state.iteration < options_.max_iterations; ++k) {
        auto warm = step(result.state);
        warm.next.converged = false;
        result.state = warm.next;
        result.history.push_back(std::move(warm));
    }
    const size_t depth = options_.anderson_depth;
    std::deque<std::vector<double>> dx, df;  // successive differences of input and residual
    std::vector<double> x = pack(result.state.coefficients), last_x, last_f;
    double best = std::numeric_limits<double>::max();
    enter(result.state,x);
    while (result.state.iteration < options_.max_iterations) {
        auto sweep = step(result.state);
        const std::vector<double> g = pack(sweep.raw_sweep.next);
        std::vector<double> f(nx);
        double residual = 0;
        for (size_t a = 0; a < n; ++a)
            for (size_t i = offset[a]; i < offset[a+1]; ++i) {
                f[i] = charge[i]*(g[i]-x[i]);
                if (!options_.convergence_included.empty() && !options_.convergence_included[a]) continue;
                if (std::abs(f[i]) > residual) { residual = std::abs(f[i]); sweep.charge_change_site = a; }
            }
        sweep.charge_change = residual;
        const bool converged = residual < options_.charge_convergence;
        if (!last_f.empty()) {
            std::vector<double> ex(nx), ef(nx);
            for (size_t i = 0; i < nx; ++i) { ex[i] = x[i]-last_x[i]; ef[i] = f[i]-last_f[i]; }
            dx.push_back(std::move(ex)); df.push_back(std::move(ef));
            if (dx.size() > depth) { dx.pop_front(); df.pop_front(); }
        }
        if (residual > 10*best) { dx.clear(); df.clear(); best = residual; }  // the history misleads: restart
        best = std::min(best,residual);
        last_x = x; last_f = f;
        x = g;
        if (!converged && !df.empty()) {
            const int m = static_cast<int>(df.size()), rows = static_cast<int>(nx);
            std::vector<double> a, b(f), s(m);
            a.reserve(nx*m);
            for (const auto& c : df) a.insert(a.end(),c.begin(),c.end());
            b.resize(std::max(rows,m),0.0);
            int rank = 0;
            double query = 0;
            C_DGELSS(rows,m,1,a.data(),rows,b.data(),static_cast<int>(b.size()),s.data(),1e-10,&rank,&query,-1);
            std::vector<double> work(static_cast<size_t>(query)+1);
            controller_require(C_DGELSS(rows,m,1,a.data(),rows,b.data(),static_cast<int>(b.size()),s.data(),1e-10,
                                        &rank,work.data(),static_cast<int>(work.size())) == 0,
                               "Anderson least squares failed");
            for (int c = 0; c < m; ++c)
                for (size_t i = 0; i < nx; ++i) x[i] -= b[c]*(dx[c][i]+df[c][i]/charge[i]);
        }
        result.state = sweep.next;
        enter(result.state,x);
        result.state.converged = converged;
        sweep.next = result.state;
        result.history.push_back(std::move(sweep));
        if (converged) break;
    }
    finish(result);
    return result;
}
} }
