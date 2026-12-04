/*
 * Psi4: an open-source quantum chemistry software package
 * Copyright (c) 2007-2026 The Psi4 Developers.
 * SPDX-License-Identifier: LGPL-3.0-only
 *
 * ISA-A numerical conventions follow CamCASP by Alston J. Misquitta and
 * Anthony J. Stone. See stockholder.F90:2985-3125,3971-4094 and
 * num_integrals.F90:622-870. No CamCASP source is linked into this module.
 * The shape map, fixed density and fit provider below were moved unchanged from
 * explicit_basis.cc so that the basis translation unit does not depend on ISA.
 */
#include "isa_fit.h"
#include "parallel_work.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

#include "psi4/libmints/matrix.h"
#include "psi4/libqt/qt.h"

namespace psi {
namespace isapol {
namespace {
[[noreturn]] void fail(const std::string& message) { throw std::runtime_error("ISA-A fit: " + message); }
// Literal messages: no std::string is built unless the check fails.
void require(bool ok, const char* message) {
    if (!ok) fail(message);
}
void require(bool ok, const std::string& message) {
    if (!ok) fail(message);
}
// Branch-free scan: |x| <= DBL_MAX is false exactly for inf and NaN.
bool all_finite(const double* x, size_t n) {
    unsigned bad = 0;
    for (size_t i = 0; i < n; ++i) bad |= !(std::abs(x[i]) <= std::numeric_limits<double>::max());
    return bad == 0;
}
void finite_vector(const std::vector<double>& v, size_t n, const char* name) {
    if (v.size() != n) fail(std::string(name) + " has the wrong size");
    if (!all_finite(v.data(), n)) fail(std::string(name) + " contains a nonfinite value");
}
void finite_matrix(const std::shared_ptr<Matrix>& m, int rows, int cols, const char* name) {
    if (!(m && m->nirrep() == 1 && m->symmetry() == 0)) fail(std::string(name) + " must be a C1 matrix");
    if (!(m->nrow() == rows && m->ncol() == cols)) fail(std::string(name) + " has the wrong dimensions");
    if (rows == 0 || cols == 0) return;
    // A C1 Matrix is one contiguous block. Large ones (collocation) scan in parallel.
    const double* values = m->pointer()[0];
    const size_t total = static_cast<size_t>(rows) * static_cast<size_t>(cols);
    constexpr size_t chunk = size_t(1) << 18;
    const size_t chunks = (total + chunk - 1) / chunk;
    std::vector<unsigned char> ok(chunks, 1);
    detail::parallel_work(chunks, 2, [&](size_t c) {
        const size_t begin = c * chunk;
        ok[c] = all_finite(values + begin, std::min(chunk, total - begin));
    });
    for (unsigned char x : ok)
        if (!x) fail(std::string(name) + " contains a nonfinite value");
}
double symmetric_metric(const std::shared_ptr<Matrix>& m, int n) {
    finite_matrix(m, n, n, "overlap");
    double scale = 0.0;
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) scale = std::max(scale, std::abs(m->get(i, j)));
    require(scale > 0.0, "overlap diagonal must be positive");
    for (int i = 0; i < n; ++i) {
        require(m->get(i, i) > 0.0, "overlap diagonal must be positive");
        for (int j = 0; j < i; ++j)
            require(std::abs(m->get(i, j) / scale - m->get(j, i) / scale) <= 1.e-12,
                    "overlap must be symmetric");
    }
    return scale;
}
/// Input-contract failures of the moved explicit-input classes; ValueError in Python.
void input_require(bool ok, const char* message) {
    if (!ok) throw std::invalid_argument(message);
}
}  // namespace

IsaShapeMap::IsaShapeMap(const IsaExplicitBasis& atomic, const IsaExplicitBasis& shape,
                         const std::vector<int>& shell_map) : atomic_nfunction_(atomic.nfunction()) {
    input_require(atomic.role_ == IsaBasisRole::AtomAux && shape.role_ == IsaBasisRole::Shape,
                  "Shape map requires AtomAux and Shape roles");
    input_require(shell_map.size() == shape.shells_.size(), "Shape map dimension mismatch (no padding)");
    std::vector<int> starts;
    int column = 0;
    for (const auto& s : atomic.shells_) {
        starts.push_back(column);
        column += IsaExplicitBasis::shell_size(s.l,atomic.representation_);
    }
    std::vector<bool> used(atomic.shells_.size(),false);
    for (size_t i = 0; i < shell_map.size(); ++i) {
        const int target = shell_map[i];
        input_require(target >= 0 && static_cast<size_t>(target) < atomic.shells_.size(), "Shape map target out of range");
        input_require(!used[target], "Duplicate shape map target");
        used[target] = true;
        const auto& a = atomic.shells_[target];
        const auto& s = shape.shells_[i];
        input_require(a.l == 0, "Shape map target must be an s shell");
        input_require(atomic.centres_[a.centre] == shape.centres_[s.centre] &&
                      a.exponents == s.exponents && a.coefficients == s.coefficients,
                      "Shape map requires exactly matching shell descriptors");
        columns_.push_back(starts[target]);
    }
}
std::vector<double> IsaShapeMap::project(const std::vector<double>& atomic_coefficients) const {
    input_require(atomic_coefficients.size() == static_cast<size_t>(atomic_nfunction_), "Atomic coefficient dimension mismatch");
    for (double c : atomic_coefficients) input_require(std::isfinite(c), "Atomic coefficients must be finite");
    std::vector<double> result;
    for (int column : columns_) result.push_back(atomic_coefficients[column]);
    return result;
}
IsaFixedDensity::IsaFixedDensity(const IsaExplicitBasis& basis, const std::vector<double>& coefficients)
    : basis_(basis), coefficients_(coefficients) {
    input_require(basis.role() == IsaBasisRole::MolecularAux, "Fixed density requires molecular AUX, not AtomAux/shape");
    input_require(coefficients.size() == static_cast<size_t>(basis.nfunction()), "Density coefficient dimension mismatch");
    for (double c : coefficients) input_require(std::isfinite(c), "Density coefficients must be finite");
}
std::vector<double> IsaFixedDensity::evaluate(const std::vector<std::array<double,3>>& points,
                                             const std::vector<int>& sites) const {
    // Bound AUX scratch independently of the molecular point count. Even
    // screened zero columns participate in the original ordered k contraction.
    input_require(points.size() <= static_cast<size_t>(std::numeric_limits<int>::max()), "Too many density points");
    constexpr size_t scratch_bytes = 8 * 1024 * 1024;
    const size_t row_bytes = sizeof(double)*static_cast<size_t>(basis_.nfunction());
    input_require(row_bytes <= scratch_bytes, "Density sample row exceeds 8 MiB scratch budget");
    const size_t blocksize = std::min(size_t(4096),scratch_bytes/row_bytes);
    std::vector<double> density(points.size(),0.0);
    // Validate the screening policy even for an empty point set.
    if (points.empty()) basis_.evaluate_screened({},sites);
    for (size_t start = 0; start < points.size(); start += blocksize) {
        const size_t count = std::min(blocksize,points.size()-start);
        std::vector<std::array<double,3>> block(points.begin()+start,points.begin()+start+count);
        auto samples = basis_.evaluate_screened(block,sites);
        auto phi = samples->pointer();
        detail::parallel_work(count,256,[&](size_t i) {
            for (int k = 0; k < basis_.nfunction(); ++k) density[start+i] += phi[i][k]*coefficients_[k];
            input_require(std::isfinite(density[start+i]), "Nonfinite density sample");
        });
    }
    return density;
}
IsaAFitProvider::IsaAFitProvider(const IsaExplicitBasis& atomic, const IsaFixedDensity& density)
    : atomic_(atomic), density_(density), centre_(atomic.centres_[atomic.shells_[0].centre]) {
    input_require(atomic.role_ == IsaBasisRole::AtomAux, "Fit provider requires AtomAux");
    for (const auto& shell : atomic.shells_) {
        input_require(atomic.centres_[shell.centre] == centre_, "Fit provider requires co-centred AtomAux");
        input_require(shell.exponents.size() == 1, "Fit provider requires primitive (uncontracted) AtomAux shells");
        const int n = IsaExplicitBasis::shell_size(shell.l,atomic.representation_);
        angular_.insert(angular_.end(),n,shell.l);
        exponents_.insert(exponents_.end(),n,shell.exponents[0]);
    }
}
IsaAFitData IsaAFitProvider::assemble(const IsaAFitSamples& samples, const IsaAFitOptions& options) const {
    return assemble_impl(samples,options,nullptr);
}
IsaAFitData IsaAFitProvider::assemble_impl(const IsaAFitSamples& samples, const IsaAFitOptions& options,
                                         const std::vector<double>* fixed_density) const {
    const size_t n = samples.points.size();
    input_require(n > 0 && n <= static_cast<size_t>(std::numeric_limits<int>::max()), "Fit samples require a nonempty bounded point set");
    auto check = [](const std::vector<double>& v, size_t size) {
        input_require(v.size() == size, "Fit sample/vector dimension mismatch");
        for (double x : v) input_require(std::isfinite(x), "Fit sample/vector values must be finite");
    };
    check(samples.weights,n); check(samples.shape,n); check(samples.shape_sum,n);
    check(samples.previous,atomic_.nfunction());
    for (double v : {options.w_eps,options.damping,options.positive_lambda,
                     options.positive_max_alpha,options.density_cutoff})
        input_require(std::isfinite(v) && v >= 0, "Fit options must be finite and nonnegative");
    IsaAFitData data;
    data.weights = samples.weights; data.shape = samples.shape; data.shape_sum = samples.shape_sum;
    data.previous = samples.previous; data.angular_momenta = angular_; data.exponents = exponents_;
    data.radius_squared.reserve(n);
    for (auto p : samples.points) {
        double r2 = 0.0;
        for (int axis = 0; axis < 3; ++axis) {
            input_require(std::isfinite(p[axis]), "Fit points must be finite");
            const double d = p[axis]-centre_[axis];
            r2 += d*d;
        }
        input_require(std::isfinite(r2), "Nonfinite fit squared distance");
        data.radius_squared.push_back(r2);
    }
    data.overlap = atomic_.overlap(options.w_eps,options.s_block_only);
    if (fixed_density) check(*fixed_density,n);
    data.density = fixed_density ? *fixed_density : density_.evaluate(samples.points,samples.density_sites);
    data.basis_values = atomic_.evaluate(samples.points);
    return data;
}
IsaAFitResult IsaAFitProvider::fit(const IsaAFitSamples& samples, const IsaAFitOptions& options) const {
    return isa_a_fit_step(assemble(samples,options),options);
}

IsaAFitResult isa_a_fit_step(const IsaAFitData& d, const IsaAFitOptions& o) {
    const size_t np = d.weights.size(), nf = d.previous.size();
    require(np > 0 && nf > 0 && np <= static_cast<size_t>(std::numeric_limits<int>::max()) &&
                nf <= static_cast<size_t>(std::numeric_limits<int>::max()), "invalid point/function count");
    const int n = static_cast<int>(nf);
    finite_vector(d.weights, np, "weights");
    finite_vector(d.density, np, "density");
    finite_vector(d.shape, np, "shape");
    finite_vector(d.shape_sum, np, "shape_sum");
    finite_vector(d.radius_squared, np, "radius_squared");
    finite_vector(d.previous, nf, "previous");
    finite_vector(d.exponents, nf, "exponents");
    require(d.angular_momenta.size() == nf, "angular_momenta has the wrong size");
    for (size_t k = 0; k < nf; ++k) {
        require(d.angular_momenta[k] >= 0, "angular momenta must be nonnegative");
        require(d.exponents[k] > 0.0, "primitive exponents must be positive");
    }
    for (double r2 : d.radius_squared) require(r2 >= 0.0, "radius_squared must be nonnegative");
    for (double x : {o.w_eps, o.damping, o.positive_lambda, o.positive_max_alpha, o.density_cutoff})
        require(std::isfinite(x) && x >= 0.0, "options must be finite and nonnegative");
    finite_matrix(d.basis_values, static_cast<int>(np), n, "basis_values");
    symmetric_metric(d.overlap, n);

    IsaAFitResult out;
    out.metric = d.overlap->clone();
    out.rhs = std::make_shared<Matrix>("ISA-A RHS", n, 1);
    // The weighted overlap is supplied by the integral provider. Do not weight it
    // a second time here. CamCASP modifies only its s/s block and diffuse s diagonal.
    for (int k = 0; k < n; ++k) {
        if (d.angular_momenta[k] != 0) continue;
        for (int l = 0; l < n; ++l)
            if (d.angular_momenta[l] == 0)
                out.metric->set(k, l, d.overlap->get(k, l) * (1.0 + o.damping));
        if (d.exponents[k] <= o.positive_max_alpha && (!o.positive_auto || d.previous[k] < 0.0))
            out.metric->add(k, k, o.positive_lambda);
    }

    auto phi = d.basis_values->pointer();
    auto rhs = out.rhs->pointer();
    std::vector<double> partition_density(np), tail_weights(np);
    for (size_t p = 0; p < np; ++p) {
        double rho_a = 0.0;
        if (std::abs(d.shape_sum[p]) > o.density_cutoff) {
            rho_a = d.density[p] * (d.shape[p] / d.shape_sum[p]);
            out.population += rho_a * d.weights[p];
        } else {
            ++out.excluded_points;
        }
        partition_density[p] = rho_a;
        tail_weights[p] = o.w_eps > 0.0 ? std::exp(std::min(o.w_eps * d.radius_squared[p], 230.0)) : 1.0;
    }
    // RHS_k = sum_p phi[p][k] f(p), where f depends only on whether k is an s function:
    //   s:      w (rho_a + damping shape) tail   (damping survives the denominator cutoff)
    //   non-s:  w rho_a [tail unless s_block_only]
    // One DGEMM phi^T [f_s f_other]; blocked summation, so last-bit differences only.
    std::vector<double> factors(2 * np);
    for (size_t p = 0; p < np; ++p) {
        const double w = d.weights[p], rho_a = partition_density[p], tail_weight = tail_weights[p];
        factors[2 * p] = w * (rho_a + o.damping * d.shape[p]) * tail_weight;
        factors[2 * p + 1] = o.s_block_only ? w * rho_a : w * rho_a * tail_weight;
    }
    std::vector<double> both(2 * nf, 0.0);
    C_DGEMM('T', 'N', n, 2, static_cast<int>(np), 1.0, phi[0], n, factors.data(), 2, 0.0, both.data(), 2);
    for (size_t k = 0; k < nf; ++k) rhs[k][0] = both[2 * k + (d.angular_momenta[k] == 0 ? 0 : 1)];
    finite_matrix(out.metric, n, n, "modified metric");
    finite_matrix(out.rhs, n, 1, "accumulated RHS");
    require(std::isfinite(out.population), "population overflow");

    // libqt DGESV is Fortran column-major. Explicit packing avoids relying on
    // symmetry to disguise a transposition error and leaves diagnostics untouched.
    std::vector<double> a(nf * nf), b(nf);
    std::vector<int> pivots(nf);
    for (int k = 0; k < n; ++k) {
        b[k] = rhs[k][0];
        for (int l = 0; l < n; ++l) a[k + static_cast<size_t>(l) * n] = out.metric->get(k, l);
    }
    const int info = C_DGESV(n, 1, a.data(), n, pivots.data(), b.data(), n);
    require(info == 0, "LU solve failed (info=" + std::to_string(info) + "); metric may be singular");
    finite_vector(b, nf, "solved coefficients");
    out.coefficients = std::make_shared<Matrix>("ISA-A coefficients", n, 1);
    double residual = 0.0, snorm = 0.0, dnorm = 0.0, tnorm = 0.0;
    for (int k = 0; k < n; ++k) {
        out.coefficients->set(k, 0, b[k]);
        double sd = 0.0, rownorm = 0.0;
        for (int l = 0; l < n; ++l) {
            sd += out.metric->get(k, l) * b[l];
            rownorm += std::abs(out.metric->get(k, l));
        }
        residual = std::max(residual, std::abs(sd - rhs[k][0]));
        snorm = std::max(snorm, rownorm);
        dnorm = std::max(dnorm, std::abs(b[k]));
        tnorm = std::max(tnorm, std::abs(rhs[k][0]));
    }
    const double denominator = snorm * dnorm + tnorm;
    require(std::isfinite(residual) && std::isfinite(denominator), "linear residual overflow");
    out.relative_residual = denominator > 0.0 ? residual / denominator : 0.0;
    return out;
}

double isa_overlap_change(const std::vector<double>& current, const std::vector<double>& previous,
                          const std::shared_ptr<Matrix>& overlap) {
    require(!current.empty() && current.size() <= static_cast<size_t>(std::numeric_limits<int>::max()),
            "invalid coefficient count");
    const int n = static_cast<int>(current.size());
    finite_vector(current, n, "current");
    finite_vector(previous, n, "previous");
    const double metric_scale = symmetric_metric(overlap, n);
    // Scale the metric and coefficients to avoid overflowing the norm product. Scaling cannot
    // change the normalized angle. This is deterministic, not a bitwise BLAS gate.
    double cs = 0.0, ps = 0.0;
    for (int i = 0; i < n; ++i) {
        cs = std::max(cs, std::abs(current[i]));
        ps = std::max(ps, std::abs(previous[i]));
    }
    require(cs > 0.0 && ps > 0.0, "overlap angle is undefined for a zero expansion");
    double cc = 0.0, pp = 0.0, cp = 0.0;
    for (int i = 0; i < n; ++i) {
        double sc = 0.0, sp = 0.0;
        for (int j = 0; j < n; ++j) {
            sc += (overlap->get(i, j) / metric_scale) * (current[j] / cs);
            sp += (overlap->get(i, j) / metric_scale) * (previous[j] / ps);
        }
        cc += (current[i] / cs) * sc;
        pp += (previous[i] / ps) * sp;
        cp += (current[i] / cs) * sp;
    }
    require(std::isfinite(cc) && std::isfinite(pp) && std::isfinite(cp) && cc > 0.0 && pp > 0.0,
            "overlap angle requires finite positive norms");
    const double cosine = std::abs(cp) / std::sqrt(cc) / std::sqrt(pp);
    require(cosine <= 1.0 + 1.e-10, "overlap violates the Cauchy-Schwarz bound");
    return std::abs(1.0 - cosine);
}

}  // namespace isapol
}  // namespace psi
