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
#ifdef USING_LAPACK_MKL
#include <mkl_vml.h>
#endif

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
    for (int l = 0; l <= 4; ++l) { has_l_[l] = false; min_alpha_l_[l] = std::numeric_limits<double>::infinity(); }
    int col = 0;
    for (size_t idx = 0; idx < atomic.shells_.size(); ++idx) {
        const auto& shell = atomic.shells_[idx];
        input_require(atomic.centres_[shell.centre] == centre_, "Fit provider requires co-centred AtomAux");
        input_require(shell.exponents.size() == 1, "Fit provider requires primitive (uncontracted) AtomAux shells");
        const int n = IsaExplicitBasis::shell_size(shell.l,atomic.representation_);
        angular_.insert(angular_.end(),n,shell.l);
        exponents_.insert(exponents_.end(),n,shell.exponents[0]);
        shell_groups_.push_back(ShellGroup{col, shell.l, n, idx, shell.exponents[0]});
        has_l_[shell.l] = true;
        if (shell.exponents[0] < min_alpha_l_[shell.l]) min_alpha_l_[shell.l] = shell.exponents[0];
        if (std::abs(shell.coefficients[0]) > max_abs_coeff_) max_abs_coeff_ = std::abs(shell.coefficients[0]);
        col += n;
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
namespace {
IsaAFitResult finish_isa_fit_solve(const std::vector<double>& rhs_vec, double population, int excluded,
                                   const std::vector<double>& previous,
                                   const std::vector<int>& angular_momenta,
                                   const std::vector<double>& exponents,
                                   const std::shared_ptr<Matrix>& overlap,
                                   const IsaAFitOptions& o) {
    const size_t nf = previous.size();
    const int n = static_cast<int>(nf);
    IsaAFitResult out;
    out.population = population;
    out.excluded_points = excluded;
    out.metric = overlap->clone();
    out.rhs = std::make_shared<Matrix>("ISA-A RHS", n, 1);
    for (int k = 0; k < n; ++k) {
        if (angular_momenta[k] != 0) continue;
        for (int l = 0; l < n; ++l)
            if (angular_momenta[l] == 0)
                out.metric->set(k, l, overlap->get(k, l) * (1.0 + o.damping));
        if (exponents[k] <= o.positive_max_alpha && (!o.positive_auto || previous[k] < 0.0))
            out.metric->add(k, k, o.positive_lambda);
    }
    auto rhs = out.rhs->pointer();
    for (int k = 0; k < n; ++k) rhs[k][0] = rhs_vec[k];
    finite_matrix(out.metric, n, n, "modified metric");
    finite_matrix(out.rhs, n, 1, "accumulated RHS");
    require(std::isfinite(out.population), "population overflow");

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
}  // namespace

void IsaAFitProvider::accumulate_rhs_block(int m, const double* dx, const double* dy, const double* dz,
                                           const double* r2, const double* weights, const double* density,
                                           const double* shape, const double* shape_sum,
                                           const IsaAFitOptions& o, double* rhs_block,
                                           double& pop_block, int& excl_block) const {
    constexpr int kBlock = 256;
    const int nf = atomic_.nfunction();
    std::fill_n(rhs_block, nf, 0.0);
    double fs[kBlock], fo[kBlock], tail_w[kBlock];
    double pop = 0.0;
    int excl = 0;
    if (o.w_eps > 0.0) {
        double arg[kBlock];
        for (int p = 0; p < m; ++p) arg[p] = std::min(o.w_eps * r2[p], 230.0);
#ifdef USING_LAPACK_MKL
        vmdExp(m, arg, tail_w, VML_HA | VML_FTZDAZ_OFF);
#else
        for (int p = 0; p < m; ++p) tail_w[p] = std::exp(arg[p]);
#endif
    } else {
        for (int p = 0; p < m; ++p) tail_w[p] = 1.0;
    }
    double max_r2 = 0.0;
    bool any_s = false, any_o = false;
    for (int p = 0; p < m; ++p) {
        if (r2[p] > max_r2) max_r2 = r2[p];
        double rho_a = 0.0;
        if (std::abs(shape_sum[p]) > o.density_cutoff) {
            rho_a = density[p] * (shape[p] / shape_sum[p]);
            pop += rho_a * weights[p];
        } else {
            ++excl;
        }
        const double w = weights[p], tw = tail_w[p];
        const double v_s = w * (rho_a + o.damping * shape[p]) * tw;
        const double v_o = o.s_block_only ? w * rho_a : w * rho_a * tw;
        fs[p] = v_s;
        fo[p] = v_o;
        if (v_s != 0.0) any_s = true;
        if (v_o != 0.0) any_o = true;
    }
    pop_block = pop;
    excl_block = excl;
    const bool check_overflow = !(max_r2 < 1.0e70) || max_abs_coeff_ > 1.0e100;
    if (!any_s && !any_o && !check_overflow) return;

    // Precompute angular values per l only for active l with any surviving points.
    double ang[5][15][kBlock];
    bool ang_ready[5] = {};
    if (any_o || check_overflow) {
        for (int l = 1; l <= 4; ++l) {
            if (!has_l_[l]) continue;
            bool need = check_overflow;
            if (!need) {
                const double ma = min_alpha_l_[l];
                for (int p = 0; p < m; ++p) {
                    if (fo[p] != 0.0 && ma * r2[p] <= 750.0) { need = true; break; }
                }
            }
            if (!need) continue;
            const int nf_l = IsaExplicitBasis::shell_size(l, atomic_.representation_);
            double tmp[15];
            for (int p = 0; p < m; ++p) {
                IsaExplicitBasis::angular_values(l, atomic_.representation_, dx[p], dy[p], dz[p], tmp);
                for (int k = 0; k < nf_l; ++k) ang[l][k][p] = tmp[k];
            }
            ang_ready[l] = true;
        }
    }

    double exp_buf[kBlock];
    for (const auto& sg : shell_groups_) {
        const auto& sh = atomic_.shells_[sg.shell_idx];
        const double alpha = sh.exponents[0];
        const double coeff = sh.coefficients[0];
        if (sg.l == 0) {
            if (!any_s && !check_overflow) continue;
            // Pack active indices where alpha*r2 <= 750.0 and fs != 0 (unless checking overflow).
            if (!check_overflow) {
                int idx[kBlock];
                double arg[kBlock], val[kBlock];
                int na = 0;
                for (int p = 0; p < m; ++p) {
                    const double fp = fs[p];
                    const double e = alpha * r2[p];
                    if (fp != 0.0 && e <= 750.0) {
                        idx[na] = p;
                        arg[na] = -e;
                        ++na;
                    }
                }
                if (na == 0) continue;
#ifdef USING_LAPACK_MKL
                vmdExp(na, arg, val, VML_HA | VML_FTZDAZ_OFF);
#else
                for (int t = 0; t < na; ++t) val[t] = std::exp(arg[t]);
#endif
                double acc = 0.0;
                for (int t = 0; t < na; ++t) acc += (coeff * val[t]) * fs[idx[t]];
                rhs_block[sg.col] = acc;
            } else {
                IsaExplicitBasis::eval_gaussian_exp(m, alpha, r2, exp_buf);
                double acc = 0.0;
                for (int p = 0; p < m; ++p) {
                    const double v = coeff * exp_buf[p];
                    input_require(std::isfinite(v), "Nonfinite basis sample");
                    acc += v * fs[p];
                }
                rhs_block[sg.col] = acc;
            }
        } else {
            if (!ang_ready[sg.l]) continue;
            if (!check_overflow) {
                int idx[kBlock];
                double arg[kBlock], val[kBlock];
                int na = 0;
                for (int p = 0; p < m; ++p) {
                    const double fp = fo[p];
                    const double e = alpha * r2[p];
                    if (fp != 0.0 && e <= 750.0) {
                        idx[na] = p;
                        arg[na] = -e;
                        ++na;
                    }
                }
                if (na == 0) continue;
#ifdef USING_LAPACK_MKL
                vmdExp(na, arg, val, VML_HA | VML_FTZDAZ_OFF);
#else
                for (int t = 0; t < na; ++t) val[t] = std::exp(arg[t]);
#endif
                double rad_a[kBlock], fo_a[kBlock];
                for (int t = 0; t < na; ++t) {
                    rad_a[t] = coeff * val[t];
                    fo_a[t] = fo[idx[t]];
                }
                for (int k = 0; k < sg.nf; ++k) {
                    const double* ak = ang[sg.l][k];
                    double acc = 0.0;
                    for (int t = 0; t < na; ++t) acc += (rad_a[t] * ak[idx[t]]) * fo_a[t];
                    rhs_block[sg.col + k] = acc;
                }
            } else {
                IsaExplicitBasis::eval_gaussian_exp(m, alpha, r2, exp_buf);
                for (int k = 0; k < sg.nf; ++k) {
                    const double* ak = ang[sg.l][k];
                    double acc = 0.0;
                    for (int p = 0; p < m; ++p) {
                        const double v = (coeff * exp_buf[p]) * ak[p];
                        input_require(std::isfinite(v), "Nonfinite basis sample");
                        acc += v * fo[p];
                    }
                    rhs_block[sg.col + k] = acc;
                }
            }
        }
    }
}

IsaAFitResult IsaAFitProvider::solve_from_rhs(const std::vector<double>& rhs, double population, int excluded,
                                              const std::vector<double>& previous,
                                              const std::shared_ptr<Matrix>& overlap,
                                              const IsaAFitOptions& options) const {
    const int n = atomic_.nfunction();
    finite_vector(previous, n, "previous");
    symmetric_metric(overlap, n);
    return finish_isa_fit_solve(rhs, population, excluded, previous, angular_, exponents_, overlap, options);
}

IsaAFitResult IsaAFitProvider::fit_fused(const std::vector<std::array<double, 3>>& points,
                                         const std::vector<double>& weights,
                                         const std::vector<double>& density,
                                         const std::vector<double>& shape,
                                         const std::vector<double>& shape_sum,
                                         const std::vector<double>& previous,
                                         const std::shared_ptr<Matrix>& cached_overlap,
                                         const IsaAFitOptions& options,
                                         bool skip_static_checks) const {
    const size_t np = points.size();
    const size_t nf = static_cast<size_t>(atomic_.nfunction());
    input_require(np > 0 && np <= static_cast<size_t>(std::numeric_limits<int>::max()),
                  "Fit samples require a nonempty bounded point set");
    auto check = [](const std::vector<double>& v, size_t size) {
        input_require(v.size() == size, "Fit sample/vector dimension mismatch");
        input_require(all_finite(v.data(), size), "Fit sample/vector values must be finite");
    };
    if (!skip_static_checks) {
        check(weights, np);
        check(density, np);
    } else {
        input_require(weights.size() == np && density.size() == np, "Fit sample/vector dimension mismatch");
    }
    check(shape, np);
    check(shape_sum, np);
    check(previous, nf);
    for (double v : {options.w_eps, options.damping, options.positive_lambda,
                     options.positive_max_alpha, options.density_cutoff})
        input_require(std::isfinite(v) && v >= 0.0, "Fit options must be finite and nonnegative");
    auto overlap = cached_overlap ? cached_overlap : atomic_.overlap(options.w_eps, options.s_block_only);

    constexpr size_t kBlock = 256;
    constexpr size_t kChunkBlocks = 256;
    const size_t nblocks = (np + kBlock - 1) / kBlock;
    std::vector<double> rhs_total(nf, 0.0);
    double pop_total = 0.0;
    int excl_total = 0;
    std::vector<double> chunk_rhs(std::min(nblocks, kChunkBlocks) * nf);
    std::vector<double> chunk_pop(std::min(nblocks, kChunkBlocks));
    std::vector<int> chunk_excl(std::min(nblocks, kChunkBlocks));

    for (size_t b0 = 0; b0 < nblocks; b0 += kChunkBlocks) {
        const size_t nb = std::min(kChunkBlocks, nblocks - b0);
        detail::parallel_work(nb, 2, [&](size_t lb) {
            const size_t blk = b0 + lb;
            const size_t begin = blk * kBlock;
            const int m = static_cast<int>(std::min(kBlock, np - begin));
            double dx[kBlock], dy[kBlock], dz[kBlock], r2[kBlock];
            for (int p = 0; p < m; ++p) {
                const auto& pt = points[begin + p];
                if (!skip_static_checks) {
                    input_require(std::isfinite(pt[0]) && std::isfinite(pt[1]) && std::isfinite(pt[2]),
                                  "Fit points must be finite");
                }
                const double x = pt[0] - centre_[0], y = pt[1] - centre_[1], z = pt[2] - centre_[2];
                const double rr = x * x + y * y + z * z;
                input_require(std::isfinite(rr), "Nonfinite fit squared distance");
                dx[p] = x; dy[p] = y; dz[p] = z; r2[p] = rr;
            }
            accumulate_rhs_block(m, dx, dy, dz, r2, weights.data() + begin, density.data() + begin,
                                 shape.data() + begin, shape_sum.data() + begin, options,
                                 chunk_rhs.data() + lb * nf, chunk_pop[lb], chunk_excl[lb]);
        });
        for (size_t lb = 0; lb < nb; ++lb) {
            pop_total += chunk_pop[lb];
            excl_total += chunk_excl[lb];
            const double* br = chunk_rhs.data() + lb * nf;
            for (size_t k = 0; k < nf; ++k) rhs_total[k] += br[k];
        }
    }
    return solve_from_rhs(rhs_total, pop_total, excl_total, previous, overlap, options);
}

IsaAFitResult IsaAFitProvider::fit(const IsaAFitSamples& samples, const IsaAFitOptions& options) const {
    const size_t n = samples.points.size();
    input_require(n > 0 && n <= static_cast<size_t>(std::numeric_limits<int>::max()),
                  "Fit samples require a nonempty bounded point set");
    for (const auto& pt : samples.points)
        for (int axis = 0; axis < 3; ++axis) input_require(std::isfinite(pt[axis]), "Fit points must be finite");
    auto density = density_.evaluate(samples.points, samples.density_sites);
    return fit_fused(samples.points, samples.weights, density, samples.shape, samples.shape_sum,
                     samples.previous, nullptr, options, false);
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

    auto phi = d.basis_values->pointer();
    // Deterministic 256-point block reduction matching IsaAFitProvider::accumulate_rhs_block
    // bit for bit across all thread counts and cache policies.
    constexpr size_t kBlock = 256;
    const size_t nblocks = (np + kBlock - 1) / kBlock;
    std::vector<double> block_rhs(nblocks * nf, 0.0);
    std::vector<double> block_pop(nblocks, 0.0);
    std::vector<int> block_excl(nblocks, 0);
    detail::parallel_work(nblocks, 2, [&](size_t blk) {
        const size_t begin = blk * kBlock;
        const int m = static_cast<int>(std::min(kBlock, np - begin));
        double fs[kBlock], fo[kBlock], tw[kBlock];
        if (o.w_eps > 0.0) {
            double arg[kBlock];
            for (int p = 0; p < m; ++p) arg[p] = std::min(o.w_eps * d.radius_squared[begin + p], 230.0);
#ifdef USING_LAPACK_MKL
            vmdExp(m, arg, tw, VML_HA | VML_FTZDAZ_OFF);
#else
            for (int p = 0; p < m; ++p) tw[p] = std::exp(arg[p]);
#endif
        } else {
            for (int p = 0; p < m; ++p) tw[p] = 1.0;
        }
        double pop = 0.0;
        int excl = 0;
        for (int p = 0; p < m; ++p) {
            const size_t idx = begin + p;
            double rho_a = 0.0;
            if (std::abs(d.shape_sum[idx]) > o.density_cutoff) {
                rho_a = d.density[idx] * (d.shape[idx] / d.shape_sum[idx]);
                pop += rho_a * d.weights[idx];
            } else {
                ++excl;
            }
            const double w = d.weights[idx];
            fs[p] = w * (rho_a + o.damping * d.shape[idx]) * tw[p];
            fo[p] = o.s_block_only ? w * rho_a : w * rho_a * tw[p];
        }
        block_pop[blk] = pop;
        block_excl[blk] = excl;
        double* br = block_rhs.data() + blk * nf;
        for (int p = 0; p < m; ++p) {
            const double* row = phi[begin + p];
            const double v_s = fs[p], v_o = fo[p];
            for (size_t k = 0; k < nf; ++k) {
                const double f = d.angular_momenta[k] == 0 ? v_s : v_o;
                if (f != 0.0 && row[k] != 0.0) br[k] += row[k] * f;
            }
        }
    });
    std::vector<double> rhs_total(nf, 0.0);
    double pop_total = 0.0;
    int excl_total = 0;
    for (size_t blk = 0; blk < nblocks; ++blk) {
        pop_total += block_pop[blk];
        excl_total += block_excl[blk];
        const double* br = block_rhs.data() + blk * nf;
        for (size_t k = 0; k < nf; ++k) rhs_total[k] += br[k];
    }
    return finish_isa_fit_solve(rhs_total, pop_total, excl_total, d.previous, d.angular_momenta,
                                d.exponents, d.overlap, o);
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
