/* Psi4: Copyright (c) 2007-2026 The Psi4 Developers.
 * SPDX-License-Identifier: LGPL-3.0-only
 * CamCASP-compatible conventions; independent solid-harmonic recurrence.
 */
#include "explicit_basis.h"
#include "parallel_work.h"
#include "psi4/libmints/matrix.h"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <complex>
#include <limits>
#include <numeric>
#include <stdexcept>
#ifdef USING_LAPACK_MKL
#include <mkl_vml.h>
#endif
namespace psi { namespace isapol {
namespace {
void basis_require(bool ok, const char* message) {
    if (!ok) throw std::invalid_argument(message);
}
int count(int l, IsaBasisRepresentation r) {
    return r == IsaBasisRepresentation::Cartesian ? (l + 1) * (l + 2) / 2 : 2 * l + 1;
}
double df(int n) { double v = 1; for (; n > 0; n -= 2) v *= n; return v; }
double factorial(int n) { double v = 1; for (; n > 1; --n) v *= n; return v; }
const std::vector<std::array<int, 3>>& basis_cartesian_powers(int l) {
    // GAMINT component order, not Psi4 Cartesian order.
    static const std::vector<std::array<int, 3>> powers[] = {
        {{0,0,0}}, {{1,0,0},{0,1,0},{0,0,1}},
        {{2,0,0},{0,2,0},{0,0,2},{1,1,0},{1,0,1},{0,1,1}},
        {{3,0,0},{0,3,0},{0,0,3},{2,1,0},{2,0,1},{1,2,0},{0,2,1},{1,0,2},{0,1,2},{1,1,1}},
        {{4,0,0},{0,4,0},{0,0,4},{3,1,0},{3,0,1},{1,3,0},{0,3,1},{1,0,3},{0,1,3},
         {2,2,0},{2,0,2},{0,2,2},{2,1,1},{1,2,1},{1,1,2}}};
    return powers[l];
}
double basis_cartesian_factor(int l, const std::array<int, 3>& p) {
    return std::sqrt(df(2*l-1)/(df(2*p[0]-1)*df(2*p[1]-1)*df(2*p[2]-1)));
}
const std::array<std::array<double, 15>, 5>& cart_factors() {
    static const auto tbl = []() {
        std::array<std::array<double, 15>, 5> t{};
        for (int l = 0; l <= 4; ++l) {
            const auto& pw = basis_cartesian_powers(l);
            for (size_t i = 0; i < pw.size(); ++i) t[l][i] = basis_cartesian_factor(l, pw[i]);
        }
        return t;
    }();
    return tbl;
}
}  // namespace
void IsaExplicitBasis::angular_values(int l, IsaBasisRepresentation rep, double x, double y, double z, double* out) {
    if (l == 0) {
        out[0] = 1.0;
        return;
    }
    if (rep == IsaBasisRepresentation::Cartesian) {
        const double xp[5] = {1.0, x, x*x, x*x*x, x*x*x*x};
        const double yp[5] = {1.0, y, y*y, y*y*y, y*y*y*y};
        const double zp[5] = {1.0, z, z*z, z*z*z, z*z*z*z};
        const auto& pw = basis_cartesian_powers(l);
        const auto& cf = cart_factors()[l];
        for (size_t i = 0; i < pw.size(); ++i)
            out[i] = cf[i] * xp[pw[i][0]] * yp[pw[i][1]] * zp[pw[i][2]];
        return;
    }
    if (l == 1) {
        out[0] = x; out[1] = y; out[2] = z;
        return;
    }
    const double x2 = x*x, y2 = y*y, z2 = z*z;
    const double r2 = x2 + y2 + z2;
    const double xy = x*y;
    if (l == 2) {
        static const double s3 = std::sqrt(3.0);
        out[0] = s3 * xy;
        out[1] = s3 * y * z;
        out[2] = 0.5 * (3.0 * z2 - r2);
        out[3] = s3 * x * z;
        out[4] = 0.5 * s3 * (x2 - y2);
        return;
    }
    if (l == 3) {
        static const double s5_8 = std::sqrt(5.0 / 8.0);
        static const double s15 = std::sqrt(15.0);
        static const double s3_8 = std::sqrt(3.0 / 8.0);
        const double f = 5.0 * z2 - r2;
        out[0] = s5_8 * y * (3.0 * x2 - y2);
        out[1] = s15 * xy * z;
        out[2] = s3_8 * y * f;
        out[3] = 0.5 * z * (5.0 * z2 - 3.0 * r2);
        out[4] = s3_8 * x * f;
        out[5] = 0.5 * s15 * z * (x2 - y2);
        out[6] = s5_8 * x * (x2 - 3.0 * y2);
        return;
    }
    // l == 4
    static const double s35 = std::sqrt(35.0);
    static const double s35_8 = std::sqrt(35.0 / 8.0);
    static const double s5 = std::sqrt(5.0);
    static const double s5_8 = std::sqrt(5.0 / 8.0);
    const double f1 = 7.0 * z2 - r2;
    const double f2 = 7.0 * z2 - 3.0 * r2;
    out[0] = 0.5 * s35 * xy * (x2 - y2);
    out[1] = s35_8 * y * z * (3.0 * x2 - y2);
    out[2] = 0.5 * s5 * xy * f1;
    out[3] = s5_8 * y * z * f2;
    out[4] = 0.125 * (35.0 * z2 * z2 - 30.0 * z2 * r2 + 3.0 * r2 * r2);
    out[5] = s5_8 * x * z * f2;
    out[6] = 0.25 * s5 * (x2 - y2) * f1;
    out[7] = s35_8 * x * z * (x2 - 3.0 * y2);
    out[8] = 0.125 * s35 * (x2 * x2 - 6.0 * x2 * y2 + y2 * y2);
}
void IsaExplicitBasis::eval_gaussian_exp(int n, double alpha, const double* r2, double* out) {
#ifdef USING_LAPACK_MKL
    // Pack only points where alpha*r2 <= 750.0 (exp(-750) is IEEE exact 0.0).
    constexpr int kStack = 256;
    if (n <= kStack) {
        double arg[kStack], val[kStack];
        int idx[kStack];
        int na = 0;
        for (int i = 0; i < n; ++i) {
            const double e = alpha * r2[i];
            if (e <= 750.0) {
                idx[na] = i;
                arg[na] = -e;
                ++na;
            } else {
                out[i] = 0.0;
            }
        }
        if (na > 0) {
            vmdExp(na, arg, val, VML_HA | VML_FTZDAZ_OFF | VML_ERRMODE_IGNORE);
            for (int t = 0; t < na; ++t) out[idx[t]] = val[t];
        }
        return;
    }
#endif
    for (int i = 0; i < n; ++i) {
        const double e = alpha * r2[i];
        out[i] = e > 750.0 ? 0.0 : std::exp(-e);
    }
}
namespace {
}
std::shared_ptr<Matrix> IsaExplicitBasis::screening_s_overlap(std::size_t max_bytes) const {
    const auto n = shells_.size();
    basis_require(max_bytes > 0 &&
                  n > 0 && n <= max_bytes/sizeof(double)/n,
                  "Shell screening matrix byte resource limit");
    auto result = std::make_shared<Matrix>("Signed shell normalized-s surrogate",
                                          static_cast<int>(n), static_cast<int>(n));
    for (std::size_t i=0; i<n; ++i) {
        const auto& a = shells_[i];
        for (std::size_t j=i; j<n; ++j) {
            const auto& b = shells_[j];
            double r2 = 0.;
            for (int xyz=0; xyz<3; ++xyz) {
                const double d = centres_[a.centre][xyz]-centres_[b.centre][xyz];
                r2 += d*d;
            }
            basis_require(std::isfinite(r2), "Nonfinite shell screening distance");
            double value = 0.;
            for (std::size_t p=0; p<a.exponents.size(); ++p)
                for (std::size_t q=0; q<b.exponents.size(); ++q) {
                    const double alpha = a.exponents[p], beta = b.exponents[q];
                    const double sum = alpha+beta;
                    basis_require(std::isfinite(sum), "Nonfinite shell screening exponent sum");
                    const double overlap = std::pow(4.*(alpha/sum)*(beta/sum), .75) *
                                           std::exp(-(alpha/sum)*beta*r2);
                    value += a.coefficients[p]*b.coefficients[q]*overlap;
                    basis_require(std::isfinite(value), "Nonfinite shell screening contraction");
                }
            result->set(i,j,value);
            result->set(j,i,value);
        }
    }
    return result;
}
std::vector<double> isa_regular_multipoles(int rank, const std::array<double,3>& r) {
    basis_require(rank >= 0 && rank <= 4, "Multipole rank must be between 0 and 4");
    for (double v : r) basis_require(std::isfinite(v), "Multipole displacement must be finite");
    std::vector<double> result;
    double a[15];
    for (int l = 0; l <= rank; ++l) {
        IsaExplicitBasis::angular_values(l, IsaBasisRepresentation::Spherical, r[0], r[1], r[2], a);
        if (l == 1) {
            result.insert(result.end(), {a[2], a[0], a[1]});
        } else {
            result.push_back(a[l]);
            for (int m = 1; m <= l; ++m) {
                result.push_back(a[l+m]);
                result.push_back(a[l-m]);
            }
        }
    }
    for (double v : result) basis_require(std::isfinite(v), "Nonfinite regular multipole");
    return result;
}
const std::vector<std::array<int,3>>& IsaExplicitBasis::cartesian_powers(int l) {
    return basis_cartesian_powers(l);
}
int IsaExplicitBasis::shell_size(int l, IsaBasisRepresentation representation) {
    return count(l,representation);
}
IsaExplicitBasis::IsaExplicitBasis(IsaBasisRole role, IsaBasisRepresentation representation,
        const std::vector<std::array<double,3>>& centres, const std::vector<IsaGaussianShell>& shells)
    : role_(role), representation_(representation), centres_(centres), shells_(shells) {
    static std::atomic<std::uint64_t> next_id{1};
    id_ = next_id.fetch_add(1, std::memory_order_relaxed);
    basis_require(role == IsaBasisRole::MolecularAux || role == IsaBasisRole::AtomAux || role == IsaBasisRole::Shape || role == IsaBasisRole::Orbital,
            "Invalid ISA basis role");
    basis_require(representation == IsaBasisRepresentation::Cartesian || representation == IsaBasisRepresentation::Spherical,
            "Invalid ISA basis representation");
    basis_require(role != IsaBasisRole::Orbital || representation == IsaBasisRepresentation::Spherical,
                  "Orbital basis currently requires DALTON spherical representation");
    basis_require(!centres.empty() && centres.size() <= std::numeric_limits<int>::max(), "Basis requires centres");
    basis_require(!shells.empty(), "Basis requires shells");
    for (auto c : centres) for (double v : c) basis_require(std::isfinite(v), "Basis centres must be finite");
    for (const auto& s : shells) {
        basis_require(s.centre >= 0 && s.centre < ncentre(), "Shell centre out of range");
        basis_require(s.l >= 0 && s.l <= 4, "Only S through G shells supported");
        basis_require(role != IsaBasisRole::Shape || s.l == 0, "Shape basis requires s shells");
        basis_require(!s.exponents.empty() && s.exponents.size() == s.coefficients.size(), "Invalid shell primitive dimensions");
        for (double a : s.exponents) basis_require(std::isfinite(a) && a > 0, "Exponents must be finite and positive");
        for (double c : s.coefficients) basis_require(std::isfinite(c), "Effective coefficients must be finite");
        basis_require(nfunction_ <= std::numeric_limits<int>::max()-count(s.l,representation), "Too many functions");
        nfunction_ += count(s.l,representation);
    }
}
std::shared_ptr<Matrix> IsaExplicitBasis::evaluate(const std::vector<std::array<double,3>>& points) const {
    std::vector<int> sites(ncentre());
    std::iota(sites.begin(),sites.end(),0);
    return evaluate_screened(points,sites);
}
std::shared_ptr<Matrix> IsaExplicitBasis::evaluate_screened(const std::vector<std::array<double,3>>& points,
                                                          const std::vector<int>& sites) const {
    basis_require(points.size() <= std::numeric_limits<int>::max(), "Too many points");
    std::vector<bool> active(ncentre(),false);
    for (int site : sites) {
        basis_require(site >= 0 && site < ncentre(), "Neighbour site out of range (zero-based, no padding)");
        basis_require(!active[site], "Duplicate neighbour site");
        active[site] = true;
    }
    for (auto p : points) for (double v : p) basis_require(std::isfinite(v), "Points must be finite");
    basis_require(points.size() <= std::numeric_limits<size_t>::max()/sizeof(double)/static_cast<size_t>(nfunction_),
                  "Explicit basis sample byte size overflow");
    auto result = std::make_shared<Matrix>("Explicit ISA basis samples", static_cast<int>(points.size()),nfunction_);
    std::vector<int> starts;
    int column = 0;
    for (const auto& s : shells_) {
        starts.push_back(column);
        column += count(s.l,representation_);
    }
    auto output = result->pointer();
    // Group active shells by centre so dx/dy/dz/r2 and angular harmonics are computed
    // once per (centre, block) and exponentials batch through eval_gaussian_exp.
    struct CentreGroup {
        int centre;
        std::vector<size_t> shells;
        bool has_l[5] = {};
    };
    std::vector<CentreGroup> groups;
    for (size_t sh = 0; sh < shells_.size(); ++sh) {
        const auto& s = shells_[sh];
        if (!active[s.centre]) continue;
        if (groups.empty() || groups.back().centre != s.centre) {
            groups.push_back(CentreGroup{s.centre, {}, {}});
        }
        groups.back().shells.push_back(sh);
        groups.back().has_l[s.l] = true;
    }
    constexpr size_t kBlock = 256;
    const size_t np = points.size();
    const size_t nblocks = (np + kBlock - 1) / kBlock;
    detail::parallel_work(nblocks, 2, [&](size_t blk) {
        const size_t begin = blk * kBlock;
        const int m = static_cast<int>(std::min(kBlock, np - begin));
        double dx[kBlock], dy[kBlock], dz[kBlock], r2[kBlock];
        double exp_buf[kBlock], rad[kBlock];
        double ang[5][15][kBlock];
        for (const auto& g : groups) {
            const auto& cen = centres_[g.centre];
            double max_r2 = 0.0;
            for (int p = 0; p < m; ++p) {
                const auto& pt = points[begin + p];
                const double x = pt[0] - cen[0], y = pt[1] - cen[1], z = pt[2] - cen[2];
                const double rr = x * x + y * y + z * z;
                basis_require(std::isfinite(rr), "Nonfinite squared distance");
                dx[p] = x; dy[p] = y; dz[p] = z; r2[p] = rr;
                if (rr > max_r2) max_r2 = rr;
            }
            for (int l = 1; l <= 4; ++l) {
                if (!g.has_l[l]) continue;
                const int nf_l = count(l, representation_);
                double tmp[15];
                for (int p = 0; p < m; ++p) {
                    angular_values(l, representation_, dx[p], dy[p], dz[p], tmp);
                    for (int k = 0; k < nf_l; ++k) ang[l][k][p] = tmp[k];
                }
            }
            const bool check_overflow = !(max_r2 < 1.0e70);
            for (size_t sh : g.shells) {
                const auto& s = shells_[sh];
                const int nf_l = count(s.l, representation_);
                const int col = starts[sh];
                const size_t nprim = s.exponents.size();
                if (nprim == 1) {
                    eval_gaussian_exp(m, s.exponents[0], r2, exp_buf);
                    const double c0 = s.coefficients[0];
                    for (int p = 0; p < m; ++p) rad[p] = c0 * exp_buf[p];
                } else {
                    std::fill_n(rad, m, 0.0);
                    for (size_t pr = 0; pr < nprim; ++pr) {
                        eval_gaussian_exp(m, s.exponents[pr], r2, exp_buf);
                        const double cp = s.coefficients[pr];
                        for (int p = 0; p < m; ++p) rad[p] += cp * exp_buf[p];
                    }
                }
                if (s.l == 0) {
                    for (int p = 0; p < m; ++p) {
                        const double v = rad[p];
                        if (check_overflow || !(std::abs(v) <= std::numeric_limits<double>::max()))
                            basis_require(std::isfinite(v), "Nonfinite basis sample");
                        output[begin + p][col] = v;
                    }
                } else {
                    for (int p = 0; p < m; ++p) {
                        const double rp = rad[p];
                        double* row = output[begin + p] + col;
                        for (int k = 0; k < nf_l; ++k) {
                            const double v = rp * ang[s.l][k][p];
                            if (check_overflow || !(std::abs(v) <= std::numeric_limits<double>::max()))
                                basis_require(std::isfinite(v), "Nonfinite basis sample");
                            row[k] = v;
                        }
                    }
                }
            }
        }
    });
    return result;
}
std::shared_ptr<Matrix> IsaExplicitBasis::overlap(double w_eps, bool s_block_only) const {
    basis_require(role_ == IsaBasisRole::AtomAux || role_ == IsaBasisRole::Shape,
                  "Atomic overlap requires AtomAux or Shape, not molecular AUX or Orbital");
    basis_require(std::isfinite(w_eps) && w_eps >= 0, "W-Eps must be finite and nonnegative");
    const auto& centre = centres_[shells_[0].centre];
    for (const auto& shell : shells_)
        basis_require(centres_[shell.centre] == centre, "Atomic overlap requires co-centred shells");
    auto metric = std::make_shared<Matrix>("Analytic ISA atomic overlap",nfunction_,nfunction_);
    const double pi = std::acos(-1.0);
    int row = 0;
    for (size_t a = 0; a < shells_.size(); ++a) {
        const auto& sa = shells_[a];
        const int na = count(sa.l,representation_);
        int col = 0;
        for (size_t b = 0; b <= a; ++b) {
            const auto& sb = shells_[b];
            const int nb = count(sb.l,representation_);
            const double shift = (!s_block_only || (sa.l == 0 && sb.l == 0)) ? w_eps : 0.0;
            // Validate even angularly orthogonal or zero-coefficient pairs. No
            // conditional angular cancellation is accepted for a divergent radial integral.
            long double radial = 0.0L;
            const double power = 0.5*(sa.l+sb.l)+1.5;
            for (size_t p = 0; p < sa.exponents.size(); ++p)
                for (size_t q = 0; q < sb.exponents.size(); ++q) {
                    const double beta = sa.exponents[p]+sb.exponents[q]-shift;
                    basis_require(std::isfinite(beta) && beta > 0, "Nonintegrable or nonfinite weighted primitive overlap");
                    radial += static_cast<long double>(sa.coefficients[p])*sb.coefficients[q] /
                              std::pow(static_cast<long double>(beta),power);
                }
            basis_require(std::isfinite(radial), "Nonfinite contracted overlap");
            for (int i = 0; i < na; ++i) for (int j = 0; j < nb; ++j) {
                if (a == b && j > i) continue;
                double angular_factor = 0.0;
                if (representation_ == IsaBasisRepresentation::Spherical) {
                    // Real Racah-normalized harmonics are angularly orthogonal.
                    // Gaussian radial integral gives (2l-1)!! pi^(3/2) / 2^l.
                    if (sa.l == sb.l && i == j)
                        angular_factor = df(2*sa.l-1)*std::pow(pi,1.5)/std::pow(2.0,sa.l);
                } else {
                    const auto& pa = basis_cartesian_powers(sa.l)[i];
                    const auto& pb = basis_cartesian_powers(sb.l)[j];
                    angular_factor = basis_cartesian_factor(sa.l,pa)*basis_cartesian_factor(sb.l,pb);
                    for (int axis = 0; axis < 3; ++axis) {
                        const int n = pa[axis]+pb[axis];
                        // Integral x^(2k) exp(-beta*x*x) dx = Gamma(k+1/2)/beta^(k+1/2).
                        if (n % 2) { angular_factor = 0.0; break; }
                        angular_factor *= std::tgamma(0.5*(n+1));
                    }
                }
                const double value = static_cast<double>(radial*angular_factor);
                basis_require(std::isfinite(value), "Nonfinite atomic overlap");
                metric->set(row+i,col+j,value);
                metric->set(col+j,row+i,value);
            }
            col += nb;
        }
        row += na;
    }
    return metric;
}
} }
