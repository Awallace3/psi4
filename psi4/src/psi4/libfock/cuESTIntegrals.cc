// SPDX-License-Identifier: LGPL-3.0-only
#include "cuESTIntegrals.h"

#ifdef USING_cuEST
#include "psi4/libmints/basisset.h"
#include "psi4/libmints/molecule.h"
#include "psi4/psi4-dec.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <iterator>
#include <map>

namespace psi::cuest_split {
namespace {
constexpr int monomials(int l) { return (l + 1) * (l + 2) / 2; }
/// Position of x^i y^j z^k among the monomials of its degree, which psi4 also uses for Cartesian functions
constexpr int monomial(int j, int k) { return (j + k) * (j + k + 1) / 2 + k; }
constexpr int hermites(int l) { return (l + 1) * (l + 2) * (l + 3) / 6; }
constexpr int hermite(int t, int u, int v) { return hermites(t + u + v - 1) + monomial(u, v); }

/// Expansion of x_a^i x_b^j exp(-a x_a^2 - b x_b^2) in Hermite Gaussians along one direction: [i][j][t]
using Expansion = std::array<std::array<std::array<double, MAX_PAIR_AM + 3>, MAX_PAIR_AM + 1>, MAX_PAIR_AM + 2>;
void expand(Expansion& e, int la, int lb, double p, double pa, double pb, double overlap) {
    e[0][0].fill(0.0);
    e[0][0][0] = overlap;
    const auto raise = [p](const auto& from, auto& to, int degree, double shift) {
        to.fill(0.0);
        for (int t = 0; t <= degree + 1; ++t) {
            to[t] = shift * from[t] + (t + 1 < int(from.size()) ? (t + 1) * from[t + 1] : 0.0);
            if (t) to[t] += from[t - 1] / (2.0 * p);
        }
    };
    for (int i = 0; i <= la; ++i) {
        if (i) raise(e[i - 1][0], e[i][0], i - 1, pa);
        for (int j = 1; j <= lb; ++j) raise(e[i][j - 1], e[i][j], i + j - 1, pb);
    }
}

/// Product of two primitives of a shell pair
struct Primitive {
    size_t pair;
    double a, b, coefficient;
};
struct Partner {
    int shell;
    std::vector<Primitive> products;
};
}  // namespace

std::vector<double> shell_monomials(int l, bool pure) {
    const int count = monomials(l);
    if (!pure) {
        std::vector<double> s(count * count, 0.0);
        for (int i = 0; i < count; ++i) s[i * count + i] = 1.0;
        return s;
    }
    // Real solid harmonics in the order m = 0, 1, -1, 2, -2, ...
    const auto factorial = [](int n) { return std::round(std::tgamma(n + 1.0)); };
    const auto binomial = [&](int n, int k) {
        return k < 0 || k > n ? 0.0 : std::round(factorial(n) / (factorial(k) * factorial(n - k)));
    };
    std::vector<double> s((2 * l + 1) * count, 0.0);
    for (int f = 0; f < 2 * l + 1; ++f) {
        const int m = (f + 1) / 2, sine = f && f % 2 == 0;
        const double norm = std::sqrt((m ? 2.0 : 1.0) * factorial(l + m) * factorial(l - m)) /
                            (std::pow(2.0, m) * factorial(l));
        for (int t = 0; t <= (l - m) / 2; ++t)
            for (int u = 0; u <= t; ++u)
                for (int v = sine; v <= m; v += 2)
                    s[f * count + monomial(2 * u + v, l - 2 * t - m)] +=
                        ((t + v / 2) % 2 ? -norm : norm) * std::pow(0.25, t) * binomial(l, t) *
                        binomial(l - t, m + t) * binomial(t, u) * binomial(m, v);
    }
    return s;
}

bool IntegralLists::supports(const BasisSet& primary, const BasisSet& auxiliary) {
    return 2 * primary.max_am() <= MAX_PAIR_AM && auxiliary.max_am() <= MAX_AUXILIARY_AM;
}

IntegralLists::IntegralLists(const BasisSet& primary, const BasisSet& aux, const std::vector<int>& auxiliary_shells,
                             double threshold)
    : natom(primary.molecule()->natom()), auxiliary_position(aux.nbf()) {
    for (int atom = 0; atom < natom; ++atom)
        for (int d = 0; d < 3; ++d) xyz.push_back(primary.molecule()->xyz(atom)[d]);

    for (const int index : auxiliary_shells) {
        const auto& shell = aux.shell(index);
        const int l = shell.am(), functions = shell.nfunction(), primitives = shell.nprimitive();
        if (auxiliary.empty() || auxiliary.back().l != l || auxiliary.back().primitives != primitives)
            auxiliary.push_back({l, functions, 0, primitives, naux, auxiliary_shell.size(), auxiliary_primitive.size()});
        ++auxiliary.back().count;
        auxiliary_shell.insert(auxiliary_shell.end(), {naux, shell.ncenter()});
        for (int p = 0; p < primitives; ++p) {
            auxiliary_primitive.push_back(shell.exp(p));
            auxiliary_primitive.push_back(shell.coef(p) / std::pow(2.0 * shell.exp(p), l));
        }
        for (int f = 0; f < functions; ++f) auxiliary_position[shell.function_index() + f] = naux++;
    }

    const int nshell = primary.nshell();
    const auto distance2 = [&](int a, int b) {
        double sum = 0.0;
        for (int d = 0; d < 3; ++d) {
            const double x = xyz[3 * primary.shell(a).ncenter() + d] - xyz[3 * primary.shell(b).ncenter() + d];
            sum += x * x;
        }
        return sum;
    };
    // Smallest exponent and sum of the coefficients of each shell, which bound its products
    std::vector<std::pair<double, double>> bound(nshell);
    for (int s = 0; s < nshell; ++s) {
        const auto& shell = primary.shell(s);
        bound[s].first = *std::min_element(shell.exps(), shell.exps() + shell.nprimitive());
        for (int p = 0; p < shell.nprimitive(); ++p) bound[s].second += std::fabs(shell.coef(p));
    }
    std::vector<std::vector<Partner>> partners(nshell);
#pragma omp parallel for schedule(dynamic)
    for (int s = 0; s < nshell; ++s) {
        const auto& a = primary.shell(s);
        for (int r = 0; r <= s; ++r) {
            const auto& b = primary.shell(r);
            const double r2 = distance2(s, r);
            const auto [x, cx] = bound[s];
            const auto [y, cy] = bound[r];
            if (cx * cy * std::exp(-x * y / (x + y) * r2) <= threshold) continue;
            std::vector<Primitive> products;
            for (int p = 0; p < a.nprimitive(); ++p)
                for (int q = 0; q < b.nprimitive(); ++q) {
                    const double x = a.exp(p), y = b.exp(q), c = a.coef(p) * b.coef(q);
                    if (std::fabs(c) * std::exp(-x * y / (x + y) * r2) > threshold) products.push_back({0, x, y, c});
                }
            if (!products.empty()) partners[s].push_back({r, std::move(products)});
        }
    }
    std::map<std::pair<int, int>, std::vector<size_t>> sorted;
    std::vector<const std::vector<Primitive>*> kept;
    for (int s = 0; s < nshell; ++s)
        for (auto& partner : partners[s]) {
            const int r = partner.shell;
            const bool swap = primary.shell(s).am() < primary.shell(r).am();
            const auto pair = swap ? std::make_pair(r, s) : std::make_pair(s, r);
            if (swap)
                for (auto& product : partner.products) std::swap(product.a, product.b);
            kept.push_back(&partner.products);
            sorted[{primary.shell(pair.first).am(), primary.shell(pair.second).am()}].push_back(shell_pairs.size());
            shell_pairs.push_back(pair);
        }
    pair_offset.resize(shell_pairs.size());

    std::vector<std::vector<double>> transform;
    for (int l = 0; l <= primary.max_am(); ++l) transform.push_back(shell_monomials(l, primary.has_puream()));
    std::vector<std::vector<Primitive>> all;
    for (const auto& [l, members] : sorted) {
        const auto [la, lb] = l;
        const int na = monomials(la), nb = monomials(lb), degree = la + lb;
        const int fa = transform[la].size() / na, fb = transform[lb].size() / nb;
        PairClass c{degree, fa * fb, hermites(degree), members.size(), 0, sorted_offset.size(), primitive_pair.size(),
                    expansions};
        const int row = 4 * c.hermites;
        std::vector<Primitive> products;
        for (const size_t i : members) {
            const auto &a = primary.shell(shell_pairs[i].first), &b = primary.shell(shell_pairs[i].second);
            const int before = products.size();
            for (auto product : *kept[i]) {
                product.pair = i;
                products.push_back(product);
            }
            primitive_pair.resize(c.primitive + products.size(), pair.size() / 4 - c.pair);
            pair.insert(pair.end(), {a.ncenter(), b.ncenter(), before, int(products.size()) - before});
            pair_offset[i] = npair;
            sorted_offset.push_back(npair);
            npair += c.functions;
        }
        c.primitives = products.size();
        expansions += c.primitives * c.functions * row;
        classes.push_back(c);
        all.push_back(std::move(products));
    }
    primitive.resize(5 * primitive_pair.size());
    // Left without values, so that the threads share the page faults
    expansion.reset(new double[expansions]);
    for (size_t index = 0; index < classes.size(); ++index) {
        const auto& c = classes[index];
        const auto [la, lb] = std::next(sorted.begin(), index)->first;
        const int na = monomials(la), nb = monomials(lb), row = 4 * c.hermites;
        const int fa = transform[la].size() / na, fb = transform[lb].size() / nb;
#pragma omp parallel for schedule(static)
        for (size_t k = 0; k < c.primitives; ++k) {
            const auto& s = all[index][k];
            std::fill_n(expansion.get() + c.expansion + k * c.functions * row, c.functions * row, 0.0);
            const int first = primary.shell(shell_pairs[s.pair].first).ncenter();
            const int second = primary.shell(shell_pairs[s.pair].second).ncenter();
            const double p = s.a + s.b;
            std::array<Expansion, 3> e;
            const auto product = primitive.begin() + 5 * (c.primitive + k);
            product[0] = p;
            product[4] = s.a / p;
            for (int d = 0; d < 3; ++d) {
                const double a = xyz[3 * first + d], b = xyz[3 * second + d], center = (s.a * a + s.b * b) / p;
                product[1 + d] = center;
                expand(e[d], la + 1, lb, p, center - a, center - b,
                       std::exp(-s.a * s.b / p * (a - b) * (a - b)) * (d ? 1.0 : s.coefficient));
            }
            // Derivative of one factor with respect to the first atom, without the part that moves the center
            const auto slope = [&](int d, int i, int j, int t) {
                return 2.0 * s.a * e[d][i + 1][j][t] - (i ? i * e[d][i - 1][j][t] : 0.0) -
                       (t ? s.a / p * e[d][i][j][t - 1] : 0.0);
            };
            // Adds one product of monomials to the functions that contain it
            const auto add = [&](const std::array<int, 3>& i, const std::array<int, 3>& j) {
                const int ma = monomial(i[1], i[2]), mb = monomial(j[1], j[2]);
                for (int f = 0; f < fa * fb; ++f) {
                    const double weight = transform[la][f / fb * na + ma] * transform[lb][f % fb * nb + mb];
                    if (weight == 0.0) continue;
                    double* const to = expansion.get() + c.expansion + (k * c.functions + f) * row;
                    for (int t = 0; t <= i[0] + j[0]; ++t)
                        for (int u = 0; u <= i[1] + j[1]; ++u)
                            for (int v = 0; v <= i[2] + j[2]; ++v) {
                                const int at = hermite(t, u, v);
                                const double x = e[0][i[0]][j[0]][t], y = e[1][i[1]][j[1]][u],
                                             z = e[2][i[2]][j[2]][v];
                                to[at] += weight * x * y * z;
                                to[c.hermites + at] += weight * slope(0, i[0], j[0], t) * y * z;
                                to[2 * c.hermites + at] += weight * x * slope(1, i[1], j[1], u) * z;
                                to[3 * c.hermites + at] += weight * x * y * slope(2, i[2], j[2], v);
                            }
                }
            };
            for (int ay = 0; ay <= la; ++ay)
                for (int az = 0; az <= la - ay; ++az)
                    for (int by = 0; by <= lb; ++by)
                        for (int bz = 0; bz <= lb - by; ++bz) add({la - ay - az, ay, az}, {lb - by - bz, by, bz});
        }
    }
}

}  // namespace psi::cuest_split
#endif
