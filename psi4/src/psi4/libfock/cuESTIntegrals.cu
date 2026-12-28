// SPDX-License-Identifier: LGPL-3.0-only
// McMurchie-Davidson integrals. A solid-harmonic Gaussian r^l Y_lm exp(-q r^2) equals the harmonic's derivatives of
// exp(-q r^2) with respect to its center, divided by (2q)^l, so auxiliary shells need no Hermite expansion. Cartesian
// auxiliary shells do not have this property.
#ifdef USING_cuEST
#include "cuESTIntegrals.h"
#include "cuESTDFBuffers.h"

#include <algorithm>
#include <cmath>
#include <type_traits>

namespace psi::cuest_split {
namespace {
using View = DeviceIntegrals::View;

constexpr int THREADS = 64;
constexpr int MAX_GRID = 65535;
constexpr int COPIES = 256;
/// Highest degree of a Hermite integral
constexpr int MAX_DEGREE = 2 * MAX_AUXILIARY_AM + 1 > MAX_PAIR_AM + MAX_AUXILIARY_AM + 1
                               ? 2 * MAX_AUXILIARY_AM + 1 : MAX_PAIR_AM + MAX_AUXILIARY_AM + 1;
constexpr double TWO_PI_52 = 34.986836655249725693;

__host__ __device__ constexpr int monomials(int l) { return (l + 1) * (l + 2) / 2; }
__host__ __device__ constexpr int hermites(int l) { return (l + 1) * (l + 2) * (l + 3) / 6; }
/// Most function pairs with a total angular momentum l
__host__ __device__ constexpr int most_functions(int l) { return monomials(l / 2) * monomials((l + 1) / 2); }

/// Boys functions on a grid with TERMS more orders than the kernels need, for a Taylor expansion
constexpr double BOYS_STEP = 0.0625, BOYS_RANGE = 36.0;
constexpr int BOYS_ROWS = int(BOYS_RANGE / BOYS_STEP) + 1, BOYS_TERMS = 8, BOYS_ORDERS = MAX_DEGREE + BOYS_TERMS;

/// Hermite functions (t, u, v) in the order of their degree. A function follows from ``first`` by one derivative along
/// ``axis``, and its recursion adds ``factor`` times ``second``.
struct HermiteTable {
    short first[hermites(MAX_DEGREE)], second[hermites(MAX_DEGREE)], up[3][hermites(MAX_DEGREE)];
    signed char axis[hermites(MAX_DEGREE)], factor[hermites(MAX_DEGREE)];
    signed char degree[hermites(MAX_DEGREE)], outer[hermites(MAX_DEGREE)], v[hermites(MAX_DEGREE)];
    short start[MAX_DEGREE + 2], triangle[MAX_DEGREE + 2];
};
__constant__ HermiteTable table;

/// Function that has the derivatives of both arguments
__device__ int combine(int a, int b) {
    return table.start[table.degree[a] + table.degree[b]] + table.triangle[table.outer[a] + table.outer[b]] +
           table.v[a] + table.v[b];
}

template <int M>
__device__ void boys(const double* grid, double x, double* f) {
    if (x >= BOYS_RANGE - BOYS_STEP) {
        f[0] = 0.88622692545275801365 / sqrt(x);
        const double e = exp(-x);
        for (int m = 0; m < M; ++m) f[m + 1] = ((2 * m + 1) * f[m] - e) / (2.0 * x);
        return;
    }
    const int row = int(x / BOYS_STEP + 0.5);
    const double d = row * BOYS_STEP - x;
    const double* const order = grid + row * BOYS_ORDERS + M;
    double sum = 0.0;
    for (int k = BOYS_TERMS - 1; k > 0; --k) sum = (sum + order[k]) * d / k;
    f[M] = sum + order[0];
    if (M) {
        const double e = exp(-x);
        for (int m = M; m > 0; --m) f[m - 1] = (2.0 * x * f[m] + e) / (2 * m - 1);
    }
}

/// Adds scaled Boys functions for the charges exp(-p r^2) and exp(-q r^2) at a squared distance r2
template <int L>
__device__ void add_charges(const double* grid, double p, double q, double coefficient, double omega, double r2,
                            double* g) {
    double alpha = p * q / (p + q), scale = TWO_PI_52 * coefficient / (p * q * sqrt(p + q)), f[L + 1];
    if (omega != 0.0) {
        const double ratio = omega * omega / (omega * omega + alpha);
        scale *= sqrt(ratio);
        alpha *= ratio;
    }
    boys<L>(grid, alpha * r2, f);
    for (int m = 0; m <= L; ++m) {
        g[m] += scale * f[m];
        scale *= -2.0 * alpha;
    }
}

/// All derivatives up to degree L with respect to r
template <int L>
__device__ void hermite_integrals(const double* g, const double* r, double* h) {
    h[0] = g[L];
    for (int m = L - 1; m >= 0; --m) {
        for (int i = table.start[L - m + 1] - 1; i > 0; --i) {
            double value = r[table.axis[i]] * h[table.first[i]];
            if (table.factor[i]) value += table.factor[i] * h[table.second[i]];
            h[i] = value;
        }
        h[0] = g[m];
    }
}

/// Derivatives of the interaction between a product of primitives and an auxiliary shell
template <int L>
__device__ void interact(const View& v, const double* product, const AuxiliaryClass& a, int shell, double* h) {
    const double* const center = v.xyz + 3 * v.auxiliary_shell[a.shell + 2 * shell + 1];
    const double* const primitive = v.auxiliary_primitive + a.primitive + size_t(2) * a.primitives * shell;
    const double r[3] = {product[1] - center[0], product[2] - center[1], product[3] - center[2]};
    const double r2 = r[0] * r[0] + r[1] * r[1] + r[2] * r[2];
    double g[L + 1] = {};
    for (int p = 0; p < a.primitives; ++p)
        add_charges<L>(v.boys, product[0], primitive[2 * p], primitive[2 * p + 1], 0.0, r2, g);
    hermite_integrals<L>(g, r, h);
}

// One thread adds up the products of primitives of one shell pair for one auxiliary shell.
template <int LP, int LQ>
__global__ void three_center_kernel(double* integrals, size_t width, View v, const double* harmonics, PairClass c,
                                    AuxiliaryClass a, int first, int begin, int shells, size_t first_pair) {
    constexpr int MONOMIALS = monomials(LQ), OFFSET = hermites(LQ - 1);
    const int s = blockIdx.y * THREADS + threadIdx.x;
    if (s >= shells) return;
    const size_t pair = c.pair + first_pair + blockIdx.x;
    const int start = v.pair[4 * pair + 2], count = v.pair[4 * pair + 3], row = 4 * c.hermites;
    double sum[MONOMIALS][most_functions(LP)], h[hermites(LP + LQ)];
    for (int x = 0; x < MONOMIALS; ++x)
        for (int f = 0; f < c.functions; ++f) sum[x][f] = 0.0;
    for (int k = start; k < start + count; ++k) {
        interact<LP + LQ>(v, v.primitive + 5 * (c.primitive + k), a, begin + s, h);
        const double* const e = v.expansion + c.expansion + size_t(k) * c.functions * row;
        for (int x = 0; x < MONOMIALS; ++x)
            for (int t = 0; t < hermites(LP); ++t) {
                const double value = h[combine(OFFSET + x, t)];
                for (int f = 0; f < c.functions; ++f) sum[x][f] += e[f * row + t] * value;
            }
    }
    double* const to = integrals + size_t(v.auxiliary_shell[a.shell + 2 * (begin + s)] - first) * width + v.pair_offset[pair];
    for (int m = 0; m < a.functions; ++m)
        for (int f = 0; f < c.functions; ++f) {
            double value = 0.0;
            for (int x = 0; x < MONOMIALS; ++x) value += harmonics[m * MONOMIALS + x] * sum[x][f];
            to[m * width + f] = LQ % 2 ? -value : value;
        }
}

// A block works on one product of primitives. Its threads share the auxiliary shells. Blocks that run at the same time add
// the forces on these shells to different copies.
template <int LP, int LQ>
__global__ void three_center_gradient_kernel(double* gradient, double* forces, const double* density, size_t width,
                                             View v, const double* harmonics, PairClass c, AuxiliaryClass a, int first,
                                             int begin, int shells, size_t first_primitive) {
    constexpr int L = LP + LQ + 1, MONOMIALS = monomials(LQ), OFFSET = hermites(LQ - 1), HERMITES = hermites(LP);
    __shared__ double parts[6][THREADS];
    const size_t k = first_primitive + blockIdx.x, pair = c.pair + v.primitive_pair[c.primitive + k];
    const double* const product = v.primitive + 5 * (c.primitive + k);
    const double* const e = v.expansion + c.expansion + k * c.functions * 4 * HERMITES;
    const double sign = LQ % 2 ? -1.0 : 1.0;
    double* const copy = forces + size_t(3) * v.auxiliary_shells * (blockIdx.x % COPIES);
    // Forces on both atoms and on the first atom
    double total[3] = {}, one[3] = {};
    for (int s = begin + threadIdx.x; s < begin + shells; s += THREADS) {
        const int position = a.shell / 2 + s;
        const double* const from =
            density + size_t(v.auxiliary_shell[2 * position] - first) * width + v.pair_offset[pair];
        // Density in Hermite functions, for the product and for its derivatives
        double h[hermites(L)], d[4][hermites(L - 1)];
        for (int y = 0; y < 4; ++y)
            for (int t = 0; t < hermites(L - 1); ++t) d[y][t] = 0.0;
        for (int x = 0; x < MONOMIALS; ++x)
            for (int f = 0; f < c.functions; ++f) {
                double value = 0.0;
                for (int m = 0; m < a.functions; ++m) value += harmonics[m * MONOMIALS + x] * from[m * width + f];
                const double* const w = e + f * 4 * HERMITES;
                for (int t = 0; t < HERMITES; ++t) {
                    const int at = combine(OFFSET + x, t);
                    for (int y = 0; y < 4; ++y) d[y][at] += value * w[y * HERMITES + t];
                }
            }
        interact<L>(v, product, a, s, h);
        for (int y = 0; y < 3; ++y) {
            double all = 0.0, left = 0.0;
            for (int t = 0; t < hermites(L - 1); ++t) {
                all += d[0][t] * h[table.up[y][t]];
                left += d[1 + y][t] * h[t];
            }
            total[y] += all;
            one[y] += left + product[4] * all;
            atomicAdd(copy + 3 * position + y, -sign * all);
        }
    }
    for (int y = 0; y < 3; ++y) {
        parts[y][threadIdx.x] = sign * one[y];
        parts[3 + y][threadIdx.x] = sign * (total[y] - one[y]);
    }
    __syncthreads();
    if (threadIdx.x < 6) {
        double sum = 0.0;
        for (int i = 0; i < THREADS; ++i) sum += parts[threadIdx.x][i];
        atomicAdd(gradient + 3 * v.pair[4 * pair + threadIdx.x / 3] + threadIdx.x % 3, sum);
    }
}

/// Add up the copies of the forces on the auxiliary shells.
__global__ void collect_forces_kernel(double* gradient, const double* forces, View v) {
    const int i = blockIdx.x * THREADS + threadIdx.x;
    if (i >= 3 * v.auxiliary_shells) return;
    double sum = 0.0;
    for (int copy = 0; copy < COPIES; ++copy) sum += forces[size_t(3) * v.auxiliary_shells * copy + i];
    atomicAdd(gradient + 3 * v.auxiliary_shell[2 * (i / 3) + 1] + i % 3, sum);
}

/// Integrals between two auxiliary shells, or with a density their gradient. L is the sum of the angular momenta.
template <int L, bool GRADIENT>
__global__ void metric_kernel(double* out, const double* density, int naux, View v, const double* row_harmonics,
                              const double* column_harmonics, AuxiliaryClass a, AuxiliaryClass b, int first, int begin,
                              int shells, double omega) {
    const size_t i = size_t(blockIdx.x) * THREADS + threadIdx.x;
    if (i >= size_t(shells) * b.count) return;
    const int s = begin + i / b.count, u = i % b.count;
    const int *const row = v.auxiliary_shell + a.shell + 2 * s, *const column = v.auxiliary_shell + b.shell + 2 * u;
    if (GRADIENT && row[1] == column[1]) return;
    const double *const x = v.xyz + 3 * row[1], *const y = v.xyz + 3 * column[1];
    const double r[3] = {x[0] - y[0], x[1] - y[1], x[2] - y[2]};
    const double r2 = r[0] * r[0] + r[1] * r[1] + r[2] * r[2];
    const double* const p = v.auxiliary_primitive + a.primitive + size_t(2) * a.primitives * s;
    const double* const q = v.auxiliary_primitive + b.primitive + size_t(2) * b.primitives * u;
    double g[L + GRADIENT + 1] = {}, h[hermites(L + GRADIENT)], force[3] = {};
    for (int j = 0; j < a.primitives; ++j)
        for (int k = 0; k < b.primitives; ++k)
            add_charges<L + GRADIENT>(v.boys, p[2 * j], q[2 * k], p[2 * j + 1] * q[2 * k + 1], omega, r2, g);
    hermite_integrals<L + GRADIENT>(g, r, h);
    const double sign = b.l % 2 ? -1.0 : 1.0;
    const int rows = monomials(a.l), columns = monomials(b.l);
    for (int m = 0; m < a.functions; ++m)
        for (int o = 0; o < b.functions; ++o) {
            const size_t at = size_t(row[0] - first + m) * naux + column[0] + o;
            double value = 0.0, slope[3] = {};
            for (int j = 0; j < rows; ++j) {
                if (row_harmonics[m * rows + j] == 0.0) continue;
                for (int k = 0; k < columns; ++k) {
                    const double c = row_harmonics[m * rows + j] * column_harmonics[o * columns + k];
                    const int t = combine(hermites(a.l - 1) + j, hermites(b.l - 1) + k);
                    if (GRADIENT)
                        for (int d = 0; d < 3; ++d) slope[d] += c * h[table.up[d][t]];
                    else
                        value += c * h[t];
                }
            }
            if (GRADIENT)
                for (int d = 0; d < 3; ++d) force[d] += sign * density[at] * slope[d];
            else
                out[at] = sign * value;
        }
    if (GRADIENT)
        for (int d = 0; d < 3; ++d) {
            atomicAdd(out + 3 * row[1] + d, force[d]);
            atomicAdd(out + 3 * column[1] + d, -force[d]);
        }
}

/// Calls ``run`` with l as a compile-time constant
template <int MAX, int L = 0, typename Run>
void select(int l, Run run) {
    if (l == L) {
        run(std::integral_constant<int, L>{});
    } else if constexpr (L < MAX) {
        select<MAX, L + 1>(l, run);
    }
}

/// Calls ``run`` for the shells of every class within a range of functions
template <typename Run>
void in_range(const IntegralLists& lists, int first, int rows, Run run) {
    for (const auto& a : lists.auxiliary) {
        const int begin = std::clamp((first - a.first) / a.functions, 0, a.count);
        const int end = std::clamp((first + rows - a.first) / a.functions, 0, a.count);
        if (end > begin) run(a, begin, end - begin);
    }
}

HermiteTable make_table() {
    HermiteTable result{};
    const auto position = [](int t, int u, int v) { return hermites(t + u + v - 1) + monomials(u + v - 1) + v; };
    for (int n = 0; n < MAX_DEGREE + 2; ++n) {
        result.start[n] = hermites(n - 1);
        result.triangle[n] = monomials(n - 1);
    }
    for (int n = 0; n <= MAX_DEGREE; ++n)
        for (int outer = 0; outer <= n; ++outer)
            for (int v = 0; v <= outer; ++v) {
                const int t = n - outer, u = outer - v, i = position(t, u, v);
                result.degree[i] = n;
                result.outer[i] = outer;
                result.v[i] = v;
                if (n < MAX_DEGREE) {
                    result.up[0][i] = position(t + 1, u, v);
                    result.up[1][i] = position(t, u + 1, v);
                    result.up[2][i] = position(t, u, v + 1);
                }
                if (n == 0) continue;
                const int axis = t ? 0 : u ? 1 : 2, power = t ? t : u ? u : v;
                result.axis[i] = axis;
                result.factor[i] = power - 1;
                result.first[i] = position(t - (axis == 0), u - (axis == 1), v - (axis == 2));
                if (power > 1) result.second[i] = position(t - 2 * (axis == 0), u - 2 * (axis == 1), v - 2 * (axis == 2));
            }
    return result;
}

std::vector<double> make_boys_grid() {
    std::vector<double> grid(size_t(BOYS_ROWS) * BOYS_ORDERS);
    for (int row = 0; row < BOYS_ROWS; ++row) {
        const double x = row * BOYS_STEP, e = std::exp(-x);
        double* const f = &grid[size_t(row) * BOYS_ORDERS];
        constexpr int LAST = BOYS_ORDERS - 1;
        double term = 1.0 / (2 * LAST + 1), sum = term;
        for (int k = 1; term > 1.0e-18 * sum; ++k) sum += term *= 2.0 * x / (2 * LAST + 1 + 2 * k);
        f[LAST] = e * sum;
        for (int m = LAST; m > 0; --m) f[m - 1] = (2.0 * x * f[m] + e) / (2 * m - 1);
    }
    return grid;
}

constexpr int HARMONICS = (2 * MAX_AUXILIARY_AM + 1) * monomials(MAX_AUXILIARY_AM);

template <bool GRADIENT>
void run_metric(const IntegralLists& lists, const View& v, cudaStream_t stream, double* out, const double* density,
                int first, int rows, double omega) {
    in_range(lists, first, rows, [&](const AuxiliaryClass& a, int begin, int shells) {
        for (const auto& b : lists.auxiliary)
            select<2 * MAX_AUXILIARY_AM>(a.l + b.l, [&](auto l) {
                const int blocks = (size_t(shells) * b.count + THREADS - 1) / THREADS;
                metric_kernel<l.value, GRADIENT><<<blocks, THREADS, 0, stream>>>(
                    out, density, lists.naux, v, v.harmonics + a.l * HARMONICS, v.harmonics + b.l * HARMONICS, a, b,
                    first, begin, shells, omega);
            });
    });
    CHECK_CUDA(cudaGetLastError());
}
}  // namespace

DeviceIntegrals::DeviceIntegrals(std::shared_ptr<const IntegralLists> lists, int device, cudaStream_t stream)
    : lists_(std::move(lists)), stream_(stream) {
    const auto copy = [&](const auto* from, size_t count) {
        using Element = std::remove_const_t<std::remove_pointer_t<decltype(from)>>;
        const size_t bytes = count * sizeof(Element);
        auto* const to = reinterpret_cast<Element*>(buffers_.emplace_back().reserve(bytes / sizeof(double) + 1, device));
        CHECK_CUDA(cudaMemcpy(to, from, bytes, cudaMemcpyHostToDevice));
        return to;
    };
    const auto upload = [&](const auto& from) { return copy(from.data(), from.size()); };
    view_.xyz = upload(lists_->xyz);
    view_.auxiliary_primitive = upload(lists_->auxiliary_primitive);
    view_.primitive = upload(lists_->primitive);
    view_.expansion = copy(lists_->expansion.get(), lists_->expansions);
    view_.boys = upload(make_boys_grid());
    std::vector<double> harmonics((MAX_AUXILIARY_AM + 1) * HARMONICS, 0.0);
    for (const auto& a : lists_->auxiliary) {
        const auto shell = shell_monomials(a.l, true);
        std::copy(shell.begin(), shell.end(), harmonics.begin() + a.l * HARMONICS);
    }
    view_.harmonics = upload(harmonics);
    view_.auxiliary_shell = upload(lists_->auxiliary_shell);
    view_.pair = upload(lists_->pair);
    view_.primitive_pair = upload(lists_->primitive_pair);
    view_.pair_offset = upload(lists_->sorted_offset);
    view_.auxiliary_shells = lists_->auxiliary_shell.size() / 2;
    forces_ = buffers_.emplace_back().reserve(size_t(3) * COPIES * view_.auxiliary_shells, device);
    const auto steps = make_table();
    CHECK_CUDA(cudaMemcpyToSymbol(table, &steps, sizeof(steps)));
}

DeviceIntegrals::~DeviceIntegrals() { cudaStreamSynchronize(stream_); }

void DeviceIntegrals::metric(double* integrals, int first, int rows, double omega) const {
    run_metric<false>(*lists_, view_, stream_, integrals, nullptr, first, rows, omega);
}

void DeviceIntegrals::metric_gradient(double* gradient, const double* density, int first, int rows, double omega) const {
    run_metric<true>(*lists_, view_, stream_, gradient, density, first, rows, omega);
}

void DeviceIntegrals::three_center(double* integrals, int first, int rows) const {
    in_range(*lists_, first, rows, [&](const AuxiliaryClass& a, int begin, int shells) {
        for (const auto& c : lists_->classes)
            select<MAX_PAIR_AM>(c.l, [&](auto lp) {
                select<MAX_AUXILIARY_AM>(a.l, [&](auto lq) {
                    for (size_t pair = 0; pair < c.pairs; pair += MAX_GRID) {
                        const dim3 grid(std::min<size_t>(c.pairs - pair, MAX_GRID), (shells + THREADS - 1) / THREADS);
                        three_center_kernel<lp.value, lq.value><<<grid, THREADS, 0, stream_>>>(
                            integrals, lists_->npair, view_, view_.harmonics + a.l * HARMONICS, c, a, first, begin,
                            shells, pair);
                    }
                });
            });
    });
    CHECK_CUDA(cudaGetLastError());
}

void DeviceIntegrals::three_center_gradient(double* gradient, const double* density, int first, int rows) const {
    constexpr size_t MOST = size_t(1) << 30;
    CHECK_CUDA(cudaMemsetAsync(forces_, 0, size_t(3) * COPIES * view_.auxiliary_shells * sizeof(double), stream_));
    in_range(*lists_, first, rows, [&](const AuxiliaryClass& a, int begin, int shells) {
        for (const auto& c : lists_->classes)
            select<MAX_PAIR_AM>(c.l, [&](auto lp) {
                select<MAX_AUXILIARY_AM>(a.l, [&](auto lq) {
                    for (size_t k = 0; k < c.primitives; k += MOST)
                        three_center_gradient_kernel<lp.value, lq.value>
                            <<<int(std::min(c.primitives - k, MOST)), THREADS, 0, stream_>>>(
                                gradient, forces_, density, lists_->npair, view_,
                                view_.harmonics + a.l * HARMONICS, c, a, first, begin, shells, k);
                });
            });
    });
    collect_forces_kernel<<<(3 * view_.auxiliary_shells + THREADS - 1) / THREADS, THREADS, 0, stream_>>>(
        gradient, forces_, view_);
    CHECK_CUDA(cudaGetLastError());
}

}  // namespace psi::cuest_split
#endif
