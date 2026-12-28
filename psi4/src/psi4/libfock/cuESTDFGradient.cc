// SPDX-License-Identifier: LGPL-3.0-only
// Nuclear gradients of the density-fitted J and K energies on several devices
#include "cuESTJK.h"

#ifdef USING_cuEST
#include "cuESTCommon.h"
#include "cuESTDFBuffers.h"
#include "cuESTDFKernels.h"
#include "cuESTDFLayout.h"
#include "cuESTIntegrals.h"
#include "psi4/libmints/basisset.h"
#include "psi4/libmints/matrix.h"
#include "psi4/libmints/molecule.h"
#include "psi4/liboptions/liboptions.h"
#include "psi4/libpsi4util/PsiOutStream.h"
#include "psi4/psi4-dec.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <numeric>

namespace psi {

using cuest_common::DeviceContext;
using cuest_common::ScopedCudaDevice;
using cuest_split::DeviceBuffer;
using cuest_split::Drain;
using cuest_split::GIB;
using cuest_split::seconds_since;
using clock_type = std::chrono::steady_clock;

namespace {
/// Free bytes on the fullest device for each of the slots that share it
size_t least_free(int count) {
    size_t least = std::numeric_limits<size_t>::max();
    for (int slot = 0; slot < count; ++slot) {
        size_t free, total;
        ScopedCudaDevice guard(cuest_common::device_context(slot).device_id);
        CHECK_CUDA(cudaMemGetInfo(&free, &total));
        least = std::min(least, free / cuest_common::slots_on_device(count));
    }
    return least;
}

/// Rows of a matrix on any device
struct Rows {
    double* data;
    size_t pitch;
    int device;
};
void copy_rows(const DeviceContext& ctx, const Rows& to, const Rows& from, size_t width, size_t rows) {
    if (!width || !rows) return;
    constexpr size_t SIZE = sizeof(double);
    if (to.device == from.device) {
        CHECK_CUDA(cudaMemcpy2DAsync(to.data, to.pitch * SIZE, from.data, from.pitch * SIZE, width * SIZE, rows,
                                     cudaMemcpyDeviceToDevice, ctx.stream));
        return;
    }
    cudaMemcpy3DPeerParms copy{};
    copy.srcDevice = from.device;
    copy.dstDevice = to.device;
    copy.srcPtr = make_cudaPitchedPtr(from.data, from.pitch * SIZE, width * SIZE, rows);
    copy.dstPtr = make_cudaPitchedPtr(to.data, to.pitch * SIZE, width * SIZE, rows);
    copy.extent = make_cudaExtent(width * SIZE, rows, 1);
    CHECK_CUDA(cudaMemcpy3DPeerAsync(&copy, ctx.stream));
}

/// Replace a symmetric matrix by its Cholesky factor. Returns the square of the ratio between the smallest and the
/// largest diagonal element, or zero if the matrix is not positive definite.
double factorize(const DeviceContext& ctx, double* matrix, int n) {
    size_t device_bytes, host_bytes;
    const auto& so = ctx.cusolver;
    CHECK_CUSOLVER(cusolverDnXpotrf_bufferSize(so, nullptr, CUBLAS_FILL_MODE_LOWER, n, CUDA_R_64F, matrix, n, CUDA_R_64F,
                                               &device_bytes, &host_bytes));
    DeviceBuffer work;
    std::vector<char> host(host_bytes);
    double* const w = work.reserve(device_bytes / sizeof(double) + 2, ctx.device_id);
    int* const info = reinterpret_cast<int*>(w + device_bytes / sizeof(double) + 1);
    CHECK_CUSOLVER(cusolverDnXpotrf(so, nullptr, CUBLAS_FILL_MODE_LOWER, n, CUDA_R_64F, matrix, n, CUDA_R_64F, w,
                                    device_bytes, host.data(), host_bytes, info));
    CHECK_CUDA(cudaStreamSynchronize(ctx.stream));
    int failed = 0;
    CHECK_CUDA(cudaMemcpy(&failed, info, sizeof(int), cudaMemcpyDeviceToHost));
    if (failed) return 0.0;
    std::vector<double> diagonal(n);
    CHECK_CUDA(cudaMemcpy2D(diagonal.data(), sizeof(double), matrix, (n + size_t(1)) * sizeof(double), sizeof(double), n,
                            cudaMemcpyDeviceToHost));
    const auto [low, high] = std::minmax_element(diagonal.begin(), diagonal.end());
    return *low * *low / (*high * *high);
}

/// Multiply every row of a matrix [n, width] by the inverse of a factorized matrix: out[P] = sum_Q J^-1[P, Q] in[Q]
void solve(const DeviceContext& ctx, const double* factor, int n, double* matrix, int width) {
    const double one = 1.0;
    // cuBLAS allocates about as much memory as one call works on.
    const int chunk = std::max<int>((size_t(1) << 28) / n, 1);
    for (int first = 0; first < width; first += chunk)
        for (const auto operation : {CUBLAS_OP_T, CUBLAS_OP_N})
            CHECK_CUBLAS(cublasDtrsm(ctx.cublas, CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_LOWER, operation,
                                     CUBLAS_DIAG_NON_UNIT, std::min(chunk, width - first), n, &one, factor, n,
                                     matrix + first, width));
}

// With R[P, ij] = (P|ij), the charges v[P] = (P|D), and the metric J of the auxiliary functions, the energy is
//     v J^-1 v / 2 + scale sum_ij R J^-1 N J^-1 R,    N = alpha J + beta J_omega,
// where J_omega is the metric of the long-range operator. With Y = J^-1 R, z = J^-1 v, W = J^-1 J_omega and
// P = sum_ij Y Y^T, its derivative is the sum of
//     (P|mu nu)^x with the density z D + 2 scale C (alpha Y + beta W Y) C^T,
//     (P|Q)^x with -z z^T / 2 - scale (alpha P + beta (W P + P W^T)),    and the long-range (P|Q)^x with scale beta P.
// Every device evaluates integrals for its own auxiliary functions P and solves for its own orbital pairs ij.
class DFGradient {
   public:
    DFGradient(const BasisSet& primary, const BasisSet& auxiliary, double threshold, int count)
        : count_(count), n_(primary.nbf()), naux_(auxiliary.nbf()), slots_(count) {
        divide_auxiliary(auxiliary);
        std::vector<int> shells;
        for (const auto& s : slots_) shells.insert(shells.end(), s.shells.begin(), s.shells.end());
        lists_ = std::make_shared<cuest_split::IntegralLists>(primary, auxiliary, shells, threshold);
        const int nshell = primary.nshell();
        cuest_split::ShellMask keep(size_t(nshell) * nshell, 0);
        for (const auto& [a, b] : lists_->shell_pairs) keep[size_t(a) * nshell + b] = keep[size_t(b) * nshell + a] = 1;
        layout_ = cuest_split::make_screened_layout(primary, keep, std::vector<int>(lists_->natom, 0), 0.1);
        index_functions(primary);
    }

    void set_exchange(const std::vector<SharedMatrix>& occupied, double scale, double alpha, double beta, double omega) {
        scale_ = scale;
        alpha_ = alpha;
        beta_ = beta;
        omega_ = omega;
        for (const auto& c : occupied) {
            const size_t occ = c->ncol();
            if (!occ) continue;
            spins_.push_back({int(occ), pairs_, orbitals_.size()});
            pairs_ += occ * (occ + 1) / 2;
            most_ = std::max(most_, occ);
            for (const int ao : layout_.ao) orbitals_.insert(orbitals_.end(), c->pointer()[ao], c->pointer()[ao] + occ);
        }
    }

    /// Bytes that every device needs, with and without the buffers for its auxiliary functions
    std::pair<size_t, size_t> bytes() const {
        const size_t metric = size_t(naux_) * naux_;
        const size_t lists = lists_->expansions + 4 * lists_->primitive.size() + size_t(n_) * n_ +
                             4 * (layout_.expanded + lists_->npair) + 4 * orbitals_.size() +
                             layout_.partners.size() * most_;
        const size_t fixed = (pairs_ + count_ - 1) / count_ * naux_ + (beta_ != 0.0 ? 6 : 3) * metric + lists;
        return {fixed * sizeof(double), row() * (naux_ / count_ + 1) * sizeof(double)};
    }

    /// Returns false if the metric is too close to singular for a Cholesky factorization
    bool compute(const Matrix& density, double condition) {
        density_ = density.get_pointer();
        std::vector<double> charges(naux_, 0.0);
        run([&](int slot) { prepare(slot); });
        for (const auto& s : slots_)
            if (s.condition < condition) return false;
        run([&](int slot) { transform(slot, charges); });
        run([&](int slot) { fit(slot, charges); });
        run([&](int slot) { differentiate(slot); });
        return true;
    }

    void add_to(Matrix& gradient) const {
        for (const auto& s : slots_)
            for (size_t i = 0; i < s.result.size(); ++i) gradient.get_pointer()[i] += s.result[i];
    }

    void print() const {
        for (int slot = 0; slot < count_; ++slot) {
            const auto& s = slots_[slot];
            outfile->Printf("    cuEST DF gradient slot %d: setup %.3f s, integrals %.3f s, fit %.3f s, derivative %.3f s, "
                            "%d functions in batches of %d\n",
                            slot, s.seconds[0], s.seconds[1], s.seconds[2], s.seconds[3], s.rows, s.tile);
        }
    }

   private:
    struct Spin {
        int occ;
        size_t first_pair, orbitals;
    };
    struct Slot {
        std::vector<int> shells;
        std::vector<int> cuts{0};              ///< functions that precede each shell of the slot, and their number
        int first = 0, rows = 0, tile = 0;
        double condition = 1.0;
        std::unique_ptr<cuest_split::DeviceIntegrals> integrals;
        DeviceBuffer factor, fitted, products, index, density, orbitals, partners, charges, gradient;
        DeviceBuffer values, elements, half, square, packed;
        std::vector<double> result, seconds;
    };
    int count_, n_, naux_;
    std::vector<Slot> slots_;
    std::shared_ptr<const cuest_split::IntegralLists> lists_;
    cuest_split::ScreenedLayout layout_;
    std::vector<Spin> spins_;
    std::vector<double> orbitals_;             ///< [sorted function, orbital] for each spin
    std::vector<int> index_;
    size_t pairs_ = 0, most_ = 0;              ///< orbital pairs i >= j, and the most orbitals of a spin
    double scale_ = 0.0, alpha_ = 0.0, beta_ = 0.0, omega_ = 0.0;
    const double* density_ = nullptr;

    template <typename Work>
    void run(Work work) {
        cuest_common::parallel_slots(count_, [&](int slot) {
            const auto start = clock_type::now();
            const Drain drain{cuest_common::device_context(slot).stream};
            work(slot);
            CHECK_CUDA(cudaStreamSynchronize(drain.stream));
            slots_[slot].seconds.push_back(seconds_since(start));
        });
    }

    size_t first_pair(int slot) const { return pairs_ * slot / count_; }
    size_t width(int slot) const { return first_pair(slot + 1) - first_pair(slot); }
    /// Doubles for one auxiliary function in the buffers of a batch
    size_t row() const {
        return lists_->npair + (pairs_ ? layout_.expanded + n_ * most_ + most_ * most_ + pairs_ : 0);
    }

    /// Deal shells of the same kind evenly, so that every device gets the same work.
    void divide_auxiliary(const BasisSet& auxiliary) {
        std::vector<int> order(auxiliary.nshell());
        std::iota(order.begin(), order.end(), 0);
        const auto kind = [&](int s) { return std::pair(auxiliary.shell(s).am(), auxiliary.shell(s).nprimitive()); };
        std::stable_sort(order.begin(), order.end(), [&](int s, int t) { return kind(s) < kind(t); });
        for (size_t i = 0; i < order.size(); ++i) {
            auto& s = slots_[i % count_];
            s.shells.push_back(order[i]);
            s.rows += auxiliary.shell(order[i]).nfunction();
            s.cuts.push_back(s.rows);
        }
        for (int slot = 1; slot < count_; ++slot) slots_[slot].first = slots_[slot - 1].first + slots_[slot - 1].rows;
    }

    /// Where the integrals hold each element of the layout, and where the layout holds each integral. The complement of
    /// an index stands for a pair that the integrals hold in both orders. The last list is that of the density.
    void index_functions(const BasisSet& primary) {
        const int nshell = primary.nshell();
        std::vector<int> pair(size_t(nshell) * nshell, -1);
        for (size_t i = 0; i < lists_->shell_pairs.size(); ++i)
            pair[size_t(lists_->shell_pairs[i].first) * nshell + lists_->shell_pairs[i].second] = i;
        index_.assign(layout_.expanded + 2 * lists_->npair, -1);
        const auto elements = index_.begin() + layout_.expanded, functions = elements + lists_->npair;
#pragma omp parallel for schedule(dynamic)
        for (size_t g = 0; g < layout_.groups.size(); ++g) {
            const auto& group = layout_.groups[g];
            for (int r = 0; r < group.rows; ++r)
                for (int c = 0; c < group.columns; ++c) {
                    const int row = group.first + r, column = layout_.partners[group.partners + c];
                    int a = layout_.shell[row], b = layout_.shell[column], f = layout_.ao[row], h = layout_.ao[column];
                    if (pair[size_t(a) * nshell + b] < 0) {
                        std::swap(a, b);
                        std::swap(f, h);
                    }
                    const int found = pair[size_t(a) * nshell + b];
                    if (found < 0) continue;
                    const size_t at = lists_->pair_offset[found] +
                                      size_t(f - primary.shell(a).function_index()) * primary.shell(b).nfunction() + h -
                                      primary.shell(b).function_index();
                    index_[group.expanded + size_t(r) * group.columns + c] = at;
                    if (c >= group.lower) continue;
                    const int stored = group.stored + size_t(r) * group.lower + c, element = f * n_ + h;
                    elements[at] = a == b ? ~stored : stored;
                    functions[at] = a == b ? ~element : element;
                }
        }
    }

    /// Ranges of at most ``tile`` auxiliary functions
    template <typename Work>
    void batches(const Slot& s, Work work) const {
        for (size_t i = 0, next; i + 1 < s.cuts.size(); i = next) {
            for (next = i + 1; next + 1 < s.cuts.size() && s.cuts[next + 1] - s.cuts[i] <= s.tile; ++next);
            work(s.first + s.cuts[i], s.cuts[next] - s.cuts[i]);
        }
    }

    void prepare(int slot) {
        auto& s = slots_[slot];
        const auto& ctx = cuest_common::device_context(slot);
        const int dev = ctx.device_id;
        s.integrals = std::make_unique<cuest_split::DeviceIntegrals>(lists_, dev, ctx.stream);
        CHECK_CUDA(cudaMemcpy(s.index.reserve((index_.size() + 1) / 2, dev), index_.data(), index_.size() * sizeof(int),
                              cudaMemcpyHostToDevice));
        const int* index = reinterpret_cast<const int*>(s.index.data());
        DeviceBuffer density;
        cuest_common::upload(ctx, density.reserve(size_t(n_) * n_, dev), density_, size_t(n_) * n_);
        cuest_common::pack_density(s.density.reserve(lists_->npair, dev), density.data(),
                                   index + layout_.expanded + lists_->npair, lists_->npair, n_, ctx.stream);
        s.charges.reserve(naux_, dev);
        if (pairs_) {
            cuest_common::upload(ctx, s.orbitals.reserve(orbitals_.size(), dev), orbitals_.data(), orbitals_.size());
            size_t total = 0;
            for (const auto& spin : spins_) total += layout_.partners.size() * spin.occ;
            double* to = s.partners.reserve(total, dev);
            DeviceBuffer rows;
            int* const list = reinterpret_cast<int*>(rows.reserve(layout_.partners.size() / 2 + 1, dev));
            CHECK_CUDA(cudaMemcpy(list, layout_.partners.data(), layout_.partners.size() * sizeof(int),
                                  cudaMemcpyHostToDevice));
            for (const auto& spin : spins_) {
                cuest_common::gather_rows(to, s.orbitals.data() + spin.orbitals, list, layout_.partners.size(), spin.occ,
                                          ctx.stream);
                to += layout_.partners.size() * spin.occ;
            }
            s.fitted.reserve(std::max<size_t>(width(slot) * naux_, 1), dev);
            CHECK_CUDA(cudaStreamSynchronize(ctx.stream));
        }
        double* const metric = s.factor.reserve(size_t(naux_) * naux_, dev);
        s.integrals->metric(metric, 0, naux_, 0.0);
        s.condition = factorize(ctx, metric, naux_);
        CHECK_CUDA(cudaGetLastError());
    }

    void reserve_batch(int slot, size_t later) {
        auto& s = slots_[slot];
        const int dev = cuest_common::device_context(slot).device_id;
        size_t free, total;
        CHECK_CUDA(cudaMemGetInfo(&free, &total));
        free /= cuest_common::slots_on_device(count_);
        const size_t budget = std::min<size_t>((free - std::min(free, later)) / 2, 16ULL << 30) / sizeof(double);
        const int most = *std::max_element(s.cuts.begin() + 1, s.cuts.end());
        s.tile = std::clamp<size_t>(budget / row(), 1, std::min<size_t>(most, std::numeric_limits<int>::max() /
                                                                                 std::max<size_t>(most_, 1)));
        int rows = 0;
        batches(s, [&](int, int batch) { rows = std::max(rows, batch); });
        s.values.reserve(rows * lists_->npair, dev);
        if (!pairs_) return;
        s.elements.reserve(rows * layout_.expanded, dev);
        s.half.reserve(size_t(rows) * n_ * most_, dev);
        s.square.reserve(rows * most_ * most_, dev);
        s.packed.reserve(rows * pairs_, dev);
    }

    void transform(int slot, std::vector<double>& charges) {
        auto& s = slots_[slot];
        if (!s.rows) return;
        const auto& ctx = cuest_common::device_context(slot);
        const int* index = reinterpret_cast<const int*>(s.index.data());
        const double one = 1.0, zero = 0.0;
        reserve_batch(slot, (beta_ != 0.0 ? 5 : 2) * size_t(naux_) * naux_ * sizeof(double));
        batches(s, [&](int first, int rows) {
            s.integrals->three_center(s.values.data(), first, rows);
            CHECK_CUBLAS(cublasDgemv(ctx.cublas, CUBLAS_OP_T, lists_->npair, rows, &one, s.values.data(), lists_->npair,
                                     s.density.data(), 1, &zero, s.charges.data() + first, 1));
            if (!pairs_) return;
            cuest_common::gather_columns(s.elements.data(), s.values.data(), index, layout_.expanded, lists_->npair, rows,
                                         ctx.stream);
            const double* p = s.partners.data();
            for (const auto& spin : spins_) {
                // W[mu, P, i] = sum_nu (P|mu nu) C[nu, i], then (P|ij) as [j, P, i]
                const int o = spin.occ, depth = rows * o;
                double* const w = s.half.data();
                for (const auto& g : layout_.groups)
                    CHECK_CUBLAS(cublasDgemmStridedBatched(ctx.cublas, CUBLAS_OP_N, CUBLAS_OP_N, o, rows, g.columns, &one,
                                                           p + g.partners * o, o, 0, s.elements.data() + g.expanded,
                                                           layout_.expanded, g.columns, &zero, w + size_t(g.first) * depth,
                                                           o, depth, g.rows));
                CHECK_CUBLAS(cublasDgemm(ctx.cublas, CUBLAS_OP_N, CUBLAS_OP_T, depth, o, n_, &one, w, depth,
                                         s.orbitals.data() + spin.orbitals, o, &zero, s.square.data(), depth));
                cuest_common::pack_triangle(s.packed.data() + spin.first_pair, s.square.data(), o, pairs_, rows,
                                            ctx.stream);
                p += layout_.partners.size() * o;
            }
            CHECK_CUDA(cudaGetLastError());
            for (int other = 0; other < count_; ++other)
                copy_rows(ctx, {slots_[other].fitted.data() + size_t(first) * width(other), width(other), device(other)},
                          {s.packed.data() + first_pair(other), pairs_, ctx.device_id}, width(other), rows);
        });
        cuest_common::download(ctx, charges.data() + s.first, s.charges.data() + s.first, s.rows);
        CHECK_CUDA(cudaStreamSynchronize(ctx.stream));
        for (auto* buffer : {&s.values, &s.elements, &s.half, &s.square, &s.packed}) *buffer = {};
    }

    static int device(int slot) { return cuest_common::device_context(slot).device_id; }

    /// Solve for the charges and the orbital pairs of this device, and add up the products of the latter.
    void fit(int slot, const std::vector<double>& charges) {
        auto& s = slots_[slot];
        const auto& ctx = cuest_common::device_context(slot);
        const double one = 1.0, zero = 0.0;
        const size_t nq = naux_, columns = width(slot);
        cuest_common::upload(ctx, s.charges.data(), charges.data(), nq);
        solve(ctx, s.factor.data(), naux_, s.charges.data(), 1);
        if (pairs_) {
            double* const y = s.fitted.data();
            double* const products = s.products.reserve(nq * nq, ctx.device_id);
            CHECK_CUDA(cudaMemsetAsync(products, 0, nq * nq * sizeof(double), ctx.stream));
            if (columns) {
                solve(ctx, s.factor.data(), naux_, y, columns);
                CHECK_CUBLAS(cublasDsyrk(ctx.cublas, CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_T, naux_, columns, &one, y,
                                         columns, &zero, products, naux_));
                // A row-major matrix has its lower triangle where cuBLAS has the upper one.
                cuest_common::mirror_lower(products, naux_, ctx.stream);
            }
            if (beta_ != 0.0) {
                DeviceBuffer metric, part;
                double* const w = metric.reserve(nq * nq, ctx.device_id);
                s.integrals->metric(w, 0, naux_, omega_);
                // W as [P, Q]. The solution for a symmetric right-hand side has the rows P.
                solve(ctx, s.factor.data(), naux_, w, naux_);
                const size_t chunk = std::clamp<size_t>((size_t(1) << 27) / nq, 1, std::max<size_t>(columns, 1));
                double* const x = part.reserve(chunk * nq, ctx.device_id);
                for (size_t first = 0; first < columns; first += chunk) {
                    const size_t size = std::min(chunk, columns - first);
                    CHECK_CUBLAS(cublasDgemm(ctx.cublas, CUBLAS_OP_N, CUBLAS_OP_N, size, naux_, naux_, &beta_, y + first,
                                             columns, w, naux_, &zero, x, size));
                    cuest_common::add_scaled(y + first, columns, alpha_, x, size, 1.0, size, naux_, ctx.stream);
                }
                CHECK_CUDA(cudaGetLastError());
                CHECK_CUDA(cudaStreamSynchronize(ctx.stream));
                s.factor = std::move(metric);
                return;
            }
        }
        CHECK_CUDA(cudaStreamSynchronize(ctx.stream));
        s.factor = {};
    }

    void differentiate(int slot) {
        auto& s = slots_[slot];
        const auto& ctx = cuest_common::device_context(slot);
        double* const g = s.gradient.reserve(3 * lists_->natom, ctx.device_id);
        CHECK_CUDA(cudaMemsetAsync(g, 0, 3 * lists_->natom * sizeof(double), ctx.stream));
        if (s.rows) {
            differentiate_metric(slot, g);
            differentiate_integrals(slot, g);
        }
        s.result.resize(3 * lists_->natom);
        cuest_common::download(ctx, s.result.data(), g, s.result.size());
    }

    void differentiate_metric(int slot, double* g) {
        auto& s = slots_[slot];
        const auto& ctx = cuest_common::device_context(slot);
        const int dev = ctx.device_id;
        const size_t nq = naux_, own = s.rows * nq, first = s.first * nq;
        const bool range = beta_ != 0.0 && pairs_;
        DeviceBuffer density, sum, part;
        double* const m = density.reserve(own, dev);
        CHECK_CUDA(cudaMemsetAsync(m, 0, own * sizeof(double), ctx.stream));
        if (pairs_) {
            // The long-range operator needs all rows of the sum.
            const size_t from = range ? 0 : s.first, rows = range ? nq : s.rows;
            double* const p = sum.reserve(rows * nq, dev);
            double* const other = part.reserve(rows * nq, dev);
            CHECK_CUDA(cudaMemsetAsync(p, 0, rows * nq * sizeof(double), ctx.stream));
            for (int o = 0; o < count_; ++o) {
                copy_rows(ctx, {other, nq, dev}, {slots_[o].products.data() + from * nq, nq, device(o)}, nq, rows);
                cuest_common::add_scaled(p, nq, 1.0, other, nq, 1.0, nq, rows, ctx.stream);
            }
            const double* const mine = p + first - from * nq;
            cuest_common::add_scaled(m, nq, 0.0, mine, nq, -scale_ * alpha_, nq, s.rows, ctx.stream);
            if (range) {
                const double one = 1.0, factor = -scale_ * beta_;
                const double* const w = s.factor.data();
                CHECK_CUBLAS(cublasDgemm(ctx.cublas, CUBLAS_OP_T, CUBLAS_OP_N, naux_, s.rows, naux_, &factor, w, naux_,
                                         mine, naux_, &one, m, naux_));
                CHECK_CUBLAS(cublasDgemm(ctx.cublas, CUBLAS_OP_N, CUBLAS_OP_N, naux_, s.rows, naux_, &factor, p, naux_,
                                         w + first, naux_, &one, m, naux_));
                cuest_common::add_scaled(other, nq, 0.0, mine, nq, scale_ * beta_, nq, s.rows, ctx.stream);
                s.integrals->metric_gradient(g, other, s.first, s.rows, omega_);
            }
        }
        const double half = -0.5;
        CHECK_CUBLAS(cublasDger(ctx.cublas, naux_, s.rows, &half, s.charges.data(), 1, s.charges.data() + s.first, 1, m,
                                naux_));
        s.integrals->metric_gradient(g, m, s.first, s.rows, 0.0);
        CHECK_CUDA(cudaStreamSynchronize(ctx.stream));
    }

    void differentiate_integrals(int slot, double* g) {
        auto& s = slots_[slot];
        const auto& ctx = cuest_common::device_context(slot);
        const int* index = reinterpret_cast<const int*>(s.index.data());
        const double one = 1.0, zero = 0.0, factor = 2.0 * scale_ * (beta_ != 0.0 ? 1.0 : alpha_);
        reserve_batch(slot, 0);
        batches(s, [&](int first, int rows) {
            for (int other = 0; other < count_ && pairs_; ++other)
                copy_rows(ctx, {s.packed.data() + first_pair(other), pairs_, ctx.device_id},
                          {slots_[other].fitted.data() + size_t(first) * width(other), width(other), device(other)},
                          width(other), rows);
            const double* p = s.partners.data();
            for (const auto& spin : spins_) {
                // X[mu, P, i] = sum_j C[mu, j] Y[j, P, i], then the density of the stored pairs, sum_i X[mu, P, i] C[nu, i]
                const int o = spin.occ, depth = rows * o;
                double* const x = s.half.data();
                cuest_common::unpack_triangle(s.square.data(), s.packed.data() + spin.first_pair, o, pairs_, rows,
                                              ctx.stream);
                CHECK_CUBLAS(cublasDgemm(ctx.cublas, CUBLAS_OP_N, CUBLAS_OP_N, depth, n_, o, &one, s.square.data(), depth,
                                         s.orbitals.data() + spin.orbitals, o, &zero, x, depth));
                for (const auto& g : layout_.groups)
                    CHECK_CUBLAS(cublasDgemmStridedBatched(
                        ctx.cublas, CUBLAS_OP_T, CUBLAS_OP_N, g.lower, rows, o, &factor, p + g.partners * o, o, 0,
                        x + size_t(g.first) * depth, o, depth, &spin == &spins_.front() ? &zero : &one,
                        s.elements.data() + g.stored, layout_.stored, g.lower, g.rows));
                p += layout_.partners.size() * o;
            }
            cuest_common::combine_density(s.values.data(), lists_->npair, pairs_ ? s.elements.data() : nullptr,
                                          layout_.stored, index + layout_.expanded,
                                          s.density.data(), s.charges.data() + first, rows, ctx.stream);
            CHECK_CUDA(cudaGetLastError());
            s.integrals->three_center_gradient(g, s.values.data(), first, rows);
        });
    }
};
}  // namespace

void cuESTJK::release_integrals() {
    destroy_cuest_objects();
    released_ = true;
}

void cuESTJK::restore_integrals() {
    if (!released_) return;
    released_ = false;
    preiterations();
}

SharedMatrix cuESTJK::shared_gradient(const Matrix& density, const std::vector<SharedMatrix>& occupied, double scale,
                                      bool one_device) {
    const int count = cuest_common::active_device_count(options_);
    const auto code = options_.get_str("CUEST_DF_GRADIENT");
    if (code == "CUEST" || (code == "AUTO" && count == 1 && !one_device)) return nullptr;
    if (!cuest_split::IntegralLists::supports(*primary_, *auxiliary_)) return nullptr;
    const auto start = clock_type::now();
    cuest_split::configure_math(options_);
    // Primitives add up, so this limit is stricter than the one for whole pairs.
    DFGradient work(*primary_, *auxiliary_, 0.01 * pq_threshold_, count);
    const double beta = omega_ != 0.0 ? omega_beta_ : 0.0;
    if (do_K_ && (omega_alpha_ != 0.0 || beta != 0.0))
        work.set_exchange(occupied, scale, omega_alpha_, beta, omega_);
    const auto [fixed, batches] = work.bytes();
    if (least_free(count) < fixed + 2 * std::min<size_t>(batches, 4ULL << 30)) release_integrals();
    if (least_free(count) < fixed) return nullptr;
    cuest_split::enable_peer_access(count);
    const double lists = seconds_since(start);
    // The dispatch counter reports completed J/K builds.
    const int dispatched = cuest_common::last_parallel_slots;
    const bool done = work.compute(density, condition_);
    cuest_common::last_parallel_slots = dispatched;
    if (!done) return nullptr;
    auto gradient = std::make_shared<Matrix>("Coulomb Gradient", primary_->molecule()->natom(), 3);
    work.add_to(*gradient);
    if (bench_) {
        work.print();
        outfile->Printf("    cuEST DF gradient lists %.3f s, %.2f GiB per device, total %.3f s\n", lists, fixed / GIB,
                        seconds_since(start));
    }
    return gradient;
}

}  // namespace psi
#endif
