// SPDX-License-Identifier: LGPL-3.0-only
#include "cuESTJK.h"

#ifdef USING_cuEST
#include "cuESTCommon.h"
#include "cuESTDFBuffers.h"
#include "cuESTDFKernels.h"
#include "cuESTDFLayout.h"
#include "psi4/libmints/matrix.h"
#include "psi4/libmints/mintshelper.h"
#include "psi4/liboptions/liboptions.h"
#include "psi4/libpsi4util/PsiOutStream.h"
#include "psi4/psi4-dec.h"

#include <algorithm>
#include <limits>
#include <chrono>
#include <cmath>

namespace psi {

using cuest_common::ScopedCudaDevice;
using cuest_common::WorkspacePtr;
using cuest_split::seconds_since;

namespace {
constexpr double GIB = 1073741824.0;

/// Let every device write to the others over NVLink or PCIe. Without peer access
/// CUDA stages these copies through host memory. Returns false if any pair must.
bool enable_peer_access(int count) {
    bool direct = true;
    for (int slot = 0; slot < count; ++slot) {
        const int device = cuest_common::device_context(slot).device_id;
        ScopedCudaDevice guard(device);
        for (int other = 0; other < count; ++other) {
            const int peer = cuest_common::device_context(other).device_id;
            if (peer == device) continue;
            int supported = 0;
            CHECK_CUDA(cudaDeviceCanAccessPeer(&supported, device, peer));
            if (supported) {
                const auto status = cudaDeviceEnablePeerAccess(peer, 0);
                supported = status == cudaSuccess || status == cudaErrorPeerAccessAlreadyEnabled;
                // Staged copies still work, so do not leave the error for a later check.
                if (status != cudaSuccess) cudaGetLastError();
            }
            direct = direct && supported;
        }
    }
    return direct;
}

/// Shell pairs that cuEST keeps. Its overlap is exactly zero for the pairs that its pair list leaves out.
cuest_split::ShellMask significant_shell_pairs(std::shared_ptr<BasisSet> basis) {
    const auto overlap = MintsHelper(basis).ao_overlap();
    const int nshell = basis->nshell();
    cuest_split::ShellMask keep(size_t(nshell) * nshell);
#pragma omp parallel for schedule(dynamic)
    for (int p = 0; p < nshell; ++p) {
        const auto& row = basis->shell(p);
        for (int q = 0; q < nshell; ++q) {
            const auto& column = basis->shell(q);
            // Functions on one center can be orthogonal without being screened.
            bool found = row.ncenter() == column.ncenter();
            for (int i = 0; i < row.nfunction() && !found; ++i)
                for (int j = 0; j < column.nfunction() && !found; ++j)
                    found = overlap->get(row.function_index() + i, column.function_index() + j) != 0.0;
            keep[size_t(p) * nshell + q] = found;
        }
    }
    for (int p = 0; p < nshell; ++p)
        for (int q = 0; q < p; ++q) {
            auto &lower = keep[size_t(p) * nshell + q], &upper = keep[size_t(q) * nshell + p];
            lower = upper = lower || upper;
        }
    return keep;
}
}  // namespace

/// Fitted integrals B[Q, mu, nu] of the significant orbital pairs, divided over the devices by Q. The symmetric
/// inverse square root of the metric is unique, so every device can transform a different part of the orbital pairs
/// and send the fitted rows to their owners.
struct cuESTJK::DFBlocks {
    using DFBuffer = cuest_split::DeviceBuffer;
    using PinnedMatrix = cuest_split::PinnedBuffer;
    using Group = cuest_split::ScreenedLayout::Group;

    /// The factors of one device in the order [Q, row, column] for every group
    struct Factors {
        std::vector<DFBuffer> chunks;
        std::vector<double*> group;
    };

    struct DFShard {
        int first, rows;
        Factors coulomb, weighted;
        DFBuffer index, d, j, k, packed_d, packed_j, charges, cl, cr, packed_cl, packed_cr, wl, wr;
        PinnedMatrix host_j, host_k;
        double plan = 0.0, transform = 0.0, distribute = 0.0;
        int calls = 0;
        const int* elements() const { return reinterpret_cast<const int*>(index.data()); }
    };

    using Tile = cuest_split::IntegralTask::Block;

    cuest_split::ScreenedLayout layout;
    std::vector<cuest_split::IntegralTask> tasks;
    std::vector<DFShard> shards;
    PinnedMatrix density, left, right;
    size_t tile_bytes;
    double exchange_scale;

    size_t factor_bytes() const { return layout.elements * shards.front().rows * sizeof(double); }
    size_t available(int sharing) const;
    void upload_index();
    double held(const std::vector<size_t>& ready, int region) const;
    double estimate(size_t free, size_t reserve, int naux, int copies) const;
    bool choose_layout(std::shared_ptr<BasisSet> basis, size_t free, size_t reserve, int naux, int copies, int least_rounds);
    void fit(std::shared_ptr<BasisSet> primary, std::shared_ptr<BasisSet> auxiliary, cuest_split::Exchange exchange,
             double threshold, double condition, bool weighted, size_t tile_limit, int sharing);
    void transform(int slot, const cuest_split::DFPlan& plan, const cuest_split::IntegralTask& task, int naux,
                   bool weighted, size_t tile_limit, int sharing);
    void fill(Factors DFShard::*part);
    void enqueue(int slot, int occ, bool symmetric, bool build_j, bool build_k);
    void finish(double* j, double* k);
};

std::vector<int> cuESTJK::df_block_sizes() const {
    std::vector<int> sizes;
    if (blocks_)
        for (const auto& s : blocks_->shards) sizes.push_back(s.rows);
    return sizes;
}

size_t cuESTJK::df_stored_pairs() const { return blocks_ ? blocks_->layout.elements : 0; }

bool cuESTJK::initialize_df_blocks(int count) {
    if (!auxiliary_ || auxiliary_->nbf() < 2) return false;
    const int n = primary_->nbf(), nq = auxiliary_->nbf();
    const int mb = options_.get_int("CUEST_DF_BLOCK_MB");
    if (mb < 0) throw PSIEXCEPTION("CUEST_DF_BLOCK_MB must be nonnegative");
    if (size_t(n) * n > std::numeric_limits<int>::max()) return false;
    count = std::min(count, nq);
    // HF carries beta = 1 with omega = 0, where the long-range operator vanishes.
    const bool range = do_K_ && omega_beta_ != 0.0 && omega_ != 0.0;
    const auto start = std::chrono::steady_clock::now();
    auto blocks = std::make_shared<DFBlocks>();
    blocks->exchange_scale = range ? 1.0 : omega_alpha_;
    for (int slot = 0, first = 0; slot < count; ++slot) {
        auto& s = blocks->shards.emplace_back();
        s.first = first;
        s.rows = nq / count + (slot < nq % count);
        first += s.rows;
    }

    const int sharing = cuest_common::slots_on_device(count);
    size_t free, total;
    CHECK_CUDA(cudaMemGetInfo(&free, &total));
    free = blocks->available(sharing);
    // Leave room for J, K, the half-transformed integrals, XC and the rest of the wavefunction.
    const size_t reserve = total / (10 * sharing);
    const int copies = 1 + int(range && do_J_);
    if (!blocks->choose_layout(primary_, free, reserve, nq, copies, mb ? 2 : 1)) {
        outfile->Printf("    cuEST DF factors need %.1f GiB per device, but only %.1f GiB are available.\n",
                        copies * blocks->factor_bytes() / GIB, (free - std::min(free, reserve)) / GIB);
        return false;
    }
    const double layout_seconds = seconds_since(start);

    const bool direct_copies = enable_peer_access(count);
    // The dispatch counter reports completed J/K builds, not initialization.
    const int dispatched = cuest_common::last_parallel_slots;
    blocks->upload_index();
    const size_t tile_limit = size_t(mb) << 20;
    // A zero exchange fraction in a cached plan cannot be undone by the unweighted MO request. Use unit Coulomb
    // factors and apply the functional fraction only in the K GEMM.
    if (do_J_ || !range)
        blocks->fit(primary_, auxiliary_, {1.0, 0.0, 0.0}, pq_threshold_, condition_, false, tile_limit, sharing);
    if (range)
        blocks->fit(primary_, auxiliary_, {omega_alpha_, omega_beta_, omega_}, pq_threshold_, condition_, true,
                    tile_limit, sharing);
    cuest_common::last_parallel_slots = dispatched;
    blocks->tile_bytes = mb ? tile_limit : std::clamp<size_t>(blocks->available(sharing) / 4, 256ULL << 20, 4ULL << 30);
    if (bench_) {
        for (int slot = 0; slot < count; ++slot) {
            const auto& s = blocks->shards[slot];
            outfile->Printf("    cuEST DF setup slot %d plan %.6f s, transform %.6f s (%d calls), distribute %.6f s\n",
                            slot, s.plan, s.transform, s.calls, s.distribute);
        }
        outfile->Printf("    cuEST DF setup copies between devices %s\n", direct_copies ? "direct" : "staged");
        outfile->Printf("    cuEST DF setup layout %.6f s, %zu integral plans, total %.6f s\n", layout_seconds,
                        copies * blocks->tasks.size(), seconds_since(start));
    }
    if (print_) {
        outfile->Printf("    cuEST DF factors: %.1f%% of the orbital pairs in %zu groups, %.2f GiB per device\n",
                        100.0 * blocks->layout.elements / (double(n) * n), blocks->layout.groups.size(),
                        copies * blocks->factor_bytes() / GIB);
        for (int slot = 0; slot < count; ++slot) {
            const auto& s = blocks->shards[slot];
            outfile->Printf("    cuEST DF slot %d owns fitted Q [%d, %d) of %d\n", slot, s.first, s.first + s.rows, nq);
        }
    }
    blocks_ = std::move(blocks);
    return true;
}

/// Free bytes on the fullest device for each of the slots that share it
size_t cuESTJK::DFBlocks::available(int sharing) const {
    size_t least = std::numeric_limits<size_t>::max();
    for (size_t slot = 0; slot < shards.size(); ++slot) {
        size_t free, total;
        ScopedCudaDevice guard(cuest_common::device_context(slot).device_id);
        CHECK_CUDA(cudaMemGetInfo(&free, &total));
        least = std::min(least, free / sharing);
    }
    return least;
}

/// Send every device the location of the stored pairs in an n x n matrix, then the partners of all groups.
void cuESTJK::DFBlocks::upload_index() {
    std::vector<int> index(layout.elements + layout.partners.size());
#pragma omp parallel for schedule(dynamic)
    for (size_t g = 0; g < layout.groups.size(); ++g) {
        const auto& group = layout.groups[g];
        size_t at = group.elements;
        for (int r = 0; r < group.rows; ++r)
            for (int c = 0; c < group.columns; ++c)
                index[at++] = layout.ao[group.first + r] * layout.nbf + layout.ao[layout.partners[group.partners + c]];
    }
    for (size_t c = 0; c < layout.partners.size(); ++c) index[layout.elements + c] = layout.ao[layout.partners[c]];
    for (size_t slot = 0; slot < shards.size(); ++slot) {
        const int device = cuest_common::device_context(slot).device_id;
        ScopedCudaDevice guard(device);
        CHECK_CUDA(cudaMemcpy(shards[slot].index.reserve((index.size() + 1) / 2, device), index.data(),
                              index.size() * sizeof(int), cudaMemcpyHostToDevice));
    }
}

/// Seconds that the setup would take on H200s with the current layout and tasks, or infinity if a device would run
/// out of memory. Every round gives each device one integral plan.
double cuESTJK::DFBlocks::estimate(size_t free, size_t reserve, int naux, int copies) const {
    constexpr double NEVER = std::numeric_limits<double>::infinity();
    const size_t count = shards.size();
    const double factors = factor_bytes(), metric = 8.0 * naux * naux;
    if (copies * factors + reserve > free) return NEVER;
    std::vector<size_t> ready(layout.regions);
    for (const auto& group : layout.groups) ready[group.region] = group.elements + group.size();
    double seconds = 0.0;
    for (size_t t = 0; t < tasks.size(); t += count) {
        // cuEST holds 1.3 times the unique pairs in a plan and needs as much again to build it. The
        // factorization of the metric takes the memory of six matrices.
        double pairs = 0.0;
        size_t last = 0;
        for (size_t i = t; i < std::min(t + count, tasks.size()); ++i) {
            pairs = std::max(pairs, 8.0 * naux * tasks[i].pairs);
            last = std::max<size_t>(last, tasks[i].region);
        }
        const double before = (copies - 1) * factors + (t ? held(ready, tasks[t - 1].region) : 0.0);
        const double after = (copies - 1) * factors + held(ready, last);
        const double build = std::max(1.25 * pairs, 6.0 * metric), use = 0.65 * pairs + 0.25 * reserve;
        if (std::max(before + build, after + use) > free) return NEVER;
        seconds += 4.6 * std::pow(naux / 18560.0, 2.65) + 5.5e-6 * naux * pairs / GIB;
    }
    return seconds;
}

/// Bytes on one device for the groups of the regions up to ``region``
double cuESTJK::DFBlocks::held(const std::vector<size_t>& ready, int region) const {
    size_t elements = 0;
    for (int r = 0; r <= region; ++r) elements = std::max(elements, ready[r]);
    return double(elements) * shards.front().rows * sizeof(double);
}

/// Find the layout and the fewest integral plans that fit. Every plan repeats the factorization of the metric.
bool cuESTJK::DFBlocks::choose_layout(std::shared_ptr<BasisSet> basis, size_t free, size_t reserve, int naux, int copies,
                                      int least_rounds) {
    constexpr int MAX_ROUNDS = 8;
    const int count = shards.size();
    const auto significant = significant_shell_pairs(basis);
    // Large groups contract faster. Small ones waste less memory.
    for (const double padding : {0.25, 0.1, 0.03}) {
        double best = std::numeric_limits<double>::infinity();
        cuest_split::ScreenedLayout best_layout;
        std::vector<cuest_split::IntegralTask> best_tasks;
        const auto attempt = [&](int regions, double taper, bool single) {
            // Later rounds find less free memory.
            std::vector<double> fractions(regions);
            for (int r = 0; r < regions; ++r) fractions[r] = std::pow(taper, r / count);
            layout = cuest_split::make_screened_layout(
                *basis, significant, cuest_split::divide_atoms(*basis, fractions), padding);
            tasks = cuest_split::make_integral_tasks(*basis, significant, layout, single);
            const double seconds = estimate(free, reserve, naux, copies);
            if (seconds < best) {
                best = seconds;
                best_layout = layout;
                best_tasks = tasks;
            }
        };
        for (int rounds = least_rounds; rounds <= MAX_ROUNDS && !std::isfinite(best); ++rounds) {
            // One plan for each region covers its pairs with all earlier regions.
            attempt(rounds * count, 1.0, false);
            // Without room for the factors, no choice of plans can help.
            if (rounds == least_rounds && copies * double(factor_bytes()) + reserve > free) break;
            if (rounds > 1) attempt(rounds * count, 0.6, false);
            // In a compact molecule every region is close to all others. Plans for two regions are smaller.
            int regions = 3;
            while ((regions + 1) * regions / 2 <= rounds * count) ++regions;
            if (regions * (regions - 1) / 2 > (rounds - 1) * count) attempt(regions, 1.0, true);
        }
        if (std::isfinite(best)) {
            layout = std::move(best_layout);
            tasks = std::move(best_tasks);
            return true;
        }
    }
    return false;
}

// cuEST cannot divide an integral plan, but it can build one for some of the shells. Every device works on a
// different task. A round of tasks finishes some regions, so their factors and the remaining plans share the memory.
void cuESTJK::DFBlocks::fit(std::shared_ptr<BasisSet> primary, std::shared_ptr<BasisSet> auxiliary,
                            cuest_split::Exchange exchange, double threshold, double condition, bool weighted,
                            size_t tile_limit, int sharing) {
    const size_t count = shards.size();
    const auto part = weighted ? &DFShard::weighted : &DFShard::coulomb;
    for (auto& s : shards) (s.*part).group.resize(layout.groups.size());
    size_t reserved = 0;
    for (size_t first = 0; first < tasks.size(); first += count) {
        const int active = std::min(count, tasks.size() - first);
        std::vector<std::shared_ptr<cuest_split::DFPlan>> plans(active);
        cuest_common::parallel_slots(active, [&](int slot) {
            const auto begin = std::chrono::steady_clock::now();
            const auto pairs = cuest_split::make_sub_pairs(primary, threshold, slot, tasks[first + slot].shells);
            plans[slot] = cuest_split::make_df(pairs, auxiliary, exchange, condition);
            shards[slot].plan += seconds_since(begin);
        });
        // Every destination must exist before the first device starts sending.
        size_t last = reserved;
        while (last < layout.groups.size() && layout.groups[last].region <= tasks[first + active - 1].region) ++last;
        if (last > reserved) {
            const auto &front = layout.groups[reserved], &back = layout.groups[last - 1];
            const size_t elements = back.elements + back.size() - front.elements;
            for (size_t slot = 0; slot < count; ++slot) {
                auto& s = shards[slot];
                auto& factors = s.*part;
                double* data = factors.chunks.emplace_back().reserve(elements * s.rows,
                                                                     cuest_common::device_context(slot).device_id);
                for (size_t g = reserved; g < last; ++g)
                    factors.group[g] = data + (layout.groups[g].elements - front.elements) * s.rows;
            }
            reserved = last;
        }
        cuest_common::parallel_slots(active, [&](int slot) {
            transform(slot, *plans[slot], tasks[first + slot], auxiliary->nbf(), weighted, tile_limit, sharing);
            plans[slot].reset();
        });
    }
    fill(part);
}

// Transform tiles for all fitted rows, then send the rows to their owners.
void cuESTJK::DFBlocks::transform(int slot, const cuest_split::DFPlan& plan, const cuest_split::IntegralTask& task,
                                  int naux, bool weighted, size_t tile_limit, int sharing) {
    const auto start = std::chrono::steady_clock::now();
    double distribute = 0.0;
    const auto& src = cuest_common::device_context(slot);
    ScopedCudaDevice guard(src.device_id);
    const auto& primary = *plan.pairs->primary;

    // Functions of the plan. Atoms without a selected shell hold one tight function.
    size_t n = 0;
    std::vector<int> position(layout.nbf, -1);
    {
        auto next = task.shells.begin();
        for (int atom = 0; atom < primary.molecule()->natom(); ++atom) {
            const size_t before = n;
            for (; next != task.shells.end() && primary.shell(*next).ncenter() == atom; ++next)
                for (int f = 0; f < primary.shell(*next).nfunction(); ++f)
                    position[primary.shell(*next).function_index() + f] = n++;
            if (n == before) ++n;
        }
    }

    // Rows of the identity as coefficients expose the fitted integrals through cuEST's public MO API.
    DFBuffer identity, coefficients, selection, stage;
    {
        std::vector<double> unit(n * n);
        for (size_t i = 0; i < n; ++i) unit[i * n + i] = 1.0;
        CHECK_CUDA(cudaMemcpy(identity.reserve(n * n, src.device_id), unit.data(), n * n * sizeof(double),
                              cudaMemcpyHostToDevice));
    }
    size_t free, total;
    CHECK_CUDA(cudaMemGetInfo(&free, &total));
    free /= sharing;
    const size_t limit = (tile_limit ? std::min(tile_limit, free / 2) : free / 2) / sizeof(double);
    const auto elements_of = [&](const Tile& t) { return size_t(naux) * t.rows * t.columns; };
    std::vector<Tile> work;
    for (auto block : task.blocks) {
        const int rows = std::clamp<size_t>(limit / (size_t(naux) * block.columns), 1, block.rows);
        for (int r = 0; r < block.rows; r += rows)
            work.push_back({block.group, r, std::min(rows, block.rows - r), block.first_column, block.columns});
    }
    struct Batch {
        size_t first, last, left = 0, right = 0, elements = 0;
    };
    const auto make_batch = [&](size_t first, size_t last) {
        Batch b{first, last};
        for (size_t t = first; t < last; ++t) {
            b.left += work[t].rows;
            b.right += work[t].columns;
            b.elements += elements_of(work[t]);
        }
        return b;
    };
    // One cuEST call transforms every tile that fits in the staging buffer.
    std::vector<Batch> batches;
    for (size_t first = 0, last = 0; first < work.size(); first = last) {
        size_t elements = 0;
        for (; last < work.size(); ++last) {
            elements += elements_of(work[last]) + (work[last].rows + work[last].columns) * n;
            if (last > first && elements > limit) break;
        }
        batches.push_back(make_batch(first, last));
    }
    std::reverse(batches.begin(), batches.end());
    size_t largest_rows = 0, largest_output = 0;
    for (const auto& b : batches) {
        largest_rows = std::max(largest_rows, b.left + b.right);
        largest_output = std::max(largest_output, b.elements);
    }
    double* const left = coefficients.reserve(largest_rows * n, src.device_id);
    int* const selected = reinterpret_cast<int*>(selection.reserve((largest_rows + 1) / 2, src.device_id));
    double* const out = stage.reserve(largest_output, src.device_id);

    cuestDFMOIntegralsComputeParameters_t params{};
    CHECK_CUEST(cuestParametersCreate(CUEST_DFMOINTEGRALSCOMPUTE_PARAMETERS, &params));
    auto release = [](void* p) { cuestParametersDestroy(CUEST_DFMOINTEGRALSCOMPUTE_PARAMETERS, p); };
    std::unique_ptr<void, decltype(release)> param_guard(params, release);
    auto op = weighted ? CUEST_DFMOINTEGRALSCOMPUTE_PARAMETERS_OPERATOR_WEIGHTING_FULL
                       : CUEST_DFMOINTEGRALSCOMPUTE_PARAMETERS_OPERATOR_WEIGHTING_NONE;
    CHECK_CUEST(cuestParametersConfigure(CUEST_DFMOINTEGRALSCOMPUTE_PARAMETERS, params,
        CUEST_DFMOINTEGRALSCOMPUTE_PARAMETERS_OPERATOR_WEIGHTING, &op, sizeof(op)));
    CHECK_CUDA(cudaMemGetInfo(&free, &total));
    free /= sharing;
    // A small workspace forces repeated transformations even with a single output batch.
    cuestWorkspaceDescriptor_t variable{0, std::min<size_t>(free / 4, 8ULL << 30)};
    WorkspacePtr scratch;
    // A failure must not release buffers while copies to a peer are in flight.
    struct Drain {
        cudaStream_t stream;
        ~Drain() { cudaStreamSynchronize(stream); }
    } drain{src.stream};
    while (!batches.empty()) {
        const auto batch = batches.back();
        batches.pop_back();
        std::vector<uint64_t> rows, columns;
        std::vector<int> functions;
        for (size_t t = batch.first; t < batch.last; ++t) {
            const auto& tile = work[t];
            rows.push_back(tile.rows);
            columns.push_back(tile.columns);
            const int first = layout.groups[tile.group].first + tile.first_row;
            for (int r = 0; r < tile.rows; ++r) functions.push_back(position[layout.ao[first + r]]);
        }
        for (size_t t = batch.first; t < batch.last; ++t) {
            const size_t first = layout.groups[work[t].group].partners + work[t].first_column;
            for (int c = 0; c < work[t].columns; ++c)
                functions.push_back(position[layout.ao[layout.partners[first + c]]]);
        }
        CHECK_CUDA(cudaMemcpy(selected, functions.data(), functions.size() * sizeof(int), cudaMemcpyHostToDevice));
        cuest_common::gather_rows(left, identity.data(), selected, functions.size(), n, src.stream);
        CHECK_CUDA(cudaGetLastError());
        CHECK_CUDA(cudaStreamSynchronize(src.stream));
        double* const right = left + batch.left * n;
        cuestWorkspaceDescriptor_t desc{};
        CHECK_CUEST(cuestDFMOIntegralsComputeWorkspaceQuery(src.cuest, plan.plan, params, &variable, &desc, rows.size(),
                                                            rows.data(), columns.data(), left, right, out));
        if (desc.deviceBufferSizeInBytes > free && batch.last - batch.first > 1) {
            const size_t middle = (batch.first + batch.last) / 2;
            batches.push_back(make_batch(middle, batch.last));
            batches.push_back(make_batch(batch.first, middle));
            continue;
        }
        if (!scratch || desc.deviceBufferSizeInBytes > scratch->deviceBufferSizeInBytes ||
            desc.hostBufferSizeInBytes > scratch->hostBufferSizeInBytes) {
            scratch.reset();
            scratch = cuest_common::allocateWorkspaceSafe(desc);
        }
        CHECK_CUEST(cuestDFMOIntegralsCompute(src.cuest, plan.plan, params, &variable, scratch.get(), rows.size(),
                                               rows.data(), columns.data(), left, right, out));
        CHECK_CUDA(cudaStreamSynchronize(src.stream));
        ++shards[slot].calls;
        const auto transformed = std::chrono::steady_clock::now();
        const double* tensor = out;
        for (size_t t = batch.first; t < batch.last; ++t) {
            const auto& tile = work[t];
            const auto& group = layout.groups[tile.group];
            const size_t bytes = tile.columns * sizeof(double), pitch = group.columns * sizeof(double);
            for (size_t i = 0; i < shards.size(); ++i) {
                auto& s = shards[i];
                const int dest = cuest_common::device_context(i).device_id;
                auto* dst = (weighted ? s.weighted : s.coulomb).group[tile.group] +
                            size_t(tile.first_row) * group.columns + tile.first_column;
                auto* from = const_cast<double*>(tensor + size_t(s.first) * tile.rows * tile.columns);
                const auto src_ptr = make_cudaPitchedPtr(from, bytes, bytes, tile.rows);
                const auto dst_ptr = make_cudaPitchedPtr(dst, pitch, pitch, group.rows);
                const auto extent = make_cudaExtent(bytes, tile.rows, s.rows);
                if (dest == src.device_id) {
                    cudaMemcpy3DParms copy{};
                    copy.srcPtr = src_ptr;
                    copy.dstPtr = dst_ptr;
                    copy.extent = extent;
                    copy.kind = cudaMemcpyDeviceToDevice;
                    CHECK_CUDA(cudaMemcpy3DAsync(&copy, src.stream));
                } else {
                    cudaMemcpy3DPeerParms copy{};
                    copy.srcDevice = src.device_id;
                    copy.dstDevice = dest;
                    copy.srcPtr = src_ptr;
                    copy.dstPtr = dst_ptr;
                    copy.extent = extent;
                    CHECK_CUDA(cudaMemcpy3DPeerAsync(&copy, src.stream));
                }
            }
            tensor += elements_of(tile);
        }
        CHECK_CUDA(cudaStreamSynchronize(src.stream));
        distribute += seconds_since(transformed);
    }
    shards[slot].distribute += distribute;
    shards[slot].transform += seconds_since(start) - distribute;
}

// Every group received only its partners up to its own last row. Copy the others from the later groups.
void cuESTJK::DFBlocks::fill(Factors DFShard::*part) {
    const size_t n = layout.nbf, ngroup = layout.groups.size();
    // first, columns, owner, position and partners, as ScreenedBlocks describes them
    std::vector<int> table(2 * ngroup + 1 + n + ngroup * n + layout.partners.size(), -1);
    const size_t columns = ngroup + 1, owner = columns + ngroup, position = owner + n, partners = position + ngroup * n;
    for (size_t g = 0; g < ngroup; ++g) {
        const auto& group = layout.groups[g];
        table[g] = group.first;
        table[columns + g] = group.columns;
        for (int r = 0; r < group.rows; ++r) table[owner + group.first + r] = g;
        for (int c = 0; c < group.columns; ++c) table[position + g * n + layout.partners[group.partners + c]] = c;
    }
    table[ngroup] = n;
    std::copy(layout.partners.begin(), layout.partners.end(), table.begin() + partners);
    std::vector<DFBuffer> tables(shards.size()), pointers(shards.size());
    for (size_t slot = 0; slot < shards.size(); ++slot) {
        const auto& ctx = cuest_common::device_context(slot);
        ScopedCudaDevice guard(ctx.device_id);
        const auto& s = shards[slot];
        const auto& data = (s.*part).group;
        static_assert(sizeof(double*) == sizeof(double));
        const int* t = reinterpret_cast<int*>(tables[slot].reserve((table.size() + 1) / 2, ctx.device_id));
        CHECK_CUDA(cudaMemcpy(tables[slot].data(), table.data(), table.size() * sizeof(int), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(pointers[slot].reserve(ngroup, ctx.device_id), data.data(), ngroup * sizeof(double*),
                              cudaMemcpyHostToDevice));
        const cuest_common::ScreenedBlocks view{reinterpret_cast<double* const*>(pointers[slot].data()),
                                                t, t + columns, t + owner, t + position, int(n)};
        for (size_t g = 0; g < ngroup; ++g) {
            const auto& group = layout.groups[g];
            const int missing = group.columns - group.lower;
            if (missing)
                cuest_common::fill_upper(view, g, group.rows, group.lower, t + partners + group.partners + group.lower,
                                         missing, s.rows, ctx.stream);
        }
        CHECK_CUDA(cudaGetLastError());
    }
    for (size_t slot = 0; slot < shards.size(); ++slot) {
        const auto& ctx = cuest_common::device_context(slot);
        ScopedCudaDevice guard(ctx.device_id);
        CHECK_CUDA(cudaStreamSynchronize(ctx.stream));
    }
}

// Queue every device before waiting for any device. All transfers use pinned
// host memory and the slot stream, so no per-iteration CPU thread pool is needed.
void cuESTJK::DFBlocks::enqueue(int slot, int occ, bool symmetric, bool build_j, bool build_k) {
    const auto& ctx = cuest_common::device_context(slot);
    const int dev = ctx.device_id;
    ScopedCudaDevice guard(dev);
    auto& s = shards[slot];
    const int n = layout.nbf, nn = n * n;
    const double one = 1.0, zero = 0.0;
    const size_t bytes = sizeof(double) * nn;
    auto upload = [&](DFBuffer& buffer, const double* host, size_t elements) {
        double* dst = buffer.reserve(elements, dev);
        CHECK_CUDA(cudaMemcpyAsync(dst, host, elements * sizeof(double), cudaMemcpyHostToDevice, ctx.stream));
        return dst;
    };
    if (build_j) {
        // View a group as a column-major (row column) x Q matrix.
        const double* d = upload(s.d, density.ptr.get(), nn);
        double* pd = s.packed_d.reserve(layout.elements, dev);
        double* pj = s.packed_j.reserve(layout.elements, dev);
        double* v = s.charges.reserve(s.rows, dev);
        double* j = s.j.reserve(nn, dev);
        cuest_common::gather(pd, d, s.elements(), layout.elements, ctx.stream);
        CHECK_CUDA(cudaMemsetAsync(v, 0, s.rows * sizeof(double), ctx.stream));
        CHECK_CUDA(cudaMemsetAsync(j, 0, bytes, ctx.stream));
        for (size_t g = 0; g < layout.groups.size(); ++g) {
            const int size = layout.groups[g].size();
            CHECK_CUBLAS(cublasDgemv(ctx.cublas, CUBLAS_OP_T, size, s.rows, &one, s.coulomb.group[g], size,
                                     pd + layout.groups[g].elements, 1, &one, v, 1));
        }
        for (size_t g = 0; g < layout.groups.size(); ++g) {
            const int size = layout.groups[g].size();
            CHECK_CUBLAS(cublasDgemv(ctx.cublas, CUBLAS_OP_N, size, s.rows, &one, s.coulomb.group[g], size, v, 1, &zero,
                                     pj + layout.groups[g].elements, 1));
        }
        cuest_common::scatter(j, pj, s.elements(), layout.elements, ctx.stream);
        CHECK_CUDA(cudaMemcpyAsync(s.host_j.reserve(nn), j, bytes, cudaMemcpyDeviceToHost, ctx.stream));
    }
    if (!build_k) return;
    double* k = s.k.reserve(nn, dev);
    if (occ == 0) {
        CHECK_CUDA(cudaMemsetAsync(k, 0, bytes, ctx.stream));
    } else {
        const size_t nc = size_t(n) * occ, partners = layout.partners.size();
        const int tile = std::clamp<size_t>(tile_bytes / (nc * sizeof(double)), 1,
                                            std::min(s.rows, std::numeric_limits<int>::max() / occ));
        // Coefficients of the partners of every group, one group after the other
        const auto gather = [&](DFBuffer& full, DFBuffer& packed, const double* host) {
            const double* c = upload(full, host, nc);
            double* p = packed.reserve(partners * occ, dev);
            cuest_common::gather_rows(p, c, s.elements() + layout.elements, partners, occ, ctx.stream);
            return p;
        };
        const double* cl = gather(s.cl, s.packed_cl, left.ptr.get());
        const double* cr = symmetric ? cl : gather(s.cr, s.packed_cr, right.ptr.get());
        double* wl = s.wl.reserve(tile * nc, dev);
        double* wr = symmetric ? wl : s.wr.reserve(tile * nc, dev);
        const auto& factors = s.weighted.group.empty() ? s.coulomb : s.weighted;
        for (int q = 0; q < s.rows; q += tile) {
            const int batch = std::min(tile, s.rows - q), depth = batch * occ;
            // One GEMM per orbital basis function gives W[mu, Q, i], so a single product sums over both Q and i.
            const auto transform = [&](const double* c, double* w) {
                for (size_t g = 0; g < layout.groups.size(); ++g) {
                    const auto& group = layout.groups[g];
                    CHECK_CUBLAS(cublasDgemmStridedBatched(
                        ctx.cublas, CUBLAS_OP_N, CUBLAS_OP_N, occ, batch, group.columns, &one,
                        c + group.partners * occ, occ, 0, factors.group[g] + q * group.size(), group.size(),
                        group.columns, &zero, w + size_t(group.first) * depth, occ, depth, group.rows));
                }
            };
            transform(cl, wl);
            if (!symmetric) transform(cr, wr);
            // Only K carries the exchange fraction. Range-separated B already includes it.
            if (symmetric) {
                // The column-major upper triangle is the row-major lower triangle.
                CHECK_CUBLAS(cublasDsyrk(ctx.cublas, CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_T, n, depth, &exchange_scale,
                                         wl, depth, q ? &one : &zero, k, n));
            } else {
                // Transposed for the row-major output
                CHECK_CUBLAS(cublasDgemm(ctx.cublas, CUBLAS_OP_T, CUBLAS_OP_N, n, n, depth, &exchange_scale, wr, depth,
                                         wl, depth, q ? &one : &zero, k, n));
            }
        }
        if (symmetric) cuest_common::mirror_lower(k, n, ctx.stream);
    }
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaMemcpyAsync(s.host_k.reserve(nn), k, bytes, cudaMemcpyDeviceToHost, ctx.stream));
}

void cuESTJK::DFBlocks::finish(double* j, double* k) {
    for (size_t slot = 0; slot < shards.size(); ++slot) {
        const auto& ctx = cuest_common::device_context(slot);
        ScopedCudaDevice guard(ctx.device_id);
        CHECK_CUDA(cudaStreamSynchronize(ctx.stream));
    }
    const size_t n = layout.nbf;
#pragma omp parallel for schedule(static)
    for (size_t row = 0; row < n; ++row) {
        const auto sum = [&](PinnedMatrix DFShard::*part, size_t column) {
            double value = 0.0;
            for (const auto& shard : shards) value += (shard.*part).ptr.get()[row * n + column];
            return value;
        };
        if (j)
            for (size_t column = 0; column < n; ++column) j[row * n + column] = sum(&DFShard::host_j, column);
        // K comes in the order of the groups.
        if (k)
            for (size_t column = 0; column < n; ++column)
                k[layout.ao[row] * n + layout.ao[column]] = sum(&DFShard::host_k, column);
    }
}

void cuESTJK::compute_df_blocks() {
    auto& b = *blocks_;
    const size_t n = b.layout.nbf;
    for (size_t i = 0; i < D_ao_.size(); ++i) {
        const int occ = C_left_ao_[i]->ncol();
        if (do_J_) std::copy_n(D_ao_[i]->get_pointer(), n * n, b.density.reserve(n * n));
        if (do_K_ && occ) {
            std::copy_n(C_left_ao_[i]->get_pointer(), n * occ, b.left.reserve(n * occ));
            if (!lr_symmetric_) std::copy_n(C_right_ao_[i]->get_pointer(), n * occ, b.right.reserve(n * occ));
        }
        try {
            for (size_t slot = 0; slot < b.shards.size(); ++slot)
                b.enqueue(slot, occ, lr_symmetric_, do_J_, do_K_);
            run_host_task();
            b.finish(do_J_ ? J_ao_[i]->get_pointer() : nullptr, do_K_ ? K_ao_[i]->get_pointer() : nullptr);
        } catch (...) {
            // Pinned buffers may still be in flight if a later device failed.
            for (size_t slot = 0; slot < b.shards.size(); ++slot) {
                const auto& ctx = cuest_common::device_context(slot);
                ScopedCudaDevice guard(ctx.device_id, std::nothrow);
                cudaStreamSynchronize(ctx.stream);
            }
            throw;
        }
        cuest_common::last_parallel_slots = b.shards.size();
    }
}

}  // namespace psi
#endif
