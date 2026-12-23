// SPDX-License-Identifier: LGPL-3.0-only
#include "cuESTJK.h"

#ifdef USING_cuEST
#include "cuESTCommon.h"
#include "cuESTDFKernels.h"
#include "psi4/libmints/matrix.h"
#include "psi4/liboptions/liboptions.h"
#include "psi4/libpsi4util/PsiOutStream.h"
#include "psi4/psi4-dec.h"

#include <algorithm>
#include <limits>
#include <chrono>

namespace psi {

using cuest_common::ScopedCudaDevice;
using cuest_common::WorkspacePtr;

namespace {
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
}  // namespace

struct cuESTJK::DFBlocks {
    // Retain allocations across SCF iterations, including when the number of
    // occupied columns changes between the initial guess and the converged density.
    struct DFBuffer {
        WorkspacePtr storage;
        double* data() const { return reinterpret_cast<double*>(storage->deviceBuffer); }
        double* reserve(size_t elements, int device) {
            size_t bytes = elements * sizeof(double);
            if (!storage || storage->deviceBufferSizeInBytes < bytes)
                storage = cuest_common::allocateWorkspaceSafe({0, bytes}, 0, "cuEST DF block", device);
            return data();
        }
    };

    struct FreePinned {
        void operator()(double* p) const noexcept { cudaFreeHost(p); }
    };

    struct PinnedMatrix {
        std::unique_ptr<double, FreePinned> ptr;
        size_t capacity = 0;
        double* reserve(size_t elements) {
            if (elements > capacity) {
                double* p = nullptr;
                CHECK_CUDA(cudaHostAlloc(&p, elements * sizeof(double), cudaHostAllocPortable));
                ptr.reset(p);
                capacity = elements;
            }
            return ptr.get();
        }
    };

    struct DFShard {
        int first, rows;
        DFBuffer coulomb, weighted, d, j, k, charges, cl, cr, wl, wr;
        PinnedMatrix host_j, host_k;
    };

    std::vector<DFShard> shards;
    PinnedMatrix density, left, right;
    size_t tile_bytes;
    int nao;
    double exchange_scale;

    struct Tile {
        size_t first, rows, columns;
    };

    std::vector<Tile> tiles(int slot, int naux, size_t staging_bytes) const;
    void reserve_factors(bool weighted);
    void mirror();
    /// Returns the seconds spent sending fitted rows to their owners.
    double fit(int slot, cuestDFIntPlan_t plan, int naux, bool weighted, size_t staging_bytes, int sharing);
    void enqueue(int slot, int occ, bool symmetric, bool build_j, bool build_k);
    void finish(double* j, double* k);
};

std::vector<int> cuESTJK::df_block_sizes() const {
    std::vector<int> sizes;
    if (blocks_)
        for (const auto& s : blocks_->shards) sizes.push_back(s.rows);
    return sizes;
}

bool cuESTJK::initialize_df_blocks(int count) {
    if (!auxiliary_ || auxiliary_->nbf() < 2) return false;
    const int n = primary_->nbf(), nq = auxiliary_->nbf();
    const int mb = options_.get_int("CUEST_DF_BLOCK_MB");
    if (mb < 0) throw PSIEXCEPTION("CUEST_DF_BLOCK_MB must be nonnegative");
    if (size_t(n) * n > std::numeric_limits<int>::max()) return false;
    count = std::min(count, nq);
    // HF carries beta = 1 with omega = 0, where the long-range operator vanishes.
    const bool range = do_K_ && omega_beta_ != 0.0 && omega_ != 0.0;
    const size_t row_bytes = size_t(n) * n * sizeof(double);
    auto blocks = std::make_shared<DFBlocks>();
    blocks->nao = n;
    blocks->exchange_scale = range ? 1.0 : omega_alpha_;
    blocks->tile_bytes = mb ? size_t(mb) << 20 : 256ULL << 20;
    const int sharing = cuest_common::slots_on_device(count);
    std::vector<size_t> staging(count, mb ? size_t(mb) << 20 : 16ULL << 30), cache_budget(count);
    const auto start = std::chrono::steady_clock::now();
    int first = 0;
    for (int slot = 0; slot < count; ++slot) {
        const int rows = nq / count + (slot < nq % count);
        const auto& ctx = cuest_common::device_context(slot);
        size_t free, total;
        ScopedCudaDevice guard(ctx.device_id);
        CHECK_CUDA(cudaMemGetInfo(&free, &total));
        // Dense factors replace the SDK's screened pair cache. Keep headroom
        // for scratch, XC and the rest of the wavefunction on every device.
        const size_t factor_bytes = row_bytes * rows * (1 + int(range && do_J_));
        free /= sharing;
        if (factor_bytes > free / 2) {
            outfile->Printf("    cuEST DF blocks exceed device budget, using screened cuEST plans.\n");
            return false;
        }
        staging[slot] = std::min(staging[slot], free / 8);
        // A cached plan avoids repeating the three-center build for every AO
        // slab. Leave the factors and as much again for output and scratch.
        cache_budget[slot] = (free - factor_bytes) / 2;
        blocks->shards.emplace_back();
        auto& s = blocks->shards.back();
        s.first = first;
        s.rows = rows;
        first += rows;
    }
    // Tile ownership follows from the tile size, so every device must agree on it.
    std::fill(staging.begin(), staging.end(), *std::min_element(staging.begin(), staging.end()));

    // The metric couples *all* raw auxiliary functions, so every device fits
    // the complete basis. The symmetric inverse square root is unique, which
    // lets devices transform disjoint AO tiles and exchange the fitted rows.
    // Basis handles are created here since workers share the BasisSet objects.
    std::vector<std::shared_ptr<cuest_split::Pairs>> pairs;
    for (int slot = 0; slot < count; ++slot) {
        pairs.push_back(cuest_split::make_pairs(primary_, pq_threshold_, slot));
        auxiliary_->cuest_basis(slot);
    }
    const bool direct_copies = enable_peer_access(count);
    // Every destination must exist before the first device starts scattering.
    if (do_J_ || !range) blocks->reserve_factors(false);
    if (range) blocks->reserve_factors(true);
    // This plan is used only to produce B. A zero exchange fraction in a
    // cached plan cannot be undone by the unweighted MO request. Use unit
    // Coulomb factors and apply the functional fraction only in the K GEMM.
    const auto op = range ? cuest_split::Exchange{omega_alpha_, omega_beta_, omega_}
                          : cuest_split::Exchange{1.0, 0.0, 0.0};
    struct Setup {
        bool direct;
        double plan, transform, distribute;
    };
    std::vector<Setup> setup(count);
    // The dispatch counter reports completed J/K builds, not initialization.
    const int dispatched = cuest_common::last_parallel_slots;
    cuest_common::parallel_slots(count, [&](int slot) {
        const auto begin = std::chrono::steady_clock::now();
        // Range-separated J needs the unweighted direct plan.
        auto plan = cuest_split::make_df(pairs[slot], auxiliary_, op, condition_, range, cache_budget[slot]);
        const auto fitted = std::chrono::steady_clock::now();
        double distribute = 0.0;
        if (do_J_ || !range) distribute += blocks->fit(slot, plan->plan, nq, false, staging[slot], sharing);
        if (range) distribute += blocks->fit(slot, plan->plan, nq, true, staging[slot], sharing);
        const auto end = std::chrono::steady_clock::now();
        setup[slot] = {plan->integral_direct, std::chrono::duration<double>(fitted - begin).count(),
                       std::chrono::duration<double>(end - fitted).count() - distribute, distribute};
    });
    cuest_common::last_parallel_slots = dispatched;
    blocks->mirror();
    if (bench_) {
        for (int slot = 0; slot < count; ++slot)
            outfile->Printf("    cuEST DF setup slot %d (%s) plan %.6f s, transform %.6f s, distribute %.6f s\n", slot,
                            setup[slot].direct ? "direct" : "cached", setup[slot].plan, setup[slot].transform,
                            setup[slot].distribute);
        outfile->Printf("    cuEST DF setup copies between devices %s\n", direct_copies ? "direct" : "staged");
        outfile->Printf("    cuEST DF setup total %.6f s\n",
                        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
    }
    if (print_) {
        for (int slot = 0; slot < count; ++slot) {
            const auto& s = blocks->shards[slot];
            outfile->Printf("    cuEST DF slot %d owns fitted Q [%d, %d) of %d\n", slot, s.first, s.first + s.rows, nq);
        }
    }
    blocks_ = std::move(blocks);
    return true;
}

void cuESTJK::DFBlocks::reserve_factors(bool weighted) {
    for (size_t i = 0; i < shards.size(); ++i) {
        auto& s = shards[i];
        (weighted ? s.weighted : s.coulomb)
            .reserve(size_t(nao) * nao * s.rows, cuest_common::device_context(i).device_id);
    }
}

// B is symmetric in its AO indices, so only the lower triangle is transformed.
// Tiles cover rows [first, first + rows) and columns [0, first + rows). Each goes
// to the device with the least work so far, starting from the largest.
std::vector<cuESTJK::DFBlocks::Tile> cuESTJK::DFBlocks::tiles(int slot, int naux, size_t staging_bytes) const {
    const size_t n = nao, count = shards.size();
    const size_t width = std::clamp<size_t>(staging_bytes / (naux * n * sizeof(double)), 1, (n - 1) / (4 * count) + 1);
    std::vector<size_t> work(count);
    std::vector<Tile> mine;
    for (size_t end = n; end > 0;) {
        const size_t rows = (end - 1) % width + 1;
        const size_t owner = std::min_element(work.begin(), work.end()) - work.begin();
        work[owner] += rows * end;
        if (owner == size_t(slot)) mine.push_back({end - rows, rows, end});
        end -= rows;
    }
    return mine;
}

// Transform this device's tiles for all fitted rows, then scatter the rows to
// their owners. Workers write disjoint parts of the lower triangle.
double cuESTJK::DFBlocks::fit(int slot, cuestDFIntPlan_t plan, int naux, bool weighted, size_t staging_bytes,
                              int sharing) {
    const auto work = tiles(slot, naux, staging_bytes);
    if (work.empty()) return 0.0;
    double distribute = 0.0;
    const auto& src = cuest_common::device_context(slot);
    ScopedCudaDevice guard(src.device_id);
    const size_t n = nao, pitch = n * sizeof(double);

    // One SDK call transforms every tile that fits in the staging buffer.
    struct Batch {
        size_t first, last, left = 0, right = 0, elements = 0;
    };
    std::vector<Batch> batches;
    for (size_t t = 0; t < work.size(); ++t) {
        const size_t elements = naux * work[t].rows * work[t].columns;
        if (batches.empty() || (batches.back().elements + elements) * sizeof(double) > staging_bytes)
            batches.push_back({t, t});
        auto& b = batches.back();
        b.last = t + 1;
        b.left += work[t].rows;
        b.right += work[t].columns;
        b.elements += elements;
    }
    auto largest = [&](size_t Batch::*member) {
        size_t value = 0;
        for (const auto& b : batches) value = std::max(value, b.*member);
        return value;
    };

    // Identity coefficients expose fitted B[Q,mu,nu] via cuEST's public MO API.
    std::vector<double> identity(n * n);
    for (size_t i = 0; i < n; ++i) identity[i * n + i] = 1.0;
    DFBuffer coeff, lefts, rights, stage;
    double* id = coeff.reserve(n * n, src.device_id);
    CHECK_CUDA(cudaMemcpy(id, identity.data(), n * pitch, cudaMemcpyHostToDevice));
    double* left = lefts.reserve(largest(&Batch::left) * n, src.device_id);
    double* right = rights.reserve(largest(&Batch::right) * n, src.device_id);
    double* out = stage.reserve(largest(&Batch::elements), src.device_id);
    cuestDFMOIntegralsComputeParameters_t params{};
    CHECK_CUEST(cuestParametersCreate(CUEST_DFMOINTEGRALSCOMPUTE_PARAMETERS, &params));
    auto release = [](void* p) { cuestParametersDestroy(CUEST_DFMOINTEGRALSCOMPUTE_PARAMETERS, p); };
    std::unique_ptr<void, decltype(release)> param_guard(params, release);
    auto op = weighted ? CUEST_DFMOINTEGRALSCOMPUTE_PARAMETERS_OPERATOR_WEIGHTING_FULL
                       : CUEST_DFMOINTEGRALSCOMPUTE_PARAMETERS_OPERATOR_WEIGHTING_NONE;
    CHECK_CUEST(cuestParametersConfigure(CUEST_DFMOINTEGRALSCOMPUTE_PARAMETERS, params,
        CUEST_DFMOINTEGRALSCOMPUTE_PARAMETERS_OPERATOR_WEIGHTING, &op, sizeof(op)));
    // A small SDK workspace forces repeated transforms even with a single
    // output batch. Respect the current free memory after staging allocations.
    size_t free, total;
    CHECK_CUDA(cudaMemGetInfo(&free, &total));
    cuestWorkspaceDescriptor_t variable{0, std::min<size_t>(free / 8 / sharing, 8ULL << 30)};
    WorkspacePtr scratch;
    // A failure must not release buffers while copies to a peer are in flight.
    struct Drain {
        cudaStream_t stream;
        ~Drain() { cudaStreamSynchronize(stream); }
    } drain{src.stream};
    for (const auto& batch : batches) {
        std::vector<uint64_t> rows, columns;
        double *l = left, *r = right;
        for (size_t t = batch.first; t < batch.last; ++t) {
            const auto& tile = work[t];
            CHECK_CUDA(cudaMemcpyAsync(l, id + tile.first * n, tile.rows * pitch, cudaMemcpyDeviceToDevice, src.stream));
            CHECK_CUDA(cudaMemcpyAsync(r, id, tile.columns * pitch, cudaMemcpyDeviceToDevice, src.stream));
            l += tile.rows * n;
            r += tile.columns * n;
            rows.push_back(tile.rows);
            columns.push_back(tile.columns);
        }
        CHECK_CUDA(cudaStreamSynchronize(src.stream));
        cuestWorkspaceDescriptor_t desc{};
        CHECK_CUEST(cuestDFMOIntegralsComputeWorkspaceQuery(src.cuest, plan, params, &variable, &desc, rows.size(),
                                                            rows.data(), columns.data(), left, right, out));
        if (!scratch || desc.deviceBufferSizeInBytes > scratch->deviceBufferSizeInBytes ||
            desc.hostBufferSizeInBytes > scratch->hostBufferSizeInBytes) {
            scratch.reset();
            scratch = cuest_common::allocateWorkspaceSafe(desc);
        }
        CHECK_CUEST(cuestDFMOIntegralsCompute(src.cuest, plan, params, &variable, scratch.get(), rows.size(),
                                               rows.data(), columns.data(), left, right, out));
        CHECK_CUDA(cudaStreamSynchronize(src.stream));
        const auto transformed = std::chrono::steady_clock::now();
        const double* tensor = out;
        for (size_t t = batch.first; t < batch.last; ++t) {
            const auto& tile = work[t];
            const size_t bytes = tile.columns * sizeof(double);
            for (size_t i = 0; i < shards.size(); ++i) {
                auto& s = shards[i];
                const int dest = cuest_common::device_context(i).device_id;
                auto* dst = (weighted ? s.weighted : s.coulomb).data() + tile.first * n;
                auto* from = const_cast<double*>(tensor + s.first * tile.rows * tile.columns);
                const auto src_ptr = make_cudaPitchedPtr(from, bytes, bytes, tile.rows);
                const auto dst_ptr = make_cudaPitchedPtr(dst, pitch, pitch, n);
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
            tensor += naux * tile.rows * tile.columns;
        }
        CHECK_CUDA(cudaStreamSynchronize(src.stream));
        distribute += std::chrono::duration<double>(std::chrono::steady_clock::now() - transformed).count();
    }
    return distribute;
}

// Complete the symmetric factors after every device has delivered its tiles.
void cuESTJK::DFBlocks::mirror() {
    for (size_t slot = 0; slot < shards.size(); ++slot) {
        const auto& ctx = cuest_common::device_context(slot);
        ScopedCudaDevice guard(ctx.device_id);
        for (auto* factors : {&shards[slot].coulomb, &shards[slot].weighted})
            if (factors->storage) cuest_common::mirror_lower(factors->data(), nao, shards[slot].rows, ctx.stream);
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
    const int n = nao, nn = n * n;
    const double one = 1.0, zero = 0.0;
    const size_t bytes = sizeof(double) * nn;
    auto upload = [&](DFBuffer& buffer, const double* host, size_t elements) {
        double* dst = buffer.reserve(elements, dev);
        CHECK_CUDA(cudaMemcpyAsync(dst, host, elements * sizeof(double), cudaMemcpyHostToDevice, ctx.stream));
        return dst;
    };
    if (build_j) {
        // View Q-major B as a column-major (mu nu) x Q matrix.
        double* d = upload(s.d, density.ptr.get(), nn);
        double* v = s.charges.reserve(s.rows, dev);
        double* j = s.j.reserve(nn, dev);
        CHECK_CUBLAS(cublasDgemv(ctx.cublas, CUBLAS_OP_T, nn, s.rows, &one, s.coulomb.data(), nn,
                                 d, 1, &zero, v, 1));
        CHECK_CUBLAS(cublasDgemv(ctx.cublas, CUBLAS_OP_N, nn, s.rows, &one, s.coulomb.data(), nn,
                                 v, 1, &zero, j, 1));
        CHECK_CUDA(cudaMemcpyAsync(s.host_j.reserve(nn), j, bytes, cudaMemcpyDeviceToHost, ctx.stream));
    }
    if (!build_k) return;
    double* k = s.k.reserve(nn, dev);
    if (occ == 0) {
        CHECK_CUDA(cudaMemsetAsync(k, 0, bytes, ctx.stream));
    } else {
        const size_t nc = size_t(n)*occ;
        const int tile = std::clamp<size_t>(tile_bytes / (nc * sizeof(double)), 1,
                                            std::min(s.rows, std::numeric_limits<int>::max() / occ));
        double* cl = upload(s.cl, left.ptr.get(), nc);
        double* cr = symmetric ? cl : upload(s.cr, right.ptr.get(), nc);
        double* wl = s.wl.reserve(tile * nc, dev);
        double* wr = symmetric ? wl : s.wr.reserve(tile * nc, dev);
        for (int q = 0; q < s.rows; q += tile) {
            const int batch = std::min(tile, s.rows - q);
            const auto* b = (s.weighted.storage ? s.weighted : s.coulomb).data() + size_t(q) * nn;
            // One GEMM per fitted row. Psi4 C[mu,i] is row-major. W[Q,i,nu]
            // is contiguous, so a single GEMM can sum over both Q and i.
            auto transform = [&](const double* c, double* w) {
                CHECK_CUBLAS(cublasDgemmStridedBatched(ctx.cublas, CUBLAS_OP_N, CUBLAS_OP_T, n, occ, n,
                    &one, b, n, nn, c, occ, 0, &zero, w, n, nc, batch));
            };
            transform(cl, wl);
            if (!symmetric) transform(cr, wr);
            // Transpose the product for the row-major K output. Only K carries
            // the exchange fraction. Range-separated B already includes it.
            if (symmetric) {
                // The column-major upper triangle is the row-major lower triangle.
                CHECK_CUBLAS(cublasDsyrk(ctx.cublas, CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_N, n, batch * occ,
                                         &exchange_scale, wl, n, q ? &one : &zero, k, n));
            } else {
                CHECK_CUBLAS(cublasDgemm(ctx.cublas, CUBLAS_OP_N, CUBLAS_OP_T, n, n, batch * occ,
                                         &exchange_scale, wr, n, wl, n, q ? &one : &zero, k, n));
            }
        }
        if (symmetric) cuest_common::mirror_lower(k, n, 1, ctx.stream);
    }
    CHECK_CUDA(cudaMemcpyAsync(s.host_k.reserve(nn), k, bytes, cudaMemcpyDeviceToHost, ctx.stream));
}

void cuESTJK::DFBlocks::finish(double* j, double* k) {
    for (size_t slot = 0; slot < shards.size(); ++slot) {
        const auto& ctx = cuest_common::device_context(slot);
        ScopedCudaDevice guard(ctx.device_id);
        CHECK_CUDA(cudaStreamSynchronize(ctx.stream));
        auto reduce = [&](double* dst, const double* src) {
            if (!slot) {
                std::copy_n(src, nao * nao, dst);
            } else {
                for (int i = 0; i < nao * nao; ++i) dst[i] += src[i];
            }
        };
        if (j) reduce(j, shards[slot].host_j.ptr.get());
        if (k) reduce(k, shards[slot].host_k.ptr.get());
    }
}

void cuESTJK::compute_df_blocks() {
    auto& b = *blocks_;
    const size_t n = b.nao;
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
