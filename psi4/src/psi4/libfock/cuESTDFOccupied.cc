// SPDX-License-Identifier: LGPL-3.0-only
#include "cuESTJK.h"

#ifdef USING_cuEST
#include "cuESTCommon.h"
#include "cuESTDFBuffers.h"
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

namespace psi {

using clock_type = std::chrono::steady_clock;
using cuest_split::seconds_since;

/// Every device holds a complete screened plan. Exchange is a sum over occupied
/// orbitals, so each device takes a range of them. The first also builds J.
struct cuESTJK::DFOccupied {
    struct Slot {
        cuest_split::DeviceBuffer density, j, orbitals, k;
        cuest_split::PinnedBuffer host_j, host_k;
        cuest_common::WorkspacePtr scratch;
        cuestWorkspaceDescriptor_t variable{};
        double j_seconds = 0.0, k_seconds = 0.0;

        cuestWorkspace_t* reserve_scratch(const cuestWorkspaceDescriptor_t& need, int device) {
            if (!scratch || scratch->deviceBufferSizeInBytes < need.deviceBufferSizeInBytes ||
                scratch->hostBufferSizeInBytes < need.hostBufferSizeInBytes) {
                scratch.reset();
                scratch = cuest_common::allocateWorkspaceSafe(need, 0, "cuEST DF scratch", device);
            }
            return scratch.get();
        }
    };
    std::vector<Slot> slots;
    cuest_split::PinnedBuffer orbitals;
};

/// Fraction of basis function pairs whose most diffuse primitives overlap
static double significant_pairs(const BasisSet& basis, double threshold) {
    const int nshell = basis.nshell();
    std::vector<double> diffuse(nshell);
    for (int p = 0; p < nshell; ++p) {
        const auto& shell = basis.shell(p);
        diffuse[p] = shell.exp(0);
        for (int i = 1; i < shell.nprimitive(); ++i) diffuse[p] = std::min(diffuse[p], shell.exp(i));
    }
    const double cutoff = threshold > 0.0 ? -std::log(threshold) : std::numeric_limits<double>::infinity();
    const auto molecule = basis.molecule();
    double kept = 0.0;
    for (int p = 0; p < nshell; ++p) {
        for (int q = 0; q <= p; ++q) {
            const double r = (molecule->xyz(basis.shell(p).ncenter()) - molecule->xyz(basis.shell(q).ncenter())).norm();
            if (diffuse[p] * diffuse[q] / (diffuse[p] + diffuse[q]) * r * r > cutoff) continue;
            kept += (p == q ? 1.0 : 2.0) * basis.shell(p).nfunction() * basis.shell(q).nfunction();
        }
    }
    return kept / (double(basis.nbf()) * basis.nbf());
}

/// Orbitals per device. Building J costs the first device about as much as
/// this many orbitals, so it receives fewer.
static std::vector<int> occupied_ranges(int nocc, int count, bool build_j) {
    constexpr int J_COST = 12;
    std::vector<int> load(count, 0), rows(count, 0);
    if (build_j) load[0] = J_COST;
    for (int i = 0; i < nocc; ++i) {
        const auto slot = std::min_element(load.begin(), load.end()) - load.begin();
        ++load[slot];
        ++rows[slot];
    }
    return rows;
}

bool cuESTJK::prefer_auxiliary_partition() const {
    const auto partition = options_.get_str("CUEST_DF_PARTITION");
    if (partition != "AUTO") return partition == "AUXILIARY";
    // J alone takes too little time to repay the setup of the dense factors.
    // Range separation would need two sets of them from an integral-direct plan.
    if (!do_K_ || (omega_beta_ != 0.0 && omega_ != 0.0)) return false;
    // Dense factors gain nothing from screening. They pay off only for compact systems.
    // On two H200s they win for 24 waters (0.38) and lose for 24 waters in cc-pVTZ (0.30).
    return significant_pairs(*primary_, pq_threshold_) > 0.35;
}

bool cuESTJK::full_df_plan_fits() const {
    if (!auxiliary_ || options_.get_str("CUEST_DF_PARTITION") != "AUTO") return true;
    const auto pairs = cuest_split::make_pairs(primary_, pq_threshold_, 0);
    size_t free, total;
    ScopedCudaDevice guard(cuest_common::device_context(0).device_id);
    CHECK_CUDA(cudaMemGetInfo(&free, &total));
    return cuest_split::df_plan_bytes(pairs, auxiliary_, {omega_alpha_, omega_beta_, omega_}, condition_,
                                      options_.get_str("CUEST_DF_FIT") == "QR") < free;
}

void cuESTJK::initialize_df_occupied(int count) {
    const auto start = clock_type::now();
    std::vector<double> pair_seconds(count), plan_seconds(count);
    df_.resize(count);
    // The dispatch counter reports completed J/K builds, not initialization.
    const int dispatched = cuest_common::last_parallel_slots;
    cuest_common::parallel_slots(count, [&](int slot) {
        auto begin = clock_type::now();
        const auto pairs = cuest_split::make_pairs(primary_, pq_threshold_, slot);
        auxiliary_->cuest_basis(slot);
        pair_seconds[slot] = seconds_since(begin);
        begin = clock_type::now();
        df_[slot] = make_df_plan(pairs);
        plan_seconds[slot] = seconds_since(begin);
    });
    cuest_common::last_parallel_slots = dispatched;
    occupied_ = std::make_shared<DFOccupied>();
    occupied_->slots.resize(count);
    if (bench_) {
        for (int slot = 0; slot < count; ++slot)
            outfile->Printf("    cuEST DF occupied slot %d pairs %.6f s, plan %.6f s\n", slot, pair_seconds[slot],
                            plan_seconds[slot]);
        outfile->Printf("    cuEST DF occupied setup total %.6f s\n", seconds_since(start));
    }
    if (print_) outfile->Printf("    cuEST DF exchange splits the occupied orbitals over %d devices\n", count);
}

bool cuESTJK::forms_density_later() const {
    return (occupied_ || blocks_) && lr_symmetric_ && AO2USO_->nirrep() == 1 && do_K_;
}

void cuESTJK::compute_D() {
    if (forms_density_later()) {
        allocate_D();
    } else {
        JK::compute_D();
    }
}

void cuESTJK::compute_df_occupied() {
    // The first device makes its own density from the orbitals, so the host can form D while the devices work.
    const bool form_host_density = AO2USO_->nirrep() == 1;
    auto& slots = occupied_->slots;
    const int count = slots.size();
    const size_t n = primary_->nbf(), nn = n * n;
    for (size_t i = 0; i < D_ao_.size(); ++i) {
        const int nocc = do_K_ ? C_left_ao_[i]->ncol() : 0;
        const auto rows = occupied_ranges(nocc, count, do_J_);
        double* orbitals = nullptr;
        if (nocc) {
            // cuEST takes orbitals as rows. Psi4 stores them as columns.
            orbitals = occupied_->orbitals.reserve(nocc * n);
            const double* c = C_left_ao_[i]->get_pointer();
            constexpr int BLOCK = 16;
#pragma omp parallel for
            for (int first = 0; first < nocc; first += BLOCK)
                for (size_t mu = 0; mu < n; ++mu)
                    for (int o = first; o < std::min(first + BLOCK, nocc); ++o) orbitals[o * n + mu] = c[mu * nocc + o];
        }
        const auto work = [&](int slot) {
            auto& s = slots[slot];
            const auto& ctx = cuest_common::device_context(slot);
            const int device = ctx.device_id;
            auto begin = clock_type::now();
            if (do_J_ && slot == 0) {
                double* d = s.density.reserve(nn, device);
                double* j = s.j.reserve(nn, device);
                if (nocc) {
                    const double one = 1.0, zero = 0.0;
                    double* c = s.orbitals.reserve(nocc * n, device);
                    CHECK_CUDA(cudaMemcpyAsync(c, orbitals, nocc * n * sizeof(double), cudaMemcpyHostToDevice,
                                               ctx.stream));
                    CHECK_CUBLAS(cublasDgemm(ctx.cublas, CUBLAS_OP_N, CUBLAS_OP_T, n, n, nocc, &one, c, n, c, n, &zero,
                                             d, n));
                } else {
                    CHECK_CUDA(cudaMemsetAsync(d, 0, nn * sizeof(double), ctx.stream));
                }
                cuestWorkspaceDescriptor_t need{};
                df_[slot]->query(true, &need, d, j);
                df_[slot]->compute(true, s.reserve_scratch(need, device), d, j);
                CHECK_CUDA(cudaMemcpyAsync(s.host_j.reserve(nn), j, nn * sizeof(double), cudaMemcpyDeviceToHost,
                                           ctx.stream));
                CHECK_CUDA(cudaStreamSynchronize(ctx.stream));
            }
            s.j_seconds = seconds_since(begin);
            begin = clock_type::now();
            if (rows[slot]) {
                size_t first = 0;
                for (int other = 0; other < slot; ++other) first += rows[other];
                const size_t elements = rows[slot] * n;
                double* c = s.orbitals.reserve(elements, device);
                double* k = s.k.reserve(nn, device);
                CHECK_CUDA(cudaMemcpy(c, orbitals + first * n, elements * sizeof(double), cudaMemcpyHostToDevice));
                size_t free, total;
                CHECK_CUDA(cudaMemGetInfo(&free, &total));
                if (!s.variable.deviceBufferSizeInBytes) {
                    // Logical slots can share physical memory.
                    s.variable.deviceBufferSizeInBytes =
                        std::min<size_t>(8000000000ULL, free / (2 * cuest_common::slots_on_device(count)));
                }
                cuestWorkspaceDescriptor_t need{};
                CHECK_CUEST(cuestDFSymmetricExchangeComputeWorkspaceQuery(ctx.cuest, df_[slot]->plan,
                    cuest_exchange_compute_params_, &s.variable, &need, rows[slot], c, k));
                CHECK_CUEST(cuestDFSymmetricExchangeCompute(ctx.cuest, df_[slot]->plan, cuest_exchange_compute_params_,
                    &s.variable, s.reserve_scratch(need, device), rows[slot], c, k));
                CHECK_CUDA(cudaStreamSynchronize(ctx.stream));
                CHECK_CUDA(cudaMemcpy(s.host_k.reserve(nn), k, nn * sizeof(double), cudaMemcpyDeviceToHost));
                // Keep the scratch between iterations only where memory is plentiful.
                if (s.scratch->deviceBufferSizeInBytes > total / 8) s.scratch.reset();
            }
            s.k_seconds = seconds_since(begin);
        };
        cuest_common::parallel_slots(count, work, [&] {
            if (i == 0 && form_host_density) form_D();
            run_host_task();
        });
        if (do_J_) {
            const double* from = slots[0].host_j.ptr.get();
            double* j = J_ao_[i]->get_pointer();
#pragma omp parallel for schedule(static)
            for (size_t mn = 0; mn < nn; ++mn) j[mn] = from[mn];
        }
        if (do_K_) {
            double* k = K_ao_[i]->get_pointer();
            std::vector<const double*> parts;
            for (int slot = 0; slot < count; ++slot)
                if (rows[slot]) parts.push_back(slots[slot].host_k.ptr.get());
#pragma omp parallel for schedule(static)
            for (size_t mn = 0; mn < nn; ++mn) {
                double sum = 0.0;
                for (const double* part : parts) sum += part[mn];
                k[mn] = sum;
            }
        }
        if (bench_) {
            for (int slot = 0; slot < count; ++slot)
                outfile->Printf("    cuEST DF occupied slot %d: J=%7.2fms K=%7.2fms orbitals=%d\n", slot,
                                1e3 * slots[slot].j_seconds, 1e3 * slots[slot].k_seconds, rows[slot]);
        }
    }
}

std::string cuESTJK::df_partition() const { return blocks_ ? "AUXILIARY" : occupied_ ? "OCCUPIED" : ""; }

}  // namespace psi
#endif
