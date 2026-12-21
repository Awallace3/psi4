/*
 * @BEGIN LICENSE
 *
 * Psi4: an open-source quantum chemistry software package
 *
 * Copyright (c) 2007-2026 The Psi4 Developers.
 *
 * The copyrights for code used from other parties are included in
 * the corresponding files.
 *
 * This file is part of Psi4.
 *
 * Psi4 is free software; you can redistribute it and/or modify
 * it under the terms of the GNU Lesser General Public License as published by
 * the Free Software Foundation, version 3.
 *
 * Psi4 is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public License along
 * with Psi4; if not, write to the Free Software Foundation, Inc.,
 * 51 Franklin Street, Fifth Floor, Boston, MA 02110-1301 USA.
 *
 * @END LICENSE
 */

#ifndef PSI4_SRC_PSI4_DLPNO_DLPNO_GPU_QSTATE_STORE_H_
#define PSI4_SRC_PSI4_DLPNO_DLPNO_GPU_QSTATE_STORE_H_

#ifdef USING_cuEST

#include <cuda_runtime.h>

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

namespace psi {
namespace dlpno {

enum class QStateTier {
    GpuResident,
    HostFlatPacked,
    NvmeSpill
};

inline size_t qab_tri_row_elems(int npno) noexcept {
    const size_t n = static_cast<size_t>(npno > 0 ? npno : 0);
    return (n * (n + 1ULL)) / 2ULL;
}

// Pack symmetric row-major [nq, npno, npno] -> lower-triangle [nq, npno*(npno+1)/2] on GPU.
void dlpno_pack_sym_qab_device(int nq, int npno, const double* d_full, double* d_tri, cudaStream_t stream);

// Unpack lower-triangle [nq, npno*(npno+1)/2] -> full symmetric row-major [nq, npno, npno] on GPU.
void dlpno_unpack_sym_qab_device(int nq, int npno, const double* d_tri, double* d_full, cudaStream_t stream);

// Accumulate full symmetric row-major [nq, npno, npno] into lower-triangle [nq, npno*(npno+1)/2] on GPU:
// d_tri[q, tri(a,b)] += alpha * d_full[q, a, b] for 0 <= b <= a < npno.
void dlpno_accum_sym_qab_tri_device(int nq, int npno, const double* d_full, double* d_tri, double alpha,
                                    cudaStream_t stream);

/**
 * 3-tier storage engine for strong-pair DLPNO-CCSD 3-index tensors Qma [naux, nlmo*npno]
 * and Qab [naux, npno*npno] (optionally lower-triangle packed to [naux, npno*(npno+1)/2]):
 *   - Tier 1 (GpuResident):    flat contiguous VRAM pools; CUDA-Graph-safe on-GPU unpack.
 *   - Tier 2 (HostFlatPacked): pre-touched mmap(MAP_ANONYMOUS|MAP_PRIVATE) + MADV_HUGEPAGE arena
 *                              with async background D2H writer thread (eliminates 4 KiB page-fault stalls).
 *   - Tier 3 (NvmeSpill):      single 4 KiB-aligned POSIX pread/pwrite binary spill file in
 *                              DLPNO_Q_SPILL_DIR / $PSI_SCRATCH / $TMPDIR with RAII unlink and
 *                              3-stage pipelined NVMe -> pinned -> H2D -> GPU unpack streaming.
 */
class DlpnoQStateStore {
   public:
    struct PairDesc {
        int ij = -1;
        int naux = 0;
        int nlmo = 0;
        int npno = 0;
    };

    DlpnoQStateStore();
    ~DlpnoQStateStore() noexcept;

    DlpnoQStateStore(const DlpnoQStateStore&) = delete;
    DlpnoQStateStore& operator=(const DlpnoQStateStore&) = delete;

    void init(const std::vector<PairDesc>& strong_pairs,
              QStateTier tier,
              bool pack_qab_tri,
              const std::string& spill_dir,
              bool store_qma = true,
              bool store_qab = true);

    // Write completed pair Qma [naux, nlmo*npno] or Qab [naux, npno*npno] from GPU device ptr.
    // Internally packs Qab to lower triangle on GPU if pack_qab_tri == true, then writes to
    // GPU pool, hugepage host arena, or sequential POSIX pwrite into NVMe spill file.
    void put_qma_from_device(int strong_idx, const double* d_B_ov, cudaStream_t stream);
    void put_qab_from_device(int strong_idx, const double* d_B_vv, cudaStream_t stream);
    void flush_writes();

    // Streaming read API for fused_q_terms_streamed_device (Tier 2 / Tier 3):
    // Prefetches next strong pair from NVMe on a dedicated background thread into pinned buffer,
    // copies async H2D on copy_stream, and unpacks symmetric lower-triangle Qab -> full [nq, npno, npno]
    // on compute_stream. Either d_qma_dst or d_qab_full_dst may be nullptr to stage only one tensor.
    void begin_read_epoch(const std::vector<int>& strong_order);
    void stage_pair_tile_to_device(int strong_idx,
                                   int q0,
                                   int nq,
                                   double* d_qma_dst,
                                   double* d_qab_full_dst,
                                   cudaStream_t copy_stream,
                                   cudaStream_t compute_stream);
    void end_read_epoch();

    // Direct GPU-resident accessors (Tier 1 only).
    const double* device_qma_ptr(int strong_idx) const noexcept;
    const double* device_qab_ptr(int strong_idx) const noexcept;
    void unpack_qab_tile_device(int strong_idx, int q0, int nq, double* d_full_dst, cudaStream_t stream) const;

    // Fallback materializer to host buffers (unpacks lower-triangle Qab -> full [naux, npno*npno] on CPU).
    // Either output pointer may be nullptr.
    void read_pair_to_host(int strong_idx, double* h_qma_out, double* h_qab_full_out) const;

    bool is_initialized() const noexcept;
    QStateTier tier() const noexcept;
    bool pack_qab_tri() const noexcept;
    bool has_qma() const noexcept;
    bool has_qab() const noexcept;
    size_t gpu_bytes() const noexcept;
    size_t host_bytes() const noexcept;
    size_t spill_bytes() const noexcept;
    const std::string& spill_path() const noexcept;
    const char* tier_name() const noexcept;

    void release() noexcept;

   private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace dlpno
}  // namespace psi

#endif  // USING_cuEST

#endif  // PSI4_SRC_PSI4_DLPNO_DLPNO_GPU_QSTATE_STORE_H_
