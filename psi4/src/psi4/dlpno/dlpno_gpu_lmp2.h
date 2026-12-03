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

#ifndef PSI4_SRC_PSI4_DLPNO_DLPNO_GPU_LMP2_H_
#define PSI4_SRC_PSI4_DLPNO_DLPNO_GPU_LMP2_H_

#ifdef USING_cuEST

#include "psi4/libmints/typedefs.h"

#include <cstddef>
#include <memory>
#include <utility>
#include <vector>

namespace psi {

class Options;

namespace dlpno {

struct DlpnoGpuLmp2Result {
    double e_lmp2 = 0.0;
    double e_lmp2_os = 0.0;
    double e_lmp2_ss = 0.0;
    int iterations = 0;
};

/**
 * GPU-accelerated PNO overlap builder and iterative LMP2 solver for standalone DLPNO-MP2.
 *
 * Exploits exact i <= j pair symmetry (R_{ji} = R_{ij}^T, T_{ji} = T_{ij}^T),
 * computes PNO overlaps via chunked S_pao * X_pno GEMMs + coalesced gather +
 * cublasDgemmGroupedBatched, and keeps overlaps and pair amplitudes resident on GPU
 * across LMP2 iterations when within the configured DLPNO_GPU_MEMORY_MB budget
 * (automatically falling back to pinned host streaming of overlaps when tight).
 */
class DlpnoGpuLmp2 {
   public:
    DlpnoGpuLmp2();
    ~DlpnoGpuLmp2() noexcept;

    DlpnoGpuLmp2(const DlpnoGpuLmp2&) = delete;
    DlpnoGpuLmp2& operator=(const DlpnoGpuLmp2&) = delete;

    void compute_pno_overlaps(
        int naocc,
        const SharedMatrix& S_pao,
        const SharedMatrix& F_lmo,
        const std::vector<std::pair<int, int>>& ij_to_i_j,
        const std::vector<std::vector<int>>& i_j_to_ij,
        const std::vector<int>& ij_to_ji,
        const std::vector<std::vector<int>>& lmopair_to_paos,
        const std::vector<SharedMatrix>& X_pno,
        const std::vector<int>& n_pno,
        Options& options);

    DlpnoGpuLmp2Result solve_lmp2(
        const SharedMatrix& F_lmo,
        const std::vector<std::pair<int, int>>& ij_to_i_j,
        const std::vector<int>& ij_to_ji,
        const std::vector<SharedMatrix>& K_iajb,
        std::vector<SharedMatrix>& T_iajb,
        std::vector<SharedMatrix>& Tt_iajb,
        const std::vector<SharedVector>& e_pno,
        const std::vector<int>& n_pno,
        Options& options);

    void release() noexcept;

   private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace dlpno
}  // namespace psi

#endif  // USING_cuEST

#endif  // PSI4_SRC_PSI4_DLPNO_DLPNO_GPU_LMP2_H_
