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

#ifndef PSI4_SRC_PSI4_DLPNO_DLPNO_GPU_PNO_H_
#define PSI4_SRC_PSI4_DLPNO_DLPNO_GPU_PNO_H_

#ifdef USING_cuEST

#include "psi4/libmints/typedefs.h"

#include <utility>
#include <vector>

namespace psi {

class BasisSet;
class Options;

namespace dlpno {

struct DlpnoGpuPnoOutput {
    double de_pno_total = 0.0;
    double de_pno_total_os = 0.0;
    double de_pno_total_ss = 0.0;
};

/**
 * Size-bucketed batched GPU implementation of DLPNO::pno_transform() for standalone DLPNO-MP2.
 *
 * For each unique pair (i <= j) in a size bucket (N_aux_b, N_pao_b):
 *   1. Solves J_ij * Y = i_qa via cusolverDnDpotrfBatched + 2x cublasDtrsmBatched
 *      (with per-pair host LU fallback if any metric block is non-SPD) and forms K_pao = Y^T * j_qa.
 *   2. Canonicalizes PAOs via normalized S_pao eigensolve + F_orth eigensolve (cusolverDnXsyevBatched).
 *   3. Forms semi-canonical T_pao, Tt_pao, initial pair energies, and D_ij = Tt*T^T + Tt^T*T.
 *   4. Diagonalizes D_ij (cusolverDnXsyevBatched), truncates PNOs at T_CUT_PNO, canonicalizes
 *      the retained PNOs (cusolverDnXsyevBatched on compact Q x Q blocks), and transforms
 *      K_pno, T_pno, Tt_pno, and X_pno.
 */
DlpnoGpuPnoOutput pno_transform_gpu(
    const std::shared_ptr<BasisSet>& basisset,
    const std::shared_ptr<BasisSet>& ribasis,
    const SharedMatrix& full_metric,
    const SharedMatrix& S_pao,
    const SharedMatrix& F_pao,
    const SharedMatrix& F_lmo,
    const std::vector<SharedMatrix>& qia,
    const std::vector<std::pair<int, int>>& ij_to_i_j,
    const std::vector<int>& ij_to_ji,
    const std::vector<std::vector<int>>& lmopair_to_paos,
    const std::vector<std::vector<int>>& lmopair_to_ribfs,
    const std::vector<std::vector<int>>& riatom_to_lmos_ext_dense,
    const std::vector<std::vector<int>>& riatom_to_paos_ext_dense,
    int ncore,
    double t_cut_pno,
    double t_cut_pno_core_scale,
    Options& options,
    std::vector<SharedMatrix>& K_iajb,
    std::vector<SharedMatrix>& T_iajb,
    std::vector<SharedMatrix>& Tt_iajb,
    std::vector<SharedMatrix>& X_pno,
    std::vector<SharedVector>& e_pno,
    std::vector<int>& n_pno,
    std::vector<double>& de_pno,
    std::vector<double>& de_pno_os,
    std::vector<double>& de_pno_ss);

}  // namespace dlpno
}  // namespace psi

#endif  // USING_cuEST

#endif  // PSI4_SRC_PSI4_DLPNO_DLPNO_GPU_PNO_H_
