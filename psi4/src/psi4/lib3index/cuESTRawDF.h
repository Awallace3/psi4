/*
 * @BEGIN LICENSE
 *
 * Psi4: an open-source quantum chemistry software package
 *
 * Copyright (c) 2007-2025 The Psi4 Developers.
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

#ifndef THREE_INDEX_CUESTRAWDF_H
#define THREE_INDEX_CUESTRAWDF_H

#ifdef USING_cuEST

#include <cstddef>
#include <memory>

#include "psi4/libmints/typedefs.h"

namespace psi {

class BasisSet;
class Options;
class cuESTMOInts;

/**
 * Raw (unfitted) three-index MO integrals (Q|l r), built on the GPU by cuEST.
 *
 * cuEST returns metric-fitted integrals B(Q|l r) = sum_P [J^{-1/2}]_QP (P|l r).
 * Local DF methods fit per domain instead, so they need the raw integrals; this
 * class multiplies by J^{+1/2} on the device (the same unfit psi4's GPU DLPNO
 * applies) and copies the result to a caller-owned host buffer.
 *
 * The cuEST plan and J^{+1/2} are built once in the constructor and reused by
 * every compute() call, so one object serves (Q|i u), (Q|i j) and (Q|u v).
 */
class cuESTRawDF {
   public:
    cuESTRawDF(std::shared_ptr<BasisSet> primary, std::shared_ptr<BasisSet> auxiliary, Options& options,
               size_t max_device_bytes = 0, double pq_threshold = -1.0);
    ~cuESTRawDF() noexcept;

    cuESTRawDF(const cuESTRawDF&) = delete;
    cuESTRawDF& operator=(const cuESTRawDF&) = delete;

    size_t naux() const { return naux_; }
    size_t nbf() const { return nbf_; }
    int n_dropped_eigs() const { return n_dropped_eigs_; }

    /**
     * (Q|l r) for l over the nl columns of Cleft and r over the nr columns of Cright.
     *
     * Cleft_T / Cright_T: HOST row-major [nl][nbf] / [nr][nbf] (coefficient matrices transposed).
     * out:                HOST buffer of naux * nl * nr doubles, row-major [Q][l][r], or
     *                     [l][r][Q] when aux_fastest (the column-major (Q, r, l) layout a
     *                     tensor library with the auxiliary index fastest takes as-is).
     */
    void compute(const double* Cleft_T, size_t nl, const double* Cright_T, size_t nr, double* out,
                 bool aux_fastest = false);

    double t_plan() const { return t_plan_; }
    double t_metric() const { return t_metric_; }
    double t_transform() const { return t_transform_; }
    double t_unfit() const { return t_unfit_; }
    double t_d2h() const { return t_d2h_; }

   private:
    std::shared_ptr<BasisSet> primary_;
    std::shared_ptr<BasisSet> auxiliary_;
    std::unique_ptr<cuESTMOInts> mo_ints_;
    size_t nbf_ = 0;
    size_t naux_ = 0;
    size_t max_device_bytes_ = 0;
    double* d_Jhalf_ = nullptr;
    int n_dropped_eigs_ = 0;

    double t_plan_ = 0.0, t_metric_ = 0.0, t_transform_ = 0.0, t_unfit_ = 0.0, t_d2h_ = 0.0;

    void build_jhalf(double condition);
};

}  // namespace psi

#endif  // USING_cuEST
#endif  // THREE_INDEX_CUESTRAWDF_H
