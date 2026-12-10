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

#include "dlpno.h"
#ifdef USING_cuEST
#include "dlpno_gpu_triples.h"
#endif
#include "sparse.h"

#include "psi4/lib3index/3index.h"
#include "psi4/libdiis/diismanager.h"
#include "psi4/libfock/cubature.h"
#include "psi4/libfock/points.h"
#include "psi4/libmints/basisset.h"
#include "psi4/libmints/integral.h"
#include "psi4/libmints/local.h"
#include "psi4/libmints/matrix.h"
#include "psi4/libmints/mintshelper.h"
#include "psi4/libmints/molecule.h"
#include "psi4/libmints/orthog.h"
#include "psi4/libmints/twobody.h"
#include "psi4/libmints/vector.h"
#include "psi4/libpsi4util/PsiOutStream.h"
#include "psi4/libpsi4util/process.h"
#include "psi4/libqt/qt.h"

#include <ctime>
#include <algorithm>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace psi {
namespace dlpno {

DLPNOCCSD_T::DLPNOCCSD_T(SharedWavefunction ref_wfn, Options &options) : DLPNOCCSD(ref_wfn, options) {}
DLPNOCCSD_T::~DLPNOCCSD_T() {}

void DLPNOCCSD_T::print_header() {
    bool t0_only = options_.get_bool("T0_APPROXIMATION");
    std::string triples_algorithm = (t0_only) ? "SEMICANONICAL (T0)" : "ITERATIVE (T)";
    double t_cut_tno = options_.get_double("T_CUT_TNO");
    double t_cut_tno_strong_scale = options_.get_double("T_CUT_TNO_STRONG_SCALE");
    double t_cut_tno_weak_scale = options_.get_double("T_CUT_TNO_WEAK_SCALE");

    outfile->Printf("   --------------------------------------------\n");
    outfile->Printf("                    DLPNO-CCSD(T)              \n");
    outfile->Printf("                    by Andy Jiang              \n");
    outfile->Printf("               DOI: 10.1063/5.0219963          \n");
    outfile->Printf("   --------------------------------------------\n\n");
    outfile->Printf("  DLPNO convergence set to %s.\n\n", options_.get_str("PNO_CONVERGENCE").c_str());
    outfile->Printf("  Detailed DLPNO thresholds and cutoffs:\n");
    outfile->Printf("    ALGORITHM    = %6s   \n", triples_algorithm.c_str());
    outfile->Printf("    T_CUT_TNO (T0)             = %6.3e \n", t_cut_tno);
    outfile->Printf("    T_CUT_DO_TRIPLES (T0)      = %6.3e \n", options_.get_double("T_CUT_DO_TRIPLES"));
    outfile->Printf("    T_CUT_MKN_TRIPLES (T0)     = %6.3e \n", options_.get_double("T_CUT_MKN_TRIPLES"));
    outfile->Printf("    T_CUT_TRIPLES_WEAK (T0)    = %6.3e \n", options_.get_double("T_CUT_TRIPLES_WEAK"));
    outfile->Printf("    T_CUT_TNO_PRE (T0)         = %6.3e \n", options_.get_double("T_CUT_TNO_PRE"));
    outfile->Printf("    T_CUT_DO_TRIPLES_PRE (T0)  = %6.3e \n", options_.get_double("T_CUT_DO_TRIPLES_PRE"));
    outfile->Printf("    T_CUT_MKN_TRIPLES_PRE (T0) = %6.3e \n", options_.get_double("T_CUT_MKN_TRIPLES_PRE"));
    if (!t0_only) {
        outfile->Printf("    T_CUT_TNO_STRONG (T)       = %6.3e \n", t_cut_tno * t_cut_tno_strong_scale);
        outfile->Printf("    T_CUT_TNO_WEAK (T)         = %6.3e \n", t_cut_tno * t_cut_tno_weak_scale);
        outfile->Printf("    F_CUT_T (T)                = %6.3e \n", options_.get_double("F_CUT_T"));
        outfile->Printf("    T_CUT_ITER (T)             = %6.3e \n", options_.get_double("T_CUT_ITER"));
    }
    outfile->Printf("    MIN_TNOS                   = %6d   \n", options_.get_int("MIN_TNOS"));
    outfile->Printf("    TRIPLES_MAX_WEAK_PAIRS     = %6d   \n", options_.get_int("TRIPLES_MAX_WEAK_PAIRS"));
    outfile->Printf("\n\n");
}

SharedMatrix DLPNOCCSD_T::matmul_3d(SharedMatrix A, SharedMatrix X, int dim_old, int dim_new) {
    /*
    Performs the operation A'[i,j,k] = A[I,J,K] * X[i,I] * X[j,J] * X[k,K] for cube 3d tensors
    */
    if (dim_new == 0 || dim_old == 0) return std::make_shared<Matrix>(dim_new, dim_new * dim_new);

    SharedMatrix A_new = linalg::doublet(X, A, false, false);
    A_new->reshape(dim_new * dim_old, dim_old);
    A_new = linalg::doublet(A_new, X, false, true);

    // A_T[(a, b), c] = A_new[(a, c), b]. The nested loops visit the same dim_new^2 * dim_old elements in the same
    // order as a single flat loop would, without the per-element integer division and modulo to recover a, b, c.
    SharedMatrix A_T = std::make_shared<Matrix>(dim_new * dim_new, dim_old);
    const double* an = A_new->pointer()[0];
    double* at = A_T->pointer()[0];
    for (int a = 0; a < dim_new; ++a) {
        for (int b = 0; b < dim_new; ++b) {
            for (int c = 0; c < dim_old; ++c) {
                at[(a * dim_new + b) * dim_old + c] = an[(a * dim_old + c) * dim_new + b];
            }
        }
    }
    A_T = linalg::doublet(A_T, X, false, true);

    // A_new[a, (b, c)] = A_T[(a, c), b]
    A_new = std::make_shared<Matrix>(dim_new, dim_new * dim_new);
    const double* at2 = A_T->pointer()[0];
    double* out = A_new->pointer()[0];
    for (int a = 0; a < dim_new; ++a) {
        for (int b = 0; b < dim_new; ++b) {
            for (int c = 0; c < dim_new; ++c) {
                out[(a * dim_new + b) * dim_new + c] = at2[(a * dim_new + c) * dim_new + b];
            }
        }
    }

    return A_new;
}

void DLPNOCCSD_T::triples_sparsity(bool prescreening) {
    /* 
    In the prescreening step, this generates the initial list of triplets from
    strong and weak pairs ijk from strong and weak pairs ij, jk, and ik 
    (weak pairs set by TRIPLES_MAX_WEAK_PAIRS).

    In the second prescreening step, screened triplets are determined and removed
    from consideration from the rest of the computation with their energy accounted
    for by de_lccsd_t_screened_
    */

    timer_on("Triples Sparsity");

    int naocc = nalpha_ - nfrzc();
    int n_lmo_pairs = ij_to_i_j_.size();
    int npao = C_pao_->ncol();

    int MAX_WEAK_PAIRS = options_.get_int("TRIPLES_MAX_WEAK_PAIRS");

    if (prescreening) {
        int ijk = 0;
        for (int ij = 0; ij < n_lmo_pairs; ij++) {
            int i, j;
            std::tie(i, j) = ij_to_i_j_[ij];
            if (i > j) continue;
            for (int k : lmopair_to_lmos_[ij]) {
                if (i > k || j > k) continue;
                if (i == j && j == k) continue;
                int ij_weak = i_j_to_ij_weak_[i][j], ik_weak = i_j_to_ij_weak_[i][k], kj_weak = i_j_to_ij_weak_[k][j];

                int weak_pair_count = 0;
                if (ij_weak != -1) weak_pair_count += 1;
                if (ik_weak != -1) weak_pair_count += 1;
                if (kj_weak != -1) weak_pair_count += 1;

                if (weak_pair_count > MAX_WEAK_PAIRS) continue;

                ijk_to_i_j_k_.push_back(std::make_tuple(i, j, k));
                i_j_k_to_ijk_[i * naocc * naocc + j * naocc + k] = ijk;
                i_j_k_to_ijk_[i * naocc * naocc + k * naocc + j] = ijk;
                i_j_k_to_ijk_[j * naocc * naocc + i * naocc + k] = ijk;
                i_j_k_to_ijk_[j * naocc * naocc + k * naocc + i] = ijk;
                i_j_k_to_ijk_[k * naocc * naocc + i * naocc + j] = ijk;
                i_j_k_to_ijk_[k * naocc * naocc + j * naocc + i] = ijk;
                ++ijk;
            }
        }
    } else {
        std::unordered_map<int, int> i_j_k_to_ijk_new;
        std::vector<std::tuple<int, int, int>> ijk_to_i_j_k_new;

        double t_cut_triples_weak = options_.get_double("T_CUT_TRIPLES_WEAK");
        de_lccsd_t_screened_ = 0.0;

        int ijk_new = 0;
        for (int ijk = 0; ijk < ijk_to_i_j_k_.size(); ++ijk) {
            int i, j, k;
            std::tie(i, j, k) = ijk_to_i_j_k_[ijk];

            if (std::fabs(e_ijk_[ijk]) >= t_cut_triples_weak) {
                ijk_to_i_j_k_new.push_back(std::make_tuple(i, j, k));
                i_j_k_to_ijk_new[i * naocc * naocc + j * naocc + k] = ijk_new;
                i_j_k_to_ijk_new[i * naocc * naocc + k * naocc + j] = ijk_new;
                i_j_k_to_ijk_new[j * naocc * naocc + i * naocc + k] = ijk_new;
                i_j_k_to_ijk_new[j * naocc * naocc + k * naocc + i] = ijk_new;
                i_j_k_to_ijk_new[k * naocc * naocc + i * naocc + j] = ijk_new;
                i_j_k_to_ijk_new[k * naocc * naocc + j * naocc + i] = ijk_new;
                ++ijk_new;
            } else {
                de_lccsd_t_screened_ += e_ijk_[ijk];
            }
        }
        i_j_k_to_ijk_ = i_j_k_to_ijk_new;
        ijk_to_i_j_k_ = ijk_to_i_j_k_new;
    }

    int n_lmo_triplets = ijk_to_i_j_k_.size();
    int natom = molecule_->natom();
    int nbf = basisset_->nbf();

    tno_scale_.clear();
    tno_scale_.resize(n_lmo_triplets, 1.0);

    // => Local density fitting domains <= //

    SparseMap lmo_to_ribfs(naocc);
    SparseMap lmo_to_riatoms(naocc);

    double t_cut_mkn_triples = (prescreening) ? options_.get_double("T_CUT_MKN_TRIPLES_PRE") : options_.get_double("T_CUT_MKN_TRIPLES");

    std::vector<int> bf_to_center(nbf);
    for (int u = 0; u < nbf; ++u) {
        bf_to_center[u] = basisset_->function_to_center(u);
    }
    const double* const* S_ptr = reference_wavefunction_->S()->pointer();
    const double* const* C_lmo_ptr = C_lmo_->pointer();

#pragma omp parallel for schedule(static)
    for (int i = 0; i < naocc; ++i) {
        // atomic mulliken populations for this orbital
        std::vector<double> mkn_pop(natom, 0.0);
        std::vector<double> c_col(nbf);
        std::vector<double> p_diag(nbf);

        for (int u = 0; u < nbf; ++u) {
            const double c_u = C_lmo_ptr[u][i];
            c_col[u] = c_u;
            p_diag[u] = (S_ptr[u][u] * c_u) * c_u;
        }

        for (int u = 0; u < nbf; ++u) {
            const int centerU = bf_to_center[u];
            const double c_u = c_col[u];
            const double p_uu = p_diag[u];
            const double* S_u = S_ptr[u];

            for (int v = 0; v < nbf; ++v) {
                const int centerV = bf_to_center[v];
                const double p_vv = p_diag[v];

                // off-diag pops (p_uv) split between u and v prop to diag pops
                const double p_uv = (S_u[v] * c_u) * c_col[v];
                const double denom = p_uu + p_vv;
                mkn_pop[centerU] += p_uv * (p_uu / denom);
                mkn_pop[centerV] += p_uv * (p_vv / denom);
            }
        }

        // if non-zero mulliken pop on atom, include atom in the LMO's fitting domain
        for (int a = 0; a < natom; ++a) {
            if (fabs(mkn_pop[a]) > t_cut_mkn_triples) {
                lmo_to_riatoms[i].push_back(a);

                // each atom's aux orbitals are all-or-nothing for each LMO
                for (int u : atom_to_ribf_[a]) {
                    lmo_to_ribfs[i].push_back(u);
                }
            }
        }
    }

    // => PAO domains <= //

    SparseMap lmo_to_paos(naocc);

    double t_cut_do_triples = (prescreening) ? options_.get_double("T_CUT_DO_TRIPLES_PRE") : options_.get_double("T_CUT_DO_TRIPLES");

    for (size_t i = 0; i < naocc; ++i) {
        // PAO domains determined by differential overlap integral
        std::vector<int> lmo_to_paos_temp;
        for (size_t u = 0; u < nbf; ++u) {
            if (fabs(DOI_iu_->get(i, u)) > t_cut_do_triples) {
                lmo_to_paos_temp.push_back(u);
            }
        }

        // if any PAO on an atom is in the list, we take all of the PAOs on that atom
        lmo_to_paos[i] = contract_lists(lmo_to_paos_temp, atom_to_bf_);
    }

    if (!prescreening) {
        lmotriplet_to_ribfs_.clear();
        lmotriplet_to_lmos_.clear();
        lmotriplet_to_paos_.clear();
    }

    lmotriplet_to_ribfs_.resize(n_lmo_triplets);
    lmotriplet_to_lmos_.resize(n_lmo_triplets);
    lmotriplet_to_paos_.resize(n_lmo_triplets);

#pragma omp parallel for schedule(dynamic, 1)
    for (int ijk = 0; ijk < n_lmo_triplets; ++ijk) {
        int i, j, k;
        std::tie(i, j, k) = ijk_to_i_j_k_[ijk];

        lmotriplet_to_ribfs_[ijk] = merge_lists(lmo_to_ribfs[i], merge_lists(lmo_to_ribfs[j], lmo_to_ribfs[k]));
        for (int l = 0; l < naocc; ++l) {
            int il = i_j_to_ij_[i][l], jl = i_j_to_ij_[j][l], kl = i_j_to_ij_[k][l];
            if (il != -1 && jl != -1 && kl != -1) lmotriplet_to_lmos_[ijk].push_back(l);
        }
        lmotriplet_to_paos_[ijk] = merge_lists(lmo_to_paos[i], merge_lists(lmo_to_paos[j], lmo_to_paos[k]));
    }


    timer_off("Triples Sparsity");
}

void DLPNOCCSD_T::sort_triplets(double e_total) {
    /* Sorting triplets by energy values to determine strong and weak
       triplets for the iterative (T) portion of the computation */

    timer_on("Sort Triplets");

    outfile->Printf("  ==> Sorting Triplets <== \n\n");

    int n_lmo_triplets = ijk_to_i_j_k_.size();
    std::vector<std::pair<int, double>> ijk_e_pairs(n_lmo_triplets);

#pragma omp parallel for
    for (int ijk = 0; ijk < n_lmo_triplets; ++ijk) {
        ijk_e_pairs[ijk] = std::make_pair(ijk, e_ijk_[ijk]);
    }

    std::sort(ijk_e_pairs.begin(), ijk_e_pairs.end(), [&](const std::pair<int, double>& a, const std::pair<int, double>& b) {
        return (std::fabs(a.second) > std::fabs(b.second));
    });

    double e_curr = 0.0;
    double strong_scale = options_.get_double("T_CUT_TNO_STRONG_SCALE");
    double weak_scale = options_.get_double("T_CUT_TNO_WEAK_SCALE");
    is_strong_triplet_.resize(n_lmo_triplets, false);
    tno_scale_.clear();
    tno_scale_.resize(n_lmo_triplets, weak_scale);

    int strong_count = 0;
    for (int idx = 0; idx < n_lmo_triplets; ++idx) {
        is_strong_triplet_[ijk_e_pairs[idx].first] = true;
        tno_scale_[ijk_e_pairs[idx].first] = strong_scale;
        e_curr += ijk_e_pairs[idx].second;
        ++strong_count;
        if (e_curr / e_total > 0.9) break;
    }

    outfile->Printf("    Number of Strong Triplets: %6d, Total Triplets: %6d, Ratio: %.4f\n\n", strong_count, n_lmo_triplets, 
                            (double) strong_count / n_lmo_triplets);

    timer_off("Sort Triplets");
}

void DLPNOCCSD_T::tno_transform(double t_cut_tno) {
    // Computes TNOs from converged LCCSD densities of triplets ij, jk, and ik
    
    timer_on("TNO transform");

    int naocc = nalpha_ - nfrzc();
    int n_lmo_pairs = ij_to_i_j_.size();
    int n_lmo_triplets = ijk_to_i_j_k_.size();
    const int MIN_TNOS = options_.get_int("MIN_TNOS");

    X_tno_.clear();
    e_tno_.clear();
    n_tno_.clear();

    X_tno_.resize(n_lmo_triplets);
    e_tno_.resize(n_lmo_triplets);
    n_tno_.resize(n_lmo_triplets);

#ifdef USING_cuEST
    if (gpu_triples_state_) {
        DlpnoGpuTnoArgs gpu_tno_args{
            t_cut_tno,
            MIN_TNOS,
            options_.get_double("S_CUT"),
            options_,
            ijk_to_i_j_k_,
            lmotriplet_to_paos_,
            tno_scale_,
            X_tno_,
            e_tno_,
            n_tno_,
        };
        gpu_triples_state_->tno_transform_gpu(gpu_tno_args);
    } else
#endif
    {
#pragma omp parallel for schedule(dynamic, 1)
    for (int ijk = 0; ijk < n_lmo_triplets; ++ijk) {
        int i, j, k;
        std::tie(i, j, k) = ijk_to_i_j_k_[ijk];
        int ij = i_j_to_ij_[i][j], jk = i_j_to_ij_[j][k], ik = i_j_to_ij_[i][k];

        // number of PAOs in the triplet domain (before removing linear dependencies)
        int npao_ijk = lmotriplet_to_paos_[ijk].size();

        // number of auxiliary basis in the domain
        int naux_ijk = lmotriplet_to_ribfs_[ijk].size();

        //                                          //
        // ==> Canonicalize PAOs of triplet ijk <== //
        //                                          //

        auto S_pao_ijk = submatrix_rows_and_cols(*S_pao_, lmotriplet_to_paos_[ijk], lmotriplet_to_paos_[ijk]);
        auto F_pao_ijk = submatrix_rows_and_cols(*F_pao_, lmotriplet_to_paos_[ijk], lmotriplet_to_paos_[ijk]);

        SharedMatrix X_pao_ijk;
        SharedVector e_pao_ijk;
        std::tie(X_pao_ijk, e_pao_ijk) = orthocanonicalizer(S_pao_ijk, F_pao_ijk);

        F_pao_ijk = linalg::triplet(X_pao_ijk, F_pao_ijk, X_pao_ijk, true, false, false);

        // number of PAOs in the domain after removing linear dependencies
        int npao_can_ijk = X_pao_ijk->ncol();

        // S_ijk partially transformed overlap matrix
        std::vector<int> triples_ext_domain = merge_lists(lmo_to_paos_[i], merge_lists(lmo_to_paos_[j], lmo_to_paos_[k]));
        auto S_ijk = submatrix_rows_and_cols(*S_pao_, triples_ext_domain, lmotriplet_to_paos_[ijk]);
        S_ijk = linalg::doublet(S_ijk, X_pao_ijk, false, false);
        

        //                                           //
        // ==> Canonical PAOs  to Canonical TNOs <== //
        //                                           //

        size_t nvir_ijk = F_pao_ijk->nrow();

        // Construct pair densities from amplitudes
        auto D_ij = linalg::doublet(Tt_iajb_[ij], T_iajb_[ij], false, true);
        D_ij->add(linalg::doublet(Tt_iajb_[ij], T_iajb_[ij], true, false));
        if (i == j) D_ij->scale(0.5);

        auto D_jk = linalg::doublet(Tt_iajb_[jk], T_iajb_[jk], false, true);
        D_jk->add(linalg::doublet(Tt_iajb_[jk], T_iajb_[jk], true, false));
        if (j == k) D_jk->scale(0.5);

        auto D_ik = linalg::doublet(Tt_iajb_[ik], T_iajb_[ik], false, true);
        D_ik->add(linalg::doublet(Tt_iajb_[ik], T_iajb_[ik], true, false));
        if (i == k) D_ik->scale(0.5);

        // Project pair densities into combined PAO space of ijk
        std::vector<int> ij_index = index_list(triples_ext_domain, lmopair_to_paos_[ij]);
        auto S_ij = linalg::doublet(X_pno_[ij], submatrix_rows(*S_ijk, ij_index), true, false);
        D_ij = linalg::triplet(S_ij, D_ij, S_ij, true, false, false);

        std::vector<int> jk_index = index_list(triples_ext_domain, lmopair_to_paos_[jk]);
        auto S_jk = linalg::doublet(X_pno_[jk], submatrix_rows(*S_ijk, jk_index), true, false);
        D_jk = linalg::triplet(S_jk, D_jk, S_jk, true, false, false);

        std::vector<int> ik_index = index_list(triples_ext_domain, lmopair_to_paos_[ik]);
        auto S_ik = linalg::doublet(X_pno_[ik], submatrix_rows(*S_ijk, ik_index), true, false);
        D_ik = linalg::triplet(S_ik, D_ik, S_ik, true, false, false);

        // Construct triplet density from pair densities
        auto D_ijk = D_ij->clone();
        D_ijk->add(D_jk);
        D_ijk->add(D_ik);
        D_ijk->scale(1.0 / 3.0);

        // Diagonalization of triplet density gives TNOs (in basis of LMO's virtual domain)
        // as well as TNO occ numbers
        auto X_tno_ijk = std::make_shared<Matrix>("eigenvectors", nvir_ijk, nvir_ijk);
        Vector tno_occ("eigenvalues", nvir_ijk);
        D_ijk->diagonalize(*X_tno_ijk, tno_occ, descending);

        double tno_scale = tno_scale_[ijk];

        int nvir_ijk_final = 0;
        for (size_t a = 0; a < nvir_ijk; ++a) {
            if (fabs(tno_occ.get(a)) >= tno_scale * t_cut_tno || a < MIN_TNOS) {
                nvir_ijk_final++;
            }
        }

        nvir_ijk_final = std::max(1, nvir_ijk_final);

        Dimension zero(1);
        Dimension dim_final(1);
        dim_final.fill(nvir_ijk_final);

        // This transformation gives orbitals that are orthonormal but not canonical
        X_tno_ijk = X_tno_ijk->get_block({zero, X_tno_ijk->rowspi()}, {zero, dim_final});
        tno_occ = tno_occ.get_block({zero, dim_final});

        SharedMatrix tno_canon;
        SharedVector e_tno_ijk;
        std::tie(tno_canon, e_tno_ijk) = canonicalizer(X_tno_ijk, F_pao_ijk);

        X_tno_ijk = linalg::doublet(X_tno_ijk, tno_canon, false, false);
        X_tno_ijk = linalg::doublet(X_pao_ijk, X_tno_ijk, false, false);

        X_tno_[ijk] = X_tno_ijk;
        e_tno_[ijk] = e_tno_ijk;
        n_tno_[ijk] = X_tno_ijk->ncol();
    }
    }

    int tno_count_total = 0, tno_count_min = C_pao_->ncol(), tno_count_max = 0;
    for (int ijk = 0; ijk < n_lmo_triplets; ++ijk) {
        tno_count_total += n_tno_[ijk];
        tno_count_min = std::min(tno_count_min, n_tno_[ijk]);
        tno_count_max = std::max(tno_count_max, n_tno_[ijk]);
    }

    // (n + 3 choose 3) minus triples from the same orbital (iii)
    size_t n_total_possible = (naocc + 2) * (naocc + 1) * (naocc) / 6 - naocc;

    outfile->Printf("  \n");
    outfile->Printf("    Number of (Unique) Local MO triplets: %d\n", n_lmo_triplets);
    outfile->Printf("    Max Number of Possible (Unique) LMO Triplets: %d (Ratio: %.4f)\n", n_total_possible,
                    (double)n_lmo_triplets / n_total_possible);
    outfile->Printf("    Natural Orbitals per Local MO triplet:\n");
    outfile->Printf("      Avg: %3d NOs \n", tno_count_total / n_lmo_triplets);
    outfile->Printf("      Min: %3d NOs \n", tno_count_min);
    outfile->Printf("      Max: %3d NOs \n", tno_count_max);
    outfile->Printf("  \n");

    timer_off("TNO transform");
}

void DLPNOCCSD_T::estimate_memory() {
    outfile->Printf("\n  ==> DLPNO-(T) Memory Requirements <== \n\n");

    int n_lmo_triplets = ijk_to_i_j_k_.size();

    size_t tno_total_memory = 0;
#pragma omp parallel for reduction(+ : tno_total_memory)
    for (int ijk = 0; ijk < n_lmo_triplets; ++ijk) {
        tno_total_memory += n_tno_[ijk] * n_tno_[ijk] * n_tno_[ijk];
    }

    // Depending on which intermediates are written to disk, the RAM usage varies
    double W3_memory = tno_total_memory;
    double V3_memory = tno_total_memory;
    double T3_memory = tno_total_memory;

    // Write W and V intermediates to disk (this is more efficient than writing amplitudes)
    write_intermediates_ = options_.get_bool("WRITE_TRIPLES_INTERMEDIATES");
    if (write_intermediates_) W3_memory = 0.0, V3_memory = 0.0;

    // Write T3 amplitudes to disk (this should only be turned on as a last resort)
    write_amplitudes_ = options_.get_bool("WRITE_TRIPLES_AMPLITUDES");
    if (write_amplitudes_) T3_memory = 0.0;

    size_t total_memory = qij_memory_ + qia_memory_ + qab_memory_ + W3_memory + V3_memory + T3_memory;

    // 1 GB = 1000^3 = 10^9 Bytes
    const double DOUBLES_TO_GB = pow(10.0, -9) * sizeof(double);
    const double WORDS_TO_GB = pow(10.0, -9);

    outfile->Printf("    (q | i j) integrals    : %.3f [GB]\n", qij_memory_ * DOUBLES_TO_GB);
    outfile->Printf("    (q | i a) integrals    : %.3f [GB]\n", qia_memory_ * DOUBLES_TO_GB);
    outfile->Printf("    (q | a b) integrals    : %.3f [GB]\n", qab_memory_ * DOUBLES_TO_GB);
    outfile->Printf("    W_{ijk}^{abc}          : %.3f [GB]\n", W3_memory * DOUBLES_TO_GB);
    outfile->Printf("    V_{ijk}^{abc}          : %.3f [GB]\n", V3_memory * DOUBLES_TO_GB);
    outfile->Printf("    T_{ijk}^{abc}          : %.3f [GB]\n", T3_memory * DOUBLES_TO_GB);
    outfile->Printf("    Total Memory Required  : %.3f [GB]\n", total_memory * DOUBLES_TO_GB);
    outfile->Printf("    Total Memory Given     : %.3f [GB]\n\n", memory_ * WORDS_TO_GB);
    

    // Memory checks!!!
    bool memory_changed = false;

    if (toggle_memory_ && !write_intermediates_ && total_memory * sizeof(double) > 0.9 * memory_) {
        outfile->Printf("  Total Required Memory is more than 90%% of Available Memory!\n");
        outfile->Printf("    Attempting to switch to disk IO for W and V intermediates...\n");

        total_memory -= (W3_memory + V3_memory);
        W3_memory = 0.0, V3_memory = 0.0;
        write_intermediates_ = true;
        memory_changed = true;
        outfile->Printf("    Required Memory Reduced to %.3f [GB]\n\n", total_memory * DOUBLES_TO_GB);
    }

    if (toggle_memory_ && !write_amplitudes_ && total_memory * sizeof(double) > 0.9 * memory_) {
        outfile->Printf("  Total Required Memory is (still) more than 90%% of Available Memory!\n");
        outfile->Printf("    Attempting to switch to disk IO for T3 amplitudes...\n");

        total_memory -= T3_memory;
        T3_memory = 0.0;
        write_amplitudes_ = true;
        memory_changed = true;
        outfile->Printf("    Required Memory Reduced to %.3f [GB]\n\n", total_memory * DOUBLES_TO_GB);
    }

    // This will likely never be executed, barring a pathological case 
    // (as the memory here is less than what is needed for CCSD)
    if (toggle_memory_ && total_memory * sizeof(double) > 0.9 * memory_) {
        outfile->Printf("  Total Required Memory is (still) more than 90%% of Available Memory!\n");
        throw PSIEXCEPTION("   Too little memory given for DLPNO-(T) Algorithm!");
    }

    if (memory_changed) {
        outfile->Printf("\n  ==> (Updated) DLPNO-(T) Memory Requirements <== \n\n");
        outfile->Printf("    (q | i j) integrals    : %.3f [GB]\n", qij_memory_ * DOUBLES_TO_GB);
        outfile->Printf("    (q | i a) integrals    : %.3f [GB]\n", qia_memory_ * DOUBLES_TO_GB);
        outfile->Printf("    (q | a b) integrals    : %.3f [GB]\n", qab_memory_ * DOUBLES_TO_GB);
        outfile->Printf("    W_{ijk}^{abc}          : %.3f [GB]\n", W3_memory * DOUBLES_TO_GB);
        outfile->Printf("    V_{ijk}^{abc}          : %.3f [GB]\n", T3_memory * DOUBLES_TO_GB);
        outfile->Printf("    T_{ijk}^{abc}          : %.3f [GB]\n", V3_memory * DOUBLES_TO_GB);
        outfile->Printf("    Total Memory Required  : %.3f [GB]\n", total_memory * DOUBLES_TO_GB);
        outfile->Printf("    Total Memory Given     : %.3f [GB]\n\n", memory_ * WORDS_TO_GB);
        
    }

    if (write_intermediates_) {
        outfile->Printf("    Writing W_{ijk}^{abc} and W_{ijk}^{abc} to disk...\n\n");
    }

    if (write_amplitudes_) {
        outfile->Printf("    Writing T_{ijk}^{abc} to disk...\n\n");
    }
    
    if (!write_intermediates_ && !write_amplitudes_) {
        outfile->Printf("    Storing all X_{ijk}^{abc} quantities in RAM...\n\n");
    }
}

double DLPNOCCSD_T::compute_lccsd_t0(bool save_memory) {
    timer_on("LCCSD(T0)");

    int naocc = nalpha_ - nfrzc();
    int n_lmo_triplets = ijk_to_i_j_k_.size();

    double E_T0 = 0.0;

    if (save_memory) {
        W_iajbkc_.resize(n_lmo_triplets);
        V_iajbkc_.resize(n_lmo_triplets);
        T_iajbkc_.resize(n_lmo_triplets);
    }

    e_ijk_.clear();
    e_ijk_.resize(n_lmo_triplets, 0.0);

    std::time_t time_start = std::time(nullptr);
    std::time_t time_lap = std::time(nullptr);

    std::vector<int> ijk_sorted_by_cost;
#ifdef USING_cuEST
    if (gpu_triples_state_) {
        std::vector<int> fallback_triplets;
        DlpnoGpuT0Args gpu_t0_args{
            save_memory,
            write_intermediates_,
            write_amplitudes_,
            options_,
            psio_,
            ijk_to_i_j_k_,
            lmotriplet_to_ribfs_,
            lmotriplet_to_lmos_,
            lmotriplet_to_paos_,
            X_tno_,
            e_tno_,
            n_tno_,
            qij_,
            qia_,
            qab_,
            riatom_to_lmos_ext_dense_,
            riatom_to_paos_ext_dense_,
            riatom_to_pao_pairs_dense_,
            e_ijk_,
            W_iajbkc_,
            V_iajbkc_,
            T_iajbkc_,
            fallback_triplets,
        };
        E_T0 = gpu_triples_state_->compute_lccsd_t0_gpu(gpu_t0_args);
        ijk_sorted_by_cost = std::move(fallback_triplets);
    } else
#endif
    {
        // Sort Triplets by the approximate number of operations (for maximal parallel efficiency)
        std::vector<std::pair<int, size_t>> ijk_cost_tuple(n_lmo_triplets);

#pragma omp parallel for
        for (int ijk = 0; ijk < n_lmo_triplets; ++ijk) {
            const int npao_ijk = lmotriplet_to_paos_[ijk].size();
            const int naux_ijk = lmotriplet_to_ribfs_[ijk].size();

            // Cost of transforming q_vv from PAO to TNO basis
            size_t cost = naux_ijk * n_tno_[ijk] * npao_ijk * npao_ijk;
            cost += naux_ijk * n_tno_[ijk] * n_tno_[ijk] * npao_ijk;

            ijk_cost_tuple[ijk] = std::make_pair(ijk, cost);
        }

        std::sort(ijk_cost_tuple.begin(), ijk_cost_tuple.end(), [&](const std::pair<int, size_t>& a, const std::pair<int, size_t>& b) {
            return (a.second > b.second);
        });

        ijk_sorted_by_cost.resize(n_lmo_triplets);

#pragma omp parallel for
        for (int ijk_idx = 0; ijk_idx < n_lmo_triplets; ++ijk_idx) {
            ijk_sorted_by_cost[ijk_idx] = ijk_cost_tuple[ijk_idx].first;
        }
    }

    const int n_host_triplets = static_cast<int>(ijk_sorted_by_cost.size());
#pragma omp parallel for schedule(dynamic) reduction(+ : E_T0)
    for (int ijk_idx = 0; ijk_idx < n_host_triplets; ++ijk_idx) {
        // Triplets assigned to threads dynamically, sorted in descending order of cost
        // This maximizes parallel efficiency
        int ijk = ijk_sorted_by_cost[ijk_idx];

        int i, j, k;
        std::tie(i, j, k) = ijk_to_i_j_k_[ijk];
        int ij = i_j_to_ij_[i][j], jk = i_j_to_ij_[j][k], ik = i_j_to_ij_[i][k];

        int ntno_ijk = n_tno_[ijk];

        if (ntno_ijk == 0) continue;

        int thread = 0;
#ifdef _OPENMP
        thread = omp_get_thread_num();
#endif

        if (thread == 0) timer_on("LCCSD(T0): Setup Integrals");

        // => Step 1: Compute all necessary integrals

        // number of LMOs in the triplet domain
        const int nlmo_ijk = lmotriplet_to_lmos_[ijk].size();
        // number of PAOs in the triplet domain (before removing linear dependencies)
        const int npao_ijk = lmotriplet_to_paos_[ijk].size();
        // number of auxiliary functions in the triplet domain
        const int naux_ijk = lmotriplet_to_ribfs_[ijk].size();

        // number of PAOs in the pair domains of ij, jk, and ik
        const int npao_ij = lmopair_to_paos_[ij].size(), npao_jk = lmopair_to_paos_[jk].size(), npao_ik = lmopair_to_paos_[ik].size();

        /// => Build (i a_ijk | b_ijk d_jk) and (k c_ijk | j l) integrals <= ///

        auto q_iv = std::make_shared<Matrix>(naux_ijk, npao_ijk); // (Q_{ijk} | i u_{ijk})
        auto q_jv = std::make_shared<Matrix>(naux_ijk, npao_ijk); // (Q_{ijk} | j u_{ijk})
        auto q_kv = std::make_shared<Matrix>(naux_ijk, npao_ijk); // (Q_{ijk} | k u_{ijk})

        auto q_io = std::make_shared<Matrix>(naux_ijk, nlmo_ijk); // (Q_{ijk} | m_{ijk} i)
        auto q_jo = std::make_shared<Matrix>(naux_ijk, nlmo_ijk); // (Q_{ijk} | m_{ijk} j)
        auto q_ko = std::make_shared<Matrix>(naux_ijk, nlmo_ijk); // (Q_{ijk} | m_{ijk} k)

        auto q_vv = std::make_shared<Matrix>(naux_ijk, ntno_ijk * ntno_ijk); // (Q_{ijk} | a_{ijk} b_{ijk})

        const std::vector<int>& lmos_ijk = lmotriplet_to_lmos_[ijk];
        const std::vector<int>& paos_ijk = lmotriplet_to_paos_[ijk];
        const std::vector<int>& ribfs_ijk = lmotriplet_to_ribfs_[ijk];
        double* X_tno = X_tno_[ijk]->pointer()[0];       // (u_{ijk}, a_{ijk}); non-const for C_DGEMM
        Matrix q_vv_pao(npao_ijk, npao_ijk);              // (Q_{ijk} | u_{ijk} v_{ijk}) for one Q
        std::vector<double> X_q(static_cast<size_t>(ntno_ijk) * npao_ijk);
        std::vector<int> lmo_idx(nlmo_ijk);
        std::vector<int> pao_idx(npao_ijk);
        std::vector<std::pair<int, int>> qab_map;
        int prev_center = -1;
        int i_q = -1, j_q = -1, k_q = -1;

        for (int q_ijk = 0; q_ijk < naux_ijk; q_ijk++) {
            const int q = ribfs_ijk[q_ijk];
            const int centerq = ribasis_->function_to_center(q);
            if (centerq != prev_center) {
                prev_center = centerq;
                const std::vector<int>& lmo_dense = riatom_to_lmos_ext_dense_[centerq];
                const std::vector<int>& pao_dense = riatom_to_paos_ext_dense_[centerq];
                const std::vector<std::vector<int>>& pao_pair_dense = riatom_to_pao_pairs_dense_[centerq];
                i_q = lmo_dense[i];
                j_q = lmo_dense[j];
                k_q = lmo_dense[k];
                for (int l_ijk = 0; l_ijk < nlmo_ijk; ++l_ijk) {
                    lmo_idx[l_ijk] = lmo_dense[lmos_ijk[l_ijk]];
                }
                for (int u_ijk = 0; u_ijk < npao_ijk; ++u_ijk) {
                    pao_idx[u_ijk] = pao_dense[paos_ijk[u_ijk]];
                }
                qab_map.clear();
                for (int u_ijk = 0; u_ijk < npao_ijk; ++u_ijk) {
                    const std::vector<int>& pair_row = pao_pair_dense[paos_ijk[u_ijk]];
                    const int row_off = u_ijk * npao_ijk;
                    for (int v_ijk = 0; v_ijk < npao_ijk; ++v_ijk) {
                        const int uv_idx = pair_row[paos_ijk[v_ijk]];
                        if (uv_idx != -1) {
                            qab_map.emplace_back(row_off + v_ijk, uv_idx);
                        }
                    }
                }
            }

            const double* qij_i = qij_[q]->pointer()[i_q];
            const double* qij_j = qij_[q]->pointer()[j_q];
            const double* qij_k = qij_[q]->pointer()[k_q];
            double* dst_io = q_io->pointer()[q_ijk];
            double* dst_jo = q_jo->pointer()[q_ijk];
            double* dst_ko = q_ko->pointer()[q_ijk];
            for (int l_ijk = 0; l_ijk < nlmo_ijk; ++l_ijk) {
                const int l_q = lmo_idx[l_ijk];
                dst_io[l_ijk] = qij_i[l_q];
                dst_jo[l_ijk] = qij_j[l_q];
                dst_ko[l_ijk] = qij_k[l_q];
            }

            const double* qia_i = qia_[q]->pointer()[i_q];
            const double* qia_j = qia_[q]->pointer()[j_q];
            const double* qia_k = qia_[q]->pointer()[k_q];
            double* dst_iv = q_iv->pointer()[q_ijk];
            double* dst_jv = q_jv->pointer()[q_ijk];
            double* dst_kv = q_kv->pointer()[q_ijk];
            for (int u_ijk = 0; u_ijk < npao_ijk; ++u_ijk) {
                const int u_q = pao_idx[u_ijk];
                dst_iv[u_ijk] = qia_i[u_q];
                dst_jv[u_ijk] = qia_j[u_q];
                dst_kv[u_ijk] = qia_k[u_q];
            }

            q_vv_pao.zero();
            const double* qab_q = (qab_[q]->rowdim() > 0) ? qab_[q]->pointer()[0] : nullptr;
            if (qab_q) {
                double* q_vv_dst = q_vv_pao.pointer()[0];
                for (const auto& entry : qab_map) {
                    q_vv_dst[entry.first] = qab_q[entry.second];
                }
            }

            // (Q | a b) = X^T (Q | u v) X, written straight into row Q of q_vv
            // naux_{ijk} * npao_{ijk}^{2} * ntno_{ijk} (this is the most expensive operation in this loop)
            if (npao_ijk > 0) {
                C_DGEMM('T', 'N', ntno_ijk, npao_ijk, npao_ijk, 1.0, X_tno, ntno_ijk, q_vv_pao.pointer()[0], npao_ijk,
                        0.0, X_q.data(), npao_ijk);
                C_DGEMM('N', 'N', ntno_ijk, ntno_ijk, npao_ijk, 1.0, X_q.data(), npao_ijk, X_tno, ntno_ijk, 0.0,
                        q_vv->pointer()[q_ijk], ntno_ijk);
            }
        } // end q_ijk

        q_iv = linalg::doublet(q_iv, X_tno_[ijk]); // (Q_{ijk} | i u_{ijk}) -> (Q_{ijk} | i a_{ijk})
        q_jv = linalg::doublet(q_jv, X_tno_[ijk]); // (Q_{ijk} | j u_{ijk}) -> (Q_{ijk} | j a_{ijk})
        q_kv = linalg::doublet(q_kv, X_tno_[ijk]); // (Q_{ijk} | k u_{ijk}) -> (Q_{ijk} | k a_{ijk})

        // Factor local Coulomb metric A = L L^T once; apply L^{-1} to all six three-index tensors,
        // then L^{-T} to the clones of q_iv/q_jv/q_kv to obtain A^{-1} Q for contracting with raw q_vv.
        MetricFactor metric_factor(*full_metric_, ribfs_ijk);
        metric_factor.apply_half(*q_iv);
        metric_factor.apply_half(*q_jv);
        metric_factor.apply_half(*q_kv);
        metric_factor.apply_half(*q_io);
        metric_factor.apply_half(*q_jo);
        metric_factor.apply_half(*q_ko);

        auto q_iv_clone = q_iv->clone();
        auto q_jv_clone = q_jv->clone();
        auto q_kv_clone = q_kv->clone();
        metric_factor.apply_half_transpose(*q_iv_clone);
        metric_factor.apply_half_transpose(*q_jv_clone);
        metric_factor.apply_half_transpose(*q_kv_clone);

        if (thread == 0) timer_off("LCCSD(T0): Setup Integrals");

        if (thread == 0) timer_on("LCCSD(T0): Contract Integrals");

        // W integrals
        auto K_ivvv = linalg::doublet(q_iv_clone, q_vv, true, false); // (i a_{ijk} | b_{ijk} d_{ijk})
        auto K_jvvv = linalg::doublet(q_jv_clone, q_vv, true, false); // (j b_{ijk} | c_{ijk} d_{ijk})
        auto K_kvvv = linalg::doublet(q_kv_clone, q_vv, true, false); // (k c_{ijk} | a_{ijk} d_{ijk})

        auto K_iojv = linalg::doublet(q_io, q_jv, true, false); // (i l_{ijk} | j b_{ijk})
        auto K_joiv = linalg::doublet(q_jo, q_iv, true, false); // (j l_{ijk} | i a_{ijk})
        auto K_kojv = linalg::doublet(q_ko, q_jv, true, false); // (k l_{ijk} | j b_{ijk})
        auto K_jokv = linalg::doublet(q_jo, q_kv, true, false); // (j l_{ijk} | k c_{ijk})
        auto K_iokv = linalg::doublet(q_io, q_kv, true, false); // (i l_{ijk} | k c_{ijk})
        auto K_koiv = linalg::doublet(q_ko, q_iv, true, false); // (k l_{ijk} | i a_{ijk})

        // V integrals
        auto K_jk = linalg::doublet(q_jv, q_kv, true, false); // (j b_{ijk} | k c_{ijk})
        auto K_ik = linalg::doublet(q_iv, q_kv, true, false); // (i a_{ijk} | k c_{ijk})
        auto K_ij = linalg::doublet(q_iv, q_jv, true, false); // (i a_{ijk} | j b_{ijk})

        // S integrals (semi-direct algorithm)
        std::vector<int> triples_ext_domain = merge_lists(lmo_to_paos_[i], merge_lists(lmo_to_paos_[j], lmo_to_paos_[k]));
        for (int l_ijk = 0; l_ijk < lmotriplet_to_lmos_[ijk].size(); ++l_ijk) {
            int l = lmotriplet_to_lmos_[ijk][l_ijk];
            triples_ext_domain = merge_lists(triples_ext_domain, lmo_to_paos_[l]);
        }
        auto S_ijk = submatrix_rows_and_cols(*S_pao_, triples_ext_domain, lmotriplet_to_paos_[ijk]);
        S_ijk = linalg::doublet(S_ijk, X_tno_[ijk], false, false);

        // => Step 1: Compute W_ijk (Jiang Eq. 109) <= //
        // W_{ijk}^{abc} = P_{ijk}^{abc}[(ia|bd)t_{kj}^{cd} - t_{il}^{ab}(jl|kc)]
        // P_{ijk}^{abc} is explicitly applied through the perms

        std::stringstream w_name;
        w_name << "W " << (ijk);
        auto W_ijk = std::make_shared<Matrix>(w_name.str(), ntno_ijk, ntno_ijk * ntno_ijk);
        W_ijk->zero();

        std::vector<std::tuple<int, int, int>> perms = {std::make_tuple(i, j, k), std::make_tuple(i, k, j),
                                                        std::make_tuple(j, i, k), std::make_tuple(j, k, i),
                                                        std::make_tuple(k, i, j), std::make_tuple(k, j, i)};
        std::vector<SharedMatrix> Wperms(perms.size());

        std::vector<SharedMatrix> K_ovvv_list = {K_ivvv, K_ivvv, K_jvvv, K_jvvv, K_kvvv, K_kvvv};
        std::vector<SharedMatrix> K_ooov_list = {K_jokv, K_kojv, K_iokv, K_koiv, K_iojv, K_joiv};

        if (thread == 0) timer_off("LCCSD(T0): Contract Integrals");

        if (thread == 0) timer_on("LCCSD(T0): Form W");

        // t_{il}^{ab} projected into the TNO space of ijk, one row per l: T_l[l, (a, b)]. Perms come in pairs
        // sharing their first index (i, j, k each lead two), so each stack serves two perms.
        const int nlmo_trip = lmotriplet_to_lmos_[ijk].size();
        const size_t ntno2 = static_cast<size_t>(ntno_ijk) * ntno_ijk;
        Matrix T_l(nlmo_trip, ntno2);
        Matrix T_il(ntno_ijk, ntno_ijk);
        std::vector<double> work;  // scratch for accumulate_triplet

        const bool use_fia_triples = brueckner_iter_ && F_lmo_pao_ && options_.get_bool("DLPNO_BRUECKNER_TRIPLES_FIA");
        SharedMatrix T_jk_tno, T_ik_tno, T_ij_tno;

        for (int idx = 0; idx < perms.size(); ++idx) {
            int i, j, k;
            std::tie(i, j, k) = perms[idx];

            int ij = i_j_to_ij_[i][j], jk = i_j_to_ij_[j][k], ik = i_j_to_ij_[i][k];
            int kj = ij_to_ji_[jk];

            Wperms[idx] = std::make_shared<Matrix>(ntno_ijk, ntno_ijk * ntno_ijk);

            // Compute overlap between TNOs of triplet ijk and PNOs of pair kj
            std::vector<int> kj_idx_list = index_list(triples_ext_domain, lmopair_to_paos_[kj]);
            auto S_kj_ijk = linalg::doublet(X_pno_[kj], submatrix_rows(*S_ijk, kj_idx_list), true, false);
            // (c_{kj}, d_{kj}) -> (c_{ijk}, d_{ijk})
            auto T_kj = linalg::triplet(S_kj_ijk, T_iajb_[kj], S_kj_ijk, true, false, false);
            if (use_fia_triples) {
                if (idx == 1) T_jk_tno = T_kj;       // perms[1]=(i,k,j) -> kj=(j,k) -> T_{jk}^{bc}
                else if (idx == 3) T_ik_tno = T_kj;  // perms[3]=(j,k,i) -> kj=(i,k) -> T_{ik}^{ac}
                else if (idx == 5) T_ij_tno = T_kj;  // perms[5]=(k,j,i) -> kj=(i,j) -> T_{ij}^{ab}
            }

            // Jiang Eq. 109a
            // W_{ijk}^{abc} += (ia|bd)t_{kj}^{cd}, with (ia|bd) stored as (a, b * d) and read as (a * b, d)
            C_DGEMM('N', 'T', ntno2, ntno_ijk, ntno_ijk, 1.0, K_ovvv_list[idx]->pointer()[0], ntno_ijk,
                    T_kj->pointer()[0], ntno_ijk, 0.0, Wperms[idx]->pointer()[0], ntno_ijk);

            if (idx % 2 == 0) {
                for (int l_ijk = 0; l_ijk < nlmo_trip; ++l_ijk) {
                    int l = lmotriplet_to_lmos_[ijk][l_ijk];
                    int il = i_j_to_ij_[i][l];

                    // Compute overlap between TNOs of triplet ijk and PNOs of pair il
                    std::vector<int> il_idx_list = index_list(triples_ext_domain, lmopair_to_paos_[il]);
                    auto S_il_ijk = linalg::doublet(X_pno_[il], submatrix_rows(*S_ijk, il_idx_list), true, false);
                    // (a_{il}, b_{il}) -> (a_{ijk}, b_{ijk})
                    T_il.zero();
                    accumulate_triplet(1.0, *S_il_ijk, true, *T_iajb_[il], false, *S_il_ijk, false, T_il, work);
                    std::copy_n(T_il.pointer()[0], ntno2, T_l.pointer()[l_ijk]);
                }
            }

            // Jiang Eq. 109b
            // W_{ijk}^{abc} -= t_{il}^{ab}(jl|kc), summed over l: W[(a, b), c] -= T_l[l, (a, b)]^T K[l, c]
            if (nlmo_trip > 0) {
                C_DGEMM('T', 'N', ntno2, ntno_ijk, nlmo_trip, -1.0, T_l.pointer()[0], ntno2,
                        K_ooov_list[idx]->pointer()[0], ntno_ijk, 1.0, Wperms[idx]->pointer()[0], ntno_ijk);
            }
        }

        // Encapsulates the P_{ijk}^{abc} permutation
        // Reminder: P_{ijk}^{abc}X_{ijk}^{abc} =>
        // X_{ijk}^{abc} + X_{ikj}^{acb} + X_{jik}^{bac} + X_{jki}^{bca} + X_{kij}^{cab} + X_{kji}^{cba}
        for (int a_ijk = 0; a_ijk < ntno_ijk; a_ijk++) {
            for (int b_ijk = 0; b_ijk < ntno_ijk; b_ijk++) {
                for (int c_ijk = 0; c_ijk < ntno_ijk; c_ijk++) {
                    (*W_ijk)(a_ijk, b_ijk *ntno_ijk + c_ijk) =
                        (*Wperms[0])(a_ijk, b_ijk * ntno_ijk + c_ijk) + (*Wperms[1])(a_ijk, c_ijk * ntno_ijk + b_ijk) +
                        (*Wperms[2])(b_ijk, a_ijk * ntno_ijk + c_ijk) + (*Wperms[3])(b_ijk, c_ijk * ntno_ijk + a_ijk) +
                        (*Wperms[4])(c_ijk, a_ijk * ntno_ijk + b_ijk) + (*Wperms[5])(c_ijk, b_ijk * ntno_ijk + a_ijk);
                }
            }
        }

        if (thread == 0) timer_off("LCCSD(T0): Form W");

        if (thread == 0) timer_on("LCCSD(T0): Form V");

        // => Step 2: Compute V_ijk (Jiang Eq. 110) <= //
        // V_{ijk}^{abc} = W_{ijk}^{abc} + T_{i}^{a}(jb|kc) + T_{j}^{b}(ia|kc) + T_{k}^{c}(ia|jb)

        auto V_ijk = W_ijk->clone();
        std::stringstream v_name;
        v_name << "V " << (ijk);
        V_ijk->set_name(v_name.str());

        // Compute overlap between TNOs of triplet ijk and PNOs of pair ii, jj, and kk
        int ii = i_j_to_ij_[i][i];
        std::vector<int> ii_idx_list = index_list(triples_ext_domain, lmopair_to_paos_[ii]);
        auto S_ii_ijk = linalg::doublet(X_pno_[ii], submatrix_rows(*S_ijk, ii_idx_list), true, false);

        int jj = i_j_to_ij_[j][j];
        std::vector<int> jj_idx_list = index_list(triples_ext_domain, lmopair_to_paos_[jj]);
        auto S_jj_ijk = linalg::doublet(X_pno_[jj], submatrix_rows(*S_ijk, jj_idx_list), true, false);

        int kk = i_j_to_ij_[k][k];
        std::vector<int> kk_idx_list = index_list(triples_ext_domain, lmopair_to_paos_[kk]);
        auto S_kk_ijk = linalg::doublet(X_pno_[kk], submatrix_rows(*S_ijk, kk_idx_list), true, false);

        // Transform singles amplitude to TNO space
        auto T_i = linalg::doublet(S_ii_ijk, T_ia_[i], true, false); // (i, a_{ii}) -> (i, a_{ijk})
        auto T_j = linalg::doublet(S_jj_ijk, T_ia_[j], true, false); // (j, b_{ii}) -> (j, b_{ijk})
        auto T_k = linalg::doublet(S_kk_ijk, T_ia_[k], true, false); // (k, c_{ii}) -> (k, c_{ijk})

        for (int a_ijk = 0; a_ijk < ntno_ijk; a_ijk++) {
            for (int b_ijk = 0; b_ijk < ntno_ijk; b_ijk++) {
                for (int c_ijk = 0; c_ijk < ntno_ijk; c_ijk++) {
                    (*V_ijk)(a_ijk, b_ijk * ntno_ijk + c_ijk) += (*T_i)(a_ijk, 0) * (*K_jk)(b_ijk, c_ijk) +
                        (*T_j)(b_ijk, 0) * (*K_ik)(a_ijk, c_ijk) + (*T_k)(c_ijk, 0) * (*K_ij)(a_ijk, b_ijk);
                } // end c_ijk
            } // end b_ijk
        } // end a_ijk

        // Non-canonical Brueckner occupied-virtual Fock term (Jiang et al., arXiv:2611.06600 Eq. 23):
        //   V_{ijk}^{abc} += F_{i a_{ijk}} T_{jk}^{b_{ijk} c_{ijk}} + F_{j b_{ijk}} T_{ik}^{a_{ijk} c_{ijk}}
        //                  + F_{k c_{ijk}} T_{ij}^{a_{ijk} b_{ijk}}
        if (use_fia_triples) {
            auto f_ijk = submatrix_rows_and_cols(*F_lmo_pao_, std::vector<int>{i, j, k}, lmotriplet_to_paos_[ijk]);
            auto F_tno = linalg::doublet(f_ijk, X_tno_[ijk], false, false);  // (3, ntno_ijk)
            const double* f_i = F_tno->pointer()[0];
            const double* f_j = F_tno->pointer()[1];
            const double* f_k = F_tno->pointer()[2];
            double** Tjk_p = T_jk_tno->pointer();
            double** Tik_p = T_ik_tno->pointer();
            double** Tij_p = T_ij_tno->pointer();
            for (int a_ijk = 0; a_ijk < ntno_ijk; a_ijk++) {
                const double fia = f_i[a_ijk];
                const double* Tik_a = Tik_p[a_ijk];
                const double* Tij_a = Tij_p[a_ijk];
                double* V_a = V_ijk->pointer()[a_ijk];
                for (int b_ijk = 0; b_ijk < ntno_ijk; b_ijk++) {
                    const double fjb = f_j[b_ijk];
                    const double Tij_ab = Tij_a[b_ijk];
                    const double* Tjk_b = Tjk_p[b_ijk];
                    double* V_ab = V_a + b_ijk * ntno_ijk;
                    for (int c_ijk = 0; c_ijk < ntno_ijk; c_ijk++) {
                        V_ab[c_ijk] += fia * Tjk_b[c_ijk] + fjb * Tik_a[c_ijk] + f_k[c_ijk] * Tij_ab;
                    }
                }
            }
        }

        if (thread == 0) timer_off("LCCSD(T0): Form V");

        // Step 3: Compute T0 energy through amplitudes (Jiang Eq. 53)

        // T_{ijk}^{abc} = W_{ijk}^{abc} (\eps_{ijk}^{abc})^{-1} 
        // (initial semicanonical T3 amplitudes)
        auto T_ijk = W_ijk->clone();
        std::stringstream t_name;
        t_name << "T " << (ijk);
        T_ijk->set_name(t_name.str());

        for (int a_ijk = 0; a_ijk < ntno_ijk; a_ijk++) {
            for (int b_ijk = 0; b_ijk < ntno_ijk; b_ijk++) {
                for (int c_ijk = 0; c_ijk < ntno_ijk; c_ijk++) {
                    (*T_ijk)(a_ijk, b_ijk *ntno_ijk + c_ijk) =
                        -(*T_ijk)(a_ijk, b_ijk * ntno_ijk + c_ijk) /
                        (e_tno_[ijk]->get(a_ijk) + e_tno_[ijk]->get(b_ijk) + e_tno_[ijk]->get(c_ijk) - (*F_lmo_)(i, i) -
                         (*F_lmo_)(j, j) - (*F_lmo_)(k, k));
                }
            }
        }

        /* E_{(T)} = prefactor * T_{ijk}^{abc} * (8 V_{ijk}^{abc} - 4 V_{ijk}^{bac} - 4 V_{ijk}^{acb}
                        - 4 V_{ijk}^{cab} + 2 V_{ijk}^{bca} + 2 V_{ijk}^{cab}) (Jiang Eq. 53) */

        double prefactor = 1.0;
        if (i == j && j == k) {
            prefactor /= 6.0;
        } else if (i == j || j == k || i == k) {
            prefactor /= 2.0;
        }

        e_ijk_[ijk] += 8.0 * prefactor * V_ijk->vector_dot(T_ijk);
        e_ijk_[ijk] -= 4.0 * prefactor * triples_permuter(V_ijk, k, j, i)->vector_dot(T_ijk);
        e_ijk_[ijk] -= 4.0 * prefactor * triples_permuter(V_ijk, i, k, j)->vector_dot(T_ijk);
        e_ijk_[ijk] -= 4.0 * prefactor * triples_permuter(V_ijk, j, i, k)->vector_dot(T_ijk);
        e_ijk_[ijk] += 2.0 * prefactor * triples_permuter(V_ijk, j, k, i)->vector_dot(T_ijk);
        e_ijk_[ijk] += 2.0 * prefactor * triples_permuter(V_ijk, k, i, j)->vector_dot(T_ijk);

        E_T0 += e_ijk_[ijk];

        // Step 4: Save Matrices (if doing full (T))

        if (save_memory && !write_intermediates_) {
            W_iajbkc_[ijk] = W_ijk;
            V_iajbkc_[ijk] = V_ijk;
        } else if (save_memory && write_intermediates_) {
#pragma omp critical
            W_ijk->save(psio_, PSIF_DLPNO_TRIPLES, psi::Matrix::SubBlocks);
#pragma omp critical
            V_ijk->save(psio_, PSIF_DLPNO_TRIPLES, psi::Matrix::SubBlocks);
        }

        if (save_memory && !write_amplitudes_) {
            T_iajbkc_[ijk] = T_ijk;
        } else if (save_memory && write_amplitudes_) {
#pragma omp critical
            T_ijk->save(psio_, PSIF_DLPNO_TRIPLES, psi::Matrix::SubBlocks);
        }

        if (thread == 0) {
            std::time_t time_curr = std::time(nullptr);
            int time_elapsed = (int) time_curr - (int) time_lap;
            if (time_elapsed > 60) {
                outfile->Printf("  Time Elapsed from last checkpoint %4d (s), Progress %2d %%, Amplitudes for (%6d / %6d) Triplets Computed\n", time_elapsed, 
                                    (100 * ijk_idx) / n_lmo_triplets, ijk_idx, n_lmo_triplets);
                time_lap = std::time(nullptr);
            }
        }
    }

#ifdef USING_cuEST
    if (save_memory && gpu_triples_state_ && gpu_triples_state_->has_gpu_iter_state() && n_host_triplets > 0) {
        for (int ijk : ijk_sorted_by_cost) {
            if (W_iajbkc_[ijk] && V_iajbkc_[ijk] && T_iajbkc_[ijk]) {
                gpu_triples_state_->upload_fallback_triplet_wvt(ijk, W_iajbkc_[ijk], V_iajbkc_[ijk], T_iajbkc_[ijk]);
                W_iajbkc_[ijk].reset();
                V_iajbkc_[ijk].reset();
                T_iajbkc_[ijk].reset();
            }
        }
    }
#endif

    timer_off("LCCSD(T0)");

    std::time_t time_stop = std::time(nullptr);
    int time_elapsed = (int) time_stop - (int) time_start;
    outfile->Printf("    (Relavent) Semicanonical LCCSD(T0) Computation Complete!!! Time Elapsed: %4d seconds\n\n", time_elapsed);

    return E_T0;
}

double DLPNOCCSD_T::compute_t_iteration_energy() {
    /* Jiang Eq. 53 */
    /* E_{(T)} = prefactor * T_{ijk}^{abc} *(8 V_{ijk}^{abc} - 4 V_{ijk}^{bac} - 4 V_{ijk}^{acb}
                    - 4 V_{ijk}^{cab} + 2 V_{ijk}^{bca} + 2 V_{ijk}^{cab}) */

    timer_on("Compute (T) Energy");

    int naocc = nalpha_ - nfrzc();
    int n_lmo_triplets = ijk_to_i_j_k_.size();

    double E_T = 0.0;

#pragma omp parallel for schedule(dynamic) reduction(+ : E_T)
    for (int ijk = 0; ijk < n_lmo_triplets; ++ijk) {
        int i, j, k;
        std::tie(i, j, k) = ijk_to_i_j_k_[ijk];

        int ntno_ijk = n_tno_[ijk];
        if (ntno_ijk == 0) continue;


        double prefactor = 1.0;
        if (i == j && j == k) {
            prefactor /= 6.0;
        } else if (i == j || j == k || i == k) {
            prefactor /= 2.0;
        }

        SharedMatrix V_ijk;
        SharedMatrix T_ijk;

        // Grab V3 and T3 as needed
        if (write_intermediates_) {
            std::stringstream v_name;
            v_name << "V " << (ijk);
            V_ijk = std::make_shared<Matrix>(v_name.str(), ntno_ijk, ntno_ijk * ntno_ijk);
#pragma omp critical
            V_ijk->load(psio_, PSIF_DLPNO_TRIPLES, psi::Matrix::SubBlocks);
        } else {
            V_ijk = V_iajbkc_[ijk];
        }

        if (write_amplitudes_) {
            std::stringstream t_name;
            t_name << "T " << (ijk);
            T_ijk = std::make_shared<Matrix>(t_name.str(), ntno_ijk, ntno_ijk * ntno_ijk);
#pragma omp critical
            T_ijk->load(psio_, PSIF_DLPNO_TRIPLES, psi::Matrix::SubBlocks);
        } else {
            T_ijk = T_iajbkc_[ijk];
        }

        e_ijk_[ijk] = 8.0 * prefactor * V_ijk->vector_dot(T_ijk);
        e_ijk_[ijk] -= 4.0 * prefactor * triples_permuter(V_ijk, k, j, i)->vector_dot(T_ijk);
        e_ijk_[ijk] -= 4.0 * prefactor * triples_permuter(V_ijk, i, k, j)->vector_dot(T_ijk);
        e_ijk_[ijk] -= 4.0 * prefactor * triples_permuter(V_ijk, j, i, k)->vector_dot(T_ijk);
        e_ijk_[ijk] += 2.0 * prefactor * triples_permuter(V_ijk, j, k, i)->vector_dot(T_ijk);
        e_ijk_[ijk] += 2.0 * prefactor * triples_permuter(V_ijk, k, i, j)->vector_dot(T_ijk);

        E_T += e_ijk_[ijk];
    }

    timer_off("Compute (T) Energy");

    return E_T;
}

SharedMatrix DLPNOCCSD_T::triples_permuter(const SharedMatrix &X, int i, int j, int k, bool reverse) {
    /* A helper function that permutes the indices of a triples amplitude based on ordering i, j, k.
        This is helpful for getting the true permutation of the virtual indices for triples that are
        not in i <= j <= k ordering */

    int ntno_ijk = X->nrow();

    int perm_idx;
    if (i <= j && j <= k && i <= k) {
        perm_idx = 0;
    } else if (i <= k && k <= j && i <= j) {
        perm_idx = 1;
    } else if (j <= i && i <= k && j <= k) {
        perm_idx = 2;
    } else if (j <= k && k <= i && j <= i) {
        perm_idx = 3;
    } else if (k <= i && i <= j && k <= j) {
        perm_idx = 4;
    } else {
        perm_idx = 5;
    }

    // The identity permutation returns X itself rather than a copy; every caller only reads the result
    if (perm_idx == 0 || ntno_ijk == 0) return X;

    auto Xperm = std::make_shared<Matrix>(ntno_ijk, X->ncol());

    // Xperm[a, b, c] = X[source index], with the source strides of a, b and c set by the permutation
    const size_t n = ntno_ijk, n2 = n * n;
    size_t sa, sb, sc;
    if (perm_idx == 1) {
        sa = n2, sb = 1, sc = n;  // X[a, c, b]
    } else if (perm_idx == 2) {
        sa = n, sb = n2, sc = 1;  // X[b, a, c]
    } else if ((perm_idx == 3 && !reverse) || (perm_idx == 4 && reverse)) {
        sa = 1, sb = n2, sc = n;  // X[b, c, a]
    } else if ((perm_idx == 4 && !reverse) || (perm_idx == 3 && reverse)) {
        sa = n, sb = 1, sc = n2;  // X[c, a, b]
    } else {
        sa = 1, sb = n, sc = n2;  // X[c, b, a]
    }

    const double* x = X->pointer()[0];
    double* y = Xperm->pointer()[0];
    for (size_t a_ijk = 0; a_ijk < n; a_ijk++) {
        for (size_t b_ijk = 0; b_ijk < n; b_ijk++) {
            double* y_ab = y + (a_ijk * n + b_ijk) * n;
            const double* x_ab = x + a_ijk * sa + b_ijk * sb;
            for (size_t c_ijk = 0; c_ijk < n; c_ijk++) {
                y_ab[c_ijk] = x_ab[c_ijk * sc];
            }
        }
    }

    return Xperm;
}

double DLPNOCCSD_T::lccsd_t_iterations() {
    timer_on("LCCSD(T) Iterations");

#ifdef USING_cuEST
    if (gpu_triples_state_) {
        if (gpu_triples_state_->has_gpu_iter_state()) {
            DlpnoGpuTriplesIterArgs iter_args{
                nalpha_ - nfrzc(),
                options_,
                F_lmo_,
                ijk_to_i_j_k_,
                i_j_k_to_ijk_,
                lmotriplet_to_paos_,
                n_tno_,
                e_ijk_,
            };
            double e_curr = gpu_triples_state_->lccsd_t_iterations_gpu(iter_args);
            timer_off("LCCSD(T) Iterations");
            return e_curr;
        }
        outfile->Printf(
            "    cuEST GPU LCCSD(T) iterations: using host path (disk I/O or GPU memory budget)\n");
    }
#endif

    int naocc = nalpha_ - nfrzc();
    int n_lmo_triplets = ijk_to_i_j_k_.size();

    outfile->Printf("\n  ==> Local CCSD(T) <==\n\n");
    outfile->Printf("    E_CONVERGENCE = %.2e\n", options_.get_double("E_CONVERGENCE"));
    outfile->Printf("    R_CONVERGENCE = %.2e\n\n", options_.get_double("R_CONVERGENCE"));
    outfile->Printf("                         Corr. Energy    Delta E     Max R     Time (s)\n");

    int iteration = 1, max_iteration = options_.get_int("DLPNO_MAXITER");
    double e_curr = 0.0, e_prev = 0.0, r_curr = 0.0;
    bool e_converged = false, r_converged = false;

    double F_CUT = options_.get_double("F_CUT_T");
    double T_CUT_ITER = options_.get_double("T_CUT_ITER");

    std::vector<double> e_ijk_old(n_lmo_triplets, 0.0);

    // Sort Triplets by the approximate number of operations (for maximal parallel efficiency)
    std::vector<std::pair<int, size_t>> ijk_cost_tuple(n_lmo_triplets);
    
#pragma omp parallel for
    for (int ijk = 0; ijk < n_lmo_triplets; ++ijk) {
        int i, j, k;
        std::tie(i, j, k) = ijk_to_i_j_k_[ijk];

        size_t cost = 0;

        // Compute the cost of the TNO projections per triple
        for (int l = 0; l < naocc; ++l) {
            int ijl_dense = i * naocc * naocc + j * naocc + l;
            int ilk_dense = i * naocc * naocc + l * naocc + k;
            int ljk_dense = l * naocc * naocc + j * naocc + k;
            
            if (l != k && i_j_k_to_ijk_.count(ijl_dense) && std::fabs((*F_lmo_)(l, k)) >= F_CUT) {
                int ijl = i_j_k_to_ijk_[ijl_dense];
                cost += n_tno_[ijk] * n_tno_[ijk] * n_tno_[ijk] * n_tno_[ijl];
                cost += n_tno_[ijk] * n_tno_[ijk] * n_tno_[ijl] * n_tno_[ijl];
                cost += n_tno_[ijk] * n_tno_[ijl] * n_tno_[ijl] * n_tno_[ijl];
            }
            
            if (l != j && i_j_k_to_ijk_.count(ilk_dense) && std::fabs((*F_lmo_)(l, j)) >= F_CUT) {
                int ilk = i_j_k_to_ijk_[ilk_dense];
                cost += n_tno_[ijk] * n_tno_[ijk] * n_tno_[ijk] * n_tno_[ilk];
                cost += n_tno_[ijk] * n_tno_[ijk] * n_tno_[ilk] * n_tno_[ilk];
                cost += n_tno_[ijk] * n_tno_[ilk] * n_tno_[ilk] * n_tno_[ilk];
            }
            
            if (l != i && i_j_k_to_ijk_.count(ljk_dense) && std::fabs((*F_lmo_)(l, i)) >= F_CUT) {
                int ljk = i_j_k_to_ijk_[ljk_dense];
                cost += n_tno_[ijk] * n_tno_[ijk] * n_tno_[ijk] * n_tno_[ljk];
                cost += n_tno_[ijk] * n_tno_[ijk] * n_tno_[ljk] * n_tno_[ljk];
                cost += n_tno_[ijk] * n_tno_[ljk] * n_tno_[ljk] * n_tno_[ljk];
            }
        }

        ijk_cost_tuple[ijk] = std::make_pair(ijk, cost);
    }
    
    std::sort(ijk_cost_tuple.begin(), ijk_cost_tuple.end(), [&](const std::pair<int, size_t>& a, const std::pair<int, size_t>& b) {
        return (a.second > b.second);
    });

    std::vector<int> ijk_sorted_by_cost(n_lmo_triplets);
    
#pragma omp parallel for
    for (int ijk_idx = 0; ijk_idx < n_lmo_triplets; ++ijk_idx) {
        ijk_sorted_by_cost[ijk_idx] = ijk_cost_tuple[ijk_idx].first;
    }

    while (!(e_converged && r_converged)) {
        // RMS of residual per single LMO, for assesing convergence
        std::vector<double> R_iajbkc_rms(n_lmo_triplets, 0.0);

        std::time_t time_start = std::time(nullptr);

#pragma omp parallel for schedule(dynamic, 1)
        for (int ijk_idx = 0; ijk_idx < n_lmo_triplets; ++ijk_idx) {
            // Triplets assigned to threads dynamically, sorted in descending order of cost
            // This maximizes parallel efficiency
            int ijk = ijk_sorted_by_cost[ijk_idx];

            int i, j, k;
            std::tie(i, j, k) = ijk_to_i_j_k_[ijk];

            int ntno_ijk = n_tno_[ijk];

            if (std::fabs(e_ijk_[ijk] - e_ijk_old[ijk]) < std::fabs(e_ijk_old[ijk] * T_CUT_ITER)) continue;

            // S integrals
            std::vector<int> triplet_ext_domain;
            for (int l = 0; l < naocc; ++l) {
                int ijl_dense = i * naocc * naocc + j * naocc + l;
                int ilk_dense = i * naocc * naocc + l * naocc + k;
                int ljk_dense = l * naocc * naocc + j * naocc + k;
                
                if (l != k && i_j_k_to_ijk_.count(ijl_dense) && std::fabs((*F_lmo_)(l, k)) >= F_CUT) {
                    int ijl = i_j_k_to_ijk_[ijl_dense];
                    triplet_ext_domain = merge_lists(triplet_ext_domain, lmotriplet_to_paos_[ijl]);
                }
                
                if (l != j && i_j_k_to_ijk_.count(ilk_dense) && std::fabs((*F_lmo_)(l, j)) >= F_CUT) {
                    int ilk = i_j_k_to_ijk_[ilk_dense];
                    triplet_ext_domain = merge_lists(triplet_ext_domain, lmotriplet_to_paos_[ilk]);
                }
                
                if (l != i && i_j_k_to_ijk_.count(ljk_dense) && std::fabs((*F_lmo_)(l, i)) >= F_CUT) {
                    int ljk = i_j_k_to_ijk_[ljk_dense];
                    triplet_ext_domain = merge_lists(triplet_ext_domain, lmotriplet_to_paos_[ljk]);
                    
                }
            }

            // Overlap integrals are formed using semi-direct algorithm
            auto S_ijk = submatrix_rows_and_cols(*S_pao_, triplet_ext_domain, lmotriplet_to_paos_[ijk]);
            S_ijk = linalg::doublet(S_ijk, X_tno_[ijk], false, false);

            auto R_ijk = std::make_shared<Matrix>("R_ijk", ntno_ijk, ntno_ijk * ntno_ijk);
            
            SharedMatrix W_ijk;
            SharedMatrix T_ijk;

            // Grab W3 and T3 as needed
            if (write_intermediates_) {
                std::stringstream w_name;
                w_name << "W " << (ijk);
                W_ijk = std::make_shared<Matrix>(w_name.str(), ntno_ijk, ntno_ijk * ntno_ijk);
#pragma omp critical
                W_ijk->load(psio_, PSIF_DLPNO_TRIPLES, psi::Matrix::SubBlocks);
            } else {
                W_ijk = W_iajbkc_[ijk];
            }

            if (write_amplitudes_) {
                std::stringstream t_name;
                t_name << "T " << (ijk);
                T_ijk = std::make_shared<Matrix>(t_name.str(), ntno_ijk, ntno_ijk * ntno_ijk);
#pragma omp critical
                T_ijk->load(psio_, PSIF_DLPNO_TRIPLES, psi::Matrix::SubBlocks);
            } else {
                T_ijk = T_iajbkc_[ijk];
            }

            // => Jiang Eq. 111 <= //
            // R_{ijk}^{abc} = W_{ijk}^{abc} + (typo in original work, plus, not minus)
            // T_{ijk}^{abc} (e_{a} + e_{b} + e_{c} - f_{ii} - f_{jj} - f_{kk})
            // - f_{il} t_{ljk}^{abc} - f_{jl} t_{ilk}^{abc} - f_{kl} t_{ijl}^{abc}
            R_ijk->copy(W_ijk);

            for (int a_ijk = 0; a_ijk < ntno_ijk; ++a_ijk) {
                for (int b_ijk = 0; b_ijk < ntno_ijk; ++b_ijk) {
                    for (int c_ijk = 0; c_ijk < ntno_ijk; ++c_ijk) {
                        (*R_ijk)(a_ijk, b_ijk * ntno_ijk + c_ijk) += (*T_ijk)(a_ijk, b_ijk * ntno_ijk + c_ijk) *
                            ((*e_tno_[ijk])(a_ijk) + (*e_tno_[ijk])(b_ijk) + (*e_tno_[ijk])(c_ijk) 
                                - (*F_lmo_)(i, i) - (*F_lmo_)(j, j) - (*F_lmo_)(k, k));
                    }
                }
            }

            // This inner loop performs the operation
            // R_{ijk}^{abc} += - f_{il} t_{ljk}^{abc} - f_{jl} t_{ilk}^{abc} - f_{kl} t_{ijl}^{abc}
            for (int l = 0; l < naocc; l++) {
                int ijl_dense = i * naocc * naocc + j * naocc + l;
                if (l != k && i_j_k_to_ijk_.count(ijl_dense) && std::fabs((*F_lmo_)(l, k)) >= F_CUT) {
                    int ijl = i_j_k_to_ijk_[ijl_dense];

                    // S(a_{ijk}, a_{ijl})
                    std::vector<int> ijl_idx_list = index_list(triplet_ext_domain, lmotriplet_to_paos_[ijl]);
                    auto S_ijk_ijl = linalg::doublet(submatrix_rows(*S_ijk, ijl_idx_list), X_tno_[ijl], true, false);

                    SharedMatrix T_ijl;
                    if (write_amplitudes_) {
                        std::stringstream t_name;
                        t_name << "T " << (ijl);
                        T_ijl = std::make_shared<Matrix>(t_name.str(), n_tno_[ijl], n_tno_[ijl] * n_tno_[ijl]);
#pragma omp critical
                        T_ijl->load(psio_, PSIF_DLPNO_TRIPLES, psi::Matrix::SubBlocks);
                    } else {
                        T_ijl = T_iajbkc_[ijl];
                    }

                    // (a_{ijl}, b_{ijl}, c_{ijl}) -> (a_{ijk}, b_{ijk}, c_{ijk})
                    auto T_temp1 =
                        matmul_3d(triples_permuter(T_ijl, i, j, l), S_ijk_ijl, n_tno_[ijl], n_tno_[ijk]);
                    C_DAXPY(ntno_ijk * ntno_ijk * ntno_ijk, -(*F_lmo_)(l, k), &(*T_temp1)(0, 0), 1,
                            &(*R_ijk)(0, 0), 1);
                }

                int ilk_dense = i * naocc * naocc + l * naocc + k;
                if (l != j && i_j_k_to_ijk_.count(ilk_dense) && std::fabs((*F_lmo_)(l, j)) >= F_CUT) {
                    int ilk = i_j_k_to_ijk_[ilk_dense];

                    // S(a_{ijk}, a_{ilk})
                    std::vector<int> ilk_idx_list = index_list(triplet_ext_domain, lmotriplet_to_paos_[ilk]);
                    auto S_ijk_ilk = linalg::doublet(submatrix_rows(*S_ijk, ilk_idx_list), X_tno_[ilk], true, false);

                    SharedMatrix T_ilk;
                    if (write_amplitudes_) {
                        std::stringstream t_name;
                        t_name << "T " << (ilk);
                        T_ilk = std::make_shared<Matrix>(t_name.str(), n_tno_[ilk], n_tno_[ilk] * n_tno_[ilk]);
#pragma omp critical
                        T_ilk->load(psio_, PSIF_DLPNO_TRIPLES, psi::Matrix::SubBlocks);
                    } else {
                        T_ilk = T_iajbkc_[ilk];
                    }

                    // (a_{ilk}, b_{ilk}, c_{ilk}) -> (a_{ijk}, b_{ijk}, c_{ijk})
                    auto T_temp1 =
                        matmul_3d(triples_permuter(T_ilk, i, l, k), S_ijk_ilk, n_tno_[ilk], n_tno_[ijk]);
                    C_DAXPY(ntno_ijk * ntno_ijk * ntno_ijk, -(*F_lmo_)(l, j), &(*T_temp1)(0, 0), 1,
                            &(*R_ijk)(0, 0), 1);
                }

                int ljk_dense = l * naocc * naocc + j * naocc + k;
                if (l != i && i_j_k_to_ijk_.count(ljk_dense) && std::fabs((*F_lmo_)(l, i)) >= F_CUT) {
                    int ljk = i_j_k_to_ijk_[ljk_dense];

                    // S(a_{ijk}, a_{ljk})
                    std::vector<int> ljk_idx_list = index_list(triplet_ext_domain, lmotriplet_to_paos_[ljk]);
                    auto S_ijk_ljk = linalg::doublet(submatrix_rows(*S_ijk, ljk_idx_list), X_tno_[ljk], true, false);

                    SharedMatrix T_ljk;
                    if (write_amplitudes_) {
                        std::stringstream t_name;
                        t_name << "T " << (ljk);
                        T_ljk = std::make_shared<Matrix>(t_name.str(), n_tno_[ljk], n_tno_[ljk] * n_tno_[ljk]);
#pragma omp critical
                        T_ljk->load(psio_, PSIF_DLPNO_TRIPLES, psi::Matrix::SubBlocks);
                    } else {
                        T_ljk = T_iajbkc_[ljk];
                    }

                    // (a_{ljk}, b_{ljk}, c_{ljk}) -> (a_{ijk}, b_{ijk}, c_{ijk})
                    auto T_temp1 =
                        matmul_3d(triples_permuter(T_ljk, l, j, k), S_ijk_ljk, n_tno_[ljk], n_tno_[ijk]);
                    C_DAXPY(ntno_ijk * ntno_ijk * ntno_ijk, -(*F_lmo_)(l, i), &(*T_temp1)(0, 0), 1,
                            &(*R_ijk)(0, 0), 1);
                }
            }

            // => Update T3 Amplitudes (Jiang Eq. 112) <= //
            for (int a_ijk = 0; a_ijk < ntno_ijk; ++a_ijk) {
                for (int b_ijk = 0; b_ijk < ntno_ijk; ++b_ijk) {
                    for (int c_ijk = 0; c_ijk < ntno_ijk; ++c_ijk) {
                        (*T_ijk)(a_ijk, b_ijk * ntno_ijk + c_ijk) -= (*R_ijk)(a_ijk, b_ijk * ntno_ijk + c_ijk) /
                            ((*e_tno_[ijk])(a_ijk) + (*e_tno_[ijk])(b_ijk) + (*e_tno_[ijk])(c_ijk) 
                                - (*F_lmo_)(i, i) - (*F_lmo_)(j, j) - (*F_lmo_)(k, k));
                    }
                }
            }

            if (write_amplitudes_) {
#pragma omp critical
                T_ijk->save(psio_, PSIF_DLPNO_TRIPLES, psi::Matrix::SubBlocks);
            }
            
            R_iajbkc_rms[ijk] = R_ijk->rms();
        }

        // evaluate convergence
        e_prev = e_curr;
        e_ijk_old = e_ijk_;
        // Compute LCCSD(T) energy
        e_curr = compute_t_iteration_energy();

        double r_curr = *max_element(R_iajbkc_rms.begin(), R_iajbkc_rms.end());

        r_converged = fabs(r_curr) < options_.get_double("R_CONVERGENCE");
        e_converged = fabs(e_curr - e_prev) < options_.get_double("E_CONVERGENCE");

        std::time_t time_stop = std::time(nullptr);

        outfile->Printf("  @LCCSD(T) iter %3d: %16.12f %10.3e %10.3e %8d\n", iteration, e_curr, e_curr - e_prev, r_curr, (int)time_stop - (int)time_start);

        iteration++;

        if (iteration > max_iteration + 1) {
            throw PSIEXCEPTION("Maximum DLPNO iterations exceeded.");
        }
    }

    timer_off("LCCSD(T) Iterations");

    return e_curr;
}

double DLPNOCCSD_T::compute_energy() {
    timer_on("DLPNO-CCSD(T)");

    // Run DLPNO-CCSD
    double e_dlpno_ccsd = DLPNOCCSD::compute_energy();

    psio_->open(PSIF_DLPNO_TRIPLES, PSIO_OPEN_NEW);

    // Clear CCSD integrals
    K_mibj_.clear();
    J_ijmb_.clear();
    L_mibj_.clear();
    L_iajb_.clear();
    J_ikac_non_proj_.clear();
    K_iakc_non_proj_.clear();
    K_ivvv_.clear();
    Qma_ij_.clear();
    Qab_ij_.clear();
    i_Qk_ij_.clear();
    i_Qa_ij_.clear();
    i_Qk_t1_.clear();
    i_Qa_t1_.clear();
    S_pno_ij_kj_.clear();
    S_pno_ij_nn_.clear();
    S_pno_ij_mn_.clear();
    Fkc_.clear();
    Fai_.clear();
    Fab_.clear();
    T_n_ij_.clear();

    print_header();

    if (options_.get_bool("USE_CUEST") && options_.get_bool("DLPNO_CUEST_TRIPLES")) {
#ifdef USING_cuEST
        SharedMatrix f_lmo_pao_triples =
            (brueckner_iter_ && F_lmo_pao_ && options_.get_bool("DLPNO_BRUECKNER_TRIPLES_FIA")) ? F_lmo_pao_
                                                                                                : SharedMatrix();
        DlpnoGpuTriplesInitArgs init_args{
            basisset_,
            ribasis_,
            molecule_->natom(),
            nalpha_ - nfrzc(),
            options_,
            full_metric_,
            S_pao_,
            F_pao_,
            F_lmo_,
            f_lmo_pao_triples,
            qij_,
            qia_,
            qab_,
            riatom_to_lmos_ext_,
            riatom_to_paos_ext_,
            riatom_to_lmos_ext_dense_,
            riatom_to_paos_ext_dense_,
            riatom_to_pao_pairs_dense_,
            ij_to_i_j_,
            i_j_to_ij_,
            ij_to_ji_,
            lmopair_to_paos_,
            X_pno_,
            n_pno_,
            T_ia_,
            T_iajb_,
            Tt_iajb_,
        };
        gpu_triples_state_ = init_triples_gpu_state(init_args);
#else
        throw PSIEXCEPTION(
            "USE_CUEST=True with DLPNO_CUEST_TRIPLES=True was requested, but Psi4 was built without cuEST support.");
#endif
    }

    double t_cut_tno_pre = options_.get_double("T_CUT_TNO_PRE");
    double t_cut_tno = options_.get_double("T_CUT_TNO");

    // Step 1: Perform the prescreening
    outfile->Printf("\n   Starting Triplet Prescreening...\n");
    outfile->Printf("     T_CUT_TNO set to %6.3e \n", t_cut_tno_pre);
    outfile->Printf("     T_CUT_DO  set to %6.3e \n", options_.get_double("T_CUT_DO_TRIPLES_PRE"));
    outfile->Printf("     T_CUT_MKN set to %6.3e \n\n", options_.get_double("T_CUT_MKN_TRIPLES_PRE"));

    triples_sparsity(true);
    tno_transform(t_cut_tno_pre);
    double E_T0_pre = compute_lccsd_t0();

    // Step 2: Compute DLPNO-CCSD(T0) energy with surviving triplets
    outfile->Printf("\n   Continuing computation with surviving triplets...\n");
    outfile->Printf("     Eliminated all triples with energy less than %6.3e Eh... \n\n", options_.get_double("T_CUT_TRIPLES_WEAK"));
    triples_sparsity(false);
    outfile->Printf("    * Energy Contribution From Screened Triplets: %.12f \n\n", de_lccsd_t_screened_);

    outfile->Printf("     T_CUT_TNO (re)set to %6.3e \n", t_cut_tno);
    outfile->Printf("     T_CUT_DO  (re)set to %6.3e \n", options_.get_double("T_CUT_DO_TRIPLES"));
    outfile->Printf("     T_CUT_MKN (re)set to %6.3e \n\n", options_.get_double("T_CUT_MKN_TRIPLES"));
    
    tno_transform(t_cut_tno);
    double E_T0 = compute_lccsd_t0();
    e_lccsd_t_ = e_lccsd_ + E_T0 + de_lccsd_t_screened_;

    outfile->Printf("    DLPNO-CCSD(T0) Correlation Energy: %16.12f \n", e_lccsd_ + E_T0 + de_lccsd_t_screened_);
    outfile->Printf("    * DLPNO-CCSD Contribution:         %16.12f \n", e_lccsd_);
    outfile->Printf("    * DLPNO-(T0) Contribution:         %16.12f \n", E_T0);
    outfile->Printf("    * Screened Triplets Contribution:  %16.12f \n\n", de_lccsd_t_screened_);


    // Step 3: Compute full DLPNO-CCSD(T) energy if NOT using T0 approximation

    if (!options_.get_bool("T0_APPROXIMATION")) {
        outfile->Printf("\n\n  ==> Computing Full Iterative (T) <==\n\n");

        sort_triplets(E_T0);

        double t_cut_tno_strong_scale = options_.get_double("T_CUT_TNO_STRONG_SCALE");
        double t_cut_tno_weak_scale = options_.get_double("T_CUT_TNO_WEAK_SCALE");
        outfile->Printf("     T_CUT_TNO (re)set to %6.3e for strong triples \n", t_cut_tno * t_cut_tno_strong_scale);
        outfile->Printf("     T_CUT_TNO (re)set to %6.3e for weak triples   \n\n", t_cut_tno * t_cut_tno_weak_scale);

        tno_transform(t_cut_tno);
        estimate_memory();

        double E_T0_crude = compute_lccsd_t0(true);
        E_T_ = lccsd_t_iterations();
        double dE_T = E_T_ - E_T0_crude;

        outfile->Printf("\n");
        outfile->Printf("    DLPNO-CCSD(T0) energy at looser tolerance: %16.12f\n", E_T0_crude);
        outfile->Printf("    DLPNO-CCSD(T)  energy at looser tolerance: %16.12f\n", E_T_);
        outfile->Printf("    * Net Iterative (T) contribution:          %16.12f\n\n", dE_T);

        e_lccsd_t_ += dE_T;
    }

    double e_scf = variables_["SCF TOTAL ENERGY"];
    double e_ccsd_t_corr = e_lccsd_t_ + de_weak_ + de_lmp2_eliminated_ + de_dipole_ + de_pno_total_;
    double e_ccsd_t_total = e_scf + e_ccsd_t_corr;

    set_scalar_variable("CCSD(T) CORRELATION ENERGY", e_ccsd_t_corr);
    set_scalar_variable("CURRENT CORRELATION ENERGY", e_ccsd_t_corr);
    set_scalar_variable("CCSD(T) TOTAL ENERGY", e_ccsd_t_total);
    set_scalar_variable("CURRENT ENERGY", e_ccsd_t_total);

    // psivars for (T) energy components
    set_scalar_variable("(T) CORRECTION ENERGY", e_lccsd_t_ - e_lccsd_);
    set_scalar_variable("DLPNO SEMICANONICAL (T0) ENERGY", E_T0 + de_lccsd_t_screened_);
    set_scalar_variable("DLPNO SCREENED TRIPLETS ENERGY", de_lccsd_t_screened_);

    print_results();

#ifdef USING_cuEST
    gpu_triples_state_.reset();
#endif

    psio_->close(PSIF_DLPNO_TRIPLES, 0);

    timer_off("DLPNO-CCSD(T)");

    return e_ccsd_t_total;
}

void DLPNOCCSD_T::print_results() {
    double e_dlpno_ccsd = e_lccsd_ + de_weak_ + de_lmp2_eliminated_ + de_pno_total_ + de_dipole_;
    double e_total = e_lccsd_t_ + de_weak_ + de_lmp2_eliminated_ + de_pno_total_ + de_dipole_;
    outfile->Printf("  \n");
    outfile->Printf("  Total DLPNO-CCSD(T) Correlation Energy: %16.12f \n", e_total);
    outfile->Printf("    DLPNO-CCSD Contribution:              %16.12f \n", e_dlpno_ccsd);
    outfile->Printf("    DLPNO-(T) Contribution:               %16.12f \n", e_lccsd_t_ - e_lccsd_ - de_lccsd_t_screened_);
    outfile->Printf("    Screened Triplets Contribution:       %16.12f \n", de_lccsd_t_screened_);
    outfile->Printf("\n\n  @Total DLPNO-CCSD(T) Energy: %16.12f \n",
                    variables_["SCF TOTAL ENERGY"] + de_weak_ + de_lmp2_eliminated_ + e_lccsd_t_ + de_pno_total_ + de_dipole_);
    outfile->Printf("    *** Andy Jiang... FOR THREEEEEEEEEEE!!!\n\n");
}

}  // namespace dlpno
}  // namespace psi