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

#include <algorithm>
#include <chrono>
#include <cmath>
#include <climits>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <sstream>

#ifdef _OPENMP
#include <omp.h>
#endif

#ifdef USING_cuEST
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cusolverDn.h>
#include <cuest.h>

#include "dlpno_gpu_lmp2.h"
#include "dlpno_gpu_pno.h"
#include "psi4/lib3index/cuESTMOInts.h"
#include "psi4/libfock/cuESTCommon.h"
#include "psi4/libfock/cuESTMemory.h"

extern cudaStream_t stream_handle;
extern cuestHandle_t cuest_handle;
extern cublasHandle_t cublas_handle;
extern cusolverDnHandle_t cusolver_handle;
#endif

namespace psi {
namespace dlpno {

// Declared in dlpno.h
void accumulate_triplet(double alpha, const Matrix& A, bool transA, const Matrix& B, bool transB, const Matrix& C,
                        bool transC, Matrix& out, std::vector<double>& work) {
    const int d1 = transA ? A.coldim() : A.rowdim();
    const int d2 = transA ? A.rowdim() : A.coldim();
    const int d4 = transB ? B.rowdim() : B.coldim();
    const int d6 = transC ? C.rowdim() : C.coldim();
    if (d1 == 0 || d2 == 0 || d4 == 0 || d6 == 0) return;

    const char tA = transA ? 'T' : 'N', tB = transB ? 'T' : 'N', tC = transC ? 'T' : 'N';
    const int cost1 = d1 * d4 * (d2 + d6);  // (AB)C
    const int cost2 = d2 * d6 * (d1 + d4);  // A(BC)
    if (cost1 <= cost2) {
        work.resize(static_cast<size_t>(d1) * d4);
        C_DGEMM(tA, tB, d1, d4, d2, 1.0, A.pointer()[0], A.coldim(), B.pointer()[0], B.coldim(), 0.0, work.data(), d4);
        C_DGEMM('N', tC, d1, d6, d4, alpha, work.data(), d4, C.pointer()[0], C.coldim(), 1.0, out.pointer()[0], d6);
    } else {
        work.resize(static_cast<size_t>(d2) * d6);
        C_DGEMM(tB, tC, d2, d6, d4, 1.0, B.pointer()[0], B.coldim(), C.pointer()[0], C.coldim(), 0.0, work.data(), d6);
        C_DGEMM(tA, 'N', d1, d6, d2, alpha, A.pointer()[0], A.coldim(), work.data(), d6, 1.0, out.pointer()[0], d6);
    }
}

#ifdef USING_cuEST
struct CuestDfPlanCache {
    std::unique_ptr<cuESTMOInts> mo_ints;
    double* d_Jhalf = nullptr;
    size_t naux = 0;
    double pq_tol = 0.0;
    double condition = 0.0;
    int n_dropped_eigs = 0;
    const BasisSet* primary = nullptr;
    const BasisSet* auxiliary = nullptr;

    void reset() noexcept {
        if (d_Jhalf) {
            cudaFree(d_Jhalf);
            d_Jhalf = nullptr;
        }
        mo_ints.reset();
        naux = 0;
        primary = nullptr;
        auxiliary = nullptr;
    }
    ~CuestDfPlanCache() noexcept { reset(); }
};
#endif

DLPNO::DLPNO(SharedWavefunction ref_wfn, Options& options) : Wavefunction(options) {
    shallow_copy(ref_wfn);
    reference_wavefunction_ = ref_wfn;

    common_init();
}
DLPNO::~DLPNO() {}
void DLPNO::common_init() {
    print_ = options_.get_int("PRINT");
    debug_ = options_.get_int("DEBUG");

    // PNO Truncation Parameters
    T_CUT_PNO_ = options_.get_double("T_CUT_PNO");
    T_CUT_TRACE_ = options_.get_double("T_CUT_TRACE");
    T_CUT_ENERGY_ = options_.get_double("T_CUT_ENERGY");
    T_CUT_PNO_MP2_ = options_.get_double("T_CUT_PNO_MP2");
    T_CUT_TRACE_MP2_ = options_.get_double("T_CUT_TRACE_MP2");
    T_CUT_ENERGY_MP2_ = options_.get_double("T_CUT_ENERGY_MP2");
    T_CUT_PNO_DIAG_SCALE_ = options_.get_double("T_CUT_PNO_DIAG_SCALE");
    T_CUT_PNO_CORE_SCALE_ = options_.get_double("T_CUT_PNO_CORE_SCALE");
    
    // LMO and Auxiliary space truncation parameters
    T_CUT_DO_ = options_.get_double("T_CUT_DO");
    T_CUT_MKN_ = options_.get_double("T_CUT_MKN");
    T_CUT_PAIRS_ = options_.get_double("T_CUT_PAIRS");
    T_CUT_PAIRS_MP2_ = options_.get_double("T_CUT_PAIRS_MP2");
    T_CUT_PRE_ = options_.get_double("T_CUT_PRE");

    // TNO Truncation cutoff for (T)
    T_CUT_TNO_ = options_.get_double("T_CUT_TNO");

    if (options_.get_str("DLPNO_ALGORITHM") == "MP2") {
        algorithm_ = DLPNOMethod::MP2;
    } else if (options_.get_str("DLPNO_ALGORITHM") == "CCSD") {
        algorithm_ = DLPNOMethod::CCSD;
    } else if (options_.get_str("DLPNO_ALGORITHM") == "CCSD(T)") {
        algorithm_ = DLPNOMethod::CCSD_T;
    } else {
        throw PSIEXCEPTION("Requested DLPNO algorithm has NOT been implemented yet");
    }

    // did the user manually change expert level options?
    const bool T_CUT_PNO_changed = options_["T_CUT_PNO"].has_changed();
    const bool T_CUT_TRACE_changed = options_["T_CUT_TRACE"].has_changed();
    const bool T_CUT_ENERGY_changed = options_["T_CUT_ENERGY"].has_changed();
    const bool T_CUT_PNO_MP2_changed = options_["T_CUT_PNO_MP2"].has_changed();
    const bool T_CUT_TRACE_MP2_changed = options_["T_CUT_TRACE_MP2"].has_changed();
    const bool T_CUT_ENERGY_MP2_changed = options_["T_CUT_ENERGY_MP2"].has_changed();
    const bool T_DIAG_SCALE_changed = options_["T_CUT_PNO_DIAG_SCALE"].has_changed();
    const bool T_CUT_DO_changed = options_["T_CUT_DO"].has_changed();
    const bool T_CUT_MKN_changed = options_["T_CUT_MKN"].has_changed();
    const bool T_CUT_PAIRS_changed = options_["T_CUT_PAIRS"].has_changed();
    const bool T_CUT_PRE_changed = options_["T_CUT_PRE"].has_changed();

    // if not, values are determined by the user-friendly "PNO_CONVERGENCE"
    if (algorithm_ == DLPNOMethod::MP2) {
        if (options_.get_str("PNO_CONVERGENCE") == "LOOSE") {
            if (!T_CUT_PNO_changed) T_CUT_PNO_ = 1e-7;
            if (!T_CUT_DO_changed) T_CUT_DO_ = 2e-2;
            if (!T_CUT_MKN_changed) T_CUT_MKN_ = 1e-3;
        } else if (options_.get_str("PNO_CONVERGENCE") == "NORMAL") {
            if (!T_CUT_PNO_changed) T_CUT_PNO_ = 1e-8;
            if (!T_CUT_DO_changed) T_CUT_DO_ = 1e-2;
            if (!T_CUT_MKN_changed) T_CUT_MKN_ = 1e-3;
        } else if (options_.get_str("PNO_CONVERGENCE") == "TIGHT") {
            if (!T_CUT_PNO_changed) T_CUT_PNO_ = 1e-9;
            if (!T_CUT_DO_changed) T_CUT_DO_ = 5e-3;
            if (!T_CUT_MKN_changed) T_CUT_MKN_ = 1e-3;
        } else if (options_.get_str("PNO_CONVERGENCE") == "VERY_TIGHT") {
            if (!T_CUT_PNO_changed) T_CUT_PNO_ = 1e-10;
            if (!T_CUT_DO_changed) T_CUT_DO_ = 5e-3;
            if (!T_CUT_MKN_changed) T_CUT_MKN_ = 1e-4;
        }
    } else { // Coupled-cluster defaults
        if (options_.get_str("PNO_CONVERGENCE") == "LOOSE") {
            if (!T_CUT_PNO_changed) T_CUT_PNO_ = 1e-6;
            if (!T_CUT_TRACE_changed) T_CUT_TRACE_ = 0.9;
            if (!T_CUT_ENERGY_changed) T_CUT_ENERGY_ = 0.9;
            if (!T_CUT_PAIRS_changed) T_CUT_PAIRS_ = 1e-3;

            if (!T_CUT_PNO_MP2_changed) T_CUT_PNO_MP2_ = 1e-8;
            if (!T_CUT_TRACE_MP2_changed) T_CUT_TRACE_MP2_ = 0.99;
            if (!T_CUT_ENERGY_MP2_changed) T_CUT_ENERGY_MP2_ = 0.99;

            if (!T_CUT_DO_changed) T_CUT_DO_ = 2e-2;
            if (!T_CUT_MKN_changed) T_CUT_MKN_ = 1e-3;

        } else if (options_.get_str("PNO_CONVERGENCE") == "NORMAL") {
            if (!T_CUT_PNO_changed) T_CUT_PNO_ = 3.33e-7;
            if (!T_CUT_TRACE_changed) T_CUT_TRACE_ = 0.99;
            if (!T_CUT_ENERGY_changed) T_CUT_ENERGY_ = 0.99;
            if (!T_CUT_PAIRS_changed) T_CUT_PAIRS_ = 1e-4;
            
            if (!T_CUT_PNO_MP2_changed) T_CUT_PNO_MP2_ = 3.33e-9;
            if (!T_CUT_TRACE_MP2_changed) T_CUT_TRACE_MP2_ = 0.999;
            if (!T_CUT_ENERGY_MP2_changed) T_CUT_ENERGY_MP2_ = 0.997;

            if (!T_CUT_DO_changed) T_CUT_DO_ = 1e-2;
            if (!T_CUT_MKN_changed) T_CUT_MKN_ = 1e-3;

        } else if (options_.get_str("PNO_CONVERGENCE") == "TIGHT") {
            if (!T_CUT_PNO_changed) T_CUT_PNO_ = 1e-7;
            if (!T_CUT_TRACE_changed) T_CUT_TRACE_ = 0.999;
            if (!T_CUT_ENERGY_changed) T_CUT_ENERGY_ = 0.997;
            if (!T_CUT_PAIRS_changed) T_CUT_PAIRS_ = 1e-5;

            if (!T_CUT_PNO_MP2_changed) T_CUT_PNO_MP2_ = 1e-9;
            if (!T_CUT_TRACE_MP2_changed) T_CUT_TRACE_MP2_ = 0.9999;
            if (!T_CUT_ENERGY_MP2_changed) T_CUT_ENERGY_MP2_ = 0.999;

            if (!T_CUT_DO_changed) T_CUT_DO_ = 5e-3;
            if (!T_CUT_MKN_changed) T_CUT_MKN_ = 1e-3;

        } else if (options_.get_str("PNO_CONVERGENCE") == "VERY_TIGHT") {
            if (!T_CUT_PNO_changed) T_CUT_PNO_ = 1e-8;
            if (!T_CUT_TRACE_changed) T_CUT_TRACE_ = 0.999;
            if (!T_CUT_ENERGY_changed) T_CUT_ENERGY_ = 0.997;
            if (!T_CUT_PAIRS_changed) T_CUT_PAIRS_ = 1e-6;

            if (!T_CUT_PNO_MP2_changed) T_CUT_PNO_MP2_ = 1e-10;
            if (!T_CUT_TRACE_MP2_changed) T_CUT_TRACE_MP2_ = 0.9999;
            if (!T_CUT_ENERGY_MP2_changed) T_CUT_ENERGY_MP2_ = 0.999;
            
            if (!T_CUT_DO_changed) T_CUT_DO_ = 5e-3;
            if (!T_CUT_MKN_changed) T_CUT_MKN_ = 1e-4;
        }
        if (!T_CUT_PRE_changed) T_CUT_PRE_ = std::min(T_CUT_PRE_, 0.01 * T_CUT_PAIRS_);
    }

    // TODO: Is this reasonable?
    // Answer: Yes, this is what they do in ORCA
    if (!options_["T_CUT_PAIRS_MP2"].has_changed()) T_CUT_PAIRS_MP2_ = std::min(1.0e-6, T_CUT_PAIRS_ * 0.1);

    name_ = "DLPNO";
    set_module("dlpno");

    variables_["SCF TOTAL ENERGY"] = reference_wavefunction_->energy();

    ribasis_ = (algorithm_ == DLPNOMethod::MP2) ? get_basisset("DF_BASIS_MP2") : get_basisset("DF_BASIS_CC");
    psio_ = _default_psio_lib_;

    memory_ = Process::environment.get_memory();
    toggle_memory_ = options_.get_bool("DLPNO_TOGGLE_MEMORY");
}

/* Utility function for making C_DGESV calls
 *
 * C_DGESV solves AX=B for X, given symmetric NxN matrix A and NxM matrix B
 * B is expected in fortran layout, which complicates the call when (M > 1)
 * The workaround used here is to switch the layout of B before and after the call
 */
void DLPNO::C_DGESV_wrapper(SharedMatrix A, SharedMatrix B) {
    int N = B->nrow();
    int M = B->ncol();
    if (N == 0 || M == 0) return;

    // create a copy of B in fortran ordering
    std::vector<double> B_fortran(N * M, 0.0);
    for (int n = 0; n < N; n++) {
        for (int m = 0; m < M; m++) {
            B_fortran[m * N + n] = B->get(n, m);
        }
    }

    // make the C_DGESV call, solving AX=B for X
    std::vector<int> ipiv(N);
    int errcode = C_DGESV(N, M, A->pointer()[0], N, ipiv.data(), B_fortran.data(), N);

    // copy the fortran-ordered X into the original matrix, reverting to C-ordering
    for (int n = 0; n < N; n++) {
        for (int m = 0; m < M; m++) {
            B->set(n, m, B_fortran[m * N + n]);
        }
    }
}

/*
 * In order to use DIIS to accelerate convergence of the MP2 amplitudes,
 * we need to "flatten" the sparse data structure (list of Matrix objects)
 * into a single Matrix
 */
SharedVector DLPNO::flatten_mats(const std::vector<SharedMatrix>& mat_list) {
    size_t total_size = 0;
    for (SharedMatrix mat : mat_list) {
        total_size += mat->size();
    }

    auto flat = std::make_shared<Vector>("flattened matrix list", total_size);
    double* flatp = flat->pointer();

    size_t flat_ind = 0;
    for (SharedMatrix mat : mat_list) {
        if (mat->size() == 0) continue;
        ::memcpy(&flatp[flat_ind], mat->pointer()[0], sizeof(double) * mat->size());
        flat_ind += mat->size();
    }

    return flat;
}

/* This function is a complement to flatten_mats(). A flattened Matrix is
 * copied into a list of Matrix objects.
 */
void DLPNO::copy_flat_mats(SharedVector flat, std::vector<SharedMatrix>& mat_list) {
    double* flatp = flat->pointer();
    size_t flat_ind = 0;
    for (SharedMatrix mat : mat_list) {
        if (mat->size() == 0) continue;
        ::memcpy(mat->pointer()[0], &flatp[flat_ind], sizeof(double) * mat->size());
        flat_ind += mat->size();
    }
}

/* Args: orthonormal orbitals C (ao x mo) and fock matrix F (ao x ao)
 * Return: transformation matrix X (mo x mo) and energy vector e (mo)
 *
 * CX are canonical orbitals (i.e. F(CX) = e(CX))
 */
std::pair<SharedMatrix, SharedVector> DLPNO::canonicalizer(SharedMatrix C, SharedMatrix F) {
    SharedMatrix X = std::make_shared<Matrix>("eigenvectors", C->ncol(), C->ncol());
    SharedVector e = std::make_shared<Vector>("eigenvalues", C->ncol());

    auto temp = linalg::triplet(C, F, C, true, false, false);
    temp->diagonalize(X, e, descending);

    return std::make_pair(X, e);
}

/* Args: overlap matrix S (mo x mo), fock matrix F (mo x mo)
 * Return: transformation matrix X (mo x mo_new) and energy vector e (mo_new)
 *
 * CX are orthonormal orbitals (i.e. S_ao (CX) = CX) and also canonical (i.e. F_ao (CX) = e(CX))
 * linear dependencies are removed with keyword S_CUT, so (mo_new <= mo)
 */
std::pair<SharedMatrix, SharedVector> DLPNO::orthocanonicalizer(SharedMatrix S, SharedMatrix F) {
    const double s_cut = options_.get_double("S_CUT");
    SharedMatrix X;
    try {
        BasisSetOrthogonalization orthog(BasisSetOrthogonalization::PartialCholesky, S, 0.0, s_cut, 0);
        X = orthog.basis_to_orthog_basis();
    } catch (const PsiException&) {
        // Large near-linear-dependent PAO domains (e.g., VERY_TIGHT triplets) can yield a reduced
        // Cholesky submatrix with residual eigenvalues << S_CUT that trip check_orth(). Escalate
        // lindep_tol minimally so only singular modes are pruned while keeping check_orth() strict.
        const double fallbacks[] = {1e-2 * s_cut, 1e-1 * s_cut, s_cut, std::max(10.0 * s_cut, 1e-7),
                                    std::max(100.0 * s_cut, 1e-6)};
        for (size_t idx = 0; idx < sizeof(fallbacks) / sizeof(fallbacks[0]); ++idx) {
            try {
                BasisSetOrthogonalization orthog(BasisSetOrthogonalization::PartialCholesky, S, fallbacks[idx], s_cut,
                                                 0);
                X = orthog.basis_to_orthog_basis();
                break;
            } catch (const PsiException&) {
                if (idx + 1 == sizeof(fallbacks) / sizeof(fallbacks[0])) throw;
            }
        }
    }

    int nmo_initial = X->nrow();
    int nmo_final = X->ncol();

    auto U = std::make_shared<Matrix>("eigenvectors", nmo_final, nmo_final);
    auto e = std::make_shared<Vector>("eigenvalues", nmo_final);

    auto F_orth = linalg::triplet(X, F, X, true, false, false);
    F_orth->diagonalize(U, e, descending);

    X = linalg::doublet(X, U, false, false);

    return std::make_pair(X, e);
}

void DLPNO::setup_orbitals() {
    int natom = molecule_->natom();
    int nbf = basisset_->nbf();
    int nshell = basisset_->nshell();
    int naux = ribasis_->nbf();
    int nshellri = ribasis_->nshell();
    int naocc = nalpha_ - nfrzc();

    auto C_occ = reference_wavefunction_->Ca_subset("AO", "OCC");

    // Compute number of core orbitals
    if (options_.get_str("FREEZE_CORE") == "TRUE" || options_.get_str("FREEZE_CORE") == "1") {
        ncore_ = 0;
    } else if (options_.get_str("FREEZE_CORE") == "FALSE" || options_.get_str("FREEZE_CORE") == "0") {
        ncore_ = basisset_->n_frozen_core("TRUE", molecule_);
    } else {
        throw PSIEXCEPTION("DLPNO Methods do not yet support custom frozen core policies!");
    }

    timer_on("Local MOs");
    // Localize active occupied orbitals
    if (options_.get_str("DLPNO_LOCAL_ORBITALS") == "BOYS") {
        BoysLocalizer localizer = BoysLocalizer(basisset_, reference_wavefunction_->Ca_subset("AO", "ACTIVE_OCC"));
        localizer.set_convergence(options_.get_double("LOCAL_CONVERGENCE"));
        localizer.set_maxiter(options_.get_int("LOCAL_MAXITER"));
        localizer.localize();
        C_lmo_ = localizer.L();
    } else if (options_.get_str("DLPNO_LOCAL_ORBITALS") == "PIPEK_MEZEY") {
        PMLocalizer localizer = PMLocalizer(basisset_, reference_wavefunction_->Ca_subset("AO", "ACTIVE_OCC"));
        localizer.set_convergence(options_.get_double("LOCAL_CONVERGENCE"));
        localizer.set_maxiter(options_.get_int("LOCAL_MAXITER"));
        localizer.localize();
        C_lmo_ = localizer.L();
    } else {
        throw PSIEXCEPTION("Invalid option for DLPNO_LOCAL_ORBITALS");
    }
    timer_off("Local MOs");

    F_lmo_ = linalg::triplet(C_lmo_, reference_wavefunction_->Fa(), C_lmo_, true, false, false);

    timer_on("Projected AOs");

    // Form projected atomic orbitals by removing occupied space from the basis
    C_pao_ = std::make_shared<Matrix>("Projected Atomic Orbitals", nbf, nbf);
    C_pao_->identity();
    C_pao_->subtract(linalg::triplet(C_occ, C_occ, reference_wavefunction_->S(), false, true, false));
    S_pao_ = linalg::triplet(C_pao_, reference_wavefunction_->S(), C_pao_, true, false, false);

    // normalize PAOs
    for (size_t i = 0; i < C_pao_->ncol(); ++i) {
        C_pao_->scale_column(0, i, pow(S_pao_->get(i, i), -0.5));
    }
    S_pao_ = linalg::triplet(C_pao_, reference_wavefunction_->S(), C_pao_, true, false, false);
    F_pao_ = linalg::triplet(C_pao_, reference_wavefunction_->Fa(), C_pao_, true, false, false);

    timer_off("Projected AOs");

    // map from atomic center to orbital/aux basis function/shell index

    atom_to_bf_.resize(natom);
    atom_to_ribf_.resize(natom);
    atom_to_shell_.resize(natom);
    atom_to_rishell_.resize(natom);

    for (size_t i = 0; i < nbf; ++i) {
        atom_to_bf_[basisset_->function_to_center(i)].push_back(i);
    }

    for (size_t i = 0; i < naux; ++i) {
        atom_to_ribf_[ribasis_->function_to_center(i)].push_back(i);
    }

    for (size_t s = 0; s < nshell; s++) {
        atom_to_shell_[basisset_->shell_to_center(s)].push_back(s);
    }

    for (size_t s = 0; s < nshellri; s++) {
        atom_to_rishell_[ribasis_->shell_to_center(s)].push_back(s);
    }
}

void DLPNO::compute_overlap_ints() {
    int nbf = basisset_->nbf();
    int naocc = nalpha_ - nfrzc();
    int npao = C_pao_->ncol();  // same as nbf

    timer_on("Construct Grid");
    // Create a grid for the DOI integrals
    std::map<std::string, std::string> grid_init_str_options = {
        {"DFT_PRUNING_SCHEME", options_.get_str("DOI_PRUNING_SCHEME")},
        {"DFT_RADIAL_SCHEME",  "TREUTLER"},
        {"DFT_NUCLEAR_SCHEME", "TREUTLER"},
        {"DFT_GRID_NAME",      ""},
        {"DFT_BLOCK_SCHEME",   "OCTREE"},
    };
    std::map<std::string, int> grid_init_int_options = {
        {"DFT_SPHERICAL_POINTS", options_.get_int("DOI_SPHERICAL_POINTS")}, 
        {"DFT_RADIAL_POINTS",    options_.get_int("DOI_RADIAL_POINTS")},
        {"DFT_BLOCK_MIN_POINTS", 100},
        {"DFT_BLOCK_MAX_POINTS", 256},
    };
    std::map<std::string, double> grid_init_float_options = {
        {"DFT_BASIS_TOLERANCE",   options_.get_double("DOI_BASIS_TOLERANCE")}, 
        {"DFT_BS_RADIUS_ALPHA",   1.0},
        {"DFT_PRUNING_ALPHA",     1.0},
        {"DFT_BLOCK_MAX_RADIUS",  3.0},
        {"DFT_WEIGHTS_TOLERANCE", 1e-15},
    };
    auto grid = DFTGrid(molecule_, basisset_, grid_init_int_options, grid_init_str_options, grid_init_float_options, options_);
    timer_off("Construct Grid");

    size_t nthread = 1;
#ifdef _OPENMP
    nthread = omp_get_max_threads();
#endif
    const bool need_uv = (algorithm_ != DLPNOMethod::MP2);
    const int max_points = grid.max_points();
    const bool use_gpu_doi =
        options_.get_bool("USE_CUEST") &&
        (options_.get_bool("DLPNO_CUEST_DF_INTS") ||
         options_.get_bool("DLPNO_CUEST_PNO_TRANSFORM") ||
         options_.get_bool("DLPNO_CUEST_LMP2"));

    if (use_gpu_doi) {
#ifdef USING_cuEST
        std::vector<std::shared_ptr<BasisFunctions>> point_funcs(nthread);
        for (size_t thread = 0; thread < nthread; thread++) {
            point_funcs[thread] = std::make_shared<BasisFunctions>(basisset_, max_points, nbf);
        }

        DOI_ij_ = std::make_shared<Matrix>("(i,j) Differential Overlap Integrals", naocc, naocc);
        DOI_iu_ = std::make_shared<Matrix>("(i,u) Differential Overlap Integrals", naocc, npao);
        if (need_uv) {
            DOI_uv_ = std::make_shared<Matrix>("(u,v) Differential Overlap Integrals", npao, npao);
        }

        timer_on("Integration");
        DlpnoGpuDoi gpu_doi(C_lmo_, C_pao_, need_uv, options_);
        const size_t chunk_budget = gpu_doi.chunk_budget_bytes();
        const auto& all_blocks = grid.blocks();
        const size_t n_total_blocks = all_blocks.size();

        std::vector<double> h_phi_packed;
        std::vector<double> h_w_packed;
        std::vector<int> h_bf_map;
        std::vector<DoiBlockSpan> chunk_spans;
        std::vector<size_t> chunk_q_idx;

        size_t q_pos = 0;
        while (q_pos < n_total_blocks) {
            chunk_spans.clear();
            chunk_q_idx.clear();
            size_t phi_elems = 0;
            int chunk_pts = 0;
            int bf_entries = 0;

            while (q_pos < n_total_blocks) {
                const auto& blk = all_blocks[q_pos];
                const int npts_b = blk->npoints();
                const int nbf_b = blk->local_nbf();
                if (npts_b <= 0 || nbf_b <= 0) {
                    ++q_pos;
                    continue;
                }
                const size_t next_phi = phi_elems + static_cast<size_t>(npts_b) * static_cast<size_t>(nbf_b);
                const int next_pts = chunk_pts + npts_b;
                const int next_bf = bf_entries + nbf_b;
                const size_t est_bytes =
                    (next_phi + static_cast<size_t>(next_pts) +
                     static_cast<size_t>(next_bf) * static_cast<size_t>(naocc + npao) +
                     static_cast<size_t>(next_pts) *
                         static_cast<size_t>(2 * naocc + (need_uv ? 2 : 1) * npao)) *
                        sizeof(double) +
                    static_cast<size_t>(next_bf) * sizeof(int) +
                    (chunk_spans.size() + 1) * 5 * sizeof(void*);
                if (!chunk_spans.empty() && (next_pts > 16384 || est_bytes > chunk_budget)) {
                    break;
                }
                chunk_spans.push_back({npts_b, nbf_b, phi_elems, chunk_pts, bf_entries});
                chunk_q_idx.push_back(q_pos);
                phi_elems = next_phi;
                chunk_pts = next_pts;
                bf_entries = next_bf;
                ++q_pos;
            }
            if (chunk_spans.empty()) continue;

            h_phi_packed.resize(phi_elems);
            h_w_packed.resize(static_cast<size_t>(chunk_pts));
            h_bf_map.resize(static_cast<size_t>(bf_entries));

            const int n_chunk_blks = static_cast<int>(chunk_spans.size());
#pragma omp parallel for schedule(dynamic, 1)
            for (int c = 0; c < n_chunk_blks; ++c) {
                size_t thread = 0;
#ifdef _OPENMP
                thread = omp_get_thread_num();
#endif
                const auto& blk = all_blocks[chunk_q_idx[c]];
                const auto& sp = chunk_spans[c];

                point_funcs[thread]->compute_functions(blk);
                auto point_values = point_funcs[thread]->basis_values()["PHI"];
                const double* phi_ptr = point_values->pointer()[0];
                const int lda_phi = point_values->ncol();

                double* dst_phi = h_phi_packed.data() + sp.phi_off;
                if (lda_phi == sp.nbf_blk) {
                    std::memcpy(dst_phi, phi_ptr,
                                static_cast<size_t>(sp.npts) * static_cast<size_t>(sp.nbf_blk) * sizeof(double));
                } else {
                    for (int p = 0; p < sp.npts; ++p) {
                        std::memcpy(dst_phi + static_cast<size_t>(p) * static_cast<size_t>(sp.nbf_blk),
                                    phi_ptr + static_cast<size_t>(p) * static_cast<size_t>(lda_phi),
                                    static_cast<size_t>(sp.nbf_blk) * sizeof(double));
                    }
                }
                std::memcpy(h_w_packed.data() + sp.pts_off, blk->w(),
                            static_cast<size_t>(sp.npts) * sizeof(double));
                const auto& bf_map = blk->functions_local_to_global();
                std::memcpy(h_bf_map.data() + sp.bf_off, bf_map.data(),
                            static_cast<size_t>(sp.nbf_blk) * sizeof(int));
            }

            gpu_doi.accumulate_chunk(chunk_spans, h_phi_packed.data(), phi_elems,
                                     h_w_packed.data(), chunk_pts, h_bf_map.data(), bf_entries);
        }

        gpu_doi.finalize(DOI_ij_, DOI_iu_, DOI_uv_);
        timer_off("Integration");
        return;
#else
        throw PSIEXCEPTION("USE_CUEST with DLPNO GPU options requires Psi4 compiled with ENABLE_cuEST=ON.");
#endif
    }

    std::vector<std::shared_ptr<BasisFunctions>> point_funcs(nthread);
    std::vector<Matrix> DOI_ij_temps(nthread);
    std::vector<Matrix> DOI_iu_temps(nthread);
    std::vector<Matrix> DOI_uv_temps(need_uv ? nthread : 0);
    std::vector<std::vector<double>> c_lmo_blk_buf(nthread);
    std::vector<std::vector<double>> c_pao_blk_buf(nthread);
    std::vector<std::vector<double>> phi_lmo_buf(nthread);
    std::vector<std::vector<double>> phi_lmo_w_buf(nthread);
    std::vector<std::vector<double>> phi_pao_buf(nthread);
    std::vector<std::vector<double>> phi_pao_w_buf(need_uv ? nthread : 0);

    for (size_t thread = 0; thread < nthread; thread++) {
        point_funcs[thread] = std::make_shared<BasisFunctions>(basisset_, max_points, nbf);
        DOI_ij_temps[thread] = Matrix("(i,j) Differential Overlap Integrals", naocc, naocc);
        DOI_iu_temps[thread] = Matrix("(i,u) Differential Overlap Integrals", naocc, npao);
        c_lmo_blk_buf[thread].resize(static_cast<size_t>(nbf) * static_cast<size_t>(naocc));
        c_pao_blk_buf[thread].resize(static_cast<size_t>(nbf) * static_cast<size_t>(npao));
        phi_lmo_buf[thread].resize(static_cast<size_t>(max_points) * static_cast<size_t>(naocc));
        phi_lmo_w_buf[thread].resize(static_cast<size_t>(max_points) * static_cast<size_t>(naocc));
        phi_pao_buf[thread].resize(static_cast<size_t>(max_points) * static_cast<size_t>(npao));
        if (need_uv) {
            DOI_uv_temps[thread] = Matrix("(u,v) Differential Overlap Integrals", npao, npao);
            phi_pao_w_buf[thread].resize(static_cast<size_t>(max_points) * static_cast<size_t>(npao));
        }
    }

    double** C_lmo_p = C_lmo_->pointer();
    double** C_pao_p = C_pao_->pointer();

    timer_on("Integration");
#pragma omp parallel for schedule(dynamic, 1)
    for (size_t Q = 0; Q < grid.blocks().size(); Q++) {
        size_t thread = 0;
#ifdef _OPENMP
        thread = omp_get_thread_num();
#endif

        std::shared_ptr<BlockOPoints> block = grid.blocks()[Q];
        const int nbf_block = block->local_nbf();
        const int npoints_block = block->npoints();
        if (npoints_block == 0 || nbf_block == 0) continue;

        // compute values of each basis function at each point in this block
        point_funcs[thread]->compute_functions(block);

        // the values we just computed (max_points x max_functions)
        auto point_values = point_funcs[thread]->basis_values()["PHI"];
        double* phi_ptr = point_values->pointer()[0];
        const int lda_phi = point_values->ncol();

        const auto& bf_map = block->functions_local_to_global();
        double* c_lmo_blk = c_lmo_blk_buf[thread].data();
        double* c_pao_blk = c_pao_blk_buf[thread].data();
        for (int k = 0; k < nbf_block; ++k) {
            const int g = bf_map[k];
            std::memcpy(c_lmo_blk + static_cast<size_t>(k) * naocc, C_lmo_p[g],
                        static_cast<size_t>(naocc) * sizeof(double));
            std::memcpy(c_pao_blk + static_cast<size_t>(k) * npao, C_pao_p[g],
                        static_cast<size_t>(npao) * sizeof(double));
        }

        double* phi_lmo = phi_lmo_buf[thread].data();
        double* phi_lmo_w = phi_lmo_w_buf[thread].data();
        double* phi_pao = phi_pao_buf[thread].data();

        // value of mo at each point
        C_DGEMM('N', 'N', npoints_block, naocc, nbf_block, 1.0, phi_ptr, lda_phi, c_lmo_blk, naocc, 0.0, phi_lmo,
                naocc);
        C_DGEMM('N', 'N', npoints_block, npao, nbf_block, 1.0, phi_ptr, lda_phi, c_pao_blk, npao, 0.0, phi_pao, npao);

        const double* w = block->w();
        for (int p = 0; p < npoints_block; ++p) {
            const double wp = w[p];
            double* lmo_row = phi_lmo + static_cast<size_t>(p) * naocc;
            double* lmo_w_row = phi_lmo_w + static_cast<size_t>(p) * naocc;
            for (int i = 0; i < naocc; ++i) {
                const double v2 = lmo_row[i] * lmo_row[i];
                lmo_row[i] = v2;
                lmo_w_row[i] = v2 * wp;
            }
            double* pao_row = phi_pao + static_cast<size_t>(p) * npao;
            if (need_uv) {
                double* pao_w_row = phi_pao_w_buf[thread].data() + static_cast<size_t>(p) * npao;
                for (int u = 0; u < npao; ++u) {
                    const double v2 = pao_row[u] * pao_row[u];
                    pao_row[u] = v2;
                    pao_w_row[u] = v2 * wp;
                }
            } else {
                for (int u = 0; u < npao; ++u) {
                    pao_row[u] *= pao_row[u];
                }
            }
        }

        C_DGEMM('T', 'N', naocc, naocc, npoints_block, 1.0, phi_lmo_w, naocc, phi_lmo, naocc, 1.0,
                DOI_ij_temps[thread].pointer()[0], naocc);
        C_DGEMM('T', 'N', naocc, npao, npoints_block, 1.0, phi_lmo_w, naocc, phi_pao, npao, 1.0,
                DOI_iu_temps[thread].pointer()[0], npao);
        if (need_uv) {
            C_DGEMM('T', 'N', npao, npao, npoints_block, 1.0, phi_pao_w_buf[thread].data(), npao, phi_pao, npao, 1.0,
                    DOI_uv_temps[thread].pointer()[0], npao);
        }
    }
    timer_off("Integration");

    DOI_ij_ = std::make_shared<Matrix>("(i,j) Differential Overlap Integrals", naocc, naocc);
    DOI_iu_ = std::make_shared<Matrix>("(i,u) Differential Overlap Integrals", naocc, npao);
    if (need_uv) {
        DOI_uv_ = std::make_shared<Matrix>("(u,v) Differential Overlap Integrals", npao, npao);
    }

    for (size_t thread = 0; thread < nthread; thread++) {
        DOI_ij_->add(DOI_ij_temps[thread]);
        DOI_iu_->add(DOI_iu_temps[thread]);
        if (need_uv) {
            DOI_uv_->add(DOI_uv_temps[thread]);
        }
    }

    DOI_ij_->sqrt_this();
    DOI_iu_->sqrt_this();
    if (need_uv) {
        DOI_uv_->sqrt_this();
    }
}

void DLPNO::compute_dipole_ints() {
    int natom = molecule_->natom();
    int naocc = nalpha_ - nfrzc();
    int nbf = C_lmo_->nrow();

    const auto ao_dipole = MintsHelper(basisset_, options_).ao_dipole();

    auto lmo_lmo_dipx = linalg::triplet(C_lmo_, ao_dipole[0], C_lmo_, true, false, false);
    auto lmo_lmo_dipy = linalg::triplet(C_lmo_, ao_dipole[1], C_lmo_, true, false, false);
    auto lmo_lmo_dipz = linalg::triplet(C_lmo_, ao_dipole[2], C_lmo_, true, false, false);

    auto lmo_pao_dipx = linalg::triplet(C_lmo_, ao_dipole[0], C_pao_, true, false, false);
    auto lmo_pao_dipy = linalg::triplet(C_lmo_, ao_dipole[1], C_pao_, true, false, false);
    auto lmo_pao_dipz = linalg::triplet(C_lmo_, ao_dipole[2], C_pao_, true, false, false);

    // < i | dipole | i >
    std::vector<Vector3> R_i;

    // < i | dipole | u >
    std::vector<std::vector<Vector3>> lmo_pao_dr(naocc);

    // e_u
    std::vector<SharedVector> lmo_pao_e(naocc);

    for (size_t i = 0; i < naocc; ++i) {
        R_i.push_back(Vector3(lmo_lmo_dipx->get(i, i), lmo_lmo_dipy->get(i, i), lmo_lmo_dipz->get(i, i)));
    }

    double T_CUT_DO_PRE = options_.get_double("T_CUT_DO_PRE");
#pragma omp parallel for schedule(dynamic, 1)
    for (int i = 0; i < naocc; ++i) {
        std::vector<int> pao_inds;
        const double* doi_row = DOI_iu_->pointer()[i];
        for (int u = 0; u < nbf; u++) {
            if (fabs(doi_row[u]) > T_CUT_DO_PRE) {
                pao_inds.push_back(u);
            }
        }
        pao_inds = contract_lists(pao_inds, atom_to_bf_);

        auto S_pao_i = submatrix_rows_and_cols(*S_pao_, pao_inds, pao_inds);
        auto F_pao_i = submatrix_rows_and_cols(*F_pao_, pao_inds, pao_inds);

        SharedMatrix X_pao_i;
        SharedVector e_pao_i;
        std::tie(X_pao_i, e_pao_i) = orthocanonicalizer(S_pao_i, F_pao_i);

        auto lmo_pao_dipx_i = submatrix_rows_and_cols(*lmo_pao_dipx, {i}, pao_inds);
        auto lmo_pao_dipy_i = submatrix_rows_and_cols(*lmo_pao_dipy, {i}, pao_inds);
        auto lmo_pao_dipz_i = submatrix_rows_and_cols(*lmo_pao_dipz, {i}, pao_inds);

        lmo_pao_dipx_i = linalg::doublet(lmo_pao_dipx_i, X_pao_i);
        lmo_pao_dipy_i = linalg::doublet(lmo_pao_dipy_i, X_pao_i);
        lmo_pao_dipz_i = linalg::doublet(lmo_pao_dipz_i, X_pao_i);

        int npao_i = X_pao_i->ncol();
        lmo_pao_dr[i].reserve(npao_i);
        const double* dxp = lmo_pao_dipx_i->pointer()[0];
        const double* dyp = lmo_pao_dipy_i->pointer()[0];
        const double* dzp = lmo_pao_dipz_i->pointer()[0];
        for (int u = 0; u < npao_i; u++) {
            lmo_pao_dr[i].emplace_back(dxp[u], dyp[u], dzp[u]);
        }
        lmo_pao_e[i] = e_pao_i;
    }

    dipole_pair_e_ = std::make_shared<Matrix>("Dipole SC MP2 Energies", naocc, naocc);
    dipole_pair_e_bound_ = std::make_shared<Matrix>("Parallel Dipole SC MP2 Energies", naocc, naocc);
    double** de_ptr = dipole_pair_e_->pointer();
    double** deb_ptr = dipole_pair_e_bound_->pointer();
    double** F_lmo_p = F_lmo_->pointer();

#pragma omp parallel for schedule(dynamic, 1)
    for (int i = 0; i < naocc; ++i) {
        const auto& dr_i = lmo_pao_dr[i];
        const int ni = static_cast<int>(dr_i.size());
        const double* ei = lmo_pao_e[i]->pointer();
        const double f_ii = F_lmo_p[i][i];

        for (int j = i + 1; j < naocc; ++j) {
            const Vector3 R_ij = R_i[i] - R_i[j];
            const double r2 = R_ij.dot(R_ij);
            const double r_norm = std::sqrt(r2);
            const Vector3 Rh_ij = R_ij / r_norm;

            const auto& dr_j = lmo_pao_dr[j];
            const int nj = static_cast<int>(dr_j.size());
            const double* ej = lmo_pao_e[j]->pointer();
            const double f_ij = f_ii + F_lmo_p[j][j];

            double dipole_pair_e_temp = 0.0;
            double dipole_pair_e_bound_temp = 0.0;

            for (int u = 0; u < ni; u++) {
                const Vector3& iu = dr_i[u];
                const double iu_rh = 3.0 * iu.dot(Rh_ij);
                const double e_iu = ei[u] - f_ij;
                for (int v = 0; v < nj; v++) {
                    const Vector3& jv = dr_j[v];
                    const double dot_ij = iu.dot(jv);
                    const double num_actual = dot_ij - iu_rh * jv.dot(Rh_ij);
                    const double num_linear = -2.0 * dot_ij;
                    const double inv_denom = 1.0 / (e_iu + ej[v]);

                    dipole_pair_e_temp += (num_actual * num_actual) * inv_denom;
                    dipole_pair_e_bound_temp += (num_linear * num_linear) * inv_denom;
                }
            }

            const double pref = -4.0 / (r2 * r2 * r2);
            dipole_pair_e_temp *= pref;
            dipole_pair_e_bound_temp *= pref;

            de_ptr[i][j] = dipole_pair_e_temp;
            de_ptr[j][i] = dipole_pair_e_temp;

            deb_ptr[i][j] = dipole_pair_e_bound_temp;
            deb_ptr[j][i] = dipole_pair_e_bound_temp;
        }
    }
}


void DLPNO::prep_sparsity(bool initial, bool final) {
    int natom = molecule_->natom();
    int nbf = basisset_->nbf();
    int nshell = basisset_->nshell();
    int naux = ribasis_->nbf();
    int naocc = nalpha_ - nfrzc();
    int npao = C_pao_->ncol();  // same as nbf

    auto bf_to_atom = std::vector<int>(nbf);
    auto ribf_to_atom = std::vector<int>(naux);

    for (size_t i = 0; i < nbf; ++i) {
        bf_to_atom[i] = basisset_->function_to_center(i);
    }

    for (size_t i = 0; i < naux; ++i) {
        ribf_to_atom[i] = ribasis_->function_to_center(i);
    }

    if (!final) {
        outfile->Printf("  ==> Forming Local MO Domains <==\n");

        // map from LMO to local DF domain (aux basis functions)
        // locality determined via mulliken charges

        lmo_to_ribfs_.clear();
        lmo_to_riatoms_.clear();

        lmo_to_ribfs_.resize(naocc);
        lmo_to_riatoms_.resize(naocc);

        double** S_p = reference_wavefunction_->S()->pointer();
        double** C_lmo_p = C_lmo_->pointer();

#pragma omp parallel for schedule(static)
        for (int i = 0; i < naocc; ++i) {
            // atomic mulliken populations for this orbital
            std::vector<double> mkn_pop(natom, 0.0);
            std::vector<double> c_col(nbf);
            std::vector<double> p_diag(nbf);
            for (int u = 0; u < nbf; ++u) {
                const double cu = C_lmo_p[u][i];
                c_col[u] = cu;
                p_diag[u] = cu * cu * S_p[u][u];
            }

            for (int u = 0; u < nbf; ++u) {
                const double cu = c_col[u];
                const double p_uu = p_diag[u];
                if (p_uu == 0.0) continue;
                const double* S_u = S_p[u];
                double sum_u = 0.0;
                for (int v = 0; v < nbf; ++v) {
                    const double denom = p_uu + p_diag[v];
                    if (denom > 0.0) {
                        sum_u += (c_col[v] * S_u[v]) / denom;
                    }
                }
                // By symmetry of S_uv and p_uv, summing both u and v splits equals 2 * sum over u.
                mkn_pop[bf_to_atom[u]] += (2.0 * cu * p_uu) * sum_u;
            }

            // if non-zero mulliken pop on atom, include atom in the LMO's fitting domain
            for (int a = 0; a < natom; a++) {
                if (fabs(mkn_pop[a]) > T_CUT_MKN_) {
                    lmo_to_riatoms_[i].push_back(a);

                    // each atom's aux orbitals are all-or-nothing for each LMO
                    for (int u : atom_to_ribf_[a]) {
                        lmo_to_ribfs_[i].push_back(u);
                    }
                }
            }
        }
    } // end if

    // map from LMO to local virtual domain (PAOs)
    // locality determined via differential overlap integrals

    lmo_to_paos_.resize(naocc);
    lmo_to_paoatoms_.resize(naocc);
    for (size_t i = 0; i < naocc; ++i) {
        // PAO domains determined by differential overlap integral
        std::vector<int> lmo_to_paos_temp;
        for (size_t u = 0; u < nbf; ++u) {
            if (fabs(DOI_iu_->get(i, u)) > T_CUT_DO_) {
                lmo_to_paos_temp.push_back(u);
            }
        }

        // if any PAO on an atom is in the list, we take all of the PAOs on that atom
        lmo_to_paos_[i] = contract_lists(lmo_to_paos_temp, atom_to_bf_);

        // contains the same information as previous map
        lmo_to_paoatoms_[i] = block_list(lmo_to_paos_[i], bf_to_atom);
    }

    // map from LMO to local occupied domain (other LMOs)
    // locality determined via differential overlap integrals
    //   and also approximated pair energies from dipole integrals
    // This is only performed in the initial step to eliminate dipole pairs
    if (initial) {
        i_j_to_ij_.resize(naocc);
        de_dipole_ = 0.0;

        for (size_t i = 0, ij = 0; i < naocc; i++) {
            for (size_t j = 0; j < naocc; j++) {
                bool overlap_big = (DOI_ij_->get(i, j) > options_.get_double("T_CUT_DO_IJ"));
                bool energy_big = (fabs(dipole_pair_e_bound_->get(i, j)) > T_CUT_PRE_);

                if (overlap_big || energy_big || i == j) {
                    i_j_to_ij_[i].push_back(ij);
                    ij_to_i_j_.push_back(std::make_pair(i, j));
                    ij++;
                } else {
                    de_dipole_ += dipole_pair_e_->get(i, j);
                    i_j_to_ij_[i].push_back(-1);
                }
            }
        }

        int n_lmo_pairs = ij_to_i_j_.size();

        for (size_t ij = 0; ij < n_lmo_pairs; ++ij) {
            size_t i, j;
            std::tie(i, j) = ij_to_i_j_[ij];
            ij_to_ji_.push_back(i_j_to_ij_[j][i]);
        }
    } // end if

    print_aux_domains();
    print_pao_domains();
    print_lmo_domains(initial);

    outfile->Printf("\n  ==> Merging LMO Domains into LMO Pair Domains <==\n");

    // map from (LMO, LMO) pair to local auxiliary and virtual domains
    // LMO pair domains are the union of LMO domains

    int n_lmo_pairs = ij_to_i_j_.size();

    lmopair_to_paos_.resize(n_lmo_pairs);
    lmopair_to_paoatoms_.resize(n_lmo_pairs);
    lmopair_to_ribfs_.resize(n_lmo_pairs);
    lmopair_to_riatoms_.resize(n_lmo_pairs);

#pragma omp parallel for
    for (size_t ij = 0; ij < n_lmo_pairs; ++ij) {
        size_t i, j;
        std::tie(i, j) = ij_to_i_j_[ij];

        lmopair_to_paos_[ij] = merge_lists(lmo_to_paos_[i], lmo_to_paos_[j]);
        lmopair_to_paoatoms_[ij] = merge_lists(lmo_to_paoatoms_[i], lmo_to_paoatoms_[j]);

        lmopair_to_ribfs_[ij] = merge_lists(lmo_to_ribfs_[i], lmo_to_ribfs_[j]);
        lmopair_to_riatoms_[ij] = merge_lists(lmo_to_riatoms_[i], lmo_to_riatoms_[j]);
    }

    // Create a list of lmos that "interact" with a lmo_pair
    // This is defined by all LMOs m such that im and jm form valid pairs
    lmopair_to_lmos_.clear();
    lmopair_to_lmos_.resize(n_lmo_pairs);
    lmopair_to_lmos_dense_.resize(n_lmo_pairs);

#pragma omp parallel for
    for (int ij = 0; ij < n_lmo_pairs; ++ij) {
        int i, j;
        std::tie(i, j) = ij_to_i_j_[ij];
        lmopair_to_lmos_dense_[ij] = std::vector<int>(naocc, -1);

        int m_ij = 0;
        for (int m = 0; m < naocc; ++m) {
            int im = i_j_to_ij_[i][m];
            int jm = i_j_to_ij_[j][m];

            if (im != -1 && jm != -1) {
                lmopair_to_lmos_[ij].push_back(m);
                lmopair_to_lmos_dense_[ij][m] = m_ij;
                m_ij++;
            }
        }
    } // end ij

    print_aux_pair_domains();
    print_lmo_pair_domains();
    print_pao_pair_domains();

    if (initial) {
        // => Coefficient Sparsity <= //

        // which basis functions (on which atoms) contribute to each local MO?
        lmo_to_bfs_.resize(naocc);
        lmo_to_atoms_.resize(naocc);
        const double t_cut_clmo = options_.get_double("T_CUT_CLMO");
        const double t_cut_cpao = options_.get_double("T_CUT_CPAO");
        double** C_lmo_p = C_lmo_->pointer();
        double** C_pao_p = C_pao_->pointer();

#pragma omp parallel for schedule(static)
        for (int i = 0; i < naocc; ++i) {
            for (int bf_ind = 0; bf_ind < nbf; ++bf_ind) {
                if (fabs(C_lmo_p[bf_ind][i]) > t_cut_clmo) {
                    lmo_to_bfs_[i].push_back(bf_ind);
                }
            }
            lmo_to_atoms_[i] = block_list(lmo_to_bfs_[i], bf_to_atom);
        }

        // which basis functions (on which atoms) contribute to each projected AO?
        pao_to_bfs_.resize(nbf);
        pao_to_atoms_.resize(nbf);

#pragma omp parallel for schedule(static)
        for (int u = 0; u < nbf; ++u) {
            for (int bf_ind = 0; bf_ind < nbf; ++bf_ind) {
                if (fabs(C_pao_p[bf_ind][u]) > t_cut_cpao) {
                    pao_to_bfs_[u].push_back(bf_ind);
                }
            }
            pao_to_atoms_[u] = block_list(pao_to_bfs_[u], bf_to_atom);
        }
    } // end if

    if (!final) {
        // determine maps to extended LMO domains, which are the union of an LMO's domain with domains
        //   of all interacting LMOs

        lmo_to_riatoms_ext_ = extend_maps(lmo_to_riatoms_, ij_to_i_j_);
        riatom_to_lmos_ext_ = invert_map(lmo_to_riatoms_ext_, natom);
        riatom_to_paos_ext_ = chain_maps(riatom_to_lmos_ext_, lmo_to_paos_);

        // We'll use these maps to screen the the local MO transform (first index):
        //   (mn|Q) * C_mi -> (in|Q)
        riatom_to_atoms1_ = chain_maps(riatom_to_lmos_ext_, lmo_to_atoms_);
        riatom_to_shells1_ = chain_maps(riatom_to_atoms1_, atom_to_shell_);
        riatom_to_bfs1_ = chain_maps(riatom_to_atoms1_, atom_to_bf_);

        // We'll use these maps to screen the projected AO transform (second index):
        //   (mn|Q) * C_nu -> (mu|Q)
        riatom_to_atoms2_ = chain_maps(riatom_to_lmos_ext_, chain_maps(lmo_to_paos_, pao_to_atoms_));
        riatom_to_shells2_ = chain_maps(riatom_to_atoms2_, atom_to_shell_);
        riatom_to_bfs2_ = chain_maps(riatom_to_atoms2_, atom_to_bf_);

        // Need dense versions of previous maps for quick lookup

        // riatom_to_lmos_ext_dense_[riatom][lmo] is the index of lmo in riatom_to_lmos_ext_[riatom]
        //   (if present), else -1
        riatom_to_lmos_ext_dense_.resize(natom);
        // riatom_to_paos_ext_dense_[riatom][pao] is the index of pao in riatom_to_paos_ext_[riatom]
        //   (if present), else -1
        riatom_to_paos_ext_dense_.resize(natom);

        // riatom_to_atoms1_dense_(1,2)[riatom][a] is true if the orbitals basis functions of atom A
        //   are needed for the (LMO,PAO) transform
        riatom_to_atoms1_dense_.resize(natom);
        riatom_to_atoms2_dense_.resize(natom);

        for (int a_ri = 0; a_ri < natom; a_ri++) {
            riatom_to_lmos_ext_dense_[a_ri] = std::vector<int>(naocc, -1);
            riatom_to_paos_ext_dense_[a_ri] = std::vector<int>(npao, -1);
            riatom_to_atoms1_dense_[a_ri] = std::vector<bool>(natom, false);
            riatom_to_atoms2_dense_[a_ri] = std::vector<bool>(natom, false);

            for (int i_ind = 0; i_ind < riatom_to_lmos_ext_[a_ri].size(); i_ind++) {
                int i = riatom_to_lmos_ext_[a_ri][i_ind];
                riatom_to_lmos_ext_dense_[a_ri][i] = i_ind;
            }
            for (int u_ind = 0; u_ind < riatom_to_paos_ext_[a_ri].size(); u_ind++) {
                int u = riatom_to_paos_ext_[a_ri][u_ind];
                riatom_to_paos_ext_dense_[a_ri][u] = u_ind;
            }
            for (int a_bf : riatom_to_atoms1_[a_ri]) {
                riatom_to_atoms1_dense_[a_ri][a_bf] = true;
            }
            for (int a_bf : riatom_to_atoms2_[a_ri]) {
                riatom_to_atoms2_dense_[a_ri][a_bf] = true;
            }
        }
    } // end if
}

void DLPNO::compute_qij() {
    timer_on("(mn|K)->(ij|K)");

    int nbf = basisset_->nbf();
    int naux = ribasis_->nbf();
    double ints_tolerance = options_.get_double("DLPNO_AO_INTS_TOL");

    size_t nthread = 1;
#ifdef _OPENMP
    nthread = omp_get_max_threads();
#endif

    std::shared_ptr<IntegralFactory> factory =
        std::make_shared<IntegralFactory>(ribasis_, BasisSet::zero_ao_basis_set(), basisset_, basisset_);
    std::vector<std::shared_ptr<TwoBodyAOInt>> eris(nthread);

    eris[0] = std::shared_ptr<TwoBodyAOInt>(factory->eri());
    for (size_t thread = 1; thread < nthread; thread++) {
        eris[thread] = std::shared_ptr<TwoBodyAOInt>(eris.front()->clone());
    }

    outfile->Printf("\n  ==> Transforming 3-Index Integrals to LMO/LMO basis <==\n");

    auto SC_lmo = linalg::doublet(reference_wavefunction_->S(), C_lmo_, false, false);

    qij_.resize(naux);

    // LMO-LMO DF ints
#pragma omp parallel for schedule(dynamic, 1)
    for (int Q = 0; Q < ribasis_->nshell(); Q++) {
        int nq = ribasis_->shell(Q).nfunction();
        int qstart = ribasis_->shell(Q).function_index();
        int centerQ = ribasis_->shell_to_center(Q);

        size_t thread = 0;
#ifdef _OPENMP
        thread = omp_get_thread_num();
#endif

        // Sparse lists for LMO/LMO
        auto bf_map_lmo = riatom_to_bfs1_[centerQ];

        // inverse map, from global basis function index to auxiliary specific index
        std::vector<int> bf_map_lmo_inv(nbf, -1);
        for (int m_ind = 0; m_ind < bf_map_lmo.size(); m_ind++) {
            bf_map_lmo_inv[bf_map_lmo[m_ind]] = m_ind;
        }

        for (size_t q = 0; q < nq; q++) {
            qij_[qstart + q] = std::make_shared<Matrix>("(mn|Q)", bf_map_lmo.size(), bf_map_lmo.size());
        }

        for (int M : riatom_to_shells1_[centerQ]) {
            int nm = basisset_->shell(M).nfunction();
            int mstart = basisset_->shell(M).function_index();
            int centerM = basisset_->shell_to_center(M);

            for (int N : riatom_to_shells1_[centerQ]) {
                int nn = basisset_->shell(N).nfunction();
                int nstart = basisset_->shell(N).function_index();
                int centerN = basisset_->shell_to_center(N);

                // is (N in the list of M's) and (M in the list of N's)?
                // This is (probably) not needed here, but this is copied from the qia integral code for DLPNO-MP2
                bool MN_symmetry =
                    (riatom_to_atoms1_dense_[centerQ][centerN] && riatom_to_atoms1_dense_[centerQ][centerM]);

                // if so, we want to exploit (MN|Q) <-> (NM|Q) symmetry
                if (N < M && MN_symmetry) continue;

                // AO ERI Screening
                if (J_metric_shell_diag_[Q] * eris[thread]->shell_pair_value(M, N) < ints_tolerance * ints_tolerance) continue;

                eris[thread]->compute_shell(Q, 0, M, N);
                const double* buffer = eris[thread]->buffer();

                for (int q = 0, index = 0; q < nq; q++) {
                    for (int m = 0; m < nm; m++) {
                        for (int n = 0; n < nn; n++, index++) {
                            int index_m = bf_map_lmo_inv[mstart + m];
                            int index_n = bf_map_lmo_inv[nstart + n];
                            qij_[qstart + q]->set(index_m, index_n, buffer[index]);
                        }
                    }
                }

                // (MN|Q) <-> (NM|Q) symmetry
                if (N > M && MN_symmetry) {
                    for (int q = 0, index = 0; q < nq; q++) {
                        for (int m = 0; m < nm; m++) {
                            for (int n = 0; n < nn; n++, index++) {
                                int index_m = bf_map_lmo_inv[mstart + m];
                                int index_n = bf_map_lmo_inv[nstart + n];
                                qij_[qstart + q]->set(index_n, index_m, buffer[index]);
                            }
                        }
                    }
                }

            } // N loop
        } // M loop

        auto C_lmo_slice = submatrix_rows_and_cols(*SC_lmo, riatom_to_bfs1_[centerQ], riatom_to_lmos_ext_[centerQ]);
        auto S_aa = submatrix_rows_and_cols(*reference_wavefunction_->S(), riatom_to_bfs1_[centerQ], riatom_to_bfs1_[centerQ]);
        C_DGESV_wrapper(S_aa, C_lmo_slice);

        // (mn|Q) C_mi C_nj ->(ij|Q)
        for (size_t q = 0; q < nq; q++) {
            qij_[qstart+q] = linalg::triplet(C_lmo_slice, qij_[qstart+q], C_lmo_slice, true, false, false);
        }
    }

    timer_off("(mn|K)->(ij|K)");
}

void DLPNO::compute_qia() {
    if (options_.get_bool("USE_CUEST") && options_.get_bool("DLPNO_CUEST_DF_INTS")) {
#ifdef USING_cuEST
        if (gpu_qia_ && gpu_qia_->data()) {
            outfile->Printf(
                "\n  ==> Reusing GPU-resident 3-Index Integrals (Q|iu) from Crude Prescreening <==\n\n");
            return;
        }
        if (qia_host_superset_ && qia_host_superset_->populated) {
            if (slice_qia_from_host_superset(/*consume=*/true)) {
                return;
            }
            clear_qia_host_superset();
        }
        compute_qia_cuest();
        return;
#else
        throw PSIEXCEPTION(
            "USE_CUEST=True with DLPNO_CUEST_DF_INTS=True was requested, but Psi4 was built without cuEST support.");
#endif
    }
#ifdef USING_cuEST
    gpu_qia_.reset();
    clear_qia_host_superset();
#endif

    timer_on("(mn|K) -> (ia|K)");

    int nbf = basisset_->nbf();
    int naux = ribasis_->nbf();
    double ints_tolerance = options_.get_double("DLPNO_AO_INTS_TOL");

    size_t nthread = 1;
#ifdef _OPENMP
    nthread = omp_get_max_threads();
#endif

    std::shared_ptr<IntegralFactory> factory =
        std::make_shared<IntegralFactory>(ribasis_, BasisSet::zero_ao_basis_set(), basisset_, basisset_);
    std::vector<std::shared_ptr<TwoBodyAOInt>> eris(nthread);

    eris[0] = std::shared_ptr<TwoBodyAOInt>(factory->eri());
    for (size_t thread = 1; thread < nthread; thread++) {
        eris[thread] = std::shared_ptr<TwoBodyAOInt>(eris.front()->clone());
    }

    outfile->Printf("\n  ==> Transforming 3-Index Integrals to LMO/PAO basis <==\n");

    auto SC_lmo =
        linalg::doublet(reference_wavefunction_->S(), C_lmo_, false, false);  // intermediate for coefficient fitting

    qia_.resize(naux);

#pragma omp parallel for schedule(dynamic, 1)
    for (int Q = 0; Q < ribasis_->nshell(); Q++) {
        int nq = ribasis_->shell(Q).nfunction();
        int qstart = ribasis_->shell(Q).function_index();
        int centerQ = ribasis_->shell_to_center(Q);

        size_t thread = 0;
#ifdef _OPENMP
        thread = omp_get_thread_num();
#endif
        // sparse lists of non-screened basis functions
        auto bf_map1 = riatom_to_bfs1_[centerQ];
        auto bf_map2 = riatom_to_bfs2_[centerQ];

        // inverse map, from global (non-screened) bf-index to Q-specific (screened) index
        std::vector<int> bf_map1_inv(nbf, -1);
        std::vector<int> bf_map2_inv(nbf, -1);
        for (int m_ind = 0; m_ind < bf_map1.size(); m_ind++) {
            bf_map1_inv[bf_map1[m_ind]] = m_ind;
        }
        for (int n_ind = 0; n_ind < bf_map2.size(); n_ind++) {
            bf_map2_inv[bf_map2[n_ind]] = n_ind;
        }

        for (size_t q = 0; q < nq; q++) {
            qia_[qstart + q] = std::make_shared<Matrix>("(mn|Q)", bf_map1.size(), bf_map2.size());
        }

        for (int M : riatom_to_shells1_[centerQ]) {
            int nm = basisset_->shell(M).nfunction();
            int mstart = basisset_->shell(M).function_index();
            int centerM = basisset_->shell_to_center(M);

            for (int N : riatom_to_shells2_[centerQ]) {
                int nn = basisset_->shell(N).nfunction();
                int nstart = basisset_->shell(N).function_index();
                int centerN = basisset_->shell_to_center(N);

                // is (N in the list of M's) and (M in the list of N's)?
                bool MN_symmetry =
                    (riatom_to_atoms1_dense_[centerQ][centerN] && riatom_to_atoms2_dense_[centerQ][centerM]);

                // if so, we want to exploit (MN|Q) <-> (NM|Q) symmetry
                if (N < M && MN_symmetry) continue;

                // AO ERI Screening
                if (J_metric_shell_diag_[Q] * eris[thread]->shell_pair_value(M, N) < ints_tolerance * ints_tolerance) continue;

                eris[thread]->compute_shell(Q, 0, M, N);
                const double* buffer = eris[thread]->buffer();

                for (int q = 0, index = 0; q < nq; q++) {
                    for (int m = 0; m < nm; m++) {
                        for (int n = 0; n < nn; n++, index++) {
                            qia_[qstart + q]->set(bf_map1_inv[mstart + m], bf_map2_inv[nstart + n], buffer[index]);
                        }
                    }
                }

                // (MN|Q) <-> (NM|Q) symmetry
                if (N > M && MN_symmetry) {
                    for (int q = 0, index = 0; q < nq; q++) {
                        for (int m = 0; m < nm; m++) {
                            for (int n = 0; n < nn; n++, index++) {
                                qia_[qstart + q]->set(bf_map1_inv[nstart + n], bf_map2_inv[mstart + m], buffer[index]);
                            }
                        }
                    }
                }

            }  // N loop
        }      // M loop

        auto C_pao_slice = submatrix_rows_and_cols(*C_pao_, riatom_to_bfs2_[centerQ], riatom_to_paos_ext_[centerQ]);

        //// Here we'll refit the coefficients of C_lmo_slice to minimize residual from unscreened orbitals
        //// This lets us get away with agressive coefficient screening
        //// Boughton and Pulay 1992 JCC, Equation 3

        // Solve for C_lmo_slice such that S[local,local] @ C_lmo_slice ~= S[local,all] @ C_lmo_
        auto C_lmo_slice =
            submatrix_rows_and_cols(*SC_lmo, riatom_to_bfs1_[centerQ], riatom_to_lmos_ext_[centerQ]);
        auto S_aa =
            submatrix_rows_and_cols(*reference_wavefunction_->S(), riatom_to_bfs1_[centerQ], riatom_to_bfs1_[centerQ]);
        C_DGESV_wrapper(S_aa, C_lmo_slice);

        // (mn|Q) C_mi C_nu -> (iu|Q)
        for (size_t q = 0; q < nq; q++) {
            qia_[qstart + q] = linalg::triplet(C_lmo_slice, qia_[qstart + q], C_pao_slice, true, false, false);
        }

    }  // Q loop

    timer_off("(mn|K) -> (ia|K)");

    if (!full_metric_) {
        timer_on("(K|L)");

        // Compute the full metric, don't invert
        auto metric = FittingMetric(ribasis_, true);
        metric.form_fitting_metric();
        full_metric_ = std::make_shared<Matrix>(metric.get_metric());

        timer_off("(K|L)");
    }
}

#ifdef USING_cuEST
namespace {

template <typename T>
class DlpnoCuestDeviceBuf {
    T* ptr_ = nullptr;
    size_t count_ = 0;

   public:
    DlpnoCuestDeviceBuf() = default;
    explicit DlpnoCuestDeviceBuf(size_t count, const char* label = "DLPNO GPU buffer") : count_(count) {
        if (count_ > 0) {
            const size_t bytes = count_ * sizeof(T);
            cudaError_t err = cudaMalloc(reinterpret_cast<void**>(&ptr_), bytes);
            if (err != cudaSuccess) {
                size_t free_b = 0, total_b = 0;
                std::ostringstream msg;
                msg << label << ": cudaMalloc of " << bytes << " bytes failed: " << cudaGetErrorString(err);
                if (cuest_common::device_memory(&free_b, &total_b)) {
                    msg << " (free=" << free_b << " B, total=" << total_b << " B)";
                }
                throw PSIEXCEPTION(msg.str());
            }
        }
    }
    ~DlpnoCuestDeviceBuf() noexcept { reset(); }
    void reset() noexcept {
        if (ptr_) {
            cudaFree(ptr_);
            ptr_ = nullptr;
            count_ = 0;
        }
    }
    DlpnoCuestDeviceBuf(const DlpnoCuestDeviceBuf&) = delete;
    DlpnoCuestDeviceBuf& operator=(const DlpnoCuestDeviceBuf&) = delete;
    DlpnoCuestDeviceBuf(DlpnoCuestDeviceBuf&& other) noexcept : ptr_(other.ptr_), count_(other.count_) {
        other.ptr_ = nullptr;
        other.count_ = 0;
    }
    DlpnoCuestDeviceBuf& operator=(DlpnoCuestDeviceBuf&& other) noexcept {
        if (this != &other) {
            reset();
            ptr_ = other.ptr_;
            count_ = other.count_;
            other.ptr_ = nullptr;
            other.count_ = 0;
        }
        return *this;
    }
    T* get() const { return ptr_; }
    T* release() noexcept {
        T* p = ptr_;
        ptr_ = nullptr;
        count_ = 0;
        return p;
    }
    size_t capacity() const { return count_; }
    size_t bytes() const { return count_ * sizeof(T); }
    void ensure(size_t count, const char* label = "DLPNO GPU buffer") {
        if (count <= count_) return;
        reset();
        if (count == 0) return;
        const size_t bytes = count * sizeof(T);
        cudaError_t err = cudaMalloc(reinterpret_cast<void**>(&ptr_), bytes);
        if (err != cudaSuccess) {
            size_t free_b = 0, total_b = 0;
            std::ostringstream msg;
            msg << label << ": cudaMalloc of " << bytes << " bytes failed: " << cudaGetErrorString(err);
            if (cuest_common::device_memory(&free_b, &total_b)) {
                msg << " (free=" << free_b << " B, total=" << total_b << " B)";
            }
            throw PSIEXCEPTION(msg.str());
        }
        count_ = count;
    }
};

template <typename T>
class DlpnoCuestPinnedBuf {
    T* ptr_ = nullptr;
    size_t count_ = 0;

   public:
    DlpnoCuestPinnedBuf() = default;
    explicit DlpnoCuestPinnedBuf(size_t count, const char* label = "DLPNO pinned buffer") : count_(count) {
        if (count_ > 0) {
            const size_t bytes = count_ * sizeof(T);
            cudaError_t err = cudaHostAlloc(reinterpret_cast<void**>(&ptr_), bytes, cudaHostAllocDefault);
            if (err != cudaSuccess) {
                std::ostringstream msg;
                msg << label << ": cudaHostAlloc of " << bytes << " bytes failed: " << cudaGetErrorString(err);
                throw PSIEXCEPTION(msg.str());
            }
        }
    }
    ~DlpnoCuestPinnedBuf() noexcept { reset(); }
    void reset() noexcept {
        if (ptr_) {
            cudaFreeHost(ptr_);
            ptr_ = nullptr;
            count_ = 0;
        }
    }
    void ensure(size_t count, const char* label = "DLPNO pinned buffer") {
        if (count <= count_) return;
        reset();
        if (count == 0) return;
        const size_t bytes = count * sizeof(T);
        cudaError_t err = cudaHostAlloc(reinterpret_cast<void**>(&ptr_), bytes, cudaHostAllocDefault);
        if (err != cudaSuccess) {
            std::ostringstream msg;
            msg << label << ": cudaHostAlloc of " << bytes << " bytes failed: " << cudaGetErrorString(err);
            throw PSIEXCEPTION(msg.str());
        }
        count_ = count;
    }
    DlpnoCuestPinnedBuf(const DlpnoCuestPinnedBuf&) = delete;
    DlpnoCuestPinnedBuf& operator=(const DlpnoCuestPinnedBuf&) = delete;
    T* get() const { return ptr_; }
    T* release() noexcept {
        T* p = ptr_;
        ptr_ = nullptr;
        count_ = 0;
        return p;
    }
    size_t capacity() const { return count_; }
    size_t bytes() const { return count_ * sizeof(T); }
};

class DlpnoCuestEvent {
    cudaEvent_t ev_ = nullptr;

   public:
    DlpnoCuestEvent() { CHECK_CUDA(cudaEventCreate(&ev_)); }
    ~DlpnoCuestEvent() noexcept {
        if (ev_) cudaEventDestroy(ev_);
    }
    DlpnoCuestEvent(const DlpnoCuestEvent&) = delete;
    DlpnoCuestEvent& operator=(const DlpnoCuestEvent&) = delete;
    cudaEvent_t get() const { return ev_; }
    void record(cudaStream_t stream) const { CHECK_CUDA(cudaEventRecord(ev_, stream)); }
    static double elapsed_sec(const DlpnoCuestEvent& a, const DlpnoCuestEvent& b) {
        float ms = 0.0f;
        CHECK_CUDA(cudaEventElapsedTime(&ms, a.ev_, b.ev_));
        return static_cast<double>(ms) * 1.0e-3;
    }
};

class DlpnoCublasMathGuard {
    cublasMath_t prev_mode_ = CUBLAS_DEFAULT_MATH;
    bool active_ = false;

   public:
    DlpnoCublasMathGuard() {
        CHECK_CUBLAS(cublasGetMathMode(cublas_handle, &prev_mode_));
        if (prev_mode_ != CUBLAS_DEFAULT_MATH) {
            CHECK_CUBLAS(cublasSetMathMode(cublas_handle, CUBLAS_DEFAULT_MATH));
            active_ = true;
        }
    }
    ~DlpnoCublasMathGuard() noexcept {
        if (active_) {
            cublasSetMathMode(cublas_handle, prev_mode_);
        }
    }
    DlpnoCublasMathGuard(const DlpnoCublasMathGuard&) = delete;
    DlpnoCublasMathGuard& operator=(const DlpnoCublasMathGuard&) = delete;
};

    // Build J^{+1/2} on GPU from host full_metric_ (symmetric naux x naux) within budget.
    void build_jhalf_on_gpu(
        const SharedMatrix& full_metric,
        size_t naux,
        double condition,
        size_t plan_persistent,
        size_t budget,
        size_t free_bytes,
        DlpnoCuestDeviceBuf<double>& d_Jhalf,
        int& n_dropped_eigs,
        bool print_mem_row = true) {
        const size_t jhalf_bytes = naux * naux * sizeof(double);
        d_Jhalf = DlpnoCuestDeviceBuf<double>(naux * naux, "DLPNO J^{+1/2}");
        n_dropped_eigs = 0;

        int lwork = 0;
        CHECK_CUSOLVER(cusolverDnDsyevd_bufferSize(
            cusolver_handle, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_UPPER,
            static_cast<int>(naux), d_Jhalf.get(), static_cast<int>(naux), d_Jhalf.get(), &lwork));

        const size_t metric_peak =
            plan_persistent + 3 * jhalf_bytes + 2 * naux * sizeof(double) +
            static_cast<size_t>(lwork) * sizeof(double) + sizeof(int);
        if (metric_peak > budget) {
            std::ostringstream msg;
            msg << "DLPNO cuEST DF Ints (Metric J^1/2): required " << metric_peak
                << " B exceeds GPU budget " << budget << " B (plan_persistent=" << plan_persistent
                << " B, naux=" << naux << ", free=" << free_bytes << " B).";
            throw PSIEXCEPTION(msg.str());
        }

        if (print_mem_row) {
            cuest_common::print_memory_row("Metric J^1/2", jhalf_bytes,
                                           2 * jhalf_bytes + static_cast<size_t>(lwork) * sizeof(double));
        }

        DlpnoCuestDeviceBuf<double> d_U(naux * naux, "DLPNO metric eigenvectors");
        DlpnoCuestDeviceBuf<double> d_W(naux, "DLPNO metric eigenvalues");
        DlpnoCuestDeviceBuf<double> d_work(static_cast<size_t>(lwork), "DLPNO syevd scratch");
        DlpnoCuestDeviceBuf<int> d_info(1, "DLPNO syevd info");

        CHECK_CUDA(cudaMemcpyAsync(d_U.get(), full_metric->pointer()[0], jhalf_bytes,
                                   cudaMemcpyHostToDevice, stream_handle));
        // Zero cuSOLVER workspace so sytrd4_gpu padding reads remain initcheck-clean.
        CHECK_CUDA(cudaMemsetAsync(d_W.get(), 0, naux * sizeof(double), stream_handle));
        CHECK_CUDA(cudaMemsetAsync(d_work.get(), 0, static_cast<size_t>(lwork) * sizeof(double), stream_handle));
        CHECK_CUDA(cudaMemsetAsync(d_info.get(), 0, sizeof(int), stream_handle));
        CHECK_CUSOLVER(cusolverDnDsyevd(
            cusolver_handle, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_UPPER,
            static_cast<int>(naux), d_U.get(), static_cast<int>(naux),
            d_W.get(), d_work.get(), lwork, d_info.get()));

        int h_info = 0;
        std::vector<double> h_W(naux);
        CHECK_CUDA(cudaMemcpyAsync(&h_info, d_info.get(), sizeof(int), cudaMemcpyDeviceToHost, stream_handle));
        CHECK_CUDA(cudaMemcpyAsync(h_W.data(), d_W.get(), naux * sizeof(double), cudaMemcpyDeviceToHost, stream_handle));
        CHECK_CUDA(cudaStreamSynchronize(stream_handle));

        const char* force_syev_env = std::getenv("PSI4_DLPNO_FORCE_SYEV_FALLBACK");
        const bool force_syev_fb = (force_syev_env != nullptr && force_syev_env[0] == '1');
        if (h_info != 0 || force_syev_fb) {
            outfile->Printf("    DLPNO cuEST DF Ints: cusolverDnDsyevd returned info=%d; falling back to host LAPACK.\n",
                            h_info);
            auto U_host = std::make_shared<Matrix>("DLPNO metric eigvecs (host fallback)", naux, naux);
            auto W_host = std::make_shared<Vector>("DLPNO metric eigvals (host fallback)", naux);
            full_metric->diagonalize(U_host, W_host, ascending);
            std::memcpy(h_W.data(), W_host->pointer(), naux * sizeof(double));
            std::vector<double> h_U_colmaj(naux * naux);
            double** up = U_host->pointer();
            for (size_t c = 0; c < naux; ++c) {
                for (size_t r = 0; r < naux; ++r) {
                    h_U_colmaj[r + c * naux] = up[r][c];
                }
            }
            CHECK_CUDA(cudaMemcpyAsync(d_U.get(), h_U_colmaj.data(), jhalf_bytes,
                                       cudaMemcpyHostToDevice, stream_handle));
            CHECK_CUDA(cudaStreamSynchronize(stream_handle));
        }

        d_work.reset();
        d_info.reset();

        const double lam_max = (naux > 0) ? h_W[naux - 1] : 0.0;
        const double thresh = condition * lam_max;
        std::vector<double> h_S(naux, 0.0);
        for (size_t k = 0; k < naux; ++k) {
            if (h_W[k] > thresh && h_W[k] > 0.0) {
                h_S[k] = std::sqrt(h_W[k]);
            } else {
                ++n_dropped_eigs;
            }
        }

        DlpnoCuestDeviceBuf<double> d_S(naux, "DLPNO sqrt eigenvalues");
        DlpnoCuestDeviceBuf<double> d_US(naux * naux, "DLPNO scaled eigenvectors");
        CHECK_CUDA(cudaMemcpyAsync(d_S.get(), h_S.data(), naux * sizeof(double), cudaMemcpyHostToDevice, stream_handle));

        CHECK_CUBLAS(cublasDdgmm(
            cublas_handle, CUBLAS_SIDE_RIGHT, static_cast<int>(naux), static_cast<int>(naux),
            d_U.get(), static_cast<int>(naux), d_S.get(), 1, d_US.get(), static_cast<int>(naux)));

        const double one = 1.0, zero = 0.0;
        CHECK_CUBLAS(cublasDgemm(
            cublas_handle, CUBLAS_OP_N, CUBLAS_OP_T,
            static_cast<int>(naux), static_cast<int>(naux), static_cast<int>(naux),
            &one, d_US.get(), static_cast<int>(naux), d_U.get(), static_cast<int>(naux),
            &zero, d_Jhalf.get(), static_cast<int>(naux)));
        CHECK_CUDA(cudaStreamSynchronize(stream_handle));
    }

    // RAII parameter guard for cuEST parameter handles used by Q-chunked stored DFMO.
    template <typename T>
    class DlpnoCuestParamGuard {
        cuestParametersType_t type_;
        T handle_ = nullptr;

       public:
        explicit DlpnoCuestParamGuard(cuestParametersType_t type) : type_(type) {
            CHECK_CUEST(cuestParametersCreate(type_, reinterpret_cast<void**>(&handle_)));
        }
        ~DlpnoCuestParamGuard() noexcept {
            if (handle_) cuestParametersDestroy(type_, handle_);
        }
        DlpnoCuestParamGuard(const DlpnoCuestParamGuard&) = delete;
        DlpnoCuestParamGuard& operator=(const DlpnoCuestParamGuard&) = delete;
        T get() const { return handle_; }
    };

    // RAII wrapper for a standalone cuEST AO pair list reused across auxiliary chunks.
    struct DlpnoCuestPairList {
        cuest_common::WorkspacePtr ws;
        cuestAOPairList_t handle = nullptr;
        size_t persistent_bytes = 0;

        ~DlpnoCuestPairList() noexcept {
            if (handle) {
                cuestAOPairListDestroy(handle);
                handle = nullptr;
            }
            ws.reset();
        }
        DlpnoCuestPairList() = default;
        DlpnoCuestPairList(const DlpnoCuestPairList&) = delete;
        DlpnoCuestPairList& operator=(const DlpnoCuestPairList&) = delete;
    };

    // RAII wrapper for an auxiliary sub-basis holding all RI shells on active atoms [atom_beg, atom_end)
    // and one tightest s-shell on each inactive atom (satisfying cuEST's numAtoms and non-empty center rules).
    struct DlpnoCuestAuxSubBasis {
        cuest_common::WorkspacePtr ws;
        cuestAOBasis_t handle = nullptr;
        size_t persistent_bytes = 0;
        std::vector<int> global_q;
        size_t active_c_beg = 0;
        size_t active_c_end = 0;

        size_t naux_chunk() const { return global_q.size(); }
        size_t n_active() const { return active_c_end - active_c_beg; }

        void reset() noexcept {
            if (handle) {
                cuestAOBasisDestroy(handle);
                handle = nullptr;
            }
            ws.reset();
            persistent_bytes = 0;
            global_q.clear();
            active_c_beg = 0;
            active_c_end = 0;
        }

        ~DlpnoCuestAuxSubBasis() noexcept { reset(); }
        DlpnoCuestAuxSubBasis() = default;
        DlpnoCuestAuxSubBasis(const DlpnoCuestAuxSubBasis&) = delete;
        DlpnoCuestAuxSubBasis& operator=(const DlpnoCuestAuxSubBasis&) = delete;
    };

    // RAII wrapper for a per-chunk stored (direct=false) cuEST DF integral plan.
    struct DlpnoCuestStoredDfPlan {
        cuest_common::WorkspacePtr ws;
        cuestDFIntPlan_t handle = nullptr;
        size_t persistent_bytes = 0;

        ~DlpnoCuestStoredDfPlan() noexcept {
            if (handle) {
                cuestDFIntPlanDestroy(handle);
                handle = nullptr;
            }
            ws.reset();
        }
        DlpnoCuestStoredDfPlan() = default;
        DlpnoCuestStoredDfPlan(const DlpnoCuestStoredDfPlan&) = delete;
        DlpnoCuestStoredDfPlan& operator=(const DlpnoCuestStoredDfPlan&) = delete;
    };

    bool try_query_dfmo_ws_for_plan(cuestDFIntPlan_t plan, size_t nleft, size_t nright,
                                    size_t var_bytes, cuestWorkspaceDescriptor_t* out_desc) {
        if (!plan || !out_desc || nleft == 0 || nright == 0 || var_bytes == 0) return false;
        DlpnoCuestParamGuard<cuestDFMOIntegralsComputeParameters_t> params(CUEST_DFMOINTEGRALSCOMPUTE_PARAMETERS);
        cuestWorkspaceDescriptor_t var_desc{};
        var_desc.hostBufferSizeInBytes = 0;
        var_desc.deviceBufferSizeInBytes = var_bytes;
        cuestWorkspaceDescriptor_t temp_desc{};
        const uint64_t nl = static_cast<uint64_t>(nleft);
        const uint64_t nr = static_cast<uint64_t>(nright);
        cuestStatus_t status = cuestDFMOIntegralsComputeWorkspaceQuery(
            cuest_handle, plan, params.get(), &var_desc, &temp_desc, 1, &nl, &nr, nullptr, nullptr, nullptr);
        if (status == CUEST_STATUS_SUCCESS) {
            *out_desc = temp_desc;
            return true;
        }
        if (status == CUEST_STATUS_EXCEPTION || status == CUEST_STATUS_INVALID_ARGUMENT ||
            status == CUEST_STATUS_INVALID_SIZE) {
            return false;
        }
        CHECK_CUEST(status);
        return false;
    }

    void compute_dfmo_for_plan(cuestDFIntPlan_t plan, size_t nleft, size_t nright,
                               const double* d_Cleft, const double* d_Cright, double* d_out,
                               size_t var_bytes, size_t max_temp_bytes) {
        DlpnoCuestParamGuard<cuestDFMOIntegralsComputeParameters_t> params(CUEST_DFMOINTEGRALSCOMPUTE_PARAMETERS);
        cuestWorkspaceDescriptor_t var_desc{};
        var_desc.hostBufferSizeInBytes = 0;
        var_desc.deviceBufferSizeInBytes = var_bytes;
        cuestWorkspaceDescriptor_t temp_desc{};
        const uint64_t nl = static_cast<uint64_t>(nleft);
        const uint64_t nr = static_cast<uint64_t>(nright);
        CHECK_CUEST(cuestDFMOIntegralsComputeWorkspaceQuery(
            cuest_handle, plan, params.get(), &var_desc, &temp_desc, 1, &nl, &nr, d_Cleft, d_Cright, d_out));
        auto temp_ws = cuest_common::allocateWorkspaceSafe(
            temp_desc, max_temp_bytes, "cuEST Q-chunked DFMO transform scratch");
        CHECK_CUEST(cuestDFMOIntegralsCompute(
            cuest_handle, plan, params.get(), &var_desc, temp_ws.get(), 1, &nl, &nr, d_Cleft, d_Cright, d_out));
    }

    size_t query_syevd_metric_peak(size_t naux_c, size_t held_bytes) {
        const size_t jhalf_bytes = naux_c * naux_c * sizeof(double);
        int lwork = 0;
        CHECK_CUSOLVER(cusolverDnDsyevd_bufferSize(
            cusolver_handle, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_UPPER,
            static_cast<int>(naux_c), nullptr, static_cast<int>(naux_c), nullptr, &lwork));
        return held_bytes + 3 * jhalf_bytes + 2 * naux_c * sizeof(double) +
               static_cast<size_t>(lwork) * sizeof(double) + sizeof(int);
    }

}  // namespace

void DLPNO::clear_qia_host_superset() {
    qia_host_superset_.reset();
}

void DLPNO::prepare_qia_host_superset(double t_cut_mkn_ref, double t_cut_do_ref) {
    clear_qia_host_superset();

    const int natom = molecule_->natom();
    const int nbf = basisset_->nbf();
    const size_t naux = static_cast<size_t>(ribasis_->nbf());
    const int naocc = nalpha_ - nfrzc();
    if (natom == 0 || nbf == 0 || naux == 0 || naocc == 0) return;

    std::vector<int> bf_to_atom(nbf);
    for (int u = 0; u < nbf; ++u) {
        bf_to_atom[u] = basisset_->function_to_center(u);
    }

    // Replicate prep_sparsity(false, false) LMO->RI-atom and LMO->PAO maps using refined cutoffs,
    // extended over ALL initial non-dipole pairs ij_to_i_j_ (which is a strict superset of surviving pairs).
    SparseMap sup_lmo_to_riatoms(naocc);
    double** S_p = reference_wavefunction_->S()->pointer();
    double** C_lmo_p = C_lmo_->pointer();

#pragma omp parallel for schedule(static)
    for (int i = 0; i < naocc; ++i) {
        std::vector<double> mkn_pop(natom, 0.0);
        std::vector<double> c_col(nbf);
        std::vector<double> p_diag(nbf);
        for (int u = 0; u < nbf; ++u) {
            const double cu = C_lmo_p[u][i];
            c_col[u] = cu;
            p_diag[u] = cu * cu * S_p[u][u];
        }
        for (int u = 0; u < nbf; ++u) {
            const double cu = c_col[u];
            const double p_uu = p_diag[u];
            if (p_uu == 0.0) continue;
            const double* S_u = S_p[u];
            double sum_u = 0.0;
            for (int v = 0; v < nbf; ++v) {
                const double denom = p_uu + p_diag[v];
                if (denom > 0.0) {
                    sum_u += (c_col[v] * S_u[v]) / denom;
                }
            }
            mkn_pop[bf_to_atom[u]] += (2.0 * cu * p_uu) * sum_u;
        }
        for (int a = 0; a < natom; ++a) {
            if (std::fabs(mkn_pop[a]) > t_cut_mkn_ref) {
                sup_lmo_to_riatoms[i].push_back(a);
            }
        }
    }

    SparseMap sup_lmo_to_paos(naocc);
    for (int i = 0; i < naocc; ++i) {
        std::vector<int> lmo_to_paos_temp;
        for (int u = 0; u < nbf; ++u) {
            if (std::fabs(DOI_iu_->get(i, u)) > t_cut_do_ref) {
                lmo_to_paos_temp.push_back(u);
            }
        }
        sup_lmo_to_paos[i] = contract_lists(lmo_to_paos_temp, atom_to_bf_);
    }

    SparseMap sup_lmo_to_riatoms_ext = extend_maps(sup_lmo_to_riatoms, ij_to_i_j_);
    SparseMap sup_riatom_to_lmos = invert_map(sup_lmo_to_riatoms_ext, natom);
    SparseMap sup_riatom_to_paos = chain_maps(sup_riatom_to_lmos, sup_lmo_to_paos);

    // Explicitly union with current crude extended domains so both Crude and Refined are guaranteed subsets.
    auto sup = std::make_unique<HostQiaSuperset>();
    sup->riatom_to_lmos.resize(natom);
    sup->riatom_to_paos.resize(natom);
    sup->riatom_to_lmos_dense.resize(natom);
    sup->riatom_to_paos_dense.resize(natom);

    for (int a_ri = 0; a_ri < natom; ++a_ri) {
        sup->riatom_to_lmos[a_ri] = merge_lists(sup_riatom_to_lmos[a_ri], riatom_to_lmos_ext_[a_ri]);
        sup->riatom_to_paos[a_ri] = merge_lists(sup_riatom_to_paos[a_ri], riatom_to_paos_ext_[a_ri]);
        sup->riatom_to_lmos_dense[a_ri].assign(naocc, -1);
        sup->riatom_to_paos_dense[a_ri].assign(nbf, -1);
        for (int idx = 0; idx < static_cast<int>(sup->riatom_to_lmos[a_ri].size()); ++idx) {
            sup->riatom_to_lmos_dense[a_ri][sup->riatom_to_lmos[a_ri][idx]] = idx;
        }
        for (int idx = 0; idx < static_cast<int>(sup->riatom_to_paos[a_ri].size()); ++idx) {
            sup->riatom_to_paos_dense[a_ri][sup->riatom_to_paos[a_ri][idx]] = idx;
        }
    }

    size_t sup_doubles = 0;
    for (size_t q = 0; q < naux; ++q) {
        const int centerQ = ribasis_->function_to_center(static_cast<int>(q));
        sup_doubles += sup->riatom_to_lmos[centerQ].size() * sup->riatom_to_paos[centerQ].size();
    }
    const size_t sup_bytes = sup_doubles * sizeof(double);
    if (memory_ > 0 && sup_bytes > memory_ / 3) {
        return;  // Keep host RAM safe on tight-memory allocations; fall back to 2-pass compute_qia_cuest().
    }

    qia_host_superset_ = std::move(sup);
}

bool DLPNO::slice_qia_from_host_superset(bool consume) {
    if (!qia_host_superset_ || !qia_host_superset_->populated) return false;

    using clock = std::chrono::steady_clock;
    auto t0 = clock::now();

    const int natom = molecule_->natom();
    const size_t naux = static_cast<size_t>(ribasis_->nbf());
    if (qia_host_superset_->qia.size() != naux) return false;

    std::vector<std::vector<int>> lmo_map(natom);
    std::vector<std::vector<int>> pao_map(natom);
    for (int a_ri = 0; a_ri < natom; ++a_ri) {
        const auto& dst_lmos = riatom_to_lmos_ext_[a_ri];
        const auto& dst_paos = riatom_to_paos_ext_[a_ri];
        const auto& sup_lmo_d = qia_host_superset_->riatom_to_lmos_dense[a_ri];
        const auto& sup_pao_d = qia_host_superset_->riatom_to_paos_dense[a_ri];
        lmo_map[a_ri].resize(dst_lmos.size());
        pao_map[a_ri].resize(dst_paos.size());
        for (size_t ii = 0; ii < dst_lmos.size(); ++ii) {
            const int s = sup_lmo_d[dst_lmos[ii]];
            if (s < 0) return false;
            lmo_map[a_ri][ii] = s;
        }
        for (size_t uu = 0; uu < dst_paos.size(); ++uu) {
            const int s = sup_pao_d[dst_paos[uu]];
            if (s < 0) return false;
            pao_map[a_ri][uu] = s;
        }
    }

    std::vector<int> q_to_center(naux);
    for (size_t q = 0; q < naux; ++q) {
        q_to_center[q] = ribasis_->function_to_center(static_cast<int>(q));
    }

    qia_.clear();
    qia_.resize(naux);
    size_t total_doubles = 0;
#pragma omp parallel for schedule(static) reduction(+ : total_doubles)
    for (size_t q = 0; q < naux; ++q) {
        const int centerQ = q_to_center[q];
        const auto& lm = lmo_map[centerQ];
        const auto& pm = pao_map[centerQ];
        const size_t nl = lm.size();
        const size_t np = pm.size();
        qia_[q] = std::make_shared<Matrix>("(iu|Q)", nl, np);
        total_doubles += nl * np;
        if (nl == 0 || np == 0) continue;
        double** dst = qia_[q]->pointer();
        double** src = qia_host_superset_->qia[q]->pointer();
        for (size_t ii = 0; ii < nl; ++ii) {
            double* dst_row = dst[ii];
            const double* src_row = src[lm[ii]];
            for (size_t uu = 0; uu < np; ++uu) {
                dst_row[uu] = src_row[pm[uu]];
            }
        }
    }
    qia_memory_ = total_doubles;

    const double elapsed = std::chrono::duration<double>(clock::now() - t0).count();
    if (consume) {
        clear_qia_host_superset();
        outfile->Printf(
            "\n  ==> Reusing Host-Sparse 3-Index Integrals (Q|iu) from Crude Prescreening "
            "(%.3f GiB sliced in %.3fs) <==\n\n",
            static_cast<double>(total_doubles * sizeof(double)) / (1024.0 * 1024.0 * 1024.0), elapsed);
    }
    return true;
}

void DLPNO::compute_qia_cuest() {
    using clock = std::chrono::steady_clock;
    auto ms_since = [](clock::time_point t0) {
        return std::chrono::duration<double>(clock::now() - t0).count();
    };

    timer_on("(mn|K) -> (ia|K)");

    const size_t nbf = static_cast<size_t>(basisset_->nbf());
    const size_t naux = static_cast<size_t>(ribasis_->nbf());
    const size_t naocc = static_cast<size_t>(C_lmo_->ncol());

    if (!ribasis_->has_puream()) {
        throw PSIEXCEPTION(
            "DLPNO cuEST DF Ints requires a spherical-harmonic auxiliary basis (DF_BASIS_MP2 / DF_BASIS_CC); '" +
            ribasis_->name() + "' is Cartesian.");
    }

    gpu_qia_.reset();
    qia_.clear();
    if (nbf == 0 || naux == 0 || naocc == 0) {
        clear_qia_host_superset();
        qia_.resize(naux);
        timer_off("(mn|K) -> (ia|K)");
        return;
    }

    cuest_common::ensure_cuest_initialized();
    const bool mixed_precision = options_.get_bool("CUEST_MIXED_PRECISION");
    cuest_common::configure_math_mode(mixed_precision);
    DlpnoCublasMathGuard cublas_fp64_guard;
    CHECK_CUBLAS(cublasSetStream(cublas_handle, stream_handle));
    CHECK_CUSOLVER(cusolverDnSetStream(cusolver_handle, stream_handle));

    const int cap_mb = options_.get_int("DLPNO_GPU_MEMORY_MB");
    if (cap_mb < 0) {
        throw PSIEXCEPTION("DLPNO_GPU_MEMORY_MB must be >= 0.");
    }

    size_t free_bytes = 0, total_bytes = 0;
    if (!cuest_common::device_memory(&free_bytes, &total_bytes)) {
        throw PSIEXCEPTION("DLPNO cuEST DF Ints: failed to query GPU memory via cudaMemGetInfo.");
    }
    const size_t headroom = std::min<size_t>(512ULL << 20, total_bytes / 10);
    size_t avail_free = (free_bytes > headroom) ? (free_bytes - headroom) : (free_bytes / 2);
    const size_t cap_bytes = (cap_mb > 0) ? (static_cast<size_t>(cap_mb) << 20) : 0;
    size_t budget = (cap_bytes > 0) ? std::min(cap_bytes, avail_free) : avail_free;

    const int q_chunk_atoms_opt = options_.get_int("DLPNO_CUEST_DF_Q_CHUNK_ATOMS");
    if (q_chunk_atoms_opt < -1) {
        throw PSIEXCEPTION("DLPNO_CUEST_DF_Q_CHUNK_ATOMS must be >= -1.");
    }

    outfile->Printf("\n  ==> Transforming 3-Index Integrals to LMO/PAO basis (cuEST GPU) <==\n\n");
    cuest_common::print_memory_header();

    if (!full_metric_) {
        compute_metric();
    }

    // 1. Build (or reuse cached) global cuESTMOInts plan and J^{+1/2} on (primary, DF_BASIS_MP2) within budget.
    const double pq_tol = std::min(options_.get_double("INTS_TOLERANCE"), options_.get_double("DLPNO_AO_INTS_TOL"));
    const double df_cond = options_.get_double("DF_FITTING_CONDITION");
    const size_t jhalf_bytes = naux * naux * sizeof(double);

    // Explicit forced RI-atom Q-chunked stored mode bypasses the full-basis plan altogether.
    if (q_chunk_atoms_opt > 0) {
        cuest_df_cache_.reset();
        if (cuest_common::device_memory(&free_bytes, &total_bytes)) {
            avail_free = (free_bytes > headroom) ? (free_bytes - headroom) : (free_bytes / 2);
            budget = (cap_bytes > 0) ? std::min(cap_bytes, avail_free) : avail_free;
        }
        compute_qia_cuest_qchunked(budget, free_bytes, pq_tol, df_cond, mixed_precision,
                                   static_cast<size_t>(q_chunk_atoms_opt));
        timer_off("(mn|K) -> (ia|K)");
        return;
    }

    auto fallback_to_qchunked = [&](const char* reason) {
        outfile->Printf("    DLPNO cuEST DF Ints: %s; switching to RI-atom Q-chunked stored mode.\n", reason);
        cuest_df_cache_.reset();
        size_t fb_free = free_bytes, fb_total = total_bytes;
        if (cuest_common::device_memory(&fb_free, &fb_total)) {
            const size_t fb_headroom = std::min<size_t>(512ULL << 20, fb_total / 10);
            const size_t fb_avail = (fb_free > fb_headroom) ? (fb_free - fb_headroom) : (fb_free / 2);
            const size_t fb_budget = (cap_bytes > 0) ? std::min(cap_bytes, fb_avail) : fb_avail;
            compute_qia_cuest_qchunked(fb_budget, fb_free, pq_tol, df_cond, mixed_precision, /*max_chunk_atoms=*/0);
        } else {
            compute_qia_cuest_qchunked(budget, free_bytes, pq_tol, df_cond, mixed_precision, /*max_chunk_atoms=*/0);
        }
        timer_off("(mn|K) -> (ia|K)");
    };

    std::unique_ptr<cuESTMOInts> local_mo_ints;
    DlpnoCuestDeviceBuf<double> local_d_Jhalf;
    cuESTMOInts* mo_ints_ptr = nullptr;
    double* jhalf_ptr = nullptr;
    double t_plan_s = 0.0;
    double t_metric_s = 0.0;
    int n_dropped_eigs = 0;
    bool reused_df_cache = false;

    if (cuest_df_cache_ && cuest_df_cache_->mo_ints && cuest_df_cache_->d_Jhalf &&
        cuest_df_cache_->primary == basisset_.get() && cuest_df_cache_->auxiliary == ribasis_.get() &&
        cuest_df_cache_->naux == naux && cuest_df_cache_->pq_tol == pq_tol &&
        cuest_df_cache_->condition == df_cond) {
        const size_t held = cuest_df_cache_->mo_ints->persistent_device_bytes() + jhalf_bytes;
        const size_t adj_budget = (cap_bytes > 0) ? std::min(cap_bytes, avail_free + held) : (avail_free + held);
        if (held <= adj_budget) {
            reused_df_cache = true;
            budget = adj_budget;
            mo_ints_ptr = cuest_df_cache_->mo_ints.get();
            jhalf_ptr = cuest_df_cache_->d_Jhalf;
            n_dropped_eigs = cuest_df_cache_->n_dropped_eigs;
        }
    }
    if (!reused_df_cache) {
        if (cuest_df_cache_) {
            cuest_df_cache_.reset();
            if (cuest_common::device_memory(&free_bytes, &total_bytes)) {
                avail_free = (free_bytes > headroom) ? (free_bytes - headroom) : (free_bytes / 2);
                budget = (cap_bytes > 0) ? std::min(cap_bytes, avail_free) : avail_free;
            }
        }
        timer_on("cuEST DF Ints: Plan");
        auto t_plan0 = clock::now();
        local_mo_ints = std::make_unique<cuESTMOInts>(basisset_, ribasis_, options_, budget, pq_tol);
        t_plan_s = ms_since(t_plan0);
        timer_off("cuEST DF Ints: Plan");
        mo_ints_ptr = local_mo_ints.get();

        const size_t plan_persistent_chk = mo_ints_ptr->persistent_device_bytes();
        if (plan_persistent_chk + jhalf_bytes > budget) {
            if (q_chunk_atoms_opt == 0) {
                local_mo_ints.reset();
                fallback_to_qchunked("full plan + J^1/2 exceeds GPU budget");
                return;
            }
            std::ostringstream msg;
            msg << "DLPNO cuEST DF Ints (Metric J^1/2): required " << (plan_persistent_chk + jhalf_bytes)
                << " B exceeds GPU budget " << budget << " B (plan_persistent=" << plan_persistent_chk
                << " B, J^1/2=" << jhalf_bytes << " B, free=" << free_bytes << " B).";
            throw PSIEXCEPTION(msg.str());
        }
    }
    cuESTMOInts& mo_ints = *mo_ints_ptr;
    const size_t plan_persistent = mo_ints.persistent_device_bytes();
    const size_t eff_budget = budget;

    // 2. Check fixed footprint and plan LMO tiles BEFORE running cuSOLVER on full J^{1/2}
    //    so a fallback to Q-chunked stored mode (e.g. >5K bf DFMO scratch or direct high-AM RI) wastes no work.
    const size_t cleft_bytes = naocc * nbf * sizeof(double);
    const size_t cright_bytes = nbf * nbf * sizeof(double);
    const size_t fixed_bytes = plan_persistent + jhalf_bytes + cleft_bytes + cright_bytes;
    const size_t per_lmo_bytes = naux * nbf * sizeof(double);  // single-buffer (d_B or d_R_slab) per LMO

    if (fixed_bytes + 2 * per_lmo_bytes > eff_budget) {
        if (q_chunk_atoms_opt == 0) {
            local_mo_ints.reset();
            fallback_to_qchunked("minimum 1-LMO footprint exceeds GPU budget");
            return;
        }
        std::ostringstream msg;
        msg << "DLPNO cuEST DF Ints: minimum single-LMO footprint (" << (fixed_bytes + 2 * per_lmo_bytes)
            << " B = plan " << plan_persistent << " B + J^1/2 " << jhalf_bytes << " B + coeffs "
            << (cleft_bytes + cright_bytes) << " B + 1-LMO B+R " << (2 * per_lmo_bytes)
            << " B) exceeds GPU budget " << eff_budget << " B (free=" << free_bytes << " B).";
        throw PSIEXCEPTION(msg.str());
    }

    // 3. Size LMO tile count under GPU budget using binary search + bounded d_R_slab + 256 MiB double-buffered D2H
    //    (removing the old 1 GiB host-staging ceiling on tile_lmo and halving per-LMO VRAM cost via slabbed unfit).
    const size_t full_rem_budget = eff_budget - fixed_bytes;
    const bool want_gpu_qia = options_.get_bool("DLPNO_CUEST_PNO_TRANSFORM");
    const size_t gpu_qia_bytes = naocc * naux * nbf * sizeof(double);
    const size_t max_tile_by_int =
        std::max<size_t>(1, static_cast<size_t>(INT_MAX) / std::max<size_t>(1, nbf));

    auto plan_tiles = [&](size_t avail_rem,
                          size_t& out_tile, size_t& out_slab, size_t& out_var,
                          size_t& out_temp, size_t& out_min_temp) -> bool {
        out_tile = 0;
        out_slab = 0;
        out_var = 0;
        out_temp = 0;
        out_min_temp = std::numeric_limits<size_t>::max();
        if (avail_rem < 2 * per_lmo_bytes) return false;

        const size_t max_tile_by_dev = std::max<size_t>(1, (avail_rem / per_lmo_bytes) - 1);
        const size_t init_tile = std::min({naocc, max_tile_by_int, max_tile_by_dev});

        std::vector<size_t> var_candidates;
        const size_t raw_candidates[] = {
            std::min<size_t>(2000000000ULL, avail_rem / 2),
            std::min<size_t>(2000000000ULL, avail_rem / 3),
            256ULL << 20,
            64ULL << 20,
            16ULL << 20,
            4ULL << 20,
            1ULL << 20,
        };
        for (size_t v : raw_candidates) {
            if (v > 0 && v <= avail_rem &&
                std::find(var_candidates.begin(), var_candidates.end(), v) == var_candidates.end()) {
                var_candidates.push_back(v);
            }
        }
        if (var_candidates.empty() && avail_rem > 0) {
            var_candidates.push_back(avail_rem);
        }

        for (size_t var_try : var_candidates) {
            auto fits = [&](size_t cand, size_t& req_temp_out, size_t& slab_out) -> bool {
                if ((cand + 1) * per_lmo_bytes > avail_rem) return false;
                cuestWorkspaceDescriptor_t desc{};
                bool ok = mo_ints.try_query_3c_ints_workspace({cand}, {nbf}, var_try, &desc);
                size_t req_temp = desc.deviceBufferSizeInBytes;
                if (ok && naocc % cand != 0) {
                    cuestWorkspaceDescriptor_t last_desc{};
                    ok = mo_ints.try_query_3c_ints_workspace({naocc % cand}, {nbf}, var_try, &last_desc);
                    if (ok) {
                        req_temp = std::max(req_temp, last_desc.deviceBufferSizeInBytes);
                    }
                }
                if (!ok) return false;
                out_min_temp = std::min(out_min_temp, req_temp);
                if (req_temp >= avail_rem) return false;
                const size_t post_ws = avail_rem - req_temp;
                const size_t slab_budget = std::min<size_t>(1ULL << 30, post_ws / 6);
                const size_t s_i = std::min({cand, max_tile_by_int, std::max<size_t>(1, slab_budget / per_lmo_bytes)});
                const size_t tile_dev_bytes = (cand + s_i) * per_lmo_bytes;
                if (tile_dev_bytes <= post_ws) {
                    req_temp_out = req_temp;
                    slab_out = s_i;
                    return true;
                }
                return false;
            };

            size_t best_tile = 0, best_temp = 0, best_slab = 0;
            size_t rt = 0, sl = 0;
            if (fits(init_tile, rt, sl)) {
                best_tile = init_tile;
                best_temp = rt;
                best_slab = sl;
            } else if (init_tile > 1) {
                size_t lo = 1, hi = init_tile - 1;
                while (lo <= hi) {
                    const size_t mid = lo + (hi - lo) / 2;
                    if (fits(mid, rt, sl)) {
                        best_tile = mid;
                        best_temp = rt;
                        best_slab = sl;
                        lo = mid + 1;
                    } else {
                        if (mid == 1) break;
                        hi = mid - 1;
                    }
                }
                if (best_tile == 0 && fits(1, rt, sl)) {
                    best_tile = 1;
                    best_temp = rt;
                    best_slab = sl;
                }
            }
            if (best_tile > 0) {
                out_tile = best_tile;
                out_slab = best_slab;
                out_var = var_try;
                out_temp = best_temp;
                return true;
            }
        }
        return false;
    };

    size_t tile_lmo = 0;
    size_t slab_lmo = 0;
    size_t chosen_var_bytes = 0;
    size_t queried_temp_bytes = 0;
    size_t min_queried_temp = std::numeric_limits<size_t>::max();
    bool use_gpu_qia = false;
    size_t rem_budget = full_rem_budget;

    if (want_gpu_qia && gpu_qia_bytes <= budget / 2 && full_rem_budget > gpu_qia_bytes) {
        size_t qia_rem = full_rem_budget - gpu_qia_bytes;
        if (plan_tiles(qia_rem, tile_lmo, slab_lmo, chosen_var_bytes, queried_temp_bytes, min_queried_temp)) {
            use_gpu_qia = true;
            rem_budget = qia_rem;
        }
    }
    if (!use_gpu_qia) {
        plan_tiles(full_rem_budget, tile_lmo, slab_lmo, chosen_var_bytes, queried_temp_bytes, min_queried_temp);
        rem_budget = full_rem_budget;
    }

    if (tile_lmo == 0) {
        if (q_chunk_atoms_opt == 0) {
            local_mo_ints.reset();
            const char* reason = (min_queried_temp == std::numeric_limits<size_t>::max())
                                     ? "DFMO workspace query rejected full plan (e.g. high-AM RI in direct mode)"
                                     : "1-LMO DFMO tile exceeded GPU budget";
            fallback_to_qchunked(reason);
            return;
        }
        std::ostringstream msg;
        msg << "DLPNO cuEST DF Ints: even a 1-LMO tile does not fit inside GPU budget " << budget
            << " B (fixed=" << fixed_bytes << " B, 1-LMO B+R=" << (2 * per_lmo_bytes) << " B";
        if (min_queried_temp != std::numeric_limits<size_t>::max()) {
            msg << ", min DFMO scratch=" << min_queried_temp << " B";
        }
        msg << ", free=" << free_bytes
            << " B; consider CUEST_INTS_DIRECT=true or a larger DLPNO_GPU_MEMORY_MB).";
        throw PSIEXCEPTION(msg.str());
    }

    // 4. Form J^{+1/2} on GPU (if not cached) and upload transposed coefficient matrices [naocc, nbf] and [nbf, nbf].
    if (!reused_df_cache) {
        if (q_chunk_atoms_opt == 0 && query_syevd_metric_peak(naux, plan_persistent) > eff_budget) {
            local_mo_ints.reset();
            fallback_to_qchunked("full J^1/2 eigensolve exceeds GPU budget");
            return;
        }
        timer_on("cuEST DF Ints: Metric J^1/2");
        auto t_metric0 = clock::now();
        build_jhalf_on_gpu(full_metric_, naux, df_cond,
                           plan_persistent, eff_budget, free_bytes, local_d_Jhalf, n_dropped_eigs);
        t_metric_s = ms_since(t_metric0);
        timer_off("cuEST DF Ints: Metric J^1/2");
        jhalf_ptr = local_d_Jhalf.get();
    }

    SharedMatrix C_lmoT = C_lmo_->transpose();
    SharedMatrix C_paoT = C_pao_->transpose();
    DlpnoCuestDeviceBuf<double> d_Cleft(naocc * nbf, "DLPNO C_lmo^T");
    DlpnoCuestDeviceBuf<double> d_Cright(nbf * nbf, "DLPNO C_pao^T");
    CHECK_CUDA(cudaMemcpyAsync(d_Cleft.get(), C_lmoT->pointer()[0], cleft_bytes,
                               cudaMemcpyHostToDevice, stream_handle));
    CHECK_CUDA(cudaMemcpyAsync(d_Cright.get(), C_paoT->pointer()[0], cright_bytes,
                               cudaMemcpyHostToDevice, stream_handle));

    const size_t b_tile_elems = naux * tile_lmo * nbf;
    const size_t r_slab_elems = naux * slab_lmo * nbf;
    if (use_gpu_qia) {
        clear_qia_host_superset();
        cuest_common::print_memory_row("GPU-resident (Q|iu)", gpu_qia_bytes, 0);
        gpu_qia_ = std::make_unique<DlpnoGpuQia>(naocc, naux, nbf);
    }
    cuest_common::print_memory_row("DFMO tile (B+R_slab)", (b_tile_elems + r_slab_elems) * sizeof(double),
                                   queried_temp_bytes);

    DlpnoCuestDeviceBuf<double> d_B(b_tile_elems, "DLPNO fitted tile d_B");
    DlpnoCuestDeviceBuf<double> d_R_slab(r_slab_elems, "DLPNO unfitted slab d_R");
    constexpr size_t QIA_STAGE_ELEMS = 32ULL << 20;  // 256 MiB per pinned staging slot (512 MiB double-buffered)
    DlpnoCuestPinnedBuf<double> h_R[2];
    DlpnoCuestEvent ev_d2h[2], ev_t0, ev_t1, ev_u0, ev_u1;

    // Pre-allocate sparse host containers only when not using direct GPU handoff.
    // When qia_host_superset_ is armed (Crude Prescreening in DLPNOCCSD), populate the superset once
    // and slice both Crude and Refined qia_ from host RAM to avoid running compute_qia_cuest() twice.
    const bool use_host_superset = (!use_gpu_qia && qia_host_superset_ != nullptr);
    std::vector<int> q_to_center;
    std::vector<SharedMatrix>* target_qia = nullptr;
    const SparseMap* target_lmos_ext = nullptr;
    const SparseMap* target_lmos_dense = nullptr;
    const SparseMap* target_paos_ext = nullptr;
    if (!use_gpu_qia) {
        q_to_center.resize(naux);
        for (size_t q = 0; q < naux; ++q) {
            q_to_center[q] = ribasis_->function_to_center(static_cast<int>(q));
        }
        if (use_host_superset) {
            target_qia = &qia_host_superset_->qia;
            target_lmos_ext = &qia_host_superset_->riatom_to_lmos;
            target_lmos_dense = &qia_host_superset_->riatom_to_lmos_dense;
            target_paos_ext = &qia_host_superset_->riatom_to_paos;
        } else {
            target_qia = &qia_;
            target_lmos_ext = &riatom_to_lmos_ext_;
            target_lmos_dense = &riatom_to_lmos_ext_dense_;
            target_paos_ext = &riatom_to_paos_ext_;
        }
        target_qia->clear();
        target_qia->resize(naux);
        size_t alloc_doubles = 0;
#pragma omp parallel for schedule(static) reduction(+ : alloc_doubles)
        for (size_t q = 0; q < naux; ++q) {
            const int centerQ = q_to_center[q];
            const size_t nl = (*target_lmos_ext)[centerQ].size();
            const size_t np = (*target_paos_ext)[centerQ].size();
            (*target_qia)[q] = std::make_shared<Matrix>("(iu|Q)", nl, np);
            alloc_doubles += nl * np;
        }
        if (!use_host_superset) {
            qia_memory_ = alloc_doubles;
        }
    }

    // 5. Execute LMO tiles: cuEST DFMO -> slabbed J^{+1/2} unfit GEMM -> GPU scatter (or double-buffered D2H + scatter).
    double t_transform_s = 0.0;
    double t_unfit_s = 0.0;
    double t_scatter_s = 0.0;
    size_t n_tiles = 0;
    const double one = 1.0, zero = 0.0;
    const size_t max_temp_cap = rem_budget - (tile_lmo + slab_lmo) * per_lmo_bytes;

    for (size_t i_start = 0; i_start < naocc; i_start += tile_lmo) {
        const size_t n_i = std::min(tile_lmo, naocc - i_start);
        const size_t M_full = n_i * nbf;
        ++n_tiles;

        auto t_tile0 = clock::now();
        double tile_unfit_s = 0.0;
        timer_on("cuEST DF Ints: DFMO Transform");
        ev_t0.record(stream_handle);
        mo_ints.compute_3c_ints({n_i}, {nbf}, d_Cleft.get() + i_start * nbf, d_Cright.get(),
                                d_B.get(), chosen_var_bytes, max_temp_cap);
        ev_t1.record(stream_handle);
        timer_off("cuEST DF Ints: DFMO Transform");

        for (size_t i_off = 0; i_off < n_i; i_off += slab_lmo) {
            const size_t cur_i = std::min(slab_lmo, n_i - i_off);
            const size_t M_sub = cur_i * nbf;

            timer_on("cuEST DF Ints: Metric Unfit");
            ev_u0.record(stream_handle);
            // Row-major R_slab[naux, cur_i, nbf] = Jhalf[naux, naux] * B_slab[naux, cur_i, nbf]
            // <=> Column-major R_sub[M_sub, naux] = B_sub[M_sub, naux] (lda=M_full) * Jhalf[naux, naux].
            CHECK_CUBLAS(cublasDgemm(
                cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N,
                static_cast<int>(M_sub), static_cast<int>(naux), static_cast<int>(naux),
                &one, d_B.get() + i_off * nbf, static_cast<int>(M_full), jhalf_ptr, static_cast<int>(naux),
                &zero, d_R_slab.get(), static_cast<int>(M_sub)));
            ev_u1.record(stream_handle);
            timer_off("cuEST DF Ints: Metric Unfit");

            timer_on("cuEST DF Ints: D2H + Scatter");
            if (use_gpu_qia) {
                gpu_qia_->scatter_tile_from_device(d_R_slab.get(), i_start + i_off, cur_i);
                CHECK_CUDA(cudaStreamSynchronize(stream_handle));
            } else {
                const size_t q_chunk = std::max<size_t>(1, QIA_STAGE_ELEMS / std::max<size_t>(1, M_sub));
                const size_t n_slices = (naux + q_chunk - 1) / q_chunk;
                const size_t max_slice_el = std::min(naux, q_chunk) * M_sub;
                h_R[0].ensure(max_slice_el, "DLPNO qia pinned h_R0");
                if (n_slices > 1) h_R[1].ensure(max_slice_el, "DLPNO qia pinned h_R1");

                auto launch_slice = [&](size_t si, int slot) {
                    const size_t q_beg = si * q_chunk;
                    const size_t q_cnt = std::min(q_chunk, naux - q_beg);
                    CHECK_CUDA(cudaMemcpyAsync(
                        h_R[slot].get(), d_R_slab.get() + q_beg * M_sub,
                        q_cnt * M_sub * sizeof(double), cudaMemcpyDeviceToHost, stream_handle));
                    ev_d2h[slot].record(stream_handle);
                };

                launch_slice(0, 0);
                for (size_t si = 0; si < n_slices; ++si) {
                    const int cur_s = static_cast<int>(si & 1);
                    const int nxt_s = cur_s ^ 1;
                    if (si + 1 < n_slices) {
                        launch_slice(si + 1, nxt_s);
                    }
                    CHECK_CUDA(cudaEventSynchronize(ev_d2h[cur_s].get()));

                    const size_t q_beg = si * q_chunk;
                    const size_t q_end = std::min(naux, q_beg + q_chunk);
                    const double* h_R_ptr = h_R[cur_s].get();
#pragma omp parallel for schedule(static)
                    for (size_t q = q_beg; q < q_end; ++q) {
                        const int centerQ = q_to_center[q];
                        const auto& lmo_dense = (*target_lmos_dense)[centerQ];
                        const auto& pao_list = (*target_paos_ext)[centerQ];
                        const size_t npao_q = pao_list.size();
                        if (npao_q == 0 || (*target_lmos_ext)[centerQ].empty()) continue;

                        double** qia_q = (*target_qia)[q]->pointer();
                        const double* q_base = h_R_ptr + (q - q_beg) * M_sub;
                        for (size_t ii = 0; ii < cur_i; ++ii) {
                            const int i_local = lmo_dense[i_start + i_off + ii];
                            if (i_local == -1) continue;
                            double* dst = qia_q[i_local];
                            const double* src = q_base + ii * nbf;
                            for (size_t u_local = 0; u_local < npao_q; ++u_local) {
                                dst[u_local] = src[pao_list[u_local]];
                            }
                        }
                    }
                }
            }
            tile_unfit_s += DlpnoCuestEvent::elapsed_sec(ev_u0, ev_u1);
            timer_off("cuEST DF Ints: D2H + Scatter");
        }
        const double tile_tr_s = DlpnoCuestEvent::elapsed_sec(ev_t0, ev_t1);
        t_transform_s += tile_tr_s;
        t_unfit_s += tile_unfit_s;
        t_scatter_s += std::max(0.0, ms_since(t_tile0) - tile_tr_s - tile_unfit_s);
    }

    if (use_host_superset) {
        qia_host_superset_->populated = true;
        auto t_sl0 = clock::now();
        if (!slice_qia_from_host_superset(/*consume=*/false)) {
            throw PSIEXCEPTION("DLPNO cuEST DF Ints: internal error slicing Crude qia_ from host superset.");
        }
        t_scatter_s += ms_since(t_sl0);
    }

    // Cache cuESTMOInts plan + J^{+1/2} for CCSD / CCSD(T) reuse in compute_qij_qab_cuest() when budget-safe.
    if (!reused_df_cache && algorithm_ != DLPNOMethod::MP2 &&
        (plan_persistent + jhalf_bytes) <= (eff_budget / 8)) {
        auto cache = std::make_unique<CuestDfPlanCache>();
        cache->mo_ints = std::move(local_mo_ints);
        cache->d_Jhalf = local_d_Jhalf.release();
        cache->naux = naux;
        cache->pq_tol = pq_tol;
        cache->condition = df_cond;
        cache->n_dropped_eigs = n_dropped_eigs;
        cache->primary = basisset_.get();
        cache->auxiliary = ribasis_.get();
        cuest_df_cache_ = std::move(cache);
    }

    outfile->Printf(
        "\n    cuEST DF Ints summary: plan=%.3fs%s, J^1/2=%.3fs%s, transform=%.3fs, unfit=%.3fs, d2h+scatter=%.3fs\n"
        "      tiles=%zu (tile_lmo=%zu/%zu, slab=%zu), direct=%s, mode=%s, qia=%s, dropped_metric_eigs=%d, budget=%.2f GiB\n\n",
        t_plan_s, reused_df_cache ? " (cached)" : "",
        t_metric_s, reused_df_cache ? " (cached)" : "",
        t_transform_s, t_unfit_s, t_scatter_s,
        n_tiles, tile_lmo, naocc, slab_lmo,
        mo_ints.integral_direct() ? "true" : "false",
        mixed_precision ? "mixed" : "FP64",
        use_gpu_qia ? "GPU-resident" : (use_host_superset ? "host-sparse(superset)" : "host-sparse"),
        n_dropped_eigs,
        static_cast<double>(eff_budget) / (1024.0 * 1024.0 * 1024.0));

    timer_off("(mn|K) -> (ia|K)");
}

void DLPNO::compute_qia_cuest_qchunked(size_t budget, size_t free_bytes, double pq_tol, double df_cond,
                                       bool mixed_precision, size_t max_chunk_atoms) {
    using clock = std::chrono::steady_clock;
    auto secs_since = [](clock::time_point t0) {
        return std::chrono::duration<double>(clock::now() - t0).count();
    };

    const size_t nbf = static_cast<size_t>(basisset_->nbf());
    const size_t naux = static_cast<size_t>(ribasis_->nbf());
    const size_t naocc = static_cast<size_t>(C_lmo_->ncol());
    const int natom = molecule_->natom();

    cuest_common::configure_math_mode(mixed_precision);

    // 1. Precompute tightest s-shell per RI atom for inactive atoms in each chunk.
    std::vector<int> dummy_s_shell(natom, -1);
    for (int A = 0; A < natom; ++A) {
        const int ns = ribasis_->nshell_on_center(A);
        if (ns <= 0) {
            throw PSIEXCEPTION("DLPNO cuEST DF Ints (Q-chunked): auxiliary basis has an atom with 0 shells.");
        }
        double best_exp = -1.0;
        for (int q = 0; q < ns; ++q) {
            const int sidx = ribasis_->shell_on_center(A, q);
            const GaussianShell& gs = ribasis_->shell(sidx);
            if (gs.am() == 0 && gs.nprimitive() > 0 && gs.exp(0) > best_exp) {
                best_exp = gs.exp(0);
                dummy_s_shell[A] = sidx;
            }
        }
        if (dummy_s_shell[A] < 0) {
            throw PSIEXCEPTION("DLPNO cuEST DF Ints (Q-chunked): auxiliary atom lacks an s-shell (L=0).");
        }
    }

    // 2. Build reusable global AO pair list once and upload C_lmo^T, C_pao^T once.
    cuestAOBasis_t cuest_primary = basisset_->cuest_basis();
    DlpnoCuestPairList pair_list;
    {
        DlpnoCuestParamGuard<cuestAOPairListParameters_t> pair_params(CUEST_AOPAIRLIST_PARAMETERS);
        cuestWorkspaceDescriptor_t pers_desc{}, temp_desc{};
        CHECK_CUEST(cuestAOPairListCreateWorkspaceQuery(
            cuest_handle, cuest_primary, static_cast<uint64_t>(natom),
            molecule_->geometry().pointer()[0], pq_tol, pair_params.get(),
            &pers_desc, &temp_desc, nullptr));
        const size_t pl_peak = pers_desc.deviceBufferSizeInBytes + temp_desc.deviceBufferSizeInBytes;
        if (pl_peak > budget) {
            std::ostringstream msg;
            msg << "DLPNO cuEST DF Ints (Q-chunked): AO pair list (" << pl_peak
                << " B) exceeds GPU budget " << budget << " B (free=" << free_bytes << " B).";
            throw PSIEXCEPTION(msg.str());
        }
        cuest_common::print_memory_row("AO pair list (Q-chunk)", pers_desc.deviceBufferSizeInBytes,
                                       temp_desc.deviceBufferSizeInBytes);
        pair_list.ws = cuest_common::allocateWorkspaceSafe(pers_desc, budget, "DLPNO Q-chunk AO pair list");
        auto pl_tmp = cuest_common::allocateWorkspaceSafe(temp_desc, budget, "DLPNO Q-chunk AO pair list scratch");
        CHECK_CUEST(cuestAOPairListCreate(
            cuest_handle, cuest_primary, static_cast<uint64_t>(natom),
            molecule_->geometry().pointer()[0], pq_tol, pair_params.get(),
            pair_list.ws.get(), pl_tmp.get(), &pair_list.handle));
        pair_list.persistent_bytes = pers_desc.deviceBufferSizeInBytes;
    }

    const size_t cleft_bytes = naocc * nbf * sizeof(double);
    const size_t cright_bytes = nbf * nbf * sizeof(double);
    const size_t base_fixed = pair_list.persistent_bytes + cleft_bytes + cright_bytes;
    if (base_fixed >= budget) {
        std::ostringstream msg;
        msg << "DLPNO cuEST DF Ints (Q-chunked): base buffers (" << base_fixed
            << " B = pair_list + coeffs) exceed GPU budget " << budget << " B (free=" << free_bytes << " B).";
        throw PSIEXCEPTION(msg.str());
    }

    SharedMatrix C_lmoT = C_lmo_->transpose();
    SharedMatrix C_paoT = C_pao_->transpose();
    DlpnoCuestDeviceBuf<double> d_Cleft(naocc * nbf, "DLPNO Q-chunk C_lmo^T");
    DlpnoCuestDeviceBuf<double> d_Cright(nbf * nbf, "DLPNO Q-chunk C_pao^T");
    CHECK_CUDA(cudaMemcpyAsync(d_Cleft.get(), C_lmoT->pointer()[0], cleft_bytes,
                               cudaMemcpyHostToDevice, stream_handle));
    CHECK_CUDA(cudaMemcpyAsync(d_Cright.get(), C_paoT->pointer()[0], cright_bytes,
                               cudaMemcpyHostToDevice, stream_handle));
    CHECK_CUDA(cudaStreamSynchronize(stream_handle));

    const size_t chunk_budget = budget - base_fixed;
    const size_t max_tile_by_int =
        std::max<size_t>(1, static_cast<size_t>(INT_MAX) / std::max<size_t>(1, nbf));

    // 3. Pre-allocate host-sparse qia_ (or armed host superset for DLPNOCCSD).
    const bool use_host_superset = (qia_host_superset_ != nullptr);
    std::vector<int> q_to_center(naux);
    for (size_t q = 0; q < naux; ++q) {
        q_to_center[q] = ribasis_->function_to_center(static_cast<int>(q));
    }
    std::vector<SharedMatrix>* target_qia = use_host_superset ? &qia_host_superset_->qia : &qia_;
    const SparseMap* target_lmos_ext =
        use_host_superset ? &qia_host_superset_->riatom_to_lmos : &riatom_to_lmos_ext_;
    const SparseMap* target_lmos_dense =
        use_host_superset ? &qia_host_superset_->riatom_to_lmos_dense : &riatom_to_lmos_ext_dense_;
    const SparseMap* target_paos_ext =
        use_host_superset ? &qia_host_superset_->riatom_to_paos : &riatom_to_paos_ext_;

    target_qia->clear();
    target_qia->resize(naux);
    size_t alloc_doubles = 0;
#pragma omp parallel for schedule(static) reduction(+ : alloc_doubles)
    for (size_t q = 0; q < naux; ++q) {
        const int centerQ = q_to_center[q];
        const size_t nl = (*target_lmos_ext)[centerQ].size();
        const size_t np = (*target_paos_ext)[centerQ].size();
        (*target_qia)[q] = std::make_shared<Matrix>("(iu|Q)", nl, np);
        alloc_doubles += nl * np;
    }
    if (!use_host_superset) {
        qia_memory_ = alloc_doubles;
    }

    // Stored (direct=false) DFIntPlan parameters: supports L_aux <= 8 (H/I shells) and bounded DFMO scratch.
    DlpnoCuestParamGuard<cuestDFIntPlanParameters_t> dfint_params(CUEST_DFINTPLAN_PARAMETERS);
    const int32_t integral_direct_zero = 0;
    const cuestDFIntPlanParametersFittingAlgorithm_t fitting_algorithm =
        CUEST_DFINTPLAN_PARAMETERS_FITTING_ALGORITHM_MATRIXPOWER;
    const int32_t fitting_relative = 1;
    CHECK_CUEST(cuestParametersConfigure(CUEST_DFINTPLAN_PARAMETERS, dfint_params.get(),
                                         CUEST_DFINTPLAN_PARAMETERS_THREE_INDEX_INTEGRAL_DIRECT,
                                         &integral_direct_zero, sizeof(int32_t)));
    CHECK_CUEST(cuestParametersConfigure(CUEST_DFINTPLAN_PARAMETERS, dfint_params.get(),
                                         CUEST_DFINTPLAN_PARAMETERS_FITTING_ALGORITHM,
                                         &fitting_algorithm, sizeof(fitting_algorithm)));
    CHECK_CUEST(cuestParametersConfigure(CUEST_DFINTPLAN_PARAMETERS, dfint_params.get(),
                                         CUEST_DFINTPLAN_PARAMETERS_FITTING_RELATIVE_CONDITIONING,
                                         &fitting_relative, sizeof(int32_t)));
    CHECK_CUEST(cuestParametersConfigure(CUEST_DFINTPLAN_PARAMETERS, dfint_params.get(),
                                         CUEST_DFINTPLAN_PARAMETERS_FITTING_CUTOFF,
                                         &df_cond, sizeof(double)));

    auto build_aux_subbasis = [&](int atom_beg, int atom_end, DlpnoCuestAuxSubBasis& out) {
        out.reset();
        DlpnoCuestParamGuard<cuestAOShellParameters_t> shell_params(CUEST_AOSHELL_PARAMETERS);
        std::vector<cuestAOShell_t> shells;
        std::vector<uint64_t> shells_per_atom(natom, 0);
        struct ShellCleaner {
            std::vector<cuestAOShell_t>& v;
            ~ShellCleaner() noexcept {
                for (auto& s : v) {
                    if (s) cuestAOShellDestroy(s);
                }
            }
        } cleaner{shells};

        for (int A = 0; A < natom; ++A) {
            if (A == atom_beg) out.active_c_beg = out.global_q.size();
            if (A >= atom_beg && A < atom_end) {
                const int ns = ribasis_->nshell_on_center(A);
                shells_per_atom[A] = static_cast<uint64_t>(ns);
                for (int q = 0; q < ns; ++q) {
                    const GaussianShell& gs = ribasis_->shell(ribasis_->shell_on_center(A, q));
                    cuestAOShell_t cs = nullptr;
                    CHECK_CUEST(cuestAOShellCreate(cuest_handle, gs.is_pure() ? 1 : 0,
                                                   static_cast<uint64_t>(gs.am()),
                                                   static_cast<uint64_t>(gs.nprimitive()),
                                                   gs.exps(), gs.coefs(), shell_params.get(), &cs));
                    shells.push_back(cs);
                    const int q0 = gs.function_index();
                    const int nf = gs.nfunction();
                    for (int f = 0; f < nf; ++f) {
                        out.global_q.push_back(q0 + f);
                    }
                }
            } else {
                shells_per_atom[A] = 1;
                const GaussianShell& gs = ribasis_->shell(dummy_s_shell[A]);
                cuestAOShell_t cs = nullptr;
                CHECK_CUEST(cuestAOShellCreate(cuest_handle, gs.is_pure() ? 1 : 0,
                                               static_cast<uint64_t>(gs.am()),
                                               static_cast<uint64_t>(gs.nprimitive()),
                                               gs.exps(), gs.coefs(), shell_params.get(), &cs));
                shells.push_back(cs);
                out.global_q.push_back(gs.function_index());
            }
            if (A == atom_end - 1) out.active_c_end = out.global_q.size();
        }

        DlpnoCuestParamGuard<cuestAOBasisParameters_t> basis_params(CUEST_AOBASIS_PARAMETERS);
        cuestWorkspaceDescriptor_t pers_desc{}, temp_desc{};
        CHECK_CUEST(cuestAOBasisCreateWorkspaceQuery(
            cuest_handle, static_cast<uint64_t>(natom), shells_per_atom.data(), shells.data(),
            basis_params.get(), &pers_desc, &temp_desc, nullptr));
        if (pers_desc.deviceBufferSizeInBytes + temp_desc.deviceBufferSizeInBytes > chunk_budget) {
            throw PSIEXCEPTION("DLPNO cuEST DF Ints (Q-chunked): auxiliary sub-basis exceeds chunk GPU budget.");
        }
        out.ws = cuest_common::allocateWorkspaceSafe(pers_desc, chunk_budget, "DLPNO Q-chunk aux basis");
        auto tmp_ws = cuest_common::allocateWorkspaceSafe(temp_desc, chunk_budget, "DLPNO Q-chunk aux basis scratch");
        CHECK_CUEST(cuestAOBasisCreate(
            cuest_handle, static_cast<uint64_t>(natom), shells_per_atom.data(), shells.data(),
            basis_params.get(), out.ws.get(), tmp_ws.get(), &out.handle));
        out.persistent_bytes = pers_desc.deviceBufferSizeInBytes;
    };

    // Probe whether a stored DF plan for [atom_beg, atom_beg + cnt) fits inside chunk_budget
    // with sufficient headroom for J_chunk^{+1/2}, d_B, d_R_slab, and DFMO transform scratch.
    auto probe_chunk_plan = [&](int atom_beg, int cnt) -> bool {
        DlpnoCuestAuxSubBasis sub;
        try {
            build_aux_subbasis(atom_beg, atom_beg + cnt, sub);
        } catch (const PsiException&) {
            return false;
        }
        cuestWorkspaceDescriptor_t pdesc{}, tdesc{};
        cuestStatus_t st = cuestDFIntPlanCreateWorkspaceQuery(
            cuest_handle, cuest_primary, sub.handle, pair_list.handle, dfint_params.get(),
            &pdesc, &tdesc, nullptr);
        if (st == CUEST_STATUS_INVALID_SIZE || st == CUEST_STATUS_EXCEPTION) {
            return false;
        }
        CHECK_CUEST(st);

        const size_t b_pers = sub.persistent_bytes;
        const size_t p_pers = pdesc.deviceBufferSizeInBytes;
        const size_t p_temp = tdesc.deviceBufferSizeInBytes;
        if (b_pers + p_pers + p_temp > chunk_budget) return false;

        const size_t naux_c = sub.naux_chunk();
        const size_t n_act = sub.n_active();
        const size_t jhalf_c_bytes = naux_c * naux_c * sizeof(double);
        const size_t min_lmo_bytes = (naux_c + n_act) * nbf * sizeof(double);
        if (b_pers + p_pers + jhalf_c_bytes + min_lmo_bytes >= chunk_budget) return false;

        // Also ensure cuSOLVER syevd for J_chunk fits cleanly on top of held persistent memory.
        const size_t metric_peak = query_syevd_metric_peak(naux_c, base_fixed + b_pers + p_pers);
        if (metric_peak > budget) return false;

        // When cnt > 1, reserve at least 25% of chunk_budget (post-plan_temp) for DFMO tiles & scratch.
        if (cnt > 1 && (b_pers + p_pers + jhalf_c_bytes) > (chunk_budget * 3) / 4) return false;

        return true;
    };

    constexpr size_t QIA_STAGE_ELEMS = 32ULL << 20;  // 256 MiB per pinned staging slot
    DlpnoCuestPinnedBuf<double> h_R[2];
    DlpnoCuestEvent ev_d2h[2], ev_t0, ev_t1, ev_u0, ev_u1;

    double t_plan_s = 0.0;
    double t_metric_s = 0.0;
    double t_transform_s = 0.0;
    double t_unfit_s = 0.0;
    double t_scatter_s = 0.0;
    size_t n_chunks = 0;
    size_t total_tiles = 0;
    size_t max_chunk_naux_seen = 0;
    int total_dropped_eigs = 0;
    const double one = 1.0, zero = 0.0;
    double** Jf = full_metric_->pointer();

    int atom_beg = 0;
    int prev_cnt = (max_chunk_atoms > 0) ? static_cast<int>(max_chunk_atoms) : natom;

    while (atom_beg < natom) {
        const int rem_atoms = natom - atom_beg;
        const int cap_atoms = (max_chunk_atoms > 0) ? std::min(rem_atoms, static_cast<int>(max_chunk_atoms)) : rem_atoms;

        // Binary search largest atom count in [1, cap_atoms] whose stored DF plan fits chunk_budget.
        int chosen_cnt = 0;
        const int try_hi = std::min(cap_atoms, std::max(1, prev_cnt));
        if (probe_chunk_plan(atom_beg, try_hi)) {
            chosen_cnt = try_hi;
            // If previous chunk was smaller than cap_atoms, see if we can grow.
            if (try_hi < cap_atoms) {
                int lo = try_hi + 1, hi = cap_atoms;
                while (lo <= hi) {
                    const int mid = lo + (hi - lo) / 2;
                    if (probe_chunk_plan(atom_beg, mid)) {
                        chosen_cnt = mid;
                        lo = mid + 1;
                    } else {
                        hi = mid - 1;
                    }
                }
            }
        } else {
            int lo = 1, hi = try_hi - 1;
            while (lo <= hi) {
                const int mid = lo + (hi - lo) / 2;
                if (probe_chunk_plan(atom_beg, mid)) {
                    chosen_cnt = mid;
                    lo = mid + 1;
                } else {
                    hi = mid - 1;
                }
            }
        }

        if (chosen_cnt == 0) {
            std::ostringstream msg;
            msg << "DLPNO cuEST DF Ints (Q-chunked): even a 1-RI-atom chunk does not fit inside GPU budget "
                << budget << " B (chunk_budget=" << chunk_budget << " B, free=" << free_bytes << " B).";
            throw PSIEXCEPTION(msg.str());
        }

        // Build chunk plan + J_chunk^{+1/2} and negotiate LMO tiles; if DFMO scratch doesn't fit, halve chosen_cnt.
        int active_cnt = chosen_cnt;
        while (true) {
            DlpnoCuestAuxSubBasis chunk_aux;
            DlpnoCuestStoredDfPlan chunk_plan;
            DlpnoCuestDeviceBuf<double> d_Jhalf_chunk;

            timer_on("cuEST DF Ints: Plan");
            auto t_p0 = clock::now();
            build_aux_subbasis(atom_beg, atom_beg + active_cnt, chunk_aux);
            cuestWorkspaceDescriptor_t pdesc{}, tdesc{};
            CHECK_CUEST(cuestDFIntPlanCreateWorkspaceQuery(
                cuest_handle, cuest_primary, chunk_aux.handle, pair_list.handle, dfint_params.get(),
                &pdesc, &tdesc, nullptr));
            chunk_plan.ws = cuest_common::allocateWorkspaceSafe(pdesc, chunk_budget, "DLPNO Q-chunk DF plan");
            {
                auto tmp_ws = cuest_common::allocateWorkspaceSafe(tdesc, chunk_budget, "DLPNO Q-chunk DF plan scratch");
                CHECK_CUEST(cuestDFIntPlanCreate(
                    cuest_handle, cuest_primary, chunk_aux.handle, pair_list.handle, dfint_params.get(),
                    chunk_plan.ws.get(), tmp_ws.get(), &chunk_plan.handle));
            }
            chunk_plan.persistent_bytes = pdesc.deviceBufferSizeInBytes;
            t_plan_s += secs_since(t_p0);
            timer_off("cuEST DF Ints: Plan");

            const size_t naux_c = chunk_aux.naux_chunk();
            const size_t n_act = chunk_aux.n_active();
            const size_t jhalf_c_bytes = naux_c * naux_c * sizeof(double);
            const size_t held_in_chunk = chunk_aux.persistent_bytes + chunk_plan.persistent_bytes + jhalf_c_bytes;
            const size_t per_lmo_B = naux_c * nbf * sizeof(double);
            const size_t per_lmo_R = n_act * nbf * sizeof(double);

            if (held_in_chunk + per_lmo_B + per_lmo_R >= chunk_budget) {
                if (active_cnt > 1) {
                    active_cnt = std::max(1, active_cnt / 2);
                    continue;
                }
                std::ostringstream msg;
                msg << "DLPNO cuEST DF Ints (Q-chunked): even a 1-RI-atom / 1-LMO tile does not fit inside GPU budget "
                    << budget << " B (free=" << free_bytes << " B).";
                throw PSIEXCEPTION(msg.str());
            }

            // Plan LMO tiles on this stored chunk plan.
            const size_t avail_rem = chunk_budget - held_in_chunk;
            const size_t max_tile_by_dev = std::max<size_t>(1, avail_rem / std::max<size_t>(1, per_lmo_B));
            const size_t init_tile = std::min({naocc, max_tile_by_int, max_tile_by_dev});

            std::vector<size_t> var_candidates;
            const size_t raw_vars[] = {
                std::min<size_t>(2000000000ULL, avail_rem / 2),
                std::min<size_t>(2000000000ULL, avail_rem / 3),
                256ULL << 20,
                64ULL << 20,
                16ULL << 20,
                4ULL << 20,
                1ULL << 20,
            };
            for (size_t v : raw_vars) {
                if (v > 0 && v <= avail_rem &&
                    std::find(var_candidates.begin(), var_candidates.end(), v) == var_candidates.end()) {
                    var_candidates.push_back(v);
                }
            }
            if (var_candidates.empty() && avail_rem > 0) var_candidates.push_back(avail_rem);

            size_t tile_lmo = 0, slab_lmo = 0, chosen_var = 0, queried_temp = 0;
            for (size_t var_try : var_candidates) {
                auto fits_c = [&](size_t cand, size_t& rt_out, size_t& sl_out) -> bool {
                    if (cand * per_lmo_B + per_lmo_R > avail_rem) return false;
                    cuestWorkspaceDescriptor_t desc{};
                    bool ok = try_query_dfmo_ws_for_plan(chunk_plan.handle, cand, nbf, var_try, &desc);
                    size_t req_temp = desc.deviceBufferSizeInBytes;
                    if (ok && naocc % cand != 0) {
                        cuestWorkspaceDescriptor_t ldesc{};
                        ok = try_query_dfmo_ws_for_plan(chunk_plan.handle, naocc % cand, nbf, var_try, &ldesc);
                        if (ok) req_temp = std::max(req_temp, ldesc.deviceBufferSizeInBytes);
                    }
                    if (!ok || req_temp >= avail_rem) return false;
                    const size_t post_ws = avail_rem - req_temp;
                    const size_t slab_budget = std::min<size_t>(1ULL << 30, post_ws / 6);
                    const size_t s_i = std::min({cand, max_tile_by_int, std::max<size_t>(1, slab_budget / std::max<size_t>(1, per_lmo_R))});
                    if (cand * per_lmo_B + s_i * per_lmo_R <= post_ws) {
                        rt_out = req_temp;
                        sl_out = s_i;
                        return true;
                    }
                    return false;
                };
                size_t bt = 0, brt = 0, bsl = 0, rt = 0, sl = 0;
                if (fits_c(init_tile, rt, sl)) {
                    bt = init_tile;
                    brt = rt;
                    bsl = sl;
                } else if (init_tile > 1) {
                    size_t lo = 1, hi = init_tile - 1;
                    while (lo <= hi) {
                        const size_t mid = lo + (hi - lo) / 2;
                        if (fits_c(mid, rt, sl)) {
                            bt = mid;
                            brt = rt;
                            bsl = sl;
                            lo = mid + 1;
                        } else {
                            if (mid == 1) break;
                            hi = mid - 1;
                        }
                    }
                    if (bt == 0 && fits_c(1, rt, sl)) {
                        bt = 1;
                        brt = rt;
                        bsl = sl;
                    }
                }
                if (bt > 0) {
                    tile_lmo = bt;
                    slab_lmo = bsl;
                    chosen_var = var_try;
                    queried_temp = brt;
                    break;
                }
            }

            if (tile_lmo == 0) {
                if (active_cnt > 1) {
                    active_cnt = std::max(1, active_cnt / 2);
                    continue;
                }
                std::ostringstream msg;
                msg << "DLPNO cuEST DF Ints (Q-chunked): even a 1-RI-atom / 1-LMO tile does not fit inside GPU budget "
                    << budget << " B (chunk_budget=" << chunk_budget << " B, free=" << free_bytes << " B).";
                throw PSIEXCEPTION(msg.str());
            }

            // Slice exact SPD submatrix J_chunk from full_metric_ and build J_chunk^{+1/2} on GPU.
            timer_on("cuEST DF Ints: Metric J^1/2");
            auto t_m0 = clock::now();
            auto J_chunk = std::make_shared<Matrix>("DLPNO Q-chunk metric", naux_c, naux_c);
            double** Jc = J_chunk->pointer();
#pragma omp parallel for schedule(static)
            for (size_t a = 0; a < naux_c; ++a) {
                const double* src = Jf[chunk_aux.global_q[a]];
                double* dst = Jc[a];
                for (size_t b = 0; b < naux_c; ++b) {
                    dst[b] = src[chunk_aux.global_q[b]];
                }
            }
            int chunk_dropped = 0;
            build_jhalf_on_gpu(J_chunk, naux_c, df_cond,
                               base_fixed + chunk_aux.persistent_bytes + chunk_plan.persistent_bytes,
                               budget, free_bytes, d_Jhalf_chunk, chunk_dropped, /*print_mem_row=*/(n_chunks == 0));
            total_dropped_eigs += chunk_dropped;
            t_metric_s += secs_since(t_m0);
            timer_off("cuEST DF Ints: Metric J^1/2");

            if (n_chunks == 0) {
                cuest_common::print_memory_row("DF plan (Q-chunk 0)", chunk_plan.persistent_bytes,
                                               tdesc.deviceBufferSizeInBytes);
                cuest_common::print_memory_row("DFMO tile (Q-chunk 0)",
                                               tile_lmo * per_lmo_B + slab_lmo * per_lmo_R, queried_temp);
            }

            // Allocate tile buffers and transform all LMOs for this chunk.
            DlpnoCuestDeviceBuf<double> d_B(naux_c * tile_lmo * nbf, "DLPNO Q-chunk fitted d_B");
            DlpnoCuestDeviceBuf<double> d_R_slab(n_act * slab_lmo * nbf, "DLPNO Q-chunk active d_R");
            const size_t max_temp_cap = avail_rem - tile_lmo * per_lmo_B - slab_lmo * per_lmo_R;
            const double* jhalf_active_cols = d_Jhalf_chunk.get() + chunk_aux.active_c_beg * naux_c;

            for (size_t i_start = 0; i_start < naocc; i_start += tile_lmo) {
                const size_t n_i = std::min(tile_lmo, naocc - i_start);
                const size_t M_full = n_i * nbf;
                ++total_tiles;

                auto t_tile0 = clock::now();
                double tile_unfit_s = 0.0;
                timer_on("cuEST DF Ints: DFMO Transform");
                ev_t0.record(stream_handle);
                compute_dfmo_for_plan(chunk_plan.handle, n_i, nbf,
                                      d_Cleft.get() + i_start * nbf, d_Cright.get(),
                                      d_B.get(), chosen_var, max_temp_cap);
                ev_t1.record(stream_handle);
                timer_off("cuEST DF Ints: DFMO Transform");

                for (size_t i_off = 0; i_off < n_i; i_off += slab_lmo) {
                    const size_t cur_i = std::min(slab_lmo, n_i - i_off);
                    const size_t M_sub = cur_i * nbf;

                    timer_on("cuEST DF Ints: Metric Unfit");
                    ev_u0.record(stream_handle);
                    // Column-major: R_active[M_sub, n_act] = B_sub[M_sub, naux_c] (lda=M_full) * Jhalf_chunk[naux_c, active_cols].
                    CHECK_CUBLAS(cublasDgemm(
                        cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N,
                        static_cast<int>(M_sub), static_cast<int>(n_act), static_cast<int>(naux_c),
                        &one, d_B.get() + i_off * nbf, static_cast<int>(M_full),
                        jhalf_active_cols, static_cast<int>(naux_c),
                        &zero, d_R_slab.get(), static_cast<int>(M_sub)));
                    ev_u1.record(stream_handle);
                    timer_off("cuEST DF Ints: Metric Unfit");

                    timer_on("cuEST DF Ints: D2H + Scatter");
                    const size_t q_slice = std::max<size_t>(1, QIA_STAGE_ELEMS / std::max<size_t>(1, M_sub));
                    const size_t n_slices = (n_act + q_slice - 1) / q_slice;
                    const size_t max_slice_el = std::min(n_act, q_slice) * M_sub;
                    h_R[0].ensure(max_slice_el, "DLPNO Q-chunk pinned h_R0");
                    if (n_slices > 1) h_R[1].ensure(max_slice_el, "DLPNO Q-chunk pinned h_R1");

                    auto launch_slice = [&](size_t si, int slot) {
                        const size_t a_beg = si * q_slice;
                        const size_t a_cnt = std::min(q_slice, n_act - a_beg);
                        CHECK_CUDA(cudaMemcpyAsync(
                            h_R[slot].get(), d_R_slab.get() + a_beg * M_sub,
                            a_cnt * M_sub * sizeof(double), cudaMemcpyDeviceToHost, stream_handle));
                        ev_d2h[slot].record(stream_handle);
                    };

                    launch_slice(0, 0);
                    for (size_t si = 0; si < n_slices; ++si) {
                        const int cur_s = static_cast<int>(si & 1);
                        const int nxt_s = cur_s ^ 1;
                        if (si + 1 < n_slices) launch_slice(si + 1, nxt_s);
                        CHECK_CUDA(cudaEventSynchronize(ev_d2h[cur_s].get()));

                        const size_t a_beg = si * q_slice;
                        const size_t a_end = std::min(n_act, a_beg + q_slice);
                        const double* h_R_ptr = h_R[cur_s].get();
#pragma omp parallel for schedule(static)
                        for (size_t a = a_beg; a < a_end; ++a) {
                            const size_t q = static_cast<size_t>(chunk_aux.global_q[chunk_aux.active_c_beg + a]);
                            const int centerQ = q_to_center[q];
                            const auto& lmo_dense = (*target_lmos_dense)[centerQ];
                            const auto& pao_list = (*target_paos_ext)[centerQ];
                            const size_t npao_q = pao_list.size();
                            if (npao_q == 0 || (*target_lmos_ext)[centerQ].empty()) continue;

                            double** qia_q = (*target_qia)[q]->pointer();
                            const double* q_base = h_R_ptr + (a - a_beg) * M_sub;
                            for (size_t ii = 0; ii < cur_i; ++ii) {
                                const int i_local = lmo_dense[i_start + i_off + ii];
                                if (i_local == -1) continue;
                                double* dst = qia_q[i_local];
                                const double* src = q_base + ii * nbf;
                                for (size_t u_local = 0; u_local < npao_q; ++u_local) {
                                    dst[u_local] = src[pao_list[u_local]];
                                }
                            }
                        }
                    }
                    tile_unfit_s += DlpnoCuestEvent::elapsed_sec(ev_u0, ev_u1);
                    timer_off("cuEST DF Ints: D2H + Scatter");
                }
                CHECK_CUDA(cudaEventSynchronize(ev_t1.get()));
                const double tile_tr_s = DlpnoCuestEvent::elapsed_sec(ev_t0, ev_t1);
                t_transform_s += tile_tr_s;
                t_unfit_s += tile_unfit_s;
                t_scatter_s += std::max(0.0, secs_since(t_tile0) - tile_tr_s - tile_unfit_s);
            }

            ++n_chunks;
            max_chunk_naux_seen = std::max(max_chunk_naux_seen, naux_c);
            prev_cnt = active_cnt;
            atom_beg += active_cnt;
            break;
        }
    }

    if (use_host_superset) {
        qia_host_superset_->populated = true;
        auto t_sl0 = clock::now();
        if (!slice_qia_from_host_superset(/*consume=*/false)) {
            throw PSIEXCEPTION("DLPNO cuEST DF Ints (Q-chunked): internal error slicing Crude qia_ from host superset.");
        }
        t_scatter_s += secs_since(t_sl0);
    }

    outfile->Printf(
        "\n    cuEST DF Ints summary (Q-chunked stored): chunks=%zu, plan=%.3fs, J^1/2=%.3fs, transform=%.3fs, "
        "unfit=%.3fs, d2h+scatter=%.3fs\n"
        "      tiles=%zu, max_chunk_naux=%zu/%zu, direct=false, mode=%s, qia=%s, dropped_metric_eigs=%d, "
        "budget=%.2f GiB\n\n",
        n_chunks, t_plan_s, t_metric_s, t_transform_s, t_unfit_s, t_scatter_s,
        total_tiles, max_chunk_naux_seen, naux,
        mixed_precision ? "mixed" : "FP64",
        use_host_superset ? "host-sparse(superset)" : "host-sparse",
        total_dropped_eigs,
        static_cast<double>(budget) / (1024.0 * 1024.0 * 1024.0));
}

void DLPNO::materialize_host_qia_from_gpu() {
    if (!gpu_qia_ || !gpu_qia_->data()) return;

    using clock = std::chrono::steady_clock;
    auto t0 = clock::now();
    timer_on("cuEST DF Ints: GPU->Host qia");

    const size_t naux = static_cast<size_t>(ribasis_->nbf());
    std::vector<int> q_to_center(naux);
    for (size_t q = 0; q < naux; ++q) {
        q_to_center[q] = ribasis_->function_to_center(static_cast<int>(q));
    }

    qia_memory_ = gpu_qia_->scatter_to_host_sparse(
        q_to_center, riatom_to_lmos_ext_, riatom_to_lmos_ext_dense_, riatom_to_paos_ext_, qia_);
    gpu_qia_.reset();

    const double elapsed = std::chrono::duration<double>(clock::now() - t0).count();
    timer_off("cuEST DF Ints: GPU->Host qia");
    outfile->Printf(
        "\n    cuEST DF Ints: materialized sparse host (Q|iu) (%.3f GiB) from GPU in %.3fs and freed GPU buffer.\n\n",
        static_cast<double>(qia_memory_ * sizeof(double)) / (1024.0 * 1024.0 * 1024.0),
        elapsed);
}

void DLPNO::compute_qij_qab_cuest() {
    using clock = std::chrono::steady_clock;
    auto secs_since = [](clock::time_point t0) {
        return std::chrono::duration<double>(clock::now() - t0).count();
    };

    const size_t nbf = static_cast<size_t>(basisset_->nbf());
    const size_t naux = static_cast<size_t>(ribasis_->nbf());
    const size_t naocc = static_cast<size_t>(C_lmo_->ncol());
    const int natom = molecule_->natom();

    if (!ribasis_->has_puream()) {
        throw PSIEXCEPTION(
            "DLPNO cuEST DF Ints requires a spherical-harmonic auxiliary basis (DF_BASIS_MP2 / DF_BASIS_CC); '" +
            ribasis_->name() + "' is Cartesian.");
    }

    // 1. Build DOI_uv-screened PAO pair sparsity maps identically to CPU compute_qab().
    const double T_CUT_DO_UV = options_.get_double("T_CUT_DO_UV");
    riatom_to_pao_pairs_.clear();
    riatom_to_pao_pairs_.resize(natom);
    riatom_to_pao_pairs_dense_.clear();
    riatom_to_pao_pairs_dense_.resize(natom);

    std::vector<std::vector<int>> u_prefix(natom, std::vector<int>(nbf + 1, 0));
#pragma omp parallel for schedule(dynamic, 1)
    for (int Qatom = 0; Qatom < natom; ++Qatom) {
        riatom_to_pao_pairs_dense_[Qatom].assign(nbf, std::vector<int>(nbf, -1));
        int uv_idx = 0;
        for (int u = 0; u < static_cast<int>(nbf); ++u) {
            u_prefix[Qatom][u] = uv_idx;
            if (riatom_to_paos_ext_dense_[Qatom][u] == -1) continue;
            for (int v = u; v < static_cast<int>(nbf); ++v) {
                if (riatom_to_paos_ext_dense_[Qatom][v] == -1) continue;
                if (std::fabs(DOI_uv_->get(u, v)) > T_CUT_DO_UV) {
                    riatom_to_pao_pairs_[Qatom].emplace_back(u, v);
                    riatom_to_pao_pairs_dense_[Qatom][u][v] = uv_idx;
                    riatom_to_pao_pairs_dense_[Qatom][v][u] = uv_idx;
                    ++uv_idx;
                }
            }
        }
        u_prefix[Qatom][nbf] = uv_idx;
    }

    std::vector<int> q_to_center(naux);
    for (size_t q = 0; q < naux; ++q) {
        q_to_center[q] = ribasis_->function_to_center(static_cast<int>(q));
    }

    qij_.clear();
    qij_.resize(naux);
    qab_.clear();
    qab_.resize(naux);
    size_t qij_doubles = 0;
    size_t qab_doubles = 0;
#pragma omp parallel for schedule(static) reduction(+ : qij_doubles, qab_doubles)
    for (size_t q = 0; q < naux; ++q) {
        const int centerQ = q_to_center[q];
        const size_t nlmo_q = riatom_to_lmos_ext_[centerQ].size();
        const size_t npair_q = riatom_to_pao_pairs_[centerQ].size();
        qij_[q] = std::make_shared<Matrix>("(ij|Q)", nlmo_q, nlmo_q);
        qab_[q] = std::make_shared<Matrix>(npair_q, 1);
        qij_doubles += nlmo_q * nlmo_q;
        qab_doubles += npair_q;
    }
    qij_memory_ = qij_doubles;
    qab_memory_ = qab_doubles;

    // Release any leftover host-sparse qia superset and take ownership of any cached DF plan + J^{+1/2}.
    clear_qia_host_superset();
    std::unique_ptr<CuestDfPlanCache> df_cache = std::move(cuest_df_cache_);

    if (nbf == 0 || naux == 0) {
        return;
    }

    cuest_common::ensure_cuest_initialized();
    const bool mixed_precision = options_.get_bool("CUEST_MIXED_PRECISION");
    cuest_common::configure_math_mode(mixed_precision);
    DlpnoCublasMathGuard cublas_fp64_guard;
    CHECK_CUBLAS(cublasSetStream(cublas_handle, stream_handle));
    CHECK_CUSOLVER(cusolverDnSetStream(cusolver_handle, stream_handle));

    const int cap_mb = options_.get_int("DLPNO_GPU_MEMORY_MB");
    if (cap_mb < 0) {
        throw PSIEXCEPTION("DLPNO_GPU_MEMORY_MB must be >= 0.");
    }
    size_t free_bytes = 0, total_bytes = 0;
    if (!cuest_common::device_memory(&free_bytes, &total_bytes)) {
        throw PSIEXCEPTION("DLPNO cuEST DF Ints (qij+qab): failed to query GPU memory via cudaMemGetInfo.");
    }
    const size_t headroom = std::min<size_t>(512ULL << 20, total_bytes / 10);
    size_t avail_free = (free_bytes > headroom) ? (free_bytes - headroom) : (free_bytes / 2);
    const size_t cap_bytes = (cap_mb > 0) ? (static_cast<size_t>(cap_mb) << 20) : 0;
    size_t budget = (cap_bytes > 0) ? std::min(cap_bytes, avail_free) : avail_free;

    outfile->Printf("\n  ==> Transforming 3-Index Integrals (Q|ij) & (Q|ab) (cuEST GPU) <==\n\n");
    cuest_common::print_memory_header();

    if (!full_metric_) {
        compute_metric();
    }

    // 2. Reuse cached cuESTMOInts plan + J^{+1/2} from compute_qia_cuest() when valid, or build fresh.
    const double pq_tol = std::min(options_.get_double("INTS_TOLERANCE"), options_.get_double("DLPNO_AO_INTS_TOL"));
    const double df_cond = options_.get_double("DF_FITTING_CONDITION");
    const size_t jhalf_bytes = naux * naux * sizeof(double);

    std::unique_ptr<cuESTMOInts> local_mo_ints;
    DlpnoCuestDeviceBuf<double> local_d_Jhalf;
    cuESTMOInts* mo_ints_ptr = nullptr;
    double* jhalf_ptr = nullptr;
    double t_plan_s = 0.0;
    double t_metric_s = 0.0;
    int n_dropped_eigs = 0;
    bool reused_df_cache = false;

    if (df_cache && df_cache->mo_ints && df_cache->d_Jhalf &&
        df_cache->primary == basisset_.get() && df_cache->auxiliary == ribasis_.get() &&
        df_cache->naux == naux && df_cache->pq_tol == pq_tol && df_cache->condition == df_cond) {
        const size_t held = df_cache->mo_ints->persistent_device_bytes() + jhalf_bytes;
        const size_t adj_budget = (cap_bytes > 0) ? std::min(cap_bytes, avail_free + held) : (avail_free + held);
        if (held <= adj_budget) {
            reused_df_cache = true;
            budget = adj_budget;
            mo_ints_ptr = df_cache->mo_ints.get();
            jhalf_ptr = df_cache->d_Jhalf;
            n_dropped_eigs = df_cache->n_dropped_eigs;
        }
    }
    if (!reused_df_cache) {
        if (df_cache) {
            df_cache.reset();
            if (cuest_common::device_memory(&free_bytes, &total_bytes)) {
                avail_free = (free_bytes > headroom) ? (free_bytes - headroom) : (free_bytes / 2);
                budget = (cap_bytes > 0) ? std::min(cap_bytes, avail_free) : avail_free;
            }
        }
        timer_on("cuEST DF Ints: Plan");
        auto t_plan0 = clock::now();
        local_mo_ints = std::make_unique<cuESTMOInts>(basisset_, ribasis_, options_, budget, pq_tol);
        t_plan_s = secs_since(t_plan0);
        timer_off("cuEST DF Ints: Plan");
        mo_ints_ptr = local_mo_ints.get();

        const size_t plan_persistent_chk = mo_ints_ptr->persistent_device_bytes();
        if (plan_persistent_chk + jhalf_bytes > budget) {
            std::ostringstream msg;
            msg << "DLPNO cuEST DF Ints (qij+qab): plan + J^1/2 (" << (plan_persistent_chk + jhalf_bytes)
                << " B) exceeds GPU budget " << budget << " B (free=" << free_bytes << " B).";
            throw PSIEXCEPTION(msg.str());
        }

        timer_on("cuEST DF Ints: Metric J^1/2");
        auto t_metric0 = clock::now();
        build_jhalf_on_gpu(full_metric_, naux, df_cond,
                           plan_persistent_chk, budget, free_bytes, local_d_Jhalf, n_dropped_eigs);
        t_metric_s = secs_since(t_metric0);
        timer_off("cuEST DF Ints: Metric J^1/2");
        jhalf_ptr = local_d_Jhalf.get();
    }
    cuESTMOInts& mo_ints = *mo_ints_ptr;
    const size_t plan_persistent = mo_ints.persistent_device_bytes();

    const double one = 1.0, zero = 0.0;
    constexpr size_t DF_STAGE_ELEMS = 32ULL << 20;  // 256 MiB per pinned staging slot (512 MiB double-buffered)

    auto build_var_candidates = [](size_t avail_rem) {
        std::vector<size_t> out;
        const size_t raw[] = {
            std::min<size_t>(2000000000ULL, avail_rem / 2),
            std::min<size_t>(2000000000ULL, avail_rem / 3),
            256ULL << 20,
            64ULL << 20,
            16ULL << 20,
            4ULL << 20,
            1ULL << 20,
        };
        for (size_t v : raw) {
            if (v > 0 && v <= avail_rem && std::find(out.begin(), out.end(), v) == out.end()) {
                out.push_back(v);
            }
        }
        if (out.empty() && avail_rem > 0) out.push_back(avail_rem);
        return out;
    };

    // ---- Part A: (Q | i j) ----
    double t_qij_s = 0.0;
    size_t qij_tiles = 0;
    if (naocc > 0) {
        timer_on("(mn|K)->(ij|K)");
        auto t_qij0 = clock::now();

        SharedMatrix C_lmoT = C_lmo_->transpose();
        const size_t clmo_bytes = naocc * nbf * sizeof(double);
        const size_t fixed_ij = plan_persistent + jhalf_bytes + clmo_bytes;
        const size_t per_i_bytes = naux * naocc * sizeof(double);

        if (fixed_ij + 2 * per_i_bytes > budget) {
            std::ostringstream msg;
            msg << "DLPNO cuEST DF Ints (qij): minimum 1-LMO footprint (" << (fixed_ij + 2 * per_i_bytes)
                << " B) exceeds GPU budget " << budget << " B (free=" << free_bytes << " B).";
            throw PSIEXCEPTION(msg.str());
        }

        DlpnoCuestDeviceBuf<double> d_Clmo(naocc * nbf, "DLPNO qij C_lmo^T");
        CHECK_CUDA(cudaMemcpyAsync(d_Clmo.get(), C_lmoT->pointer()[0], clmo_bytes,
                                   cudaMemcpyHostToDevice, stream_handle));

        const size_t rem_ij = budget - fixed_ij;
        const size_t max_tile_by_int = std::max<size_t>(1, static_cast<size_t>(INT_MAX) / std::max<size_t>(1, naocc));
        const size_t max_tile_by_dev = std::max<size_t>(1, (rem_ij / per_i_bytes) - 1);
        const size_t init_tile_i = std::min({naocc, max_tile_by_dev, max_tile_by_int});

        size_t tile_i = 0, slab_i = 0, chosen_var_ij = 0, queried_temp_ij = 0;
        for (size_t var_try : build_var_candidates(rem_ij)) {
            auto fits_ij = [&](size_t cand, size_t& req_temp_out, size_t& slab_out) -> bool {
                if ((cand + 1) * per_i_bytes > rem_ij) return false;
                cuestWorkspaceDescriptor_t desc{};
                bool ok = mo_ints.try_query_3c_ints_workspace({cand}, {naocc}, var_try, &desc);
                size_t req_temp = desc.deviceBufferSizeInBytes;
                if (ok && naocc % cand != 0) {
                    cuestWorkspaceDescriptor_t last_desc{};
                    ok = mo_ints.try_query_3c_ints_workspace({naocc % cand}, {naocc}, var_try, &last_desc);
                    if (ok) req_temp = std::max(req_temp, last_desc.deviceBufferSizeInBytes);
                }
                if (!ok || req_temp >= rem_ij) return false;
                const size_t post_ws = rem_ij - req_temp;
                const size_t slab_budget = std::min<size_t>(1ULL << 30, post_ws / 6);
                const size_t s_i = std::min({cand, max_tile_by_int, std::max<size_t>(1, slab_budget / per_i_bytes)});
                if ((cand + s_i) * per_i_bytes <= post_ws) {
                    req_temp_out = req_temp;
                    slab_out = s_i;
                    return true;
                }
                return false;
            };
            size_t best_t = 0, best_rt = 0, best_sl = 0, rt = 0, sl = 0;
            if (fits_ij(init_tile_i, rt, sl)) {
                best_t = init_tile_i;
                best_rt = rt;
                best_sl = sl;
            } else if (init_tile_i > 1) {
                size_t lo = 1, hi = init_tile_i - 1;
                while (lo <= hi) {
                    const size_t mid = lo + (hi - lo) / 2;
                    if (fits_ij(mid, rt, sl)) {
                        best_t = mid;
                        best_rt = rt;
                        best_sl = sl;
                        lo = mid + 1;
                    } else {
                        if (mid == 1) break;
                        hi = mid - 1;
                    }
                }
                if (best_t == 0 && fits_ij(1, rt, sl)) {
                    best_t = 1;
                    best_rt = rt;
                    best_sl = sl;
                }
            }
            if (best_t > 0) {
                tile_i = best_t;
                slab_i = best_sl;
                chosen_var_ij = var_try;
                queried_temp_ij = best_rt;
                break;
            }
        }
        if (tile_i == 0) {
            std::ostringstream msg;
            msg << "DLPNO cuEST DF Ints (qij): even a 1-LMO tile does not fit inside GPU budget " << budget
                << " B (remaining=" << rem_ij << " B).";
            throw PSIEXCEPTION(msg.str());
        }

        const size_t ij_b_elems = naux * tile_i * naocc;
        const size_t ij_r_elems = naux * slab_i * naocc;
        cuest_common::print_memory_row("qij tile (B+R_slab)", (ij_b_elems + ij_r_elems) * sizeof(double),
                                       queried_temp_ij);
        DlpnoCuestDeviceBuf<double> d_B_ij(ij_b_elems, "DLPNO qij d_B");
        DlpnoCuestDeviceBuf<double> d_R_ij_slab(ij_r_elems, "DLPNO qij d_R_slab");
        DlpnoCuestPinnedBuf<double> h_R_ij[2];
        DlpnoCuestEvent ev_ij_d2h[2];
        const size_t max_temp_ij = rem_ij - (tile_i + slab_i) * per_i_bytes;

        for (size_t i_start = 0; i_start < naocc; i_start += tile_i) {
            const size_t n_i = std::min(tile_i, naocc - i_start);
            const size_t M_full = n_i * naocc;
            ++qij_tiles;

            mo_ints.compute_3c_ints({n_i}, {naocc}, d_Clmo.get() + i_start * nbf, d_Clmo.get(),
                                    d_B_ij.get(), chosen_var_ij, max_temp_ij);

            for (size_t i_off = 0; i_off < n_i; i_off += slab_i) {
                const size_t cur_i = std::min(slab_i, n_i - i_off);
                const size_t M_sub = cur_i * naocc;

                CHECK_CUBLAS(cublasDgemm(
                    cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N,
                    static_cast<int>(M_sub), static_cast<int>(naux), static_cast<int>(naux),
                    &one, d_B_ij.get() + i_off * naocc, static_cast<int>(M_full), jhalf_ptr, static_cast<int>(naux),
                    &zero, d_R_ij_slab.get(), static_cast<int>(M_sub)));

                const size_t q_chunk = std::max<size_t>(1, DF_STAGE_ELEMS / std::max<size_t>(1, M_sub));
                const size_t n_slices = (naux + q_chunk - 1) / q_chunk;
                const size_t max_slice_el = std::min(naux, q_chunk) * M_sub;
                h_R_ij[0].ensure(max_slice_el, "DLPNO qij pinned h_R0");
                if (n_slices > 1) h_R_ij[1].ensure(max_slice_el, "DLPNO qij pinned h_R1");

                auto launch_ij = [&](size_t si, int slot) {
                    const size_t q_beg = si * q_chunk;
                    const size_t q_cnt = std::min(q_chunk, naux - q_beg);
                    CHECK_CUDA(cudaMemcpyAsync(
                        h_R_ij[slot].get(), d_R_ij_slab.get() + q_beg * M_sub,
                        q_cnt * M_sub * sizeof(double), cudaMemcpyDeviceToHost, stream_handle));
                    ev_ij_d2h[slot].record(stream_handle);
                };

                launch_ij(0, 0);
                for (size_t si = 0; si < n_slices; ++si) {
                    const int cur_s = static_cast<int>(si & 1);
                    const int nxt_s = cur_s ^ 1;
                    if (si + 1 < n_slices) launch_ij(si + 1, nxt_s);
                    CHECK_CUDA(cudaEventSynchronize(ev_ij_d2h[cur_s].get()));

                    const size_t q_beg = si * q_chunk;
                    const size_t q_end = std::min(naux, q_beg + q_chunk);
                    const double* h_ptr = h_R_ij[cur_s].get();
#pragma omp parallel for schedule(static)
                    for (size_t q = q_beg; q < q_end; ++q) {
                        const int centerQ = q_to_center[q];
                        const auto& lmo_list = riatom_to_lmos_ext_[centerQ];
                        const auto& lmo_dense = riatom_to_lmos_ext_dense_[centerQ];
                        const size_t nlmo_q = lmo_list.size();
                        if (nlmo_q == 0) continue;

                        double** qij_q = qij_[q]->pointer();
                        const double* q_base = h_ptr + (q - q_beg) * M_sub;
                        for (size_t ii = 0; ii < cur_i; ++ii) {
                            const int i_loc = lmo_dense[i_start + i_off + ii];
                            if (i_loc == -1) continue;
                            double* dst = qij_q[i_loc];
                            const double* src = q_base + ii * naocc;
                            for (size_t j_loc = 0; j_loc < nlmo_q; ++j_loc) {
                                dst[j_loc] = src[lmo_list[j_loc]];
                            }
                        }
                    }
                }
            }
        }
        t_qij_s = secs_since(t_qij0);
        timer_off("(mn|K)->(ij|K)");
    }

    // ---- Part B: (Q | a b) with slabbed J^{+1/2} unfit + GPU-side DOI_uv compaction ----
    double t_qab_transform_s = 0.0;
    double t_qab_unfit_s = 0.0;
    double t_qab_gather_s = 0.0;
    size_t qab_tiles = 0;
    size_t qab_tile_u_chosen = 0;
    size_t qab_slab_u_chosen = 0;
    if (qab_doubles > 0) {
        timer_on("(mn|K)->(ab|K)");

        SharedMatrix C_paoT = C_pao_->transpose();
        const size_t cpao_bytes = nbf * nbf * sizeof(double);
        const size_t qcenter_bytes = naux * sizeof(int);
        const size_t fixed_ab = plan_persistent + jhalf_bytes + cpao_bytes + qcenter_bytes;
        const size_t per_u_b_bytes = naux * nbf * sizeof(double);

        auto max_compact_elems_for_schedule = [&](size_t cand_u, size_t s_u) -> size_t {
            size_t mx = 0;
            for (size_t u0 = 0; u0 < nbf; u0 += cand_u) {
                const size_t u1_tile = std::min(nbf, u0 + cand_u);
                for (size_t s0 = u0; s0 < u1_tile; s0 += s_u) {
                    const size_t s1 = std::min(u1_tile, s0 + s_u);
                    size_t cur = 0;
                    for (int Qatom = 0; Qatom < natom; ++Qatom) {
                        cur += atom_to_ribf_[Qatom].size() *
                               static_cast<size_t>(u_prefix[Qatom][s1] - u_prefix[Qatom][s0]);
                    }
                    mx = std::max(mx, cur);
                }
            }
            return mx;
        };

        const size_t min_compact_1u = max_compact_elems_for_schedule(1, 1) * sizeof(double);
        if (fixed_ab + 2 * per_u_b_bytes + min_compact_1u + (4ULL << 20) > budget) {
            std::ostringstream msg;
            msg << "DLPNO cuEST DF Ints (qab): minimum 1-PAO footprint ("
                << (fixed_ab + 2 * per_u_b_bytes + min_compact_1u)
                << " B) exceeds GPU budget " << budget << " B (free=" << free_bytes << " B).";
            throw PSIEXCEPTION(msg.str());
        }

        DlpnoCuestDeviceBuf<double> d_Cpao(nbf * nbf, "DLPNO qab C_pao^T");
        DlpnoCuestDeviceBuf<int> d_q_to_center(naux, "DLPNO qab q_to_center");
        CHECK_CUDA(cudaMemcpyAsync(d_Cpao.get(), C_paoT->pointer()[0], cpao_bytes,
                                   cudaMemcpyHostToDevice, stream_handle));
        CHECK_CUDA(cudaMemcpyAsync(d_q_to_center.get(), q_to_center.data(), qcenter_bytes,
                                   cudaMemcpyHostToDevice, stream_handle));

        const size_t rem_ab = budget - fixed_ab;
        const size_t max_tile_by_int = std::max<size_t>(1, static_cast<size_t>(INT_MAX) / std::max<size_t>(1, nbf));
        const size_t max_tile_by_dev = std::max<size_t>(1, (rem_ab / per_u_b_bytes) - 1);
        const size_t init_tile_u = std::min({nbf, max_tile_by_dev, max_tile_by_int});

        size_t tile_u = 0, slab_u = 0, chosen_var_ab = 0, queried_temp_ab = 0, max_compact_elems = 0;
        for (size_t var_try : build_var_candidates(rem_ab)) {
            auto fits_ab = [&](size_t cand, size_t& req_temp_out, size_t& c_elems_out, size_t& slab_out) -> bool {
                if ((cand + 1) * per_u_b_bytes + (8ULL << 20) > rem_ab) return false;
                cuestWorkspaceDescriptor_t desc{};
                bool ok = mo_ints.try_query_3c_ints_workspace({cand}, {nbf}, var_try, &desc);
                size_t req_temp = desc.deviceBufferSizeInBytes;
                if (ok && nbf % cand != 0) {
                    cuestWorkspaceDescriptor_t last_desc{};
                    ok = mo_ints.try_query_3c_ints_workspace({nbf % cand}, {nbf}, var_try, &last_desc);
                    if (ok) req_temp = std::max(req_temp, last_desc.deviceBufferSizeInBytes);
                }
                if (!ok || req_temp + (8ULL << 20) >= rem_ab) return false;
                const size_t post_ws = rem_ab - req_temp - (8ULL << 20);
                const size_t slab_budget = std::min<size_t>(1ULL << 30, post_ws / 6);
                const size_t s_u = std::min({cand, max_tile_by_int, std::max<size_t>(1, slab_budget / per_u_b_bytes)});
                const size_t c_elems = max_compact_elems_for_schedule(cand, s_u);
                const size_t tile_bytes = (cand + s_u) * per_u_b_bytes + c_elems * sizeof(double);
                if (tile_bytes <= post_ws) {
                    req_temp_out = req_temp;
                    c_elems_out = c_elems;
                    slab_out = s_u;
                    return true;
                }
                return false;
            };

            size_t best_u = 0, best_rt = 0, best_ce = 0, best_su = 0;
            size_t rt = 0, ce = 0, su = 0;
            if (fits_ab(init_tile_u, rt, ce, su)) {
                best_u = init_tile_u;
                best_rt = rt;
                best_ce = ce;
                best_su = su;
            } else if (init_tile_u > 1) {
                size_t lo = 1, hi = init_tile_u - 1;
                while (lo <= hi) {
                    const size_t mid = lo + (hi - lo) / 2;
                    if (fits_ab(mid, rt, ce, su)) {
                        best_u = mid;
                        best_rt = rt;
                        best_ce = ce;
                        best_su = su;
                        lo = mid + 1;
                    } else {
                        if (mid == 1) break;
                        hi = mid - 1;
                    }
                }
                if (best_u == 0 && fits_ab(1, rt, ce, su)) {
                    best_u = 1;
                    best_rt = rt;
                    best_ce = ce;
                    best_su = su;
                }
            }
            if (best_u > 0) {
                tile_u = best_u;
                slab_u = best_su;
                chosen_var_ab = var_try;
                queried_temp_ab = best_rt;
                max_compact_elems = best_ce;
                break;
            }
        }
        if (tile_u == 0) {
            std::ostringstream msg;
            msg << "DLPNO cuEST DF Ints (qab): even a 1-PAO tile does not fit inside GPU budget " << budget
                << " B (remaining=" << rem_ab << " B).";
            throw PSIEXCEPTION(msg.str());
        }
        qab_tile_u_chosen = tile_u;
        qab_slab_u_chosen = slab_u;

        const size_t ab_b_elems = naux * tile_u * nbf;
        const size_t ab_r_elems = naux * slab_u * nbf;
        cuest_common::print_memory_row("qab tile (B+R_slab+out)",
                                       (ab_b_elems + ab_r_elems + max_compact_elems) * sizeof(double),
                                       queried_temp_ab);

        DlpnoCuestDeviceBuf<double> d_B_ab(ab_b_elems, "DLPNO qab d_B");
        DlpnoCuestDeviceBuf<double> d_R_ab_slab(ab_r_elems, "DLPNO qab d_R_slab");
        DlpnoCuestDeviceBuf<double> d_compact_out(std::max<size_t>(1, max_compact_elems), "DLPNO qab d_compact_out");

        // Double-buffered 256 MiB pinned host staging overlaps D2H copies with OpenMP scatter into qab_[q].
        DlpnoCuestPinnedBuf<double> h_compact[2];
        DlpnoCuestEvent ev_d2h[2], ev_t0, ev_t1, ev_u0, ev_u1;

        size_t max_slab_pairs = 0;
        for (size_t u0 = 0; u0 < nbf; u0 += tile_u) {
            const size_t u1_tile = std::min(nbf, u0 + tile_u);
            for (size_t s0 = u0; s0 < u1_tile; s0 += slab_u) {
                const size_t s1 = std::min(u1_tile, s0 + slab_u);
                size_t tp = 0;
                for (int Qatom = 0; Qatom < natom; ++Qatom) {
                    tp += static_cast<size_t>(u_prefix[Qatom][s1] - u_prefix[Qatom][s0]);
                }
                max_slab_pairs = std::max(max_slab_pairs, tp);
            }
        }

        DlpnoCuestDeviceBuf<int> d_center_pair_off(natom, "DLPNO qab center_pair_off");
        DlpnoCuestDeviceBuf<int> d_center_pair_cnt(natom, "DLPNO qab center_pair_cnt");
        DlpnoCuestDeviceBuf<size_t> d_q_out_off(naux, "DLPNO qab q_out_off");
        DlpnoCuestDeviceBuf<int> d_pair_u_local(std::max<size_t>(1, max_slab_pairs), "DLPNO qab pair_u_local");
        DlpnoCuestDeviceBuf<int> d_pair_v(std::max<size_t>(1, max_slab_pairs), "DLPNO qab pair_v");

        const size_t ab_static_bytes = (tile_u + slab_u) * per_u_b_bytes + max_compact_elems * sizeof(double);
        const size_t max_temp_ab = (rem_ab > ab_static_bytes) ? (rem_ab - ab_static_bytes) : 0;

        std::vector<int> h_center_pair_off(natom, 0);
        std::vector<int> h_center_pair_cnt(natom, 0);
        std::vector<size_t> h_q_out_off(naux, 0);
        std::vector<int> h_pair_u_local, h_pair_v;

        for (size_t u_start = 0; u_start < nbf; u_start += tile_u) {
            const size_t u_end = std::min(nbf, u_start + tile_u);
            const size_t n_u = u_end - u_start;

            size_t tile_has_pairs = 0;
            for (int Qatom = 0; Qatom < natom; ++Qatom) {
                tile_has_pairs += static_cast<size_t>(u_prefix[Qatom][u_end] - u_prefix[Qatom][u_start]);
            }
            if (tile_has_pairs == 0) continue;

            ++qab_tiles;
            const size_t M_full = n_u * nbf;

            auto t_tile0 = clock::now();
            double tile_unfit_s = 0.0;
            ev_t0.record(stream_handle);
            mo_ints.compute_3c_ints({n_u}, {nbf}, d_Cpao.get() + u_start * nbf, d_Cpao.get(),
                                    d_B_ab.get(), chosen_var_ab, max_temp_ab);
            ev_t1.record(stream_handle);

            for (size_t u_off = 0; u_off < n_u; u_off += slab_u) {
                const size_t s_start = u_start + u_off;
                const size_t cur_u = std::min(slab_u, n_u - u_off);
                const size_t s_end = s_start + cur_u;

                h_pair_u_local.clear();
                h_pair_v.clear();
                for (int Qatom = 0; Qatom < natom; ++Qatom) {
                    const int beg = u_prefix[Qatom][s_start];
                    const int end = u_prefix[Qatom][s_end];
                    const int cnt = end - beg;
                    h_center_pair_off[Qatom] = static_cast<int>(h_pair_u_local.size());
                    h_center_pair_cnt[Qatom] = cnt;
                    for (int idx = beg; idx < end; ++idx) {
                        const auto& uv = riatom_to_pao_pairs_[Qatom][idx];
                        h_pair_u_local.push_back(uv.first - static_cast<int>(s_start));
                        h_pair_v.push_back(uv.second);
                    }
                }

                size_t slab_compact_elems = 0;
                for (size_t q = 0; q < naux; ++q) {
                    h_q_out_off[q] = slab_compact_elems;
                    slab_compact_elems += static_cast<size_t>(h_center_pair_cnt[q_to_center[q]]);
                }
                if (slab_compact_elems == 0) continue;

                const size_t M_sub = cur_u * nbf;
                ev_u0.record(stream_handle);
                CHECK_CUBLAS(cublasDgemm(
                    cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N,
                    static_cast<int>(M_sub), static_cast<int>(naux), static_cast<int>(naux),
                    &one, d_B_ab.get() + u_off * nbf, static_cast<int>(M_full), jhalf_ptr, static_cast<int>(naux),
                    &zero, d_R_ab_slab.get(), static_cast<int>(M_sub)));
                ev_u1.record(stream_handle);

                CHECK_CUDA(cudaMemcpyAsync(d_center_pair_off.get(), h_center_pair_off.data(), natom * sizeof(int),
                                           cudaMemcpyHostToDevice, stream_handle));
                CHECK_CUDA(cudaMemcpyAsync(d_center_pair_cnt.get(), h_center_pair_cnt.data(), natom * sizeof(int),
                                           cudaMemcpyHostToDevice, stream_handle));
                CHECK_CUDA(cudaMemcpyAsync(d_q_out_off.get(), h_q_out_off.data(), naux * sizeof(size_t),
                                           cudaMemcpyHostToDevice, stream_handle));
                CHECK_CUDA(cudaMemcpyAsync(d_pair_u_local.get(), h_pair_u_local.data(), h_pair_u_local.size() * sizeof(int),
                                           cudaMemcpyHostToDevice, stream_handle));
                CHECK_CUDA(cudaMemcpyAsync(d_pair_v.get(), h_pair_v.data(), h_pair_v.size() * sizeof(int),
                                           cudaMemcpyHostToDevice, stream_handle));

                gather_qab_tile_from_device(
                    static_cast<int>(naux), static_cast<int>(cur_u), static_cast<int>(nbf),
                    d_R_ab_slab.get(), d_q_to_center.get(),
                    d_center_pair_off.get(), d_center_pair_cnt.get(),
                    d_pair_u_local.get(), d_pair_v.get(),
                    d_q_out_off.get(), d_compact_out.get());

                // Stream compacted qab slices D2H via double-buffered pinned host staging.
                struct QabD2HSlice {
                    size_t q0, q1, base_off, elems;
                };
                std::vector<QabD2HSlice> slices;
                size_t qs = 0;
                while (qs < naux) {
                    size_t qe = qs;
                    size_t sel = 0;
                    const size_t base_off = h_q_out_off[qs];
                    while (qe < naux) {
                        const size_t cnt = static_cast<size_t>(h_center_pair_cnt[q_to_center[qe]]);
                        if (qe > qs && sel + cnt > DF_STAGE_ELEMS) break;
                        sel += cnt;
                        ++qe;
                    }
                    if (sel > 0) slices.push_back({qs, qe, base_off, sel});
                    qs = qe;
                }

                size_t max_slice_el = 0;
                for (const auto& sl : slices) max_slice_el = std::max(max_slice_el, sl.elems);
                h_compact[0].ensure(max_slice_el, "DLPNO qab h_compact0");
                if (slices.size() > 1) h_compact[1].ensure(max_slice_el, "DLPNO qab h_compact1");

                if (!slices.empty()) {
                    CHECK_CUDA(cudaMemcpyAsync(h_compact[0].get(), d_compact_out.get() + slices[0].base_off,
                                               slices[0].elems * sizeof(double), cudaMemcpyDeviceToHost, stream_handle));
                    ev_d2h[0].record(stream_handle);
                }
                for (size_t si = 0; si < slices.size(); ++si) {
                    const int cur_s = static_cast<int>(si & 1);
                    const int nxt_s = cur_s ^ 1;
                    if (si + 1 < slices.size()) {
                        CHECK_CUDA(cudaMemcpyAsync(h_compact[nxt_s].get(), d_compact_out.get() + slices[si + 1].base_off,
                                                   slices[si + 1].elems * sizeof(double), cudaMemcpyDeviceToHost, stream_handle));
                        ev_d2h[nxt_s].record(stream_handle);
                    }
                    CHECK_CUDA(cudaEventSynchronize(ev_d2h[cur_s].get()));
                    const auto& sl = slices[si];
                    const double* h_cptr = h_compact[cur_s].get();
#pragma omp parallel for schedule(static)
                    for (size_t q = sl.q0; q < sl.q1; ++q) {
                        const int centerQ = q_to_center[q];
                        const int cnt = h_center_pair_cnt[centerQ];
                        if (cnt <= 0) continue;
                        const int uv_beg = u_prefix[centerQ][s_start];
                        std::memcpy(qab_[q]->pointer()[0] + uv_beg, h_cptr + (h_q_out_off[q] - sl.base_off),
                                    static_cast<size_t>(cnt) * sizeof(double));
                    }
                }
                tile_unfit_s += DlpnoCuestEvent::elapsed_sec(ev_u0, ev_u1);
            }
            CHECK_CUDA(cudaEventSynchronize(ev_t1.get()));
            const double tile_tr_s = DlpnoCuestEvent::elapsed_sec(ev_t0, ev_t1);
            t_qab_transform_s += tile_tr_s;
            t_qab_unfit_s += tile_unfit_s;
            t_qab_gather_s += std::max(0.0, secs_since(t_tile0) - tile_tr_s - tile_unfit_s);
        }

        timer_off("(mn|K)->(ab|K)");
    }

    outfile->Printf("    * PAO/PAO Integral Memory After Screening: %.3f [GiB]\n\n",
                    qab_doubles * std::pow(2.0, -30) * sizeof(double));
    outfile->Printf(
        "    cuEST DF Ints (qij+qab) summary: plan=%.3fs%s, J^1/2=%.3fs%s, qij=%.3fs (%zu tiles), "
        "qab(transform=%.3fs, unfit=%.3fs, gather+d2h=%.3fs, %zu tiles, tile_u=%zu/%zu, slab_u=%zu)\n"
        "      direct=%s, mode=%s, dropped_metric_eigs=%d, budget=%.2f GiB\n\n",
        t_plan_s, reused_df_cache ? " (cached)" : "",
        t_metric_s, reused_df_cache ? " (cached)" : "",
        t_qij_s, qij_tiles,
        t_qab_transform_s, t_qab_unfit_s, t_qab_gather_s, qab_tiles, qab_tile_u_chosen, nbf, qab_slab_u_chosen,
        mo_ints.integral_direct() ? "true" : "false",
        mixed_precision ? "mixed" : "FP64",
        n_dropped_eigs,
        static_cast<double>(budget) / (1024.0 * 1024.0 * 1024.0));
}
#endif  // USING_cuEST


void DLPNO::compute_qab() {
    timer_on("(mn|K)->(ab|K)");

    int nbf = basisset_->nbf();
    int naux = ribasis_->nbf();
    int natom = molecule_->natom();
    double ints_tolerance = options_.get_double("DLPNO_AO_INTS_TOL");
    double T_CUT_DO_UV = options_.get_double("T_CUT_DO_UV");

    // Prepare Sparsity info for QAB intergrals
    riatom_to_pao_pairs_.resize(natom);
    riatom_to_pao_pairs_dense_.resize(natom);

    for (int Qatom = 0; Qatom < natom; ++Qatom) {
        int npao_Q = riatom_to_paos_ext_[Qatom].size();
        riatom_to_pao_pairs_dense_[Qatom].resize(nbf);

        for (int u = 0; u < nbf; ++u) {
            riatom_to_pao_pairs_dense_[Qatom][u].resize(nbf, -1);
        }

        int uv_idx = 0;
        for (int u = 0; u < nbf; ++u) {
            int u_idx = riatom_to_paos_ext_dense_[Qatom][u];
            if (u_idx == -1) continue;

            for (int v = 0; v < nbf; ++v) {
                int v_idx = riatom_to_paos_ext_dense_[Qatom][v];
                if (v_idx == -1 || u > v) continue;

                if (fabs(DOI_uv_->get(u,v)) > T_CUT_DO_UV) {
                    riatom_to_pao_pairs_[Qatom].push_back(std::make_pair(u,v));
                    riatom_to_pao_pairs_dense_[Qatom][u][v] = uv_idx;
                    riatom_to_pao_pairs_dense_[Qatom][v][u] = uv_idx;
                    ++uv_idx;
                }

            }
        }
    }

    size_t nthread = 1;
#ifdef _OPENMP
    nthread = omp_get_max_threads();
#endif

    std::shared_ptr<IntegralFactory> factory =
        std::make_shared<IntegralFactory>(ribasis_, BasisSet::zero_ao_basis_set(), basisset_, basisset_);
    std::vector<std::shared_ptr<TwoBodyAOInt>> eris(nthread);

    eris[0] = std::shared_ptr<TwoBodyAOInt>(factory->eri());
    for (size_t thread = 1; thread < nthread; thread++) {
        eris[thread] = std::shared_ptr<TwoBodyAOInt>(eris.front()->clone());
    }

    outfile->Printf("\n  ==> Transforming 3-Index Integrals to PAO/PAO basis <==\n\n");

    qab_.resize(naux);

    size_t qab_doubles = 0L;

    // PAO-PAO DF ints
#pragma omp parallel for schedule(dynamic, 1) reduction(+ : qab_doubles)
    for (int Q = 0; Q < ribasis_->nshell(); Q++) {
        int nq = ribasis_->shell(Q).nfunction();
        int qstart = ribasis_->shell(Q).function_index();
        int centerQ = ribasis_->shell_to_center(Q);

        size_t thread = 0;
#ifdef _OPENMP
        thread = omp_get_thread_num();
#endif

        // Sparse lists for PAO/PAO
        auto bf_map_pao = riatom_to_bfs2_[centerQ];

        // inverse map, from global basis function index to auxiliary specific index
        std::vector<int> bf_map_pao_inv(nbf, -1);
        for (int m_ind = 0; m_ind < bf_map_pao.size(); m_ind++) {
            bf_map_pao_inv[bf_map_pao[m_ind]] = m_ind;
        }

        for (size_t q = 0; q < nq; q++) {
            qab_[qstart + q] = std::make_shared<Matrix>("(mn|Q)", bf_map_pao.size(), bf_map_pao.size());
        }

        for (int M : riatom_to_shells2_[centerQ]) {
            int nm = basisset_->shell(M).nfunction();
            int mstart = basisset_->shell(M).function_index();
            int centerM = basisset_->shell_to_center(M);

            for (int N : riatom_to_shells2_[centerQ]) {
                int nn = basisset_->shell(N).nfunction();
                int nstart = basisset_->shell(N).function_index();
                int centerN = basisset_->shell_to_center(N);

                // is (N in the list of M's) and (M in the list of N's)?
                // This is (probably) not needed here, but this is copied from the qia integral code for DLPNO-MP2
                bool MN_symmetry =
                    (riatom_to_atoms2_dense_[centerQ][centerN] && riatom_to_atoms2_dense_[centerQ][centerM]);

                // if so, we want to exploit (MN|Q) <-> (NM|Q) symmetry
                if (N < M && MN_symmetry) continue;

                // AO ERI Screening
                if (J_metric_shell_diag_[Q] * eris[thread]->shell_pair_value(M, N) < ints_tolerance * ints_tolerance) continue;

                eris[thread]->compute_shell(Q, 0, M, N);
                const double* buffer = eris[thread]->buffer();

                for (int q = 0, index = 0; q < nq; q++) {
                    for (int m = 0; m < nm; m++) {
                        for (int n = 0; n < nn; n++, index++) {
                            int index_m = bf_map_pao_inv[mstart + m];
                            int index_n = bf_map_pao_inv[nstart + n];
                            qab_[qstart + q]->set(index_m, index_n, buffer[index]);
                        }
                    }
                }

                // (MN|Q) <-> (NM|Q) symmetry
                if (N > M && MN_symmetry) {
                    for (int q = 0, index = 0; q < nq; q++) {
                        for (int m = 0; m < nm; m++) {
                            for (int n = 0; n < nn; n++, index++) {
                                int index_m = bf_map_pao_inv[mstart + m];
                                int index_n = bf_map_pao_inv[nstart + n];
                                qab_[qstart + q]->set(index_n, index_m, buffer[index]);
                            }
                        }
                    }
                }

            }  // N loop
        } // M loop

        auto C_pao_slice = submatrix_rows_and_cols(*C_pao_, riatom_to_bfs2_[centerQ], riatom_to_paos_ext_[centerQ]);

        // (mn|Q) C_mi C_nj ->(ij|Q)
        for (size_t q = 0; q < nq; q++) {
            qab_[qstart + q] = linalg::triplet(C_pao_slice, qab_[qstart + q], C_pao_slice, true, false, false);
            SharedMatrix qab_temp = std::make_shared<Matrix>(riatom_to_pao_pairs_[centerQ].size(), 1);

            for (int uv = 0; uv < riatom_to_pao_pairs_[centerQ].size(); ++uv) {
                auto &[u, v] = riatom_to_pao_pairs_[centerQ][uv];
                int u_idx = riatom_to_paos_ext_dense_[centerQ][u], v_idx = riatom_to_paos_ext_dense_[centerQ][v];
                qab_temp->set(uv, 0, qab_[qstart + q]->get(u_idx, v_idx));
                ++qab_doubles;
            }
            qab_[qstart + q] = qab_temp;
        }
    }

    qab_memory_ = qab_doubles;
    outfile->Printf("    * PAO/PAO Integral Memory After Screening: %.3f [GiB]\n\n", qab_doubles * pow(2.0, -30) * sizeof(double));

    timer_off("(mn|K)->(ab|K)");
}

void DLPNO::compute_metric() {
    timer_on("(K|L)");

    // Compute the full metric, don't invert
    auto metric = FittingMetric(ribasis_, true);
    metric.form_fitting_metric();
    full_metric_ = std::make_shared<Matrix>(metric.get_metric());

    // Compute max value of diagonal metric element (used in integral screening)
    J_metric_shell_diag_.resize(ribasis_->nshell(), 0.0);

#pragma omp parallel for
    for (size_t Qshell = 0; Qshell < ribasis_->nshell(); ++Qshell) {
        int bf_start = ribasis_->shell(Qshell).function_index();
        int bf_end = bf_start + ribasis_->shell(Qshell).nfunction();
        for (size_t bf = bf_start; bf < bf_end; bf++) {
            J_metric_shell_diag_[Qshell] = std::max(J_metric_shell_diag_[Qshell], full_metric_->get(bf, bf));
        }
    }

    timer_off("(K|L)");
}

void DLPNO::pno_transform() {
    if (algorithm_ == DLPNOMethod::MP2 && options_.get_bool("USE_CUEST") &&
        options_.get_bool("DLPNO_CUEST_PNO_TRANSFORM")) {
#ifdef USING_cuEST
        struct GpuQiaGuard {
            std::unique_ptr<DlpnoGpuQia>& ptr;
            ~GpuQiaGuard() noexcept { ptr.reset(); }
        } gpu_qia_guard{gpu_qia_};
        auto gpu_out = pno_transform_gpu(
            basisset_, ribasis_, full_metric_, S_pao_, F_pao_, F_lmo_, qia_, gpu_qia_.get(),
            ij_to_i_j_, ij_to_ji_, lmopair_to_paos_, lmopair_to_ribfs_,
            riatom_to_lmos_ext_dense_, riatom_to_paos_ext_dense_,
            ncore_, T_CUT_PNO_, T_CUT_PNO_CORE_SCALE_, options_,
            K_iajb_, T_iajb_, Tt_iajb_, X_pno_, e_pno_, n_pno_,
            de_pno_, de_pno_os_, de_pno_ss_);
        de_pno_total_ = gpu_out.de_pno_total;
        de_pno_total_os_ = gpu_out.de_pno_total_os;
        de_pno_total_ss_ = gpu_out.de_pno_total_ss;
        return;
#else
        throw PSIEXCEPTION("USE_CUEST with DLPNO_CUEST_PNO_TRANSFORM=true requires Psi4 compiled with ENABLE_cuEST=ON.");
#endif
    }

    int nbf = basisset_->nbf();
    int n_lmo_pairs = ij_to_i_j_.size();

    size_t MIN_PNO = options_.get_int("MIN_PNOS");

    outfile->Printf("\n  ==> Forming Pair Natural Orbitals <==\n");

    K_iajb_.resize(n_lmo_pairs);   // exchange operators (i.e. (ia|jb) integrals)
    T_iajb_.resize(n_lmo_pairs);   // amplitudes
    Tt_iajb_.resize(n_lmo_pairs);  // antisymmetrized amplitudes
    X_pno_.resize(n_lmo_pairs);    // global PAOs -> canonical PNOs
    e_pno_.resize(n_lmo_pairs);    // PNO orbital energies

    n_pno_.resize(n_lmo_pairs);   // number of pnos
    de_pno_.resize(n_lmo_pairs);  // PNO truncation error
    de_pno_os_.resize(n_lmo_pairs);  // opposite-spin contributions to de_pno_
    de_pno_ss_.resize(n_lmo_pairs);  // same-spin contributions to de_pno_

#pragma omp parallel for schedule(dynamic, 1)
    for (int ij = 0; ij < n_lmo_pairs; ++ij) {
        int i, j;
        std::tie(i, j) = ij_to_i_j_[ij];
        int ji = ij_to_ji_[ij];

        if (i > j) continue;

        //                                                   //
        // ==> Assemble (ia|jb) for pair ij in PAO basis <== //
        //                                                   //

        // number of PAOs in the pair domain (before removing linear dependencies)
        int npao_ij = lmopair_to_paos_[ij].size();  // X_pao_ij->rowspi(0);

        // number of auxiliary basis in the domain
        int naux_ij = lmopair_to_ribfs_[ij].size();

        auto i_qa = std::make_shared<Matrix>("Three-index Integrals", naux_ij, npao_ij);
        auto j_qa = std::make_shared<Matrix>("Three-index Integrals", naux_ij, npao_ij);

        for (int q_ij = 0; q_ij < naux_ij; q_ij++) {
            int q = lmopair_to_ribfs_[ij][q_ij];
            int centerq = ribasis_->function_to_center(q);
            for (int a_ij = 0; a_ij < npao_ij; a_ij++) {
                int a = lmopair_to_paos_[ij][a_ij];
                // riatom_to_lmos_ext_dense_ and riatom_to_paos_ext_dense are guaranteed to not be -1, by construction
                // since the auxiliary index q is derived from the lmo pair ij, and corresponding PAOs of pair ij are guaranteed
                // to be in the local, extended domain of the riatom
                i_qa->set(q_ij, a_ij, qia_[q]->get(riatom_to_lmos_ext_dense_[centerq][i], riatom_to_paos_ext_dense_[centerq][a]));
                j_qa->set(q_ij, a_ij, qia_[q]->get(riatom_to_lmos_ext_dense_[centerq][j], riatom_to_paos_ext_dense_[centerq][a]));
            }
        }

        auto A_solve = submatrix_rows_and_cols(*full_metric_, lmopair_to_ribfs_[ij], lmopair_to_ribfs_[ij]);
        C_DGESV_wrapper(A_solve, i_qa);

        auto K_pao_ij = linalg::doublet(i_qa, j_qa, true, false);

        //                                      //
        // ==> Canonicalize PAOs of pair ij <== //
        //                                      //

        auto S_pao_ij = submatrix_rows_and_cols(*S_pao_, lmopair_to_paos_[ij], lmopair_to_paos_[ij]);
        auto F_pao_ij = submatrix_rows_and_cols(*F_pao_, lmopair_to_paos_[ij], lmopair_to_paos_[ij]);

        SharedMatrix X_pao_ij;  // canonical transformation of this domain's PAOs to
        SharedVector e_pao_ij;  // energies of the canonical PAOs
        std::tie(X_pao_ij, e_pao_ij) = orthocanonicalizer(S_pao_ij, F_pao_ij);

        // S_pao_ij = linalg::triplet(X_pao_ij, S_pao_ij, X_pao_ij, true, false, false);
        F_pao_ij = linalg::triplet(X_pao_ij, F_pao_ij, X_pao_ij, true, false, false);
        K_pao_ij = linalg::triplet(X_pao_ij, K_pao_ij, X_pao_ij, true, false, false);

        // number of PAOs in the domain after removing linear dependencies
        int npao_can_ij = X_pao_ij->ncol();
        auto T_pao_ij = K_pao_ij->clone();
        for (int a = 0; a < npao_can_ij; ++a) {
            for (int b = 0; b < npao_can_ij; ++b) {
                T_pao_ij->set(a, b, T_pao_ij->get(a, b) /
                                        (-e_pao_ij->get(b) + -e_pao_ij->get(a) + F_lmo_->get(i, i) + F_lmo_->get(j, j)));
            }
        }

        //                                           //
        // ==> Canonical PAOs  to Canonical PNOs <== //
        //                                           //

        // PNOs defined in (DOI: 10.1063/1.3086717), EQ 17 through EQ 24

        size_t nvir_ij = K_pao_ij->nrow();

        auto Tt_pao_ij = T_pao_ij->clone();
        Tt_pao_ij->scale(2.0);
        Tt_pao_ij->subtract(T_pao_ij->transpose());

        // mp2 energy of this LMO pair before transformation to PNOs
        double e_ij_initial = K_pao_ij->vector_dot(Tt_pao_ij);
        double e_ij_os_initial = K_pao_ij->vector_dot(T_pao_ij);
        double e_ij_ss_initial = e_ij_initial - e_ij_os_initial;

        // Construct pair density from amplitudes
        auto D_ij = linalg::doublet(Tt_pao_ij, T_pao_ij, false, true);
        D_ij->add(linalg::doublet(Tt_pao_ij, T_pao_ij, true, false));

        // Diagonalization of pair density gives PNOs (in basis of the LMO's virtual domain) and PNO occ numbers
        auto X_pno_ij = std::make_shared<Matrix>("eigenvectors", nvir_ij, nvir_ij);
        Vector pno_occ("eigenvalues", nvir_ij);
        D_ij->diagonalize(*X_pno_ij, pno_occ, descending);

        double pno_scale = 1.0;
        if (i < ncore_ || j < ncore_) pno_scale *= T_CUT_PNO_CORE_SCALE_;

        int nvir_ij_final = std::min(MIN_PNO, nvir_ij);
        for (size_t a = MIN_PNO; a < nvir_ij; ++a) {
            if (fabs(pno_occ.get(a)) >= pno_scale * T_CUT_PNO_) {
                nvir_ij_final++;
            }
        }

        Dimension zero(1);
        Dimension dim_final(1);
        dim_final.fill(nvir_ij_final);

        // This transformation gives orbitals that are orthonormal but not canonical
        X_pno_ij = X_pno_ij->get_block({zero, X_pno_ij->rowspi()}, {zero, dim_final});
        pno_occ = pno_occ.get_block({zero, dim_final});

        SharedMatrix pno_canon;
        SharedVector e_pno_ij;
        std::tie(pno_canon, e_pno_ij) = canonicalizer(X_pno_ij, F_pao_ij);

        // This transformation gives orbitals that are orthonormal and canonical
        X_pno_ij = linalg::doublet(X_pno_ij, pno_canon, false, false);

        auto K_pno_ij = linalg::triplet(X_pno_ij, K_pao_ij, X_pno_ij, true, false, false);
        auto T_pno_ij = linalg::triplet(X_pno_ij, T_pao_ij, X_pno_ij, true, false, false);
        auto Tt_pno_ij = linalg::triplet(X_pno_ij, Tt_pao_ij, X_pno_ij, true, false, false);

        // mp2 energy of this LMO pair after transformation to PNOs and truncation
        double e_ij_trunc = K_pno_ij->vector_dot(Tt_pno_ij);
        double e_ij_os_trunc = K_pno_ij->vector_dot(T_pno_ij);
        double e_ij_ss_trunc = e_ij_trunc - e_ij_os_trunc;

        // truncation error
        double de_pno_ij = e_ij_initial - e_ij_trunc;
        double de_pno_ij_os = e_ij_os_initial - e_ij_os_trunc;
        double de_pno_ij_ss = e_ij_ss_initial - e_ij_ss_trunc;

        X_pno_ij = linalg::doublet(X_pao_ij, X_pno_ij, false, false);

        K_iajb_[ij] = K_pno_ij;
        T_iajb_[ij] = T_pno_ij;
        X_pno_[ij] = X_pno_ij;
        e_pno_[ij] = e_pno_ij;
        n_pno_[ij] = X_pno_ij->ncol();
        de_pno_[ij] = de_pno_ij;
        de_pno_os_[ij] = de_pno_ij_os;
        de_pno_ss_[ij] = de_pno_ij_ss;

        // account for symmetry
        if (i < j) {
            K_iajb_[ji] = K_iajb_[ij]->transpose();
            T_iajb_[ji] = T_iajb_[ij]->transpose();
            X_pno_[ji] = X_pno_[ij];
            e_pno_[ji] = e_pno_[ij];
            n_pno_[ji] = n_pno_[ij];
            de_pno_[ji] = de_pno_ij;
            de_pno_os_[ji] = de_pno_ij_os;
            de_pno_ss_[ji] = de_pno_ij_os;
        }
    }

    int pno_count_total = 0, pno_count_min = nbf, pno_count_max = 0;
    de_pno_total_ = 0.0, de_pno_total_os_ = 0.0, de_pno_total_ss_ = 0.0;
    for (int ij = 0; ij < n_lmo_pairs; ++ij) {
        pno_count_total += n_pno_[ij];
        pno_count_min = std::min(pno_count_min, n_pno_[ij]);
        pno_count_max = std::max(pno_count_max, n_pno_[ij]);
        de_pno_total_ += de_pno_[ij];
        de_pno_total_os_ += de_pno_os_[ij];
        de_pno_total_ss_ += de_pno_ss_[ij];
    }

    outfile->Printf("  \n");
    outfile->Printf("    Natural Orbitals per Local MO pair:\n");
    outfile->Printf("      Avg: %3d NOs \n", pno_count_total / n_lmo_pairs);
    outfile->Printf("      Min: %3d NOs \n", pno_count_min);
    outfile->Printf("      Max: %3d NOs \n", pno_count_max);
    outfile->Printf("  \n");
    outfile->Printf("    PNO truncation energy = %.12f\n", de_pno_total_);

#pragma omp parallel for schedule(static, 1)
    for (int ij = 0; ij < n_lmo_pairs; ++ij) {
        Tt_iajb_[ij] = T_iajb_[ij]->clone();
        Tt_iajb_[ij]->scale(2.0);
        Tt_iajb_[ij]->subtract(T_iajb_[ij]->transpose());
    }
}

void DLPNO::print_aux_domains() {
    size_t total_atoms = 0, min_atoms = lmo_to_riatoms_[0].size(), max_atoms = 0;
    for (const auto &atom_list : lmo_to_riatoms_) {
        total_atoms += atom_list.size();
        min_atoms = std::min(min_atoms, atom_list.size());
        max_atoms = std::max(max_atoms, atom_list.size());
    }

    size_t total_bfs = 0, min_bfs = lmo_to_ribfs_[0].size(), max_bfs = 0;
    for (const auto &bf_list : lmo_to_ribfs_) {
        total_bfs += bf_list.size();
        min_bfs = std::min(min_bfs, bf_list.size());
        max_bfs = std::max(max_bfs, bf_list.size());
    }

    size_t naocc = lmo_to_ribfs_.size();
    outfile->Printf("\n");
    outfile->Printf("    Auxiliary BFs per Local MO:\n");
    outfile->Printf("      Average = %4zu AUX BFs (%zu atoms)\n", total_bfs / naocc, total_atoms / naocc);
    outfile->Printf("      Min     = %4zu AUX BFs (%zu atoms)\n", min_bfs, min_atoms);
    outfile->Printf("      Max     = %4zu AUX BFs (%zu atoms)\n", max_bfs, max_atoms);
}

void DLPNO::print_pao_domains() {
    size_t total_atoms = 0, min_atoms = lmo_to_paoatoms_[0].size(), max_atoms = 0;
    for (const auto &atom_list : lmo_to_paoatoms_) {
        total_atoms += atom_list.size();
        min_atoms = std::min(min_atoms, atom_list.size());
        max_atoms = std::max(max_atoms, atom_list.size());
    }

    size_t total_paos = 0, min_paos = lmo_to_paos_[0].size(), max_paos = 0;
    for (const auto &pao_list : lmo_to_paos_) {
        total_paos += pao_list.size();
        min_paos = std::min(min_paos, pao_list.size());
        max_paos = std::max(max_paos, pao_list.size());
    }

    size_t naocc = lmo_to_paos_.size();
    outfile->Printf("  \n");
    outfile->Printf("    Projected AOs per Local MO:\n");
    outfile->Printf("      Average = %4zu PAOs (%zu atoms)\n", total_paos / naocc, total_atoms / naocc);
    outfile->Printf("      Min     = %4zu PAOs (%zu atoms)\n", min_paos, min_atoms);
    outfile->Printf("      Max     = %4zu PAOs (%zu atoms)\n", max_paos, max_atoms);
}

void DLPNO::print_lmo_domains(bool initial) {
    int naocc = i_j_to_ij_.size();

    int exclude_pairs_overlap = 0;
    int exclude_pairs_energy = 0;
    int total_lmos = 0, min_lmos = naocc, max_lmos = 0;
    for (size_t i = 0; i < naocc; i++) {
        int lmos = 0;
        for (size_t j = 0; j < naocc; ++j) {
            if (i_j_to_ij_[i][j] != -1) {
                lmos += 1;
            }
            bool overlap_big = (DOI_ij_->get(i, j) > options_.get_double("T_CUT_DO_IJ"));
            bool energy_big = (fabs(dipole_pair_e_bound_->get(i, j)) > T_CUT_PRE_);
            if (!overlap_big) exclude_pairs_overlap++;
            if (!energy_big) exclude_pairs_energy++;
        }
        total_lmos += lmos;
        min_lmos = std::min(min_lmos, lmos);
        max_lmos = std::max(max_lmos, lmos);
    }

    outfile->Printf("\n");
    outfile->Printf("    Local MOs per Local MO:\n");
    outfile->Printf("      Average = %4d LMOs\n", total_lmos / naocc);
    outfile->Printf("      Min     = %4d LMOs\n", min_lmos);
    outfile->Printf("      Max     = %4d LMOs\n", max_lmos);
    if (initial) {
        outfile->Printf(" \n");
        outfile->Printf("    Screened %d of %d LMO pairs (%.2f %%)\n", naocc * naocc - total_lmos, naocc * naocc,
                        100.0 - (total_lmos * 100.0) / (naocc * naocc));
        outfile->Printf("             %d pairs met overlap criteria\n", exclude_pairs_overlap);
        outfile->Printf("             %d pairs met energy criteria\n", exclude_pairs_energy);
        outfile->Printf(" \n");
        outfile->Printf("    Screened LMO pair energy =  %.12f \n", de_dipole_);
    }
}

void DLPNO::print_aux_pair_domains() {
    int n_lmo_pairs = lmopair_to_ribfs_.size();
    int min_domain_ri = lmopair_to_ribfs_[0].size(), max_domain_ri = 0, total_domain_ri = 0;
    int min_domain_ri_atom = lmopair_to_riatoms_[0].size(), max_domain_ri_atom = 0, total_domain_ri_atom = 0;
    for (size_t ij = 0; ij < n_lmo_pairs; ij++) {
        int pair_domain_size_ri = lmopair_to_ribfs_[ij].size();
        int pair_domain_size_ri_atom = lmopair_to_riatoms_[ij].size();

        total_domain_ri += pair_domain_size_ri;
        total_domain_ri_atom += pair_domain_size_ri_atom;

        min_domain_ri = std::min(min_domain_ri, pair_domain_size_ri);
        min_domain_ri_atom = std::min(min_domain_ri_atom, pair_domain_size_ri_atom);

        max_domain_ri = std::max(max_domain_ri, pair_domain_size_ri);
        max_domain_ri_atom = std::max(max_domain_ri_atom, pair_domain_size_ri_atom);
    }

    outfile->Printf("  \n");
    outfile->Printf("    Auxiliary BFs per Local MO pair:\n");
    outfile->Printf("      Average = %4d AUX BFs (%d atoms)\n", total_domain_ri / n_lmo_pairs,
                    total_domain_ri_atom / n_lmo_pairs);
    outfile->Printf("      Min     = %4d AUX BFs (%d atoms)\n", min_domain_ri, min_domain_ri_atom);
    outfile->Printf("      Max     = %4d AUX BFs (%d atoms)\n", max_domain_ri, max_domain_ri_atom);
}

void DLPNO::print_lmo_pair_domains() {
    int n_lmo_pairs = lmopair_to_lmos_.size();
    int min_domain_lmo = lmopair_to_lmos_[0].size(), max_domain_lmo = 0, total_domain_lmo = 0;
    for (size_t ij = 0; ij < n_lmo_pairs; ij++) {
        int pair_domain_size_lmo = lmopair_to_lmos_[ij].size();
        // int pair_domain_size_atom = lmopair_to_paoatoms_[ij].size();

        total_domain_lmo += pair_domain_size_lmo;
        // total_domain_atom += pair_domain_size_atom;

        min_domain_lmo = std::min(min_domain_lmo, pair_domain_size_lmo);
        // min_domain_atom = std::min(min_domain_atom, pair_domain_size_atom);

        max_domain_lmo = std::max(max_domain_lmo, pair_domain_size_lmo);
        // max_domain_atom = std::max(max_domain_atom, pair_domain_size_atom);
    }

    outfile->Printf("  \n");
    outfile->Printf("    Local MOs per Local MO pair:\n");
    outfile->Printf("      Average = %4d LMOs\n", total_domain_lmo / n_lmo_pairs);
    outfile->Printf("      Min     = %4d LMOs\n", min_domain_lmo);
    outfile->Printf("      Max     = %4d LMOs\n", max_domain_lmo);
}

void DLPNO::print_pao_pair_domains() {
    int n_lmo_pairs = lmopair_to_paos_.size();
    int min_domain_pao = lmopair_to_paos_[0].size(), max_domain_pao = 0, total_domain_pao = 0;
    int min_domain_atom = lmopair_to_paoatoms_[0].size(), max_domain_atom = 0, total_domain_atom = 0;
    for (size_t ij = 0; ij < n_lmo_pairs; ij++) {
        int pair_domain_size_pao = lmopair_to_paos_[ij].size();
        int pair_domain_size_atom = lmopair_to_paoatoms_[ij].size();

        total_domain_pao += pair_domain_size_pao;
        total_domain_atom += pair_domain_size_atom;

        min_domain_pao = std::min(min_domain_pao, pair_domain_size_pao);
        min_domain_atom = std::min(min_domain_atom, pair_domain_size_atom);

        max_domain_pao = std::max(max_domain_pao, pair_domain_size_pao);
        max_domain_atom = std::max(max_domain_atom, pair_domain_size_atom);
    }

    outfile->Printf("  \n");
    outfile->Printf("    Projected AOs per Local MO pair:\n");
    outfile->Printf("      Average = %4d PAOs (%d atoms)\n", total_domain_pao / n_lmo_pairs,
                    total_domain_atom / n_lmo_pairs);
    outfile->Printf("      Min     = %4d PAOs (%d atoms)\n", min_domain_pao, min_domain_atom);
    outfile->Printf("      Max     = %4d PAOs (%d atoms)\n", max_domain_pao, max_domain_atom);
}

double DLPNO::compute_energy() { return 0.0; }

}
}