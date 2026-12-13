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

#ifndef FISAPT_H
#define FISAPT_H

#include "psi4/libmints/typedefs.h"
#include "psi4/libmints/basisset.h"
#include "psi4/libmints/wavefunction.h"
#include "psi4/libpsi4util/PsiOutStream.h"

#include <map>
#include <tuple>

namespace psi {

class JK;
class cuESTJK;
class BasisSet;
class DFHelper;
namespace scf { class HF; }

namespace fisapt {

class FISAPT {
   protected:
    // sSAPT0 exchange-scaling
    double sSAPT0_scale_;
    /// Global options object
    Options& options_;
    /// Memory in doubles
    size_t doubles_;
    /// Reference wavefunction
    std::shared_ptr<Wavefunction> reference_;

    /// Monomer SCFs whose Hessians drive coupled F-SAPT induction (SAPT(DFT)); null for the HF product
    std::shared_ptr<scf::HF> cpks_A_, cpks_B_;

    /// Orbital Basis Set (full molecule)
    std::shared_ptr<BasisSet> primary_;
    std::shared_ptr<BasisSet> df_basis_scf_;

    /// Global JK object
    std::shared_ptr<JK> jk_;

    /// Scalar SAPT owns finalization. Fragment tasks only borrow its fitted integrals.
    std::shared_ptr<cuESTJK> fragment_plan_;

    /// Map of scalars
    std::map<std::string, double> scalars_;
    /// Map of vectors
    std::map<std::string, std::shared_ptr<Vector>> vectors_;
    /// Map of matrices
    std::map<std::string, std::shared_ptr<Matrix>> matrices_;

    // Build the ExchInd20 potential in the monomer A ov space
    std::shared_ptr<Matrix> build_exch_ind_pot(std::map<std::string, std::shared_ptr<Matrix>>& vars);
    std::shared_ptr<Matrix> build_exch_ind_pot_par(std::map<std::string, std::shared_ptr<Matrix>>& vars);
    std::shared_ptr<Matrix> build_exch_ind_pot_perp(std::map<std::string, std::shared_ptr<Matrix>>& vars);
    std::shared_ptr<Matrix> build_exch_ind_pot_avg(std::map<std::string, std::shared_ptr<Matrix>>& vars);
    // Build the Ind20 potential in the monomer A ov space
    std::shared_ptr<Matrix> build_ind_pot(std::map<std::string, std::shared_ptr<Matrix>>& vars);

    // DFHelper object
    std::shared_ptr<DFHelper> dfh_;

    /// Helper to drop a matrix to filepath/A->name().dat
    /// Helper to drop a vector to filepath/A->name().dat
    //  drop(<Matrix> or <Vector>, filepath) moved py-side
    /// Helper to extract columns from a matrix
    static std::shared_ptr<Matrix> extract_columns(const std::vector<int>& cols, std::shared_ptr<Matrix> A);

    /// Link types as strings, now reused throghout
    std::vector<std::string> typesL;

   public:
    /// Initialize an FISAPT object with an SCF reference
    FISAPT(std::shared_ptr<Wavefunction> scf);
    FISAPT(std::shared_ptr<Wavefunction> scf, Options& options);
    virtual ~FISAPT();

    /// Gogo!
    //  void compute_energy(); moved py-side

    /// Get Molecule associated with FISAPT
    std::shared_ptr<Molecule> molecule() { return primary_->molecule(); }

    // => FISAPT 0th-Order Wavefunction <= //

    /// Common initialization (bases, orbitals, eigenvalues, etc)
    void common_init();
    /// Print header, bases, sizes, etc
    void print_header();
    /// Localize the active occupied orbitals via IBO2
    void localize();
    /// Partition the nuclei and electrons
    void partition();
    /// Build the overlap integrals S
    void overlap();
    /// Build the kinetic integrals T
    void kinetic();
    /// Build the nuclear potentials V and interaction energies
    void nuclear();
    /// Build the J/K potentials for C, D, and E, reusing the JK object from previous SCF calculation
    void coulomb(std::shared_ptr<JK> jk);
    /// Solve the relaxed SCF equations for A0 and B0
    void scf();
    /// Freeze the core orbitals
    void freeze_core();
    /// Produce unified matrices for A', B', and C'
    void unify();
    /// Produce unified matrices for A', B', and C' part2
    void unify_part2();
    /// Create requested cube files
    void do_cubes();
    /// Plot some analysis files
    void raw_plot(const std::string& filepath);

    // => F-SAPT0 <= //

    /// Localize
    void flocalize();
    bool reuse_sapt_jk(std::shared_ptr<JK> jk);
    /// Electrostatics
    void felst();
    /// Exchange
    void fexch();
    /// Induction
    void find();
    /// Solve coupled F-SAPT induction with these monomers' SCF Hessians
    void set_cpks_monomers(SharedWavefunction A, SharedWavefunction B);
    /// Dispersion
    void fdisp();
    /// Output
    //  fdrop() moved py-side

    // => SAPT0 <= //

    /// Delta HF
    void dHF();
    /// Electrostatics
    void elst();
    /// Exchange
    void exch();
    /// Induction
    void ind();
    /// Print SAPT results
    void print_trailer();

    /// Dispersion
    void disp(std::map<std::string, SharedMatrix> matrix_cache, std::map<std::string, SharedVector> vector_cache,
              bool do_print);
    void sinf_disp(std::map<std::string, SharedMatrix> matrix_cache, std::map<std::string, SharedVector> vector_cache,
                   bool do_print);

    /// Return arrays
    std::map<std::string, double>& scalars() { return scalars_; }
    std::map<std::string, std::shared_ptr<Vector>>& vectors() { return vectors_; }
    std::map<std::string, std::shared_ptr<Matrix>>& matrices() { return matrices_; }

   // Method for updating/setting matrices_
    void set_matrix(std::map<std::string, std::shared_ptr<Matrix>>);
    void set_vector(std::map<std::string, std::shared_ptr<Vector>>);
    void set_scalar(std::map<std::string, double>);
};

class FISAPTSCF {
   protected:
    /// Global options object
    Options& options_;

    /// Global JK object
    std::shared_ptr<JK> jk_;

    /// Map of scalars
    std::map<std::string, double> scalars_;
    /// Map of vectors
    std::map<std::string, std::shared_ptr<Vector>> vectors_;
    /// Map of matrices
    std::map<std::string, std::shared_ptr<Matrix>> matrices_;

    /// Print orbitals
    void print_orbitals(const std::string& header, int start, std::shared_ptr<Vector> eps);

   public:
    FISAPTSCF(std::shared_ptr<JK> jk,     // JK object
              double enuc,                // Nuclear repulsion energy
              std::shared_ptr<Matrix> S,  // Overlap integrals
              std::shared_ptr<Matrix> X,  // Restricted orthogonalization matrix [nbf x nmo]
              std::shared_ptr<Matrix> T,  // Kinetic integrals
              std::shared_ptr<Matrix> V,  // Potential integrals
              std::shared_ptr<Matrix> W,  // External embedding potential
              std::shared_ptr<Matrix> C,  // Guess for occupied orbitals [nbf x nocc]
              Options& options);
    virtual ~FISAPTSCF();

    void compute_energy();

    std::map<std::string, double>& scalars() { return scalars_; }
    std::map<std::string, std::shared_ptr<Vector>>& vectors() { return vectors_; }
    std::map<std::string, std::shared_ptr<Matrix>>& matrices() { return matrices_; }
};

class CPHF_FISAPT {
    friend class FISAPT;

   protected:
    // => Global Data <= //

    // Convergence tolerance
    double delta_;
    // Maximum allowed iterations
    int maxiter_;
    // JK Object
    std::shared_ptr<JK> jk_;

    // Monomer SCFs for the full response Hessian; null uses the gap + 4J - K - K^T product
    std::shared_ptr<scf::HF> monomer_A_, monomer_B_;

    // => Monomer A Problem <= //

    // Perturbation applied to A
    std::shared_ptr<Matrix> w_A_;
    // Response of A
    std::shared_ptr<Matrix> x_A_;
    // Active occ orbital coefficients of A
    std::shared_ptr<Matrix> Cocc_A_;
    // Active vir orbital coefficients of A
    std::shared_ptr<Matrix> Cvir_A_;
    // Active occ orbital eigenvalues of A
    std::shared_ptr<Vector> eps_occ_A_;
    // Active vir orbital eigenvalues of A
    std::shared_ptr<Vector> eps_vir_A_;

    // => Monomer B Problem <= //

    // Perturbation applied to B
    std::shared_ptr<Matrix> w_B_;
    // Response of B
    std::shared_ptr<Matrix> x_B_;
    // Active occ orbital coefficients of B
    std::shared_ptr<Matrix> Cocc_B_;
    // Active vir orbital coefficients of B
    std::shared_ptr<Matrix> Cvir_B_;
    // Active occ orbital eigenvalues of B
    std::shared_ptr<Vector> eps_occ_B_;
    // Active vir orbital eigenvalues of B
    std::shared_ptr<Vector> eps_vir_B_;

    // => Batched problems (compute_cphf_batch) <= //

    // Perturbations applied to A and B, one per source; any number, zero matrices allowed
    std::vector<std::shared_ptr<Matrix>> w_A_batch_, w_B_batch_;
    // Responses, same order as the perturbations
    std::vector<std::shared_ptr<Matrix>> x_A_batch_, x_B_batch_;

    // Form s = H b for every vector in bA (monomer A) and bB (monomer B) with one JK
    // (and one XC-kernel grid pass) per monomer
    void product(const std::vector<std::shared_ptr<Matrix>>& bA, const std::vector<std::shared_ptr<Matrix>>& bB,
                 std::vector<std::shared_ptr<Matrix>>& sA, std::vector<std::shared_ptr<Matrix>>& sB);
    // Apply the denominator from r into z
    void preconditioner(std::shared_ptr<Matrix> r, std::shared_ptr<Matrix> z, std::shared_ptr<Vector> o,
                        std::shared_ptr<Vector> v);

   public:
    CPHF_FISAPT();
    virtual ~CPHF_FISAPT();

    // Solve w_A_ / w_B_ into x_A_ / x_B_
    void compute_cphf();
    // Solve every w_*_batch_ into x_*_batch_; each source runs its own PCG, products are shared
    void compute_cphf_batch();
};

}  // Namespace fisapt


double sapt_nuclear_external_potential_matrix(
    std::shared_ptr<Wavefunction> reference_,
    // std::shared_ptr<Matrix> Enucsp_matrix,
    std::map<std::string, std::shared_ptr<Matrix>>& matrices_,
    Options& options_
);

}  // Namespace psi

#endif
