/* Psi4: Copyright (c) 2007-2026 The Psi4 Developers.
 * SPDX-License-Identifier: LGPL-3.0-only
 */
#ifndef PSI4_LIBISAPOL_EXPLICIT_BASIS_H
#define PSI4_LIBISAPOL_EXPLICIT_BASIS_H
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>
namespace psi {
class Matrix;
namespace isapol {
/// Racah regular real multipoles through rank 4, ordered 00,10,11c,11s,...
std::vector<double> isa_regular_multipoles(int rank, const std::array<double,3>& displacement);
enum class IsaBasisRole { MolecularAux, AtomAux, Shape, Orbital };
enum class IsaBasisRepresentation { Cartesian, Spherical };
/// Zero-based centre; effective coefficients include ALL normalization factors.
struct IsaGaussianShell {
    int centre = 0;
    int l = 0;
    std::vector<double> exponents, coefficients;
};
/// Immutable owned snapshot. Coordinates in bohr; exponents in bohr^-2.
/// Shell order is retained; Cartesian GAMINT / spherical DALTON (p=x,y,z).
class IsaExplicitBasis {
   public:
    IsaExplicitBasis(IsaBasisRole role, IsaBasisRepresentation representation,
                     const std::vector<std::array<double, 3>>& centres,
                     const std::vector<IsaGaussianShell>& shells);
    int nfunction() const { return nfunction_; }
    int ncentre() const { return static_cast<int>(centres_.size()); }
    IsaBasisRole role() const { return role_; }
    std::uint64_t id() const { return id_; }
    /// Fresh shell-order rows: zero-based function offset, function count,
    /// zero-based owning centre, angular momentum. Counts use the declared
    /// representation; no independent caller map or coordinate matching.
    std::vector<std::array<int, 4>> shell_layout() const {
        std::vector<std::array<int, 4>> rows;
        rows.reserve(shells_.size());
        int offset = 0;
        for (const auto& shell : shells_) {
            const int count = shell_size(shell.l, representation_);
            rows.push_back({offset, count, shell.centre, shell.l});
            offset += count;
        }
        return rows;
    }
    /// Signed shell-pair normalized-s surrogate using STORED effective
    /// coefficients, literally as in CamCASP screening_s_ovr. This is not the
    /// physical angular overlap and is not renormalized to unit self-overlap.
    /// Sum signed primitive products first; an ALDA caller skips only when
    /// abs(result) < its declared cutoff (equality retained).
    /// Fresh nshell-by-nshell matrix; max_bytes bounds returned numeric storage,
    /// not caller basis descriptors. Positive budget.
    std::shared_ptr<Matrix> screening_s_overlap(std::size_t max_bytes = 512UL*1024*1024) const;
    /// Co-centred AtomAux/Shape metric, before damping/ridge. No grid exponent cap.
    /// All primitive pairs must be integrable under the selected weighting.
    std::shared_ptr<Matrix> overlap(double w_eps = 0.0, bool s_block_only = true) const;
    std::shared_ptr<Matrix> evaluate(const std::vector<std::array<double, 3>>& points) const;
    std::shared_ptr<Matrix> evaluate_screened(const std::vector<std::array<double, 3>>& points,
                                            const std::vector<int>& sites) const;
    /// Fast exact closed-form real solid harmonics / GAMINT Cartesians for l=0..4.
    static void angular_values(int l, IsaBasisRepresentation rep, double x, double y, double z, double* out);
    /// Compute exp(-alpha * r2[i]) for i=0..n-1 with exact IEEE zero skip (alpha*r2 > 750.0)
    /// and MKL VML_HA|VML_FTZDAZ_OFF when available.
    static void eval_gaussian_exp(int n, double alpha, const double* r2, double* out);
   private:
    friend class IsaAuxCoulomb;
    friend class IsaShapeMap;
    friend class IsaAFitProvider;
    friend class IsaGaussianShape;
    friend class IsaASweep;
    static const std::vector<std::array<int,3>>& cartesian_powers(int l);
    /// Stored functions per shell: (l+1)(l+2)/2 Cartesian, 2l+1 spherical.
    static int shell_size(int l, IsaBasisRepresentation representation);
    IsaBasisRole role_;
    IsaBasisRepresentation representation_;
    std::vector<std::array<double, 3>> centres_;
    std::vector<IsaGaussianShell> shells_;
    int nfunction_ = 0;
    std::uint64_t id_ = 0;
};
} }
#endif
