// SPDX-License-Identifier: LGPL-3.0-only
// Coulomb integrals of Gaussian shells over two and three centers, and their gradients, on one device.
//
// cuEST differentiates density-fitted energies only through a complete integral plan or through dense orbital
// transformations. The routines here take ranges of the auxiliary basis and a density for the significant orbital
// pairs, so several devices can share the work.
#pragma once

#ifdef USING_cuEST
#include <cuda_runtime.h>
#include <cstddef>
#include <memory>
#include <utility>
#include <vector>

namespace psi {
class BasisSet;

namespace cuest_split {
struct DeviceBuffer;

/// Highest angular momentum of an auxiliary shell, and highest sum for a pair of orbital shells
constexpr int MAX_AUXILIARY_AM = 5, MAX_PAIR_AM = 6;

/// Auxiliary shells with equal angular momentum and contraction. Their functions follow each other.
struct AuxiliaryClass {
    int l, functions, count, primitives;
    int first;                             ///< first function
    size_t shell, primitive;               ///< offsets in the lists
};
/// Orbital shell pairs with equal angular momenta
struct PairClass {
    int l, functions;
    int hermites;                          ///< Hermite functions up to degree l
    size_t pairs, primitives;
    size_t pair, primitive, expansion;     ///< offsets in the lists
};

/// What the devices need to know about the shells
struct IntegralLists {
    /// The auxiliary shells in the given order, which should keep equal shells together
    IntegralLists(const BasisSet& primary, const BasisSet& auxiliary, const std::vector<int>& auxiliary_shells,
                  double threshold);

    int natom, naux = 0;
    std::vector<double> xyz;
    std::vector<AuxiliaryClass> auxiliary;
    std::vector<int> auxiliary_shell;      ///< first function and atom
    std::vector<double> auxiliary_primitive;  ///< exponent and scaled coefficient
    std::vector<int> auxiliary_position;   ///< where each function of the auxiliary basis went

    /// Pairs whose product of primitives exceeds the threshold anywhere. The first shell has the higher angular momentum.
    std::vector<std::pair<int, int>> shell_pairs;
    std::vector<size_t> pair_offset;       ///< first function of each pair, [functions of the first, second shell]
    size_t npair = 0;                      ///< functions of all pairs
    std::vector<PairClass> classes;
    std::vector<int> pair;                 ///< two atoms, first primitive and number of primitives
    std::vector<size_t> sorted_offset;     ///< pair_offset in the order of the classes
    /// Exponent and center of each product of primitives, and the weight of the first atom in the center
    std::vector<double> primitive;
    std::vector<int> primitive_pair;
    /// Hermite expansions of the products, and their derivatives with respect to the distance between the two atoms:
    /// [functions, 4, hermites]
    std::unique_ptr<double[]> expansion;
    size_t expansions = 0;

    static bool supports(const BasisSet& primary, const BasisSet& auxiliary);
};

class DeviceIntegrals {
   public:
    DeviceIntegrals(std::shared_ptr<const IntegralLists> lists, int device, cudaStream_t stream);
    ~DeviceIntegrals();
    DeviceIntegrals(const DeviceIntegrals&) = delete;
    DeviceIntegrals& operator=(const DeviceIntegrals&) = delete;

    // Each function works on the auxiliary functions [first, first + rows), which must begin and end between shells.
    // A nonzero omega selects erf(omega r) / r. Gradients are added to 3 natom doubles on the device.

    /// (P|Q) as [rows, naux]
    void metric(double* integrals, int first, int rows, double omega) const;
    /// sum over P, Q of density[P, Q] (P|Q)^x
    void metric_gradient(double* gradient, const double* density, int first, int rows, double omega) const;
    /// (P|mu nu) as [rows, npair]
    void three_center(double* integrals, int first, int rows) const;
    /// sum over P and pairs of density[P, pair] (P|mu nu)^x
    void three_center_gradient(double* gradient, const double* density, int first, int rows) const;

    /// Pointers and offsets that the kernels receive
    struct View {
        const double *xyz, *auxiliary_primitive, *primitive, *expansion, *boys, *harmonics;
        const int *auxiliary_shell, *pair, *primitive_pair;
        const size_t* pair_offset;
        int auxiliary_shells;
    };

   private:
    std::shared_ptr<const IntegralLists> lists_;
    cudaStream_t stream_;
    double* forces_;                       ///< copies of the forces on the auxiliary shells
    std::vector<DeviceBuffer> buffers_;
    View view_{};
};

/// Functions of a shell as combinations of the monomials x^i y^j z^k: [function, monomial]
std::vector<double> shell_monomials(int l, bool pure);

}  // namespace cuest_split
}  // namespace psi
#endif
