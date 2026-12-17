/*
 * Bridge between cuEST's grid data and CUDA Libxc's pointwise functional.
 * All array arguments refer to device memory. Each cuEST spin density is
 * point-major: [rho], [rho, dx, dy, dz], or [rho, dx, dy, dz, tau].
 * Libxc uses separate rho, sigma (called gamma here), and tau arrays.
 * LDA omits gamma and tau; GGA omits tau. Omitted fields may be null.
 */

#ifndef PSI4_LIBFOCK_CUEST_XC_GPU_H
#define PSI4_LIBFOCK_CUEST_XC_GPU_H

#include <cstddef>
#include <cuda_runtime_api.h>
#include <memory>

namespace psi {

class SuperFunctional;

// Owned by one VBase, not shared across SCFs. Only the allocation survives
// between calls; the field layout and all values are rebuilt for each grid.
class CuestXCWorkspace {
    std::unique_ptr<double, decltype(&cudaFree)> data_{nullptr, cudaFree};
    std::size_t capacity_ = 0;

   public:
    double* reserve(std::size_t count);
};

struct CuestXCQuadrature {
    double energy;
    double rho_a;
    double rho_b;
};

// Evaluate and sum the functional components, write weighted grid derivatives
// to va/vb for cuEST's AO contraction, and return only the quadrature sums.
// For RKS omit db/vb; both density sums follow RV's total-density convention.
CuestXCQuadrature evaluate_device_xc(CuestXCWorkspace& workspace, SuperFunctional& functional,
                                     std::size_t npoints, std::size_t ncomponents,
                                     const double* weights, const double* da, double* va,
                                     const double* db = nullptr, double* vb = nullptr);

// RKS: convert one spin channel into Libxc's total rho, |grad rho|² and tau.
cudaError_t cuest_xc_prepare_inputs(std::size_t npoints, std::size_t ncomponents, const double* density,
                                    double* rho, double* gamma, double* tau);

// UKS: interleave two spin channels as rho[2p+s], sigma[3p+{aa,ab,bb}]
// and tau[2p+s]. The ab entry is grad rho_a · grad rho_b.
cudaError_t cuest_xc_prepare_inputs_polarized(std::size_t npoints, std::size_t ncomponents,
                                              const double* density_a, const double* density_b, double* rho,
                                              double* gamma, double* tau);

// Add scale times one Libxc component's energy per electron and derivatives
// to the running sums. Skip f for a potential-only component. The numbers
// of values per point are 1/1/1 (RKS) or 2/3/2 (UKS), zero for absent fields.
cudaError_t cuest_xc_accumulate(std::size_t npoints, double scale, bool has_exc, std::size_t nrho,
                                std::size_t ngamma, std::size_t ntau, const double* f, const double* f_rho,
                                const double* f_gamma, const double* f_tau, double* full_f, double* full_f_rho,
                                double* full_f_gamma, double* full_f_tau);

// RKS: apply weights and convert dE/dsigma to Cartesian gradient derivatives
// using the original one-spin density. Output has the cuEST layout.
cudaError_t cuest_xc_pack_potential(std::size_t npoints, std::size_t ncomponents, const double* density,
                                   const double* weights, const double* v_rho, const double* v_gamma,
                                   const double* v_tau, double* potential);

// UKS: include the shared sigma_ab derivative in both spin potentials.
// Each weighted output is ready for one cuEST AO contraction.
cudaError_t cuest_xc_pack_potential_polarized(std::size_t npoints, std::size_t ncomponents, const double* density_a,
                                              const double* density_b, const double* weights, const double* v_rho,
                                              const double* v_gamma, const double* v_tau, double* potential_a,
                                              double* potential_b);

// Number of doubles (not bytes) required for the per-block partial sums.
// Pass nvalues = 2 for RKS or 3 for UKS.
std::size_t cuest_xc_reduce_scratch(std::size_t nvalues);

// RKS: integrate full_f (energy per electron) against the spin-summed rho.
// Write {sum(w * rho * full_f), sum(w * rho)} to the device output.
cudaError_t cuest_xc_reduce_rks(std::size_t npoints, const double* weights, const double* full_f, const double* rho,
                                double* scratch, double* out);

// UKS: integrate full_f against rho_a + rho_b but count each spin separately.
// Write {Exc, integrated alpha density, integrated beta density} to the device output.
cudaError_t cuest_xc_reduce_uks(std::size_t npoints, const double* weights, const double* full_f, const double* rho,
                                double* scratch, double* out);

}  // namespace psi

#endif
