/*
 * Device-side packing helpers for the CUDA LibXC/cuEST XC path. Arrays
 * reside on the GPU. Each cuEST spin channel stores 1, 4 or 5 values
 * per grid point: density, optional Cartesian gradient and optional tau.
 */

#ifndef PSI4_LIBFOCK_CUEST_XC_GPU_H
#define PSI4_LIBFOCK_CUEST_XC_GPU_H

#include <cstddef>
#include <cuda_runtime_api.h>

namespace psi {

// RKS: convert one spin channel to Libxc's total rho, sigma = |grad rho|² and tau.
cudaError_t cuest_xc_prepare_inputs(std::size_t npoints, std::size_t ncomponents, const double* density,
                                    double* rho, double* gamma, double* tau);

// Spin-polarized inputs in LibXC's interleaved layout: rho[2p+s], sigma[3p+{aa,ab,bb}],
// tau[2p+s], built from cuEST's two point-major spin densities.
cudaError_t cuest_xc_prepare_inputs_polarized(std::size_t npoints, std::size_t ncomponents,
                                              const double* density_a, const double* density_b, double* rho,
                                              double* gamma, double* tau);

// Add one scaled Libxc component to the running energy and derivative sums.
// nrho/ngamma/ntau are components per point: 1/1/1 unpolarized, 2/3/2 polarized.
// Zero means the ansatz does not carry that field.
cudaError_t cuest_xc_accumulate(std::size_t npoints, double scale, bool has_exc, std::size_t nrho,
                                std::size_t ngamma, std::size_t ntau, const double* f, const double* f_rho,
                                const double* f_gamma, const double* f_tau, double* full_f, double* full_f_rho,
                                double* full_f_gamma, double* full_f_tau);

// Blend the RKS potential with its asymptotic model, leaving the XC energy unchanged.
cudaError_t cuest_xc_apply_grac(std::size_t npoints, double alpha, double beta, double shift, const double* rho,
                               const double* gamma, const double* grac_v_rho, double* v_rho, double* v_gamma);

// RKS: turn Libxc derivatives into weighted Cartesian components for cuEST integration.
cudaError_t cuest_xc_pack_potential(std::size_t npoints, std::size_t ncomponents, const double* density,
                                   const double* weights, const double* v_rho, const double* v_gamma,
                                   const double* v_tau, double* potential);

// UKS: produce two weighted potentials, including the mixed derivative with respect to sigma_ab.
cudaError_t cuest_xc_pack_potential_polarized(std::size_t npoints, std::size_t ncomponents, const double* density_a,
                                              const double* density_b, const double* weights, const double* v_rho,
                                              const double* v_gamma, const double* v_tau, double* potential_a,
                                              double* potential_b);

// Doubles of device scratch cuest_xc_reduce_* needs; nvalues is 2 for RKS, 3 for UKS.
std::size_t cuest_xc_reduce_scratch(std::size_t nvalues);

// Quadrature sums done on the device, so only the handful of resulting scalars
// crosses the bus instead of the energy density and the density over the whole
// grid. The reduction runs over a fixed block count and a fixed tree, so a given
// grid gives the same sum every time rather than whatever order atomics landed in.
//
// RKS out: {Exc, integrated density}, with rho spin-summed as prepare_inputs leaves it.
cudaError_t cuest_xc_reduce_rks(std::size_t npoints, const double* weights, const double* full_f, const double* rho,
                                double* scratch, double* out);

// UKS out: {Exc, integrated alpha density, integrated beta density}, rho interleaved as rho[2p+s].
cudaError_t cuest_xc_reduce_uks(std::size_t npoints, const double* weights, const double* full_f, const double* rho,
                                double* scratch, double* out);

// => XC response kernel helpers (see cuest_xc_response_math.h for the algebra) <= //

// y += alpha x on the device.
cudaError_t cuest_xc_response_axpy(std::size_t n, double alpha, const double* x, double* y);

// Adds the number of non-finite entries of values to *count (a device counter).
cudaError_t cuest_xc_response_count_nonfinite(std::size_t n, const double* values, unsigned long long* count);

// Polarized LibXC derivatives at a closed-shell reference -> spin-adapted triplet (A, B, C, S).
// B, C, S and the GGA inputs are unused (and may be null) when gga is false.
cudaError_t cuest_xc_response_project_triplet(std::size_t npoints, bool gga, const double* v2rho2,
                                              const double* v2rhosigma, const double* v2sigma2, const double* vsigma,
                                              double* A, double* B, double* C, double* S);

// RKS singlet/triplet: reference is cuEST's one-spin density, response the signed response
// density, potential the weighted cuEST grid potential.
cudaError_t cuest_xc_response_pack_rks(std::size_t npoints, bool gga, double cutoff, const double* weights,
                                       const double* reference, const double* A, const double* B, const double* C,
                                       const double* S, const double* response, double* potential);

// UKS alpha/beta pair, polarized LibXC derivative layouts.
cudaError_t cuest_xc_response_pack_uks(std::size_t npoints, bool gga, double cutoff, const double* weights,
                                       const double* reference_a, const double* reference_b, const double* v2rho2,
                                       const double* v2rhosigma, const double* v2sigma2, const double* vsigma,
                                       const double* response_a, const double* response_b, double* potential_a,
                                       double* potential_b);

}  // namespace psi

#endif
