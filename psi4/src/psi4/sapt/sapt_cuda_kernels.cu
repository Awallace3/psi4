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

#include "sapt_cuda_kernels.h"

#include "psi4/libpsi4util/exception.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

#include "sapt_cuda_kernels_impl.cuh"

namespace psi {
namespace sapt {
namespace cuda_kernels {
namespace {

using LauncherFn = void (*)(unsigned int, unsigned int, cudaStream_t, const std::vector<KernelArg>&);

void check_arity(const char* name, const std::vector<KernelArg>& args, std::size_t expected) {
    if (args.size() != expected) {
        throw PSIEXCEPTION(std::string("SAPT CUDA kernel '") + name + "' expects " + std::to_string(expected) +
                           " arguments, got " + std::to_string(args.size()));
    }
}

template <typename Ptr>
Ptr ptr_arg(const char* name, const std::vector<KernelArg>& args, std::size_t index) {
    if (args[index].kind != KernelArg::Kind::Pointer) {
        throw PSIEXCEPTION(std::string("SAPT CUDA kernel '") + name + "' argument " + std::to_string(index) +
                           " must be a device pointer");
    }
    return reinterpret_cast<Ptr>(static_cast<std::uintptr_t>(args[index].ptr_value));
}

long long i64_arg(const char* name, const std::vector<KernelArg>& args, std::size_t index) {
    if (args[index].kind != KernelArg::Kind::Int64 && args[index].kind != KernelArg::Kind::Int32) {
        throw PSIEXCEPTION(std::string("SAPT CUDA kernel '") + name + "' argument " + std::to_string(index) +
                           " must be an integer scalar");
    }
    return static_cast<long long>(args[index].int_value);
}

int i32_arg(const char* name, const std::vector<KernelArg>& args, std::size_t index) {
    if (args[index].kind != KernelArg::Kind::Int32 && args[index].kind != KernelArg::Kind::Int64) {
        throw PSIEXCEPTION(std::string("SAPT CUDA kernel '") + name + "' argument " + std::to_string(index) +
                           " must be an int/bool scalar");
    }
    const std::int64_t val = args[index].int_value;
    if (val < std::numeric_limits<int>::min() || val > std::numeric_limits<int>::max()) {
        throw PSIEXCEPTION(std::string("SAPT CUDA kernel '") + name + "' argument " + std::to_string(index) +
                           " overflows 32-bit int");
    }
    return static_cast<int>(val);
}

const std::unordered_map<std::string, LauncherFn>& registry() {
    static const std::unordered_map<std::string, LauncherFn> table = {
        {"fragment_scale_factor",
         [](unsigned int g, unsigned int b, cudaStream_t s, const std::vector<KernelArg>& a) {
             check_arity("fragment_scale_factor", a, 5);
             fragment_scale_factor<<<dim3(g), dim3(b), 0, s>>>(
                 i64_arg("fragment_scale_factor", a, 0),
                 ptr_arg<const double*>("fragment_scale_factor", a, 1),
                 ptr_arg<const double*>("fragment_scale_factor", a, 2),
                 ptr_arg<double*>("fragment_scale_factor", a, 3),
                 ptr_arg<double*>("fragment_scale_factor", a, 4));
         }},
        {"apply_fragment_scale",
         [](unsigned int g, unsigned int b, cudaStream_t s, const std::vector<KernelArg>& a) {
             check_arity("apply_fragment_scale", a, 4);
             apply_fragment_scale<<<dim3(g), dim3(b), 0, s>>>(
                 i64_arg("apply_fragment_scale", a, 0),
                 ptr_arg<const double*>("apply_fragment_scale", a, 1),
                 ptr_arg<const double*>("apply_fragment_scale", a, 2),
                 ptr_arg<double*>("apply_fragment_scale", a, 3));
         }},
        {"set_identity",
         [](unsigned int g, unsigned int b, cudaStream_t s, const std::vector<KernelArg>& a) {
             check_arity("set_identity", a, 2);
             set_identity<<<dim3(g), dim3(b), 0, s>>>(
                 i64_arg("set_identity", a, 0),
                 ptr_arg<double*>("set_identity", a, 1));
         }},
        {"ibo_objective",
         [](unsigned int g, unsigned int b, cudaStream_t s, const std::vector<KernelArg>& a) {
             check_arity("ibo_objective", a, 7);
             ibo_objective<<<dim3(g), dim3(b), 0, s>>>(
                 i64_arg("ibo_objective", a, 0),
                 i64_arg("ibo_objective", a, 1),
                 i64_arg("ibo_objective", a, 2),
                 i64_arg("ibo_objective", a, 3),
                 ptr_arg<const long long*>("ibo_objective", a, 4),
                 ptr_arg<const double*>("ibo_objective", a, 5),
                 ptr_arg<double*>("ibo_objective", a, 6));
         }},
        {"ibo_pair",
         [](unsigned int g, unsigned int b, cudaStream_t s, const std::vector<KernelArg>& a) {
             check_arity("ibo_pair", a, 10);
             ibo_pair<<<dim3(g), dim3(b), 0, s>>>(
                 i64_arg("ibo_pair", a, 0),
                 i64_arg("ibo_pair", a, 1),
                 i64_arg("ibo_pair", a, 2),
                 i64_arg("ibo_pair", a, 3),
                 i64_arg("ibo_pair", a, 4),
                 i64_arg("ibo_pair", a, 5),
                 ptr_arg<const long long*>("ibo_pair", a, 6),
                 ptr_arg<double*>("ibo_pair", a, 7),
                 ptr_arg<double*>("ibo_pair", a, 8),
                 ptr_arg<double*>("ibo_pair", a, 9));
         }},
        {"ibo_sweep",
         [](unsigned int g, unsigned int b, cudaStream_t s, const std::vector<KernelArg>& a) {
             check_arity("ibo_sweep", a, 9);
             ibo_sweep<<<dim3(g), dim3(b), 0, s>>>(
                 i64_arg("ibo_sweep", a, 0),
                 i64_arg("ibo_sweep", a, 1),
                 i64_arg("ibo_sweep", a, 2),
                 i64_arg("ibo_sweep", a, 3),
                 i64_arg("ibo_sweep", a, 4),
                 ptr_arg<const long long*>("ibo_sweep", a, 5),
                 ptr_arg<double*>("ibo_sweep", a, 6),
                 ptr_arg<double*>("ibo_sweep", a, 7),
                 ptr_arg<double*>("ibo_sweep", a, 8));
         }},
        {"ibo_sweep_finish",
         [](unsigned int g, unsigned int b, cudaStream_t s, const std::vector<KernelArg>& a) {
             check_arity("ibo_sweep_finish", a, 3);
             ibo_sweep_finish<<<dim3(g), dim3(b), 0, s>>>(
                 ptr_arg<const double*>("ibo_sweep_finish", a, 0),
                 ptr_arg<double*>("ibo_sweep_finish", a, 1),
                 ptr_arg<double*>("ibo_sweep_finish", a, 2));
         }},
        {"ibo_fock_diagonal",
         [](unsigned int g, unsigned int b, cudaStream_t s, const std::vector<KernelArg>& a) {
             check_arity("ibo_fock_diagonal", a, 4);
             ibo_fock_diagonal<<<dim3(g), dim3(b), 0, s>>>(
                 i64_arg("ibo_fock_diagonal", a, 0),
                 ptr_arg<const double*>("ibo_fock_diagonal", a, 1),
                 ptr_arg<const double*>("ibo_fock_diagonal", a, 2),
                 ptr_arg<double*>("ibo_fock_diagonal", a, 3));
         }},
        {"ibo_permutation",
         [](unsigned int g, unsigned int b, cudaStream_t s, const std::vector<KernelArg>& a) {
             check_arity("ibo_permutation", a, 4);
             ibo_permutation<<<dim3(g), dim3(b), 0, s>>>(
                 i64_arg("ibo_permutation", a, 0),
                 i64_arg("ibo_permutation", a, 1),
                 ptr_arg<const double*>("ibo_permutation", a, 2),
                 ptr_arg<double*>("ibo_permutation", a, 3));
         }},
        {"ibo_charges",
         [](unsigned int g, unsigned int b, cudaStream_t s, const std::vector<KernelArg>& a) {
             check_arity("ibo_charges", a, 6);
             ibo_charges<<<dim3(g), dim3(b), 0, s>>>(
                 i64_arg("ibo_charges", a, 0),
                 i64_arg("ibo_charges", a, 1),
                 i64_arg("ibo_charges", a, 2),
                 ptr_arg<const long long*>("ibo_charges", a, 3),
                 ptr_arg<const double*>("ibo_charges", a, 4),
                 ptr_arg<double*>("ibo_charges", a, 5));
         }},
        {"ibo_population_error",
         [](unsigned int g, unsigned int b, cudaStream_t s, const std::vector<KernelArg>& a) {
             check_arity("ibo_population_error", a, 4);
             ibo_population_error<<<dim3(g), dim3(b), 0, s>>>(
                 i64_arg("ibo_population_error", a, 0),
                 i64_arg("ibo_population_error", a, 1),
                 ptr_arg<const double*>("ibo_population_error", a, 2),
                 ptr_arg<double*>("ibo_population_error", a, 3));
         }},
        {"gather_indexed_matrix",
         [](unsigned int g, unsigned int b, cudaStream_t s, const std::vector<KernelArg>& a) {
             check_arity("gather_indexed_matrix", a, 7);
             gather_indexed_matrix<<<dim3(g), dim3(b), 0, s>>>(
                 i64_arg("gather_indexed_matrix", a, 0),
                 i64_arg("gather_indexed_matrix", a, 1),
                 i64_arg("gather_indexed_matrix", a, 2),
                 ptr_arg<const long long*>("gather_indexed_matrix", a, 3),
                 ptr_arg<const long long*>("gather_indexed_matrix", a, 4),
                 ptr_arg<const double*>("gather_indexed_matrix", a, 5),
                 ptr_arg<double*>("gather_indexed_matrix", a, 6));
         }},
        {"inverse_sqrt_weights",
         [](unsigned int g, unsigned int b, cudaStream_t s, const std::vector<KernelArg>& a) {
             check_arity("inverse_sqrt_weights", a, 5);
             inverse_sqrt_weights<<<dim3(g), dim3(b), 0, s>>>(
                 i64_arg("inverse_sqrt_weights", a, 0),
                 ptr_arg<const double*>("inverse_sqrt_weights", a, 1),
                 ptr_arg<const double*>("inverse_sqrt_weights", a, 2),
                 ptr_arg<double*>("inverse_sqrt_weights", a, 3),
                 ptr_arg<double*>("inverse_sqrt_weights", a, 4));
         }},
        {"scale_eigenvector_rows",
         [](unsigned int g, unsigned int b, cudaStream_t s, const std::vector<KernelArg>& a) {
             check_arity("scale_eigenvector_rows", a, 4);
             scale_eigenvector_rows<<<dim3(g), dim3(b), 0, s>>>(
                 i64_arg("scale_eigenvector_rows", a, 0),
                 ptr_arg<const double*>("scale_eigenvector_rows", a, 1),
                 ptr_arg<const double*>("scale_eigenvector_rows", a, 2),
                 ptr_arg<double*>("scale_eigenvector_rows", a, 3));
         }},
        {"rhf_response_product",
         [](unsigned int g, unsigned int b, cudaStream_t s, const std::vector<KernelArg>& a) {
             check_arity("rhf_response_product", a, 11);
             rhf_response_product<<<dim3(g), dim3(b), 0, s>>>(
                 i64_arg("rhf_response_product", a, 0),
                 i64_arg("rhf_response_product", a, 1),
                 i64_arg("rhf_response_product", a, 2),
                 ptr_arg<const double*>("rhf_response_product", a, 3),
                 ptr_arg<const double*>("rhf_response_product", a, 4),
                 ptr_arg<const double*>("rhf_response_product", a, 5),
                 ptr_arg<const double*>("rhf_response_product", a, 6),
                 ptr_arg<const double*>("rhf_response_product", a, 7),
                 ptr_arg<const double*>("rhf_response_product", a, 8),
                 ptr_arg<const double*>("rhf_response_product", a, 9),
                 ptr_arg<double*>("rhf_response_product", a, 10));
         }},
        {"response_accumulate_exchange",
         [](unsigned int g, unsigned int b, cudaStream_t s, const std::vector<KernelArg>& a) {
             check_arity("response_accumulate_exchange", a, 5);
             response_accumulate_exchange<<<dim3(g), dim3(b), 0, s>>>(
                 i64_arg("response_accumulate_exchange", a, 0),
                 i64_arg("response_accumulate_exchange", a, 1),
                 ptr_arg<const double*>("response_accumulate_exchange", a, 2),
                 ptr_arg<const double*>("response_accumulate_exchange", a, 3),
                 ptr_arg<double*>("response_accumulate_exchange", a, 4));
         }},
        {"response_finish",
         [](unsigned int g, unsigned int b, cudaStream_t s, const std::vector<KernelArg>& a) {
             check_arity("response_finish", a, 8);
             response_finish<<<dim3(g), dim3(b), 0, s>>>(
                 i64_arg("response_finish", a, 0),
                 i64_arg("response_finish", a, 1),
                 ptr_arg<const double*>("response_finish", a, 2),
                 ptr_arg<const double*>("response_finish", a, 3),
                 ptr_arg<const double*>("response_finish", a, 4),
                 ptr_arg<const double*>("response_finish", a, 5),
                 ptr_arg<const double*>("response_finish", a, 6),
                 ptr_arg<double*>("response_finish", a, 7));
         }},
        {"response_dot",
         [](unsigned int g, unsigned int b, cudaStream_t s, const std::vector<KernelArg>& a) {
             check_arity("response_dot", a, 4);
             response_dot<<<dim3(g), dim3(b), 0, s>>>(
                 i64_arg("response_dot", a, 0),
                 ptr_arg<const double*>("response_dot", a, 1),
                 ptr_arg<const double*>("response_dot", a, 2),
                 ptr_arg<double*>("response_dot", a, 3));
         }},
        {"response_precondition",
         [](unsigned int g, unsigned int b, cudaStream_t s, const std::vector<KernelArg>& a) {
             check_arity("response_precondition", a, 6);
             response_precondition<<<dim3(g), dim3(b), 0, s>>>(
                 i64_arg("response_precondition", a, 0),
                 i64_arg("response_precondition", a, 1),
                 ptr_arg<const double*>("response_precondition", a, 2),
                 ptr_arg<const double*>("response_precondition", a, 3),
                 ptr_arg<const double*>("response_precondition", a, 4),
                 ptr_arg<double*>("response_precondition", a, 5));
         }},
        {"response_step",
         [](unsigned int g, unsigned int b, cudaStream_t s, const std::vector<KernelArg>& a) {
             check_arity("response_step", a, 7);
             response_step<<<dim3(g), dim3(b), 0, s>>>(
                 i64_arg("response_step", a, 0),
                 ptr_arg<const double*>("response_step", a, 1),
                 ptr_arg<const double*>("response_step", a, 2),
                 ptr_arg<const double*>("response_step", a, 3),
                 ptr_arg<const double*>("response_step", a, 4),
                 ptr_arg<double*>("response_step", a, 5),
                 ptr_arg<double*>("response_step", a, 6));
         }},
        {"response_direction",
         [](unsigned int g, unsigned int b, cudaStream_t s, const std::vector<KernelArg>& a) {
             check_arity("response_direction", a, 5);
             response_direction<<<dim3(g), dim3(b), 0, s>>>(
                 i64_arg("response_direction", a, 0),
                 ptr_arg<const double*>("response_direction", a, 1),
                 ptr_arg<const double*>("response_direction", a, 2),
                 ptr_arg<const double*>("response_direction", a, 3),
                 ptr_arg<double*>("response_direction", a, 4));
         }},
        {"response_metrics",
         [](unsigned int g, unsigned int b, cudaStream_t s, const std::vector<KernelArg>& a) {
             check_arity("response_metrics", a, 4);
             response_metrics<<<dim3(g), dim3(b), 0, s>>>(
                 ptr_arg<const double*>("response_metrics", a, 0),
                 ptr_arg<const double*>("response_metrics", a, 1),
                 ptr_arg<const double*>("response_metrics", a, 2),
                 ptr_arg<double*>("response_metrics", a, 3));
         }},
        {"trace_factors",
         [](unsigned int g, unsigned int b, cudaStream_t s, const std::vector<KernelArg>& a) {
             check_arity("trace_factors", a, 4);
             trace_factors<<<dim3(g), dim3(b), 0, s>>>(
                 i64_arg("trace_factors", a, 0),
                 i64_arg("trace_factors", a, 1),
                 ptr_arg<const double*>("trace_factors", a, 2),
                 ptr_arg<double*>("trace_factors", a, 3));
         }},
        {"single_gap_error",
         [](unsigned int g, unsigned int b, cudaStream_t s, const std::vector<KernelArg>& a) {
             check_arity("single_gap_error", a, 5);
             single_gap_error<<<dim3(g), dim3(b), 0, s>>>(
                 i64_arg("single_gap_error", a, 0),
                 i64_arg("single_gap_error", a, 1),
                 ptr_arg<const double*>("single_gap_error", a, 2),
                 ptr_arg<const double*>("single_gap_error", a, 3),
                 ptr_arg<double*>("single_gap_error", a, 4));
         }},
        {"make_single_amplitudes",
         [](unsigned int g, unsigned int b, cudaStream_t s, const std::vector<KernelArg>& a) {
             check_arity("make_single_amplitudes", a, 6);
             make_single_amplitudes<<<dim3(g), dim3(b), 0, s>>>(
                 i64_arg("make_single_amplitudes", a, 0),
                 i64_arg("make_single_amplitudes", a, 1),
                 ptr_arg<const double*>("make_single_amplitudes", a, 2),
                 ptr_arg<const double*>("make_single_amplitudes", a, 3),
                 ptr_arg<const double*>("make_single_amplitudes", a, 4),
                 ptr_arg<double*>("make_single_amplitudes", a, 5));
         }},
        {"reduce_induction_source",
         [](unsigned int g, unsigned int b, cudaStream_t s, const std::vector<KernelArg>& a) {
             check_arity("reduce_induction_source", a, 9);
             reduce_induction_source<<<dim3(g), dim3(b), 0, s>>>(
                 i64_arg("reduce_induction_source", a, 0),
                 i64_arg("reduce_induction_source", a, 1),
                 i64_arg("reduce_induction_source", a, 2),
                 i64_arg("reduce_induction_source", a, 3),
                 ptr_arg<const double*>("reduce_induction_source", a, 4),
                 ptr_arg<const double*>("reduce_induction_source", a, 5),
                 ptr_arg<const double*>("reduce_induction_source", a, 6),
                 ptr_arg<double*>("reduce_induction_source", a, 7),
                 ptr_arg<double*>("reduce_induction_source", a, 8));
         }},
        {"reduce_fragment_exchange",
         [](unsigned int g, unsigned int b, cudaStream_t s, const std::vector<KernelArg>& a) {
             check_arity("reduce_fragment_exchange", a, 10);
             reduce_fragment_exchange<<<dim3(g), dim3(b), 0, s>>>(
                 i64_arg("reduce_fragment_exchange", a, 0),
                 i64_arg("reduce_fragment_exchange", a, 1),
                 i64_arg("reduce_fragment_exchange", a, 2),
                 ptr_arg<const double*>("reduce_fragment_exchange", a, 3),
                 ptr_arg<const double*>("reduce_fragment_exchange", a, 4),
                 ptr_arg<const double*>("reduce_fragment_exchange", a, 5),
                 ptr_arg<const double*>("reduce_fragment_exchange", a, 6),
                 ptr_arg<const double*>("reduce_fragment_exchange", a, 7),
                 ptr_arg<const double*>("reduce_fragment_exchange", a, 8),
                 ptr_arg<double*>("reduce_fragment_exchange", a, 9));
         }},
        {"diagonal_factors",
         [](unsigned int g, unsigned int b, cudaStream_t s, const std::vector<KernelArg>& a) {
             check_arity("diagonal_factors", a, 4);
             diagonal_factors<<<dim3(g), dim3(b), 0, s>>>(
                 i64_arg("diagonal_factors", a, 0),
                 i64_arg("diagonal_factors", a, 1),
                 ptr_arg<const double*>("diagonal_factors", a, 2),
                 ptr_arg<double*>("diagonal_factors", a, 3));
         }},
        {"scatter_matrix",
         [](unsigned int g, unsigned int b, cudaStream_t s, const std::vector<KernelArg>& a) {
             check_arity("scatter_matrix", a, 8);
             scatter_matrix<<<dim3(g), dim3(b), 0, s>>>(
                 i64_arg("scatter_matrix", a, 0),
                 i64_arg("scatter_matrix", a, 1),
                 i64_arg("scatter_matrix", a, 2),
                 i64_arg("scatter_matrix", a, 3),
                 i64_arg("scatter_matrix", a, 4),
                 i64_arg("scatter_matrix", a, 5),
                 ptr_arg<const double*>("scatter_matrix", a, 6),
                 ptr_arg<double*>("scatter_matrix", a, 7));
         }},
        {"fragment_charge_mask_error",
         [](unsigned int g, unsigned int b, cudaStream_t s, const std::vector<KernelArg>& a) {
             check_arity("fragment_charge_mask_error", a, 5);
             fragment_charge_mask_error<<<dim3(g), dim3(b), 0, s>>>(
                 i64_arg("fragment_charge_mask_error", a, 0),
                 ptr_arg<const double*>("fragment_charge_mask_error", a, 1),
                 ptr_arg<const double*>("fragment_charge_mask_error", a, 2),
                 ptr_arg<const double*>("fragment_charge_mask_error", a, 3),
                 ptr_arg<double*>("fragment_charge_mask_error", a, 4));
         }},
        {"fragment_nuclear",
         [](unsigned int g, unsigned int b, cudaStream_t s, const std::vector<KernelArg>& a) {
             check_arity("fragment_nuclear", a, 5);
             fragment_nuclear<<<dim3(g), dim3(b), 0, s>>>(
                 i64_arg("fragment_nuclear", a, 0),
                 ptr_arg<const double*>("fragment_nuclear", a, 1),
                 ptr_arg<const double*>("fragment_nuclear", a, 2),
                 ptr_arg<const double*>("fragment_nuclear", a, 3),
                 ptr_arg<double*>("fragment_nuclear", a, 4));
         }},
        {"reduce_values",
         [](unsigned int g, unsigned int b, cudaStream_t s, const std::vector<KernelArg>& a) {
             check_arity("reduce_values", a, 3);
             reduce_values<<<dim3(g), dim3(b), 0, s>>>(
                 i64_arg("reduce_values", a, 0),
                 ptr_arg<const double*>("reduce_values", a, 1),
                 ptr_arg<double*>("reduce_values", a, 2));
         }},
        {"permute_occupied_a",
         [](unsigned int g, unsigned int b, cudaStream_t s, const std::vector<KernelArg>& a) {
             check_arity("permute_occupied_a", a, 7);
             permute_occupied_a<<<dim3(g), dim3(b), 0, s>>>(
                 i64_arg("permute_occupied_a", a, 0),
                 i64_arg("permute_occupied_a", a, 1),
                 i64_arg("permute_occupied_a", a, 2),
                 i64_arg("permute_occupied_a", a, 3),
                 i32_arg("permute_occupied_a", a, 4),
                 ptr_arg<const double*>("permute_occupied_a", a, 5),
                 ptr_arg<double*>("permute_occupied_a", a, 6));
         }},
        {"make_amplitudes",
         [](unsigned int g, unsigned int b, cudaStream_t s, const std::vector<KernelArg>& a) {
             check_arity("make_amplitudes", a, 12);
             make_amplitudes<<<dim3(g), dim3(b), 0, s>>>(
                 i64_arg("make_amplitudes", a, 0),
                 i64_arg("make_amplitudes", a, 1),
                 i64_arg("make_amplitudes", a, 2),
                 i64_arg("make_amplitudes", a, 3),
                 i64_arg("make_amplitudes", a, 4),
                 i64_arg("make_amplitudes", a, 5),
                 ptr_arg<const double*>("make_amplitudes", a, 6),
                 ptr_arg<const double*>("make_amplitudes", a, 7),
                 ptr_arg<const double*>("make_amplitudes", a, 8),
                 ptr_arg<const double*>("make_amplitudes", a, 9),
                 ptr_arg<const double*>("make_amplitudes", a, 10),
                 ptr_arg<double*>("make_amplitudes", a, 11));
         }},
        {"rotation_error",
         [](unsigned int g, unsigned int b, cudaStream_t s, const std::vector<KernelArg>& a) {
             check_arity("rotation_error", a, 3);
             rotation_error<<<dim3(g), dim3(b), 0, s>>>(
                 i64_arg("rotation_error", a, 0),
                 ptr_arg<const double*>("rotation_error", a, 1),
                 ptr_arg<double*>("rotation_error", a, 2));
         }},
        {"reduce_localized_dispersion",
         [](unsigned int g, unsigned int b, cudaStream_t s, const std::vector<KernelArg>& a) {
             check_arity("reduce_localized_dispersion", a, 10);
             reduce_localized_dispersion<<<dim3(g), dim3(b), 0, s>>>(
                 i64_arg("reduce_localized_dispersion", a, 0),
                 i64_arg("reduce_localized_dispersion", a, 1),
                 i64_arg("reduce_localized_dispersion", a, 2),
                 i64_arg("reduce_localized_dispersion", a, 3),
                 ptr_arg<const double*>("reduce_localized_dispersion", a, 4),
                 ptr_arg<const double*>("reduce_localized_dispersion", a, 5),
                 ptr_arg<const double*>("reduce_localized_dispersion", a, 6),
                 ptr_arg<const double*>("reduce_localized_dispersion", a, 7),
                 ptr_arg<double*>("reduce_localized_dispersion", a, 8),
                 ptr_arg<double*>("reduce_localized_dispersion", a, 9));
         }},
        {"fill_active_rotation",
         [](unsigned int g, unsigned int b, cudaStream_t s, const std::vector<KernelArg>& a) {
             check_arity("fill_active_rotation", a, 5);
             fill_active_rotation<<<dim3(g), dim3(b), 0, s>>>(
                 i64_arg("fill_active_rotation", a, 0),
                 i64_arg("fill_active_rotation", a, 1),
                 i64_arg("fill_active_rotation", a, 2),
                 ptr_arg<const double*>("fill_active_rotation", a, 3),
                 ptr_arg<double*>("fill_active_rotation", a, 4));
         }},
        {"pack_factors",
         [](unsigned int g, unsigned int b, cudaStream_t s, const std::vector<KernelArg>& a) {
             check_arity("pack_factors", a, 11);
             pack_factors<<<dim3(g), dim3(b), 0, s>>>(
                 i64_arg("pack_factors", a, 0),
                 i64_arg("pack_factors", a, 1),
                 i64_arg("pack_factors", a, 2),
                 i32_arg("pack_factors", a, 3),
                 ptr_arg<const double*>("pack_factors", a, 4),
                 ptr_arg<const double*>("pack_factors", a, 5),
                 ptr_arg<const double*>("pack_factors", a, 6),
                 ptr_arg<const double*>("pack_factors", a, 7),
                 ptr_arg<const double*>("pack_factors", a, 8),
                 ptr_arg<const double*>("pack_factors", a, 9),
                 ptr_arg<double*>("pack_factors", a, 10));
         }},
        {"matrix_error",
         [](unsigned int g, unsigned int b, cudaStream_t s, const std::vector<KernelArg>& a) {
             check_arity("matrix_error", a, 3);
             matrix_error<<<dim3(g), dim3(b), 0, s>>>(
                 i64_arg("matrix_error", a, 0),
                 ptr_arg<const double*>("matrix_error", a, 1),
                 ptr_arg<double*>("matrix_error", a, 2));
         }},
        {"transpose_factor_slab",
         [](unsigned int g, unsigned int b, cudaStream_t s, const std::vector<KernelArg>& a) {
             check_arity("transpose_factor_slab", a, 10);
             transpose_factor_slab<<<dim3(g), dim3(b), 0, s>>>(
                 i64_arg("transpose_factor_slab", a, 0),
                 i64_arg("transpose_factor_slab", a, 1),
                 i64_arg("transpose_factor_slab", a, 2),
                 i64_arg("transpose_factor_slab", a, 3),
                 i64_arg("transpose_factor_slab", a, 4),
                 i64_arg("transpose_factor_slab", a, 5),
                 i64_arg("transpose_factor_slab", a, 6),
                 i64_arg("transpose_factor_slab", a, 7),
                 ptr_arg<const double*>("transpose_factor_slab", a, 8),
                 ptr_arg<double*>("transpose_factor_slab", a, 9));
         }},
        {"pack_factor_tails",
         [](unsigned int g, unsigned int b, cudaStream_t s, const std::vector<KernelArg>& a) {
             check_arity("pack_factor_tails", a, 8);
             pack_factor_tails<<<dim3(g), dim3(b), 0, s>>>(
                 i64_arg("pack_factor_tails", a, 0),
                 i64_arg("pack_factor_tails", a, 1),
                 i64_arg("pack_factor_tails", a, 2),
                 i64_arg("pack_factor_tails", a, 3),
                 i64_arg("pack_factor_tails", a, 4),
                 ptr_arg<const double*>("pack_factor_tails", a, 5),
                 ptr_arg<const double*>("pack_factor_tails", a, 6),
                 ptr_arg<double*>("pack_factor_tails", a, 7));
         }},
        {"concat_columns",
         [](unsigned int g, unsigned int b, cudaStream_t s, const std::vector<KernelArg>& a) {
             check_arity("concat_columns", a, 6);
             concat_columns<<<dim3(g), dim3(b), 0, s>>>(
                 i64_arg("concat_columns", a, 0),
                 i64_arg("concat_columns", a, 1),
                 i64_arg("concat_columns", a, 2),
                 ptr_arg<const double*>("concat_columns", a, 3),
                 ptr_arg<const double*>("concat_columns", a, 4),
                 ptr_arg<double*>("concat_columns", a, 5));
         }},
        {"matrix_window",
         [](unsigned int g, unsigned int b, cudaStream_t s, const std::vector<KernelArg>& a) {
             check_arity("matrix_window", a, 7);
             matrix_window<<<dim3(g), dim3(b), 0, s>>>(
                 i64_arg("matrix_window", a, 0),
                 i64_arg("matrix_window", a, 1),
                 i64_arg("matrix_window", a, 2),
                 i64_arg("matrix_window", a, 3),
                 i32_arg("matrix_window", a, 4),
                 ptr_arg<const double*>("matrix_window", a, 5),
                 ptr_arg<double*>("matrix_window", a, 6));
         }},
        {"linear_combination",
         [](unsigned int g, unsigned int b, cudaStream_t s, const std::vector<KernelArg>& a) {
             check_arity("linear_combination", a, 6);
             linear_combination<<<dim3(g), dim3(b), 0, s>>>(
                 i64_arg("linear_combination", a, 0),
                 i64_arg("linear_combination", a, 1),
                 i64_arg("linear_combination", a, 2),
                 ptr_arg<const double*>("linear_combination", a, 3),
                 ptr_arg<const double*>("linear_combination", a, 4),
                 ptr_arg<double*>("linear_combination", a, 5));
         }},
        {"reduce_components",
         [](unsigned int g, unsigned int b, cudaStream_t s, const std::vector<KernelArg>& a) {
             check_arity("reduce_components", a, 4);
             reduce_components<<<dim3(g), dim3(b), 0, s>>>(
                 i64_arg("reduce_components", a, 0),
                 ptr_arg<const double*>("reduce_components", a, 1),
                 ptr_arg<const double*>("reduce_components", a, 2),
                 ptr_arg<double*>("reduce_components", a, 3));
         }},
        {"reduce_dispersion",
         [](unsigned int g, unsigned int b, cudaStream_t s, const std::vector<KernelArg>& a) {
             check_arity("reduce_dispersion", a, 15);
             reduce_dispersion<<<dim3(g), dim3(b), 0, s>>>(
                 i64_arg("reduce_dispersion", a, 0),
                 i64_arg("reduce_dispersion", a, 1),
                 i64_arg("reduce_dispersion", a, 2),
                 i64_arg("reduce_dispersion", a, 3),
                 i64_arg("reduce_dispersion", a, 4),
                 i64_arg("reduce_dispersion", a, 5),
                 ptr_arg<const double*>("reduce_dispersion", a, 6),
                 ptr_arg<const double*>("reduce_dispersion", a, 7),
                 ptr_arg<const double*>("reduce_dispersion", a, 8),
                 ptr_arg<const double*>("reduce_dispersion", a, 9),
                 ptr_arg<const double*>("reduce_dispersion", a, 10),
                 ptr_arg<const double*>("reduce_dispersion", a, 11),
                 ptr_arg<const double*>("reduce_dispersion", a, 12),
                 ptr_arg<double*>("reduce_dispersion", a, 13),
                 ptr_arg<double*>("reduce_dispersion", a, 14));
         }},
    };
    return table;
}

}  // namespace

const std::vector<std::string>& kernel_names() {
    static const std::vector<std::string> names = []() {
        std::vector<std::string> out;
        out.reserve(registry().size());
        for (const auto& kv : registry()) {
            out.push_back(kv.first);
        }
        return out;
    }();
    return names;
}

std::string source_sha256() {
#ifdef PSI4_SAPT_CUDA_KERNELS_SHA256
    return PSI4_SAPT_CUDA_KERNELS_SHA256;
#else
    return {};
#endif
}

void launch(const std::string& name,
            unsigned int grid_x,
            unsigned int block_x,
            std::uintptr_t stream_ptr,
            const std::vector<KernelArg>& args) {
    if (grid_x == 0 || block_x == 0) {
        throw PSIEXCEPTION("SAPT CUDA kernel launch requires positive grid_x and block_x");
    }
    const auto& table = registry();
    const auto it = table.find(name);
    if (it == table.end()) {
        throw PSIEXCEPTION("Unknown compiled SAPT CUDA kernel: '" + name + "'");
    }
    auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    it->second(grid_x, block_x, stream, args);
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        throw PSIEXCEPTION(std::string("SAPT CUDA kernel '") + name +
                           "' launch failed: " + cudaGetErrorString(err));
    }
}

}  // namespace cuda_kernels
}  // namespace sapt
}  // namespace psi
