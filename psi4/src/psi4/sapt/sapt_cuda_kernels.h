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

#ifndef PSI4_SAPT_CUDA_KERNELS_H
#define PSI4_SAPT_CUDA_KERNELS_H

#include <cstdint>
#include <string>
#include <vector>

namespace psi {
namespace sapt {
namespace cuda_kernels {

/*! Tagged argument passed across the C++/Python boundary to a compiled SAPT CUDA kernel. */
struct KernelArg {
    enum class Kind : int { Pointer = 0, Int64 = 1, Int32 = 2 };

    Kind kind = Kind::Int64;
    std::uint64_t ptr_value = 0;
    std::int64_t int_value = 0;

    static KernelArg pointer(std::uint64_t addr) { return {Kind::Pointer, addr, 0}; }
    static KernelArg int64(std::int64_t value) { return {Kind::Int64, 0, value}; }
    static KernelArg int32(int value) { return {Kind::Int32, 0, static_cast<std::int64_t>(value)}; }
};

/*! Whether Psi4 was built with AOT-compiled CUDA kernels (PSI4_ENABLE_CUDA or Libxc_ENABLE_CUDA). */
constexpr bool built_with_cuda() {
#ifdef PSI4_CUDA_ENABLED
    return true;
#else
    return false;
#endif
}

/*! Names of all compiled SAPT dispersion/FISAPT CUDA kernels (empty when built without CUDA). */
const std::vector<std::string>& kernel_names();

/*! Build-time SHA-256 hex digest of sapt_cuda_kernels_impl.cuh (empty when built without CUDA). */
std::string source_sha256();

/*! Launch a compiled SAPT dispersion/FISAPT CUDA kernel on the caller's stream.
 *
 *  Checks argument arity and kind (Pointer vs integer) before enqueueing and
 *  validates cudaGetLastError() after enqueueing. Throws PsiException on error
 *  or when Psi4 was built without CUDA support.
 */
void launch(const std::string& name,
            unsigned int grid_x,
            unsigned int block_x,
            std::uintptr_t stream_ptr,
            const std::vector<KernelArg>& args);

}  // namespace cuda_kernels
}  // namespace sapt
}  // namespace psi

#endif  // PSI4_SAPT_CUDA_KERNELS_H
