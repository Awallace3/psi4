// SPDX-License-Identifier: LGPL-3.0-only
#pragma once

#ifdef USING_cuEST
#include <cuda_runtime.h>

namespace psi {
namespace cuest_common {

/// Copy the lower triangle of each row-major n x n matrix to its upper triangle.
void mirror_lower(double* matrices, int n, int count, cudaStream_t stream);

}  // namespace cuest_common
}  // namespace psi
#endif
