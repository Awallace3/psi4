// SPDX-License-Identifier: LGPL-3.0-only
#pragma once

#ifdef USING_cuEST
#include <cstddef>
#include <cuda_runtime.h>

namespace psi {
namespace cuest_common {

/// Copy the lower triangle of a row-major n x n matrix to its upper triangle.
void mirror_lower(double* matrix, int n, cudaStream_t stream);

/// packed[i] = full[index[i]]
void gather(double* packed, const double* full, const int* index, size_t count, cudaStream_t stream);
/// full[index[i]] = packed[i]
void scatter(double* full, const double* packed, const int* index, size_t count, cudaStream_t stream);
/// packed[i, :] = full[row[i], :] for row-major matrices with the same number of columns
void gather_rows(double* packed, const double* full, const int* row, size_t count, int columns, cudaStream_t stream);

/// Device copy of a cuest_split::ScreenedLayout with the location of every group on that device
struct ScreenedBlocks {
    double* const* data;      ///< [Q, row, column] of each group
    const int* first;         ///< first row of each group
    const int* columns;       ///< number of partners of each group
    const int* owner;         ///< group of each function
    const int* position;      ///< [group, function] column of a function in a group, or -1
    int nbf;
};
/// Complete one group from its symmetric counterparts. ``partners`` lists the functions of the
/// ``count`` columns from ``lower`` on, which belong to later groups.
void fill_upper(const ScreenedBlocks& blocks, int group, int rows, int lower, const int* partners, int count,
                int naux, cudaStream_t stream);

}  // namespace cuest_common
}  // namespace psi
#endif
