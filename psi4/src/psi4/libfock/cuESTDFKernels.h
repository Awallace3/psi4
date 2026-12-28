// SPDX-License-Identifier: LGPL-3.0-only
#pragma once

#ifdef USING_cuEST
#include <cstddef>
#include <cuda_runtime.h>

namespace psi {
namespace cuest_common {

/// Copy the lower triangle of a row-major n x n matrix to its upper triangle.
void mirror_lower(double* matrix, int n, cudaStream_t stream);

/// Collect the elements of a symmetric operator's density. An index row * n + column stands for both orders of the
/// pair and collects their sum. The complement of an index stands for that element alone.
void pack_density(double* packed, const double* density, const int* index, size_t count, int n, cudaStream_t stream);
/// Put packed elements into both triangles of a symmetric matrix, with the same indices.
void unpack_symmetric(double* matrix, const double* packed, const int* index, size_t count, int n,
                      cudaStream_t stream);
/// packed[i, :] = full[row[i], :] for row-major matrices with the same number of columns
void gather_rows(double* packed, const double* full, const int* row, size_t count, int columns, cudaStream_t stream);

/// matrix[at[i]] = 1
void set_ones(double* matrix, const size_t* at, size_t count, cudaStream_t stream);

/// packed[q, i] = full[q, at[i]] for q < rows, or zero for a negative index. A row of ``full`` has ``width`` elements.
void gather_columns(double* packed, const double* full, const int* at, size_t count, size_t width, int rows,
                    cudaStream_t stream);

/// full[q, at[i]] = packed[q, i] for q < rows, where a row of ``full`` has ``width`` elements
void scatter_columns(double* full, const double* packed, const int* at, size_t count, size_t width, int rows,
                     cudaStream_t stream);

/// out = keep * out + scale * in for matrices with rows of ``width`` elements
void add_scaled(double* out, size_t out_pitch, double keep, const double* in, size_t in_pitch, double scale, size_t width,
                int rows, cudaStream_t stream);

/// Store the elements i >= j of symmetric matrices full[j, q, i] in packed[q, :], whose rows have ``width`` elements.
/// Elements i > j stand for both orders and gain a factor sqrt(2), which keeps sums of squares.
void pack_triangle(double* packed, const double* full, int n, size_t width, int rows, cudaStream_t stream);
void unpack_triangle(double* full, const double* packed, int n, size_t width, int rows, cudaStream_t stream);

/// Three-center density out[q, i] = charge[q] density[i] + m exchange[q, at[i]], where a pair in one order has m = 2.
/// The complement of an index stands for a pair in both orders, with m = 1. ``exchange`` may be null.
void combine_density(double* out, size_t width, const double* exchange, size_t pitch, const int* at,
                     const double* density, const double* charge, int rows, cudaStream_t stream);

/// Expand rows [first, first + rows) of a tensor that is stored in chunks of [Q, width]. Element i of a row comes
/// from chunk[i] at offset[i], or is zero if the offset is negative.
struct TensorChunks {
    static constexpr int MAX = 16;
    const double* data[MAX];
    size_t width[MAX];
};
void expand_rows(double* expanded, const TensorChunks& chunks, const int* chunk, const int* offset, size_t count,
                 int first, int rows, cudaStream_t stream);

}  // namespace cuest_common
}  // namespace psi
#endif
