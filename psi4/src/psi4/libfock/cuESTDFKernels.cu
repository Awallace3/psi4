// SPDX-License-Identifier: LGPL-3.0-only
#ifdef USING_cuEST
#include "cuESTDFKernels.h"

#include <algorithm>

namespace {
using psi::cuest_common::TensorChunks;
constexpr int TILE = 16;
constexpr int THREADS = 256;
constexpr int MAX_GRID = 65535;

int blocks_for(size_t count) { return (count + THREADS - 1) / THREADS; }

__global__ void mirror_lower_tile(double* m, int n) {
    if (blockIdx.x > blockIdx.y) return;
    const long long row = blockIdx.y * TILE + threadIdx.y, col = blockIdx.x * TILE + threadIdx.x;
    if (row >= n || col >= row) return;
    m[col * n + row] = m[row * n + col];
}

__global__ void pack_density_kernel(double* packed, const double* density, const int* index, size_t count, int n) {
    const size_t i = size_t(blockIdx.x) * THREADS + threadIdx.x;
    if (i >= count) return;
    const int at = index[i];
    packed[i] = at < 0 ? density[~at] : density[at] + density[(at % n) * n + at / n];
}

__global__ void unpack_symmetric_kernel(double* matrix, const double* packed, const int* index, size_t count, int n) {
    const size_t i = size_t(blockIdx.x) * THREADS + threadIdx.x;
    if (i >= count) return;
    const int at = index[i];
    matrix[at < 0 ? ~at : at] = packed[i];
    if (at >= 0) matrix[(at % n) * n + at / n] = packed[i];
}

__global__ void gather_rows_kernel(double* packed, const double* full, const int* row, size_t count, int columns) {
    const size_t i = size_t(blockIdx.x) * THREADS + threadIdx.x;
    if (i < count * columns) packed[i] = full[size_t(row[i / columns]) * columns + i % columns];
}

__global__ void set_ones_kernel(double* matrix, const size_t* at, size_t count) {
    const size_t i = size_t(blockIdx.x) * THREADS + threadIdx.x;
    if (i < count) matrix[at[i]] = 1.0;
}

__global__ void gather_columns_kernel(double* packed, const double* full, const int* at, size_t count, size_t width) {
    const size_t i = size_t(blockIdx.x) * THREADS + threadIdx.x, q = blockIdx.y;
    if (i < count) packed[q * count + i] = full[q * width + at[i]];
}

__global__ void expand_rows_kernel(double* expanded, TensorChunks chunks, const int* chunk, const int* offset,
                                   size_t count, int first) {
    const size_t i = size_t(blockIdx.x) * THREADS + threadIdx.x, q = blockIdx.y;
    if (i >= count) return;
    const int c = chunk[i], at = offset[i];
    expanded[q * count + i] = at < 0 ? 0.0 : chunks.data[c][(first + q) * chunks.width[c] + at];
}
}  // namespace

namespace psi::cuest_common {

void mirror_lower(double* matrix, int n, cudaStream_t stream) {
    const int tiles = (n + TILE - 1) / TILE;
    mirror_lower_tile<<<dim3(tiles, tiles), dim3(TILE, TILE), 0, stream>>>(matrix, n);
}

void pack_density(double* packed, const double* density, const int* index, size_t count, int n, cudaStream_t stream) {
    pack_density_kernel<<<blocks_for(count), THREADS, 0, stream>>>(packed, density, index, count, n);
}

void unpack_symmetric(double* matrix, const double* packed, const int* index, size_t count, int n,
                      cudaStream_t stream) {
    unpack_symmetric_kernel<<<blocks_for(count), THREADS, 0, stream>>>(matrix, packed, index, count, n);
}

void gather_rows(double* packed, const double* full, const int* row, size_t count, int columns, cudaStream_t stream) {
    gather_rows_kernel<<<blocks_for(count * columns), THREADS, 0, stream>>>(packed, full, row, count, columns);
}

void set_ones(double* matrix, const size_t* at, size_t count, cudaStream_t stream) {
    set_ones_kernel<<<blocks_for(count), THREADS, 0, stream>>>(matrix, at, count);
}

void gather_columns(double* packed, const double* full, const int* at, size_t count, size_t width, int rows,
                    cudaStream_t stream) {
    for (int q = 0; q < rows; q += MAX_GRID)
        gather_columns_kernel<<<dim3(blocks_for(count), std::min(rows - q, MAX_GRID)), THREADS, 0, stream>>>(
            packed + q * count, full + q * width, at, count, width);
}

void expand_rows(double* expanded, const TensorChunks& chunks, const int* chunk, const int* offset, size_t count,
                 int first, int rows, cudaStream_t stream) {
    for (int q = 0; q < rows; q += MAX_GRID)
        expand_rows_kernel<<<dim3(blocks_for(count), std::min(rows - q, MAX_GRID)), THREADS, 0, stream>>>(
            expanded + q * count, chunks, chunk, offset, count, first + q);
}

}  // namespace psi::cuest_common
#endif
