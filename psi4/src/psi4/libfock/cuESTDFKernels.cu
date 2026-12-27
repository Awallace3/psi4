// SPDX-License-Identifier: LGPL-3.0-only
#ifdef USING_cuEST
#include "cuESTDFKernels.h"

#include <algorithm>

namespace {
using psi::cuest_common::ScreenedBlocks;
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

__global__ void gather_kernel(double* packed, const double* full, const int* index, size_t count) {
    const size_t i = size_t(blockIdx.x) * THREADS + threadIdx.x;
    if (i < count) packed[i] = full[index[i]];
}

__global__ void scatter_kernel(double* full, const double* packed, const int* index, size_t count) {
    const size_t i = size_t(blockIdx.x) * THREADS + threadIdx.x;
    if (i < count) full[index[i]] = packed[i];
}

__global__ void gather_rows_kernel(double* packed, const double* full, const int* row, size_t count, int columns) {
    const size_t i = size_t(blockIdx.x) * THREADS + threadIdx.x;
    if (i < count * columns) packed[i] = full[size_t(row[i / columns]) * columns + i % columns];
}

// One block per 256 columns, row and Q
__global__ void fill_upper_kernel(ScreenedBlocks b, int group, int rows, int lower, const int* partners, int q0) {
    const int width = b.columns[group], c = blockIdx.x * THREADS + threadIdx.x;
    if (lower + c >= width) return;
    const size_t q = q0 + blockIdx.z;
    const int row = blockIdx.y, nu = partners[c], other = b.owner[nu];
    const int column = b.position[size_t(other) * b.nbf + b.first[group] + row];
    double value = 0.0;
    if (column >= 0) {
        const size_t other_width = b.columns[other], other_rows = b.first[other + 1] - b.first[other];
        value = b.data[other][(q * other_rows + nu - b.first[other]) * other_width + column];
    }
    b.data[group][(q * rows + row) * width + lower + c] = value;
}
}  // namespace

namespace psi::cuest_common {

void mirror_lower(double* matrix, int n, cudaStream_t stream) {
    const int tiles = (n + TILE - 1) / TILE;
    mirror_lower_tile<<<dim3(tiles, tiles), dim3(TILE, TILE), 0, stream>>>(matrix, n);
}

void gather(double* packed, const double* full, const int* index, size_t count, cudaStream_t stream) {
    gather_kernel<<<blocks_for(count), THREADS, 0, stream>>>(packed, full, index, count);
}

void scatter(double* full, const double* packed, const int* index, size_t count, cudaStream_t stream) {
    scatter_kernel<<<blocks_for(count), THREADS, 0, stream>>>(full, packed, index, count);
}

void gather_rows(double* packed, const double* full, const int* row, size_t count, int columns, cudaStream_t stream) {
    gather_rows_kernel<<<blocks_for(count * columns), THREADS, 0, stream>>>(packed, full, row, count, columns);
}

void fill_upper(const ScreenedBlocks& blocks, int group, int rows, int lower, const int* partners, int count,
                int naux, cudaStream_t stream) {
    const int width = blocks_for(count);
    for (int q = 0; q < naux; q += MAX_GRID)
        fill_upper_kernel<<<dim3(width, rows, std::min(naux - q, MAX_GRID)), THREADS, 0, stream>>>(
            blocks, group, rows, lower, partners, q);
}

}  // namespace psi::cuest_common
#endif
