// SPDX-License-Identifier: LGPL-3.0-only
#ifdef USING_cuEST
#include "cuESTDFKernels.h"

#include <algorithm>

namespace {
constexpr int TILE = 16;
constexpr int MAX_GRID_Z = 65535;

__global__ void mirror_lower_tile(double* matrices, int n) {
    if (blockIdx.x > blockIdx.y) return;
    const long long row = blockIdx.y * TILE + threadIdx.y, col = blockIdx.x * TILE + threadIdx.x;
    if (row >= n || col >= row) return;
    double* m = matrices + (long long)blockIdx.z * n * n;
    m[col * n + row] = m[row * n + col];
}
}  // namespace

void psi::cuest_common::mirror_lower(double* matrices, int n, int count, cudaStream_t stream) {
    const int tiles = (n + TILE - 1) / TILE;
    for (int first = 0; first < count; first += MAX_GRID_Z) {
        const dim3 grid(tiles, tiles, std::min(count - first, MAX_GRID_Z));
        mirror_lower_tile<<<grid, dim3(TILE, TILE), 0, stream>>>(matrices + (long long)first * n * n, n);
    }
}
#endif
