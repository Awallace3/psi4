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

/*!
** \file
** \brief Diagnoalize a symmetrix square matrix
** \ingroup CIOMR
*/

#include "psi4/libqt/qt.h"
#include "libciomr.h"
#include <algorithm>
#include <mutex>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#ifdef USING_cuEST
#include <cublas_v2.h>
#include <cusolverDn.h>
extern cusolverDnHandle_t cusolver_handle;
#endif

// Helper macro for brevity (you may want a nicer error handler)
#define CHECK_CUDA(call) \
    do { \
        cudaError_t err__ = (call); \
        if (err__ != cudaSuccess) return static_cast<int>(err__); \
    } while (0)

#define CHECK_CUSOLVER(call) \
    do { \
        cusolverStatus_t st__ = (call); \
        if (st__ != CUSOLVER_STATUS_SUCCESS) return static_cast<int>(st__); \
    } while (0)

namespace psi {

namespace {

[[nodiscard]] int DSYEV_ascending_lapack(const int N, const double* const* const array, double* e_vals,
                                         double* const* const e_vecs) {
    // We need to make a copy of the matrix before diagonalization, because LAPACK overwrites it.
    // LAPACK also needs the mtx to be flattened to a 1D array, so a copy is inevitable.
    // The new 1D array will correspond to a column-major array, suitable for LAPACK.
    std::vector<double> tmp_matrix(N * N);
    for (int64_t i = 0, ij = 0; i < N; i++) {
        for (int64_t j = 0; j < N; j++, ij++) {
            tmp_matrix[ij] = array[j][i];
        }
    }
    // LAPACK also needs some extra memory to store temporaries in
    // TODO: query C_DSYEV for optimal workspace size
    const int64_t workspace_size = 3 * N;
    std::vector<double> tmp_work(workspace_size);
    const char jobtype = (e_vecs != nullptr) ? 'V' : 'N';
    const int info = C_DSYEV(jobtype, 'U', N, tmp_matrix.data(), N, e_vals, tmp_work.data(), workspace_size);
    if ((info == 0) && (e_vecs != nullptr)) {
        // tmp_matrix has now been overwritten with the eigenvecs as the columns, flattened as column-major
        // Copy them to the columns of a row-major 2D array
        for (int64_t j = 0, ij = 0; j < N; j++) {
            for (int64_t i = 0; i < N; i++, ij++) {
                e_vecs[i][j] = tmp_matrix[ij];
            }
        }
    }
    return info;
}

}  // namespace

#ifdef USING_cuEST
namespace {

template <typename T>
struct CudaBufGuard {
    T* ptr = nullptr;
    ~CudaBufGuard() {
        if (ptr) cudaFree(ptr);
    }
    CudaBufGuard() = default;
    CudaBufGuard(const CudaBufGuard&) = delete;
    CudaBufGuard& operator=(const CudaBufGuard&) = delete;
};

std::mutex g_cusolver_dsyev_mutex;

}  // namespace

[[nodiscard]] int DSYEV_ascending(
    const int N,
    const double* const* const array,   // row-major 2D, CPU
    double* e_vals,                     // length N, CPU
    double* const* const e_vecs         // row-major 2D, CPU (optional)
) {
    // Calling the single process-global cusolver_handle concurrently from an OpenMP
    // parallel region (e.g. DLPNO per-pair PAO/PNO diagonalizations) is not thread-safe,
    // and for small matrices (N < 512) per-call cudaMalloc/cudaMemcpy/cudaFree is far
    // slower than CPU LAPACK. Fall back to LAPACK in both cases.
    constexpr int kCusolverMinDim = 512;
#ifdef _OPENMP
    const bool in_parallel = (omp_in_parallel() != 0);
#else
    const bool in_parallel = false;
#endif
    if (cusolver_handle == nullptr || N < kCusolverMinDim || in_parallel) {
        return DSYEV_ascending_lapack(N, array, e_vals, e_vecs);
    }

    std::lock_guard<std::mutex> lock(g_cusolver_dsyev_mutex);
    if (cusolver_handle == nullptr) {
        return DSYEV_ascending_lapack(N, array, e_vals, e_vecs);
    }

    cudaStream_t s = nullptr;
    CHECK_CUSOLVER(cusolverDnGetStream(cusolver_handle, &s));

    // 1. cuSOLVER needs one block of memory. Psi4 matrices are one already.
    const size_t n2 = static_cast<size_t>(N) * static_cast<size_t>(N);
    const auto contiguous = [N](const double* const* rows) {
        for (int i = 1; i < N; ++i)
            if (rows[i] != rows[0] + static_cast<size_t>(i) * N) return false;
        return true;
    };
    std::vector<double> h_A;
    if (!contiguous(array)) {
        h_A.reserve(n2);
        for (int i = 0; i < N; ++i) h_A.insert(h_A.end(), array[i], array[i] + N);
    }

    // 2. Allocate device memory with RAII cleanup on all exit paths.
    CudaBufGuard<double> d_A;
    CudaBufGuard<double> d_W;
    CudaBufGuard<int> d_info;

    CHECK_CUDA(cudaMalloc(reinterpret_cast<void**>(&d_A.ptr), sizeof(double) * n2));
    CHECK_CUDA(cudaMalloc(reinterpret_cast<void**>(&d_W.ptr), sizeof(double) * N));
    CHECK_CUDA(cudaMalloc(reinterpret_cast<void**>(&d_info.ptr), sizeof(int)));

    // 3. Copy matrix to device on the cuSOLVER handle's stream.
    CHECK_CUDA(cudaMemcpyAsync(d_A.ptr, h_A.empty() ? array[0] : h_A.data(), sizeof(double) * n2,
                               cudaMemcpyHostToDevice, s));

    // 4. Query workspace size for Dsyevd. The upper triangle by rows is the lower one by columns.
    int lwork = 0;
    const cusolverEigMode_t jobz = e_vecs ? CUSOLVER_EIG_MODE_VECTOR : CUSOLVER_EIG_MODE_NOVECTOR;
    CHECK_CUSOLVER(cusolverDnDsyevd_bufferSize(
        cusolver_handle,
        jobz,
        CUBLAS_FILL_MODE_LOWER,
        N,
        d_A.ptr,
        N,
        d_W.ptr,
        &lwork));

    CudaBufGuard<double> d_work;
    CHECK_CUDA(cudaMalloc(reinterpret_cast<void**>(&d_work.ptr), sizeof(double) * lwork));

    // 5. Compute eigen-decomposition on device
    CHECK_CUSOLVER(cusolverDnDsyevd(
        cusolver_handle,
        jobz,
        CUBLAS_FILL_MODE_LOWER,
        N,
        d_A.ptr,
        N,
        d_W.ptr,
        d_work.ptr,
        lwork,
        d_info.ptr));

    // 6. Copy info and eigenvalues back
    int info = 0;
    CHECK_CUDA(cudaMemcpyAsync(&info, d_info.ptr, sizeof(int), cudaMemcpyDeviceToHost, s));
    CHECK_CUDA(cudaStreamSynchronize(s));
    if (info != 0) {
        return info;
    }

    CHECK_CUDA(cudaMemcpyAsync(e_vals, d_W.ptr, sizeof(double) * N, cudaMemcpyDeviceToHost, s));

    // 7. If eigenvectors requested, copy them back. They arrive as rows, so transpose them.
    if (e_vecs) {
        std::vector<double> h_V;
        const bool in_place = contiguous(e_vecs);
        if (!in_place) h_V.resize(n2);
        CHECK_CUDA(cudaMemcpyAsync(in_place ? e_vecs[0] : h_V.data(), d_A.ptr, sizeof(double) * n2,
                                   cudaMemcpyDeviceToHost, s));
        CHECK_CUDA(cudaStreamSynchronize(s));
        if (!in_place)
            for (int i = 0; i < N; ++i) std::copy_n(h_V.data() + static_cast<size_t>(i) * N, N, e_vecs[i]);
        constexpr int BLOCK = 32;
#pragma omp parallel for schedule(dynamic)
        for (int ib = 0; ib < N; ib += BLOCK) {
            for (int jb = ib; jb < N; jb += BLOCK) {
                for (int i = ib; i < std::min(ib + BLOCK, N); ++i)
                    for (int j = std::max(jb, i + 1); j < std::min(jb + BLOCK, N); ++j)
                        std::swap(e_vecs[i][j], e_vecs[j][i]);
            }
        }
    } else {
        CHECK_CUDA(cudaStreamSynchronize(s));
    }

    return info;
}
#else
/*!
** DSYEV_ascending(): diagonalize a symmetric square matrix ('array') using LAPACK DSYEV
**
** \param n      = number of rows (and columns)
** \param array  = matrix to diagonalize (2D row major array)
** \param e_vals = array to hold eigenvalues (returned in ascending order)
** \param e_vecs = (optional) matrix of eigenvectors (2D row major array, one column for each eigvector)
**
** \ingroup CIOMR
*/
[[nodiscard]] int DSYEV_ascending(const int N, const double* const* const array, double* e_vals,
                                  double* const* const e_vecs /* = nullptr*/) {
    return DSYEV_ascending_lapack(N, array, e_vals, e_vecs);
}
#endif

}  // namespace psi
