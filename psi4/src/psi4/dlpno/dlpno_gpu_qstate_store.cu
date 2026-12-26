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

#ifdef USING_cuEST

#include "psi4/dlpno/dlpno_gpu_qstate_store.h"
#include "psi4/libfock/cuESTCommon.h"
#include "psi4/psi4-dec.h"
#include "psi4/libpsi4util/exception.h"
#include "psi4/libpsi4util/process.h"

#include <cuda_runtime.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace psi {
namespace dlpno {

namespace {

inline void qstore_check_cuda(cudaError_t err, const char* expr, int line) {
    if (err != cudaSuccess) {
        std::ostringstream oss;
        oss << "DLPNO QStateStore CUDA error at line " << line << " (" << expr
            << "): " << cudaGetErrorString(err);
        throw PSIEXCEPTION(oss.str());
    }
}

#define QSTORE_CHECK_CUDA(expr) qstore_check_cuda((expr), #expr, __LINE__)

constexpr size_t kAlign4K = 4096ULL;
constexpr size_t kAlign2M = 2ULL << 20;
constexpr size_t kWriteChunkBytes = 64ULL << 20;        // 64 MiB bounded write staging chunk
constexpr size_t kMaxPairPrefetchBytes = 256ULL << 20;  // 256 MiB cap for whole-pair NVMe prefetch slot

inline size_t align_up(size_t val, size_t alignment) noexcept {
    return (val + alignment - 1ULL) & ~(alignment - 1ULL);
}

inline size_t qstore_host_threads() noexcept {
    int n = Process::environment.get_n_threads();
    if (n <= 0) {
        if (const char* env = std::getenv("OMP_NUM_THREADS")) {
            char* end = nullptr;
            const long parsed = std::strtol(env, &end, 10);
            if (end != env && parsed > 0) n = static_cast<int>(parsed);
        }
    }
    if (n <= 0) {
        const unsigned hw = std::thread::hardware_concurrency();
        n = (hw > 0) ? static_cast<int>(hw) : 1;
    }
    return static_cast<size_t>(std::max(1, std::min(n, 64)));
}

// Parallel chunk loop safe under nvcc (Psi4 CMake enables OpenMP only on CXX, not CUDA,
// so _OPENMP is undefined in .cu translation units and #pragma omp is silently ignored).
// Executes pure CPU work with zero CUDA calls inside worker threads.
template <typename Fn>
inline void qstore_parallel_for(size_t n_chunks, size_t max_threads, Fn&& fn) {
    if (n_chunks == 0) return;
    const size_t n_threads = std::min({n_chunks, max_threads, qstore_host_threads()});
    if (n_threads <= 1) {
        for (size_t c = 0; c < n_chunks; ++c) fn(c);
        return;
    }
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(static_cast<int>(n_threads))
    for (size_t c = 0; c < n_chunks; ++c) {
        fn(c);
    }
#else
    std::vector<std::thread> workers;
    workers.reserve(n_threads - 1);
    auto join_all = [&]() noexcept {
        for (auto& w : workers) {
            if (w.joinable()) w.join();
        }
    };
    try {
        for (size_t t = 1; t < n_threads; ++t) {
            const size_t c_beg = (t * n_chunks) / n_threads;
            const size_t c_end = ((t + 1) * n_chunks) / n_threads;
            workers.emplace_back([&fn, c_beg, c_end]() {
                for (size_t c = c_beg; c < c_end; ++c) fn(c);
            });
        }
    } catch (...) {
        join_all();
        throw;
    }
    const size_t main_end = n_chunks / n_threads;
    for (size_t c = 0; c < main_end; ++c) fn(c);
    join_all();
#endif
}

inline void parallel_memcpy_bytes(void* dst, const void* src, size_t nbytes) {
#ifdef _OPENMP
    constexpr size_t kMinParBytes = 4ULL << 20;
    constexpr size_t kMaxCopyThreads = 16;
#else
    constexpr size_t kMinParBytes = 16ULL << 20;
    constexpr size_t kMaxCopyThreads = 8;
#endif
    if (nbytes < kMinParBytes) {
        std::memcpy(dst, src, nbytes);
        return;
    }
    constexpr size_t kChunk = 2ULL << 20;
    const size_t n_chunks = (nbytes + kChunk - 1ULL) / kChunk;
    auto* d = static_cast<uint8_t*>(dst);
    const auto* s = static_cast<const uint8_t*>(src);
    qstore_parallel_for(n_chunks, kMaxCopyThreads, [&](size_t c) {
        const size_t off = c * kChunk;
        const size_t cnt = std::min(kChunk, nbytes - off);
        std::memcpy(d + off, s + off, cnt);
    });
}

inline void pwrite_all(int fd, const void* buf, size_t nbytes, off_t offset) {
    const auto* p = static_cast<const uint8_t*>(buf);
    size_t done = 0;
    while (done < nbytes) {
        const ssize_t w = ::pwrite(fd, p + done, nbytes - done, offset + static_cast<off_t>(done));
        if (w < 0) {
            if (errno == EINTR) continue;
            std::ostringstream oss;
            oss << "DLPNO QStateStore pwrite failed at offset " << (offset + static_cast<off_t>(done))
                << " (" << (nbytes - done) << " B remaining): " << std::strerror(errno);
            throw PSIEXCEPTION(oss.str());
        }
        if (w == 0) {
            throw PSIEXCEPTION("DLPNO QStateStore pwrite returned 0 bytes (disk full or I/O error).");
        }
        done += static_cast<size_t>(w);
    }
}

inline void pread_all(int fd, void* buf, size_t nbytes, off_t offset) {
    auto* p = static_cast<uint8_t*>(buf);
    size_t done = 0;
    while (done < nbytes) {
        const ssize_t r = ::pread(fd, p + done, nbytes - done, offset + static_cast<off_t>(done));
        if (r < 0) {
            if (errno == EINTR) continue;
            std::ostringstream oss;
            oss << "DLPNO QStateStore pread failed at offset " << (offset + static_cast<off_t>(done))
                << " (" << (nbytes - done) << " B remaining): " << std::strerror(errno);
            throw PSIEXCEPTION(oss.str());
        }
        if (r == 0) {
            std::ostringstream oss;
            oss << "DLPNO QStateStore pread hit unexpected EOF at offset "
                << (offset + static_cast<off_t>(done)) << " (" << (nbytes - done) << " B remaining).";
            throw PSIEXCEPTION(oss.str());
        }
        done += static_cast<size_t>(r);
    }
}

inline void unpack_sym_qab_host(int nq, int npno, const double* h_tri, double* h_full) {
    const size_t tri_row = qab_tri_row_elems(npno);
    const size_t vv_row = static_cast<size_t>(npno) * static_cast<size_t>(npno);
#pragma omp parallel for schedule(static) if (nq >= 16)
    for (int q = 0; q < nq; ++q) {
        const double* src = h_tri + static_cast<size_t>(q) * tri_row;
        double* dst = h_full + static_cast<size_t>(q) * vv_row;
        for (int a = 0; a < npno; ++a) {
            const size_t tri_off = (static_cast<size_t>(a) * static_cast<size_t>(a + 1)) / 2ULL;
            for (int b = 0; b <= a; ++b) {
                const double v = src[tri_off + static_cast<size_t>(b)];
                dst[static_cast<size_t>(a) * static_cast<size_t>(npno) + static_cast<size_t>(b)] = v;
                if (b < a) {
                    dst[static_cast<size_t>(b) * static_cast<size_t>(npno) + static_cast<size_t>(a)] = v;
                }
            }
        }
    }
}

inline std::string resolve_spill_dir(const std::string& requested) {
    std::string dir = requested;
    if (dir.empty()) {
        if (const char* env = std::getenv("PSI_SCRATCH"); env && env[0] != '\0') {
            dir = env;
        } else if (const char* env2 = std::getenv("TMPDIR"); env2 && env2[0] != '\0') {
            dir = env2;
        } else {
            dir = "/tmp";
        }
    }
    while (dir.size() > 1 && dir.back() == '/') {
        dir.pop_back();
    }
    return dir;
}

template <typename T>
class QStoreDevBuf {
   public:
    QStoreDevBuf() = default;
    ~QStoreDevBuf() noexcept { reset(); }
    QStoreDevBuf(const QStoreDevBuf&) = delete;
    QStoreDevBuf& operator=(const QStoreDevBuf&) = delete;

    void ensure(size_t n, const char* label) {
        if (n <= cap_) return;
        reset();
        if (n == 0) return;
        cudaError_t err = cudaMalloc(reinterpret_cast<void**>(&ptr_), n * sizeof(T));
        if (err != cudaSuccess) {
            ptr_ = nullptr;
            cap_ = 0;
            std::ostringstream oss;
            oss << "DLPNO QStateStore cudaMalloc failed for " << label << " ("
                << (n * sizeof(T)) << " B): " << cudaGetErrorString(err);
            throw PSIEXCEPTION(oss.str());
        }
        cap_ = n;
    }

    void reset() noexcept {
        if (ptr_) {
            cudaFree(ptr_);
            ptr_ = nullptr;
        }
        cap_ = 0;
    }

    T* get() noexcept { return ptr_; }
    const T* get() const noexcept { return ptr_; }
    size_t capacity() const noexcept { return cap_; }

   private:
    T* ptr_ = nullptr;
    size_t cap_ = 0;
};

template <typename T>
class QStorePinBuf {
   public:
    QStorePinBuf() = default;
    ~QStorePinBuf() noexcept { reset(); }
    QStorePinBuf(const QStorePinBuf&) = delete;
    QStorePinBuf& operator=(const QStorePinBuf&) = delete;

    void ensure(size_t n, const char* label) {
        if (n <= cap_) return;
        reset();
        if (n == 0) return;
        cudaError_t err = cudaMallocHost(reinterpret_cast<void**>(&ptr_), n * sizeof(T));
        if (err != cudaSuccess) {
            ptr_ = nullptr;
            cap_ = 0;
            std::ostringstream oss;
            oss << "DLPNO QStateStore cudaMallocHost failed for " << label << " ("
                << (n * sizeof(T)) << " B): " << cudaGetErrorString(err);
            throw PSIEXCEPTION(oss.str());
        }
        cap_ = n;
    }

    void reset() noexcept {
        if (ptr_) {
            cudaFreeHost(ptr_);
            ptr_ = nullptr;
        }
        cap_ = 0;
    }

    T* get() noexcept { return ptr_; }
    const T* get() const noexcept { return ptr_; }
    size_t capacity() const noexcept { return cap_; }

   private:
    T* ptr_ = nullptr;
    size_t cap_ = 0;
};

// Pack row-major symmetric [nq, npno, npno] -> lower-triangle [nq, npno*(npno+1)/2].
// Grid: dim3(nq, npno, 1), Block: 128. Coalesced reads & writes along b <= a.
__global__ void ccsd_pack_sym_qab_kernel(
    int nq,
    int npno,
    const double* __restrict__ src_full,
    double* __restrict__ dst_tri) {
    const int q = static_cast<int>(blockIdx.x);
    const int a = static_cast<int>(blockIdx.y);
    if (q >= nq || a >= npno) return;

    const size_t n = static_cast<size_t>(npno);
    const size_t tri_row = (n * (n + 1ULL)) / 2ULL;
    const size_t tri_off = (static_cast<size_t>(a) * static_cast<size_t>(a + 1)) / 2ULL;
    const double* s_row = src_full + (static_cast<size_t>(q) * n + static_cast<size_t>(a)) * n;
    double* d_row = dst_tri + static_cast<size_t>(q) * tri_row + tri_off;

    for (int b = static_cast<int>(threadIdx.x); b <= a; b += static_cast<int>(blockDim.x)) {
        d_row[b] = s_row[b];
    }
}

// Unpack lower-triangle [nq, npno*(npno+1)/2] -> full symmetric row-major [nq, npno, npno].
// Grid: dim3(nq, npno, 1), Block: 128. Every output element (q, a, b) is written exactly once.
__global__ void ccsd_unpack_sym_qab_kernel(
    int nq,
    int npno,
    const double* __restrict__ src_tri,
    double* __restrict__ dst_full) {
    const int q = static_cast<int>(blockIdx.x);
    const int a = static_cast<int>(blockIdx.y);
    if (q >= nq || a >= npno) return;

    const size_t n = static_cast<size_t>(npno);
    const size_t tri_row = (n * (n + 1ULL)) / 2ULL;
    const size_t tri_off = (static_cast<size_t>(a) * static_cast<size_t>(a + 1)) / 2ULL;
    const double* s_row = src_tri + static_cast<size_t>(q) * tri_row + tri_off;
    double* d_mat = dst_full + static_cast<size_t>(q) * n * n;

    for (int b = static_cast<int>(threadIdx.x); b <= a; b += static_cast<int>(blockDim.x)) {
        const double val = s_row[b];
        d_mat[static_cast<size_t>(a) * n + static_cast<size_t>(b)] = val;
        if (b < a) {
            d_mat[static_cast<size_t>(b) * n + static_cast<size_t>(a)] = val;
        }
    }
}

// Accumulate full symmetric row-major [nq, npno, npno] into lower-triangle [nq, npno*(npno+1)/2]:
// dst_tri[q, tri(a,b)] += alpha * src_full[q, a, b] for 0 <= b <= a < npno.
__global__ void ccsd_accum_sym_qab_tri_kernel(
    int nq,
    int npno,
    const double* __restrict__ src_full,
    double* __restrict__ dst_tri,
    double alpha) {
    const int q = static_cast<int>(blockIdx.x);
    const int a = static_cast<int>(blockIdx.y);
    if (q >= nq || a >= npno) return;

    const size_t n = static_cast<size_t>(npno);
    const size_t tri_row = (n * (n + 1ULL)) / 2ULL;
    const size_t tri_off = (static_cast<size_t>(a) * static_cast<size_t>(a + 1)) / 2ULL;
    const double* s_row = src_full + (static_cast<size_t>(q) * n + static_cast<size_t>(a)) * n;
    double* d_row = dst_tri + static_cast<size_t>(q) * tri_row + tri_off;

    for (int b = static_cast<int>(threadIdx.x); b <= a; b += static_cast<int>(blockDim.x)) {
        d_row[b] += alpha * s_row[b];
    }
}

std::atomic<uint64_t> g_spill_file_counter{0};

}  // namespace

void dlpno_pack_sym_qab_device(int nq, int npno, const double* d_full, double* d_tri, cudaStream_t stream) {
    if (nq <= 0 || npno <= 0) return;
    ccsd_pack_sym_qab_kernel<<<dim3(static_cast<unsigned int>(nq), static_cast<unsigned int>(npno), 1), 128, 0,
                               stream>>>(nq, npno, d_full, d_tri);
    QSTORE_CHECK_CUDA(cudaGetLastError());
}

void dlpno_unpack_sym_qab_device(int nq, int npno, const double* d_tri, double* d_full, cudaStream_t stream) {
    if (nq <= 0 || npno <= 0) return;
    ccsd_unpack_sym_qab_kernel<<<dim3(static_cast<unsigned int>(nq), static_cast<unsigned int>(npno), 1), 128, 0,
                                 stream>>>(nq, npno, d_tri, d_full);
    QSTORE_CHECK_CUDA(cudaGetLastError());
}

void dlpno_accum_sym_qab_tri_device(int nq, int npno, const double* d_full, double* d_tri, double alpha,
                                    cudaStream_t stream) {
    if (nq <= 0 || npno <= 0) return;
    ccsd_accum_sym_qab_tri_kernel<<<dim3(static_cast<unsigned int>(nq), static_cast<unsigned int>(npno), 1), 128, 0,
                                    stream>>>(nq, npno, d_full, d_tri, alpha);
    QSTORE_CHECK_CUDA(cudaGetLastError());
}

struct DlpnoQStateStore::Impl {
    struct PairLayout {
        int ij = -1;
        int naux = 0;
        int nlmo = 0;
        int npno = 0;
        size_t qma_row_el = 0;
        size_t qab_stored_row_el = 0;
        size_t qma_el = 0;
        size_t qab_stored_el = 0;
        // Element offsets for Tier 1 GPU pool
        size_t gpu_qma_off = 0;
        size_t gpu_qab_off = 0;
        // 4 KiB-aligned byte offsets for Tier 2 hugepage arena and Tier 3 NVMe file
        size_t byte_qma_off = 0;
        size_t byte_qab_off = 0;
    };

    struct WriteJob {
        int slot = 0;
        size_t dst_byte_off = 0;
        size_t nbytes = 0;
    };

    bool initialized = false;
    QStateTier tier = QStateTier::GpuResident;
    bool pack_qab_tri = true;
    bool store_qma = true;
    bool store_qab = true;
    int cuda_device = 0;

    std::vector<PairLayout> pairs;
    size_t tot_gpu_qma_el = 0;
    size_t tot_gpu_qab_el = 0;
    size_t tot_byte_size = 0;

    // Tier 1: GPU-resident flat pools
    QStoreDevBuf<double> d_qma_pool;
    QStoreDevBuf<double> d_qab_pool;

    // Tier 2: Pre-touched mmap + MADV_HUGEPAGE host arena
    void* mmap_base = nullptr;
    size_t mmap_len = 0;

    // Tier 3: Single 4 KiB-aligned POSIX NVMe spill file
    int spill_fd = -1;
    std::string spill_path;

    // Async 3-slot write pipeline (Tier 2 & Tier 3): all CUDA calls stay on the main thread so
    // background writer_thread executes pure host memcpy / POSIX pwrite (zero multi-threaded CUDA driver locks).
    static constexpr int kNumWriteSlots = 3;
    QStoreDevBuf<double> d_pack_tmp;
    QStorePinBuf<uint8_t> h_write_pin[kNumWriteSlots];
    cudaEvent_t ev_write_d2h[kNumWriteSlots] = {nullptr, nullptr, nullptr};
    int write_slot = 0;
    bool has_pending_write = false;
    WriteJob pending_write;
    std::thread writer_thread;
    std::mutex writer_mtx;
    std::condition_variable writer_cv;
    std::deque<WriteJob> writer_queue;
    bool write_slot_busy[kNumWriteSlots] = {false, false, false};
    bool writer_stop = false;
    std::exception_ptr writer_err = nullptr;

    // Streaming read pipeline (Tier 2 & Tier 3)
    QStoreDevBuf<double> d_qab_tri_tmp[2];
    QStorePinBuf<double> h_tile_qma_pin[2];
    QStorePinBuf<double> h_tile_qab_pin[2];
    cudaEvent_t ev_tile_h2d[2] = {nullptr, nullptr};
    cudaEvent_t ev_tile_unpack[2] = {nullptr, nullptr};
    bool tile_h2d_armed[2] = {false, false};
    bool tile_unpack_armed[2] = {false, false};
    int read_tile_slot = 0;

    // Tier 3 dedicated background NVMe prefetch thread (3-slot pinned ring; all CUDA allocs & event syncs stay on
    // the main thread so pf_thread executes pure POSIX pread with zero multi-threaded CUDA driver calls).
    static constexpr int kNumPfSlots = 3;
    enum class PfState { Free, Loading, Ready };
    struct PfSlot {
        PfState state = PfState::Free;
        int strong_idx = -1;
        bool oversized = false;
        QStorePinBuf<double> h_qma;
        QStorePinBuf<double> h_qab;
        cudaEvent_t ev_pin_free = nullptr;
        bool pin_free_armed = false;
    };
    PfSlot pf_slots[kNumPfSlots];
    int pf_in_flight_slot = -1;
    std::vector<int> pf_order;
    size_t pf_consumer_pos = 0;
    bool epoch_active = false;
    std::thread pf_thread;
    std::mutex pf_mtx;
    std::condition_variable pf_cv;
    bool pf_stop = false;
    std::exception_ptr pf_err = nullptr;

    void start_writer_thread() {
        if (writer_thread.joinable()) return;
        writer_stop = false;
        writer_err = nullptr;
        has_pending_write = false;
        for (int s = 0; s < kNumWriteSlots; ++s) {
            write_slot_busy[s] = false;
            if (!ev_write_d2h[s]) {
                QSTORE_CHECK_CUDA(cudaEventCreateWithFlags(&ev_write_d2h[s], cudaEventDisableTiming));
            }
        }
        write_slot = 0;
        writer_thread = std::thread([this]() {
            while (true) {
                WriteJob job;
                {
                    std::unique_lock<std::mutex> lk(writer_mtx);
                    writer_cv.wait(lk, [&]() { return writer_stop || !writer_queue.empty(); });
                    if (writer_queue.empty()) {
                        if (writer_stop) break;
                        continue;
                    }
                    job = writer_queue.front();
                    writer_queue.pop_front();
                }

                try {
                    const uint8_t* src = h_write_pin[job.slot].get();
                    if (tier == QStateTier::HostFlatPacked) {
                        uint8_t* dst = static_cast<uint8_t*>(mmap_base) + job.dst_byte_off;
                        parallel_memcpy_bytes(dst, src, job.nbytes);
                    } else if (tier == QStateTier::NvmeSpill) {
                        pwrite_all(spill_fd, src, job.nbytes, static_cast<off_t>(job.dst_byte_off));
                    }
                } catch (...) {
                    std::lock_guard<std::mutex> lk(writer_mtx);
                    if (!writer_err) writer_err = std::current_exception();
                }

                {
                    std::lock_guard<std::mutex> lk(writer_mtx);
                    write_slot_busy[job.slot] = false;
                }
                writer_cv.notify_all();
            }
        });
    }

    void submit_pending_write() {
        if (!has_pending_write) return;
        const WriteJob job = pending_write;
        has_pending_write = false;
        const cudaError_t cerr = cudaEventSynchronize(ev_write_d2h[job.slot]);
        if (cerr != cudaSuccess) {
            {
                std::lock_guard<std::mutex> lk(writer_mtx);
                write_slot_busy[job.slot] = false;
            }
            writer_cv.notify_all();
            std::ostringstream oss;
            oss << "DLPNO QStateStore writer cudaEventSynchronize failed: " << cudaGetErrorString(cerr);
            throw PSIEXCEPTION(oss.str());
        }
        {
            std::lock_guard<std::mutex> lk(writer_mtx);
            writer_queue.push_back(job);
        }
        writer_cv.notify_all();
    }

    void enqueue_write_chunk(const void* d_src, size_t dst_byte_off, size_t nbytes, cudaStream_t stream) {
        if (nbytes == 0) return;
        const int s = write_slot;
        {
            std::unique_lock<std::mutex> lk(writer_mtx);
            writer_cv.wait(lk, [&]() { return !write_slot_busy[s] || writer_err != nullptr; });
            if (writer_err) {
                std::exception_ptr err = writer_err;
                writer_err = nullptr;
                lk.unlock();
                std::rethrow_exception(err);
            }
            write_slot_busy[s] = true;
        }
        try {
            h_write_pin[s].ensure(nbytes, "QStateStore h_write_pin");
            QSTORE_CHECK_CUDA(cudaMemcpyAsync(h_write_pin[s].get(), d_src, nbytes,
                                              cudaMemcpyDeviceToHost, stream));
            QSTORE_CHECK_CUDA(cudaEventRecord(ev_write_d2h[s], stream));
        } catch (...) {
            {
                std::lock_guard<std::mutex> lk(writer_mtx);
                write_slot_busy[s] = false;
            }
            writer_cv.notify_all();
            throw;
        }
        // Synchronize the PREVIOUS chunk's D2H on the main thread and dispatch it to writer_thread while
        // slot `s` executes D2H concurrently on the GPU.
        try {
            submit_pending_write();
        } catch (...) {
            (void)cudaEventSynchronize(ev_write_d2h[s]);
            {
                std::lock_guard<std::mutex> lk(writer_mtx);
                write_slot_busy[s] = false;
            }
            writer_cv.notify_all();
            throw;
        }
        pending_write = {s, dst_byte_off, nbytes};
        has_pending_write = true;
        write_slot = (write_slot + 1) % kNumWriteSlots;
    }

    void flush_writes_internal() {
        if (!writer_thread.joinable()) return;
        submit_pending_write();
        std::unique_lock<std::mutex> lk(writer_mtx);
        writer_cv.wait(lk, [&]() {
            if (!writer_queue.empty()) return false;
            for (int s = 0; s < kNumWriteSlots; ++s) {
                if (write_slot_busy[s]) return false;
            }
            return true;
        });
        if (writer_err) {
            std::exception_ptr err = writer_err;
            writer_err = nullptr;
            lk.unlock();
            std::rethrow_exception(err);
        }
    }

    void stop_writer_thread() noexcept {
        if (has_pending_write) {
            if (ev_write_d2h[pending_write.slot]) {
                (void)cudaEventSynchronize(ev_write_d2h[pending_write.slot]);
            }
            write_slot_busy[pending_write.slot] = false;
            has_pending_write = false;
        }
        if (writer_thread.joinable()) {
            {
                std::lock_guard<std::mutex> lk(writer_mtx);
                writer_stop = true;
            }
            writer_cv.notify_all();
            writer_thread.join();
        }
        writer_queue.clear();
        for (int s = 0; s < kNumWriteSlots; ++s) {
            write_slot_busy[s] = false;
        }
        writer_err = nullptr;
        for (int s = 0; s < kNumWriteSlots; ++s) {
            h_write_pin[s].reset();
            if (ev_write_d2h[s]) {
                cudaEventDestroy(ev_write_d2h[s]);
                ev_write_d2h[s] = nullptr;
            }
        }
        d_pack_tmp.reset();
    }

    void reclaim_in_flight_pf_slot() {
        if (pf_in_flight_slot < 0) return;
        const int prev = pf_in_flight_slot;
        pf_in_flight_slot = -1;
        if (pf_slots[prev].pin_free_armed && pf_slots[prev].ev_pin_free) {
            QSTORE_CHECK_CUDA(cudaEventSynchronize(pf_slots[prev].ev_pin_free));
            pf_slots[prev].pin_free_armed = false;
        }
        {
            std::lock_guard<std::mutex> lk(pf_mtx);
            pf_slots[prev].state = PfState::Free;
        }
        pf_cv.notify_all();
    }

    void stop_prefetch_thread() noexcept {
        if (pf_thread.joinable()) {
            {
                std::lock_guard<std::mutex> lk(pf_mtx);
                pf_stop = true;
            }
            pf_cv.notify_all();
            pf_thread.join();
        }
        epoch_active = false;
        pf_order.clear();
        pf_consumer_pos = 0;
        pf_in_flight_slot = -1;
        pf_err = nullptr;
        for (int s = 0; s < kNumPfSlots; ++s) {
            if (pf_slots[s].pin_free_armed && pf_slots[s].ev_pin_free) {
                (void)cudaEventSynchronize(pf_slots[s].ev_pin_free);
                pf_slots[s].pin_free_armed = false;
            }
            pf_slots[s].state = PfState::Free;
            pf_slots[s].strong_idx = -1;
            pf_slots[s].oversized = false;
        }
    }

    void ensure_read_events() {
        for (int s = 0; s < 2; ++s) {
            if (!ev_tile_h2d[s]) {
                QSTORE_CHECK_CUDA(cudaEventCreateWithFlags(&ev_tile_h2d[s], cudaEventDisableTiming));
            }
            if (!ev_tile_unpack[s]) {
                QSTORE_CHECK_CUDA(cudaEventCreateWithFlags(&ev_tile_unpack[s], cudaEventDisableTiming));
            }
        }
        for (int s = 0; s < kNumPfSlots; ++s) {
            if (!pf_slots[s].ev_pin_free) {
                QSTORE_CHECK_CUDA(cudaEventCreateWithFlags(&pf_slots[s].ev_pin_free, cudaEventDisableTiming));
            }
        }
    }

    void release() noexcept {
        stop_prefetch_thread();
        stop_writer_thread();

        for (int s = 0; s < 2; ++s) {
            if (tile_h2d_armed[s] && ev_tile_h2d[s]) {
                (void)cudaEventSynchronize(ev_tile_h2d[s]);
            }
            if (tile_unpack_armed[s] && ev_tile_unpack[s]) {
                (void)cudaEventSynchronize(ev_tile_unpack[s]);
            }
            tile_h2d_armed[s] = false;
            tile_unpack_armed[s] = false;
            if (ev_tile_h2d[s]) {
                cudaEventDestroy(ev_tile_h2d[s]);
                ev_tile_h2d[s] = nullptr;
            }
            if (ev_tile_unpack[s]) {
                cudaEventDestroy(ev_tile_unpack[s]);
                ev_tile_unpack[s] = nullptr;
            }
            d_qab_tri_tmp[s].reset();
            h_tile_qma_pin[s].reset();
            h_tile_qab_pin[s].reset();
        }
        for (int s = 0; s < kNumPfSlots; ++s) {
            if (pf_slots[s].ev_pin_free) {
                cudaEventDestroy(pf_slots[s].ev_pin_free);
                pf_slots[s].ev_pin_free = nullptr;
            }
            pf_slots[s].h_qma.reset();
            pf_slots[s].h_qab.reset();
        }

        d_qma_pool.reset();
        d_qab_pool.reset();

        if (mmap_base && mmap_base != MAP_FAILED && mmap_len > 0) {
            ::munmap(mmap_base, mmap_len);
        }
        mmap_base = nullptr;
        mmap_len = 0;

        if (spill_fd >= 0) {
            ::close(spill_fd);
            spill_fd = -1;
        }
        if (!spill_path.empty()) {
            ::unlink(spill_path.c_str());
            spill_path.clear();
        }

        pairs.clear();
        tot_gpu_qma_el = 0;
        tot_gpu_qab_el = 0;
        tot_byte_size = 0;
        read_tile_slot = 0;
        initialized = false;
    }

    ~Impl() noexcept { release(); }
};

DlpnoQStateStore::DlpnoQStateStore() : impl_(std::make_unique<Impl>()) {}
DlpnoQStateStore::~DlpnoQStateStore() noexcept {
    if (impl_) impl_->release();
}

void DlpnoQStateStore::init(const std::vector<PairDesc>& strong_pairs,
                            QStateTier tier,
                            bool pack_qab_tri,
                            const std::string& spill_dir,
                            bool store_qma,
                            bool store_qab) {
    impl_->release();
    cuest_common::ensure_cuest_initialized();
    QSTORE_CHECK_CUDA(cudaGetDevice(&impl_->cuda_device));

    impl_->tier = tier;
    impl_->pack_qab_tri = pack_qab_tri;
    impl_->store_qma = store_qma;
    impl_->store_qab = store_qab;
    impl_->pairs.resize(strong_pairs.size());

    size_t gpu_qma_cur = 0;
    size_t gpu_qab_cur = 0;
    size_t byte_cur = 0;

    for (size_t s = 0; s < strong_pairs.size(); ++s) {
        const auto& src = strong_pairs[s];
        auto& pl = impl_->pairs[s];
        pl.ij = src.ij;
        pl.naux = src.naux;
        pl.nlmo = src.nlmo;
        pl.npno = src.npno;
        pl.qma_row_el = static_cast<size_t>(src.nlmo) * static_cast<size_t>(src.npno);
        pl.qab_stored_row_el = pack_qab_tri ? qab_tri_row_elems(src.npno)
                                            : (static_cast<size_t>(src.npno) * static_cast<size_t>(src.npno));
        pl.qma_el = store_qma ? (static_cast<size_t>(src.naux) * pl.qma_row_el) : 0ULL;
        pl.qab_stored_el = store_qab ? (static_cast<size_t>(src.naux) * pl.qab_stored_row_el) : 0ULL;

        pl.gpu_qma_off = gpu_qma_cur;
        gpu_qma_cur += pl.qma_el;
        pl.gpu_qab_off = gpu_qab_cur;
        gpu_qab_cur += pl.qab_stored_el;

        pl.byte_qma_off = byte_cur;
        if (pl.qma_el > 0) {
            byte_cur = align_up(byte_cur + pl.qma_el * sizeof(double), kAlign4K);
        }
        pl.byte_qab_off = byte_cur;
        if (pl.qab_stored_el > 0) {
            byte_cur = align_up(byte_cur + pl.qab_stored_el * sizeof(double), kAlign4K);
        }
    }

    impl_->tot_gpu_qma_el = gpu_qma_cur;
    impl_->tot_gpu_qab_el = gpu_qab_cur;
    impl_->tot_byte_size = byte_cur;

    if (tier == QStateTier::GpuResident) {
        if (gpu_qma_cur > 0) {
            impl_->d_qma_pool.ensure(gpu_qma_cur, "QStateStore d_qma_pool");
        }
        if (gpu_qab_cur > 0) {
            impl_->d_qab_pool.ensure(gpu_qab_cur, "QStateStore d_qab_pool");
        }
    } else if (tier == QStateTier::HostFlatPacked) {
        if (byte_cur > 0) {
            const size_t map_align = (byte_cur >= kAlign2M) ? kAlign2M : kAlign4K;
            const size_t len = align_up(byte_cur, map_align);
            void* ptr = ::mmap(nullptr, len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (ptr == MAP_FAILED) {
                std::ostringstream oss;
                oss << "DLPNO QStateStore mmap failed for HostFlatPacked arena (" << len
                    << " B): " << std::strerror(errno);
                throw PSIEXCEPTION(oss.str());
            }
            impl_->mmap_base = ptr;
            impl_->mmap_len = len;
#ifdef MADV_HUGEPAGE
            (void)::madvise(ptr, len, MADV_HUGEPAGE);
#endif
            // Parallel first-touch of every 4 KiB page up front so D2H writes never hit synchronous
            // single-threaded page-fault storms (promotes transparently to 2 MiB THP when enabled).
            // Uses qstore_parallel_for so it runs genuinely multi-threaded even when nvcc compiles
            // without -fopenmp (Psi4 CMake enables OpenMP only on CXX).
            auto* base = static_cast<volatile uint8_t*>(ptr);
            constexpr size_t kTouchChunk = 2ULL << 20;
            const size_t n_chunks = (len + kTouchChunk - 1ULL) / kTouchChunk;
            const size_t n_touch_threads = std::min(n_chunks, qstore_host_threads());
            const auto t_touch0 = std::chrono::steady_clock::now();
            qstore_parallel_for(n_chunks, n_touch_threads, [&](size_t c) {
                const size_t start = c * kTouchChunk;
                const size_t end = std::min(len, start + kTouchChunk);
                for (size_t off = start; off < end; off += kAlign4K) {
                    base[off] = 0;
                }
            });
            if (len >= (1ULL << 30) && outfile) {
                const double touch_s =
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - t_touch0).count();
                outfile->Printf(
                    "    DLPNO QStateStore HostFlatPacked: pre-touched %.2f GiB across %zu threads in %.2fs\n",
                    static_cast<double>(len) / (1024.0 * 1024.0 * 1024.0), n_touch_threads, touch_s);
            }
            impl_->start_writer_thread();
        }
    } else if (tier == QStateTier::NvmeSpill) {
        if (byte_cur > 0) {
            const std::string dir = resolve_spill_dir(spill_dir);
            const pid_t pid = ::getpid();
            int fd = -1;
            std::string chosen_path;
            for (int attempt = 0; attempt < 64; ++attempt) {
                const uint64_t seq = g_spill_file_counter.fetch_add(1, std::memory_order_relaxed);
                std::ostringstream path_ss;
                path_ss << dir << "/psi4_dlpno_qstate." << static_cast<long long>(pid) << "." << seq << ".bin";
                chosen_path = path_ss.str();
                fd = ::open(chosen_path.c_str(), O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
                if (fd >= 0) break;
                if (errno != EEXIST) break;
            }
            if (fd < 0) {
                std::ostringstream oss;
                oss << "DLPNO QStateStore failed to create NVMe spill file in '" << dir
                    << "' (tried '" << chosen_path << "'): " << std::strerror(errno);
                throw PSIEXCEPTION(oss.str());
            }
            impl_->spill_fd = fd;
            impl_->spill_path = std::move(chosen_path);
            impl_->start_writer_thread();
        }
    }

    if ((tier == QStateTier::HostFlatPacked || tier == QStateTier::NvmeSpill) && pack_qab_tri && store_qab &&
        byte_cur > 0) {
        size_t max_pack_el = 0;
        for (const auto& pl : impl_->pairs) {
            if (pl.qab_stored_el == 0) continue;
            const size_t tri_row_bytes = pl.qab_stored_row_el * sizeof(double);
            const int nq_chunk = static_cast<int>(std::max<size_t>(
                1ULL, std::min<size_t>(pl.naux, kWriteChunkBytes / std::max<size_t>(1ULL, tri_row_bytes))));
            max_pack_el = std::max(max_pack_el, static_cast<size_t>(nq_chunk) * pl.qab_stored_row_el);
        }
        if (max_pack_el > 0) {
            impl_->d_pack_tmp.ensure(max_pack_el, "QStateStore d_pack_tmp");
        }
    }

    impl_->initialized = true;
}

void DlpnoQStateStore::put_qma_from_device(int strong_idx, const double* d_B_ov, cudaStream_t stream) {
    if (!impl_->initialized || !impl_->store_qma) return;
    if (strong_idx < 0 || static_cast<size_t>(strong_idx) >= impl_->pairs.size()) {
        throw PSIEXCEPTION("DLPNO QStateStore put_qma_from_device: strong_idx out of range.");
    }
    const auto& pl = impl_->pairs[strong_idx];
    if (pl.qma_el == 0) return;

    if (impl_->tier == QStateTier::GpuResident) {
        QSTORE_CHECK_CUDA(cudaMemcpyAsync(impl_->d_qma_pool.get() + pl.gpu_qma_off, d_B_ov,
                                          pl.qma_el * sizeof(double), cudaMemcpyDeviceToDevice, stream));
        return;
    }

    const size_t total_bytes = pl.qma_el * sizeof(double);
    size_t off = 0;
    while (off < total_bytes) {
        const size_t chunk = std::min(kWriteChunkBytes, total_bytes - off);
        impl_->enqueue_write_chunk(reinterpret_cast<const uint8_t*>(d_B_ov) + off,
                                   pl.byte_qma_off + off, chunk, stream);
        off += chunk;
    }
}

void DlpnoQStateStore::put_qab_from_device(int strong_idx, const double* d_B_vv, cudaStream_t stream) {
    if (!impl_->initialized || !impl_->store_qab) return;
    if (strong_idx < 0 || static_cast<size_t>(strong_idx) >= impl_->pairs.size()) {
        throw PSIEXCEPTION("DLPNO QStateStore put_qab_from_device: strong_idx out of range.");
    }
    const auto& pl = impl_->pairs[strong_idx];
    if (pl.qab_stored_el == 0) return;

    if (impl_->tier == QStateTier::GpuResident) {
        double* dst = impl_->d_qab_pool.get() + pl.gpu_qab_off;
        if (impl_->pack_qab_tri) {
            dlpno_pack_sym_qab_device(pl.naux, pl.npno, d_B_vv, dst, stream);
        } else {
            QSTORE_CHECK_CUDA(cudaMemcpyAsync(dst, d_B_vv, pl.qab_stored_el * sizeof(double),
                                              cudaMemcpyDeviceToDevice, stream));
        }
        return;
    }

    if (!impl_->pack_qab_tri) {
        const size_t total_bytes = pl.qab_stored_el * sizeof(double);
        size_t off = 0;
        while (off < total_bytes) {
            const size_t chunk = std::min(kWriteChunkBytes, total_bytes - off);
            impl_->enqueue_write_chunk(reinterpret_cast<const uint8_t*>(d_B_vv) + off,
                                       pl.byte_qab_off + off, chunk, stream);
            off += chunk;
        }
        return;
    }

    // Packed lower-triangle write: pack in q-slices bounded by kWriteChunkBytes so neither
    // d_pack_tmp nor h_write_pin grows unboundedly on huge pairs.
    const size_t vv_row_el = static_cast<size_t>(pl.npno) * static_cast<size_t>(pl.npno);
    const size_t tri_row_bytes = pl.qab_stored_row_el * sizeof(double);
    const int nq_chunk = static_cast<int>(
        std::max<size_t>(1ULL, std::min<size_t>(pl.naux, kWriteChunkBytes / std::max<size_t>(1ULL, tri_row_bytes))));
    const size_t need_pack_el = static_cast<size_t>(nq_chunk) * pl.qab_stored_row_el;
    if (need_pack_el > impl_->d_pack_tmp.capacity() && impl_->d_pack_tmp.capacity() > 0) {
        QSTORE_CHECK_CUDA(cudaStreamSynchronize(stream));
    }
    impl_->d_pack_tmp.ensure(need_pack_el, "QStateStore d_pack_tmp");

    for (int q0 = 0; q0 < pl.naux; q0 += nq_chunk) {
        const int nq = std::min(nq_chunk, pl.naux - q0);
        const size_t chunk_el = static_cast<size_t>(nq) * pl.qab_stored_row_el;
        const size_t dst_off = pl.byte_qab_off + static_cast<size_t>(q0) * tri_row_bytes;
        dlpno_pack_sym_qab_device(nq, pl.npno, d_B_vv + static_cast<size_t>(q0) * vv_row_el,
                                  impl_->d_pack_tmp.get(), stream);
        impl_->enqueue_write_chunk(impl_->d_pack_tmp.get(), dst_off, chunk_el * sizeof(double), stream);
    }
}

void DlpnoQStateStore::flush_writes() {
    if (!impl_->initialized) return;
    if (impl_->tier == QStateTier::GpuResident) return;
    impl_->flush_writes_internal();
    impl_->stop_writer_thread();
}

void DlpnoQStateStore::begin_read_epoch(const std::vector<int>& strong_order) {
    if (!impl_->initialized || impl_->tier == QStateTier::GpuResident) return;
    impl_->stop_prefetch_thread();
    impl_->ensure_read_events();
    impl_->read_tile_slot = 0;

    if (impl_->tier != QStateTier::NvmeSpill || strong_order.empty() || impl_->spill_fd < 0) {
        impl_->epoch_active = true;
        return;
    }

    impl_->pf_order.clear();
    impl_->pf_order.reserve(strong_order.size());
    for (int sidx : strong_order) {
        if (sidx < 0 || static_cast<size_t>(sidx) >= impl_->pairs.size()) continue;
        const auto& pl = impl_->pairs[sidx];
        if (pl.qma_el > 0 || pl.qab_stored_el > 0) {
            impl_->pf_order.push_back(sidx);
        }
    }
    if (impl_->pf_order.empty()) {
        impl_->epoch_active = true;
        return;
    }
    // Pre-allocate all pinned prefetch slot buffers ONCE on the main thread before spawning pf_thread
    // so pf_thread executes pure POSIX pread with zero CUDA API calls.
    size_t max_pf_qma_el = 0;
    size_t max_pf_qab_el = 0;
    for (int sidx : impl_->pf_order) {
        const auto& pl = impl_->pairs[sidx];
        const size_t pair_bytes = (pl.qma_el + pl.qab_stored_el) * sizeof(double);
        if (pair_bytes <= kMaxPairPrefetchBytes) {
            max_pf_qma_el = std::max(max_pf_qma_el, pl.qma_el);
            max_pf_qab_el = std::max(max_pf_qab_el, pl.qab_stored_el);
        }
    }
    impl_->pf_consumer_pos = 0;
    impl_->pf_in_flight_slot = -1;
    impl_->pf_stop = false;
    impl_->pf_err = nullptr;
    for (int s = 0; s < Impl::kNumPfSlots; ++s) {
        if (max_pf_qma_el > 0) {
            impl_->pf_slots[s].h_qma.ensure(max_pf_qma_el, "QStateStore pf h_qma");
        }
        if (max_pf_qab_el > 0) {
            impl_->pf_slots[s].h_qab.ensure(max_pf_qab_el, "QStateStore pf h_qab");
        }
        impl_->pf_slots[s].state = Impl::PfState::Free;
        impl_->pf_slots[s].strong_idx = -1;
        impl_->pf_slots[s].oversized = false;
        impl_->pf_slots[s].pin_free_armed = false;
    }

    impl_->epoch_active = true;
    impl_->pf_thread = std::thread([this]() {
        const size_t n_ord = impl_->pf_order.size();
        for (size_t idx = 0; idx < n_ord; ++idx) {
            const int slot = static_cast<int>(idx % static_cast<size_t>(Impl::kNumPfSlots));
            const int sidx = impl_->pf_order[idx];
            auto& pf = impl_->pf_slots[slot];

            // Wait until consumer has synchronized H2D and freed this slot.
            {
                std::unique_lock<std::mutex> lk(impl_->pf_mtx);
                impl_->pf_cv.wait(lk, [&]() {
                    return impl_->pf_stop || pf.state == Impl::PfState::Free;
                });
                if (impl_->pf_stop) return;
                pf.state = Impl::PfState::Loading;
            }

            try {
                const auto& pl = impl_->pairs[sidx];
                const size_t qma_bytes = pl.qma_el * sizeof(double);
                const size_t qab_bytes = pl.qab_stored_el * sizeof(double);
                const bool oversized = (qma_bytes + qab_bytes > kMaxPairPrefetchBytes);
                pf.strong_idx = sidx;
                pf.oversized = oversized;

                if (!oversized) {
                    if (pl.qma_el > 0) {
                        pread_all(impl_->spill_fd, pf.h_qma.get(), qma_bytes,
                                  static_cast<off_t>(pl.byte_qma_off));
                    }
                    if (pl.qab_stored_el > 0) {
                        pread_all(impl_->spill_fd, pf.h_qab.get(), qab_bytes,
                                  static_cast<off_t>(pl.byte_qab_off));
                    }
                }
            } catch (...) {
                std::lock_guard<std::mutex> lk(impl_->pf_mtx);
                if (!impl_->pf_err) impl_->pf_err = std::current_exception();
                pf.state = Impl::PfState::Ready;
                impl_->pf_cv.notify_all();
                return;
            }

            {
                std::lock_guard<std::mutex> lk(impl_->pf_mtx);
                pf.state = Impl::PfState::Ready;
            }
            impl_->pf_cv.notify_all();
        }
    });
}

void DlpnoQStateStore::stage_pair_tile_to_device(int strong_idx,
                                                 int q0,
                                                 int nq,
                                                 double* d_qma_dst,
                                                 double* d_qab_full_dst,
                                                 cudaStream_t copy_stream,
                                                 cudaStream_t compute_stream) {
    if (!impl_->initialized || nq <= 0) return;
    if (strong_idx < 0 || static_cast<size_t>(strong_idx) >= impl_->pairs.size()) {
        throw PSIEXCEPTION("DLPNO QStateStore stage_pair_tile_to_device: strong_idx out of range.");
    }
    const auto& pl = impl_->pairs[strong_idx];
    const bool need_qma = (d_qma_dst != nullptr && impl_->store_qma && pl.qma_row_el > 0);
    const bool need_qab = (d_qab_full_dst != nullptr && impl_->store_qab && pl.qab_stored_row_el > 0);
    if (!need_qma && !need_qab) return;

    const size_t qma_tile_el = need_qma ? (static_cast<size_t>(nq) * pl.qma_row_el) : 0ULL;
    const size_t qab_tile_el = need_qab ? (static_cast<size_t>(nq) * pl.qab_stored_row_el) : 0ULL;

    if (impl_->tier == QStateTier::GpuResident) {
        if (need_qma) {
            const double* src = impl_->d_qma_pool.get() + pl.gpu_qma_off + static_cast<size_t>(q0) * pl.qma_row_el;
            QSTORE_CHECK_CUDA(cudaMemcpyAsync(d_qma_dst, src, qma_tile_el * sizeof(double),
                                              cudaMemcpyDeviceToDevice, compute_stream));
        }
        if (need_qab) {
            unpack_qab_tile_device(strong_idx, q0, nq, d_qab_full_dst, compute_stream);
        }
        return;
    }

    impl_->ensure_read_events();
    const int tslot = impl_->read_tile_slot;
    impl_->read_tile_slot ^= 1;

    // Ensure previous unpack on compute_stream has finished reading d_qab_tri_tmp[tslot]
    // before copy_stream overwrites (or cudaFree/reallocates) it.
    if (need_qab && impl_->pack_qab_tri) {
        if (impl_->tile_unpack_armed[tslot]) {
            if (qab_tile_el > impl_->d_qab_tri_tmp[tslot].capacity()) {
                QSTORE_CHECK_CUDA(cudaEventSynchronize(impl_->ev_tile_unpack[tslot]));
            } else if (copy_stream != compute_stream) {
                QSTORE_CHECK_CUDA(cudaStreamWaitEvent(copy_stream, impl_->ev_tile_unpack[tslot], 0));
            }
            impl_->tile_unpack_armed[tslot] = false;
        }
        impl_->d_qab_tri_tmp[tslot].ensure(qab_tile_el, "QStateStore d_qab_tri_tmp");
    }

    // Check if we have a prefetched NVMe slot ready for this pair in the active epoch.
    const bool use_pf_slot = (impl_->tier == QStateTier::NvmeSpill && impl_->epoch_active &&
                              impl_->pf_thread.joinable() && impl_->pf_consumer_pos < impl_->pf_order.size() &&
                              impl_->pf_order[impl_->pf_consumer_pos] == strong_idx);

    if (use_pf_slot) {
        const int pf_idx = static_cast<int>(impl_->pf_consumer_pos % static_cast<size_t>(Impl::kNumPfSlots));
        auto& pf = impl_->pf_slots[pf_idx];
        {
            std::unique_lock<std::mutex> lk(impl_->pf_mtx);
            impl_->pf_cv.wait(lk, [&]() {
                return (pf.state == Impl::PfState::Ready && pf.strong_idx == strong_idx) ||
                       impl_->pf_err != nullptr;
            });
            if (impl_->pf_err) {
                std::exception_ptr err = impl_->pf_err;
                impl_->pf_err = nullptr;
                lk.unlock();
                std::rethrow_exception(err);
            }
        }

        if (!pf.oversized) {
            if (need_qma) {
                const double* h_src = pf.h_qma.get() + static_cast<size_t>(q0) * pl.qma_row_el;
                QSTORE_CHECK_CUDA(cudaMemcpyAsync(d_qma_dst, h_src, qma_tile_el * sizeof(double),
                                                  cudaMemcpyHostToDevice, copy_stream));
            }
            if (need_qab) {
                const double* h_src = pf.h_qab.get() + static_cast<size_t>(q0) * pl.qab_stored_row_el;
                double* d_h2d_dst = impl_->pack_qab_tri ? impl_->d_qab_tri_tmp[tslot].get() : d_qab_full_dst;
                QSTORE_CHECK_CUDA(cudaMemcpyAsync(d_h2d_dst, h_src, qab_tile_el * sizeof(double),
                                                  cudaMemcpyHostToDevice, copy_stream));
            }
            QSTORE_CHECK_CUDA(cudaEventRecord(impl_->ev_tile_h2d[tslot], copy_stream));
            impl_->tile_h2d_armed[tslot] = true;
            if (compute_stream != copy_stream) {
                QSTORE_CHECK_CUDA(cudaStreamWaitEvent(compute_stream, impl_->ev_tile_h2d[tslot], 0));
            }
            if (need_qab && impl_->pack_qab_tri) {
                dlpno_unpack_sym_qab_device(nq, pl.npno, impl_->d_qab_tri_tmp[tslot].get(), d_qab_full_dst,
                                            compute_stream);
                QSTORE_CHECK_CUDA(cudaEventRecord(impl_->ev_tile_unpack[tslot], compute_stream));
                impl_->tile_unpack_armed[tslot] = true;
            }

            // Record completion event for this slot, reclaim the previous pair's in-flight slot on the
            // main thread, and park this slot as the single in-flight slot until the next pair finishes H2D.
            if (q0 + nq >= pl.naux) {
                QSTORE_CHECK_CUDA(cudaEventRecord(pf.ev_pin_free, copy_stream));
                pf.pin_free_armed = true;
                impl_->reclaim_in_flight_pf_slot();
                impl_->pf_in_flight_slot = pf_idx;
                impl_->pf_consumer_pos++;
            }
            return;
        }

        // Oversized pair (> kMaxPairPrefetchBytes): fall through to chunked direct pread below,
        // releasing the prefetch slot on the pair's last q-tile.
        if (q0 + nq >= pl.naux) {
            impl_->reclaim_in_flight_pf_slot();
            pf.pin_free_armed = false;
            {
                std::lock_guard<std::mutex> lk(impl_->pf_mtx);
                pf.state = Impl::PfState::Free;
            }
            impl_->pf_consumer_pos++;
            impl_->pf_cv.notify_all();
        }
    }

    // Tier 2 (HostFlatPacked) or Tier 3 direct-slice fallback (oversized pair or outside read epoch):
    // Wait only for this tile slot's previous H2D before refilling h_tile_*_pin[tslot].
    if (impl_->tile_h2d_armed[tslot]) {
        QSTORE_CHECK_CUDA(cudaEventSynchronize(impl_->ev_tile_h2d[tslot]));
        impl_->tile_h2d_armed[tslot] = false;
    }

    if (need_qma) {
        impl_->h_tile_qma_pin[tslot].ensure(qma_tile_el, "QStateStore h_tile_qma_pin");
        const size_t byte_off = pl.byte_qma_off + static_cast<size_t>(q0) * pl.qma_row_el * sizeof(double);
        if (impl_->tier == QStateTier::HostFlatPacked) {
            const uint8_t* src = static_cast<const uint8_t*>(impl_->mmap_base) + byte_off;
            parallel_memcpy_bytes(impl_->h_tile_qma_pin[tslot].get(), src, qma_tile_el * sizeof(double));
        } else {
            pread_all(impl_->spill_fd, impl_->h_tile_qma_pin[tslot].get(), qma_tile_el * sizeof(double),
                      static_cast<off_t>(byte_off));
        }
        QSTORE_CHECK_CUDA(cudaMemcpyAsync(d_qma_dst, impl_->h_tile_qma_pin[tslot].get(),
                                          qma_tile_el * sizeof(double), cudaMemcpyHostToDevice, copy_stream));
    }

    if (need_qab) {
        impl_->h_tile_qab_pin[tslot].ensure(qab_tile_el, "QStateStore h_tile_qab_pin");
        const size_t byte_off = pl.byte_qab_off + static_cast<size_t>(q0) * pl.qab_stored_row_el * sizeof(double);
        if (impl_->tier == QStateTier::HostFlatPacked) {
            const uint8_t* src = static_cast<const uint8_t*>(impl_->mmap_base) + byte_off;
            parallel_memcpy_bytes(impl_->h_tile_qab_pin[tslot].get(), src, qab_tile_el * sizeof(double));
        } else {
            pread_all(impl_->spill_fd, impl_->h_tile_qab_pin[tslot].get(), qab_tile_el * sizeof(double),
                      static_cast<off_t>(byte_off));
        }
        double* d_h2d_dst = impl_->pack_qab_tri ? impl_->d_qab_tri_tmp[tslot].get() : d_qab_full_dst;
        QSTORE_CHECK_CUDA(cudaMemcpyAsync(d_h2d_dst, impl_->h_tile_qab_pin[tslot].get(),
                                          qab_tile_el * sizeof(double), cudaMemcpyHostToDevice, copy_stream));
    }

    QSTORE_CHECK_CUDA(cudaEventRecord(impl_->ev_tile_h2d[tslot], copy_stream));
    impl_->tile_h2d_armed[tslot] = true;
    if (compute_stream != copy_stream) {
        QSTORE_CHECK_CUDA(cudaStreamWaitEvent(compute_stream, impl_->ev_tile_h2d[tslot], 0));
    }
    if (need_qab && impl_->pack_qab_tri) {
        dlpno_unpack_sym_qab_device(nq, pl.npno, impl_->d_qab_tri_tmp[tslot].get(), d_qab_full_dst, compute_stream);
        QSTORE_CHECK_CUDA(cudaEventRecord(impl_->ev_tile_unpack[tslot], compute_stream));
        impl_->tile_unpack_armed[tslot] = true;
    }
}

void DlpnoQStateStore::end_read_epoch() {
    if (!impl_->initialized) return;
    impl_->stop_prefetch_thread();
    for (int s = 0; s < 2; ++s) {
        if (impl_->tile_h2d_armed[s] && impl_->ev_tile_h2d[s]) {
            QSTORE_CHECK_CUDA(cudaEventSynchronize(impl_->ev_tile_h2d[s]));
            impl_->tile_h2d_armed[s] = false;
        }
        if (impl_->tile_unpack_armed[s] && impl_->ev_tile_unpack[s]) {
            QSTORE_CHECK_CUDA(cudaEventSynchronize(impl_->ev_tile_unpack[s]));
            impl_->tile_unpack_armed[s] = false;
        }
    }
}

const double* DlpnoQStateStore::device_qma_ptr(int strong_idx) const noexcept {
    if (!impl_->initialized || impl_->tier != QStateTier::GpuResident || !impl_->store_qma) return nullptr;
    if (strong_idx < 0 || static_cast<size_t>(strong_idx) >= impl_->pairs.size()) return nullptr;
    return impl_->d_qma_pool.get() + impl_->pairs[strong_idx].gpu_qma_off;
}

const double* DlpnoQStateStore::device_qab_ptr(int strong_idx) const noexcept {
    if (!impl_->initialized || impl_->tier != QStateTier::GpuResident || !impl_->store_qab) return nullptr;
    if (strong_idx < 0 || static_cast<size_t>(strong_idx) >= impl_->pairs.size()) return nullptr;
    return impl_->d_qab_pool.get() + impl_->pairs[strong_idx].gpu_qab_off;
}

void DlpnoQStateStore::unpack_qab_tile_device(int strong_idx,
                                              int q0,
                                              int nq,
                                              double* d_full_dst,
                                              cudaStream_t stream) const {
    if (!impl_->initialized || impl_->tier != QStateTier::GpuResident || !impl_->store_qab || nq <= 0) return;
    if (strong_idx < 0 || static_cast<size_t>(strong_idx) >= impl_->pairs.size()) {
        throw PSIEXCEPTION("DLPNO QStateStore unpack_qab_tile_device: strong_idx out of range.");
    }
    const auto& pl = impl_->pairs[strong_idx];
    if (pl.npno <= 0) return;
    const double* src = impl_->d_qab_pool.get() + pl.gpu_qab_off + static_cast<size_t>(q0) * pl.qab_stored_row_el;
    if (impl_->pack_qab_tri) {
        dlpno_unpack_sym_qab_device(nq, pl.npno, src, d_full_dst, stream);
    } else {
        const size_t el = static_cast<size_t>(nq) * static_cast<size_t>(pl.npno) * static_cast<size_t>(pl.npno);
        QSTORE_CHECK_CUDA(cudaMemcpyAsync(d_full_dst, src, el * sizeof(double), cudaMemcpyDeviceToDevice, stream));
    }
}

void DlpnoQStateStore::read_pair_to_host(int strong_idx, double* h_qma_out, double* h_qab_full_out) const {
    if (!impl_->initialized) return;
    if (strong_idx < 0 || static_cast<size_t>(strong_idx) >= impl_->pairs.size()) {
        throw PSIEXCEPTION("DLPNO QStateStore read_pair_to_host: strong_idx out of range.");
    }
    const auto& pl = impl_->pairs[strong_idx];

    if (h_qma_out && impl_->store_qma && pl.qma_el > 0) {
        if (impl_->tier == QStateTier::GpuResident) {
            QSTORE_CHECK_CUDA(cudaMemcpy(h_qma_out, impl_->d_qma_pool.get() + pl.gpu_qma_off,
                                         pl.qma_el * sizeof(double), cudaMemcpyDeviceToHost));
        } else if (impl_->tier == QStateTier::HostFlatPacked) {
            const uint8_t* src = static_cast<const uint8_t*>(impl_->mmap_base) + pl.byte_qma_off;
            parallel_memcpy_bytes(h_qma_out, src, pl.qma_el * sizeof(double));
        } else if (impl_->tier == QStateTier::NvmeSpill) {
            pread_all(impl_->spill_fd, h_qma_out, pl.qma_el * sizeof(double),
                      static_cast<off_t>(pl.byte_qma_off));
        }
    }

    if (h_qab_full_out && impl_->store_qab && pl.qab_stored_el > 0) {
        if (!impl_->pack_qab_tri) {
            if (impl_->tier == QStateTier::GpuResident) {
                QSTORE_CHECK_CUDA(cudaMemcpy(h_qab_full_out, impl_->d_qab_pool.get() + pl.gpu_qab_off,
                                             pl.qab_stored_el * sizeof(double), cudaMemcpyDeviceToHost));
            } else if (impl_->tier == QStateTier::HostFlatPacked) {
                const uint8_t* src = static_cast<const uint8_t*>(impl_->mmap_base) + pl.byte_qab_off;
                parallel_memcpy_bytes(h_qab_full_out, src, pl.qab_stored_el * sizeof(double));
            } else if (impl_->tier == QStateTier::NvmeSpill) {
                pread_all(impl_->spill_fd, h_qab_full_out, pl.qab_stored_el * sizeof(double),
                          static_cast<off_t>(pl.byte_qab_off));
            }
        } else {
            std::vector<double> h_tri(pl.qab_stored_el);
            if (impl_->tier == QStateTier::GpuResident) {
                QSTORE_CHECK_CUDA(cudaMemcpy(h_tri.data(), impl_->d_qab_pool.get() + pl.gpu_qab_off,
                                             pl.qab_stored_el * sizeof(double), cudaMemcpyDeviceToHost));
            } else if (impl_->tier == QStateTier::HostFlatPacked) {
                const uint8_t* src = static_cast<const uint8_t*>(impl_->mmap_base) + pl.byte_qab_off;
                parallel_memcpy_bytes(h_tri.data(), src, pl.qab_stored_el * sizeof(double));
            } else if (impl_->tier == QStateTier::NvmeSpill) {
                pread_all(impl_->spill_fd, h_tri.data(), pl.qab_stored_el * sizeof(double),
                          static_cast<off_t>(pl.byte_qab_off));
            }
            unpack_sym_qab_host(pl.naux, pl.npno, h_tri.data(), h_qab_full_out);
        }
    }
}

bool DlpnoQStateStore::is_initialized() const noexcept { return impl_ && impl_->initialized; }
QStateTier DlpnoQStateStore::tier() const noexcept { return impl_ ? impl_->tier : QStateTier::GpuResident; }
bool DlpnoQStateStore::pack_qab_tri() const noexcept { return impl_ && impl_->pack_qab_tri; }
bool DlpnoQStateStore::has_qma() const noexcept { return impl_ && impl_->initialized && impl_->store_qma; }
bool DlpnoQStateStore::has_qab() const noexcept { return impl_ && impl_->initialized && impl_->store_qab; }

size_t DlpnoQStateStore::gpu_bytes() const noexcept {
    if (!impl_ || !impl_->initialized || impl_->tier != QStateTier::GpuResident) return 0;
    return (impl_->tot_gpu_qma_el + impl_->tot_gpu_qab_el) * sizeof(double);
}

size_t DlpnoQStateStore::host_bytes() const noexcept {
    if (!impl_ || !impl_->initialized || impl_->tier != QStateTier::HostFlatPacked) return 0;
    return impl_->mmap_len;
}

size_t DlpnoQStateStore::spill_bytes() const noexcept {
    if (!impl_ || !impl_->initialized || impl_->tier != QStateTier::NvmeSpill) return 0;
    return impl_->tot_byte_size;
}

const std::string& DlpnoQStateStore::spill_path() const noexcept {
    static const std::string empty;
    return impl_ ? impl_->spill_path : empty;
}

const char* DlpnoQStateStore::tier_name() const noexcept {
    if (!impl_ || !impl_->initialized) return "uninitialized";
    switch (impl_->tier) {
        case QStateTier::GpuResident:
            return impl_->pack_qab_tri ? "GPU-resident (packed-tri)" : "GPU-resident";
        case QStateTier::HostFlatPacked:
            return impl_->pack_qab_tri ? "host-hugepage (packed-tri)" : "host-hugepage";
        case QStateTier::NvmeSpill:
            return impl_->pack_qab_tri ? "nvme-spill (packed-tri)" : "nvme-spill";
    }
    return "unknown";
}

void DlpnoQStateStore::release() noexcept {
    if (impl_) impl_->release();
}

}  // namespace dlpno
}  // namespace psi

#endif  // USING_cuEST
