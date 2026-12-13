"""Lazy, explicit CUDA ownership/cuBLAS transport for SAPT0/FISAPT Python.

Uses AOT-compiled SAPT CUDA kernels from psi4.core (psi4/src/psi4/sapt/) and
cuda-bindings runtime, not CuPy or runtime NVRTC. No context reset, global GPU
handles, import-time CUDA calls, allocation retry or CPU fallback. A session is
an explicit lifetime.
"""
from contextlib import contextmanager
import ctypes as ct
import math
import operator
import os
from pathlib import Path
import sys

import numpy as np

# Tagged argument kinds matching psi::sapt::cuda_kernels::KernelArg::Kind.
_ARG_KIND_POINTER = 0
_ARG_KIND_INT64 = 1
_ARG_KIND_INT32 = 2

_BLAS_COMPUTE_SEAMS = frozenset({
    "cublasDgemm_v2",
    "cublasDgemmStridedBatched",
    "cublasDgeam",
    "cublasDdgmm",
    "cublasDdot_v2",
    "cublasDscal_v2",
    "cublasDaxpy_v2",
})


def _bind_compiled_kernels():
    """Lazily resolve the AOT-compiled SAPT CUDA kernel launcher from psi4.core."""
    from psi4 import core

    if not getattr(core, "built_with_cuda", lambda: False)():
        raise RuntimeError(
            "Psi4 was built without compiled SAPT CUDA kernels; "
            "rebuild with -DPSI4_ENABLE_CUDA=ON"
        )
    names = frozenset(core.sapt_cuda_kernel_names())
    if not names:
        raise RuntimeError("No compiled SAPT CUDA kernels were exported by psi4.core")
    return core.launch_sapt_cuda_kernel, names, core.sapt_cuda_kernels_sha256()


def _argument_pointer(session, value):
    """Validate ownership/lifetime and return the raw device pointer."""
    if not isinstance(value, DeviceArray) or value.allocation.session is not session:
        raise ValueError("Native argument must belong to this CUDA session")
    if value.allocation.freed:
        raise RuntimeError("Device allocation lifetime has ended")
    return value.allocation.pointer + value.offset


def default_cuda_search_dirs(*extra):
    """Ordered candidate directories for locating CUDA/cuEST shared libraries."""
    candidates = []
    for item in extra:
        if item is not None:
            candidates.append(Path(item))
    for entry in os.environ.get("LD_LIBRARY_PATH", "").split(os.pathsep):
        if entry:
            candidates.append(Path(entry))
    prefix = Path(sys.prefix)
    candidates.extend([
        prefix / "targets" / "x86_64-linux" / "lib",
        prefix / "lib",
    ])
    seen = set()
    result = []
    for path in candidates:
        key = str(path)
        if key not in seen and path.is_dir():
            seen.add(key)
            result.append(path)
    return tuple(result)


def load_library(path_or_names, *, search_dirs=()):
    """Load a native shared library from an explicit path or candidate SONAMEs."""
    if isinstance(path_or_names, (str, Path)):
        candidate = Path(path_or_names)
        if candidate.is_file():
            resolved = str(candidate.resolve(strict=True))
            return ct.CDLL(resolved), resolved
        names = (str(path_or_names),)
    else:
        names = tuple(str(name) for name in path_or_names)
    if not names:
        raise ValueError("At least one shared-library path or SONAME is required")

    errors = []
    for directory in search_dirs:
        base = Path(directory)
        if not base.is_dir():
            continue
        for name in names:
            direct = base / name
            if direct.is_file():
                resolved = str(direct.resolve(strict=True))
                try:
                    return ct.CDLL(resolved), resolved
                except OSError as error:
                    errors.append(f"{resolved}: {error}")
        for name in names:
            if name.endswith(".so"):
                for match in sorted(base.glob(name + ".*")):
                    if match.is_file():
                        resolved = str(match.resolve(strict=True))
                        try:
                            return ct.CDLL(resolved), resolved
                        except OSError as error:
                            errors.append(f"{resolved}: {error}")

    for name in names:
        try:
            return ct.CDLL(name), name
        except OSError as error:
            errors.append(f"{name}: {error}")

    # Check libraries already mapped into the process (e.g. via psi4.core RPATH).
    maps_path = Path("/proc/self/maps")
    if maps_path.is_file():
        loaded = []
        try:
            for line in maps_path.read_text().splitlines():
                parts = line.split(None, 5)
                if len(parts) == 6 and parts[5].startswith("/"):
                    lib_path = parts[5].strip()
                    if lib_path not in loaded:
                        loaded.append(lib_path)
        except OSError:
            loaded = []
        for lib_path in loaded:
            base = os.path.basename(lib_path)
            if any(base == name or base.startswith(name + ".") for name in names):
                if os.path.isfile(lib_path):
                    try:
                        return ct.CDLL(lib_path), lib_path
                    except OSError as error:
                        errors.append(f"{lib_path}: {error}")

    detail = "; ".join(errors[:4])
    raise RuntimeError(f"Could not load shared library {names!r}: {detail}")


def cleanup(primary, actions):
    """Attempt all cleanup and preserve the error from this call, not its caller."""
    errors = []
    for action in actions:
        try:
            action()
        except BaseException as error:
            errors.append(error)
    if errors:
        target = primary if primary is not None else errors[0]
        for error in errors:
            if error is not target:
                target.add_note(f"CUDA cleanup also failed: {type(error).__name__}: {error}")
        if primary is None:
            raise target


def _ranges_overlap(first, second):
    return (first.allocation is second.allocation
            and first.offset < second.offset + second.nbytes
            and second.offset < first.offset + first.nbytes)


def _require_fp64_c(session, value, label):
    if (not isinstance(value, DeviceArray) or value.dtype != np.float64
            or value.order != "C" or value.allocation.session is not session):
        raise ValueError(f"{label} needs an owned C-order FP64 array")
    return _argument_pointer(session, value)


def _validate_gemm_out(session, out, shape, left, right):
    if out is None:
        return session.empty(shape)
    if (not isinstance(out, DeviceArray) or out.shape != shape
            or out.dtype != np.float64 or out.order != "C"
            or out.allocation.session is not session):
        raise ValueError("GEMM output needs an owned C-order FP64 extent")
    _argument_pointer(session, out)
    for value in (left, right):
        if _ranges_overlap(out, value):
            raise ValueError("GEMM output cannot overlap an input")
    return out


def _validate_gemm_scalar(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"GEMM {label} must be a finite real scalar")
    return ct.c_double(float(value))


class DeviceArray:
    """Contiguous FP64/byte view retaining one explicitly owned allocation."""
    def __init__(self, allocation, shape, *, offset=0, order="C", dtype=np.float64):
        self.allocation, self.shape = allocation, tuple(map(int, shape))
        self.offset, self.order, self.dtype = int(offset), order, np.dtype(dtype)
        self.size = math.prod(self.shape)
        self.nbytes = self.size * self.dtype.itemsize
        if (any(x < 1 for x in self.shape) or order not in ("C", "F")
                or offset < 0 or offset % self.dtype.itemsize
                or offset + self.nbytes > allocation.nbytes):
            raise ValueError("Invalid device view extent/layout")

    @property
    def pointer(self):
        if self.allocation.freed:
            raise RuntimeError("Device allocation lifetime has ended")
        self.allocation.session.check()
        return self.allocation.pointer + self.offset

    def view(self, shape, *, offset=0, order="C"):
        if isinstance(offset,bool) or not isinstance(offset,int) or offset<0:
            raise ValueError("Device subview offset must be nonnegative")
        result = DeviceArray(self.allocation, shape, offset=self.offset+offset,
                             order=order, dtype=self.dtype)
        if offset + result.nbytes > self.nbytes:
            raise ValueError("Device view exceeds parent")
        return result


class _Allocation:
    def __init__(self, session, pointer, nbytes):
        self.session, self.pointer, self.nbytes = session, int(pointer), nbytes
        self.freed = False

    def free(self):
        if not self.freed:
            try:
                self.session.rt(self.session.runtime.cudaFree(self.pointer))
                self.freed = True
                self.session.live_bytes -= self.nbytes
            except BaseException:
                self.session.failed = True
                raise


class CUDASession:
    """One existing CUDA runtime context, one owned stream/BLAS handle, and AOT kernels.

    Uses standard dynamic loading for cuBLAS (explicit path or SONAME search)
    and AOT-compiled SAPT dispersion/FISAPT CUDA kernels from psi4.core.
    """
    def __init__(self, *, cublas_library=None, memory_limit_bytes=None,
                 native_persistent_bytes=0, expected_cudart=None):
        try:
            from cuda.bindings import runtime
        except ImportError as error:
            raise RuntimeError("Optional cuda-bindings is required; CuPy is not used") from error
        if (isinstance(memory_limit_bytes, bool)
                or (memory_limit_bytes is not None
                    and (not isinstance(memory_limit_bytes, int) or memory_limit_bytes <= 0))
                or isinstance(native_persistent_bytes, bool)
                or not isinstance(native_persistent_bytes, int)
                or native_persistent_bytes < 0):
            raise ValueError("Explicit live-buffer/native allocation budgets required")
        self.runtime = runtime
        self.allocations = []
        self.native_owners = []
        self.scope_depth = 0
        self.live_bytes = self.peak_live_bytes = 0
        self.limit, self.native_bytes = memory_limit_bytes, native_persistent_bytes
        self.failed = self.closed = False
        self.cleanup_complete = False
        self.stream = self.handle = self._kernel_launcher = None
        self.functions = frozenset()
        self.cuda_kernels_sha256 = ""
        self.blas_calls = {}
        self.kernel_launches = {}
        if cublas_library is not None:
            self.blas, self.blas_path = load_library(cublas_library)
        else:
            self.blas, self.blas_path = load_library(
                ("libcublas.so.13", "libcublas.so.12", "libcublas.so"),
                search_dirs=default_cuda_search_dirs(),
            )
        self.device = self.rt(runtime.cudaGetDevice())
        cudart_version = self.rt(runtime.cudaRuntimeGetVersion())
        if self.rt(runtime.cudaGetDeviceCount()) < 1 or cudart_version <= 0:
            raise RuntimeError("An actual NVIDIA device and CUDA runtime are required")
        if expected_cudart is not None and cudart_version != expected_cudart:
            raise RuntimeError(
                f"CUDA runtime version {cudart_version} differs from expected {expected_cudart}"
            )
        try:
            self.stream = self.rt(runtime.cudaStreamCreate())
            # Runtime stream creation establishes its primary context. Never
            # create, switch or release another driver's context.
            major = self.rt(runtime.cudaDeviceGetAttribute(
                runtime.cudaDeviceAttr.cudaDevAttrComputeCapabilityMajor, self.device))
            minor = self.rt(runtime.cudaDeviceGetAttribute(
                runtime.cudaDeviceAttr.cudaDevAttrComputeCapabilityMinor, self.device))
            self.arch = f"sm_{major}{minor}"
            self._setup_blas()
            self._bind_kernels()
        except BaseException as error:
            self.failed = True
            cleanup(error, [self.close])
            raise

    @staticmethod
    def rt(result):
        if int(result[0]) != 0:
            raise RuntimeError(f"CUDA API failed: {result[0]}")
        values = result[1:]
        return values[0] if len(values) == 1 else values

    def check(self):
        if self.closed or self.failed:
            raise RuntimeError("Closed/invalidated CUDA session or changed device; no retry")
        if self.rt(self.runtime.cudaGetDevice()) != self.device:
            raise RuntimeError("Closed/invalidated CUDA session or changed device; no retry")

    def check_memory(self, requested):
        self.check()
        if requested < 0:
            free = -1
            if hasattr(self, "runtime") and hasattr(self.runtime, "cudaMemGetInfo"):
                free, _ = self.rt(self.runtime.cudaMemGetInfo())
            raise MemoryError(
                "Explicit CUDA live-buffer estimate exceeded: "
                f"requested_bytes={requested}, explicit_live_bytes={self.live_bytes}, "
                f"native_reserved_bytes={self.native_bytes}, limit_bytes={self.limit}, "
                f"cuda_free_bytes={free}, rejected_by=negative_request")
        if self.limit is None:
            return
        free, _ = self.rt(self.runtime.cudaMemGetInfo())
        reasons = []
        if self.live_bytes + self.native_bytes + requested > self.limit:
            reasons.append("declared_budget")
        if requested > free:
            reasons.append("cuda_free")
        if reasons:
            # Capture the rejection snapshot, not the post-cleanup state.
            # Tracked bytes are not total VRAM and the native reserve is not
            # a measured peak. Preserve the admission policy and do not retry.
            raise MemoryError(
                "Explicit CUDA live-buffer estimate exceeded: "
                f"requested_bytes={requested}, explicit_live_bytes={self.live_bytes}, "
                f"native_reserved_bytes={self.native_bytes}, limit_bytes={self.limit}, "
                f"cuda_free_bytes={free}, rejected_by={'+'.join(reasons)}")

    def empty(self, shape, *, dtype=np.float64, zero=False):
        size = math.prod(shape) * np.dtype(dtype).itemsize
        self.check_memory(size)
        if size < 1:
            raise ValueError("Empty device allocations are not supported")
        try:
            malloc_result = self.runtime.cudaMalloc(size)
            if int(malloc_result[0]) == 2:  # cudaErrorMemoryAllocation
                info = self.runtime.cudaMemGetInfo()
                free, total = (int(info[1]), int(info[2])) if int(info[0]) == 0 else (-1, -1)
                raise MemoryError(
                    "Physical CUDA allocation failed (cudaErrorMemoryAllocation): "
                    f"requested_bytes={size}, explicit_live_bytes={self.live_bytes}, "
                    f"cuda_free_bytes={free}, cuda_total_bytes={total}")
            allocation = _Allocation(self, self.rt(malloc_result), size)
            self.allocations.append(allocation)
            self.live_bytes += size
            self.peak_live_bytes = max(self.peak_live_bytes, self.live_bytes)
            result = DeviceArray(allocation, shape, dtype=dtype)
            if zero:
                self.rt(self.runtime.cudaMemsetAsync(result.pointer, 0, size, self.stream))
            return result
        except BaseException:
            self.failed = True
            raise

    def upload(self, array):
        array = np.ascontiguousarray(array)
        if array.dtype != np.float64:
            raise ValueError("Only native FP64 host uploads are accepted")
        return self._upload_array(array)

    def upload_indices(self, array):
        """Explicit int64 METADATA transport, not a numerical upload fallback."""
        array = np.ascontiguousarray(array)
        if (array.dtype != np.int64 or array.ndim != 1 or not array.size
                or np.any(array < 0)):
            raise ValueError("Nonempty nonnegative native int64 metadata indices required")
        return self._upload_array(array)

    def _upload_array(self, array):
        result = self.empty(array.shape,dtype=array.dtype)
        self.rt(self.runtime.cudaMemcpyAsync(
            result.pointer, array.ctypes.data, array.nbytes,
            self.runtime.cudaMemcpyKind.cudaMemcpyHostToDevice, self.stream))
        # A pageable host temporary must not die before its upload completes.
        self.synchronize()
        return result

    def download(self, array):
        if array.order != "C":
            raise ValueError("Final downloads require explicit C-order layout")
        result = np.empty(array.shape, dtype=array.dtype)
        self.rt(self.runtime.cudaMemcpyAsync(
            result.ctypes.data, array.pointer, result.nbytes,
            self.runtime.cudaMemcpyKind.cudaMemcpyDeviceToHost, self.stream))
        self.synchronize()
        return result

    def synchronize(self):
        try:
            self.rt(self.runtime.cudaStreamSynchronize(self.stream))
        except BaseException:
            self.failed = True
            raise

    def synchronize_device(self):
        try:
            self.rt(self.runtime.cudaDeviceSynchronize())
        except BaseException:
            self.failed = True
            raise

    @contextmanager
    def scope(self):
        self.check()
        start, primary = len(self.allocations), None
        self.scope_depth = getattr(self,"scope_depth",0) + 1
        try:
            yield
        except BaseException as error:
            primary = error
            self.failed = True
            raise
        finally:
            pending = self.allocations[start:]
            try:
                def release():
                    # Native compute may still borrow these buffers. Failed
                    # synchronization must retain them for cleanup-only retry.
                    self.synchronize_device()
                    cleanup(None, [item.free for item in reversed(pending)])
                cleanup(primary, [release])
            finally:
                # Retain failed frees for explicit final cleanup; never lose
                # their ownership or pretend their bytes were released.
                self.allocations[start:] = [item for item in pending if not item.freed]
                self.scope_depth -= 1

    def retain_native_owner(self, owner):
        """Keep native dependents alive before they borrow this session's buffers.

        Persistent native workspaces cannot be constructed in a temporary scope.
        Native owners must complete destruction before the session frees any
        allocations, module, BLAS handle or borrowed stream.
        """
        self.check()
        if getattr(self,"scope_depth",0):
            raise ValueError("Native owners must be created outside temporary CUDA scopes")
        if (not callable(getattr(owner,"close",None))
                or getattr(owner,"cleanup_complete",None) is not False):
            raise ValueError("An unfinished explicit native cleanup owner is required")
        if any(item is owner for item in self.native_owners):
            raise ValueError("Native owner is already retained")
        self.native_owners.append(owner)

    def release_native_owner(self, owner):
        # Cleanup-only retry is permitted after execution is closed/invalidated.
        if getattr(owner,"cleanup_complete",None) is not True:
            raise RuntimeError("Native owner has not completed cleanup")
        for index,item in enumerate(self.native_owners):
            if item is owner:
                del self.native_owners[index]
                return
        raise ValueError("Native owner is not retained by this session")

    def _setup_blas(self):
        specs = {
            "cublasCreate_v2": [ct.POINTER(ct.c_void_p)],
            "cublasDestroy_v2": [ct.c_void_p],
            "cublasSetStream_v2": [ct.c_void_p, ct.c_void_p],
            "cublasSetPointerMode_v2": [ct.c_void_p, ct.c_int],
            "cublasSetMathMode": [ct.c_void_p, ct.c_int],
            "cublasSetAtomicsMode": [ct.c_void_p, ct.c_int],
            "cublasDgemm_v2": [ct.c_void_p, ct.c_int, ct.c_int, ct.c_int, ct.c_int, ct.c_int,
                               ct.POINTER(ct.c_double), ct.c_void_p, ct.c_int,
                               ct.c_void_p, ct.c_int, ct.POINTER(ct.c_double), ct.c_void_p, ct.c_int],
            "cublasDgemmStridedBatched": [
                ct.c_void_p, ct.c_int, ct.c_int, ct.c_int, ct.c_int, ct.c_int,
                ct.POINTER(ct.c_double), ct.c_void_p, ct.c_int, ct.c_longlong,
                ct.c_void_p, ct.c_int, ct.c_longlong, ct.POINTER(ct.c_double),
                ct.c_void_p, ct.c_int, ct.c_longlong, ct.c_int],
            "cublasDgeam": [
                ct.c_void_p, ct.c_int, ct.c_int, ct.c_int, ct.c_int,
                ct.POINTER(ct.c_double), ct.c_void_p, ct.c_int,
                ct.POINTER(ct.c_double), ct.c_void_p, ct.c_int,
                ct.c_void_p, ct.c_int],
            "cublasDdgmm": [
                ct.c_void_p, ct.c_int, ct.c_int, ct.c_int,
                ct.c_void_p, ct.c_int, ct.c_void_p, ct.c_int,
                ct.c_void_p, ct.c_int],
            "cublasDdot_v2": [
                ct.c_void_p, ct.c_int, ct.c_void_p, ct.c_int,
                ct.c_void_p, ct.c_int, ct.POINTER(ct.c_double)],
            "cublasDscal_v2": [
                ct.c_void_p, ct.c_int, ct.POINTER(ct.c_double),
                ct.c_void_p, ct.c_int],
            "cublasDaxpy_v2": [
                ct.c_void_p, ct.c_int, ct.POINTER(ct.c_double),
                ct.c_void_p, ct.c_int, ct.c_void_p, ct.c_int],
        }
        for name, args in specs.items():
            function = getattr(self.blas, name)
            function.argtypes, function.restype = args, ct.c_int
        handle = ct.c_void_p()
        self._blas("cublasCreate_v2", ct.byref(handle))
        self.handle = handle
        self._blas("cublasSetStream_v2", handle, int(self.stream))
        self._blas("cublasSetPointerMode_v2", handle, 0)  # Host scalar parameters.
        self._blas("cublasSetMathMode", handle, 0)       # Default/native FP64.
        self._blas("cublasSetAtomicsMode", handle, 0)    # No atomic algorithm.

    def _blas(self, name, *args):
        if name in _BLAS_COMPUTE_SEAMS:
            self.check()
        status = getattr(self.blas, name)(*args)
        if status != 0:
            self.failed = True
            raise RuntimeError(f"{name} failed: {status}")
        self.blas_calls[name] = self.blas_calls.get(name, 0) + 1

    def _bind_kernels(self):
        self._kernel_launcher, self.functions, self.cuda_kernels_sha256 = _bind_compiled_kernels()

    def launch(self, name, grid, threads, arguments):
        self.check()
        if name not in self.functions:
            raise KeyError(f"Unknown compiled SAPT CUDA kernel: {name!r}")
        arguments = tuple(arguments)
        grid, threads, stream = int(grid), int(threads), int(self.stream)
        packed = [
            (_ARG_KIND_POINTER, _argument_pointer(self, value) if value is not None else 0)
            if isinstance(value, DeviceArray) or value is None
            else (_ARG_KIND_INT32, int(value))
            if isinstance(value, bool)
            else (_ARG_KIND_INT64, operator.index(value))
            for value in arguments
        ]
        try:
            # Scalar coercion/generator iteration may execute Python code.
            # Never enqueue with a device, lifetime or address that changed
            # while arguments were being assembled.
            self.check()
            for value, (kind, packed_val) in zip(arguments, packed):
                if isinstance(value, DeviceArray) and (
                    kind != _ARG_KIND_POINTER or packed_val != _argument_pointer(self, value)
                ):
                    raise RuntimeError("Device argument address changed during packing")
            self._kernel_launcher(name, grid, threads, stream, packed)
            self.kernel_launches[name] = self.kernel_launches.get(name, 0) + 1
        except BaseException:
            self.failed = True
            raise

    def gemm_at_b(self, left, right, *, alpha=1.0, beta=0.0, out=None):
        """C-order[K,M]^T @ C-order[K,N], using column-major cuBLAS N×M."""
        self.check()
        if (len(left.shape) != 2 or len(right.shape) != 2
                or left.dtype != np.float64 or right.dtype != np.float64
                or left.allocation.session is not self or right.allocation.session is not self):
            raise ValueError("GEMM needs FP64 arrays owned by this CUDA session")
        k, m = left.shape
        kr, n = right.shape
        if k != kr or max(k, m, n) > 2**31-1 or left.order != "C" or right.order != "C":
            raise ValueError("Unsupported GEMM extent/layout")
        alpha_c = _validate_gemm_scalar(alpha, "alpha")
        beta_c = _validate_gemm_scalar(beta, "beta")
        out = _validate_gemm_out(self, out, (m, n), left, right)
        self._blas("cublasDgemm_v2", self.handle, 0, 1, n, m, k,
                   ct.byref(alpha_c), _argument_pointer(self,right), n, _argument_pointer(self,left), m,
                   ct.byref(beta_c), _argument_pointer(self,out), n)
        return out

    def gemm(self, left, right, *, transpose_left=False, transpose_right=False,
             alpha=1.0, beta=0.0, out=None):
        """C-order op(left) @ op(right), native FP64 and no host intermediates."""
        self.check()
        if type(transpose_left) is not bool or type(transpose_right) is not bool:
            raise ValueError("GEMM transpose descriptors must be booleans")
        if (len(left.shape) != 2 or len(right.shape) != 2
                or left.dtype != np.float64 or right.dtype != np.float64
                or left.allocation.session is not self or right.allocation.session is not self):
            raise ValueError("GEMM needs FP64 arrays owned by this CUDA session")
        lr, lc = left.shape
        rr, rc = right.shape
        m, k = (lc, lr) if transpose_left else (lr, lc)
        kr, n = (rc, rr) if transpose_right else (rr, rc)
        if k != kr or max(k, m, n, lc, rc) > 2**31-1 or left.order != "C" or right.order != "C":
            raise ValueError("Unsupported GEMM extent/layout")
        alpha_c = _validate_gemm_scalar(alpha, "alpha")
        beta_c = _validate_gemm_scalar(beta, "beta")
        out = _validate_gemm_out(self, out, (m, n), left, right)
        self._blas("cublasDgemm_v2", self.handle, int(transpose_right), int(transpose_left), n, m, k,
                   ct.byref(alpha_c), _argument_pointer(self,right), rc, _argument_pointer(self,left), lc,
                   ct.byref(beta_c), _argument_pointer(self,out), n)
        return out

    def gemm_batched(self, left, right, *, transpose_left=False, transpose_right=False,
                     alpha=1.0, beta=0.0, out=None, left_cols=None, right_cols=None):
        """FP64 C-order batched GEMM, with optional rank-two broadcast and column slices.

        Three-dimensional operands have one contiguous matrix per batch.
        Rank-two operands broadcast with native cuBLAS stride zero. Optional
        ``left_cols=(start, count)`` / ``right_cols=(start, count)`` slice the
        last axis in place using the parent row stride as leading dimension.
        An optional nonaliasing output view enables bounded stream-ordered
        workspace reuse; beta=0 overwrites every output, including tail batches.
        """
        self.check()
        if type(transpose_left) is not bool or type(transpose_right) is not bool:
            raise ValueError("Batched GEMM transpose descriptors must be booleans")
        for value in (left, right):
            if (len(value.shape) not in (2, 3) or value.dtype != np.float64
                    or value.order != "C" or value.allocation.session is not self):
                raise ValueError("Batched GEMM needs owned C-order FP64 matrices")
            _argument_pointer(self,value)  # Reject ended lifetimes before allocating output.
        lb = left.shape[0] if len(left.shape) == 3 else None
        rb = right.shape[0] if len(right.shape) == 3 else None
        if lb is not None and rb is not None and lb != rb:
            raise ValueError("Batched GEMM batch extents differ")
        batches = lb if lb is not None else rb if rb is not None else 1
        lr, ld_l = left.shape[-2:]
        rr, ld_r = right.shape[-2:]
        def _col_slice(cols, parent_width):
            if cols is None:
                return 0, parent_width
            if (not isinstance(cols, (tuple, list)) or len(cols) != 2
                    or any(type(x) is not int for x in cols)
                    or cols[0] < 0 or cols[1] < 1 or cols[0] + cols[1] > parent_width):
                raise ValueError("Invalid batched GEMM column slice")
            return cols[0], cols[1]
        lc0, lc = _col_slice(left_cols, ld_l)
        rc0, rc = _col_slice(right_cols, ld_r)
        m, k = (lc, lr) if transpose_left else (lr, lc)
        kr, n = (rc, rr) if transpose_right else (rr, rc)
        if k != kr or min(batches, m, n, k) < 1 or max(batches, m, n, k, ld_l, ld_r) > 2**31-1:
            raise ValueError("Unsupported batched GEMM extents")
        ls, rs, cs = (lr*ld_l if lb is not None else 0), (rr*ld_r if rb is not None else 0), m*n
        if max(ls, rs, cs)*batches > 2**63-1:
            raise ValueError("Batched GEMM stride exceeds the native ABI")
        alpha_c = _validate_gemm_scalar(alpha, "alpha")
        beta_c = _validate_gemm_scalar(beta, "beta")
        shape = (batches, m, n)
        if out is None:
            out = self.empty(shape)
        else:
            if (not isinstance(out, DeviceArray) or out.shape != shape
                    or out.dtype != np.float64 or out.order != "C"
                    or out.allocation.session is not self):
                raise ValueError("Batched GEMM output needs an owned C-order FP64 extent")
            _argument_pointer(self,out)  # Reject ended lifetimes before passing native pointers.
            for value in (left, right):
                if (out.allocation is value.allocation
                        and out.offset < value.offset + value.nbytes
                        and value.offset < out.offset + out.nbytes):
                    raise ValueError("Batched GEMM output cannot overlap an input")
        # C-order C.T = op(right).T @ op(left).T: reverse operands/dimensions.
        self._blas("cublasDgemmStridedBatched", self.handle,
                   int(transpose_right), int(transpose_left), n, m, k,
                   ct.byref(alpha_c), _argument_pointer(self,right) + 8*rc0, ld_r, rs,
                   _argument_pointer(self,left) + 8*lc0, ld_l, ls,
                   ct.byref(beta_c), _argument_pointer(self,out), n, cs, batches)
        return out

    def zero_fill(self, target):
        """Stream-ordered zero-fill of an owned contiguous device view."""
        self.check()
        if not isinstance(target, DeviceArray) or target.allocation.session is not self:
            raise ValueError("Zero-fill requires an array owned by this CUDA session")
        ptr = _argument_pointer(self, target)
        try:
            self.check()
            self.rt(self.runtime.cudaMemsetAsync(ptr, 0, target.nbytes, self.stream))
        except BaseException:
            self.failed = True
            raise
        return target

    def copy_d2d(self, src, dst):
        """Stream-ordered device-to-device copy between matching owned arrays."""
        self.check()
        if (not isinstance(src, DeviceArray) or not isinstance(dst, DeviceArray)
                or src.allocation.session is not self or dst.allocation.session is not self
                or src.shape != dst.shape or src.dtype != dst.dtype or src.order != dst.order):
            raise ValueError("Device copy requires matching arrays owned by this CUDA session")
        src_ptr = _argument_pointer(self, src)
        dst_ptr = _argument_pointer(self, dst)
        if src_ptr == dst_ptr:
            return dst
        if _ranges_overlap(src, dst):
            raise ValueError("Device-to-device copy cannot partially overlap")
        try:
            self.check()
            self.rt(self.runtime.cudaMemcpyAsync(
                dst_ptr, src_ptr, src.nbytes,
                self.runtime.cudaMemcpyKind.cudaMemcpyDeviceToDevice, self.stream))
        except BaseException:
            self.failed = True
            raise
        return dst

    def copy_2d(self, src, dst, *, src_col=0, dst_col=0, rows=None, cols=None):
        """Stream-ordered 2D column-window DMA copy between C-order 2D device arrays."""
        self.check()
        if (not isinstance(src, DeviceArray) or not isinstance(dst, DeviceArray)
                or src.allocation.session is not self or dst.allocation.session is not self
                or len(src.shape) != 2 or len(dst.shape) != 2
                or src.dtype != dst.dtype or src.order != "C" or dst.order != "C"):
            raise ValueError("2D device copy requires owned C-order rank-two arrays of matching dtype")
        src_rows, src_stride = src.shape
        dst_rows, dst_stride = dst.shape
        rows = src_rows if rows is None else rows
        cols = src_stride - src_col if cols is None else cols
        if (any(type(v) is not int for v in (src_col, dst_col, rows, cols))
                or src_col < 0 or dst_col < 0 or rows < 1 or cols < 1
                or rows > src_rows or rows > dst_rows
                or src_col + cols > src_stride or dst_col + cols > dst_stride):
            raise ValueError("Invalid 2D device copy window")
        src_ptr = _argument_pointer(self, src)
        dst_ptr = _argument_pointer(self, dst)
        if _ranges_overlap(src, dst):
            raise ValueError("2D device copy cannot overlap")
        itemsize = src.dtype.itemsize
        try:
            self.check()
            self.rt(self.runtime.cudaMemcpy2DAsync(
                dst_ptr + dst_col * itemsize, dst_stride * itemsize,
                src_ptr + src_col * itemsize, src_stride * itemsize,
                cols * itemsize, rows,
                self.runtime.cudaMemcpyKind.cudaMemcpyDeviceToDevice, self.stream))
        except BaseException:
            self.failed = True
            raise
        return dst

    def transpose_window(self, value, *, start=0, cols=None, out=None):
        """Transpose C-order 2D column slice value[:, start:start+cols] via cublasDgeam."""
        self.check()
        val_ptr = _require_fp64_c(self, value, "Transpose window")
        if len(value.shape) != 2:
            raise ValueError("Transpose window requires a rank-two array")
        rows, stride = value.shape
        cols = stride - start if cols is None else cols
        if (type(start) is not int or type(cols) is not int
                or start < 0 or cols < 1 or start + cols > stride
                or max(rows, cols, stride) > 2**31 - 1):
            raise ValueError("Invalid transpose window extent")
        shape = (cols, rows)
        if out is None:
            out = self.empty(shape)
        else:
            _require_fp64_c(self, out, "Transpose window output")
            if out.shape != shape:
                raise ValueError("Transpose window output shape mismatch")
            if _ranges_overlap(value, out):
                raise ValueError("Transpose window output cannot overlap input")
        out_ptr = _argument_pointer(self, out)
        # C-order submatrix [rows, cols] with row stride `stride` is col-major
        # [cols, rows] with lda=stride. Output C-order [cols, rows] is col-major
        # [rows, cols] with ldc=rows, so C = 1.0 * A^T + 0.0 * A^T.
        # Pass initialized A for B (with transb=T, ldb=stride >= cols) so beta=0
        # never references uninitialized output memory.
        alpha_c = ct.c_double(1.0)
        beta_c = ct.c_double(0.0)
        src_ptr = val_ptr + 8 * start
        self._blas("cublasDgeam", self.handle, 1, 1, rows, cols,
                   ct.byref(alpha_c), src_ptr, stride,
                   ct.byref(beta_c), src_ptr, stride,
                   out_ptr, rows)
        return out

    def geam(self, left, right, *, alpha=1.0, beta=1.0, out=None):
        """Elementwise C-order FP64 linear combination: out = alpha*left + beta*right."""
        self.check()
        left_ptr = _require_fp64_c(self, left, "GEAM left")
        right_ptr = _require_fp64_c(self, right, "GEAM right")
        if left.shape != right.shape:
            raise ValueError("GEAM inputs require matching shapes")
        alpha_c = _validate_gemm_scalar(alpha, "alpha")
        beta_c = _validate_gemm_scalar(beta, "beta")
        m = left.shape[-1] if len(left.shape) >= 2 else left.size
        n = left.size // m
        if max(m, n) > 2**31 - 1:
            raise ValueError("Unsupported GEAM extent")
        if out is None:
            out = self.empty(left.shape)
        else:
            out_ptr = _require_fp64_c(self, out, "GEAM output")
            if out.shape != left.shape:
                raise ValueError("GEAM output shape mismatch")
            for value, ptr in ((left, left_ptr), (right, right_ptr)):
                if _ranges_overlap(out, value) and not (out_ptr == ptr and out.nbytes == value.nbytes):
                    raise ValueError("GEAM output cannot partially overlap an input")
        out_ptr = _argument_pointer(self, out)
        self._blas("cublasDgeam", self.handle, 0, 0, m, n,
                   ct.byref(alpha_c), left_ptr, m,
                   ct.byref(beta_c), right_ptr, m,
                   out_ptr, m)
        return out

    def scatter_add(self, value, output, row0, col0, *, weight=1.0):
        """Add weight * value[r, c] into C-order output[row0:row0+r, col0:col0+c] via cublasDgeam."""
        self.check()
        val_ptr = _require_fp64_c(self, value, "Scatter input")
        out_ptr = _require_fp64_c(self, output, "Scatter output")
        if len(value.shape) != 2 or len(output.shape) != 2:
            raise ValueError("Scatter-add requires rank-two arrays")
        r, c = value.shape
        out_rows, stride = output.shape
        if (type(row0) is not int or type(col0) is not int
                or row0 < 0 or col0 < 0 or row0 + r > out_rows or col0 + c > stride
                or max(r, c, stride) > 2**31 - 1):
            raise ValueError("Invalid scatter-add placement or extent")
        if _ranges_overlap(value, output):
            raise ValueError("Scatter-add input cannot overlap output")
        alpha_c = _validate_gemm_scalar(weight, "weight")
        beta_c = ct.c_double(1.0)
        dst_ptr = out_ptr + 8 * (row0 * stride + col0)
        # C-order [r, c] is col-major [c, r] with lda=c; destination submatrix
        # has col-major shape [c, r] with ldb=ldc=stride.
        self._blas("cublasDgeam", self.handle, 0, 0, c, r,
                   ct.byref(alpha_c), val_ptr, c,
                   ct.byref(beta_c), dst_ptr, stride,
                   dst_ptr, stride)
        return output

    def scale_rows(self, matrix, weights, *, out=None):
        """Row-scale C-order 2D matrix[i, j] *= weights[i] via cublasDdgmm."""
        self.check()
        mat_ptr = _require_fp64_c(self, matrix, "Scale-rows matrix")
        w_ptr = _require_fp64_c(self, weights, "Scale-rows weights")
        if len(matrix.shape) != 2 or len(weights.shape) != 1 or weights.shape[0] != matrix.shape[0]:
            raise ValueError("Scale-rows requires 2D matrix and matching 1D row weights")
        rows, cols = matrix.shape
        if max(rows, cols) > 2**31 - 1:
            raise ValueError("Unsupported scale-rows extent")
        if out is None:
            out = self.empty(matrix.shape)
        else:
            out_ptr = _require_fp64_c(self, out, "Scale-rows output")
            if out.shape != matrix.shape:
                raise ValueError("Scale-rows output shape mismatch")
            if _ranges_overlap(out, weights):
                raise ValueError("Scale-rows output cannot overlap weights")
            if _ranges_overlap(out, matrix) and not (out_ptr == mat_ptr and out.nbytes == matrix.nbytes):
                raise ValueError("Scale-rows output cannot partially overlap matrix")
        out_ptr = _argument_pointer(self, out)
        # C-order [rows, cols] is col-major A[m=cols, n=rows] (lda=cols).
        # Scaling C rows == scaling col-major columns => C = A * diag(x) (CUBLAS_SIDE_RIGHT=1).
        self._blas("cublasDdgmm", self.handle, 1, cols, rows,
                   mat_ptr, cols, w_ptr, 1, out_ptr, cols)
        return out

    def dot(self, left, right):
        """FP64 inner product via cublasDdot_v2 (returns host float)."""
        self.check()
        left_ptr = _require_fp64_c(self, left, "Dot left")
        right_ptr = _require_fp64_c(self, right, "Dot right")
        if left.shape != right.shape or left.size > 2**31 - 1:
            raise ValueError("Dot requires matching bounded FP64 arrays")
        result = ct.c_double()
        self._blas("cublasDdot_v2", self.handle, left.size,
                   left_ptr, 1, right_ptr, 1, ct.byref(result))
        return float(result.value)

    def scal(self, target, alpha):
        """In-place FP64 scaling target *= alpha via cublasDscal_v2."""
        self.check()
        ptr = _require_fp64_c(self, target, "Scal target")
        if target.size > 2**31 - 1:
            raise ValueError("Unsupported scal extent")
        alpha_c = _validate_gemm_scalar(alpha, "alpha")
        self._blas("cublasDscal_v2", self.handle, target.size,
                   ct.byref(alpha_c), ptr, 1)
        return target

    def axpy(self, x, y, *, alpha=1.0):
        """In-place FP64 y += alpha * x via cublasDaxpy_v2."""
        self.check()
        x_ptr = _require_fp64_c(self, x, "AXPY x")
        y_ptr = _require_fp64_c(self, y, "AXPY y")
        if x.shape != y.shape or x.size > 2**31 - 1:
            raise ValueError("AXPY requires matching bounded FP64 arrays")
        if _ranges_overlap(x, y) and not (x_ptr == y_ptr and x.nbytes == y.nbytes):
            raise ValueError("AXPY operands cannot partially overlap")
        alpha_c = _validate_gemm_scalar(alpha, "alpha")
        self._blas("cublasDaxpy_v2", self.handle, x.size,
                   ct.byref(alpha_c), x_ptr, 1, y_ptr, 1)
        return y

    def close(self):
        if self.cleanup_complete:
            return
        # Execution is permanently disabled, even if an explicit cleanup-only
        # retry is later needed. Successfully destroyed resources are cleared.
        self.closed = True
        owners = tuple(getattr(self,"native_owners",()))
        if owners:
            try:
                cleanup(None,[owner.close for owner in reversed(owners)])
                if self.native_owners:
                    raise RuntimeError("Native dependents still retain CUDA session resources")
            except BaseException:
                # Never free persistent native workspaces or destroy borrowed
                # handles/stream after failed native cleanup. Owners remain
                # strongly retained for an explicit cleanup-only retry.
                self.failed = True
                raise
        # Do not continue to resource destruction after failed synchronization.
        # Execution stays disabled and all resources remain owned for retry.
        self.synchronize_device()
        actions = [allocation.free for allocation in reversed(self.allocations)]
        if self.handle is not None:
            def destroy_handle():
                self._blas("cublasDestroy_v2",self.handle)
                self.handle=None
            actions.append(destroy_handle)
        if self.stream is not None:
            def destroy_stream():
                self.rt(self.runtime.cudaStreamDestroy(self.stream))
                self.stream=None
            actions.append(destroy_stream)
        try:
            cleanup(None, actions)
        except BaseException:
            self.failed=True
            raise
        else:
            self.cleanup_complete=True
        finally:
            self.allocations[:]=[item for item in self.allocations if not item.freed]

    def __enter__(self):
        self.check()
        return self

    def __exit__(self, kind, error, tb):
        cleanup(error, [self.close])
        return False
