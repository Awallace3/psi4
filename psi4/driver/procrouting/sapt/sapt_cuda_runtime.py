"""Pybind11-backed CUDA session, cuEST DFMO provider, and GPU helpers for SAPT.

Replaces runtime ctypes C-ABI loading and shell-by-shell cuEST construction with
direct calls into ``psi4.core._sapt_cuda`` (reusing Psi4's CUDA stream, cuBLAS,
cuSOLVER, and cuEST handles plus ``BasisSet::cuest_basis()``).
"""
from contextlib import contextmanager
from dataclasses import dataclass
import math
import time
from types import SimpleNamespace

import numpy as np

from psi4 import core
from ...p4util.exceptions import ValidationError


_ARG_KIND_POINTER = 0
_ARG_KIND_INT64 = 1
_ARG_KIND_INT32 = 2


def _backend():
    mod = getattr(core, "_sapt_cuda", None)
    if mod is None:
        raise RuntimeError(
            "Psi4 was built without cuEST/CUDA SAPT support (psi4.core._sapt_cuda unavailable)."
        )
    return mod


def cleanup(primary, actions):
    """Run cleanup actions in order; preserve a primary exception if one is active."""
    first = primary
    for action in actions:
        try:
            action()
        except BaseException as err:
            if first is None:
                first = err
    if primary is None and first is not None:
        raise first


def require_spherical_basis(basis, *, role="basis"):
    """Validate that a Psi4 BasisSet uses spherical harmonics (puream)."""
    if basis is None or not hasattr(basis, "has_puream") or not basis.has_puream():
        name = getattr(basis, "name", lambda: "<unknown>")() if basis is not None else "<none>"
        raise ValidationError(
            f"GPU SAPT requires a spherical-harmonic (puream) {role} basis set; got '{name}'."
        )


def check_dfmo_matches_scf_df_mode(provider):
    """Forbid switching on the fly between cached cuEST DF SCF and integral-direct DFMO."""
    if (core.get_global_option("USE_CUEST")
            and core.get_option("SCF", "CUEST_J_BUILD") == "DF"
            and core.get_option("SCF", "CUEST_K_BUILD") == "DF"):
        scf_direct = bool(core.get_option("SCF", "CUEST_DF_INTEGRAL_DIRECT"))
        plan_direct = provider.report().get("three_index_integral_direct")
        if plan_direct is not None and bool(plan_direct) != scf_direct:
            raise ValidationError(
                "Cannot switch DF algorithm on the fly between cached cuEST DF SCF and "
                "integral-direct DFMO (numerics will shift). Set CUEST_DF_INTEGRAL_DIRECT "
                "up-front before SCF or let the up-front memory check choose it."
            )


def _check_shape(shape):
    if not isinstance(shape, tuple) or not shape:
        raise ValueError("Device array shape must be a non-empty tuple of positive ints")
    total = 1
    for dim in shape:
        if type(dim) is not int or dim < 1:
            raise ValueError(f"Invalid device array dimension {dim!r}")
        total *= dim
    return shape, total


def _ranges_overlap(a, b):
    return (a.allocation is b.allocation
            and a.offset < b.offset + b.nbytes
            and b.offset < a.offset + a.nbytes)


def _validate_scalar(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float, np.floating, np.integer)):
        raise ValueError(f"Invalid scalar {name}: {value!r}")
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"Non-finite scalar {name}: {value!r}")
    return val


class _Allocation:
    __slots__ = ("session", "pointer", "nbytes", "freed")

    def __init__(self, session, pointer, nbytes):
        self.session = session
        self.pointer = int(pointer)
        self.nbytes = int(nbytes)
        self.freed = False

    def free(self):
        if self.freed:
            return
        self.freed = True
        ptr = self.pointer
        self.pointer = 0
        self.session.live_bytes = max(0, self.session.live_bytes - self.nbytes)
        if ptr:
            self.session._be.free(ptr)


class DeviceArray:
    """Contiguous typed view over a session-owned CUDA device allocation."""

    __slots__ = ("allocation", "shape", "size", "offset", "order", "dtype", "nbytes")

    def __init__(self, allocation, shape, *, offset=0, order="C", dtype=np.float64):
        shape, size = _check_shape(tuple(shape))
        dt = np.dtype(dtype)
        nbytes = size * dt.itemsize
        if type(offset) is not int or offset < 0 or offset + nbytes > allocation.nbytes:
            raise ValueError("DeviceArray view exceeds allocation bounds")
        if order not in ("C", "F"):
            raise ValueError(f"Unsupported DeviceArray order {order!r}")
        self.allocation = allocation
        self.shape = shape
        self.size = size
        self.offset = offset
        self.order = order
        self.dtype = dt
        self.nbytes = nbytes

    @property
    def pointer(self):
        if self.allocation.freed or self.allocation.session.closed:
            raise RuntimeError("DeviceArray references a freed allocation or closed CUDA session")
        return self.allocation.pointer + self.offset

    def view(self, shape, *, offset=0, order=None):
        return DeviceArray(
            self.allocation, tuple(shape),
            offset=self.offset + int(offset),
            order=self.order if order is None else order,
            dtype=self.dtype,
        )


class CUDASession:
    """Bounded RAII CUDA session over Psi4's native pybind11 CUDA/cuBLAS/cuSOLVER backend."""

    def __init__(self, *, memory_limit_bytes=None, native_persistent_bytes=0):
        if memory_limit_bytes is not None:
            if isinstance(memory_limit_bytes, bool) or not isinstance(memory_limit_bytes, int) or memory_limit_bytes < 1:
                raise ValueError("memory_limit_bytes must be None or a positive integer")
        if isinstance(native_persistent_bytes, bool) or not isinstance(native_persistent_bytes, int) or native_persistent_bytes < 0:
            raise ValueError("native_persistent_bytes must be a nonnegative integer")
        if not core.built_with_cuda():
            raise RuntimeError("Psi4 was built without AOT-compiled SAPT CUDA kernels (PSI4_ENABLE_CUDA).")
        self._be = _backend()
        self._be.ensure_initialized()
        self.stream = int(self._be.stream_ptr())
        self.limit = memory_limit_bytes
        self.live_bytes = 0
        self.peak_live_bytes = 0
        self.native_bytes = int(native_persistent_bytes)
        self.closed = False
        self.failed = False
        self.scope_depth = 0
        self.allocations = []
        self._scopes = [self.allocations]
        self.native_owners = []
        self.kernel_launches = {}
        self.kernels = frozenset(core.sapt_cuda_kernel_names())
        self.cuda_kernels_sha256 = str(core.sapt_cuda_kernels_sha256())

    @property
    def peak_bytes(self):
        return self.peak_live_bytes

    def check(self):
        if self.closed or self.failed:
            raise RuntimeError("CUDA session is closed or invalidated")

    def device_memory(self):
        self.check()
        return self._be.mem_get_info()

    def available_device_bytes(self):
        self.check()
        free_b, _ = self._be.mem_get_info()
        avail = int(free_b)
        if self.limit is not None:
            declared = max(0, int(self.limit) - int(self.live_bytes) - int(self.native_bytes))
            avail = min(avail, declared)
        return avail

    def check_memory(self, requested):
        self.check()
        if isinstance(requested, bool) or not isinstance(requested, int) or requested < 0:
            raise ValueError("Requested device bytes must be a nonnegative integer")
        if self.limit is not None and self.live_bytes + self.native_bytes + requested > self.limit:
            raise MemoryError(
                f"CUDA allocation of {requested} bytes exceeds session limit {self.limit} "
                f"(live={self.live_bytes}, native={self.native_bytes})"
            )

    def empty(self, shape, *, dtype=np.float64, zero=False):
        self.check()
        shape, size = _check_shape(tuple(shape))
        dt = np.dtype(dtype)
        nbytes = size * dt.itemsize
        self.check_memory(nbytes)
        ptr = self._be.malloc(nbytes)
        alloc = _Allocation(self, ptr, nbytes)
        self.live_bytes += nbytes
        if self.live_bytes > self.peak_live_bytes:
            self.peak_live_bytes = self.live_bytes
        self._scopes[-1].append(alloc)
        arr = DeviceArray(alloc, shape, dtype=dt)
        if zero:
            self.zero_fill(arr)
        return arr

    def upload(self, array):
        arr = np.ascontiguousarray(array, dtype=np.float64)
        dev = self.empty(arr.shape, dtype=np.float64)
        self._be.memcpy_h2d(dev.pointer, arr)
        return dev

    def upload_indices(self, array):
        arr = np.ascontiguousarray(array, dtype=np.int64)
        dev = self.empty(arr.shape, dtype=np.int64)
        self._be.memcpy_h2d(dev.pointer, arr)
        return dev

    def download(self, dev):
        self.check()
        if not isinstance(dev, DeviceArray) or dev.allocation.session is not self:
            raise ValueError("Download requires a DeviceArray owned by this session")
        out = np.empty(dev.shape, dtype=dev.dtype, order=dev.order)
        self._be.memcpy_d2h(dev.pointer, out)
        return out

    def synchronize(self):
        self.check()
        self._be.synchronize_stream()

    def synchronize_device(self):
        if not self.closed:
            self._be.synchronize_device()

    @contextmanager
    def scope(self):
        self.check()
        frame = []
        self._scopes.append(frame)
        self.scope_depth += 1
        try:
            yield
        finally:
            self.scope_depth -= 1
            self._scopes.pop()
            if frame:
                try:
                    self._be.synchronize_stream()
                finally:
                    for alloc in reversed(frame):
                        alloc.free()

    def retain_native_owner(self, owner):
        self.native_owners.append(owner)

    def release_native_owner(self, owner):
        if owner in self.native_owners:
            self.native_owners.remove(owner)

    def launch(self, name, grid, threads, arguments):
        self.check()
        if name not in self.kernels:
            raise KeyError(f"Unknown compiled SAPT CUDA kernel: {name!r}")
        packed = []
        for value in arguments:
            if isinstance(value, DeviceArray):
                if value.allocation.session is not self:
                    raise ValueError("Kernel DeviceArray argument belongs to a different session")
                packed.append((_ARG_KIND_POINTER, int(value.pointer)))
            elif value is None:
                packed.append((_ARG_KIND_POINTER, 0))
            elif isinstance(value, bool):
                packed.append((_ARG_KIND_INT32, int(value)))
            elif isinstance(value, (int, np.integer)):
                packed.append((_ARG_KIND_INT64, int(value)))
            else:
                raise TypeError(f"Unsupported kernel argument type: {type(value).__name__}")
        core.launch_sapt_cuda_kernel(name, int(grid), int(threads), self.stream, packed)
        self.kernel_launches[name] = self.kernel_launches.get(name, 0) + 1

    def _require_fp64_c(self, value, label):
        if (not isinstance(value, DeviceArray) or value.allocation.session is not self
                or value.dtype != np.float64 or value.order != "C"):
            raise ValueError(f"{label} requires an owned C-order FP64 DeviceArray")
        return value.pointer

    def _gemm_out(self, out, shape, left, right):
        if out is None:
            return self.empty(shape)
        self._require_fp64_c(out, "GEMM output")
        if out.shape != shape:
            raise ValueError(f"GEMM output shape {out.shape} != expected {shape}")
        if _ranges_overlap(out, left) or _ranges_overlap(out, right):
            raise ValueError("GEMM output cannot overlap an input")
        return out

    def gemm_at_b(self, left, right, *, alpha=1.0, beta=0.0, out=None):
        """C-order [K, M]^T @ [K, N] -> [M, N]."""
        self.check()
        lp = self._require_fp64_c(left, "GEMM left")
        rp = self._require_fp64_c(right, "GEMM right")
        if len(left.shape) != 2 or len(right.shape) != 2 or left.shape[0] != right.shape[0]:
            raise ValueError("Invalid gemm_at_b shapes")
        k, m = left.shape
        _, n = right.shape
        a, b = _validate_scalar(alpha, "alpha"), _validate_scalar(beta, "beta")
        out = self._gemm_out(out, (m, n), left, right)
        self._be.dgemm(False, True, n, m, k, a, rp, n, lp, m, b, out.pointer, n)
        return out

    def gemm(self, left, right, *, transpose_left=False, transpose_right=False,
             alpha=1.0, beta=0.0, out=None):
        """C-order op(left) @ op(right)."""
        self.check()
        lp = self._require_fp64_c(left, "GEMM left")
        rp = self._require_fp64_c(right, "GEMM right")
        if len(left.shape) != 2 or len(right.shape) != 2:
            raise ValueError("GEMM requires 2D DeviceArrays")
        lr, lc = left.shape
        rr, rc = right.shape
        m, k = (lc, lr) if transpose_left else (lr, lc)
        kr, n = (rc, rr) if transpose_right else (rr, rc)
        if k != kr:
            raise ValueError(f"Incompatible GEMM inner dimensions {k} vs {kr}")
        a, b = _validate_scalar(alpha, "alpha"), _validate_scalar(beta, "beta")
        out = self._gemm_out(out, (m, n), left, right)
        self._be.dgemm(bool(transpose_right), bool(transpose_left), n, m, k,
                       a, rp, rc, lp, lc, b, out.pointer, n)
        return out

    def gemm_batched(self, left, right, *, transpose_left=False, transpose_right=False,
                     alpha=1.0, beta=0.0, out=None, left_cols=None, right_cols=None):
        """C-order strided batched GEMM with optional rank-2 broadcast and column slices."""
        self.check()
        lp = self._require_fp64_c(left, "Batched GEMM left")
        rp = self._require_fp64_c(right, "Batched GEMM right")
        if len(left.shape) not in (2, 3) or len(right.shape) not in (2, 3):
            raise ValueError("Batched GEMM requires rank 2 or 3 operands")
        lb = left.shape[0] if len(left.shape) == 3 else None
        rb = right.shape[0] if len(right.shape) == 3 else None
        if lb is not None and rb is not None and lb != rb:
            raise ValueError("Batched GEMM batch extents differ")
        batches = lb if lb is not None else (rb if rb is not None else 1)
        lr, ld_l = left.shape[-2:]
        rr, ld_r = right.shape[-2:]
        lc0, lc = (0, ld_l) if left_cols is None else (int(left_cols[0]), int(left_cols[1]))
        rc0, rc = (0, ld_r) if right_cols is None else (int(right_cols[0]), int(right_cols[1]))
        m, k = (lc, lr) if transpose_left else (lr, lc)
        kr, n = (rc, rr) if transpose_right else (rr, rc)
        if k != kr or min(batches, m, n, k) < 1:
            raise ValueError("Unsupported batched GEMM extents")
        ls = lr * ld_l if lb is not None else 0
        rs = rr * ld_r if rb is not None else 0
        cs = m * n
        a, b = _validate_scalar(alpha, "alpha"), _validate_scalar(beta, "beta")
        out = self._gemm_out(out, (batches, m, n), left, right)
        self._be.dgemm_strided_batched(
            bool(transpose_right), bool(transpose_left), n, m, k,
            a, rp + 8 * rc0, ld_r, rs,
            lp + 8 * lc0, ld_l, ls,
            b, out.pointer, n, cs, batches,
        )
        return out

    def zero_fill(self, target):
        self.check()
        self._be.memset_zero(target.pointer, target.nbytes)
        return target

    def memset_byte(self, target, value):
        self.check()
        self._be.memset_byte(target.pointer, int(value), target.nbytes)
        return target

    def copy_d2d(self, src, dst):
        self.check()
        if src.shape != dst.shape or src.dtype != dst.dtype or src.order != dst.order:
            raise ValueError("copy_d2d requires matching DeviceArrays")
        sp, dp = src.pointer, dst.pointer
        if sp == dp:
            return dst
        if _ranges_overlap(src, dst):
            raise ValueError("copy_d2d cannot partially overlap")
        self._be.memcpy_d2d(dp, sp, src.nbytes)
        return dst

    def copy_2d(self, src, dst, *, src_col=0, dst_col=0, rows=None, cols=None):
        self.check()
        sr, ss = src.shape
        dr, ds = dst.shape
        rows = sr if rows is None else rows
        cols = ss - src_col if cols is None else cols
        if _ranges_overlap(src, dst):
            raise ValueError("copy_2d cannot overlap")
        it = src.dtype.itemsize
        self._be.memcpy_2d_d2d(dst.pointer + dst_col * it, ds * it,
                               src.pointer + src_col * it, ss * it,
                               cols * it, rows)
        return dst

    def transpose_window(self, value, *, start=0, cols=None, out=None):
        self.check()
        vp = self._require_fp64_c(value, "Transpose window")
        rows, stride = value.shape
        cols = stride - start if cols is None else cols
        shape = (cols, rows)
        if out is None:
            out = self.empty(shape)
        else:
            self._require_fp64_c(out, "Transpose output")
            if out.shape != shape or _ranges_overlap(value, out):
                raise ValueError("Invalid transpose output")
        src = vp + 8 * start
        self._be.dgeam(True, True, rows, cols, 1.0, src, stride, 0.0, src, stride, out.pointer, rows)
        return out

    def geam(self, left, right, *, alpha=1.0, beta=1.0, out=None):
        self.check()
        lp = self._require_fp64_c(left, "GEAM left")
        rp = self._require_fp64_c(right, "GEAM right")
        if left.shape != right.shape:
            raise ValueError("GEAM shape mismatch")
        a, b = _validate_scalar(alpha, "alpha"), _validate_scalar(beta, "beta")
        m = left.shape[-1] if len(left.shape) >= 2 else left.size
        n = left.size // m
        if out is None:
            out = self.empty(left.shape)
        else:
            self._require_fp64_c(out, "GEAM output")
        self._be.dgeam(False, False, m, n, a, lp, m, b, rp, m, out.pointer, m)
        return out

    def scatter_add(self, value, output, row0, col0, *, weight=1.0):
        self.check()
        vp = self._require_fp64_c(value, "Scatter input")
        op = self._require_fp64_c(output, "Scatter output")
        r, c = value.shape
        _, stride = output.shape
        w = _validate_scalar(weight, "weight")
        dst = op + 8 * (row0 * stride + col0)
        self._be.dgeam(False, False, c, r, w, vp, c, 1.0, dst, stride, dst, stride)
        return output

    def scale_rows(self, matrix, weights, *, out=None):
        self.check()
        mp = self._require_fp64_c(matrix, "Scale-rows matrix")
        wp = self._require_fp64_c(weights, "Scale-rows weights")
        rows, cols = matrix.shape
        if out is None:
            out = self.empty(matrix.shape)
        else:
            self._require_fp64_c(out, "Scale-rows output")
        self._be.ddgmm(True, cols, rows, mp, cols, wp, 1, out.pointer, cols)
        return out

    def dot(self, left, right):
        self.check()
        lp = self._require_fp64_c(left, "Dot left")
        rp = self._require_fp64_c(right, "Dot right")
        if left.shape != right.shape:
            raise ValueError("Dot shape mismatch")
        return float(self._be.ddot(left.size, lp, rp))

    def scal(self, target, alpha):
        self.check()
        tp = self._require_fp64_c(target, "Scal target")
        self._be.dscal(target.size, _validate_scalar(alpha, "alpha"), tp)
        return target

    def axpy(self, x, y, *, alpha=1.0):
        self.check()
        xp = self._require_fp64_c(x, "AXPY x")
        yp = self._require_fp64_c(y, "AXPY y")
        if x.shape != y.shape:
            raise ValueError("AXPY shape mismatch")
        self._be.daxpy(x.size, _validate_scalar(alpha, "alpha"), xp, yp)
        return y

    def dsyevd_buffer_size(self, n, a_dev, w_dev):
        self.check()
        return int(self._be.dsyevd_buffer_size(int(n), a_dev.pointer, w_dev.pointer))

    def dsyevd(self, n, a_dev, w_dev, work_dev, lwork, info_dev):
        self.check()
        self._be.dsyevd(int(n), a_dev.pointer, w_dev.pointer, work_dev.pointer, int(lwork), info_dev.pointer)

    def close(self):
        if self.closed:
            return
        try:
            self._be.synchronize_stream()
        finally:
            while self._scopes:
                frame = self._scopes.pop()
                for alloc in reversed(frame):
                    alloc.free()
            self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, kind, error, tb):
        self.close()
        return False


class CuESTDFMOProvider:
    """Native pybind11 cuEST DFMO provider with adaptive workspace sizing and strict DF-mode consistency."""

    def __init__(self, session, primary_basis, auxiliary_basis, *,
                 integral_direct=None, variable_bytes=256 * 1024**2, fitting_cutoff=1e-12):
        require_spherical_basis(primary_basis, role="primary")
        require_spherical_basis(auxiliary_basis, role="auxiliary")
        self.session = session
        self.primary_basis = primary_basis
        self.auxiliary_basis = auxiliary_basis
        self.nao = int(primary_basis.nbf())
        self.naux = int(auxiliary_basis.nbf())
        self.order = "C"
        self.variable_bytes = int(variable_bytes)
        self.fitting_cutoff = float(fitting_cutoff)
        self.closed = False
        self.failed = False
        self.calls = 0
        self.elapsed = 0.0
        self.device_factor_bytes = 0
        self.device_coefficient_bytes = 0

        if integral_direct is None:
            want_direct = bool(core.get_option("SCF", "CUEST_DF_INTEGRAL_DIRECT"))
        else:
            want_direct = bool(integral_direct)
        plan_limit = 0
        if session.limit is not None:
            plan_limit = max(1, int(session.limit) - int(session.live_bytes) - int(session.native_bytes))

        be = _backend()
        self._plan = be.CuestDFMOPlan(
            primary_basis, auxiliary_basis, want_direct, self.fitting_cutoff, plan_limit
        )
        self._persistent_bytes = int(self._plan.persistent_device_bytes)
        self.session.native_bytes += self._persistent_bytes
        self.version = tuple(self._plan.cuest_version)
        self.three_index_integral_direct = bool(self._plan.three_index_integral_direct)

    def validate_basis(self, primary, auxiliary):
        if int(primary.nbf()) != self.nao or int(auxiliary.nbf()) != self.naux:
            raise ValueError("Provider basis dimensions do not match requested primary/auxiliary basis")

    def prepare_device_compute(self):
        if self.closed or not self._plan.is_open:
            raise RuntimeError("CuESTDFMOProvider is closed")
        self.session.check()

    @contextmanager
    def sibling_provider(self, auxiliary_basis):
        with CuESTDFMOProvider(
            self.session, self.primary_basis, auxiliary_basis,
            integral_direct=self.three_index_integral_direct,
            variable_bytes=self.variable_bytes,
            fitting_cutoff=self.fitting_cutoff,
        ) as sibling:
            sibling.prepare_device_compute()
            yield sibling

    def query_device_workspace(self, nl, nr, *, variable_bytes=None):
        """Query DFMO temporary workspace and adapt variable_bytes to fit available VRAM."""
        if self.closed or not self._plan.is_open:
            raise RuntimeError("CuESTDFMOProvider is closed")
        var_bytes = self.variable_bytes if variable_bytes is None else int(variable_bytes)
        nl_list = [int(x) for x in nl]
        nr_list = [int(x) for x in nr]

        def _probe(vb):
            st, dev_b, host_b = self._plan.query_dfmo_workspace(nl_list, nr_list, int(vb))
            return int(st), SimpleNamespace(device_bytes=int(dev_b), host_bytes=int(host_b))

        avail = self.session.available_device_bytes()
        st, temp = _probe(var_bytes)
        if st != 0:
            cap = max(var_bytes, max(64 * 1024**2, avail // 2))
            cand = max(4 * 1024**2, var_bytes * 2)
            while cand <= cap:
                st2, temp2 = _probe(cand)
                if st2 == 0:
                    var_bytes, st, temp = cand, st2, temp2
                    break
                cand *= 2
        if st != 0:
            raise RuntimeError(
                f"cuestDFMOIntegralsComputeWorkspaceQuery failed (status {st}) "
                f"even after stepping variable_bytes up to {var_bytes} bytes"
            )
        if avail > 0 and temp.device_bytes > avail and var_bytes > 0:
            cand = var_bytes // 2
            while cand >= 1024**2:
                st2, temp2 = _probe(cand)
                if st2 != 0:
                    break
                var_bytes, temp = cand, temp2
                if temp.device_bytes <= avail:
                    break
                cand //= 2
        return var_bytes, temp

    def compute_device(self, pairs, *, variable_bytes=None):
        """Transform device AO coefficient pairs (left, right) into (naux, nl, nr) DFMO factors."""
        if self.closed or not self._plan.is_open:
            raise RuntimeError("CuESTDFMOProvider is closed")
        if not pairs:
            raise ValueError("DFMO pairs dict cannot be empty")
        started = time.perf_counter()
        names = list(pairs.keys())
        lefts = [pairs[k][0] for k in names]
        rights = [pairs[k][1] for k in names]
        nl = [int(a.shape[1]) for a in lefts]
        nr = [int(b.shape[1]) for b in rights]
        for arr in lefts + rights:
            if arr.shape[0] != self.nao or arr.dtype != np.float64 or arr.order != "C":
                raise ValueError("DFMO coefficients must be owned C-order FP64 [nao, ncol] DeviceArrays")

        total_elems = sum(self.naux * l * r for l, r in zip(nl, nr))
        output = self.session.empty((total_elems,))
        with self.session.scope():
            # Pack transposed coefficients [sum(nl), nao] and [sum(nr), nao] on device.
            cl = self.session.empty((sum(nl), self.nao))
            cr = self.session.empty((sum(nr), self.nao))
            off = 0
            for arr in lefts:
                tgt = cl.view((arr.shape[1], self.nao), offset=off)
                self.session.transpose_window(arr, out=tgt)
                off += arr.nbytes
            off = 0
            for arr in rights:
                tgt = cr.view((arr.shape[1], self.nao), offset=off)
                self.session.transpose_window(arr, out=tgt)
                off += arr.nbytes

            eff_var, temp_desc = self.query_device_workspace(nl, nr, variable_bytes=variable_bytes)
            temp_dev_ptr = 0
            if temp_desc.device_bytes > 0:
                temp_dev = self.session.empty((temp_desc.device_bytes,), dtype=np.uint8)
                temp_dev_ptr = temp_dev.pointer
            self._plan.compute_dfmo(
                nl, nr, cl.pointer, cr.pointer, output.pointer,
                temp_dev_ptr, temp_desc.device_bytes, temp_desc.host_bytes, eff_var,
            )

        factors = {}
        offset = 0
        for name, l, r in zip(names, nl, nr):
            sz = self.naux * l * r
            factors[name] = output.view((self.naux, l, r), offset=8 * offset, order="C")
            offset += sz
        self.calls += 1
        self.device_factor_bytes += 8 * total_elems
        self.device_coefficient_bytes += 8 * self.nao * (sum(nl) + sum(nr))
        self.elapsed += time.perf_counter() - started
        return factors

    def report(self):
        return {
            "producer": "cuEST C++ pybind11; native FP64",
            "calls": self.calls,
            "three_index_integral_direct": self.three_index_integral_direct,
            "persistent_device_bytes": self._persistent_bytes,
            "device_factor_bytes": self.device_factor_bytes,
            "device_coefficient_bytes": self.device_coefficient_bytes,
            "producer_seconds": self.elapsed,
            "native_version": self.version,
        }

    def close(self):
        if self.closed:
            return
        self.closed = True
        try:
            self._plan.close()
        finally:
            self.session.native_bytes = max(0, self.session.native_bytes - self._persistent_bytes)

    def __enter__(self):
        return self

    def __exit__(self, kind, error, tb):
        self.close()
        return False


@contextmanager
def default_cuda_provider_factory(primary, auxiliary, *, memory_limit_bytes=None,
                                  variable_bytes=None, integral_direct=None):
    """Default context manager creating a CUDASession + native pybind11 CuESTDFMOProvider."""
    if variable_bytes is None:
        if memory_limit_bytes is None:
            variable_bytes = 256 * 1024**2
        else:
            variable_bytes = min(256 * 1024**2, max(1 * 1024**2, memory_limit_bytes // 8))
    with CUDASession(memory_limit_bytes=memory_limit_bytes) as session:
        with CuESTDFMOProvider(
            session, primary, auxiliary,
            integral_direct=integral_direct, variable_bytes=variable_bytes,
        ) as provider:
            yield provider


@dataclass(frozen=True)
class OverlapBlocksDevice:
    s11: DeviceArray
    s12: DeviceArray
    s22: DeviceArray


class CuESTOverlapBlocks:
    """Primary/MINAO AO overlap blocks uploaded to GPU for device IAO construction."""

    def __init__(self, session, primary_basis, minimal_basis, *, retained_centers=None):
        require_spherical_basis(primary_basis, role="primary")
        require_spherical_basis(minimal_basis, role="minimal")
        self.session = session
        self.primary_basis = primary_basis
        self.minimal_basis = minimal_basis
        ncenter = int(primary_basis.molecule().natom())
        centers = tuple(range(ncenter)) if retained_centers is None else tuple(retained_centers)
        if not centers or centers != tuple(sorted(set(centers))):
            raise ValueError("Ordered unique retained MINAO center metadata required")
        self.retained_centers = centers
        min_centers = tuple(
            int(minimal_basis.function_to_center(i)) for i in range(minimal_basis.nbf())
        )
        self.minimal_indices = tuple(i for i, c in enumerate(min_centers) if c in centers)
        self.minimal_atom_centers = tuple(min_centers[i] for i in self.minimal_indices)
        self.local_atom_indices = tuple(centers.index(c) for c in self.minimal_atom_centers)
        P, M = int(primary_basis.nbf()), len(self.minimal_indices)
        self.work_plan = {
            "primary_dimension": P,
            "minimal_dimension": M,
            "matrix_and_index_bytes": 8 * (P * P + P * M + M * M),
        }
        self.calls = 0

    def compute(self):
        mints = core.MintsHelper(self.primary_basis)
        s_pp = np.asarray(mints.ao_overlap(self.primary_basis, self.primary_basis).np, dtype=np.float64)
        s_pm_full = np.asarray(mints.ao_overlap(self.primary_basis, self.minimal_basis).np, dtype=np.float64)
        s_mm_full = np.asarray(mints.ao_overlap(self.minimal_basis, self.minimal_basis).np, dtype=np.float64)
        idx = np.asarray(self.minimal_indices, dtype=np.int64)
        s_pm = np.ascontiguousarray(s_pm_full[:, idx])
        s_mm = np.ascontiguousarray(s_mm_full[np.ix_(idx, idx)])
        self.calls += 1
        return OverlapBlocksDevice(
            self.session.upload(s_pp),
            self.session.upload(s_pm),
            self.session.upload(s_mm),
        )


class CuESTPointPotential:
    """Native pybind11 cuEST FP64 point-charge AO potential evaluator."""

    def __init__(self, session, primary_basis, *, num_charges=1):
        self.session = session
        self.primary_basis = primary_basis
        self.nao = int(primary_basis.nbf())
        self.num_charges = int(num_charges)
        self.calls = 0
        self.closed = False
        self._pot = _backend().CuestPointPotential(primary_basis, self.num_charges)
        self._persistent_bytes = int(self._pot.persistent_device_bytes)
        self.session.native_bytes += self._persistent_bytes

    def compute_device(self, xyz, q):
        if self.closed:
            raise RuntimeError("CuESTPointPotential is closed")
        if xyz.shape != (self.num_charges, 3) or q.shape != (self.num_charges,):
            raise ValueError("Fixed-count device point coordinates/charges required")
        out = self.session.empty((self.nao, self.nao))
        self._pot.compute_device(xyz.pointer, q.pointer, out.pointer)
        self.calls += 1
        return out

    def close(self):
        if self.closed:
            return
        self.closed = True
        try:
            self._pot.close()
        finally:
            self.session.native_bytes = max(0, self.session.native_bytes - self._persistent_bytes)

    def __enter__(self):
        return self

    def __exit__(self, kind, error, tb):
        self.close()
        return False
