"""Unit and contract tests for AOT-compiled SAPT dispersion/FISAPT CUDA kernels."""

import ctypes as ct
import _ctypes
import hashlib
import importlib.util
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import types
from unittest.mock import Mock

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SAPT_CPP_DIR = REPO_ROOT / "psi4/src/psi4/sapt"
SAPT_PY_DIR = REPO_ROOT / "psi4/driver/procrouting/sapt"
KERNELS_CUH = SAPT_CPP_DIR / "sapt_cuda_kernels_impl.cuh"
KERNELS_CU = SAPT_CPP_DIR / "sapt_cuda_kernels.cu"


def _load_runtime():
    pkg_name = "_test_sapt_cuda_runtime_pkg"
    if pkg_name not in sys.modules:
        pkg = types.ModuleType(pkg_name)
        pkg.__path__ = [str(SAPT_PY_DIR)]
        sys.modules[pkg_name] = pkg
    return importlib.import_module(f"{pkg_name}.sapt_cuda_runtime")


def _parse_cuh_kernels():
    text = KERNELS_CUH.read_text()
    sigs = re.findall(r"__global__\s+void\s+(\w+)\s*\(([^)]*)\)", text, re.S)
    parsed = {}
    for name, raw_args in sigs:
        params = [p.strip() for p in raw_args.split(",") if p.strip()]
        parsed[name] = params
    return parsed


def _parse_cu_registry():
    text = KERNELS_CU.read_text()
    return dict(re.findall(r'check_arity\("(\w+)",\s*a,\s*(\d+)\)', text))


def test_sapt_cuda_kernels_source_and_registry_in_sync():
    cuh_kernels = _parse_cuh_kernels()
    cu_arities = _parse_cu_registry()
    assert len(cuh_kernels) == 27
    assert set(cuh_kernels) == set(cu_arities)
    for name, params in cuh_kernels.items():
        assert len(params) == int(cu_arities[name]), f"Arity mismatch for {name}"
    launched = set()
    for py_file in SAPT_PY_DIR.glob("*.py"):
        launched.update(re.findall(r'\.launch\(\s*"(\w+)"', py_file.read_text()))
    assert launched == set(cuh_kernels), "Compiled kernels and Python callers must stay 1-to-1 synced"
    cuh_text = KERNELS_CUH.read_text()
    assert "1e20" not in cuh_text
    assert "atomicAdd" not in cuh_text


def test_python_runtime_has_no_nvrtc_or_sealed_elf_scaffolding():
    runtime_text = (SAPT_PY_DIR / "sapt_cuda_runtime.py").read_text()
    for forbidden in (
        "_compile_unit",
        "_compile_extra",
        "_NVRTC_PTX_CACHE",
        "nvrtcCreateProgram",
        "cuModuleLoadData",
        "identity_owner",
        "sapt_cuest_owned_runtime",
    ):
        assert forbidden not in runtime_text
    assert not (SAPT_PY_DIR / "sapt_dispersion_cuda_kernels.py").exists()
    assert not (SAPT_PY_DIR / "sapt_cuest250_identity.py").exists()
    assert not (SAPT_PY_DIR / "sapt_cuest_owned_runtime.py").exists()
    assert not (SAPT_PY_DIR / "sapt_cuest_sealed_runtime.py").exists()
    assert not (REPO_ROOT / "psi4_runtime_support").exists()


def test_cmake_enables_cuda_from_either_psi4_enable_cuda_or_libxc():
    root_cmake = (REPO_ROOT / "CMakeLists.txt").read_text()
    sub_cmake = (REPO_ROOT / "psi4/src/psi4/CMakeLists.txt").read_text()
    sapt_cmake = (SAPT_CPP_DIR / "CMakeLists.txt").read_text()
    assert "option(PSI4_ENABLE_CUDA" in root_cmake
    assert "-DPSI4_ENABLE_CUDA=${PSI4_ENABLE_CUDA}" in root_cmake
    assert "if(PSI4_ENABLE_CUDA OR Libxc_ENABLE_CUDA)" in sub_cmake
    assert "enable_language(CUDA)" in sub_cmake
    assert "sapt_cuda_kernels.cu" in sapt_cmake
    assert "--fmad=false" in sapt_cmake


def test_session_launch_packs_tagged_args_and_guards_ownership():
    runtime = _load_runtime()

    def make_session():
        session = runtime.CUDASession.__new__(runtime.CUDASession)
        session.closed = session.failed = False
        session.device = 0
        session.stream = 7
        session.functions = frozenset({"pack_factors"})
        session.kernel_launches = {}
        session._kernel_launcher = Mock()
        session.runtime = types.SimpleNamespace(cudaGetDevice=Mock(return_value=(0, 0)))

        def array(shape, ptr):
            nbytes = int(np.prod(shape)) * 8
            return runtime.DeviceArray(runtime._Allocation(session, ptr, nbytes), shape)

        return session, array

    session, array = make_session()
    left, right = array((2,), 1000), array((2,), 2000)
    session.launch("pack_factors", 2, 128, [-1, left, right, None, True, False])
    session._kernel_launcher.assert_called_once_with(
        "pack_factors",
        2,
        128,
        7,
        [(1, -1), (0, 1000), (0, 2000), (0, 0), (2, 1), (2, 0)],
    )
    assert session.kernel_launches == {"pack_factors": 1}

    # Unknown kernel fails before native enqueue and without poisoning session.
    with pytest.raises(KeyError, match="Unknown compiled SAPT CUDA kernel"):
        session.launch("nonexistent_kernel", 1, 128, [])
    assert not session.failed

    # Re-entrant mutation of DeviceArray offset during scalar coercion is rejected.
    session2, array2 = make_session()
    arr = array2((2,), 4000)

    class MutateOffset:
        def __index__(self):
            arr.offset = 8
            return 3

    with pytest.raises(RuntimeError, match="address changed"):
        session2.launch("pack_factors", 1, 128, [arr, MutateOffset()])
    session2._kernel_launcher.assert_not_called()
    assert session2.failed


def test_session_cublas_and_dma_helpers():
    runtime = _load_runtime()

    calls = []
    rt_calls = []

    def make_blas_fn(name, *, dot_value=None):
        def fn(*args):
            unpacked = []
            for arg in args:
                if hasattr(arg, "_obj"):
                    if dot_value is not None and isinstance(arg._obj, ct.c_double) and arg is args[-1]:
                        arg._obj.value = dot_value
                    unpacked.append(arg._obj.value)
                else:
                    unpacked.append(arg)
            calls.append((name, unpacked))
            return 0
        return fn

    session = runtime.CUDASession.__new__(runtime.CUDASession)
    session.closed = session.failed = False
    session.device = 0
    session.stream = 11
    session.handle = 99
    session.blas_calls = {}
    session.blas = types.SimpleNamespace(
        cublasDgeam=make_blas_fn("cublasDgeam"),
        cublasDdgmm=make_blas_fn("cublasDdgmm"),
        cublasDdot_v2=make_blas_fn("cublasDdot_v2", dot_value=12.5),
        cublasDscal_v2=make_blas_fn("cublasDscal_v2"),
        cublasDaxpy_v2=make_blas_fn("cublasDaxpy_v2"),
    )
    memcpy_kind = types.SimpleNamespace(cudaMemcpyDeviceToDevice=3)
    session.runtime = types.SimpleNamespace(
        cudaGetDevice=Mock(return_value=(0, 0)),
        cudaMemcpyKind=memcpy_kind,
        cudaMemsetAsync=lambda *a: (rt_calls.append(("memset", a)), (0,))[1],
        cudaMemcpyAsync=lambda *a: (rt_calls.append(("memcpy", a)), (0,))[1],
        cudaMemcpy2DAsync=lambda *a: (rt_calls.append(("memcpy2d", a)), (0,))[1],
    )

    def make_arr(shape, ptr):
        nbytes = int(np.prod(shape)) * 8
        return runtime.DeviceArray(runtime._Allocation(session, ptr, nbytes), shape)

    a = make_arr((3, 5), 1000)
    b = make_arr((3, 5), 2000)
    out = make_arr((3, 5), 3000)
    t_out = make_arr((2, 3), 4000)
    w = make_arr((3,), 5000)
    big = make_arr((6, 7), 6000)
    blk = make_arr((2, 3), 7000)

    # DMA helpers
    session.zero_fill(w)
    assert rt_calls[-1] == ("memset", (5000, 0, 24, 11))

    session.copy_d2d(a, out)
    assert rt_calls[-1] == ("memcpy", (3000, 1000, 120, 3, 11))

    # Same-range copy_d2d is a no-op; partial overlap is rejected.
    n_before = len(rt_calls)
    session.copy_d2d(a, a)
    assert len(rt_calls) == n_before
    with pytest.raises(ValueError, match="partially overlap"):
        session.copy_d2d(a.view((2, 5), offset=0), a.view((2, 5), offset=40))

    session.copy_2d(a, big, src_col=2, dst_col=1, rows=3, cols=2)
    assert rt_calls[-1] == ("memcpy2d", (6000 + 8, 56, 1000 + 16, 40, 16, 3, 3, 11))

    # transpose_window: C-order a[:, 1:3] (3x2, stride=5) -> t_out (2x3)
    session.transpose_window(a, start=1, cols=2, out=t_out)
    assert calls[-1] == ("cublasDgeam", [99, 1, 1, 3, 2, 1.0, 1008, 5, 0.0, 1008, 5, 4000, 3])
    with pytest.raises(ValueError, match="overlap"):
        session.transpose_window(a, start=0, cols=5, out=a.view((5, 3)))

    # geam: out = 2*a - 3*b (C-order 3x5 -> col-major m=5, n=3)
    session.geam(a, b, alpha=2.0, beta=-3.0, out=out)
    assert calls[-1] == ("cublasDgeam", [99, 0, 0, 5, 3, 2.0, 1000, 5, -3.0, 2000, 5, 3000, 5])
    # Exact in-place geam allowed; partial overlap rejected.
    session.geam(a, b, alpha=1.0, beta=0.5, out=b)
    assert calls[-1] == ("cublasDgeam", [99, 0, 0, 5, 3, 1.0, 1000, 5, 0.5, 2000, 5, 2000, 5])

    # scatter_add: big[2:4, 3:6] += 4.0 * blk[2, 3]
    session.scatter_add(blk, big, 2, 3, weight=4.0)
    expected_dst = 6000 + 8 * (2 * 7 + 3)
    assert calls[-1] == ("cublasDgeam", [99, 0, 0, 3, 2, 4.0, 7000, 3, 1.0, expected_dst, 7, expected_dst, 7])

    # scale_rows: C-order (3, 5) row-scaled by w (3,) -> CUBLAS_SIDE_RIGHT=1, m=5, n=3
    session.scale_rows(a, w, out=out)
    assert calls[-1] == ("cublasDdgmm", [99, 1, 5, 3, 1000, 5, 5000, 1, 3000, 5])

    # BLAS-1: dot, scal, axpy
    assert session.dot(a, b) == 12.5
    assert calls[-1] == ("cublasDdot_v2", [99, 15, 1000, 1, 2000, 1, 12.5])

    session.scal(out, -2.5)
    assert calls[-1] == ("cublasDscal_v2", [99, 15, -2.5, 3000, 1])

    session.axpy(a, out, alpha=0.25)
    assert calls[-1] == ("cublasDaxpy_v2", [99, 15, 0.25, 1000, 1, 3000, 1])
    assert session.blas_calls == {
        "cublasDgeam": 4,
        "cublasDdgmm": 1,
        "cublasDdot_v2": 1,
        "cublasDscal_v2": 1,
        "cublasDaxpy_v2": 1,
    }


def test_cuest_factory_abi_version_dispatch_without_sha256():
    _load_runtime()
    abi = importlib.import_module("_test_sapt_cuda_runtime_pkg.sapt_cuest_factory_abi")

    def fake_native(ver, math_mode=1):
        def getter(val):
            def fn(handle, out_ptr):
                out_ptr._obj.value = val
                return 0
            return fn
        return types.SimpleNamespace(
            cuestGetMajorVersion=getter(ver[0]),
            cuestGetMinorVersion=getter(ver[1]),
            cuestGetPatchVersion=getter(ver[2]),
            cuestGetMathMode=getter(math_mode),
        )

    assert abi.native_version(fake_native((0, 3, 0)), 1234) == (0, 3, 0)
    assert abi.native_version(fake_native((0, 2, 50)), 1234) == (0, 2, 50)
    with pytest.raises(RuntimeError, match=">= 0.2.50"):
        abi.native_version(fake_native((0, 2, 0)), 1234)
    assert abi.native_math_mode(fake_native((0, 3, 0), 1), 1234) == 1
    with pytest.raises(RuntimeError, match="FP64 math mode 1"):
        abi.native_math_mode(fake_native((0, 3, 0), 0), 1234)


def test_bind_compiled_kernels_reports_missing_cuda_build(monkeypatch):
    runtime = _load_runtime()
    fake_core = types.SimpleNamespace(built_with_cuda=lambda: False)
    fake_psi4 = types.SimpleNamespace(core=fake_core)
    monkeypatch.setitem(sys.modules, "psi4", fake_psi4)
    with pytest.raises(RuntimeError, match="-DPSI4_ENABLE_CUDA=ON"):
        runtime._bind_compiled_kernels()


def test_cuh_kernels_compile_and_match_sapt0_dispersion_oracle_on_cpu_shim():
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("C++ compiler unavailable for serial qualifier-shim check")

    shim = """
#include <cmath>
#define __global__
#define __device__
#define __forceinline__
#define __shared__
#define __syncthreads() ((void)0)
struct Dim { unsigned int x, y, z; };
static const Dim blockIdx = {0, 0, 0}, threadIdx = {0, 0, 0},
                 blockDim = {1, 1, 1}, gridDim = {1, 1, 1};
"""
    with tempfile.TemporaryDirectory(prefix="psi4-sapt-cuda-cuh-") as tmpdir:
        src = Path(tmpdir) / "serial.cc"
        so = Path(tmpdir) / "serial.so"
        src.write_text(shim + KERNELS_CUH.read_text())
        res = subprocess.run(
            [compiler, "-std=c++14", "-shared", "-fPIC", "-O0", str(src), "-o", str(so)],
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert res.returncode == 0, res.stderr

        lib = ct.CDLL(str(so))
        try:
            lib.reduce_dispersion.argtypes = [ct.c_longlong] * 6 + [ct.c_void_p] * 9
            lib.reduce_dispersion.restype = None

            rng = np.random.default_rng(42)
            A, B, R, S = 2, 3, 4, 5
            ea = -rng.uniform(0.6, 1.2, A)
            eb = -rng.uniform(0.7, 1.3, B)
            er = rng.uniform(0.1, 0.5, R)
            es = rng.uniform(0.2, 0.6, S)
            V = np.ascontiguousarray(rng.normal(size=(R, A, S, B)))
            X = np.ascontiguousarray(rng.normal(size=(R, A, S, B)))
            W = np.ascontiguousarray(rng.normal(size=(S, A, R, B)))
            disp = np.zeros((A, B), dtype=np.float64)
            exch = np.zeros((A, B), dtype=np.float64)

            lib.reduce_dispersion(
                A, B, R, S, 0, 0,
                ea.ctypes.data, eb.ctypes.data, er.ctypes.data, es.ctypes.data,
                V.ctypes.data, X.ctypes.data, W.ctypes.data,
                disp.ctypes.data, exch.ctypes.data,
            )

            denom = ea[None, :, None, None] + eb[None, None, None, :] - er[:, None, None, None] - es[None, None, :, None]
            T = V / denom
            expected_disp = 4.0 * np.einsum("rasb,rasb->ab", T, V)
            expected_exch = -2.0 * (
                np.einsum("rasb,rasb->ab", T, X) + np.einsum("rasb,sarb->ab", T, W)
            )
            np.testing.assert_allclose(disp, expected_disp, rtol=1e-13, atol=1e-14)
            np.testing.assert_allclose(exch, expected_exch, rtol=1e-13, atol=1e-14)
        finally:
            _ctypes.dlclose(lib._handle)


def test_psi4_core_sapt_cuda_bindings():
    psi4 = pytest.importorskip("psi4")
    built = psi4.core.built_with_cuda()
    names = psi4.core.sapt_cuda_kernel_names()
    digest = psi4.core.sapt_cuda_kernels_sha256()

    if built:
        assert len(names) == 27
        assert set(names) == set(_parse_cuh_kernels())
        expected_digest = hashlib.sha256(KERNELS_CUH.read_bytes()).hexdigest()
        assert digest == expected_digest
        with pytest.raises(RuntimeError, match="Unknown compiled SAPT CUDA kernel"):
            psi4.core.launch_sapt_cuda_kernel("not_a_kernel", 1, 1, 0, [])
    else:
        assert names == []
        assert digest == ""
        with pytest.raises(RuntimeError, match="-DPSI4_ENABLE_CUDA=ON"):
            psi4.core.launch_sapt_cuda_kernel("reduce_dispersion", 1, 1, 0, [])
