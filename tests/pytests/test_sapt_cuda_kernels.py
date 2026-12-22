"""Unit and GPU contract tests for AOT SAPT CUDA kernels and pybind11 _sapt_cuda backend."""

import ctypes as ct
import _ctypes
import hashlib
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

import numpy as np
import pytest

from addons import uusing

REPO_ROOT = Path(__file__).resolve().parents[2]
SAPT_CPP_DIR = REPO_ROOT / "psi4/src/psi4/sapt"
SAPT_PY_DIR = REPO_ROOT / "psi4/driver/procrouting/sapt"
KERNELS_CUH = SAPT_CPP_DIR / "sapt_cuda_kernels_impl.cuh"
KERNELS_CU = SAPT_CPP_DIR / "sapt_cuda_kernels.cu"


def _parse_cuh_kernels():
    text = KERNELS_CUH.read_text()
    sigs = re.findall(r"__global__\s+void\s+(\w+)\s*\(([^)]*)\)", text, re.S)
    return {name: [p.strip() for p in raw.split(",") if p.strip()] for name, raw in sigs}


def _parse_cu_registry():
    return dict(re.findall(r'check_arity\("(\w+)",\s*a,\s*(\d+)\)', KERNELS_CU.read_text()))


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
    assert len(launched) >= 26 and launched <= set(cuh_kernels)
    cuh_text = KERNELS_CUH.read_text()
    assert "1e20" not in cuh_text
    assert "atomicAdd" not in cuh_text


def test_python_runtime_has_no_ctypes_or_nvrtc_scaffolding():
    for fname in (
        "sapt_cuda_runtime.py",
        "sapt_dispersion_cuda.py",
        "sapt_fisapt_ibo_cuda.py",
        "sapt_fisapt_cuda.py",
    ):
        text = (SAPT_PY_DIR / fname).read_text()
        for forbidden in ("import ctypes", "ctypes as ct", "CDLL(", "nvrtcCreateProgram", "cuModuleLoadData"):
            assert forbidden not in text, f"{forbidden!r} must not appear in {fname}"
    for legacy in ("sapt_cuest_plan.py", "sapt_cuest_integrals.py", "sapt_dispersion_cuda_kernels.py"):
        assert not (SAPT_PY_DIR / legacy).exists()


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
            capture_output=True, text=True, timeout=30,
        )
        assert res.returncode == 0, res.stderr
        lib = ct.CDLL(str(so))
        try:
            lib.reduce_dispersion.argtypes = [ct.c_longlong] * 6 + [ct.c_void_p] * 9
            lib.reduce_dispersion.restype = None
            rng = np.random.default_rng(42)
            A, B, R, S = 2, 3, 4, 5
            ea, eb = -rng.uniform(0.6, 1.2, A), -rng.uniform(0.7, 1.3, B)
            er, es = rng.uniform(0.1, 0.5, R), rng.uniform(0.2, 0.6, S)
            V = np.ascontiguousarray(rng.normal(size=(R, A, S, B)))
            X = np.ascontiguousarray(rng.normal(size=(R, A, S, B)))
            W = np.ascontiguousarray(rng.normal(size=(S, A, R, B)))
            disp = np.zeros((A, B), dtype=np.float64)
            exch = np.zeros((A, B), dtype=np.float64)
            lib.reduce_dispersion(
                A, B, R, S, 0, 0,
                ea.ctypes.data, eb.ctypes.data, er.ctypes.data, es.ctypes.data,
                V.ctypes.data, X.ctypes.data, W.ctypes.data, disp.ctypes.data, exch.ctypes.data,
            )
            denom = ea[None, :, None, None] + eb[None, None, None, :] - er[:, None, None, None] - es[None, None, :, None]
            T = V / denom
            np.testing.assert_allclose(disp, 4.0 * np.einsum("rasb,rasb->ab", T, V), rtol=1e-13, atol=1e-14)
            np.testing.assert_allclose(
                exch,
                -2.0 * (np.einsum("rasb,rasb->ab", T, X) + np.einsum("rasb,sarb->ab", T, W)),
                rtol=1e-13, atol=1e-14,
            )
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
        assert digest == hashlib.sha256(KERNELS_CUH.read_bytes()).hexdigest()
        with pytest.raises(RuntimeError, match="Unknown compiled SAPT CUDA kernel"):
            psi4.core.launch_sapt_cuda_kernel("not_a_kernel", 1, 1, 0, [])
    else:
        assert names == []
        assert digest == ""
        with pytest.raises(RuntimeError, match="-DPSI4_ENABLE_CUDA=ON"):
            psi4.core.launch_sapt_cuda_kernel("reduce_dispersion", 1, 1, 0, [])


@pytest.mark.cuest
@uusing("cuest")
@uusing("cuda_cc8")
def test_pybind_cuda_session_blas_dma_and_scope():
    import psi4
    from psi4.driver.procrouting.sapt.sapt_cuda_runtime import CUDASession

    assert hasattr(psi4.core, "_sapt_cuda")
    rng = np.random.default_rng(7)
    A = rng.normal(size=(5, 4))
    B = rng.normal(size=(4, 3))
    C = rng.normal(size=(5, 3))
    W = rng.uniform(0.5, 2.0, size=(5,))
    sym = A @ A.T + np.eye(5)

    with CUDASession(memory_limit_bytes=64 * 1024**2) as s:
        with s.scope():
            dA, dB, dC, dW = s.upload(A), s.upload(B), s.upload(C), s.upload(W)
            np.testing.assert_allclose(s.download(s.gemm(dA, dB)), A @ B, atol=1e-13)
            np.testing.assert_allclose(s.download(s.gemm_at_b(dA, dC)), A.T @ C, atol=1e-13)
            np.testing.assert_allclose(s.download(s.geam(dC, s.gemm(dA, dB), alpha=2.0, beta=-0.5)),
                                       2.0 * C - 0.5 * (A @ B), atol=1e-13)
            np.testing.assert_allclose(s.download(s.transpose_window(dA, start=1, cols=2)), A[:, 1:3].T, atol=1e-14)
            np.testing.assert_allclose(s.download(s.scale_rows(dC, dW)), W[:, None] * C, atol=1e-13)
            assert s.dot(dC, dC) == pytest.approx(float(np.sum(C * C)), abs=1e-12)
            # Verify cuSOLVER symmetric eigensolver binding
            dS = s.upload(sym)
            dE = s.empty((5,))
            lwork = s.dsyevd_buffer_size(5, dS, dE)
            dWork = s.empty((lwork,))
            dInfo = s.empty((1,), dtype=np.int32)
            s.dsyevd(5, dS, dE, dWork, lwork, dInfo)
            assert int(s.download(dInfo)[0]) == 0
            np.testing.assert_allclose(s.download(dE), np.linalg.eigvalsh(sym), atol=1e-12)
            # Enforce memory limit cleanly via MemoryError
            with pytest.raises(MemoryError):
                s.empty((10000, 10000))
        assert s.live_bytes == 0
    assert s.closed and s.live_bytes == 0
