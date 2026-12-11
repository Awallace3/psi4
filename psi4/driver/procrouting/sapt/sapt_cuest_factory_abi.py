"""cuEST C-ABI descriptors, version/math-mode checks, and factory parameter helpers.

No native calls at import. Uses standard dynamic library loading (explicit path,
sdk_root/lib, or dynamic linker search) and queries the live cuEST version and
FP64 math mode directly from libcuest.
"""
import ctypes as ct
import os
from pathlib import Path

from .sapt_cuda_runtime import default_cuda_search_dirs, load_library


class _Descriptor(ct.Structure):
    _fields_ = [("host_bytes", ct.c_size_t), ("device_bytes", ct.c_size_t)]


class _Workspace(ct.Structure):
    _fields_ = [("host", ct.c_size_t), ("host_bytes", ct.c_size_t),
                ("device", ct.c_size_t), ("device_bytes", ct.c_size_t)]


H, U64 = ct.c_void_p, ct.c_uint64
PH, PU64, PD = ct.POINTER(H), ct.POINTER(U64), ct.POINTER(ct.c_double)
PQ, PW = ct.POINTER(_Descriptor), ct.POINTER(_Workspace)

DFMO_ABI = {
    "cuestGetMajorVersion": (H, ct.POINTER(ct.c_uint32)),
    "cuestGetMinorVersion": (H, ct.POINTER(ct.c_uint32)),
    "cuestGetPatchVersion": (H, ct.POINTER(ct.c_uint32)),
    "cuestGetMathMode": (H, ct.POINTER(ct.c_int)),
    "cuestParametersCreate": (ct.c_int, PH),
    "cuestParametersDestroy": (ct.c_int, H),
    "cuestDFMOIntegralsComputeWorkspaceQuery": (
        H, H, H, H, H, U64, PU64, PU64, H, H, H),
    "cuestDFMOIntegralsCompute": (
        H, H, H, H, H, U64, PU64, PU64, H, H, H),
}

FACTORY_ABI = {
    "cuestParametersConfigure": (ct.c_int, H, ct.c_int, H, ct.c_size_t),
    "cuestParametersQuery": (ct.c_int, H, ct.c_int, H, ct.c_size_t),
    "cuestCreate": (H, PH),
    "cuestDestroy": (H,),
    "cuestSetMathMode": (H, ct.c_int),
    "cuestQuery": (H, ct.c_int, H, ct.c_int, H, ct.c_size_t),
    "cuestAOShellCreate": (H, ct.c_int32, U64, U64, PD, PD, H, PH),
    "cuestAOShellDestroy": (H,),
    "cuestAOBasisCreateWorkspaceQuery": (H, U64, PU64, PH, H, PQ, PQ, PH),
    "cuestAOBasisCreate": (H, U64, PU64, PH, H, PW, PW, PH),
    "cuestAOBasisDestroy": (H,),
    "cuestAOPairListCreateWorkspaceQuery": (H, H, U64, PD, ct.c_double, H, PQ, PQ, PH),
    "cuestAOPairListCreate": (H, H, U64, PD, ct.c_double, H, PW, PW, PH),
    "cuestAOPairListDestroy": (H,),
    "cuestDFIntPlanCreateWorkspaceQuery": (H, H, H, H, H, PQ, PQ, PH),
    "cuestDFIntPlanCreate": (H, H, H, H, H, PW, PW, PH),
    "cuestDFIntPlanDestroy": (H,),
}

DF_PLAN_FIELDS = (
    (0, "fitting_cutoff", ct.c_double, 1e-12),
    (1, "relative_conditioning", ct.c_int32, 1),
    (2, "exchange_fraction", ct.c_double, 1.0),
    (3, "fitting_algorithm", ct.c_int, 1),  # MATRIXPOWER, never default QR0.
    (4, "lrc_exchange_fraction", ct.c_double, 0.0),
    (5, "lrc_omega", ct.c_double, 0.0),
    (6, "three_index_integral_direct", ct.c_int32, 0),
)
# Explicit cuEST >= 0.3.0 full-Coulomb cache weighting (0) and native FP64 (emulation OFF = 1).
DF_PLAN_0301_EXTRA_FIELDS = (
    (7, "cache_operator_weighting", ct.c_int, 0),
    (8, "three_index_fitting_emulation_mode", ct.c_int, 1),
)


def load_cuest_library(*, sdk_root=None, cuest_library=None):
    """Load libcuest from an explicit path, sdk_root/lib, or standard linker paths."""
    if cuest_library is not None:
        return load_library(cuest_library)
    extra = []
    if sdk_root is not None:
        root = Path(sdk_root)
        extra.extend([root / "lib", root / "lib64", root])
    return load_library(
        ("libcuest.so.0", "libcuest.so"),
        search_dirs=default_cuda_search_dirs(*extra),
    )


def configure_dfmo_abi(native):
    """Bind core cuEST version, math-mode, parameter, and DFMO signatures."""
    try:
        for name, args in DFMO_ABI.items():
            function = getattr(native, name)
            function.argtypes, function.restype = list(args), ct.c_int
    except AttributeError as error:
        raise RuntimeError(f"Required cuEST native symbol missing: {error}") from error
    return tuple(DFMO_ABI)


def configure_factory_abi(native):
    if (ct.sizeof(H) != 8 or ct.sizeof(ct.c_size_t) != 8
            or ct.sizeof(ct.c_int) != 4 or ct.sizeof(_Descriptor) != 16
            or ct.sizeof(_Workspace) != 32):
        raise RuntimeError("Unverified 64-bit native factory enum/pointer/workspace ABI")
    configure_dfmo_abi(native)
    try:
        for name, args in FACTORY_ABI.items():
            function = getattr(native, name)
            function.argtypes, function.restype = list(args), ct.c_int
    except AttributeError as error:
        raise RuntimeError(f"Required cuEST factory symbol missing: {error}") from error
    return tuple(FACTORY_ABI)


def native_version(native, handle):
    """Query the live cuEST handle's (major, minor, patch) version tuple."""
    if isinstance(handle, bool) or not isinstance(handle, int) or not 0 < handle < 2**64:
        raise ValueError("A valid nonnull cuEST handle is required")
    version = []
    for name in ("Major", "Minor", "Patch"):
        value = ct.c_uint32()
        status = getattr(native, f"cuestGet{name}Version")(H(handle), ct.byref(value))
        if status != 0:
            raise RuntimeError(f"Native cuEST {name} version query failed: {status}")
        version.append(int(value.value))
    result = tuple(version)
    if result < (0, 2, 50):
        raise RuntimeError(f"cuEST >= 0.2.50 is required, got {result}")
    return result


def native_math_mode(native, handle):
    """Read the live cuEST handle's math mode and require native FP64 (mode 1)."""
    if isinstance(handle, bool) or not isinstance(handle, int) or not 0 < handle < 2**64:
        raise ValueError("A valid nonnull cuEST handle is required")
    mode = ct.c_int()
    status = native.cuestGetMathMode(H(handle), ct.byref(mode))
    if status != 0:
        raise RuntimeError(f"Native cuEST math mode query failed: {status}")
    if mode.value != 1:
        raise RuntimeError(f"Native cuEST FP64 math mode 1 required, not {mode.value}")
    return int(mode.value)


def _handle(value):
    if isinstance(value, bool) or not isinstance(value, int) or not 0 < value < 2**64:
        raise ValueError("Explicit nonnull live native handle/address required")
    return H(value)


class _FactoryAPI:
    """Bound cuEST C-ABI handle; object/parameter lifetimes remain owner obligations."""
    def __init__(self, session, native, native_path, *, sdk_root=None):
        self.session, self.native = session, native
        self.native_path = str(native_path)
        self.sdk_root = None if sdk_root is None else str(Path(sdk_root).resolve())
        self.pid, self.failed = os.getpid(), False

    def check(self):
        if self.failed or self.pid != os.getpid():
            self.failed = True
            raise RuntimeError("Invalidated/foreign-process factory API; no computation retry")
        try:
            self.session.check()
        except BaseException:
            self.failed = True
            raise

    def status(self, label, code):
        if code != 0:
            self.failed = True
            raise RuntimeError(f"cuEST factory {label} failed: {code}")

    def _roundtrips(self, kind, parameters, fields):
        pointer = _handle(parameters)
        self.check()
        result = {}
        try:
            for attribute, name, ctype, expected in fields:
                value, observed = ctype(expected), ctype()
                self.status("parameters configure", self.native.cuestParametersConfigure(
                    kind, pointer, attribute, ct.byref(value), ct.sizeof(value)))
                self.status("parameters query", self.native.cuestParametersQuery(
                    kind, pointer, attribute, ct.byref(observed), ct.sizeof(observed)))
                if observed.value != expected:
                    raise RuntimeError(f"cuEST factory parameter readback differs: {name}")
                result[name] = observed.value
        except BaseException:
            self.failed = True
            raise
        return result

    def configure_context_parameters(self, parameters, *, stream, jit_compile_threads=1):
        """Borrow only the explicit stream; cuEST owns its internal BLAS/solver."""
        _handle(stream)
        if (isinstance(jit_compile_threads, bool) or not isinstance(jit_compile_threads, int)
                or not 1 <= jit_compile_threads <= 256):
            raise ValueError("JIT compile threads must be an explicit integer 1..256")
        return self._roundtrips(0, parameters, (
            (0, "cuda_stream", H, stream),
            (1, "cublas", H, None),
            (2, "cusolver", H, None),
            (8, "jit_compile_threads", ct.c_int32, jit_compile_threads),
        ))

    def configure_df_plan_parameters(self, parameters, *, version=None):
        """Configure full-Coulomb MATRIXPOWER DF plan policy and verify readback."""
        fields = DF_PLAN_FIELDS + (
            DF_PLAN_0301_EXTRA_FIELDS
            if version is not None and tuple(version) >= (0, 3, 0)
            else ()
        )
        return self._roundtrips(5, parameters, fields)

    def set_owned_context_fp64(self, handle, *, handle_pid):
        """Configure an explicitly owned live context to native FP64 (mode 1)."""
        pointer = _handle(handle)
        self.check()
        if isinstance(handle_pid, bool) or not isinstance(handle_pid, int) or handle_pid != self.pid:
            raise ValueError("An owned same-process context is required")
        try:
            self.status("set native FP64", self.native.cuestSetMathMode(pointer, 1))
            return native_math_mode(self.native, handle)
        except BaseException:
            self.failed = True
            raise


def admit_factory_api(*, session, sdk_root=None, cuest_library=None):
    """Bind libcuest C-ABI onto an active CUDASession without creating a context."""
    session.check()
    native, native_path = load_cuest_library(sdk_root=sdk_root, cuest_library=cuest_library)
    configure_factory_abi(native)
    return _FactoryAPI(session, native, native_path, sdk_root=sdk_root)
