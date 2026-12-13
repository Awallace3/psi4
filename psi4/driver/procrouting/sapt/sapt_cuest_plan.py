"""cuEST plan ownership, C-ABI bindings, spherical basis snapshots, and phase timings.

Combines:
- Host-side inclusive phase timings (PhaseTimings)
- Pure structural spherical basis snapshots (require_spherical_basis,
  ShellSnapshot, BasisSnapshot, snapshot_basis, snapshot_pair)
- cuEST C-ABI descriptors, version/math-mode checks, and factory parameter
  helpers (load_cuest_library, configure_dfmo_abi, configure_factory_abi,
  native_version, native_math_mode, _FactoryAPI, admit_factory_api)
- Owned cuEST context/bases/pair-list/DF plan lifecycle (DiagnosticPlanOwner,
  _Resource)

No native calls at import. Uses standard dynamic library loading (explicit path,
sdk_root/lib, or dynamic linker search) and queries the live cuEST version and
FP64 math mode directly from libcuest.
"""
from contextlib import contextmanager
import ctypes as ct
from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
import operator
import os
from pathlib import Path
import time

import numpy as np

from .sapt_cuda_runtime import cleanup, default_cuda_search_dirs, load_library


# ---------------------------------------------------------------------------
# Host-side cuEST diagnostic timings
# ---------------------------------------------------------------------------

class PhaseTimings:
    """Accumulate inclusive wall/process-CPU intervals, including failed calls.

    Nested intervals overlap and must not be summed. Process CPU includes native
    worker threads, so it can exceed wall time; it is not a GPU utilization metric.
    This adds no synchronization and changes no native lifetime or admission rule.
    """

    def __init__(self):
        self.phases = {}

    @contextmanager
    def measure(self, name):
        wall, cpu = time.perf_counter(), time.process_time()
        failed = True
        try:
            yield
            failed = False
        finally:
            cpu_elapsed = time.process_time() - cpu
            wall_elapsed = time.perf_counter() - wall
            row = self.phases.setdefault(name, {
                "calls": 0, "failures": 0, "wall_seconds": 0.0, "process_cpu_seconds": 0.0})
            row["calls"] += 1
            row["failures"] += int(failed)
            row["wall_seconds"] += wall_elapsed
            row["process_cpu_seconds"] += cpu_elapsed

    def report(self):
        return {
            "scope": "Inclusive host wall/process CPU; nested intervals overlap; not GPU kernel time",
            "phases": {name: dict(row) for name, row in self.phases.items()},
        }


# ---------------------------------------------------------------------------
# Spherical basis structural preflight snapshots
# ---------------------------------------------------------------------------

def _count(value, label, *, minimum=0, maximum=2**63 - 1):
    if isinstance(value, bool):
        raise ValueError(f"{label} must be an integer, not bool")
    try:
        value = operator.index(value)
    except TypeError as error:
        raise ValueError(f"{label} must be an integer") from error
    if not minimum <= value <= maximum:
        raise ValueError(f"{label} outside supported bounds")
    return value


def _real(value, label, *, positive=False):
    if isinstance(value, bool):
        raise ValueError(f"{label} must be finite real data")
    value = float(value)
    if not math.isfinite(value) or (positive and value <= 0):
        raise ValueError(f"{label} must be finite" + (" and positive" if positive else ""))
    return value


def require_spherical_basis(basis, *, role):
    """Reject Cartesian/mixed shells before numerical setup or factory entry.

    Inspect the actual shell representation, not just nbf/nao (identical for
    S/P shells) or a global option that may not describe the built basis.
    No conversion or option mutation is performed.
    """
    if role not in ("primary", "auxiliary"):
        raise ValueError("Basis role must be primary or auxiliary")
    for index in range(_count(basis.nshell(), "shell count", minimum=1)):
        shell = basis.shell(index)
        pure, cartesian = shell.is_pure(), shell.is_cartesian()
        if not isinstance(pure, bool) or not isinstance(cartesian, bool) or pure == cartesian:
            raise ValueError("Shell representation flags are inconsistent")
        if not pure:
            raise NotImplementedError(f"CUDA dispersion requires spherical {role} basis shells only")


@dataclass(frozen=True)
class ShellSnapshot:
    index: int
    center: int
    am: int
    pure: bool
    nfunction: int
    ncartesian: int
    function_offset: int
    cartesian_offset: int
    xyz: tuple
    exponents: tuple
    psi4_coefficients: tuple
    original_coefficients: tuple
    erd_coefficients: tuple


@dataclass(frozen=True)
class BasisSnapshot:
    role: str
    ncenter: int
    nbf: int
    ncartesian: int
    shells: tuple
    coordinates: tuple
    molecule_coordinates: tuple
    fingerprint: str
    # Retention/identity only, not part of the mathematical fingerprint.
    owner: object = field(compare=False, repr=False)

    @property
    def shells_per_center(self):
        return tuple(sum(shell.center == center for shell in self.shells)
                     for center in range(self.ncenter))

    def assert_unchanged(self):
        try:
            fresh = snapshot_basis(self.owner, role=self.role)
        except (ValueError, NotImplementedError) as error:
            raise ValueError("Psi4 basis changed since native-factory preflight") from error
        if fresh.fingerprint != self.fingerprint:
            raise ValueError("Psi4 basis changed since native-factory preflight")


def snapshot_basis(basis, *, role):
    """Read exported Psi4 properties/methods without guessing native conventions.

    Initial structural scope rejects ECP, non-center-contiguous shell order,
    missing centers, angular-momentum holes, and mixed shell representations.
    Primary and auxiliary shells must already be spherical; no Cartesian case
    or implicit conversion is supported.
    Shell and owning-molecule coordinates must agree exactly; independently
    moved/stale bases are unsupported. This is NOT a cuEST coordinate-unit proof.
    """
    if role not in ("primary", "auxiliary"):
        raise ValueError("Basis role must be primary or auxiliary")
    if basis.has_ECP() or basis.n_ecp_core():
        raise NotImplementedError("cuEST factory ECP conversion is unsupported")
    molecule = basis.molecule()
    ncenter = _count(molecule.natom(), "center count", minimum=1)
    molecule_coordinates = tuple(
        tuple(_real(getattr(molecule, axis)(center), "molecule coordinate") for axis in ("x", "y", "z"))
        for center in range(ncenter))
    nshell = _count(basis.nshell(), "shell count", minimum=1)
    nbf = _count(basis.nbf(), "basis function count", minimum=1)
    ncartesian = _count(basis.nao(), "Cartesian function count", minimum=1)
    shells, centers, angular = [], {}, {center: set() for center in range(ncenter)}
    function_offset = cartesian_offset = primitives = 0
    previous_center = -1
    for index in range(nshell):
        shell = basis.shell(index)
        center = _count(basis.shell_to_center(index), "shell center", maximum=ncenter - 1)
        if center != shell.ncenter:
            raise ValueError("Shell center disagrees with basis mapping")
        if center < previous_center:
            raise NotImplementedError("Native AO permutation for non-center-contiguous shells is unadmitted")
        previous_center = center
        am = _count(shell.am, "angular momentum", maximum=10)
        pure, cartesian = shell.is_pure(), shell.is_cartesian()
        if not isinstance(pure, bool) or not isinstance(cartesian, bool) or pure == cartesian:
            raise ValueError("Shell representation flags are inconsistent")
        if not pure:
            raise NotImplementedError(f"CUDA dispersion requires spherical {role} basis shells only")
        nprimitive = _count(shell.nprimitive, "primitive count", minimum=1)
        nf = _count(shell.nfunction, "shell function count", minimum=1)
        nc = _count(shell.ncartesian, "shell Cartesian count", minimum=1)
        if nc != (am + 1) * (am + 2) // 2 or nf != (2 * am + 1 if pure else nc):
            raise ValueError("Shell angular momentum/function dimensions disagree")
        offsets = (_count(basis.shell_to_basis_function(index), "basis shell offset"),
                   _count(shell.function_index, "shell function offset"),
                   _count(basis.shell_to_ao_function(index), "Cartesian shell offset"))
        if offsets != (function_offset, function_offset, cartesian_offset):
            raise ValueError("Shell offsets require an unadmitted AO permutation")
        xyz = tuple(_real(shell.coord(k), "shell coordinate") for k in range(3))
        if center in centers and centers[center] != xyz:
            raise ValueError("Shells on one center have different coordinates")
        centers[center] = xyz
        exponents = tuple(_real(shell.exp(p), "primitive exponent", positive=True)
                          for p in range(nprimitive))
        variants = tuple(tuple(_real(getter(p), "contraction coefficient")
                               for p in range(nprimitive))
                         for getter in (shell.coef, shell.original_coef, shell.erd_coef))
        if not any(variants[0]):
            raise ValueError("Zero-contraction shell is unsupported")
        shells.append(ShellSnapshot(index, center, am, pure, nf, nc,
                                    function_offset, cartesian_offset, xyz,
                                    exponents, *variants))
        angular[center].add(am)
        function_offset += nf
        cartesian_offset += nc
        primitives += nprimitive
    if set(centers) != set(range(ncenter)):
        raise NotImplementedError("Every native basis center must have shells")
    for values in angular.values():
        if values != set(range(max(values) + 1)):
            raise NotImplementedError("cuEST basis angular-momentum holes are unsupported")
    if len({shell.pure for shell in shells}) != 1:
        raise NotImplementedError("cuEST basis cannot mix pure and Cartesian shells")
    if (function_offset != nbf or cartesian_offset != ncartesian
            or primitives != _count(basis.nprimitive(), "basis primitive count", minimum=1)
            or max(shell.am for shell in shells) != basis.max_am()):
        raise ValueError("Basis and shell aggregate dimensions disagree")
    coordinates = tuple(centers[c] for c in range(ncenter))
    if coordinates != molecule_coordinates:
        raise ValueError("Shell/molecule geometry differ; independently moved or stale bases are unsupported")
    payload = {"schema": "psi4-shell-structure-v1", "role": role,
               "ncenter": ncenter, "nbf": nbf, "ncartesian": ncartesian,
               "shells": [asdict(shell) for shell in shells],
               "coordinates": coordinates,
               "molecule_coordinates": molecule_coordinates,
               "native_normalization_layout_units_admitted": False}
    fingerprint = hashlib.sha256(json.dumps(
        payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    return BasisSnapshot(role, ncenter, nbf, ncartesian, tuple(shells),
                         coordinates, molecule_coordinates, fingerprint, basis)


def snapshot_pair(primary, auxiliary):
    """Require one common center/geometry ordering without producing any factors."""
    primary_snapshot = snapshot_basis(primary, role="primary")
    auxiliary_snapshot = snapshot_basis(auxiliary, role="auxiliary")
    if (primary_snapshot.ncenter != auxiliary_snapshot.ncenter
            or primary_snapshot.coordinates != auxiliary_snapshot.coordinates):
        raise ValueError("Primary/RI centers or shell geometry differ")
    return primary_snapshot, auxiliary_snapshot


# ---------------------------------------------------------------------------
# cuEST C-ABI descriptors, version/math-mode checks, and factory parameters
# ---------------------------------------------------------------------------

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

    def configure_df_plan_parameters(self, parameters, *, version=None, integral_direct=False):
        """Configure full-Coulomb MATRIXPOWER DF plan policy and verify readback."""
        if integral_direct:
            if version is None or tuple(version) < (0, 3, 0):
                raise RuntimeError("Integral-direct DF plan requires cuEST >= 0.3.0")
            fields = tuple(
                (attr, name, ctype, 1 if name == "three_index_integral_direct" else expected)
                for attr, name, ctype, expected in DF_PLAN_FIELDS
            ) + (
                (8, "three_index_fitting_emulation_mode", ct.c_int, 1),
            )
        else:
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


# ---------------------------------------------------------------------------
# Owned cuEST context/bases/pair-list/DF plan
# ---------------------------------------------------------------------------

@dataclass
class _Resource:
    label: str
    destroy: object = None
    handle: object = None
    keepalive: tuple = ()
    uncertain: bool = False
    uncertainty_stage: str = ""
    stats: dict = field(default_factory=dict)


def _cleanup_admission(api):
    # Cleanup is allowed after API/session execution is invalidated, but never
    # in a fork or on another CUDA device.
    if api.pid != os.getpid():
        raise RuntimeError("Native cleanup belongs to another process")
    current = api.session.rt(api.session.runtime.cudaGetDevice())
    if current != api.session.device:
        raise RuntimeError("Native cleanup requires the original current CUDA device")
    api.session.synchronize_device()


class DiagnosticPlanOwner:
    """One explicit diagnostic plan; native owners precede borrowed CUDA release.

    Creation temporaries are released immediately after native creation and
    device synchronization complete. Reverse registration order encodes dependencies:
    each native child is registered AFTER its parents, inputs and workspaces.
    Cleanup stops at the first failure, retaining that resource and every parent.
    A second automatic close cannot retry failed native destruction: callers must
    explicitly invoke retry_cleanup(). Ambiguous failed-create outputs never
    receive speculative destructor calls.
    """
    COEFFICIENT_CANDIDATE = "UNVALIDATED_PSI4_COEF"

    def __init__(self, api, primary, auxiliary, *, coefficient_candidate,
                 host_workspace_limit=4 * 1024**3, jit_compile_threads=1,
                 integral_direct=None):
        if not isinstance(api, _FactoryAPI):
            raise TypeError("An explicitly admitted canonical native factory API is required")
        if coefficient_candidate != self.COEFFICIENT_CANDIDATE:
            raise ValueError("Only explicit UNVALIDATED_PSI4_COEF diagnostics are implemented")
        if (isinstance(host_workspace_limit, bool) or not isinstance(host_workspace_limit, int)
                or host_workspace_limit <= 0):
            raise ValueError("An explicit positive host workspace bound is required")
        if (isinstance(jit_compile_threads, bool) or not isinstance(jit_compile_threads, int)
                or not 1 <= jit_compile_threads <= 256):
            raise ValueError("JIT compile threads must be an explicit integer1..256")
        if integral_direct is not None and not isinstance(integral_direct, bool):
            raise TypeError("integral_direct must be None or bool")
        self.timings = PhaseTimings()
        self.jit_compile_threads = jit_compile_threads
        self.integral_direct = integral_direct
        with self.timings.measure("owner_admission"):
            api.check()
        if getattr(api, "_plan_owner", None) is not None:
            raise RuntimeError("This native API already has a plan owner")
        with self.timings.measure("basis_snapshot"):
            p, a = snapshot_pair(primary, auxiliary)
        allowance = api.session.native_bytes
        if (isinstance(allowance, bool) or not isinstance(allowance, int)
                or allowance < 0 or (getattr(api.session, "limit", 1) is not None and allowance <= 0)):
            raise ValueError("Declare an opaque-native memory allowance; workspaces alone are not total VRAM")
        self.api, self.session, self.pid = api, api.session, os.getpid()
        self.primary_snapshot, self.auxiliary_snapshot = p, a
        self.host_limit = host_workspace_limit
        self.resources = []
        self.retired_waiting_for_sync = []
        self.closed = self.failed = self.cleanup_complete = self.cleanup_failed = False
        self.built = self.building = self.entered = False
        self._context = self._primary = self._auxiliary = self._pairs = self._plan = None
        self.version = self.context_parameters = self.plan_parameters = None
        self.math_mode = None
        self.session.retain_native_owner(self)  # BEFORE any native construction.
        api._plan_owner = self

    def _invalidate(self):
        self.closed = self.failed = True
        self.api.failed = self.session.failed = True

    def _check(self):
        if self.closed or self.failed or self.cleanup_complete or self.pid != os.getpid():
            raise RuntimeError("Closed/invalidated diagnostic native plan; no execution retry")
        self.api.check()

    def _check_construction(self):
        self._check()
        if getattr(self.session, "scope_depth", 0):
            raise ValueError("Native construction must run outside temporary CUDA scopes")

    @staticmethod
    def _raw(resource):
        if resource is None or resource.uncertain or not resource.handle.value:
            raise RuntimeError("Native object is not live")
        return resource.handle

    def assert_live(self):
        self._check()
        try:
            self.primary_snapshot.assert_unchanged()
            self.auxiliary_snapshot.assert_unchanged()
        except BaseException:
            self._invalidate()
            raise

    @property
    def handle(self):
        self.assert_live()
        return self._raw(self._context).value

    @property
    def plan(self):
        self.assert_live()
        if not self.built:
            raise RuntimeError("Diagnostic native plan construction is incomplete")
        return self._raw(self._plan).value

    def _new_native(self, label, create, destroy, keepalive=()):
        # Aggregate shell calls by role rather than growing one row per shell.
        phase = label.split(" shell", 1)[0] + " shells" if " shell" in label else label
        self._check_construction()
        resource = _Resource(label, handle=ct.c_void_p(), keepalive=tuple(keepalive))
        resource.destroy = lambda: destroy(resource.handle)
        self.resources.append(resource)  # Retain the output slot BEFORE the call.
        status_observed = False
        try:
            with self.timings.measure(phase + ".native_create"):
                status = create(ct.byref(resource.handle))
                status_observed = True
            if status != 0:
                resource.uncertain = bool(resource.handle.value)
                resource.uncertainty_stage = "create" if resource.uncertain else ""
                self.api.status(label + " create", status)
            if not resource.handle.value:
                resource.uncertain = True
                resource.uncertainty_stage = "create"
                raise RuntimeError("Successful native creation returned a null object")
            with self.timings.measure(phase + ".synchronize"):
                self.session.synchronize_device()
            return resource
        except BaseException:
            if not status_observed:
                resource.uncertain = True
                resource.uncertainty_stage = "create"
            if not resource.handle.value and not resource.uncertain:
                self.resources[:] = [item for item in self.resources if item is not resource]
            self._invalidate()
            raise

    def _parameters(self, kind):
        native = self.api.native
        return self._new_native(
            f"parameters{kind}",
            lambda out: native.cuestParametersCreate(kind, out),
            lambda handle: native.cuestParametersDestroy(kind, handle))

    def _workspace(self, label, descriptor, temporary, *, return_resource=False):
        self._check_construction()
        host_bytes, device_bytes = int(descriptor.host_bytes), int(descriptor.device_bytes)
        known_host = sum(r.stats.get("host_bytes", 0) for r in self.resources)
        if host_bytes + known_host > self.host_limit:
            raise MemoryError("Native host workspace subtotal exceeds declared bound")
        holder = {"host": None, "device": None}
        resource = _Resource(label, keepalive=(holder,),
                             stats={"host_bytes": 0, "device_bytes": 0, "temporary": temporary})

        def release():
            if holder["device"] is not None:
                holder["device"].allocation.free()  # Cleanup may follow session closure.
                holder["device"] = None
                resource.stats["device_bytes"] = 0
            holder["host"] = None
            resource.stats["host_bytes"] = 0

        resource.destroy = release
        self.resources.append(resource)
        holder["host"] = np.empty(host_bytes, dtype=np.uint8)
        resource.stats["host_bytes"] = host_bytes
        if device_bytes:
            holder["device"] = self.session.empty((device_bytes,), dtype=np.uint8)
            resource.stats["device_bytes"] = device_bytes
        workspace = _Workspace(
            holder["host"].ctypes.data if host_bytes else 0, host_bytes,
            holder["device"].pointer if device_bytes else 0, device_bytes)
        resource.keepalive += (workspace,)
        return (resource, workspace) if return_resource else workspace

    def _workspace_object(self, label, query, create, destroy, keepalive=()):
        self._check_construction()
        persistent, temporary = _Descriptor(), _Descriptor()
        with self.timings.measure(label + ".workspace_query"):
            self.api.status(label + " workspace query", query(ct.byref(persistent), ct.byref(temporary)))
        with self.timings.measure(label + ".workspace_allocation"):
            p = self._workspace(label + " persistent", persistent, False)
            t_res, t = self._workspace(label + " creation temporary", temporary, True, return_resource=True)
        created = self._new_native(
            label, lambda out: create(ct.byref(p), ct.byref(t), out),
            destroy, (*keepalive, p))
        # _new_native synchronized the device after native creation completed;
        # release creation-only temporary workspace immediately so large plans
        # do not hold tens of GiB of finished scratch across downstream work.
        try:
            t_res.destroy()
        except BaseException:
            self._invalidate()
            raise
        self.resources[:] = [item for item in self.resources if item is not t_res]
        t_res.keepalive = ()
        t_res.destroy = None
        return created

    def _basis(self, snapshot, shell_parameters, basis_parameters):
        native, context = self.api.native, self._raw(self._context)
        self._check_construction()
        shells = []
        for shell in snapshot.shells:
            exps = np.asarray(shell.exponents, dtype=np.float64)
            # Deliberately a labeled candidate, NOT a native normalization claim.
            coefficients = np.asarray(shell.psi4_coefficients, dtype=np.float64)
            shells.append(self._new_native(
                f"{snapshot.role} shell{shell.index}",
                lambda out, s=shell, e=exps, c=coefficients: native.cuestAOShellCreate(
                    context, int(s.pure), s.am, len(s.exponents),
                    e.ctypes.data_as(PD), c.ctypes.data_as(PD),
                    self._raw(shell_parameters), out),
                native.cuestAOShellDestroy, (exps, coefficients)))
        counts = (ct.c_uint64 * snapshot.ncenter)(*snapshot.shells_per_center)
        handles = (ct.c_void_p * len(shells))(*(self._raw(s).value for s in shells))
        args = (context, snapshot.ncenter, counts, handles, self._raw(basis_parameters))
        result = self._workspace_object(
            snapshot.role + " basis",
            lambda p, t: native.cuestAOBasisCreateWorkspaceQuery(*args, p, t, None),
            lambda p, t, out: native.cuestAOBasisCreate(*args, p, t, out),
            native.cuestAOBasisDestroy, (counts, handles, snapshot))
        expected = ((0, ct.c_int32, int(snapshot.shells[0].pure)),
                    (1, ct.c_int32, int(not snapshot.shells[0].pure)),
                    (2, ct.c_int32, 0), (3, ct.c_uint64, snapshot.ncenter),
                    (4, ct.c_uint64, len(snapshot.shells)), (5, ct.c_uint64, snapshot.nbf),
                    (6, ct.c_uint64, snapshot.ncartesian),
                    (7, ct.c_uint64, sum(len(s.exponents) for s in snapshot.shells)),
                    (8, ct.c_uint64, max(s.am for s in snapshot.shells)))
        for attribute, ctype, value in expected:
            observed = ctype()
            self.api.status("basis dimension query", native.cuestQuery(
                context, 2, self._raw(result), attribute, ct.byref(observed), ct.sizeof(observed)))
            if observed.value != value:
                raise RuntimeError("Native basis representation/dimensions disagree with Psi4 snapshot")
        return result

    def build(self):
        with self.timings.measure("build_total"):
            return self._build()

    def _build(self):
        self._check_construction()
        if self.built or self.building:
            raise RuntimeError("Native construction is single-use")
        self.building = True
        try:
            native = self.api.native
            hp = self._parameters(0)
            with self.timings.measure("context_configuration"):
                self.context_parameters = self.api.configure_context_parameters(
                    self._raw(hp).value, stream=int(self.session.stream),
                    jit_compile_threads=self.jit_compile_threads)
            self._context = self._new_native(
                "context", lambda out: native.cuestCreate(self._raw(hp), out), native.cuestDestroy)
            with self.timings.measure("context_version_and_fp64"):
                self.version = native_version(native, self._raw(self._context).value)
                self.math_mode = self.api.set_owned_context_fp64(
                    self._raw(self._context).value, handle_pid=self.pid)
            sp, bp = self._parameters(1), self._parameters(2)
            with self.timings.measure("primary_basis_total"):
                self._primary = self._basis(self.primary_snapshot, sp, bp)
            with self.timings.measure("auxiliary_basis_total"):
                self._auxiliary = self._basis(self.auxiliary_snapshot, sp, bp)
            pp = self._parameters(3)
            xyz = np.asarray(self.primary_snapshot.coordinates, dtype=np.float64).reshape(-1)
            pair_args = (self._raw(self._context), self._raw(self._primary),
                         self.primary_snapshot.ncenter, xyz.ctypes.data_as(PD), 0.0, self._raw(pp))
            self._pairs = self._workspace_object(
                "primary pair list",
                lambda p, t: native.cuestAOPairListCreateWorkspaceQuery(*pair_args, p, t, None),
                lambda p, t, out: native.cuestAOPairListCreate(*pair_args, p, t, out),
                native.cuestAOPairListDestroy, (xyz,))
            want_direct = self.integral_direct
            if want_direct is None:
                try:
                    from psi4 import core as _p4core
                    want_direct = bool(
                        _p4core.get_option("SCF", "CUEST_DF_INTEGRAL_DIRECT")
                        or _p4core.get_option("FISAPT", "FISAPT_FSAPT_INTEGRAL_ALGORITHM") == "CUEST_DFMO_DIRECT"
                    )
                except Exception:
                    want_direct = False
            dp = self._parameters(5)
            with self.timings.measure("plan_configuration"):
                self.plan_parameters = self.api.configure_df_plan_parameters(
                    self._raw(dp).value, version=self.version, integral_direct=want_direct)
            plan_args = (self._raw(self._context), self._raw(self._primary),
                         self._raw(self._auxiliary), self._raw(self._pairs), self._raw(dp))
            # In automatic mode on cuEST >= 0.3.0, pre-check whether the cached 3-index DF plan
            # comfortably fits in single-device VRAM; if not, switch seamlessly to integral-direct
            # (zero 3-index tensor cached on GPU; DFMO recomputes 3-center integrals on-the-fly).
            if (not want_direct and self.integral_direct is None
                    and self.version is not None and tuple(self.version) >= (0, 3, 0)):
                p_probe, t_probe = _Descriptor(), _Descriptor()
                self.api.status(
                    "DF plan cached workspace probe",
                    native.cuestDFIntPlanCreateWorkspaceQuery(*plan_args, ct.byref(p_probe), ct.byref(t_probe), None),
                )
                avail = None
                if hasattr(self.session, "runtime") and hasattr(self.session.runtime, "cudaMemGetInfo"):
                    raw_free, _ = self.session.rt(self.session.runtime.cudaMemGetInfo())
                    avail = int(raw_free)
                if self.session.limit is not None:
                    declared = max(0, int(self.session.limit) - int(self.session.live_bytes) - int(self.session.native_bytes))
                    avail = declared if avail is None else min(avail, declared)
                p_dev = int(p_probe.device_bytes)
                t_dev = int(t_probe.device_bytes)
                if avail is not None and avail > 0 and (p_dev + t_dev > int(0.75 * avail) or p_dev > int(0.45 * avail)):
                    dp = self._parameters(5)
                    with self.timings.measure("plan_configuration_direct"):
                        self.plan_parameters = self.api.configure_df_plan_parameters(
                            self._raw(dp).value, version=self.version, integral_direct=True)
                    plan_args = (self._raw(self._context), self._raw(self._primary),
                                 self._raw(self._auxiliary), self._raw(self._pairs), self._raw(dp))
            self._plan = self._workspace_object(
                "DF plan",
                lambda p, t: native.cuestDFIntPlanCreateWorkspaceQuery(*plan_args, p, t, None),
                lambda p, t, out: native.cuestDFIntPlanCreate(*plan_args, p, t, out),
                native.cuestDFIntPlanDestroy)
            with self.timings.measure("final_synchronize"):
                self.session.synchronize_device()
            self.built = True
            return self
        except BaseException:
            self._invalidate()
            raise
        finally:
            self.building = False

    def close(self):
        if self.cleanup_complete:
            return
        if self.cleanup_failed:
            raise RuntimeError("Native cleanup previously failed; explicit retry_cleanup() required")
        with self.timings.measure("cleanup_total"):
            self._close()

    def retry_cleanup(self):
        if self.cleanup_complete:
            return
        if not self.cleanup_failed:
            raise RuntimeError("No failed native cleanup to retry")
        with self.timings.measure("cleanup_total"):
            self._close()

    def _release_retired_inputs(self):
        for resource in self.retired_waiting_for_sync:
            resource.keepalive = ()
            resource.destroy = None
        self.retired_waiting_for_sync.clear()

    def _close(self):
        self.closed = True
        self.api.failed = True
        try:
            owners = self.session.native_owners
            if not owners or owners[-1] is not self:
                raise RuntimeError("Later native leases must finish before borrowed plan teardown")
            if any(r.uncertain for r in self.resources):
                raise RuntimeError("Ambiguous native outcome retained; speculative cleanup is forbidden")
            _cleanup_admission(self.api)
            self._release_retired_inputs()
            while self.resources:
                resource = self.resources[-1]
                try:
                    status = resource.destroy()
                except BaseException as error:
                    if resource.handle is not None or not isinstance(error, Exception):
                        # No return status was observed. A native destructor
                        # might already have completed; never call it again on
                        # the assumption that its pointer is still live.
                        resource.uncertain = True
                        resource.uncertainty_stage = "destroy" if resource.handle is not None else "workspace"
                    raise
                if status is not None and status != 0:
                    raise RuntimeError(f"Native {resource.label} destroy failed: {status}")
                if resource.handle is not None:
                    resource.handle.value = None
                self.resources.pop()
                if resource.handle is not None:
                    # Successful native destruction must not be repeated if
                    # subsequent synchronization fails. Retain its host inputs
                    # until completion is established, and retain all parents.
                    self.retired_waiting_for_sync.append(resource)
                    self.session.synchronize_device()
                    self._release_retired_inputs()
                else:
                    resource.keepalive = ()
                    resource.destroy = None
            self.cleanup_complete = True
            self.session.release_native_owner(self)
            self.api._plan_owner = None
        except BaseException:
            self.cleanup_complete = False
            self.cleanup_failed = True
            self._invalidate()
            raise

    def report(self):
        return {
            "scope": "Diagnostic resource factory, NOT production/numerical admission",
            "pid": self.pid, "native_version": self.version,
            "native_math_mode": self.math_mode,
            "coefficient_candidate": self.COEFFICIENT_CANDIDATE,
            "primary_fingerprint": self.primary_snapshot.fingerprint,
            "auxiliary_fingerprint": self.auxiliary_snapshot.fingerprint,
            "context_parameter_readback": self.context_parameters,
            "requested_jit_compile_threads": self.jit_compile_threads,
            "host_phase_timings": self.timings.report(),
            "plan_parameter_readback": self.plan_parameters,
            "pair_thresholdPQ": 0.0, "production_provider_admitted": False,
            "basis_layout_metric_rank_admitted": False,
            "known_persistent_device_workspace_bytes": sum(
                r.stats.get("device_bytes", 0) for r in self.resources if not r.stats.get("temporary", False)),
            "known_retained_creation_temporary_device_bytes": sum(
                r.stats.get("device_bytes", 0) for r in self.resources if r.stats.get("temporary", False)),
            "known_host_workspace_bytes": sum(r.stats.get("host_bytes", 0) for r in self.resources),
            "declared_opaque_native_allowance_bytes": self.session.native_bytes,
            "opaque_native_internals_measured": False,
            "retained_resources": [r.label for r in self.resources],
            "retired_waiting_for_device_sync": [r.label for r in self.retired_waiting_for_sync],
            "ambiguous_create_outputs": [r.label for r in self.resources
                                         if r.uncertain and r.uncertainty_stage == "create"],
            "ambiguous_destroy_outcomes": [r.label for r in self.resources
                                           if r.uncertain and r.uncertainty_stage != "create"],
            "execution_closed": self.closed, "cleanup_complete": self.cleanup_complete}

    def __enter__(self):
        self._check()
        if self.entered:
            raise RuntimeError("Diagnostic native plan already has an active owner scope")
        try:
            if not self.built:
                self.build()
        except BaseException as error:
            cleanup(error, [self.close])
            raise
        self.entered = True
        return self

    def __exit__(self, kind, error, tb):
        try:
            cleanup(error, [self.close])
        finally:
            self.entered = False
        return False
