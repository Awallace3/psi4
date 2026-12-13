"""cuEST integral adapters: DFMO factors, union overlaps, and point potentials.

Combines:
- CuESTDFMOProvider (+ POLICY): cuEST DFMO C-ABI adapter on Python-owned CUDA buffers
- CuESTOverlapBlocks (+ union_snapshot, gather_overlap_blocks): spherical primary/MINAO
  overlap blocks via a deterministic shell union
- CuESTPointPotential: owned FP64 point-charge nuclear attraction potentials

All adapters extend an explicit DiagnosticPlanOwner / CUDASession without
CuPy or CPU integral fallbacks.
"""
from contextlib import contextmanager
import ctypes as ct
from dataclasses import dataclass, replace
import hashlib
import json
import os
import time

import numpy as np

from .sapt_cuda_runtime import cleanup
from .sapt_cuest_plan import (
    DiagnosticPlanOwner,
    PD,
    PhaseTimings,
    _Descriptor,
    _Resource,
    _Workspace,
    admit_factory_api,
    configure_dfmo_abi,
    load_cuest_library,
    native_math_mode,
    native_version,
    require_spherical_basis,
    snapshot_pair,
)
from .sapt_dispersion_cuda import DeviceMath


POLICY = {"operator": "coulomb", "exchange_fraction": 1.0, "lrc_exchange_fraction": 0.0,
          "lrc_omega": 0.0, "metric_power": -0.5, "fitting_algorithm": 1,
          "relative_conditioning": 1, "fitting_cutoff": 1e-12}


# ---------------------------------------------------------------------------
# cuEST DFMO C-ABI provider
# ---------------------------------------------------------------------------

class CuESTDFMOProvider:
    def __init__(self, *, session, handle, plan, handle_pid,
                 primary_basis, auxiliary_basis, keepalive, plan_policy,
                 output_order, variable_bytes=256 * 1024**2,
                 sdk_root=None, cuest_library=None):
        if (isinstance(handle, bool) or not isinstance(handle, int) or not 0 < handle < 2**64
                or isinstance(plan, bool) or not isinstance(plan, int) or not 0 < plan < 2**64
                or handle_pid != os.getpid()
                or not keepalive or output_order not in ("C", "F")):
            raise ValueError("Explicit live same-process owned-plan context/handles/layout required")
        if any(plan_policy.get(key) != value for key, value in POLICY.items()):
            raise ValueError("DFMO needs explicit full-Coulomb MATRIXPOWER/relative1/cutoff1e-12 policy")
        if (isinstance(variable_bytes, bool) or not isinstance(variable_bytes, int) or variable_bytes < 0
                or ct.sizeof(ct.c_size_t) != 8 or ct.sizeof(ct.c_void_p) != 8):
            raise ValueError("Invalid variable workspace limit or unverified 64-bit ABI")
        require_spherical_basis(primary_basis, role="primary")
        require_spherical_basis(auxiliary_basis, role="auxiliary")
        self.session = session
        self.pid = os.getpid()
        reused = None
        for parent in keepalive:
            if (isinstance(parent, DiagnosticPlanOwner)
                    and parent.session is session
                    and parent.built and not parent.closed and not parent.failed
                    and parent.handle == handle and parent.plan == plan and parent.pid == self.pid
                    and parent.primary_snapshot.owner is primary_basis
                    and parent.auxiliary_snapshot.owner is auxiliary_basis):
                parent.assert_live()
                reused = parent.api
                break
        if reused is not None:
            self.native = reused.native
            self.native_path = reused.native_path
            self.sdk_root = reused.sdk_root if sdk_root is None else str(sdk_root)
        else:
            self.native, self.native_path = load_cuest_library(
                sdk_root=sdk_root, cuest_library=cuest_library)
            self.sdk_root = None if sdk_root is None else str(sdk_root)
        configure_dfmo_abi(self.native)
        self.handle, self.plan = handle, plan
        self.primary_basis, self.auxiliary_basis = primary_basis, auxiliary_basis
        self.keepalive = tuple(keepalive)
        self.nao, self.naux = int(primary_basis.nbf()), int(auxiliary_basis.nbf())
        if min(self.nao, self.naux) < 1:
            raise ValueError("Nonempty exact AO/RI bases required")
        self.order, self.variable_bytes = output_order, variable_bytes
        owner_host_limit = max(
            (parent.host_limit for parent in keepalive if isinstance(parent, DiagnosticPlanOwner)),
            default=4 * 1024**3,
        )
        self.host_workspace_limit = max(256 * 1024**2, int(owner_host_limit))
        self.closed = self.failed = False
        self.calls = self.input_bytes = self.output_bytes = 0
        self.elapsed = 0.0
        self.device_timings = PhaseTimings()
        self._device_parameters = None
        self._device_pending = []
        self._device_owner = self._device_ambiguous = self.cleanup_complete = False
        self.device_input_bytes = 0
        self.check_native()

    def owned_plan(self):
        """Require the exact live typed parent, not guessed handle ownership.

        Borrowed providers remain usable for ordinary DFMO; shared native
        potentials/localization and sibling plans require this capability.
        """
        self.validate_basis(self.primary_basis, self.auxiliary_basis)
        owners = [owner for owner in self.keepalive
                  if isinstance(owner, DiagnosticPlanOwner)
                  and owner.session is self.session
                  and owner.primary_snapshot.owner is self.primary_basis
                  and owner.auxiliary_snapshot.owner is self.auxiliary_basis]
        if len(owners) != 1:
            raise ValueError("A single exact owned cuEST plan parent is required")
        owner = owners[0]
        if owner.handle != self.handle or owner.plan != self.plan or owner.pid != self.pid:
            raise ValueError("DFMO provider handles differ from its owned parent")
        return owner

    @contextmanager
    def sibling_provider(self, auxiliary_basis):
        """Own another auxiliary plan on this SAME stream/session, then unwind.

        Prepare this provider first. The sibling's owner and parameters are
        registered later and closed first; device U/L can be shared unchanged.
        This creates a real needed DF plan, never a version-probing context.
        """
        owner = self.owned_plan()
        if (not self._device_owner or self._device_ambiguous
                or self.session.scope_depth or not self.session.native_owners
                or self.session.native_owners[-1] is not self):
            raise RuntimeError("Prepare the original provider before sibling construction outside CUDA scopes")
        require_spherical_basis(auxiliary_basis, role="auxiliary")
        api = admit_factory_api(session=self.session, sdk_root=self.sdk_root,
                                cuest_library=self.native_path)
        with DiagnosticPlanOwner(api, self.primary_basis, auxiliary_basis,
                                 coefficient_candidate=owner.COEFFICIENT_CANDIDATE,
                                 host_workspace_limit=owner.host_limit,
                                 jit_compile_threads=owner.jit_compile_threads) as sibling_owner:
            with CuESTDFMOProvider(session=self.session,
                                   sdk_root=self.sdk_root, cuest_library=self.native_path,
                                   handle=sibling_owner.handle, plan=sibling_owner.plan, handle_pid=self.pid,
                                   primary_basis=self.primary_basis, auxiliary_basis=auxiliary_basis,
                                   keepalive=(sibling_owner,), plan_policy=dict(POLICY),
                                   output_order=self.order, variable_bytes=self.variable_bytes) as sibling:
                sibling.prepare_device_compute()
                yield sibling

    def check_native(self):
        self.session.check()
        self.version = native_version(self.native, self.handle)
        self.math_mode = native_math_mode(self.native, self.handle)

    def _configure_dfmo_parameters(self, parameters):
        if self.version < (0, 3, 0):
            return
        for fn_name in ("cuestParametersConfigure", "cuestParametersQuery"):
            fn = getattr(self.native, fn_name)
            fn.argtypes = [ct.c_int, ct.c_void_p, ct.c_int, ct.c_void_p, ct.c_size_t]
            fn.restype = ct.c_int
        # Explicit cuEST >= 0.3.0 DFMO full-operator weighting (attr 0 = FULL = 0).
        val, obs = ct.c_int(0), ct.c_int(-1)
        self.status("DFMO parameters configure", self.native.cuestParametersConfigure(
            49, parameters, 0, ct.byref(val), ct.sizeof(val)))
        self.status("DFMO parameters query", self.native.cuestParametersQuery(
            49, parameters, 0, ct.byref(obs), ct.sizeof(obs)))
        if obs.value != 0:
            raise RuntimeError(f"cuEST >= 0.3.0 DFMO operator weighting readback differs: {obs.value}")

    def validate_basis(self, primary, auxiliary):
        if self.closed or self.failed:
            raise RuntimeError("Closed/invalidated DFMO provider; no retry")
        if self.primary_basis is not primary or self.auxiliary_basis is not auxiliary:
            raise ValueError("Factory must retain the exact Psi4 AO/RI basis objects")
        require_spherical_basis(primary, role="primary")
        require_spherical_basis(auxiliary, role="auxiliary")
        self.check_native()

    def status(self, label, code):
        if code != 0:
            self.failed = True
            raise RuntimeError(f"cuEST {label} failed: {code}")

    def compute(self, pairs):
        if self.closed or self.failed:
            raise RuntimeError("Closed/invalidated DFMO provider; no retry")
        self.session.check()
        try:
            # Borrowed handles can be reconfigured by their owner between calls.
            # Rejection permanently disables computation, never restores the mode.
            self.math_mode = native_math_mode(self.native, self.handle)
        except BaseException:
            self.failed = True
            raise
        if not pairs or len(pairs) > 10:
            raise ValueError("DFMO needs1..10 independent coefficient pairs")
        names, nl, nr, left, right = [], [], [], [], []
        for name, (cl, cr) in pairs.items():
            for matrix in (cl, cr):
                if (matrix.ndim != 2 or matrix.shape[0] != self.nao or matrix.shape[1] < 1
                        or matrix.dtype != np.float64 or not np.isfinite(matrix).all()):
                    raise ValueError("Invalid native FP64 AO coefficient slab")
            names.append(name)
            nl.append(cl.shape[1])
            nr.append(cr.shape[1])
            left.append(cl.T)
            right.append(cr.T)
        count = self.naux * sum(l * r for l, r in zip(nl, nr))
        started = time.perf_counter()
        output = self.session.empty((count,))
        with self.session.scope():
            cl = self.session.upload(np.concatenate(left, axis=0))
            cr = self.session.upload(np.concatenate(right, axis=0))
            self.session.synchronize_device()
            parameters = ct.c_void_p()
            # Exact cuest_parameter_types.h: DFMO parameters kind 49 (0.2.50 & 0.3.0.1).
            self.status("parameters create", self.native.cuestParametersCreate(49, ct.byref(parameters)))
            primary = None
            try:
                self._configure_dfmo_parameters(parameters)
                variable = _Descriptor(0, self.variable_bytes)
                temporary = _Descriptor()
                nl_values, nr_values = (ct.c_uint64 * len(nl))(*nl), (ct.c_uint64 * len(nr))(*nr)
                args = (ct.c_void_p(self.handle), ct.c_void_p(self.plan), parameters,
                        ct.byref(variable), None, len(names), nl_values, nr_values,
                        ct.c_void_p(cl.pointer), ct.c_void_p(cr.pointer), ct.c_void_p(output.pointer))
                query = (*args[:4], ct.byref(temporary), *args[5:])
                self.status("workspace query", self.native.cuestDFMOIntegralsComputeWorkspaceQuery(*query))
                if temporary.host_bytes > self.host_workspace_limit:
                    raise MemoryError(
                        f"DFMO host workspace ({temporary.host_bytes} B) exceeds limit ({self.host_workspace_limit} B)"
                    )
                host = np.empty(temporary.host_bytes, dtype=np.uint8)
                device = (self.session.empty((temporary.device_bytes,), dtype=np.uint8)
                          if temporary.device_bytes else None)
                workspace = _Workspace(host.ctypes.data if host.size else 0, host.size,
                                       device.pointer if device is not None else 0, temporary.device_bytes)
                compute = (*args[:4], ct.byref(workspace), *args[5:])
                self.status("compute", self.native.cuestDFMOIntegralsCompute(*compute))
            except BaseException as error:
                primary = error
                self.failed = True
                raise
            finally:
                try:
                    cleanup(primary, [self.session.synchronize_device,
                                      lambda: self.status("parameters destroy",
                                                          self.native.cuestParametersDestroy(49, parameters))])
                except BaseException:
                    self.failed = True
                    raise
        factors, offset = {}, 0
        for name, l, r in zip(names, nl, nr):
            size = self.naux * l * r
            factors[name] = output.view((self.naux, l, r), offset=8 * offset, order=self.order)
            offset += size
        self.calls += 1
        self.input_bytes += 8 * self.nao * (sum(nl) + sum(nr))
        self.output_bytes += 8 * count
        self.elapsed += time.perf_counter() - started
        return factors

    def prepare_device_compute(self):
        """Own persistent DFMO parameters BEFORE entering temporary CUDA scopes.

        The provider must be closed before its borrowed plan. The session lease
        enforces this when the plan owner was registered before this provider.
        Failure retains ownership; ambiguous native creation is quarantined.
        """
        if self.closed or self.failed or self._device_owner or self.pid != os.getpid():
            raise RuntimeError("Closed/invalidated or already prepared DFMO provider")
        if getattr(self.session, "scope_depth", 0):
            raise ValueError("Prepare device DFMO outside temporary CUDA scopes")
        self.check_native()
        self._device_parameters = ct.c_void_p()
        self.session.retain_native_owner(self)
        self._device_owner = True
        observed = False
        try:
            status = self.native.cuestParametersCreate(49, ct.byref(self._device_parameters))
            observed = True
            if status:
                self._device_ambiguous = bool(self._device_parameters.value)
                self.status("device parameters create", status)
            if not self._device_parameters.value:
                self._device_ambiguous = True
                raise RuntimeError("Successful DFMO parameter creation returned null")
            self._configure_dfmo_parameters(self._device_parameters)
            self.session.synchronize_device()
        except BaseException:
            if not observed:
                self._device_ambiguous = True
            self.failed = True
            raise

    def compute_device(self, pairs, *, variable_bytes=None):
        """DFMO from this session's device AO coefficients, with no host staging.

        Only metadata/descriptors and native host workspace live on the host.
        Pending call inputs are retained until successful synchronization, or
        native parameter teardown after a failed call. No execution retry.
        """
        with self.device_timings.measure("call_total"):
            return self._compute_device(pairs, variable_bytes=variable_bytes)

    def query_device_workspace(self, nl, nr, *, variable_bytes=None):
        """Query DFMO temporary workspace and adapt variable_bytes to fit available VRAM.

        Returns ``(effective_variable_bytes, temporary_descriptor)``.
        In integral-direct mode cuEST requires a minimum variable buffer size
        (returning nonzero status below it) and adds AO batch scratch on top of
        ``variable_bytes``. This helper finds a valid ``variable_bytes`` that fits
        the session's remaining memory budget when one exists.
        """
        if (self.closed or self.failed or self.pid != os.getpid() or not self._device_owner
                or self._device_parameters is None or self._device_ambiguous):
            raise RuntimeError("Device DFMO requires a prepared live owned parameter object")
        var_bytes = self.variable_bytes if variable_bytes is None else variable_bytes
        if isinstance(var_bytes, bool) or not isinstance(var_bytes, int) or var_bytes < 0:
            raise ValueError("DFMO variable_bytes override must be a nonnegative integer")
        nl_values = (ct.c_uint64 * len(nl))(*nl)
        nr_values = (ct.c_uint64 * len(nr))(*nr)

        def _probe(vb):
            v = _Descriptor(0, vb)
            t = _Descriptor()
            st = self.native.cuestDFMOIntegralsComputeWorkspaceQuery(
                ct.c_void_p(self.handle), ct.c_void_p(self.plan), self._device_parameters,
                ct.byref(v), ct.byref(t), len(nl), nl_values, nr_values, None, None, None)
            return int(st), t

        avail = None
        if hasattr(self.session, "runtime") and hasattr(self.session.runtime, "cudaMemGetInfo"):
            raw_free, _ = self.session.rt(self.session.runtime.cudaMemGetInfo())
            avail = int(raw_free)
        if self.session.limit is not None:
            declared = max(0, int(self.session.limit) - int(self.session.live_bytes) - int(self.session.native_bytes))
            avail = declared if avail is None else min(avail, declared)

        st, temp = _probe(var_bytes)
        if st != 0:
            # Integral-direct plans reject too-small variable buffers; step up until valid.
            cap = max(var_bytes, 512 * 1024**2 if avail is None else max(64 * 1024**2, avail // 2))
            cand = max(4 * 1024**2, var_bytes * 2)
            while cand <= cap:
                st2, temp2 = _probe(cand)
                if st2 == 0:
                    var_bytes, st, temp = cand, st2, temp2
                    break
                cand *= 2
            if st != 0:
                self.status("device workspace query", st)

        if avail is not None and avail > 0 and int(temp.device_bytes) > avail:
            # Step variable_bytes down while keeping status == 0 so temporary fits avail.
            lo = 1 * 1024**2
            cand = var_bytes // 2
            while cand >= lo and int(temp.device_bytes) > avail:
                st2, temp2 = _probe(cand)
                if st2 != 0:
                    break
                var_bytes, temp = cand, temp2
                cand //= 2
        return var_bytes, temp

    def _compute_device(self, pairs, *, variable_bytes=None):
        if (self.closed or self.failed or self.pid != os.getpid() or not self._device_owner
                or self._device_parameters is None or self._device_ambiguous):
            raise RuntimeError("Device DFMO requires a prepared live owned parameter object")
        if variable_bytes is None:
            var_bytes = self.variable_bytes
        else:
            if isinstance(variable_bytes, bool) or not isinstance(variable_bytes, int) or variable_bytes < 0:
                raise ValueError("DFMO variable_bytes override must be a nonnegative integer")
            var_bytes = variable_bytes
        self.session.check()
        if not pairs or len(pairs) > 10 or self.order != "C":
            raise ValueError("Device DFMO requires1..10 C-order output pairs")
        m = DeviceMath(self.session)
        names, nl, nr, left, right = [], [], [], [], []
        for name, (cl, cr) in pairs.items():
            for value in (cl, cr):
                m.require(value)
                if len(value.shape) != 2 or value.shape[0] != self.nao:
                    raise ValueError("Invalid device FP64 AO coefficient shape")
            names.append(name)
            nl.append(cl.shape[1])
            nr.append(cr.shape[1])
            left.append(cl)
            right.append(cr)
        started = time.perf_counter()
        pending = {"inputs": (tuple(left), tuple(right)), "host": None}
        # Register BEFORE any operation that can fail after native code borrows.
        self._device_pending.append(pending)
        try:
            with self.device_timings.measure("check_native"):
                self.check_native()
            count = self.naux * sum(l * r for l, r in zip(nl, nr))
            with self.device_timings.measure("output_allocation"):
                output = self.session.empty((count,))
            pending["output"] = output
            with self.device_timings.measure("scope_including_cleanup"), self.session.scope():
                with self.device_timings.measure("coefficient_packing_enqueue"):
                    cl, cr = m.pack_coefficients(left), m.pack_coefficients(right)
                pending["packed"] = (cl, cr)
                nl_values = (ct.c_uint64 * len(nl))(*nl)
                nr_values = (ct.c_uint64 * len(nr))(*nr)
                with self.device_timings.measure("pre_query_synchronize"):
                    self.session.synchronize_device()
                with self.device_timings.measure("workspace_query"):
                    eff_var, temporary = self.query_device_workspace(nl, nr, variable_bytes=var_bytes)
                variable = _Descriptor(0, eff_var)
                pending["descriptors"] = (nl_values, nr_values, variable, temporary)
                args = (ct.c_void_p(self.handle), ct.c_void_p(self.plan), self._device_parameters,
                        ct.byref(variable), None, len(names), nl_values, nr_values,
                        ct.c_void_p(cl.pointer), ct.c_void_p(cr.pointer), ct.c_void_p(output.pointer))
                if temporary.host_bytes > self.host_workspace_limit:
                    raise MemoryError(
                        f"DFMO host workspace ({temporary.host_bytes} B) exceeds limit ({self.host_workspace_limit} B)"
                    )
                with self.device_timings.measure("workspace_allocation"):
                    host = np.empty(temporary.host_bytes, dtype=np.uint8)
                    pending["host"] = host
                    device = (self.session.empty((temporary.device_bytes,), dtype=np.uint8)
                              if temporary.device_bytes else None)
                workspace = _Workspace(host.ctypes.data if host.size else 0, host.size,
                                       device.pointer if device is not None else 0, temporary.device_bytes)
                pending["workspace"] = (device, workspace)
                with self.device_timings.measure("native_compute_enqueue"):
                    self.status("device compute", self.native.cuestDFMOIntegralsCompute(
                        *args[:4], ct.byref(workspace), *args[5:]))
                with self.device_timings.measure("completion_synchronize"):
                    self.session.synchronize_device()
            # Native work and scope cleanup both completed before host release.
            self._device_pending.remove(pending)
        except BaseException:
            self.failed = True
            raise
        factors, offset = {}, 0
        for name, l, r in zip(names, nl, nr):
            size = self.naux * l * r
            factors[name] = output.view((self.naux, l, r), offset=8 * offset)
            offset += size
        self.calls += 1
        self.device_input_bytes += 8 * self.nao * (sum(nl) + sum(nr))
        self.output_bytes += output.nbytes
        self.elapsed += time.perf_counter() - started
        return factors

    def report(self):
        self.check_native()
        ver = ".".join(str(v) for v in self.version)
        plan_direct = None
        for parent in self.keepalive:
            if isinstance(parent, DiagnosticPlanOwner) and hasattr(parent, "plan_parameters"):
                plan_direct = bool(parent.plan_parameters.get("three_index_integral_direct", 0))
                break
        return {"producer": f"cuEST {ver} C-ABI; Python-owned CUDA buffers", "calls": self.calls,
                "native_path": self.native_path,
                "three_index_integral_direct": plan_direct,
                "coefficient_h2d_bytes": self.input_bytes, "device_factor_bytes": self.output_bytes,
                "device_coefficient_bytes": self.device_input_bytes,
                "producer_seconds": self.elapsed,
                "device_host_phase_timings": self.device_timings.report(),
                "native_version": self.version, "declared_plan_policy": POLICY,
                "native_math_mode": self.math_mode}

    def __enter__(self):
        if self.closed or self.failed:
            raise RuntimeError("Closed/invalidated DFMO provider")
        self.check_native()
        return self

    def close(self):
        if self._device_owner and not self.cleanup_complete:
            self.closed = True
            try:
                if not self.session.native_owners or self.session.native_owners[-1] is not self:
                    raise RuntimeError("Later native leases must finish before DFMO parameter teardown")
                if self.pid != os.getpid():
                    raise RuntimeError("Native DFMO cleanup belongs to another process")
                current = self.session.rt(self.session.runtime.cudaGetDevice())
                if current != self.session.device:
                    raise RuntimeError("Native DFMO cleanup requires the original CUDA device")
                self.session.synchronize_device()
                if self._device_ambiguous:
                    raise RuntimeError("Ambiguous native DFMO parameter outcome; ownership quarantined")
                if self._device_parameters.value:
                    # A failed/exceptional destructor must not be retried blindly.
                    self._device_ambiguous = True
                    self.status("device parameters destroy", self.native.cuestParametersDestroy(
                        49, self._device_parameters))
                    self._device_parameters.value = None
                    self._device_ambiguous = False
                self.session.synchronize_device()
                self._device_pending.clear()
                self.cleanup_complete = True
                self.session.release_native_owner(self)
            except BaseException:
                self.failed = True
                raise
            return
        if not self.closed:
            try:
                self.session.synchronize_device()
            finally:
                self.closed = True

    def __exit__(self, kind, error, tb):
        cleanup(error, [self.close])
        return False


@contextmanager
def default_cuda_provider_factory(primary, auxiliary, *, memory_limit_bytes=None,
                                  host_workspace_limit=4 * 1024**3, variable_bytes=None,
                                  integral_direct=None):
    """Built-in owned cuEST DFMO provider factory auto-sized to available GPU VRAM."""
    from .sapt_cuda_runtime import CUDASession
    native_reserve = 0 if memory_limit_bytes is None else min(128 * 1024**2, max(1, memory_limit_bytes // 16))
    if variable_bytes is None:
        if memory_limit_bytes is None:
            variable_bytes = 256 * 1024**2
        else:
            variable_bytes = min(256 * 1024**2, max(1 * 1024**2, memory_limit_bytes // 8))
    with CUDASession(memory_limit_bytes=memory_limit_bytes, native_persistent_bytes=native_reserve) as session:
        api = admit_factory_api(session=session)
        with DiagnosticPlanOwner(api, primary, auxiliary,
                                 coefficient_candidate=DiagnosticPlanOwner.COEFFICIENT_CANDIDATE,
                                 host_workspace_limit=host_workspace_limit,
                                 integral_direct=integral_direct) as owner:
            with CuESTDFMOProvider(
                session=session, sdk_root=api.sdk_root, cuest_library=api.native_path,
                handle=owner.handle, plan=owner.plan, handle_pid=owner.pid,
                primary_basis=primary, auxiliary_basis=auxiliary,
                keepalive=(owner,), plan_policy=dict(POLICY),
                output_order="C", variable_bytes=variable_bytes,
            ) as provider:
                yield provider


# ---------------------------------------------------------------------------
# Spherical primary/MINAO union overlap blocks
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class UnionBasisSnapshot:
    primary: object
    minimal: object
    shells: tuple
    primary_indices: tuple
    minimal_indices: tuple
    role: str = "overlap-union"

    @property
    def ncenter(self):
        return self.primary.ncenter

    @property
    def nbf(self):
        return self.primary.nbf + self.minimal.nbf

    @property
    def ncartesian(self):
        return self.primary.ncartesian + self.minimal.ncartesian

    @property
    def coordinates(self):
        return self.primary.coordinates

    @property
    def shells_per_center(self):
        return tuple(sum(s.center == c for s in self.shells) for c in range(self.ncenter))

    @property
    def fingerprint(self):
        payload = ("per-center-primary-then-minimal-v1", self.primary.fingerprint, self.minimal.fingerprint,
                   self.primary_indices, self.minimal_indices)
        return hashlib.sha256(json.dumps(payload, separators=(",", ":")).encode()).hexdigest()

    def assert_unchanged(self):
        self.primary.assert_unchanged()
        self.minimal.assert_unchanged()


def union_snapshot(primary, minimal):
    if primary.ncenter != minimal.ncenter or primary.coordinates != minimal.coordinates:
        raise ValueError("Union overlaps require identical center/geometry ordering")
    maps = [[None] * primary.nbf, [None] * minimal.nbf]
    shells = []
    offset = cartesian = 0
    for center in range(primary.ncenter):
        for parent, index_map in zip((primary, minimal), maps):
            for shell in parent.shells:
                if shell.center != center:
                    continue
                shells.append(replace(shell, index=len(shells), function_offset=offset, cartesian_offset=cartesian))
                for k in range(shell.nfunction):
                    index_map[shell.function_offset + k] = offset + k
                offset += shell.nfunction
                cartesian += shell.ncartesian
    if any(i is None for indices in maps for i in indices):
        raise ValueError("Incomplete overlap union map")
    return UnionBasisSnapshot(primary, minimal, tuple(shells), *(tuple(indices) for indices in maps))


@dataclass(frozen=True)
class OverlapBlocksDevice:
    s11: object
    s12: object
    s22: object


def gather_overlap_blocks(session, full, primary_indices, minimal_indices, *, outputs=None):
    """Index maps are structural metadata; all matrix extraction stays on GPU."""
    m = DeviceMath(session)
    m.require(full)
    if len(full.shape) != 2 or full.shape[0] != full.shape[1]:
        raise ValueError("Square full native union overlap required")
    maps = tuple(np.asarray(value) for value in (primary_indices, minimal_indices))
    for value in maps:
        if (value.dtype != np.int64 or value.ndim != 1 or not value.size
                or np.any(value < 0) or np.any(value >= full.shape[0])
                or np.unique(value).size != value.size):
            raise ValueError("Unique in-range native int64 overlap metadata indices required")
    P, M = (len(value) for value in maps)
    if outputs is None:
        outputs = OverlapBlocksDevice(session.empty((P, P)), session.empty((P, M)), session.empty((M, M)))
    values = (outputs.s11, outputs.s12, outputs.s22)
    for value, shape in zip(values, ((P, P), (P, M), (M, M))):
        m.require(value)
        if value.shape != shape or value.allocation is full.allocation:
            raise ValueError("Wrong or aliased overlap output layout")
    if len({id(value.allocation) for value in values}) != 3:
        raise ValueError("Overlap outputs require distinct allocations")
    with session.scope():
        p, q = (session.upload_indices(value) for value in maps)
        for rows, columns, output in ((p, p, outputs.s11), (p, q, outputs.s12), (q, q, outputs.s22)):
            session.launch("gather_indexed_matrix", min(65535, (output.size + 255) // 256), 256,
                           [*output.shape, full.shape[1], rows, columns, full, output])
    return outputs


class CuESTOverlapBlocks:
    """Persistent native resources belong to the explicit parent's owner graph."""

    def __init__(self, owner, minimal_basis, *, retained_centers=None, max_union_nbf=None):
        if not isinstance(owner, DiagnosticPlanOwner):
            raise TypeError("An explicit admitted native plan owner is required")
        owner._check_construction()
        owner.assert_live()
        p, m = snapshot_pair(owner.primary_snapshot.owner, minimal_basis)
        if p.fingerprint != owner.primary_snapshot.fingerprint:
            raise ValueError("Primary overlap basis changed")
        self.snapshot = union_snapshot(p, m)
        if max_union_nbf is None:
            max_union_nbf = 2**31 - 1
        if (type(max_union_nbf) is not int or not 1 <= max_union_nbf <= 2**31 - 1
                or self.snapshot.nbf > max_union_nbf
                or max(s.am for s in self.snapshot.shells) > 3):
            raise NotImplementedError("Spherical SPDF overlap union within the native ABI required")
        centers = tuple(range(p.ncenter)) if retained_centers is None else tuple(retained_centers)
        if (not centers or any(type(c) is not int or not 0 <= c < p.ncenter for c in centers)
                or centers != tuple(sorted(set(centers)))):
            raise ValueError("Ordered unique retained MINAO center metadata required")
        minimal_centers = tuple(s.center for s in m.shells for _ in range(s.nfunction))
        self.retained_centers = centers
        self.minimal_atom_centers = tuple(c for c in minimal_centers if c in centers)
        self.local_atom_indices = tuple(centers.index(c) for c in self.minimal_atom_centers)
        self.primary_indices = self.snapshot.primary_indices
        self.minimal_indices = tuple(i for i, c in zip(self.snapshot.minimal_indices, minimal_centers) if c in centers)
        self.owner, self.session = owner, owner.session
        P, M, U = len(self.primary_indices), len(self.minimal_indices), self.snapshot.nbf
        self.work_plan = {"union_dimension": U, "primary_dimension": P, "minimal_dimension": M,
                          "matrix_and_index_bytes": 8 * (U * U + P * P + P * M + M * M + P + M)}
        # Native queried workspaces are checked separately by owner._workspace;
        # matrix admission happens before creating the additional native plan.
        self.session.check_memory(self.work_plan["matrix_and_index_bytes"])
        self.calls = 0
        self.pending = []
        self._bind()
        native, raw = owner.api.native, owner._raw
        context = raw(owner._context)
        shell_params, basis_params = owner._parameters(1), owner._parameters(2)
        basis = owner._basis(self.snapshot, shell_params, basis_params)
        pair_params = owner._parameters(3)
        xyz = np.asarray(self.snapshot.coordinates, dtype=np.float64).reshape(-1)
        args = (context, raw(basis), self.snapshot.ncenter, xyz.ctypes.data_as(PD), 0., raw(pair_params))
        pairs = owner._workspace_object(
            "overlap union pair list",
            lambda p, t: native.cuestAOPairListCreateWorkspaceQuery(*args, p, t, None),
            lambda p, t, out: native.cuestAOPairListCreate(*args, p, t, out),
            native.cuestAOPairListDestroy, (xyz, basis, pair_params, self.snapshot))
        params = owner._parameters(4)
        args = (context, raw(basis), raw(pairs), raw(params))
        self.plan = owner._workspace_object(
            "overlap union OE plan",
            lambda p, t: native.cuestOEIntPlanCreateWorkspaceQuery(*args, p, t, None),
            lambda p, t, out: native.cuestOEIntPlanCreate(*args, p, t, out),
            native.cuestOEIntPlanDestroy, (basis, pairs, params))
        self.parameters = owner._parameters(9)
        descriptor = _Descriptor()
        owner.api.status("overlap union workspace", native.cuestOverlapComputeWorkspaceQuery(
            context, raw(self.plan), raw(self.parameters), ct.byref(descriptor), None))
        self.workspace = owner._workspace("overlap union compute", descriptor, True)
        owner.resources.append(_Resource("overlap union pending output",
                                         destroy=self.pending.clear, keepalive=(self,)))

    def _bind(self):
        owner = self.owner
        owner.assert_live()
        self.snapshot.assert_unchanged()
        V, W, D = ct.c_void_p, ct.POINTER(_Workspace), ct.POINTER(_Descriptor)
        specs = {"cuestOEIntPlanCreate": [V] * 4 + [W, W, ct.POINTER(V)],
                 "cuestOEIntPlanCreateWorkspaceQuery": [V] * 4 + [D, D, ct.POINTER(V)],
                 "cuestOEIntPlanDestroy": [V], "cuestOverlapCompute": [V] * 3 + [W, PD],
                 "cuestOverlapComputeWorkspaceQuery": [V] * 3 + [D, PD]}
        for name, args in specs.items():
            fn = getattr(owner.api.native, name)
            fn.argtypes, fn.restype = args, ct.c_int

    def compute(self):
        owner, session = self.owner, self.session
        P, M = len(self.primary_indices), len(self.minimal_indices)
        session.check_memory(self.work_plan["matrix_and_index_bytes"])
        outputs = OverlapBlocksDevice(session.empty((P, P)), session.empty((P, M)), session.empty((M, M)))
        try:
            self._bind()
            native_math_mode(owner.api.native, owner.handle)
            with session.scope():
                full = session.empty((self.snapshot.nbf, self.snapshot.nbf))
                pointer = ct.cast(full.pointer, PD)
                self.pending.append((full, pointer))
                owner.api.status("native union overlap", owner.api.native.cuestOverlapCompute(
                    owner._raw(owner._context), owner._raw(self.plan), owner._raw(self.parameters),
                    ct.byref(self.workspace), pointer))
                session.synchronize_device()
                self.snapshot.assert_unchanged()
                owner.assert_live()
                self.pending.clear()
                gather_overlap_blocks(session, full, np.asarray(self.primary_indices, dtype=np.int64),
                                      np.asarray(self.minimal_indices, dtype=np.int64), outputs=outputs)
            self.calls += 1
            return outputs
        except BaseException:
            owner._invalidate()
            raise


# ---------------------------------------------------------------------------
# Owned FP64 point-charge potentials
# ---------------------------------------------------------------------------

class CuESTPointPotential:
    def __init__(self, owner, *, num_charges=1):
        if not isinstance(owner, DiagnosticPlanOwner):
            raise TypeError("An explicit owned diagnostic cuEST plan is required")
        if type(num_charges) is not int or not 1 <= num_charges < 2**64:
            raise ValueError("A positive uint64 point-charge count is required")
        owner._check_construction()
        owner.assert_live()
        self.owner, self.session = owner, owner.session
        self.num_charges = num_charges
        self.primary_basis = owner.primary_snapshot.owner
        self.nao = owner.primary_snapshot.nbf
        self.calls = 0
        self.failed = False
        self.pending = []
        self._bind()
        native, raw = owner.api.native, owner._raw
        plan_parameters = owner._parameters(4)
        args = (raw(owner._context), raw(owner._primary), raw(owner._pairs), raw(plan_parameters))
        self.plan = owner._workspace_object(
            "point potential OE plan",
            lambda p, t: native.cuestOEIntPlanCreateWorkspaceQuery(*args, p, t, None),
            lambda p, t, out: native.cuestOEIntPlanCreate(*args, p, t, out),
            native.cuestOEIntPlanDestroy, (owner._primary, owner._pairs, plan_parameters))
        self.parameters = owner._parameters(13)
        self.parameter_readback = owner.api._roundtrips(13, raw(self.parameters).value, (
            (0, "ffloat_usage", ct.c_int, 2), (1, "jit_usage", ct.c_int, 0)))
        descriptor = _Descriptor()
        owner.api.status(
            "point potential workspace query",
            native.cuestPotentialComputeWorkspaceQuery(
                raw(owner._context), raw(self.plan), raw(self.parameters),
                ct.byref(descriptor), num_charges, None, None, None))
        self.workspace = owner._workspace("point potential temporary", descriptor, True)
        # Pending host/device arguments survive a failed call until synchronized
        # parent cleanup. This resource must follow its native dependencies.
        owner.resources.append(_Resource("point potential pending inputs",
                                         destroy=self.pending.clear, keepalive=(self,)))

    def _bind(self):
        owner = self.owner
        owner.assert_live()
        native = owner.api.native
        V, W, D = ct.c_void_p, ct.POINTER(_Workspace), ct.POINTER(_Descriptor)
        specs = {
            "cuestOEIntPlanCreate": [V] * 4 + [W, W, ct.POINTER(V)],
            "cuestOEIntPlanCreateWorkspaceQuery": [V] * 4 + [D, D, ct.POINTER(V)],
            "cuestOEIntPlanDestroy": [V],
            "cuestPotentialCompute": [V] * 3 + [W, ct.c_uint64] + [PD] * 3,
            "cuestPotentialComputeWorkspaceQuery": [V] * 3 + [D, ct.c_uint64] + [PD] * 3}
        self.symbols = tuple(specs)
        for name, types in specs.items():
            fn = getattr(native, name)
            fn.argtypes, fn.restype = types, ct.c_int

    def _precision(self):
        owner = self.owner
        raw = owner._raw
        native_math_mode(owner.api.native, owner.handle)
        # Read only: never silently restore precision after borrowed-state drift.
        for attribute, expected in ((0, 2), (1, 0)):
            observed = ct.c_int()
            owner.api.status(
                "point potential precision query",
                owner.api.native.cuestParametersQuery(
                    13, raw(self.parameters), attribute, ct.byref(observed), ct.sizeof(observed)))
            if observed.value != expected:
                raise RuntimeError("Native point potential FP64/JIT parameter drift")

    def compute_device(self, xyz, q):
        if self.failed:
            raise RuntimeError("Invalidated point potential; no computation retry")
        m = DeviceMath(self.session)
        m.require(xyz)
        m.require(q)
        if xyz.shape != (self.num_charges, 3) or q.shape != (self.num_charges,):
            raise ValueError("Fixed-count device point coordinates/charges required")
        try:
            self._bind()
            self._precision()
            owner = self.owner
            raw = owner._raw
            output = self.session.empty((self.nao, self.nao))
            pointers = tuple(ct.cast(v.pointer, PD) for v in (xyz, q, output))
            self.pending.append((xyz, q, output, pointers))
            owner.api.status(
                "point potential compute",
                owner.api.native.cuestPotentialCompute(
                    raw(owner._context), raw(self.plan), raw(self.parameters),
                    ct.byref(self.workspace), self.num_charges, *pointers))
            self.session.synchronize_device()
            owner.assert_live()
            self.pending.clear()
            self.calls += 1
            return output
        except BaseException:
            self.failed = True
            self.owner._invalidate()
            raise
