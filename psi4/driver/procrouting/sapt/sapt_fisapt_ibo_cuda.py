"""GPU FISAPT IBO localization: cuSOLVER inverse square roots, IAO construction, and Jacobi IBO.

Combines:
- Owned FP64 cuSOLVER symmetric inverse square roots (CuSolverSymmetricPower,
  reconstruct_inverse_sqrt)
- Resident IAO construction algebra (prepare_iao_metrics, build_iao_device)
- Ordered resident IBO Jacobi/reordering/weights (jacobi_localize_device,
  localize_iao_device)
- Device active-occupied rotation validation (validate_rotations)

No eigensolver/CPU arithmetic fallback. The explicit cuEST plan owner retains
the solver handle. Only scalar convergence/validation values are downloaded.
"""
import ctypes as ct
from dataclasses import dataclass
import math
from pathlib import Path

import numpy as np

from .sapt_cuest_plan import DiagnosticPlanOwner
from .sapt_cuda_runtime import default_cuda_search_dirs, load_library
from .sapt_dispersion_cuda import DeviceMath


# ---------------------------------------------------------------------------
# Rotation validation
# ---------------------------------------------------------------------------

def _rotations(session, ua, ub):
    m = DeviceMath(session)
    for value in (ua, ub):
        m.require(value)
        if len(value.shape) != 2 or value.shape[0] != value.shape[1]:
            raise ValueError("Square active-occupied rotations required")
    return ua.shape[0], ub.shape[0]


def validate_rotations(session, ua, ub):
    """Validate on device; download two scalar errors only, no matrix staging."""
    _rotations(session, ua, ub)
    for value in (ua, ub):
        with session.scope():
            gram = session.gemm_at_b(value, value)
            error = session.empty((1,))
            session.launch("rotation_error", 1, 128, [value.shape[0], gram, error])
            worst = float(session.download(error)[0])
        if not np.isfinite(worst) or worst > 1e-10:
            raise ValueError("Occupied localization rotation is not finite/orthogonal")


# ---------------------------------------------------------------------------
# Owned FP64 cuSOLVER symmetric inverse square roots
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SymmetricPowerDevice:
    matrix: object
    eigenvalues: object
    rank: object


def reconstruct_inverse_sqrt(session, transpose_vectors, eigenvalues, *, condition=1e-7):
    """From native eigenvectors-as-C-V.T; strict relative spectral cutoff."""
    m = DeviceMath(session)
    m.require(transpose_vectors)
    m.require(eigenvalues)
    if (len(eigenvalues.shape) != 1 or transpose_vectors.shape != (eigenvalues.size, eigenvalues.size)
            or type(condition) not in (float, int) or not np.isfinite(condition) or not 0 <= condition <= 1):
        raise ValueError("Square FP64 eigensystem and finite relative condition0..1 required")
    N = eigenvalues.size
    output = session.empty((N, N))
    rank = session.empty((1,))
    with session.scope():
        policy = session.upload(np.array([condition], dtype=np.float64))
        weights = session.empty((N,))
        stats = session.empty((2,))
        session.launch("inverse_sqrt_weights", 1, 128, [N, eigenvalues, policy, weights, stats])
        if float(session.download(stats)[1]) != 0.:
            raise ValueError("Native symmetric eigensystem contains nonfinite/oversized eigenvalues")
        session.copy_d2d(stats.view((1,)), rank)
        weighted = session.scale_rows(transpose_vectors, weights)
        session.gemm_at_b(transpose_vectors, weighted, out=output)
    return output, rank


class CuSolverSymmetricPower:
    """Native handle lives in the parent's reverse-order owned resource graph."""

    def __init__(self, owner, *, cusolver_library=None, workspace_limit_bytes=None, max_dimension=None):
        if not isinstance(owner, DiagnosticPlanOwner):
            raise TypeError("An explicit admitted native plan owner is required")
        owner._check_construction()
        owner.assert_live()
        if max_dimension is None:
            max_dimension = 2**31 - 1
        if workspace_limit_bytes is None:
            from .sapt_dispersion_cuda import _available_device_bytes
            avail = _available_device_bytes(owner.session)
            workspace_limit_bytes = max(512 * 1024**2, avail // 3) if avail > 0 else 512 * 1024**2
        if (type(workspace_limit_bytes) is not int or workspace_limit_bytes < 8
                or type(max_dimension) is not int or not 1 <= max_dimension <= 2**31 - 1):
            raise ValueError("Bounded positive cuSOLVER workspace/dimension required")
        self.owner, self.session = owner, owner.session
        self.workspace_limit_bytes, self.max_dimension = workspace_limit_bytes, max_dimension
        if cusolver_library is not None:
            self.native, self.path = load_library(cusolver_library)
        else:
            blas_dir = Path(self.session.blas_path).parent if Path(self.session.blas_path).is_file() else None
            self.native, self.path = load_library(
                ("libcusolver.so.12", "libcusolver.so.11", "libcusolver.so"),
                search_dirs=default_cuda_search_dirs(blas_dir))
        self._bind()
        self.handle = owner._new_native("FP64 symmetric cuSOLVER handle",
                                        self.native.cusolverDnCreate, self.native.cusolverDnDestroy,
                                        (self.native,))
        try:
            owner.api.status("cuSOLVER stream", self.native.cusolverDnSetStream(
                owner._raw(self.handle), ct.c_void_p(int(self.session.stream))))
        except BaseException:
            owner._invalidate()
            raise

    def _bind(self):
        self.owner.api.check()
        V, I, D = ct.c_void_p, ct.c_int, ct.POINTER(ct.c_double)
        specs = {"cusolverDnCreate": [ct.POINTER(V)], "cusolverDnDestroy": [V], "cusolverDnSetStream": [V, V],
                 "cusolverDnDsyevd_bufferSize": [V, I, I, I, D, I, D, ct.POINTER(I)],
                 "cusolverDnDsyevd": [V, I, I, I, D, I, D, D, I, ct.POINTER(I)]}
        for name, args in specs.items():
            fn = getattr(self.native, name)
            fn.argtypes, fn.restype = args, I

    def inverse_sqrt(self, value, *, condition=1e-7):
        owner, session = self.owner, self.session
        owner.assert_live()
        m = DeviceMath(session)
        m.require(value)
        if (len(value.shape) != 2 or value.shape[0] != value.shape[1]
                or value.shape[0] > self.max_dimension
                or type(condition) not in (float, int) or not np.isfinite(condition) or not 0 <= condition <= 1):
            raise ValueError("Bounded square symmetric input required")
        N = value.shape[0]
        start_live = session.live_bytes
        # Full simultaneous ledger, not just the largest matrix: outputs,
        # transpose/residual, eigenvectors, reconstruction and scalar controls.
        fixed_peak = 8 * (7 * N * N + 2 * N + 6) + 4
        session.check_memory(fixed_peak + 8)
        eigenvalues = session.empty((N,))
        result_matrix, result_rank = session.empty((N, N)), session.empty((1,))
        try:
            self._bind()
            with session.scope():
                residual = m.combine(value, m.window(value, transpose=True), 1, -1)
                error = session.empty((1,))
                session.launch("matrix_error", 1, 128, [residual.size, residual, error])
                mismatch = float(session.download(error)[0])
                session.launch("matrix_error", 1, 128, [value.size, value, error])
                scale = float(session.download(error)[0])
                if not np.isfinite(scale) or scale >= 1e300 or mismatch > 1e-11 * max(1., scale):
                    raise ValueError("Symmetric power input is nonfinite or asymmetric")
                vectors = m.combine(value, value, 1, 0)
                raw = ct.cast(vectors.pointer, ct.POINTER(ct.c_double))
                values = ct.cast(eigenvalues.pointer, ct.POINTER(ct.c_double))
                lwork = ct.c_int()
                # Compiler-witnessed EIG_MODE_VECTOR1 / FILL_MODE_LOWER0.
                owner.api.status("syevd buffer size", self.native.cusolverDnDsyevd_bufferSize(
                    owner._raw(self.handle), 1, 0, N, raw, N, values, ct.byref(lwork)))
                if not 1 <= lwork.value <= self.workspace_limit_bytes // 8:
                    raise MemoryError("cuSOLVER workspace exceeds explicit bound")
                session.check_memory(fixed_peak + 8 * lwork.value - (session.live_bytes - start_live))
                work = session.empty((lwork.value,))
                info = session.empty((1,), dtype=np.int32)
                session.rt(session.runtime.cudaMemsetAsync(info.pointer, 255, info.nbytes, session.stream))
                owner.api.status("FP64 syevd", self.native.cusolverDnDsyevd(
                    owner._raw(self.handle), 1, 0, N, raw, N, values,
                    ct.cast(work.pointer, ct.POINTER(ct.c_double)), lwork.value,
                    ct.cast(info.pointer, ct.POINTER(ct.c_int))))
                observed = int(session.download(info)[0])
                if observed != 0:
                    raise RuntimeError(f"Native symmetric eigensolver info={observed}")
                output, rank = reconstruct_inverse_sqrt(session, vectors, eigenvalues, condition=condition)
                # Outputs were allocated BEFORE the eigen-workspace scope.
                session.copy_d2d(output, result_matrix)
                session.copy_d2d(rank, result_rank)
            owner.assert_live()
            return SymmetricPowerDevice(result_matrix, eigenvalues, result_rank)
        except BaseException:
            owner._invalidate()
            raise


# ---------------------------------------------------------------------------
# Resident IAO construction algebra
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class IAOMetricsDevice:
    session: object
    overlaps: object
    power: object
    condition: float
    primary_inverse: object
    minimal_inverse: object


@dataclass(frozen=True)
class IAODevice:
    a: object
    occupied_iao: object
    coefficients: object
    metrics: object
    work_plan: object = None


def allocation_plan(N, M, O, workspace_bytes):
    """Conservative simultaneous allocation ledger for the unchanged IAO recipe.

    DeviceMath products retain intermediates until their scope ends. Include
    all such matrices and the larger of the two native power scratch regions.
    Already-live overlaps/inverse roots and opaque native reservations belong
    to the session, not this incremental estimate.
    """
    if (any(type(x) is not int or x < 1 for x in (N, M, O))
            or type(workspace_bytes) is not int or workspace_bytes < 0):
        raise ValueError("Positive IAO dimensions and nonnegative solver workspace required")
    retained = 8 * (8 * N * N + 7 * N * M + 6 * N * O + 3 * O * M + 2 * O * O + 2 * M * M + O + M + 2)
    D = max(O, M)
    solver_scratch = 8 * (6 * D * D + D + 5) + 4 + workspace_bytes
    return {"retained_intermediate_bytes": retained, "native_spectral_scratch_bytes": solver_scratch,
            "peak_increment_bytes": retained + solver_scratch}


def prepare_iao_metrics(overlaps, power, *, condition=1e-7):
    """Reusable overlap inverse roots; exact overlap object and policy retained."""
    session = power.session
    m = DeviceMath(session)
    for value in (overlaps.s11, overlaps.s12, overlaps.s22):
        m.require(value)
    if (len(overlaps.s11.shape) != 2 or overlaps.s11.shape[0] != overlaps.s11.shape[1]
            or len(overlaps.s22.shape) != 2 or overlaps.s22.shape[0] != overlaps.s22.shape[1]
            or overlaps.s12.shape != (overlaps.s11.shape[0], overlaps.s22.shape[0])
            or type(condition) not in (float, int) or not np.isfinite(condition) or not 0 <= condition <= 1):
        raise ValueError("Common-session symmetric primary/minimal and rectangular overlaps required")
    h1 = power.inverse_sqrt(overlaps.s11, condition=condition).matrix
    h2 = power.inverse_sqrt(overlaps.s22, condition=condition).matrix
    return IAOMetricsDevice(session, overlaps, power, float(condition), h1, h2)


def build_iao_device(coefficients, metrics):
    """Exact local2.cc IAO recipe using native powers and CUDA/cuBLAS products.

    Returns AO IAOs A and canonical occupied IAO coordinates C.T*S11*A.
    No overlap, Gram, eigenvector or density matrix is downloaded or generated
    on CPU. Native scalar info/validation controls belong to the power context.
    """
    session = metrics.session
    m = DeviceMath(session)
    if metrics.power.session is not session:
        raise ValueError("IAO power context changed session")
    s11, s12, s22 = metrics.overlaps.s11, metrics.overlaps.s12, metrics.overlaps.s22
    h1, h2 = metrics.primary_inverse, metrics.minimal_inverse
    for value in (coefficients, s11, s12, s22, h1, h2):
        m.require(value)
    N, M = s12.shape
    if (len(coefficients.shape) != 2 or coefficients.shape[0] != N or coefficients.shape[1] > M
            or s11.shape != (N, N) or s22.shape != (M, M) or h1.shape != (N, N) or h2.shape != (M, M)):
        raise ValueError("Full occupied space/common overlap support required for IAO construction")
    plan = allocation_plan(N, M, coefficients.shape[1], min(metrics.power.workspace_limit_bytes, 8 * (1 + 6 * max(M, coefficients.shape[1]) + 2 * max(M, coefficients.shape[1])**2)))
    session.check_memory(plan["peak_increment_bytes"])
    output = session.empty((N, M))
    occupied_iao = session.empty((coefficients.shape[1], M))
    with session.scope():
        tilde = session.empty((N, coefficients.shape[1]))
        with session.scope():
            t1 = session.gemm(h2, m.window(s12, transpose=True))
            t2 = session.gemm(h1, session.gemm_at_b(t1, session.gemm(t1, coefficients)))
            gram = session.gemm_at_b(t2, t2)
            inverse = metrics.power.inverse_sqrt(gram, condition=metrics.condition).matrix
            session.copy_d2d(m.product(h1, t2, inverse), tilde)
        an = session.empty((N, M))
        with session.scope():
            density = session.gemm(coefficients, m.window(coefficients, transpose=True))
            tilde_density = session.gemm(tilde, m.window(tilde, transpose=True))
            operator = m.terms((1, session.gemm(h1, h1)), (2, m.product(density, s11, tilde_density)),
                               (-1, density), (-1, tilde_density))
            session.gemm(operator, s12, out=an)
        metric = session.gemm_at_b(an, session.gemm(s11, an))
        inverse = metrics.power.inverse_sqrt(metric, condition=metrics.condition).matrix
        a = session.gemm(an, inverse)
        b = session.gemm_at_b(coefficients, session.gemm(s11, a))
        session.copy_d2d(a, output)
        session.copy_d2d(b, occupied_iao)
    return IAODevice(output, occupied_iao, coefficients, metrics, plan)


# ---------------------------------------------------------------------------
# Ordered resident IBO Jacobi localization
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class JacobiDevice:
    u: object
    f: object
    q: object
    occupied_iao: object
    permutation: object
    converged: bool
    iterations: int
    history: tuple
    nfrozen: int
    work_plan: object = None


@dataclass(frozen=True)
class IBODevice:
    l: object
    a: object
    jacobi: object
    iao: object

    @property
    def u(self):
        return self.jacobi.u

    @property
    def f(self):
        return self.jacobi.f

    @property
    def q(self):
        return self.jacobi.q


def jacobi_localize_device(session, coordinates, energies, atom_indices, *, nfrozen=0, power=4,
                           convergence=1e-12, max_iterations=50, require_converged=True,
                           max_pair_updates=None, sweep_algorithm="fused"):
    """Matches local2.cc pair order, p2/p4 angle, strict gradient convergence, and permutation."""
    m = DeviceMath(session)
    m.require(coordinates)
    m.require(energies)
    atoms = np.asarray(atom_indices)
    if (len(coordinates.shape) != 2 or energies.shape != (coordinates.shape[0],)
            or atoms.dtype != np.int64 or atoms.shape != (coordinates.shape[1],)
            or np.any(atoms < 0) or np.any(atoms >= coordinates.shape[1])
            or not np.array_equal(np.unique(atoms), np.arange(int(atoms.max()) + 1))
            or type(nfrozen) is not int or not 0 <= nfrozen <= coordinates.shape[0]
            or type(power) is not int or power not in (2, 4)
            or type(convergence) not in (float, int) or not np.isfinite(convergence) or convergence < 0
            or type(max_iterations) is not int or not 1 <= max_iterations <= 1000
            or type(require_converged) is not bool
            or sweep_algorithm != "fused"):
        raise ValueError("Full occupied IAO coordinates, contiguous int64 atom rows and explicit IBO policy required")
    O, M = coordinates.shape
    K = int(atoms.max()) + 1
    pair_count = nfrozen * (nfrozen - 1) // 2 + (O - nfrozen) * (O - nfrozen - 1) // 2
    if (max_pair_updates is not None and (type(max_pair_updates) is not int or max_pair_updates < 1
            or pair_count * max_iterations > max_pair_updates)) or max(O, M, K) > 2**31 - 1:
        raise ValueError("Ordered IBO pair-update work exceeds bounded admission")
    peak_bytes = 8 * (9 * O * O + 3 * O * M + K * O + O + M + 6)
    session.check_memory(peak_bytes)
    plan = {"peak_increment_bytes": peak_bytes, "pair_updates_per_sweep": pair_count,
            "maximum_pair_updates": pair_count * max_iterations, "pair_update_budget": max_pair_updates,
            "sweep_algorithm": sweep_algorithm,
            "pair_kernel_launches_per_sweep": 1}
    output_u, output_f = session.empty((O, O)), session.empty((O, O))
    output_b, output_q = session.empty((O, M)), session.empty((K, O))
    output_p = session.empty((O, O))
    history = []
    converged = False
    with session.scope():
        error = session.empty((1,))
        for value in (coordinates, energies):
            session.launch("matrix_error", 1, 128, [value.size, value, error])
            if float(session.download(error)[0]) >= 1e300:
                raise ValueError("IBO coordinates/energies must be finite and bounded")
        labels = session.upload_indices(atoms)
        rows = session.copy_d2d(coordinates, session.empty(coordinates.shape))
        rotation = session.upload(np.eye(O, dtype=np.float64))
        stats = session.empty((2,), zero=True)
        objective_buf = stats.view((1,))
        gradient_buf = stats.view((1,), offset=8)
        for iteration in range(1, max_iterations + 1):
            session.launch("ibo_objective", 1, 128, [O, M, K, power, labels, rows, objective_buf])
            # Native ordered trajectory: frozen block first, active block next,
            # ascending i then j. Stream metadata rather than storing O² pairs.
            session.launch("ibo_sweep", 1, 128, [O, M, K, power, nfrozen, labels, rows, rotation, gradient_buf])
            values = session.download(stats)
            if not np.isfinite(values).all() or values[1] < 0.0:
                raise RuntimeError("Nonfinite IBO objective/gradient")
            grad = math.sqrt(float(values[1]))
            history.append({"iteration": iteration, "objective": float(values[0]), "gradient": grad})
            converged = bool(grad < convergence)
            if converged:
                break
            session.zero_fill(gradient_buf)
        if require_converged and not converged:
            raise RuntimeError("IBO Jacobi did not converge within its declared sweep limit")
        diagonal = session.empty((O,))
        session.launch("ibo_fock_diagonal", min(65535, (O + 255) // 256), 256, [O, energies, rotation, diagonal])
        permutation = session.empty((O, O), zero=True)
        session.launch("ibo_permutation", min(65535, (O + 255) // 256), 256, [O, nfrozen, diagonal, permutation])
        u = session.gemm(m.window(rotation, transpose=True), permutation)
        b = session.gemm_at_b(permutation, rows)
        weighted = session.scale_rows(u, energies)
        f = session.gemm_at_b(u, weighted)
        session.launch("ibo_charges", min(65535, (K * O + 255) // 256), 256, [O, M, K, labels, b, output_q])
        for value, output in ((u, output_u), (f, output_f), (b, output_b), (permutation, output_p)):
            session.copy_d2d(value, output)
    return JacobiDevice(output_u, output_f, output_q, output_b, output_p, converged, len(history),
                        tuple(history), nfrozen, plan)


def localize_iao_device(iao, energies, atom_indices, **policy):
    """Complete AO IBO outputs from device IAOs; convergence is mandatory."""
    if policy.get("require_converged", True) is not True:
        raise ValueError("AO IBO production assembly requires convergence")
    session = iao.metrics.session
    m = DeviceMath(session)
    for value in (iao.coefficients, iao.a, iao.occupied_iao, iao.metrics.overlaps.s11):
        m.require(value)
    with session.scope():
        gram = session.gemm_at_b(iao.coefficients, session.gemm(iao.metrics.overlaps.s11, iao.coefficients))
        error = session.empty((1,))
        session.launch("rotation_error", 1, 128, [iao.coefficients.shape[1], gram, error])
        if float(session.download(error)[0]) > 1e-10:
            raise ValueError("IBO input occupied coefficients are not S-orthonormal")
    value = jacobi_localize_device(session, iao.occupied_iao, energies, atom_indices, **policy)
    validate_rotations(session, value.u, value.u)
    with session.scope():
        error = session.empty((1,))
        session.launch("ibo_population_error", 1, 128, [value.u.shape[0], value.q.shape[0], value.q, error])
        if float(session.download(error)[0]) > 1e-8:
            raise ValueError("IAO occupied populations do not span the supplied occupied space")
    return IBODevice(session.gemm(iao.coefficients, value.u), iao.a, value, iao)
