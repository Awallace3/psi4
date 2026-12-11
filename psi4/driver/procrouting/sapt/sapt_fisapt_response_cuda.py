"""Memory-budgeted resident singlet HF response with exact batched exchange.

H+ X = gap*X + 4 J[X] - K[X] - K[X]^T. Native same-gauge (ov,oo,vv)
DFMO factors replace AO JK calls. PCG solves H+Y=W and returns physical x=-Y.
The caller owns the enclosing CUDA scope and the prepared native provider.
"""
from dataclasses import dataclass
import math
import numpy as np

from .sapt_dispersion_cuda_setup import DeviceMath


@dataclass(frozen=True)
class ResponseSolution:
    amplitudes: object
    iterations: int
    absolute_residual: float
    relative_residual: float


class HFResponseOperator:
    """Full occupied response; frozen-core removal is deliberately unsupported.

    Retains the same-gauge native factors and uses Q-blocked FP64 GEMMs for
    both exchange terms. Admission is by explicit resident/workspace budgets,
    not a small-system P² work cap. Oversized memory fails before native DFMO.
    """
    def __init__(self,provider,occupied,virtual,energies,*,
                 max_workspace_bytes=256*1024**2,max_factor_bytes=None,
                 max_exchange_products=None):
        self.provider,self.session=provider,provider.session
        m=DeviceMath(self.session)
        if set(energies)!={"o","v"}:
            raise ValueError("Full canonical occupied/virtual energies required")
        for value in (occupied,virtual,*energies.values()):m.require(value)
        if (len(occupied.shape)!=2 or len(virtual.shape)!=2
                or occupied.shape[0]!=provider.nao or virtual.shape[0]!=provider.nao
                or energies["o"].shape!=(occupied.shape[1],) or energies["v"].shape!=(virtual.shape[1],)):
            raise ValueError("Canonical full-occupied/virtual response layouts required")
        self.O,self.V=occupied.shape[1],virtual.shape[1];self.Q=provider.naux
        self.P=self.O*self.V
        if min(self.Q,self.O,self.V)<1 or max(self.Q,self.O,self.V,self.P)>2**31-1:
            raise ValueError("Response dimensions exceed the native GEMM ABI")
        # An explicit legacy work ceiling remains a caller opt-in, never a
        # hidden admission policy for the scalable implementation.
        if max_exchange_products is not None:
            if (type(max_exchange_products) is not int or max_exchange_products<1
                    or self.Q*self.P*self.P>max_exchange_products):
                raise ValueError("Response exceeds explicit exchange work admission")
        if type(max_workspace_bytes) is not int or max_workspace_bytes<1:
            raise ValueError("Response workspace admission needs a positive byte budget")
        fixed=8*(2*self.P+self.Q)  # Coulomb, exchange accumulator and density.
        per_q=8*(3*self.P+self.O*self.O)  # T1, K1, T2 and K2 batched outputs.
        if max_workspace_bytes<fixed+per_q:
            raise ValueError("Response workspace admission cannot fit one Q block")
        self.q_batch=min(self.Q,(max_workspace_bytes-fixed)//per_q)
        self.factor_bytes=8*self.Q*(self.P+self.O*self.O+self.V*self.V)
        workspace=fixed+self.q_batch*per_q
        # Reserve PCG vectors, raw coefficient packing and one apply output in
        # addition to the bounded exchange workspace. Native DFMO allocations
        # remain independently checked by the owning session at every malloc.
        reserve=workspace+8*(32*self.P+3*provider.nao*(self.O+self.V))
        if max_factor_bytes is not None and (
                type(max_factor_bytes) is not int or max_factor_bytes<1
                or self.factor_bytes>max_factor_bytes):
            raise ValueError("Response resident-factor admission exceeds byte budget")
        self.session.check_memory(self.factor_bytes+reserve)
        self.work_plan={"algorithm":"native-fp64-Q-blocked-strided-batched",
            "resident_factor_bytes":self.factor_bytes,"workspace_bytes":workspace,
            "q_batch":self.q_batch,"reserved_total_bytes":self.factor_bytes+reserve,
            "workspace_policy":"one-apply-stream-ordered-reuse",
            "per_q_batch_allocations":0,"per_q_batch_cleanup_scopes":0}
        self.energies=dict(energies)
        provider.validate_basis(provider.primary_basis,provider.auxiliary_basis)
        eo_host=self.session.download(energies["o"])
        ev_host=self.session.download(energies["v"])
        if (not np.isfinite(eo_host).all() or not np.isfinite(ev_host).all()
                or float(np.max(np.abs(eo_host)))>=1e300
                or float(np.max(np.abs(ev_host)))>=1e300
                or float(np.max(eo_host))>=float(np.min(ev_host))):
            raise ValueError("Response requires finite positive orbital gaps")
        self.factors=provider.compute_device({"ov":(occupied,virtual),"oo":(occupied,occupied),
                                              "vv":(virtual,virtual)})
        for name,shape in (("ov",(self.Q,self.O,self.V)),("oo",(self.Q,self.O,self.O)),
                           ("vv",(self.Q,self.V,self.V))):
            m.require(self.factors[name])
            if self.factors[name].shape!=shape:
                raise ValueError("Native response factor layout differs")

    def _require(self,trial):
        if self.provider.closed or self.provider.failed:
            raise RuntimeError("Response factors require the original live native provider")
        m=DeviceMath(self.session);m.require(trial)
        for value in (*self.factors.values(),*self.energies.values()):m.require(value)
        if trial.shape!=(self.O,self.V):
            raise ValueError("Wrong canonical occupied-virtual response vector")

    def apply(self,trial):
        self._require(trial);session=self.session
        output=session.empty(trial.shape)
        with session.scope():
            flat=self.factors["ov"].view((self.Q,self.P))
            density=session.gemm(flat,trial.view((self.P,1)))
            coulomb=session.gemm_at_b(flat,density).view(trial.shape)
            exchange=session.empty(trial.shape,zero=True)
            # One bounded workspace per apply, not four allocations and a
            # device-wide cleanup synchronization for every Q slab. All GEMMs
            # and accumulation kernels use the same stream: the next slab can
            # overwrite these buffers only after the preceding accumulation.
            # Keep them inside this scope (not on the operator) so independent
            # applies/sources cannot retain scratch or overwrite each other's
            # returned vectors. No native provider work borrows this workspace.
            t1=session.empty((self.q_batch,self.O,self.V))
            k1=session.empty((self.q_batch,self.O,self.V))
            t2=session.empty((self.q_batch,self.O,self.O))
            k2=session.empty((self.q_batch,self.O,self.V))
            for start in range(0,self.Q,self.q_batch):
                count=min(self.q_batch,self.Q-start)
                def slab(name,left,right):
                    return self.factors[name].view((count,left,right),
                        offset=8*start*left*right)
                ov=slab("ov",self.O,self.V)
                oo=slab("oo",self.O,self.O)
                vv=slab("vv",self.V,self.V)
                first=t1.view((count,self.O,self.V))
                first_exchange=k1.view((count,self.O,self.V))
                second=t2.view((count,self.O,self.O))
                second_exchange=k2.view((count,self.O,self.V))
                # K1_ia = sum_Qjb OO_Qij X_jb VV_Qab.
                session.gemm_batched(oo,trial,out=first)
                session.gemm_batched(first,vv,transpose_right=True,out=first_exchange)
                # K2_ia = sum_Qjb OV_Qib X_jb OV_Qja, NOT K1.T.
                session.gemm_batched(ov,trial,transpose_right=True,out=second)
                session.gemm_batched(second,ov,out=second_exchange)
                session.launch("response_accumulate_exchange",
                    min(65535,(self.P+255)//256),256,
                    [count,self.P,first_exchange,second_exchange,exchange])
            session.launch("response_finish",min(65535,(self.P+255)//256),256,
                [self.O,self.V,self.energies["o"],self.energies["v"],
                 trial,coulomb,exchange,output])
        return output

    def solve(self,rhs,*,rtol=1e-10,atol=1e-12,max_iterations=128):
        """Resident PCG with scalar-only host control and a true-residual check.

        Nonpositive curvature, nonfinite values and nonconvergence fail closed.
        There is no CPU dense/JK solver fallback and no source execution retry.
        """
        self._require(rhs)
        if (type(max_iterations) is not int or not 1<=max_iterations<=4096
                or any(type(v) not in (float,int) or not np.isfinite(v) or v<0 for v in (rtol,atol))
                or max(rtol,atol)==0):
            raise ValueError("Finite nonnegative tolerances/positive iteration limit required")
        session=self.session;m=DeviceMath(session);grid=min(65535,(self.P+255)//256)
        output=session.empty(rhs.shape,zero=True)
        with session.scope():
            solution=session.empty(rhs.shape,zero=True)
            residual=session.copy_d2d(rhs,session.empty(rhs.shape))
            z=session.empty(rhs.shape);direction=session.empty(rhs.shape)
            b2=session.dot(rhs,rhs)
            def metrics(r2_val):
                if (not math.isfinite(r2_val) or not math.isfinite(b2)
                        or r2_val<0.0 or b2<0.0):
                    raise RuntimeError("Nonfinite HF response residual")
                r=math.sqrt(r2_val);b=math.sqrt(b2)
                threshold=max(float(atol),float(rtol)*b)
                rel=r/b if b>0.0 else r
                if not (math.isfinite(r) and math.isfinite(rel)):
                    raise RuntimeError("Nonfinite HF response residual")
                return r,rel,bool(r<=threshold)
            def precondition():
                session.launch("response_precondition",grid,256,
                    [self.O,self.V,self.energies["o"],self.energies["v"],residual,z])
            absolute,relative,converged=metrics(session.dot(residual,residual))
            if converged:return ResponseSolution(output,0,absolute,relative)
            precondition()
            rho=session.dot(residual,z)
            if not math.isfinite(rho):
                raise RuntimeError("Nonfinite HF response residual")
            session.copy_d2d(z,direction)
            for iteration in range(1,max_iterations+1):
                with session.scope():
                    product=self.apply(direction)
                    curvature=session.dot(direction,product)
                    if not math.isfinite(curvature) or curvature<=0.0:
                        raise RuntimeError("HF response has nonpositive/nonfinite curvature")
                    alpha=rho/curvature
                    if not math.isfinite(alpha):
                        raise RuntimeError("Nonfinite HF response residual")
                    session.axpy(direction,solution,alpha=alpha)
                    session.axpy(product,residual,alpha=-alpha)
                    absolute,relative,converged=metrics(session.dot(residual,residual))
                    if converged:
                        # Recurrence convergence is not sufficient: verify the
                        # actual residual of the positive physical operator.
                        true_residual=m.combine(rhs,self.apply(solution),1,-1)
                        absolute,relative,converged=metrics(session.dot(true_residual,true_residual))
                        if not converged:
                            raise RuntimeError("HF response true residual exceeds tolerance")
                        session.geam(solution,solution,alpha=-1.0,beta=0.0,out=output)
                        return ResponseSolution(output,iteration,absolute,relative)
                    precondition()
                    rho_new=session.dot(residual,z)
                    if not math.isfinite(rho_new) or rho==0.0:
                        raise RuntimeError("Nonfinite HF response residual")
                    beta=rho_new/rho
                    if not math.isfinite(beta):
                        raise RuntimeError("Nonfinite HF response residual")
                    session.geam(z,direction,alpha=1.0,beta=beta,out=direction)
                    rho=rho_new
            raise RuntimeError("HF response did not converge within its iteration limit")
