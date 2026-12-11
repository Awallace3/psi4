"""FP64 cuBLAS normalization of final fragment matrices."""
import math
import numpy as np
from .sapt_cuda_runtime import DeviceArray
from .sapt_dispersion_cuda_setup import DeviceMath


def scale_factor(session, values, *, total=None):
    """Exchange target/summed S² matrix, or (Ind+ExchInd+dHF)/(Ind+ExchInd).

    ``values`` contains final upstream scalar results, not factors or response
    amplitudes. Every zero denominator (including zero/zero) and every
    nonfinite ratio fails closed. No identity fallback or denominator clamp.
    """
    session.check()
    values=np.asarray(values)
    if (values.dtype!=np.float64 or values.shape!=((3,) if total is None else (1,))
            or not np.isfinite(values).all()):
        raise ValueError("Explicit finite FP64 final scaling scalars required")
    if total is not None:
        DeviceMath(session).require(total)
        if total.shape!=(1,):raise ValueError("Device exchange total must be a scalar")
        base=float(session.download(total)[0])
        target=float(values[0])
    else:
        base=float(values[0])+float(values[1])
        target=base+float(values[2])
    if not (math.isfinite(base) and math.isfinite(target)) or base==0.0:
        raise FloatingPointError("Undefined/nonfinite GPU fragment scaling ratio")
    ratio=target/base
    if not math.isfinite(ratio):
        raise FloatingPointError("Undefined/nonfinite GPU fragment scaling ratio")
    return float(ratio)


def apply_scale(session, value, factor):
    m=DeviceMath(session);m.require(value)
    if len(value.shape)!=2:
        raise ValueError("A device matrix and validated scalar factor are required")
    if isinstance(factor,DeviceArray):
        m.require(factor)
        if factor.shape!=(1,):
            raise ValueError("A device matrix and validated scalar factor are required")
        alpha=float(session.download(factor)[0])
    elif not isinstance(factor,bool) and isinstance(factor,(int,float)):
        alpha=float(factor)
    else:
        raise ValueError("A device matrix and validated scalar factor are required")
    if not math.isfinite(alpha):
        raise FloatingPointError("Undefined/nonfinite GPU fragment scaling ratio")
    return session.geam(value,value,alpha=alpha,beta=0.0)
