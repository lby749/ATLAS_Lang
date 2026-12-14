"""Numerical certificates for bounded readouts, reserve clocks and rotations.

Use exact rational comparisons on the supplied decimal representation. Matrix
certificates are tolerance-bounded CPU diagnostics, not proofs about a kernel.
"""
from __future__ import annotations
from fractions import Fraction
from numbers import Real, Integral
import math


def _number(x):
    if isinstance(x, bool) or not isinstance(x, Real):
        raise ValueError("expected a real number")
    try:
        return Fraction(str(x))
    except (ValueError, OverflowError) as e:
        raise ValueError("expected a finite number") from e


def _nat(x):
    if isinstance(x,bool) or not isinstance(x,Integral) or x < 0:
        raise ValueError("expected a nonnegative integer")
    return int(x)


def _seq(x):
    if isinstance(x,(str,bytes,set,dict)):
        raise ValueError("expected an ordered sequence")
    try:
        return list(x)
    except TypeError as exc:
        raise ValueError("expected an ordered sequence") from exc


def _reject(reason, **detail):
    return dict(ok=False,status="INFEASIBLE",reason=str(reason),**detail)


def exact_mqfr(margins, bounds):
    """Return a strict sign certificate for all closed symmetric error intervals.

    A positive margin with F=0 has infinite ratio (serialized as null).
    For correlated errors an outer box only gives a sufficient test.
    """
    try:
        m=list(map(_number,_seq(margins)))
        f=list(map(_number,_seq(bounds)))
        if not m or len(m)!=len(f) or min(f)<0:
            raise ValueError("equal nonempty vectors with nonnegative bounds required")
        gaps=[x-y for x,y in zip(m,f)]
        failed=[i for i,g in enumerate(gaps) if g<=0]
        ratios=[(x/y,i) for i,(x,y) in enumerate(zip(m,f)) if y>0]
        ratio,index=min(ratios) if ratios else (None,None)
        details=dict(n=len(m),failed=failed,minimum_slack=str(min(gaps)),
                     min_ratio_exact=None if ratio is None else str(ratio),
                     critical_index=index, zero_bounds=sum(y==0 for y in f))
        if failed:
            i=failed[0]
            return _reject("nonpositive worst-case margin", witness_index=i,
                           witness_error=str(-f[i]),**details)
        return dict(ok=True,status="CERTIFIED",**details)
    except (ValueError,TypeError,ArithmeticError) as exc:
        return _reject(exc)


def reserve_window(budget,think_upper,answer_reserve,latency=0,*,min_think=0):
    """R9 integer law T <= j+3 and j+3+latency+O <= B. Bounds are inclusive."""
    try:
        B,T,O,L,M=map(_nat,(budget,think_upper,answer_reserve,latency,min_think))
        if not 0<B<=2147483647:
            raise ValueError("budget must fit a positive signed 32-bit clock")
        lo=max(T,M,3)
        hi=B-O-L
        common=dict(budget=B,think_upper=T,answer_required=O,latency=L,
                    slack=hi-lo,required_budget=lo+L+O)
        if lo>hi:
            return _reject("empty integer window",think_cap=None,vm_window=None,
                           answer_reserve=None,deficit=lo-hi,**common)
        # The two upper endpoints are not independently attainable.
        return dict(ok=True,status="FEASIBLE",think_cap=[lo,hi],
                    vm_window=[lo-3,hi-3],answer_reserve=[O,B-L-lo],
                    coupling="think_cap + answer_reserve + latency <= budget",**common)
    except (ValueError,TypeError,ArithmeticError) as exc:
        return _reject(exc)


def conformal_joint_horizon(budget,prediction,calibration_predictions,calibration_actual,
                            scale=(1,1),coverage=0.9,latency=0,min_think=0):
    """Split conformal upper envelope. Each held-out record contributes one joint score.

    The caller must isolate fitting, calibration and evaluation cohorts.
    A missing outcome consumes a rank as infinity instead of being deleted.
    """
    def pair(xs):
        v=list(map(_number,_seq(xs)))
        if len(v)!=2 or min(v)<0:
            raise ValueError("expected two nonnegative values")
        return v
    try:
        pred=pair(prediction)
        scales=pair(scale)
        level=_number(coverage)
        ps,ys=map(_seq,(calibration_predictions,calibration_actual))
        if not ps or len(ps)!=len(ys) or min(scales)<=0 or not 0<level<1:
            raise ValueError("invalid calibration size, scale or coverage")
        k=math.ceil((len(ps)+1)*level)
        scores=[]
        for pp,yy in zip(ps,ys):
            p=pair(pp)
            if yy is None:
                continue
            raw=_seq(yy)
            if len(raw)!=2:
                raise ValueError("outcome must have two components")
            if any(y is None for y in raw):
                for x in raw:
                    if x is not None and _number(x)<0:
                        raise ValueError("negative outcome")
                continue
            scores.append(max([Fraction(0)]+[(y-x)/s for x,y,s in zip(p,pair(raw),scales)]))
        audit=dict(n=len(ps),finite=len(scores),rank=k,coverage=str(level))
        if k>len(scores):
            return _reject("insufficient finite calibration scores",**audit)
        q=sorted(scores)[k-1]
        t,o=(math.ceil(x+q*s) for x,s in zip(pred,scales))
        return dict(reserve_window(budget,t,o,latency,min_think=min_think),
                    quantile=str(q),**audit)
    except (TypeError,ValueError,ArithmeticError) as exc:
        return _reject(exc)


def check_so_composition(operators,protected=None,tolerance=1e-8,require_commuting=True):
    """Check SO(D), every pair commutator and fixed protected vectors (rows).

    A noncommuting pair can still fix every protected coordinate. With
    require_commuting=False the order is fixed as supplied, never optimized.
    """
    import numpy as np
    try:
        tol=float(_number(tolerance))
        if not 0<tol<=1e-3 or type(require_commuting) is not bool:
            raise ValueError("bad tolerance or commuting policy")
        def array(x):
            if any(isinstance(item,(bool,np.bool_)) for item in np.asarray(x,dtype=object).flat):
                raise ValueError("booleans are not matrix coefficients")
            raw=np.asarray(x)
            if raw.dtype.kind not in "iuf" or not np.isfinite(raw).all():
                raise ValueError("finite real array required")
            if raw.dtype.kind in "iu" and np.any(np.abs(raw.astype(float))>2**53):
                raise ValueError("integer outside exact binary64 range")
            return np.asarray(raw,dtype=float)
        a=array(operators)
        if a.ndim!=3 or not a.shape[0] or not a.shape[1] or a.shape[1]!=a.shape[2]:
            raise ValueError("expected one or more D by D operators")
        d=a.shape[1]
        eye=np.eye(d)
        p=None if protected is None else array(protected)
        with np.errstate(over="raise",invalid="raise",divide="raise"):
            if p is not None:
                if p.ndim!=2 or p.shape[1]!=d or not len(p):
                    raise ValueError("protected directions must be rows")
                p=p/np.linalg.norm(p,axis=1,keepdims=True)
            def norm(x):
                value=float(np.linalg.norm(x,ord="fro"))
                if not math.isfinite(value):
                    raise ValueError("nonfinite norm")
                return value
            product=eye
            rotations=[]
            commutators=[]
            drift=[]
            for i,r in enumerate(a):
                det=float(np.linalg.det(r))
                if not math.isfinite(det):
                    raise ValueError("nonfinite determinant")
                rotations.append(dict(index=i,orthogonality=norm(r.T@r-eye),det=det))
                for j in range(i):
                    commutators.append(dict(i=j,j=i,norm=norm(a[j]@r-r@a[j])))
                product=r@product
                if p is not None:
                    drift.append(max(norm(p@r.T-p),norm(p@product.T-p)))
            worst=max((x["norm"] for x in commutators),default=0.)
            valid=all(row["orthogonality"]<=tol and abs(row["det"]-1)<=tol for row in rotations)
            error=norm(product.T@product-eye)
            fixed=None if p is None else max(drift)<=tol
            passed=valid and error<=tol and fixed is not False and (not require_commuting or worst<=tol)
            return dict(ok=passed,status="CERTIFIED" if passed else "INFEASIBLE",
                        reason=None if passed else "SO(D), commutation or protection check failed",
                        dimension=d,rotations=rotations,commutators=commutators,
                        max_commutator=worst,commute=worst<=tol,so_valid=valid,
                        product_orthogonality=error,protected_fixed=fixed,
                        max_protected_drift=max(drift,default=None),tolerance=tol)
    except (ValueError,TypeError,ArithmeticError,np.linalg.LinAlgError) as exc:
        return _reject(exc)
