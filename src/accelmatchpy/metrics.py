"""Continuous ground-motion metrics for piecewise-linear acceleration (SI)."""
import numpy as np
from .baseline import _integrate_nodes


def continuous_diagnostics(a, dt):
    """Exact polynomial integrals and extrema (roundoff excepted).

    Initial velocity/displacement zero; no oscillator ringdown. D5–95 is
    inverted by bisection of the exact cumulative squared acceleration.
    """
    v, d = _integrate_nodes(a, dt)
    left, right = a[:-1], a[1:]
    dv = right-left
    pg_v = float(np.max(np.abs(v)))
    pg_d = float(np.max(np.abs(d)))
    # v(u)=v0+dt*(a0*u+da*u²/2); d(u)=d0+dt*v0*u+dt²*(a0*u²/2+da*u³/6).
    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
        u = np.divide(-left, dv, out=np.zeros_like(left), where=dv!=0)
        ok = (u>0)&(u<1)&(dv!=0)
        if np.any(ok):
            x=u[ok]; pg_v=max(pg_v,float(np.max(np.abs(v[:-1][ok]+dt*x*(left[ok]+.5*dv[ok]*x)))))
        # Solve v(u)=0; scale coefficients to reduce overflow/cancellation.
        A=.5*dv; B=left; C=v[:-1]/dt
        scale=np.maximum.reduce([np.abs(A),np.abs(B),np.abs(C)])
        scale=np.where(scale==0,1,scale)
        A=A/scale; B=B/scale; C=C/scale
        disc=B*B-4*A*C
        q=-.5*(B+np.copysign(np.sqrt(np.maximum(disc,0)),B))
        roots=(np.where(A!=0,q/A,-C/B),np.where(q!=0,C/q,0))
        for i,u in enumerate(roots):
            ok=(u>0)&(u<1)&(disc>=0)&((A!=0) if i else ((A!=0)|(B!=0)))
            if np.any(ok):
                x=u[ok]; val=d[:-1][ok]+dt*x*(v[:-1][ok]+dt*x*(.5*left[ok]+dv[ok]*x/6))
                pg_d=max(pg_d,float(np.max(np.abs(val))))
    abs_l,abs_r=np.abs(left),np.abs(right)
    cross=(np.signbit(left)!=np.signbit(right)) & (left!=0)&(right!=0)
    cav=.5*dt*(abs_l+abs_r)
    # Two triangles at a zero crossing rather than a trapezoid of |a|.
    if np.any(cross):
        l,r=abs_l[cross],abs_r[cross]; cav[cross]=.5*dt*(l+r)*( (l/(l+r))**2+(r/(l+r))**2 )
    # Normalize before squaring; exact segment integral of a linear function.
    amp=float(np.max(np.abs(a)))
    duration=0.; ia=0.
    if amp>0:
        l=left/amp; r=right/amp; delta=r-l
        energy=dt*(l*l+l*r+r*r)/3
        cumul=np.r_[0.,np.cumsum(energy)]
        if cumul[-1]>0:
            def quantile(f):
                goal=f*cumul[-1]
                i=min(len(energy)-1,int(np.searchsorted(cumul,goal,side='right')-1))
                e=(goal-cumul[i])/dt
                lo,hi=0.,1.
                for _ in range(54):
                    mid=(lo+hi)/2
                    val=mid*(l[i]**2+mid*(l[i]*delta[i]+mid*delta[i]**2/3))
                    if val<e: lo=mid
                    else: hi=mid
                return dt*(i+(lo+hi)/2)
            duration=quantile(.95)-quantile(.05)
            ia=float(cumul[-1]*amp*amp*np.pi/(2*9.80665))
    result=dict(PGA=amp,PGV=pg_v,PGD=pg_d,Arias=ia,CAV=float(np.sum(cav)),D5_95=float(duration),final_velocity=float(v[-1]),final_displacement=float(d[-1]))
    if not all(np.isfinite(list(result.values()))):
        raise ValueError('Nonfinite diagnostic result; check signal scale and time step')
    return result
