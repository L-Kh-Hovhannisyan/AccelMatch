"""Experimental adaptive FFT matching. The original match API is unchanged."""
from dataclasses import dataclass
import numpy as np
from scipy.ndimage import gaussian_filter1d
from . import core as c
from .baseline import _residual


def _optimal_scale(s, y, tolerance, local_tolerance):
    """Minimize maximum of normalized log-RMSE and pointwise error.

    A merit sublevel set in log-scale is an intersection of intervals.
    Bisection is numerical, not an exact-arithmetic certificate.
    """
    q = s/y
    r = -np.log(q); mu = float(r.mean()); sd = float(r.std())
    lo, hi = float(q.min()), float(q.max())
    def score(x):
        return max(np.hypot(sd,x-mu)/tolerance,
                   max(abs(np.exp(x)*lo-1),abs(np.exp(x)*hi-1))/local_tolerance)
    def interval(m):
        rad = np.sqrt(max(0.,(m*tolerance)**2-sd**2))
        low = np.log1p(-m*local_tolerance)-np.log(lo) if m*local_tolerance < 1 else -np.inf
        high = np.log1p(m*local_tolerance)-np.log(hi)
        return max(mu-rad,low),min(mu+rad,high)
    lower=sd/tolerance; upper=score(mu); x=mu
    for _ in range(48):
        mid=(lower+upper)/2; l,h=interval(mid)
        if l<=h: upper=mid; x=float(np.clip(mu,l,h))
        else: lower=mid
    return float(np.exp(x))

@dataclass
class AdaptiveResult:
    acceleration: np.ndarray
    periods: np.ndarray
    target: np.ndarray
    achieved: np.ndarray
    log_rmse: float
    max_relative_error: float
    pgd_ratio: float
    converged: bool
    physical_constraint_met: bool
    evaluations: int
    history: tuple
    dt: float
    spectrum_kind: str
    stop_reason: str


def match_adaptive(acceleration, dt, periods, target, damping=.05, *,
                   evaluation_budget=32, initial_grid_size=60, tolerance=.10,
                   local_tolerance=.20, spectrum_kind='sa', peak_substeps=1,
                   max_pgd_ratio=None, baseline_window_seconds=None):
    """Opt-in adaptive search on a fixed, caller-supplied evaluation grid.

    All candidates have zero terminal velocity/displacement. Start with a
    sparse correction grid, add periods with the largest residual, alternate
    relaxed/tapered/regularized FFT updates and reject non-improving trials.
    A scalar minimax rescaling is applied before scoring each candidate.
    max_pgd_ratio optionally imposes a bound on PGD relative to the original
    record scaled to the candidate's PGA. If no feasible result is found,
    return a flagged nonconverged candidate, not a claimed feasible solution.
    Optional baseline_window_seconds restricts the correction basis to the
    end of the record (experimental; may add a nonphysical late pulse).
    This is a heuristic; convergence is only on the supplied period grid.
    """
    a=c._vector(acceleration,'acceleration').copy(); p=c._vector(periods,'periods').copy(); y=c._vector(target,'target').copy()
    for x,n in [(dt,'dt'),(tolerance,'tolerance'),(local_tolerance,'local_tolerance')]:c._positive(x,n)
    if (len(a)<4 or not np.any(a) or len(p)<2 or len(p)!=len(y) or np.any(y<=0) or np.any(np.diff(p)<=0) or p[0]<10*dt-1e-12 or not 0<=damping<1 or spectrum_kind not in ('sa','psa')):
        raise ValueError('Invalid adaptive matching input (Tmin >= 10 dt)')
    if isinstance(evaluation_budget,(bool,np.bool_)) or not isinstance(evaluation_budget,(int,np.integer)) or not 1<=evaluation_budget<=200:raise ValueError('evaluation_budget must be an integer in [1,200]')
    if isinstance(initial_grid_size,(bool,np.bool_)) or not isinstance(initial_grid_size,(int,np.integer)) or initial_grid_size<2:raise ValueError('initial_grid_size must be an integer >= 2')
    c._check_substeps(peak_substeps)
    if max_pgd_ratio is not None:c._positive(max_pgd_ratio,'max_pgd_ratio')
    raw=c.diagnostics(a,dt); raw_shape=raw['PGD']/raw['PGA']
    if raw_shape<=0:raise ValueError('Degenerate displacement reference')
    project=c._ZeroResidualProjector(len(a))
    if baseline_window_seconds is not None:
        c._positive(baseline_window_seconds,'baseline_window_seconds')
        n=min(len(a),int(round(baseline_window_seconds/dt))+1)
        if n<4:raise ValueError('Baseline window requires >=4 samples')
        u=np.linspace(0.,1.,n); window=np.sin(np.pi*u)**2; window[[0,-1]]=0.
        project.basis[:]=0.; project.basis[-n:,0]=window; project.basis[-n:,1]=window*(2*u-1)
        project.matrix=np.column_stack([_residual(b,project.h) for b in project.basis.T])
    seed=project(a)
    if np.max(abs(seed))<=1e-12*np.max(abs(a)):raise ValueError('Seed vanishes under projection')
    f=np.fft.rfftfreq(len(a),dt); mask=(f>=1/p[-1])&(f<=1/p[0]); positive=f>0
    if not mask.any():raise ValueError('No FFT bins in target band')
    logf=np.log(f[positive]); fp=np.log(1/p[::-1]); tail=c._tail_length(dt,p,True); coef,w=c._coefficients(p,dt/peak_substeps,damping)
    hist=[]
    def evaluate(v, label):
        vv,h,k=c._peak_grid(v,dt,tail,peak_substeps); s=c._spectrum(vv,h,coef,w,damping,k)[spectrum_kind]
        if np.any(s<=0) or not np.all(np.isfinite(s)):raise ValueError('Degenerate candidate spectrum')
        factor=_optimal_scale(s,y,tolerance,local_tolerance); v=v*factor;s=s*factor
        e=float(np.sqrt(np.mean(np.log(s/y)**2))); l=float(np.max(abs(s/y-1))); d=c.diagnostics(v,dt); ratio=(d['PGD']/d['PGA'])/raw_shape
        physical= max_pgd_ratio is None or ratio<=max_pgd_ratio
        merit=max(e/tolerance,l/local_tolerance); score=merit if max_pgd_ratio is None else max(merit,ratio/max_pgd_ratio)
        # Feasible physical candidates outrank infeasible ones. Within each group minimize joint merit.
        rank=(not physical,score)
        hist.append(dict(evaluation=len(hist)+1,trial=label,log_rmse=e,max_relative_error=l,pgd_ratio=ratio,merit=merit,score=score,physical_constraint_met=physical))
        return rank,v,s,e,l,ratio,physical
    best=evaluate(seed,'seed'); grid=np.unique(np.linspace(0,len(p)-1,min(initial_grid_size,len(p)),dtype=int)); stall=0
    # One round explores three deterministic proposals at the current incumbent.
    # Tapered extrapolation fades over an octave; no DC modification.
    proposals=[(.7,False,0.,False),(1.,True,.8,False),(.35,True,1.5,True),(.7,True,0.,False),(0.35,False,0.,False),(1.,True,1.5,True)]
    while len(hist)<evaluation_budget and stall<3:
        prev=best; r=np.log(y/prev[2]); worst=np.argsort(abs(r))[::-1]; extra=[int(i) for i in worst if i not in grid][:12]; grid=np.union1d(grid,extra).astype(int)
        rr=r[grid]; lp=np.log(1/p[grid][::-1]); raw_gain=np.interp(logf,lp,rr[::-1]); band=(logf>=lp[0])&(logf<=lp[-1]); dist=np.maximum(np.maximum(lp[0]-logf,logf-lp[-1]),0.)
        Y=np.fft.rfft(prev[1]); start=(stall*2)%len(proposals)
        for j in range(min(3,evaluation_budget-len(hist))):
            relax,extend,smooth,suppress=proposals[(start+j)%len(proposals)]
            correction=np.clip(raw_gain,-np.log(3),np.log(3)); correction=correction*(np.maximum(0,1-dist/np.log(2)) if extend else band)
            if smooth: correction=gaussian_filter1d(correction,smooth,mode='nearest')
            if suppress and max_pgd_ratio is not None:correction[logf<lp[0]]-=.5
            gain=np.ones_like(f);gain[positive]=np.exp(relax*correction); v=project(np.fft.irfft(Y*gain,n=len(a)))
            candidate=evaluate(v,f'fft_r{relax}_ext{int(extend)}_smooth{smooth}')
            if candidate[0]<best[0]:best=candidate
        if best is prev:stall+=1
        else:stall=0
    _,v,s,e,l,ratio,physical=best
    return AdaptiveResult(v,p,y,s,e,l,ratio,bool(physical and e<=tolerance and l<=local_tolerance),bool(physical),len(hist),tuple(hist),dt,spectrum_kind,'stagnation' if stall>=3 else 'budget')
