"""New implementation of published SDOF and frequency-domain ideas.
See Ferreira et al. (2020), DOI 10.1002/eng2.12129. Not design-certified.
"""
from dataclasses import dataclass
import numpy as np
from scipy.linalg import expm
from scipy.signal import butter, sosfiltfilt
from .baseline import _ZeroResidualProjector
from .metrics import continuous_diagnostics


def _vector(x, name):
    a = np.asarray(x, dtype=float)
    if a.ndim != 1 or not a.size or not np.all(np.isfinite(a)):
        raise ValueError(f'{name} must be a nonempty finite 1-D array')
    return a


def _positive(x, name):
    if not np.isfinite(x) or x <= 0:
        raise ValueError(f'{name} must be positive and finite')


def _coefficients(periods, dt, damping):
    # Augment state with input acceleration and its constant derivative.
    # Matrix exponential integrates the linearly interpolated input exactly.
    w = 2*np.pi/periods
    mats = np.zeros((len(w),4,4))
    mats[:,0,1] = 1
    mats[:,1,0] = -w*w
    mats[:,1,1] = -2*damping*w
    mats[:,1,2] = -1
    mats[:,2,3] = 1
    return np.array([expm(m*dt)[:2,:] for m in mats]), w


def _spectrum(a, dt, coeff, w, damping, tail):
    if tail:
        a = np.r_[a, np.zeros(tail)]
    x = np.zeros((len(w), 2))
    sd = np.zeros(len(w)); sv = sd.copy(); sa = sd.copy()
    for left, right in zip(a[:-1], a[1:]):
        x = (np.einsum('nij,nj->ni', coeff[:,:,:2], x)
             + coeff[:,:,2]*left + coeff[:,:,3]*((right-left)/dt))
        sd = np.maximum(sd, np.abs(x[:,0]))
        sv = np.maximum(sv, np.abs(x[:,1]))
        sa = np.maximum(sa, np.abs(-w*w*x[:,0]-2*damping*w*x[:,1]))
    return {'sd':sd,'sv':sv,'sa':sa,'psa':w*w*sd}


def _peak_grid(a, dt, tail, substeps):
    """Refine a piecewise-linear record, including the original tail ramp."""
    if substeps == 1:
        return a, dt, tail
    if tail:
        a = np.r_[a, np.zeros(tail)]
    n = (len(a)-1)*substeps+1
    if n > 5_000_000:
        raise ValueError('Refined time grid exceeds 5 million samples')
    return np.interp(np.arange(n)/substeps, np.arange(len(a)), a), dt/substeps, 0


def _check_substeps(substeps):
    if isinstance(substeps, (bool, np.bool_)) or not isinstance(substeps, (int, np.integer)) or not 1<=substeps<=64:
        raise ValueError('peak_substeps must be an integer from 1 to 64')


def _tail_length(dt, p, ringdown):
    n = 2*float(p.max())/dt if ringdown else 0.
    if not np.isfinite(n) or n>1_000_000:
        raise ValueError('Ringdown grid exceeds 1 million samples')
    return int(np.ceil(n))


def response_spectrum(acceleration, dt, periods, damping=.05, ringdown=True, *, peak_substeps=1):
    """Node-sampled relative displacement, velocity, absolute Sa and PSA.
    Zero initial state. If ringdown, append zeros for two longest periods.
    The final sample ramps to zero over one original dt. peak_substeps
    refines the time grid without changing the input interpolation; peaks
    remain sampled approximations, not certified continuous maxima.
    """
    a = _vector(acceleration,'acceleration'); p = _vector(periods,'periods')
    _positive(dt,'dt')
    if len(a)<2 or np.any(p<=0) or not 0<=damping<1:
        raise ValueError('Require >=2 samples, positive periods and 0<=damping<1')
    _check_substeps(peak_substeps)
    a,h,tail = _peak_grid(a,dt,_tail_length(dt,p,ringdown),peak_substeps)
    c,w = _coefficients(p,h,damping)
    return _spectrum(a,h,c,w,damping,tail)


# Recommended horizontal elastic parameters, EN 1998-1:2004.
_EC8 = {1: dict(zip('ABCDE',[(1,.15,.4,2),(1.2,.15,.5,2),(1.15,.2,.6,2),(1.35,.2,.8,2),(1.4,.15,.5,2)])),
        2: dict(zip('ABCDE',[(1,.05,.25,1.2),(1.35,.05,.25,1.2),(1.5,.1,.25,1.2),(1.8,.1,.3,1.2),(1.6,.05,.25,1.2)]))}


def ec8_target(periods, soil='A', spectrum_type=1, ag=2.0, damping=.05):
    """Reference 2004 elastic target, ag in m/s² including importance factor.
    No national-annex adjustment or compliance certification.
    """
    p = _vector(periods,'periods'); _positive(ag,'ag')
    if np.any((p<0)|(p>4)) or spectrum_type not in _EC8 or soil not in _EC8[spectrum_type] or not 0<=damping<1:
        raise ValueError('Require periods in [0,4], soil A–E, type 1/2, 0<=damping<1')
    s,tb,tc,td = _EC8[spectrum_type][soil]
    q = 2.5*max(.55,np.sqrt(10/(5+100*damping)))
    out = np.empty_like(p)
    masks = [p<tb,(p>=tb)&(p<=tc),(p>tc)&(p<=td),p>td]
    out[masks[0]]=1+(q-1)*p[masks[0]]/tb
    out[masks[1]]=q
    out[masks[2]]=q*tc/p[masks[2]]
    out[masks[3]]=q*tc*td/p[masks[3]]**2
    return ag*s*out


def generate_seed(duration=20., dt=.01, seed=42, envelope='sine', high_hz=20.):
    """Band-limited Gaussian seed with a normalized amplitude envelope.
    A numerical test input, not a calibrated earthquake simulation.
    """
    _positive(duration,'duration'); _positive(dt,'dt')
    if not .25 < high_hz < .5/dt:
        raise ValueError('Require .25 < high_hz < Nyquist')
    n = int(round(duration/dt))+1
    if not 50<=n<=100000:
        raise ValueError('Require 50–100000 samples')
    t=np.arange(n)*dt; u=t/t[-1]
    shapes={'sine':np.sin(np.pi*u)**2,'triangle':1-np.abs(2*u-1),
            'trapezoid':np.minimum(1,np.minimum(5*u,5*(1-u))),
            'stationary':np.ones(n), 'gamma':u**2*np.exp(-8*u)}
    if envelope not in shapes: raise ValueError('Unknown envelope')
    e=shapes[envelope]; e=e/e.max()
    sos=butter(3,[.25,high_hz],btype='bandpass',fs=1/dt,output='sos')
    a=sosfiltfilt(sos,np.random.default_rng(seed).normal(size=n))*e
    return t,a


@dataclass
class MatchResult:
    acceleration: np.ndarray
    periods: np.ndarray
    target: np.ndarray
    achieved: np.ndarray
    history: np.ndarray
    best_iteration: int
    converged: bool
    dt: float
    damping: float
    tolerance: float
    baseline: str = "none"
    local_tolerance: float | None = None
    local_history: np.ndarray | None = None
    merit_history: np.ndarray | None = None
    spectrum_kind: str = "sa"
    peak_substeps: int = 1
    @property
    def max_relative_error(self):
        return float(np.max(np.abs(self.achieved/self.target-1)))
    @property
    def time(self): return np.arange(len(self.acceleration))*self.dt


def match(acceleration, dt, periods, target, damping=.05, iterations=12, tolerance=.10, relaxation=.7, *, baseline="none", local_tolerance=None, spectrum_kind="sa", peak_substeps=1):
    """Heuristic FFT amplitude matching with best-iterate selection.
    Select absolute acceleration (sa, historical default) or pseudo-
    acceleration (psa). peak_substeps refines the response time grid;
    no guarantee of continuous peak accuracy.
    Tolerance is log-RMSE, NOT a maximum pointwise or regulatory tolerance.
    Require Tmin >= 10 dt as a conservative prototype grid restriction.
    baseline="zero_residual" projects the seed and every FFT correction
    before evaluating the spectrum. Default "none" preserves old behavior.
    The constraint is a modeling assumption, not proof of physical realism.
    If local_tolerance is provided, evaluate a grid of scalar rescalings of
    each candidate and select by max(log-RMSE/tolerance, max relative
    error/local_tolerance). Run the full correction budget in this mode;
    the FFT trajectory is unchanged by the candidate rescaling. Both
    tolerances must hold on the supplied period grid for convergence.
    """
    a=_vector(acceleration,'acceleration').copy(); p=_vector(periods,'periods'); y=_vector(target,'target').copy()
    _positive(dt,'dt'); _positive(tolerance,'tolerance')
    if (len(a)<2 or len(p)<2 or len(p)!=len(y) or np.any(y<=0) or np.any(np.diff(p)<=0)
        or np.any(p<=0) or p[0]<10*dt-1e-12 or not 0<=damping<1 or not 0<relaxation<=1
        or not isinstance(iterations,(int,np.integer)) or not 0<=iterations<=100 or not np.any(a)):
        raise ValueError('Invalid input or matching grid (Tmin >= 10 dt required)')
    if baseline not in ('none','zero_residual'):
        raise ValueError('Unknown baseline mode')
    if local_tolerance is not None:
        _positive(local_tolerance,'local_tolerance')
    if spectrum_kind not in ("sa", "psa"):
        raise ValueError("spectrum_kind must be sa or psa")
    _check_substeps(peak_substeps)
    project = _ZeroResidualProjector(len(a)) if baseline=='zero_residual' else None
    if project is not None:
        original_scale = np.max(np.abs(a))
        a = project(a)
        if np.max(np.abs(a)) <= 1e-12*original_scale:
            raise ValueError('Seed vanishes under zero-residual constraint')
    tail=_tail_length(dt,p,True); c,w=_coefficients(p,dt/peak_substeps,damping)
    f=np.fft.rfftfreq(len(a),dt); active=(f>=1/p[-1])&(f<=1/p[0])
    if not np.any(active): raise ValueError('No FFT bins in target band')
    # Scalar normalization from the spectrum avoids pretending short-period Sa is PGA.
    def spec(v):
        v,h,k = _peak_grid(v,dt,tail,peak_substeps)
        return _spectrum(v,h,c,w,damping,k)[spectrum_kind]
    s=spec(a)
    if np.any(s<=0) or not np.all(np.isfinite(s)): raise ValueError('Degenerate seed spectrum')
    a*=np.exp(np.mean(np.log(y)-np.log(s)))
    hist=[]; local_hist=[]; merit_hist=[]; best=None
    for k in range(iterations+1):
        s=spec(a)
        if np.any(s<=0) or not np.all(np.isfinite(s)): raise ValueError('Degenerate iterate')
        r=np.log(y)-np.log(s)
        if local_tolerance is None:
            factor=1.; error=float(np.sqrt(np.mean(r*r)))
            local=float(np.max(np.abs(s/y-1))); merit=error/tolerance
        else:
            # Include identity, log-L2-optimal scale and relative minimax scale.
            # The line search is cheap because the response is homogeneous.
            q=s/y; lo=float(np.min(q)); hi=float(np.max(q))
            log_l2=float(np.mean(r)); log_inf=float(np.log(2)-np.logaddexp(np.log(lo),np.log(hi)))
            shifts=np.r_[0.,np.linspace(log_l2,log_inf,33)]
            errors=np.sqrt(np.mean((r[None,:]-shifts[:,None])**2,axis=1))
            factors=np.exp(shifts)
            local_errors=np.maximum(np.abs(factors*lo-1),np.abs(factors*hi-1))
            merits=np.maximum(errors/tolerance,local_errors/local_tolerance)
            j=int(np.argmin(merits)); factor=float(factors[j]); error=float(errors[j]); local=float(local_errors[j]); merit=float(merits[j])
        hist.append(error); local_hist.append(local); merit_hist.append(merit)
        if best is None or merit<best[0]: best=(merit,k,a.copy()*factor,s.copy()*factor)
        if (local_tolerance is None and error<=tolerance) or k==iterations: break
        gain=np.ones_like(f)
        gain[active]=np.exp(relaxation*np.clip(np.interp(np.log(f[active]),np.log(1/p[::-1]),r[::-1]),-np.log(3),np.log(3)))
        a=np.fft.irfft(np.fft.rfft(a)*gain,n=len(a))
        if project is not None: a=project(a)
    merit,k,a,s=best
    return MatchResult(a,p.copy(),y,s,np.array(hist),k,merit<=1,dt,damping,tolerance,baseline,
                       local_tolerance,np.array(local_hist),np.array(merit_hist),spectrum_kind,peak_substeps)


def diagnostics(acceleration, dt):
    """Continuous SI metrics of piecewise-linear acceleration; v(0)=d(0)=0.

    PGA, PGV, PGD, CAV and Arias are evaluated analytically; significant
    duration is obtained by bisection of the exact cumulative energy.
    These describe the interpolant, not unsampled real ground motion.
    """
    a=_vector(acceleration,'acceleration'); _positive(dt,'dt')
    if len(a)<2:
        raise ValueError('Require >=2 acceleration samples')
    return continuous_diagnostics(a, dt)
