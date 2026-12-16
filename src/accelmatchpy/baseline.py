"""Optional zero terminal velocity/displacement projection for linear acceleration."""
import numpy as np


def _integrate_nodes(a, dt):
    """Exact integrals at sample nodes for piecewise-linear acceleration."""
    left, right = a[:-1], a[1:]
    v = np.r_[0., np.cumsum((left + right) * (dt / 2))]
    d = np.r_[0., np.cumsum(dt*v[:-1] + (dt*dt/6)*(2*left + right))]
    return v, d


def _residual(a, dt):
    v, d = _integrate_nodes(a, dt)
    return np.array([v[-1], d[-1]])


class _ZeroResidualProjector:
    def __init__(self, n):
        if n < 4:
            raise ValueError('Zero-residual correction requires >=4 samples')
        # Normalized time keeps the two constraint equations well scaled.
        u = np.linspace(0., 1., n)
        self.h = 1/(n-1)
        window = np.sin(np.pi*u)**2
        window[[0,-1]] = 0.
        self.basis = np.column_stack((window, window*(2*u-1)))
        self.matrix = np.column_stack([_residual(b, self.h) for b in self.basis.T])

    def __call__(self, a):
        out = a - self.basis @ np.linalg.solve(self.matrix, _residual(a,self.h))
        if not np.all(np.isfinite(out)):
            raise ValueError('Nonfinite baseline correction')
        return out


def correct_baseline(acceleration, dt):
    """Return a copy with zero terminal velocity/displacement up to roundoff.

    Uniform grid; initial velocity and displacement zero. Constraints apply
    at the record end, not the artificial response-spectrum tail. Endpoint
    acceleration is preserved by projection. May remove genuine permanent
    displacement; not a general-purpose instrument correction.
    """
    a = np.asarray(acceleration, dtype=float)
    if a.ndim != 1 or len(a)<4 or not np.all(np.isfinite(a)):
        raise ValueError('Require >=4 finite acceleration samples')
    if not np.isfinite(dt) or dt<=0:
        raise ValueError('dt must be positive and finite')
    return _ZeroResidualProjector(len(a))(a)
