"""Small deterministic example; no external records required."""
import numpy as np
from accelmatchpy import generate_seed, ec8_target, match_adaptive, diagnostics

t, a = generate_seed(duration=10, dt=0.01, seed=42, envelope='sine')
p = np.geomspace(0.2, 4.0, 40)
y = ec8_target(p, soil='A', spectrum_type=1, ag=3.0)
r = match_adaptive(a, 0.01, p, y, evaluation_budget=12,
                   spectrum_kind='sa', max_pgd_ratio=2.0)
print('Spectral convergence:', r.converged)
print('Physical constraint met:', r.physical_constraint_met)
print('log-RMSE:', r.log_rmse)
print('Max relative error:', r.max_relative_error)
print('PGD ratio:', r.pgd_ratio)
print('Diagnostics:', diagnostics(r.acceleration, r.dt))
