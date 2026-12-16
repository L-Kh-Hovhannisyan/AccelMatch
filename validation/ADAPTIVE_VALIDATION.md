# Dev4 adaptive spectral matching: exploratory verification

## Scope and implementation

The previous `match()` code is unchanged. New opt-in `match_adaptive()` uses
239 fixed evaluation periods in this pilot, a sparse correction grid initially
of 60 periods, additions of up to 12 worst-residual periods per round, three
trial updates per round, variable relaxation, tapered extrapolation over one
octave outside the target frequency range, optional Gaussian smoothing of
frequency-bin log gains, stagnation detection, and scalar minimax rescaling.
Every candidate is projected to zero final velocity and displacement. A
maximum equal-PGA normalized PGD ratio is optional. Physically feasible
candidates are ranked ahead of infeasible ones; convergence is false if the
physical constraint fails. The PGD ratio does not measure all physical changes.

For fixed positive spectral ratios q_i, scalar scaling c minimizes
max(RMSE(log(c*q))/.1, max(abs(c*q-1))/.2). In log-scale, at proposed merit m,
the first constraint gives an interval centered at the mean of -log(q),
with half-width sqrt((m*tolerance)^2 - var(log(q))). The second gives
[log(1-m*local_tol)-log(min(q)), log(1+m*local_tol)-log(max(q))], with lower
endpoint -infinity if m*local_tol>=1. Bisection finds the smallest nonempty
intersection numerically. This is not an exact-arithmetic certificate.

## Experimental protocol

Seven previously studied components: three manuscript illustrations from
Canterbury and four FEMA records (first and middle alphabetical file in each
Far and Near group). Both EC8 Type 1 and 2, soil A, ag=3 m/s², 5% damping,
absolute Sa, period 0.2–4 s, 239 evaluation periods, log-RMSE<=0.10 and maximum
relative error<=0.20. Local60 uses 7 FFT corrections; Local239 uses 31; adaptive
modes use at most 32 spectrum evaluations (including initial candidate), so
Local239 is the closer compute-budget comparator. No exact timing equivalence
is claimed. The cap of 2 is exploratory, not an engineering standard. All
70 outputs had terminal velocity/displacement magnitude below 1e-8 SI.

| Method | Median log-RMSE | Median max error | Spectral pass | Spectral + PGD ratio <=2 |
|---|---:|---:|---:|---:|
| Local60, 7 corrections | .125854 | .266472 | 6/14 | 3/14 |
| Local239, 31 corrections | .095345 | .189046 | 7/14 | 4/14 |
| Adaptive | .046985 | .119437 | 14/14 | 9/14 |
| Adaptive, cap 2 | .055312 | .137875 | 14/14 | 10/14 |
| Adaptive, cap 2, end window 2 s | .057248 | .144796 | 12/14 | 12/14 |

On a fresh numerical grid (477 periods, time substeps x4), the 6 Canterbury
record-target combinations pass the spectral criterion 6/6 for Adaptive and
Adaptive with cap, 4/6 for the end-window variant, and 2/6 for each Local
comparator. This is a grid refinement test, not a fresh dataset. The accelerated
Numba recurrence was checked against the unchanged public solver on all seven
inputs (four spectra each) and all 18 adaptive Canterbury outputs (Sa).

## Difficult examples

Darfield CACS Type 1: max error 73.3% -> 9.2% (Adaptive, 239 periods).
Type 2: 113.7% -> 8.4%. Local with 31 corrections on the same dense grid
remains at 73.3% and 114.3%, respectively. The combined changes are promising;
this pilot does not isolate their individual causal contributions.

The original whole-record projection alone changes the equal-PGA PGD ratio to
11.802 on Oamaru and 5.692 on ADCS. Oamaru Type 1 remains physically problematic:
Adaptive has PGD ratio 11.912; adaptive cap 2 returns an explicitly infeasible
candidate with ratio 6.644. Localized end-window projection yields ratio 1.000
but spectral error 63.4%, so it fails the joint test. Type 2 end-window achieves
ratio 1.101 and max error 12.6% (15.7% on refined grid). The short-window basis
can also add a late pulse: Darfield Type 1 late 2 s peak is 19.9% of PGA vs 2.6%
for the original record; its late energy fraction changes from 0.022% to 2.12%.
Hence the short-window strategy is experimental and not a physical solution.

## Reproducibility and release decision

123 unit tests pass, including 16 new tests; all 123 also pass after installing
the wheel into a separate directory. The dev3 match implementation is unchanged.
The pilot scripts and intermediate waveforms are not included in this release candidate. The main held-out benchmark and trajectory reanalysis are included in their respective validation directories. Original third-party records are not distributed.

GO for experimental dev4. NO-GO for replacing the frozen dev3 paper results
without a locked configuration, broader evaluation and new held-out records.
No direct MATLAB or external wavelet execution occurred. No license clearance,
public release or manuscript change occurred. Engineering use is not certified.
