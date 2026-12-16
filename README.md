# AccelMatchPy

AccelMatchPy is a Python research library for adaptive spectral matching of earthquake ground motions with baseline constraints. It provides response spectrum computation, Fourier domain waveform modification, numerical convergence diagnostics and optional control of peak ground displacement.

The library is intended for researchers, engineers and students studying ground motion processing and computational earthquake engineering.

**Research version** `0.1.0.dev4`

[GitHub release](https://github.com/L-Kh-Hovhannisyan/AccelMatch/releases/tag/v0.1.0.dev4) | [PyPI](https://pypi.org/project/accelmatchpy/0.1.0.dev4/) | [Zenodo DOI](https://doi.org/10.5281/zenodo.25281032)

## Features

* Absolute acceleration response spectra and pseudo spectral acceleration
* Reference horizontal elastic spectra from EN 1998-1:2004
* Iterative Fourier spectral matching with aggregate and pointwise error control
* Adaptive candidate search with variable relaxation and regularized frequency gains
* Numerical minimax amplitude scaling
* Optional zero residual velocity and displacement projection in the conventional matcher
* Optional upper bound on the equal PGA peak ground displacement ratio in the adaptive matcher
* Ground motion diagnostics including PGA, PGV, PGD, Arias intensity, CAV and significant duration
* PEER AT2 input and deterministic synthetic test signals

## Installation

Python 3.10 or later is required. The numerical dependencies are NumPy and SciPy.

Install the published research version from PyPI.

```bash
python -m pip install accelmatchpy==0.1.0.dev4
```

Alternatively, from the [repository](https://github.com/L-Kh-Hovhannisyan/AccelMatch), install the source package using pip.

```bash
python -m pip install .
```

To reproduce the historical adaptive validation study, install the frozen wheel retained in the repository.

```bash
python -m pip install dist/accelmatchpy-0.1.0.dev4-py3-none-any.whl
```

Verify the installation.

```bash
python -c "import accelmatchpy; print(accelmatchpy.__version__)"
```


## Quick start

The following example generates a deterministic synthetic test signal and matches it to a reference elastic spectrum. The synthetic seed is a numerical test input rather than a calibrated earthquake simulation.

```python
import numpy as np
from accelmatchpy import generate_seed, ec8_target, match_adaptive, diagnostics

t, acceleration = generate_seed(duration=10, dt=0.01, seed=42, envelope="sine")
periods = np.geomspace(0.2, 4.0, 40)
target = ec8_target(periods, soil="A", spectrum_type=1, ag=3.0)

result = match_adaptive(
    acceleration,
    0.01,
    periods,
    target,
    evaluation_budget=12,
    spectrum_kind="sa",
    max_pgd_ratio=2.0,
)

print(result.converged)
print(result.physical_constraint_met)
print(result.log_rmse)
print(result.max_relative_error)
print(diagnostics(result.acceleration, result.dt))
```

Acceleration values are in SI units (m/s²). Time and oscillator periods are in seconds. The adaptive method always applies terminal motion projection. Inspect both convergence flags and the physical diagnostics before using a result.

## Public API

| Function | Purpose |
| --- | --- |
| `response_spectrum` | Compute displacement, velocity, absolute acceleration and pseudo acceleration spectra |
| `ec8_target` | Construct a reference Eurocode 8 elastic spectrum |
| `generate_seed` | Generate a deterministic synthetic test input |
| `read_at2` | Read PEER acceleration records in units of g and convert to SI |
| `match` | Run conventional or locally controlled Fourier matching |
| `match_adaptive` | Run adaptive spectral matching with optional upper PGD control |
| `correct_baseline` | Project a waveform to zero terminal velocity and displacement |
| `diagnostics` | Evaluate ground motion properties |

## Validation results

The adaptive study used 32 held out horizontal ground motion components from four previously studied Canterbury earthquake events, with two reference target spectra per component. The comparison therefore contains 64 paired conditions. Results were evaluated on 477 periods with fourfold time refinement.

| Method | Spectral passes | Median maximum error | Spectral passes with PGD ratio at most 2 |
| --- | ---: | ---: | ---: |
| Local | 39/64 | 15.31% | 20/64 |
| Adaptive | 61/64 | 10.55% | 43/64 |
| Adaptive with PGD control | 57/64 | 13.06% | 52/64 |

The finite trajectory feasibility analysis found that arbitrary positive scaling of any of the generated Local candidates could satisfy both spectral criteria in only 39 of the 64 conditions. Adaptive achieved 61. This result concerns the computed candidate trajectories, not every possible waveform or algorithm. Progressive period grid enrichment did not independently improve the aggregate pass count in the full grid ablation.

The two sided PGD ratio check from 0.5 to 2 gave 16, 33 and 41 joint passes respectively. This check is a retrospective diagnostic, not an implemented two sided constraint. The evaluation uses held out records, not previously unseen earthquake events.

## Tests and reproducibility

```bash
python -m pip install -e '.[test]'
python -m pytest -q
python examples/synthetic_matching.py
```

The release passed continuous integration on Linux, Windows and macOS with Python 3.10, 3.12 and 3.13 (nine successful configurations). The rebuilt public wheel passed 123 local regression tests, both distributions passed Twine validation and installation from PyPI succeeded. See [CI runs](https://github.com/L-Kh-Hovhannisyan/AccelMatch/actions).

The historical frozen wheel used in the adaptive study has SHA256 digest

```
7dc058f0fc6cc87001746fa90177d5b07a59ced14dc4ebeae95bcd0143a0c627
```

The public wheel distributed through GitHub Release, PyPI and Zenodo has SHA256 digest

```
d8ca0cc4ee5fc4cb9d69249d44705487b8454bb63d246b72f4b0128b325bb23b
```

The wheels differ in packaging metadata. Their six Python modules are identical as reported in the release verification. The historical wheel remains available for numerical traceability.

The `validation` directory contains the main adaptive study protocol, record selection, numerical outputs and trajectory feasibility scripts. See [validation instructions](validation/README.md) for details. Original earthquake recordings are not included and must be obtained separately from their respective providers.

## Scientific references

Ferreira, F., Moutinho, C., Cunha, Á. and Caetano, E. (2020). An artificial accelerogram generator code written in Matlab. Engineering Reports, 2, e12129. [Article](https://doi.org/10.1002/eng2.12129) and [original MATLAB repository](https://github.com/FLSFerreira/Artificial-Accelerogram-Generator).

Karapetyan, J. K., Hovhannisyan, L. Kh. and Karapetyan, R. K. (2025). Simulated of artificial earthquake wave compatible with design spectrum. Geology and Geophysics of Russian South, 15(3), 110 to 127. [Article](https://doi.org/10.46698/vnc.2025.25.83.001).

## Citation

Hovhannisyan, L. (2026). *AccelMatchPy: Adaptive Baseline Constrained Spectral Matching of Earthquake Ground Motions* (Version 0.1.0.dev4) [Computer software]. Zenodo. [10.5281/zenodo.25281032](https://doi.org/10.5281/zenodo.25281032).

Use the [version DOI](https://doi.org/10.5281/zenodo.25281032) to cite the exact software release. The [concept DOI](https://doi.org/10.5281/zenodo.25281031) identifies the software across versions. Software citation metadata are provided in `CITATION.cff`. Please cite the accompanying research paper when available.

```bibtex
@software{hovhannisyan2026accelmatchpy,
  author = {Hovhannisyan, Lilya},
  title = {{AccelMatchPy}: Adaptive Baseline Constrained Spectral Matching of Earthquake Ground Motions},
  year = {2026},
  version = {0.1.0.dev4},
  publisher = {Zenodo},
  doi = {10.5281/zenodo.25281032},
  url = {https://doi.org/10.5281/zenodo.25281032}
}
```

## Limitations

This software is provided for research and educational evaluation. It is not certified for structural design or regulatory compliance. Matching a sampled response spectrum does not establish continuous spectrum compliance or physical realism. Zero residual displacement can remove genuine permanent ground motion. PGD control is optional and may fail to find a feasible result. Independent execution of the original MATLAB program and comparison with an external matching package remain future validation tasks.

## License and third party materials

The original Python software and associated documentation authored for AccelMatchPy are distributed under the [MIT License](LICENSE). The license does not grant rights to third party code, earthquake recordings or other materials owned by others. The original MATLAB implementation, recovered legacy code and raw third party ground motion archives are not included. See [provenance and data notes](NOTICE.md) for attribution and scope.

The frozen wheel is retained as the exact numerical artifact used in the study. Its embedded metadata predates this licensing update.
