# Reproducing the adaptive experiments

The repository preserves the frozen numerical implementation, the 192 held out record outputs and the 320 row trajectory and grid reanalysis. Original input records are not included. Earlier development experiments are described in the paper; this repository focuses on the adaptive validation.

## Data and setup

Obtain the four original Canterbury near fault archives from [Brendon Bradley's data page](https://www.brendonbradley.com/software/canterbury-earthquakes-data). Preserve the archive names and place them in one directory. The supplied selection manifests identify the 32 record components and contain checksums used by the scripts.

From the repository root, in a separate Python environment on Linux, install the frozen wheel and benchmarking dependencies.

```bash
python -m pip install dist/accelmatchpy-0.1.0.dev4-py3-none-any.whl
python -m pip install pandas numba matplotlib
```

Run the held out experiment.

```bash
python validation/holdout/run.py /path/to/archives
```

Run the trajectory and full grid analysis.

```bash
python validation/trajectory/reanalysis.py /path/to/archives
```

Both scripts use four worker processes and the Linux fork multiprocessing context. They can take substantial CPU time. The historical CSVs are preserved separately from the rerun outputs. The acceleration recurrence used for the benchmarks is accelerated with Numba. The public package has no Numba requirement.

To regenerate the trajectory figure from the archived results without downloading raw records, run

```bash
python validation/trajectory/plot_reanalysis.py --results validation/trajectory/reanalysis.csv --out trajectory_ablation.pdf
```

The 64 paired conditions are not independent earthquake events. The fixed grid errors, PGD ratios and terminal motion residuals do not certify engineering suitability. Raw record redistribution rights are not asserted.
