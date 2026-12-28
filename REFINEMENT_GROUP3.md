# Group 3 | V7 calibration tools

These commands start from the six predictions of the completed V6 run.
They leave the generator, neural network, original simulation inputs and V6
results unchanged. Run from the repository root with the usual virtual
environment active. The default commands require no compiler or retraining.

## Run

    python scripts/test_refine_mivm.py
    python scripts/refine_mivm.py --workers 3

The second command re-evaluates the archived search endpoints with the
Python PBM and writes results to `results/mirror_group3_refined_v7/`.
This requires 480 calibration solves and 42 diagnostic solves. Use
`--workers 1` for a smaller memory footprint. Choose an empty output
directory with `--output` for another run. A second run cannot overwrite
previous results. Plots can be regenerated from a results directory alone.

    python scripts/plot_mivm_refinement.py results/mirror_group3_refined_v7

For a quick six-simulation check, extract the V7 results bundle and point
the existing validator to the extracted `joint_sets.csv`. The output path
below is separate from the full replay.

    python scripts/validate_mivm_search.py --input PATH_TO/joint_sets.csv --candidate refined --workers 3 --output results/mirror_group3_quick_v7/check.csv

The validator prints the RMS log ratio. The CSV contains signed relative
errors. Take the mean of their absolute values separately for each output
to recover the two MAPEs.

## Optional new search on Linux

    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/refine_mivm.py --refit --workers 3 --output results/mirror_group3_search_v7

This option compiles `scripts/mivm_screen.cpp` into a temporary directory.
It requires g++ with C++17 and LP64 liblapack.so.3. The accelerated function
assumes the V6 chemistry, time, profiles, scaling and fixed Group 3 ratio.
A fingerprint check enforces compatibility. It supplies search proposals
only. All selections and reported predictions use the V6 Python PBM.
Optimization trajectories may vary across machines and SciPy versions.
The default replay avoids this variability in the proposal stage.

To refit using another completed run, add
`--predictions results/mirror_group3_tuned/experimental_predictions.csv`
to the optional command. Check the source measurements and bounds before
changing experiments. The standard replay uses frozen files so that
different neural predictions cannot be silently paired with old endpoints.

## Input and output keys

- `data/mivm_group3_nn_v6.csv` is the unmodified V6 experimental prediction
  export. The source dataset SHA-256 from the V6 summary is
  `a18baff3996d56b08d6ac619cd8cedb5d033f9eadf9b45a3f7ecbbc1f87c9915`.
- Model coordinates are log10 for k1, k2, kg, CT, Ap and natural logs for
  B1 and B2. Average and pass these stored values directly to the simulator.
- `mirror_mean` is the course calculation. `individual` uses each case's
  own predicted vector. `v5_joint` is the earlier para_joint benchmark.
- `refined` and `log_fit` use one common vector each. They reuse the same
  six measurements for calibration and comparison. P018 counts once after
  averaging its two measurements. The original course result stays separate.
- `omitted_mean`, `omitted_fit` and `omitted_log` contain just the excluded
  case from each five-case calculation. Each row uses a different vector.
  The network and previously data-informed sampling box stay fixed.
  These are sensitivity checks. Independent validation requires new data.
- `strict` and `strict_log` repeat the two common fits at rtol 1e-9. A
  relative change above 0.1% triggers the numerical consistency check.
- `joint_sets.csv`, `metrics.csv` and `comparison.csv` contain common
  parameter vectors, summary metrics and per-case predictions.
- `search_endpoints.csv` stores all proposals and solver flags. Calls
  count residual evaluations including numerical differentiation. Failed
  screen evaluations receive a penalty. A stop code of zero means the
  evaluation budget was reached. Convergence does not prove a global optimum.
- `calibration_runs.csv`, `candidate_scores.csv`, `chosen_by_fold.csv`
  and `diagnostic_runs.csv` track selection and checks. `summary.json`
  stores hashes, tolerances, versions and diagnostics.

## Selection rules

For each loss, start from the mean and each available V6 vector. Excluding
one concentration removes its targets, vector and contribution to the mean.
The six-case run has 7 starts per loss. Each of the six five-case runs has
6 starts per loss, for 86 proposals total. Bounds are read from
`scripts/mivm_focused_bounds.yml`. The exact PBM also checks the unmodified
mean for each fold as a fallback.

- Relative fit: bounded least squares with residual y_sim/y_obs - 1 and
  soft-L1 scale 0.01. Rank valid endpoints by the mean absolute percentage
  error across both responses and all fitted cases, with equal weights.
- Log fit: bounded least squares on ln(y_sim/y_obs). Rank by the root mean
  square log ratio on the fitted cases. The two rankings are separate.
- Reject any incomplete or failed PBM candidate. Evaluate excluded cases
  only after ranking. Do not select candidates using the excluded errors.
