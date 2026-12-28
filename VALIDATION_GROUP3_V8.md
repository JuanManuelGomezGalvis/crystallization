# Group 3 · Replaying the V8 prediction checks

This extension uses the archived V6 experimental predictions and V7 reference fits.
It keeps the trained mirror model, PBM sources, CFD input, feed composition, outlet
time, training data and existing result folders intact. Use V6 for the course
procedure of averaging the six neural vectors and replaying that single mean.
V8 separately tests regularization and an assumed distribution of mixing rates.
There is no new neural training or new estimate of neural test MAE.

## Running the checks

Apply the V8 patch from the repository root on top of V7. Check that
`scripts/refine_mivm.py` and `data/mivm_group3_nn_v6.csv` are already present.
With the existing environment active, the short test includes a two-trajectory
Python PBM run for P021.

    python scripts/test_mivm_v8.py

The following command regenerates the predictions, diagnostics and figures.
The default mode replays the archived search endpoints with the Python PBM.
It requires no compiler or GPU. Use a fresh output directory for another run.

    python scripts/validate_mivm_v8.py --workers 3

For the optional search from scratch, the Linux accelerator requires a C++17
compiler and LP64 liblapack.so.3. Tiny numerical differences between SciPy
versions may lead to different search endpoints. This command runs the complete
evaluation after the search.

    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/validate_mivm_v8.py --refit --workers 3 --output results/mirror_group3_v8_new

To remake only the plots, point this command at a folder with `metrics.csv`
and `predictions.csv`.

    python scripts/plot_mivm_v8.py results/mirror_group3_v8

## Definitions

- The six metal feeds are 0.01, 0.02, 0.10, 0.20, 1 and 2 mol/L. Each counts once.
  P018 uses the average of both readings, 33.985 µm and 1.4185. The ratio of
  metal to ammonia is 1 to 0.5. Flow is 70 mL/min and outlet time is 121 ms.
- The two response errors are absolute percentage errors against each observation.
  Joint MAPE gives equal weight to all six feeds and both responses. Signed errors
  in `predictions.csv` are positive for overprediction.
- For each retained subset the prior is the arithmetic mean of its V6 mirror
  outputs in the seven stored coordinates. Each width is the corresponding
  upper bound minus lower bound from `scripts/mivm_focused_bounds.yml`.
  The regularized objective is the sum of squared log prediction ratios plus
  λ times the sum of squared distances to the prior divided by squared widths.
  The three start vectors are the retained mean, the lowest retained feed's
  vector and the highest retained feed's vector. The converged start with
  the lowest penalized training cost in the accelerated screen supplies the
  candidate. All final predictions and cross-validation scores use Python solves.
- For spread s, equal volumes follow the same seven parameters at factors
  1−s and 1+s times the course micromixing rate. The baseline uses one run
  with factor 1. These factors multiply only the feed exchange term in the PBM.
  The two histories do not exchange particles. Average the six bulk number
  moments at the outlet first, then compute d43 and the V5 lognormal span
  from m0, m3 and m4. Averaging spans or diameters would give different results.
  A pooled lognormal is an approximation that can hide multiple particle modes.
- The alternative mixing rates and equal volume fractions are hypotheses.
  The project supplies a single CFD history and no measured distribution of rates.
  The mean rate factor of one does not imply the same mean conversion.
  The slowest trajectory at spread 0.6 leaves about 0.096% of the inlet volume
  unmixed under the feed exchange equations. A preliminary spread of 0.8 left
  about 3.93% unmixed in its slow trajectory, so it was excluded from this grid.
  This cutoff is an exploratory modeling choice.
- See the supplied Para et al. (2022), *Chemical Engineering Science* 254,
  117634, equations 2–4 for micromixing and section 2.5 for the population balance.
  See `SPAN_GROUP3.md` for the lognormal reconstruction. The two-rate extension
  is specific to this experiment with the code.

## Reading the files

- `v6_mean` is the network mean. `v7_fit` and `v7_log` use the earlier relative
  and logarithmic rankings recorded in the V7 archive. `s60_mean` tests just
  the mixing change on the original mean. `s60_fit` and `s60_log` are single-start,
  unpenalized diagnostics with a smooth absolute relative loss and a squared
  logarithmic loss respectively. Neither is used in the nested search.
- The six regularized methods combine spreads of 0, 0.5 and 0.6 with λ of 1
  or 4. For example, `s60_r4` uses factors 0.4 and 1.6 with λ of 4. Apply the
  `spread` field together with each vector in `common_vectors.csv`. The basic
  single-rate validator would ignore this field.
- In `metrics.csv` and `predictions.csv`, `fit` uses all six measurements for
  calibration. For each `held_out` prediction, both the measurement and the
  corresponding neural vector are excluded from the fit. Each held-out row
  therefore uses a separate common vector fitted on the five remaining cases.
- In `nested`, the full-data choice uses the six ordinary held-out scores. For
  the outer prediction at A, each configuration is ranked on the other five
  cases. Its prediction at B uses a fit that excluded A and B. The winner by
  inner joint MAPE is refitted on all five retained cases and evaluated at A.
  Each four-case fit can serve two inner predictions. `inner_scores.csv`
  lists the choice for each outer case. `inner_runs.csv` contains all attempts
  summarized per prediction. If the PBM reaches its evaluation limit, the
  inner run retries at tighter tolerance. An incomplete configuration cannot
  win that fold. Outer failures stop the program.
- `branches.csv` contains the separate moments, outlet observables and metal
  balance checks. `strict.csv` repeats the six-case and outer predictions at
  relative tolerance 1e-9 instead of 1e-8. A change above 0.1% stops the run.
  `search.csv`, `selected_starts.csv` and `summary.json` track reproducibility.
- The six measurements informed the earlier bounds and the exploration that led
  to this grid. The frozen mirror model and bounds persist in every fold.
  These small-sample comparisons measure sensitivity within one series.
  Independent evaluation would require new experiments.

## Optional span sensitivity check

    python scripts/check_mivm_span_v8.py results/mirror_group3_v8

This postprocessing step requires only the saved branches and predictions.
It leaves the rankings and official V5 reconstruction intact. For each branch,
it reconstructs a lognormal distribution consistent with m0, m3 and m4.
The log-mean of the volume distribution equals ln(d43) minus half its log
variance. Each volume CDF receives a weight proportional to its branch's
outlet volume share times m3. Inverting the weighted CDF gives d10, d50
and d90. The two output files, `span_sensitivity.csv` and
`span_sensitivity_metrics.csv`, show how the span changes if a single pooled
lognormal hides multiple modes. The diagnostic uses the same fitted parameters
with no further optimization.

## Archived run checks

- The six-case choice from the regularized grid was `s60_r4`. Its two factors
  are assumed, so retain `s00_r4` as a comparison under the original physics.
- Two inner predictions for P021 reached the 12,000-evaluation limit twice
  after both P018 and P021 were excluded. The affected methods, `s00_r1`
  and `s50_r1`, were ineligible when selecting a recipe for outer case P018.
  All six outer predictions succeeded. A missing inner prediction has no score.
- Replay and nested selection can be checked without repeating any neural training.
  The original 2,000-set data and neural weights are not required for these checks.
