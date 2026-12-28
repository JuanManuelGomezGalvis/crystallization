# Group 3 · V9 controlled dataset-size study

## Results from the completed 2,000 vs 4,000 study

The six training runs share the same 300 validation and 300 test IDs. Each
uses an additional full-data refit for the experimental reconstruction. The
first 12,000 rows of the expanded CSV match the V6 archive byte for byte.
Of 4,328 attempts, 4,000 passed all six cases (24,000 simulations). The other
328 attempts failed at P018 (97) or P021 (231). The accepted data are therefore
conditional on numerical success throughout this concentration series.

| Error, mean ± sample SD across three seeds (%) | 2,000 | 4,000 | Change (pp) |
|---|---:|---:|---:|
| Synthetic test MAE / parameter range | 20.34 ± 0.04 | 20.14 ± 0.04 | -0.20 |
| Synthetic test MAE after averaging six estimates | 19.01 ± 0.10 | 18.82 ± 0.07 | -0.19 |
| Refit PBM diameter MAPE | 41.49 ± 2.50 | 43.39 ± 2.53 | +1.90 |
| Refit PBM span MAPE | 22.82 ± 0.12 | 22.43 ± 0.41 | -0.39 |
| Refit PBM joint MAPE | 32.15 ± 1.23 | 32.91 ± 1.06 | +0.76 |

The synthetic score averages absolute errors for seven parameters divided
by their respective widths in the stored log coordinates. All three seeds
improved. Averaged over seeds, 185 of 300 test groups improved. The paired
95% bootstrap interval for the change is -0.28 to -0.12 percentage points
(10,000 resamples of the 300 kinetic IDs with the trained networks fixed).
This interval describes variation across synthetic test sets only.

The physical score weights diameter and span equally and gives each of six
feeds equal weight. Only seed 2027 reduced the joint error. The larger
dataset helped recover simulated parameters slightly, with no consistent
improvement in the six experiments. The mean diameter for P018 rose from
43.87 to 49.83 µm against 33.985 µm measured. For P021, it moved closer to
the measurement of 102.78 µm, from 75.03 to 81.65 µm.

### Which kinetic vector goes into the PBM?

| Reconstruction | 2,000 joint MAPE | 4,000 joint MAPE |
|---|---:|---:|
| Separate vector inferred from each observation | 9.19% | 7.29% |
| Mean of the six inferred vectors | 32.15% | 32.91% |
| Mean of the other five for each omitted case | 38.11% | 38.89% |

The first row feeds the target measurement into the inverse network and
uses a different vector for each observation. It measures reconstruction
only. The second is the shared-vector course procedure. Averaging the
coordinates does not minimize error through a nonlinear PBM. At P004 the
4,000-set mean predictions are 28.02 µm with individual vectors and 8.97 µm
with the shared vector, against 29.04 µm observed. The third row excludes
each observation from the average. The six cases informed the original
sampling domain, so independent experimental validation still requires new
measurements. The comparison motivates testing a single vector inferred
jointly from all conditions before further increasing the training size.

[Summary tables](data/mivm_group3_v9/) include [paired errors](data/mivm_group3_v9/paired_metrics.csv),
[seed results](data/mivm_group3_v9/metrics_by_seed.csv) and
[results by case and method](data/mivm_group3_v9/reconstruction_by_case.csv).
In the latter, each prediction and each absolute error is averaged across
seeds separately. The identifiers are `individual`, `mean` and `omit_one` in
table order. The extra `mean_strict` in `pbm_by_seed.csv` repeats the shared
vector at rtol 1e-9. Its largest relative change was below 0.00001%.
The trained models, full data, checkpoint and run histories stay outside Git.

## Objective and controls

Hold V6's physical model, seven kinetic ranges, corrected Para (2022)
span, six conditions, features, six hidden widths
(256,96,192,224,144,192), Adam learning rate 0.0005, batch size 60 and
MAE training objective fixed. Do not select architecture or sample size
using test observations.

The original V6 split has 1,400 train, 300 validation and 300 test kinetic
sets. The archived IDs and reference settings are included. Keep the 300
validation and 300 test sets fixed as additional independent kinetic
vectors enter the training set.

| Total accepted sets | Rows | Train sets | Validation sets | Test sets |
|---:|---:|---:|---:|---:|
| 2,000 | 12,000 | 1,400 | 300 | 300 |
| 4,000 | 24,000 | 3,400 | 300 | 300 |

Each run is retrained from scratch, using early stopping driven solely by
validation loss. Report the mean and standard deviation across seeds
2027, 2028 and 2029. Input and output scaling uses training sets only.
The train/validation/test assignment is at the set level, not the row
level. Test error measures only synthetic PBM inversion, not independent
experimental validity. The six measured conditions informed the prior
bounds and are reconstruction checks. An optional full-data refit is
separated from the holdout scores.

## Optional generation from a V6 checkpoint

Skip this section if you have the completed CSV. If your directory is
`results/mivm_para_v9_resume`, use that path in the commands below.

If the original 2,000-set directory and its checkpoint are available,
copy the entire directory (including checkpoint) to an independent V9
directory while the original generator is stopped. Keep the original
dataset CSV as an untouched reference.

    cp -a results/mivm_para_full results/mivm_para_v9
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/generate_mivm_dataset.py --target 4000 --max-attempts 6000 --workers 4 --seed 418 --bounds scripts/mivm_focused_bounds.yml --output results/mivm_para_v9

The generator rejects mismatches in seed, bounds, model fingerprint and
numerical settings. Do not bypass these protections. It retains all
accepted sets and does not repeat completed candidate IDs. The CSV is
exported when generation exits; SQLite commits every completed attempt.
To continue from a smaller compatible checkpoint, point the generator
at a copy of that directory. If no compatible checkpoint exists, start
from an empty directory using the same settings. Regeneration is slow.
Different numerical software can alter rejected/accepted candidates;
V9 explicitly checks the first 2,000 accepted IDs against the archived
V6 split and verifies the archived 300 test kinetic vectors by hash.
This is not a byte-for-byte proof of original features after regeneration:
the original full CSV is required for that stronger check. Solver
elapsed times are intentionally not compared.

## Check, train and evaluate

With the original CSV retained separately, run:

    python scripts/study_mivm_dataset_size.py --dataset results/mivm_para_v9/mivm_dataset.csv --original-dataset results/mivm_para_full/mivm_dataset.csv --sizes 2000 4000 --check-only

Omit the --original-dataset argument only if that file is unavailable.
The fixed split and archived test-target checks remain mandatory.

    python scripts/study_mivm_dataset_size.py --dataset results/mivm_para_v9/mivm_dataset.csv --original-dataset results/mivm_para_full/mivm_dataset.csv --sizes 2000 4000 --refit --output results/mirror_group3_v9

For a quicker initial comparison use --seeds 2027, but regard it as a
single-seed result. The default three seeds and 300 maximum epochs with
patience 25 are recommended. To resume an interrupted identical run
repeat its command with --resume; completed model runs are retained.
Incomplete temporary runs are not used in the analysis.

The main outputs are learning_curve.csv, learning_curve_grouped.csv and
learning_curve.png. Each stage/seed contains per-parameter test MAE
normalized by parameter range, test predictions and a portable Keras
model. It also reports normalized MAE of the six-case mean kinetic
vector, experimental diameter/span MAPEs after exact PBM replay, and
the normalized spread of experimental kinetic predictions. Experimental
checks using the holdout model and the optional full-data refit are
stored separately. The test/prediction data must never be used to
select the architecture or change the holdout.

Compare the paired 2,000 vs 4,000 results across the same three seeds,
using validation and held-out synthetic errors (and separately the
experimental reconstruction error). The archived V6 20.32% normalized
test MAE and 33.41% joint experimental MAPE serve as context; the paired
V9 baseline is the primary comparison. More data cannot uniquely invert
three inputs into seven kinetic unknowns or correct PBM model-form error.

## Reproduce the paired analysis

Run from the root of this branch. The analysis accepts either a single
output folder from the default three-seed command or a folder with
`seed_2027`, `seed_2028` and `seed_2029` subfolders. Supply both datasets
and use `--refit` when training. Use a fresh directory for `--out`.

    python scripts/check_mivm_v9_models.py --dataset results/mivm_para_v9/mivm_dataset.csv --runs results/mirror_group3_v9
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/compare_mivm_v9.py --runs results/mirror_group3_v9 --out results/mirror_group3_v9_analysis --workers 4

The verification script reloads the 12 models and checks the archived
experimental and holdout predictions. The comparison script validates
the held-out targets, selected epochs and reported metrics. It also
runs 108 extra PBM solves for the three diagnostic variants. Each refit
uses the training seed plus one, following V6. The archived run used
Python 3.12.16 on CPU, TensorFlow 2.22.1, Keras 3.16.0, NumPy 2.5.5,
pandas 2.2.3, SciPy 1.17.0, Matplotlib 3.10.8 and PyYAML 6.0.3.
Keep the original CSV bytes for the V6 archive verification.

## Tests

    python -m unittest discover -s scripts -p 'test_*.py'
    python scripts/test_compare_mivm_v9.py

    python scripts/test_study_mivm_dataset_size.py

A short smoke test on the 96-set pilot used 48 and 96 sets, the same
7 validation and 7 test groups, one random seed and only 8 epochs.
Both neural training and physical replay completed. Its errors are
not evidence for the 2,000-versus-4,000 study.
