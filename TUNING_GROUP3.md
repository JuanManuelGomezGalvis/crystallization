# Group 3 · KerasTuner and final inverse model (v6)

The project seminar (slides 13–14) specifies one kinetic vector per
condition, averaging the six vectors and testing that mean in the PBM.
The inverse map has three inputs, six ReLU hidden layers and seven linear
outputs. The new script preserves this structure and the corrected
Para (2022) span from v5. It does not change the PBM, bounds, generator,
checkpoint fingerprint, input data or existing pilot trainer.

## Commands (after the PBM generation has finished)

Use the existing project environment. KerasTuner 1.4.8 and TensorBoard
are needed for the search. If they are missing, install them in that
environment after dataset generation, not while the PBM job is running:

    python -m pip install keras-tuner==1.4.8 tensorboard==2.22.0
    python scripts/test_mivm_tuner.py

Check the full dataset, without importing TensorFlow or starting training:

    python scripts/tune_mivm_mirror.py --dataset results/mivm_para_full/mivm_dataset.csv --require-sets 2000 --check-only

The data reader requires all six outlet moments and the corrected
span_para_2022 column, recomputes diameter/span, checks metal balance,
concentrations, residence time, kinetic bounds and identifiers, rejects
duplicates, and verifies that each kinetic set has all six conditions.
A required count of 2000 prevents inadvertently training on an
interrupted/partial export.

Run the full tuning and train the final model:

    python scripts/tune_mivm_mirror.py --dataset results/mivm_para_full/mivm_dataset.csv --require-sets 2000 --output results/mirror_group3_tuned

To test the pipeline with the supplied 96-set pilot, use:

    python scripts/tune_mivm_mirror.py --require-sets 96 --search-epochs 9 --fit-epochs 80 --patience 12 --top 2 --output results/mirror_group3_tuner_pilot

Use a fresh output directory for each independent run. To resume an
interrupted tuning run, repeat the exact original command including all
its arguments, adding --resume (no changes to input hashes, scripts,
settings or software versions). The Hyperband trials reload; later
shortlist fitting and refitting can restart. A completed run is not
overwritten. The search may be computationally expensive on a CPU.
--search-epochs, --fit-epochs and --iterations control the budgets.
--skip-pbm skips only the final experimental PBM replay.

## Method

1. Split independent kinetic vectors (not individual simulations) into
   approximately 70% training, 15% validation, 15% test, using seed 2026.
   For 2000 sets, this is 1400/300/300 sets or 8400/1800/1800 rows.
2. Fit input and target min-max transforms on training sets only.
   Inputs: log10(volume mean diameter in micrometres), corrected span,
   metal concentration in mol/L. Outputs: the seven PBM parameters in
   their existing model coordinates (k1, B1, k2, B2, kg, CT, Ap).
3. Hyperband searches six independent widths (16–256, step 16) and the
   learning-rate choices of the course example (0.1, 0.01, 0.001,
   0.0005, 0.0001, 0.00001). Six hidden ReLU layers, normal initializer,
   linear output, Adam, mean absolute error, batch size 60. The default
   search budget is 81 epochs per full-resource trial, factor 3, one
   iteration. All search decisions use validation loss only.
4. Retrain the best two distinct completed configurations and the
   original course width vector [176,240,64,64,64,64] with the same
   fitting budget (300 epochs max, early stopping patience 25).
   Select the configuration with the lowest retrained validation MAE,
   even if the original architecture wins. The selected model, best
   tuned model and original architecture are evaluated on the independent
   test set only after selection; the training median is a naive baseline.
5. Freeze the selected architecture and validation-selected epoch count.
   Refit from scratch on all simulated sets, fitting the transforms on
   those sets. Holdout metrics describe the model trained without test
   sets, not this final refit.
6. Apply the refitted model to each of the six Group 3 experimental
   conditions, report six kinetic predictions and their mean and sample
   standard deviation in PBM coordinates. Check input ranges and inferred
   parameter bounds; no hidden clipping. Run the PBM with the mean
   parameters and compare diameter and span with the experiments. These
   are reconstruction checks on the identification conditions, not
   independent experimental validation. Seven unknowns cannot generally
   be uniquely recovered from three features.

## Outputs

- run_config.json: dataset/code/bounds SHA256, versions, split and settings.
- splits.csv: one role per independent kinetic set.
- hyperband_trials.csv and tuner/: search hyperparameters, scores and
  resumable KerasTuner state.
- candidate_scores.csv and candidate_history.csv: equal-budget comparison.
- test_metrics.csv: per-parameter MAE in PBM coordinates, and MAE divided
  by the configured parameter range (percent), not percentage error of the
  physical rate constants.
- test_predictions.csv and tuning_diagnostics.png: held-out diagnostics.
- holdout_model.keras: selected model trained without test sets.
- mirror_group3.keras: final inference model refitted on all sets; includes
  input and output transforms.
- experimental_predictions.csv, statistics.csv, mean_set.csv,
  pbm_validation.csv, group3_pbm.png: experimental inversion and PBM check.
- summary.json: selected hyperparameters, independent test scores, range
  flags, final PBM errors or replay failure.

The 96-set pilot is for software verification, not a basis for fixing
hyperparameters permanently. Run the tuning again with the full dataset.
