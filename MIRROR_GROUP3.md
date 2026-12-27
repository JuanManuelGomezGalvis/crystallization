# Group 3 · MIVM inverse model

This is a pilot for the 70 mL/min series, with a metal to ammonia ratio of
1 to 0.5 and residence time 121 ms. It depends on the corrected PBM and
the v3 search scripts and v5 span reconstruction. The original course mirror_model.py stays unchanged.

## Run from the repository root

Use the project's Python environment with TensorFlow, Keras 3, NumPy,
pandas, SciPy, matplotlib and PyYAML. The CPU run used Python 3.12,
TensorFlow 2.22.1 and Keras 3.16.0. Hardware and library versions can
affect the stopping epoch.

```bash
source .venv/bin/activate
python scripts/test_mivm.py
python scripts/test_mivm_mirror.py
python scripts/train_mivm_mirror.py
```

The default dataset is data/mivm_group3_pilot_v5.csv, generated with seed
418 and the focused bounds. It contains six cases per kinetic set, with
all six outlet moments and two separate span estimates. Training uses
span_para_2022 (number moments m0, m3 and m4), as specified in the
supplementary material of Para et al. (2022), sec. 3. The span_lognormal
column retains the previous volume-moment closure (m3, m4, m5) for
diagnostics only. See SPAN_GROUP3.md for the derivation and limitations.

The v3 dataset is historical; do not concatenate it with v5 or reuse its
trained model. The first 24 sets of v5 repeat the v3 sample IDs and
kinetics. Neither screening results nor experimental rows are training data.

Outputs go to results/mirror_group3_v5. Choose a new directory for another run.
For a larger dataset produced by the same generator, supply that dataset
and the matching bounds explicitly. For example, if the files exist:

```bash
python scripts/train_mivm_mirror.py --dataset results/larger/mivm_dataset.csv --bounds scripts/mivm_focused_bounds.yml --output results/mirror_group3_larger
```

Use --skip-pbm to train without the final six PBM solves. To repeat only the
PBM comparison on the saved mean set, from the repository root run

```bash
python scripts/validate_mivm_search.py --input results/mirror_group3_v5/mean_set.csv --workers 3 --output results/mirror_group3_v5/recheck.csv
```

## Load the inference model

Change the path below if using the model from the results archive.
The model includes input scaling and the inverse transformation of outputs.
Use the base-10 logarithm of diameter in micrometres, dimensionless span
and metal feed in mol/L, in that exact order. The example uses P004.

```python
import keras
import numpy as np

model = keras.models.load_model("results/mirror_group3_v5/mirror_group3.keras", compile=False)
x = np.array([[np.log10(29.04), 1.115, 0.01]], dtype="float32")
print(model(x, training=False).numpy())
```

The seven outputs are k1, B1, k2, B2, kg, CT and Ap in the PBM's configured
coordinates. B1 and B2 are natural logarithms. The remaining five are base-10
logarithms. Pass them directly to simulate. Do not take their logarithm again.

## What to inspect

- summary.json records the seed, software versions, feature order, file hash,
  training budget, errors and extrapolation flags.
- splits.csv and held_out_predictions.csv document six grouped folds. Each
  test set is excluded from that fold's training, scaling and epoch selection.
  For 96 sets there are 64 train, 16 validation and 16 test sets per fold.
- metrics.csv compares the network with the per-parameter training median.
  MAE is in the PBM coordinates. The normalized errors divide each MAE by the
  configured range width before averaging over the seven parameters.
  mean_set_mae averages the six predictions for a set before computing error.
- history.csv and diagnostics.png show early stopping. The dense ReLU widths
  are 176, 240, 64, 64, 64, 64 with linear output. The pilot uses Adam,
  learning rate 0.001, MAE and batch size 60. The model refit uses all
  simulated sets for the rounded median of the selected epochs. Its own
  history is in refit_history.csv. No hyperparameter search was performed.
- experimental_predictions.csv lists all six predictions and marginal range
  checks. The group mean and sample standard deviation in statistics.csv
  are computed over the six log-coordinate predictions, with equal weights.
  P018 uses the arithmetic mean of the two experimental replicates per metric.
  No extrapolation is clipped. Check theta_outside before using a single row.
- mean_set.csv is the input to the six PBM solves. pbm_validation.csv and
  group3_pbm.png compare outlet predictions with the experiments. These are
  reconstruction errors on data used for identification. The sampling bounds
  were also informed by these observations. Independent experimental validation
  would require additional measurements.

The updated reconstruction improves coverage but does not guarantee a
unique inverse or a physical fit at all six conditions. Inspect the joint
coverage and PBM re-simulation before generating the final dataset.
The course target is 2,000 retained sets (12,000 simulations).
