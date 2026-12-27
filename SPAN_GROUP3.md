# Group 3 · PSD reconstruction revision (v5)

## Source and equation

The course seminar (slide 9) defines the volume PSD metrics as
d43=m4/m3 and span=(d90-d10)/d50. In Para et al., Chemical Engineering
Science 254 (2022), 117634, the supplementary material, section 3,
equations (2) and (3), specifies a lognormal number PSD reconstructed
from moments of order 3 and 4 (and its normalization m0).

Source: https://doi.org/10.1016/j.ces.2022.117634
Supplement: https://ars.els-cdn.com/content/image/1-s2.0-S0009250922002184-mmc1.pdf

Let n(L) be the number PSD, with moments mk=integral L^k n(L) dL.
For a lognormal, ln(mk/m0)=k*mu+(k^2/2)*sigma^2.
Taking orders 3 and 4 gives

    sigma^2 = (ln(m4/m3) - ln(m3/m0)/3)/2
    mu = ln(m3/m0)/3 - 1.5*sigma^2

The volume PSD is proportional to L^3 n(L), so its location is
mu_v=mu+3*sigma^2, and its log-variance remains sigma^2. Therefore

    d_p = exp(mu_v + sigma*Phi_inverse(p))
    span = 2*sinh(Phi_inverse(0.9)*sigma)
    d43 = m4/m3

The old closure matched the mean and variance of the volume PSD using
m3,m4,m5, giving sigma_old^2=ln(m5*m3/m4^2). The two estimates agree only
for a true lognormal (or special moment relationships). The v5
reconstruction does not necessarily preserve m5; the old variance-based
quantile bound remains a useful separate diagnostic but is not a bound
on this alternative lognormal, which can have a different variance.
No multiplicative span correction was fitted to the experiments.

## Workflow

The PBM ODE, metal balance and residence time are unchanged. Both spans and
all six outlet moments are exported. New training requires span_para_2022
and checks its consistency with the moments; old data and old neural-network
weights are incompatible. The checkpoint fingerprint prevents resuming old
runs with a changed model. Use a fresh directory, or the same v5 directory
with unchanged settings to increase the target.

    python scripts/test_mivm.py
    python scripts/test_mivm_mirror.py
    python scripts/check_mivm_coverage.py data/mivm_group3_pilot_v5.csv --output results/span_v5_coverage.csv
    python scripts/validate_mivm_search.py --input scripts/mivm_span_candidates.csv --workers 4 --output results/span_v5_candidates.csv
    python scripts/train_mivm_mirror.py --output results/mirror_group3_v5

For a final full dataset, subject to physical review of
the bounds and the remaining mismatch, the command is:

    python scripts/generate_mivm_dataset.py --bounds scripts/mivm_focused_bounds.yml --target 2000 --max-attempts 3000 --seed 418 --workers 4 --output results/mivm_para_full

Do not concatenate the pilot into a full run with the same seed. The first
96 retained sets are already repeated within it. Keep data and checkpoints
separate from any old-closure runs.

## Scientific status

The supplementary material also describes kinetic fitting against diameter
only, excluding the 2 M concentration and comparing with the end of
precipitation, not necessarily the mixer outlet. The course instead asks
for outlet d43 and span at all six assigned conditions. The calculations
here keep the course conditions rather than silently changing the time
or excluding P021. The paper discusses underprediction of polydispersity
under a plug-flow approximation. A remaining disagreement may be model
form rather than a neural-network issue.

The kinetic screening and joint fit use the same experimental points and
are exploratory, not independent validation. The wide candidate is outside
the focused training box and is not a recommended parameter set. Matching
the marginal diameter and span ranges does not prove joint coverage or
that one kinetic vector will reproduce all six experiments. The 20%
threshold is a descriptive diagnostic, not a course acceptance criterion.
A neural network estimates an inverse from three features to seven
parameters; uniqueness and good generalization are not guaranteed.

## Results of the v5 trial

The paired 24-set replay exactly reproduced the old stored diameter and
legacy span values. With the new formula, five of six measured spans are
in the marginal range of that small replay. Extending the same seeded run
to 96 complete sets took 104 attempts (8 rejected). All six measured
diameters and spans are in the corresponding marginal ranges. The counts
of individual sets meeting a 20% relative-error threshold on both
responses for each condition (averaging P018 replicates) are 4, 4, 3, 7, 6,
and 1, respectively. No claim is made that the same set fits all six.

A screening test used 512 Sobol draws from the exploratory bounds, 512
from the focused bounds, and 20 earlier candidates. The existing
approximate C++ screening solver was used only to select candidates,
then the selected candidates were recomputed with the Python PBM at
rtol=1e-8. The wider optimization additionally explored
[20,32], [5.3,8.4], [8,17], [1.5,5], [-7.3,-4.5], [-2,2], [1,6] in
the stored kinetic coordinates. These are exploratory ranges, not
established physical limits.

The main Para joint candidate had diameter MAPE 16.03% and span MAPE
23.81% (legacy span MAPE at the same parameters was 49.39%). The wide
candidate had 15.41% and 23.29%, respectively, and still underpredicted
the span at P021 by 43.77%. These are in-sample optimization diagnostics,
not neural-network results or proof of a physical fit.

The unchanged network architecture was also tested on the 96-set pilot
with six group-wise cross-validation folds. The normalized parameter
MAE was 23.34% of the configured range, versus 24.31% for the median
baseline. No experimental feature was outside the marginal simulation
ranges. Resimulating the mean inferred parameters resulted in diameter
MAPE 37.46% and span MAPE 28.47%. These are pilot results; the network
requires more data, tuning and further validation. No hyperparameter
search has been performed. The saved training dataset is identical to
the repository CSV except for CRLF versus LF line endings.
