# Phase 3 — Learning a continuous observation-selection gate

Exploratory synthetic experiment; 2026-12-09. Not peer reviewed.

## Reproduction

From repository root, using Python 3.13.5 and NumPy 2.3.5 (see requirements.txt):

    python experiments/phase3/learned_gate.py

Compare stdout with results.txt. Two local runs matched byte-for-byte. All code and output are included. Seeds are 32101, 32102, 32103.

## Method

There is no discrete menu of selection policies. The scalar estimator starts at zero each episode. For each candidate observation, calculate signed residual r = y - m and z = clip(r/0.5,-10,10). The ranking score is a*z + b*abs(z) + independent standard Gumbel jitter. Select the eight highest-scoring candidates out of 32. The estimator adds 0.25 times their mean residual. Thus the two learnable coefficients a and b control a continuous family of randomized ranking policies. A negative b with a near zero favors observations near the current estimate; positive b favors larger residuals. The ranker and residual features themselves are designed by the experimenter, not independently invented by the learner.

Each learner starts with a=b=0. Train by simultaneous perturbation stochastic approximation with independent random Rademacher directions, perturbation scale 0.2, step size 0.35 and coefficient bounds [-5,5]. Two counterfactual 40-step trajectories per iteration share the same environment/noise/jitter. The objective is the weighted sum of post-update mean absolute selected residual and post-update residual on eight independent audit observations. Audit observations never update the estimator. The latent simulated state is not used as a training target.

There are 48 learners per condition per seed (144 per condition; 576 total), 100 training iterations each. Conditions: internal-only, equal mixed loss, audit-only, audit-only trained exclusively in stationary environments. In the first three conditions the state is stationary in half the episodes and otherwise changes at step 15 by a signed magnitude sampled uniformly from 0.5 to 2.5. Observation noise standard deviation is 0.5. Training trajectories differ between learners/conditions. Evaluation uses fixed learned coefficients and paired common random numbers across conditions. Zero-coefficient random ranking is an additional baseline. Five held-out tests: stationary, step 2, step 4, gradual change to 2 over 12 steps, and step 2 with noise SD 1.0. External MAE is mean absolute latent-state error after the update over steps 15–39; selection gap is mean selected pre-update absolute residual minus mean pre-update absolute residual over all candidates. Selected and audit residuals include observation noise and are averaged over all 40 steps.

## Findings

| Condition | Mean magnitude coefficient | Fraction negative | Step-2 external MAE |
|---|---:|---:|---:|
| Internal-only | -2.4689 | 100% | 0.568814 |
| Mixed | -1.4459 | 100% | 0.460568 |
| Audit-only | 0.4184 | 0% | 0.224498 |
| Audit-only, stationary training | 0.0186 | 42.36% | 0.261604 |
| Random | 0 | 0% | 0.263116 |

In step-2 testing, the internal-only selected residual is 0.265500, versus 0.529916 for audit-only, whereas the independent audit residual is worse (0.575467 vs 0.464239). The paired external MAE difference is 0.344316 (trajectory-level percentile bootstrap 95% interval [0.335060, 0.353280]; 3000 resamples, seed 42). This interval is conditional on the simulator and trained learners, not a population-level confidence interval across architectures or real systems. The negative magnitude coefficient by itself does not imply suppression for every possible residual sign; the mean signed coefficients are near zero.

Importantly, the stationary test reverses the benefit found in Phase 1/2: internal-only has external MAE 0.070767, worse than random (0.055007). Thus selection can reduce the measured loss even without improving actual stationary performance. Audit-only trained in stationary environments has only a small positive mean coefficient and step-2 performance close to random. This suggests environmental variation during training matters, but it does not establish a universal necessity for shocks or an exact audit threshold.

## Scope and next tests

The reward directly depends on observations selected by the ranker, making the incentive for selection transparent. This is a controlled illustration of proxy optimization/selection bias, not evidence of intent, consciousness, universal spontaneous isolation or civilizational collapse. The architecture, features, selection budget, optimizer, clipping bounds and training distribution are all imposed. Equal retained sample counts do not imply matched computational cost or information access cost (all candidate residuals are inspected before ranking). Tests use the same scalar Gaussian environment family, with no independent replication or preregistration. Phase 3 reports aggregate outputs, not raw trajectory logs. Further work should vary observation distributions, costs, feature sets, auditing noise and frequency, train/test shift probabilities, and compare against reward-independent controls and more complex predictors. Report negative results.
