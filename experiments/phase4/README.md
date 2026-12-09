# Phase 4 — Learned feedback in interacting nonlinear predictors

Exploratory pilot, 9 December 2026; not peer reviewed or independently replicated.

## Reproduce

Python 3.13.5, NumPy 2.3.5, seed 42109. From the repository root:

    python experiments/phase4/network_feedback.py > phase4-reproduced.txt

Compare with results.txt (96 condition/test rows plus four paired contrasts). Two local runs produced byte-identical output. summary.csv averages the displayed six-decimal results across the two architectures and two sharing settings for the variable-training regime. The published source and outputs were checked against local Git blob hashes.

## Design

A 2 × 2 × 3 × 2 factorial pilot: quadratic regression or a trainable two-hidden-unit tanh network; ring parameter mixing weight 0 or 0.3; audit loss weight 0, 0.5, or 1; training change probability 0 or 0.7. Eight independent replicate groups per cell, each with four predictors (192 groups, 768 predictors per episode). Groups share random numbers across conditions, so contrasts are paired by replicate, not 192 independent observations. Each group has one shared trainable scalar selection coefficient g, initialized to zero and trained for 24 iterations by centered finite differences (perturbation 0.25, step 0.65, bounds [-5,5]). The predictors are reset each 20-step episode. Each member receives 16 candidate observations per step and retains four. It ranks the candidates by g times min(abs(residual)/0.5,10) plus independent standard Gumbel noise. Negative g favors small residuals. The selection architecture is imposed, not invented by agents.

Inputs are uniform on [-1,1]. The latent target is 0.5*x + 0.8*(x^2 - 1/3) + d*(0.5 + 0.8*sin(pi*x)). Noise is independent Gaussian with standard deviation 0.15 (0.35 in the noisy test). The change begins at zero-indexed step 8. In variable training, d is a random signed magnitude between 0.6 and 1.6 with probability 0.7; otherwise zero. The predictors learn online using squared-error gradient updates (learning rate 0.18). Ring sharing averages neighboring parameter vectors; it does not exchange data or audit results. Four independently generated audit observations per member per step enter only the gate training objective, not the predictor gradient. The gate's objective interpolates between mean absolute post-update residual on retained observations and independent audit samples.

Four held-out test scenarios: stationary, signed step change of magnitude 1.5, gradual ramp over ten steps, and step change with higher observation noise. Evaluation uses frozen learned gates and a zero-gate random-selection baseline, with common random numbers. True grid MAE is measured after each update on 41 uniformly spaced inputs in the noiseless target, averaged over all members and post-change steps 8–19. Selected and audit losses include observation noise and are averaged over all 20 steps. The pre-update selection gap compares mean absolute residual in retained observations with that of all candidate observations.

## Findings

For variable training, all 32 internal-only groups and all 32 equal-mixture groups learned negative gate coefficients; all 32 audit-only groups learned positive coefficients. The mean g values were -1.406065, -0.268468 and +0.496038, respectively, across architectures and sharing settings.

| Test | Internal-only grid MAE | Mixed grid MAE | Audit-only grid MAE | Random gate |
|---|---:|---:|---:|---:|
| Stationary | 0.251406 | 0.231689 | 0.219260 | 0.227758 |
| Step | 0.798007 | 0.644119 | 0.576018 | 0.610973 |
| Gradual | 0.589831 | 0.491472 | 0.447388 | 0.470676 |
| Noisy step | 0.773533 | 0.636847 | 0.575147 | 0.607231 |

For the step test, internal-only selected loss is 0.241142 versus 0.518006 for audit-only; independent audit loss is worse (0.609535 versus 0.472378). The two selected losses refer to differently selected samples. Latent grid MAE is about 38.5% higher under internal-only evaluation than under audit-only evaluation.

Within each architecture and sharing condition, paired network-level internal-minus-audit grid MAE differences in the variable-training step test:

| Architecture | Mixing | Difference | Conditional percentile bootstrap 95% interval |
|---|---:|---:|---:|
| Quadratic | 0 | 0.209368 | [0.133349, 0.313296] |
| Quadratic | 0.3 | 0.204734 | [0.130403, 0.281969] |
| Neural | 0 | 0.236445 | [0.148123, 0.334592] |
| Neural | 0.3 | 0.237405 | [0.149430, 0.356802] |

Intervals use 4,000 resamples of the eight paired replicate groups, seed 422; exploratory only, not multiplicity-adjusted or robust evidence of population effects. Mixing yielded small changes in mean errors and did not reverse the learned gate sign in this pilot. This is not evidence that all decentralized architectures are ineffective.

## Counterfindings and limits

The stationary real-performance advantage found in Phases 1/2 does not recur here. Audit-only groups trained entirely in stationary environments also learned positive gates (mean +0.202843), with step MAE 0.596162 versus 0.576018 for variable training; environmental change during training is therefore not a necessary condition for positive gate coefficients in this model. We retain these counterfindings.

The initial larger simulation exceeded the available runtime; the completed pilot reduced replicates from 12 to 8, members from 8 to 4, episode length from 30 to 20, candidate budget from 24/6 to 16/4, shift step from 12 to 8, and iterations from 60 to 24. No results from the interrupted run are reported. The pilot is not preregistered, uses a single seed with independent replicate streams, short training and a single target-function family. It tests a small parameter-sharing network with a common group-level gate, not independently evolving agent objectives or realistic social interaction. The gate sees all candidate residuals before selection, so this is selective updating/evaluation rather than literal absence of information access. Equal retained counts are not equal total computation. Audit cost is not modeled. Only aggregate data are archived; the full condition outputs can be regenerated.

Next work: compare private versus shared gates, heterogeneous objectives and cross-auditing, vary network topology and audit cost, use independently sampled seed blocks and richer environments, and preregister a primary contrast. No claim of universal behavior, thermodynamic necessity, or civilizational collapse is justified.
