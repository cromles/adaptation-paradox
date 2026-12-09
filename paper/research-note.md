# The Adaptation Paradox: Selective Feedback and Loss of External Calibration

Working research note, version 0.1 — 9 December 2026. Not peer reviewed.

## Abstract

Internal performance measurements can improve when an adaptive system restricts its observations, even while its externally evaluated performance worsens. We investigate this possibility with four scalar online estimators in a controlled synthetic environment. An estimator selecting observations closest to its current prediction performs better than an equal-sample random control under stationary conditions, but adapts more slowly after a step change. The experiment illustrates a conditional trade-off, not a universal law of optimization or an empirical explanation of societal collapse.

## 1. Research question and related work

When a system can influence the observations used to evaluate itself, can measured improvement become disconnected from improvement under an independently specified environment? Related mechanisms have been studied in cybernetics, organizational learning, self-confirming equilibria and machine learning. In particular, Denrell and March (2001) directly study adaptation as information restriction. We do not claim discovery of that general mechanism or established originality for the term adaptation paradox.

We use epistemic isolation as an operational term for reduced access to evidence capable of correcting a model. Filtering informative observations differs from mitigating an actual disturbance. Both may lower internally measured error, but their external consequences need not coincide.

## 2. Formal illustration

Let x be an external scalar state, m the estimate, e = x - m the true discrepancy, and q in [0,1] an attenuation factor. For a simplified update m_next = m + alpha*q*e and fixed x, q and alpha, the discrepancy after t steps is e_t = (1-alpha*q)^t e_0. At q=0 the measured discrepancy is zero while the true discrepancy remains unchanged. This is a separate illustrative model; the simulation below implements observation selection, not uniform attenuation.

An identifiability limit also follows from the triangle inequality: if two possible states a and b produce identical observation histories, any common scalar estimate m satisfies max(|a-m|, |b-m|) >= |a-b|/2. This is a worst-case bound, not a claim that every estimate is wrong.

## 3. Methods

The experiment uses 1,000 Monte Carlo trajectories per arm, 100 steps per trajectory, initial estimates zero, learning rate 0.25 and Gaussian observation noise with standard deviation 0.5. At step 40 (zero-indexed), the exogenous state changes from 0 to 2. Each step supplies 128 external observations. Arms A, B and D share the same external observations within each trajectory.

- A: uses all 128 external samples.
- B: uses the 32 samples with smallest absolute residual relative to its current estimate.
- C: uses 32 synthetic observations centered at its own estimate, independently of the external state.
- D: uses the first 32 IID external observations, equivalent to an unbiased random subset.

All update their estimate by adding 0.25 times the mean selected residual. External error is |x-m| before the update. Observed error is the mean absolute residual of the selected observations, including observation noise. These two metrics are not identical estimands. Post-change MAE averages external errors across steps 40–99. Recovery means five consecutive external errors strictly below 0.2; the recorded time is the first step of that window.

We also run a 4-by-4 sensitivity grid (change magnitudes 0.5, 1, 2, 4; retained fractions 0.125, 0.25, 0.5, 0.75), a stationary control (change zero), and a restoration condition in which B and C switch to unbiased external sampling at step 70. The grid includes the baseline condition and uses the same seed across conditions, so these are not independent experiments. The paired bootstrap resamples 1,000 trajectory-level B-minus-D MAE differences, with 3,000 resamples and percentile intervals. Seed 20261209 for simulations, 45 for bootstrap. Python 3.13.5; NumPy 2.3.5.

## 4. Results

| Arm | Post-change MAE | Final MAE | Recovery |
|---|---:|---:|---:|
| A | 0.1420 | 0.0135 | 100% |
| B | 0.5309 | 0.2722 | 0% |
| C | 1.9988 | 1.9980 | 0% |
| D | 0.1520 | 0.0272 | 100% |

B/D post-change MAE ratio is approximately 3.49. Paired difference is 0.378824; percentile bootstrap 95% interval [0.377836, 0.379790]. B exhibits higher post-change MAE than D in all 16 grid conditions. In the stationary condition, B has lower steps-40–99 MAE (0.0207) than D (0.0265), but not A (0.0132). At 20 steps after the change, B's selected-sample residual is 0.1327 versus A's 0.3999, while external errors are 0.4992 versus 0.0139. This contrast illustrates selection bias, not directly comparable error distributions. Restoring unbiased external sampling at step 70 reduces the final error of B and C to approximately 0.0273.

The complete console output and runnable source are included in the repository. A local rerun on the specified environment matched the archived output byte for byte.

## 5. Interpretation and limitations

Selection can stabilize an estimate against noise in a stationary environment, but a selection rule tied to an outdated estimate can slow learning after change. The result depends on the imposed policy, Gaussian observations, scalar estimator, initialization, fixed learning rate and finite time horizon. The full-sample arm has a different observation budget; B versus D is the matched-sample comparison, not necessarily a matched computational cost comparison. The bootstrap interval quantifies Monte Carlo variation under the specified model, not generalizability to real systems. The restoration result shows recovery in this model, not universal reversibility. We have not demonstrated spontaneous emergence of selective filtering, a thermodynamic necessity, a causal mechanism for derealization or civilization-level collapse.

Phases 2 and 3 extend the imposed-policy experiment to learned selection (see the evidence synthesis below). However, neither establishes that actual success itself causes the progressive loss of feedback.

## 6. Conclusion

A decrease in internally observed error does not guarantee a decrease in external error. Under the specified conditions, selective observation produces a measurable stability–adaptation trade-off. The broader hypothesis is that optimizing evaluation channels can weaken external calibration; this remains an open empirical research question.

## 7. Evidence synthesis and remaining test

Phase 2 compares predefined policies across reward mixtures. Internal-only learners chose model-consistent observations (900/900), while audit-only learners did not (0/900). Their held-out step-change external MAEs were 0.59256 and 0.12984, respectively. See [methods and outputs](../experiments/phase2/README.md).

Phase 3 learns two continuous ranking coefficients rather than choosing from a policy menu. Internal-only learners acquired negative magnitude coefficients (144/144), while audit-only learners trained in changing environments did not (0/144). Their held-out step-change MAEs were 0.568814 and 0.224498. The stationary benefit of selective filtering found in Phase 1 did not recur: internal-only stationary MAE was 0.070767 versus 0.055007 for the random gate. See [methods and outputs](../experiments/phase3/README.md). These are model-specific findings; absolute errors should not be compared across phases.

The central hypothesis remains open: under a stable environment, genuine success may reinforce policies that reduce informative feedback, causing latent vulnerability to later environmental change. Existing studies demonstrate pieces of this causal chain, not the entire chain. A prospective longitudinal test should compare fixed and learnable feedback channels under matched budgets, distinguish independent performance from selected-sample performance, and include a feedback-preservation intervention and reversal control. Measure the feedback policy over time, pre-change true performance, and post-change adaptation loss. An outcome in which success does not induce feedback restriction, or restriction does not mediate adaptation loss, would limit or contradict the proposed mechanism. The protocol must be specified before evaluating new outcomes.

## Supplementary explorations

[Phase 4](../experiments/phase4/README.md) and [Phase 5](../experiments/phase5/README.md) investigate architectural and collective extensions. [Phase 6](../experiments/phase6/) explores coordination strategies, a distinct design question. Their results and limitations remain available, but these studies do not establish the central longitudinal hypothesis. Civilizational collapse remains a motivating question, not an empirically demonstrated outcome.

## References

- Ashby, W. R. (1956). An Introduction to Cybernetics. Chapman & Hall.
- Conant, R. C., & Ashby, W. R. (1970). Every good regulator of a system must be a model of that system. International Journal of Systems Science, 1, 89–97. https://doi.org/10.1080/00207727008920220
- March, J. G. (1991). Exploration and exploitation in organizational learning. Organization Science, 2, 71–87. https://doi.org/10.1287/orsc.2.1.71
- Denrell, J., & March, J. G. (2001). Adaptation as information restriction: The hot stove effect. Organization Science, 12, 523–538. https://gsbpreserve.stanford.edu/view/64826
- Fudenberg, D., & Levine, D. K. (1993). Self-confirming equilibrium. Econometrica, 61, 523–545. https://ideas.repec.org/a/ecm/emetrp/v61y1993i3p523-45.html
- Perdomo, J., et al. (2020). Performative prediction. ICML. https://proceedings.mlr.press/v119/perdomo20a.html
- Shumailov, I., et al. (2024). AI models collapse when trained on recursively generated data. Nature, 631, 755–759. https://doi.org/10.1038/s41586-024-07566-y
