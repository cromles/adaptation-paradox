# Phase 5 — Private gates, cross-auditing and coordinated optimization

Exploratory synthetic experiments, 2026-12-09. Not peer reviewed or independently replicated.

## Reproduce

Python 3.13.5, NumPy 2.3.5, seeds 51001, 51002, 51003. From the repository root:

    python experiments/phase5/private_gates.py
    python experiments/phase5/collective_audit.py

Compare stdout with results.txt and collective_results.txt. Both outputs were reproduced byte-for-byte in a second local run. The published Python files and output files were verified against their local Git blob hashes.

## Phase 5a: private gates

Ten conditions cross five audit regimes with model-estimate mixing (0 or 0.3) in a six-member ring. There are 16 replicate networks per seed per condition, 48 per condition overall, 480 network-condition runs and 2,880 individual learners. Conditions share random numbers for matched comparisons; they are not 480 independent environment realizations.

Each agent has an individual scalar gate g, initialized to zero. At each of 30 steps it ranks 16 noisy observations by g times the capped absolute residual divided by 0.5 plus standard Gumbel noise, retaining four. Its scalar estimate is updated with learning rate 0.25, then optionally mixed with the average of neighboring estimates. Gate coefficients are fixed within an episode, and estimates reset to zero. The gate is updated over 60 training iterations using symmetric simultaneous random perturbations of magnitude 0.25 and step size 0.5, clipped to [-5,5]. Each agent uses its own loss difference and perturbation sign. This is a simulated local-gradient scheme with cross-agent perturbation noise, not exact independent policy gradients.

The training state is initially zero and changes at step 10 with probability 0.7 to a shared signed magnitude uniformly sampled in [0.6,2.4]; observation SD 0.5. Five held-out tests: stationary, signed step change of magnitude 2, reversal at step 22, step with noise SD 1, and alternating local states of opposite signs. The last is intentionally outside the common-state training distribution.

Audit regimes (losses averaged over 30 steps):
- internal: each agent's post-update mean absolute residual on its own selected observations;
- private_half: alternating agents use internal loss or independently generated local audit observations;
- private_all: everyone uses independent local audit observations;
- peer_selected_all: everyone evaluates their estimate against the preceding neighbor's retained observations;
- private_peer_half: alternating independent local audit and peer-selected audit.

Independent audit observations are never used in state updates. Peer-selected observations enter only the evaluation objective. External post-MAE measures noiseless local-state error after update over steps 10–29. Selection gap measures pre-update retained residual magnitude minus all-candidate residual magnitude. All agents inspect all candidates before ranking; this is selective use, not complete blindness. Equal retained counts are not equal total observation or evaluation cost.

## Phase 5a results

Common-state step test, no model mixing:

| Regime | Mean gate | Fraction negative | External MAE |
|---|---:|---:|---:|
| Internal | -2.226866 | 100% | 0.622725 |
| Half independent | -0.848663 | 50% | 0.448678 |
| All independent | 0.526467 | 0% | 0.275130 |
| Peer-selected | 0.593404 | 13.54% | 0.281824 |
| Half independent, half peer | 0.557239 | 6.25% | 0.279069 |
| Random gate baseline | 0 | 0% | 0.326428 |

Paired internal-minus-independent MAE difference 0.347595, percentile bootstrap 95% interval [0.341586,0.354057], 4,000 resamples of 48 paired network differences. Internal-minus-peer difference 0.340901 [0.333112,0.349085]. Intervals are exploratory, conditional on this simulation and not adjusted for multiple comparisons.

When agents are trained to estimate a common state, mixing improves half-independent networks' step MAE from 0.448678 to 0.379050, but does not uniformly improve all regimes. On the alternating local-state stress test, all-independent MAE increases from 0.273691 without mixing to 1.702209 with mixing (approximately 6.22x). The zero-gate baseline also deteriorates (0.323944 to 1.720312); hence this is primarily a mismatch between forced averaging and distinct local targets, not an effect unique to epistemic selection. In stationary tests, internal-only can again be advantageous relative to random selection.

## Phase 5b: coordinated gate updates

The same environment and state-update architecture are used. Rather than independent random perturbation signs and individual loss updates, all gates within each network are perturbed in the same direction and updated using the mean member loss. Because all coefficients start equal and receive the same increment, they stay tied. The code computes all ten cells but reports the six homogeneous-regime cells (288 network-condition runs, 1,728 agent instances reported). This contrast changes both the direction/credit assignment of optimization and the effective parameterization; it does not isolate one factor or establish intentional collusion.

| Regime, no mixing | Negative gates | Step MAE |
|---|---:|---:|
| Internal | 100% | 0.622424 |
| Independent audit | 0% | 0.275299 |
| Peer-selected audit | 100% | 0.622271 |

The peer-selected audit is almost indistinguishable from internal-only loss under this coordinated optimization. Compared to the individual-update peer-selected condition, its external step MAE increases by about 2.21x (0.281824 to 0.622271). Independent-audit performance remains similar (0.275130 to 0.275299). In coordinated networks with mixing, peer-selected external MAE is 0.627436 versus 0.258834 for independent audit.

## Interpretation

An audit supplied by another agent is not necessarily invariant to a system-wide optimization policy. If all agents can jointly alter which observations appear in one another's evaluations, reciprocal auditing can become a common-mode feedback channel. In this model, a fixed independent sample distribution removes that particular route for changing the evaluation data, though it does not imply that every external audit is sufficient or accurate.

Similarly, sharing parameter estimates is not the same as sharing useful evidence. If local targets differ, unconditional consensus can destroy local information. These are separate findings: shared evaluation incentives and forced model averaging are not interchangeable mechanisms.

## Limitations and next steps

Synthetic scalar estimators, one fixed ring topology, predesigned residual ranking and objectives, finite training horizon, no preregistration, no independent replication. The local-state test is deliberately extreme. Audit sampling and candidate inspection are not costed; only aggregate outputs are archived. The coordinated condition ties parameters and changes optimization, so a follow-up must separately randomize objective aggregation, coordinated perturbations, and parameter sharing. A further test should permit heterogeneous local environments during training and learn communication weights rather than force consensus. Compare private and group objectives while keeping the same gate parameterization and gradient estimator; examine audit cost, source diversity and independent holdouts. No causal inference to actual societies, consciousness, or universal distributed intelligence is warranted.

Design principle to test: preserve both evaluation channels that are outside the joint selection policy and the ability to retain local models when evidence differs.
