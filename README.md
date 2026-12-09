# Adaptation Paradox

**Can a system improve its internal performance metrics while losing the ability to adapt to its environment?**

This independent research project investigates selective feedback, external calibration and adaptive capacity. It contains a reproducible computational illustration, not a peer-reviewed theory or a universal claim about civilization.

## Results

A scalar online learning experiment compares four feedback policies over 1,000 trajectories per arm. The selective and random controls use the same number of samples.

| Feedback policy | Post-change external MAE | Final external MAE |
|---|---:|---:|
| All observations | 0.1420 | 0.0135 |
| Model-consistent selection | 0.5309 | 0.2722 |
| Self-generated observations | 1.9988 | 1.9980 |
| Random subset | 0.1520 | 0.0272 |

The selective system outperforms the matched random control in the stationary condition (0.0207 vs 0.0265), but has about 3.49 times its error after a step change. These results are conditional on the simulated model.

## Reproduce

Tested with Python 3.13.5 and NumPy 2.3.5.

```bash
git clone https://github.com/cromles/adaptation-paradox.git
cd adaptation-paradox
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python experiments/adaptasyon_dogrulama.py
```

Compare the console output with [archived results](results/console_output.txt). The archived file was reproduced byte-for-byte locally on 2026-12-09 with the versions above. Minor numeric or display differences are possible in other environments.

## Repository contents

- [Experiment source](experiments/adaptasyon_dogrulama.py)
- [Complete console output](results/console_output.txt) (aggregated results, not individual trajectory data)
- [Working research note: methods, results, limitations and references](paper/research-note.md)
- [Dependencies](requirements.txt)
- [Citation metadata](CITATION.cff)

## Scope

The selective policy is hard-coded. The experiment does not establish that optimization spontaneously produces epistemic isolation. Related ideas already exist in organizational learning, cybernetics and machine learning; see the research note for references. Independent replication and criticism are welcome. No license has been selected yet; public visibility does not grant a general reuse license.

## Research question

When systems can influence the feedback on which their success is evaluated, how can we distinguish genuine adaptation from loss of external calibration?

## Research updates — Phases 2 and 3 (2026-12-09)

The initial experiment above is Phase 1. The additional experiments move from imposed filtering to learned selection and then to a continuously parameterized ranking rule.

| Phase | What is learned? | Main result |
|---|---|---|
| 1 | Scalar state estimate, fixed filtering | Selective policy had 3.49x the post-shift MAE of a matched random subset. |
| 2 | Choice among four predefined policies | 900/900 internal-only learners selected the nearest-observation policy; 0/900 audit-only learners did so. Held-out step-2 MAE: 0.59256 vs 0.12984. |
| 3 | Two real-valued observation-ranking coefficients, initialized at zero | 144/144 internal-only learners acquired negative magnitude coefficients; 0/144 audit-only learners did so. Held-out step-2 MAE: 0.568814 vs 0.224498. |

- [Phase 2: methodology and findings](experiments/phase2/README.md), [source](experiments/phase2/endogenous_feedback.py), [output](experiments/phase2/results.txt), [summary CSV](experiments/phase2/summary.csv).
- [Phase 3: methodology and findings](experiments/phase3/README.md), [source](experiments/phase3/learned_gate.py), [output](experiments/phase3/results.txt).

Run the additional experiments from the repository root:

```bash
python experiments/phase2/endogenous_feedback.py
python experiments/phase3/learned_gate.py
```

Phase 2 regenerates its per-learner NPZ locally; the binary archive is not committed. Phase 3 reports aggregate results. Each experiment has been locally rerun and its archived console output reproduced exactly using Python 3.13.5 / NumPy 2.3.5. These are exploratory results, not independent replication. MAE definitions and horizons differ across phases, so absolute errors should only be compared within a phase.

**Counterfinding:** unlike Phases 1 and 2, the internal-only Phase 3 learner is worse than the random control even in stationary testing (0.070767 vs 0.055007). The short-term real performance benefit is not universal. The learned gate is still an experimenter-designed architecture, and the objective explicitly depends on selected observations; no experiment establishes unprompted invention of a feedback channel, general societal behavior, or universal causation. The results motivate testing whether independently evaluated performance and varied environments reduce incentives for selective feedback.

## Phase 4 — Nonlinear predictors and parameter-sharing networks

[Methods, source and results](experiments/phase4/README.md). A factorial pilot compares two predictor architectures, ring parameter mixing, three audit weights, and two training regimes (24 cells, eight replicate groups of four predictors per cell). With variable training, all 32 internal-only and all 32 mixed-reward groups learned negative residual-ranking coefficients; all 32 audit-only groups learned positive coefficients. Mean held-out step grid MAE: 0.798007 (internal), 0.644119 (mixed), 0.576018 (audit), 0.610973 (random). Ring mixing did not eliminate selection bias in this specific setup. The stationary advantage did not recur, and stationary-trained audit-only groups also learned positive gates. The shared gate and architecture are designed by the experimenter. This is a small exploratory pilot, not evidence of universal group behavior. The larger planned run exceeded runtime; only the completed reduced design is reported. Code and full aggregate console output reproduced byte-for-byte locally.

## Phase 5 — Private gates and common-mode audit vulnerability

[Methods, source, and outputs](experiments/phase5/README.md). Phase 5a crosses five audit regimes and two mixing weights in 480 six-agent network-condition runs (2,880 learners, three seeds). On the shared-state step test without mixing, individual optimization gives external MAE 0.622725 (internal), 0.275130 (independent audit), and 0.281824 (peer-selected audit). Phase 5b uses a coordinated, tied gate update based on mean group loss; peer-selected audit then has MAE 0.622271 and all negative gates, while independent audit has MAE 0.275299 and no negative gates. Both the parameterization and optimizer change in this contrast; it is not a clean causal isolation of a single factor. Forced neighbor averaging in the alternating-local-state stress test increases independent-audit MAE from 0.273691 to 1.702209; the random baseline also deteriorates, so this is not selection-specific. Cross-auditing and parameter sharing are not by themselves guarantees of external calibration. Both scripts and archived outputs were locally reproduced byte-for-byte and verified against repository file hashes. These are exploratory simulation results, not independent replication.
