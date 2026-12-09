# The Adaptation Paradox

**Can a system become less capable of adapting precisely because it is successful under its current conditions?**

This research investigates a specific mechanism: optimizing current performance can weaken access to the feedback that would reveal a mismatch with a changing environment. Solving an environmental problem is not the same as suppressing the evidence of that problem.

## Research status

The computational studies support a conditional mechanism, not a general law of civilizational collapse. The full longitudinal claim—that genuine success drives the progressive erosion of adaptive capacity—has not yet been established. All studies are exploratory synthetic simulations, not independently replicated or peer reviewed.

## Main evidence

| Question | Result | Evidence |
|---|---|---|
| Can selective feedback trade stationary performance for slower adaptation? | In Phase 1, stationary MAE was 0.0207 vs 0.0265 for a matched random subset; after change, 0.5309 vs 0.1520. | [Source](experiments/adaptasyon_dogrulama.py) · [Output](results/console_output.txt) |
| Can a performance objective favor selective feedback? | Phase 2: all 900 internal-only learners preferred model-consistent observations; none of the 900 audit-only learners did. | [Phase 2](experiments/phase2/README.md) |
| Can that preference be learned continuously? | Phase 3: all 144 internal-only learners acquired negative residual-magnitude coefficients; none of the 144 audit-only learners did. | [Phase 3](experiments/phase3/README.md) |

The stationary advantage did not recur in Phase 3. The objective and selection architecture are experimenter-designed. These limitations matter: apparent success, genuine success under stable conditions, and adaptation after change are different outcomes.

## Read and reproduce

- [Research note — central hypothesis, formal model, methods, evidence and limitations](paper/research-note.md)
- [Dependencies](requirements.txt) · [Citation metadata](CITATION.cff)

```bash
git clone https://github.com/cromles/adaptation-paradox.git
cd adaptation-paradox
python -m pip install -r requirements.txt
python experiments/adaptasyon_dogrulama.py
python experiments/phase2/endogenous_feedback.py
python experiments/phase3/learned_gate.py
```

The archived outputs are associated with Python 3.13.5 and NumPy 2.3.5. Independent verification is welcome.

## Next question — one research objective

Does actual success under stable conditions cause a system to progressively restrict informative feedback, and does this restriction subsequently cause a measurable loss of adaptive capacity when conditions change?

A future longitudinal test should distinguish actual performance from self-reported performance, measure feedback access over time, compare equal-resource controls, and test whether preventing or reversing feedback restriction changes the outcome. This is a proposed test, not a completed result.

## Supplementary studies (not the central claim)

Earlier exploratory extensions are retained for transparency, but are not presented as additional proof of the central longitudinal claim:

- [Phase 4 — nonlinear predictors and parameter sharing](experiments/phase4/README.md)
- [Phase 5 — cross-auditing and common-mode incentives](experiments/phase5/README.md)
- [Phase 6 — adaptive coordination, separate design exploration](experiments/phase6/)

No files have been removed. Repository history preserves earlier versions. No license has yet been selected; public availability is not a general reuse license.

**No idea should be immune to the evidence that could prove it wrong.**
