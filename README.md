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
