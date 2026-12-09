# attr-progression-bayes

**Is the patient really getting worse, or is it measurement noise?**
An exact Bayesian latent-state model for k-of-n progression criteria, applied to the 2025 criteria for transthyretin amyloid cardiomyopathy (ATTR-CM).

![Study overview](figures/fig_workflow.png)

Progression rules such as the 2025 ATTR-CM criteria call a patient "progressing" when at least 2 of 6 parameters cross a threshold over about 12 months. NT-proBNP, eGFR, the 6-minute walk distance (6MWD) and the KCCQ vary from one visit to the next even in stable patients, so a rule that takes every change at face value can be fooled by noise and can fail when parameters are missing. This repository contains:

- the **analytical false-positive rate** of any k-of-n rule (Poisson-binomial),
- a **Bayesian model** with latent progression states per patient and per parameter, computed exactly (32 states), that accepts missing parameters and returns the probability of true progression,
- the **simulation study** (15 scenarios) comparing the 2025 rule, a reliable-change rule, the Bayesian model and machine-learning classifiers,
- an **interactive calculator** that runs the model in the browser.

## Online calculator

[`docs/index.html`](docs/index.html) is a self-contained page: enter the visits of a patient (NT-proBNP, eGFR, 6MWD, KCCQ, diuretic intensification, heart-failure admission) and it returns the probability of progression in at least 2 of 6 criteria, the result of the 2025 rule and the contribution of each parameter. It runs entirely in the browser; nothing entered leaves the computer.

**Online:** https://castless02.github.io/attr-progression-bayes/ — or open `docs/index.html` locally with a double click.

> Research tool. It has not been validated against clinical outcomes and must not be used for clinical decisions.

## Quick start

```bash
pip install -r requirements.txt
python examples/example_patient.py
```

```
P(progression in at least 2 of 6 criteria) = 0.27
  P(NT-proBNP truly worsening) = 0.26
  ...
```

The example builds the model from the aggregate parameters in [`params/`](params/) and needs no patient data.

## Main results

| | |
|---|---|
| ![](figures/fig_noise.png) | **Noise alone crosses the thresholds.** In a stable patient, routine visit-to-visit variability crosses the KCCQ threshold in about 39% of cases and the 6MWD threshold in about 31%. |
| ![](figures/fig_kofn.png) | **The rule inherits it.** With complete data the 2025 rule (2 of 6) flags 17–31% of stable patients as progressing. |
| ![](figures/fig_roc.png) | **The model does better at the same false-positive rate.** Every threshold rule lies below the ROC curves of the Bayesian model and of gradient boosting; with missing data the model finds 58% of progressors against 35% for the rule. |
| ![](figures/fig_example.png) | **Not all changes weigh the same.** Two patients both meet the rule; the model gives 0.24 to the one whose changes are within noise and 0.56 to the one with a large fall in eGFR. |

Full results of the simulation are in [`results/`](results/).

## Repository layout

```
src/
  bayes_lib.py      Bayesian latent-state model (exact posterior over 32 states)
  kofn.py           analytical false-positive rate of k-of-n rules
  kofn_uncert.py    bootstrap and literature-noise uncertainty of the false-positive rate
  sim_cbm.py        simulation of cohorts (ADEMP design, 15 scenarios)
  ml_eval.py        machine-learning comparators and performance measures
  figs_final.py     figures of the paper
params/             aggregate parameters estimated from the cohort (noise SDs, correlations, levels)
results/            aggregate results of the simulation study
figures/            figures of the paper (PNG)
docs/index.html     interactive calculator
examples/           minimal example on one patient
```

## Reproducing the paper

Run from the repository root:

```bash
python src/kofn.py              # false-positive rate of k-of-n rules  -> results/kofn_*.csv
python src/kofn_uncert.py       # bootstrap and literature noise       -> results/kofn_fpr_bootstrap.csv
python src/sim_cbm.py test 8    # simulated test cohorts (8 processes) -> sim_test/
python src/sim_cbm.py train 8   # simulated training cohorts           -> sim_train/
python src/ml_eval.py           # comparison of methods                -> results/cbm_*.csv
python src/figs_final.py        # figures                              -> figures/
```

The simulated cohorts and the test predictions (about 150 MB) are not stored here; the commands above regenerate them with fixed seeds.

## Data availability

Only aggregate quantities are distributed: noise standard deviations, residual correlations, population levels and the frequency of missing parameters. No patient-level data are included. The figure of the real cohort is generated only when the patient-level file is present locally (`private/`, excluded from the repository).

## Citation

If you use this code, please cite the article (details in [`CITATION.cff`](CITATION.cff)):

> Castelli G, Di Lisi D, Madaudo C, Novo G. Misclassification of k-of-n progression criteria under measurement noise and missing data: an exact Bayesian latent-state approach, with application to transthyretin amyloid cardiomyopathy. *Manuscript in preparation*, 2026.

## License

[MIT](LICENSE)
