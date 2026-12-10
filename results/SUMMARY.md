# Experimental results

Data: credit.csv; seed: 42. Cost ratio: 5:1.

| Model | Source AUROC | Target AUROC | Target AP | Target Brier | Target cost / 1,000 |
|---|---:|---:|---:|---:|---:|
| Logistic_source | 0.7427 | 0.6837 | 0.3805 | 0.1205 | 578.31 |
| XGB_source | 0.7656 | 0.7450 | 0.4281 | 0.1119 | 509.10 |
| XGB_pooled | 0.7669 | 0.7601 | 0.4530 | 0.1090 | 499.17 |
| XGB_target_calibrated | 0.7656 | 0.7450 | 0.4281 | 0.1119 | 512.78 |

- Source XGBoost AUROC change (target minus source): -0.0206.
- Target pooled minus source-only AUROC: +0.0151.
- Target recalibrated minus uncalibrated Brier: -0.0000 (negative is better).
- Same-model attribution rank correlation: 0.9704.

These are descriptive point estimates under a constructed population shift, not causal or statistically significant findings. Costs are hypothetical.
Verify the data provenance before publishing; synthetic smoke-test results must not be reported as real credit-risk results.

![Calibration](calibration.png)

![Attribution shift](attribution_shift.png)

![Hypothetical cost](business_cost.png)
