# CreditShift-XAI

**Explainable credit-card default prediction under credit-limit population shift**

An educational machine learning experiment at the intersection of financial risk, business analytics, and trustworthy AI. The question is not merely whether a model predicts default, but whether its discrimination, calibration, explanations and hypothetical review costs remain reliable when the customer population changes.

## Research questions

1. How does a source-trained model generalize to a credit-limit segment absent from its training data?
2. Can a limited budget of labeled target examples improve risk prediction or calibration?
3. Does the same model rely on different features across populations, and what happens to hypothetical review costs and subgroup error rates?

## Data

UCI Default of Credit Card Clients: 30,000 Taiwanese credit card customers, 23 original predictors, six months of historical repayments and a next-month default label (2005). The official CSV uses X1–X23 and Y; the script maps them to semantic names. The ID is never used as a predictor. Sex, age, education and marital status are excluded from predictive inputs; sex and age are retained only for subgroup analysis. The dataset is historical and describes existing credit card customers, not new loan applicants.

Source: Yeh, I. (2009). *Default of Credit Card Clients* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C55S3H (CC BY 4.0). Original study: Yeh & Lien (2009), https://doi.org/10.1016/j.eswa.2007.12.020.

## Experimental design

| Population | Train | Validation | Test |
|---|---:|---:|---:|
| Source: limit ≤ NT$150,000 | 60% | 20% | 20% |
| Target: limit > NT$150,000 | 10% | 10% | 80% |

All splits are stratified by default status, use disjoint customer IDs, and use a fixed random seed. The cutoff is a chosen experimental segment boundary, not a bank policy or optimal threshold. The source and target differ by design in credit limit; other features and label prevalence may also differ. This is a controlled **population shift**, not a chronological split or a proven pure covariate shift. The source-only models never see target development examples. No test labels are used for training, calibration or threshold selection. Test distributions are inspected only after fitting.

| Model | Training / adaptation |
|---|---|
| Logistic_source | Standardized logistic regression; source training only |
| XGB_source | XGBoost; source training only |
| XGB_pooled | Source training plus 10% of target population; target validation for threshold |
| XGB_target_calibrated | Frozen source XGBoost plus sigmoid recalibration on target validation (10%) |

The pooled method is supervised adaptation, not unsupervised domain adaptation. Pooled training and recalibration use different subsets of target labels; their policy comparisons are not strictly equal-budget. Hyperparameters are fixed rather than tuned on the test set. The same source XGBoost model is used for the across-domain attribution comparison to avoid conflating model differences with population differences.

## Run locally (Python 3.10+)

```bash
python -m venv .venv
```

Windows PowerShell:
```powershell
.venv\Scripts\Activate.ps1
```

macOS/Linux:
```bash
source .venv/bin/activate
```

```bash
python -m pip install -r requirements.txt
python -m pytest -q
python run.py
```

The script downloads the official CSV automatically. If that fails, download https://archive.ics.uci.edu/static/public/350/data.csv in a browser, save it as `data/credit.csv`, and run `python run.py --data data/credit.csv`. No GPU or Kaggle account is needed. To use Colab, upload the ZIP, unzip it, change into its directory, install requirements and run the same commands with `!`.

## Evaluation

- **Discrimination:** AUROC and average precision (AP); AP is sensitive to default prevalence.
- **Calibration:** Brier score, ten-bin expected calibration error and reliability curves.
- **Shift:** PSI with bins fitted on source training data. Credit-limit drift is expected by construction. PSI on discrete features is descriptive only.
- **Explainability:** exact XGBoost TreeSHAP contributions in raw log-odds, verified to sum to the model margin. Mean absolute attributions, rank correlation and an illustrative local explanation. Attribution shifts can reflect changes in feature distributions, not necessarily changes in mechanisms. The local example is selected by highest predicted score, not representative. Attributions are not causal effects or legally valid adverse-action reasons.
- **Business analysis:** hypothetical review decision: false negatives cost five units, false positives cost one unit. Compare a common analytical cutoff of 1/6 (optimal only for calibrated probabilities under these assumed costs) with validation-selected thresholds. Recalibrated model uses the analytical cutoff. A sensitivity analysis varies the ratio from 1:1 to 20:1. These are illustrative costs, not measured losses, profits, or an operational lending policy.
- **Subgroup audit:** sex and age bands, at the common cutoff; report sample sizes, default rates, recall, false-positive rates and calibration. Excluding demographic inputs does not ensure fairness; proxy bias and selection effects remain possible.

## Output files

`results/SUMMARY.md` — automatically generated results table and observed differences; `results/metrics.csv` — all models, both domains, common cutoff and model policy; `splits.csv` — counts and label prevalence; `subgroup_audit.csv` — subgroup diagnostics; `feature_drift.csv` — PSI; `attribution_shift.csv` — attribution magnitudes/ranks; `cost_sensitivity.csv` — review trade-offs; `local_explanation.csv` and `local_summary.json` — anonymized example; `run_manifest.json` — seed, versions and data checksum. Seven PNG figures show ROC, precision-recall, calibration, feature drift, attribution drift, local explanation and business costs.

## Results status

Real-data results are **not yet available** in this starter release. Run the pipeline and report the observed values, including any failure to improve after adaptation. No metric or claim of improvement should be published before running the real dataset. The code has been smoke-tested on synthetic inputs, which are not evidence of credit-risk performance.

Suggested results table (fill only with real runs):

| Model | Source AUROC | Target AUROC | Target AP | Target Brier | Target cost / 1,000 |
|---|---:|---:|---:|---:|---:|
| Logistic_source | — | — | — | — | — |
| XGB_source | — | — | — | — | — |
| XGB_pooled | — | — | — | — | — |
| XGB_target_calibrated | — | — | — | — | — |

## Limitations and next steps

One historical institution/population; no external or temporal validation, no measured exposure or loss given default, no causal inference, no statistical confidence intervals, and a fixed engineered shift. The label is next-month default rather than lifetime credit loss. Before any stronger research claim, repeat in the reverse shift direction, add bootstrap intervals or repeated seeds, equalize target-label budgets, and validate on a chronological benchmark. **Research/portfolio use only; not suitable for actual lending or credit decisions.**
