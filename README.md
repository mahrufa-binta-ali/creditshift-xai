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

## Results: UCI benchmark

Single run, seed 42. The observed split contains 16,400 source and 13,600 target accounts; the held-out source and target sets contain 3,280 and 10,880 accounts, respectively. Their observed default rates are 27.50% and 15.64%.

| Model | Source AUROC | Target AUROC | Target AP | Target Brier ↓ | Target ECE ↓ | Target cost / 1,000 ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Logistic_source | 0.7427 | 0.6837 | 0.3805 | 0.1205 | 0.0579 | 578.31 |
| XGB_source | 0.7656 | 0.7450 | 0.4281 | 0.1119 | 0.0129 | 509.10 |
| XGB_pooled | **0.7669** | **0.7601** | **0.4530** | **0.1090** | **0.0085** | **499.17** |
| XGB_target_calibrated | 0.7656 | 0.7450 | 0.4281 | 0.1119 | 0.0127 | 512.78 |

Costs are evaluated at the common cutoff of 1/6, assuming a 5:1 false-negative to false-positive cost ratio.

### 1. Cross-population generalization

Logistic regression's AUROC decreased by 0.0590 and source-only XGBoost's by 0.0206 between the two held-out populations. Adding 1,360 labeled target training records to source training increased target AUROC by 0.0151 (1.51 percentage points), AP by 0.0249, and reduced Brier score by approximately 2.6%. This is a descriptive result, not a statistical significance claim; differences in case mix and prevalence complicate cross-domain comparisons.

Sigmoid recalibration left ranking metrics unchanged and reduced target Brier score only slightly (0.111923 to 0.111879). ECE decreased from 0.012892 to 0.012743, yet hypothetical cost increased to 512.78. Better calibration by one measure need not yield better decisions at a given threshold.

### 2. Feature and explanation shift

Credit-limit PSI was 8.924, as expected from the disjoint ranges. Mean and recent credit utilization also shifted (PSI 0.769 and 0.723). The same source-trained XGBoost model retained a high across-domain Spearman correlation of mean absolute TreeSHAP feature importance ranks (0.9704 across 24 predictors). This does not imply individual explanations are invariant.

| Feature | Source mean absolute TreeSHAP | Target mean absolute TreeSHAP | Source → target rank |
|---|---:|---:|---|
| Most recent repayment status (PAY_0) | 0.4452 | 0.3785 | 1 → 1 |
| Credit limit | 0.1403 | 0.2474 | 4 → 2 |
| Maximum payment delay | 0.2282 | 0.2142 | 3 → 3 |
| Most recent repayment amount (PAY_AMT1) | 0.0888 | 0.2047 | 6 → 4 |
| Delinquent months | 0.2335 | 0.2019 | 2 → 5 |

The most recent repayment status remained the leading attribution; credit-limit and repayment-amount attributions became larger in the target population. Credit-limit differences are engineered into the split, and trees do not extrapolate continuous trends beyond their training ranges. These are model-specific log-odds contributions, not causal effects.

### 3. Business decision analysis

At the common cutoff, pooled XGBoost reduced hypothetical cost per 1,000 target accounts by 9.93 units (1.95%) relative to source XGBoost and by 79.14 units (13.68%) relative to logistic regression. It flagged 27.90% of accounts and identified 59.87% of observed defaults, versus 28.06% flagged and 58.99% recall for source XGBoost.

Pooled XGBoost also achieved the lowest observed cost among the four models at each tested cost ratio (1:1, 2:1, 5:1, 10:1, 20:1), using the corresponding analytical cutoff. At 20:1 it flagged 86.66% of accounts to identify 96.42% of defaults, illustrating the trade-off with review capacity. Costs at different ratios are not directly comparable.

### 4. Subgroup reliability audit

Target test results at the common cutoff:

| Age band | n | Source XGB ECE | Pooled XGB ECE | Pooled recall | Pooled false-positive rate |
|---|---:|---:|---:|---:|---:|
| ≤30 | 2,942 | 0.0079 | 0.0133 | 56.64% | 20.48% |
| 31–45 | 6,318 | 0.0143 | 0.0058 | 59.87% | 22.29% |
| 46+ | 1,620 | 0.0461 | 0.0374 | 64.02% | 23.53% |

The oldest band retained the largest age-group calibration error, and the youngest band's ECE increased after adaptation despite the aggregate improvement. For sex codes 1 and 2, pooled recall was 62.34% and 58.07%, respectively, and false-positive rates were 22.95% and 21.39%. This audit does not certify fairness; it identifies descriptive disparities for further investigation.

### Reproducibility

Observed run: Python 3.12.10, scikit-learn 1.10.0, XGBoost 3.4.1, seed 42. The run manifest reports the input CSV SHA-256 as `45bcf4df62ff2e237a74eb155cabfb4bbbc171219a0637daef44fdad07503dd0`. The reported tables and seven plots were checked against the supplied run outputs; the raw CSV was not independently verified in this review. No confidence intervals or repeated-seed evaluation are reported. The full results folder is generated locally by the experiment; the plots and raw output tables should be committed separately.

## Limitations and next steps

One historical institution/population; no external or temporal validation, no measured exposure or loss given default, no causal inference, no statistical confidence intervals, and a fixed engineered shift. The label is next-month default rather than lifetime credit loss. Before any stronger research claim, repeat in the reverse shift direction, add bootstrap intervals or repeated seeds, equalize target-label budgets, and validate on a chronological benchmark. **Research/portfolio use only; not suitable for actual lending or credit decisions.**
