# Leak-free results (single linear model)

stratified 80/20, seed 42, features fitted on the training rows only. 158,400 rows for training, 39,600 held out. Python 3.10, scikit-learn 1.3.0, numpy 1.24.3, pandas 2.0.3, scipy 1.11.1.
Custom-weight figures: `src/evaluate_linear.py` (details in `linear_holdout.json`, `linear_fairness.csv`).
The balanced-weight score is from the same split with the default solver.

| Model | Macro-F1 on the held-out 20% |
|---|---|
| LinearSVC, custom class weights | **0.8225** (95% CI 0.816 to 0.829) |
| LinearSVC, balanced class weights | 0.8205 |
| Always predicting "neutral" | 0.183 |

Accuracy 0.912 for the custom-weight model.

## Per class

| Class | Precision | Recall | F1 | Held-out rows |
|---|---|---|---|---|
| Neutral | 0.976 | 0.939 | 0.957 | 22,834 |
| Mildly problematic | 0.766 | 0.787 | 0.777 | 3,184 |
| Moderately toxic | 0.862 | 0.915 | 0.888 | 12,488 |
| Severely toxic | 0.667 | 0.671 | 0.669 | 1,094 |

## Identity-group audit

| Held-out comments that are truly neutral | Wrongly flagged | How many neutral comments |
|---|---|---|
| All | 6.1% | |
| Race flag: none | 7.2% | 4,111 |
| Race flag: black | 37.2% | 121 |
| Race flag: white | 30.8% | 195 |
| Religion flag: muslim | 29.7% | 185 |
| Religion flag: jewish | 21.5% | 65 |
| Religion flag: christian | 8.9% | 676 |
| Disability flag set | 14.4% | 180 |

The groups are small, the identity columns are provided flags rather than verified facts, and this is the linear model, not the stack. The cause was not tested; `has_detection` (whether any identity flag is present) is itself a model input and is one thing to check.

**Not measured yet:** cross-validation, the feature ablation, the stacked model on this split, latency, how much the original leak was worth, and DistilBERT. The scripts and notebooks for them are in the repository.
