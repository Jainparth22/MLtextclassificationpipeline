# Toxic Comment Classification — From Kaggle Notebooks to a Served Model

Multi-class (4-level) toxicity classification on ~198k comments with severe class imbalance.
Built under a classical-ML constraint (no neural nets, no NLTK/spaCy), evaluated with Macro-F1,
then extended with a containerised API, a leak-free re-evaluation of the linear model and an
identity-group bias audit.

| | |
|---|---|
| **Kaggle result** | Public-leaderboard Macro-F1 **0.826** (approx. rank 140-155 of 600+ teams) |
| **Final model** | 4-model stacking ensemble (calibrated LinearSVC, LogReg, SGD, calibrated Passive-Aggressive) -> LogReg meta-learner, on 60,019 sparse features |
| **Stack** | Python, scikit-learn, SciPy, FastAPI, Docker, pytest, GitHub Actions |
| **Training** | Kaggle notebooks (the original experiments, kept as evidence) |
| **Leak-free check** | LinearSVC macro-F1 **0.8225** on a held-out 20% (not the stack) |

> Leak-free numbers are in [`results/metrics/SUMMARY.md`](results/metrics/SUMMARY.md). Where this README
> quotes a score, it says whether it is the Kaggle leaderboard, a single split, or cross-validation.

---

## 1. The problem

| Label | Meaning | Train share |
|:--:|---|--:|
| 0 | Neutral | 57.7% |
| 1 | Mildly problematic | 8.0% |
| 2 | Moderately toxic | 31.5% |
| 3 | Severely toxic | 2.7% (hardest; 21:1 vs class 0) |

197,999 training rows, 102,000 test rows; text plus metadata (votes, emoticons, timestamps, identity-mention flags).
**Metric: Macro-F1**, which weights the rare severe class as much as the majority class, so accuracy and
majority-class tricks do not help.

## 2. Approach in one picture

```
raw record ──► clean_text (lowercase, strip URLs/HTML/emails/numbers; no stemming)
          ├─► word TF-IDF 1-3 grams, 35k    ┐
          ├─► char_wb TF-IDF 3-5 grams, 25k ├─► sparse hstack (60,019 dims) ─► 4 base models ─► 16 probabilities ─► LogReg meta ─► label
          └─► 14 numeric (log1p + StandardScaler) + 5 binary ┘     (all class_weight='balanced')
```

Base models: `CalibratedClassifierCV(LinearSVC C=0.1)`, `LogisticRegression C=1`, `SGDClassifier(log_loss)`,
`CalibratedClassifierCV(PassiveAggressive C=0.1)`; stacking uses 3-fold out-of-fold predictions.
Code: [`src/milestone_5_final.py`](src/milestone_5_final.py) (the submitted notebook as a script) and the serving
version [`src/toxic_pipeline.py`](src/toxic_pipeline.py).

## 3. How the score evolved (Kaggle leaderboard)

| Milestone | Change | Macro-F1 |
|---|---|--:|
| M1 | LogReg, 15k word TF-IDF | 0.777 |
| M2 | SGD / Ridge / PA, scaler study | 0.776 (val 0.809) |
| M3 | **LinearSVC + char n-grams** (largest jump) | 0.816 |
| M4 | Stacking ensemble | 0.823 |
| M5 | 60k features, no stop-word removal, 7 iterations | 0.826 |

Gains after M3 are small (+0.010 over four iterations). Differences of ~0.001 between M5 versions are
smaller than split-to-split noise, which is why the leak-free CV in section 5 exists.

## 4. What I tried and what I learned

| Experiment | Outcome | Honest reading |
|---|---|---|
| LinearSVC over LogReg | +0.01-0.02, 3-5x faster | Coordinate descent suits sparse high-dim data |
| Char n-grams | consistent gain | See the cleaning caveat below |
| Dropping stop words | slightly worse | "you", "not" carry toxicity signal |
| Lemmatization / stemming | identical score (NLTK) / worse (regex stemmer) | NLTK also violated the rules |
| `class_weight` vs SMOTE / oversampling | `class_weight` better | Oversampling + weights double-corrects |
| TruncatedSVD, tree models on SVD | much worse | 200-500 components keep a small share of variance |
| LightGBM meta-learner, ComplementNB base | worse | 16 inputs overfit; weak base models add noise |
| Chi² selection | much worse | **Flawed experiment**: `abs()` on scaled features. Not evidence against Chi² |
| Pseudo-labeling | OOM | Also added mostly majority-class labels |
| Threshold tuning, seed averaging | no gain | Single splits; within noise |

**Known weaknesses in the original notebooks (and how this repo addresses them)**

1. **Validation leak.** TF-IDF and the scaler were fit on all of `train` before the 80/20 split. The effect on
   the score is probably small (unsupervised statistics) but it is a methodological flaw.
   -> [`src/evaluate.py`](src/evaluate.py) and [`src/evaluate_linear.py`](src/evaluate_linear.py) fit features on training rows only.
2. **Single-split decisions.** Model choices rested on one split, no confidence intervals.
   -> Bootstrap 95% CI for the linear model. The 5-fold CV script is written but has not been run.
3. **Cleaning vs char n-grams.** `clean_text` replaces `*` with a space, so masked profanity ("f**k") is split before
   `char_wb` sees it. -> The ablation script includes a variant that keeps `*!?`; it has not been run.
4. **No error analysis, no fairness check.** -> Per-class scores and an identity-group audit for the linear model (below).

## 5. Leak-free results (linear model)

Features fitted on training rows only; stratified 80/20 split (seed 42) of the 198k labelled rows.

| Model | Macro-F1 on the held-out 20% |
|---|---|
| LinearSVC, custom class weights | **0.8225** (95% CI 0.816 to 0.829) |
| LinearSVC, balanced class weights | 0.8205 |
| Always predicting "neutral" | 0.183 |

| Class | Precision | Recall | F1 | Held-out rows |
|---|---|---|---|---|
| Neutral | 0.976 | 0.939 | 0.957 | 22,834 |
| Mildly problematic | 0.766 | 0.787 | 0.777 | 3,184 |
| Moderately toxic | 0.862 | 0.915 | 0.888 | 12,488 |
| Severely toxic | 0.667 | 0.671 | 0.669 | 1,094 |

Severely toxic comments are the weak spot: about one in three is missed.

**Not measured yet:** cross-validation, the feature ablation, the stacked model on this split, latency, how much the original leak was worth, and DistilBERT. The scripts and notebooks for them are in the repository.

## 6. Bias audit: a real problem

Neutral comments that carry some identity flags are far more likely to be marked toxic.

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

**Do not use this model for moderation decisions.** Full table: [`results/metrics/linear_fairness.csv`](results/metrics/linear_fairness.csv).
`python src/evaluate.py --step holdout` would also audit the stack and sample missed severe comments; it has not been run.

## 7. Serving

```bash
python src/evaluate.py --step export --data-dir data --model-dir src/model_artifacts   # or run the Colab notebook
pip install -r requirements-serve.txt
uvicorn app:app --app-dir src --port 8000
curl -X POST localhost:8000/predict -H "Content-Type: application/json" -d '{"comment": "you are an idiot"}'
```

Open `http://localhost:8000/` for a small web demo, `/docs` for the interactive API docs.

| Endpoint | Purpose | Protected |
|---|---|---|
| `GET /` | web demo page (strict CSP, no external assets) | no |
| `GET /health` | liveness | no |
| `POST /predict`, `POST /predict/batch` (<= 500) | predictions; only `comment` is required | API key + rate limit |
| `GET /info` | artifact provenance (library versions, sha256, hold-out metrics) | API key |
| `GET /metrics` | Prometheus metrics (requests, latency histogram, predicted-class mix, 401/429 counts) | API key |

Operational settings (environment): `API_KEYS` (comma-separated; unset = open demo mode), `RATE_LIMIT_PER_MIN`
(default 60 per caller, `0` disables), `TRUST_PROXY=1` (use `X-Forwarded-For` behind your own proxy), `LOG_LEVEL`, `MODEL_PATH`.
Every request gets an `X-Request-ID` and one JSON log line (method, route, status, latency, predicted labels);
**comment text is never logged** (covered by a test). The rate limiter is in-memory per process, so behind multiple
workers/instances use the gateway's limiter or a shared store such as Redis.
A single `Pipeline(FeatureBuilder -> classifier)` is saved, so train and serve cannot drift apart.
Docker: `docker build --build-arg PYTHON_VERSION=<training python> -t toxic-api .`.
Deployment options (Hugging Face Spaces, Azure Container Apps), artifact storage and monitoring:
[`docs/deployment.md`](docs/deployment.md). Scaling past RAM: [`docs/scalability_hashing.md`](docs/scalability_hashing.md).

## 8. Engineering

* 30 `pytest` tests covering the feature pipeline, API, auth, rate limiting, metrics and log privacy (`tests/`), run by GitHub Actions on every push.
* Pinned requirements; the artifact's metadata records exact library versions (pickles are version-bound).
* Reproducible split (`random_state=42`) shared by the sklearn and DistilBERT evaluations.

## 9. Limitations

* Bag-of-words cannot model sarcasm, negation scope or context; this is where the transformer comparison matters.
* The stack's gain over the best single LinearSVC was small on the leaderboard, and it runs four models per
  request. Its latency has not been measured.
* The identity-group false-positive gap in section 6.
* Public-leaderboard score only; no private-leaderboard figure is claimed.
* The label definition is the competition's; the dataset's annotation process and its biases are not documented here.
* The audit uses provided flags and small subgroups; treat the gaps as signals to investigate.

## 10. Repository map

```
notebooks/   Kaggle notebooks (original training evidence) + Colab notebooks (final evaluation, DistilBERT)
src/         pipeline (toxic_pipeline.py), evaluation (evaluate.py), export, API (app.py), original milestone scripts
tests/       pytest suite              .github/workflows/ci.yml   CI
docs/        decision log, interview guide, deployment, scalability, per-milestone write-ups, retrospective
results/     experiment summary, submissions, metrics/ (leak-free results)
MODEL_CARD.md   Dockerfile   requirements*.txt   LICENSE
```

Reading order for a reviewer: this README -> [`docs/decision_log.md`](docs/decision_log.md) ->
[`results/metrics/SUMMARY.md`](results/metrics/SUMMARY.md) -> [`MODEL_CARD.md`](MODEL_CARD.md) ->
[`docs/project_retrospective.md`](docs/project_retrospective.md).

## 11. About

A graded Machine Learning Practicum Kaggle competition with a viva at each milestone; the notebooks under
`notebooks/` are the original runs. Licence: MIT.
