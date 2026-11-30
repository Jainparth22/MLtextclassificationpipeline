"""
Leak-free hold-out for the single LinearSVC: scores per class, a confidence interval and the
identity-group audit. Much cheaper than `evaluate.py --step holdout`, which also fits the stack.

    python src/evaluate_linear.py --data-dir data --out-dir results/metrics
    python src/evaluate_linear.py --data-dir data --out-dir /tmp/try --sample 5000   # quick check

Features are fitted on the training rows only. dual=False solves the same problem as the
default solver and is far faster here (it changed macro-F1 by less than 0.0001).
"""
import argparse
import json
import os

import numpy as np
from sklearn.metrics import f1_score, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC

from evaluate import CUSTOM_WEIGHTS, SEED, bootstrap_ci, env_info, fairness_audit, load_train, make_fb
from toxic_pipeline import LABEL_NAMES


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=os.environ.get("DATA_DIR", "data"))
    ap.add_argument("--out-dir", default="results/metrics")
    ap.add_argument("--sample", type=int, default=0, help="dry run on N random rows")
    args = ap.parse_args()

    df = load_train(args)
    y = df["label"].to_numpy()
    X = df.drop(columns=["label"])
    train, held = train_test_split(np.arange(len(y)), test_size=0.2, stratify=y, random_state=SEED)

    features = make_fb(args)
    model = LinearSVC(C=0.1, class_weight=CUSTOM_WEIGHTS, max_iter=5000, random_state=SEED, dual=False)
    model.fit(features.fit_transform(X.iloc[train]), y[train])
    pred = model.predict(features.transform(X.iloc[held]))
    truth = y[held]

    precision, recall, f1, support = precision_recall_fscore_support(
        truth, pred, labels=[0, 1, 2, 3], zero_division=0)
    fairness, overall = fairness_audit(X.iloc[held], truth, pred)
    result = {
        "model": "LinearSVC C=0.1, custom class weights, dual=False",
        "n_train": int(len(train)), "n_held_out": int(len(held)), "sample_mode": bool(args.sample),
        "macro_f1": float(f1_score(truth, pred, average="macro")),
        "macro_f1_ci95": bootstrap_ci(truth, {"model": pred}, n=200 if args.sample else 1000)["model"]["macro_f1_ci95"],
        "accuracy": float((pred == truth).mean()),
        "always_neutral_macro_f1": float(f1_score(truth, np.zeros_like(truth), average="macro")),
        "per_class": {LABEL_NAMES[c]: {"precision": float(precision[c]), "recall": float(recall[c]),
                                       "f1": float(f1[c]), "support": int(support[c])} for c in range(4)},
        "neutral_flagged_overall": overall,
        "env": env_info(),
    }
    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "linear_holdout.json"), "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
    fairness.round(4).to_csv(os.path.join(args.out_dir, "linear_fairness.csv"), index=False)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
