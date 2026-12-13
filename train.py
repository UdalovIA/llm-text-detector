import json
import pickle
import sys
from urllib.parse import urlparse

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve
from sklearn.model_selection import StratifiedGroupKFold

from evaluate import evaluate
from features import matrix


def fit(method, x, y):
    if method == "style":
        model = HistGradientBoostingClassifier(max_leaf_nodes=15, max_iter=160,
                                               l2_regularization=1, random_state=42)
    else:
        model = LogisticRegression(alpha=0.1, max_iter=500)
    return model.fit(x, y)


def cut(y, s):
    p, r, thresholds = precision_recall_curve(y, s)
    return float(thresholds[np.argmax(2 * p[:-1] * r[:-1] / (p[:-1] + r[:-1] + 1e-10))])


def save(frame, name, scores, threshold):
    out = frame[["id"]].copy()
    out["score"] = scores
    out["pred"] = (out.score >= threshold).astype(int)
    out.to_csv(f"results/{name}.csv", index=False)
    metrics = evaluate(frame, out, n_boot=0)
    with open(f"results/{name}.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print(name, *(round(metrics[k], 4) for k in ["pr_auc", "roc_auc", "tpr_at_fpr_1pct", "f1"]))

pairs = pd.read_parquet("data/pairs.parquet")
public = pd.read_parquet("data/public.parquet")
public["group_id"] = public.url.map(lambda s: urlparse(s).hostname or s)
public[["id", "text"]].to_json("data/public.jsonl", orient="records", lines=True, force_ascii=False)
train = pairs.split == "train"
val = pairs.split == "val"
test = pairs.split == "test"
folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(
    public, public.label, public.group_id))
logo = []
pairs_only = "--pairs-only" in sys.argv
for method in ["judge", "style", "e5"]:
    if method == "judge":
        sp = pd.read_csv("results/pairs_judge.csv").set_index("id").loc[pairs.id, "score"].values
        su = pd.read_csv("results/public_judge.csv").set_index("id").loc[public.id, "score"].values
        save(pairs[test], "test_judge", sp[test], 0)
        if pairs_only:
            continue
        save(public, "oof_judge", su, 0)
    else:
        if method == "style":
            x, u = matrix(pairs.text), matrix(public.text)
            np.save("raw/public_style.npy", u)
        else:
            x, u = np.load("raw/pairs_e5.npy"), np.load("raw/public_e5.npy")
        model = fit(method, x[train], pairs.label[train])
        threshold = cut(pairs.label[val], model.predict_proba(x[val])[:, 1])
        save(pairs[test], "test_" + method, model.predict_proba(x[test])[:, 1], threshold)
        save(public, "transfer_" + method, model.predict_proba(u)[:, 1], threshold)
        if pairs_only:
            continue
        scores = np.zeros(len(public))
        for tr, te in folds:
            model = fit(method, u[tr], public.label.iloc[tr])
            scores[te] = model.predict_proba(u[te])[:, 1]
        save(public, "oof_" + method, scores, 0.5)
        if method == "style":
            threshold = cut(public.label, scores)
            model = fit(method, u, public.label)
            with open("models/style.pkl", "wb") as f:
                pickle.dump((model, threshold), f)
            print("threshold", threshold)

    for generator in sorted(public.loc[public.label == 1, "generator"].unique()):
        target = public.generator == generator
        human = (public.label == 0) & public.index.isin(folds[0][1])
        part = public[target | human]
        if method == "judge":
            score = su[part.index]
        else:
            keep = ~public.group_id.isin(part.group_id)
            model = fit(method, u[keep], public.label[keep])
            score = model.predict_proba(u[part.index])[:, 1]
        pred = pd.DataFrame(dict(id=part.id, score=score, pred=(score >= (0 if method == "judge" else 0.5)).astype(int)))
        metrics = evaluate(part, pred, n_boot=0)
        logo.append(dict(generator=generator, method=method, n_llm=target.sum(),
                         n_human=human.sum(), ap=metrics["pr_auc"], tpr=metrics["tpr_at_fpr_1pct"]))

if not pairs_only:
    pd.DataFrame(logo).to_csv("results/leave_one_out.csv", index=False)
