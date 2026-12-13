import json
import pickle
from urllib.parse import urlparse

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.metrics import precision_recall_curve
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

from evaluate import evaluate
from features import combine, ngrams

df = pd.read_parquet("data/public.parquet")
df["group_id"] = df.url.map(lambda s: urlparse(s).hostname or s)
x = ngrams(df.text)
print(x.shape, x.nnz)


def train(idx):
    model = make_pipeline(TfidfTransformer(), LinearSVC(C=4, dual=True, random_state=42))
    return model.fit(x[idx], df.label.iloc[idx])


folds = StratifiedGroupKFold(5, shuffle=True, random_state=42)
margin = np.zeros(len(df))
for tr, te in folds.split(df, df.label, df.group_id):
    margin[te] = train(tr).decision_function(x[te])
    print("fold", len(te))

style = pd.read_csv("results/oof_style.csv").set_index("id").loc[df.id, "score"].values
for method, scores in [("char", expit(3 * margin)), ("mix", combine(style, margin))]:
    pred = pd.DataFrame(dict(id=df.id, score=scores, pred=(scores >= 0.5).astype(int)))
    pred.to_csv(f"results/oof_{method}.csv", index=False)
    metrics = evaluate(df, pred, n_boot=0)
    with open(f"results/oof_{method}.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print(method, metrics["pr_auc"], metrics["tpr_at_fpr_1pct"], metrics["f1"])

p, r, thresholds = precision_recall_curve(df.label, scores)
threshold = float(thresholds[np.argmax(2 * p[:-1] * r[:-1] / (p[:-1] + r[:-1] + 1e-10))])
print("threshold", threshold)
with open("models/chars.pkl", "wb") as f:
    pickle.dump((train(df.index), threshold), f)
