from urllib.parse import urlparse

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import StratifiedGroupKFold

from evaluate import evaluate
from features import combine, ngrams
from predict import load_models

df = pd.read_parquet("data/public.parquet")
df["group_id"] = df.url.map(lambda s: urlparse(s).hostname or s)
folds = StratifiedGroupKFold(5, shuffle=True, random_state=42)
_, first = next(folds.split(df, df.label, df.group_id))
human = (df.label == 0) & df.index.isin(first)
style, chars, _ = load_models()
x = np.load("raw/public_style.npy")
z = ngrams(df.text)


def check(name, target):
    part = df[human | target]
    keep = ~df.group_id.isin(part.group_id)
    assert not (target & keep).any()
    a = clone(style).fit(x[keep], df.label[keep])
    b = clone(chars).fit(z[keep.values], df.label[keep])
    scores = combine(a.predict_proba(x[part.index])[:, 1], b.decision_function(z[part.index]))
    pred = pd.DataFrame(dict(id=part.id, score=scores, pred=(scores >= 0.5).astype(int)))
    result = evaluate(part, pred, n_boot=0)
    return dict(generator=name, method="mix", n_llm=part.label.sum(),
                n_human=human.sum(), ap=result["pr_auc"], tpr=result["tpr_at_fpr_1pct"])


rows = [check(name, df.generator == name) for name in sorted(df.loc[df.label == 1, "generator"].unique())]
table = pd.concat([pd.read_csv("results/leave_one_out.csv"), pd.DataFrame(rows)])
table.to_csv("results/unseen.csv", index=False)
print(table.pivot(index="generator", columns="method", values=["ap", "tpr"]).round(3).to_string())

families = pd.DataFrame([check(name, df.generator.str.startswith(name)) for name in ["Qwen", "Llama"]])
families.to_csv("results/unseen_families.csv", index=False)
print(families.round(3))
