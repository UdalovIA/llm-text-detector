import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

from features import matrix


pairs = pd.read_parquet("data/pairs.parquet")
train = pairs.split == "train"
test = (pairs.split == "test") & (pairs.lang == "ru")
original = train & (pairs.source != "FineWeb-2")
rows = []
for name, x, model in [
    ("E5", np.load("raw/pairs_e5.npy"), LogisticRegression(alpha=0.1, max_iter=500)),
    ("Бустинг", matrix(pairs.text), HistGradientBoostingClassifier(
        max_leaf_nodes=15, max_iter=160, l2_regularization=1, random_state=42)),
]:
    for mask in [original, train]:
        model.fit(x[mask], pairs.label[mask])
        scores = model.predict_proba(x[test])[:, 1]
        rows.append(dict(method=name, train_pairs=int(mask.sum() // 2),
                         test_pairs=int(test.sum() // 2),
                         pr_auc=average_precision_score(pairs.label[test], scores)))

table = pd.DataFrame(rows)
print(table.round(3))
table.to_csv("results/russian.csv", index=False)
