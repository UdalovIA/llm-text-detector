from urllib.parse import urlparse

import pandas as pd
from sklearn.metrics import roc_auc_score

pairs = pd.read_parquet("data/pairs.parquet")
public = pd.read_parquet("data/public.parquet")
print(pd.crosstab(public.label, public.text.str.endswith("\n")))
print(pd.crosstab(pairs.split, pairs.label))
print(pd.crosstab([pairs.lang, pairs.source], pairs.label))
print("Общих текстов:", len(set(pairs.text) & set(public.text)))
print("Повторов:", pairs.text.duplicated().sum())
print("Число сайтов:", public.url.map(lambda s: urlparse(s).hostname).nunique())
assert pairs.groupby("group_id").size().eq(2).all()
assert pairs.groupby("group_id").split.nunique().max() == 1
assert pairs.text.str.len().eq(pairs.length).all()
assert pairs.groupby("group_id").label.sum().eq(1).all()
assert pairs.groupby("group_id").length.nunique().eq(1).all()
md = r"(?m)^\s*(?:[#*>•-]+|\d+[.)])\s+|\*\*"
for df in [pairs, public]:
    print(df.groupby("label").length.describe())
    for name, x in [("длина", df.length), ("русский", df.lang == "ru"),
                    ("разметка", df.text.str.contains(md))]:
        print(name, x.groupby(df.label).mean().round(4).to_dict(), round(roc_auc_score(df.label, x), 4))
print(pd.crosstab(pairs.label, pairs.text.str.lower().str.startswith(
    ("вот ", "here is", "sure,", "пересказ", "summary:", "при создании"))))

for file in ["pairs", "public"]:
    df = pairs if file == "pairs" else public
    print(file, "пустых", df.text.str.strip().eq("").sum())
    assert df.id.is_unique
