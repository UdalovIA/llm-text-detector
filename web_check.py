from difflib import SequenceMatcher
from urllib.parse import urlparse

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import StratifiedGroupKFold

from features import matrix, ngrams
from predict import load_models, score_texts


def split():
    df = pd.read_parquet("data/public.parquet")
    hosts = df.url.map(lambda s: urlparse(s).hostname or s)
    folds = StratifiedGroupKFold(5, shuffle=True, random_state=42)
    tr, te = next(folds.split(df, df.label, hosts))
    assert set(hosts.iloc[tr]).isdisjoint(hosts.iloc[te])
    return df.iloc[tr], df.iloc[te]


def examples():
    _, test = split()
    scores = pd.read_csv("results/oof_mix.csv")
    test = test.merge(scores, on="id", validate="one_to_one")
    test = test.query("label == 1 and score >= 0.5 and lang in ['en', 'ru']").copy()
    test["text"] = test.text.str.strip()
    test["fragment"] = test.text.str.extract(r"(?s)^(.{180,420}?[.!?])(?:\s|$)", expand=False)
    test = test.dropna(subset=["fragment"])
    return test.groupby("lang").sample(n=24, random_state=42)


if __name__ == "__main__":
    train, _ = split()
    style, chars, _ = load_models()
    style = clone(style).fit(matrix(train.text), train.label)
    chars = clone(chars).fit(ngrams(train.text), train.label)

    sample = examples()
    answers = pd.read_json("raw/web_answers.jsonl", lines=True).set_index("key")
    assert set(sample.id) == set(answers.index) and answers.index.is_unique
    sample["answer"] = sample.id.map(answers.answer)
    sample["before"] = score_texts(sample.text, style, chars)
    assert np.allclose(sample.before, sample.score, atol=1e-5)
    edited = []
    shortened = []
    similarity = []
    for row in sample.itertuples():
        edited.append(row.answer + row.text[len(row.fragment):])
        # Убираем столько же символов без перефразирования.
        shortened.append(row.fragment[:len(row.answer)] + row.text[len(row.fragment):])
        similarity.append(SequenceMatcher(None, row.fragment, row.answer, autojunk=False).ratio())
    sample["similarity"] = similarity
    sample["after"] = score_texts(edited, style, chars)
    sample["cut_only"] = score_texts(shortened, style, chars)
    sample["old_chars"] = sample.fragment.str.len()
    sample["new_chars"] = sample.answer.str.len()
    sample["missed"] = sample.after < 0.5
    cols = ["id", "lang", "generator", "old_chars", "new_chars", "similarity",
            "before", "after", "cut_only", "missed"]
    sample[cols].to_csv("results/web_rewrite.csv", index=False)
    changed = sample[sample.similarity < 1]
    print(changed.groupby("lang").missed.agg(["size", "sum"]))
    print(changed[["old_chars", "new_chars", "before", "after"]].median())
    print(changed.groupby(changed.new_chars / changed.old_chars < 0.5).missed.agg(["size", "sum"]))
    print(changed[changed.missed][["old_chars", "new_chars", "before", "after", "cut_only"]])
