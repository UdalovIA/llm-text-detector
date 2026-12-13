import re

import numpy as np
import pandas as pd
from scipy.stats import beta
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from urllib.parse import urlparse

from predict import load_models, score_texts

topics = {
    "health": "health|medicin|medica|patient|doctor|hospital|treatment|disease|здоров|болез|лечен|врач|медиц|пациент",
    "sport": "sport|player|football|tournament|league|soccer|athlet|спорт|матч|футбол|игрок|турнир|чемпион",
    "education": "student|school|universit|teach|education|college|школ|студент|учеб|образовани|университет|учител",
    "economy": "financ|market|invest|bank|econom|business|company|эконом|финанс|банк|инвест|компан|бизнес|рынк",
    "culture": "music|film|movie|artist|cinema|concert|museum|фильм|музык|песн|театр|кино|концерт|музе",
    "tech": "computer|software|server|internet|digital|technology|компьютер|интернет|технологи|программ|сервер",
    "travel": "touris|hotel|travel|airport|resort|flight|путешеств|турист|гостиниц|отел|авиарейс|аэропорт",
    "politics": "government|president|election|politic|minister|parliament|политик|правительств|выборы|президент|министр|депутат",
    "food": "recipe|cook|restaurant|kitchen|ingredient|meal|рецепт|кухн|блюд|ресторан|приготов|ингредиент",
    "transport": "vehicle|driver|motor|traffic|railway|transport|автомоб|машин|транспорт|водител|дорог|поезд",
    "law": "court|legal|lawsuit|police|judge|crime|судеб|полици|юрист|закон|преступ|уголов",
    "science": "research|scient|physics|biology|experiment|laboratory|науч|исследовани|эксперимент|лаборатор|физик",
    "family": "family|parents|child|mother|father|семь[яиею]|реб[её]н|родител|детск|матер",
}
patterns = {k: re.compile(r"\b(" + v + ")") for k, v in topics.items()}


def topic(text):
    text = text[:3000].lower()
    hits = {name: len(pattern.findall(text)) for name, pattern in patterns.items()}
    best = max(hits, key=hits.get)
    return best if hits[best] >= 2 else "other"


def bounds(k, n):
    # Три доли входят в одну оценку, поэтому делим уровень ошибки на три.
    a = 0.05 / 6
    low = beta.ppf(a, k, n - k + 1) if k else 0
    high = beta.ppf(1 - a, k + 1, n - k) if k < n else 1
    return low, high


def corrected(q, fpr, tpr):
    return np.clip((q - fpr) / (tpr - fpr), 0, 1)

df = pd.read_parquet("data/crawl.parquet")
df["domain"] = df.text.map(topic)
top = df.loc[df.domain != "other", "domain"].value_counts().head(10).index
print(top.tolist())
style, chars, _ = load_models()
scores = []
for i in range(0, len(df), 128):
    scores.extend(score_texts(df.text.iloc[i:i+128], style, chars))
df["score"] = scores
df["pred"] = (df.score >= 0.5).astype(int)
df[["id", "domain", "year", "lang", "score", "pred"]].to_csv("results/crawl.csv", index=False)

print(df.groupby(["year", "lang"]).pred.mean())
labels = pd.read_parquet("data/public.parquet")
ai = labels[(labels.label == 1) & labels.lang.isin(["ru", "en"])].copy()
ai["host"] = ai.url.map(lambda s: urlparse(s).hostname)
ai = ai[~ai.host.isin(df.host)]
tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=42).split(ai, groups=ai.host))
future = df[df.year >= 2019]
old = df[(df.year <= 2018) & ~df.host.isin(future.host)]
valid = old[old.year == 2018]
past = old[(old.year < 2018) & ~old.host.isin(valid.host)]
train = pd.concat([past.assign(label=0), ai.iloc[tr]], ignore_index=True)
cal = pd.concat([valid.assign(label=0), ai.iloc[te]], ignore_index=True)


def plain(text):
    text = re.sub(r"[#*_|>\[\]\\]", " ", text)
    return " ".join(text.lower().split())[:1600]


model = make_pipeline(TfidfVectorizer(analyzer="char", ngram_range=(2, 4), min_df=4,
                                       sublinear_tf=True, max_features=60000),
                      LogisticRegression(alpha=0.1, class_weight="balanced", max_iter=500))
model.fit(train.text.map(plain), train.label)
cal["pred"] = model.predict(cal.text.map(plain))
df = future.copy()
df["pred"] = model.predict(df.text.map(plain))
print(len(train), pd.crosstab(cal.lang, cal.label))
cal[["id", "lang", "label", "pred"]].to_csv("results/calibration.csv", index=False)
df[["id", "domain", "year", "lang", "pred"]].to_csv("results/adapted.csv", index=False)
rows = []
for lang, sample in df.groupby("lang"):
    valid = cal[cal.lang == lang]
    fp = valid[valid.label == 0].pred
    tp = valid[valid.label == 1].pred
    fpr, tpr = fp.mean(), tp.mean()
    fl, fh = bounds(fp.sum(), len(fp))
    tl, th = bounds(tp.sum(), len(tp))
    assert fh < tl
    print(lang, "FPR", fpr, "TPR", tpr)
    for year, part in sample.groupby("year"):
        groups = [("all", part)] + list(part[part.domain.isin(top)].groupby("domain"))
        for name, group in groups:
            n = len(group)
            q = group.pred.mean()
            ql, qh = bounds(group.pred.sum(), n)
            rows.append([year, lang, name, n, q, corrected(q, fpr, tpr),
                         corrected(ql, fh, th), corrected(qh, fl, tl)])

out = pd.DataFrame(rows, columns=["year", "lang", "domain", "n_docs", "raw_share",
                                  "corrected_share", "ci_low", "ci_high"])
out.to_csv("cc_share.csv", index=False)
print(out[out.domain == "all"].round(3).to_string(index=False))
