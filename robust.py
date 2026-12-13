import json
from difflib import SequenceMatcher

import pandas as pd
from sklearn.metrics import average_precision_score, f1_score

from predict import load_models, score_texts

style, chars, threshold = load_models()
rows = []


def check(name, texts, labels):
    scores = score_texts(list(texts), style, chars)
    pred = scores >= threshold
    rows.append(dict(domain=name, n=len(labels), n_llm=sum(labels),
                     ap=average_precision_score(labels, scores), f1=f1_score(labels, pred)))


for name, files in [("science", ["train", "train5000"]), ("code", ["extra", "extra1500"])]:
    texts, labels = [], []
    for file in files:
        docs = json.load(open(f"raw/raid_{file}.json"))["rows"]
        for item in docs:
            row = item["row"]
            text = row["generation"].replace("\r\n", "\n")
            if name == "code":
                text = row["title"] + "\n" + text
            texts.append(text)
            labels.append(int(row["model"] != "human"))
    check(name, texts, labels)

texts, labels = [], []
for line in open("raw/reddit.jsonl"):
    row = json.loads(line)
    if row["human_answers"] and row["chatgpt_answers"]:
        texts.extend([row["human_answers"][0], row["chatgpt_answers"][0]])
        labels.extend([0, 1])
    if len(labels) == 200:
        break
check("reddit", texts, labels)

pairs = pd.read_parquet("data/pairs.parquet")
test = pairs[pairs.split == "test"]
for name, part in test.groupby("source"):
    check(name, part.text, part.label)

out = pd.DataFrame(rows)
print(out.round(3))
out.to_csv("results/domains.csv", index=False)

attacks = pd.read_json("raw/attack_answers.jsonl", lines=True)
attacks["similarity"] = [SequenceMatcher(None, a, b).ratio() for a, b in zip(attacks.text, attacks.answer)]
for name, col in [("before", "text"), ("after", "answer")]:
    attacks[name] = (score_texts(attacks[col], style, chars) >= threshold).astype(int)
attacks.to_csv("results/attacks.csv", index=False)
print(attacks.groupby("task")[["before", "after"]].sum())
print(attacks[attacks.similarity < 1].groupby("task")[["before", "after"]].agg(["size", "sum"]))
print(attacks[(attacks.similarity >= 0.8) & (attacks.similarity < 1)].groupby("task")[["before", "after"]].agg(["size", "sum"]))
