import hashlib
import json
import random
import re
from difflib import SequenceMatcher

import pandas as pd

rng = random.Random(42)
seen = set()
pairs = []


def clean(text):
    text = re.sub(r"(?m)^\s*(?:\d+[.)]|[*#>•-]+)\s+", "", text)
    return " ".join(text.replace("**", "").split())


def add(key, human, answer, lang, generator, source, task):
    a, b = clean(human), clean(answer)
    n = min(len(a), len(b), 800)
    a, b = a[:n], b[:n]
    if n < 120 or len(set(b.lower().split())) < 12:
        return
    if lang == "ru" and len(re.findall("[а-яА-Я]", b)) < n * 0.45:
        return
    if SequenceMatcher(None, a, b, autojunk=False).ratio() > 0.88:
        return
    group = hashlib.sha256(key.strip().lower().encode()).hexdigest()[:16]
    keys = {group, a[:100].lower(), b[:100].lower()}
    if keys & seen:
        return
    seen.update(keys)
    for label, text in enumerate([a, b]):
        pairs.append(dict(id=f"{group}_{label}", group_id=group, lang=lang, text=text,
                          label=label, length=n, source=source, key=key, task=task,
                          generator=generator if label else "human", pair_model=generator))


for model in ["smol", "qwen"]:
    for line in open(f"raw/{model}_answers.jsonl"):
        row = json.loads(line)
        add(row["key"], row["text"], row["answer"], row["lang"], model, "FineWeb", row["task"])

for topic in ["finance", "medicine", "wiki"]:
    docs = list(map(json.loads, open(f"raw/{topic}.jsonl")))
    rng.shuffle(docs)
    start = len(pairs)
    for row in docs:
        if row["human_answers"] and row["chatgpt_answers"]:
            add(row["question"], row["human_answers"][0], row["chatgpt_answers"][0],
                "en", "ChatGPT", topic, "qa")
        if len(pairs) == start + 160:
            break

pages = pd.read_parquet("data/crawl.parquet").set_index("id")
for line in open("raw/ru_chat_answers.jsonl"):
    row = json.loads(line)
    page = pages.loc[row["id"]]
    assert page.lang == "ru" and page.year < 2018 and page.text.strip().startswith(row["text"])
    add(page.url, row["text"], row["answer"], "ru", "ChatGPT", "FineWeb-2", "rewrite")

df = pd.DataFrame(pairs)
for (source, lang, generator, task), part in df.groupby(["source", "lang", "pair_model", "task"]):
    ids = list(part.group_id.unique())
    # У новых пар своя жеребьёвка, чтобы не менять старые сплиты.
    if source == "FineWeb-2":
        random.Random(42).shuffle(ids)
    else:
        rng.shuffle(ids)
    for i, group in enumerate(ids):
        split = "test" if i % 5 == 0 else "val" if i % 5 == 1 else "train"
        df.loc[df.group_id == group, "split"] = split

assert df.groupby("group_id").split.nunique().max() == 1
assert df.text.is_unique
print(pd.crosstab([df.lang, df.pair_model, df.task], df.split))
df.to_parquet("data/pairs.parquet", index=False)
