import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve
from transformers import AutoModel, AutoTokenizer

torch.set_num_threads(1)
pairs = pd.read_parquet("data/pairs.parquet")
x = np.load("raw/pairs_e5.npy")
train = pairs.split == "train"
val = pairs.split == "val"
clf = LogisticRegression(alpha=0.1, max_iter=500).fit(x[train], pairs.label[train])
p, r, cuts = precision_recall_curve(pairs.label[val], clf.predict_proba(x[val])[:, 1])
threshold = cuts[np.argmax(2 * p[:-1] * r[:-1] / (p[:-1] + r[:-1] + 1e-10))]

df = pd.read_csv("results/attacks.csv")
before = pd.read_csv("results/test_e5.csv").set_index("id")
df["e5_before"] = before.loc[df.key, "pred"].values
tok = AutoTokenizer.from_pretrained("intfloat/multilingual-e5-small")
encoder = AutoModel.from_pretrained("intfloat/multilingual-e5-small").eval()
with torch.inference_mode():
    batch = tok(["query: " + t.strip()[:1200] for t in df.answer], return_tensors="pt",
                padding=True, truncation=True, max_length=128)
    mask = batch.attention_mask.unsqueeze(-1)
    v = (encoder(**batch).last_hidden_state * mask).sum(1) / mask.sum(1)
    after = torch.nn.functional.normalize(v).numpy()
df["e5_after"] = (clf.predict_proba(after)[:, 1] >= threshold).astype(int)
df.to_csv("results/edited.csv", index=False)
changed = df[df.similarity < 1]
print(changed.groupby("task")[["e5_before", "e5_after"]].sum())
print(changed[changed.similarity >= 0.8].groupby("task")[["e5_before", "e5_after"]].sum())
