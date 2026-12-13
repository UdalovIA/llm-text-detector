import numpy as np
import pandas as pd
import sys
import torch
from transformers import AutoModel, AutoTokenizer

torch.set_num_threads(1)
name = "intfloat/multilingual-e5-small"
tok = AutoTokenizer.from_pretrained(name)
model = AutoModel.from_pretrained(name).eval()

with torch.inference_mode():
    for source in sys.argv[1:] or ["pairs", "public"]:
        df = pd.read_parquet(f"data/{source}.parquet")
        vectors = []
        for i in range(0, len(df), 16):
            texts = ["query: " + t.strip()[:1200] for t in df.text.iloc[i:i+16]]
            x = tok(texts, padding=True, truncation=True, max_length=128, return_tensors="pt")
            hidden = model(**x).last_hidden_state
            mask = x.attention_mask.unsqueeze(-1)
            pooled = (hidden * mask).sum(1) / mask.sum(1)
            vectors.append(torch.nn.functional.normalize(pooled).numpy())
            if i % 800 == 0:
                print(source, i)
        np.save(f"raw/{source}_e5.npy", np.vstack(vectors))
