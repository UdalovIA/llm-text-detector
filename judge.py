import sys
import time

import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


@torch.inference_mode()
def judge(texts):
    tok = AutoTokenizer.from_pretrained("raw", padding_side="left")
    model = AutoModelForCausalLM.from_pretrained("raw").eval()
    prompt = "Who wrote the following text? A: human. B: AI. Answer A or B only.\n"
    a, b = [tok.encode(x, add_special_tokens=False)[0] for x in ("A", "B")]
    scores = []
    start = time.time()
    for i in range(0, len(texts), 8):
        batch = []
        for text in texts[i:i+8]:
            part = tok.encode(text.strip()[:400], add_special_tokens=False)[:64]
            chat = [{"role": "user", "content": prompt + tok.decode(part)}]
            batch.append(tok.apply_chat_template(chat, tokenize=False, add_generation_prompt=True))
        x = tok(batch, return_tensors="pt", padding=True, add_special_tokens=False)
        logits = model(**x, use_cache=False, logits_to_keep=1).logits[:, -1]
        scores.extend((logits[:, b] - logits[:, a]).tolist())
        if len(scores) % 400 == 0 or len(scores) == len(texts):
            print(len(scores), round(time.time() - start, 2))
    return scores


if __name__ == "__main__":
    torch.set_num_threads(1)
    name = sys.argv[1]
    df = pd.read_parquet(f"data/{name}.parquet")
    if len(sys.argv) > 2:
        print(judge(df.text.head(int(sys.argv[2])).tolist()))
    else:
        df["score"] = judge(df.text.tolist())
        df["pred"] = (df.score >= 0).astype(int)
        df[["id", "score", "pred"]].to_csv(f"results/{name}_judge.csv", index=False)
