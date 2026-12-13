import json
import sys
import time
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

prompts = {
    "ru": {
        "rewrite": "Перепиши текст своими словами, сохрани смысл. Напиши только получившийся абзац.",
        "summary": "Перескажи текст в трех предложениях. Без вступления.",
        "edit": "Исправь ошибки и сделай стиль чуть проще. Сохрани факты. Верни только текст.",
    },
    "en": {
        "rewrite": "Rewrite the paragraph in your own words. Return only the new paragraph.",
        "summary": "Summarize this text in three sentences. Return only the summary.",
        "edit": "Fix errors and lightly edit the style. Keep the facts. Return only the text.",
    }
}


def sources(name):
    if name == "web":
        from web_check import examples
        for row in examples().itertuples():
            yield row.id, row.lang, row.fragment, "rewrite"
        return
    if name == "attack":
        test = pd.read_parquet("data/pairs.parquet").query("split == 'test' and source != 'FineWeb-2'")
        for lang in ["ru", "en"]:
            ids = test[test.lang == lang].group_id.unique()[:10]
            for row in test[test.group_id.isin(ids)].itertuples():
                yield row.id, lang, row.text, "rewrite" if row.label else "edit"
        return
    for lang in (["en"] if name == "smol" else ["ru", "en"]):
        file = "fw" if lang == "en" else "fw2"
        rows = json.loads(Path(f"raw/{file}.json").read_text())["rows"]
        texts = [r["row"] for r in rows if len(r["row"]["text"]) >= 450]
        if name == "smol":
            texts = texts[24:72]
        else:
            texts = texts[:72 if lang == "ru" else 24]
        for i, doc in enumerate(texts):
            yield doc["url"], lang, doc["text"][:600], ["rewrite", "summary"][i % 2]


@torch.inference_mode()
def generate(name):
    records = list(sources(name))
    out = Path(f"raw/{name}_answers.jsonl")
    done = 0
    if out.exists():
        for line in out.read_text().splitlines():
            saved = json.loads(line)
            key, lang, text, task = records[done]
            assert (key, lang, task) == (saved["key"], saved["lang"], saved["task"]), out
            assert name == "web" or text == saved["text"], out
            done += 1
    if done == len(records):
        return
    path = "raw" if name == "smol" else "raw/qwen"
    tok = AutoTokenizer.from_pretrained(path, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(path).eval()
    start = time.time()
    for i in range(done, len(records), 8):
        batch = records[i:i+8]
        chats = []
        for key, lang, text, task in batch:
            msg = prompts[lang][task] + "\n\n" + text
            chat = [{"role": "user", "content": msg}]
            chats.append(tok.apply_chat_template(chat, tokenize=False, add_generation_prompt=True))
        x = tok(chats, padding=True, return_tensors="pt", add_special_tokens=False)
        limit = 160 if name == "web" else 96
        y = model.generate(**x, max_new_tokens=limit, do_sample=False, pad_token_id=tok.pad_token_id)
        answers = tok.batch_decode(y[:, x.input_ids.shape[1]:], skip_special_tokens=True)
        with out.open("a") as f:
            for (key, lang, text, task), answer in zip(batch, answers):
                row = dict(key=key, lang=lang, text=text, task=task, answer=answer.strip())
                if name == "web":
                    del row["text"]
                print(json.dumps(row, ensure_ascii=False), file=f)
        print(name, i + len(batch), round(time.time() - start, 1))


if __name__ == "__main__":
    torch.set_num_threads(1)
    generate(sys.argv[1])
