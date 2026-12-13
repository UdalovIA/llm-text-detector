from pathlib import Path

import requests

raw = Path("raw")
raw.mkdir(exist_ok=True)
(raw / "qwen").mkdir(exist_ok=True)


def download(url, name, headers=None):
    target = raw / name
    if target.exists():
        return
    print(name)
    with requests.get(url, headers=headers, stream=True, timeout=120) as response:
        response.raise_for_status()
        tmp = target.with_suffix(".part")
        with tmp.open("wb") as file:
            for chunk in response.iter_content(1024 * 1024):
                file.write(chunk)
        tmp.replace(target)


base = "https://datasets-server.huggingface.co/rows?dataset="
hc3 = "https://huggingface.co/datasets/Hello-SimpleAI/HC3/resolve/main/"
for topic in ["finance", "medicine", "wiki_csai"]:
    download(hc3 + topic + ".jsonl", topic.split("_")[0] + ".jsonl")
download(hc3 + "reddit_eli5.jsonl", "reddit.jsonl", {"Range": "bytes=0-499999"})

for split, offset in [("train", 0), ("train", 5000), ("extra", 0), ("extra", 1500)]:
    url = base + f"liamdugan%2Fraid&config=raid&split={split}&offset={offset}&length=100"
    download(url, f"raid_{split}{offset or ''}.json")
for ds, config, name in [("fineweb", "sample-10BT", "fw"), ("fineweb-2", "rus_Cyrl", "fw2")]:
    url = base + f"HuggingFaceFW%2F{ds}&config={config}&split=train&offset=0&length=100"
    download(url, name + ".json")

models = [
    ("HuggingFaceTB/SmolLM2-135M-Instruct", "12fd25f77366fa6b3b4b768ec3050bf629380bac", ""),
    ("Qwen/Qwen2.5-0.5B-Instruct", "7ae557604adf67be50417f59c2c2f167def9a775", "qwen/"),
]
for model, version, path in models:
    for name in ["config.json", "tokenizer_config.json", "tokenizer.json", "model.safetensors"]:
        download(f"https://huggingface.co/{model}/resolve/{version}/{name}", path + name)
