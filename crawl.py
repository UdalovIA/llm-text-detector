import json
import time
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd
import requests

sources = {
    "ru": ("fineweb-2", "rus_Cyrl", 699083579),
    "en": ("fineweb", "sample-10BT", 14868862),
}

rows = []
for lang, (dataset, config, n) in sources.items():
    for k in range(40):
        offset = int(n * (k + 0.5) / 40)
        path = Path(f"raw/{lang}_{offset}.json")
        if not path.exists():
            params = dict(dataset="HuggingFaceFW/" + dataset, config=config,
                          split="train", offset=offset, length=100)
            for attempt in range(4):
                try:
                    r = requests.get("https://datasets-server.huggingface.co/rows",
                                     params=params, timeout=30)
                    if r.status_code == 429 and attempt < 3:
                        print("Пауза по лимиту запросов")
                        time.sleep(max(60, int(r.headers.get("Retry-After", "90"))))
                        continue
                    r.raise_for_status()
                    path.write_text(r.text)
                    break
                except requests.RequestException:
                    if attempt == 3:
                        raise
                    time.sleep(3 * (attempt + 1))
            time.sleep(1.5)
        for record in json.loads(path.read_text())["rows"]:
            doc = record["row"]
            if "text" in record["truncated_cells"]:
                continue
            rows.append(dict(id=doc["id"], text=doc["text"], lang=lang,
                             year=int(doc["dump"][8:12]), url=doc["url"],
                             host=urlparse(doc["url"]).hostname))
        print(lang, k, rows[-1]["year"], len(rows))

df = pd.DataFrame(rows).drop_duplicates("text").drop_duplicates("url")
print(pd.crosstab(df.year, df.lang))
df.to_parquet("data/crawl.parquet", index=False)
