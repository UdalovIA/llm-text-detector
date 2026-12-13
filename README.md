# Детектор сгенерированного текста

[Отчёт](report.md) · [PDF](report.pdf) · [Данные](data/pairs.parquet) · [Карточка данных](DATA.md) · [Доли по годам](cc_share.csv)

На [Google Диске](https://drive.google.com/drive/folders/1ESkoL35GI-9b16uknZRlzkFfrqvXZ9LH) есть архив проекта, [отчёт](https://drive.google.com/file/d/1ZXjMDlmcXtHjH74mZh6X73w8-kxIb4Le/view?usp=drivesdk) и [датасет](https://drive.google.com/file/d/1XHkIspbq1qOCIpmuLe7HDKs6P7B4eWik/view?usp=drivesdk).

## Запуск

Я запускал детектор на CPU с Python 3.12.16. Для запуска лучше выделить 2 ГБ памяти. GPU, CUDA и внешние API не нужны. Веса уже в папке `models`. Если скачиваете их отдельно, положите туда [style.pkl](https://drive.google.com/file/d/1R2AMsCRabkFPcp6B0HioQoTx2Ee8ug_I/view?usp=drivesdk) и [chars.pkl](https://drive.google.com/file/d/1iKnVce26O8cbhDhMmW1C0QsZ5tQ_etcw/view?usp=drivesdk).

Откройте папку с `predict.py` и установите зависимости:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Для разметки своего файла:

```bash
python predict.py --input input.jsonl --output predictions.csv
```

На входе JSONL в UTF-8, в каждой строке поля `id` и `text`. На выходе CSV с колонками `id,score,pred`. Чем выше `score`, тем больше текст похож на ответ ИИ. В `pred` единица означает ИИ, ноль — человека.

## Проверка

На 20 примерах из задания:

```bash
python predict.py --input data/sample_input.jsonl --output sample_predictions.csv
```

Результат можно сравнить с [моими прогнозами](results/sample_input_predictions.csv).

Для проверки на всех 4 113 страницах положите [public.parquet](https://drive.google.com/drive/folders/1ZUaKYoCDNjFp4iaxyY7tbgSiGPFEnSTo) в `data`:

```bash
python -c "import pandas as pd; df = pd.read_parquet('data/public.parquet', columns=['id','text']); df.to_json('data/public.jsonl', orient='records', lines=True, force_ascii=False)"
python predict.py --input data/public.jsonl --output predictions.csv
python evaluate.py --labels data/public.parquet --predictions predictions.csv
```

Готовая модель уже видела эти страницы. Для таблицы в отчёте я брал прогнозы на сайтах, которые не попали в обучение:

```bash
python evaluate.py --labels data/public.parquet --predictions results/oof_mix.csv
```

Для других моделей замените `mix` на `style`, `char`, `e5` или `judge`.

## Обучение и эксперименты

Нужны интернет и `data/public.parquet`. Я использовал seed 42 и запускал всё в один поток. Лучше работать в копии проекта, так как скрипты перезапишут веса и результаты.

Ответы моделей уже есть в `raw`. Чтобы получить их заново, перед запуском уберите из папки `raw` в этой копии `smol_answers.jsonl`, `qwen_answers.jsonl`, `attack_answers.jsonl` и `web_answers.jsonl`. Файл `ru_chat_answers.jsonl` нужен для сборки русских пар.

```bash
python -m pip install -r research.txt
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export TOKENIZERS_PARALLELISM=false
python fetch.py
python generate.py smol
python generate.py qwen
python pairs.py
python check_data.py
python generate.py attack
python judge.py public
python judge.py pairs
python embed.py
python train.py
python russian_check.py
python ensemble.py
python generate.py web
python web_check.py
python unseen.py
python robust.py
python edit_check.py
```

Версия E5 для экспериментов: `614241f622f53c4eeff9890bdc4f31cfecc418b3`.

## Доли по годам

Для таблицы и графика хватит сохранённых прогнозов из `results` и зависимостей из `research.txt`:

```bash
python share.py
python plot.py
```

Для повторного сбора страниц и расчёта прогнозов положите `public.parquet` в `data` и перед этими командами запустите `python crawl.py`, затем `python score_crawl.py`. Данные в FineWeb могут измениться, поэтому цифры при повторном сборе могут отличаться.
