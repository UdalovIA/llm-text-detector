# Детектор сгенерированного текста

Детектор получает текст веб-страницы и оценивает, написал его человек или языковая модель. Для прогноза я усредняю оценки двух моделей: бустинга на признаках текста и LinearSVC на символьных n-граммах.

[Отчёт](report.md) · [PDF](report.pdf) · [Карточка данных](DATA.md) · [Обучающие пары](data/pairs.parquet) · [Оценки по годам](cc_share.csv)

В [папке на Google Диске](https://drive.google.com/drive/folders/1ESkoL35GI-9b16uknZRlzkFfrqvXZ9LH) лежит архив проекта. Отдельно можно скачать [отчёт в PDF](https://drive.google.com/file/d/1ZXjMDlmcXtHjH74mZh6X73w8-kxIb4Le/view?usp=drivesdk), [датасет](https://drive.google.com/file/d/1XHkIspbq1qOCIpmuLe7HDKs6P7B4eWik/view?usp=drivesdk) и веса моделей: [style.pkl](https://drive.google.com/file/d/1R2AMsCRabkFPcp6B0HioQoTx2Ee8ug_I/view?usp=drivesdk) и [chars.pkl](https://drive.google.com/file/d/1iKnVce26O8cbhDhMmW1C0QsZ5tQ_etcw/view?usp=drivesdk).

## Разметка закрытой выборки

Я запускал проект на CPU под macOS arm64 с Python 3.12.16, так что GPU и CUDA для разметки не нужны. Для запуска лучше выделить 2 ГБ оперативной памяти. Все команды выполняйте из корня проекта, где лежит `predict.py`. Если вы скачали архив с Диска, распакуйте его и перейдите в папку `slop`.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Обе модели уже лежат в папке `models`: [style.pkl](models/style.pkl) и [chars.pkl](models/chars.pkl). При разметке скрипт работает локально и не обращается к внешним API.

Одна команда для разметки:

```bash
python predict.py --input input.jsonl --output predictions.csv
```

На вход скрипт принимает файл JSONL в UTF-8, где в каждой строке записан объект с полями `id` и `text`. Он читает по 128 строк и сохраняет результат в CSV с колонками `id,score,pred`. Чем выше `score`, тем вероятнее, что текст написала модель, а порог для выбора метки хранится в `chars.pkl`. При расчёте оценки детектор использует только текст, без сайта и `id`.

## Проверка запуска

Для быстрой проверки хватит первой команды, а если хотите прогнать все страницы, положите [public.parquet из задания](https://drive.google.com/drive/folders/1ZUaKYoCDNjFp4iaxyY7tbgSiGPFEnSTo) в папку `data` и выполните остальные команды. Они создадут JSONL без меток, запустят детектор и посчитают метрики.

```bash
python predict.py --input data/sample_input.jsonl --output sample_predictions.csv
python -c "import pandas as pd; df = pd.read_parquet('data/public.parquet', columns=['id','text']); df.to_json('data/public.jsonl', orient='records', lines=True, force_ascii=False)"
python predict.py --input data/public.jsonl --output predictions.csv
python evaluate.py --labels data/public.parquet --predictions predictions.csv
```

Я дважды запускал разметку 4 113 страниц и оба раза получил одинаковый результат за 5,3–5,6 секунды. Поскольку я обучил итоговую модель на всей публичной выборке, такой запуск позволяет проверить только то, что скрипт работает и выдаёт ответ в нужном формате. Чтобы получить цифры из отчёта, нужно взять прогнозы для страниц, которых модель не видела при обучении:

```bash
python evaluate.py --labels data/public.parquet --predictions results/oof_mix.csv
```

Для остальных методов замените `mix` на `style`, `char`, `e5` или `judge`. В [results/sample_input_predictions.csv](results/sample_input_predictions.csv) лежат прогнозы моей модели на примере из задания, а в `data/sample_predictions.csv` оставлен исходный пример преподавателя.

## Как повторить исследование

Для проверки перефразирования на сайтах достаточно положить `public.parquet` в `data` и запустить `python web_check.py`. Скрипт возьмёт готовые ответы Qwen, заново обучит детектор на четырёх группах сайтов и проверит его на примерах из оставшейся группы. Для этого хватит зависимостей из `requirements.txt`.

Для обучения и сравнения моделей понадобятся `data/public.parquet`, интернет и больше памяти. Я запускал модели по одной на CPU в один поток. Команды ниже используют сохранённые ответы. Если хотите заново получить ответы Qwen и SmolLM2, в отдельной копии проекта уберите из `raw` файлы `smol_answers.jsonl`, `qwen_answers.jsonl`, `attack_answers.jsonl` и `web_answers.jsonl`. Оставьте `raw/ru_chat_answers.jsonl`, в нём уже есть отрывки и ответы для 48 русских пар.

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
```

`fetch.py` загружает HC3, примеры RAID, первые страницы FineWeb и веса двух моделей, а E5 загружается при первом запуске `embed.py`. Для расчётов я использовал версию E5 `614241f622f53c4eeff9890bdc4f31cfecc418b3`. Если изменятся исходные данные или порядок строк, придётся заново выполнить все шаги, которые от них зависят, включая правку тестовых пар.

```bash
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

`train.py` обучает бустинг и классификатор на E5, а `ensemble.py` обучает символьную модель и выбирает итоговый порог. При повторном запуске каждый скрипт перезапишет веса своей модели. Для разбиения данных и обучения я использовал seed 42, а результаты по каждому методу и проверке сохранил в `results`.

`russian_check.py` сравнивает модели до и после добавления русских примеров на одних и тех же тестовых парах. В `unseen.py` я по очереди исключаю из обучения отдельные модели, а затем целые семейства Qwen и Llama. В `edit_check.py` проверяю изменения в коротких ответах, а в `web_check.py` сравниваю перефразирование начала страницы с обычным сокращением.

## Доля сгенерированных текстов по годам

Чтобы получить таблицу `cc_share.csv` и график из отчёта, достаточно сохранённых прогнозов в `results`. В `crawl.csv` лежат оценки исходного детектора и темы страниц, в `adapted.csv` — прогнозы модели для FineWeb, а в `calibration.csv` — её ответы на примерах с известными метками.

```bash
python share.py
python plot.py
```

Если хотите пройти все шаги с самого начала, положите `public.parquet` в `data` и запустите команды ниже в отдельной копии проекта. `crawl.py` соберёт страницы и создаст локальный файл `data/crawl.parquet`. Затем `score_crawl.py` рассчитает прогнозы заново и заменит три CSV в `results`. Содержимое Dataset Viewer со временем может измениться, поэтому при повторном сборе цифры могут отличаться.

```bash
python crawl.py
python score_crawl.py
python share.py
python plot.py
```
