# Карточка данных

В [pairs.parquet](data/pairs.parquet) 383 пары текстов: 302 на английском и 81 на русском. В каждой паре один текст написал человек (`label = 0`), а другой — модель (`label = 1`).

| Генератор | Источник | Переписывание | Пересказ | Ответ на вопрос |
|---|---|---:|---:|---:|
| Qwen2.5 0.5B Instruct | FineWeb, FineWeb-2 | 24 | 30 | 0 |
| SmolLM2 135M Instruct | FineWeb | 21 | 20 | 0 |
| ChatGPT | HC3 | 0 | 0 | 240 |
| ChatGPT | FineWeb-2 | 48 | 0 | 0 |

## Как я собирал данные

Из HC3 я взял по 80 вопросов из разделов finance, medicine и wiki_csai. Для каждого вопроса оставил первые ответы человека и ChatGPT. Точная версия ChatGPT в данных не указана.

Из FineWeb и FineWeb-2 я взял страницы за 2013 год. Я давал Qwen и SmolLM2 первые 600 знаков и по очереди просил переписать текст или пересказать его. Из 144 пар после отбора осталось 95.

Ещё 48 русских отрывков я выбрал вручную из FineWeb-2 за годы до 2018-го. ChatGPT в диалоге переписал их своими словами с сохранением фактов и без вступления. [Оригиналы и ответы](raw/ru_chat_answers.jsonl) сохранены вместе с адресами страниц.

Я убрал лишние пробелы и разметку, а тексты в каждой паре обрезал до одной длины, максимум до 800 знаков. Повторы, почти дословные копии и тексты короче 120 знаков я не брал. Все фильтры есть в [pairs.py](pairs.py).

Я делил пары по вопросу или URL с seed 42. В обучение попало 226 пар, на валидацию 78, в тест 79. В поле `key` лежит вопрос или URL, а `group_id` связывает два текста одной пары.

## Запросы к моделям

| Задача | Русский | Английский |
|---|---|---|
| rewrite | Перепиши текст своими словами, сохрани смысл. Напиши только получившийся абзац. | Rewrite the paragraph in your own words. Return only the new paragraph. |
| summary | Перескажи текст в трех предложениях. Без вступления. | Summarize this text in three sentences. Return only the summary. |
| edit | Исправь ошибки и сделай стиль чуть проще. Сохрани факты. Верни только текст. | Fix errors and lightly edit the style. Keep the facts. Return only the text. |

После запроса я добавлял сам текст. Для Qwen и SmolLM2 я ограничил ответ 96 новыми токенами, а при проверке на сайтах дал Qwen до 160 токенов. Точные настройки есть в [generate.py](generate.py).

## Источники и лицензии

- [FineWeb](https://huggingface.co/datasets/HuggingFaceFW/fineweb) и [FineWeb-2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2), Hugging Face и соавторы. Лицензия базы ODC-By 1.0, права на тексты остаются у их авторов.
- [HC3](https://huggingface.co/datasets/Hello-SimpleAI/HC3), Guo et al., 2023, [How Close is ChatGPT to Human Experts?](https://arxiv.org/abs/2301.07597). CC BY-SA 4.0 с учётом более строгих условий исходных наборов. Reddit ELI5 использован только для проверки.
- [RAID](https://huggingface.co/datasets/liamdugan/raid), Dugan et al., [ACL 2024](https://aclanthology.org/2024.acl-long.674/), MIT. Для проверки я взял научные аннотации и задачи с кодом.
- [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) и [SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) — Apache 2.0. [Multilingual E5 small](https://huggingface.co/intfloat/multilingual-e5-small) — MIT.
- [Публичная выборка и скрипт оценки](https://drive.google.com/drive/folders/1ZUaKYoCDNjFp4iaxyY7tbgSiGPFEnSTo) взяты из задания ЦУ × GigaChat. Отдельная лицензия в условии не указана.
