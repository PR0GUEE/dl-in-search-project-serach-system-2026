# Поиск товаров Wayfair

Поиск по 42 994 карточкам WANDS. В выдаче показаны название, ID и отрывок карточки.

[Презентация](defense/WANDS-defense.pdf) · [Результаты](results/wands/holdout/summary.md)

## Запуск WANDS

Проверено на Python 3.14 и CPU.

```bash
python3 -m venv .venv
./.venv/bin/python -m pip install -r requirements.txt
./.venv/bin/python search.py --domain wands --size all 'writing desk 48"'
```

Без текста запроса открывается интерактивный режим. При первом запуске скачиваются каталог и модели. После загрузки можно добавить `--offline`.

## Каскад

![Схема поиска](wands_search.png)

BM25 и MiniLM с индексом IVF отбирают до 100 карточек каждый. RRF объединяет списки по рангам. Кросс-энкодер `cross-encoder/ms-marco-MiniLM-L-6-v2` оценивает до 20 лучших пар «запрос — карточка» и возвращает топ-10. Режимы `bm25`, `dense`, `hybrid` и `final` доступны через `--mode`. [Код каскада](search.py) · [Исходник схемы](wands_search.mmd)

## Данные и оценка

WANDS содержит 480 запросов и 233 448 оценок релевантности. Настройки зафиксированы после первого прогона на 20 запросах. Один запрос отложен для демо, остальные 459 использованы для теста на полном каталоге. В этой оценке используются метки Wayfair. [Разбиение](results/wands/holdout/split.json) · [Лицензия WANDS](results/wands/LICENSE-WANDS.txt)

| Метод | nDCG@10 | MAP@10 | MRR@10 |
|---|---:|---:|---:|
| BM25 | 0,6460 | 0,6711 | 0,8291 |
| Dense exact | 0,6489 | 0,7136 | 0,8791 |
| Гибрид RRF | 0,7014 | 0,7614 | 0,8856 |
| Каскад с IVF (основной) | **0,7301** | 0,7831 | 0,8979 |
| Каскад с точным векторным поиском | 0,7327 | 0,7819 | 0,8967 |

nDCG@10 основного каскада с IVF на **0,0841** выше, чем у BM25. Парный 95 % bootstrap-интервал от +0,0685 до +0,1004, `p ≈ 0,0001`. Метки Wayfair покрывают 85,8 % выдачи финала. [Полная таблица](results/wands/holdout/summary.md) · [Пять ошибок выдачи](results/wands/error_cases.md)

В дополнительном пуле 469 пар. Источник каждой оценки указан в колонке `assessor`. [Разметка](results/wands/judge_pool_graded.csv) · [Метрики по пулу](results/wands/metrics_graded.json)

## Задержка и память

Размеры корпусов в замере — 5 000, 20 000 и 42 994 карточки. На полном каталоге IVF проверяет 8,5 % векторов и находит 86,5 % соседей точного поиска. Медиана сквозной задержки на CPU составляет 9,9 мс для гибрида и 353,6 мс для каскада с кросс-энкодером. [Замеры ANN и памяти](results/wands/ann_compression.md) · [Сквозные задержки](results/wands/study_scale.json) · [Тест числовых полей](results/wands/holdout/attribute_probe.json) · [Сравнение реранкеров MiniLM](results/wands/reranker_benchmark.md)

## Воспроизведение

Повторные замеры сохраняются в `cache/repro/`.

```bash
./.venv/bin/python wands_holdout.py --output cache/repro/holdout
./.venv/bin/python reproduce.py --domain wands --output cache/repro/wands
./.venv/bin/python study_scale.py --domain wands --output cache/repro/study_scale.json
./.venv/bin/python benchmark_ann.py --domain wands --pq-parts 16 --output cache/repro/ann
./.venv/bin/python wands_attributes.py --split results/wands/holdout/split.json --output cache/repro/attribute_probe.json
./.venv/bin/python benchmark_rerankers.py --output cache/repro/reranker_benchmark.json
```
