# СберАвтоподписка - предсказание конверсии

Модель предсказывает вероятность того, что визит на сайт "СберАвтоподписка"
завершится целевым действием (оставить заявку, заказать звонок, открыть
диалог и пр.). На вход - признаки визита из ga_sessions (utm/geo/device),
на выходе - 0/1 и вероятность.

Целевой ориентир **ROC-AUС == 0.65** (результат который вышел --0.71).

## Что внутри

| Артефакт | Файл                                                           | Назначение |
|----------|----------------------------------------------------------------|---|
| Ноутбук  | [notebooks/report.ipynb](notebooks/report.ipynb)               | EDA, графики, эксперименты, выводы |
| Моделька | src/.../pipeline.py + artifacts/models/conversion_pipeline.pkl | sklearn-пайплайн целиком (FE + модель) |
| API      | [src/.../api/app.py](src/sber_autopodpiska_conversion/api/app.py)                                         | FastAPI-сервис /predict |

## Вид
![Сваггер](data/Screenshot2026-05-31at12.24.56.png)


## Архитектура
```
stepankarsakov@Stepans-MacBook-Pro:~/IdeaProjects/python_session/src/sber_autopodpiska_conversion % tree -I "__pycache__|*.png|metrics|*.joblib|tests"     
.
├── README.md
├── artifacts
│         └── models
│             └── conversion_pipeline.pkl          итоговая моделька (там же метрики)
├── data                             сырые данные
│         ├── ga_hits.csv    
│         ├── ga_hits.pkl
│         ├── ga_sessions.csv
│         ├── ga_sessions.pkl
│         ├── sessions_with_target.parquet
│         ├── small_piece_of_ga_hits.csv
│         └── small_piece_of_ga_sessions.csv
├── notebooks
│         └── report.ipynb
├── pyproject.toml
├── sber_autopodpiska_conversion.iml
├── src
│         └── sber_autopodpiska_conversion
│             ├── __init__.py
│             ├── api
│             │         ├── __init__.py
│             │         └── app.py  фастАПИ
│             ├── config.py       пути, константы
│             ├── data_io.py сборка таргета из ga_hits
│             ├── evaluate.py     метрики, roc-auc, подбор порога
│             ├── features.py        фиче-инжиниринг
│             ├── logging_setup.py   логгер
│             ├── pipeline.py      сборка пайплайна
│             ├── predict.py обёртка инференса
│             ├── schema.py пайдентик схемы - запрос,ответ
│             ├── targets.py  логика целевого действия
│             ├── train.py   обучение+тюнинг+сохранение
│             └── tuning.py подбор гиперпараметров (Оптуна)
└── uv.lock

8 directories, 30 files
```
Ключевая идея: весь препроцессинг внутри sklearn-пайплайна. Поэтому API кормит модель сырыми полями визита - никакого
дублирования логики между обучением и продакшеном.

## Данные

- ga_sessions - одна строка = один визит (признаки).
- ga_hits - одна строка = одно событие визита. Из него строится таргет:
  визит "сконвертился", если в нём было ≥ 1 события с event_action из
  config.TARGET_ACTIONS.

ga_hits.csv ~4 ГБ, поэтому таргет считается **потоково чанками** по двум
колонкам (session_id, event_action) - память не разрывается.

## Установка (uv)

```bash
cd src/sber_autopodpiska_conversion

# рантайм+обучение+юпитер+дев-инструменты
uv sync --extra train --extra notebook
```

## Пайплайн использования

### 1. Собрать датасет (сессии+таргет)

```bash
uv run sber-build-dataset
# или явно указать:
uv run sber-build-dataset --sessions data/ga_sessions.pkl --hits data/ga_hits.csv
```
Результат - data/sessions_with_target.parquet.

### 2. Обучить модель

```bash
uv run sber-train --kind hgb                    
uv run sber-train --kind lgbm     
uv run sber-train --kind logreg   
uv run sber-train --kind hgb --encoder target  
uv run sber-train --kind lgbm --tune  
uv run sber-train --kind lgbm --tune --tune-sample 400000 
uv run sber-train --sample   
```

Модели (--kind): hgb, lgbm, logreg.
Энкодеры категорий (--encoder): ordinal (дефолт HGB), target, ohe
(дефолт logreg), native (дефолт LightGBM). Если не указан - берётся дефолт под модель.

Сохраняет artifacts/models/conversion_pipeline.pkl и
artifacts/metrics/train_metrics.json.

> **Полное сравнение** (dummy + logreg + HGB/LightGBM × ordinal/target/native,
> выбор лучшей и тюнинг Optuna) выполняется в notebooks/report.ipynb, раздел 6.

### 3. Запустить API

```bash
uv run sber-serve
```

Переменные окружения: MODEL_PATH, HOST, PORT, RELOAD, LOG_LEVEL.

Swagger UI: <http://127.0.0.1:8000/docs>

### 4. Запрос

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{
    "visit_date": "2021-12-23",
    "visit_time": "14:36:32",
    "utm_source": "ZpYIoDJMcFzVoPFsHGJL",
    "utm_medium": "banner",
    "device_category": "mobile",
    "device_os": "Android",
    "device_screen_resolution": "360x720",
    "geo_country": "Russia",
    "geo_city": "Moscow"
  }'
```

Ответ:

```json
{ "converted": 0, "probability": 0.18, "threshold": 0.5 }
```

Эндпоинты: GET /health, POST /predict, POST /predict/batch.

## EDA-отчёт

```bash
uv run jupyter lab notebooks/report.ipynb
```

## Разработка

```bash
uv run ruff check .
uv run ruff format .
uv run mypy
uv run pytest
```

## Заметки по моделированию

- Целевое действие - фиксированный перечень sub_*-событий (config.TARGET_ACTIONS).
- Классы несбалансированы (CR ≈ 3%) → class_weight="balanced", метрика ROC-AUC/PR-AUC,
  порог подбирается по индексу Юдена.
- **Высокая кардинальность** utm_source/campaign/keyword, geo_city (сотни значений):
  - ordinal под HGB ограничен max_categories=254 (лимит HGB - 255 бинов);
  - target encoding (CV-сглаживание) снимает лимит и сохраняет весь сигнал;
  - LightGBM ест категории нативно без лимита.
- **Тюнинг** гиперпараметров - Optuna по ROC-AUC со стратифицированным CV (tuning.py).
- FE-признаки: час/день недели/выходной/месяц визита, размеры экрана и площадь,
  тип трафика (organic/paid по брифу), мобильность, RU/не-RU.


