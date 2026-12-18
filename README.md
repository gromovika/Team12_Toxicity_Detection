# Team12 — Toxicity Detection: классификация комментариев

Проект команды Team12 (УрФУ, поток ПИИ-25). **Цель:** автоматически отнести текстовый комментарий к одному из трёх классов и дать модератору/пользователю прозрачный результат с вероятностями. Это **прототип поддержки модерации**, а не автоматическая система блокировок или готовый промышленный сервис.

[Презентация](https://docs.google.com/presentation/d/18VkotViUdStmcBcqkMXYLc-KhWPC1_kulOLUIp7B76w/edit?usp=sharing)

## Задача, вход и выход

- **Вход:** JSON `{"text":"Текст комментария"}` в FastAPI `/predict` или текст в Telegram-боте (бот опциональный).
- **Выход:** `label` (`neutral`, `offensive`, `toxic`), `probabilities` по трём классам и `model` (название алгоритма). Поля и коды ошибок — в [контракте API](docs/API_CONTRACT_RU.md).
- **Важно про разметку:** исходные метки `NORMAL → neutral`, `INSULT`/`OBSCENITY → offensive`, `THREAT → toxic`. Термин «toxic» здесь *операционный*: это **класс угроз** из исходного датасета, а не все нежелательные высказывания вообще.
- **Сценарий:** фильтрация и приоритизация сообщений для ручной модерации. Предсказания нельзя использовать как единственное основание для санкций.

## Результаты и ограничения

- Проверен исходный набор: **248 290** строк, однозначно размечены **239 957**, после нормализации/удаления дублей **239 900**. **8 333 многометочные записи** исключены исходным single-label парсером. Разбиение **167 930 / 35 985 / 35 985** (train/val/test), seed `42`, SHA-256 исходного распакованного TXT сверяется с метаданными baseline.
- Baseline — **TF-IDF + Logistic Regression**: **test macro-F1 0,857169**, **recall класса toxic 0,880342**, accuracy **0,943254**. Результат относится к фиксированной тестовой выборке и может измениться на новых данных.
- Три варианта экспериментов: **Naive Bayes**, **Logistic Regression**, **Linear SVM (SGD) с калибровкой**. При локальном запуске на Mac в MLflow зарегистрированы три candidate-run, один champion и ранее импортированный baseline. На **Python 3.12 / scikit-learn 1.9.1** champion Logistic Regression показал **test macro-F1 0,857169** и **toxic recall 0,880342** — **без улучшения** относительно baseline. Поэтому автоматического обновления модели нет.
- Результаты отдельного *офлайн*-прогона (Python 3.13 / sklearn 1.8.0) отличаются на ~0,0013 macro-F1 вследствие различий окружений. См. [эксперименты и версии](docs/EXPERIMENTS_RU.md), [валидацию данных](docs/DATA_CARD_RU.md) и [ограничения](docs/TEST_PLAN_RU.md).

## Архитектура и стек

```mermaid
flowchart LR
    U[Пользователь / модератор] -->|POST /predict| API[FastAPI]
    TG[Telegram, опционально] -->|сообщение| API
    API --> MS[ModelService: TF-IDF + sklearn]
    API --> DB[(PostgreSQL)]
    API -->|/metrics| PR[Prometheus]
    PR --> GR[Grafana]
    DS[(Локальный датасет)] --> TR[Скрипт обучения]
    TR --> ML[MLflow: эксперименты]
    TR -.->|кандидат, ручной quality gate| MS
```

**Почему эти компоненты:** `scikit-learn` и TF-IDF — воспроизводимый понятный baseline для текстов; FastAPI — HTTP-контракт и Swagger; PostgreSQL — хранение версий/результатов; Docker Compose — повторяемый локальный запуск; MLflow — параметры, метрики и артефакты; Prometheus/Grafana — технические и агрегированные модельные показатели. Подробнее — [архитектура](docs/ARCHITECTURE_RU.md).

## Структура репозитория

| Путь | Назначение |
|---|---|
| `app/` | Исходный FastAPI, опциональный Telegram-бот, `ModelService`, PostgreSQL, API-тесты |
| `mlops/` | Аудит датасета, импорт baseline, обучение, проверка MLflow |
| `notebooks/01_quality_evaluation.ipynb` | Оценка качества и матрица ошибок |
| `notebooks/02_robustness_testing.ipynb` | Тесты устойчивости и задержек |
| `reports/` | Выполненные ноутбуки, агрегированные метрики и результаты на реальных данных (без текстов сообщений) |
| `artifacts/` | Доверенный baseline `joblib`, метаданные и сохранённые CSV; локальные кандидаты не публикуются автоматически |
| `tests/`, `app/tests/` | Автоматические проверки и интеграционные тесты с изолированной БД |
| `compose.yaml`, `Dockerfile`, `.github/workflows/ci.yml` | Контейнеризация и CI |
| `monitoring/` | Prometheus, Grafana, rules алертов |
| `docs/` | Контракты, архитектура, стратегия деплоя, эксперименты, тест-план, риски |

## Как запустить и проверить (macOS + VS Code)

Требуются **Python 3.12**, **Docker Desktop** и свободные порты. В корне проекта:

```bash
bash scripts/local_validate.sh setup
# Порт API изменяется через API_HOST_PORT в локальном .env
bash scripts/local_validate.sh infra
bash scripts/local_validate.sh status
bash scripts/local_validate.sh tests
bash scripts/local_validate.sh mlflow
# Обучение требует локального data/dataset.txt.zip:
bash scripts/local_validate.sh train-all
bash scripts/local_validate.sh compare
```

После запуска Swagger доступен по `http://127.0.0.1:${API_HOST_PORT:-8000}/docs` (подставьте выбранный порт вручную в браузере); MLflow — `http://127.0.0.1:5000`, Prometheus Targets — `http://127.0.0.1:9090/targets`, Grafana — `http://127.0.0.1:3000` (учётные данные — **только в локальном `.env`**). Пример запроса:

```bash
curl -X POST http://127.0.0.1:18000/predict -H 'Content-Type: application/json' -d '{"text":"Привет, хорошего дня!"}'
```

Внешний порт API задаётся параметром `API_HOST_PORT` в `.env`; при изменении порта нужно использовать его и в `curl`.

**Результаты локальной проверки (20.11.2026):** Docker Compose — шесть сервисов запущены, Prometheus `toxicity-api` **UP (1/1)**, Grafana показывает доступность, запросы, p95 задержки и распределение классов. **13/13** дополнительных и **19/19** интеграционных тестов с настоящей изолированной PostgreSQL прошли. MLflow зарегистрировал пять запусков. Журнал тестирования и снимки экрана приведены в [протоколе](docs/LOCAL_VERIFICATION_RU.md). Отдельный результат CI в этом протоколе не зафиксирован.

Подробно: [локальный запуск](README_LOCAL_CHECK_RU.md) · [тест-план](docs/TEST_PLAN_RU.md) · [стратегия деплоя](docs/DEPLOYMENT_STRATEGY_RU.md) · [мониторинг и алерты](docs/MONITORING_PLAN_RU.md).

## Безопасность, ограничения и этика

Исходный датасет исключён из публичного GitHub (`data/` в `.gitignore`), поскольку происхождение/права распространения и наличие персональных данных требуют проверки. Текущая БД сохраняет **сырой текст**, поэтому для реального использования необходимы политика сроков хранения, доступ по ролям, обезличивание и согласование правовой основы обработки. У модели есть дисбаланс классов и пробел в многометочной разметке; дрейф тематики/лексики и ошибочное маркирование возможны. MLflow и Grafana доступны только локально; публичный деплой потребует HTTPS, аутентификации, rate limit и резервного копирования. Автоматическая модерация без человека **не предусмотрена**.

## Команда и вклад

| Участник | Роль | Код в зоне ответственности |
|---|---|---|
| Баженов Егор | Архитектура и сервис | `app/` — FastAPI-сервис: `main.py` (маршруты `/predict`, `/voice`, `/metrics`), `voice_api.py` (приём аудио), `voice_audio.py` (FFmpeg → Vosk), `model_service.py`, `db.py`, `metrics.py`, `config.py`; `compose.yaml`, `Dockerfile`, `monitoring/` (Prometheus, Grafana, алерты) |
| Марина Полина | Эксперименты и данные | `mlops/data.py` (аудит датасета, разбиение 70/15/15), `mlops/train.py` (обучение, MLflow), `nlp_extension/` — `study.py` (метрики, выбор модели), `classical.py` (NB, LR, ансамбль), `deep_model.py` (TextCNN), `transformer_model.py` (RuBERT-tiny2), `training.py`, `compare_all.py`; `notebooks/03–07`; `scripts/run_study.py`, `scripts/verify_rubert.py`, `scripts/audit_voice.py` |
| Александр Филипов | Тестирование и деплой | `tests/` (10 модулей), `app/tests/test_api.py`, `scripts/local_validate.sh` (setup/infra/tests/mlflow/train/compare), `scripts/check_tests_mac.py`, `scripts/check_telegram_ogg.py`; CI `.github/workflows/ci.yml`, деплой `Dockerfile` + `compose.yaml` + `app/.env.example` |
| Громова Виктория | Отчёт и презентация, контроль | `docs/` — вся проектная документация (NLP_FINAL_REPORT_RU, VOICE_AUDIT_RU, EXPERIMENTS_RU, TELEGRAM_MANUAL_TEST_REPORT_RU, DATA_CARD_RU, DATA_SECURITY_RU, API_CONTRACT_RU, TEST_PLAN_RU, DEPLOYMENT_STRATEGY_RU и др.), README-файлы, блоки `team12-*`, презентация, координация работы команды и контроль качества |

**Данные и секреты:** исходный датасет и локальные секреты не хранятся в репозитории. Подробнее — [безопасность данных](docs/DATA_SECURITY_RU.md).

## Классификация текстовых и голосовых сообщений

[Запуск NLP в VS Code](docs/VSCODE_NLP_RU.md) · [TextCNN](notebooks/06_pytorch_model.ipynb) · [RuBERT](notebooks/07_transformer_model.ipynb) · [Голосовой API](docs/TELEGRAM_VOICE_RU.md)

Сравнение классических методов в контрольной среде доступно в [таблице](reports/deep/reference/classic.md). Итоги сравнения всех пяти кандидатов приведены ниже.

- [Итоговый отчёт по NLP](docs/NLP_FINAL_REPORT_RU.md)
- [Анализ качества данных](notebooks/03_dataset_quality.ipynb)
- [Взвешенный ансамбль](notebooks/04_weighted_ensemble.ipynb)
- [Анализ ошибок](notebooks/05_error_analysis.ipynb)
- [Голосовые сообщения Telegram](README_TELEGRAM_VOICE_RU.md)

## Ручное тестирование Telegram-бота (15.12.2026)

15.12.2026 проведена ручная сквозная проверка локального Telegram-бота. Текст: 12/15 (80,0%); реальные голосовые сообщения: 9/9 (100%); всего: 21/24 (87,5%). Все три ошибки текстовой классификации имели уверенность ниже 60%; две из пяти угроз не получили класс `toxic`. Для девяти голосовых фраз использованы те же формулировки, что и в части текстовой проверки; выборка мала, неслучайна и не позволяет обобщать результат на весь Telegram. Восемь функциональных сценариев не выявили сбоев, прерывающих дальнейшую работу. Бот запущен локально, автоматические блокировки не выполняет. WER на живой речи не вычислялся; шум, разные дикторы и нагрузка отдельно не проверены.

[Подробный отчёт](docs/TELEGRAM_MANUAL_TEST_REPORT_RU.md).

<!-- team12-models -->
## Сравнение моделей на корпусе ok.ru

Выбор по максимальному Macro-F1 на validation. При равенстве сравниваются recall угроз, затем accuracy. Все кандидаты обучались на одном train с seed 42. Ранее использованный test служит для итоговой оценки.

| Выборка | Модель | Accuracy | Macro-F1 | Weighted-F1 | PR-AUC¹ | Recall toxic |
|---|---|---:|---:|---:|---:|---:|
| validation | Naive Bayes | 0.9149 | 0.6322 | 0.8993 | 0.8460 | 0.1722 |
| validation | Logistic Regression | 0.9416 | 0.8513 | 0.9430 | 0.9295 | 0.8938 |
| validation | Ансамбль | 0.9549 | 0.8813 | 0.9534 | 0.9326 | 0.8107 |
| validation | TextCNN | 0.9623 | 0.8918 | 0.9619 | 0.9377 | 0.8498 |
| validation | RuBERT-tiny2 | 0.9740 | 0.9228 | 0.9742 | 0.9675 | 0.8987 |
| test | Naive Bayes | 0.9147 | 0.6436 | 0.8995 | 0.8450 | 0.1990 |
| test | Logistic Regression | 0.9433 | 0.8572 | 0.9444 | 0.9250 | 0.8803 |
| test | Ансамбль | 0.9539 | 0.8770 | 0.9521 | 0.9285 | 0.7985 |
| test | TextCNN | 0.9610 | 0.8881 | 0.9605 | 0.9341 | 0.8413 |
| test | RuBERT-tiny2 | 0.9742 | 0.9218 | 0.9743 | 0.9658 | 0.9023 |

¹ Average precision для каждого класса против остальных, затем невзвешенное среднее по трём классам. ROC-AUC также применима к многоклассовым данным, но в этом сравнении для редких классов выбрана AP.

Кандидат для бота по validation — **RuBERT-tiny2** (Macro-F1 0.9228). Решение о внедрении приведено в разделе «Выбор модели для бота».

**TextCNN**. Лучшая эпоха 1. Параметры `{"batch_size": 64, "epochs": 6, "lr": 0.001, "max_len": 96, "patience": 2, "device": "mps", "class_weights": [0.6266359922428881, 1.6113848747917459, 3.82850031748478], "dimension": 300, "source": "cc.ru.300.vec.gz", "matched": 38502, "vocab_size": 40000, "trainable": true}`.

**RuBERT-tiny2**. Лучшая эпоха 2. Параметры `{"batch_size": 16, "epochs": 3, "lr": 3e-05, "max_len": 96, "patience": 2, "device": "mps", "class_weights": [0.6266359922428881, 1.6113848747917459, 3.82850031748478], "model": "cointegrated/rubert-tiny2", "revision": "e8ed3b0c8bbf4fb6984c3de043bf7d2f4e5969ae", "frozen_layers": 0, "trainable": "all layers + classification head"}`.

Окружение запуска — `{"python": "3.12.16", "system": "Darwin", "arch": "arm64", "torch": "2.16.0", "numpy": "2.2.6", "scikit-learn": "1.9.1", "transformers": "4.53.3", "pandas": "2.3.3", "tokenizers": "0.21.4", "huggingface_hub": "0.36.2", "safetensors": "0.8.0", "joblib": "1.6.0"}`.
<!-- /team12-models -->

<!-- team12-voice-decision -->
## Выбор модели для бота

По Macro-F1 на валидации выбран **RuBERT-tiny2** (0.9228). На тесте из 35 985 комментариев его Macro-F1 составил 0.9218. Медиана времени ответа на текстовый запрос внутри процесса составила 3,826 мс на CPU, p95 — 5,443 мс. Замер не включает сеть, Telegram и распознавание речи.

**В демонстрационном режиме бота используется RuBERT-tiny2. Обычный Docker Compose сохраняет Logistic Regression.** На четырёх синтетических угрозах RuBERT распознал одну в чистом звуке и ни одной в шуме. Logistic Regression пропустила все четыре в обоих условиях. Перед заменой модели в основном сервисе нужна проверка на независимых разговорных данных. При модерации требуется участие человека.

В Docker проверена Logistic Regression. На трёх [синтетических примерах Milena](reports/telegram/audio_examples/README.md) верно определены два класса из трёх. В `Milena_03.wav` Vosk сохранил слова угрозы, но классификатор выбрал `offensive` вместо `toxic`. Для первой записи отдельно подтверждено совпадение прогнозов `/voice` и `/predict`. Обмен с живым Telegram в этот запуск не входил.

[Голосовая проверка и ограничения](docs/VOICE_AUDIT_RU.md) · [TextCNN](notebooks/06_pytorch_model.ipynb) · [RuBERT](notebooks/07_transformer_model.ipynb) · [Таблица метрик](reports/deep/full/comparison.csv)
<!-- /team12-voice-decision -->

<!-- nlp-class-detail -->
## Поклассные результаты на тесте

Строки матриц соответствуют разметке, столбцы — прогнозу. Precision показывает, какая доля срабатываний верна. Recall показывает, какая доля примеров класса найдена. Если модель ни разу не выбрала класс, для него принято Precision = 0.

| Модель | Класс | Precision | Recall | F1 | Примеров |
|---|---|---:|---:|---:|---:|
| Naive Bayes | neutral | 0.9114 | 0.9984 | 0.9529 | 30547 |
| Naive Bayes | offensive | 0.9571 | 0.4882 | 0.6466 | 4619 |
| Naive Bayes | toxic | 0.9879 | 0.1990 | 0.3313 | 819 |
| Logistic Regression | neutral | 0.9766 | 0.9603 | 0.9684 | 30547 |
| Logistic Regression | offensive | 0.7868 | 0.8420 | 0.8134 | 4619 |
| Logistic Regression | toxic | 0.7160 | 0.8803 | 0.7897 | 819 |
| Ансамбль | neutral | 0.9612 | 0.9878 | 0.9743 | 30547 |
| Ансамбль | offensive | 0.9116 | 0.7571 | 0.8272 | 4619 |
| Ансамбль | toxic | 0.8628 | 0.7985 | 0.8294 | 819 |
| TextCNN | neutral | 0.9737 | 0.9835 | 0.9786 | 30547 |
| TextCNN | offensive | 0.9016 | 0.8331 | 0.8660 | 4619 |
| TextCNN | toxic | 0.7993 | 0.8413 | 0.8198 | 819 |
| RuBERT-tiny2 | neutral | 0.9872 | 0.9852 | 0.9862 | 30547 |
| RuBERT-tiny2 | offensive | 0.9158 | 0.9138 | 0.9148 | 4619 |
| RuBERT-tiny2 | toxic | 0.8294 | 0.9023 | 0.8643 | 819 |

Linear SVM с калибровкой участвовал в первом эксперименте MLflow. В этом сравнении классические модели представлены двумя компонентами ансамбля и самим ансамблем. С ними сравниваем TextCNN и RuBERT. Для Linear SVM в этом запуске нет полного набора метрик, поэтому результаты разных экспериментов не объединяем.

[Валидация и тест в CSV](reports/deep/full/per_class.csv) и [запуск бота с RuBERT](docs/RUBERT_DEMO_RU.md).
<!-- /nlp-class-detail -->

<!-- team12-live-audit -->
## Живая речь в демо RuBERT

Один диктор прочитал шесть заданных фраз, по две на класс. После распознавания Vosk small ru 0.22 модель RuBERT-tiny2 верно определила класс в 3 случаях из 6 (50,0%). По классам совпало neutral — 2/2, offensive — 0/2, toxic — 1/2. Модель пропустила 3 из 4 оскорблений и угроз, присвоив им класс neutral. Минимальная уверенность в этих ошибочных прогнозах составила 93,0%. Шесть реплик одного человека не позволяют оценить качество на всей разговорной речи.

[Сравнение с исходными фразами](docs/NLP_FINAL_REPORT_RU.md#проверка-на-живой-речи) · [Шесть записей и расшифровки](reports/telegram/live_examples/README.md).
<!-- /team12-live-audit -->
