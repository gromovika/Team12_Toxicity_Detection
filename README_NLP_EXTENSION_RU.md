# NLP: классификация текстов

Дополнительный исследовательский контур Team12. Исходная MLOps-система и рабочая модель сохраняются.

- `docs/NLP_CLASSIFICATION_RU.md` — короткий отчёт на основе реального прогона исходного корпуса.
- `notebooks/03_dataset_quality.ipynb`, `04_weighted_ensemble.ipynb`, `05_error_analysis.ipynb` — визуализация данных и результатов.
- `reports/nlp/` — агрегаты, сетка весов, ошибки и ручной разбор. Прогон в sklearn 1.8.0 на доверенных сохранённых кандидатах из локального архива, seed 42.
- `nlp_extension/experiment.py` — воспроизводимый скрипт, не меняет рабочие артефакты.
- `docs/NLP_TELEGRAM_PROTOCOL_RU.md` — подготовка и независимая проверка на Telegram. Реальная Telegram-выборка пока не предоставлена.

Из корня существующего проекта в активной `.venv` (если датасет отсутствует, скопировать только `data/dataset.txt.zip` из локального архива в игнорируемую папку `data/`):

```bash
python -m pytest nlp_extension/test_experiment.py -q
python nlp_extension/experiment.py --out reports/nlp_local
```

По умолчанию модели обучаются заново через существующий `mlops/train.py`; локальный результат может отличаться из-за версии sklearn. Архивные результаты в `reports/nlp/` не перезаписываются. Для записи в работающий MLflow:

```bash
python nlp_extension/experiment.py --out reports/nlp_local --tracking-uri http://127.0.0.1:5000
```

Открыть ноутбуки в VS Code с ядром `.venv`. Они читают сохранённые фактические агрегаты; для свежего прогона можно задать `NLP_REPORT_DIR=reports/nlp_local`. Все сырые тексты остаются в локальном датасете, в Git публикуются только агрегаты и пересказы. Не добавлять `data/`, `.env`, `.venv`, исходный Telegram-экспорт или разметку. Новые файлы не требуют изменения API или пересборки Docker.
