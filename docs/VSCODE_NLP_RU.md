# Team12 в VS Code на Mac

Откройте в VS Code папку Team12_NLP_VSCode. Она содержит отдельную рабочую копию ветки feature/nlp-models-voice. Для ноутбуков выберите ядро .venv-nlp/bin/python. Все команды ниже выполняются в терминале VS Code из этой папки. Для первого запуска потребуются интернет и доступ к PyPI и Hugging Face. Тексты корпуса обрабатываются локально.

## 1. Пробный запуск

```bash
.venv-nlp/bin/python scripts/run_study.py smoke
```

Команда установит зависимости только в .venv-nlp, проверит метрики и контракт /voice, затем запустит все модели на 480 учебных, 180 валидационных и 180 тестовых примерах. В конце должно быть SMOKE OK. Отладочные результаты хранятся отдельно в reports/deep/smoke. Они не предназначены для отчёта. Если на MPS возникла ошибка, повторите команду с параметром --device cpu. При нехватке памяти используйте --batch 8.

## 2. Полное обучение

```bash
caffeinate -i .venv-nlp/bin/python scripts/run_study.py full
```

Подключите питание и оставьте крышку Mac открытой. Модели запускаются последовательно. Исходный корпус data/dataset.txt.zip сверяется с SHA-256 в метаданных. Все запуски используют split_like_original и seed 42. Для CNN по умолчанию векторы слов обучаются с нуля. Для варианта с готовыми русскими fastText положите легально полученный файл с заголовком размера словаря и размерности в data/cc.ru.300.vec.gz и добавьте к команде full параметр --vectors data/cc.ru.300.vec.gz. Загрузчик читает текстовый формат .vec или .vec.gz, только для словаря train. Файлы .bin не поддерживаются.

TextCNN обучает векторы слов и свёртки, RuBERT-tiny2 обновляет все слои и классификационную голову. Точная ревизия модели и окружение сохраняются в bert.json. Если нужен повтор конкретной версии, запустите .venv-nlp/bin/python -m nlp_extension.transformer_model --revision SHA. Оба алгоритма сохраняют лучшие веса по validation Macro-F1 и останавливаются после двух эпох без улучшения. Веса находятся в data/team12_runs/full и не попадают в Git.

После прерывания можно повторить только нужный этап. Классические модели запускаются через .venv-nlp/bin/python -m nlp_extension.classical. Команды для следующих этапов:

```bash
.venv-nlp/bin/python scripts/run_study.py cnn
.venv-nlp/bin/python scripts/run_study.py bert
.venv-nlp/bin/python scripts/run_study.py compare
```

После повторного обучения отдельной модели обязательно повторите compare. Таблица в reports/deep/full/comparison.csv, отчёты JSON, кривые PNG и матрицы CSV привязаны к одному разбиению. Матрицы содержат исходные классы по строкам и предсказанные по столбцам. Для PR-AUC используется macro average precision one-vs-rest с явным бинарным индикатором каждого класса. Эта оценка отличается от интегрирования по трапециям.

Выбор максимума validation Macro-F1 фиксируется до оценки теста. При равенстве сравниваются полнота угроз и accuracy. Скрипт обновляет таблицы в README.md и docs/NLP_FINAL_REPORT_RU.md. Рассмотрите изменение recall угроз и измерьте задержку на целевом устройстве до перевода кандидата в эксплуатацию. Рабочий артефакт baseline не перезаписывается. Для внедрения победителя потребуется отдельная проверка адаптера, весов и метаданных.

## 3. Проверка сервера без запуска бота

Откройте Docker Desktop. Из этой же папки выполните:

```bash
.venv-nlp/bin/python scripts/check_voice_mac.py
```

Сценарий собирает API с FFmpeg, создаёт временный проект Compose и чистую БД, отключает polling, подбирает свободный локальный порт, сравнивает /voice с /predict и сохраняет три примера Milena с JSON и таблицей. Завершив работу, он удаляет только свой временный проект с его томами. Нужны локальные data/vosk-model-small-ru-0.22 и data/voice_synthetic_milena. Если модуль ffmpeg или Vosk отсутствует, для диагностики проверьте сборку Docker и каталог модели.

Файлы для отчёта — reports/telegram/audio_examples. Публикуйте только согласованные материалы. Дополнительные записи с разрешением на публикацию можно передать явно, когда новый API уже запущен, например через .venv-nlp/bin/python -m telegram_voice.export_examples --url http://127.0.0.1:8000 --consented data/example.ogg. Укажите фактический порт. Запуск заново формирует таблицу по выбранным записям. Проверяйте содержимое папки перед коммитом. Для подключения голосового бота задайте VOICE_API_URL нового локального API, VOICE_BOT_TOKEN и VOICE_ALLOWED_USER_IDS локально. Не запускайте два процесса polling с одним токеном.

## 4. Регрессионные тесты

В отдельном тестовом окружении с Docker Desktop, из папки Team12_NLP_VSCode:

```bash
.venv-nlp/bin/python -m venv .venv-check
.venv-check/bin/python -m pip install -r requirements-local-check.txt
.venv-check/bin/python scripts/check_tests_mac.py
git status --short
```

Этот сценарий запускает тесты tests/, app/tests/ и nlp_extension/test_experiment.py со своей временной PostgreSQL. Перед отправкой изменений проверьте git diff и список новых файлов. Датасет, параметры доступа, среды и локальные веса должны остаться вне Git. Установка проекта не делает commit или push.
