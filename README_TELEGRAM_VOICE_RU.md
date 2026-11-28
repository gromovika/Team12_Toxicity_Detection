# Telegram: независимое расширение проекта

Исходные файлы, API, Docker, MLflow и модель не меняются. Дополнительные материалы описаны в `docs/TELEGRAM_VOICE_RU.md`. Из корня репозитория в существующей `.venv`:

```bash
python -m pytest tests/test_telegram_voice_extension.py -q
```

Для полного аудиоэксперимента на macOS нужны ffmpeg и Vosk. Установить ffmpeg через Homebrew при отсутствии (`brew install ffmpeg`), затем:

```bash
python -m pip install -r requirements-telegram-voice.txt
mkdir -p data
curl -fL https://alphacephei.com/vosk/models/vosk-model-small-ru-0.22.zip -o data/vosk-model-small-ru-0.22.zip
unzip -n data/vosk-model-small-ru-0.22.zip -d data/
python -m telegram_voice.tts_eval evaluate
```

Готовые синтетические WAV и manifest находятся в `data/voice_synthetic/`; их не нужно генерировать заново. Для регенерации нужен `espeak` или `espeak-ng`. Проверить `git check-ignore -v data/voice_synthetic/manifest.csv`.

Для повторения пилота Telegram (потребуется интернет и pyarrow; не переобучает модель):

```bash
python -m telegram_voice.reproduce_preview
```

Скрипт скачивает опубликованный parquet, проверяет 20 хешей нормализованного текста и считает метрики с сохранённой моделью. При несовпадении текстов прекращает работу, не подменяя примеры. Данные остаются в `data/`. Пилот предварительный: метки ИИ, не верифицированные людьми; не репрезентативный тест.

## Голосовой бот (необязательная демонстрация)

Запустить существующий локальный API обычным способом. В локальном `.env` задать `VOICE_BOT_TOKEN` (токен отдельного тестового бота или остановить старый polling, если используется тот же токен), `VOICE_ALLOWED_USER_IDS` (разрешённые числовые ID тестировщиков через запятую), `VOICE_API_URL` (например http://127.0.0.1:18000, если API на 18000). При необходимости `VOSK_MODEL_PATH`. Не публиковать `.env` и не передавать токены в переписке.

```bash
python -m telegram_voice.bot
```

В личном чате с ботом выполнить `/start`, отправить нейтральную учебную фразу и голосовую запись без личных данных. API может сохранять распознанный текст. Бот не удаляет сообщения. Полная проверка Telegram и ASR остаётся локальной; до неё нельзя утверждать, что голосовой контур проверен.
